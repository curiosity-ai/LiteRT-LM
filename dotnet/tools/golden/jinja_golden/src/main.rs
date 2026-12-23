// Golden-data driver for the C# PromptTemplate port: upstream's runtime/components/rust/minijinja_template.rs
// (environment, apply, capabilities, undeclared variables) without the cxx bridge, plus a Rust port of
// EditTemplateForMinijinja (runtime/components/prompt_template.cc). Reads cases as JSON on stdin and prints the
// results as JSON. Built with the same minijinja 3.1.0 features as upstream's Cargo.toml.

// Copyright 2026 The Google AI Edge Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Serde, ValueKind};
use minijinja::{Environment, Error, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

mod ffi {
    #[derive(Clone, Copy, Default)]
    pub struct ChatTemplateCapabilities { pub supports_single_turn: bool }
    pub struct ApplyResult { pub content: String, pub error: String, pub is_ok: bool }
    pub struct UndeclaredVariablesResult { pub variables: Vec<String>, pub error: String, pub is_ok: bool }
}
#[derive(Serialize, Deserialize, Debug)]
struct ChatTemplateInputs {
    #[serde(default)]
    messages: Value,
    #[serde(default)]
    tools: Value,
    #[serde(default)]
    add_generation_prompt: bool,
    #[serde(default)]
    extra_context: Value,
    #[serde(default)]
    now: Option<i64>,
    #[serde(default)]
    bos_token: Value,
    #[serde(default)]
    eos_token: Value,
}

#[derive(Clone)]
pub struct MinijinjaTemplate {
    source: String,
    caps: ffi::ChatTemplateCapabilities,
    creation_error: String,
}

fn detect_capabilities(source: &str) -> ffi::ChatTemplateCapabilities {
    ffi::ChatTemplateCapabilities {
        supports_single_turn: source.contains("is_appending_to_prefill"),
    }
}

fn new_minijinja_template(source: String) -> Box<MinijinjaTemplate> {
    let env = Environment::new();
    let creation_error = match env.template_from_str(&source) {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };

    let caps = detect_capabilities(&source);
    Box::new(MinijinjaTemplate { source, caps, creation_error })
}

fn strftime_now(state: &minijinja::State, format: String) -> Result<String, minijinja::Error> {
    let now_val = state.lookup("now");
    let timestamp = if now_val.is_none() || now_val.as_ref().is_some_and(|v| v.is_undefined()) {
        chrono::Utc::now().timestamp()
    } else {
        let val = now_val.ok_or_else(|| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "now value is missing")
        })?;
        i64::try_from(val).map_err(|_| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "now must be an integer")
        })?
    };

    let dt = chrono::DateTime::from_timestamp(timestamp, 0).ok_or_else(|| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "invalid timestamp")
    })?;
    Ok(dt.format(&format).to_string())
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
}

// A serde_json formatter that adds spaces after commas in arrays and object keys,
// and a space after the colon in object key-value pairs.
struct SpaceFormatter;

impl serde_json::ser::Formatter for SpaceFormatter {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")?;
        }
        Ok(())
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")?;
        }
        Ok(())
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(b": ")
    }
}

fn tojson(value: minijinja::Value) -> Result<String, minijinja::Error> {
    let mut buf = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut buf, SpaceFormatter);
    value.serialize(&mut serializer).map_err(|err| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
    })?;
    String::from_utf8(buf).map_err(|err| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
    })
}

// As in Jinja2, `is none` is true for null values. Undefined values also count
// as none, e.g. `tools is none` when no tools are passed.
fn is_none(value: minijinja::Value) -> bool {
    value.is_undefined() || value.is_none()
}

fn lstrip(s: std::borrow::Cow<'_, str>, chars: Option<std::borrow::Cow<'_, str>>) -> String {
    match chars {
        Some(chars) => {
            let chars = chars.chars().collect::<Vec<_>>();
            s.trim_start_matches(&chars[..]).to_string()
        }
        None => s.trim_start().to_string(),
    }
}

fn rstrip(s: std::borrow::Cow<'_, str>, chars: Option<std::borrow::Cow<'_, str>>) -> String {
    match chars {
        Some(chars) => {
            let chars = chars.chars().collect::<Vec<_>>();
            s.trim_end_matches(&chars[..]).to_string()
        }
        None => s.trim_end().to_string(),
    }
}

// Supports Python-style `dict.get(key[, default])` on map values for
// tokenizer chat templates that query optional message or tool fields.
fn unknown_method(
    _state: &mut minijinja::State<'_, '_>,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> Result<minijinja::Value, Error> {
    if value.kind() != ValueKind::Map || method != "get" {
        return Err(Error::from(ErrorKind::UnknownMethod));
    }
    if args.iter().any(minijinja::Value::is_kwargs) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "map.get does not accept keyword arguments",
        ));
    }
    let (key, default) = match args {
        [key] => (key, None),
        [key, default] => (key, Some(default)),
        [] => return Err(Error::from(ErrorKind::MissingArgument)),
        _ => return Err(Error::from(ErrorKind::TooManyArguments)),
    };
    let item = value.get_item(key)?;
    if !item.is_undefined() {
        Ok(item)
    } else {
        Ok(default.cloned().unwrap_or_else(|| minijinja::Value::from(())))
    }
}

fn create_env() -> Result<Environment<'static>, minijinja::Error> {
    let mut env = Environment::new();
    // Keep trailing newlines in the rendered prompt text (e.g., `<think>\n`
    // when prefilling thinking channels) so that prompt specifications and
    // model training formatting are preserved exactly without being stripped.
    env.set_syntax(
        SyntaxConfig::builder()
            .keep_trailing_newline(true)
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()?,
    );
    env.add_function("strftime_now", strftime_now);
    env.add_function("raise_exception", raise_exception);
    env.add_filter("tojson", tojson);
    env.add_filter("lstrip", lstrip);
    env.add_filter("rstrip", rstrip);
    env.add_test("none", is_none);
    env.set_unknown_method_callback(unknown_method);
    Ok(env)
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

// Extracts bare identifiers from a Jinja expression/statement, skipping string
// literals (with backslash escapes) and attribute accesses (`.attr`).
fn collect_bare_idents<'a>(expr: &'a str, out: &mut std::collections::HashSet<&'a str>) {
    let mut chars = expr.char_indices().peekable();
    let mut prev_was_dot = false;
    while let Some((idx, ch)) = chars.next() {
        if ch == '\'' || ch == '"' {
            let quote = ch;
            while let Some((_, qch)) = chars.next() {
                if qch == '\\' {
                    let _ = chars.next();
                } else if qch == quote {
                    break;
                }
            }
            prev_was_dot = false;
        } else if ch == '.' {
            prev_was_dot = true;
        } else if is_ident_start(ch) {
            let mut end = idx + ch.len_utf8();
            while let Some(&(next_idx, next_ch)) = chars.peek() {
                if is_ident_char(next_ch) {
                    end = next_idx + next_ch.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            if !prev_was_dot {
                out.insert(&expr[idx..end]);
            }
            prev_was_dot = false;
        } else if !ch.is_whitespace() {
            prev_was_dot = false;
        }
    }
}

// Collects top-level macro names and `{% set name = ... %}` local variables
// defined in `source`. Minijinja's `undeclared_variables()` walks the AST
// top-down with lexical scoping on `{% if %}` blocks, so it reports
// forward-referenced macros and variables assigned inside `{% if %}`/`{% else %}`
// branches even though they are template-local at runtime.
fn collect_template_local_definitions<'a>(source: &'a str) -> std::collections::HashSet<&'a str> {
    let mut locals = std::collections::HashSet::new();
    let mut referenced_before_set = std::collections::HashSet::new();
    let mut macro_depth: usize = 0;
    let mut pos = 0;

    while pos < source.len() {
        let rest = &source[pos..];
        let next_open = rest.find('{');
        let Some(rel_open) = next_open else {
            break;
        };
        let tag_start = pos + rel_open;
        let after_brace = &source[tag_start + 1..];
        let Some(kind) = after_brace.chars().next() else {
            break;
        };

        if kind == '#' {
            // Skip Jinja comment `{# ... #}`.
            if let Some(rel_close) = source[tag_start + 2..].find("#}") {
                pos = tag_start + 2 + rel_close + 2;
            } else {
                break;
            }
        } else if kind == '{' {
            // Expression tag `{{ ... }}`.
            let Some(rel_close) = source[tag_start + 2..].find("}}") else {
                break;
            };
            let expr = source[tag_start + 2..tag_start + 2 + rel_close]
                .trim_matches(|c: char| c.is_whitespace() || c == '-');
            if macro_depth == 0 {
                collect_bare_idents(expr, &mut referenced_before_set);
            }
            pos = tag_start + 2 + rel_close + 2;
        } else if kind == '%' {
            // Statement tag `{% ... %}`.
            let Some(rel_close) = source[tag_start + 2..].find("%}") else {
                break;
            };
            let stmt = source[tag_start + 2..tag_start + 2 + rel_close]
                .trim_matches(|c: char| c.is_whitespace() || c == '-');
            if let Some(after_macro) =
                stmt.strip_prefix("macro").filter(|s| s.starts_with(char::is_whitespace))
            {
                if macro_depth == 0 {
                    let name = after_macro.trim_start().split(|c: char| !is_ident_char(c)).next();
                    if let Some(name) = name.filter(|n| !n.is_empty()) {
                        locals.insert(name);
                    }
                }
                macro_depth += 1;
            } else if stmt == "endmacro"
                || stmt.strip_prefix("endmacro").is_some_and(|s| s.starts_with(char::is_whitespace))
            {
                macro_depth = macro_depth.saturating_sub(1);
            } else if macro_depth == 0 {
                if let Some(after_set) =
                    stmt.strip_prefix("set").filter(|s| s.starts_with(char::is_whitespace))
                {
                    if let Some((lhs, rhs)) = after_set.split_once('=') {
                        let name = lhs.trim();
                        collect_bare_idents(rhs, &mut referenced_before_set);
                        // Ignore namespace attribute assignments (`ns.field = ...`)
                        // and variables already referenced before this `set`
                        // (including `{% if x is not defined %}{% set x = ... %}`
                        // and self-referential `{% set x = x | default(...) %}`).
                        if !name.is_empty()
                            && name.chars().all(is_ident_char)
                            && !referenced_before_set.contains(name)
                        {
                            locals.insert(name);
                        }
                    } else {
                        collect_bare_idents(after_set, &mut referenced_before_set);
                    }
                } else {
                    collect_bare_idents(stmt, &mut referenced_before_set);
                }
            }
            pos = tag_start + 2 + rel_close + 2;
        } else {
            pos = tag_start + 1;
        }
    }
    locals
}

impl MinijinjaTemplate {
    fn apply(&self, inputs_json: String) -> ffi::ApplyResult {
        match self.apply_impl(inputs_json) {
            Ok(s) => ffi::ApplyResult { content: s, error: String::new(), is_ok: true },
            Err(e) => {
                ffi::ApplyResult { content: String::new(), error: e.to_string(), is_ok: false }
            }
        }
    }

    fn source(&self) -> &str {
        &self.source
    }

    fn get_capabilities(&self) -> ffi::ChatTemplateCapabilities {
        self.caps
    }

    fn get_undeclared_variables(&self) -> ffi::UndeclaredVariablesResult {
        if !self.creation_error.is_empty() {
            return ffi::UndeclaredVariablesResult {
                variables: Vec::new(),
                error: format!("Template creation failed: {}", self.creation_error),
                is_ok: false,
            };
        }
        let mut env = match create_env() {
            Ok(env) => env,
            Err(e) => {
                return ffi::UndeclaredVariablesResult {
                    variables: Vec::new(),
                    error: e.to_string(),
                    is_ok: false,
                };
            }
        };
        if let Err(e) = env.add_template("template", &self.source) {
            return ffi::UndeclaredVariablesResult {
                variables: Vec::new(),
                error: e.to_string(),
                is_ok: false,
            };
        }
        let tmpl = match env.get_template("template") {
            Ok(tmpl) => tmpl,
            Err(e) => {
                return ffi::UndeclaredVariablesResult {
                    variables: Vec::new(),
                    error: e.to_string(),
                    is_ok: false,
                };
            }
        };
        let locals = collect_template_local_definitions(&self.source);
        let mut vars: Vec<String> = tmpl
            .undeclared_variables(false)
            .into_iter()
            .filter(|name| {
                !env.globals().any(|(g, _)| g == name.as_str()) && !locals.contains(name.as_str())
            })
            .collect();
        vars.sort();
        ffi::UndeclaredVariablesResult { variables: vars, error: String::new(), is_ok: true }
    }

    fn clone_template(&self) -> Box<MinijinjaTemplate> {
        Box::new(self.clone())
    }

    fn apply_impl(&self, inputs_json: String) -> Result<String, Box<dyn std::error::Error>> {
        if !self.creation_error.is_empty() {
            return Err(format!("Template creation failed: {}", self.creation_error).into());
        }

        let inputs: ChatTemplateInputs = serde_json::from_str(&inputs_json)?;
        let actual_messages = match inputs.messages {
            Value::Array(arr) => arr,
            _ => vec![],
        };

        let mut env = create_env()?;
        env.add_template("template", &self.source)?;
        let tmpl = env.get_template("template")?;

        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".to_string(), Value::Array(actual_messages));

        if !inputs.tools.is_null() {
            ctx.insert("tools".to_string(), inputs.tools.clone());
        }

        ctx.insert("add_generation_prompt".to_string(), Value::Bool(inputs.add_generation_prompt));

        if let Some(now) = inputs.now {
            ctx.insert("now".to_string(), Value::Number(serde_json::Number::from(now)));
        }

        ctx.insert("bos_token".to_string(), inputs.bos_token.clone());
        ctx.insert("eos_token".to_string(), inputs.eos_token.clone());

        if let Some(obj) = inputs.extra_context.as_object() {
            for (k, v) in obj {
                ctx.insert(k.clone(), v.clone());
            }
        }

        let res = tmpl.render(Serde(Value::Object(ctx)))?;
        Ok(res)
    }
}


// Port of EditTemplateForMinijinja (runtime/components/prompt_template.cc).
fn edit_template(s: &str) -> String {
    let rules: [(&str, &str); 16] = [
        (r"\.startswith\((.*?)\)", " is startingwith ${1}"),
        (r"\.endswith\((.*?)\)", " is endingwith ${1}"),
        (r"\.replace\((.*?),(.*?)\)", " | replace(${1},${2})"),
        (r"\.split\((.*?)\)\[0\]", " | split(${1}) | first"),
        (r"\.split\((.*?)\)\[-1\]", " | split(${1}) | last"),
        (r"\.split\((.*?)\)", " | split(${1})"),
        (r"\.join\((.*?)\)", " | join(${1})"),
        (r"\.lstrip\(\)", " | lstrip"),
        (r"\.lstrip\((.*?)\)", " | lstrip(${1})"),
        (r"\.rstrip\(\)", " | rstrip"),
        (r"\.rstrip\((.*?)\)", " | rstrip(${1})"),
        (r"\.strip\(\)", " | trim"),
        (r"\.strip\((.*?)\)", " | trim(${1})"),
        (r"\.items\(\)", " | items"),
        (r"\{%\s*-?\s*generation\s*-?\s*%\}", ""),
        (r"\{%\s*-?\s*endgeneration\s*-?\s*%\}", ""),
    ];
    let mut out = s.to_string();
    for (pat, rep) in rules.iter() {
        out = regex::Regex::new(pat).unwrap().replace_all(&out, *rep).into_owned();
    }
    out
}

#[derive(Deserialize)]
struct Case {
    source: String,
    inputs: Value,
    #[serde(default)]
    raw: bool,
    // Engine cases (minijinja's own test inputs): the main template's name (default "template") and further templates
    // added to the environment under their names, rendered with upstream's environment (create_env).
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    templates: Option<serde_json::Map<String, Value>>,
}

fn render_engine_case(c: &Case) -> Value {
    let name = c.name.clone().unwrap_or_else(|| "template".to_string());
    let result = (|| -> Result<String, minijinja::Error> {
        let mut env = create_env()?;
        if let Some(t) = &c.templates {
            for (k, v) in t {
                env.add_template_owned(k.clone(), v.as_str().unwrap().to_string())?;
            }
        }
        env.add_template_owned(name.clone(), c.source.clone())?;
        let tmpl = env.get_template(&name)?;
        tmpl.render(Serde(c.inputs.clone()))
    })();
    match result {
        Ok(s) => json!({"ok": true, "content": s, "error": ""}),
        Err(e) => json!({"ok": false, "content": "", "error": e.to_string()}),
    }
}

fn main() {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&input).unwrap();
    let mut results = Vec::new();
    for c in cases {
        if c.name.is_some() || c.templates.is_some() {
            results.push(render_engine_case(&c));
            continue;
        }
        let source = if c.raw { c.source.clone() } else { edit_template(&c.source) };
        let t = new_minijinja_template(source.clone());
        let r = t.apply(c.inputs.to_string());
        let u = t.get_undeclared_variables();
        results.push(json!({
            "edited": source,
            "ok": r.is_ok, "content": r.content, "error": r.error,
            "single_turn": t.get_capabilities().supports_single_turn,
            "undeclared_ok": u.is_ok, "undeclared": u.variables,
        }));
    }
    println!("{}", serde_json::to_string_pretty(&results).unwrap());
}
