// Reads [{"syntax": "fc" | "python" | "json", "text": "..."}] on stdin and prints, per case, the tool calls upstream's
// Rust parser returns ({"ok": true, "tool_calls": [...]}) or its error ({"ok": false, "error": "..."}).
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Case {
    syntax: String,
    text: String,
}

/// The values as upstream's FFI hands them to nlohmann (parsers.rs JsonValue): i64 numbers stay integers, other
/// numbers become f64 (as_f64).
fn ffi(v: Value) -> Value {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                json!(i)
            } else {
                json!(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::Array(a) => Value::Array(a.into_iter().map(ffi).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, ffi(v))).collect()),
        other => other,
    }
}

fn main() {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&input).unwrap();
    let mut out = Vec::new();
    for c in cases {
        let r: Result<Vec<Value>, String> = match c.syntax.as_str() {
            "fc" => fc_parser::parse_fc_expression(&c.text),
            "python" => python_parser::parse_python_expression(&c.text),
            "json" => json_parser::parse_json_expression(&c.text),
            _ => Err("unknown syntax".to_string()),
        };
        out.push(match r {
            Ok(v) => json!({"ok": true, "tool_calls": v.into_iter().map(ffi).collect::<Vec<_>>()}),
            Err(e) => json!({"ok": false, "error": e}),
        });
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
