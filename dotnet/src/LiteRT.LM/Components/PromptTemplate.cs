// Port of runtime/components/prompt_template.{h,cc} and the Rust side it calls
// (runtime/components/rust/minijinja_template.rs: create_env, apply_impl, detect_capabilities), rendering with the
// C# port of minijinja 3.1.0 in Components/Jinja.
// GetUndeclaredVariables follows get_undeclared_variables / collect_template_local_definitions there.
// Also ports runtime/components/prompt_template_noop.cc (CreateNoop).
//
// Port note: upstream picks the implementation at build time (the prompt_template_noop target replaces the minijinja
// one in builds without Rust); the port has both, the noop one through CreateNoop.
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.Jinja;

namespace LiteRT.LM.Components;

/// <summary>Inputs of <see cref="PromptTemplate.Apply"/> (PromptTemplateInput).</summary>
public sealed class PromptTemplateInput
{
    /// <summary>The messages in the conversation (a JSON array).</summary>
    public JsonNode? Messages { get; set; }

    /// <summary>The tools available to the model.</summary>
    public JsonNode? Tools { get; set; }

    /// <summary>Whether to add the generation prompt at the end. Defaults to true.</summary>
    public bool AddGenerationPrompt { get; set; } = true;

    /// <summary>Extra variables merged into the template context.</summary>
    public JsonNode? ExtraContext { get; set; }

    /// <summary>The time the template is applied at (used by strftime_now).</summary>
    public DateTimeOffset Now { get; set; } = DateTimeOffset.UtcNow;

    /// <summary>The beginning of sequence token.</summary>
    public JsonNode? BosToken { get; set; } = JsonValue.Create("");

    /// <summary>The end of sequence token.</summary>
    public JsonNode? EosToken { get; set; } = JsonValue.Create("");
}

/// <summary>PromptTemplateCapabilities.</summary>
public readonly record struct PromptTemplateCapabilities(bool SupportsSingleTurn);

/// <summary>A Jinja chat template (PromptTemplate).</summary>
public sealed class PromptTemplate
{
    private static readonly (Regex Pattern, string Replacement)[] MinijinjaEdits =
    [
        (new Regex(@"\.startswith\((.*?)\)", RegexOptions.CultureInvariant), " is startingwith $1"),
        (new Regex(@"\.endswith\((.*?)\)", RegexOptions.CultureInvariant), " is endingwith $1"),
        (new Regex(@"\.replace\((.*?),(.*?)\)", RegexOptions.CultureInvariant), " | replace($1,$2)"),
        (new Regex(@"\.split\((.*?)\)\[0\]", RegexOptions.CultureInvariant), " | split($1) | first"),
        (new Regex(@"\.split\((.*?)\)\[-1\]", RegexOptions.CultureInvariant), " | split($1) | last"),
        (new Regex(@"\.split\((.*?)\)", RegexOptions.CultureInvariant), " | split($1)"),
        (new Regex(@"\.join\((.*?)\)", RegexOptions.CultureInvariant), " | join($1)"),
        (new Regex(@"\.lstrip\(\)", RegexOptions.CultureInvariant), " | lstrip"),
        (new Regex(@"\.lstrip\((.*?)\)", RegexOptions.CultureInvariant), " | lstrip($1)"),
        (new Regex(@"\.rstrip\(\)", RegexOptions.CultureInvariant), " | rstrip"),
        (new Regex(@"\.rstrip\((.*?)\)", RegexOptions.CultureInvariant), " | rstrip($1)"),
        (new Regex(@"\.strip\(\)", RegexOptions.CultureInvariant), " | trim"),
        (new Regex(@"\.strip\((.*?)\)", RegexOptions.CultureInvariant), " | trim($1)"),
        (new Regex(@"\.items\(\)", RegexOptions.CultureInvariant), " | items"),
        (new Regex(@"\{%\s*-?\s*generation\s*-?\s*%\}", RegexOptions.CultureInvariant), ""),
        (new Regex(@"\{%\s*-?\s*endgeneration\s*-?\s*%\}", RegexOptions.CultureInvariant), ""),
    ];

    private const string NoopMessage = "Minijinja prompt template engine is disabled in this build.";

    private readonly string _source;
    private readonly TemplateStmt? _template;
    private readonly string _creationError = "";
    private readonly bool _noop;

    /// <summary>Creates a template from its Jinja source.</summary>
    public PromptTemplate(string templateContent)
    {
        _source = EditTemplateForMinijinja(templateContent);
        Capabilities = new PromptTemplateCapabilities(_source.Contains("is_appending_to_prefill", StringComparison.Ordinal));
        try
        {
            _template = JinjaParser.Parse(_source, new JinjaSyntax());
        }
        catch (JinjaException e)
        {
            _creationError = e.Message;
        }
    }

    private PromptTemplate(string templateContent, bool noop)
    {
        _source = templateContent;
        _noop = noop;
        Capabilities = new PromptTemplateCapabilities(false);
    }

    /// <summary>prompt_template_noop.cc: the template of builds without the minijinja engine. It keeps the source as
    /// given, supports no single turns, and Apply / GetUndeclaredVariables fail with Unimplemented.</summary>
    internal static PromptTemplate CreateNoop(string templateContent) => new(templateContent, noop: true);

    /// <summary>The capabilities inferred from the template source.</summary>
    public PromptTemplateCapabilities Capabilities { get; }

    /// <summary>The template source as rendered (after the minijinja compatibility rewrites).</summary>
    public string TemplateSource => _source;

    /// <summary>EditTemplateForMinijinja: rewrites Python string / dict methods to minijinja filters and tests.</summary>
    /// <remarks>RE2 and .NET agree on these patterns: `.` excludes newlines and `.*?` is lazy in both.</remarks>
    public static string EditTemplateForMinijinja(string templateContent)
    {
        string s = templateContent;
        foreach (var (pattern, replacement) in MinijinjaEdits) s = pattern.Replace(s, replacement);
        return s;
    }

    /// <summary>Applies the template (PromptTemplate::Apply).</summary>
    /// <exception cref="LiteRtLmException">Internal error when the template fails to compile or render; Unimplemented
    /// for the noop template.</exception>
    public string Apply(PromptTemplateInput input)
    {
        if (_noop) throw LiteRtLmException.Unimplemented(NoopMessage);
        if (_template is null) throw LiteRtLmException.Internal($"Failed to apply template: Template creation failed: {_creationError}");
        try
        {
            var ctx = new JinjaMap();
            ctx.Set("messages", input.Messages is JsonArray arr ? FromJson(arr) : JinjaValue.FromList([]));
            if (input.Tools is not null) ctx.Set("tools", FromJson(input.Tools));
            ctx.Set("add_generation_prompt", JinjaValue.FromBool(input.AddGenerationPrompt));
            ctx.Set("now", JinjaValue.FromInt(input.Now.ToUnixTimeSeconds()));
            ctx.Set("bos_token", FromJson(input.BosToken));
            ctx.Set("eos_token", FromJson(input.EosToken));
            if (input.ExtraContext is JsonObject extra)
            {
                foreach (var (k, v) in extra) ctx.Set(k, FromJson(v));
            }
            // minijinja_template.rs: env.add_template("template", source); the template can include or import itself.
            var env = new JinjaEnvironment();
            env.Templates["template"] = _template;
            return JinjaInterpreter.Render(env, "template", JinjaValue.FromMap(ctx));
        }
        catch (JinjaException e)
        {
            throw LiteRtLmException.Internal($"Failed to apply template: {e.Message}");
        }
    }

    private static readonly HashSet<string> GlobalNames = ["range", "dict", "debug", "namespace", "strftime_now", "raise_exception"];

    /// <summary>The sorted top-level variables the template reads without defining them, excluding Jinja globals and
    /// helper functions (PromptTemplate::GetUndeclaredVariables).</summary>
    /// <exception cref="LiteRtLmException">Internal error when the template does not compile; Unimplemented for the noop
    /// template.</exception>
    public IReadOnlyList<string> GetUndeclaredVariables()
    {
        if (_noop) throw LiteRtLmException.Unimplemented(NoopMessage);
        if (_template is null)
            throw LiteRtLmException.Internal($"Failed to get undeclared variables: Template creation failed: {_creationError}");
        var locals = CollectTemplateLocalDefinitions(_source);
        var vars = JinjaMeta.FindUndeclared(_template).Where(n => !GlobalNames.Contains(n) && !locals.Contains(n)).ToList();
        vars.Sort(StringComparer.Ordinal);
        return vars;
    }

    private static bool IsIdentStart(char c) => char.IsAsciiLetter(c) || c == '_';
    private static bool IsIdentChar(char c) => char.IsAsciiLetterOrDigit(c) || c == '_';

    /// <summary>collect_bare_idents: bare identifiers of an expression, skipping string literals and attributes.</summary>
    private static void CollectBareIdents(string expr, HashSet<string> output)
    {
        bool prevWasDot = false;
        for (int i = 0; i < expr.Length; i++)
        {
            char ch = expr[i];
            if (ch is '\'' or '"')
            {
                char quote = ch;
                for (i++; i < expr.Length; i++)
                {
                    if (expr[i] == '\\') i++;
                    else if (expr[i] == quote) break;
                }
                prevWasDot = false;
            }
            else if (ch == '.') prevWasDot = true;
            else if (IsIdentStart(ch))
            {
                int start = i;
                while (i + 1 < expr.Length && IsIdentChar(expr[i + 1])) i++;
                if (!prevWasDot) output.Add(expr[start..(i + 1)]);
                prevWasDot = false;
            }
            else if (!char.IsWhiteSpace(ch)) prevWasDot = false;
        }
    }

    private static string TrimWsDash(string s)
    {
        int a = 0, b = s.Length;
        while (a < b && (char.IsWhiteSpace(s[a]) || s[a] == '-')) a++;
        while (b > a && (char.IsWhiteSpace(s[b - 1]) || s[b - 1] == '-')) b--;
        return s[a..b];
    }

    private static string? StripKeyword(string stmt, string keyword) =>
        stmt.StartsWith(keyword, StringComparison.Ordinal) && stmt.Length > keyword.Length && char.IsWhiteSpace(stmt[keyword.Length])
            ? stmt[keyword.Length..] : null;

    /// <summary>collect_template_local_definitions: top-level macro names and `{% set name = ... %}` locals.</summary>
    private static HashSet<string> CollectTemplateLocalDefinitions(string source)
    {
        var locals = new HashSet<string>(StringComparer.Ordinal);
        var referencedBeforeSet = new HashSet<string>(StringComparer.Ordinal);
        int macroDepth = 0;
        int pos = 0;
        while (pos < source.Length)
        {
            int tagStart = source.IndexOf('{', pos);
            if (tagStart < 0 || tagStart + 1 >= source.Length) break;
            char kind = source[tagStart + 1];
            if (kind == '#')
            {
                int close = source.IndexOf("#}", tagStart + 2, StringComparison.Ordinal);
                if (close < 0) break;
                pos = close + 2;
            }
            else if (kind == '{')
            {
                int close = source.IndexOf("}}", tagStart + 2, StringComparison.Ordinal);
                if (close < 0) break;
                string expr = TrimWsDash(source[(tagStart + 2)..close]);
                if (macroDepth == 0) CollectBareIdents(expr, referencedBeforeSet);
                pos = close + 2;
            }
            else if (kind == '%')
            {
                int close = source.IndexOf("%}", tagStart + 2, StringComparison.Ordinal);
                if (close < 0) break;
                string stmt = TrimWsDash(source[(tagStart + 2)..close]);
                if (StripKeyword(stmt, "macro") is string afterMacro)
                {
                    if (macroDepth == 0)
                    {
                        string rest = afterMacro.TrimStart();
                        int n = 0;
                        while (n < rest.Length && IsIdentChar(rest[n])) n++;
                        if (n > 0) locals.Add(rest[..n]);
                    }
                    macroDepth++;
                }
                else if (stmt == "endmacro" || StripKeyword(stmt, "endmacro") is not null)
                {
                    macroDepth = Math.Max(0, macroDepth - 1);
                }
                else if (macroDepth == 0)
                {
                    if (StripKeyword(stmt, "set") is string afterSet)
                    {
                        int eq = afterSet.IndexOf('=');
                        if (eq >= 0)
                        {
                            string name = afterSet[..eq].Trim();
                            CollectBareIdents(afterSet[(eq + 1)..], referencedBeforeSet);
                            if (name.Length > 0 && name.All(IsIdentChar) && !referencedBeforeSet.Contains(name)) locals.Add(name);
                        }
                        else CollectBareIdents(afterSet, referencedBeforeSet);
                    }
                    else CollectBareIdents(stmt, referencedBeforeSet);
                }
                pos = close + 2;
            }
            else pos = tagStart + 1;
        }
        return locals;
    }

    /// <summary>Converts JSON to template values (minijinja's serde deserialization; null is none).</summary>
    internal static JinjaValue FromJson(JsonNode? node)
    {
        switch (node)
        {
            case null:
                return JinjaValue.None;
            case JsonArray a:
            {
                var items = new List<JinjaValue>(a.Count);
                foreach (var item in a) items.Add(FromJson(item));
                return JinjaValue.FromList(items);
            }
            case JsonObject o:
            {
                var map = new JinjaMap();
                foreach (var (k, v) in o) map.Set(k, FromJson(v));
                return JinjaValue.FromMap(map);
            }
            case JsonValue v:
            {
                // Values built from CLR objects are not JsonElement-backed; their JSON text is.
                if (v.TryGetValue(out JsonElement e)) return FromJsonElement(e);
                using var doc = JsonDocument.Parse(v.ToJsonString());
                return FromJsonElement(doc.RootElement);
            }
            default:
                return JinjaValue.None;
        }
    }

    private static JinjaValue FromJsonElement(JsonElement e)
    {
        switch (e.ValueKind)
        {
            case JsonValueKind.String: return JinjaValue.FromString(e.GetString()!);
            case JsonValueKind.True: return JinjaValue.True;
            case JsonValueKind.False: return JinjaValue.False;
            case JsonValueKind.Null:
            case JsonValueKind.Undefined: return JinjaValue.None;
            case JsonValueKind.Number:
            {
                string raw = e.GetRawText();
                // serde_json: integers without fraction or exponent are i64 / u64, everything else f64.
                if (!raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E') && Int128.TryParse(raw, out var i)
                    && i >= long.MinValue && i <= ulong.MaxValue)
                    return JinjaValue.FromInt(i);
                return JinjaValue.FromFloat(e.GetDouble());
            }
            case JsonValueKind.Array:
            {
                var items = new List<JinjaValue>();
                foreach (var x in e.EnumerateArray()) items.Add(FromJsonElement(x));
                return JinjaValue.FromList(items);
            }
            case JsonValueKind.Object:
            {
                var map = new JinjaMap();
                foreach (var p in e.EnumerateObject()) map.Set(p.Name, FromJsonElement(p.Value));
                return JinjaValue.FromMap(map);
            }
            default:
                return JinjaValue.None;
        }
    }
}
