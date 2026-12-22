// Port of runtime/components/tool_use/python_tool_format_utils.cc (Python-style rendering of tools and values for
// chat templates) and of FormatToolCalls / FormatToolsArray (runtime/conversation/model_data_processor/data_utils.cc).
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LiteRT.LM.Components.ToolUse;

public static class PythonToolFormat
{
    /// <summary>nlohmann::json::dump of a number: integers as written, doubles in the shortest round-trip form with
    /// nlohmann's layout (fixed for decimal exponents in (-4, 15], else d.ddde±NN with at least two exponent digits).</summary>
    public static string DumpNumber(JsonValue v)
    {
        if (v.TryGetValue(out long l)) return l.ToString(CultureInfo.InvariantCulture);
        if (v.TryGetValue(out int i)) return i.ToString(CultureInfo.InvariantCulture);
        if (v.TryGetValue(out ulong u)) return u.ToString(CultureInfo.InvariantCulture);
        if (v.TryGetValue(out JsonElement e))
        {
            string raw = e.GetRawText();
            if (!raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E') && long.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long el))
                return el.ToString(CultureInfo.InvariantCulture);
            return DumpDouble(e.GetDouble());
        }
        return DumpDouble(v.GetValue<double>());
    }

    public static string DumpDouble(double d)
    {
        if (!double.IsFinite(d)) return "null";
        if (d == 0) return double.IsNegative(d) ? "-0.0" : "0.0";
        string r = Math.Abs(d).ToString("R", CultureInfo.InvariantCulture);
        int exp = 0;
        int ePos = r.IndexOfAny(['E', 'e']);
        string mant = r;
        if (ePos >= 0)
        {
            exp = int.Parse(r.AsSpan(ePos + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
            mant = r[..ePos];
        }
        int dot = mant.IndexOf('.');
        string digits = (dot >= 0 ? mant[..dot] + mant[(dot + 1)..] : mant);
        int n = (dot >= 0 ? dot : mant.Length) + exp;
        int lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0') { lead++; n--; }
        digits = digits[lead..].TrimEnd('0');
        if (digits.Length == 0) digits = "0";
        int k = digits.Length;
        string body;
        if (k <= n && n <= 15) body = digits + new string('0', n - k) + ".0";
        else if (0 < n && n <= 15) body = digits[..n] + "." + digits[n..];
        else if (-4 < n && n <= 0) body = "0." + new string('0', -n) + digits;
        else
        {
            int e = n - 1;
            string m = k == 1 ? digits : digits[0] + "." + digits[1..];
            string es = Math.Abs(e).ToString(CultureInfo.InvariantCulture);
            if (es.Length < 2) es = "0" + es;
            body = m + "e" + (e < 0 ? "-" : "+") + es;
        }
        return (d < 0 ? "-" : "") + body;
    }

    /// <summary>FormatValueAsPython.</summary>
    public static string FormatValueAsPython(JsonNode? value)
    {
        switch (value)
        {
            case null:
                return "None";
            case JsonObject o:
                if (o["type"] is JsonValue t && t.TryGetValue(out string? typeName))
                {
                    var kwargs = (JsonObject)o.DeepClone();
                    kwargs.Remove("type");
                    return FormatObjectAsPythonInstance(typeName, kwargs);
                }
                return FormatObjectAsPythonDict(o);
            case JsonArray a:
            {
                var sb = new StringBuilder("[");
                for (int i = 0; i < a.Count; i++)
                {
                    sb.Append(FormatValueAsPython(a[i]));
                    if (i + 1 < a.Count) sb.Append(", ");
                }
                return sb.Append(']').ToString();
            }
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.String: return "\"" + v.GetValue<string>() + "\"";
                    case JsonValueKind.Number: return DumpNumber(v);
                    case JsonValueKind.True: return "True";
                    case JsonValueKind.False: return "False";
                    case JsonValueKind.Null: return "None";
                }
                break;
        }
        throw LiteRtLmException.InvalidArgument("Value is not a supported type.");
    }

    private static string FormatObjectAsPythonDict(JsonObject o)
    {
        var sb = new StringBuilder("{");
        int count = 0;
        foreach (var (k, v) in o)
        {
            sb.Append('"').Append(k).Append("\": ").Append(FormatValueAsPython(v));
            if (++count < o.Count) sb.Append(", ");
        }
        return sb.Append('}').ToString();
    }

    private static string FormatObjectAsPythonInstance(string name, JsonObject o)
    {
        var sb = new StringBuilder(name).Append('(');
        int count = 0;
        foreach (var (k, v) in o)
        {
            sb.Append(k).Append('=').Append(FormatValueAsPython(v));
            if (++count < o.Count) sb.Append(", ");
        }
        return sb.Append(')').ToString();
    }

    private static string? StringOf(JsonNode? n) => n is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    private static string FormatParameterType(JsonNode? schema, bool isRequired)
    {
        var sb = new StringBuilder();
        string type = StringOf(schema?["type"]) ?? "";
        switch (type)
        {
            case "boolean": sb.Append("bool"); break;
            case "integer": sb.Append("int"); break;
            case "number": sb.Append("float"); break;
            case "string": sb.Append("str"); break;
            case "array":
                if (schema?["items"] is JsonObject items) sb.Append("list[").Append(FormatParameterType(items, true)).Append(']');
                else sb.Append("list[Any]");
                break;
            case "object": sb.Append("dict"); break;
            default: sb.Append("Any"); break;
        }
        if (!isRequired) sb.Append(" | None = None");
        return sb.ToString();
    }

    private static string GenerateDocstring(JsonObject tool)
    {
        var sb = new StringBuilder();
        if (tool.ContainsKey("description")) sb.Append(StringOf(tool["description"])).Append('\n');
        if (tool["parameters"] is JsonObject p && p["properties"] is JsonObject props)
        {
            sb.Append("\n  Args:\n");
            foreach (var (key, value) in props)
            {
                sb.Append("    ").Append(key);
                if (value is JsonObject vo && vo.ContainsKey("description")) sb.Append(": ").Append(StringOf(vo["description"])).Append('\n');
            }
        }
        return sb.ToString();
    }

    /// <summary>FormatToolAsPython: a tool declaration as a Python function signature with a docstring.</summary>
    public static string FormatToolAsPython(JsonNode? tool)
    {
        if (tool is not JsonObject t) throw LiteRtLmException.InvalidArgument($"Tool must be a JSON object but got: {TypeName(tool)}");
        var function = t.ContainsKey("function") ? t["function"] as JsonObject ?? new JsonObject() : t;
        if (!function.ContainsKey("name")) throw LiteRtLmException.InvalidArgument("Tool name is required.");
        var sb = new StringBuilder("def ").Append(StringOf(function["name"])).Append('(');
        if (function["parameters"] is JsonObject parameters && parameters["properties"] is JsonObject properties)
        {
            sb.Append('\n');
            var required = new HashSet<string>(StringComparer.Ordinal);
            if (parameters["required"] is JsonArray req)
                foreach (var r in req) if (StringOf(r) is string rs) required.Add(rs);
            int count = 0;
            foreach (var (key, value) in properties)
            {
                sb.Append("    ").Append(key).Append(": ").Append(FormatParameterType(value, required.Contains(key))).Append(',');
                if (++count < properties.Count) sb.Append('\n');
            }
            sb.Append('\n');
        }
        sb.Append(") -> dict:\n");
        string doc = GenerateDocstring(function);
        if (doc.Length > 0) sb.Append("  \"\"\"").Append(doc).Append("  \"\"\"\n");
        return sb.ToString();
    }

    private static string TypeName(JsonNode? n) => n switch
    {
        null => "null",
        JsonArray => "array",
        JsonObject => "object",
        JsonValue v => v.GetValueKind() switch
        {
            JsonValueKind.String => "string",
            JsonValueKind.Number => "number",
            JsonValueKind.True or JsonValueKind.False => "boolean",
            _ => "null",
        },
        _ => "null",
    };

    /// <summary>FormatToolCalls: tool calls for a chat template, with each argument value formatted.</summary>
    public static JsonArray FormatToolCalls(JsonNode? toolCalls, Func<JsonNode?, string> formatValue)
    {
        if (toolCalls is not JsonArray arr) throw LiteRtLmException.InvalidArgument("Tool calls must be an array.");
        var formatted = new JsonArray();
        foreach (var tc in arr)
        {
            if (tc is not JsonObject call || !call.ContainsKey("function")) continue;
            if (call["function"] is not JsonObject function || !function.ContainsKey("name")) continue;
            var fn = new JsonObject { ["name"] = function["name"]?.DeepClone() };
            var input = new JsonObject { ["type"] = "function", ["function"] = fn };
            if (function.ContainsKey("arguments"))
            {
                if (function["arguments"] is JsonObject args)
                {
                    var outArgs = new JsonObject();
                    foreach (var (k, v) in args) outArgs[k] = formatValue(v);
                    // nlohmann creates the "arguments" object on the first assignment only.
                    if (args.Count > 0) fn["arguments"] = outArgs;
                }
                else fn["arguments"] = function["arguments"]?.DeepClone();
            }
            formatted.Add(input);
        }
        return formatted;
    }

    /// <summary>FormatToolsArray.</summary>
    public static JsonArray FormatToolsArray(JsonNode? tools, Func<JsonNode?, string> formatTool)
    {
        if (tools is not JsonArray arr) throw LiteRtLmException.InvalidArgument("Tools must be an array.");
        var formatted = new JsonArray();
        foreach (var t in arr) formatted.Add(formatTool(t));
        return formatted;
    }
}

/// <summary>Port of runtime/components/tool_use/fc_tool_format_utils.cc (FunctionGemma / Gemma 4 "fc" syntax).</summary>
public static class FcToolFormat
{
    public const string DefaultEscapeTag = "<escape>";

    internal static string TypeName(JsonNode? n) => n switch
    {
        null => "null",
        JsonArray => "array",
        JsonObject => "object",
        JsonValue v => v.GetValueKind() switch
        {
            JsonValueKind.String => "string",
            JsonValueKind.Number => "number",
            JsonValueKind.True or JsonValueKind.False => "boolean",
            _ => "null",
        },
        _ => "null",
    };

    public static string FormatValueAsFc(JsonNode? value, string escapeTag = DefaultEscapeTag)
    {
        switch (value)
        {
            case null: return "null";
            case JsonObject o: return FormatObjectAsFc(o, escapeTag);
            case JsonArray a:
            {
                var sb = new StringBuilder("[");
                for (int i = 0; i < a.Count; i++)
                {
                    sb.Append(FormatValueAsFc(a[i], escapeTag));
                    if (i + 1 < a.Count) sb.Append(',');
                }
                return sb.Append(']').ToString();
            }
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.Null: return "null";
                    case JsonValueKind.String: return escapeTag + v.GetValue<string>() + escapeTag;
                    case JsonValueKind.Number: return PythonToolFormat.DumpNumber(v);
                    case JsonValueKind.True: return "true";
                    case JsonValueKind.False: return "false";
                }
                break;
        }
        throw LiteRtLmException.InvalidArgument("Value is not a supported type. Supported types are null, string, number, boolean, object, array. Got: " + TypeName(value));
    }

    private static string FormatObjectAsFc(JsonObject o, string escapeTag)
    {
        var sb = new StringBuilder("{");
        int count = 0;
        foreach (var (k, v) in o)
        {
            sb.Append(k).Append(':').Append(FormatValueAsFc(v, escapeTag));
            if (++count < o.Count) sb.Append(',');
        }
        return sb.Append('}').ToString();
    }

    private static readonly HashSet<string> SchemaTypes = ["string", "number", "integer", "object", "array", "boolean", "null"];

    private static JsonNode? UppercaseTypes(JsonNode? node)
    {
        switch (node)
        {
            case JsonObject o:
            {
                var r = new JsonObject();
                foreach (var (k, v) in o)
                {
                    if (k == "type" && v is JsonValue tv && tv.TryGetValue(out string? ts) && SchemaTypes.Contains(ts))
                        r[k] = ts.ToUpperInvariant();
                    else r[k] = v is JsonObject or JsonArray ? UppercaseTypes(v) : v?.DeepClone();
                }
                return r;
            }
            case JsonArray a:
                return new JsonArray(a.Select(e => e is JsonObject or JsonArray ? UppercaseTypes(e) : e?.DeepClone()).ToArray());
            default:
                return node?.DeepClone();
        }
    }

    /// <summary>FormatToolAsFc: "declaration:NAME{...}".</summary>
    public static string FormatToolAsFc(JsonNode? tool, string escapeTag = DefaultEscapeTag)
    {
        if (tool is not JsonObject t) throw LiteRtLmException.InvalidArgument("Tool must be a JSON object. Got: " + TypeName(tool));
        JsonNode? fnNode = t.ContainsKey("function") ? t["function"] : t;
        if (fnNode is not JsonObject function || function["name"] is not JsonValue nv || !nv.TryGetValue(out string? name))
            throw LiteRtLmException.InvalidArgument("Tool name is required and must be a string.");
        var fields = (JsonObject)UppercaseTypes(function)!;
        fields.Remove("name");
        return "declaration:" + name + FormatObjectAsFc(fields, escapeTag);
    }
}
