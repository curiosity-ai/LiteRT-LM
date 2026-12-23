// Port note: serde_json behaviour needed by llguidance over System.Text.Json.Nodes: parsing (one value, or a value
// prefix like serde_json's StreamDeserializer), number classification (serde_json's u64 / i64 / f64 variants),
// compact serialization with serde_json's escaping and ryu float formatting, Value equality and Debug output.

using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LiteRT.LM.LLGuidance.Json;

public enum JsonNumKind { U64, I64, F64 }

public readonly struct JsonNum
{
    public readonly JsonNumKind Kind;
    public readonly ulong U;
    public readonly long I;
    public readonly double F;

    public JsonNum(JsonNumKind kind, ulong u, long i, double f)
    {
        Kind = kind;
        U = u;
        I = i;
        F = f;
    }

    public double AsF64 => Kind switch { JsonNumKind.U64 => U, JsonNumKind.I64 => I, _ => F };

    public ulong? AsU64 => Kind switch
    {
        JsonNumKind.U64 => U,
        JsonNumKind.I64 => I >= 0 ? (ulong)I : null,
        _ => null,
    };

    public long? AsI64 => Kind switch
    {
        JsonNumKind.U64 => U <= long.MaxValue ? (long)U : null,
        JsonNumKind.I64 => I,
        _ => null,
    };

    public bool IsF64 => Kind == JsonNumKind.F64;

    public static JsonNum FromU64(ulong u) => new(JsonNumKind.U64, u, 0, 0);
    public static JsonNum FromI64(long i) => i >= 0 ? FromU64((ulong)i) : new(JsonNumKind.I64, 0, i, 0);
    public static JsonNum FromF64(double f) => new(JsonNumKind.F64, 0, 0, f);

    public override string ToString() => Kind switch
    {
        JsonNumKind.U64 => U.ToString(CultureInfo.InvariantCulture),
        JsonNumKind.I64 => I.ToString(CultureInfo.InvariantCulture),
        _ => JsonUtil.FormatF64(F),
    };

    public bool SerdeEquals(JsonNum o) => Kind == o.Kind && Kind switch
    {
        JsonNumKind.U64 => U == o.U,
        JsonNumKind.I64 => I == o.I,
        _ => F.Equals(o.F) || F == o.F,
    };
}

public static class JsonUtil
{
    private static readonly JsonDocumentOptions DocOptions = new() { AllowTrailingCommas = false, CommentHandling = JsonCommentHandling.Disallow, MaxDepth = 10000 };

    /// <summary>serde_json::from_str::&lt;Value&gt;.</summary>
    public static JsonNode? Parse(string s) => SerdeJson.FromStr(s);

    /// <summary>Parse one JSON value at the start of <paramref name="data"/>; returns it and the number of bytes read.</summary>
    public static (JsonNode? Value, int BytesRead) ParsePrefix(ReadOnlySpan<byte> data) => SerdeJson.ParsePrefix(data);

    public static bool IsNull(JsonNode? n) => n is null || (n is JsonValue v && v.GetValueKind() == JsonValueKind.Null);

    public static string? AsStr(JsonNode? n) => n is JsonValue v && v.GetValueKind() == JsonValueKind.String ? v.GetValue<string>() : null;

    public static bool? AsBool(JsonNode? n) =>
        n is JsonValue v ? v.GetValueKind() switch { JsonValueKind.True => true, JsonValueKind.False => false, _ => null } : null;

    public static bool IsNumber(JsonNode? n) => n is JsonValue v && v.GetValueKind() == JsonValueKind.Number;

    /// <summary>serde_json number of a JSON value (null if not a number).</summary>
    public static JsonNum? AsNumber(JsonNode? n)
    {
        if (n is not JsonValue v || v.GetValueKind() != JsonValueKind.Number) return null;
        if (v.TryGetValue<JsonElement>(out var el)) return ParseNumberText(el.GetRawText());
        // values created in code
        if (v.TryGetValue<ulong>(out var u)) return JsonNum.FromU64(u);
        if (v.TryGetValue<long>(out var l)) return JsonNum.FromI64(l);
        if (v.TryGetValue<int>(out var i)) return JsonNum.FromI64(i);
        if (v.TryGetValue<uint>(out var ui)) return JsonNum.FromU64(ui);
        if (v.TryGetValue<double>(out var d)) return JsonNum.FromF64(d);
        if (v.TryGetValue<float>(out var f)) return JsonNum.FromF64(f);
        if (v.TryGetValue<decimal>(out var m)) return JsonNum.FromF64((double)m);
        return ParseNumberText(v.ToJsonString());
    }

    /// <summary>Classify a JSON number literal like serde_json (without arbitrary_precision).</summary>
    public static JsonNum ParseNumberText(string s)
    {
        var isInt = s.IndexOfAny(['.', 'e', 'E']) < 0;
        if (isInt)
        {
            if (s.StartsWith('-'))
            {
                if (long.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var l))
                {
                    // serde_json parses "-0" as the float -0.0
                    if (l == 0) return JsonNum.FromF64(-0.0);
                    return JsonNum.FromI64(l);
                }
            }
            else if (ulong.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out var u))
            {
                return JsonNum.FromU64(u);
            }
        }
        return JsonNum.FromF64(double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture));
    }

    public static ulong? AsU64(JsonNode? n) => AsNumber(n)?.AsU64;
    public static long? AsI64(JsonNode? n) => AsNumber(n)?.AsI64;
    public static double? AsF64(JsonNode? n) => AsNumber(n)?.AsF64;

    public static JsonNode? NumToNode(JsonNum n) => n.Kind switch
    {
        JsonNumKind.U64 => JsonValue.Create(n.U),
        JsonNumKind.I64 => JsonValue.Create(n.I),
        _ => JsonValue.Create(n.F),
    };

    /// <summary>serde's description of an unexpected value ("invalid type: {this}, expected ...").</summary>
    public static string SerdeTypeName(JsonNode? n)
    {
        switch (n)
        {
            case null: return "null";
            case JsonObject: return "map";
            case JsonArray: return "sequence";
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.Null: return "null";
                    case JsonValueKind.True: return "boolean `true`";
                    case JsonValueKind.False: return "boolean `false`";
                    case JsonValueKind.String: return $"string {RustFmt.DebugStr(v.GetValue<string>())}";
                    case JsonValueKind.Number:
                    {
                        var num = AsNumber(v)!.Value;
                        return num.Kind switch
                        {
                            JsonNumKind.U64 => $"integer `{num.U}`",
                            JsonNumKind.I64 => $"integer `{num.I}`",
                            _ => $"floating point `{RustFmt.F64Debug(num.F)}`",
                        };
                    }
                }
                break;
        }
        return "value";
    }

    /// <summary>Rust <c>{:?}</c> of a serde_json::Value.</summary>
    public static string DebugValue(JsonNode? n)
    {
        switch (n)
        {
            case null: return "Null";
            case JsonObject o:
                return "Object {" + string.Join(", ", o.Select(kv => $"{RustFmt.DebugStr(kv.Key)}: {DebugValue(kv.Value)}")) + "}";
            case JsonArray a:
                return "Array [" + string.Join(", ", a.Select(DebugValue)) + "]";
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.Null: return "Null";
                    case JsonValueKind.True: return "Bool(true)";
                    case JsonValueKind.False: return "Bool(false)";
                    case JsonValueKind.String: return $"String({RustFmt.DebugStr(v.GetValue<string>())})";
                    case JsonValueKind.Number:
                    {
                        var num = AsNumber(v)!.Value;
                        return num.Kind == JsonNumKind.F64 ? $"Number({RustFmt.F64Debug(num.F)})" : $"Number({num})";
                    }
                }
                break;
        }
        return "?";
    }

    /// <summary>serde_json::Value equality (numbers compare by variant: 1 != 1.0).</summary>
    public static bool ValueEquals(JsonNode? a, JsonNode? b)
    {
        if (IsNull(a) || IsNull(b)) return IsNull(a) && IsNull(b);
        switch (a)
        {
            case JsonObject oa:
            {
                if (b is not JsonObject ob || oa.Count != ob.Count) return false;
                foreach (var (k, v) in oa)
                {
                    if (!ob.TryGetPropertyValue(k, out var v2) || !ValueEquals(v, v2)) return false;
                }
                return true;
            }
            case JsonArray aa:
            {
                if (b is not JsonArray ab || aa.Count != ab.Count) return false;
                for (var i = 0; i < aa.Count; i++)
                {
                    if (!ValueEquals(aa[i], ab[i])) return false;
                }
                return true;
            }
            case JsonValue va:
            {
                if (b is not JsonValue vb) return false;
                var ka = va.GetValueKind();
                var kb = vb.GetValueKind();
                if (ka != kb) return false;
                return ka switch
                {
                    JsonValueKind.String => va.GetValue<string>() == vb.GetValue<string>(),
                    JsonValueKind.Number => AsNumber(va)!.Value.SerdeEquals(AsNumber(vb)!.Value),
                    _ => true,
                };
            }
        }
        return false;
    }

    /// <summary>serde_json::to_string (compact).</summary>
    public static string ToJsonString(JsonNode? n)
    {
        var sb = new StringBuilder();
        Write(sb, n, null, 0);
        return sb.ToString();
    }

    /// <summary>serde_json::to_string_pretty (two-space indentation).</summary>
    public static string ToJsonStringPretty(JsonNode? n)
    {
        var sb = new StringBuilder();
        Write(sb, n, "  ", 0);
        return sb.ToString();
    }

    private static void Write(StringBuilder sb, JsonNode? n, string? indent, int level)
    {
        switch (n)
        {
            case null:
                sb.Append("null");
                return;
            case JsonObject o:
            {
                if (o.Count == 0)
                {
                    sb.Append("{}");
                    return;
                }
                sb.Append('{');
                var first = true;
                foreach (var (k, v) in o)
                {
                    if (!first) sb.Append(',');
                    first = false;
                    NewLine(sb, indent, level + 1);
                    WriteString(sb, k);
                    sb.Append(indent != null ? ": " : ":");
                    Write(sb, v, indent, level + 1);
                }
                NewLine(sb, indent, level);
                sb.Append('}');
                return;
            }
            case JsonArray a:
            {
                if (a.Count == 0)
                {
                    sb.Append("[]");
                    return;
                }
                sb.Append('[');
                for (var i = 0; i < a.Count; i++)
                {
                    if (i > 0) sb.Append(',');
                    NewLine(sb, indent, level + 1);
                    Write(sb, a[i], indent, level + 1);
                }
                NewLine(sb, indent, level);
                sb.Append(']');
                return;
            }
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.Null: sb.Append("null"); return;
                    case JsonValueKind.True: sb.Append("true"); return;
                    case JsonValueKind.False: sb.Append("false"); return;
                    case JsonValueKind.String: WriteString(sb, v.GetValue<string>()); return;
                    case JsonValueKind.Number: sb.Append(AsNumber(v)!.Value.ToString()); return;
                }
                break;
        }
        sb.Append("null");
    }

    private static void NewLine(StringBuilder sb, string? indent, int level)
    {
        if (indent == null) return;
        sb.Append('\n');
        for (var i = 0; i < level; i++) sb.Append(indent);
    }

    /// <summary>serde_json string escaping: ", \, \b \f \n \r \t, other control chars as \u00XX; everything else raw.</summary>
    public static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (var c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20) sb.Append("\\u00").Append(((int)c).ToString("x2"));
                    else sb.Append(c);
                    break;
            }
        }
        sb.Append('"');
    }

    public static string QuoteString(string s)
    {
        var sb = new StringBuilder();
        WriteString(sb, s);
        return sb.ToString();
    }

    /// <summary>serde_json's f64 formatting (ryu's format_finite; non-finite values become null).</summary>
    public static string FormatF64(double f)
    {
        if (!double.IsFinite(f)) return "null";
        if (f == 0) return double.IsNegative(f) ? "-0.0" : "0.0";
        var r = f.ToString("R", CultureInfo.InvariantCulture);
        var neg = r.StartsWith('-');
        if (neg) r = r[1..];
        // decompose into digits and exponent: value = 0.d1d2... * 10^kk  (kk = position of the decimal point)
        var exp = 0;
        var e = r.IndexOfAny(['E', 'e']);
        if (e >= 0)
        {
            exp = int.Parse(r[(e + 1)..], CultureInfo.InvariantCulture);
            r = r[..e];
        }
        var dot = r.IndexOf('.');
        var digits = dot >= 0 ? r.Remove(dot, 1) : r;
        var intLen = dot >= 0 ? dot : r.Length;
        var lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0') lead++;
        digits = digits[lead..];
        var kk = intLen - lead + exp;
        digits = digits.TrimEnd('0');
        if (digits.Length == 0) digits = "0";
        var length = digits.Length;
        var sb = new StringBuilder();
        if (neg) sb.Append('-');
        if (length <= kk && kk <= 16)
        {
            // 1234e7 -> 12340000000.0
            sb.Append(digits).Append('0', kk - length).Append(".0");
        }
        else if (0 < kk && kk <= 16)
        {
            // 1234e-2 -> 12.34
            sb.Append(digits, 0, kk).Append('.').Append(digits, kk, length - kk);
        }
        else if (-5 < kk && kk <= 0)
        {
            // 1234e-6 -> 0.001234
            sb.Append("0.").Append('0', -kk).Append(digits);
        }
        else if (length == 1)
        {
            // 1e30
            sb.Append(digits).Append('e').Append(kk - 1);
        }
        else
        {
            // 1234e30 -> 1.234e33
            sb.Append(digits[0]).Append('.').Append(digits, 1, length - 1).Append('e').Append(kk - 1);
        }
        return sb.ToString();
    }
}
