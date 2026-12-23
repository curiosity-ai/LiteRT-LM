// minijinja 3.1.0's built-in JSON serializer (src/json.rs): used by JSON auto escaping (`{% autoescape 'json' %}`,
// `.json` / `.js` / `.yaml` template names) and the escape filter in JSON mode. (LiteRT-LM's environment replaces the
// tojson filter with its serde_json version, JinjaBuiltins.ToJson.)
using System.Globalization;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

/// <summary>JsonStyle: Compact (`[1,2]`), Spaced (`[1, 2]`) or Pretty (one item per line, indented).</summary>
internal enum JinjaJsonStyle { Compact, Spaced, Pretty }

internal static class JinjaJson
{
    /// <summary>json::to_json. With <paramref name="htmlSafe"/>, `&lt;`, `&gt;`, `&amp;` and `'` are escaped in strings.</summary>
    public static string ToJson(JinjaValue value, JinjaJsonStyle style, bool htmlSafe, int indent = 2)
    {
        var w = new Writer(style, htmlSafe, indent);
        w.WriteValue(value);
        return w.Out.ToString();
    }

    private sealed class Writer(JinjaJsonStyle style, bool htmlSafe, int indent)
    {
        public readonly StringBuilder Out = new();
        private int _depth;

        public void WriteValue(JinjaValue value)
        {
            switch (value.Tag)
            {
                case JinjaTag.None:
                case JinjaTag.Undefined:
                    Out.Append("null");
                    break;
                case JinjaTag.Bool:
                    Out.Append(value.BoolValue ? "true" : "false");
                    break;
                case JinjaTag.Int:
                    Out.Append(value.IntValue.ToString(CultureInfo.InvariantCulture));
                    break;
                case JinjaTag.Float:
                    // format_finite_f64 (zmij's layout); non-finite floats are null.
                    Out.Append(double.IsFinite(value.FloatValue) ? FloatFormat.Ryu(value.FloatValue) : "null");
                    break;
                case JinjaTag.String:
                    WriteStr(value.StringValue!);
                    break;
                case JinjaTag.Callable:
                    // ObjectRepr::Plain objects serialize as their string form.
                    WriteStr(value.Display());
                    break;
                case JinjaTag.List:
                {
                    BeginContainer('[');
                    bool empty = true;
                    foreach (var item in value.List!)
                    {
                        BeginItem(empty);
                        empty = false;
                        WriteValue(item);
                    }
                    EndContainer(']', empty);
                    break;
                }
                default:
                {
                    BeginContainer('{');
                    bool empty = true;
                    foreach (var key in value.Iterate())
                    {
                        BeginItem(empty);
                        empty = false;
                        WriteKey(key);
                        Out.Append(style == JinjaJsonStyle.Compact ? ":" : ": ");
                        WriteValue(value.GetItemOpt(key) ?? JinjaValue.Undefined);
                    }
                    EndContainer('}', empty);
                    break;
                }
            }
        }

        /// <summary>Keys must be strings: numbers and booleans are converted into strings.</summary>
        private void WriteKey(JinjaValue key)
        {
            switch (key.Tag)
            {
                case JinjaTag.String:
                    WriteStr(key.StringValue!);
                    break;
                case JinjaTag.Callable:
                    WriteStr(key.Display());
                    break;
                case JinjaTag.Bool:
                case JinjaTag.Int:
                    Out.Append('"');
                    WriteValue(key);
                    Out.Append('"');
                    break;
                case JinjaTag.Float when double.IsFinite(key.FloatValue):
                    Out.Append('"').Append(FloatFormat.Ryu(key.FloatValue)).Append('"');
                    break;
                default:
                    throw new JinjaException("could not serialize to value", $"cannot use value of type {JinjaValue.KindName(key.Kind)} as JSON key");
            }
        }

        private void BeginContainer(char open)
        {
            _depth++;
            Out.Append(open);
        }

        private void BeginItem(bool first)
        {
            switch (style)
            {
                case JinjaJsonStyle.Compact:
                    if (!first) Out.Append(',');
                    break;
                case JinjaJsonStyle.Spaced:
                    if (!first) Out.Append(", ");
                    break;
                default:
                    Out.Append(first ? "\n" : ",\n");
                    Out.Append(' ', indent * _depth);
                    break;
            }
        }

        private void EndContainer(char close, bool empty)
        {
            _depth--;
            if (style == JinjaJsonStyle.Pretty && !empty)
            {
                Out.Append('\n');
                Out.Append(' ', indent * _depth);
            }
            Out.Append(close);
        }

        /// <summary>write_escaped_str.</summary>
        private void WriteStr(string s)
        {
            Out.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': Out.Append("\\\""); break;
                    case '\\': Out.Append("\\\\"); break;
                    case '\b': Out.Append("\\b"); break;
                    case '\f': Out.Append("\\f"); break;
                    case '\n': Out.Append("\\n"); break;
                    case '\r': Out.Append("\\r"); break;
                    case '\t': Out.Append("\\t"); break;
                    default:
                        if (c < 0x20 || (htmlSafe && c is '<' or '>' or '&' or '\''))
                            Out.Append("\\u00").Append(((int)c).ToString("x2", CultureInfo.InvariantCulture));
                        else Out.Append(c);
                        break;
                }
            }
            Out.Append('"');
        }
    }
}
