// Port of the parts of Python protobuf's google/protobuf/text_format.py (and text_encoding.py) that the LiteRT-LM
// builder and peek tool use: text_format.MessageToString (default options: field-number order, map entries sorted
// by key, as_utf8, google.protobuf.Any expanded when its type is known) and text_format.Parse.
// Port note: Google.Protobuf for C# has no text format, so this works on the reflection descriptors of the generated
// messages. Floats print like Python's str(ToShortestFloat(value)) and doubles like Python's repr.
using System.Collections;
using System.Globalization;
using System.Text;
using Google.Protobuf;
using Google.Protobuf.Reflection;
using Google.Protobuf.WellKnownTypes;

namespace LiteRT.LM.Builder;

/// <summary>A text format parse error (Python's <c>text_format.ParseError</c>).</summary>
public sealed class TextFormatParseException(string message) : FormatException(message);

/// <summary>Port of Python's <c>text_format.MessageToString</c> / <c>text_format.Parse</c>.</summary>
public static class TextFormat
{
    private const string AnyFullTypeName = "google.protobuf.Any";

    /// <summary>The message types <c>google.protobuf.Any</c> values are expanded with (Python resolves them in the
    /// default descriptor pool, which holds every imported _pb2 module): the LiteRT-LM protos and the well-known
    /// types.</summary>
    public static TypeRegistry DefaultRegistry { get; } = BuildDefaultRegistry();

    private static TypeRegistry BuildDefaultRegistry()
    {
        var files = new List<FileDescriptor>();
        foreach (var type in typeof(Litert.Lm.Proto.LlmMetadata).Assembly.GetTypes())
        {
            if (!type.Name.EndsWith("Reflection", StringComparison.Ordinal) || type.Namespace != "Litert.Lm.Proto") continue;
            if (type.GetProperty("Descriptor")?.GetValue(null) is FileDescriptor fd) files.Add(fd);
        }
        files.Add(AnyReflection.Descriptor);
        files.Add(StructReflection.Descriptor);
        files.Add(WrappersReflection.Descriptor);
        files.Add(TimestampReflection.Descriptor);
        files.Add(DurationReflection.Descriptor);
        return TypeRegistry.FromFiles(files);
    }

    // ---------------------------------------------------------------- printer

    /// <summary>Port of <c>text_format.MessageToString(message)</c>.</summary>
    public static string MessageToString(IMessage message, TypeRegistry? registry = null)
    {
        var sb = new StringBuilder();
        new Printer(sb, registry ?? DefaultRegistry).PrintMessage(message, 0);
        return sb.ToString();
    }

    private sealed class Printer(StringBuilder output, TypeRegistry registry)
    {
        public void PrintMessage(IMessage message, int indent)
        {
            if (message.Descriptor.FullName == AnyFullTypeName && TryPrintAsAnyMessage((Any)message, indent)) return;
            foreach (var field in message.Descriptor.Fields.InFieldNumberOrder())
            {
                object? value = field.Accessor.GetValue(message);
                if (field.IsMap)
                {
                    var dict = (IDictionary)value!;
                    if (dict.Count == 0) continue;
                    var keyField = field.MessageType.FindFieldByNumber(1);
                    var valueField = field.MessageType.FindFieldByNumber(2);
                    foreach (var key in dict.Keys.Cast<object>().OrderBy(k => k, MapKeyComparer.Instance))
                    {
                        PrintFieldName(field, indent);
                        output.Append(" {\n");
                        PrintField(keyField, key, indent + 2);
                        PrintField(valueField, dict[key]!, indent + 2);
                        output.Append(' ', indent).Append("}\n");
                    }
                }
                else if (field.IsRepeated)
                {
                    foreach (var element in (IList)value!) PrintField(field, element!, indent);
                }
                else if (IsSet(field, message, value))
                {
                    PrintField(field, value!, indent);
                }
            }
        }

        private bool TryPrintAsAnyMessage(Any any, int indent)
        {
            if (!any.TypeUrl.Contains('/')) return false;
            var descriptor = registry.Find(Any.GetTypeName(any.TypeUrl));
            if (descriptor == null) return false;
            var packed = descriptor.Parser.ParseFrom(any.Value);
            output.Append(' ', indent).Append('[').Append(any.TypeUrl).Append("] ");
            PrintMessageFieldValue(packed, indent);
            output.Append('\n');
            return true;
        }

        private void PrintFieldName(FieldDescriptor field, int indent)
        {
            output.Append(' ', indent).Append(field.Name);
            if (field.FieldType is not (FieldType.Message or FieldType.Group)) output.Append(':');
        }

        private void PrintField(FieldDescriptor field, object value, int indent)
        {
            PrintFieldName(field, indent);
            output.Append(' ');
            PrintFieldValue(field, value, indent);
            output.Append('\n');
        }

        private void PrintMessageFieldValue(IMessage value, int indent)
        {
            output.Append("{\n");
            PrintMessage(value, indent + 2);
            output.Append(' ', indent).Append('}');
        }

        private void PrintFieldValue(FieldDescriptor field, object value, int indent)
        {
            switch (field.FieldType)
            {
                case FieldType.Message:
                case FieldType.Group:
                    PrintMessageFieldValue((IMessage)value, indent);
                    break;
                case FieldType.Enum:
                    int number = Convert.ToInt32(value, CultureInfo.InvariantCulture);
                    output.Append(field.EnumType.FindValueByNumber(number)?.Name ?? number.ToString(CultureInfo.InvariantCulture));
                    break;
                case FieldType.String:
                    output.Append('"').Append(CEscapeString((string)value)).Append('"');
                    break;
                case FieldType.Bytes:
                    output.Append('"').Append(CEscapeBytes(((ByteString)value).Span)).Append('"');
                    break;
                case FieldType.Bool:
                    output.Append((bool)value ? "true" : "false");
                    break;
                case FieldType.Float:
                    output.Append(FormatFloat((float)value));
                    break;
                case FieldType.Double:
                    output.Append(PythonFloatRepr((double)value));
                    break;
                default:
                    output.Append(Convert.ToString(value, CultureInfo.InvariantCulture));
                    break;
            }
        }
    }

    // Python's message.ListFields(): fields with presence that are set, and other singular fields that differ from
    // their default.
    private static bool IsSet(FieldDescriptor field, IMessage message, object? value)
    {
        if (field.HasPresence) return field.Accessor.HasValue(message);
        return value switch
        {
            null => false,
            string s => s.Length > 0,
            ByteString b => b.Length > 0,
            bool b => b,
            float f => f != 0 || float.IsNegative(f),
            double d => d != 0 || double.IsNegative(d),
            System.Enum e => Convert.ToInt64(e, CultureInfo.InvariantCulture) != 0,
            IMessage => true,
            _ => Convert.ToDecimal(value, CultureInfo.InvariantCulture) != 0,
        };
    }

    private sealed class MapKeyComparer : IComparer<object>
    {
        public static readonly MapKeyComparer Instance = new();

        public int Compare(object? x, object? y) => (x, y) switch
        {
            (string a, string b) => string.CompareOrdinal(a, b),
            (bool a, bool b) => a.CompareTo(b),
            (ulong a, ulong b) => a.CompareTo(b),
            _ => Convert.ToInt64(x, CultureInfo.InvariantCulture).CompareTo(Convert.ToInt64(y, CultureInfo.InvariantCulture)),
        };
    }

    // text_encoding._str_escapes: ASCII escapes; non-ASCII characters stay as they are (as_utf8).
    private static string CEscapeString(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (char c in s)
        {
            if (c >= 128) sb.Append(c);
            else AppendAsciiEscape(sb, c);
        }
        return sb.ToString();
    }

    // text_encoding._byte_escapes: bytes fields are always escaped byte by byte.
    private static string CEscapeBytes(ReadOnlySpan<byte> bytes)
    {
        var sb = new StringBuilder(bytes.Length);
        foreach (byte b in bytes)
        {
            if (b >= 128) sb.Append('\\').Append(Convert.ToString(b, 8).PadLeft(3, '0'));
            else AppendAsciiEscape(sb, (char)b);
        }
        return sb.ToString();
    }

    private static void AppendAsciiEscape(StringBuilder sb, char c)
    {
        switch (c)
        {
            case '\t': sb.Append("\\t"); break;
            case '\n': sb.Append("\\n"); break;
            case '\r': sb.Append("\\r"); break;
            case '"': sb.Append("\\\""); break;
            case '\'': sb.Append("\\'"); break;
            case '\\': sb.Append("\\\\"); break;
            default:
                if (c >= 32 && c < 127) sb.Append(c);
                else sb.Append('\\').Append(Convert.ToString(c, 8).PadLeft(3, '0'));
                break;
        }
    }

    /// <summary>A float field as Python prints it: <c>str(type_checkers.ToShortestFloat(value))</c> (<c>nan</c> for
    /// NaN).</summary>
    public static string FormatFloat(float value)
    {
        if (float.IsNaN(value)) return "nan";
        if (float.IsInfinity(value)) return value > 0 ? "inf" : "-inf";
        // All 4 byte floats have between 6 and 9 significant digits.
        int precision = 6;
        double rounded = RoundToSignificantDigits(value, precision);
        while ((float)rounded != value)
        {
            precision++;
            rounded = RoundToSignificantDigits(value, precision);
        }
        return PythonFloatRepr(rounded);
    }

    // float('{0:.{p}g}'.format(value)).
    private static double RoundToSignificantDigits(double value, int digits) =>
        double.Parse(value.ToString("E" + (digits - 1).ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture),
            CultureInfo.InvariantCulture);

    /// <summary>Python's <c>repr(float)</c>: the shortest round-trip digits, in fixed notation when the decimal
    /// exponent is in (-4, 16], else in scientific notation (<c>1e-05</c>, <c>1.5e+16</c>).</summary>
    public static string PythonFloatRepr(double value)
    {
        if (double.IsNaN(value)) return "nan";
        if (double.IsInfinity(value)) return value > 0 ? "inf" : "-inf";
        string r = value.ToString("R", CultureInfo.InvariantCulture);
        bool negative = r.StartsWith('-');
        if (negative) r = r[1..];
        // Digits and decimal point position of the shortest representation.
        int exp = 0;
        int e = r.IndexOfAny(['E', 'e']);
        if (e >= 0)
        {
            exp = int.Parse(r[(e + 1)..], CultureInfo.InvariantCulture);
            r = r[..e];
        }
        int dot = r.IndexOf('.');
        string digits = dot >= 0 ? r.Remove(dot, 1) : r;
        int decpt = (dot >= 0 ? dot : r.Length) + exp;
        int lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0') { lead++; decpt--; }
        digits = digits[lead..].TrimEnd('0');
        if (digits.Length == 0) { digits = "0"; decpt = 1; }
        var sb = new StringBuilder();
        if (negative) sb.Append('-');
        if (decpt <= -4 || decpt > 16)
        {
            sb.Append(digits[0]);
            if (digits.Length > 1) sb.Append('.').Append(digits, 1, digits.Length - 1);
            int x = decpt - 1;
            sb.Append('e').Append(x < 0 ? '-' : '+').Append(Math.Abs(x).ToString("00", CultureInfo.InvariantCulture));
        }
        else if (decpt <= 0)
        {
            sb.Append("0.").Append('0', -decpt).Append(digits);
        }
        else if (decpt >= digits.Length)
        {
            sb.Append(digits).Append('0', decpt - digits.Length).Append(".0");
        }
        else
        {
            sb.Append(digits, 0, decpt).Append('.').Append(digits, decpt, digits.Length - decpt);
        }
        return sb.ToString();
    }

    // ---------------------------------------------------------------- parser

    /// <summary>Port of <c>text_format.Parse(text, message)</c>: merges the text into a new message of type
    /// <typeparamref name="T"/>.</summary>
    public static T Parse<T>(string text, TypeRegistry? registry = null) where T : IMessage<T>, new()
    {
        var message = new T();
        Merge(text, message, registry);
        return message;
    }

    /// <summary>Port of <c>text_format.Parse(text, message)</c> into an existing (empty) message; repeated scalars
    /// and fields set twice are errors, as with Python's default <c>allow_multiple_scalars=False</c>.</summary>
    public static void Merge(string text, IMessage message, TypeRegistry? registry = null)
    {
        var tokenizer = new Tokenizer(text);
        var parser = new Parser(registry ?? DefaultRegistry);
        while (!tokenizer.AtEnd) parser.MergeField(tokenizer, message);
    }

    private sealed class Parser(TypeRegistry registry)
    {
        public void MergeField(Tokenizer t, IMessage message)
        {
            var descriptor = message.Descriptor;
            if (descriptor.FullName == AnyFullTypeName && t.TryConsume("["))
            {
                var (prefix, typeName) = ConsumeAnyTypeUrl(t);
                t.TryConsume(":");
                string end = t.TryConsume("<") ? ">" : Consume(t, "{", "}");
                var packedDescriptor = registry.Find(typeName) ?? throw t.Error($"Type {typeName} not found in descriptor pool");
                var sub = NewMessage(packedDescriptor);
                MergeMessage(t, sub, end);
                var any = (Any)message;
                any.TypeUrl = prefix + "/" + typeName;
                any.Value = sub.ToByteString();
                return;
            }
            if (t.TryConsume("[")) throw t.Error($"Message type \"{descriptor.FullName}\" does not have extensions.");
            string name = t.ConsumeIdentifierOrNumber();
            var field = descriptor.FindFieldByName(name);
            if (field == null)
            {
                // Group names are capitalized like their type names.
                var group = descriptor.FindFieldByName(name.ToLowerInvariant());
                if (group != null && group.FieldType == FieldType.Group && group.MessageType.Name == name) field = group;
            }
            if (field == null) throw t.Error($"Message type \"{descriptor.FullName}\" has no field named \"{name}\".");
            if (field.ContainingOneof is { } oneof && !oneof.IsSynthetic)
            {
                var set = oneof.Accessor.GetCaseFieldDescriptor(message);
                if (set != null && set != field)
                    throw t.Error($"Field \"{field.Name}\" is specified along with field \"{set.Name}\", another member of oneof " +
                        $"\"{oneof.Name}\" for message type \"{descriptor.FullName}\".");
            }
            bool isMessage = field.FieldType is FieldType.Message or FieldType.Group;
            if (isMessage) t.TryConsume(":");
            else Consume(t, ":");
            if (field.IsRepeated && t.TryConsume("["))
            {
                // Short repeated format, e.g. "foo: [1, 2, 3]".
                if (!t.TryConsume("]"))
                {
                    while (true)
                    {
                        MergeValue(t, message, field, isMessage);
                        if (t.TryConsume("]")) break;
                        Consume(t, ",");
                    }
                }
            }
            else
            {
                MergeValue(t, message, field, isMessage);
            }
            // For historical reasons, fields may optionally be separated by commas or semicolons.
            if (!t.TryConsume(",")) t.TryConsume(";");
        }

        private void MergeValue(Tokenizer t, IMessage message, FieldDescriptor field, bool isMessage)
        {
            if (isMessage) MergeMessageField(t, message, field);
            else MergeScalarField(t, message, field);
        }

        private void MergeMessage(Tokenizer t, IMessage message, string end)
        {
            while (!t.TryConsume(end))
            {
                if (t.AtEnd) throw t.Error($"Expected \"{end}\".");
                MergeField(t, message);
            }
        }

        private void MergeMessageField(Tokenizer t, IMessage message, FieldDescriptor field)
        {
            string end = t.TryConsume("<") ? ">" : Consume(t, "{", "}");
            if (field.IsMap)
            {
                var entry = NewMessage(field.MessageType);
                MergeMessage(t, entry, end);
                var keyField = field.MessageType.FindFieldByNumber(1);
                var valueField = field.MessageType.FindFieldByNumber(2);
                var dict = (IDictionary)field.Accessor.GetValue(message);
                object value = valueField.Accessor.GetValue(entry) ?? NewMessage(valueField.MessageType);
                dict[keyField.Accessor.GetValue(entry)] = value;
                return;
            }
            IMessage sub = NewMessage(field.MessageType);
            if (field.IsRepeated)
            {
                MergeMessage(t, sub, end);
                ((IList)field.Accessor.GetValue(message)).Add(sub);
                return;
            }
            if (field.Accessor.HasValue(message))
                throw t.Error($"Message type \"{message.Descriptor.FullName}\" should not have multiple \"{field.Name}\" fields.");
            field.Accessor.SetValue(message, sub);
            MergeMessage(t, sub, end);
        }

        private static void MergeScalarField(Tokenizer t, IMessage message, FieldDescriptor field)
        {
            object value = field.FieldType switch
            {
                FieldType.Int32 or FieldType.SInt32 or FieldType.SFixed32 => (int)t.ConsumeInteger(int.MinValue, int.MaxValue),
                FieldType.Int64 or FieldType.SInt64 or FieldType.SFixed64 => (long)t.ConsumeInteger(long.MinValue, long.MaxValue),
                FieldType.UInt32 or FieldType.Fixed32 => (uint)t.ConsumeInteger(0, uint.MaxValue),
                FieldType.UInt64 or FieldType.Fixed64 => (ulong)t.ConsumeInteger(0, ulong.MaxValue),
                FieldType.Float => (float)t.ConsumeFloat(),
                FieldType.Double => t.ConsumeFloat(),
                FieldType.Bool => t.ConsumeBool(),
                FieldType.String => DecodeUtf8(t, t.ConsumeByteString()),
                FieldType.Bytes => ByteString.CopyFrom(t.ConsumeByteString()),
                FieldType.Enum => ParseEnum(t, field),
                _ => throw t.Error($"Unsupported field type {field.FieldType}."),
            };
            if (field.IsRepeated)
            {
                ((IList)field.Accessor.GetValue(message)).Add(value);
                return;
            }
            if (field.HasPresence ? field.Accessor.HasValue(message) : IsSet(field, message, field.Accessor.GetValue(message)))
                throw t.Error($"Message type \"{message.Descriptor.FullName}\" should not have multiple \"{field.Name}\" fields.");
            field.Accessor.SetValue(message, value);
        }

        private static string DecodeUtf8(Tokenizer t, byte[] bytes)
        {
            try
            {
                return new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(bytes);
            }
            catch (DecoderFallbackException)
            {
                throw t.Error("Invalid UTF-8 in a string field.");
            }
        }

        private static object ParseEnum(Tokenizer t, FieldDescriptor field)
        {
            var enumType = field.EnumType;
            int number;
            if (t.LooksLikeNumber)
            {
                // Port note: the LiteRT-LM protos are proto3, whose enums are open: any number is accepted.
                number = (int)t.ConsumeInteger(int.MinValue, int.MaxValue);
            }
            else
            {
                string name = t.ConsumeIdentifier();
                number = enumType.FindValueByName(name)?.Number ?? throw t.Error($"Enum type \"{enumType.FullName}\" has no value named {name}.");
            }
            return System.Enum.ToObject(enumType.ClrType, number);
        }

        private static (string Prefix, string Name) ConsumeAnyTypeUrl(Tokenizer t)
        {
            string url = t.ConsumeUntil(']');
            Consume(t, "]");
            int slash = url.LastIndexOf('/');
            if (slash < 0) throw t.Error("Type URL does not contain \"/\".");
            string prefix = url[..slash], name = url[(slash + 1)..];
            if (prefix.Length == 0) throw t.Error("Type URL prefix is empty.");
            if (prefix.StartsWith('/')) throw t.Error("Type URL prefix starts with \"/\".");
            return (prefix, name);
        }

        private static IMessage NewMessage(MessageDescriptor descriptor) => (IMessage)Activator.CreateInstance(descriptor.ClrType)!;

        private static string Consume(Tokenizer t, string token, string? result = null)
        {
            if (!t.TryConsume(token)) throw t.Error($"Expected \"{token}\".");
            return result ?? token;
        }
    }

    // Port of text_format.Tokenizer: identifiers, numbers, quoted strings, single-character symbols; whitespace and
    // '#' comments are skipped.
    private sealed class Tokenizer
    {
        private readonly string _text;
        private int _pos;
        private string _token = "";
        private int _line = 1, _lineStart, _column;

        public Tokenizer(string text)
        {
            _text = text;
            Next();
        }

        public bool AtEnd => _token.Length == 0;

        public bool LooksLikeNumber => _token.Length > 0 && (char.IsAsciiDigit(_token[0]) || _token[0] is '-' or '+' or '.');

        public TextFormatParseException Error(string message) => new($"{_line}:{_column + 1} : {message}");

        public bool TryConsume(string token)
        {
            if (_token != token) return false;
            Next();
            return true;
        }

        public string ConsumeIdentifier()
        {
            if (_token.Length == 0 || !(char.IsAsciiLetter(_token[0]) || _token[0] == '_')) throw Error($"Expected identifier, got: {_token}");
            return Take();
        }

        public string ConsumeIdentifierOrNumber()
        {
            if (_token.Length == 0 || !(char.IsAsciiLetterOrDigit(_token[0]) || _token[0] == '_')) throw Error($"Expected identifier or number, got {_token}.");
            return Take();
        }

        // The raw text up to (not including) `stop`, for Any type URLs.
        public string ConsumeUntil(char stop)
        {
            int start = _pos - _token.Length;
            int end = _text.IndexOf(stop, start);
            if (end < 0) throw Error($"Expected \"{stop}\".");
            string url = string.Concat(_text.AsSpan(start, end - start).ToString().Where(c => !char.IsWhiteSpace(c)));
            _pos = end;
            Next();
            return url;
        }

        public decimal ConsumeInteger(decimal min, decimal max)
        {
            string s = Take();
            bool negative = s.StartsWith('-');
            string body = negative ? s[1..] : s;
            decimal v;
            try
            {
                if (body.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
                    v = (decimal)ulong.Parse(body[2..], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                else if (body.Length > 1 && body[0] == '0')
                    v = (decimal)Convert.ToUInt64(body[1..], 8);
                else
                    v = decimal.Parse(body, NumberStyles.None, CultureInfo.InvariantCulture);
            }
            catch (Exception e) when (e is FormatException or OverflowException or ArgumentException)
            {
                throw Error($"Couldn't parse integer: {s}");
            }
            if (negative) v = -v;
            if (v < min || v > max) throw Error($"Integer out of range: {s}");
            return v;
        }

        public double ConsumeFloat()
        {
            string s = Take();
            string lower = s.ToLowerInvariant();
            string body = lower.TrimStart('-', '+');
            double sign = lower.StartsWith('-') ? -1 : 1;
            if (body is "inf" or "infinity" or "inff" or "infinityf") return sign * double.PositiveInfinity;
            if (body is "nan" or "nanf") return double.NaN;
            if (body.EndsWith('f') && !body.StartsWith("0x", StringComparison.Ordinal)) lower = lower[..^1];
            if (double.TryParse(lower, NumberStyles.Float, CultureInfo.InvariantCulture, out double d)) return d;
            throw Error($"Couldn't parse float: {s}");
        }

        public bool ConsumeBool()
        {
            string s = Take();
            return s switch
            {
                "true" or "True" or "t" or "1" => true,
                "false" or "False" or "f" or "0" => false,
                _ => throw Error($"Expected \"true\" or \"false\", got: {s}"),
            };
        }

        public byte[] ConsumeByteString()
        {
            if (_token.Length == 0 || _token[0] is not ('"' or '\'')) throw Error($"Expected string but found: {_token}");
            var bytes = new List<byte>();
            while (_token.Length > 0 && _token[0] is '"' or '\'')
            {
                string tok = Take();
                if (tok.Length < 2 || tok[^1] != tok[0]) throw Error("String missing ending quote.");
                CUnescape(tok[1..^1], bytes);
            }
            return [.. bytes];
        }

        private void CUnescape(string s, List<byte> output)
        {
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (c != '\\')
                {
                    if (c < 128) output.Add((byte)c);
                    else output.AddRange(Encoding.UTF8.GetBytes(char.IsHighSurrogate(c) && i + 1 < s.Length ? s.Substring(i++, 2) : c.ToString()));
                    continue;
                }
                if (++i >= s.Length) throw Error("Invalid escape at end of string.");
                c = s[i];
                switch (c)
                {
                    case 'n': output.Add((byte)'\n'); break;
                    case 't': output.Add((byte)'\t'); break;
                    case 'r': output.Add((byte)'\r'); break;
                    case 'a': output.Add(7); break;
                    case 'b': output.Add(8); break;
                    case 'f': output.Add(12); break;
                    case 'v': output.Add(11); break;
                    case '\\': case '\'': case '"': case '?': output.Add((byte)c); break;
                    case 'x':
                    {
                        int n = 0, v = 0;
                        while (n < 2 && i + 1 < s.Length && char.IsAsciiHexDigit(s[i + 1])) { v = v * 16 + Convert.ToInt32(s[++i].ToString(), 16); n++; }
                        if (n == 0) throw Error("Invalid \\x escape.");
                        output.Add((byte)v);
                        break;
                    }
                    case 'u':
                    case 'U':
                    {
                        int len = c == 'u' ? 4 : 8;
                        if (i + len >= s.Length) throw Error("Invalid unicode escape.");
                        int cp = int.Parse(s.AsSpan(i + 1, len), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                        i += len;
                        output.AddRange(Encoding.UTF8.GetBytes(char.ConvertFromUtf32(cp)));
                        break;
                    }
                    default:
                        if (c >= '0' && c <= '7')
                        {
                            int v = c - '0', n = 1;
                            while (n < 3 && i + 1 < s.Length && s[i + 1] >= '0' && s[i + 1] <= '7') { v = v * 8 + (s[++i] - '0'); n++; }
                            output.Add((byte)v);
                            break;
                        }
                        throw Error($"Invalid escape sequence: \\{c}");
                }
            }
        }

        private string Take()
        {
            string tok = _token;
            Next();
            return tok;
        }

        private void Next()
        {
            // Skip whitespace and comments.
            while (_pos < _text.Length)
            {
                char c = _text[_pos];
                if (c == '#')
                {
                    while (_pos < _text.Length && _text[_pos] != '\n') _pos++;
                }
                else if (char.IsWhiteSpace(c))
                {
                    if (c == '\n') { _line++; _lineStart = _pos + 1; }
                    _pos++;
                }
                else
                {
                    break;
                }
            }
            if (_pos >= _text.Length)
            {
                _token = "";
                return;
            }
            int start = _pos;
            char first = _text[_pos];
            if (first is '"' or '\'')
            {
                _pos++;
                while (_pos < _text.Length && _text[_pos] != first && _text[_pos] != '\n')
                {
                    if (_text[_pos] == '\\') _pos++;
                    _pos++;
                }
                if (_pos < _text.Length && _text[_pos] == first) _pos++;
            }
            else if (char.IsAsciiLetterOrDigit(first) || first is '_' or '-' or '+' or '.')
            {
                _pos++;
                while (_pos < _text.Length && (char.IsAsciiLetterOrDigit(_text[_pos]) || _text[_pos] is '_' or '.'
                       || (_text[_pos] is '-' or '+' && _text[_pos - 1] is 'e' or 'E' && LooksNumeric(start))))
                    _pos++;
            }
            else
            {
                _pos++;
            }
            _column = start - _lineStart;
            _token = _text[start.._pos];
        }

        private bool LooksNumeric(int start) => char.IsAsciiDigit(_text[start]) || _text[start] is '-' or '+' or '.';
    }
}
