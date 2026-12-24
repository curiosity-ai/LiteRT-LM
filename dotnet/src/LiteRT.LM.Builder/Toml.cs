// A TOML 1.0 reader standing in for Python's tomllib.loads, which litertlm_builder.py uses for its model.toml files.
// Port note: .NET has no TOML parser. This one reads documents into the same shapes tomllib returns (tables as
// ordered Dictionary<string, object>, arrays as List<object>, integers as long (ulong above its range), floats as
// double, booleans, strings);
// offset / local date-times, dates and times are read as their text (the builder uses none of them).
using System.Globalization;
using System.Text;

namespace LiteRT.LM.Builder;

/// <summary>A malformed TOML document (Python's <c>tomllib.TOMLDecodeError</c>, a <c>ValueError</c>).</summary>
public sealed class TomlDecodeException(string message) : FormatException(message);

/// <summary>Reads TOML documents (port of the use of <c>tomllib.loads</c>).</summary>
public static class Toml
{
    /// <summary><c>tomllib.loads</c>.</summary>
    public static Dictionary<string, object> Loads(string text) => new Reader(text).ReadDocument();

    private sealed class Reader(string text)
    {
        private int _pos;
        private int _line = 1;
        // Tables defined by a [header] (they cannot be defined twice) and inline tables / arrays (immutable).
        private readonly HashSet<object> _explicitTables = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<object> _frozen = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<object> _tableArrays = new(ReferenceEqualityComparer.Instance);

        private TomlDecodeException Error(string message) => new($"{message} (at line {_line})");

        private char Peek(int offset = 0) => _pos + offset < text.Length ? text[_pos + offset] : '\0';

        private bool AtEnd => _pos >= text.Length;

        private void Advance()
        {
            if (text[_pos] == '\n') _line++;
            _pos++;
        }

        public Dictionary<string, object> ReadDocument()
        {
            var root = new Dictionary<string, object>();
            var current = root;
            while (true)
            {
                SkipWhitespaceCommentsAndNewlines();
                if (AtEnd) break;
                if (Peek() == '[')
                {
                    bool array = Peek(1) == '[';
                    _pos += array ? 2 : 1;
                    SkipInlineWhitespace();
                    var keys = ReadKey();
                    SkipInlineWhitespace();
                    if (Peek() != ']' || (array && Peek(1) != ']')) throw Error("Expected ']' at the end of a table header");
                    _pos += array ? 2 : 1;
                    current = array ? OpenTableArray(root, keys) : OpenTable(root, keys);
                }
                else
                {
                    ReadKeyValue(current);
                }
                ExpectLineEnd();
            }
            return root;
        }

        private Dictionary<string, object> Descend(Dictionary<string, object> table, IReadOnlyList<string> keys, int count)
        {
            for (int i = 0; i < count; i++)
            {
                if (!table.TryGetValue(keys[i], out var next))
                {
                    var created = new Dictionary<string, object>();
                    table[keys[i]] = created;
                    table = created;
                    continue;
                }
                table = next switch
                {
                    Dictionary<string, object> d when !_frozen.Contains(d) => d,
                    List<object> l when _tableArrays.Contains(l) => (Dictionary<string, object>)l[^1],
                    _ => throw Error($"Cannot extend the value of '{keys[i]}'"),
                };
            }
            return table;
        }

        private Dictionary<string, object> OpenTable(Dictionary<string, object> root, List<string> keys)
        {
            var parent = Descend(root, keys, keys.Count - 1);
            if (parent.TryGetValue(keys[^1], out var existing))
            {
                if (existing is not Dictionary<string, object> d || _frozen.Contains(d) || !_explicitTables.Add(d))
                    throw Error($"Cannot declare table '{string.Join('.', keys)}' twice");
                return d;
            }
            var table = new Dictionary<string, object>();
            parent[keys[^1]] = table;
            _explicitTables.Add(table);
            return table;
        }

        private Dictionary<string, object> OpenTableArray(Dictionary<string, object> root, List<string> keys)
        {
            var parent = Descend(root, keys, keys.Count - 1);
            var table = new Dictionary<string, object>();
            if (parent.TryGetValue(keys[^1], out var existing))
            {
                if (existing is not List<object> list || !_tableArrays.Contains(list))
                    throw Error($"Cannot append to '{string.Join('.', keys)}', which is not an array of tables");
                list.Add(table);
            }
            else
            {
                var list = new List<object> { table };
                _tableArrays.Add(list);
                parent[keys[^1]] = list;
            }
            _explicitTables.Add(table);
            return table;
        }

        private void ReadKeyValue(Dictionary<string, object> table)
        {
            var keys = ReadKey();
            SkipInlineWhitespace();
            if (Peek() != '=') throw Error("Expected '=' after a key");
            _pos++;
            SkipInlineWhitespace();
            object value = ReadValue();
            var parent = Descend(table, keys, keys.Count - 1);
            if (parent.ContainsKey(keys[^1])) throw Error($"Cannot overwrite the value of '{string.Join('.', keys)}'");
            parent[keys[^1]] = value;
        }

        private List<string> ReadKey()
        {
            var keys = new List<string>();
            while (true)
            {
                SkipInlineWhitespace();
                char c = Peek();
                if (c == '"') keys.Add(ReadBasicString());
                else if (c == '\'') keys.Add(ReadLiteralString());
                else
                {
                    int start = _pos;
                    while (!AtEnd && (char.IsAsciiLetterOrDigit(Peek()) || Peek() is '_' or '-')) _pos++;
                    if (_pos == start) throw Error("Invalid key");
                    keys.Add(text[start.._pos]);
                }
                SkipInlineWhitespace();
                if (Peek() != '.') return keys;
                _pos++;
            }
        }

        private object ReadValue()
        {
            char c = Peek();
            switch (c)
            {
                case '"':
                    return Peek(1) == '"' && Peek(2) == '"' ? ReadMultilineBasicString() : ReadBasicString();
                case '\'':
                    return Peek(1) == '\'' && Peek(2) == '\'' ? ReadMultilineLiteralString() : ReadLiteralString();
                case '[':
                    return ReadArray();
                case '{':
                    return ReadInlineTable();
            }
            if (Match("true")) return true;
            if (Match("false")) return false;
            int start = _pos;
            while (!AtEnd && !char.IsWhiteSpace(Peek()) && Peek() is not (',' or ']' or '}' or '#')) _pos++;
            // A local date-time may have a space between the date and the time.
            if (Peek() == ' ' && _pos - start == 10 && text[start + 4] == '-' && char.IsAsciiDigit(Peek(1)))
            {
                _pos++;
                while (!AtEnd && !char.IsWhiteSpace(Peek()) && Peek() is not (',' or ']' or '}' or '#')) _pos++;
            }
            string token = text[start.._pos];
            if (token.Length == 0) throw Error("Expected a value");
            return ParseNumberOrDate(token);
        }

        private bool Match(string word)
        {
            if (string.CompareOrdinal(text, _pos, word, 0, word.Length) != 0) return false;
            char next = Peek(word.Length);
            if (char.IsAsciiLetterOrDigit(next) || next is '_' or '-') return false;
            _pos += word.Length;
            return true;
        }

        private object ParseNumberOrDate(string token)
        {
            string t = token;
            switch (t)
            {
                case "inf" or "+inf": return double.PositiveInfinity;
                case "-inf": return double.NegativeInfinity;
                case "nan" or "+nan" or "-nan": return double.NaN;
            }
            if (t.Length >= 10 && char.IsAsciiDigit(t[0]) && (t[4] == '-' || (t.Length >= 3 && t[2] == ':')))
                return token; // Dates and times are kept as their text.
            string body = t.Replace("_", "");
            if (t.Contains("__") || t.StartsWith('_') || t.EndsWith('_')) throw Error($"Invalid number: {token}");
            try
            {
                if (body.StartsWith("0x", StringComparison.Ordinal)) return Convert.ToInt64(body[2..], 16);
                if (body.StartsWith("0o", StringComparison.Ordinal)) return Convert.ToInt64(body[2..], 8);
                if (body.StartsWith("0b", StringComparison.Ordinal)) return Convert.ToInt64(body[2..], 2);
            }
            catch (Exception e) when (e is FormatException or OverflowException or ArgumentException)
            {
                throw Error($"Invalid number: {token}");
            }
            string digits = body.TrimStart('+', '-');
            if (digits.Length > 1 && digits[0] == '0' && char.IsAsciiDigit(digits[1])) throw Error($"Leading zeros are not allowed: {token}");
            if (body.IndexOfAny(['.', 'e', 'E']) < 0)
            {
                if (long.TryParse(body, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long l)) return l;
                // Python integers are unbounded; the builder's uint64 metadata needs the range above long's.
                if (ulong.TryParse(body.TrimStart('+'), NumberStyles.None, CultureInfo.InvariantCulture, out ulong u)) return u;
                throw Error($"Invalid number: {token}");
            }
            if (digits.StartsWith('.') || digits.Contains(".e", StringComparison.OrdinalIgnoreCase) || digits.EndsWith('.'))
                throw Error($"Invalid float: {token}");
            if (double.TryParse(body, NumberStyles.Float, CultureInfo.InvariantCulture, out double d)) return d;
            throw Error($"Invalid value: {token}");
        }

        private List<object> ReadArray()
        {
            _pos++;
            var list = new List<object>();
            while (true)
            {
                SkipWhitespaceCommentsAndNewlines();
                if (Peek() == ']')
                {
                    _pos++;
                    break;
                }
                list.Add(ReadValue());
                SkipWhitespaceCommentsAndNewlines();
                if (Peek() == ',')
                {
                    _pos++;
                    continue;
                }
                if (Peek() != ']') throw Error("Expected ',' or ']' in an array");
                _pos++;
                break;
            }
            _frozen.Add(list);
            return list;
        }

        private Dictionary<string, object> ReadInlineTable()
        {
            _pos++;
            var table = new Dictionary<string, object>();
            SkipInlineWhitespace();
            if (Peek() == '}')
            {
                _pos++;
                _frozen.Add(table);
                return table;
            }
            while (true)
            {
                SkipInlineWhitespace();
                ReadKeyValue(table);
                SkipInlineWhitespace();
                if (Peek() == ',')
                {
                    _pos++;
                    continue;
                }
                if (Peek() != '}') throw Error("Expected ',' or '}' in an inline table");
                _pos++;
                break;
            }
            FreezeNested(table);
            return table;
        }

        private void FreezeNested(Dictionary<string, object> table)
        {
            _frozen.Add(table);
            foreach (var v in table.Values)
                if (v is Dictionary<string, object> d) FreezeNested(d);
        }

        private string ReadBasicString()
        {
            _pos++;
            var sb = new StringBuilder();
            while (true)
            {
                if (AtEnd || Peek() == '\n') throw Error("Unterminated string");
                char c = Peek();
                if (c == '"')
                {
                    _pos++;
                    return sb.ToString();
                }
                if (c == '\\') ReadEscape(sb, multiline: false);
                else
                {
                    if (c < 0x20 && c != '\t' || c == 0x7f) throw Error("Control character in a string");
                    sb.Append(c);
                    _pos++;
                }
            }
        }

        private string ReadMultilineBasicString()
        {
            _pos += 3;
            if (Peek() == '\n') Advance();
            else if (Peek() == '\r' && Peek(1) == '\n') { _pos++; Advance(); }
            var sb = new StringBuilder();
            while (true)
            {
                if (AtEnd) throw Error("Unterminated multi-line string");
                if (Peek() == '"' && Peek(1) == '"' && Peek(2) == '"')
                {
                    // Up to two quotes may end the content.
                    int extra = 0;
                    while (extra < 2 && Peek(3 + extra) == '"') extra++;
                    sb.Append('"', extra);
                    _pos += 3 + extra;
                    return sb.ToString();
                }
                char c = Peek();
                if (c == '\\') ReadEscape(sb, multiline: true);
                else if (c == '\r' && Peek(1) == '\n') { sb.Append('\n'); _pos++; Advance(); }
                else
                {
                    if (c < 0x20 && c is not ('\t' or '\n') || c == 0x7f) throw Error("Control character in a string");
                    sb.Append(c);
                    Advance();
                }
            }
        }

        private void ReadEscape(StringBuilder sb, bool multiline)
        {
            _pos++;
            char c = Peek();
            switch (c)
            {
                case 'b': sb.Append('\b'); _pos++; return;
                case 't': sb.Append('\t'); _pos++; return;
                case 'n': sb.Append('\n'); _pos++; return;
                case 'f': sb.Append('\f'); _pos++; return;
                case 'r': sb.Append('\r'); _pos++; return;
                case 'e': sb.Append('\x1b'); _pos++; return;
                case '"': sb.Append('"'); _pos++; return;
                case '\\': sb.Append('\\'); _pos++; return;
                case 'u':
                case 'U':
                {
                    int len = c == 'u' ? 4 : 8;
                    if (_pos + 1 + len > text.Length
                        || !int.TryParse(text.AsSpan(_pos + 1, len), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int cp))
                        throw Error("Invalid unicode escape");
                    if (cp is >= 0xD800 and <= 0xDFFF || cp > 0x10FFFF) throw Error("Invalid unicode scalar");
                    sb.Append(char.ConvertFromUtf32(cp));
                    _pos += 1 + len;
                    return;
                }
            }
            if (multiline)
            {
                // A line-ending backslash trims the whitespace and newlines that follow it.
                int p = _pos;
                while (p < text.Length && text[p] is ' ' or '\t') p++;
                if (p < text.Length && text[p] is '\n' or '\r')
                {
                    _pos = p;
                    while (!AtEnd && Peek() is ' ' or '\t' or '\n' or '\r') Advance();
                    return;
                }
            }
            throw Error($"Invalid escape sequence '\\{c}'");
        }

        private string ReadLiteralString()
        {
            _pos++;
            int start = _pos;
            while (!AtEnd && Peek() != '\'' && Peek() != '\n') _pos++;
            if (Peek() != '\'') throw Error("Unterminated literal string");
            string s = text[start.._pos];
            _pos++;
            return s;
        }

        private string ReadMultilineLiteralString()
        {
            _pos += 3;
            if (Peek() == '\n') Advance();
            else if (Peek() == '\r' && Peek(1) == '\n') { _pos++; Advance(); }
            var sb = new StringBuilder();
            while (true)
            {
                if (AtEnd) throw Error("Unterminated multi-line literal string");
                if (Peek() == '\'' && Peek(1) == '\'' && Peek(2) == '\'')
                {
                    int extra = 0;
                    while (extra < 2 && Peek(3 + extra) == '\'') extra++;
                    sb.Append('\'', extra);
                    _pos += 3 + extra;
                    return sb.ToString();
                }
                if (Peek() == '\r' && Peek(1) == '\n') { sb.Append('\n'); _pos++; Advance(); continue; }
                sb.Append(Peek());
                Advance();
            }
        }

        private void SkipInlineWhitespace()
        {
            while (!AtEnd && Peek() is ' ' or '\t') _pos++;
        }

        private void SkipWhitespaceCommentsAndNewlines()
        {
            while (!AtEnd)
            {
                char c = Peek();
                if (c is ' ' or '\t' or '\r' or '\n') Advance();
                else if (c == '#') SkipComment();
                else break;
            }
        }

        private void SkipComment()
        {
            while (!AtEnd && Peek() != '\n') _pos++;
        }

        private void ExpectLineEnd()
        {
            SkipInlineWhitespace();
            if (Peek() == '#') SkipComment();
            if (AtEnd) return;
            if (Peek() == '\r' && Peek(1) == '\n') _pos++;
            if (Peek() != '\n') throw Error("Expected a newline after a value or a table header");
            Advance();
        }
    }
}
