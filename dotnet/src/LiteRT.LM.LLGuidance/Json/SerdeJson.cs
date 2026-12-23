// Port of the parts of serde_json 1.0 (de.rs, read.rs, error.rs) that llguidance's behaviour depends on: parsing
// JSON text into a serde_json::Value (preserve_order, u64 / i64 / f64 numbers without float_roundtrip, recursion
// limit 128) with serde_json's error messages and "at line L column C" positions, for both `from_str` (SliceRead
// positions) and `Deserializer::from_reader(..).into_iter()` (IoRead positions, used by the lark lexer for %json and
// %regex), plus the derived Deserialize of api::RegexExt.
//
// Port note: values are produced as System.Text.Json.Nodes (JsonObject keeps insertion order; numbers are created
// as ulong / long / double JsonValues, which JsonUtil.AsNumber classifies like serde_json's Number).

using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;

namespace LiteRT.LM.LLGuidance.Json;

internal sealed class SerdeJsonException(string message) : LLGuidanceException(message);

internal sealed class SerdeJson
{
    private enum Code
    {
        EofWhileParsingList, EofWhileParsingObject, EofWhileParsingString, EofWhileParsingValue, ExpectedColon,
        ExpectedListCommaOrEnd, ExpectedObjectCommaOrEnd, ExpectedSomeIdent, ExpectedSomeValue, InvalidEscape, InvalidNumber,
        NumberOutOfRange, ControlCharacterWhileParsingString, KeyMustBeAString, LoneLeadingSurrogateInHexEscape, TrailingComma,
        TrailingCharacters, UnexpectedEndOfHexEscape, RecursionLimitExceeded,
    }

    private static string CodeMsg(Code c) => c switch
    {
        Code.EofWhileParsingList => "EOF while parsing a list",
        Code.EofWhileParsingObject => "EOF while parsing an object",
        Code.EofWhileParsingString => "EOF while parsing a string",
        Code.EofWhileParsingValue => "EOF while parsing a value",
        Code.ExpectedColon => "expected `:`",
        Code.ExpectedListCommaOrEnd => "expected `,` or `]`",
        Code.ExpectedObjectCommaOrEnd => "expected `,` or `}`",
        Code.ExpectedSomeIdent => "expected ident",
        Code.ExpectedSomeValue => "expected value",
        Code.InvalidEscape => "invalid escape",
        Code.InvalidNumber => "invalid number",
        Code.NumberOutOfRange => "number out of range",
        Code.ControlCharacterWhileParsingString => "control character (\\u0000-\\u001F) found while parsing a string",
        Code.KeyMustBeAString => "key must be a string",
        Code.LoneLeadingSurrogateInHexEscape => "lone leading surrogate in hex escape",
        Code.TrailingComma => "trailing comma",
        Code.TrailingCharacters => "trailing characters",
        Code.UnexpectedEndOfHexEscape => "unexpected end of hex escape",
        Code.RecursionLimitExceeded => "recursion limit exceeded",
        _ => throw new ArgumentOutOfRangeException(nameof(c)),
    };

    /// <summary>A serde data error without position (serde's <c>Error::custom</c>); positioned by FixPosition.</summary>
    private sealed class CustomError(string msg) : Exception(msg);

    private readonly byte[] _data;
    private readonly int _len;
    private int _index;
    private bool _peeked; // IoRead: the byte at _index has been pulled from the reader (peek buffer)
    private readonly bool _ioRead;
    private int _remainingDepth = 128;
    private readonly List<byte> _scratch = [];

    private SerdeJson(ReadOnlySpan<byte> data, bool ioRead)
    {
        _data = data.ToArray();
        _len = _data.Length;
        _ioRead = ioRead;
    }

    // ---- public entry points ----

    /// <summary>serde_json::from_str::&lt;Value&gt;.</summary>
    public static JsonNode? FromStr(string s)
    {
        var de = new SerdeJson(Encoding.UTF8.GetBytes(s), false);
        var v = de.DeserializeAnyTop();
        de.End();
        return v;
    }

    /// <summary>
    /// llguidance's lark lexer parse_json_prefix::&lt;Value&gt; (Deserializer::from_reader(..).into_iter()):
    /// the first value and the number of bytes it took.
    /// </summary>
    public static (JsonNode? Value, int BytesRead) ParsePrefix(ReadOnlySpan<byte> data)
    {
        var de = new SerdeJson(data, true);
        return de.StreamNext(d => d.DeserializeAnyTop());
    }

    /// <summary>parse_json_prefix::&lt;RegexExt&gt;.</summary>
    public static (RegexExt Value, int BytesRead) ParseRegexExtPrefix(ReadOnlySpan<byte> data)
    {
        var de = new SerdeJson(data, true);
        return de.StreamNext(d => d.DeserializeRegexExt());
    }

    private (T, int) StreamNext<T>(Func<SerdeJson, T> deserialize)
    {
        var b = ParseWhitespace();
        if (b < 0) throw new LLGuidanceException("empty json");
        var selfDelineated = b is '[' or '"' or '{';
        var v = deserialize(this);
        var offset = _index;
        if (!selfDelineated)
        {
            var p = Peek();
            if (!(p < 0 || p is ' ' or '\n' or '\t' or '\r' or '"' or '[' or ']' or '{' or '}' or ',' or ':'))
                throw PeekError(Code.TrailingCharacters);
        }
        return (v, offset);
    }

    // ---- reader ----

    private int Peek()
    {
        if (_index < _len)
        {
            _peeked = true;
            return _data[_index];
        }
        return -1;
    }

    private int PeekOrNull()
    {
        var p = Peek();
        return p < 0 ? 0 : p;
    }

    private void EatChar()
    {
        _index++;
        _peeked = false;
    }

    private int NextChar()
    {
        if (_index < _len)
        {
            _peeked = false;
            return _data[_index++];
        }
        return -1;
    }

    private string PositionOf(int i)
    {
        var startOfLine = i == 0 ? 0 : Array.LastIndexOf(_data, (byte)'\n', i - 1, i) + 1;
        var line = 1;
        for (var k = 0; k < startOfLine; k++)
        {
            if (_data[k] == '\n') line++;
        }
        return $" at line {line} column {i - startOfLine}";
    }

    private int PulledCount => Math.Min(_len, _index + (_peeked ? 1 : 0));

    private string Position() => PositionOf(_ioRead ? PulledCount : _index);

    private string PeekPosition() => PositionOf(_ioRead ? PulledCount : Math.Min(_len, _index + 1));

    private SerdeJsonException Error(Code c) => new(CodeMsg(c) + Position());

    private SerdeJsonException PeekError(Code c) => new(CodeMsg(c) + PeekPosition());

    private Exception FixPosition(Exception e) => e is CustomError ce ? new SerdeJsonException(ce.Message + Position()) : e;

    private int ParseWhitespace()
    {
        while (true)
        {
            var p = Peek();
            if (p is ' ' or '\n' or '\t' or '\r') EatChar();
            else return p;
        }
    }

    public void End()
    {
        if (ParseWhitespace() >= 0) throw PeekError(Code.TrailingCharacters);
    }

    private void ParseIdent(string ident)
    {
        foreach (var expected in ident)
        {
            var next = NextChar();
            if (next < 0) throw Error(Code.EofWhileParsingValue);
            if (next != expected) throw Error(Code.ExpectedSomeIdent);
        }
    }

    // ---- numbers ----

    private readonly record struct ParserNumber(JsonNum N);

    private static bool Overflow(ulong a, ulong b, ulong c) => a >= c / 10 && (a > c / 10 || b > c % 10);

    private JsonNum ParseInteger(bool positive)
    {
        var next = NextChar();
        if (next < 0) throw Error(Code.EofWhileParsingValue);
        if (next == '0')
        {
            // There can be only one leading '0'.
            if (PeekOrNull() is >= '0' and <= '9') throw PeekError(Code.InvalidNumber);
            return ParseNumber(positive, 0);
        }
        if (next is >= '1' and <= '9')
        {
            var significand = (ulong)(next - '0');
            while (true)
            {
                var c = PeekOrNull();
                if (c is >= '0' and <= '9')
                {
                    var digit = (ulong)(c - '0');
                    // switch to f64 when the u64 would overflow
                    if (Overflow(significand, digit, ulong.MaxValue)) return JsonNum.FromF64(ParseLongInteger(positive, significand));
                    EatChar();
                    significand = significand * 10 + digit;
                }
                else
                {
                    return ParseNumber(positive, significand);
                }
            }
        }
        throw Error(Code.InvalidNumber);
    }

    private JsonNum ParseNumber(bool positive, ulong significand)
    {
        switch (PeekOrNull())
        {
            case '.':
                return JsonNum.FromF64(ParseDecimal(positive, significand, 0));
            case 'e' or 'E':
                return JsonNum.FromF64(ParseExponent(positive, significand, 0));
        }
        if (positive) return JsonNum.FromU64(significand);
        var neg = unchecked(-(long)significand);
        // Convert into a float if we underflow, or on `-0`.
        return neg >= 0 ? JsonNum.FromF64(-(double)significand) : JsonNum.FromI64(neg);
    }

    private double ParseDecimal(bool positive, ulong significand, int exponentBeforeDecimalPoint)
    {
        EatChar();
        var exponentAfterDecimalPoint = 0;
        while (PeekOrNull() is var c and >= '0' and <= '9')
        {
            var digit = (ulong)(c - '0');
            if (Overflow(significand, digit, ulong.MaxValue))
                return ParseDecimalOverflow(positive, significand, exponentBeforeDecimalPoint + exponentAfterDecimalPoint);
            EatChar();
            significand = significand * 10 + digit;
            exponentAfterDecimalPoint--;
        }
        // Error if there is not at least one digit after the decimal point.
        if (exponentAfterDecimalPoint == 0)
        {
            if (Peek() >= 0) throw PeekError(Code.InvalidNumber);
            throw PeekError(Code.EofWhileParsingValue);
        }
        var exponent = exponentBeforeDecimalPoint + exponentAfterDecimalPoint;
        return PeekOrNull() is 'e' or 'E' ? ParseExponent(positive, significand, exponent) : F64FromParts(positive, significand, exponent);
    }

    private double ParseExponent(bool positive, ulong significand, int startingExp)
    {
        EatChar();
        var positiveExp = true;
        switch (PeekOrNull())
        {
            case '+':
                EatChar();
                break;
            case '-':
                EatChar();
                positiveExp = false;
                break;
        }
        var next = NextChar();
        if (next < 0) throw Error(Code.EofWhileParsingValue);
        // Make sure a digit follows the exponent place.
        if (next is not (>= '0' and <= '9')) throw Error(Code.InvalidNumber);
        var exp = next - '0';
        while (PeekOrNull() is var c and >= '0' and <= '9')
        {
            EatChar();
            var digit = c - '0';
            if (Overflow((ulong)exp, (ulong)digit, int.MaxValue)) return ParseExponentOverflow(positive, significand == 0, positiveExp);
            exp = exp * 10 + digit;
        }
        var finalExp = positiveExp ? SatAdd(startingExp, exp) : SatSub(startingExp, exp);
        return F64FromParts(positive, significand, finalExp);
    }

    private static int SatAdd(int a, int b) => (int)Math.Clamp((long)a + b, int.MinValue, int.MaxValue);

    private static int SatSub(int a, int b) => (int)Math.Clamp((long)a - b, int.MinValue, int.MaxValue);

    private static readonly double[] POW10 = Enumerable.Range(0, 309).Select(i => double.Parse($"1e{i}", CultureInfo.InvariantCulture)).ToArray();

    private double F64FromParts(bool positive, ulong significand, int exponent)
    {
        double f = significand;
        while (true)
        {
            var absExp = unchecked((uint)(exponent < 0 ? -exponent : exponent));
            if (absExp < POW10.Length)
            {
                var pow = POW10[absExp];
                if (exponent >= 0)
                {
                    f *= pow;
                    if (double.IsInfinity(f)) throw Error(Code.NumberOutOfRange);
                }
                else
                {
                    f /= pow;
                }
                break;
            }
            if (f == 0.0) break;
            if (exponent >= 0) throw Error(Code.NumberOutOfRange);
            f /= 1e308;
            exponent += 308;
        }
        return positive ? f : -f;
    }

    private double ParseLongInteger(bool positive, ulong significand)
    {
        var exponent = 0;
        while (true)
        {
            switch (PeekOrNull())
            {
                case >= '0' and <= '9':
                    EatChar();
                    exponent++;
                    break;
                case '.':
                    return ParseDecimal(positive, significand, exponent);
                case 'e' or 'E':
                    return ParseExponent(positive, significand, exponent);
                default:
                    return F64FromParts(positive, significand, exponent);
            }
        }
    }

    private double ParseDecimalOverflow(bool positive, ulong significand, int exponent)
    {
        // The next multiply/add would overflow, so just ignore all further digits.
        while (PeekOrNull() is >= '0' and <= '9') EatChar();
        return PeekOrNull() is 'e' or 'E' ? ParseExponent(positive, significand, exponent) : F64FromParts(positive, significand, exponent);
    }

    private double ParseExponentOverflow(bool positive, bool zeroSignificand, bool positiveExp)
    {
        // Error instead of +/- infinity.
        if (!zeroSignificand && positiveExp) throw Error(Code.NumberOutOfRange);
        while (PeekOrNull() is >= '0' and <= '9') EatChar();
        return positive ? 0.0 : -0.0;
    }

    // ---- strings ----

    private int NextOrEof()
    {
        var c = NextChar();
        if (c < 0) throw Error(Code.EofWhileParsingString);
        return c;
    }

    private int PeekOrEof()
    {
        var c = Peek();
        if (c < 0) throw Error(Code.EofWhileParsingString);
        return c;
    }

    /// <summary>Parse a string body (after the opening quote) with validation.</summary>
    private string ParseStr()
    {
        _scratch.Clear();
        while (true)
        {
            var ch = NextOrEof();
            if (ch == '"') return Encoding.UTF8.GetString(_scratch.ToArray());
            if (ch == '\\') ParseEscape();
            else if (ch < 0x20) throw Error(Code.ControlCharacterWhileParsingString);
            else _scratch.Add((byte)ch);
        }
    }

    private static int HexVal(int c) => c switch
    {
        >= '0' and <= '9' => c - '0',
        >= 'a' and <= 'f' => c - 'a' + 10,
        >= 'A' and <= 'F' => c - 'A' + 10,
        _ => -1,
    };

    private int DecodeHexEscape()
    {
        if (_ioRead)
        {
            var a = NextOrEof();
            var b = NextOrEof();
            var c = NextOrEof();
            var d = NextOrEof();
            return Decode4(a, b, c, d);
        }
        if (_len - _index < 4)
        {
            _index = _len;
            _peeked = false;
            throw Error(Code.EofWhileParsingString);
        }
        var r = (_data[_index], _data[_index + 1], _data[_index + 2], _data[_index + 3]);
        _index += 4;
        _peeked = false;
        return Decode4(r.Item1, r.Item2, r.Item3, r.Item4);
    }

    private int Decode4(int a, int b, int c, int d)
    {
        int ha = HexVal(a), hb = HexVal(b), hc = HexVal(c), hd = HexVal(d);
        if (ha < 0 || hb < 0 || hc < 0 || hd < 0) throw Error(Code.InvalidEscape);
        return (ha << 12) | (hb << 8) | (hc << 4) | hd;
    }

    private void ParseEscape()
    {
        var ch = NextOrEof();
        switch (ch)
        {
            case '"': _scratch.Add((byte)'"'); break;
            case '\\': _scratch.Add((byte)'\\'); break;
            case '/': _scratch.Add((byte)'/'); break;
            case 'b': _scratch.Add(0x08); break;
            case 'f': _scratch.Add(0x0c); break;
            case 'n': _scratch.Add((byte)'\n'); break;
            case 'r': _scratch.Add((byte)'\r'); break;
            case 't': _scratch.Add((byte)'\t'); break;
            case 'u': ParseUnicodeEscape(); break;
            default: throw Error(Code.InvalidEscape);
        }
    }

    private void ParseUnicodeEscape()
    {
        var n = DecodeHexEscape();
        if (n is >= 0xDC00 and <= 0xDFFF) throw Error(Code.LoneLeadingSurrogateInHexEscape);
        if (n is < 0xD800 or > 0xDBFF)
        {
            PushCodepoint(n);
            return;
        }
        var n1 = n;
        if (PeekOrEof() == '\\')
        {
            EatChar();
        }
        else
        {
            EatChar();
            throw Error(Code.UnexpectedEndOfHexEscape);
        }
        if (PeekOrEof() == 'u')
        {
            EatChar();
        }
        else
        {
            EatChar();
            throw Error(Code.UnexpectedEndOfHexEscape);
        }
        var n2 = DecodeHexEscape();
        if (n2 is < 0xDC00 or > 0xDFFF) throw Error(Code.LoneLeadingSurrogateInHexEscape);
        PushCodepoint((((n1 - 0xD800) << 10) | (n2 - 0xDC00)) + 0x1_0000);
    }

    private void PushCodepoint(int n)
    {
        Span<byte> buf = stackalloc byte[4];
        var len = new Rune(n).EncodeToUtf8(buf);
        for (var i = 0; i < len; i++) _scratch.Add(buf[i]);
    }

    // ---- Value ----

    private JsonNode? DeserializeAnyTop()
    {
        try
        {
            return DeserializeAny();
        }
        catch (CustomError e)
        {
            throw FixPosition(e);
        }
    }

    private void CheckRecursionEnter()
    {
        _remainingDepth--;
        if (_remainingDepth == 0) throw PeekError(Code.RecursionLimitExceeded);
    }

    private JsonNode? DeserializeAny()
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingValue);
        switch (peek)
        {
            case 'n':
                EatChar();
                ParseIdent("ull");
                return null;
            case 't':
                EatChar();
                ParseIdent("rue");
                return JsonValue.Create(true);
            case 'f':
                EatChar();
                ParseIdent("alse");
                return JsonValue.Create(false);
            case '-':
                EatChar();
                return JsonUtil.NumToNode(ParseInteger(false));
            case >= '0' and <= '9':
                return JsonUtil.NumToNode(ParseInteger(true));
            case '"':
                EatChar();
                return JsonValue.Create(ParseStr());
            case '[':
            {
                CheckRecursionEnter();
                EatChar();
                var arr = new JsonArray();
                var first = true;
                while (HasNextElement(ref first)) arr.Add(DeserializeAny());
                _remainingDepth++;
                EndSeq();
                return arr;
            }
            case '{':
            {
                CheckRecursionEnter();
                EatChar();
                var obj = new JsonObject();
                var first = true;
                while (HasNextKey(ref first))
                {
                    EatChar();
                    var key = ParseStr();
                    ParseObjectColon();
                    var value = DeserializeAny();
                    // preserve_order: IndexMap::insert keeps the first position, replaces the value
                    obj[key] = value;
                }
                _remainingDepth++;
                EndMap();
                return obj;
            }
            default:
                throw PeekError(Code.ExpectedSomeValue);
        }
    }

    private bool HasNextElement(ref bool first)
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingList);
        if (peek == ']') return false;
        if (first)
        {
            first = false;
            return true;
        }
        if (peek == ',')
        {
            EatChar();
            var p = ParseWhitespace();
            if (p == ']') throw PeekError(Code.TrailingComma);
            if (p < 0) throw PeekError(Code.EofWhileParsingValue);
            return true;
        }
        throw PeekError(Code.ExpectedListCommaOrEnd);
    }

    private bool HasNextKey(ref bool first)
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingObject);
        if (peek == '}') return false;
        if (first)
        {
            first = false;
            if (peek == '"') return true;
            throw PeekError(Code.KeyMustBeAString);
        }
        if (peek == ',')
        {
            EatChar();
            var p = ParseWhitespace();
            if (p == '"') return true;
            if (p == '}') throw PeekError(Code.TrailingComma);
            if (p < 0) throw PeekError(Code.EofWhileParsingValue);
            throw PeekError(Code.KeyMustBeAString);
        }
        throw PeekError(Code.ExpectedObjectCommaOrEnd);
    }

    private void ParseObjectColon()
    {
        var p = ParseWhitespace();
        if (p == ':')
        {
            EatChar();
            return;
        }
        if (p < 0) throw PeekError(Code.EofWhileParsingObject);
        throw PeekError(Code.ExpectedColon);
    }

    private void EndSeq()
    {
        var p = ParseWhitespace();
        switch (p)
        {
            case ']':
                EatChar();
                return;
            case ',':
            {
                EatChar();
                var q = ParseWhitespace();
                throw PeekError(q == ']' ? Code.TrailingComma : Code.TrailingCharacters);
            }
            case < 0:
                throw PeekError(Code.EofWhileParsingList);
            default:
                throw PeekError(Code.TrailingCharacters);
        }
    }

    private void EndMap()
    {
        var p = ParseWhitespace();
        switch (p)
        {
            case '}':
                EatChar();
                return;
            case ',':
                throw PeekError(Code.TrailingComma);
            case < 0:
                throw PeekError(Code.EofWhileParsingObject);
            default:
                throw PeekError(Code.TrailingCharacters);
        }
    }

    // ---- typed deserialization (serde derive) ----

    private static string Unexpected(JsonNum n) => n.Kind switch
    {
        JsonNumKind.U64 => $"integer `{n.U}`",
        JsonNumKind.I64 => $"integer `{n.I}`",
        _ => $"floating point `{WithDecimalPoint(n.F)}`",
    };

    private static string WithDecimalPoint(double f)
    {
        var s = RustFmt.F64(f);
        return double.IsFinite(f) && !s.Contains('.') ? s + ".0" : s;
    }

    /// <summary>serde_json's peek_invalid_type: consume the offending value and build "invalid type" (positioned).</summary>
    private Exception PeekInvalidType(string exp)
    {
        string unexpected;
        switch (PeekOrNull())
        {
            case 'n':
                EatChar();
                ParseIdent("ull");
                unexpected = "null";
                break;
            case 't':
                EatChar();
                ParseIdent("rue");
                unexpected = "boolean `true`";
                break;
            case 'f':
                EatChar();
                ParseIdent("alse");
                unexpected = "boolean `false`";
                break;
            case '-':
                EatChar();
                unexpected = Unexpected(ParseInteger(false));
                break;
            case >= '0' and <= '9':
                unexpected = Unexpected(ParseInteger(true));
                break;
            case '"':
                EatChar();
                unexpected = $"string {RustFmt.DebugStr(ParseStr())}";
                break;
            case '[':
                unexpected = "sequence";
                break;
            case '{':
                unexpected = "map";
                break;
            default:
                throw PeekError(Code.ExpectedSomeValue);
        }
        return FixPosition(new CustomError($"invalid type: {unexpected}, expected {exp}"));
    }

    private string DeserializeString()
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingValue);
        if (peek != '"') throw PeekInvalidType("a string");
        EatChar();
        return ParseStr();
    }

    private T? DeserializeOption<T>(Func<T> some) where T : class
    {
        if (ParseWhitespace() == 'n')
        {
            EatChar();
            ParseIdent("ull");
            return null;
        }
        return some();
    }

    private List<string> DeserializeStringSeq()
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingValue);
        if (peek != '[') throw PeekInvalidType("a sequence");
        CheckRecursionEnter();
        EatChar();
        var r = new List<string>();
        Exception? err = null;
        try
        {
            var first = true;
            while (HasNextElement(ref first)) r.Add(DeserializeString());
        }
        catch (Exception e) when (e is SerdeJsonException or CustomError)
        {
            err = e;
        }
        _remainingDepth++;
        if (err != null)
        {
            try
            {
                EndSeq();
            }
            catch (SerdeJsonException)
            {
            }
            throw FixPosition(err);
        }
        EndSeq();
        return r;
    }

    private static readonly string[] RegexExtFields = ["substring_chunks", "substring_words", "substring_chars"];

    private RegexExt DeserializeRegexExt()
    {
        var peek = ParseWhitespace();
        if (peek < 0) throw PeekError(Code.EofWhileParsingValue);
        var r = new RegexExt();
        if (peek is not ('[' or '{')) throw PeekInvalidType("struct RegexExt");
        CheckRecursionEnter();
        EatChar();
        Exception? err = null;
        try
        {
            if (peek == '[')
            {
                var first = true;
                for (var i = 0; i < 3; i++)
                {
                    if (!HasNextElement(ref first)) throw new CustomError($"invalid length {i}, expected struct RegexExt with 3 elements");
                    switch (i)
                    {
                        case 0: r.SubstringChunks = DeserializeOption(DeserializeStringSeq); break;
                        case 1: r.SubstringWords = DeserializeOption(DeserializeString); break;
                        default: r.SubstringChars = DeserializeOption(DeserializeString); break;
                    }
                }
            }
            else
            {
                var first = true;
                var seen = new bool[3];
                while (HasNextKey(ref first))
                {
                    EatChar();
                    var key = ParseStr();
                    var fi = Array.IndexOf(RegexExtFields, key);
                    if (fi < 0)
                    {
                        throw new CustomError(
                            $"unknown field `{key}`, expected one of {string.Join(", ", RegexExtFields.Select(f => $"`{f}`"))}");
                    }
                    if (seen[fi]) throw new CustomError($"duplicate field `{key}`");
                    seen[fi] = true;
                    ParseObjectColon();
                    switch (fi)
                    {
                        case 0: r.SubstringChunks = DeserializeOption(DeserializeStringSeq); break;
                        case 1: r.SubstringWords = DeserializeOption(DeserializeString); break;
                        default: r.SubstringChars = DeserializeOption(DeserializeString); break;
                    }
                }
            }
        }
        catch (Exception e) when (e is SerdeJsonException or CustomError)
        {
            err = e;
        }
        _remainingDepth++;
        if (err != null)
        {
            // match (ret, self.end_seq()/end_map()): end_* runs (and may consume) before the error is positioned
            try
            {
                if (peek == '[') EndSeq();
                else EndMap();
            }
            catch (SerdeJsonException)
            {
            }
            throw FixPosition(err);
        }
        if (peek == '[') EndSeq();
        else EndMap();
        return r;
    }
}
