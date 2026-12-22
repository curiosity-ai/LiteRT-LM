// Ports of upstream's Rust tool-call parsers (runtime/components/tool_use/rust/fc_parser.rs, python_parser.rs,
// json_parser.rs) and the ANTLR grammars they run (runtime/components/tool_use/antlr/AntlrFc*.g4, AntlrPython*.g4).
//
// Port note: upstream runs ANTLR-generated lexers and parsers with BailErrorStrategy; the port has a lexer with the
// same rules (longest match, the earlier rule on ties, unrecognized characters skipped like ANTLR's default lexer
// recovery) and a recursive-descent parser per grammar. The parsed tool calls match; error messages differ (upstream's
// are antlr4rust debug strings).
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LiteRT.LM.Components.ToolUse;

internal readonly record struct LexToken(int Type, string Text);

/// <summary>A lexer with ANTLR semantics over rules that report, at a position, the length of their longest complete
/// match (accept) and of the longest input they could still be in the middle of (viable, at least accept).</summary>
internal static class AntlrLikeLexer
{
    public delegate (int Accept, int Viable) Rule(string s, int pos);

    /// <summary>Tokenizes <paramref name="text"/>; <paramref name="skip"/> marks rule types whose tokens are dropped.</summary>
    /// <remarks>Like ANTLR's LexerATNSimulator: the longest accepted match wins (the earlier rule on ties). Without one,
    /// the simulator has consumed the longest viable prefix when it fails, reports a token recognition error, and
    /// Lexer.recover consumes one more character (unless at the end of the input).</remarks>
    public static List<LexToken> Tokenize(string text, IReadOnlyList<Rule> rules, IReadOnlySet<int> skip)
    {
        var tokens = new List<LexToken>();
        int pos = 0;
        while (pos < text.Length)
        {
            int best = -1, bestLen = 0, viable = 0;
            for (int r = 0; r < rules.Count; r++)
            {
                var (accept, v) = rules[r](text, pos);
                if (accept > bestLen)
                {
                    best = r;
                    bestLen = accept;
                }
                viable = Math.Max(viable, v);
            }
            if (best < 0)
            {
                int skipLen = viable + (pos + viable < text.Length ? 1 : 0);
                pos += Math.Max(skipLen, 1);
                continue;
            }
            if (!skip.Contains(best)) tokens.Add(new LexToken(best, text.Substring(pos, bestLen)));
            pos += bestLen;
        }
        return tokens;
    }

    public static Rule Literal(params string[] alternatives) => (s, p) =>
    {
        int accept = 0, viable = 0;
        foreach (var a in alternatives)
        {
            int n = 0;
            while (n < a.Length && p + n < s.Length && s[p + n] == a[n]) n++;
            viable = Math.Max(viable, n);
            if (n == a.Length) accept = Math.Max(accept, n);
        }
        return (accept, viable);
    };

    /// <summary>A rule without partial states (every consumed character keeps the match complete).</summary>
    public static Rule Simple(Func<string, int, int> match) => (s, p) =>
    {
        int n = match(s, p);
        return (n, n);
    };

    public static bool IsDigit(char c) => c is >= '0' and <= '9';
    public static bool IsAsciiLetter(char c) => c is >= 'a' and <= 'z' or >= 'A' and <= 'Z';
}

internal sealed class ToolCallParseException(string message) : Exception(message);

/// <summary>Recursive-descent helpers over a token list (BailErrorStrategy: any mismatch fails the parse).</summary>
internal sealed class TokenCursor(List<LexToken> tokens)
{
    private int _pos;

    public int Peek(int k = 0) => _pos + k < tokens.Count ? tokens[_pos + k].Type : -1;

    public bool AtEnd => _pos >= tokens.Count;

    public LexToken Expect(int type)
    {
        if (_pos >= tokens.Count || tokens[_pos].Type != type)
            throw new ToolCallParseException(_pos >= tokens.Count ? "unexpected end of input" : $"mismatched input '{tokens[_pos].Text}'");
        return tokens[_pos++];
    }

    public bool Skip(int type)
    {
        if (Peek() != type) return false;
        _pos++;
        return true;
    }

    public LexToken Next() => _pos < tokens.Count ? tokens[_pos++] : throw new ToolCallParseException("unexpected end of input");
}

/// <summary>fc_parser.rs: "call:name{key:value,...}" with &lt;escape&gt;-delimited strings.</summary>
public static class FcParser
{
    private const int OpenBrace = 0, CloseBrace = 1, OpenBracket = 2, CloseBracket = 3, Comma = 4, Colon = 5, Escape = 6, Boolean = 7,
        NullLiteral = 8, Number = 9, EscapedString = 10, Call = 11, Id = 12, Ws = 13;

    private static readonly string[] EscapeTokens = ["<escape>", "<|\"|>"];

    private static int MatchEscape(string s, int p)
    {
        foreach (var e in EscapeTokens)
            if (p + e.Length <= s.Length && string.CompareOrdinal(s, p, e, 0, e.Length) == 0) return e.Length;
        return 0;
    }

    private static readonly AntlrLikeLexer.Rule EscapeRule = AntlrLikeLexer.Literal(EscapeTokens);

    // NUMBER : '-'? INT ( FRAC | EXP )? | '-'? FRAC | '-'? EXP ;
    // fragment INT : '0' | [1-9] [0-9]*; FRAC : '.' [0-9]+; EXP : [eE] [+-]? [0-9]+;
    private static (int Accept, int Viable) MatchNumber(string s, int p)
    {
        int start = p, accept = 0, viable = 0;
        if (p < s.Length && s[p] == '-')
        {
            p++;
            viable = 1;
        }
        // FRAC / EXP from q: returns (accepted end or -1, viable end).
        (int Acc, int Via) Frac(int q)
        {
            if (q >= s.Length || s[q] != '.') return (-1, q);
            int r = q + 1;
            while (r < s.Length && AntlrLikeLexer.IsDigit(s[r])) r++;
            return r > q + 1 ? (r, r) : (-1, q + 1);
        }
        (int Acc, int Via) Exp(int q)
        {
            if (q >= s.Length || s[q] is not ('e' or 'E')) return (-1, q);
            int r = q + 1;
            if (r < s.Length && s[r] is '+' or '-') r++;
            int d = r;
            while (r < s.Length && AntlrLikeLexer.IsDigit(s[r])) r++;
            return r > d ? (r, r) : (-1, r);
        }
        void Take((int Acc, int Via) m)
        {
            if (m.Acc >= 0) accept = Math.Max(accept, m.Acc - start);
            viable = Math.Max(viable, m.Via - start);
        }
        int intEnd = -1;
        if (p < s.Length && s[p] == '0') intEnd = p + 1;
        else if (p < s.Length && s[p] is >= '1' and <= '9')
        {
            intEnd = p + 1;
            while (intEnd < s.Length && AntlrLikeLexer.IsDigit(s[intEnd])) intEnd++;
        }
        if (intEnd >= 0)
        {
            Take((intEnd, intEnd));
            Take(Frac(intEnd));
            Take(Exp(intEnd));
        }
        Take(Frac(p));
        Take(Exp(p));
        return (accept, Math.Max(viable, accept));
    }

    // ESCAPED_STRING : ESCAPE .*? ESCAPE ;  (without a closing ESCAPE, `.*?` stays viable to the end of the input)
    private static (int Accept, int Viable) MatchEscapedString(string s, int p)
    {
        int open = MatchEscape(s, p);
        if (open == 0) return (0, EscapeRule(s, p).Viable);
        for (int q = p + open; q < s.Length; q++)
        {
            int close = MatchEscape(s, q);
            if (close > 0) return (q + close - p, q + close - p);
        }
        return (0, s.Length - p);
    }

    private static int MatchId(string s, int p)
    {
        if (p >= s.Length || !(AntlrLikeLexer.IsAsciiLetter(s[p]) || s[p] == '_')) return 0;
        int q = p + 1;
        while (q < s.Length && (AntlrLikeLexer.IsAsciiLetter(s[q]) || AntlrLikeLexer.IsDigit(s[q]) || s[q] is '_' or '.' or '-')) q++;
        return q - p;
    }

    private static int MatchWs(string s, int p)
    {
        int q = p;
        while (q < s.Length && s[q] is ' ' or '\t' or '\n' or '\r') q++;
        return q - p;
    }

    private static readonly AntlrLikeLexer.Rule[] Rules =
    [
        AntlrLikeLexer.Literal("{"), AntlrLikeLexer.Literal("}"), AntlrLikeLexer.Literal("["), AntlrLikeLexer.Literal("]"),
        AntlrLikeLexer.Literal(","), AntlrLikeLexer.Literal(":"), EscapeRule, AntlrLikeLexer.Literal("true", "false"),
        AntlrLikeLexer.Literal("null"), MatchNumber, MatchEscapedString, AntlrLikeLexer.Literal("call"), AntlrLikeLexer.Simple(MatchId),
        AntlrLikeLexer.Simple(MatchWs),
    ];

    private static readonly HashSet<int> SkipTypes = [Ws];

    private static string StripEscapeTokens(string text)
    {
        string s = text;
        if (s.StartsWith("<escape>", StringComparison.Ordinal)) s = s["<escape>".Length..];
        if (s.EndsWith("<escape>", StringComparison.Ordinal)) s = s[..^"<escape>".Length];
        if (s.StartsWith("<|\"|>", StringComparison.Ordinal)) s = s["<|\"|>".Length..];
        if (s.EndsWith("<|\"|>", StringComparison.Ordinal)) s = s[..^"<|\"|>".Length];
        return s;
    }

    /// <summary>parse_fc_expression: the tool calls of one "call:..." expression.</summary>
    public static JsonArray Parse(string text)
    {
        if (text.Length == 0) return [];
        var c = new TokenCursor(AntlrLikeLexer.Tokenize(text, Rules, SkipTypes));
        try
        {
            // start : functionCall EOF; functionCall: CALL COLON ID object?;
            c.Expect(Call);
            c.Expect(Colon);
            string name = c.Expect(Id).Text;
            JsonNode args = c.Peek() == OpenBrace ? ParseObject(c) : new JsonObject();
            if (!c.AtEnd) throw new ToolCallParseException("extraneous input");
            return [new JsonObject { ["name"] = name, ["arguments"] = args }];
        }
        catch (ToolCallParseException e)
        {
            throw new FormatException(e.Message);
        }
    }

    private static JsonObject ParseObject(TokenCursor c)
    {
        c.Expect(OpenBrace);
        var map = new JsonObject();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        if (c.Peek() != CloseBrace)
        {
            while (true)
            {
                string key = c.Expect(Id).Text;
                c.Expect(Colon);
                var value = ParseValue(c);
                if (key.Length == 0) throw new ToolCallParseException("Object key is empty");
                if (seen.Add(key)) map[key] = value; // duplicate keys are ignored (the first wins)
                if (!c.Skip(Comma)) break;
            }
        }
        c.Expect(CloseBrace);
        return map;
    }

    private static JsonNode? ParseValue(TokenCursor c)
    {
        switch (c.Peek())
        {
            case EscapedString: return JsonValue.Create(StripEscapeTokens(c.Next().Text));
            case Number: return ParsedNumber(c.Next().Text);
            case Boolean: return JsonValue.Create(c.Next().Text == "true");
            case NullLiteral:
                c.Next();
                return null;
            case OpenBrace: return ParseObject(c);
            case OpenBracket:
            {
                c.Next();
                var list = new JsonArray();
                if (c.Peek() != CloseBracket)
                {
                    while (true)
                    {
                        list.Add(ParseValue(c));
                        if (!c.Skip(Comma)) break;
                    }
                }
                c.Expect(CloseBracket);
                return list;
            }
            default:
                throw new ToolCallParseException(c.AtEnd ? "unexpected end of input" : "no viable alternative");
        }
    }

    /// <summary>A number as the Rust parsers convert it: i64 if it parses as one, else f64.</summary>
    internal static JsonNode? ParsedNumber(string text)
    {
        if (long.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long l)) return JsonValue.Create(l);
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double d))
            return double.IsFinite(d) ? JsonValue.Create(d) : null; // serde_json turns non-finite floats into null
        throw new ToolCallParseException($"Failed to parse number: {text}");
    }
}

/// <summary>python_parser.rs: Python call expressions "f(a=1, b='x')" or a list of them.</summary>
public static class PythonParser
{
    private const int Eq = 0, ColonT = 1, Sep = 2, OpenPar = 3, ClosePar = 4, OpenBrace = 5, CloseBrace = 6, ListOpen = 7, ListClose = 8,
        Bool = 9, Int = 10, Float = 11, Str = 12, None = 13, Name = 14, Ws = 15;

    // INT: '-'? [0-9]+;
    private static (int Accept, int Viable) MatchInt(string s, int p)
    {
        int q = p;
        if (q < s.Length && s[q] == '-') q++;
        int d = q;
        while (q < s.Length && AntlrLikeLexer.IsDigit(s[q])) q++;
        return q > d ? (q - p, q - p) : (0, q - p);
    }

    // FLOAT: '-'? [0-9]+[.][0-9]* | '-'? [0-9]*[.][0-9]+;
    private static (int Accept, int Viable) MatchFloat(string s, int p)
    {
        int q = p;
        if (q < s.Length && s[q] == '-') q++;
        int intStart = q;
        while (q < s.Length && AntlrLikeLexer.IsDigit(s[q])) q++;
        int intLen = q - intStart;
        if (q >= s.Length || s[q] != '.') return (0, q - p);
        q++;
        int fracStart = q;
        while (q < s.Length && AntlrLikeLexer.IsDigit(s[q])) q++;
        int fracLen = q - fracStart;
        if (intLen == 0 && fracLen == 0) return (0, q - p);
        return (q - p, q - p);
    }

    // STRING : '"' ( ~["\\] | [\\]. )* '"' | '\'' ( ~['\\] | [\\]. )* '\'' ;
    private static (int Accept, int Viable) MatchString(string s, int p)
    {
        if (p >= s.Length || s[p] is not ('"' or '\'')) return (0, 0);
        char q = s[p];
        int i = p + 1;
        while (i < s.Length)
        {
            if (s[i] == '\\')
            {
                if (i + 1 >= s.Length) return (0, s.Length - p);
                i += char.IsHighSurrogate(s[i + 1]) && i + 2 < s.Length ? 3 : 2;
                continue;
            }
            if (s[i] == q) return (i + 1 - p, i + 1 - p);
            i++;
        }
        // An unterminated string stays viable to the end of the input.
        return (0, s.Length - p);
    }

    private static int MatchName(string s, int p)
    {
        if (p >= s.Length || !(AntlrLikeLexer.IsAsciiLetter(s[p]) || s[p] == '_')) return 0;
        int q = p + 1;
        while (q < s.Length && (AntlrLikeLexer.IsAsciiLetter(s[q]) || AntlrLikeLexer.IsDigit(s[q]) || s[q] == '_')) q++;
        return q - p;
    }

    private static int MatchWs(string s, int p)
    {
        int q = p;
        while (q < s.Length && s[q] is ' ' or '\t' or '\n' or '\r') q++;
        return q - p;
    }

    private static readonly AntlrLikeLexer.Rule[] Rules =
    [
        AntlrLikeLexer.Literal("="), AntlrLikeLexer.Literal(":"), AntlrLikeLexer.Literal(","), AntlrLikeLexer.Literal("("),
        AntlrLikeLexer.Literal(")"), AntlrLikeLexer.Literal("{"), AntlrLikeLexer.Literal("}"), AntlrLikeLexer.Literal("["),
        AntlrLikeLexer.Literal("]"), AntlrLikeLexer.Literal("True", "False"), MatchInt, MatchFloat, MatchString,
        AntlrLikeLexer.Literal("None"), AntlrLikeLexer.Simple(MatchName), AntlrLikeLexer.Simple(MatchWs),
    ];

    private static readonly HashSet<int> SkipTypes = [Ws];

    private static string StripQuotes(string s)
    {
        if (s.Length >= 2 && ((s[0] == '"' && s[^1] == '"') || (s[0] == '\'' && s[^1] == '\''))) return s[1..^1];
        return s;
    }

    /// <summary>parse_python_expression.</summary>
    public static JsonArray Parse(string text)
    {
        if (text.Length == 0) return [];
        var c = new TokenCursor(AntlrLikeLexer.Tokenize(text, Rules, SkipTypes));
        try
        {
            // main: expr EOF; expr: functionCall+ | functionCallList;
            var calls = new JsonArray();
            if (c.Peek() == ListOpen)
            {
                c.Next();
                if (!c.Skip(ListClose))
                {
                    while (true)
                    {
                        calls.Add(ParseFunctionCall(c));
                        if (!c.Skip(Sep)) break;
                        if (c.Peek() == ListClose) break; // trailing separator
                    }
                    c.Expect(ListClose);
                }
            }
            else
            {
                do calls.Add(ParseFunctionCall(c));
                while (c.Peek() == Name);
            }
            if (!c.AtEnd) throw new ToolCallParseException("extraneous input");
            return calls;
        }
        catch (ToolCallParseException e)
        {
            throw new FormatException(e.Message);
        }
    }

    /// <summary>The arguments of NAME '(' argValExpr? ')' (argValExpr: argVal (SEP argVal)* SEP?).</summary>
    private static (string Name, JsonObject Args) ParseCall(TokenCursor c, bool rejectDuplicates)
    {
        string name = c.Expect(Name).Text;
        c.Expect(OpenPar);
        var args = new JsonObject();
        if (!c.Skip(ClosePar))
        {
            var parsed = new List<(string, JsonNode?)>();
            while (true)
            {
                string key = c.Expect(Name).Text;
                c.Expect(Eq);
                parsed.Add((key, ParseValue(c)));
                if (!c.Skip(Sep)) break;
                if (c.Peek() == ClosePar) break;
            }
            c.Expect(ClosePar);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            foreach (var (k, v) in parsed)
            {
                if (!seen.Add(k)) throw new ToolCallParseException($"Duplicate key: {k}");
                args[k] = v;
            }
        }
        return (name, args);
    }

    private static JsonObject ParseFunctionCall(TokenCursor c)
    {
        var (name, args) = ParseCall(c, true);
        return new JsonObject { ["name"] = name, ["arguments"] = args };
    }

    private static JsonNode? ParseValue(TokenCursor c)
    {
        switch (c.Peek())
        {
            case Int:
            {
                string t = c.Next().Text;
                return long.TryParse(t, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long v)
                    ? JsonValue.Create(v) : throw new ToolCallParseException($"Invalid int: {t}");
            }
            case Float:
            {
                string t = c.Next().Text;
                return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d)
                    ? (double.IsFinite(d) ? JsonValue.Create(d) : null) : throw new ToolCallParseException($"Invalid float: {t}");
            }
            case Str: return JsonValue.Create(StripQuotes(c.Next().Text));
            case Bool: return JsonValue.Create(c.Next().Text == "True");
            case None:
                c.Next();
                return null;
            case ListOpen:
            {
                c.Next();
                var list = new JsonArray();
                if (c.Peek() != ListClose)
                {
                    while (true)
                    {
                        list.Add(ParseValue(c));
                        if (!c.Skip(Sep)) break;
                        if (c.Peek() == ListClose) break;
                    }
                }
                c.Expect(ListClose);
                return list;
            }
            case OpenBrace:
            {
                c.Next();
                var map = new JsonObject();
                var seen = new HashSet<string>(StringComparer.Ordinal);
                if (c.Peek() != CloseBrace)
                {
                    while (true)
                    {
                        string key = StripQuotes(c.Expect(Str).Text);
                        c.Expect(ColonT);
                        var value = ParseValue(c);
                        if (seen.Add(key)) map[key] = value; // duplicate keys are ignored
                        if (!c.Skip(Sep)) break;
                        if (c.Peek() == CloseBrace) break;
                    }
                }
                c.Expect(CloseBrace);
                return map;
            }
            case Name:
            {
                // object: NAME '(' argValExpr? ')' -> {"__type__": NAME, args...}
                var (name, args) = ParseCall(c, true);
                var obj = new JsonObject { ["__type__"] = name };
                foreach (var (k, v) in args.ToList())
                {
                    args.Remove(k);
                    obj[k] = v;
                }
                return obj;
            }
            default:
                throw new ToolCallParseException(c.AtEnd ? "unexpected end of input" : "no viable alternative");
        }
    }
}

/// <summary>json_parser.rs: a JSON tool call or array of tool calls ({"name": ..., "arguments" | "args": {...}}).</summary>
public static class JsonToolCallParser
{
    private static readonly JsonDocumentOptions Options = new() { MaxDepth = 128 };

    /// <summary>Converts a JSON value like serde_json (and the FFI to nlohmann) does: duplicate keys keep their first
    /// position and the last value; integers that fit in i64 stay integers, other numbers become f64.</summary>
    private static JsonNode? Convert(JsonElement e)
    {
        switch (e.ValueKind)
        {
            case JsonValueKind.Object:
            {
                var o = new JsonObject();
                foreach (var p in e.EnumerateObject()) o[p.Name] = Convert(p.Value);
                return o;
            }
            case JsonValueKind.Array:
            {
                var a = new JsonArray();
                foreach (var x in e.EnumerateArray()) a.Add(Convert(x));
                return a;
            }
            case JsonValueKind.String: return JsonValue.Create(e.GetString());
            case JsonValueKind.Number:
            {
                // serde_json reads integers as i64 / u64 ("-0" as the float -0.0); the FFI to nlohmann keeps i64 values
                // as integers and converts everything else with as_f64.
                string raw = e.GetRawText();
                bool integer = !raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E');
                if (integer && e.TryGetInt64(out long l) && !(l == 0 && raw.StartsWith('-'))) return JsonValue.Create(l);
                return JsonValue.Create(e.GetDouble());
            }
            case JsonValueKind.True: return JsonValue.Create(true);
            case JsonValueKind.False: return JsonValue.Create(false);
            default: return null;
        }
    }

    /// <summary>parse_json_expression.</summary>
    public static JsonArray Parse(string text)
    {
        JsonNode? root;
        try
        {
            using var doc = JsonDocument.Parse(text, Options);
            root = Convert(doc.RootElement);
        }
        catch (JsonException e)
        {
            throw new FormatException(e.Message);
        }
        var items = root is JsonArray arr ? arr.ToList() : [root];
        var calls = new JsonArray();
        foreach (var item in items)
        {
            if (item is not JsonObject map) continue;
            string name = map["name"] is JsonValue nv && nv.TryGetValue(out string? n) ? n : "";
            if (name.Length == 0) throw new FormatException("Tool call missing name.");
            var args = map.ContainsKey("arguments") ? map["arguments"] : map.ContainsKey("args") ? map["args"] : null;
            bool hasArgs = map.ContainsKey("arguments") || map.ContainsKey("args");
            JsonNode argsNode;
            if (!hasArgs) argsNode = new JsonObject();
            else if (args is JsonObject ao) argsNode = ao.DeepClone();
            else throw new FormatException("Tool call arguments are not an object.");
            calls.Add(new JsonObject { ["name"] = name, ["arguments"] = argsNode });
        }
        return calls;
    }
}

/// <summary>SyntaxType (parser_utils.h).</summary>
public enum SyntaxType { Unknown, Python, Json, Fc, Regex }

/// <summary>RegexParserOptions (regex_parser_utils.h).</summary>
public sealed class RegexParserOptions
{
    public System.Text.RegularExpressions.Regex? ToolCallRegex { get; set; }
    public System.Text.RegularExpressions.Regex? ArgumentRegex { get; set; }
    public JsonNode? Tools { get; set; }
}

/// <summary>ParserOptions (parser_utils.h).</summary>
public sealed class ParserOptions
{
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = "";
    public bool ReturnErrorOnParseFailure { get; set; } = true;
    public RegexParserOptions? RegexOptions { get; set; }
    public string FcEscapeTag { get; set; } = "";
    public string JsonPayloadMarker { get; set; } = "";

    public ParserOptions Clone() => (ParserOptions)MemberwiseClone();
}

/// <summary>Port of runtime/components/tool_use/parser_utils.cc and regex_parser_utils.cc.</summary>
public static class ToolCallParsing
{
    private const string FcCanonicalEscape = "<escape>";

    public static SyntaxType GetSyntaxType(string syntaxType) => syntaxType switch
    {
        "python" => SyntaxType.Python,
        "json" => SyntaxType.Json,
        "fc" => SyntaxType.Fc,
        "regex" => SyntaxType.Regex,
        _ => SyntaxType.Unknown,
    };

    private static string StripAscii(string s) => s.Trim(' ', '\t', '\n', '\v', '\f', '\r');

    private static void UpdatePythonQuoteState(string line, ref char openQuote)
    {
        for (int i = 0; i < line.Length; i++)
        {
            char c = line[i];
            if (openQuote == '\0')
            {
                if (c is '"' or '\'') openQuote = c;
            }
            else if (c == '\\') i++;
            else if (c == openQuote) openQuote = '\0';
        }
    }

    /// <summary>FilterLines: lines that fully match the tool-code regex become its first capture.</summary>
    private static string FilterLines(string input, System.Text.RegularExpressions.Regex regex, bool skipPythonQuotedLines)
    {
        var captured = new List<string>();
        char openQuote = '\0';
        foreach (string line in input.Split('\n'))
        {
            var m = (!skipPythonQuotedLines || openQuote == '\0') ? regex.Match(StripAscii(line)) : System.Text.RegularExpressions.Match.Empty;
            captured.Add(m.Success ? m.Groups[1].Value : line);
            if (skipPythonQuotedLines) UpdatePythonQuoteState(captured[^1], ref openQuote);
        }
        return string.Join("\n", captured);
    }

    /// <summary>A regex anchored at both ends, like RE2::FullMatch.</summary>
    private static System.Text.RegularExpressions.Regex FullMatchRegex(string pattern) =>
        new(@"\A(?:" + pattern + @")\z", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    /// <summary>ParseTextAndToolCalls: splits a response into text content and the tool calls of its fenced blocks.</summary>
    /// <exception cref="LiteRtLmException">InvalidArgument when a block fails to parse and
    /// <see cref="ParserOptions.ReturnErrorOnParseFailure"/> is set.</exception>
    public static JsonObject ParseTextAndToolCalls(string response, string codeFenceStart, string codeFenceEnd, SyntaxType syntaxType,
        ParserOptions? options = null)
    {
        options ??= new ParserOptions();
        var result = new JsonObject();
        void AddContent(JsonObject item)
        {
            if (result["content"] is not JsonArray a)
            {
                a = new JsonArray();
                result["content"] = a;
            }
            a.Add(item);
        }
        void AddToolCall(JsonNode call)
        {
            if (result["tool_calls"] is not JsonArray a)
            {
                a = new JsonArray();
                result["tool_calls"] = a;
            }
            a.Add(new JsonObject { ["type"] = "function", ["function"] = call });
        }
        if (response.Length == 0)
        {
            AddContent(new JsonObject { ["type"] = "text", ["text"] = "" });
            return result;
        }
        // TextAndToolCodeRegex: (?ms)(.*?)START(.*?)END, consumed from the start of the remaining text.
        string start = options.EscapeFenceStrings ? System.Text.RegularExpressions.Regex.Escape(codeFenceStart) : codeFenceStart;
        string end = options.EscapeFenceStrings ? System.Text.RegularExpressions.Regex.Escape(codeFenceEnd) : codeFenceEnd;
        System.Text.RegularExpressions.Regex regex;
        try
        {
            regex = new System.Text.RegularExpressions.Regex(@"\G(?ms)(.*?)" + start + "(.*?)" + end, System.Text.RegularExpressions.RegexOptions.CultureInvariant);
        }
        catch (ArgumentException e)
        {
            throw LiteRtLmException.InvalidArgument($"Invalid regex: {start} error: {e.Message}");
        }
        System.Text.RegularExpressions.Regex? toolCodeRegex = null;
        if (options.ToolCodeRegex.Length > 0)
        {
            try { toolCodeRegex = FullMatchRegex(options.ToolCodeRegex); }
            catch (ArgumentException) { throw LiteRtLmException.InvalidArgument($"Invalid tool_code_regex: {options.ToolCodeRegex}"); }
        }
        int pos = 0;
        while (true)
        {
            var m = regex.Match(response, pos);
            if (!m.Success || (m.Length == 0 && pos >= response.Length)) break;
            pos = m.Index + m.Length;
            string text = m.Groups[1].Value;
            string codeBlock = m.Groups[2].Value;
            if (text.Length > 0) AddContent(new JsonObject { ["type"] = "text", ["text"] = text });
            if (toolCodeRegex is not null) codeBlock = FilterLines(codeBlock, toolCodeRegex, syntaxType == SyntaxType.Python);
            if (codeBlock.Length > 0)
            {
                JsonArray toolCalls;
                try
                {
                    switch (syntaxType)
                    {
                        case SyntaxType.Python:
                            toolCalls = PythonParser.Parse(codeBlock);
                            break;
                        case SyntaxType.Json:
                        {
                            string payload = codeBlock;
                            if (options.JsonPayloadMarker.Length > 0)
                            {
                                int markerPos = payload.IndexOf(options.JsonPayloadMarker, StringComparison.Ordinal);
                                if (markerPos < 0) continue;
                                payload = StripAscii(payload[(markerPos + options.JsonPayloadMarker.Length)..]);
                            }
                            toolCalls = JsonToolCallParser.Parse(payload);
                            break;
                        }
                        case SyntaxType.Fc:
                            toolCalls = FcParser.Parse(options.FcEscapeTag.Length == 0 ? codeBlock : codeBlock.Replace(options.FcEscapeTag, FcCanonicalEscape));
                            break;
                        case SyntaxType.Regex:
                            toolCalls = ParseRegexExpression(codeBlock, options.RegexOptions);
                            break;
                        default:
                            throw LiteRtLmException.InvalidArgument($"Unsupported syntax type: {(int)syntaxType}");
                    }
                }
                catch (FormatException e)
                {
                    if (options.ReturnErrorOnParseFailure)
                        throw LiteRtLmException.InvalidArgument($"Failed to parse tool calls from code block: {codeBlock}\nfull response: {response}\nerror: {e.Message}");
                    AddContent(new JsonObject { ["type"] = "text", ["text"] = codeBlock, ["error"] = $"Failed to parse tool calls: {e.Message}" });
                    continue;
                }
                foreach (var call in toolCalls) AddToolCall(call!.DeepClone());
            }
            if (m.Length == 0) break;
        }
        if (pos < response.Length) AddContent(new JsonObject { ["type"] = "text", ["text"] = response[pos..] });
        return result;
    }

    private static bool IsStringParameter(JsonNode? tools, string functionName, string paramKey)
    {
        if (tools is not JsonArray arr) return false;
        foreach (var tool in arr)
        {
            if (tool is not JsonObject t) continue;
            var function = t["function"] as JsonObject ?? t;
            if (function["name"] is not JsonValue nv || !nv.TryGetValue(out string? name) || name != functionName) continue;
            if (function["parameters"] is not JsonObject parameters || parameters["properties"] is not JsonObject properties) continue;
            if (properties[paramKey] is not JsonObject prop) continue;
            if (prop["type"] is JsonValue tv && tv.TryGetValue(out string? type)) return string.Equals(type, "string", StringComparison.OrdinalIgnoreCase);
        }
        return false;
    }

    /// <summary>nlohmann::ordered_json::parse without exceptions: null when the text is not JSON.</summary>
    private static JsonNode? TryParseJson(string text, out bool ok)
    {
        try
        {
            using var doc = JsonDocument.Parse(text, new JsonDocumentOptions { MaxDepth = 1024 });
            ok = true;
            return JsonNode.Parse(doc.RootElement.GetRawText(), documentOptions: new JsonDocumentOptions { MaxDepth = 1024 }) is { } n ? n : null;
        }
        catch (JsonException)
        {
            ok = false;
            return null;
        }
        catch (ArgumentException)
        {
            // Duplicate keys: nlohmann keeps the last value.
            ok = true;
            return LastWins(text);
        }
    }

    private static JsonNode? LastWins(string text)
    {
        using var doc = JsonDocument.Parse(text);
        return Convert(doc.RootElement);

        static JsonNode? Convert(JsonElement e) => e.ValueKind switch
        {
            JsonValueKind.Object => ToObject(e),
            JsonValueKind.Array => new JsonArray(e.EnumerateArray().Select(Convert).ToArray()),
            JsonValueKind.Null => null,
            _ => JsonNode.Parse(e.GetRawText()),
        };

        static JsonObject ToObject(JsonElement e)
        {
            var o = new JsonObject();
            foreach (var p in e.EnumerateObject()) o[p.Name] = Convert(p.Value);
            return o;
        }
    }

    /// <summary>ParseRegexExpression: tool calls matched by the configured regexes.</summary>
    public static JsonArray ParseRegexExpression(string text, RegexParserOptions? options)
    {
        if (StripAscii(text).Length == 0) return [];
        if (options?.ToolCallRegex is null) throw new FormatException("regex_options.tool_call_regex must be provided for kRegex syntax.");
        var calls = new JsonArray();
        int pos = 0;
        while (true)
        {
            var m = options.ToolCallRegex.Match(text, pos);
            if (!m.Success) break;
            pos = m.Length == 0 ? m.Index + 1 : m.Index + m.Length;
            string name = StripAscii(m.Groups[1].Value);
            string argumentsBlock = m.Groups[2].Value;
            var args = new JsonObject();
            var call = new JsonObject { ["name"] = name, ["arguments"] = args };
            if (options.ArgumentRegex is null)
            {
                string trimmed = StripAscii(argumentsBlock);
                if (trimmed.Length > 0)
                {
                    var parsed = TryParseJson(trimmed, out bool ok);
                    if (!ok || parsed is not JsonObject po) throw new FormatException($"Failed to parse JSON arguments: {argumentsBlock}");
                    call["arguments"] = po;
                }
            }
            else
            {
                int ap = 0;
                while (true)
                {
                    var am = options.ArgumentRegex.Match(argumentsBlock, ap);
                    if (!am.Success) break;
                    ap = am.Length == 0 ? am.Index + 1 : am.Index + am.Length;
                    string key = StripAscii(am.Groups[1].Value);
                    string value = am.Groups[2].Value;
                    if (IsStringParameter(options.Tools, name, key))
                    {
                        args[key] = value;
                        continue;
                    }
                    var parsed = TryParseJson(value, out bool ok);
                    args[key] = ok ? parsed : JsonValue.Create(value);
                    if (ap > argumentsBlock.Length) break;
                }
            }
            calls.Add(call);
            if (pos > text.Length) break;
        }
        if (calls.Count == 0) throw new FormatException($"Failed to match tool_call_regex in code block: {text}");
        return calls;
    }
}
