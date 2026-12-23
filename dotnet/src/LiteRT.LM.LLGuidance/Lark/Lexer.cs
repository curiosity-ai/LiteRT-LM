// Port of llguidance-1.9.1/src/lark/lexer.rs (lexer for the Lark grammar syntax, built on llguidance's own lexer).

using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.Json;

namespace LiteRT.LM.LLGuidance.Lark;

internal enum Token
{
    KwIgnore,
    KwImport,
    KwOverride,
    KwDeclare,
    KwJson,
    KwRegex,
    KwLLGuidance,
    KwIf,
    KwLark,
    Colon,
    DoubleColon, // ::
    Equals,
    Comma,
    Dot,
    DotDot,
    Arrow,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Tilde,
    Hash,
    Underscore, // _ (is not a rule)
    // regexps
    Op, // + * ?
    String,
    Regexp,
    Rule,
    Token,
    Number,
    HexNumber,
    Newline,
    VBar,
    And, // &
    SpecialToken, // <something>
    GrammarRef, // @grammar_id or @7
    // special
    SKIP,
    EOF,
}

internal static class TokenInfo
{
    public static readonly (Token Tok, string Lit)[] LiteralTokens =
    [
        (Token.Arrow, "->"),
        (Token.Colon, ":"),
        (Token.Comma, ","),
        (Token.Dot, "."),
        (Token.DotDot, ".."),
        (Token.KwDeclare, "%declare"),
        (Token.KwLLGuidance, "%llguidance"),
        (Token.KwIgnore, "%ignore"),
        (Token.KwImport, "%import"),
        (Token.KwOverride, "%override"),
        (Token.KwJson, "%json"),
        (Token.KwRegex, "%regex"),
        (Token.KwLark, "%lark"),
        (Token.KwIf, "%if"),
        (Token.LParen, "("),
        (Token.RParen, ")"),
        (Token.LBrace, "{"),
        (Token.RBrace, "}"),
        (Token.LBracket, "["),
        (Token.RBracket, "]"),
        (Token.Tilde, "~"),
        (Token.VBar, "|"),
        (Token.And, "&"),
        (Token.Equals, "="),
        (Token.Hash, "#"),
        (Token.Underscore, "_"),
        (Token.DoubleColon, "::"),
    ];

    public static readonly (Token Tok, string Rx)[] RegexTokens =
    [
        (Token.Op, @"[+*?]"),
        (Token.Rule, @"!?[_?]?[a-z][_a-z0-9\-]*"),
        (Token.Token, @"_?[A-Z][_A-Z0-9\-]*"),
        // use JSON string syntax
        (Token.String, @"""(\\([\""\\\/bfnrt]|u[a-fA-F0-9]{4}|x[a-fA-F0-9]{2})|[^\""\\\x00-\x1F\x7F])*""(i|)"),
        (Token.Regexp, @"/(\\.|[^/\\])+/[imslux]*"),
        (Token.Number, @"[+-]?[0-9]+(\.[0-9]*)?([eE][+-]?[0-9]+)?"),
        (Token.HexNumber, @"0[xX][0-9a-fA-F]+"),
        (Token.Newline, @"(\r?\n)+[ \t]*"),
        (Token.SpecialToken, @"<[^<>\s]+>"),
        (Token.GrammarRef, @"@[a-zA-Z0-9_\-]+"),
    ];

    /// <summary>Rust <c>impl Display for Token</c>.</summary>
    public static string Display(this Token t)
    {
        foreach (var (tok, lit) in LiteralTokens)
        {
            if (tok == t) return $"'{lit}'";
        }
        return t switch
        {
            Token.Op => "'+' or '*' or '?'",
            Token.Rule => "'rule_name'",
            Token.Token => "'TOKEN_NAME'",
            Token.String => "\"string...\"",
            Token.Regexp => "/regexp.../",
            Token.Number => "a number",
            Token.HexNumber => "a 0x-hex-number",
            Token.Newline => "'\\n'",
            Token.SpecialToken => "<special_token>",
            Token.GrammarRef => "@grammar_name",
            _ => t.ToString(),
        };
    }
}

internal enum LexemeValueKind { None, String, Json, Regex }

internal sealed class LexemeValue
{
    public LexemeValueKind Kind;
    public string Str = "";
    public JsonNode? Json;
    public RegexExt? Regex;

    public static LexemeValue None() => new() { Kind = LexemeValueKind.None };

    public string GetString() =>
        Kind == LexemeValueKind.String ? Str : throw new LLGuidanceException("expected string, got JSON");

    public override string ToString() =>
        Kind == LexemeValueKind.String ? RustFmt.DebugStr(TokTrie.Bytes.LimitStr(Str, 100)) : "{ ...json... }";
}

/// <summary>A lexeme with its token type, value, and position.</summary>
internal sealed class LarkLexeme
{
    public Token Token;
    public LexemeValue Value = LexemeValue.None();
    public int Line;
    public int Column;

    public LarkLexeme Take()
    {
        var r = new LarkLexeme { Token = Token, Value = Value, Line = Line, Column = Column };
        Value = LexemeValue.None();
        return r;
    }
}

internal sealed class Location(int line, int column, string src)
{
    public int Line { get; } = line;
    public int Column { get; } = column;
    public string Src { get; } = src;

    public LLGuidanceException Augment(string err) =>
        err.StartsWith("at ", StringComparison.Ordinal)
            ? new LLGuidanceException(err) // don't add more location info
            : new LLGuidanceException($"at {Line}({Column}): {err}\n{LarkLexer.HighlightLocation(Src, Line, Column)}");
}

internal static class LarkLexer
{
    /// <summary>Rust <c>str::lines()</c>.</summary>
    internal static List<string> RustLines(string src)
    {
        var lines = new List<string>();
        var start = 0;
        for (var i = 0; i < src.Length; i++)
        {
            if (src[i] == '\n')
            {
                var line = src[start..i];
                if (line.EndsWith('\r')) line = line[..^1];
                lines.Add(line);
                start = i + 1;
            }
        }
        if (start < src.Length)
        {
            var line = src[start..];
            if (line.EndsWith('\r')) line = line[..^1];
            lines.Add(line);
        }
        return lines;
    }

    internal static string HighlightLocation(string src, int lineNo, int colNo)
    {
        var lines = RustLines(src);
        var start = Math.Max(0, lineNo - 3); // 2 lines before
        var end = Math.Min(lineNo + 2, lines.Count);
        var result = new StringBuilder();
        for (var i = start; i < end; i++)
        {
            var actualLine = i + 1;
            var prefix = $"{actualLine,4} | ";
            result.Append(prefix).Append(lines[i]).Append('\n');
            if (actualLine == lineNo)
            {
                var marker = new string(' ', Encoding.UTF8.GetByteCount(prefix) + Math.Max(0, colNo - 1)) + "^";
                result.Append(marker).Append('\n');
            }
        }
        return result.ToString();
    }

    private static readonly object CacheLock = new();
    private static (LexerSpec Spec, Lexer Lexer, Dictionary<LexemeIdx, Token> Map, LexemeSet All)? _cache;

    private static (LexerSpec, Lexer, Dictionary<LexemeIdx, Token>, LexemeSet) Build()
    {
        var commentOrWs = @"((#|//)[^\n]*)|[ \t]+";
        var spec = new LexerSpec();
        var cls = spec.SetupLexemeClassWithSkip(SkipSpec.Unbounded(new RegexAst.Regex(commentOrWs)));
        var lexemeIdxToToken = new Dictionary<LexemeIdx, Token> { [spec.SkipId(cls)] = Token.SKIP };
        foreach (var (token, literal) in TokenInfo.LiteralTokens)
        {
            var l = spec.AddSimpleLiteral(token.ToString(), literal, false);
            lexemeIdxToToken[l] = token;
        }
        foreach (var (token, regexp) in TokenInfo.RegexTokens)
        {
            var l = spec.AddGreedyLexeme(token.ToString(), new RegexAst.Regex(regexp), false, null, int.MaxValue);
            lexemeIdxToToken[l] = token;
        }
        var limits = new ParserLimits();
        var lexer = Lexer.From(spec, limits, false);
        return (spec, lexer, lexemeIdxToToken, spec.AllLexemes());
    }

    public static List<LarkLexeme> LexLark(string input0)
    {
        // Port note: Rust builds the lexer for the Lark syntax on every call; it is the same every time, so it is
        // built once here and each call works on a clone of the (lazily grown) DFA.
        Lexer lexer;
        Dictionary<LexemeIdx, Token> lexemeIdxToToken;
        LexemeSet allLexemes;
        lock (CacheLock)
        {
            _cache ??= Build();
            var c = _cache.Value;
            lexer = c.Lexer.Clone();
            lexemeIdxToToken = c.Map;
            allLexemes = c.All;
        }

        var state0 = lexer.StartState(allLexemes);
        var lineNo = 1;
        var columnNo = 1;
        var currLexeme = new LarkLexeme { Token = Token.EOF, Line = 1, Column = 1 };
        var state = state0;
        var lexemes = new List<LarkLexeme>();
        var startIdx = 0;

        var input = input0 + "\n";
        var inputBytes = Encoding.UTF8.GetBytes(input);

        var idx = 0;
        while (idx <= inputBytes.Length)
        {
            var b = (byte)'\n';
            LexerResult res;
            if (idx == inputBytes.Length)
            {
                res = lexer.TryLexemeEnd(state);
            }
            else
            {
                b = inputBytes[idx];
                res = lexer.Advance(state, b, false, null);
            }

            switch (res.Kind)
            {
                case LexerResultKind.Error:
                    throw new LLGuidanceException($"{lineNo}({columnNo}): lexer error\n{HighlightLocation(input, lineNo, columnNo)}");
                case LexerResultKind.SpecialToken:
                    throw new LLGuidanceException($"{lineNo}({columnNo}): lexer special token\n{HighlightLocation(input, lineNo, columnNo)}");
                case LexerResultKind.State:
                    state = res.State;
                    break;
                default:
                {
                    var p = res.Lexeme;
                    var transitionByte = p.ByteNextRow ? p.ByteOpt : null;
                    var lxIdx = lexer.LexemesFromIdx(p.Idx).First()!.Value;

                    var token = lexemeIdxToToken[lxIdx];
                    currLexeme.Token = token;
                    var endIdx = p.ByteNextRow || !p.HasByte ? idx : idx + 1;

                    var rawValue = Encoding.UTF8.GetString(inputBytes, startIdx, endIdx - startIdx);

                    if (token is Token.KwJson or Token.KwLLGuidance or Token.KwRegex)
                    {
                        var inpSlice = inputBytes.AsSpan(endIdx);
                        LexemeValue lexemeValue;
                        int nBytes;
                        if (token == Token.KwRegex)
                        {
                            RegexExt v;
                            try
                            {
                                (v, nBytes) = SerdeJson.ParseRegexExtPrefix(inpSlice);
                            }
                            catch (LLGuidanceException e)
                            {
                                throw new LLGuidanceException($"failed to parse %regex: {e.Message}");
                            }
                            lexemeValue = new LexemeValue { Kind = LexemeValueKind.Regex, Regex = v };
                        }
                        else
                        {
                            JsonNode? v;
                            try
                            {
                                (v, nBytes) = JsonUtil.ParsePrefix(inpSlice);
                            }
                            catch (LLGuidanceException e)
                            {
                                throw new LLGuidanceException($"failed to parse {RustFmt.DebugStr(rawValue)}: {e.Message}");
                            }
                            lexemeValue = new LexemeValue { Kind = LexemeValueKind.Json, Json = v };
                        }

                        startIdx = endIdx;
                        endIdx += nBytes;
                        for (var k = startIdx; k < endIdx - 1; k++)
                        {
                            if (inputBytes[k] == '\n')
                            {
                                lineNo++;
                                columnNo = 1;
                            }
                            else
                            {
                                columnNo++;
                            }
                        }
                        // make sure we account the line ending properly at the end of the loop
                        idx = endIdx - 1;
                        b = inputBytes[idx];
                        currLexeme.Value = lexemeValue;
                    }
                    else
                    {
                        currLexeme.Value = new LexemeValue { Kind = LexemeValueKind.String, Str = rawValue };
                    }

                    startIdx = endIdx;

                    if (currLexeme.Token != Token.SKIP) lexemes.Add(currLexeme.Take());

                    state = lexer.StartState(allLexemes);
                    state = lexer.TransitionStartState(state, transitionByte, null);

                    currLexeme.Line = lineNo;
                    currLexeme.Column = columnNo;
                    break;
                }
            }

            if (b == '\n')
            {
                lineNo++;
                columnNo = 1;
            }
            else
            {
                columnNo++;
            }
            idx++;
        }

        SplitCompactRepeatRanges(lexemes);
        return lexemes;
    }

    /// <summary>
    /// Split compact <c>~0..2</c>-style ranges into Number("0"), DotDot, Number("2"). The generic number lexeme also
    /// accepts floats such as <c>0.</c>, so the lexer can greedily emit Number("0.") followed by Dot.
    /// </summary>
    private static void SplitCompactRepeatRanges(List<LarkLexeme> lexemes)
    {
        if (lexemes.Count < 3) return;
        for (var idx = 1; idx < lexemes.Count - 1; idx++)
        {
            if (lexemes[idx - 1].Token != Token.Tilde) continue;
            var number = lexemes[idx];
            var dot = lexemes[idx + 1];
            if (number.Token != Token.Number || dot.Token != Token.Dot || dot.Line != number.Line) continue;
            if (number.Value.Kind != LexemeValueKind.String) continue;
            var value = number.Value.Str;
            if (!value.EndsWith('.')) continue;
            var integer = value[..^1];
            if (!RustParse.TryParseI32(integer, out _) || dot.Column != number.Column + value.EnumerateRunes().Count()) continue;
            number.Value.Str = integer;
            dot.Token = Token.DotDot;
            dot.Value = new LexemeValue { Kind = LexemeValueKind.String, Str = ".." };
            dot.Column -= 1;
        }
    }
}
