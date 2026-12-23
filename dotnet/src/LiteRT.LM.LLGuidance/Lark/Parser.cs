// Port of llguidance-1.9.1/src/lark/parser.rs (recursive-descent parser for the Lark grammar syntax).

using System.Text;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.Json;

namespace LiteRT.LM.LLGuidance.Lark;

internal sealed class ParsedLark(List<Item> items)
{
    public List<Item> Items { get; } = items;
}

internal sealed class LarkParser
{
    private const int MAX_NESTING = 30;

    private readonly List<LarkLexeme> _tokens;
    private readonly string _src;
    private int _pos;
    private int _nestingLevel;

    public LarkParser(string src, List<LarkLexeme> tokens, int nesting)
    {
        _tokens = tokens;
        _src = src;
        _nestingLevel = nesting;
    }

    public static ParsedLark ParseLark(string input)
    {
        var tokens = LarkLexer.LexLark(input);
        return new LarkParser(input, tokens, 0).ParseStart();
    }

    /// <summary>Parses the start symbol of the grammar.</summary>
    public ParsedLark ParseStart()
    {
        if (!(_nestingLevel < MAX_NESTING)) throw new LLGuidanceException("lark grammar too deeply nested");
        try
        {
            return ParseStartInner();
        }
        catch (LLGuidanceException e)
        {
            if (PeekToken() is { } tok)
            {
                throw new LLGuidanceException(
                    $"{tok.Line}({tok.Column}): {e.Message} (at {tok.Value} ({tok.Token.Display()}))\n{LarkLexer.HighlightLocation(_src, tok.Line, tok.Column)}");
            }
            throw new LLGuidanceException($"at EOF: {e.Message}");
        }
    }

    private ParsedLark ParseStartInner()
    {
        var items = new List<Item>();
        while (!IsAtEnd())
        {
            ConsumeNewlines();
            if (IsAtEnd()) break;
            items.Add(ParseItem());
            ConsumeNewlines();
        }
        return new ParsedLark(items);
    }

    private Item ParseItem()
    {
        if (HasToken(Token.Rule)) return new Item.RuleItem(ParseRule());
        if (HasToken(Token.Token)) return new Item.TokenItem(ParseTokenDef());
        var loc = Location();
        return new Item.StatementItem(loc, ParseStatement());
    }

    private Location Location() =>
        PeekToken() is { } t ? new Location(t.Line, t.Column, _src) : new Location(0, 0, _src);

    private Rule ParseRule()
    {
        var name = ExpectTokenVal(Token.Rule);

        var isParametric = false;
        if (MatchToken(Token.DoubleColon))
        {
            ExpectToken(Token.Underscore);
            isParametric = true;
        }

        var templateParams = HasToken(Token.LBrace) ? ParseRuleParams() : null;
        int? priority = HasToken(Token.Dot) ? ParsePriority() : null;
        var pinTerminals = false;
        if (name.StartsWith('!'))
        {
            name = name[1..];
            pinTerminals = true;
        }
        var condInline = false;
        if (name.StartsWith('?'))
        {
            name = name[1..];
            condInline = true;
        }

        var rule = new Rule
        {
            Name = name,
            PinTerminals = pinTerminals,
            CondInline = condInline,
            Params = templateParams,
            IsParametric = isParametric,
            Priority = priority,
            Expansions = new Expansions(Location(), []),
        };

        if (HasToken(Token.LBracket)) ParseAttributes(rule);

        ExpectColon();
        rule.Expansions = ParseExpansions();
        return rule;
    }

    private void ExpectColon() => ExpectToken(Token.Colon);

    private TokenDef ParseTokenDef()
    {
        var name = ExpectTokenVal(Token.Token);
        var parameters = HasToken(Token.LBrace) ? ParseTokenParams() : null;
        int? priority = HasToken(Token.Dot) ? ParsePriority() : null;
        var tokenDef = new TokenDef { Name = name, Params = parameters, Priority = priority, Expansions = new Expansions(Location(), []) };
        ExpectColon();
        tokenDef.Expansions = ParseExpansions();
        return tokenDef;
    }

    private void ParseAttributes(Rule rule)
    {
        ExpectToken(Token.LBracket);
        while (!HasToken(Token.RBracket))
        {
            var key = ExpectTokenVal(Token.Rule);
            switch (key)
            {
                case "capture":
                    if (HasToken(Token.Equals))
                    {
                        ExpectToken(Token.Equals);
                        var lexeme = ExpectTokenVal(Token.String);
                        rule.CaptureName = ParseSimpleString(lexeme);
                    }
                    else if (rule.CaptureName == null)
                    {
                        rule.CaptureName = rule.Name;
                    }
                    break;
                case "lazy":
                    if (!rule.IsLazy()) rule.Suffix = new Value.LiteralRegex("", "");
                    break;
                default:
                    ExpectToken(Token.Equals);
                    switch (key)
                    {
                        case "stop":
                        {
                            var value = ParseValue();
                            if (!(rule.Stop == null && rule.Suffix == null)) throw new LLGuidanceException("Cannot have multiple stop/suffix conditions");
                            rule.Stop = value;
                            break;
                        }
                        case "stop_capture":
                        {
                            var lexeme = ExpectTokenVal(Token.String);
                            var s = ParseSimpleString(lexeme);
                            if (rule.StopCaptureName != null) throw new LLGuidanceException("Cannot have multiple stop_capture names");
                            rule.StopCaptureName = s;
                            break;
                        }
                        case "suffix":
                        {
                            var value = ParseValue();
                            if (!(rule.Stop == null && rule.Suffix == null)) throw new LLGuidanceException("Cannot have multiple stop/suffix conditions");
                            rule.Suffix = value;
                            break;
                        }
                        case "max_tokens":
                            rule.MaxTokens = (int)Math.Min(int.MaxValue, ParseUsize());
                            break;
                        case "temperature":
                            rule.Temperature = RustParse.ParseF32(ExpectTokenVal(Token.Number));
                            break;
                        default:
                            throw new LLGuidanceException($"Unknown attribute: {key}");
                    }
                    break;
            }
            if (HasToken(Token.Comma)) ExpectToken(Token.Comma);
            else break;
        }
        ExpectToken(Token.RBracket);
    }

    private Statement ParseStatement()
    {
        if (MatchToken(Token.KwIgnore)) return new Statement.Ignore(ParseExpansions());
        if (MatchToken(Token.KwImport))
        {
            var importPath = ParseImportPath();
            if (MatchToken(Token.Arrow)) return new Statement.Import(importPath, ParseName());
            if (HasToken(Token.LParen)) return new Statement.MultiImport(importPath, ParseNameList());
            return new Statement.Import(importPath, null);
        }
        if (MatchToken(Token.KwOverride)) return new Statement.OverrideRule(ParseRule());
        if (MatchToken(Token.KwDeclare))
        {
            var names = new List<string>();
            while (TryParseName() is { } name) names.Add(name);
            if (names.Count == 0) throw new LLGuidanceException("Expected at least one name after %declare");
            return new Statement.Declare(names);
        }
        if (HasToken(Token.KwLLGuidance))
        {
            var v = TakeTokenValue();
            if (v.Kind != LexemeValueKind.Json) throw new LLGuidanceException($"expected JSON value, got {v}");
            return new Statement.LLGuidance(v.Json);
        }
        throw new LLGuidanceException("expecting rule, token or statement");
    }

    private List<string> ParseRuleParams()
    {
        if (!MatchToken(Token.LBrace)) throw new LLGuidanceException("Expected '{' in rule parameters");
        var ps = new List<string> { ExpectTokenVal(Token.Rule) };
        while (MatchToken(Token.Comma)) ps.Add(ExpectTokenVal(Token.Rule));
        ExpectToken(Token.RBrace);
        return ps;
    }

    private List<string> ParseTokenParams()
    {
        if (!MatchToken(Token.LBrace)) throw new LLGuidanceException("Expected '{' in token parameters");
        var ps = new List<string> { ExpectTokenVal(Token.Token) };
        while (MatchToken(Token.Comma)) ps.Add(ExpectTokenVal(Token.Token));
        ExpectToken(Token.RBrace);
        return ps;
    }

    private int ParsePriority()
    {
        if (!MatchToken(Token.Dot)) throw new LLGuidanceException("Expected '.' in priority");
        return ParseI32();
    }

    private Expansions ParseExpansions()
    {
        if (!(_nestingLevel + 1 < MAX_NESTING)) throw new LLGuidanceException("lark grammar too deeply nested");
        _nestingLevel++;
        try
        {
            return ParseExpansionsInner();
        }
        finally
        {
            _nestingLevel--;
        }
    }

    private Expansions ParseExpansionsInner()
    {
        var loc = Location();
        var aliases = new List<Alias> { ParseAlias() };
        while (MatchVbar()) aliases.Add(ParseAlias());
        return new Expansions(loc, aliases);
    }

    private bool MatchVbar()
    {
        if (MatchToken(Token.VBar)) return true;
        var p0 = _pos;
        if (MatchToken(Token.Newline) && MatchToken(Token.VBar)) return true;
        _pos = p0;
        return false;
    }

    private Alias ParseAlias()
    {
        var conjuncts = new List<Expansion>(1);
        while (true)
        {
            conjuncts.Add(ParseExpansion());
            if (!MatchToken(Token.And)) break;
        }
        var alias = MatchToken(Token.Arrow) ? ExpectTokenVal(Token.Rule) : null;
        var paramCond = MatchToken(Token.KwIf) ? ParseParamCond() : ParamCond.True;
        return new Alias { Conjuncts = conjuncts, AliasName = alias, ParamCond = paramCond };
    }

    private static readonly Token[] ExpansionEnd =
        [Token.Newline, Token.VBar, Token.Arrow, Token.RBrace, Token.RParen, Token.RBracket, Token.And, Token.KwIf];

    private Expansion ParseExpansion()
    {
        var exprs = new List<Expr>();
        while (true)
        {
            if (HasAnyToken(ExpansionEnd)) break;
            exprs.Add(ParseExpr());
        }
        return new Expansion(exprs);
    }

    private int ParseI32() => RustParse.ParseI32(ExpectTokenVal(Token.Number), "error parsing signed integer: ");

    private ulong ParseUsize() => RustParse.ParseUsize(ExpectTokenVal(Token.Number), "error parsing unsigned integer: ");

    private Expr ParseExpr()
    {
        var atom = ParseAtom();
        string? op = null;
        (int, int)? range = null;
        if (MatchTokenWithValue(Token.Op) is { } opToken)
        {
            op = opToken;
        }
        else if (HasTokens([Token.Tilde, Token.Number]))
        {
            ExpectToken(Token.Tilde);
            var startNum = ParseI32();
            int? endNum = MatchToken(Token.DotDot) ? ParseI32() : null;
            range = (startNum, endNum ?? startNum);
        }
        else if (MatchToken(Token.LBrace))
        {
            var startNum = HasToken(Token.Comma) ? 0 : ParseI32();
            int endNum;
            if (HasToken(Token.Comma))
            {
                ExpectToken(Token.Comma);
                endNum = HasToken(Token.RBrace) ? int.MaxValue : ParseI32();
            }
            else
            {
                endNum = startNum;
            }
            ExpectToken(Token.RBrace);
            if (endNum == 0) throw new LLGuidanceException("End number in range cannot be 0");
            range = (startNum, endNum);
        }
        return new Expr { Atom = atom, Op = op, Range = range };
    }

    private Atom ParseAtom()
    {
        var negated = MatchToken(Token.Tilde);
        Atom res;
        if (MatchToken(Token.LParen))
        {
            var expansions = ParseExpansions();
            ExpectToken(Token.RParen);
            res = new Atom.Group(expansions);
        }
        else if (MatchToken(Token.LBracket))
        {
            var expansions = ParseExpansions();
            ExpectToken(Token.RBracket);
            res = new Atom.Maybe(expansions);
        }
        else
        {
            res = new Atom.ValueAtom(ParseValue());
        }
        return negated ? new Atom.Not(res) : res;
    }

    /// <summary>
    /// Rewrite <c>\xHH</c> escapes (allowed by the lark/Python string lexer, but not by serde_json) into the
    /// equivalent <c>\u00HH</c>. All other escapes are already valid JSON and pass through unchanged.
    /// </summary>
    private static string RewriteHexEscapes(string s)
    {
        var o = new StringBuilder(s.Length);
        for (var i = 0; i < s.Length; i++)
        {
            var c = s[i];
            if (c != '\\')
            {
                o.Append(c);
                continue;
            }
            if (i + 1 >= s.Length)
            {
                o.Append('\\');
                continue;
            }
            var next = s[++i];
            if (next == 'x')
            {
                o.Append("\\u00");
                for (var k = 0; k < 2 && i + 1 < s.Length; k++) o.Append(s[++i]);
            }
            else
            {
                o.Append('\\').Append(next);
            }
        }
        return o.ToString();
    }

    private static (string, string) ParseString(string s)
    {
        string inner = s, flags = "";
        if (s.EndsWith('i'))
        {
            inner = s[..^1];
            flags = "i";
        }
        // serde_json does not support \xHH escapes that lark/python string literals allow, so rewrite them to the
        // equivalent \u00HH before JSON-decoding.
        var innerJson = RewriteHexEscapes(inner);
        string decoded;
        try
        {
            var node = JsonUtil.Parse(innerJson);
            decoded = JsonUtil.AsStr(node) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(node)}, expected a string");
        }
        catch (LLGuidanceException e)
        {
            throw new LLGuidanceException($"error parsing string: {e.Message}");
        }
        return (decoded, flags);
    }

    private static string ParseSimpleString(string string1)
    {
        var (inner, flags) = ParseString(string1);
        if (flags.Length != 0) throw new LLGuidanceException("flags not allowed in this context");
        return inner;
    }

    private Value ParseValue()
    {
        if (MatchTokenWithValue(Token.String) is { } string1)
        {
            if (MatchToken(Token.DotDot))
            {
                var string2 = ExpectTokenVal(Token.String);
                return new Value.LiteralRange(ParseSimpleString(string1), ParseSimpleString(string2));
            }
            var (inner, flags) = ParseString(string1);
            return new Value.LiteralString(inner, flags);
        }
        if (MatchTokenWithValue(Token.Regexp) is { } regexpToken)
        {
            var lastSlashIdx = regexpToken.LastIndexOf('/');
            var flags = regexpToken[(lastSlashIdx + 1)..];
            var regex = regexpToken[1..lastSlashIdx];
            return new Value.LiteralRegex(regex, flags);
        }
        if (MatchTokenWithValue(Token.GrammarRef) is { } grammarRef) return new Value.GrammarRef(grammarRef);
        if (MatchTokenWithValue(Token.SpecialToken) is { } specialToken) return new Value.SpecialToken(specialToken);
        if (HasToken(Token.KwJson))
        {
            var v = TakeTokenValue();
            if (v.Kind != LexemeValueKind.Json) throw new LLGuidanceException($"expected JSON value, got {v}");
            return new Value.Json(v.Json);
        }
        if (HasToken(Token.KwRegex))
        {
            var v = TakeTokenValue();
            if (v.Kind != LexemeValueKind.Regex) throw new LLGuidanceException($"expected regex JSON value, got {v}");
            return new Value.RegexExtValue(v.Regex!);
        }
        if (MatchToken(Token.KwLark))
        {
            if (!MatchToken(Token.LBrace)) throw new LLGuidanceException("Expected '{' after %lark");
            var nestingLevel = 1;
            var endp = _pos;
            while (endp < _tokens.Count)
            {
                var t = _tokens[endp].Token;
                if (t == Token.LBrace) nestingLevel++;
                else if (t == Token.RBrace) nestingLevel--;
                if (nestingLevel == 0) break;
                endp++;
            }
            if (nestingLevel > 0) throw new LLGuidanceException("Unmatched %lark { ... }");
            var innerToks = new List<LarkLexeme>(endp - _pos);
            for (var k = _pos; k < endp; k++) innerToks.Add(_tokens[k].Take());
            _pos = endp + 1;
            var innerParsed = new LarkParser(_src, innerToks, _nestingLevel + 1).ParseStart();
            return new Value.NestedLark(innerParsed.Items);
        }
        if ((MatchTokenWithValue(Token.Rule) ?? MatchTokenWithValue(Token.Token)) is { } nameToken)
        {
            // {, and {12 are starts of GBNF-like repeat expressions
            if (HasTokens([Token.LBrace, Token.Comma]) || HasTokens([Token.LBrace, Token.Number])) return new Value.Name(nameToken);
            if (MatchToken(Token.LBrace))
            {
                // Lark template usage (not supported outside of parser anyways)
                var values = new List<Value> { ParseValue() };
                while (MatchToken(Token.Comma)) values.Add(ParseValue());
                ExpectToken(Token.RBrace);
                return new Value.TemplateUsage(nameToken, values);
            }
            if (MatchToken(Token.DoubleColon)) return new Value.NameParam(nameToken, ParseParamExpr());
            return new Value.Name(nameToken);
        }
        throw new LLGuidanceException("Expected value");
    }

    private ParamExpr ParseParamExpr()
    {
        if (HasAnyToken([Token.Number, Token.HexNumber])) return ParamExpr.Const(ParseParamValue());
        if (MatchToken(Token.Underscore)) return ParamExpr.SelfRef;

        var n = ExpectTokenVal(Token.Rule);
        switch (n)
        {
            case "incr": return ParamExpr.Incr(ParseExpr1());
            case "decr": return ParamExpr.Decr(ParseExpr1());
            case "bit_and": return ParamExpr.BitAnd(ParseExprPv());
            case "bit_or": return ParamExpr.BitOr(ParseExprPv());
            case "set_bit":
            {
                ExpectToken(Token.LParen);
                var b = ParseBitIdx();
                ExpectToken(Token.RParen);
                return ParamExpr.BitOr(new ParamValue(1UL << b));
            }
            case "clear_bit":
            {
                ExpectToken(Token.LParen);
                var b = ParseBitIdx();
                ExpectToken(Token.RParen);
                return ParamExpr.BitAnd(new ParamValue(~(1UL << b)));
            }
            default:
                throw new LLGuidanceException($"Unexpected expression '{n}'");
        }
    }

    private ParamRef ParseParamRef()
    {
        if (MatchToken(Token.LBracket))
        {
            var startBit = ParseBitIdx();
            ExpectColon();
            var endBit = ParseBitLen();
            ExpectToken(Token.RBracket);
            if (!(endBit > startBit)) throw new LLGuidanceException($"end bit index {endBit} must be > start bit index {startBit}");
            return new ParamRef(startBit, endBit);
        }
        if (MatchToken(Token.Underscore)) return ParamRef.Full();
        throw new LLGuidanceException("expected '_' or '[start_bit:stop_bit]'");
    }

    private ParamValue ParseParamValue()
    {
        if (MatchTokenWithValue(Token.HexNumber) is { } hex) return new ParamValue(RustParse.ParseU64Hex(hex[2..]));
        return new ParamValue(ParseUsize());
    }

    private ulong ParseUsizeMax(ulong maxNum)
    {
        var val = ParseUsize();
        if (val > maxNum) throw new LLGuidanceException($"number {val} is too large; must be <= {maxNum}");
        return val;
    }

    private byte ParseBitIdx() => (byte)ParseUsizeMax(ParamValue.NUM_BITS - 1);

    private byte ParseBitLen() => (byte)ParseUsizeMax(ParamValue.NUM_BITS);

    private ParamCond ParseCondNormal(ParamCondKind kind)
    {
        ExpectToken(Token.LParen);
        var pr = ParseParamRef();
        ExpectToken(Token.Comma);
        var pv = ParseParamValue();
        ExpectToken(Token.RParen);
        return ParamCond.Cmp(kind, pr, pv.V);
    }

    private ParamCond ParseCondBitIdx(ParamCondKind kind)
    {
        ExpectToken(Token.LParen);
        var pr = ParseParamRef();
        ExpectToken(Token.Comma);
        var pv = ParseBitIdx();
        ExpectToken(Token.RParen);
        return ParamCond.Cmp(kind, pr, pv);
    }

    private ParamCond ParseCond2(bool isAnd)
    {
        ExpectToken(Token.LParen);
        var left = ParseParamCond();
        ExpectToken(Token.Comma);
        var right = ParseParamCond();
        ExpectToken(Token.RParen);
        return isAnd ? ParamCond.MkAnd(left, right) : ParamCond.MkOr(left, right);
    }

    private ParamCond ParseCond1()
    {
        ExpectToken(Token.LParen);
        var cond = ParseParamCond();
        ExpectToken(Token.RParen);
        return ParamCond.MkNot(cond);
    }

    private ParamRef ParseExpr1()
    {
        ExpectToken(Token.LParen);
        var pr = ParseParamRef();
        ExpectToken(Token.RParen);
        return pr;
    }

    private ParamValue ParseExprPv()
    {
        ExpectToken(Token.LParen);
        var pv = ParseParamValue();
        ExpectToken(Token.RParen);
        return pv;
    }

    private ParamCond ParseParamCond()
    {
        var n = ExpectTokenVal(Token.Rule);
        switch (n)
        {
            case "true": return ParamCond.True;
            case "ne": return ParseCondNormal(ParamCondKind.NE);
            case "eq": return ParseCondNormal(ParamCondKind.EQ);
            case "lt": return ParseCondNormal(ParamCondKind.LT);
            case "le": return ParseCondNormal(ParamCondKind.LE);
            case "gt": return ParseCondNormal(ParamCondKind.GT);
            case "ge": return ParseCondNormal(ParamCondKind.GE);
            case "bit_count_ne": return ParseCondBitIdx(ParamCondKind.BitCountNE);
            case "bit_count_eq": return ParseCondBitIdx(ParamCondKind.BitCountEQ);
            case "bit_count_lt": return ParseCondBitIdx(ParamCondKind.BitCountLT);
            case "bit_count_le": return ParseCondBitIdx(ParamCondKind.BitCountLE);
            case "bit_count_gt": return ParseCondBitIdx(ParamCondKind.BitCountGT);
            case "bit_count_ge": return ParseCondBitIdx(ParamCondKind.BitCountGE);
            case "and": return ParseCond2(true);
            case "or": return ParseCond2(false);
            case "not": return ParseCond1();
            case "bit_clear":
            {
                ExpectToken(Token.LParen);
                var bi = ParseBitIdx();
                ExpectToken(Token.RParen);
                return ParamCond.Cmp(ParamCondKind.EQ, ParamRef.SingleBit(bi), 0);
            }
            case "bit_set":
            {
                ExpectToken(Token.LParen);
                var bi = ParseBitIdx();
                ExpectToken(Token.RParen);
                return ParamCond.Cmp(ParamCondKind.EQ, ParamRef.SingleBit(bi), 1);
            }
            case "is_zeros":
            {
                ExpectToken(Token.LParen);
                var pr = ParseParamRef();
                ExpectToken(Token.RParen);
                return ParamCond.Cmp(ParamCondKind.EQ, pr, 0);
            }
            case "is_ones":
            {
                ExpectToken(Token.LParen);
                var pr = ParseParamRef();
                ExpectToken(Token.RParen);
                return ParamCond.Cmp(ParamCondKind.EQ, pr, pr.Mask >> pr.Start);
            }
            default:
                throw new LLGuidanceException($"Unexpected condition '{n}'");
        }
    }

    private string ParseImportPath()
    {
        var names = new StringBuilder();
        if (MatchToken(Token.Dot)) names.Append('.');
        names.Append(ParseName());
        while (MatchToken(Token.Dot))
        {
            names.Append('.');
            names.Append(ParseName());
        }
        return names.ToString();
    }

    private string? TryParseName() => MatchTokenWithValue(Token.Rule) ?? MatchTokenWithValue(Token.Token);

    private string ParseName() => TryParseName() ?? throw new LLGuidanceException("Expected name (RULE or TOKEN)");

    private List<string> ParseNameList()
    {
        if (!MatchToken(Token.LParen)) throw new LLGuidanceException("Expected '(' in name list");
        var names = new List<string> { ParseName() };
        while (MatchToken(Token.Comma)) names.Add(ParseName());
        ExpectToken(Token.RParen);
        return names;
    }

    private bool HasAnyToken(Token[] tokens) => PeekToken() is { } l && tokens.Contains(l.Token);

    private bool HasToken(Token token) => PeekToken() is { } l && l.Token == token;

    private bool MatchToken(Token expected)
    {
        if (PeekToken() is { } t && t.Token == expected)
        {
            Advance();
            return true;
        }
        return false;
    }

    private bool HasTokens(Token[] toks)
    {
        if (_tokens.Count < _pos + toks.Length) return false;
        for (var i = 0; i < toks.Length; i++)
        {
            if (_tokens[_pos + i].Token != toks[i]) return false;
        }
        return true;
    }

    private void ExpectToken(Token expected)
    {
        if (PeekToken() is { } t)
        {
            if (t.Token == expected)
            {
                Advance();
                return;
            }
            throw new LLGuidanceException($"Expected token {expected.Display()}, found {t.Token.Display()}");
        }
        throw new LLGuidanceException($"Expected token {expected.Display()}, found end of input");
    }

    private string ExpectTokenVal(Token expected)
    {
        if (PeekToken() is { } t)
        {
            if (t.Token == expected)
            {
                var r = t.Value.GetString();
                Advance();
                return r;
            }
            throw new LLGuidanceException($"Expected token {expected.Display()}, found {t.Token.Display()}");
        }
        throw new LLGuidanceException($"Expected token {expected.Display()}, found end of input");
    }

    private string? MatchTokenWithValue(Token expected)
    {
        if (PeekToken() is { } t && t.Token == expected)
        {
            var r = t.Value.GetString();
            Advance();
            return r;
        }
        return null;
    }

    private void ConsumeNewlines()
    {
        while (PeekToken() is { Token: Token.Newline }) Advance();
    }

    private bool IsAtEnd() => _pos >= _tokens.Count;

    private LarkLexeme? PeekToken() => _pos < _tokens.Count ? _tokens[_pos] : null;

    private LexemeValue TakeTokenValue()
    {
        var r = _tokens[_pos].Value;
        _tokens[_pos].Value = LexemeValue.None();
        Advance();
        return r;
    }

    private void Advance()
    {
        if (!IsAtEnd()) _pos++;
    }
}
