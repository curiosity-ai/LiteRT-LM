// Port of derivre-0.3.13/src/regexbuilder.rs (RegexBuilder, RegexAst, JsonQuoteOptions, write_regex) and
// derivre-0.3.13/src/mapper.rs (map_ast).

using System.Text;
using LiteRT.LM.LLGuidance.RegexSyntax;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>Options controlling how a regex is transformed to match inside a JSON-quoted string.</summary>
public sealed record JsonQuoteOptions
{
    /// <summary>
    /// Which escapes to allow (after \): n, r, b, t, f, \, ", u. 'u' allows the \uXXXX form only for ASCII control
    /// characters (\u0000-\u001F and \u007F, if they are allowed by the regex).
    /// </summary>
    public string AllowedEscapes { get; init; } = "";

    /// <summary>When set, "..." will not be added around the final regular expression.</summary>
    public bool RawMode { get; init; }

    public static JsonQuoteOptions NoUnicodeRaw() => new() { AllowedEscapes = "nrbtf\\\"", RawMode = true };

    public static JsonQuoteOptions WithUnicodeRaw() => new() { AllowedEscapes = "nrbtf\\\"u", RawMode = true };

    public static JsonQuoteOptions Regular() => new() { AllowedEscapes = "nrbtf\\\"u", RawMode = false };

    public bool IsAllowed(byte b) => AllowedEscapes.Contains((char)b);

    public void SetIfAllowed(Span<uint> bs, byte b)
    {
        if (IsAllowed(b)) ExprSet.BytesetSet(bs, b);
    }

    public override string ToString() =>
        $"JsonQuoteOptions {{ allowed_escapes: {RustFmt.DebugStr(AllowedEscapes)}, raw_mode: {(RawMode ? "true" : "false")} }}";
}

/// <summary>
/// An AST node for <see cref="RegexBuilder"/> (Rust <c>RegexAst</c>), supporting intersection, complement and
/// lookahead beyond standard regex syntax. Variants are nested classes named like the Rust variants.
/// </summary>
public abstract class RegexAst
{
    /// <summary>Intersection of the regexes</summary>
    public sealed class And(IReadOnlyList<RegexAst> args) : RegexAst
    {
        public IReadOnlyList<RegexAst> Args { get; } = args;
    }

    /// <summary>Union of the regexes</summary>
    public sealed class Or(IReadOnlyList<RegexAst> args) : RegexAst
    {
        public IReadOnlyList<RegexAst> Args { get; } = args;
    }

    /// <summary>Concatenation of the regexes</summary>
    public sealed class Concat(IReadOnlyList<RegexAst> args) : RegexAst
    {
        public IReadOnlyList<RegexAst> Args { get; } = args;
    }

    /// <summary>Matches the regex; should be at the end of the main regex.</summary>
    public sealed class LookAhead(RegexAst inner) : RegexAst
    {
        public RegexAst Inner { get; } = inner;
    }

    /// <summary>Matches everything the regex doesn't match. Can lead to invalid utf8.</summary>
    public sealed class Not(RegexAst inner) : RegexAst
    {
        public RegexAst Inner { get; } = inner;
    }

    /// <summary>Repeat the regex at least min times, at most max times (uint.MaxValue = infinity).</summary>
    public sealed class Repeat(RegexAst inner, uint min, uint max) : RegexAst
    {
        public RegexAst Inner { get; } = inner;
        public uint Min { get; } = min;
        public uint Max { get; } = max;
    }

    /// <summary>
    /// MultipleOf(d, s) matches if the input, interpreted as decimal ASCII number, is a multiple of d*10^-s.
    /// EmptyString is not included.
    /// </summary>
    public sealed class MultipleOf(uint d, uint s) : RegexAst
    {
        public uint D { get; } = d;
        public uint S { get; } = s;
    }

    /// <summary>Matches the empty string. Same as Concat([]).</summary>
    public sealed class EmptyString : RegexAst;

    /// <summary>Matches nothing. Same as Or([]).</summary>
    public sealed class NoMatch : RegexAst;

    /// <summary>Compile the regex (implicitly anchored; ^$ allowed only at the beginning and end).</summary>
    public sealed class Regex(string rx) : RegexAst
    {
        public string Rx { get; } = rx;
    }

    /// <summary>Compile the regex, not assuming it's anchored (adds (.*) where there are no anchors).</summary>
    public sealed class SearchRegex(string rx) : RegexAst
    {
        public string Rx { get; } = rx;
    }

    /// <summary>Matches this string only</summary>
    public sealed class Literal(string s) : RegexAst
    {
        public string S { get; } = s;
    }

    /// <summary>Matches this string of bytes only. Can lead to invalid utf8.</summary>
    public sealed class ByteLiteral(byte[] bytes) : RegexAst
    {
        public byte[] Bytes { get; } = bytes;
    }

    /// <summary>Matches this byte only.</summary>
    public sealed class Byte(byte b) : RegexAst
    {
        public byte B { get; } = b;
    }

    /// <summary>Matches any byte in the set, expressed as bitset.</summary>
    public sealed class ByteSet(uint[] bs) : RegexAst
    {
        public uint[] Bs { get; } = bs;
    }

    /// <summary>Quote the regex as a JSON string. For example, [A-Z\n]+ becomes ([A-Z]|\\n)+</summary>
    public sealed class JsonQuote(RegexAst inner, JsonQuoteOptions options) : RegexAst
    {
        public RegexAst Inner { get; } = inner;
        public JsonQuoteOptions Options { get; } = options;
    }

    /// <summary>Reference previously built regex</summary>
    public sealed class ExprRef(Derivre.ExprRef r) : RegexAst
    {
        public Derivre.ExprRef Ref { get; } = r;
    }

    /// <summary>Regex is empty iff self ⊆ big</summary>
    public RegexAst ContainedIn(RegexAst big) => new And([this, new Not(big)]);

    public IReadOnlyList<RegexAst> GetArgs() => this switch
    {
        And a => a.Args,
        Or o => o.Args,
        Concat c => c.Args,
        LookAhead l => [l.Inner],
        Not n => [n.Inner],
        Repeat r => [r.Inner],
        JsonQuote j => [j.Inner],
        _ => [],
    };

    public string Tag() => this switch
    {
        And => "And",
        Or => "Or",
        Concat => "Concat",
        LookAhead => "LookAhead",
        Not => "Not",
        EmptyString => "EmptyString",
        NoMatch => "NoMatch",
        Regex => "Regex",
        SearchRegex => "SearchRegex",
        Literal => "Literal",
        ByteLiteral => "ByteLiteral",
        ExprRef => "ExprRef",
        Repeat => "Repeat",
        Byte => "Byte",
        ByteSet => "ByteSet",
        MultipleOf => "MultipleOf",
        JsonQuote => "JsonQuote",
        _ => "?",
    };

    public void WriteToStr(StringBuilder dst, int maxLen, ExprSet? exprset)
    {
        var todo = new List<RegexAst?> { this };
        while (todo.Count > 0)
        {
            var ast = todo[^1];
            todo.RemoveAt(todo.Count - 1);
            if (PrettyPrinter.ByteLen(dst) >= maxLen)
            {
                dst.Append("...");
                break;
            }
            if (ast is null)
            {
                dst.Append(')');
                continue;
            }
            dst.Append(" (");
            dst.Append(ast.Tag());
            todo.Add(null);
            switch (ast)
            {
                case Byte b:
                    dst.Append(' ').Append(PrettyPrinter.ByteToStringStatic(b.B));
                    break;
                case ByteSet bs:
                    dst.Append(' ');
                    if (bs.Bs.Length == 256 / 32) dst.Append(PrettyPrinter.BytesetToStringStatic(bs.Bs));
                    else dst.Append($"invalid byteset len: {bs.Bs.Length}");
                    break;
                case SearchRegex sr:
                    dst.Append(' ');
                    RegexBuilder.WriteRegex(dst, sr.Rx);
                    break;
                case Regex r:
                    dst.Append(' ');
                    RegexBuilder.WriteRegex(dst, r.Rx);
                    break;
                case Literal l:
                    dst.Append(' ').Append(RustFmt.DebugStr(l.S));
                    break;
                case ByteLiteral bl:
                    dst.Append(' ').Append(RustFmt.DebugStr(TokTrie.Bytes.Utf8Lossy(bl.Bytes)));
                    break;
                case ExprRef er:
                    if (exprset is not null)
                    {
                        var eLen = Math.Max(0, maxLen - PrettyPrinter.ByteLen(dst));
                        dst.Append(' ').Append(exprset.ExprToStringMaxLen(er.Ref, eLen));
                    }
                    else
                    {
                        dst.Append(' ').Append(er.Ref.AsUsize);
                    }
                    break;
                case Repeat rp:
                    dst.Append($"{{{rp.Min},{rp.Max}}} ");
                    break;
                case MultipleOf mo:
                    if (mo.S == 0) dst.Append($" % {mo.D} == 0 ");
                    else dst.Append($" % {mo.D}x10^-{mo.S} == 0");
                    break;
                case JsonQuote jq:
                    dst.Append(' ').Append(jq.Options);
                    break;
            }
            var args = ast.GetArgs();
            for (var i = args.Count - 1; i >= 0; i--) todo.Add(args[i]);
        }
    }

    public override string ToString()
    {
        var s = new StringBuilder();
        WriteToStr(s, 512, null);
        return s.ToString();
    }
}

/// <summary>
/// Builds <see cref="Regex"/> instances from <see cref="RegexAst"/> trees and regex strings sharing one
/// <see cref="ExprSet"/> (Rust <c>RegexBuilder</c>).
/// </summary>
public sealed class RegexBuilder
{
    private ParserBuilder _parserBuilder;
    private ExprSet _exprset;
    private Dictionary<ExprRef, ExprRef> _jsonQuoteCache;

    public RegexBuilder()
    {
        _parserBuilder = new ParserBuilder();
        _exprset = new ExprSet(256);
        _jsonQuoteCache = [];
    }

    public RegexBuilder Clone() => new()
    {
        _parserBuilder = _parserBuilder.Clone(),
        _exprset = _exprset.Clone(),
        _jsonQuoteCache = new Dictionary<ExprRef, ExprRef>(_jsonQuoteCache),
    };

    public Regex ToRegexLimited(ExprRef r, ulong maxFuel) => Regex.NewWithExprset(_exprset.Clone(), r, maxFuel);

    public Regex ToRegex(ExprRef r) => Regex.NewWithExprset(_exprset.Clone(), r, ulong.MaxValue);

    public Regex IntoRegexLimited(ExprRef r, ulong maxFuel) => Regex.NewWithExprset(_exprset, r, maxFuel);

    public Regex IntoRegex(ExprRef r) => Regex.NewWithExprset(_exprset, r, ulong.MaxValue);

    public ExprSet Exprset => _exprset;

    public ExprSet IntoExprset() => _exprset;

    public void Reserve(int size) => _exprset.Reserve(size);

    // returns X iff b should be quoted as \X
    private static byte? Quote(byte b) => b switch
    {
        (byte)'\\' => (byte)'\\',
        (byte)'"' => (byte)'"',
        0x08 => (byte)'b',
        0x0C => (byte)'f',
        (byte)'\n' => (byte)'n',
        (byte)'\r' => (byte)'r',
        (byte)'\t' => (byte)'t',
        _ => null,
    };

    // byteset of all possible single-char quotes
    private static uint[] SingleQuoteByteset(bool includeNl, JsonQuoteOptions options)
    {
        var quotedBs = ExprSet.Byteset256();
        foreach (var c in "\"\\bfrt"u8) options.SetIfAllowed(quotedBs, c);
        if (includeNl) options.SetIfAllowed(quotedBs, (byte)'n');
        return quotedBs;
    }

    // all hex digits, including A or not
    private static uint[] HexByteset(bool includeNl)
    {
        var hexBs = ExprSet.Byteset256();
        foreach (var c in "0123456789bcdefBCDEF"u8) ExprSet.BytesetSet(hexBs, c);
        if (includeNl)
        {
            ExprSet.BytesetSet(hexBs, 'A');
            ExprSet.BytesetSet(hexBs, 'a');
        }
        return hexBs;
    }

    // all control characters, including \n or not
    private static ExprRef QuoteAllCtrl(ExprSet exprset, bool includeNl, JsonQuoteOptions options)
    {
        var upref = exprset.MkLiteral("u00");
        var backslash = exprset.MkByte((byte)'\\');
        var singleQuote = exprset.MkByteSet(SingleQuoteByteset(includeNl, options));
        ExprRef u0000;
        if (!options.IsAllowed((byte)'u'))
        {
            u0000 = ExprRef.NO_MATCH;
        }
        else if (includeNl)
        {
            var hex0 = exprset.MkByteSet(ExprSet.BytesetFromRange((byte)'0', (byte)'1'));
            var hex1 = exprset.MkByteSet(HexByteset(includeNl));
            u0000 = exprset.MkConcatVec([upref, hex0, hex1]);
        }
        else
        {
            var n0 = exprset.MkByte((byte)'0');
            var n1 = exprset.MkByte((byte)'1');
            var hex0 = exprset.MkByteSet(HexByteset(false));
            hex0 = exprset.MkConcat(n0, hex0);
            var hex1 = exprset.MkByteSet(HexByteset(true));
            hex1 = exprset.MkConcat(n1, hex1);
            var hex01 = exprset.MkOr([hex0, hex1]);
            u0000 = exprset.MkConcat(upref, hex01);
        }
        var uOrSingle = exprset.MkOr([u0000, singleQuote]);
        return exprset.MkConcat(backslash, uOrSingle);
    }

    private static ExprRef QuoteByteset(ExprSet exprset, uint[] bs, JsonQuoteOptions options)
    {
        var upref = exprset.MkLiteral("u00");
        var backslash = exprset.MkByte((byte)'\\');

        ExprRef quoted;
        if (bs[0] == ~(1u << '\n'))
        {
            // everything except for \n
            quoted = QuoteAllCtrl(exprset, false, options);
        }
        else if (bs[0] == 0xffff_ffff)
        {
            // everything
            quoted = QuoteAllCtrl(exprset, true, options);
        }
        else
        {
            var quotedBs = ExprSet.Byteset256();
            var otherBytes = new List<ExprRef>();
            for (var b = 0; b < 32; b++)
            {
                if (!ExprSet.BytesetContains(bs, b)) continue;
                if (Quote((byte)b) is { } q) options.SetIfAllowed(quotedBs, q);
                if (options.IsAllowed((byte)'u'))
                {
                    otherBytes.Add(exprset.MkLiteral(b.ToString("x2")));
                    otherBytes.Add(exprset.MkLiteral(b.ToString("X2")));
                }
            }
            var quotedBsE = exprset.MkByteSet(quotedBs);
            var otherBytesE = exprset.MkOr(otherBytes);
            otherBytesE = exprset.MkConcat(upref, otherBytesE);
            var quotedOrOther = exprset.MkOr([quotedBsE, otherBytesE]);
            quoted = exprset.MkConcat(backslash, quotedOrOther);
        }

        var bsWithoutCtrl = (uint[])bs.Clone();
        bsWithoutCtrl[0] = 0;
        var alts = new List<ExprRef> { quoted };
        if (ExprSet.BytesetContains(bsWithoutCtrl, '\\'))
        {
            if (options.IsAllowed((byte)'\\')) alts.Add(exprset.MkLiteral("\\\\"));
            ExprSet.BytesetClear(bsWithoutCtrl, '\\');
        }
        if (ExprSet.BytesetContains(bsWithoutCtrl, '"'))
        {
            if (options.IsAllowed((byte)'"')) alts.Add(exprset.MkLiteral("\\\""));
            ExprSet.BytesetClear(bsWithoutCtrl, '"');
        }
        if (ExprSet.BytesetContains(bsWithoutCtrl, 0x7F))
        {
            if (options.IsAllowed((byte)'u'))
            {
                alts.Add(exprset.MkLiteral("\\u007F"));
                alts.Add(exprset.MkLiteral("\\u007f"));
            }
            ExprSet.BytesetClear(bsWithoutCtrl, 0x7F);
        }
        alts.Add(exprset.MkByteSet(bsWithoutCtrl));
        return exprset.MkOr(alts);
    }

    private static bool ByteNeedsQuote(byte b) => b is (byte)'\\' or (byte)'"' or 0x7F or < 0x20;

    public ExprRef JsonQuote(ExprRef e, JsonQuoteOptions options)
    {
        foreach (var c in options.AllowedEscapes)
            if (!"\"\\bfnrtu".Contains(c))
                throw new LLGuidanceException($"invalid escape character in allowed_escapes: {c}");

        var exprset = _exprset;
        var cache = _jsonQuoteCache;
        // Port of ExprSet::map(e, cache, concat_nullable_check = false, |e| e, process)
        if (!cache.ContainsKey(e))
        {
            var todo = new List<ExprRef> { e };
            var mapped = new List<ExprRef>();
            while (todo.Count > 0)
            {
                var r = todo[^1];
                if (cache.ContainsKey(r))
                {
                    todo.RemoveAt(todo.Count - 1);
                    continue;
                }
                var todoLen = todo.Count;
                mapped.Clear();
                foreach (var a in exprset.Get(r).ArgsAll)
                {
                    if (cache.TryGetValue(a, out var v)) mapped.Add(v);
                    else todo.Add(a);
                }
                if (todo.Count != todoLen) continue;
                todo.RemoveAt(todo.Count - 1);
                cache[r] = JsonQuoteNode(exprset, mapped, r, options);
            }
        }
        var res = cache[e];

        var quote = exprset.MkByte((byte)'"');
        return options.RawMode ? res : exprset.MkConcatVec([quote, res, quote]);
    }

    private static ExprRef JsonQuoteNode(ExprSet exprset, List<ExprRef> args, ExprRef e, JsonQuoteOptions options)
    {
        var x = exprset.Get(e);
        switch (x.Tag)
        {
            case ExprTag.ByteSet:
            {
                var bs = x.ByteSet;
                var hasBytesBelow0x20 = bs[0] != 0;
                if (hasBytesBelow0x20 || ExprSet.BytesetContains(bs, '\\') || ExprSet.BytesetContains(bs, '"') ||
                    ExprSet.BytesetContains(bs, 0x7F))
                    return QuoteByteset(exprset, bs.ToArray(), options);
                return e; // no need to quote
            }
            case ExprTag.Byte:
                return ByteNeedsQuote(x.Byte) ? QuoteByteset(exprset, ExprSet.BytesetFromRange(x.Byte, x.Byte), options) : e;
            case ExprTag.ByteConcat:
            {
                var bytesSpan = x.Bytes;
                var args0 = x.Arg;
                var needs = false;
                foreach (var b in bytesSpan)
                    if (ByteNeedsQuote(b)) needs = true;
                if (needs)
                {
                    var acc = new List<OwnedConcatElement>();
                    var idx = 0;
                    var bytes = bytesSpan.ToArray();
                    while (idx < bytes.Length)
                    {
                        var idx0 = idx;
                        while (idx < bytes.Length && !ByteNeedsQuote(bytes[idx])) idx++;
                        if (idx > idx0) ConcatElement.FromBytes(bytes.AsSpan(idx0, idx - idx0)).PushOwnedTo(acc);
                        if (idx < bytes.Length)
                        {
                            var b = bytes[idx];
                            var q = QuoteByteset(exprset, ExprSet.BytesetFromRange(b, b), options);
                            ConcatElement.FromExpr(q).PushOwnedTo(acc);
                            idx++;
                        }
                    }
                    // Append the mapped tail so it isn't dropped.
                    ConcatElement.FromExpr(args[0]).PushOwnedTo(acc);
                    return exprset.MkConcatVecOwned(acc);
                }
                if (args[0] == args0) return e;
                var copy = bytesSpan.ToArray();
                return exprset.MkByteConcat(copy, args[0]);
            }
            // always identity
            case ExprTag.EmptyString:
            case ExprTag.NoMatch:
            case ExprTag.RemainderIs:
                return e;
        }
        // if all args map to themselves, return back the same expression
        if (x.ArgsAll.SequenceEqual(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(args))) return e;
        // otherwise, actually map the args
        switch (x.Tag)
        {
            case ExprTag.And:
                return exprset.MkAnd(args);
            case ExprTag.Or:
                return exprset.MkOr(args);
            case ExprTag.Concat:
                return exprset.MkConcat(args[0], args[1]);
            case ExprTag.Not:
                return exprset.MkNot(args[0]);
            case ExprTag.Lookahead:
                return exprset.MkLookahead(args[0], 0);
            case ExprTag.Repeat:
                return exprset.MkRepeat(args[0], x.RepeatMin, x.RepeatMax);
            default:
                throw new InvalidOperationException("json_quote: unexpected expression");
        }
    }

    public ExprRef MkRegex(string s) => _exprset.ParseExpr(_parserBuilder.Build(), s, false);

    /// <summary>Rust: <c>mk_regex_for_serach</c> (sic).</summary>
    public ExprRef MkRegexForSerach(string s) => _exprset.ParseExpr(_parserBuilder.Build(), s, true);

    public ExprRef MkRegexAnd(IEnumerable<string> s)
    {
        var args = new List<RegexAst>();
        foreach (var x in s) args.Add(new RegexAst.ExprRef(MkRegex(x)));
        return Mk(new RegexAst.And(args));
    }

    public ExprRef MkContainedIn(string small, string big)
    {
        var a = new RegexAst.ExprRef(MkRegex(small));
        var b = new RegexAst.ExprRef(MkRegex(big));
        return Mk(a.ContainedIn(b));
    }

    public ExprRef MkContainedInAst(RegexAst small, RegexAst big)
    {
        var a = new RegexAst.ExprRef(Mk(small));
        var b = new RegexAst.ExprRef(Mk(big));
        return Mk(a.ContainedIn(b));
    }

    public bool IsContainedIn(string small, string big, ulong maxFuel)
    {
        var r = MkContainedIn(small, big);
        return Clone().ToRegexLimited(r, maxFuel).AlwaysEmpty();
    }

    public ExprRef MkPrefixTree(List<(byte[] Prefix, ExprRef Expr)> branches) => _exprset.MkPrefixTree(branches);

    public ExprRef Mk(RegexAst ast) =>
        Mapper.MapAst<RegexAst, ExprRef>(ast, a => a.GetArgs(), (a, newArgs) =>
        {
            switch (a)
            {
                case RegexAst.Regex r:
                    return MkRegex(r.Rx);
                case RegexAst.SearchRegex sr:
                    return MkRegexForSerach(sr.Rx);
                case RegexAst.JsonQuote jq:
                    return JsonQuote(newArgs[0], jq.Options);
                case RegexAst.ExprRef er:
                    if (!_exprset.IsValid(er.Ref)) throw new LLGuidanceException("invalid ref");
                    return er.Ref;
                case RegexAst.And:
                    return _exprset.MkAnd(newArgs);
                case RegexAst.Or:
                    return _exprset.MkOr(newArgs);
                case RegexAst.Concat:
                    return _exprset.MkConcatVec(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(newArgs));
                case RegexAst.Not:
                    return _exprset.MkNot(newArgs[0]);
                case RegexAst.LookAhead:
                    return _exprset.MkLookahead(newArgs[0], 0);
                case RegexAst.EmptyString:
                    return ExprRef.EMPTY_STRING;
                case RegexAst.NoMatch:
                    return ExprRef.NO_MATCH;
                case RegexAst.Literal l:
                    return _exprset.MkLiteral(l.S);
                case RegexAst.ByteLiteral bl:
                    return _exprset.MkByteLiteral(bl.Bytes);
                case RegexAst.Repeat rp:
                    return _exprset.MkRepeat(newArgs[0], rp.Min, rp.Max);
                case RegexAst.MultipleOf mo:
                    if (mo.D == 0) throw new LLGuidanceException("invalid multiple of");
                    return _exprset.MkRemainderIs(mo.D, mo.D, mo.S, false);
                case RegexAst.Byte b:
                    return _exprset.MkByte(b.B);
                case RegexAst.ByteSet bs:
                    if (bs.Bs.Length != _exprset.AlphabetWords) throw new LLGuidanceException("invalid byteset len");
                    return _exprset.MkByteSet(bs.Bs);
                default:
                    throw new InvalidOperationException("unknown RegexAst");
            }
        });

    public bool IsNullable(ExprRef r) => _exprset.IsNullable(r);

    // regex flags; docs copied from regex_syntax crate

    /// <summary>Enable or disable the Unicode flag (u) by default (enabled by default).</summary>
    public RegexBuilder Unicode(bool unicode)
    {
        _parserBuilder.Unicode(unicode);
        return this;
    }

    /// <summary>When disabled, translation permits expressions that may match invalid UTF-8 (enabled by default).</summary>
    public RegexBuilder Utf8(bool utf8)
    {
        _parserBuilder.Utf8(utf8);
        return this;
    }

    /// <summary>Enable verbose mode (insignificant whitespace and # comments). Disabled by default.</summary>
    public RegexBuilder IgnoreWhitespace(bool ignoreWhitespace)
    {
        _parserBuilder.IgnoreWhitespace(ignoreWhitespace);
        return this;
    }

    /// <summary>Enable or disable the case insensitive flag by default. Disabled by default.</summary>
    public RegexBuilder CaseInsensitive(bool caseInsensitive)
    {
        _parserBuilder.CaseInsensitive(caseInsensitive);
        return this;
    }

    /// <summary>Enable or disable the "dot matches any character" flag by default. Disabled by default.</summary>
    public RegexBuilder DotMatchesNewLine(bool dotMatchesNewLine)
    {
        _parserBuilder.DotMatchesNewLine(dotMatchesNewLine);
        return this;
    }

    /// <summary>Port of <c>write_regex</c>: writes /regex/ with / and control characters escaped.</summary>
    public static void WriteRegex(StringBuilder dst, string regex)
    {
        dst.Append('/');
        var escaped = false;
        foreach (var rune in regex.EnumerateRunes())
        {
            var c = rune.Value;
            if (c == '\\' && !escaped)
            {
                escaped = true;
                continue;
            }
            switch (c)
            {
                case '/':
                    dst.Append('\\').Append('/');
                    break;
                case '\n':
                    dst.Append("\\n");
                    break;
                case '\r':
                    dst.Append("\\r");
                    break;
                case '\t':
                    dst.Append("\\t");
                    break;
                default:
                    if (c < ' ')
                    {
                        dst.Append($"\\x{c:X2}");
                    }
                    else
                    {
                        if (escaped) dst.Append('\\');
                        dst.Append(rune.ToString());
                    }
                    break;
            }
            escaped = false;
        }
        if (escaped) dst.Append("\\\\");
        dst.Append('/');
    }
}

/// <summary>Port of derivre's <c>map_ast</c>: a non-recursive bottom-up map over an AST.</summary>
public static class Mapper
{
    private sealed class StackNode<T, S>(T ast, int trg)
    {
        public readonly T Ast = ast;
        public readonly int Trg = trg;
        public readonly List<S> Args = [];
    }

    public static S MapAst<T, S>(T ast, Func<T, IReadOnlyList<T>> getArgs, Func<T, List<S>, S> mapNode)
    {
        var stack = new List<StackNode<T, S>> { new(ast, 0) };
        while (stack.Count > 0)
        {
            var entry = stack[^1];
            stack.RemoveAt(stack.Count - 1);
            var args = getArgs(entry.Ast);
            if (args.Count != 0 && entry.Args.Count == 0)
            {
                // children not yet processed
                var trg = stack.Count;
                // re-push current
                stack.Add(entry);
                // and children
                for (var i = args.Count - 1; i >= 0; i--) stack.Add(new StackNode<T, S>(args[i], trg));
            }
            else
            {
                if (entry.Args.Count != args.Count) throw new InvalidOperationException("map_ast: argument count");
                var r = mapNode(entry.Ast, entry.Args);
                if (stack.Count == 0) return r;
                stack[entry.Trg].Args.Add(r);
            }
        }
        throw new InvalidOperationException("unreachable");
    }
}
