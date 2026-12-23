// Port of llguidance-1.9.1/src/earley/lexerspec.rs (LexerSpec, LexemeSpec, LexemeClass, LexemeIdx, Lexeme).

using System.Text;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

public readonly record struct LexemeClass(byte V)
{
    public static readonly LexemeClass ROOT = new(0);
    public int AsUsize => V;

    public static LexemeClass New(int cls) => cls is >= 0 and <= 255 ? new LexemeClass((byte)cls) : throw new InvalidOperationException("class too large");

    public override string ToString() => $"LexemeClass({V})";
}

/// <summary>An index into the lexeme table (a category like IDENTIFIER or STRING, or a specific lexeme like WHILE).</summary>
public readonly record struct LexemeIdx(uint V)
{
    public int AsUsize => (int)V;
    public static LexemeIdx New(int idx) => new((uint)idx);
    public override string ToString() => $"LexemeIdx({V})";
}

/// <summary>Rust <c>RangeInclusive&lt;TokenId&gt;</c>.</summary>
public readonly record struct TokenRange(uint Start, uint End)
{
    public bool Contains(uint t) => t >= Start && t <= End;
}

public sealed class LexemeSpec
{
    internal LexemeIdx Idx;
    internal MatchingLexemes SingleSet = MatchingLexemes.One(default);
    internal string Name = "";
    internal RegexAst Rx = new RegexAst.NoMatch();
    internal LexemeClass ClassValue;
    internal ExprRef CompiledRx = ExprRef.INVALID;
    internal bool EndsAtEos;
    internal bool Lazy;
    internal bool Contextual;
    internal int MaxTokensValue = int.MaxValue;
    internal bool IsExtra;
    internal bool IsSuffix;
    internal bool IsSkip;
    internal SkipRepetition SkipRepetition = SkipRepetition.Unbounded;
    internal JsonQuoteOptions? JsonOptions;
    internal List<TokenRange> TokenRanges = [];

    public LexemeClass Class => ClassValue;
    public int MaxTokens => MaxTokensValue;
    public string LexemeName => Name;

    internal LexemeSpec Clone()
    {
        var c = (LexemeSpec)MemberwiseClone();
        c.TokenRanges = [.. TokenRanges];
        return c;
    }

    public static string TokenRangesToString(List<TokenRange> tokenRanges)
    {
        var s = new StringBuilder("<[");
        foreach (var range in tokenRanges)
        {
            if (s.Length > 2) s.Append(',');
            if (range.Start == range.End) s.Append(range.Start);
            else s.Append(range.Start).Append('-').Append(range.End);
        }
        s.Append("]>");
        return s.ToString();
    }

    public string ToString(int maxLen, ExprSet? exprset)
    {
        var f = new StringBuilder();
        f.Append('[').Append(Idx.V).Append("] ").Append(Name).Append(' ');
        Rx.WriteToStr(f, maxLen, exprset);
        if (Lazy) f.Append(" lazy");
        if (IsSuffix) f.Append(" suffix");
        if (Contextual) f.Append(" contextual");
        if (IsExtra) f.Append(" extra");
        if (TokenRanges.Count != 0) f.Append(" tokens=").Append(TokenRangesToString(TokenRanges));
        return f.ToString();
    }

    public override string ToString() => ToString(512, null);

    public bool ContainsToken(uint token)
    {
        foreach (var r in TokenRanges)
        {
            if (r.Contains(token)) return true;
        }
        return false;
    }
}

public sealed class LexerSpec
{
    public List<LexemeSpec> Lexemes = [];
    public RegexBuilder RegexBuilder = new();
    public bool NoForcing;
    public bool AllowInitialSkip;
    public int NumExtraLexemes;
    public List<LexemeIdx> SkipByClass = [];
    private Dictionary<(ExprRef, SkipRepetition), LexemeClass> _classBySkip = [];
    public LexemeClass CurrentClass = new(0);
    /// <summary>regex for \xFF \[ [0-9]+ \]</summary>
    public ExprRef? SpecialTokenRx;
    public bool HasStop;
    public bool HasMaxTokens;
    public bool HasTemperature;
    public List<(string Msg, int Count)> GrammarWarnings = [];

    public LexerSpec Clone()
    {
        var c = (LexerSpec)MemberwiseClone();
        c.Lexemes = Lexemes.ConvertAll(l => l.Clone());
        c.RegexBuilder = RegexBuilder.Clone();
        c.SkipByClass = [.. SkipByClass];
        c._classBySkip = new Dictionary<(ExprRef, SkipRepetition), LexemeClass>(_classBySkip);
        c.GrammarWarnings = [.. GrammarWarnings];
        return c;
    }

    public List<string> RenderWarnings()
    {
        var totalLen = 0;
        var r = new List<string>();
        foreach (var (msg, count) in GrammarWarnings)
        {
            var s = msg;
            if (count > 1) s += $" ({count} times)";
            totalLen += Encoding.UTF8.GetByteCount(s);
            r.Add(s);
            if (totalLen > 16 * 1024)
            {
                r.Add("...");
                break;
            }
        }
        return r;
    }

    public bool CanRollback() => !HasStop && !HasMaxTokens;

    public void CheckRollback()
    {
        if (!CanRollback())
            throw new LLGuidanceException("rollback not supported with max_tokens=... or stop=... lexemes; suffix=... is OK");
    }

    /// <summary>Check if the lexeme always matches bytes.</summary>
    public bool HasForcedBytes(LexemeSpec lexSpec, ReadOnlySpan<byte> bytes) =>
        RegexBuilder.Exprset.HasSimplyForcedBytes(lexSpec.CompiledRx, bytes);

    public LexemeClass SetupLexemeClass(RegexAst skip) => SetupLexemeClassWithSkip(SkipSpec.Unbounded(skip));

    public LexemeClass SetupLexemeClassWithSkip(SkipSpec skipSpec)
    {
        var skip = skipSpec.Regex;
        var skipRepetition = skipSpec.Repetition;
        var skipNode = RegexBuilder.Mk(skip); // validate first

        if (!HasMaxTokens && !HasTemperature)
        {
            if (_classBySkip.TryGetValue((skipNode, skipRepetition), out var cls))
            {
                // re-use existing
                CurrentClass = cls;
                return cls;
            }
        }

        CurrentClass = LexemeClass.New(SkipByClass.Count);
        _classBySkip[(skipNode, skipRepetition)] = CurrentClass;
        SkipByClass.Add(new LexemeIdx(0)); // avoid assert in empty_spec()
        var spec = EmptySpec();
        spec.Name = $"SKIP{CurrentClass.AsUsize}";
        spec.Rx = skip;
        spec.IsSkip = true;
        spec.SkipRepetition = skipRepetition;
        var idx = AddLexemeSpec(spec);
        SkipByClass.RemoveAt(SkipByClass.Count - 1);
        SkipByClass.Add(idx);
        return CurrentClass;
    }

    public LexemeSet AllocLexemeSet() => new(Lexemes.Count);

    public SimpleVob AllocGrammarSet() => SimpleVob.Alloc(SkipByClass.Count);

    public LexemeSet LexemeSetWhere(Func<LexemeSpec, bool> cond)
    {
        var v = AllocLexemeSet();
        for (var idx = 0; idx < Lexemes.Count; idx++)
        {
            if (cond(Lexemes[idx])) v.Add(LexemeIdx.New(idx));
        }
        return v;
    }

    public LexemeSet AllLexemes() => LexemeSetWhere(_ => true);

    public LexemeSet LazyLexemes() => LexemeSetWhere(lex => lex.Lazy);

    public LexemeSet EosEndingLexemes() => LexemeSetWhere(lex => lex.EndsAtEos);

    public List<LexemeSpec> TokenRangeLexemes(LexemeSet possible)
    {
        var res = new List<LexemeSpec>();
        foreach (var idx in possible.Vob)
        {
            var spec = Lexemes[(int)idx];
            if (spec.TokenRanges.Count != 0) res.Add(spec);
        }
        return res;
    }

    public bool IsNullable(LexemeIdx idx) => RegexBuilder.IsNullable(Lexemes[idx.AsUsize].CompiledRx);

    public RegexVec ToRegexVec(ParserLimits limits)
    {
        var rxList = Lexemes.ConvertAll(lex => new RxLexeme { Rx = lex.CompiledRx, Priority = 0, Lazy = lex.Lazy });
        return RegexVec.NewWithExprset(RegexBuilder.Exprset.Clone(), rxList, SpecialTokenRx, limits);
    }

    private LexemeIdx AddLexemeSpec(LexemeSpec spec)
    {
        ExprRef compiled;
        if (spec.TokenRanges.Count != 0)
        {
            if (SpecialTokenRx is { } rx)
            {
                compiled = rx;
            }
            else
            {
                var rxAst = new RegexAst.Concat([new RegexAst.Byte(TokTrie.TokTrie.SPECIAL_TOKEN_MARKER), new RegexAst.Regex(@"\[[0-9]+\]")]);
                compiled = RegexBuilder.Mk(rxAst);
                SpecialTokenRx = compiled;
            }
        }
        else
        {
            compiled = RegexBuilder.Mk(spec.Rx);
        }

        if (!HasStop && !spec.IsSuffix)
        {
            HasStop = spec.Rx is RegexAst.Concat parts && parts.Args.Any(part => part is RegexAst.LookAhead);
            if (spec.EndsAtEos) HasStop = true;
        }

        if (spec.MaxTokensValue < int.MaxValue) HasMaxTokens = true;

        if (spec.JsonOptions is { } opts) compiled = RegexBuilder.JsonQuote(compiled, opts);

        for (var i = 0; i < Lexemes.Count; i++)
        {
            var lex = Lexemes[i];
            if (lex.CompiledRx == compiled && lex.ClassValue == spec.ClassValue && lex.MaxTokensValue == spec.MaxTokensValue &&
                lex.TokenRanges.SequenceEqual(spec.TokenRanges) && lex.IsExtra == spec.IsExtra && lex.IsSkip == spec.IsSkip &&
                lex.SkipRepetition == spec.SkipRepetition)
                return LexemeIdx.New(i);
        }
        var idx = LexemeIdx.New(Lexemes.Count);
        spec.Idx = idx;
        spec.SingleSet = MatchingLexemes.One(idx);
        spec.CompiledRx = compiled;
        if (spec.Name.Length == 0) spec.Name = $"[{idx.AsUsize}]";
        Lexemes.Add(spec);
        return idx;
    }

    private LexemeSpec EmptySpec()
    {
        if (SkipByClass.Count == 0) throw new InvalidOperationException("new_lexeme_class() not called");
        return new LexemeSpec { ClassValue = CurrentClass };
    }

    public LexemeIdx AddRxAndStop(string name, RegexAst bodyRx, RegexAst stopRx, bool lazy, int maxTokens, bool isSuffix)
    {
        var rx = stopRx is not RegexAst.EmptyString ? new RegexAst.Concat([bodyRx, new RegexAst.LookAhead(stopRx)]) : bodyRx;
        var spec = EmptySpec();
        spec.Name = name;
        spec.Rx = rx;
        spec.Lazy = lazy;
        spec.EndsAtEos = !lazy;
        spec.MaxTokensValue = maxTokens;
        spec.IsSuffix = isSuffix;
        return AddLexemeSpec(spec);
    }

    public LexemeIdx AddSimpleLiteral(string name, string literal, bool contextual)
    {
        var spec = EmptySpec();
        spec.Name = name;
        spec.Rx = new RegexAst.Literal(literal);
        spec.Contextual = contextual;
        return AddLexemeSpec(spec);
    }

    public LexemeIdx AddSpecialToken(string name, List<TokenRange> tokenRanges)
    {
        var spec = EmptySpec();
        spec.Name = name;
        spec.TokenRanges = tokenRanges;
        return AddLexemeSpec(spec);
    }

    public LexemeIdx AddGreedyLexeme(string name, RegexAst rx, bool contextual, JsonQuoteOptions? jsonOptions, int maxTokens)
    {
        var spec = EmptySpec();
        spec.Name = name;
        spec.Rx = rx;
        spec.Contextual = contextual;
        spec.JsonOptions = jsonOptions;
        spec.MaxTokensValue = maxTokens;
        return AddLexemeSpec(spec);
    }

    public void AddExtraLexemes(IReadOnlyList<string> extraLexemes)
    {
        if (NumExtraLexemes != 0) throw new InvalidOperationException("assertion failed: self.num_extra_lexemes == 0");
        NumExtraLexemes = extraLexemes.Count;
        var lex0 = Lexemes.Count;
        for (var idx = 0; idx < extraLexemes.Count; idx++)
        {
            var spec = EmptySpec();
            spec.Name = $"$extra_{idx}";
            spec.Rx = new RegexAst.Regex(extraLexemes[idx]);
            spec.IsExtra = true;
            AddLexemeSpec(spec);
        }
        if (Lexemes.Count - lex0 != NumExtraLexemes) throw new InvalidOperationException("repeating slices?");
    }

    public LexemeIdx ExtraLexeme(int idx)
    {
        if (!(idx < NumExtraLexemes)) throw new InvalidOperationException("assertion failed: idx < self.num_extra_lexemes");
        return Lexemes[Lexemes.Count - NumExtraLexemes + idx].Idx;
    }

    public string DbgLexemeSet(LexemeSet vob) =>
        $"Lexemes( {string.Join(", ", vob.Vob.ToList().Select(i => $"[{i}]"))} )";

    public LexemeSpec LexemeSpec(LexemeIdx idx) => Lexemes[idx.AsUsize];

    public ulong Cost() => RegexBuilder.Exprset.Cost;

    public LexemeIdx SkipId(LexemeClass cls) => SkipByClass[cls.AsUsize];

    public string LexemeDefToString(LexemeIdx idx) => Lexemes[idx.AsUsize].ToString(512, RegexBuilder.Exprset);

    public string DbgLexemeSetExt(SimpleVob vob) =>
        $"LexemesExt(\n    {string.Join("\n    ", vob.ToList().Select(i => LexemeDefToString(LexemeIdx.New((int)i))))}\n)";

    public override string ToString()
    {
        var f = new StringBuilder("LexerSpec { lexemes: [\n");
        foreach (var lex in Lexemes) f.Append("  ").Append(lex.ToString(512, RegexBuilder.Exprset)).Append('\n');
        f.Append(']').Append(HasStop ? " has_stop" : "").Append(HasMaxTokens ? " has_max_tokens" : "").Append(" }");
        return f.ToString();
    }
}

public sealed class Lexeme
{
    public MatchingLexemesIdx Idx;
    private readonly byte[] _bytes;
    private readonly uint _hiddenLen;
    private readonly bool _isSuffix;

    public Lexeme(MatchingLexemesIdx idx, byte[] bytes, uint hiddenLen, bool isSuffix)
    {
        Idx = idx;
        _bytes = bytes;
        _hiddenLen = hiddenLen;
        _isSuffix = isSuffix;
    }

    public static Lexeme JustIdx(MatchingLexemesIdx idx) => new(idx, [], 0, false);

    public static Lexeme SingleIdx(LexemeIdx idx) => JustIdx(MatchingLexemesIdx.Single(idx));

    public static Lexeme Bogus() => SingleIdx(new LexemeIdx(0));

    public bool IsBogus() => _bytes.Length == 0 && Idx.IsSingle && Idx.SingleIdx == new LexemeIdx(0);

    public bool IsSuffix => _isSuffix;

    public int NumHiddenBytes => (int)_hiddenLen;

    public int NumVisibleBytes => _bytes.Length - NumHiddenBytes;

    public ReadOnlySpan<byte> VisibleBytes => _bytes.AsSpan(0, NumVisibleBytes);

    public ReadOnlySpan<byte> UpperVisibleBytes(bool isLexeme) => isLexeme || !_isSuffix ? VisibleBytes : AllBytes;

    public ReadOnlySpan<byte> HiddenBytes => _bytes.AsSpan(NumVisibleBytes);

    public ReadOnlySpan<byte> AllBytes => _bytes;

    public override string ToString() =>
        $"Lexeme({Idx}, {RustFmt.DebugStr(Bytes.LimitBytes(VisibleBytes, 100))} + {RustFmt.DebugStr(Bytes.LimitBytes(HiddenBytes, 100))}{(_isSuffix ? " suffix" : "")})";
}
