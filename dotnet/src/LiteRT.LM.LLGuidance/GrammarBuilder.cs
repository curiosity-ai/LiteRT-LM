// Port of llguidance-1.9.1/src/grammar_builder.rs (GrammarBuilder, NodeRef, RegexBuilder, GrammarResult).

using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

public readonly record struct NodeRef
{
    internal readonly SymIdx Idx;
    internal readonly HashId? ParamId;
    internal readonly int GrammarId;

    internal NodeRef(SymIdx idx, HashId? paramId, int grammarId)
    {
        Idx = idx;
        ParamId = paramId;
        GrammarId = grammarId;
    }

    public static readonly NodeRef BOGUS = new(SymIdx.BOGUS, null, int.MaxValue);

    public bool IsParametric => ParamId.HasValue;
}

public sealed class GrammarResult(GrammarBuilder builder, SymIdx startNode)
{
    public GrammarBuilder Builder { get; } = builder;
    public SymIdx StartNode { get; } = startNode;
}

/// <summary>Lexeme regex builder of a <see cref="GrammarBuilder"/> (Rust <c>grammar_builder::RegexBuilder</c>).</summary>
public sealed class GrammarRegexBuilder
{
    internal LexerSpec Spec = new();

    private static List<RegexAst> MapIds(List<ExprRef> nodes) => nodes.ConvertAll(n => (RegexAst)new RegexAst.ExprRef(n));

    public ExprRef AddAst(RegexAst ast) => Spec.RegexBuilder.Mk(ast);

    public ExprRef Regex(string rx) => Spec.RegexBuilder.MkRegex(rx);

    public ExprRef Literal(string s) => AddAst(new RegexAst.Literal(s));

    public ExprRef Concat(List<ExprRef> nodes)
    {
        if (nodes.Count == 1) return nodes[0];
        if (nodes.Count == 0) return ExprRef.EMPTY_STRING;
        return AddAst(new RegexAst.Concat(MapIds(nodes)));
    }

    public ExprRef Select(List<ExprRef> nodes)
    {
        if (nodes.Count == 1) return nodes[0];
        if (nodes.Count == 0) return ExprRef.NO_MATCH;
        return AddAst(new RegexAst.Or(MapIds(nodes)));
    }

    public ExprRef ZeroOrMore(ExprRef node) => Repeat(node, 0, null);

    public ExprRef OneOrMore(ExprRef node) => Repeat(node, 1, null);

    public ExprRef Optional(ExprRef node) => Repeat(node, 0, 1);

    public ExprRef Repeat(ExprRef node, uint min, uint? max) =>
        AddAst(new RegexAst.Repeat(new RegexAst.ExprRef(node), min, max ?? uint.MaxValue));

    public ExprRef Not(ExprRef node) => AddAst(new RegexAst.Not(new RegexAst.ExprRef(node)));

    public ExprRef And(List<ExprRef> nodes)
    {
        if (nodes.Count == 1) return nodes[0];
        return AddAst(new RegexAst.And(MapIds(nodes)));
    }

    public ExprRef Or(List<ExprRef> nodes) => Select(nodes);
}

public sealed class GrammarBuilder
{
    private const int K = 4;

    internal Grammar Grammar = new(null);
    // this is only used for validation of NodeRef's
    private int _currGrammarIdx;
    private LexemeClass _currLexemeClass = LexemeClass.ROOT;
    private NodeRef _currStartIdx = NodeRef.BOGUS;
    public GrammarRegexBuilder Regex = new();
    private readonly ITokenizerEnv? _tokEnv;
    private readonly ParserLimits _limits;
    private readonly Dictionary<string, int> _warnings = [];

    private readonly Dictionary<string, NodeRef> _strings = [];
    private readonly Dictionary<(NodeRef, int), NodeRef> _atMostCache = [];
    private readonly Dictionary<(NodeRef, int), NodeRef> _repeatExactCache = [];

    private readonly HashCons<ParamExpr> _params = new();
    private readonly HashId _selfRef;

    public GrammarBuilder(ITokenizerEnv? tokEnv, ParserLimits limits)
    {
        _selfRef = _params.Insert(ParamExpr.SelfRef);
        _limits = limits;
        _tokEnv = tokEnv;
    }

    internal ITokenizerEnv? TokEnv => _tokEnv;
    internal ParserLimits Limits => _limits;

    public void CheckLimits()
    {
        if (Regex.Spec.Cost() > _limits.InitialLexerFuel)
            throw new LLGuidanceException(
                $"initial lexer configuration (grammar) too big (limit for this grammar: {_limits.InitialLexerFuel})");
        var size = Grammar.NumSymbols();
        if (size > _limits.MaxGrammarSize)
            throw new LLGuidanceException($"grammar size (number of symbols) too big (limit for this grammar: {_limits.MaxGrammarSize})");
    }

    public void AddWarning(string msg)
    {
        _warnings.TryGetValue(msg, out var c);
        _warnings[msg] = c + 1;
    }

    public List<(string, int)> GetWarnings()
    {
        var warnings = _warnings.Select(kv => (kv.Key, kv.Value)).ToList();
        warnings.Sort((a, b) => string.CompareOrdinal(a.Key, b.Key));
        return warnings;
    }

    public SymIdx AddGrammar(LLGuidanceOptions options, RegexAst skip) => AddGrammarWithSkip(options, SkipSpec.Unbounded(skip));

    public SymIdx AddGrammarWithSkip(LLGuidanceOptions options, SkipSpec skip)
    {
        CheckLimits();

        _currLexemeClass = Regex.Spec.SetupLexemeClassWithSkip(skip);

        _strings.Clear();
        _atMostCache.Clear();
        _repeatExactCache.Clear();

        _currGrammarIdx++;

        // We'll swap these as we add more grammars, so this setting is local to the grammar
        var utf8 = !options.AllowInvalidUtf8;
        Regex.Spec.RegexBuilder.Unicode(utf8);
        Regex.Spec.RegexBuilder.Utf8(utf8);

        // if any grammar sets it, it is inherited by the lexer
        if (options.NoForcing) Regex.Spec.NoForcing = true;
        if (options.AllowInitialSkip) Regex.Spec.AllowInitialSkip = true;

        // add root node
        _currStartIdx = NewNode("start");
        Grammar.SymPropsMut(_currStartIdx.Idx).IsStart = true;
        return _currStartIdx.Idx;
    }

    private NodeRef LexemeToNode(LexemeIdx lxId)
    {
        var lname = Regex.Spec.LexemeSpec(lxId).Name;
        var r = NewNode(lname);
        Grammar.MakeTerminal(r.Idx, lxId, Regex.Spec);
        return r;
    }

    public int Size => Grammar.NumSymbols();

    public NodeRef String(string s)
    {
        if (_strings.TryGetValue(s, out var r0)) return r0;
        NodeRef r;
        if (s.Length == 0)
        {
            r = NewNode("empty");
            Grammar.AddRule(r.Idx, []);
        }
        else
        {
            var lxId = Regex.Spec.AddGreedyLexeme(Bytes.LimitStr(s, 20), new RegexAst.Literal(s), false, null, int.MaxValue);
            r = LexemeToNode(lxId);
        }
        _strings[s] = r;
        return r;
    }

    private static string RangeDbg(TokenRange r) => $"{r.Start}..={r.End}";

    public NodeRef TokenRanges(List<TokenRange> tokenRanges)
    {
        CheckLimits();

        var trie = _tokEnv?.TokTrie;
        foreach (var r in tokenRanges)
        {
            if (!(r.Start <= r.End)) throw new LLGuidanceException($"Invalid token range: {RangeDbg(r)}");
            if (trie != null && !(r.End < (uint)trie.VocabSize)) throw new LLGuidanceException($"Token range end too large: {r.End}");
        }

        if (trie == null) AddWarning("no tokenizer - can't validate <[...]>");

        var name = LexemeSpec.TokenRangesToString(tokenRanges);
        var id = Regex.Spec.AddSpecialToken(name, tokenRanges);
        return LexemeToNode(id);
    }

    public NodeRef NegatedTokenRanges(List<TokenRange> tokenRanges)
    {
        List<TokenRange> negatedRanges;
        if (_tokEnv is { } te)
        {
            var trie = te.TokTrie;
            uint min = 0, max = (uint)trie.VocabSize - 1;
            if (tokenRanges.Count == 0) throw new LLGuidanceException("negation of empty token ranges is not supported");

            var sorted = tokenRanges.OrderBy(r => r.Start).ToList(); // stable, like sort_by_key
            var negated = new List<TokenRange>();
            var current = min;
            foreach (var range in sorted)
            {
                if (!(range.End < (uint)trie.VocabSize)) throw new LLGuidanceException($"Token range end too large: {range.End}");
                if (!(range.Start <= range.End)) throw new LLGuidanceException($"Invalid token range: {RangeDbg(range)}");
                var (start, end) = (range.Start, range.End);
                // skip this range, it is already covered by the previous one
                if (end < current) continue;
                // add a range from the current to the start of this one
                if (start > current) negated.Add(new TokenRange(current, start - 1));
                // update the current to the end of this range
                current = Math.Max(current, end + 1);
            }
            // add the last range from the current to the max
            if (current <= max) negated.Add(new TokenRange(current, max));
            negatedRanges = negated;
        }
        else
        {
            AddWarning("no tokenizer - can't validate <[^...]>");
            negatedRanges = [new TokenRange(TokTrie.TokTrie.INVALID_TOKEN, TokTrie.TokTrie.INVALID_TOKEN)];
        }

        var name = LexemeSpec.TokenRangesToString(negatedRanges);
        var id = Regex.Spec.AddSpecialToken(name, negatedRanges);
        return LexemeToNode(id);
    }

    public NodeRef SpecialToken(string token)
    {
        CheckLimits();

        uint tokId;
        if (_tokEnv is { } te)
        {
            var trie = te.TokTrie;
            if (trie.GetSpecialToken(token) is { } t)
            {
                tokId = t;
            }
            else
            {
                var spec = trie.GetSpecialTokens();
                throw new LLGuidanceException(
                    $"unknown special token: {RustFmt.DebugStr(token)}; following special tokens are available: {trie.TokensDbg(spec.ToArray())}");
            }
        }
        else
        {
            AddWarning("no tokenizer - can't validate <special_token>");
            tokId = TokTrie.TokTrie.INVALID_TOKEN;
        }

        var idx = Regex.Spec.AddSpecialToken(token, [new TokenRange(tokId, tokId)]);
        return LexemeToNode(idx);
    }

    public NodeRef AnyToken()
    {
        CheckLimits();
        TokenRange range;
        if (_tokEnv is { } te)
        {
            range = new TokenRange(0, (uint)te.TokTrie.VocabSize - 1);
        }
        else
        {
            AddWarning("no tokenizer - can't validate <any_token>");
            range = new TokenRange(TokTrie.TokTrie.INVALID_TOKEN, TokTrie.TokTrie.INVALID_TOKEN);
        }
        var idx = Regex.Spec.AddSpecialToken("<[*]>", [range]);
        return LexemeToNode(idx);
    }

    public NodeRef GenGrammar(GenGrammarOptions data, NodeProps props)
    {
        if (props.MaxTokens.HasValue) Regex.Spec.HasMaxTokens = true;
        if (data.Temperature.HasValue) Regex.Spec.HasTemperature = true;
        var r = NewNode("gg");
        Grammar.ApplyNodeProps(r.Idx, props);
        Grammar.MakeGenGrammar(r.Idx, data);
        return r;
    }

    public NodeRef Gen(GenOptions data, NodeProps props)
    {
        CheckLimits();

        var emptyStop = data.StopRx is RegexAst.EmptyString;
        var lazy = data.Lazy ?? !emptyStop;
        var name = props.CaptureName ?? "gen";
        var lhs = NewNode(name);
        var lxId = Regex.Spec.AddRxAndStop(Grammar.SymName(lhs.Idx), data.BodyRx, data.StopRx, lazy, props.MaxTokens ?? int.MaxValue,
            data.IsSuffix ?? false);
        Grammar.ApplyNodeProps(lhs.Idx, props);
        var symprops = Grammar.SymPropsMut(lhs.Idx);
        if (data.Temperature is { } t) symprops.Temperature = t;
        symprops.StopCaptureName = data.StopCaptureName;
        Grammar.MakeTerminal(lhs.Idx, lxId, Regex.Spec);
        return lhs;
    }

    public NodeRef Lexeme(ExprRef rx) => LexemeExt(rx, null, new NodeProps());

    public NodeRef LexemeExt(ExprRef rx, float? temperature, NodeProps props)
    {
        var idx = Regex.Spec.AddGreedyLexeme(props.CaptureName ?? "", new RegexAst.ExprRef(rx), false, null, props.MaxTokens ?? int.MaxValue);
        var r = LexemeToNode(idx);
        Grammar.ApplyNodeProps(r.Idx, props);
        if (temperature is { } t) Grammar.SetTemperature(r.Idx, t);
        return r;
    }

    public bool NeedsParam(NodeRef node) => node.ParamId is { } pid && _params.Get(pid).NeedsParam;

    public string NodeToString(NodeRef node) =>
        node.IsParametric ? $"{Grammar.SymName(node.Idx)}::{_params.Get(node.ParamId!.Value)}" : Grammar.SymName(node.Idx);

    private (List<(SymIdx, ParamExpr)>, bool) ChildNodes(ReadOnlySpan<NodeRef> nodes)
    {
        var opts = new List<(SymIdx, ParamExpr)>(nodes.Length);
        foreach (var e in nodes)
        {
            if (e.GrammarId != _currGrammarIdx) throw new InvalidOperationException("assertion failed: e.grammar_id == self.curr_grammar_idx");
            var param = e.ParamId is { } id ? _params.Get(id) : ParamExpr.Null;
            opts.Add((e.Idx, param));
        }
        var needsParam = opts.Any(o => o.Item2.NeedsParam);
        return (opts, needsParam);
    }

    public void Rename(NodeRef node, string name) => Grammar.RenameSymbol(node.Idx, name);

    public NodeRef Select(ReadOnlySpan<NodeRef> options) => SelectWithCond(options, []);

    public NodeRef SelectWithCond(ReadOnlySpan<NodeRef> options, List<ParamCond> conds)
    {
        var (ch, needsParam) = ChildNodes(options);
        if (options.Length == 1 && conds.Count == 0) return options[0];
        var r = NewParamNode("", needsParam || conds.Count != 0);
        var empty = Empty().Idx;
        if (!(conds.Count == 0 || ch.Count == conds.Count)) throw new InvalidOperationException("assertion failed: conds.is_empty() || ch.len() == conds.len()");
        conds = [.. conds];
        conds.Reverse();
        foreach (var n in ch)
        {
            ParamCond cond;
            if (conds.Count > 0)
            {
                cond = conds[^1];
                conds.RemoveAt(conds.Count - 1);
            }
            else
            {
                cond = ParamCond.True;
            }
            var v = n.Item1 == empty ? new List<(SymIdx, ParamExpr)>() : [n];
            Grammar.AddRuleExt(r.Idx, cond, v);
        }
        return r;
    }

    public NodeRef Join(ReadOnlySpan<NodeRef> values) => JoinProps(values, new NodeProps());

    public NodeRef JoinProps(ReadOnlySpan<NodeRef> values, NodeProps props)
    {
        var (ch, needsParam) = ChildNodes(values);
        var empty = Empty().Idx;
        ch.RemoveAll(n => n.Item1 == empty);
        if (ch.Count == 0) return Empty();
        if (ch.Count == 1 && props.Equals(new NodeProps()))
        {
            HashId? paramId = null;
            foreach (var v in values)
            {
                if (v.Idx == ch[0].Item1)
                {
                    paramId = v.ParamId;
                    break;
                }
            }
            // if param_id is Some, but needs_param is false, it means this node doesn't have to be parametric if we
            // wrap it (so we do it)
            if (paramId == null || needsParam) return new NodeRef(ch[0].Item1, paramId, _currGrammarIdx);
        }
        var r = NewParamNode("", needsParam);
        Grammar.ApplyNodeProps(r.Idx, props);
        Grammar.AddRuleExt(r.Idx, ParamCond.True, ch);
        return r;
    }

    public NodeRef Empty() => String("");

    public int NumNodes => Grammar.NumSymbols();

    private void AddRule(NodeRef node, ReadOnlySpan<NodeRef> children)
    {
        var (ch, needsParam) = ChildNodes(children);
        if (needsParam && !node.IsParametric) throw new InvalidOperationException("assertion failed: !needs_param || node.is_parametric()");
        Grammar.AddRuleExt(node.Idx, ParamCond.True, ch);
    }

    public NodeRef Optional(NodeRef value)
    {
        var p = NewWrapperNode("", value);
        AddRule(p, []);
        AddRule(p, [value]);
        return p;
    }

    public NodeRef OneOrMore(NodeRef elt)
    {
        var p = NewWrapperNode("plus", elt);
        AddRule(p, [elt]);
        AddRule(p, [p, elt]);
        return p;
    }

    public NodeRef ZeroOrMore(NodeRef elt)
    {
        var p = NewWrapperNode("star", elt);
        AddRule(p, []);
        AddRule(p, [p, elt]);
        return p;
    }

    // at_most() creates a rule which accepts at most 'n' copies of element 'elt'. It recursively factors the
    // sequence into K-size pieces, in an attempt to keep grammar size O(log(n)).
    private NodeRef AtMost(NodeRef elt, int n)
    {
        if (_atMostCache.TryGetValue((elt, n), out var r0)) return r0;
        NodeRef r;
        if (n == 0)
        {
            // If the max ('n') is 0, an empty rule
            r = Empty();
        }
        else if (n == 1)
        {
            // If 'n' is 1, an optional rule of length 1
            r = Optional(elt);
        }
        else if (n < 3 * K)
        {
            // If 'n' is below a fixed number (currently 12), the rule is a choice of all the rules of fixed length
            // from 0 to 'n'.
            var options = new NodeRef[n + 1];
            for (var k = 0; k <= n; k++) options[k] = SimpleRepeat(elt, k);
            r = Select(options);
        }
        else
        {
            // Above a fixed number we "factor" the sequence into K-sized pieces.
            var eltK = SimpleRepeat(elt, K);
            // sequences of length less than (n/K)*K
            var eltMaxNk = AtMost(eltK, n / K - 1);
            var eltMaxK = AtMost(elt, K - 1);
            eltMaxNk = Join([eltMaxNk, eltMaxK]);
            // sequences of length between (n/K)*K and 'n', inclusive
            var eltNk = RepeatExact(eltK, n / K);
            var left = AtMost(elt, n % K);
            var eltN = Join([eltNk, left]);
            r = Select([eltN, eltMaxNk]);
        }
        _atMostCache[(elt, n)] = r;
        return r;
    }

    // simple_repeat() "simply" repeats the element ('elt') 'n' times (O(n); only for small 'n').
    private NodeRef SimpleRepeat(NodeRef elt, int n)
    {
        var eltN = new NodeRef[n];
        Array.Fill(eltN, elt);
        return Join(eltN);
    }

    // Repeat element 'elt' exactly 'n' times, using factoring in an attempt to keep grammar size O(log(n)).
    private NodeRef RepeatExact(NodeRef elt, int n)
    {
        if (_repeatExactCache.TryGetValue((elt, n), out var r0)) return r0;
        NodeRef r;
        if (n > 2 * K)
        {
            // For large 'n', try to keep the number of rules O(log(n)) by "factoring" into K-sized pieces
            var eltK = SimpleRepeat(elt, K);
            var inner = RepeatExact(eltK, n / K);
            var left = n % K;
            var eltLeft = new NodeRef[left + 1];
            Array.Fill(eltLeft, elt, 0, left);
            eltLeft[left] = inner;
            r = Join(eltLeft);
        }
        else
        {
            // For small 'n' (currently, 8 or less), simply repeat 'elt' 'n' times.
            r = SimpleRepeat(elt, n);
        }
        _repeatExactCache[(elt, n)] = r;
        return r;
    }

    // at_least() accepts a sequence of at least 'n' copies of element 'elt'.
    private NodeRef AtLeast(NodeRef elt, int n)
    {
        var z = ZeroOrMore(elt);
        if (n == 0) return z;
        var r = RepeatExact(elt, n);
        return Join([r, z]);
    }

    /// <summary>Create a rule which accepts from 'min' to 'max' copies of element 'elt', inclusive.</summary>
    public NodeRef Repeat(NodeRef elt, int min, int? max0)
    {
        if (max0 is not { } max) return AtLeast(elt, min);
        if (!(min <= max)) throw new InvalidOperationException("assertion failed: min <= max");
        if (min == max) return RepeatExact(elt, min);
        if (min == 0) return AtMost(elt, max);
        var d = max - min;
        var common = RepeatExact(elt, min);
        var extra = AtMost(elt, d);
        return Join([common, extra]);
    }

    public NodeRef NewNode(string name)
    {
        var id = Grammar.FreshSymbolExt(name, new SymbolProps { GrammarId = _currLexemeClass });
        return new NodeRef(id, null, _currGrammarIdx);
    }

    public NodeRef NewParamNode(string name, bool needsParam)
    {
        var r = NewNode(name);
        if (needsParam)
        {
            Grammar.MakeParametric(r.Idx);
            r = new NodeRef(r.Idx, _selfRef, r.GrammarId);
        }
        return r;
    }

    private NodeRef NewWrapperNode(string name, NodeRef wrapperFor) => NewParamNode(name, NeedsParam(wrapperFor));

    public void SetPlaceholder(NodeRef placeholder, NodeRef node)
    {
        var (ch, _) = ChildNodes([node, placeholder]);
        ch.RemoveAt(ch.Count - 1);
        try
        {
            Grammar.CheckEmptySymbolParametricOk(placeholder.Idx);
        }
        catch (LLGuidanceException e)
        {
            throw new InvalidOperationException($"placeholder already set: {e.Message}");
        }
        Grammar.AddRuleExt(placeholder.Idx, ParamCond.True, ch);
    }

    public void SetStartNode(NodeRef node) => SetPlaceholder(_currStartIdx, node);

    public void LinkGenGrammar(NodeRef gg, SymIdx grmStart) => Grammar.LinkGenGrammar(gg.Idx, grmStart);

    public GrammarResult Finalize(SymIdx symidx) => new(this, symidx);

    public NodeRef Apply(NodeRef id, ParamExpr? param)
    {
        if (param is not { } p)
        {
            if (id.IsParametric) throw new LLGuidanceException($"rule '{Grammar.SymName(id.Idx)}' is parametric, but no parameter provided");
            return id;
        }
        if (!id.IsParametric) throw new LLGuidanceException($"rule '{Grammar.SymName(id.Idx)}' is not parametric, but parameter provided");
        var paramId = _params.Insert(p);
        return new NodeRef(id.Idx, paramId, id.GrammarId);
    }
}
