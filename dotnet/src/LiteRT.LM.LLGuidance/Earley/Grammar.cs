// Port of llguidance-1.9.1/src/earley/grammar.rs (Grammar, CGrammar, symbols, parametric grammars, optimizations).

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;

namespace LiteRT.LM.LLGuidance.Earley;

public readonly record struct SymIdx(uint V)
{
    public static readonly SymIdx BOGUS = new(uint.MaxValue);
    public int AsUsize => (int)V;
    public override string ToString() => $"SymIdx({V})";
}

public sealed class SymbolProps : IEquatable<SymbolProps>
{
    public int MaxTokens = int.MaxValue;
    public string? CaptureName;
    public string? StopCaptureName;
    public float Temperature;
    public LexemeClass GrammarId = LexemeClass.ROOT;
    public bool IsStart;
    public bool Parametric;

    public SymbolProps Clone() => (SymbolProps)MemberwiseClone();

    /// <summary>Special nodes can't be removed in grammar optimizations.</summary>
    public bool IsSpecial() => MaxTokens < int.MaxValue || CaptureName != null || StopCaptureName != null || IsStart;

    /// <summary>Used when a rule like 'self -> [self.for_wrapper()]' is added.</summary>
    public SymbolProps ForWrapper()
    {
        if (Parametric) throw new InvalidOperationException("assertion failed: !self.parametric");
        return new SymbolProps { MaxTokens = MaxTokens, Temperature = Temperature, GrammarId = GrammarId };
    }

    public ParamExpr NeutralParam() => Parametric ? ParamExpr.SelfRef : ParamExpr.Null;

    public bool Equals(SymbolProps? o) => o is not null && MaxTokens == o.MaxTokens && CaptureName == o.CaptureName &&
        StopCaptureName == o.StopCaptureName && Temperature.Equals(o.Temperature) && GrammarId == o.GrammarId &&
        IsStart == o.IsStart && Parametric == o.Parametric;

    public override bool Equals(object? obj) => Equals(obj as SymbolProps);

    public override int GetHashCode() => HashCode.Combine(MaxTokens, CaptureName, StopCaptureName, Temperature, GrammarId);

    public override string ToString()
    {
        var sb = new StringBuilder();
        if (CaptureName != null) sb.Append(" CAPTURE");
        if (StopCaptureName != null) sb.Append(" STOP-CAPTURE=").Append(StopCaptureName);
        if (MaxTokens < 10000) sb.Append(" max_tokens=").Append(MaxTokens);
        if (Temperature != 0.0f) sb.Append(" temp=").Append(RustFmt.FixedF32(Temperature, 2));
        return sb.ToString();
    }
}

public readonly record struct ParamValue(ulong V)
{
    public const int NUM_BITS = 64;
    public bool IsDefault => V == 0;
    public override string ToString() => $"0x{V:x}";
}

public readonly record struct ParamRef
{
    public readonly byte Start;
    public readonly byte End;

    private ParamRef(byte start, byte end, bool _)
    {
        Start = start;
        End = end;
    }

    public ParamRef(byte start, byte end)
    {
        if (!(start < ParamValue.NUM_BITS)) throw new InvalidOperationException("assertion failed: start < ParamValue::NUM_BITS as u8");
        if (!(end <= ParamValue.NUM_BITS)) throw new InvalidOperationException("assertion failed: end <= ParamValue::NUM_BITS as u8");
        if (!(start < end)) throw new InvalidOperationException("assertion failed: start < end");
        Start = start;
        End = end;
    }

    public static ParamRef Full() => new(0, ParamValue.NUM_BITS, false);

    public static ParamRef SingleBit(byte k)
    {
        if (!(k < ParamValue.NUM_BITS)) throw new InvalidOperationException("assertion failed: k < ParamValue::NUM_BITS as u8");
        return new ParamRef(k, (byte)(k + 1), false);
    }

    public int Len => End - Start;
    public bool IsEmpty => Len == 0;

    public ulong Mask
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            var l = Len;
            return l == 64 ? ulong.MaxValue : ((1UL << l) - 1) << Start;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ParamValue Eval(ParamValue m) => new((m.V & Mask) >> Start);

    public override string ToString() => Start == 0 && End == ParamValue.NUM_BITS ? "_" : $"[{Start}:{End}]";
}

public enum ParamExprKind : byte { Null, Const, Incr, Decr, BitOr, BitAnd, SelfRef }

/// <summary>Rust <c>enum ParamExpr</c> (a small value type here).</summary>
public readonly record struct ParamExpr(ParamExprKind Kind, ulong Value = 0, ParamRef Ref = default)
{
    public static readonly ParamExpr Null = new(ParamExprKind.Null);
    public static readonly ParamExpr SelfRef = new(ParamExprKind.SelfRef);
    public static ParamExpr Const(ParamValue v) => new(ParamExprKind.Const, v.V);
    public static ParamExpr Incr(ParamRef r) => new(ParamExprKind.Incr, 0, r);
    public static ParamExpr Decr(ParamRef r) => new(ParamExprKind.Decr, 0, r);
    public static ParamExpr BitOr(ParamValue v) => new(ParamExprKind.BitOr, v.V);
    public static ParamExpr BitAnd(ParamValue v) => new(ParamExprKind.BitAnd, v.V);

    public ParamValue Eval(ParamValue m)
    {
        switch (Kind)
        {
            case ParamExprKind.Null: return default;
            case ParamExprKind.Const: return new ParamValue(Value);
            case ParamExprKind.SelfRef: return m;
            case ParamExprKind.Incr:
                return (m.V & Ref.Mask) == Ref.Mask ? m : new ParamValue(m.V + (1UL << Ref.Start));
            case ParamExprKind.Decr:
                return (m.V & Ref.Mask) == 0 ? m : new ParamValue(m.V - (1UL << Ref.Start));
            case ParamExprKind.BitOr: return new ParamValue(m.V | Value);
            default: return new ParamValue(m.V & Value);
        }
    }

    public bool IsNull => Kind == ParamExprKind.Null;
    public bool IsSelfRef => Kind == ParamExprKind.SelfRef;
    public bool NeedsParam => Kind is not (ParamExprKind.Null or ParamExprKind.Const);

    public override string ToString()
    {
        switch (Kind)
        {
            case ParamExprKind.Null: return "null";
            case ParamExprKind.SelfRef: return "_";
            case ParamExprKind.Const: return new ParamValue(Value).ToString();
            case ParamExprKind.Incr: return $"incr({Ref})";
            case ParamExprKind.Decr: return $"decr({Ref})";
            case ParamExprKind.BitOr:
                return BitOperations.PopCount(Value) == 1
                    ? $"set_bit({BitOperations.TrailingZeroCount(Value)})"
                    : $"bit_or({new ParamValue(Value)})";
            default:
                return BitOperations.PopCount(~Value) == 1
                    ? $"clear_bit({BitOperations.TrailingZeroCount(~Value)})"
                    : $"bit_and({new ParamValue(Value)})";
        }
    }
}

public enum ParamCondKind : byte
{
    True, NE, EQ, LE, LT, GE, GT, BitCountNE, BitCountEQ, BitCountLE, BitCountLT, BitCountGE, BitCountGT, And, Or, Not,
}

/// <summary>Rust <c>enum ParamCond</c>; structural equality (record).</summary>
public sealed record ParamCond(ParamCondKind Kind, ParamRef Ref = default, ulong Value = 0, ParamCond? A = null, ParamCond? B = null)
{
    public static readonly ParamCond True = new(ParamCondKind.True);

    public static ParamCond Cmp(ParamCondKind kind, ParamRef r, ulong v) => new(kind, r, v);
    public static ParamCond MkAnd(ParamCond a, ParamCond b) => new(ParamCondKind.And, default, 0, a, b);
    public static ParamCond MkOr(ParamCond a, ParamCond b) => new(ParamCondKind.Or, default, 0, a, b);
    public static ParamCond MkNot(ParamCond a) => new(ParamCondKind.Not, default, 0, a);

    public bool Eval(ParamValue m)
    {
        switch (Kind)
        {
            case ParamCondKind.True: return true;
            case ParamCondKind.NE: return Ref.Eval(m).V != Value;
            case ParamCondKind.EQ: return Ref.Eval(m).V == Value;
            case ParamCondKind.LE: return Ref.Eval(m).V <= Value;
            case ParamCondKind.LT: return Ref.Eval(m).V < Value;
            case ParamCondKind.GE: return Ref.Eval(m).V >= Value;
            case ParamCondKind.GT: return Ref.Eval(m).V > Value;
            case ParamCondKind.BitCountNE: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) != Value;
            case ParamCondKind.BitCountEQ: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) == Value;
            case ParamCondKind.BitCountLE: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) <= Value;
            case ParamCondKind.BitCountLT: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) < Value;
            case ParamCondKind.BitCountGE: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) >= Value;
            case ParamCondKind.BitCountGT: return (ulong)BitOperations.PopCount(Ref.Eval(m).V) > Value;
            case ParamCondKind.And: return A!.Eval(m) && B!.Eval(m);
            case ParamCondKind.Or: return A!.Eval(m) || B!.Eval(m);
            default: return !A!.Eval(m);
        }
    }

    public bool IsTrue => Kind == ParamCondKind.True;

    public bool IsAtom => Kind is not (ParamCondKind.True or ParamCondKind.And or ParamCondKind.Or or ParamCondKind.Not);

    public override string ToString()
    {
        var pv = new ParamValue(Value);
        switch (Kind)
        {
            case ParamCondKind.True: return "true";
            case ParamCondKind.NE: return $"ne({Ref}, {pv})";
            case ParamCondKind.EQ:
                if (Ref.Len == 1 && Value == 0) return $"bit_clear({Ref.Start})";
                if (Ref.Len == 1 && Value == 1) return $"bit_set({Ref.Start})";
                if (Value == 0) return $"is_zeros({Ref})";
                if (Value == (Ref.Mask >> Ref.Start)) return $"is_ones({Ref})";
                return $"eq({Ref}, {pv})";
            case ParamCondKind.LE: return $"le({Ref}, {pv})";
            case ParamCondKind.LT: return $"lt({Ref}, {pv})";
            case ParamCondKind.GE: return $"ge({Ref}, {pv})";
            case ParamCondKind.GT: return $"gt({Ref}, {pv})";
            case ParamCondKind.BitCountNE: return $"bit_count_ne({Ref}, {Value})";
            case ParamCondKind.BitCountEQ: return $"bit_count_eq({Ref}, {Value})";
            case ParamCondKind.BitCountLE: return $"bit_count_le({Ref}, {Value})";
            case ParamCondKind.BitCountLT: return $"bit_count_lt({Ref}, {Value})";
            case ParamCondKind.BitCountGE: return $"bit_count_ge({Ref}, {Value})";
            case ParamCondKind.BitCountGT: return $"bit_count_gt({Ref}, {Value})";
            case ParamCondKind.And: return $"and({A}, {B})";
            case ParamCondKind.Or: return $"or({A}, {B})";
            default: return $"not({A})";
        }
    }
}

internal sealed class Rule
{
    public SymIdx Lhs;
    public List<(SymIdx Sym, ParamExpr Param)> Rhs = [];
    public ParamCond Condition = ParamCond.True;

    public Rule Clone() => new() { Lhs = Lhs, Rhs = [.. Rhs], Condition = Condition };
}

internal sealed class Symbol
{
    public SymIdx Idx;
    public string Name = "";
    public LexemeIdx? Lexeme;
    public GenGrammarOptions? GenGrammar;
    public List<Rule> Rules = [];
    public SymbolProps Props = new();

    public bool IsTerminal => IsLexemeTerminal;
    public bool IsLexemeTerminal => Lexeme.HasValue;

    public string ShortName() => Lexeme is { } lex ? $"[{lex.AsUsize}]" : Name;

    public string ParamName(ParamExpr param)
    {
        var r = ShortName();
        if (param != ParamExpr.Null) r += "::" + param;
        return r;
    }

    public Symbol Clone() => new()
    {
        Idx = Idx, Name = Name, Lexeme = Lexeme, GenGrammar = GenGrammar, Rules = Rules.ConvertAll(r => r.Clone()),
        Props = Props.Clone(),
    };
}

public sealed class Grammar
{
    private readonly string? _name;
    private bool _parametric;
    private readonly List<Symbol> _symbols = [];
    private Dictionary<string, int> _symbolCountCache = [];
    private Dictionary<string, SymIdx> _symbolByName = [];

    public Grammar(string? name) => _name = name;

    public Grammar Clone()
    {
        var g = new Grammar(_name) { _parametric = _parametric };
        foreach (var s in _symbols) g._symbols.Add(s.Clone());
        g._symbolCountCache = new Dictionary<string, int>(_symbolCountCache);
        g._symbolByName = new Dictionary<string, SymIdx>(_symbolByName);
        return g;
    }

    public SymIdx Start() => _symbols[0].Idx;

    public bool IsSmall() => NumSymbols() < 200;

    public int NumSymbols() => _symbols.Count;

    private Symbol SymData(SymIdx sym) => _symbols[(int)sym.V];

    public void AddRuleExt(SymIdx lhs, ParamCond condition, List<(SymIdx, ParamExpr)> rhs)
    {
        var sym = SymData(lhs);
        if (sym.IsTerminal) throw new LLGuidanceException($"terminal symbol {sym.Name}");
        if (!(condition.IsTrue || sym.Props.Parametric))
            throw new LLGuidanceException($"non-parametric symbol {sym.Name} with condition {condition}");
        foreach (var (s0, p) in rhs)
        {
            var s = SymData(s0);
            if (s.Props.Parametric == p.IsNull)
                throw new LLGuidanceException(
                    $"symbol {sym.Name} : {s.Name} with parametric {RustFmt.Bool(s.Props.Parametric)} and param {p}");
            if (p.NeedsParam && !sym.Props.Parametric)
                throw new LLGuidanceException($"symbol {sym.Name} : {s.Name} with param {p} needs param but is non-parametric");
        }
        sym.Rules.Add(new Rule { Condition = condition, Lhs = lhs, Rhs = rhs });
    }

    public void AddRule(SymIdx lhs, List<SymIdx> rhs)
    {
        var sym = SymData(lhs);
        if (sym.IsTerminal) throw new LLGuidanceException($"terminal symbol {sym.Name}");
        sym.Rules.Add(new Rule { Condition = ParamCond.True, Lhs = lhs, Rhs = rhs.ConvertAll(r => (r, ParamExpr.Null)) });
    }

    public void LinkGenGrammar(SymIdx lhs, SymIdx grammar)
    {
        var sym = SymData(lhs);
        if (sym.GenGrammar == null) throw new LLGuidanceException($"no grammar options for {sym.Name}");
        if (sym.Rules.Count != 0) throw new LLGuidanceException($"symbol {sym.Name} has rules");
        AddRule(lhs, [grammar]);
    }

    public void CheckEmptySymbolParametricOk(SymIdx sym0)
    {
        var sym = SymData(sym0);
        if (sym.Rules.Count != 0) throw new LLGuidanceException($"symbol {sym.Name} has rules");
        if (sym.GenGrammar != null) throw new LLGuidanceException($"symbol {sym.Name} has grammar options");
        if (sym.Lexeme != null) throw new LLGuidanceException($"symbol {sym.Name} has lexeme");
    }

    public void CheckEmptySymbol(SymIdx sym0)
    {
        CheckEmptySymbolParametricOk(sym0);
        var sym = SymData(sym0);
        if (sym.Props.Parametric) throw new LLGuidanceException($"symbol {sym.Name} is parametric");
    }

    public void MakeParametric(SymIdx lhs)
    {
        CheckEmptySymbol(lhs);
        _parametric = true;
        SymData(lhs).Props.Parametric = true;
    }

    public void MakeTerminal(SymIdx lhs, LexemeIdx lex, LexerSpec lexerSpec)
    {
        CheckEmptySymbol(lhs);
        if (lexerSpec.IsNullable(lex))
        {
            var wrap = FreshSymbolExt($"rx_null_{SymName(lhs)}", SymData(lhs).Props.ForWrapper());
            SymData(wrap).Lexeme = lex;
            AddRule(lhs, [wrap]);
            AddRule(lhs, []);
        }
        else
        {
            SymData(lhs).Lexeme = lex;
        }
    }

    public void SetTemperature(SymIdx lhs, float temp) => SymData(lhs).Props.Temperature = temp;

    public void MakeGenGrammar(SymIdx lhs, GenGrammarOptions data)
    {
        CheckEmptySymbol(lhs);
        SymData(lhs).GenGrammar = data;
    }

    public void ApplyNodeProps(SymIdx lhs, NodeProps props)
    {
        var sym = SymData(lhs);
        if (props.MaxTokens is { } mt) sym.Props.MaxTokens = mt;
        if (props.CaptureName is { } cn) sym.Props.CaptureName = cn;
    }

    public SymbolProps SymPropsMut(SymIdx sym) => SymData(sym).Props;

    public SymbolProps SymProps(SymIdx sym) => SymData(sym).Props;

    public string SymName(SymIdx sym) => _symbols[(int)sym.V].Name;

    private string RuleToString(Rule rule, int? dot, bool isFirst)
    {
        var ldata = SymData(rule.Lhs);
        return GrammarFmt.RuleToString(isFirst ? SymName(rule.Lhs) : "",
            rule.Rhs.ConvertAll(e => SymData(e.Sym).ParamName(e.Param)), dot, ldata.Props, rule.Condition);
    }

    private SymIdx CopyFrom(Grammar other, SymIdx sym)
    {
        var symData = other.SymData(sym);
        if (_symbolByName.TryGetValue(symData.Name, out var s)) return s;
        var r = FreshSymbolExt(symData.Name, symData.Props.Clone());
        var selfSym = SymData(r);
        selfSym.Lexeme = symData.Lexeme;
        selfSym.GenGrammar = symData.GenGrammar;
        return r;
    }

    private void Rename()
    {
        (string From, string To)[] nameRepl = [("zero_or_more", "z"), ("one_or_more", "o")];
        foreach (var sym in _symbols)
        {
            foreach (var (from, to) in nameRepl)
            {
                if (sym.Name.StartsWith(from, StringComparison.Ordinal))
                    sym.Name = $"{to}_{sym.Name[from.Length..]}";
            }
        }
        _symbolByName = [];
        foreach (var s in _symbols) _symbolByName[s.Name] = s.Idx;
        if (_symbols.Count != _symbolByName.Count)
            throw new InvalidOperationException("assertion failed: self.symbols.len() == self.symbol_by_name.len()");
    }

    private bool IsSpecialSymbol(Symbol sym) => sym.Idx == Start() || sym.GenGrammar != null || sym.Props.IsSpecial();

    private Grammar ExpandShortcuts()
    {
        var definition = new SymIdx?[_symbols.Count];
        foreach (var sym in _symbols)
        {
            // don't inline special symbols (commit points, captures, ...) or start symbol
            if (IsSpecialSymbol(sym)) continue;
            // 'sym : trg %if true' is the only rule -> we will replace sym with trg
            if (sym.Rules.Count == 1 && sym.Rules[0].Condition.IsTrue && sym.Rules[0].Rhs.Count == 1)
            {
                var (trg, param) = sym.Rules[0].Rhs[0];
                if (param == sym.Props.NeutralParam()) UfUnion(definition, sym.Idx, trg);
            }
        }

        UfCompressAll(definition);

        SymIdx Defn(SymIdx s) => definition[s.AsUsize] ?? s;

        var theUserOf = new SymIdx?[_symbols.Count];
        foreach (var sym in _symbols)
        {
            if (definition[sym.Idx.AsUsize].HasValue) continue;
            var neutralParam = sym.Props.NeutralParam();
            foreach (var r in sym.Rules)
            {
                foreach (var (s0, p) in r.Rhs)
                {
                    var s = Defn(s0);
                    var idx = s.AsUsize;
                    if (!theUserOf[idx].HasValue && p == neutralParam) theUserOf[idx] = r.Lhs;
                    else theUserOf[idx] = s; // use self-loop to indicate there are multiple users
                }
            }
        }

        // clean up self loops to None
        for (var idx = 0; idx < theUserOf.Length; idx++)
        {
            if (theUserOf[idx] is { } sym && sym.AsUsize == idx) theUserOf[idx] = null;
        }

        var repl = new Dictionary<SymIdx, List<(SymIdx, ParamExpr)>>();
        foreach (var sym in _symbols)
        {
            if (IsSpecialSymbol(sym)) continue;
            if (sym.Rules.Count == 1 && theUserOf[sym.Idx.AsUsize].HasValue && sym.Rules[0].Condition.IsTrue)
            {
                // we will eliminate sym.idx
                repl[sym.Idx] = sym.Rules[0].Rhs.ConvertAll(e => (Defn(e.Sym), e.Param));
            }
        }

        // these are keys of repl that may need to be used outside of repl itself
        var replRoots = repl.Keys.Where(s => !repl.ContainsKey(theUserOf[s.AsUsize]!.Value)).ToList();

        var toEliminate = new HashSet<SymIdx>(repl.Keys);
        for (var idx = 0; idx < definition.Length; idx++)
        {
            if (definition[idx].HasValue) toEliminate.Add(new SymIdx((uint)idx));
        }

        // the loop below creates a new map where the targets are already fully expanded
        var newRepl = new Dictionary<SymIdx, List<(SymIdx, ParamExpr)>>();
        var stack = new List<List<(SymIdx, ParamExpr)>>();
        foreach (var sym in replRoots)
        {
            stack.Add([(sym, ParamExpr.Null)]);
            var res = new List<(SymIdx, ParamExpr)>();
            while (stack.Count > 0)
            {
                var lst = stack[^1];
                stack.RemoveAt(stack.Count - 1);
                while (lst.Count > 0)
                {
                    var (e, p) = lst[^1];
                    lst.RemoveAt(lst.Count - 1);
                    if (repl.Remove(e, out var lst2))
                    {
                        if (!(p.IsNull || p.IsSelfRef)) throw new InvalidOperationException("assertion failed: p.is_null() || p.is_self_ref()");
                        lst2.Reverse();
                        if (lst.Count != 0) stack.Add(lst);
                        stack.Add(lst2);
                        break;
                    }
                    if (toEliminate.Contains(e)) throw new InvalidOperationException("assertion failed: !to_eliminate.contains(&e)");
                    res.Add((e, p));
                }
            }
            newRepl[sym] = res;
        }

        repl = newRepl;

        for (var idx = 0; idx < definition.Length; idx++)
        {
            if (definition[idx] is { } trg && !toEliminate.Contains(trg))
            {
                var param = SymData(trg).Props.NeutralParam();
                repl[new SymIdx((uint)idx)] = [(trg, param)];
            }
        }

        var outp = new Grammar(_name);

        var startData = SymData(Start());
        if (startData.IsTerminal || startData.GenGrammar != null || startData.Rules.Any(r => r.Rhs.Count == 0))
        {
            var newStart = outp.FreshSymbolExt("_start_repl",
                new SymbolProps { GrammarId = startData.Props.GrammarId, IsStart = true });
            outp.AddRule(newStart, [new SymIdx(1)]);
        }

        foreach (var sym in _symbols)
        {
            if (repl.ContainsKey(sym.Idx)) continue;
            var lhs = outp.CopyFrom(this, sym.Idx);
            foreach (var rule in sym.Rules)
            {
                var rhs = new List<(SymIdx, ParamExpr)>(rule.Rhs.Count);
                foreach (var s in rule.Rhs)
                {
                    if (repl.TryGetValue(s.Sym, out var rp))
                    {
                        if (!(s.Param.IsNull || s.Param.IsSelfRef))
                            throw new InvalidOperationException("assertion failed: s.1.is_null() || s.1.is_self_ref()");
                        foreach (var r in rp) rhs.Add((outp.CopyFrom(this, r.Item1), r.Item2));
                    }
                    else
                    {
                        rhs.Add((outp.CopyFrom(this, s.Sym), s.Param));
                    }
                }
                outp.AddRuleExt(lhs, rule.Condition, rhs);
            }
        }
        return outp;
    }

    public Grammar Optimize()
    {
        var r = ExpandShortcuts();
        r = r.ExpandShortcuts();
        r.Rename();
        return r;
    }

    public string? Name => _name;

    public CGrammar Compile(LexerSpec lexerSpec, ParserLimits limits) => CGrammar.FromGrammar(this, lexerSpec, limits);

    public void ResolveGrammarRefs(LexerSpec lexerSpec, Dictionary<GrammarId, (SymIdx, LexemeClass)> ctx)
    {
        var rules = new List<(SymIdx, SymIdx)>();
        var temperatures = new Dictionary<LexemeClass, float>();
        foreach (var sym in _symbols)
        {
            if (sym.GenGrammar is not { } opts) continue;
            LexemeClass cls;
            if (sym.Rules.Count == 1)
            {
                // fetch the class of already-resolved grammar
                var rhs = sym.Rules[0].Rhs[0];
                if (!rhs.Param.IsNull) throw new InvalidOperationException("assertion failed: rhs.1.is_null()");
                cls = SymData(rhs.Sym).Props.GrammarId;
            }
            else if (ctx.TryGetValue(opts.Grammar, out var ic))
            {
                rules.Add((sym.Idx, ic.Item1));
                cls = ic.Item2;
            }
            else
            {
                throw new LLGuidanceException($"unknown grammar {opts.Grammar}");
            }

            var temp = opts.Temperature ?? 0.0f;
            if (temperatures.TryGetValue(cls, out var existing) && existing != temp)
            {
                throw new LLGuidanceException(
                    $"temperature mismatch for nested grammar {opts.Grammar.DebugString()}: {RustFmt.F32(existing)} vs {RustFmt.F32(temp)}");
            }
            temperatures[cls] = temp;
        }
        foreach (var (lhs, rhs) in rules) AddRule(lhs, [rhs]);

        foreach (var sym in _symbols)
        {
            if (sym.Lexeme is { } idx)
            {
                var spec = lexerSpec.LexemeSpec(idx);
                if (temperatures.TryGetValue(spec.Class, out var temp)) sym.Props.Temperature = temp;
            }
        }
    }

    private string FreshName(string name0)
    {
        var name = name0;
        var idx = _symbolCountCache.TryGetValue(name, out var c) ? c : 2;
        // don't allow empty names
        while (name.Length == 0 || _symbolByName.ContainsKey(name))
        {
            name = $"{name0}#{idx}";
            idx++;
        }
        _symbolCountCache[name0] = idx;
        return name;
    }

    public SymIdx FreshSymbolExt(string name0, SymbolProps symprops)
    {
        var name = FreshName(name0);
        var parametric = symprops.Parametric;
        symprops.Parametric = false;
        var idx = new SymIdx((uint)_symbols.Count);
        _symbols.Add(new Symbol { Name = name, Lexeme = null, Idx = idx, Props = symprops });
        _symbolByName[name] = idx;
        if (parametric) MakeParametric(idx);
        return idx;
    }

    public string Stats()
    {
        int numTerm = 0, numRules = 0, numNonTerm = 0, size = 0;
        foreach (var sym in _symbols)
        {
            size++;
            if (sym.IsTerminal)
            {
                numTerm++;
            }
            else
            {
                size++;
                numNonTerm++;
                numRules += sym.Rules.Count;
                foreach (var r in sym.Rules) size += r.Rhs.Count;
            }
        }
        return $"{numTerm} terminals; {numNonTerm} non-terminals with {numRules} rules with {size} symbols";
    }

    public string ToString(LexerSpec? lexerSpec)
    {
        var f = new StringBuilder();
        f.Append("Grammar:\n");
        foreach (var sym in _symbols)
        {
            if (sym.GenGrammar is { } opts) f.Append(RustFmt.PadRight(sym.Name, 15)).Append(" ==> ").Append(opts.Grammar.DebugString()).Append('\n');
        }
        foreach (var sym in _symbols)
        {
            if (sym.Rules.Count == 0)
            {
                if (sym.Props.IsSpecial())
                {
                    var lx = sym.Lexeme is { } l ? $"Some({l})" : "None";
                    f.Append(RustFmt.PadRight(sym.Name, 15)).Append(" ⇦ ").Append(lx).Append("  ").Append(sym.Props).Append('\n');
                }
            }
            else
            {
                for (var idx = 0; idx < sym.Rules.Count; idx++) f.Append(RuleToString(sym.Rules[idx], null, idx == 0)).Append('\n');
            }
        }
        f.Append("stats: ").Append(Stats()).Append("\n\n");
        return f.ToString();
    }

    public override string ToString() => ToString(null);

    public void RenameSymbol(SymIdx idx, string name)
    {
        var currName = SymName(idx);
        if (name == currName) return; // nothing to do
        _symbolByName.Remove(currName);
        name = FreshName(name);
        SymData(idx).Name = name;
        _symbolByName[name] = idx;
    }

    internal IReadOnlyList<Symbol> Symbols => _symbols;
    internal bool Parametric => _parametric;

    private static SymIdx UfFind(SymIdx?[] map, SymIdx e)
    {
        var root = e;
        var steps = 0;
        while (map[root.AsUsize] is { } q)
        {
            root = q;
            steps++;
        }
        if (steps > 1)
        {
            var p = e;
            if (p == root) throw new InvalidOperationException("assertion failed: p != root");
            while (true)
            {
                var q = map[p.AsUsize];
                map[p.AsUsize] = root;
                if (q is not { } qq || qq == root) break;
                p = qq;
            }
        }
        return root;
    }

    private static void UfUnion(SymIdx?[] map, SymIdx a, SymIdx b)
    {
        a = UfFind(map, a);
        b = UfFind(map, b);
        if (a != b)
        {
            if (map[a.AsUsize].HasValue) throw new InvalidOperationException("assertion failed: r.is_none()");
            map[a.AsUsize] = b;
        }
    }

    private static void UfCompressAll(SymIdx?[] map)
    {
        for (var idx = 0; idx < map.Length; idx++)
        {
            if (map[idx].HasValue) UfFind(map, new SymIdx((uint)idx));
        }
    }
}

/// <summary>A unique ID of a symbol in the compiled grammar.</summary>
public readonly record struct CSymIdx(ushort V)
{
    public static readonly CSymIdx NULL = new(0);
    public int AsIndex => V;

    public static CSymIdx NewChecked(int idx)
    {
        if (idx >= ushort.MaxValue) throw new InvalidOperationException("CSymIdx out of range");
        return new CSymIdx((ushort)idx);
    }

    public override string ToString() => $"CSymIdx({V})";
}

/// <summary>
/// A pointer into rhs_elements[] array; represents a particular element in the rhs of a rule (and thus by
/// implication also a unique lhs).
/// </summary>
public readonly record struct RhsPtr(uint V)
{
    public static RhsPtr FromIndex(uint idx) => new(idx);
    public int AsIndex => (int)V;
}

public readonly struct SymFlags(byte v)
{
    public const byte CAPTURE = 1 << 0;
    public const byte GEN_GRAMMAR = 1 << 1;
    public const byte STOP_CAPTURE = 1 << 2;
    public const byte HAS_LEXEME = 1 << 3;

    public readonly byte V = v;

    internal static SymFlags FromCSymbol(CSymbol sym)
    {
        byte flags = 0;
        if (sym.Props.CaptureName != null) flags |= CAPTURE;
        if (sym.GenGrammar != null) flags |= GEN_GRAMMAR;
        if (sym.Props.StopCaptureName != null) flags |= STOP_CAPTURE;
        if (sym.Lexeme != null) flags |= HAS_LEXEME;
        return new SymFlags(flags);
    }

    public bool Capture => (V & CAPTURE) != 0;
    public bool StopCapture => (V & STOP_CAPTURE) != 0;
    public bool GenGrammar => (V & GEN_GRAMMAR) != 0;
    public bool HasLexeme => (V & HAS_LEXEME) != 0;
}

public sealed class CSymbol
{
    public CSymIdx Idx;
    public string Name = "";
    public bool IsTerminal;
    public bool IsNullable;
    public List<ParamCond> CondNullable = []; // this is OR
    public SymbolProps Props = new();
    public GenGrammarOptions? GenGrammar;
    // this points to the first element of rhs of each rule; note that null rules (with rhs == epsilon) are not stored
    public List<RhsPtr> Rules = [];
    public List<ParamCond> RulesCond = [];
    public SymFlags SymFlags;
    public LexemeIdx? Lexeme;

    internal string ShortName() => Lexeme is { } lex ? $"[{lex.AsUsize}]" : Name;

    internal string ParamName(ParamExpr param)
    {
        var r = ShortName();
        if (param != ParamExpr.Null) r += "::" + param;
        return r;
    }
}

public sealed class CGrammar
{
    private const int RULE_SHIFT = 2;

    private bool _parametric;
    private CSymIdx _startSymbol;
    private LexerSpec _lexerSpec = null!;
    // indexed by CSymIdx
    private readonly List<CSymbol> _symbols = [];
    // rhs of rules, indexed by RhsPtr (CSymbol.Rules); each rhs ends with CSymIdx.NULL. A pointer into this array
    // represents an Earley item: the dot is before rhs_elements[rhs_ptr]; when it points at NULL, the item is complete.
    private CSymIdx[] _rhsElements = [];
    private ParamExpr[] _rhsParams = [];
    // given a pointer into rhs_elements[] (shifted by RULE_SHIFT), this gives the index of the lhs symbol
    private CSymIdx[] _rhsPtrToSymIdx = [];
    // cache: rhs_ptr_to_sym_flags[x] == symbols[rhs_ptr_to_sym_idx[x]].sym_flags
    private SymFlags[] _rhsPtrToSymFlags = [];

    private CGrammar() { }

    public bool Parametric => _parametric;

    public LexerSpec LexerSpec => _lexerSpec;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public CSymIdx SymIdxLhs(RhsPtr rule) => _rhsPtrToSymIdx[rule.AsIndex >> RULE_SHIFT];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public SymFlags SymFlagsLhs(RhsPtr rule) => _rhsPtrToSymFlags[rule.AsIndex >> RULE_SHIFT];

    public (ReadOnlyMemory<CSymIdx> Rhs, ReadOnlyMemory<ParamExpr> Params, int Dot) RuleRhs(RhsPtr rule)
    {
        var idx = rule.AsIndex;
        var start = idx - 1;
        while (_rhsElements[start] != CSymIdx.NULL) start--;
        start++;
        var stop = idx;
        while (_rhsElements[stop] != CSymIdx.NULL) stop++;
        return (_rhsElements.AsMemory(start, stop - start), _rhsParams.AsMemory(start, stop - start), idx - start);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public CSymbol SymData(CSymIdx sym) => _symbols[sym.V];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public CSymIdx SymIdxDot(RhsPtr idx) => _rhsElements[idx.V];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public CSymbol SymDataDot(RhsPtr idx) => SymData(SymIdxDot(idx));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ParamExpr ParamValueDot(RhsPtr idx) => _rhsParams[idx.V];

    public CSymIdx Start() => _startSymbol;

    public List<RhsPtr> RulesOf(CSymIdx sym) => SymData(sym).Rules;

    public int NumSymbols => _symbols.Count;

    private CSymIdx AddSymbol(CSymbol sym)
    {
        var idx = CSymIdx.NewChecked(_symbols.Count);
        sym.Idx = idx;
        _symbols.Add(sym);
        return idx;
    }

    internal static CGrammar FromGrammar(Grammar grammar, LexerSpec lexerSpec, ParserLimits limits)
    {
        var outp = new CGrammar { _startSymbol = CSymIdx.NULL, _lexerSpec = lexerSpec, _parametric = grammar.Parametric };
        var rhsElements = new List<CSymIdx> { CSymIdx.NULL }; // make sure RhsPtr::NULL is invalid
        var rhsParams = new List<ParamExpr> { ParamExpr.Null };
        var rhsPtrToSymIdx = new List<CSymIdx>();
        outp.AddSymbol(new CSymbol { Idx = CSymIdx.NULL, Name = "NULL", IsTerminal = true });

        var symMap = new Dictionary<SymIdx, CSymIdx>();
        if (!(grammar.Symbols.Count < ushort.MaxValue - 10))
            throw new InvalidOperationException("assertion failed: grammar.symbols.len() < u16::MAX as usize - 10");

        // lexemes go first
        foreach (var sym in grammar.Symbols)
        {
            if (sym.Lexeme is { } lx)
            {
                var newIdx = outp.AddSymbol(new CSymbol { Name = sym.Name, IsTerminal = true, Props = sym.Props.Clone(), Lexeme = lx });
                symMap[sym.Idx] = newIdx;
            }
        }

        foreach (var sym in grammar.Symbols)
        {
            if (sym.Lexeme.HasValue) continue;
            var cidx = outp.AddSymbol(new CSymbol { Name = sym.Name, Props = sym.Props.Clone(), GenGrammar = sym.GenGrammar });
            symMap[sym.Idx] = cidx;
        }

        outp._startSymbol = symMap[grammar.Start()];
        foreach (var sym in grammar.Symbols)
        {
            if (sym.IsTerminal)
            {
                if (sym.Rules.Count != 0) throw new InvalidOperationException("assertion failed: sym.rules.is_empty()");
                continue;
            }
            var idx = symMap[sym.Idx];
            foreach (var rule in sym.Rules)
            {
                // we handle the empty rule separately via is_nullable field
                if (rule.Rhs.Count == 0)
                {
                    var csym0 = outp.SymData(idx);
                    if (rule.Condition.IsTrue) csym0.IsNullable = true;
                    else csym0.CondNullable.Add(rule.Condition);
                    continue;
                }
                var curr = new RhsPtr(checked((uint)rhsElements.Count));
                var csym = outp.SymData(idx);
                csym.Rules.Add(curr);
                csym.RulesCond.Add(rule.Condition);
                foreach (var (r, e) in rule.Rhs)
                {
                    rhsElements.Add(symMap[r]);
                    rhsParams.Add(e);
                }
                rhsElements.Add(CSymIdx.NULL);
                rhsParams.Add(ParamExpr.Null);
            }
            while (rhsElements.Count % (1 << RULE_SHIFT) != 0)
            {
                rhsElements.Add(CSymIdx.NULL);
                rhsParams.Add(ParamExpr.Null);
            }
            var rlen = rhsElements.Count >> RULE_SHIFT;
            while (rhsPtrToSymIdx.Count < rlen) rhsPtrToSymIdx.Add(idx);
        }

        outp._rhsElements = [.. rhsElements];
        outp._rhsParams = [.. rhsParams];
        outp._rhsPtrToSymIdx = [.. rhsPtrToSymIdx];

        foreach (var sym in outp._symbols)
        {
            sym.SymFlags = SymFlags.FromCSymbol(sym);
            // no need to keep conditions for always nullable symbols
            if (sym.IsNullable) sym.CondNullable.Clear();
        }

        outp._rhsPtrToSymFlags = Array.ConvertAll(outp._rhsPtrToSymIdx, s => outp.SymData(s).SymFlags);

        outp.SetNullable();
        if (outp._parametric) new ParametricNullableCtx(limits).SetCondNullable(outp);

        return outp;
    }

    private void SetNullable()
    {
        while (true)
        {
            var toNull = new List<CSymIdx>();
            foreach (var sym in _symbols)
            {
                if (sym.IsNullable) continue;
                for (var i = 0; i < sym.Rules.Count; i++)
                {
                    if (sym.RulesCond[i] != ParamCond.True) continue; // skip rules with conditions
                    var all = true;
                    foreach (var elt in RuleRhs(sym.Rules[i]).Rhs.Span)
                    {
                        if (!SymData(elt).IsNullable)
                        {
                            all = false;
                            break;
                        }
                    }
                    if (all) toNull.Add(sym.Idx);
                }
            }
            if (toNull.Count == 0) break;
            foreach (var sym in toNull) SymData(sym).IsNullable = true;
        }
    }

    internal IReadOnlyList<CSymbol> Symbols => _symbols;

    public string SymName(CSymIdx sym) => _symbols[sym.V].Name;

    public string? NullRule(CSymIdx sym0)
    {
        var symdata = SymData(sym0);
        if (!symdata.IsNullable && symdata.CondNullable.Count == 0) return null;
        var lhs = SymName(symdata.Idx);
        ParamCond cond;
        if (symdata.IsNullable)
        {
            cond = ParamCond.True;
        }
        else
        {
            cond = symdata.CondNullable[0];
            foreach (var c in symdata.CondNullable.Skip(1)) cond = ParamCond.MkOr(cond, c);
        }
        return GrammarFmt.RuleToString(lhs, [], null, symdata.Props, cond);
    }

    public string RuleToString(RhsPtr rule, ParamCond cond)
    {
        var sym = SymIdxLhs(rule);
        var symdata = SymData(sym);
        var lhs = SymName(sym);
        var (rhs, rhsP, dot) = RuleRhs(rule);
        var names = new List<string>();
        for (var i = 0; i < rhs.Length; i++) names.Add(SymData(rhs.Span[i]).ParamName(rhsP.Span[i]));
        return GrammarFmt.RuleToString(lhs, names, dot, symdata.Props, cond);
    }

    public override string ToString()
    {
        var f = new StringBuilder();
        foreach (var s in _symbols)
        {
            if (NullRule(s.Idx) is { } ln) f.Append(ln).Append('\n');
            for (var i = 0; i < s.Rules.Count; i++) f.Append(RuleToString(s.Rules[i], s.RulesCond[i])).Append('\n');
        }
        return f.ToString();
    }

    private sealed class ParametricNullableCtx(ParserLimits limits)
    {
        private readonly HashCons<ParamCond> _atoms = new();
        private readonly HashCons<HashId[]> _clauses = new(ArrayComparer<HashId>.Instance);
        private ulong _fuel = limits.InitialLexerFuel;

        private void SimplifyDnf(List<HashId> dnf)
        {
            // if we do something smarter here (like clause subsumption),
            // make sure to update "len0 != n.len()" check in the fix-point loop
            SubFuel(dnf.Count);
            SortDedup(dnf);
        }

        private static void SortDedup(List<HashId> l)
        {
            l.Sort();
            var w = 0;
            for (var i = 0; i < l.Count; i++)
            {
                if (w == 0 || l[w - 1] != l[i]) l[w++] = l[i];
            }
            l.RemoveRange(w, l.Count - w);
        }

        private void SubFuel(int n)
        {
            if ((ulong)n > _fuel) throw new LLGuidanceException("DNF too large, fuel exhausted");
            _fuel -= (ulong)n;
        }

        private List<HashId> DnfAnd(List<HashId> a, List<HashId> b)
        {
            if (a.Count == 0 || b.Count == 0) return [];
            var res = new List<HashId>();
            foreach (var aa in a)
            {
                foreach (var bb in b)
                {
                    var c = new List<HashId>(_clauses.Get(aa));
                    c.AddRange(_clauses.Get(bb));
                    SubFuel(c.Count);
                    SortDedup(c);
                    res.Add(_clauses.Insert([.. c]));
                }
            }
            SimplifyDnf(res);
            return res;
        }

        private List<HashId> DnfOr(List<HashId> a, List<HashId> b)
        {
            a.AddRange(b);
            SimplifyDnf(a);
            return a;
        }

        private List<HashId> Dnf(ParamCond cond, bool neg)
        {
            switch (cond.Kind)
            {
                case ParamCondKind.True:
                    return [_clauses.Insert([])];
                case ParamCondKind.And:
                case ParamCondKind.Or:
                {
                    var a = Dnf(cond.A!, neg);
                    var b = Dnf(cond.B!, neg);
                    return neg != (cond.Kind == ParamCondKind.And) ? DnfAnd(a, b) : DnfOr(a, b);
                }
                case ParamCondKind.Not:
                    return Dnf(cond.A!, !neg);
                default:
                {
                    var c = neg ? ParamCond.MkNot(cond) : cond;
                    var a = _atoms.Insert(c);
                    return [_clauses.Insert([a])];
                }
            }
        }

        private ParamCond AndList(ReadOnlySpan<HashId> lst)
        {
            if (lst.Length == 0) return ParamCond.True;
            if (lst.Length == 1) return _atoms.Get(lst[0]);
            var mid = lst.Length / 2;
            return ParamCond.MkAnd(AndList(lst[..mid]), AndList(lst[mid..]));
        }

        public void SetCondNullable(CGrammar grm)
        {
            var nullCond = new List<List<HashId>>();
            foreach (var s in grm._symbols)
            {
                var dnf = new List<HashId>();
                foreach (var c in s.CondNullable) dnf.AddRange(Dnf(c, false));
                SimplifyDnf(dnf);
                nullCond.Add(dnf);
            }

            while (true)
            {
                var numAdded = 0;
                foreach (var sym in grm._symbols)
                {
                    if (sym.IsNullable || sym.Rules.Count == 0) continue;
                    for (var ri = 0; ri < sym.Rules.Count; ri++)
                    {
                        var rule = sym.Rules[ri];
                        var cond = sym.RulesCond[ri];
                        var newDnf = new List<HashId>();
                        var rhs = grm.RuleRhs(rule).Rhs.Span;
                        var allNullable = true;
                        foreach (var elt in rhs)
                        {
                            if (!(elt != sym.Idx && (grm.SymData(elt).IsNullable || nullCond[elt.AsIndex].Count != 0)))
                            {
                                allNullable = false;
                                break;
                            }
                        }
                        if (allNullable)
                        {
                            // everything in this rule is potentially nullable
                            var dnf = Dnf(cond, false);
                            foreach (var elt in grm.RuleRhs(rule).Rhs.Span)
                            {
                                if (grm.SymData(elt).IsNullable) continue;
                                dnf = DnfAnd(dnf, [.. nullCond[elt.AsIndex]]);
                            }
                            newDnf.AddRange(dnf);
                        }
                        if (newDnf.Count == 0) continue; // no new nullable rules
                        var n = nullCond[sym.Idx.AsIndex];
                        var len0 = n.Count;
                        n.AddRange(newDnf);
                        SimplifyDnf(n);
                        if (len0 != n.Count) numAdded++;
                    }
                }
                if (numAdded == 0) break; // no more nullable rules
            }

            foreach (var sym in grm._symbols)
            {
                var dnf = nullCond[sym.Idx.AsIndex];
                if (dnf.Count != 0)
                {
                    sym.CondNullable = dnf.ConvertAll(c => AndList(_clauses.Get(c)));
                }
                else if (sym.CondNullable.Count != 0)
                {
                    throw new InvalidOperationException("assertion failed: sym.cond_nullable.is_empty()");
                }
            }
        }
    }
}

internal static class GrammarFmt
{
    public static string RuleToString(string lhs, List<string> rhs, int? dot, SymbolProps props, ParamCond cond)
    {
        if (rhs.Count == 0)
        {
            rhs.Add("ϵ");
            if (dot == 0) rhs.Add("•");
        }
        else if (dot is { } d)
        {
            rhs.Insert(d, "•");
        }
        if (props.Parametric && lhs.Length != 0) lhs += "::_";
        return $"{RustFmt.PadRight(lhs, 15)} ⇦ {string.Join(" ", rhs)}{(cond.IsTrue ? "" : $"   %if {cond} ")}  {props}";
    }
}
