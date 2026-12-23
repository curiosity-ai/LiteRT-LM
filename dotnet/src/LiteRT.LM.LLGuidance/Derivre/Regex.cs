// Port of derivre-0.3.13/src/regex.rs (Regex, StateID, AlphabetInfo, StateDesc).

using System.Runtime.CompilerServices;
using System.Text;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>
/// An opaque identifier for a state in the lazily-constructed DFA; the lowest bit is a "lowest match" flag.
/// <see cref="DEAD"/> is the dead state, <see cref="MISSING"/> a not-yet-computed table entry.
/// </summary>
public readonly struct StateID : IEquatable<StateID>
{
    private readonly uint _v;

    private StateID(uint raw) => _v = raw;

    // DEAD state corresponds to empty vector
    public static readonly StateID DEAD = New(0);
    // MISSING state corresponds to yet not computed entries in the state table
    public static readonly StateID MISSING = New(1);

    public static StateID New(uint id) => new(id << 1);

    public int AsUsize => (int)(_v >> 1);
    public uint AsU32 => _v >> 1;
    public uint Raw => _v;
    public bool IsValid => _v != MISSING._v;

    public bool IsDead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => _v == 0;
    }

    public bool HasLowestMatch => (_v & 1) == 1;

    public StateID SetLowestMatch() => new(_v | 1);

    public static VecHashCons NewHashCons()
    {
        var rxSets = new VecHashCons();
        var id = rxSets.Insert([]);
        if (id != DEAD.AsU32) throw new InvalidOperationException("DEAD id");
        id = rxSets.Insert([ExprRef.INVALID.AsU32]);
        if (id != MISSING.AsU32) throw new InvalidOperationException("MISSING id");
        return rxSets;
    }

    public bool Equals(StateID other) => _v == other._v;
    public override bool Equals(object? obj) => obj is StateID s && s._v == _v;
    public override int GetHashCode() => (int)_v;
    public static bool operator ==(StateID a, StateID b) => a._v == b._v;
    public static bool operator !=(StateID a, StateID b) => a._v != b._v;

    public override string ToString() =>
        this == DEAD ? "StateID(DEAD)" : this == MISSING ? "StateID(MISSING)" : $"StateID({_v >> 1},{_v & 1})";
}

/// <summary>The compressed byte alphabet (equivalent bytes map to one symbol).</summary>
public sealed class AlphabetInfo
{
    private readonly byte[] _mapping;
    private int _size;

    internal AlphabetInfo(byte[] mapping, int size)
    {
        _mapping = mapping;
        _size = size;
    }

    public AlphabetInfo Clone() => new(_mapping, _size);

    public ReadOnlySpan<byte> Mapping => _mapping;

    public static (AlphabetInfo Alpha, ExprSet ExprSet, ExprRef[] RxList) FromExprset(ExprSet exprset,
        ReadOnlySpan<ExprRef> rxList)
    {
        if (exprset.AlphabetSize != 256) throw new ArgumentException("alphabet_size == 256 required");
        var compressor = new ByteCompressor();
        var cost0 = exprset.CostValue;
        var (es, rxs) = compressor.Compress(exprset, rxList);
        es.CostValue += cost0;
        es.SetPp(PrettyPrinter.New(compressor.Mapping, compressor.AlphabetSize));
        // disable expensive optimizations after initial construction
        es.DisableOptimizations();
        return (new AlphabetInfo(compressor.Mapping, compressor.AlphabetSize), es, rxs);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Map(byte b) => _mapping[b];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int MapState(StateID state, byte b) => _mapping[b] + state.AsUsize * _size;

    public int Len
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => _size;
    }

    public bool IsEmpty => _size == 0;

    public bool HasError => _size == 0;

    public void EnterErrorState() => _size = 0;
}

/// <summary>
/// A compiled regular expression backed by a lazily-constructed DFA (Rust <c>derivre::Regex</c>). Matching is always
/// anchored at the start of the input. <see cref="Transition"/> is the hot path: a table lookup, computing the
/// derivative only the first time a (state, byte class) pair is seen.
/// </summary>
public sealed class Regex
{
    private ExprSet _exprs;
    private DerivCache _deriv;
    private NextByteCache _nextByte;
    private RelevanceCache _relevance;
    private AlphabetInfo _alpha;
    private StateID _initial;
    private VecHashCons _rxSets;
    private StateID[] _stateTable;
    private int _stateTableLen;
    private List<StateDesc> _stateDescs;
    private int _numTransitions;
    private readonly int _numAstNodes;
    private readonly int _maxStates;

    private struct StateDesc
    {
        public bool HasLookaheadLen;
        public int? LookaheadLen;
        public NextByte? NextByteValue;
    }

    private Regex(ExprSet exprs, AlphabetInfo alpha, int numAstNodes)
    {
        _exprs = exprs;
        _deriv = new DerivCache();
        _nextByte = new NextByteCache();
        _relevance = new RelevanceCache();
        _alpha = alpha;
        _rxSets = StateID.NewHashCons();
        _stateTable = new StateID[Math.Max(16, alpha.Len * 4)];
        _stateTableLen = 0;
        _stateDescs = [];
        _numTransitions = 0;
        _numAstNodes = numAstNodes;
        _initial = StateID.MISSING;
        _maxStates = int.MaxValue;
    }

    public Regex Clone()
    {
        var r = (Regex)MemberwiseClone();
        r._exprs = _exprs.Clone();
        r._deriv = _deriv.Clone();
        r._nextByte = _nextByte.Clone();
        r._relevance = _relevance.Clone();
        r._alpha = _alpha.Clone();
        r._rxSets = _rxSets.Clone();
        r._stateTable = (StateID[])_stateTable.Clone();
        r._stateDescs = [.. _stateDescs];
        return r;
    }

    /// <summary>Compiles a pattern with the default regex-syntax parser.</summary>
    public static Regex New(string rx) => NewWithParser(new RegexSyntax.ParserBuilder().Build(), rx);

    public static Regex NewWithParser(RegexSyntax.Parser parser, string rx)
    {
        var exprset = new ExprSet(256);
        var e = exprset.ParseExpr(parser, rx, false);
        return NewWithExprset(exprset, e, ulong.MaxValue);
    }

    public AlphabetInfo Alpha => _alpha;

    public StateID InitialState() => _initial;

    public bool AlwaysEmpty() => InitialState().IsDead;

    public bool IsAccepting(StateID state) => LookaheadLenForState(state).HasValue;

    private static ExprRef Resolve(VecHashCons rxSets, StateID state) => new(rxSets.Get(state.AsU32)[0]);

    public int? LookaheadLenForState(StateID state)
    {
        if (state == StateID.DEAD || state == StateID.MISSING) return null;
        var descs = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_stateDescs);
        ref var desc = ref descs[state.AsUsize];
        if (desc.HasLookaheadLen) return desc.LookaheadLen;
        var expr = Resolve(_rxSets, state);
        int? res = null;
        if (_exprs.IsNullable(expr)) res = _exprs.LookaheadLen(expr) ?? 0;
        desc.HasLookaheadLen = true;
        desc.LookaheadLen = res;
        return res;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public StateID Transition(StateID state, byte b)
    {
        var idx = _alpha.MapState(state, b);
        var newState = _stateTable[idx];
        if (newState != StateID.MISSING) return newState;
        return TransitionSlow(state, b, idx);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private StateID TransitionSlow(StateID state, byte b, int idx)
    {
        var newState = TransitionInner(state, b);
        _numTransitions++;
        _stateTable[idx] = newState;
        return newState;
    }

    public StateID TransitionBytes(StateID state, ReadOnlySpan<byte> bytes)
    {
        foreach (var b in bytes) state = Transition(state, b);
        return state;
    }

    public bool IsMatch(string text) => LookaheadLen(text).HasValue;

    public bool IsMatchBytes(ReadOnlySpan<byte> text) => LookaheadLenBytes(text).HasValue;

    public int? LookaheadLenBytes(ReadOnlySpan<byte> text)
    {
        var state = InitialState();
        foreach (var b in text)
        {
            state = Transition(state, b);
            if (state == StateID.DEAD) return null;
        }
        return LookaheadLenForState(state);
    }

    public int? LookaheadLen(string text) => LookaheadLenBytes(Encoding.UTF8.GetBytes(text));

    /// <summary>Estimate the size of the regex tables in bytes.</summary>
    public int NumBytes => _exprs.NumBytes + _deriv.NumBytes + _nextByte.NumBytes + _stateDescs.Count * 100 +
                           _stateTableLen * sizeof(uint) + _rxSets.NumBytes;

    public ulong Cost => _exprs.Cost;

    /// <summary>Check if there is only one transition out of state (an approximation, see <see cref="Derivre.NextByte"/>).
    /// Rust: <c>next_byte</c> (renamed: a C# member cannot share the name of the type it returns).</summary>
    public NextByte GetNextByte(StateID state)
    {
        if (state == StateID.DEAD || state == StateID.MISSING) return Derivre.NextByte.Dead;
        var descs = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_stateDescs);
        ref var desc = ref descs[state.AsUsize];
        if (desc.NextByteValue is { } nb) return nb;
        var e = Resolve(_rxSets, state);
        var next = _nextByte.GetNextByte(_exprs, e);
        desc.NextByteValue = next;
        return next;
    }

    public string Stats() =>
        $"regexp: {_numAstNodes} nodes (+ {_exprs.Len - _numAstNodes} derived via {_deriv.NumDeriv} derivatives), " +
        $"states: {_stateDescs.Count}; transitions: {_numTransitions}; bytes: {NumBytes}; alphabet size: {_alpha.Len}";

    /// <summary>Builds the full DFA (for small regexes): mapping[256] followed by the state table.</summary>
    public byte[] Dfa()
    {
        var used = new HashSet<int>();
        var designatedBytes = new List<byte>();
        for (var b = 0; b <= 255; b++)
        {
            var m = _alpha.Map((byte)b);
            if (used.Add(m)) designatedBytes.Add((byte)b);
        }
        var stack = new List<StateID> { InitialState() };
        var visited = new HashSet<StateID>();
        while (stack.Count > 0)
        {
            var state = stack[^1];
            stack.RemoveAt(stack.Count - 1);
            foreach (var b in designatedBytes)
            {
                var newState = Transition(state, b);
                if (visited.Add(newState))
                {
                    stack.Add(newState);
                    if (visited.Count >= 250) throw new InvalidOperationException("DFA too large");
                }
            }
        }
        for (var i = 0; i < _stateTableLen; i++)
            if (_stateTable[i] == StateID.MISSING) throw new InvalidOperationException("incomplete DFA");
        var res = new List<byte>(_alpha.Mapping.ToArray());
        for (var i = 0; i < _stateTableLen; i++) res.Add((byte)_stateTable[i].AsU32);
        return [.. res];
    }

    public static bool IsContainedInPrefixes(ExprSet exprset, ExprRef small, ExprRef big, ulong relevanceFuel)
    {
        var (slf, rxes) = PrepRegex(exprset, [small, big]);
        return slf._relevance.IsContainedInPrefixes(slf._exprs, slf._deriv, rxes[0], rxes[1], relevanceFuel, false);
    }

    private static (Regex Slf, ExprRef[] RxList) PrepRegex(ExprSet exprset, ReadOnlySpan<ExprRef> topRxs)
    {
        var (alpha, es, rxList) = AlphabetInfo.FromExprset(exprset, topRxs);
        var numAstNodes = es.Len;
        var slf = new Regex(es, alpha, numAstNodes);
        var desc = new StateDesc { HasLookaheadLen = true, LookaheadLen = null, NextByteValue = Derivre.NextByte.Dead };
        // DEAD
        slf.AppendState(desc);
        // also append state for the "MISSING"
        slf.AppendState(desc);
        // in fact, transition from MISSING and DEAD should both lead to DEAD
        Array.Fill(slf._stateTable, StateID.DEAD, 0, slf._stateTableLen);
        if (slf._alpha.IsEmpty) throw new InvalidOperationException("empty alphabet");
        return (slf, rxList);
    }

    internal static Regex NewWithExprset(ExprSet exprset, ExprRef topRx, ulong relevanceFuel)
    {
        var (r, rxs) = PrepRegex(exprset, [topRx]);
        var top = rxs[0];
        r._initial = r._relevance.IsNonEmptyLimited(r._exprs, top, relevanceFuel) ? r.InsertState(top) : StateID.DEAD;
        return r;
    }

    private void AppendState(StateDesc stateDesc)
    {
        var n = _alpha.Len;
        if (_stateTableLen + n > _stateTable.Length)
            Array.Resize(ref _stateTable, Math.Max(_stateTableLen + n, _stateTable.Length * 2));
        Array.Fill(_stateTable, StateID.MISSING, _stateTableLen, n);
        _stateTableLen += n;
        _stateDescs.Add(stateDesc);
        if (_stateDescs.Count >= _maxStates) _alpha.EnterErrorState();
    }

    private StateID InsertState(ExprRef d)
    {
        var id = StateID.New(_rxSets.Insert([d.AsU32]));
        if (id.AsUsize >= _stateDescs.Count) AppendState(default);
        return id;
    }

    private StateID TransitionInner(StateID state, byte b)
    {
        if (!state.IsValid) throw new InvalidOperationException("transition from MISSING");
        var e = Resolve(_rxSets, state);
        var d = _deriv.Derivative(_exprs, e, b);
        if (d == ExprRef.NO_MATCH) return StateID.DEAD;
        return _relevance.IsNonEmpty(_exprs, d) ? InsertState(d) : StateID.DEAD;
    }

    public void PrintStateTable()
    {
        var n = _alpha.Len;
        for (var state = 0; state * n < _stateTableLen; state++)
        {
            Console.WriteLine($"state: {state}");
            for (var b = 0; b < n; b++) Console.WriteLine($"  s{b} -> {_stateTable[state * n + b]}");
        }
    }

    public override string ToString() => $"Regex({Stats()})";
}
