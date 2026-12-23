// Port of llguidance-1.9.1/src/earley/regexvec.rs (RegexVec: a DFA whose nodes are regex vectors, LexemeSet,
// MatchingLexemes, StateDesc, LexerStats).
//
// See S. Owens, J. Reppy, and A. Turon, "Regular Expression Derivatives Reexamined", JFP 19(2), 2009.

using System.Runtime.CompilerServices;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

public sealed class LexerStats
{
    public int NumRegexps;
    public int NumAstNodes;
    public int NumDerived;
    public int NumDerivatives;
    public long TotalFuelSpent;
    public int NumStates;
    public int NumTransitions;
    public int NumBytes;
    public int AlphabetSize;
    public bool Error;

    public override string ToString() =>
        $"regexps: {NumRegexps} with {NumAstNodes} nodes (+ {NumDerived} derived via {NumDerivatives} derivatives with total fuel {TotalFuelSpent}), states: {NumStates}; transitions: {NumTransitions}; bytes: {NumBytes}; alphabet size: {AlphabetSize} {(Error ? "ERROR" : "")}";
}

/// <summary>Rust <c>enum MatchingLexemes { None, One, Two, Many }</c>.</summary>
public struct MatchingLexemes
{
    private byte _kind; // 0 none, 1 one, 2 two, 3 many
    private LexemeIdx _a, _b;
    private List<LexemeIdx>? _many;

    public static readonly MatchingLexemes None = default;

    public static MatchingLexemes One(LexemeIdx idx) => new() { _kind = 1, _a = idx };

    public readonly bool IsSome => _kind != 0;
    public readonly bool IsNone => _kind == 0;

    public readonly LexemeIdx? First() => _kind switch
    {
        0 => null,
        1 or 2 => _a,
        _ => _many!.Count > 0 ? _many[0] : null,
    };

    public readonly bool Contains(LexemeIdx idx) => _kind switch
    {
        0 => false,
        1 => _a == idx,
        2 => _a == idx || _b == idx,
        _ => _many!.Contains(idx),
    };

    public void Add(LexemeIdx idx)
    {
        switch (_kind)
        {
            case 0: _kind = 1; _a = idx; break;
            case 1: _kind = 2; _b = idx; break;
            case 2: _kind = 3; _many = [_a, _b, idx]; break;
            default: _many!.Add(idx); break;
        }
    }

    public readonly int Len => _kind switch { 0 => 0, 1 => 1, 2 => 2, _ => _many!.Count };

    public readonly bool IsEmpty => Len == 0;

    public readonly LexemeIdx Get(int i) => _kind switch
    {
        1 or 2 => i == 0 ? _a : _b,
        _ => _many![i],
    };

    public readonly LexemeIdx[] AsSlice()
    {
        var r = new LexemeIdx[Len];
        for (var i = 0; i < r.Length; i++) r[i] = Get(i);
        return r;
    }

    public override readonly string ToString() => $"Lex:[{string.Join(",", AsSlice().Select(i => i.AsUsize.ToString()))}]";
}

public sealed class LexemeSet
{
    internal readonly SimpleVob Vob;

    public LexemeSet(int size) => Vob = SimpleVob.Alloc(size);

    private LexemeSet(SimpleVob vob) => Vob = vob;

    public int Len => Vob.Len;

    public static LexemeSet FromVob(SimpleVob vob) => new(vob.Clone());

    public LexemeSet Clone() => new(Vob.Clone());

    public bool IsEmpty => Vob.IsZero();

    public void Add(LexemeIdx idx) => Vob.Set(idx.AsUsize, true);

    public void Remove(LexemeIdx idx) => Vob.Set(idx.AsUsize, false);

    public LexemeIdx? First() => Vob.FirstBitSet() is { } i ? LexemeIdx.New(i) : null;

    public bool Contains(LexemeIdx idx) => Vob.Get(idx.AsUsize);

    public void Clear() => Vob.SetAll(false);

    public override string ToString() => $"LexemeSet {{ vob: {Vob} }}";
}

public sealed class StateDesc
{
    public StateID State;
    public MatchingLexemes GreedyAccepting;
    public LexemeSet Possible = null!;

    /// <summary>Index of lowest matching regex if any. Lazy regexes match as soon as they accept, while greedy only
    /// if they accept and force EOI.</summary>
    public MatchingLexemes LazyAccepting;
    public uint LazyHiddenLen;

    public bool HasSpecialToken;

    internal int? PossibleLookaheadLen;
    internal bool HasLookaheadLen;
    internal int? LookaheadLen;
    internal NextByte? NextByte;

    public StateDesc Clone()
    {
        var c = (StateDesc)MemberwiseClone();
        c.Possible = Possible.Clone();
        return c;
    }
}

internal struct RxLexeme
{
    public ExprRef Rx;
    public bool Lazy;
    public int Priority;
}

public sealed class RegexVec
{
    private ExprSet _exprs = null!;
    private DerivCache _deriv = null!;
    private NextByteCache _nextByte = null!;
    private RelevanceCache _relevance = null!;
    private AlphabetInfo _alpha = null!;
    private List<RxLexeme> _rxLexemes = null!;
    private LexemeSet _lazy = null!;
    private LexemeSet _subsumable = null!;
    private ExprRef[] _rxList = null!;
    private ExprRef? _specialTokenRx;
    private VecHashCons _rxSets = null!;
    private StateID[] _stateTable = [];
    private int _stateTableLen;
    private List<StateDesc> _stateDescs = [];
    private int _numTransitions;
    private int _numAstNodes;
    private int _maxStates;
    private ulong _fuel;

    private RegexVec() { }

    public RegexVec Clone()
    {
        var r = (RegexVec)MemberwiseClone();
        r._exprs = _exprs.Clone();
        r._deriv = _deriv.Clone();
        r._nextByte = _nextByte.Clone();
        r._relevance = _relevance.Clone();
        r._alpha = _alpha.Clone();
        r._rxLexemes = [.. _rxLexemes];
        r._lazy = _lazy.Clone();
        r._subsumable = _subsumable.Clone();
        r._rxList = (ExprRef[])_rxList.Clone();
        r._rxSets = _rxSets.Clone();
        r._stateTable = (StateID[])_stateTable.Clone();
        r._stateDescs = _stateDescs.ConvertAll(d => d.Clone());
        return r;
    }

    public AlphabetInfo Alpha => _alpha;

    public LexemeSet LazyRegexes => _lazy;

    /// <summary>Create and return the initial state of a DFA for this regex vector.</summary>
    public StateID InitialState(LexemeSet selected)
    {
        var vecDesc = new List<uint>();
        foreach (var i in selected.Vob)
        {
            var idx = new LexemeIdx(i);
            var rx = GetRx(idx);
            if (rx != ExprRef.NO_MATCH) PushRx(vecDesc, idx, rx);
        }
        return InsertState(vecDesc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public StateDesc StateDesc(StateID state) => _stateDescs[state.AsUsize];

    public int PossibleLookaheadLen(StateID state)
    {
        var desc = _stateDescs[state.AsUsize];
        if (desc.PossibleLookaheadLen is { } len) return len;
        var maxLen = 0;
        var lst = _rxSets.Get(state.AsU32);
        for (var i = 0; i < lst.Length; i += 2) maxLen = Math.Max(maxLen, _exprs.PossibleLookaheadLen(new ExprRef(lst[i + 1])));
        desc.PossibleLookaheadLen = maxLen;
        return maxLen;
    }

    public int? LookaheadLenForState(StateID state)
    {
        var desc = _stateDescs[state.AsUsize];
        if (desc.GreedyAccepting.IsNone) return null;
        if (desc.HasLookaheadLen) return desc.LookaheadLen;
        int? res = null;
        var lst = _rxSets.Get(state.AsU32);
        for (var i = 0; i < lst.Length; i += 2)
        {
            var idx2 = new LexemeIdx(lst[i]);
            var e = new ExprRef(lst[i + 1]);
            if (res == null && _exprs.IsNullable(e))
            {
                if (!desc.GreedyAccepting.Contains(idx2)) throw new InvalidOperationException("assertion failed: desc.greedy_accepting.contains(idx2)");
                res = _exprs.LookaheadLen(e) ?? 0;
            }
        }
        desc.HasLookaheadLen = true;
        desc.LookaheadLen = res;
        return res;
    }

    /// <summary>
    /// Given a transition (a from-state and a byte) of the DFA for this regex vector, return the to-state. It is
    /// taken from the cache, if it is cached, and created otherwise.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public StateID Transition(StateID state, byte b) => TransitionWithCancellation(state, b, null);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal StateID TransitionWithCancellation(StateID state, byte b, CancellationHandle? cancellation)
    {
        var idx = _alpha.MapState(state, b);
        var newState = _stateTable[idx];
        return newState != StateID.MISSING ? newState : TransitionInner(state, b, idx, cancellation);
    }

    /// <summary>"Subsumption" is a feature implementing regex containment; returns true if it's possible for this state.</summary>
    public bool SubsumePossible(StateID state)
    {
        if (state.IsDead || HasError) return false;
        var lst = _rxSets.Get(state.AsU32);
        for (var i = 0; i < lst.Length; i += 2)
        {
            if (_lazy.Contains(new LexemeIdx(lst[i]))) return false;
        }
        return true;
    }

    public bool CheckSubsume(StateID state, LexemeIdx lexemeIdx, ulong budget) =>
        CheckSubsumeWithCancellation(state, lexemeIdx, budget, null);

    internal bool CheckSubsumeWithCancellation(StateID state, LexemeIdx lexemeIdx, ulong budget, CancellationHandle? cancellation)
    {
        var budget0 = budget;
        if (!SubsumePossible(state)) throw new InvalidOperationException("assertion failed: self.subsume_possible(state)");
        var small = GetRx(lexemeIdx);
        var res = false;
        var lst = _rxSets.Get(state.AsU32).ToArray();
        for (var i = 0; i < lst.Length; i += 2)
        {
            cancellation?.Check();
            var idx = new LexemeIdx(lst[i]);
            var e = new ExprRef(lst[i + 1]);
            if (!_subsumable.Contains(idx)) continue;
            var c0 = _exprs.Cost;
            var cacheFailures = budget > budget0 / 2;
            bool isContained;
            try
            {
                isContained = _relevance.IsContainedInPrefixes(_exprs, _deriv, small, e, budget, cacheFailures);
            }
            catch (LLGuidanceException)
            {
                isContained = false;
            }
            cancellation?.Check();
            if (isContained)
            {
                res = true;
                break;
            }
            var cost = _exprs.Cost - c0;
            budget = budget > cost ? budget - cost : 0;
        }
        return res;
    }

    /// <summary>Estimate the size of the regex tables in bytes.</summary>
    public int NumBytes() =>
        _exprs.NumBytes + _deriv.NumBytes + _nextByte.NumBytes + _relevance.NumBytes + _stateDescs.Count * 100 +
        _stateTableLen * sizeof(uint) + _rxSets.NumBytes;

    // Find the lowest, or best, match in 'state'. It is the first lazy regex. If there is no lazy regex, and all
    // greedy lexemes have reached the end of the lexeme, then it is the first greedy lexeme. If neither of these
    // criteria produce a choice for "best", 'None' is returned.
    private void LowestMatchInner(StateDesc desc)
    {
        // 'all_eoi' is true if all greedy lexemes match, that is, if we are at the end of lexeme for all of them.
        var allEoi = true;
        var eois = MatchingLexemes.None;
        var lazies = MatchingLexemes.None;
        uint hiddenLen = 0;

        var lst = _rxSets.Get(desc.State.AsU32).ToArray();
        for (var i = 0; i < lst.Length; i += 2)
        {
            var idx = new LexemeIdx(lst[i]);
            var e = new ExprRef(lst[i + 1]);
            if (!_exprs.IsNullable(e))
            {
                // No match, so not at end of lexeme
                allEoi = false;
                continue;
            }
            else if (_specialTokenRx is { } st && GetRx(idx) == st)
            {
                // the regex is /\xFF\[[0-9]+\]/ so it's guaranteed not to conflict with anything else (starts with
                // non-unicode byte); we just need to make sure lazy_accepting is non-empty
                desc.LazyAccepting = MatchingLexemes.One(idx);
                desc.HasSpecialToken = true;
                return;
            }

            // If this is the first lazy lexeme, we can cut things short.
            if (_lazy.Contains(idx))
            {
                if (lazies.IsNone)
                {
                    allEoi = false;
                    hiddenLen = (uint)_exprs.PossibleLookaheadLen(e);
                }
                lazies.Add(idx);
                continue;
            }

            // If all the greedy lexemes so far are matches.
            if (allEoi)
            {
                if (_nextByte.GetNextByte(_exprs, e) == Derivre.NextByte.ForcedEOI) eois.Add(idx);
                else allEoi = false;
            }
        }

        if (lazies.IsSome)
        {
            desc.LazyAccepting = lazies;
            desc.LazyHiddenLen = hiddenLen;
        }
        else if (allEoi)
        {
            desc.LazyAccepting = eois;
        }
    }

    /// <summary>Check if the there is only one transition out of state (an approximation - see docs for NextByte).</summary>
    public NextByte NextByte(StateID state)
    {
        var desc = _stateDescs[state.AsUsize];
        if (desc.NextByte is { } nb) return nb;
        var nextByte = Derivre.NextByte.Dead;
        var lst = _rxSets.Get(state.AsU32).ToArray();
        for (var i = 0; i < lst.Length; i += 2)
        {
            nextByte |= _nextByte.GetNextByte(_exprs, new ExprRef(lst[i + 1]));
            if (nextByte.IsSomeBytes) break;
        }
        desc.NextByte = nextByte;
        return nextByte;
    }

    public StateID LimitStateTo(StateID state, LexemeSet allowedLexemes)
    {
        var vecDesc = new List<uint>();
        var lst = _rxSets.Get(state.AsU32);
        for (var i = 0; i < lst.Length; i += 2)
        {
            if (allowedLexemes.Contains(new LexemeIdx(lst[i]))) PushRx(vecDesc, new LexemeIdx(lst[i]), new ExprRef(lst[i + 1]));
        }
        return InsertState(vecDesc);
    }

    public ulong TotalFuelSpent() => _exprs.Cost;

    public uint LexemeWeight(LexemeIdx lexemeIdx) => _exprs.GetWeight(_rxList[lexemeIdx.AsUsize]);

    public void SetMaxStates(int maxStates)
    {
        if (!HasError) _maxStates = maxStates;
    }

    // Each fuel point is on the order 100ns (though it varies). So, for ~10ms limit, do a .set_fuel(100_000).
    public void SetFuel(ulong fuel)
    {
        if (!HasError) _fuel = fuel;
    }

    public ulong GetFuel() => _fuel;

    public bool HasError => _alpha.HasError;

    public string? GetError()
    {
        if (!HasError) return null;
        if (_fuel == 0) return "too many expressions constructed";
        if (_stateDescs.Count >= _maxStates) return $"too many states: {_stateDescs.Count} >= {_maxStates}";
        return "unknown error";
    }

    public LexerStats Stats() => new()
    {
        NumRegexps = _rxList.Length,
        NumAstNodes = _numAstNodes,
        NumDerived = _exprs.Len - _numAstNodes,
        NumDerivatives = _deriv.NumDeriv,
        TotalFuelSpent = (long)TotalFuelSpent(),
        NumStates = _stateDescs.Count,
        NumTransitions = _numTransitions,
        NumBytes = NumBytes(),
        AlphabetSize = _alpha.Len,
        Error = HasError,
    };

    internal static RegexVec NewWithExprset(ExprSet exprset, List<RxLexeme> rxLexemes, ExprRef? specialTokenRx, ParserLimits limits)
    {
        int? specPos = null;
        if (specialTokenRx is { } srx)
        {
            var p = rxLexemes.FindIndex(r => r.Rx == srx);
            if (p >= 0) specPos = p;
        }
        var (alpha, exprs, rxList) = AlphabetInfo.FromExprset(exprset, rxLexemes.ConvertAll(r => r.Rx).ToArray());
        var numAstNodes = exprs.Len;
        ExprRef? special = specPos is { } pos ? rxList[pos] : null;

        for (var idx = 0; idx < rxLexemes.Count; idx++)
        {
            var r = rxLexemes[idx];
            r.Rx = rxList[idx];
            rxLexemes[idx] = r;
        }

        var fuel0 = limits.InitialLexerFuel;
        var relevance = new RelevanceCache();
        for (var i = 0; i < rxList.Length; i++)
        {
            var c0 = exprs.Cost;
            bool nonEmpty;
            try
            {
                nonEmpty = relevance.IsNonEmptyLimited(exprs, rxList[i], limits.InitialLexerFuel);
            }
            catch (LLGuidanceException)
            {
                throw new LLGuidanceException($"fuel exhausted when checking relevance of lexemes ({fuel0})");
            }
            if (!nonEmpty) rxList[i] = ExprRef.NO_MATCH;
            var spent = exprs.Cost - c0;
            limits.InitialLexerFuel = limits.InitialLexerFuel > spent ? limits.InitialLexerFuel - spent : 0;
        }

        var lazy = new LexemeSet(rxLexemes.Count);
        var subsumable = new LexemeSet(rxLexemes.Count);
        for (var idx = 0; idx < rxLexemes.Count; idx++)
        {
            var r = rxLexemes[idx];
            if (r.Lazy) lazy.Add(LexemeIdx.New(idx));
            else if (exprs.AttrHasRepeat(r.Rx)) subsumable.Add(LexemeIdx.New(idx));
        }

        var rv = new RegexVec
        {
            _deriv = new DerivCache(),
            _nextByte = new NextByteCache(),
            _specialTokenRx = special,
            _relevance = relevance,
            _lazy = lazy,
            _subsumable = subsumable,
            _rxLexemes = rxLexemes,
            _exprs = exprs,
            _alpha = alpha,
            _rxList = rxList,
            _rxSets = StateID.NewHashCons(),
            _numAstNodes = numAstNodes,
            _fuel = ulong.MaxValue,
            _maxStates = int.MaxValue,
        };

        if (rv._lazy.Len != rv._rxList.Length) throw new InvalidOperationException("assertion failed: r.lazy.len() == r.rx_list.len()");

        rv.InsertState([]);
        // also append state for the "MISSING"
        rv.AppendState(rv._stateDescs[0].Clone());
        // in fact, transition from MISSING and DEAD should both lead to DEAD
        Array.Fill(rv._stateTable, StateID.DEAD, 0, rv._stateTableLen);
        if (rv._alpha.IsEmpty) throw new InvalidOperationException("assertion failed: !r.alpha.is_empty()");
        return rv;
    }

    private ExprRef GetRx(LexemeIdx idx) => _rxList[idx.AsUsize];

    private void AppendState(StateDesc stateDesc)
    {
        var n = _alpha.Len;
        if (_stateTableLen + n > _stateTable.Length)
        {
            var nt = new StateID[Math.Max(_stateTable.Length * 2, _stateTableLen + n + 64)];
            Array.Copy(_stateTable, nt, _stateTableLen);
            _stateTable = nt;
        }
        Array.Fill(_stateTable, StateID.MISSING, _stateTableLen, n);
        _stateTableLen += n;
        _stateDescs.Add(stateDesc);
        if (_stateDescs.Count >= _maxStates) _alpha.EnterErrorState();
    }

    private StateID InsertState(List<uint> lst)
    {
        if (lst.Count % 2 != 0) throw new InvalidOperationException("assertion failed: lst.len().is_multiple_of(2)");
        var id = StateID.New(_rxSets.Insert(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(lst)));
        if (id.AsUsize >= _stateDescs.Count)
        {
            var stateDesc = ComputeStateDesc(id);
            AppendState(stateDesc);
        }
        return StateDesc(id).LazyAccepting.IsSome ? id.SetLowestMatch() : id;
    }

    private StateDesc ComputeStateDesc(StateID state)
    {
        var res = new StateDesc
        {
            State = state,
            GreedyAccepting = MatchingLexemes.None,
            Possible = new LexemeSet(_rxList.Length),
            LazyAccepting = MatchingLexemes.None,
        };
        var lst = _rxSets.Get(state.AsU32);
        for (var i = 0; i < lst.Length; i += 2)
        {
            var idx = new LexemeIdx(lst[i]);
            res.Possible.Add(idx);
            if (_exprs.IsNullable(new ExprRef(lst[i + 1]))) res.GreedyAccepting.Add(idx);
        }

        if (res.Possible.IsEmpty && state != StateID.DEAD) throw new InvalidOperationException("assertion failed: state == StateID::DEAD");

        LowestMatchInner(res);
        return res;
    }

    private static void PushRx(List<uint> vecDesc, LexemeIdx idx, ExprRef e)
    {
        vecDesc.Add((uint)idx.AsUsize);
        vecDesc.Add(e.AsU32);
    }

    /// <summary>Given a transition (from-state and byte), create the to-state. It is assumed it does not exist.</summary>
    private StateID TransitionInner(StateID state, byte b, int idx, CancellationHandle? cancellation)
    {
        if (!state.IsValid) throw new InvalidOperationException("assertion failed: state.is_valid()");

        var vecDesc = new List<uint>();
        var c0 = _exprs.Cost;

        var lst = _rxSets.Get(state.AsU32).ToArray();
        for (var i = 0; i < lst.Length; i += 2)
        {
            var lidx = new LexemeIdx(lst[i]);
            var e = new ExprRef(lst[i + 1]);
            if (cancellation is { IsCancelled: true }) return StateID.DEAD;
            var d = _deriv.Derivative(_exprs, e, b);
            if (cancellation is { IsCancelled: true }) return StateID.DEAD;

            var spent = _exprs.Cost - c0;
            var fuel = _fuel > spent ? _fuel - spent : 0;
            bool nonEmpty;
            try
            {
                nonEmpty = _relevance.IsNonEmptyLimited(_exprs, d, fuel);
            }
            catch (LLGuidanceException)
            {
                if (cancellation is { IsCancelled: true }) return StateID.DEAD;
                _fuel = 0; // just in case
                break;
            }
            if (cancellation is { IsCancelled: true }) return StateID.DEAD;
            if (!nonEmpty) d = ExprRef.NO_MATCH;
            if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("lexer");
            if (d != ExprRef.NO_MATCH) PushRx(vecDesc, lidx, d);
        }

        // Do not publish an incomplete transition or change shared error state.
        if (cancellation is { IsCancelled: true }) return StateID.DEAD;

        var cost = _exprs.Cost - c0;
        _fuel = _fuel > cost ? _fuel - cost : 0;
        if (_fuel == 0) _alpha.EnterErrorState();
        var newState = InsertState(vecDesc);
        _numTransitions++;
        _stateTable[idx] = newState;
        return newState;
    }

    public override string ToString() => $"RegexVec({Stats()})";
}
