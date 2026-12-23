// Port of llguidance-1.9.1/src/earley/lexer.rs (Lexer, PreLexeme, LexerResult, MatchingLexemesIdx).

using System.Runtime.CompilerServices;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

public enum MatchingLexemesIdxKind : byte { Single, GreedyAccepting, LazyAccepting }

public readonly record struct MatchingLexemesIdx(MatchingLexemesIdxKind Kind, LexemeIdx SingleIdx, StateID State)
{
    public static MatchingLexemesIdx Single(LexemeIdx idx) => new(MatchingLexemesIdxKind.Single, idx, default);
    public static MatchingLexemesIdx GreedyAccepting(StateID s) => new(MatchingLexemesIdxKind.GreedyAccepting, default, s);
    public static MatchingLexemesIdx LazyAccepting(StateID s) => new(MatchingLexemesIdxKind.LazyAccepting, default, s);

    public bool IsSingle => Kind == MatchingLexemesIdxKind.Single;

    public override string ToString() => Kind switch
    {
        MatchingLexemesIdxKind.Single => $"Single({SingleIdx})",
        MatchingLexemesIdxKind.GreedyAccepting => $"GreedyAccepting({State})",
        _ => $"LazyAccepting({State})",
    };
}

/// <summary>PreLexeme contains index of the lexeme but not the bytes.</summary>
public struct PreLexeme
{
    public MatchingLexemesIdx Idx;
    public bool HasByte;
    public byte Byte;
    /// <summary>Does the 'byte' above belong to the next lexeme?</summary>
    public bool ByteNextRow;

    public static PreLexeme JustIdx(MatchingLexemesIdx idx) => new() { Idx = idx };

    public readonly byte? ByteOpt => HasByte ? Byte : null;
}

public enum LexerResultKind : byte { Lexeme, SpecialToken, State, Error }

public struct LexerResult
{
    public LexerResultKind Kind;
    public PreLexeme Lexeme;
    public StateID State;
    public byte Byte;

    public static readonly LexerResult Error = new() { Kind = LexerResultKind.Error };

    public static LexerResult FromLexeme(PreLexeme l) => new() { Kind = LexerResultKind.Lexeme, Lexeme = l };

    public static LexerResult SpecialToken(StateID s) => new() { Kind = LexerResultKind.SpecialToken, State = s };

    public static LexerResult FromState(StateID s, byte b) => new() { Kind = LexerResultKind.State, State = s, Byte = b };

    public readonly bool IsError => Kind == LexerResultKind.Error;
}

/// <summary>Recognizer that walks the trie through the lexer to precompute DFA states.</summary>
internal struct LexerPrecomputer(Lexer lex) : IRecognizer
{
    private readonly List<StateID> _states = new(300);
    private readonly Lexer _lex = lex;

    public readonly void Push(StateID s) => _states.Add(s);

    public readonly bool CancellationEnabled() => false;
    public readonly bool CancellationRequested() => false;
    public readonly void Collapse() { }
    public readonly void TrieFinished() { }
    public readonly void TrieStarted(string dbgLbl) { }
    public readonly string? GetError() => null;
    public readonly void SaveStats(int nodesWalked) { }

    public readonly void PopBytes(int num) => _states.RemoveRange(_states.Count - num, num);

    public readonly bool TryPushByte(byte b)
    {
        var state = _states[^1];
        var r = _lex.Advance(state, b, false, null);
        if (r.Kind == LexerResultKind.State)
        {
            _states.Add(r.State);
            return true;
        }
        return false;
    }
}

public sealed class Lexer
{
    internal RegexVec Dfa;
    // set of bytes that are allowed in any of the lexemes; this is used to fail states quickly
    private readonly SimpleVob _allowedFirstByte;
    private readonly LexerSpec _spec;
    private readonly LexemeSet _eosEndingLexemes;

    private Lexer(RegexVec dfa, SimpleVob allowedFirstByte, LexerSpec spec)
    {
        Dfa = dfa;
        _allowedFirstByte = allowedFirstByte;
        _spec = spec;
        _eosEndingLexemes = spec.EosEndingLexemes();
    }

    public Lexer Clone() => new(Dfa.Clone(), _allowedFirstByte.Clone(), _spec);

    public static Lexer From(LexerSpec spec, ParserLimits limits, bool dbg)
    {
        var dfa = spec.ToRegexVec(limits);
        var s0 = dfa.InitialState(spec.AllLexemes());
        var allowedFirstByte = SimpleVob.Alloc(256);
        for (var i = 0; i <= 255; i++)
        {
            if (!dfa.Transition(s0, (byte)i).IsDead) allowedFirstByte.AllowToken((uint)i);
        }
        // Port note: Rust clones the spec here (`spec.clone()`); the C# spec is immutable once compiled, so it is shared.
        return new Lexer(dfa, allowedFirstByte, spec);
    }

    public LexerSpec LexerSpec => _spec;

    public StateID StartState(LexemeSet allowedLexemes) => Dfa.InitialState(allowedLexemes);

    public void PrecomputeFor(TokTrie.TokTrie trie, LexemeSet allowedLexemes)
    {
        var state = StartState(allowedLexemes);
        var pre = new LexerPrecomputer(this);
        pre.Push(state);
        var toks = trie.AllocTokenSet();
        trie.AddBias(ref pre, toks, []);
    }

    public StateID TransitionStartState(StateID s, byte? firstByte, CancellationHandle? cancellation)
    {
        if (firstByte is not { } b) return s;
        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.InStartTransition = true;
        var state = Dfa.TransitionWithCancellation(s, b, cancellation);
        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.InStartTransition = false;
        return state;
    }

    public StateID ADeadState() => StateID.DEAD;

    public int PossibleHiddenLen(StateID state) => Dfa.PossibleLookaheadLen(state);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private StateDesc StateInfo(StateID state) => Dfa.StateDesc(state);

    public bool AllowsEos(StateID state)
    {
        var ga = StateInfo(state).GreedyAccepting;
        for (var i = 0; i < ga.Len; i++)
        {
            if (_eosEndingLexemes.Contains(ga.Get(i))) return true;
        }
        return false;
    }

    public StateID LimitStateTo(StateID state, LexemeSet allowedLexemes) => Dfa.LimitStateTo(state, allowedLexemes);

    public LexemeSet PossibleLexemes(StateID state) => StateInfo(state).Possible;

    public LexerResult ForceLexemeEnd(StateID prev)
    {
        var info = StateInfo(prev);
        return info.Possible.First() is { } idx
            ? LexerResult.FromLexeme(PreLexeme.JustIdx(MatchingLexemesIdx.Single(idx)))
            : LexerResult.Error;
    }

    public LexerResult TryLexemeEnd(StateID prev) =>
        StateInfo(prev).GreedyAccepting.IsSome
            ? LexerResult.FromLexeme(PreLexeme.JustIdx(MatchingLexemesIdx.GreedyAccepting(prev)))
            : LexerResult.Error;

    public PreLexeme? CheckForSingleByteLexeme(StateID state, byte b) =>
        Dfa.NextByte(state) == Derivre.NextByte.ForcedEOI
            ? new PreLexeme { Idx = MatchingLexemesIdx.GreedyAccepting(state), HasByte = true, Byte = b, ByteNextRow = false }
            : null;

    public bool SubsumePossible(StateID state) => Dfa.SubsumePossible(state);

    public bool CheckSubsume(StateID state, int extraIdx, ulong budget, CancellationHandle? cancellation) =>
        Dfa.CheckSubsumeWithCancellation(state, _spec.ExtraLexeme(extraIdx), budget, cancellation);

    public NextByte NextByte(StateID state)
    {
        // there should be no transition from a state with a lazy match - it should have generated a lexeme
        if (state.HasLowestMatch) throw new InvalidOperationException("assertion failed: !state.has_lowest_match()");
        var forced = Dfa.NextByte(state);
        var info = Dfa.StateDesc(state);
        // with lowest accepting present, any transition to DEAD state (of which they are likely many) would generate
        // a lexeme
        if (info.GreedyAccepting.IsSome) forced = forced.MakeFuzzy();
        return forced;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LexerResult Advance(StateID prev, byte b, bool enableLogging, CancellationHandle? cancellation)
    {
        var state = Dfa.TransitionWithCancellation(prev, b, cancellation);

        if (state.IsDead)
        {
            // if the left-over byte is not allowed as the first byte of any lexeme, we can fail early
            if (!_allowedFirstByte.IsAllowed(b)) return LexerResult.Error;
            var info = Dfa.StateDesc(prev);
            // we take the first token that matched
            // (eg., "while" will match both keyword and identifier, but keyword is first)
            return info.GreedyAccepting.IsSome
                ? LexerResult.FromLexeme(new PreLexeme
                {
                    Idx = MatchingLexemesIdx.GreedyAccepting(prev), HasByte = true, Byte = b, ByteNextRow = true,
                })
                : LexerResult.Error;
        }
        if (state.HasLowestMatch)
        {
            var info = Dfa.StateDesc(state);
            if (!info.LazyAccepting.IsSome) throw new InvalidOperationException("assertion failed: info.lazy_accepting.is_some()");
            if (info.HasSpecialToken) return LexerResult.SpecialToken(state);
            return LexerResult.FromLexeme(new PreLexeme
            {
                Idx = MatchingLexemesIdx.LazyAccepting(state), HasByte = true, Byte = b, ByteNextRow = false,
            });
        }
        return LexerResult.FromState(state, b);
    }

    public MatchingLexemes LexemesFromIdx(MatchingLexemesIdx idx) => idx.Kind switch
    {
        MatchingLexemesIdxKind.Single => _spec.LexemeSpec(idx.SingleIdx).SingleSet,
        MatchingLexemesIdxKind.GreedyAccepting => Dfa.StateDesc(idx.State).GreedyAccepting,
        _ => Dfa.StateDesc(idx.State).LazyAccepting,
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (uint Hidden, bool IsSuffix) LexemeProps(MatchingLexemesIdx idx)
    {
        if (idx.Kind != MatchingLexemesIdxKind.LazyAccepting) return (0, false);
        var info = Dfa.StateDesc(idx.State);
        var hidden = info.LazyHiddenLen;
        if (hidden > 0)
        {
            var spec = _spec.LexemeSpec(info.LazyAccepting.First()!.Value);
            return (hidden, spec.IsSuffix);
        }
        return (0, false);
    }

    public string DbgLexeme(Lexeme lex) => $"{lex} {LexemesFromIdx(lex.Idx)}";
}
