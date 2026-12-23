// Port of runtime/components/constrained_decoding/thinking_budget_constraint.{h,cc}.
//
// Port note: the port's constrained decoder uses masks only, so ComputeBitmap (and OverlayTokenBitmap) is not ported;
// ComputeMask builds the same allowed sets.

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>ThinkingBudgetConstraint: enforces a thinking token budget. It wraps an optional user constraint; once the
/// budget is reached it forces the thinking end delimiters, then hands control back to the wrapped constraint. A budget
/// of 0 forces the end as soon as thinking starts, a negative one is unlimited. An empty start sequence means the
/// start of thought was prefilled, so generation starts in the thinking phase.</summary>
public sealed class ThinkingBudgetConstraint(IConstraint? userConstraint, int budget, IReadOnlyList<int> startTokenIds,
    IReadOnlyList<int> endTokenIds, int vocabSize, IReadOnlyList<int>? emptyBodyEndTokenIds = null) : IConstraint
{
    private readonly int[] _start = [.. startTokenIds];
    private readonly int[] _end = [.. endTokenIds];
    private readonly int[] _emptyBodyEnd = [.. emptyBodyEndTokenIds ?? []];

    /// <summary>ThinkingState.</summary>
    public sealed class ThinkingState
    {
        public int ThinkingTokenCount;
        public bool InThinking;
        public int ForcedEndTokenIndex = -1;
        public int NaturalEndMatchIndex;
        public int EmptyBodyEndMatchIndex;
        public int MatchingStartIndex;
        public object? UserState;
    }

    public int VocabularySize => vocabSize;

    public object Start()
    {
        var state = new ThinkingState();
        if (_start.Length == 0)
        {
            state.InThinking = true;
            state.MatchingStartIndex = -1;
        }
        else
        {
            state.InThinking = false;
            state.MatchingStartIndex = 0;
            if (userConstraint is not null) state.UserState = userConstraint.Start();
        }
        state.NaturalEndMatchIndex = 0;
        state.EmptyBodyEndMatchIndex = _emptyBodyEnd.Length == 0 ? -1 : 0;
        state.ForcedEndTokenIndex = -1;
        CheckBudget(state);
        return state;
    }

    public bool IsEnded(object state)
    {
        var s = (ThinkingState)state;
        if (s.InThinking || s.MatchingStartIndex >= 0) return false;
        if (userConstraint is not null) return userConstraint.IsEnded(s.UserState!);
        return false;
    }

    public object ComputeNext(object state, int token)
    {
        var s = (ThinkingState)state;
        var next = new ThinkingState
        {
            ThinkingTokenCount = s.ThinkingTokenCount,
            InThinking = s.InThinking,
            ForcedEndTokenIndex = s.ForcedEndTokenIndex,
            EmptyBodyEndMatchIndex = s.EmptyBodyEndMatchIndex,
            MatchingStartIndex = s.MatchingStartIndex,
        };
        bool inContentPhase = !s.InThinking && s.MatchingStartIndex == -1;
        if (inContentPhase && userConstraint is not null) next.UserState = userConstraint.ComputeNext(s.UserState!, token);

        int naturalEndMatchIndex = s.NaturalEndMatchIndex;
        if (next.MatchingStartIndex >= 0)
        {
            if (ProcessStartMatching(next, token))
            {
                if (s.MatchingStartIndex != 0)
                    throw LiteRtLmException.Internal($"Start-of-thought mismatch after partial match at index {s.MatchingStartIndex}");
                next.InThinking = false;
                next.MatchingStartIndex = -1;
                if (userConstraint is not null)
                {
                    if (s.UserState is null) throw LiteRtLmException.Internal("User constraint state is null.");
                    next.UserState = userConstraint.ComputeNext(s.UserState, token);
                }
            }
        }
        else if (next.InThinking)
        {
            if (next.ForcedEndTokenIndex >= 0) ProcessForcedEnd(next, token);
            else
            {
                next.ThinkingTokenCount++;
                ProcessNaturalEnd(next, ref naturalEndMatchIndex, token);
                CheckBudget(next);
            }
        }

        bool transitionedToContent = s.InThinking && !next.InThinking;
        if (transitionedToContent && userConstraint is not null && next.UserState is null) next.UserState = userConstraint.Start();
        next.NaturalEndMatchIndex = naturalEndMatchIndex;
        return next;
    }

    public LogitMask? ComputeMask(object state)
    {
        var s = (ThinkingState)state;
        if (s.MatchingStartIndex > 0) return SingleAllowed(_start[s.MatchingStartIndex]);
        if (s.MatchingStartIndex == 0)
        {
            if (userConstraint is null) return BitmapLogitMask.CreateAllAllowed(vocabSize);
            if (s.UserState is null) throw LiteRtLmException.Internal("User constraint state is null.");
            int startToken = _start[0];
            if (startToken < 0 || startToken >= vocabSize) throw LiteRtLmException.Internal($"Start token out of vocabulary range: {startToken}");
            var userMask = userConstraint.ComputeMask(s.UserState);
            if (userMask is not BitmapLogitMask bitmap) return new OverlayTokenLogitMask(userMask, startToken);
            if (bitmap.VocabSize != vocabSize) throw LiteRtLmException.Internal("The user constraint's vocabulary size differs.");
            var words = (ulong[])bitmap.Words.Clone();
            words[startToken / 64] |= 1UL << (startToken % 64);
            return new BitmapLogitMask(vocabSize, words);
        }
        if (s.InThinking)
            return s.ForcedEndTokenIndex >= 0 ? SingleAllowed(_end[s.ForcedEndTokenIndex]) : BitmapLogitMask.CreateAllAllowed(vocabSize);
        if (userConstraint is not null)
        {
            if (s.UserState is null) throw LiteRtLmException.Internal("User constraint state is null.");
            return userConstraint.ComputeMask(s.UserState);
        }
        return BitmapLogitMask.CreateAllAllowed(vocabSize);
    }

    private BitmapLogitMask SingleAllowed(int token)
    {
        var words = new ulong[(vocabSize + 63) / 64];
        if (token >= 0 && token < vocabSize) words[token / 64] = 1UL << (token % 64);
        return new BitmapLogitMask(vocabSize, words);
    }

    private void ProcessForcedEnd(ThinkingState state, int token)
    {
        if (token == _end[state.ForcedEndTokenIndex])
        {
            state.ForcedEndTokenIndex++;
            if (state.ForcedEndTokenIndex >= _end.Length)
            {
                state.InThinking = false;
                state.ForcedEndTokenIndex = -1;
            }
        }
        else state.ForcedEndTokenIndex = -1;
    }

    /// <summary>Returns true when the token does not continue the start sequence (thinking was skipped).</summary>
    private bool ProcessStartMatching(ThinkingState state, int token)
    {
        if (token != _start[state.MatchingStartIndex]) return true;
        state.MatchingStartIndex++;
        if (state.MatchingStartIndex >= _start.Length)
        {
            state.MatchingStartIndex = -1;
            state.InThinking = true;
            CheckBudget(state);
        }
        return false;
    }

    private void ProcessNaturalEnd(ThinkingState state, ref int naturalEndMatchIndex, int token)
    {
        if (state.EmptyBodyEndMatchIndex >= 0)
        {
            if (token == _emptyBodyEnd[state.EmptyBodyEndMatchIndex])
            {
                state.EmptyBodyEndMatchIndex++;
                if (state.EmptyBodyEndMatchIndex >= _emptyBodyEnd.Length)
                {
                    state.InThinking = false;
                    naturalEndMatchIndex = 0;
                    state.EmptyBodyEndMatchIndex = -1;
                    return;
                }
            }
            else state.EmptyBodyEndMatchIndex = -1;
        }
        if (token == _end[naturalEndMatchIndex])
        {
            naturalEndMatchIndex++;
            if (naturalEndMatchIndex >= _end.Length)
            {
                state.InThinking = false;
                naturalEndMatchIndex = 0;
                state.EmptyBodyEndMatchIndex = -1;
            }
        }
        else if (token == _end[0]) naturalEndMatchIndex = 1;
        else naturalEndMatchIndex = 0;
    }

    private void CheckBudget(ThinkingState state)
    {
        if (budget >= 0 && state.InThinking && state.ThinkingTokenCount >= budget) state.ForcedEndTokenIndex = 0;
    }

    /// <summary>OverlayTokenLogitMask: applies a non-bitmap mask but keeps one token's logit.</summary>
    private sealed class OverlayTokenLogitMask(LogitMask? baseMask, int extraTokenId) : LogitMask
    {
        public override void Apply(Span<float> logits)
        {
            if (baseMask is null) return;
            if (extraTokenId < 0 || extraTokenId >= logits.Length)
            {
                baseMask.Apply(logits);
                return;
            }
            float saved = logits[extraTokenId];
            baseMask.Apply(logits);
            logits[extraTokenId] = saved;
        }

        public override void Apply(Span<Half> logits)
        {
            if (baseMask is null) return;
            if (extraTokenId < 0 || extraTokenId >= logits.Length)
            {
                baseMask.Apply(logits);
                return;
            }
            Half saved = logits[extraTokenId];
            baseMask.Apply(logits);
            logits[extraTokenId] = saved;
        }
    }
}
