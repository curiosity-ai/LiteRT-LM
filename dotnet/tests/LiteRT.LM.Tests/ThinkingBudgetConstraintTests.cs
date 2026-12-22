// Port of runtime/components/constrained_decoding/thinking_budget_constraint_test.cc (with fake_constraint.{h,cc}).
// ComputeBitmap checks become ComputeMask checks (the port has no bitmap path); TestSkipThinkingWithLlgConstraint
// needs LLGuidance, which is not ported.
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;
using State = LiteRT.LM.Components.ConstrainedDecoding.ThinkingBudgetConstraint.ThinkingState;

namespace LiteRT.LM.Tests;

public sealed class ThinkingBudgetConstraintTests
{
    /// <summary>FakeConstraint: forces <c>tokenIds</c> in order.</summary>
    private class FakeConstraint(int[] tokenIds, int vocabularySize) : IConstraint
    {
        public int VocabularySize => vocabularySize;
        public object Start() => 0;
        public bool IsEnded(object state) => (int)state == tokenIds.Length;
        public object ComputeNext(object state, int token)
        {
            if ((int)state >= tokenIds.Length) throw LiteRtLmException.InvalidArgument("Invalid state");
            return (int)state + 1;
        }
        public virtual LogitMask? ComputeMask(object state)
        {
            var words = new ulong[(vocabularySize + 63) / 64];
            if ((int)state < tokenIds.Length) words[tokenIds[(int)state] / 64] = 1UL << (tokenIds[(int)state] % 64);
            return new BitmapLogitMask(vocabularySize, words);
        }
    }

    private sealed class BanAllNonBitmapConstraint(int vocabularySize) : FakeConstraint([], vocabularySize)
    {
        public override LogitMask? ComputeMask(object state)
        {
            var mask = new CompositeLogitMask();
            mask.AddMask(new BitmapLogitMask(VocabularySize, new ulong[(VocabularySize + 63) / 64]));
            return mask;
        }
    }

    private static int[] AllowedTokens(ThinkingBudgetConstraint constraint, object state)
    {
        var mask = Assert.IsType<BitmapLogitMask>(constraint.ComputeMask(state));
        return [.. Enumerable.Range(0, constraint.VocabularySize).Where(mask.IsAllowed)];
    }

    private static bool Allowed(ThinkingBudgetConstraint constraint, object state, int token) =>
        Assert.IsType<BitmapLogitMask>(constraint.ComputeMask(state)).IsAllowed(token);

    [Fact]
    public void TestStart()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [12, 13], 100);
        var state = (State)constraint.Start();
        Assert.False(state.InThinking);
        Assert.Equal(0, state.ThinkingTokenCount);
        Assert.Equal(-1, state.ForcedEndTokenIndex);
        Assert.Equal(0, state.MatchingStartIndex);
    }

    [Fact]
    public void TestThinkingOnlyCountTokens()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [12, 13], 100);
        var state = constraint.Start();
        state = constraint.ComputeNext(state, 10);
        state = constraint.ComputeNext(state, 11);
        for (int i = 0; i < 3; i++)
        {
            state = constraint.ComputeNext(state, 50 + i);
            Assert.True(((State)state).InThinking);
            Assert.Equal(i + 1, ((State)state).ThinkingTokenCount);
        }
    }

    [Fact]
    public void TestThinkingSkipStartTokens()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.Start(), 10);
        var s = (State)state;
        Assert.False(s.InThinking);
        Assert.Equal(0, s.ThinkingTokenCount);
        Assert.Equal(1, s.MatchingStartIndex);
        state = constraint.ComputeNext(state, 11);
        s = (State)state;
        Assert.True(s.InThinking);
        Assert.Equal(0, s.ThinkingTokenCount);
        Assert.Equal(-1, s.MatchingStartIndex);
        s = (State)constraint.ComputeNext(state, 50);
        Assert.True(s.InThinking);
        Assert.Equal(1, s.ThinkingTokenCount);
    }

    [Fact]
    public void TestThinkingBudgetExceeded()
    {
        var constraint = new ThinkingBudgetConstraint(null, 3, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        for (int i = 0; i < 3; i++) state = constraint.ComputeNext(state, 50 + i);
        var s = (State)state;
        Assert.True(s.InThinking);
        Assert.Equal(3, s.ThinkingTokenCount);
        Assert.Equal(0, s.ForcedEndTokenIndex);
        Assert.True(Allowed(constraint, state, 12));
        Assert.False(Allowed(constraint, state, 50));
        state = constraint.ComputeNext(state, 12);
        Assert.True(((State)state).InThinking);
        Assert.Equal(1, ((State)state).ForcedEndTokenIndex);
        state = constraint.ComputeNext(state, 13);
        Assert.False(((State)state).InThinking);
        Assert.Equal(-1, ((State)state).ForcedEndTokenIndex);
    }

    [Fact]
    public void TestNaturalEnd()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        state = constraint.ComputeNext(constraint.ComputeNext(state, 50), 51);
        state = constraint.ComputeNext(state, 12);
        Assert.True(((State)state).InThinking);
        Assert.Equal(1, ((State)state).NaturalEndMatchIndex);
        state = constraint.ComputeNext(state, 13);
        Assert.False(((State)state).InThinking);
        Assert.Equal(0, ((State)state).NaturalEndMatchIndex);
    }

    [Fact]
    public void TestWithUserConstraint()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 3, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        Assert.True(Allowed(constraint, state, 20));
        Assert.True(Allowed(constraint, state, 99));
        for (int i = 0; i < 3; i++) state = constraint.ComputeNext(state, 50 + i);
        state = constraint.ComputeNext(constraint.ComputeNext(state, 12), 13);
        Assert.False(((State)state).InThinking);
        Assert.NotNull(((State)state).UserState);
        Assert.True(Allowed(constraint, state, 20));
        Assert.False(Allowed(constraint, state, 99));
        state = constraint.ComputeNext(state, 20);
        Assert.True(Allowed(constraint, state, 21));
        Assert.False(Allowed(constraint, state, 20));
        state = constraint.ComputeNext(state, 21);
        Assert.False(constraint.IsEnded(state));
        state = constraint.ComputeNext(state, 1);
        Assert.True(constraint.IsEnded(state));
    }

    [Fact]
    public void TestSkipThinkingWithUserConstraint()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 3, [10, 11], [12, 13], 100);
        var state = constraint.Start();
        Assert.Equal([10, 20], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 20);
        var s = (State)state;
        Assert.False(s.InThinking);
        Assert.Equal(-1, s.MatchingStartIndex);
        Assert.NotNull(s.UserState);
        Assert.Equal([21], AllowedTokens(constraint, state));
    }

    [Fact]
    public void TestComputeMask()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 2, [10, 11], [12, 13], 100);
        var state = constraint.Start();
        Assert.True(Allowed(constraint, state, 10));
        Assert.True(Allowed(constraint, state, 20));
        Assert.False(Allowed(constraint, state, 11));
        Assert.False(Allowed(constraint, state, 50));
        state = constraint.ComputeNext(state, 10);
        Assert.True(Allowed(constraint, state, 11));
        Assert.False(Allowed(constraint, state, 20));
        Assert.False(Allowed(constraint, state, 50));
        state = constraint.ComputeNext(state, 11);
        state = constraint.ComputeNext(state, 50);
        Assert.True(Allowed(constraint, state, 50));
        state = constraint.ComputeNext(state, 51);
        Assert.True(Allowed(constraint, state, 12));
        Assert.False(Allowed(constraint, state, 13));
        Assert.False(Allowed(constraint, state, 50));
        state = constraint.ComputeNext(constraint.ComputeNext(state, 12), 13);
        Assert.True(Allowed(constraint, state, 20));
        Assert.False(Allowed(constraint, state, 21));
        Assert.False(Allowed(constraint, state, 12));
    }

    [Fact]
    public void TestStepZeroWithNonBitmapUserMask()
    {
        var constraint = new ThinkingBudgetConstraint(new BanAllNonBitmapConstraint(5), 5, [2, 3], [4], 5);
        var mask = constraint.ComputeMask(constraint.Start())!;
        Assert.IsNotType<BitmapLogitMask>(mask);
        float[] logits = [1.5f, 1.5f, 1.5f, 1.5f, 1.5f];
        mask.Apply(logits);
        Assert.Equal([float.NegativeInfinity, float.NegativeInfinity, 1.5f, float.NegativeInfinity, float.NegativeInfinity], logits);
    }

    [Fact]
    public void TestMismatchAfterPartialStartMatchFails()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.Start(), 10);
        Assert.ThrowsAny<LiteRtLmException>(() => constraint.ComputeNext(state, 50));
    }

    [Fact]
    public void TestZeroBudgetForcesEndImmediatelyOnStart()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 0, [], [12, 13], 100);
        var state = constraint.Start();
        var s = (State)state;
        Assert.True(s.InThinking);
        Assert.Equal(0, s.ThinkingTokenCount);
        Assert.Equal(0, s.ForcedEndTokenIndex);
        Assert.Equal([12], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 12);
        Assert.Equal([13], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 13);
        Assert.False(((State)state).InThinking);
        Assert.Equal([20], AllowedTokens(constraint, state));
    }

    [Fact]
    public void TestZeroBudgetForcesEndAfterMatchingStartTokens()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 0, [10, 11], [12, 13], 100);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        var s = (State)state;
        Assert.True(s.InThinking);
        Assert.Equal(0, s.ThinkingTokenCount);
        Assert.Equal(0, s.ForcedEndTokenIndex);
        Assert.Equal([12], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 12);
        Assert.Equal([13], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 13);
        Assert.False(((State)state).InThinking);
        Assert.Equal([20], AllowedTokens(constraint, state));
    }

    [Fact]
    public void TestUnlimitedBudgetDoesNotForceEndOnPrefilledStart()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, -1, [], [12, 13], 100);
        var state = constraint.Start();
        Assert.True(((State)state).InThinking);
        Assert.Equal(-1, ((State)state).ForcedEndTokenIndex);
        Assert.True(Allowed(constraint, state, 20));
        Assert.True(Allowed(constraint, state, 99));
    }

    [Fact]
    public void TestEmptyBodyEndAfterDecodedStart()
    {
        var user = new FakeConstraint([20, 21, 22, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 2, [10, 11], [11, 12], 100, [12]);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        Assert.True(((State)state).InThinking);
        state = constraint.ComputeNext(state, 12);
        Assert.False(((State)state).InThinking);
        Assert.Equal(-1, ((State)state).ForcedEndTokenIndex);
        Assert.Equal([20], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 20);
        Assert.Equal([21], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 21);
        Assert.Equal([22], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 22);
        Assert.Equal([1], AllowedTokens(constraint, state));
        state = constraint.ComputeNext(state, 1);
        Assert.True(constraint.IsEnded(state));
    }

    [Fact]
    public void TestEmptyBodyEndAfterPrefilledStart()
    {
        var user = new FakeConstraint([20, 21, 1], 100);
        var constraint = new ThinkingBudgetConstraint(user, 2, [], [11, 12], 100, [12]);
        var state = constraint.Start();
        Assert.True(((State)state).InThinking);
        state = constraint.ComputeNext(state, 12);
        Assert.False(((State)state).InThinking);
        Assert.Equal([20], AllowedTokens(constraint, state));
    }

    [Fact]
    public void TestEmptyBodyEndDisabledAfterThoughtToken()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [], [11, 12], 100, [12]);
        var state = constraint.ComputeNext(constraint.Start(), 50);
        state = constraint.ComputeNext(state, 12);
        Assert.True(((State)state).InThinking);
        state = constraint.ComputeNext(constraint.ComputeNext(state, 11), 12);
        Assert.False(((State)state).InThinking);
    }

    [Fact]
    public void TestDoubleNewlineEmptyThoughtStillWorksWithEmptyBodyEnd()
    {
        var constraint = new ThinkingBudgetConstraint(null, 5, [10, 11], [11, 12], 100, [12]);
        var state = constraint.ComputeNext(constraint.ComputeNext(constraint.Start(), 10), 11);
        state = constraint.ComputeNext(constraint.ComputeNext(state, 11), 12);
        Assert.False(((State)state).InThinking);
    }
}
