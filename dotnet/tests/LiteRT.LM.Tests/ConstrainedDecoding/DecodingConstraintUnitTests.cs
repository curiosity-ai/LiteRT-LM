// Ports of runtime/components/constrained_decoding/: suppress_tokens_config_test.cc, no_repeat_ngram_config_test.cc,
// repetition_penalty_config_test.cc and suppress_tokens_constraint_test.cc.
//
// Port note: the port's logit masks work on float logits only, so the tflite::half variants are not ported.
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class DecodingConstraintConfigTests
{
    [Fact]
    public void SuppressTokensConfigTest_RetainsValidValues()
    {
        var config = new SuppressTokensConfig([1, 2, 3]);
        Assert.True(config.Enabled);
        Assert.Equal(3, config.SuppressTokens.Count);
        Assert.Contains(1, config.SuppressTokens);
        Assert.Contains(2, config.SuppressTokens);
        Assert.Contains(3, config.SuppressTokens);
    }

    [Fact]
    public void SuppressTokensConfigTest_DefaultIsDisabled()
    {
        var config = SuppressTokensConfig.Default;
        Assert.False(config.Enabled);
        Assert.Empty(config.SuppressTokens);
    }

    [Fact]
    public void NoRepeatNgramConfigTest_RetainsValidValues()
    {
        var config = new NoRepeatNgramConfig(3, 10);
        Assert.Equal(3, config.NoRepeatNgramSize);
        Assert.Equal(10, config.WindowSize);
        Assert.True(config.Enabled);
    }

    [Fact]
    public void NoRepeatNgramConfigTest_WindowSizeLessThanNgramSize()
    {
        var config = new NoRepeatNgramConfig(5, 3);
        Assert.Equal(5, config.NoRepeatNgramSize);
        Assert.Equal(5, config.WindowSize);
        Assert.True(config.Enabled);
    }

    [Fact]
    public void NoRepeatNgramConfigTest_DefaultIsDisabled()
    {
        var config = NoRepeatNgramConfig.Default;
        Assert.Equal(0, config.NoRepeatNgramSize);
        Assert.Equal(0, config.WindowSize);
        Assert.False(config.Enabled);
    }

    [Fact]
    public void RepetitionPenaltyConfigTest_InitializesWithGivenValues()
    {
        var config = new RepetitionPenaltyConfig(1.2f, 0.5f, 0.1f, 10);
        Assert.Equal(1.2f, config.RepetitionPenalty);
        Assert.Equal(0.5f, config.PresencePenalty);
        Assert.Equal(0.1f, config.FrequencyPenalty);
        Assert.Equal(10, config.WindowSize);
        Assert.True(config.Enabled);
    }

    [Fact]
    public void RepetitionPenaltyConfigTest_ClampsRepetitionPenaltyAndWindowSize()
    {
        var config = new RepetitionPenaltyConfig(-1.0f, -0.5f, -0.1f, -10);
        Assert.Equal(1.0f, config.RepetitionPenalty);
        Assert.Equal(0, config.WindowSize);
        // Presence and frequency penalties are not clamped.
        Assert.Equal(-0.5f, config.PresencePenalty);
        Assert.Equal(-0.1f, config.FrequencyPenalty);
    }

    [Fact]
    public void RepetitionPenaltyConfigTest_DefaultConfigIsDisabled() => Assert.False(RepetitionPenaltyConfig.Default.Enabled);

    public static TheoryData<float, float, float, int> PenaltyCombinations()
    {
        var data = new TheoryData<float, float, float, int>();
        foreach (float r in new[] { 1.0f, 1.2f })
            foreach (float p in new[] { 0.0f, -0.5f })
                foreach (float f in new[] { 0.0f, 0.1f })
                    data.Add(r, p, f, 10);
        return data;
    }

    [Theory]
    [MemberData(nameof(PenaltyCombinations))]
    public void RepetitionPenaltyConfigEnabledTest_EvaluatesEnabledCorrectly(float repetitionPenalty, float presencePenalty,
        float frequencyPenalty, int windowSize)
    {
        var config = new RepetitionPenaltyConfig(repetitionPenalty, presencePenalty, frequencyPenalty, windowSize);
        Assert.Equal(repetitionPenalty > 1.0f || presencePenalty != 0.0f || frequencyPenalty != 0.0f, config.Enabled);
    }
}

public sealed class SuppressTokensConstraintTests
{
    [Fact]
    public void SuppressesTokensProperly()
    {
        const int vocabSize = 10;
        var constraint = new SuppressTokensConstraint(vocabSize, new SuppressTokensConfig([2, 5, 8]));
        Assert.Equal(vocabSize, constraint.VocabularySize);
        var state = constraint.Start();
        Assert.NotNull(state);
        Assert.False(constraint.IsEnded(state));
        var mask = Assert.IsType<BitmapLogitMask>(constraint.ComputeMask(state));
        var logits = Enumerable.Range(0, vocabSize).Select(i => 1.0f + 0.5f * i).ToArray();
        mask.Apply(logits);
        for (int i = 0; i < vocabSize; i++)
        {
            if (i is 2 or 5 or 8) Assert.True(float.IsNegativeInfinity(logits[i]));
            else Assert.Equal(1.0f + 0.5f * i, logits[i]);
        }
    }

    [Fact]
    public void HandlesDisabledConfig()
    {
        var constraint = new SuppressTokensConstraint(5, SuppressTokensConfig.Default);
        var mask = constraint.ComputeMask(constraint.Start())!;
        float[] logits = [2.0f, 1.2f, -1.2f, 0.5f, 0.0f];
        mask.Apply(logits);
        Assert.Equal([2.0f, 1.2f, -1.2f, 0.5f, 0.0f], logits);
    }

    [Fact]
    public void IgnoresOutOfRangeTokenIds()
    {
        var constraint = new SuppressTokensConstraint(5, new SuppressTokensConfig([-1, 10, 5, 2]));
        var mask = constraint.ComputeMask(constraint.Start())!;
        float[] logits = [2.0f, 1.2f, -1.2f, 0.5f, 0.0f];
        mask.Apply(logits);
        Assert.Equal(2.0f, logits[0]);
        Assert.Equal(1.2f, logits[1]);
        Assert.True(float.IsNegativeInfinity(logits[2]));
        Assert.Equal(0.5f, logits[3]);
        Assert.Equal(0.0f, logits[4]);
    }

    [Fact]
    public void ComputeNextValidatesTokens()
    {
        var constraint = new SuppressTokensConstraint(5, new SuppressTokensConfig([1]));
        var state = constraint.Start();
        Assert.NotNull(constraint.ComputeNext(state, 2));
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, -1)).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, 5)).Code);
    }
}

/// <summary>Port of repetition_penalty_constraint_test.cc (float logits).</summary>
public sealed class RepetitionPenaltyConstraintTests
{
    private static float[] Apply(RepetitionPenaltyConfig config, int vocabSize, int[] tokens, float[] logits)
    {
        var constraint = new RepetitionPenaltyConstraint(vocabSize, config);
        var state = constraint.Start();
        foreach (int t in tokens) state = constraint.ComputeNext(state, t);
        var mask = Assert.IsType<SparseLogitMask>(constraint.ComputeMask(state));
        mask.Apply(logits);
        return logits;
    }

    [Fact]
    public void AppliesMultiplicativePenalty()
    {
        var constraint = new RepetitionPenaltyConstraint(3, new RepetitionPenaltyConfig(1.2f, 0.0f, 0.0f, 0));
        Assert.Equal(3, constraint.VocabularySize);
        var state = constraint.Start();
        Assert.False(constraint.IsEnded(state));
        // Before seeing any tokens, the mask is a no-op.
        Assert.Empty(Assert.IsType<SparseLogitMask>(constraint.ComputeMask(state)).Entries);
        var logits = Apply(new RepetitionPenaltyConfig(1.2f, 0.0f, 0.0f, 0), 3, [1], [2.0f, 1.2f, 3.0f]);
        Assert.Equal(2.0f, logits[0]);
        Assert.Equal(3.0f, logits[2]);
        Assert.Equal(1.0f, logits[1], 1e-6f); // 1.2 / 1.2
    }

    [Fact]
    public void AppliesMultiplicativePenaltyToNegativeLogits()
    {
        var logits = Apply(new RepetitionPenaltyConfig(1.5f, 0.0f, 0.0f, 0), 2, [0], [-3.0f, -3.0f]);
        Assert.Equal(-4.5f, logits[0], 1e-6f);
        Assert.Equal(-3.0f, logits[1]);
    }

    [Fact]
    public void AppliesPresenceAndFrequencyPenalties()
    {
        var logits = Apply(new RepetitionPenaltyConfig(1.0f, 2.0f, 1.0f, 0), 3, [0, 1, 1], [10.0f, 10.0f, 10.0f]);
        Assert.Equal([7.0f, 6.0f, 10.0f], logits);
    }

    [Fact]
    public void AppliesMultiplicativeThenSubtractive() =>
        Assert.Equal(1.0f, Apply(new RepetitionPenaltyConfig(1.5f, 1.0f, 0.0f, 0), 1, [0], [3.0f])[0], 1e-6f);

    [Fact]
    public void HandlesNegativePresenceAndFrequencyPenalties() =>
        Assert.Equal(-6.0f, Apply(new RepetitionPenaltyConfig(3.0f, -1.0f, -2.0f, 0), 1, [0], [-3.0f])[0], 1e-6f);

    [Fact]
    public void ObservesSlidingWindowLength() =>
        Assert.Equal([10.0f, 9.0f, 9.0f], Apply(new RepetitionPenaltyConfig(1.0f, 0.0f, 1.0f, 2), 3, [0, 1, 2], [10.0f, 10.0f, 10.0f]));

    [Fact]
    public void PreservesDisallowedTokens()
    {
        var logits = Apply(new RepetitionPenaltyConfig(1.5f, 1.0f, 0.5f, 0), 2, [0, 1], [float.NegativeInfinity, -2.0f]);
        Assert.True(float.IsNegativeInfinity(logits[0]));
        Assert.Equal(-4.5f, logits[1], 1e-6f);
    }

    [Fact]
    public void HandlesDisabledConfig() =>
        Assert.Equal([2.0f, 1.2f, -1.2f], Apply(RepetitionPenaltyConfig.Default, 3, [1], [2.0f, 1.2f, -1.2f]));

    [Fact]
    public void ComputeNextValidatesTokens()
    {
        var constraint = new RepetitionPenaltyConstraint(5, new RepetitionPenaltyConfig(1.2f, 0.0f, 0.0f, 0));
        var state = constraint.Start();
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, -1)).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, 5)).Code);
    }
}

/// <summary>Port of no_repeat_ngram_constraint_test.cc (float logits). The hash-collision test and the
/// prefix_hash_collision_count checks are not ported: the port keys prefixes by their tokens, so there are no
/// collisions.</summary>
public sealed class NoRepeatNgramConstraintTests
{
    public static TheoryData<int, int> Params()
    {
        var data = new TheoryData<int, int>();
        foreach (int n in new[] { 1, 2, 3 })
            foreach (int w in new[] { 0, n, n + 1, n + 2 })
                data.Add(n, w);
        return data;
    }

    private static float[] Masked(IConstraint constraint, object state, int vocab, float fill)
    {
        var logits = new float[vocab];
        Array.Fill(logits, fill);
        constraint.ComputeMask(state)!.Apply(logits);
        return logits;
    }

    [Theory]
    [MemberData(nameof(Params))]
    public void BansSeenNgramsAccordingToWindowSize(int ngramSize, int windowSize)
    {
        const int vocabSize = 10;
        var constraint = new NoRepeatNgramConstraint(vocabSize, new NoRepeatNgramConfig(ngramSize, windowSize));
        Assert.Equal(vocabSize, constraint.VocabularySize);
        var state = constraint.Start();
        Assert.False(constraint.IsEnded(state));
        var prefix = Enumerable.Range(0, ngramSize - 1).ToArray();
        int target = ngramSize - 1, filler = ngramSize;
        foreach (int t in prefix) state = constraint.ComputeNext(state, t);
        state = constraint.ComputeNext(state, target);
        state = constraint.ComputeNext(state, filler);
        foreach (int t in prefix) state = constraint.ComputeNext(state, t);
        // The target is banned if the window can hold the prefix pattern twice.
        bool shouldBan = windowSize == 0 || (ngramSize == 1 && windowSize >= ngramSize + 1) ||
            (ngramSize > 1 && windowSize >= 2 * (ngramSize - 1) + 1 + 1);
        var logits = Enumerable.Range(0, vocabSize).Select(i => 1.0f + 0.5f * i).ToArray();
        constraint.ComputeMask(state)!.Apply(logits);
        if (shouldBan) Assert.True(float.IsNegativeInfinity(logits[target]));
        else Assert.Equal(1.0f + 0.5f * target, logits[target]);
        for (int i = 0; i < vocabSize; i++)
        {
            if (i == target) continue;
            if (ngramSize == 1 && i == filler) Assert.True(float.IsNegativeInfinity(logits[i]));
            else Assert.Equal(1.0f + 0.5f * i, logits[i]);
        }
    }

    [Theory]
    [MemberData(nameof(Params))]
    public void HandlesNotEnoughTokensGeneratedYet(int ngramSize, int windowSize)
    {
        const int vocabSize = 10;
        var constraint = new NoRepeatNgramConstraint(vocabSize, new NoRepeatNgramConfig(ngramSize, windowSize));
        var state = constraint.Start();
        for (int i = 0; i < ngramSize; i++)
        {
            state = constraint.ComputeNext(state, 0);
            var logits = Masked(constraint, state, vocabSize, 2.0f);
            for (int t = 0; t < vocabSize; t++)
            {
                if (i >= ngramSize - 1 && t == 0) Assert.True(float.IsNegativeInfinity(logits[t]));
                else Assert.Equal(2.0f, logits[t]);
            }
        }
    }

    [Fact]
    public void HandlesDisabledConfig()
    {
        var constraint = new NoRepeatNgramConstraint(3, new NoRepeatNgramConfig(0, 0));
        var state = constraint.Start();
        foreach (int t in new[] { 1, 2, 1 }) state = constraint.ComputeNext(state, t);
        float[] logits = [2.0f, 1.2f, -1.2f];
        constraint.ComputeMask(state)!.Apply(logits);
        Assert.Equal([2.0f, 1.2f, -1.2f], logits);
    }

    private static object Feed(IConstraint constraint, params int[] tokens)
    {
        var state = constraint.Start();
        foreach (int t in tokens) state = constraint.ComputeNext(state, t);
        return state;
    }

    [Fact]
    public void HandlesMultiplePrefixOccurrencesInWindow()
    {
        var constraint = new NoRepeatNgramConstraint(10, new NoRepeatNgramConfig(3, 6));
        var logits = Masked(constraint, Feed(constraint, 1, 2, 1, 2, 3, 1, 2), 10, 1.0f);
        // (1) is no longer banned because the first (1, 2) has left the window.
        Assert.Equal(1.0f, logits[1]);
        // (3) must be banned because it was seen after the second (1, 2), which is still in the window.
        Assert.True(float.IsNegativeInfinity(logits[3]));
    }

    [Fact]
    public void HandlesUnigramMultipleOccurrencesInWindow()
    {
        var constraint = new NoRepeatNgramConstraint(5, new NoRepeatNgramConfig(1, 3));
        var state = Feed(constraint, 0, 1, 1);
        void Expect(params bool[] banned)
        {
            var logits = Masked(constraint, state, 5, 1.0f);
            for (int i = 0; i < banned.Length; i++)
            {
                if (banned[i]) Assert.True(float.IsNegativeInfinity(logits[i]), $"token {i}");
                else Assert.Equal(1.0f, logits[i]);
            }
        }
        Expect(true, true, false);
        state = constraint.ComputeNext(state, 2); // [1, 1, 2]
        Expect(false, true, true);
        state = constraint.ComputeNext(state, 0); // [1, 2, 0]
        Expect(true, true, true);
        state = constraint.ComputeNext(state, 0); // [2, 0, 0]
        Expect(true, false, true);
    }

    [Fact]
    public void ComputeNextValidatesTokens()
    {
        var constraint = new NoRepeatNgramConstraint(5, new NoRepeatNgramConfig(2, 0));
        var state = constraint.Start();
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, -1)).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => constraint.ComputeNext(state, 5)).Code);
    }

    [Fact]
    public void ConcurrentCallsAreThreadSafe()
    {
        var constraint = new NoRepeatNgramConstraint(10, new NoRepeatNgramConfig(3, 6));
        Parallel.For(0, 8, _ =>
        {
            for (int iter = 0; iter < 100; iter++)
            {
                var logits = Masked(constraint, Feed(constraint, 1, 2, 1, 2, 3, 1, 2), 10, 1.0f);
                Assert.Equal(1.0f, logits[1]);
                Assert.True(float.IsNegativeInfinity(logits[3]));
            }
        });
    }
}
