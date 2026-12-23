// Port of runtime/components/constrained_decoding/logit_mask_test.cc. The LogitMaskParamTest cases run with float and
// tflite::half (System.Half) logits, like upstream's kFloat / kHalf parameters.
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

/// <summary>The kFloat / kHalf parameter of the param tests: logits are given and read back as floats, and applied as
/// float or half.</summary>
internal static class LogitsVariant
{
    public static TheoryData<bool> Values => new() { false, true };

    /// <summary>Applies <paramref name="mask"/> to <paramref name="logits"/> as float (or, with
    /// <paramref name="half"/>, as half) logits and returns the result as floats.</summary>
    public static float[] Apply(LogitMask mask, float[] logits, bool half)
    {
        if (!half)
        {
            var f = (float[])logits.Clone();
            mask.Apply(f);
            return f;
        }
        var h = logits.Select(v => (Half)v).ToArray();
        mask.Apply(h);
        return [.. h.Select(v => (float)v)];
    }

    /// <summary>ExpectMaskedOut: -inf for float logits, tflite::half::min() for half logits.</summary>
    public static void ExpectMaskedOut(float value, bool half)
    {
        if (half) Assert.Equal((float)Half.MinValue, value);
        else Assert.True(float.IsNegativeInfinity(value), $"{value} is not -inf");
    }

    /// <summary>EXPECT_FLOAT_EQ (within 4 ULPs).</summary>
    public static void ExpectFloatEq(float expected, float actual)
    {
        int a = BitConverter.SingleToInt32Bits(expected), b = BitConverter.SingleToInt32Bits(actual);
        if (a < 0) a = int.MinValue - a;
        if (b < 0) b = int.MinValue - b;
        Assert.True(Math.Abs((long)a - b) <= 4, $"Expected {expected}, got {actual}");
    }
}

public sealed class BitmapLogitMaskTests
{
    [Fact]
    public void CreateAllAllowed()
    {
        const int vocabSize = 100;
        var mask = BitmapLogitMask.CreateAllAllowed(vocabSize);
        Assert.Equal(vocabSize, mask.VocabSize);
        Assert.Equal(MaskType.Bitmap, mask.Type);
        for (int i = 0; i < vocabSize; i++) Assert.True(mask.IsAllowed(i));
        Assert.False(mask.IsAllowed(-1));
        Assert.False(mask.IsAllowed(vocabSize));
        Assert.False(mask.IsAllowed(vocabSize + 10));
    }

    [Fact]
    public void CreateAllDisallowed()
    {
        const int vocabSize = 70;
        var mask = BitmapLogitMask.CreateAllDisallowed(vocabSize);
        Assert.Equal(vocabSize, mask.VocabSize);
        for (int i = 0; i < vocabSize; i++) Assert.False(mask.IsAllowed(i));
    }

    [Fact]
    public void CreateSingleAllowedToken()
    {
        const int vocabSize = 80;
        var mask = BitmapLogitMask.CreateSingleAllowedToken(vocabSize, 42);
        Assert.Equal(vocabSize, mask.VocabSize);
        for (int i = 0; i < vocabSize; i++) Assert.Equal(i == 42, mask.IsAllowed(i));
    }

    [Fact]
    public void CreateFromDisallowedTokens()
    {
        var mask = BitmapLogitMask.CreateFromDisallowedTokens(10, [1, 3, 7]);
        for (int i = 0; i < 10; i++) Assert.Equal(i is not (1 or 3 or 7), mask.IsAllowed(i));
    }

    [Fact]
    public void CreateFromAllowedTokens()
    {
        var mask = BitmapLogitMask.CreateFromAllowedTokens(10, [2, 5, 8]);
        for (int i = 0; i < 10; i++) Assert.Equal(i is 2 or 5 or 8, mask.IsAllowed(i));
    }

    [Fact]
    public void ConstructFromUint32Words()
    {
        // 32-bit words: word 0 has bit 1 set, word 1 has bit 2 set (token 34), word 2 has bit 3 set (token 67).
        uint[] wordsU32 = [0x00000002, 0x00000004, 0x00000008];
        var mask = new BitmapLogitMask(70, wordsU32.AsSpan());
        Assert.True(mask.IsAllowed(1));
        Assert.True(mask.IsAllowed(34));
        Assert.True(mask.IsAllowed(67));
        Assert.False(mask.IsAllowed(0));
        Assert.False(mask.IsAllowed(2));
        Assert.False(mask.IsAllowed(33));
        Assert.False(mask.IsAllowed(35));
    }

    /// <remarks>Port note: upstream's std::vector&lt;bool&gt; and absl::Span&lt;const bool&gt; constructors are one
    /// ReadOnlySpan&lt;bool&gt; constructor here; this case passes a List&lt;bool&gt;'s span.</remarks>
    [Fact]
    public void ConstructFromBoolVector()
    {
        List<bool> allowedMask = [true, false, true, false, true];
        var mask = new BitmapLogitMask(5, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(allowedMask));
        Assert.True(mask.IsAllowed(0));
        Assert.False(mask.IsAllowed(1));
        Assert.True(mask.IsAllowed(2));
        Assert.False(mask.IsAllowed(3));
        Assert.True(mask.IsAllowed(4));
    }

    [Fact]
    public void ConstructFromBoolSpan()
    {
        bool[] allowedArr = [false, true, true, false];
        var mask = new BitmapLogitMask(4, allowedArr.AsSpan());
        Assert.False(mask.IsAllowed(0));
        Assert.True(mask.IsAllowed(1));
        Assert.True(mask.IsAllowed(2));
        Assert.False(mask.IsAllowed(3));
    }
}

public sealed class SparseLogitMaskTests
{
    [Fact]
    public void MetadataAndTypes()
    {
        var mask = new SparseLogitMask([new(2, 0.5f, 1.0f), new(5, 1.2f, -0.5f)]);
        Assert.Equal(MaskType.Sparse, mask.Type);
        Assert.Equal(2, mask.Entries.Count);
        Assert.Equal(2, mask.Entries[0].TokenId);
        Assert.Equal(0.5f, mask.Entries[0].Weight);
        Assert.Equal(1.0f, mask.Entries[0].Bias);
    }

    [Fact]
    public void CreateBiasesAndWeights()
    {
        var biasMask = SparseLogitMask.CreateBiases([(1, 2.5f), (4, -1.0f)]);
        Assert.Equal(2, biasMask.Entries.Count);
        Assert.Equal(2.5f, biasMask.Entries[0].Bias);
        Assert.Equal(1.0f, biasMask.Entries[0].Weight);

        var weightMask = SparseLogitMask.CreateWeights([(0, 0.8f), (3, 1.5f)]);
        Assert.Equal(2, weightMask.Entries.Count);
        Assert.Equal(0.8f, weightMask.Entries[0].Weight);
        Assert.Equal(0.0f, weightMask.Entries[0].Bias);
    }
}

public sealed class CompositeLogitMaskTests
{
    [Fact]
    public void EmptyCompositeMaskIsNoOp()
    {
        var mask = new CompositeLogitMask();
        Assert.True(mask.IsEmpty);
        Assert.Equal(0, mask.Count);
        Assert.Equal(MaskType.Composite, mask.Type);
        float[] logits = [1.0f, 2.0f, 3.0f];
        mask.Apply(logits);
        Assert.Equal([1.0f, 2.0f, 3.0f], logits);
    }
}

public sealed class LogitMaskParamTests
{
    private static void Eq(float expected, float actual) => LogitsVariant.ExpectFloatEq(expected, actual);

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void BitmapApplyMasksDisallowedAndPadding(bool half)
    {
        var mask = BitmapLogitMask.CreateFromAllowedTokens(5, [1, 3]);
        // Logits span of size 7 (5 vocab + 2 padding).
        var logits = LogitsVariant.Apply(mask, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f], half);
        Eq(2.0f, logits[1]);
        Eq(4.0f, logits[3]);
        foreach (int i in new[] { 0, 2, 4, 5, 6 }) LogitsVariant.ExpectMaskedOut(logits[i], half);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void BitmapWithNegativeVocabDisallowsEverything(bool half)
    {
        var mask = BitmapLogitMask.CreateAllAllowed(-1);
        foreach (float logit in LogitsVariant.Apply(mask, [1.0f, 2.0f, 3.0f], half)) LogitsVariant.ExpectMaskedOut(logit, half);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void BitmapApplyMultiWordAllAllowedSkipped(bool half)
    {
        const int vocabSize = 130;
        var mask = BitmapLogitMask.CreateAllAllowed(vocabSize);
        var logits = LogitsVariant.Apply(mask, [.. Enumerable.Range(0, vocabSize).Select(i => (float)i)], half);
        for (int i = 0; i < vocabSize; i++) Eq(i, logits[i]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void SparseApplyWeightsAndBiases(bool half)
    {
        var mask = new SparseLogitMask([
            new(1, 2.0f, 0.5f), // 2.0 * 2.0 + 0.5 = 4.5
            new(3, 0.5f, -1.0f), // 4.0 * 0.5 - 1.0 = 1.0
            new(10, 1.0f, 1.0f), // Out of bounds, ignored
        ]);
        var logits = LogitsVariant.Apply(mask, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f], half);
        Eq(1.0f, logits[0]);
        Eq(4.5f, logits[1]);
        Eq(3.0f, logits[2]);
        Eq(1.0f, logits[3]);
        Eq(5.0f, logits[4]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void SparseApplySignDependentWeight(bool half)
    {
        // repetition_penalty = 2.0 -> weight = 0.5
        var mask = new SparseLogitMask([
            new(0, 0.5f, 0.0f, SignDependentWeight: true), // Positive: 4.0 * 0.5 = 2.0
            new(1, 0.5f, 0.0f, SignDependentWeight: true), // Negative: -4.0 / 0.5 = -8.0
        ]);
        var logits = LogitsVariant.Apply(mask, [4.0f, -4.0f], half);
        Eq(2.0f, logits[0]);
        Eq(-8.0f, logits[1]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void SparseApplyPreservesDisallowedTokens(bool half)
    {
        var mask = new SparseLogitMask([new(0, 2.0f, 10.0f), new(1, 0.5f, -1.0f)]);
        float minVal = half ? (float)Half.MinValue : float.NegativeInfinity;
        var logits = LogitsVariant.Apply(mask, [minVal, 4.0f], half);
        // Token 0 must remain -inf / min and NOT be resurrected or NaN.
        LogitsVariant.ExpectMaskedOut(logits[0], half);
        // Token 1 is modified: 4.0 * 0.5 - 1.0 = 1.0
        Eq(1.0f, logits[1]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void CompositeFusesBitmapMasksWithBitwiseAnd(bool half)
    {
        var composite = new CompositeLogitMask();
        composite.AddMask(BitmapLogitMask.CreateFromAllowedTokens(6, [0, 1, 2, 3]));
        composite.AddMask(BitmapLogitMask.CreateFromAllowedTokens(6, [2, 3, 4, 5]));
        Assert.Equal(2, composite.Count);
        var logits = LogitsVariant.Apply(composite, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f], half);
        // Only tokens 2 and 3 are allowed in BOTH masks.
        Eq(30.0f, logits[2]);
        Eq(40.0f, logits[3]);
        foreach (int i in new[] { 0, 1, 4, 5 }) LogitsVariant.ExpectMaskedOut(logits[i], half);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void CompositeChainsBitmapAndSparseMasks(bool half)
    {
        var composite = new CompositeLogitMask();
        // Hard constraint: allows tokens {1, 2, 3}.
        composite.AddMask(BitmapLogitMask.CreateFromAllowedTokens(5, [1, 2, 3]));
        // Soft constraint: applies weights and biases to tokens {0, 1, 2}.
        composite.AddMask(new SparseLogitMask([
            new(0, 2.0f, 100.0f), // Disallowed by hard
            new(1, 0.5f, 2.0f), // 10.0 * 0.5 + 2.0 = 7.0
            new(2, 1.0f, -5.0f), // 20.0 * 1.0 - 5.0 = 15.0
        ]));
        var logits = LogitsVariant.Apply(composite, [5.0f, 10.0f, 20.0f, 30.0f, 40.0f], half);
        // Token 0: disallowed, must NOT be altered by the soft bias.
        LogitsVariant.ExpectMaskedOut(logits[0], half);
        LogitsVariant.ExpectMaskedOut(logits[4], half);
        Eq(7.0f, logits[1]);
        Eq(15.0f, logits[2]);
        Eq(30.0f, logits[3]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void CompositeChainsMultipleSparseMasks(bool half)
    {
        var composite = new CompositeLogitMask();
        // Soft mask 1: add bias +2.0 to token 1; soft mask 2: multiply token 1 by 0.5.
        composite.AddMask(SparseLogitMask.CreateBiases([(1, 2.0f)]));
        composite.AddMask(SparseLogitMask.CreateWeights([(1, 0.5f)]));
        var logits = LogitsVariant.Apply(composite, [10.0f, 4.0f], half);
        Eq(10.0f, logits[0]);
        // (4.0 + 2.0) * 0.5 = 3.0
        Eq(3.0f, logits[1]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void NestedCompositeMaskWorks(bool half)
    {
        var inner = new CompositeLogitMask();
        inner.AddMask(BitmapLogitMask.CreateSingleAllowedToken(4, 2));
        var outer = new CompositeLogitMask();
        outer.AddMask(inner);
        var logits = LogitsVariant.Apply(outer, [1.0f, 2.0f, 3.0f, 4.0f], half);
        Eq(3.0f, logits[2]);
        foreach (int i in new[] { 0, 1, 3 }) LogitsVariant.ExpectMaskedOut(logits[i], half);
    }
}
