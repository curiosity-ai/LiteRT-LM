// Port of runtime/components/constrained_decoding/litert_logit_mask_runner_test.cc (all cases). Like upstream, the graph
// tests opt out of the in-place host fast path (forceGraphOnHost) and run the mask graphs on LiteRT's CPU against
// host-memory buffers.
using LiteRT;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;
using Entry = LiteRT.LM.Components.ConstrainedDecoding.SparseLogitMask.Entry;
using LiteRtEnvironment = LiteRT.Environment;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class LiteRtLogitMaskRunnerTests : IDisposable
{
    private readonly LiteRtEnvironment _env = LiteRtEnvironment.Create();
    private readonly List<IDisposable> _owned = [];

    public void Dispose()
    {
        foreach (var d in _owned) d.Dispose();
    }

    private T Own<T>(T d) where T : IDisposable
    {
        _owned.Add(d);
        return d;
    }

    private LiteRtLogitMaskRunner CreateGraphRunner() =>
        Own(LiteRtLogitMaskRunner.Create(_env, HardwareAccelerator.Cpu, forceGraphOnHost: true));

    private TensorBuffer Logits(float[] data, params int[] dims)
    {
        var tb = Own(TensorBuffer.CreateManaged(_env, TensorBufferType.HostMemory, new RankedTensorType(ElementType.Float32, new Layout(dims)),
            data.Length * sizeof(float)));
        tb.Write<float>(data);
        return tb;
    }

    private TensorBuffer LogitsF16(float[] data, params int[] dims)
    {
        var tb = Own(TensorBuffer.CreateManaged(_env, TensorBufferType.HostMemory, new RankedTensorType(ElementType.Float16, new Layout(dims)),
            data.Length * 2));
        tb.Write<Half>([.. data.Select(v => (Half)v)]);
        return tb;
    }

    private static float[] F32(TensorBuffer tb) => tb.ToArray<float>();

    private static float[] F16(TensorBuffer tb) => [.. tb.ToArray<Half>().Select(h => (float)h)];

    private static void FloatEq(float expected, float actual) => LogitsVariant.ExpectFloatEq(expected, actual);

    private static void Banned(float value) => Assert.True(value < -1e8f, $"{value} is not banned");

    private static SparseLogitMask Sparse(params Entry[] entries) => new(entries);

    private static BitmapLogitMask Allowed(int vocabSize, params int[] tokens) => BitmapLogitMask.CreateFromAllowedTokens(vocabSize, tokens);

    private static CompositeLogitMask Composite(params LogitMask[] masks) => new(masks);

    [Fact]
    public void BitmapMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([1, 2, 3, 4, 5, 6, 7, 8], 1, 1, 8);
        runner.Apply(logits, Allowed(8, 2, 5));
        var result = F32(logits);
        Assert.Equal(8, result.Length);
        FloatEq(3, result[2]);
        FloatEq(6, result[5]);
        for (int i = 0; i < 8; i++)
            if (i != 2 && i != 5) Banned(result[i]);
    }

    [Fact]
    public void SparseMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([2, 4, 6, 8], 1, 1, 4);
        runner.Apply(logits, Sparse(new Entry(1, 0.5f, 0.0f), new Entry(3, 1.0f, -2.0f)));
        var result = F32(logits);
        FloatEq(2, result[0]);
        FloatEq(2, result[1]);
        FloatEq(6, result[2]);
        FloatEq(6, result[3]);
    }

    [Fact]
    public void CompositeMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([10, 10, 10, 10], 1, 1, 4);
        runner.Apply(logits, Composite(Allowed(4, 1, 2), Sparse(new Entry(1, 0.5f, 0.0f))));
        var result = F32(logits);
        Banned(result[0]);
        FloatEq(5, result[1]);
        FloatEq(10, result[2]);
        Banned(result[3]);
    }

    [Fact]
    public void SequenceMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([1, 2, 3, 4, 5, 6, 7, 8], 1, 2, 4);
        runner.ApplySequence(logits, [Allowed(4, 0, 1), Allowed(4, 2, 3)]);
        var result = F32(logits);
        FloatEq(1, result[0]);
        FloatEq(2, result[1]);
        Banned(result[2]);
        Banned(result[3]);
        Banned(result[4]);
        Banned(result[5]);
        FloatEq(7, result[6]);
        FloatEq(8, result[7]);
    }

    [Fact]
    public void BitmapMaskFP16()
    {
        var runner = CreateGraphRunner();
        // A negative logit must not overflow to -inf, a large positive one must not cancel with -65504.
        var logits = LogitsF16([-20, 2, 50000, 4], 1, 1, 4);
        runner.Apply(logits, Allowed(4, 1, 3));
        var result = F16(logits);
        Assert.True(float.IsFinite(result[0]));
        FloatEq(-65504, result[0]);
        FloatEq(2, result[1]);
        Assert.True(float.IsFinite(result[2]));
        FloatEq(-65504, result[2]);
        FloatEq(4, result[3]);
    }

    [Fact]
    public void GraphSignDependentSparseMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([4, -4, 4, -4], 1, 1, 4);
        runner.Apply(logits, Sparse(new Entry(0, 0.5f, SignDependentWeight: true), new Entry(1, 0.5f, SignDependentWeight: true),
            new Entry(2, 0.5f), new Entry(3, 0.5f)));
        var result = F32(logits);
        FloatEq(2, result[0]);
        FloatEq(-8, result[1]);
        FloatEq(2, result[2]);
        FloatEq(-2, result[3]);
    }

    [Fact]
    public void GraphSignDependentSparseMaskMatchesHostFP32()
    {
        var runner = CreateGraphRunner();
        float[] initial = [3, -3, 0, -0.5f, 7, -7];
        var logits = Logits(initial, 1, 1, 6);
        var mask = Sparse(new Entry(0, 0.25f, SignDependentWeight: true), new Entry(1, 0.25f, SignDependentWeight: true),
            new Entry(2, 2.0f, SignDependentWeight: true), new Entry(3, 2.0f, 1.5f, true), new Entry(4, 0.5f, -1.0f));
        var expected = (float[])initial.Clone();
        mask.Apply(expected);
        runner.Apply(logits, mask);
        var result = F32(logits);
        for (int i = 0; i < 6; i++) FloatEq(expected[i], result[i]);
    }

    [Fact]
    public void GraphSignAgnosticSparseMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([2, 4, 6, 8], 1, 1, 4);
        runner.Apply(logits, Sparse(new Entry(1, 0.5f, 0.0f), new Entry(3, 1.0f, -2.0f)));
        var result = F32(logits);
        FloatEq(2, result[0]);
        FloatEq(2, result[1]);
        FloatEq(6, result[2]);
        FloatEq(6, result[3]);
    }

    [Fact]
    public void GraphSignDependentSparseMaskFP16()
    {
        var runner = CreateGraphRunner();
        var logits = LogitsF16([4, -4, 2, -2], 1, 1, 4);
        runner.Apply(logits, Sparse(new Entry(0, 0.5f, SignDependentWeight: true), new Entry(1, 0.5f, SignDependentWeight: true)));
        var result = F16(logits);
        FloatEq(2, result[0]);
        FloatEq(-8, result[1]);
        FloatEq(2, result[2]);
        FloatEq(-2, result[3]);
    }

    [Fact]
    public void GraphSignDependentSequenceMaskFP32()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([4, -4, 6, -6], 1, 2, 2);
        // Only step 1 is sign dependent, so the weights have to be staged per step.
        runner.ApplySequence(logits, [Sparse(new Entry(1, 0.5f)), Sparse(new Entry(1, 0.5f, SignDependentWeight: true))]);
        var result = F32(logits);
        FloatEq(4, result[0]);
        FloatEq(-2, result[1]);
        FloatEq(6, result[2]);
        FloatEq(-12, result[3]);
    }

    // Differential tests against LogitMask.Apply.
    private (float[] Accelerated, float[] Host) RunDifferential(int vocabSize, float[] initial, LogitMask mask)
    {
        var runner = CreateGraphRunner();
        var logits = Logits(initial, 1, 1, vocabSize);
        runner.Apply(logits, mask);
        var host = (float[])initial.Clone();
        mask.Apply(host);
        return (F32(logits), host);
    }

    // The host bans with -inf, the graph with a bias: "banned" is compared as overwhelmingly negative.
    private static void ExpectMatchesHost((float[] Accelerated, float[] Host) result)
    {
        Assert.Equal(result.Host.Length, result.Accelerated.Length);
        for (int i = 0; i < result.Host.Length; i++)
        {
            if (result.Host[i] < -1e8f) Assert.True(result.Accelerated[i] < -1e8f, $"token {i} banned on the host but not by the runner");
            else Assert.True(Math.Abs(result.Accelerated[i] - result.Host[i]) <= 1e-3f, $"token {i}: {result.Accelerated[i]} vs {result.Host[i]}");
        }
    }

    [Fact]
    public void CompositeBitmapDisallowsPaddingBeyondVocab()
    {
        var result = RunDifferential(8, [1, 2, 3, 4, 5, 6, 7, 8], Composite(Allowed(4, 1, 2)));
        FloatEq(2, result.Accelerated[1]);
        FloatEq(3, result.Accelerated[2]);
        Banned(result.Accelerated[0]);
        Banned(result.Accelerated[3]);
        for (int i = 4; i < 8; i++) Banned(result.Accelerated[i]);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void StackedSparseMasksComposeLikeHost()
    {
        var result = RunDifferential(4, [1, 2, 3, 4], Composite(Sparse(new Entry(1, 2.0f, 1.0f)), Sparse(new Entry(1, 3.0f, 0.5f))));
        // (2.0 * 2.0 + 1.0) * 3.0 + 0.5 == 15.5
        Assert.True(Math.Abs(result.Accelerated[1] - 15.5f) <= 1e-3f);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void SparsePenaltyDoesNotResurrectBannedToken()
    {
        var result = RunDifferential(4, [1, 2, 3, 4], Composite(Allowed(4, 0, 2), Sparse(new Entry(1, 1.0f, 1e9f))));
        Banned(result.Accelerated[1]);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void SparseBiasMatchingSentinelIsStillApplied()
    {
        var result = RunDifferential(4, [1, 2, 3, 4], Composite(Sparse(new Entry(2, 1.0f, -1e9f)), Sparse(new Entry(2, 0.0f, 7.0f))));
        // (3.0 * 1.0 + -1e9) * 0.0 + 7.0 == 7.0
        Assert.True(Math.Abs(result.Accelerated[2] - 7.0f) <= 1e-3f);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void RepetitionPenaltyMaskMatchesHost()
    {
        var mask = new RepetitionPenaltyMask([new(0, 1.05f, 0.0f), new(1, 1.05f, -0.5f), new(3, 1.0f, -1.0f)]);
        var result = RunDifferential(4, [8, -4, 2, -1], mask);
        // Positive logits are divided by the penalty, negative ones multiplied.
        Assert.True(Math.Abs(result.Accelerated[0] - 8.0f / 1.05f) <= 1e-3f);
        Assert.True(Math.Abs(result.Accelerated[1] - (-4.0f * 1.05f - 0.5f)) <= 1e-3f);
        FloatEq(2, result.Accelerated[2]);
        Assert.True(Math.Abs(result.Accelerated[3] - -2.0f) <= 1e-3f);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void RepetitionPenaltyMaskComposesWithBitmap()
    {
        var composite = Composite(Allowed(4, 1, 2), new RepetitionPenaltyMask([new(1, 1.2f, -0.25f), new(3, 1.2f, 1e9f)]));
        var result = RunDifferential(4, [5, 6, 7, 8], composite);
        Banned(result.Accelerated[0]);
        Assert.True(Math.Abs(result.Accelerated[1] - (6.0f / 1.2f - 0.25f)) <= 1e-3f);
        FloatEq(7, result.Accelerated[2]);
        Banned(result.Accelerated[3]);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void ApplyBatchAppliesPerSequenceMasks()
    {
        var runner = CreateGraphRunner();
        float[] initial = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        var logits = Logits(initial, 3, 1, 4);
        // The middle sequence is unconstrained.
        runner.ApplyBatch(logits, [Allowed(4, 0), null, Allowed(4, 3)]);
        var result = F32(logits);
        Assert.Equal(12, result.Length);
        FloatEq(1, result[0]);
        Banned(result[1]);
        Banned(result[2]);
        Banned(result[3]);
        for (int i = 0; i < 4; i++) FloatEq(initial[4 + i], result[4 + i]);
        Banned(result[8]);
        FloatEq(12, result[11]);
    }

    [Fact]
    public void ReusedRunnerDoesNotLeakStaleMaskState()
    {
        var runner = CreateGraphRunner();
        runner.Apply(Logits([1, 2, 3, 4], 1, 1, 4), Allowed(4, 0));
        var second = Logits([1, 2, 3, 4], 1, 1, 4);
        runner.Apply(second, Allowed(4, 3));
        var result = F32(second);
        Banned(result[0]);
        FloatEq(4, result[3]);
    }

    [Fact]
    public void InPlaceAliasingMatchesHost()
    {
        var mask = Sparse(new Entry(0, 2.0f, 0.0f), new Entry(3, 1.0f, -1.5f), new Entry(7, 0.5f, 2.0f));
        ExpectMatchesHost(RunDifferential(8, [1, -2, 3, -4, 5, -6, 7, -8], mask));
    }

    [Fact]
    public void NestedCompositeMaskFallsBackToCpuMasking()
    {
        var runner = CreateGraphRunner();
        var outer = Composite(Composite(Allowed(4, 0)));
        var logits = Logits([1, 2, 3, 4], 1, 1, 4);
        runner.Apply(logits, outer);
        var result = F32(logits);
        FloatEq(1, result[0]);
        Banned(result[1]);
        Banned(result[2]);
        Banned(result[3]);
    }

    [Fact]
    public void InvalidLogitsRankOrTypeIsRejected()
    {
        var runner = CreateGraphRunner();
        var mask = Allowed(4, 0);
        // 2-D instead of [batch, seq_len, vocab_size].
        Assert.Throws<LiteRtLmException>(() => runner.Apply(Logits([1, 2, 3, 4], 1, 4), mask));
        // Sequence length > 1 passed to Apply (which expects seq_len == 1).
        Assert.Throws<LiteRtLmException>(() => runner.Apply(Logits([1, 2, 3, 4], 1, 2, 2), mask));
        // Unsupported element type (Int32).
        var int32 = Own(TensorBuffer.CreateManaged(_env, TensorBufferType.HostMemory,
            new RankedTensorType(ElementType.Int32, new Layout([1, 1, 4])), 16));
        Assert.Throws<LiteRtLmException>(() => runner.Apply(int32, mask));
    }

    [Fact]
    public void MismatchedMaskCountIsRejected()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([1, 2, 3, 4, 5, 6, 7, 8], 2, 1, 4);
        Assert.Throws<LiteRtLmException>(() => runner.ApplyBatch(logits, [Allowed(4, 0)])); // Only one for batch 2.
    }

    [Fact]
    public void CpuAcceleratorMasksHostMemoryInPlace()
    {
        float[] initial = [1, 2, 3, 4];
        var mask = Allowed(4, 2);
        var runner = Own(LiteRtLogitMaskRunner.Create(_env, HardwareAccelerator.Cpu));
        var logits = Logits(initial, 1, 1, 4);
        runner.Apply(logits, mask);
        // Host-memory logits are masked in place on a CPU accelerator.
        Assert.Equal(0, runner.NumCompiledGraphsForTesting);
        var result = F32(logits);
        FloatEq(3, result[2]);
        for (int i = 0; i < 4; i++)
            if (i != 2) Banned(result[i]);

        // Opting into the graphs masks the same host buffer identically.
        var graphRunner = CreateGraphRunner();
        var graphLogits = Logits(initial, 1, 1, 4);
        graphRunner.Apply(graphLogits, mask);
        Assert.Equal(1, graphRunner.NumCompiledGraphsForTesting);
        var graphResult = F32(graphLogits);
        FloatEq(3, graphResult[2]);
        for (int i = 0; i < 4; i++)
            if (i != 2) Banned(graphResult[i]);
    }

    [Fact]
    public void HostMemoryFastPathWithKNoneSupportsNestedComposites()
    {
        var runner = Own(LiteRtLogitMaskRunner.Create(_env, HardwareAccelerator.None));
        var outer = Composite(Composite(Allowed(4, 1, 2)), Sparse(new Entry(1, Bias: -0.5f)));
        var logits = Logits([1, 2, 3, 4], 1, 1, 4);
        runner.Apply(logits, outer);
        var result = F32(logits);
        Banned(result[0]);
        FloatEq(1.5f, result[1]);
        FloatEq(3, result[2]);
        Banned(result[3]);
    }

    [Fact]
    public void GraphRunnerHandlesVaryingShapesAndDtypes()
    {
        var runner = CreateGraphRunner();
        var f32 = Logits([1, 2, 3, 4], 1, 1, 4);
        runner.Apply(f32, Allowed(4, 0, 3));
        var res4 = F32(f32);
        FloatEq(1, res4[0]);
        Banned(res4[1]);
        Banned(res4[2]);
        FloatEq(4, res4[3]);

        // [1, 2, 3] Float16: recompiles the graphs for the new shape and element type.
        var f16 = LogitsF16([1, 2, 3, 4, 5, 6], 1, 2, 3);
        runner.ApplySequence(f16, [Allowed(3, 0), Allowed(3, 2)]);
        var res6 = F16(f16);
        FloatEq(1, res6[0]);
        Assert.True(res6[1] < -1000);
        Assert.True(res6[2] < -1000);
        Assert.True(res6[3] < -1000);
        Assert.True(res6[4] < -1000);
        FloatEq(6, res6[5]);
    }

    [Fact]
    public void ConsecutiveSparseMasksRestorePreviousTokens()
    {
        var runner = CreateGraphRunner();
        float[] initial = [2, 4, 6, 8];
        var first = Logits(initial, 1, 1, 4);
        runner.Apply(first, Sparse(new Entry(1, 0.5f, -1.0f)));
        FloatEq(1, F32(first)[1]); // 4.0 * 0.5 - 1.0

        var second = Logits(initial, 1, 1, 4);
        runner.Apply(second, Sparse(new Entry(2, 0.25f, 0.0f)));
        var result = F32(second);
        FloatEq(2, result[0]);
        FloatEq(4, result[1]); // Restored.
        FloatEq(1.5f, result[2]);
        FloatEq(8, result[3]);

        // A null mask leaves the logits alone and still clears the previous call.
        var third = Logits(initial, 1, 1, 4);
        runner.Apply(third, null);
        Assert.Equal(initial, F32(third));
    }

    [Fact]
    public void WideMaskFollowedByNarrowMaskRestoresSlice()
    {
        var runner = CreateGraphRunner();
        var initial = Enumerable.Range(0, 64).Select(i => i + 1.0f).ToArray();
        var first = Logits(initial, 1, 1, 64);
        // Far more than vocab_size / 8 tokens: the next reset takes the full-fill path.
        runner.Apply(first, Sparse([.. Enumerable.Range(0, 32).Select(i => new Entry(i, 0.5f, -1.0f))]));
        FloatEq(-0.5f, F32(first)[0]);

        var second = Logits(initial, 1, 1, 64);
        runner.Apply(second, Sparse(new Entry(63, 0.5f, 0.0f)));
        var result = F32(second);
        for (int i = 0; i < 63; i++) FloatEq(initial[i], result[i]);
        FloatEq(32, result[63]);
    }

    [Fact]
    public void BitmapMaskFollowedBySparseMaskRestoresSlice()
    {
        var runner = CreateGraphRunner();
        float[] initial = [1, 2, 3, 4, 5, 6, 7, 8];
        var first = Logits(initial, 1, 1, 8);
        runner.Apply(first, Allowed(8, 2, 5));
        Banned(F32(first)[0]);

        var second = Logits(initial, 1, 1, 8);
        runner.Apply(second, Sparse(new Entry(0, 2.0f, 0.0f)));
        var result = F32(second);
        // Previously banned tokens are allowed again; token 0 only carries the new weight.
        FloatEq(2, result[0]);
        for (int i = 1; i < 8; i++) FloatEq(initial[i], result[i]);
    }

    [Fact]
    public void WideBiasAndNarrowWeightAreBothRestored()
    {
        var runner = CreateGraphRunner();
        var initial = Enumerable.Range(0, 64).Select(i => i + 1.0f).ToArray();
        // Bans 62 of the 64 tokens (bias only) and scales one surviving token (weight only).
        var first = Logits(initial, 1, 1, 64);
        runner.Apply(first, Composite(Allowed(64, 0, 1), Sparse(new Entry(0, 2.0f))));
        var r1 = F32(first);
        FloatEq(2, r1[0]);
        FloatEq(2, r1[1]);
        Banned(r1[2]);

        var second = Logits(initial, 1, 1, 64);
        runner.Apply(second, Sparse(new Entry(63, 1.0f, -1.0f)));
        var r2 = F32(second);
        for (int i = 0; i < 63; i++) FloatEq(initial[i], r2[i]);
        FloatEq(63, r2[63]);
    }

    [Fact]
    public void WideBitmapRestoresWeightsFP16()
    {
        var runner = CreateGraphRunner();
        var initial = Enumerable.Range(0, 64).Select(i => i + 1.0f).ToArray();
        var first = LogitsF16(initial, 1, 1, 64);
        runner.Apply(first, Allowed(64, 0));
        var r1 = F16(first);
        FloatEq(1, r1[0]);
        Assert.True(r1[1] < -1000);

        var second = LogitsF16(initial, 1, 1, 64);
        runner.Apply(second, Sparse(new Entry(63, 0.5f)));
        var r2 = F16(second);
        // A leftover zero weight would flatten these to 0.0.
        for (int i = 0; i < 63; i++) FloatEq(initial[i], r2[i]);
        FloatEq(32, r2[63]);
    }

    [Fact]
    public void FullyDisallowedWordsMatchHost()
    {
        // Two words; the first entirely disallowed, the second only partly.
        var composite = Composite(Allowed(128, 100), Sparse(new Entry(5, 2.0f, 1.0f), new Entry(100, 0.5f)));
        var initial = Enumerable.Range(0, 128).Select(i => i + 1.0f).ToArray();
        var result = RunDifferential(128, initial, composite);
        Banned(result.Accelerated[5]);
        FloatEq(50.5f, result.Accelerated[100]);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void FullyDisallowedWordRestoresWeightsFP16()
    {
        var runner = CreateGraphRunner();
        var initial = Enumerable.Range(0, 128).Select(i => i + 1.0f).ToArray();
        var first = LogitsF16(initial, 1, 1, 128);
        runner.Apply(first, Allowed(128, 100));
        var r1 = F16(first);
        FloatEq(101, r1[100]);
        // Token 5 sits in the word that was banned in one sweep.
        FloatEq(-65504, r1[5]);

        var second = LogitsF16(initial, 1, 1, 128);
        runner.Apply(second, Sparse(new Entry(127, 0.5f)));
        var r2 = F16(second);
        for (int i = 0; i < 127; i++) FloatEq(initial[i], r2[i]);
        FloatEq(64, r2[127]);
    }

    [Fact]
    public void BitmapWithNegativeVocabDisallowsEverything()
    {
        var runner = CreateGraphRunner();
        var logits = Logits([1, 2, 3, 4, 5, 6, 7, 8], 1, 1, 8);
        runner.Apply(logits, BitmapLogitMask.CreateAllAllowed(-1));
        foreach (float v in F32(logits)) Banned(v);
    }

    [Fact]
    public void SignDependentMixedWithSignAgnosticMatchesHost()
    {
        var composite = Composite(Sparse(new Entry(0, 2.0f, SignDependentWeight: true), new Entry(3, 2.0f, SignDependentWeight: true)),
            Sparse(new Entry(1, 0.5f)));
        var result = RunDifferential(4, [4, -4, 3, -3], composite);
        Assert.True(Math.Abs(result.Accelerated[0] - 8.0f) <= 1e-3f);
        Assert.True(Math.Abs(result.Accelerated[1] - -2.0f) <= 1e-3f);
        FloatEq(3, result.Accelerated[2]);
        Assert.True(Math.Abs(result.Accelerated[3] - -1.5f) <= 1e-3f);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void AlternatingSignDependentVariantsMatchHost()
    {
        var runner = CreateGraphRunner();
        float[] initial = [4, -4, 3, -3];
        // Purely reciprocal (weight_neg derived on device), then mixed (weight_neg staged), then reciprocal again.
        var reciprocal = Sparse(new Entry(1, 2.0f, SignDependentWeight: true));
        var mixed = Sparse(new Entry(1, 2.0f, SignDependentWeight: true), new Entry(3, 0.5f));
        foreach (var mask in new LogitMask[] { reciprocal, mixed, reciprocal })
        {
            var logits = Logits(initial, 1, 1, 4);
            runner.Apply(logits, mask);
            var host = (float[])initial.Clone();
            mask.Apply(host);
            ExpectMatchesHost((F32(logits), host));
        }
    }

    [Fact]
    public void SignDependentWeightOnStagedBiasMatchesHost()
    {
        var composite = Composite(Sparse(new Entry(1, 1.0f, -2.0f)), Sparse(new Entry(1, 0.5f, SignDependentWeight: true)));
        var result = RunDifferential(4, [1, -4, 3, 4], composite);
        // (-4.0 - 2.0) / 0.5 == -12.0, not (-4.0 * 2.0) + (-2.0 * 0.5) == -9.0.
        Assert.True(Math.Abs(result.Accelerated[1] - -12.0f) <= 1e-3f);
        ExpectMatchesHost(result);
    }

    [Fact]
    public void SignDependentWeightOnFlippedSignMatchesHost()
    {
        var composite = Composite(Sparse(new Entry(1, -1.0f)), Sparse(new Entry(1, 0.5f, SignDependentWeight: true)));
        var result = RunDifferential(4, [1, -4, 3, 4], composite);
        // -4.0 * -1.0 == 4.0 is positive, so the host multiplies: 4.0 * 0.5 == 2.0.
        Assert.True(Math.Abs(result.Accelerated[1] - 2.0f) <= 1e-3f);
        ExpectMatchesHost(result);
    }
}
