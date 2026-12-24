// Port of the attention mask cases of runtime/executor/litert_compiled_model_executor_utils_test.cc:
// InitializeAttentionMask_*, FillAttentionMask_* (causal, bidirectional, vision bidirectional, sliding windows, the
// ring-buffer prefill / decode / verifier masks), InitializeAndFillAttentionMask_*, GetAttentionMaskParams_* and
// ShouldSkipGlobalCausalAttentionMask.
// Not ported: FillParallelDrafterAttentionMask_* (the port has no parallel drafter).
using Litert.Lm.Proto;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class AttentionMaskUtilsTests
{
    private static readonly float InitVal = -0.7f * float.MaxValue;

    private static TensorBuffer Mask(ElementType type, params int[] dims)
    {
        long n = 1;
        foreach (int d in dims) n *= d;
        int size = type switch { ElementType.Bool => 1, ElementType.Float16 => 2, _ => 4 };
        return TensorBuffer.CreateManaged(new RankedTensorType(type, new Layout(dims)), n * size);
    }

    private static bool[] Bools(TensorBuffer b) => [.. b.AsSpan<byte>().ToArray().Select(x => x != 0)];

    [Fact]
    public void InitializeAttentionMask_Float32()
    {
        using var mask = Mask(ElementType.Float32, 1, 1, 1, 128);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        Assert.All(mask.AsSpan<float>().ToArray(), v => Assert.Equal(InitVal, v));
        ExecutorUtils.InitializeAttentionMask(mask, isF16: true);
        Assert.All(mask.AsSpan<float>().ToArray(), v => Assert.Equal(-45824.0f, v));
    }

    [Fact]
    public void InitializeAttentionMask_Float16()
    {
        using var mask = Mask(ElementType.Float16, 1, 1, 1, 128);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: true);
        Assert.All(mask.AsSpan<Half>().ToArray(), v => Assert.Equal(-45824.0f, (float)v));
    }

    [Fact]
    public void InitializeAttentionMask_Bool()
    {
        using var mask = Mask(ElementType.Bool, 1, 1, 1, 128);
        mask.AsSpan<byte>().Fill(1);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        Assert.All(Bools(mask), Assert.False);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void FillAttentionMask_Float32(int batches)
    {
        // Mask shape: [batch, seq_len=4, 1, max_kv_len=10]; timesteps 5 and 6 fill [0, 5] and [10, 16].
        using var mask = Mask(ElementType.Float32, batches, 4, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, startTimestep: 5, steps: 2, AttentionMaskType.Causal);
        var m = mask.AsSpan<float>();
        for (int b = 0; b < batches; ++b)
            for (int i = 0; i < 40; ++i)
                Assert.True(m[b * 40 + i] == ((i <= 5 || (i >= 10 && i <= 16)) ? 0.0f : InitVal), $"at index {i}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void FillAttentionMask_Bool(int batches)
    {
        // Mask shape: [batch, seq_len=3, 1, max_kv_len=8]; timesteps 2..4 fill [0, 2], [8, 11], [16, 20].
        using var mask = Mask(ElementType.Bool, batches, 3, 1, 8);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, startTimestep: 2, steps: 3, AttentionMaskType.Causal);
        var m = Bools(mask);
        for (int b = 0; b < batches; ++b)
            for (int i = 0; i < 24; ++i)
                Assert.True(m[b * 24 + i] == (i <= 2 || (i >= 8 && i <= 11) || (i >= 16 && i <= 20)), $"at index {i}");
    }

    [Fact]
    public void InitializeAndFillAttentionMask_Float32()
    {
        using var mask = Mask(ElementType.Float32, 1, 4, 1, 10);
        // Pre-filled with unmasked values, to check that masked entries are reset.
        mask.AsSpan<float>().Fill(0.0f);
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: false, startTimestep: 5, steps: 2, AttentionMaskType.Causal);
        var m = mask.AsSpan<float>().ToArray();
        for (int i = 0; i < 40; ++i) Assert.True(m[i] == ((i <= 5 || (i >= 10 && i <= 16)) ? 0.0f : InitVal), $"at index {i}");
        // A narrower range with is_f16: stale unmasked entries are reset to -45824.
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: true, startTimestep: 2, steps: 1, AttentionMaskType.Causal);
        m = mask.AsSpan<float>().ToArray();
        for (int i = 0; i < 40; ++i) Assert.True(m[i] == (i <= 2 ? 0.0f : -45824.0f), $"at index {i}");
    }

    [Fact]
    public void InitializeAndFillAttentionMask_Float16()
    {
        using var mask = Mask(ElementType.Float16, 1, 4, 1, 10);
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: true, startTimestep: 5, steps: 2, AttentionMaskType.Causal);
        var m = mask.AsSpan<Half>().ToArray();
        for (int i = 0; i < 40; ++i) Assert.True((float)m[i] == ((i <= 5 || (i >= 10 && i <= 16)) ? 0.0f : -45824.0f), $"at index {i}");
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: true, startTimestep: 2, steps: 1, AttentionMaskType.Causal);
        m = mask.AsSpan<Half>().ToArray();
        for (int i = 0; i < 40; ++i) Assert.True((float)m[i] == (i <= 2 ? 0.0f : -45824.0f), $"at index {i}");
    }

    [Fact]
    public void InitializeAndFillAttentionMask_Bool()
    {
        using var mask = Mask(ElementType.Bool, 1, 3, 1, 8);
        mask.AsSpan<byte>().Fill(1);
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: false, startTimestep: 2, steps: 3, AttentionMaskType.Causal);
        var m = Bools(mask);
        for (int i = 0; i < 24; ++i) Assert.True(m[i] == (i <= 2 || (i >= 8 && i <= 11) || (i >= 16 && i <= 20)), $"at index {i}");
        ExecutorUtils.InitializeAndFillAttentionMask(mask, isF16: false, startTimestep: 1, steps: 1, AttentionMaskType.Causal);
        m = Bools(mask);
        for (int i = 0; i < 24; ++i) Assert.True(m[i] == (i <= 1), $"at index {i}");
    }

    [Fact]
    public void FillAttentionMask_Bidirectional()
    {
        using var mask = Mask(ElementType.Float32, 1, 7, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, 0, 7, AttentionMaskType.Bidirectional, [1, 2, 3, 4, 5, 6, 7]);
        var m = mask.AsSpan<float>();
        // All queries attend to [0, 6].
        for (int q = 0; q < 7; ++q)
            for (int k = 0; k < 10; ++k)
                if (k <= 6) Assert.True(m[q * 10 + k] == 0.0f, $"q={q}, k={k}");
                else Assert.True(m[q * 10 + k] < -1000.0f, $"q={q}, k={k}");
    }

    [Fact]
    public void FillAttentionMask_Bidirectional_SlidingWindow()
    {
        using var mask = Mask(ElementType.Float32, 1, 7, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, 0, 7, AttentionMaskType.Bidirectional, [1, 2, 3, 4, 5, 6, 7], slidingWindowSize: 2);
        var m = mask.AsSpan<float>();
        for (int q = 0; q < 7; ++q)
            for (int k = 0; k < 10; ++k)
                if (Math.Abs(q - k) < 2 && k <= 6) Assert.True(m[q * 10 + k] == 0.0f, $"q={q}, k={k}");
                else Assert.True(m[q * 10 + k] < -1000.0f, $"q={q}, k={k}");
    }

    /// <summary>The keys of each query row that attend (mask value 0), as an upper bound per row or a set.</summary>
    private static void AssertRows(TensorBuffer mask, int contextSize, Func<int, int, bool> expectedUnmasked, int rows)
    {
        var m = mask.AsSpan<float>();
        for (int q = 0; q < rows; ++q)
            for (int k = 0; k < contextSize; ++k)
                Assert.True((m[q * contextSize + k] == 0.0f) == expectedUnmasked(q, k), $"q={q}, k={k}");
    }

    [Fact]
    public void FillAttentionMask_VisionBidirectional()
    {
        using var mask = Mask(ElementType.Float32, 1, 8, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, 0, 8, AttentionMaskType.VisionBidirectional, [10, -1, -1, -3, -1, -1, 12, 13]);
        int[] lastKey = [0, 2, 2, 3, 5, 5, 6, 7];
        AssertRows(mask, 10, (q, k) => k <= lastKey[q], 8);
    }

    [Fact]
    public void FillAttentionMask_Causal_SlidingWindow()
    {
        using var mask = Mask(ElementType.Float32, 1, 3, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        // start_timestep = 2, steps = 3 (q = 2, 3, 4), sliding_window_size = 2: q attends to [q - 1, q].
        ExecutorUtils.FillAttentionMask(mask, 2, 3, AttentionMaskType.Causal, tokenIds: null, slidingWindowSize: 2);
        AssertRows(mask, 10, (row, k) => k >= row + 1 && k <= row + 2, 3);
        var m = mask.AsSpan<float>();
        for (int i = 0; i < 30; i++) Assert.True(m[i] == 0.0f || m[i] < -1000.0f);
    }

    [Fact]
    public void FillAttentionMask_VisionBidirectional_SlidingWindow()
    {
        using var mask = Mask(ElementType.Float32, 1, 8, 1, 10);
        ExecutorUtils.InitializeAttentionMask(mask, isF16: false);
        ExecutorUtils.FillAttentionMask(mask, 0, 8, AttentionMaskType.VisionBidirectional, [10, -1, -1, -3, -1, -1, 12, 13], slidingWindowSize: 2);
        (int First, int Last)[] expected = [(0, 0), (0, 2), (1, 2), (2, 3), (3, 5), (4, 5), (5, 6), (6, 7)];
        AssertRows(mask, 10, (q, k) => k >= expected[q].First && k <= expected[q].Last, 8);
    }

    [Fact]
    public void FillAttentionMask_VisionBidirectional_EmptyTokensFails()
    {
        using var mask = Mask(ElementType.Float32, 1, 2, 1, 10);
        var e = Assert.Throws<LiteRtLmException>(() =>
            ExecutorUtils.FillAttentionMask(mask, 5, 2, AttentionMaskType.VisionBidirectional, tokenIds: null));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void FillAttentionMask_RingBuffer_Prefill_Causal()
    {
        // Shape: [1, 1, chunk_len=4, S + chunk_len=12] where S = 8.
        using var mask = Mask(ElementType.Bool, 1, 1, 4, 12);
        ExecutorUtils.FillAttentionMask(mask, 0, 4, AttentionMaskType.Causal, tokenIds: null, slidingWindowSize: 8, RingBufferAttentionMaskMode.Prefill);
        var m = Bools(mask);
        // At start_timestep 0 the cache columns [0..7] are all masked; the chunk columns [8..11] are causal.
        for (int i = 0; i < 4; ++i)
        {
            for (int col = 0; col < 8; ++col) Assert.False(m[i * 12 + col], $"i={i}, cache col={col}");
            for (int j = 0; j < 4; ++j) Assert.True(m[i * 12 + 8 + j] == (j <= i), $"i={i}, chunk col={j}");
        }
    }

    [Fact]
    public void FillAttentionMask_RingBuffer_Prefill_VisionBidirectional()
    {
        // Shape: [1, 1, chunk_len=6, S + chunk_len=14] where S = 8. Token 0 is text, 1..3 vision, 4..5 text.
        using var mask = Mask(ElementType.Bool, 1, 1, 6, 14);
        ExecutorUtils.FillAttentionMask(mask, 0, 6, AttentionMaskType.VisionBidirectional, [10, -1, -1, -1, 11, 12], slidingWindowSize: 8,
            RingBufferAttentionMaskMode.Prefill);
        var m = Bools(mask);
        Assert.True(m[0 * 14 + 8 + 0]);
        Assert.False(m[0 * 14 + 8 + 1]);
        for (int row = 1; row <= 3; row++)
        {
            for (int j = 0; j <= 3; j++) Assert.True(m[row * 14 + 8 + j], $"row {row}, j={j}");
            Assert.False(m[row * 14 + 8 + 4]);
        }
        Assert.True(m[4 * 14 + 8 + 4]);
        Assert.False(m[4 * 14 + 8 + 5]);
    }

    [Fact]
    public void FillAttentionMask_RingBuffer_Decode()
    {
        // Decode mask shape: [1, 1, 1, S=8]; a decode step at timestep 3 with window 8.
        using var mask = Mask(ElementType.Bool, 1, 1, 1, 8);
        ExecutorUtils.FillAttentionMask(mask, 3, 1, AttentionMaskType.Causal, tokenIds: null, slidingWindowSize: 8, RingBufferAttentionMaskMode.Decode);
        var m = Bools(mask);
        // Slots 0..3 are attended, slots 4..7 are not written yet.
        for (int k = 0; k < 8; ++k) Assert.True(m[k] == (k <= 3), $"k={k}");
    }

    [Fact]
    public void FillAttentionMask_RingBuffer_Verifier()
    {
        // Verifier mask shape: [1, 1, steps=4, S=1028] with sliding_window_size = 1024.
        using var mask = Mask(ElementType.Bool, 1, 1, 4, 1028);
        ExecutorUtils.FillAttentionMask(mask, 0, 4, AttentionMaskType.Causal, tokenIds: null, slidingWindowSize: 1024, RingBufferAttentionMaskMode.Verify);
        var m = Bools(mask);
        for (int step = 0; step < 4; ++step)
            for (int col = 0; col < 1028; ++col)
                Assert.True(m[step * 1028 + col] == (col <= step), $"step={step}, col={col}");

        // After the ring wrapped, at start_timestep = 1500.
        ExecutorUtils.FillAttentionMask(mask, 1500, 4, AttentionMaskType.VisionBidirectional, tokenIds: null, slidingWindowSize: 1024,
            RingBufferAttentionMaskMode.Verify);
        m = Bools(mask);
        for (int step = 0; step < 4; ++step)
        {
            int queryStep = 1500 + step;
            for (int col = 0; col < 1028; ++col)
            {
                int diff = queryStep - col;
                int distance = ((diff % 1028) + 1028) % 1028;
                bool expected = distance <= 1023 && distance <= queryStep && distance <= 1028 - 4;
                Assert.True(m[step * 1028 + col] == expected, $"step={step}, col={col}");
            }
        }
    }

    [Fact]
    public void GetAttentionMaskParams_NullMetadata()
    {
        var p = ExecutorUtils.GetAttentionMaskParams(null);
        Assert.Equal(AttentionMaskType.Causal, p.GlobalType);
        Assert.Equal(AttentionMaskType.Causal, p.LocalType);
        Assert.Null(p.SlidingWindowSize);
    }

    [Fact]
    public void GetAttentionMaskParams_EmptyMetadata()
    {
        var p = ExecutorUtils.GetAttentionMaskParams(new ExecutorMetadata());
        Assert.Equal(AttentionMaskType.Causal, p.GlobalType);
        Assert.Equal(AttentionMaskType.Causal, p.LocalType);
        Assert.Null(p.SlidingWindowSize);
    }

    [Fact]
    public void GetAttentionMaskParams_WithSettings()
    {
        var metadata = new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata { AttentionMaskSettings = new AttentionMaskSettings() } };
        var s = metadata.LlmExecutorMetadata.AttentionMaskSettings;
        s.AttentionMaskType = AttentionMaskType.VisionBidirectional;
        s.LocalAttentionMaskType = AttentionMaskType.Bidirectional;
        s.SlidingWindowSize = 512;
        var p = ExecutorUtils.GetAttentionMaskParams(metadata);
        Assert.Equal(AttentionMaskType.VisionBidirectional, p.GlobalType);
        Assert.Equal(AttentionMaskType.Bidirectional, p.LocalType);
        Assert.Equal(512, p.SlidingWindowSize);
    }

    [Fact]
    public void GetAttentionMaskParams_LocalPolicyFallback()
    {
        var metadata = new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata { AttentionMaskSettings = new AttentionMaskSettings() } };
        metadata.LlmExecutorMetadata.AttentionMaskSettings.AttentionMaskType = AttentionMaskType.Bidirectional;
        var p = ExecutorUtils.GetAttentionMaskParams(metadata);
        Assert.Equal(AttentionMaskType.Bidirectional, p.GlobalType);
        Assert.Equal(AttentionMaskType.Bidirectional, p.LocalType);
        Assert.Null(p.SlidingWindowSize);
    }

    [Fact]
    public void ShouldSkipGlobalCausalAttentionMask()
    {
        using var boolHostMask = Mask(ElementType.Bool, 1, 1, 1, 128);
        using var floatHostMask = Mask(ElementType.Float32, 1, 1, 1, 128);
        var signatures = new ModelSignatures
        {
            InputTokens = "tokens", InputPositions = "input_pos", InputAttnMask = "mask", InputInt32Param = "param_tensor", OutputLogits = "logits",
        };
        var causal = new AttentionMaskParams { GlobalType = AttentionMaskType.Causal };

        // A pruned boolean mask on the GPU with single-buffer cache params is skipped.
        Assert.True(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, signatures, causal, boolHostMask));
        // The CPU never skips the host attention mask.
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Cpu, true, signatures, causal, boolHostMask));
        // Float masks are not pruned by Flash SDPA.
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, signatures, causal, floatHostMask));
        // A null mask buffer or a disabled single-buffer cache does not skip.
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, signatures, causal, null));
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, false, signatures, causal, boolHostMask));
        // Bidirectional and vision-bidirectional masks are not skipped.
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, signatures,
            new AttentionMaskParams { GlobalType = AttentionMaskType.Bidirectional }, boolHostMask));
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, signatures,
            new AttentionMaskParams { GlobalType = AttentionMaskType.VisionBidirectional }, boolHostMask));

        // With a local mask, only when it is a pruned boolean causal host mask too.
        var localMaskSignatures = signatures with { InputAttnMaskLocal = "local_mask" };
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, localMaskSignatures, causal, boolHostMask, null));
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, localMaskSignatures, causal, boolHostMask, floatHostMask));
        Assert.True(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, localMaskSignatures, causal, boolHostMask, boolHostMask));
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, localMaskSignatures,
            causal with { LocalType = AttentionMaskType.Bidirectional }, boolHostMask, boolHostMask));
        Assert.False(ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(Backend.Gpu, true, localMaskSignatures,
            causal with { LocalType = AttentionMaskType.VisionBidirectional }, boolHostMask, boolHostMask));
    }
}
