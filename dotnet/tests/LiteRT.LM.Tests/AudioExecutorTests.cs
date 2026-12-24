// Port of runtime/executor/audio_litert_compiled_model_executor_test.cc (the tests that apply to the CPU-only port).
//
// Not ported:
//   CreateWithSharedResourcesKeepsResourcesAliveUntilDestroyed, CreateWithNullSharedResourcesFails: ModelResources
//     sharing (shared_ptr lifetime) has no C# equivalent.
//   CreateNpuExecutorTest: NPU backend. CreateExecutorGpuOptionConfigurationPaths: GPU backend.
//   EncodeWithRunOptions: run options are not ported.
//   ShouldShareProducerBufferDecisionLogic: buffer sharing between device and host buffers does not exist on CPU.
//   ProfilingCollectsAudioStats, BenchmarkEncode's timing output: profiling / latency stats are not ported (the
//     BenchmarkEncode smoke checks are ported).
using System.Runtime.InteropServices;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class AudioExecutorTests
{
    private static string AudioModelPath => TestData.Runtime("dummy_audio_only.litertlm");
    private static string AudioStreamingModelPath => TestData.Runtime("dummy_audio_streaming.litertlm");
    private static string AudioNoMaskModelPath => TestData.Runtime("dummy_audio_no_mask.litertlm");
    // Audio encoder with runtime-BMM LoRA inputs; see testdata/generate_dummy_audio_lora.py.
    private static string AudioLoRAModelPath => TestData.Runtime("dummy_audio_lora.litertlm");

    // End channel in `lora_param_tensor` of AudioLoRAModelPath: its LoRA inputs are [1, 32, 1, 2048] and
    // [1, 32, 1, 512] with rank 32, so the largest non-rank extent is 2048.
    private const int LoRAModelParamEnd = 2048;
    private const int NoMaskEmbeddingDimensions = 5;
    private const int SpectrogramFrequencySlots = 8;
    private const int SpectrogramSequenceLength = 10;
    private const int EmbeddingSequenceLength = 5;
    private const int EmbeddingDimensions = 6;

    // ---- Helpers ----

    private static AudioLiteRtCompiledModelExecutor CreateAudioExecutor(string modelPath, Backend backend = Backend.Cpu,
        bool audioBufferingEnabled = false, Backend? adapterBackend = null) =>
        AudioLiteRtCompiledModelExecutor.Create(
            new AudioExecutorSettings { Backend = backend, AdapterBackend = adapterBackend ?? backend, AudioBufferingEnabled = audioBufferingEnabled },
            LiteRT.Environment.Create(), modelPath);

    /// <summary>Like std::array&lt;float, N&gt; with fewer initializers: the rest are zero.</summary>
    private static float[] Arr(int n, params float[] values)
    {
        Assert.True(values.Length <= n);
        var a = new float[n];
        values.CopyTo(a, 0);
        return a;
    }

    private static TensorBuffer CreateTensorBuffer<T>(ReadOnlySpan<T> data, ElementType type, int[] dims) where T : unmanaged
    {
        var b = TensorBuffer.CreateManaged(new RankedTensorType(type, new Layout(dims)), data.Length * Marshal.SizeOf<T>());
        data.CopyTo(b.AsSpan<T>());
        return b;
    }

    private static TensorBuffer Spectrogram(float[] data, int frames, int bins = SpectrogramFrequencySlots) =>
        CreateTensorBuffer<float>(data, ElementType.Float32, [1, frames, bins]);

    private static TensorBuffer BoolMask(params bool[] mask) =>
        CreateTensorBuffer<byte>(mask.Select(m => m ? (byte)1 : (byte)0).ToArray(), ElementType.Bool, [1, mask.Length]);

    private static TensorBuffer UInt8Mask(byte[] mask, int[] dims) => CreateTensorBuffer<byte>(mask, ElementType.UInt8, dims);

    private static float[] Ones(int frames, float value = 1.0f) => Enumerable.Repeat(value, frames * SpectrogramFrequencySlots).ToArray();

    private static float[] GetDataAsFloats(TensorBuffer b) => b.AsSpan<float>()[..(int)b.TensorType.Layout.NumElements].ToArray();

    private static byte[] GetDataAsBytes(TensorBuffer b) => b.AsBytes()[..(int)b.TensorType.Layout.NumElements].ToArray();

    private static float[] GetProjectedEmbeddings(ExecutorAudioData data) => GetDataAsFloats(data.ProjectedAudioEmbeddings!);

    // The dummy streaming model (chunk_size = 10, overlap = 3, stride = 7, shrinking factor = 2) emits output token k
    // with mask segment_mask[2 * k]. Valid tokens are projected to StreamingValidFrame, and masked tokens to zeros.
    private static readonly float[] StreamingValidFrame = [1f, 3f, 6f, 10f, 15f, 15f];

    private static float[] ExpectedStreamingEmbeddings(int numMaskedTokens, int numTokens)
    {
        var expected = new List<float>(numTokens * EmbeddingDimensions);
        expected.AddRange(new float[numMaskedTokens * EmbeddingDimensions]);
        for (int i = numMaskedTokens; i < numTokens; i++) expected.AddRange(StreamingValidFrame);
        return [.. expected];
    }

    /// <summary>Encodes `numFrames` all-ones spectrogram frames and returns the valid projected audio embeddings.</summary>
    private static float[] EncodeOnesAndGetEmbeddings(AudioLiteRtCompiledModelExecutor executor, int numFrames)
    {
        var data = executor.Encode(Spectrogram(Ones(numFrames), numFrames));
        return GetProjectedEmbeddings(data)[..(data.ValidTokens * EmbeddingDimensions)];
    }

    private static string TempPath(string name) =>
        Path.Combine(Path.GetTempPath(), $"litert_lm_audio_tests_{System.Environment.ProcessId}_{Guid.NewGuid():N}_{name}");

    private static int IndexOf(byte[] haystack, byte[] needle)
    {
        var idx = haystack.AsSpan().IndexOf(needle);
        return idx;
    }

    /// <summary>Writes a copy of the streaming model whose signature input "prev_key_0" (length 10) is renamed in
    /// place to "prev_mask" (length 9 + 1 trailing null byte).</summary>
    private static string WriteStreamingModelWithPrevMaskInput(string name)
    {
        byte[] bytes = File.ReadAllBytes(AudioStreamingModelPath);
        byte[] from = [0x0a, 0, 0, 0, .. "prev_key_0"u8];
        byte[] to = [0x09, 0, 0, 0, .. "prev_mask"u8, 0];
        int pos = IndexOf(bytes, from);
        Assert.True(pos >= 0, "Expected prev_key_0 input not found in streaming test model.");
        to.CopyTo(bytes, pos);
        string path = TempPath(name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    // Name of the audio LoRA input that test model inputs are renamed to.
    private const string TestAudioLoRAInputName = "key_w_prime_left0";

    private static byte[] FlatBufferStringLength(int length) => BitConverter.GetBytes((uint)length);

    /// <summary>Writes a copy of `srcModelPath` whose encoder input `inputName` is renamed to TestAudioLoRAInputName.
    /// The new name doesn't fit in the signature entry's name string, so the signature entry is pointed at the
    /// (longer) tensor name string "serving_default_&lt;input_name&gt;:0", and both are renamed by overwriting the
    /// tensor name string.</summary>
    private static string WriteModelWithLoRAInput(string srcModelPath, string inputName, string name)
    {
        byte[] bytes = File.ReadAllBytes(srcModelPath);
        byte[] fromSigEntry = [.. FlatBufferStringLength(4), .. FlatBufferStringLength(inputName.Length), .. System.Text.Encoding.ASCII.GetBytes(inputName)];
        string tensorName = $"serving_default_{inputName}:0";
        byte[] fromTensorName = [.. FlatBufferStringLength(tensorName.Length), .. System.Text.Encoding.ASCII.GetBytes(tensorName)];
        int sigPos = IndexOf(bytes, fromSigEntry);
        int tensorPos = IndexOf(bytes, fromTensorName);
        Assert.False(sigPos < 0 || tensorPos < 0 || tensorPos <= sigPos || tensorName.Length < TestAudioLoRAInputName.Length,
            "Unexpected test model layout.");
        // The signature entry starts with the offset of its name string, relative to the offset field itself.
        FlatBufferStringLength(tensorPos - sigPos).CopyTo(bytes, sigPos);
        var toTensorName = new byte[fromTensorName.Length];
        byte[] prefix = [.. FlatBufferStringLength(TestAudioLoRAInputName.Length), .. System.Text.Encoding.ASCII.GetBytes(TestAudioLoRAInputName)];
        prefix.CopyTo(toTensorName, 0);
        toTensorName.CopyTo(bytes, tensorPos);
        string path = TempPath(name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    /// <summary>The features AudioLoRAModelPath computes for all-ones frames: the fixed projection plus
    /// `loraDelta`. A wrong `lora_param_tensor` adds 1000.</summary>
    private static float[] ExpectedLoRAModelFeatures(float loraDelta)
    {
        var expected = new List<float>();
        for (int token = 0; token < EmbeddingSequenceLength; token++)
            for (int dim = 0; dim < NoMaskEmbeddingDimensions; dim++)
                expected.Add(60.0f + 1.6f * dim + loraDelta);
        return [.. expected];
    }

    private static float[] EncodeOnesWithLoRAModel(AudioLiteRtCompiledModelExecutor executor) =>
        GetProjectedEmbeddings(executor.Encode(Spectrogram(Ones(SpectrogramSequenceLength), SpectrogramSequenceLength)));

    private static void AssertNear(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"index {i}: expected {expected[i]}, actual {actual[i]}");
    }

    private static Span<float> AsFloats(byte[] bytes) => MemoryMarshal.Cast<byte, float>(bytes.AsSpan());

    // ---- Tests ----

    [Fact]
    public void CreateExecutorTest()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
    }

    private static readonly float[] SpecFitWithoutMask =
    [
        0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0,
        0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0,
        1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
        0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1,
    ];

    // 79 initializers of a std::array<float, 80>: the last value is 0.
    private static readonly float[] SpecFitWithMask = Arr(SpectrogramSequenceLength * SpectrogramFrequencySlots,
        1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1,
        1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1,
        1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0,
        1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0,
        1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0);

    private static readonly float[] Spec13Frames =
    [
        1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1,
        1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0,
        1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1,
        1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1,
        0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0,
        0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1,
        0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1,
    ];

    private static readonly bool[] PartialMask10 = [true, true, true, true, true, true, false, false, false, false];

    [Fact]
    public void EncodeTest_WithoutMaskFitSequenceLength()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        Assert.Equal(80, SpecFitWithoutMask.Length);
        var data = executor.Encode(Spectrogram(SpecFitWithoutMask, SpectrogramSequenceLength));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, EmbeddingSequenceLength, EmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        var projectedData = GetDataAsFloats(projected);
        Assert.Equal(EmbeddingSequenceLength * EmbeddingDimensions, projectedData.Length);
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 0, 1, 2, 4, 4, 4, 1, 2, 3, 5, 5, 5, 0, 1, 2, 4, 4, 4], projectedData);
        Assert.Equal(EmbeddingSequenceLength, data.ValidTokens);

        var audio = data.AudioEmbeddings!;
        Assert.Equal([1, EmbeddingSequenceLength, 4], audio.TensorType.Layout.Dimensions);
        Assert.Equal([0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 2, 1, 1, 1, 2, 0, 1, 1, 2], GetDataAsFloats(audio));
    }

    [Fact]
    public void EncodeTest_WithMaskFitSequenceLength()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        var data = executor.Encode(Spectrogram(SpecFitWithMask, SpectrogramSequenceLength), BoolMask(PartialMask10));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, 3, EmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        var projectedData = GetDataAsFloats(projected);
        Assert.Equal(3 * EmbeddingDimensions, projectedData.Length);
        Assert.Equal([1, 2, 4, 6, 6, 6, 1, 3, 6, 9, 9, 9, 1, 3, 5, 8, 8, 8], projectedData);
        Assert.Equal(3, data.ValidTokens);

        var audio = data.AudioEmbeddings!;
        Assert.Equal([1, 3, 4], audio.TensorType.Layout.Dimensions);
        Assert.Equal([1, 1, 2, 2, 1, 2, 3, 3, 1, 2, 2, 3], GetDataAsFloats(audio));
    }

    [Fact]
    public void EncodeTest_WithoutMaskLongerThanSequenceLength()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        Assert.Equal(13 * SpectrogramFrequencySlots, Spec13Frames.Length);
        var data = executor.Encode(Spectrogram(Spec13Frames, 13));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, 7, EmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        var projectedData = GetDataAsFloats(projected);
        Assert.Equal(7 * EmbeddingDimensions, projectedData.Length);
        Assert.Equal(
            [1, 2, 4, 6, 6, 6, 1, 3, 6, 9, 9, 9, 1, 3, 5, 8, 8, 8, 1, 2, 4, 7, 7, 7, 1, 3, 6, 9, 9, 9,
             0, 1, 2, 3, 3, 3, 0, 1, 2, 3, 3, 3], projectedData);
        Assert.Equal(7, data.ValidTokens);
    }

    [Fact]
    public void EncodeTest_WithMaskLongerThanSequenceLength()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        var mask = BoolMask(true, true, true, true, true, true, true, true, true, true, true, false, false);
        var data = executor.Encode(Spectrogram(Spec13Frames, 13), mask);
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, 6, EmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        var projectedData = GetDataAsFloats(projected);
        Assert.Equal(6 * EmbeddingDimensions, projectedData.Length);
        Assert.Equal(
            [1, 2, 4, 6, 6, 6, 1, 3, 6, 9, 9, 9, 1, 3, 5, 8, 8, 8, 1, 2, 4, 7, 7, 7, 1, 3, 6, 9, 9, 9, 0, 1, 2, 3, 3, 3],
            projectedData);
        Assert.Equal(6, data.ValidTokens);
    }

    [Fact]
    public void EncodeTest_NoMaskModel_WithoutMask()
    {
        using var executor = CreateAudioExecutor(AudioNoMaskModelPath);
        var data = executor.Encode(Spectrogram(SpecFitWithoutMask, SpectrogramSequenceLength));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, EmbeddingSequenceLength, NoMaskEmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        Assert.Equal(EmbeddingSequenceLength * NoMaskEmbeddingDimensions, GetDataAsFloats(projected).Length);
        Assert.Equal(EmbeddingSequenceLength, data.ValidTokens);
    }

    [Fact]
    public void EncodeTest_NoMaskModel_WithMask()
    {
        using var executor = CreateAudioExecutor(AudioNoMaskModelPath);
        var data = executor.Encode(Spectrogram(SpecFitWithMask, SpectrogramSequenceLength), BoolMask(PartialMask10));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, 3, NoMaskEmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        Assert.Equal(3 * NoMaskEmbeddingDimensions, GetDataAsFloats(projected).Length);
        Assert.Equal(3, data.ValidTokens);
    }

    [Fact]
    public void EncodeTest_Streaming_LargeInput()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        // Input size 24, left padded with 3 masked zero frames for the first chunk of the stream -> 27 frames.
        // chunk_size = 10, overlap = 3, stride = 7. Buffering is disabled, so the trailing frames are flushed.
        // 4 chunks: [0, 10), [7, 17), [14, 24), [21, 27). Total output tokens: 3 * (10 / 2) + 6 / 2 = 18.
        const int InputSequenceLength = 24;
        const int ExpectedOutputTokens = 18;
        // Tokens 0 and 1 of the first chunk start with padding frames 0 and 2, so they are masked.
        const int ExpectedMaskedTokens = 2;
        var data = executor.Encode(Spectrogram(Ones(InputSequenceLength), InputSequenceLength));
        var projected = data.ProjectedAudioEmbeddings!;
        Assert.Equal([1, ExpectedOutputTokens, EmbeddingDimensions], projected.TensorType.Layout.Dimensions);
        var projectedData = GetDataAsFloats(projected);
        Assert.Equal(ExpectedOutputTokens * EmbeddingDimensions, projectedData.Length);
        Assert.Equal(ExpectedStreamingEmbeddings(ExpectedMaskedTokens, ExpectedOutputTokens), projectedData);
        Assert.Equal(ExpectedOutputTokens, data.ValidTokens);
    }

    [Fact]
    public void FlushTest_NoBuffering()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        Assert.Equal(0, executor.Flush().ValidTokens);
    }

    [Fact]
    public void FlushTest_WithBuffering_PartialWindow()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        // 5 frames < window size 10 -> buffered unpadded, 0 tokens.
        Assert.Equal(0, executor.Encode(Spectrogram(Ones(5), 5)).ValidTokens);
        // Flush pads the 5 buffered frames with 3 masked zero frames -> 8 frames, a single chunk [0, 8) -> 4 tokens.
        Assert.Equal(4, executor.Flush().ValidTokens);
    }

    [Fact]
    public void FlushTest_WithBuffering_MultiChunk()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        // 5 frames < window size 10 -> buffered unpadded, 0 tokens.
        Assert.Equal(0, executor.Encode(Spectrogram(Ones(5), 5)).ValidTokens);
        // 5 buffered + 8 new frames, left padded with 3 masked zero frames -> 16 frames. Only the full chunk [0, 10) is
        // encoded -> 5 tokens; frames [7, 16) are buffered.
        Assert.Equal(5, executor.Encode(Spectrogram(Ones(8), 8)).ValidTokens);
        // Flush encodes the 9 buffered frames without padding again: a single chunk [0, 9) -> ceil(9 / 2) = 5 tokens.
        Assert.Equal(5, executor.Flush().ValidTokens);
    }

    [Fact]
    public void EncodeTest_Streaming_PartialTailFlushPreservesAllValidTokens()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        // Input size 9, left padded with 3 masked zero frames -> 12 frames. Chunk 0: [0, 10) -> 5 tokens (2 masked,
        // 3 valid). Chunk 1 (flush): [7, 12) -> chunk_len = 5. The model's output mask marks 3 valid tokens, which
        // exceeds CeilIntDiv(5 - 3, 1) = 2. All 3 tail tokens must be copied.
        const int InputSequenceLength = 9;
        const int ExpectedOutputTokens = 8;
        const int ExpectedMaskedTokens = 2;
        var data = executor.Encode(Spectrogram(Ones(InputSequenceLength), InputSequenceLength));
        Assert.Equal(ExpectedOutputTokens, data.ValidTokens);
        Assert.Equal(ExpectedStreamingEmbeddings(ExpectedMaskedTokens, ExpectedOutputTokens), GetProjectedEmbeddings(data));
    }

    [Fact]
    public void FlushTest_WithBuffering_PartialTailPreservesAllValidTokens()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        // 16 frames >= window_size 10, left-padded with 3 zeros -> 19 frames. Encode processes [0, 10) and [7, 17)
        // (10 tokens) and buffers the trailing 5 frames [14, 19) (3 overlap + 2 new).
        Assert.Equal(10, executor.Encode(Spectrogram(Ones(16), 16)).ValidTokens);
        // Flush encodes the 5 buffered frames -> model output mask yields 3 valid tokens even though
        // CeilIntDiv(5 - 3, 1) = 2.
        var flush = executor.Flush();
        Assert.Equal(3, flush.ValidTokens);
        Assert.Equal(ExpectedStreamingEmbeddings(0, 3), GetProjectedEmbeddings(flush));
    }

    [Fact]
    public void ContextManagement_StaticEncoder_NotSupported()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        Assert.Equal(StatusCode.Unimplemented, Assert.ThrowsAny<LiteRtLmException>(() => executor.CreateNewContext()).Code);
        Assert.Equal(StatusCode.Unimplemented, Assert.ThrowsAny<LiteRtLmException>(() => executor.CloneContext()).Code);
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_CreateCloneRestore()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        Assert.NotNull(executor.CreateNewContext());
        executor.Encode(Spectrogram(Ones(10), 10));
        var cloned = executor.CloneContext();
        Assert.NotNull(cloned);

        var chunk2 = Spectrogram(Ones(10, 2.0f), 10);
        var result1 = executor.Encode(chunk2);
        var embeddings1 = GetProjectedEmbeddings(result1);
        executor.RestoreContext(cloned);
        var result2 = executor.Encode(chunk2);
        var embeddings2 = GetProjectedEmbeddings(result2);
        Assert.Equal(result1.ValidTokens, result2.ValidTokens);
        Assert.Equal(embeddings1, embeddings2);
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_BufferedSpectrogram()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        // Encode partial chunk (5 frames < window size 10) -> buffered, 0 tokens returned.
        Assert.Equal(0, executor.Encode(Spectrogram(Ones(5), 5)).ValidTokens);

        // Clone context after buffering 5 frames.
        var cloned = executor.CloneContext();
        Assert.NotNull(cloned);
        Assert.Equal(5 * SpectrogramFrequencySlots, cloned.BufferedSpectrogram.Count);

        // AudioStreamingContext.Clone() copies the buffered spectrogram.
        var clonedCloned = cloned.Clone();
        Assert.Equal(cloned.BufferedSpectrogram, clonedCloned.BufferedSpectrogram);

        // Flush once -> pads the 5 buffered frames with 3 masked zero frames -> a single chunk [0, 8) -> 4 tokens.
        var flush1 = executor.Flush();
        Assert.Equal(4, flush1.ValidTokens);

        // Restore context -> restores the 5 buffered frames, and marks the next chunk as the first chunk again.
        executor.RestoreContext(cloned);
        // Flush again after restore -> processes restored 5 buffered frames with the same padding.
        var flush2 = executor.Flush();
        Assert.Equal(flush1.ValidTokens, flush2.ValidTokens);
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_CreateNewContextResetsStateIsolated()
    {
        string modelPath = WriteStreamingModelWithPrevMaskInput("dummy_audio_streaming_prev_mask.litertlm");
        try
        {
            using var executor = CreateAudioExecutor(modelPath, audioBufferingEnabled: true);
            int prevMaskElements = (int)executor.EncoderInputBuffersMap["prev_mask"].TensorType.Layout.NumElements;

            // Buffer 5 frames in the active session.
            Assert.Equal(0, executor.Encode(Spectrogram(Ones(5), 5)).ValidTokens);

            // Mutate prev_mask (to all 0s) and feature_state_0 (to all 1.0f) in the active session's state before
            // creating a new context for another session.
            var mutated = executor.CloneContext();
            Assert.True(mutated.StateBuffers.ContainsKey("prev_mask"));
            var initialPrevMask = mutated.StateBuffers["prev_mask"][..prevMaskElements];
            Assert.All(initialPrevMask, v => Assert.Equal((byte)1, v));
            mutated.StateBuffers["prev_mask"].AsSpan(0, prevMaskElements).Clear();
            Assert.True(mutated.StateBuffers.ContainsKey("feature_state_0"));
            AsFloats(mutated.StateBuffers["feature_state_0"]).Fill(1.0f);
            executor.RestoreContext(mutated);

            // Create a brand-new context while the active session has mutated state and 5 buffered frames.
            var newContext = executor.CreateNewContext();
            Assert.NotNull(newContext);
            Assert.Empty(newContext.BufferedSpectrogram);
            Assert.True(newContext.StateBuffers.ContainsKey("prev_mask"));
            Assert.All(newContext.StateBuffers["prev_mask"][..prevMaskElements], v => Assert.Equal((byte)1, v));
            Assert.True(newContext.StateBuffers.ContainsKey("feature_state_0"));
            Assert.All(AsFloats(newContext.StateBuffers["feature_state_0"]).ToArray(), v => Assert.Equal(0.0f, v));

            // The active session's buffered spectrogram and state buffers were NOT cleared by CreateNewContext().
            var active = executor.CloneContext();
            Assert.Equal(5 * SpectrogramFrequencySlots, active.BufferedSpectrogram.Count);
            Assert.All(active.StateBuffers["prev_mask"][..prevMaskElements], v => Assert.Equal((byte)0, v));
            Assert.All(AsFloats(active.StateBuffers["feature_state_0"]).ToArray(), v => Assert.Equal(1.0f, v));

            // Restoring the new context clears the encoder's buffered spectrogram.
            executor.RestoreContext(newContext);
            Assert.Equal(0, executor.Flush().ValidTokens);
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_AllocatesHostMemoryBuffers()
    {
        // Port note: the context's state buffers are managed byte arrays, i.e. always host memory, so the buffer type
        // check reduces to the buffers existing.
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        var newContext = executor.CreateNewContext();
        Assert.NotNull(newContext);
        Assert.NotEmpty(newContext.StateBuffers);
        var cloned = executor.CloneContext();
        Assert.NotNull(cloned);
        Assert.NotEmpty(cloned.StateBuffers);
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_RestoreCopiesInPlacePreservingHandles()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        var inputBuffers = executor.EncoderInputBuffersMap;
        var originalHandles = inputBuffers.ToDictionary(kv => kv.Key, kv => kv.Value);

        // Mutate state in a cloned context.
        var cloned = executor.CloneContext();
        Assert.True(cloned.StateBuffers.ContainsKey("prev_key_0"));
        AsFloats(cloned.StateBuffers["prev_key_0"]).Fill(42.0f);

        executor.RestoreContext(cloned);

        // Buffer handles are preserved in place.
        foreach (var (name, buffer) in inputBuffers)
            Assert.True(ReferenceEquals(originalHandles[name], buffer), $"Buffer handle for {name} changed after RestoreContext");

        // The contents were copied into the input buffers.
        var currentData = GetDataAsFloats(inputBuffers["prev_key_0"]);
        Assert.All(currentData, v => Assert.Equal(42.0f, v));

        // RestoreContext fails when the snapshot buffer is larger than the destination state buffer.
        int badNumElements = currentData.Length + 1;
        var badContext = new AudioStreamingContext(new Dictionary<string, byte[]> { ["prev_key_0"] = new byte[badNumElements * sizeof(float)] });
        Assert.ThrowsAny<LiteRtLmException>(() => executor.RestoreContext(badContext));
    }

    [Fact]
    public void ContextManagement_StreamingEncoder_SnapshotIsolatedAcrossEncodeAndReset()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        // Encode 1 chunk so streaming state is initialized.
        executor.Encode(Spectrogram(Ones(10), 10));

        // Clone context and mutate state in the snapshot with a distinct test pattern.
        var cloned = executor.CloneContext();
        Assert.True(cloned.StateBuffers.ContainsKey("prev_key_0"));
        AsFloats(cloned.StateBuffers["prev_key_0"]).Fill(123.45f);

        // Take a secondary clone (as done in Session::Clone / ResourceManager).
        var snapshot = cloned.Clone();
        Assert.True(snapshot.StateBuffers.ContainsKey("prev_key_0"));
        var preEncode = AsFloats(snapshot.StateBuffers["prev_key_0"]).ToArray();
        Assert.All(preEncode, v => Assert.Equal(123.45f, v));

        executor.RestoreContext(cloned);
        // Multi-chunk encode (exercises SwapInternalStateBuffers across chunks).
        executor.Encode(Spectrogram(Ones(10, 2.0f), 10));
        executor.Encode(Spectrogram(Ones(10, 3.0f), 10));
        // Reset the executor (zeros the input buffers in place).
        executor.Reset();

        // The snapshot was not corrupted or zeroed out.
        var postReset = AsFloats(snapshot.StateBuffers["prev_key_0"]).ToArray();
        Assert.Equal(preEncode, postReset);
        Assert.All(postReset, v => Assert.Equal(123.45f, v));
    }

    // Encoding 10 frames as the first chunk of a stream (no buffering, so the trailing frames are flushed): padded to
    // 13 frames -> chunks [0, 10) and [7, 13) -> 5 + 3 = 8 tokens, the first 2 masked by the padding.
    private const int FirstEncodeTokens = 8;
    private const int FirstEncodeMaskedTokens = 2;
    // Encoding 10 frames later in the stream: no padding -> a single chunk [0, 10) -> 5 tokens, none masked.
    private const int LaterEncodeTokens = 5;

    [Fact]
    public void StreamingEncoder_PadsOnlyFirstChunkOfStream()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        Assert.Equal(ExpectedStreamingEmbeddings(FirstEncodeMaskedTokens, FirstEncodeTokens), EncodeOnesAndGetEmbeddings(executor, 10));
        // A second Encode call on the same stream is not padded again.
        Assert.Equal(ExpectedStreamingEmbeddings(0, LaterEncodeTokens), EncodeOnesAndGetEmbeddings(executor, 10));
    }

    [Fact]
    public void StreamingEncoder_ResetAndNewContextPadFirstChunkAgain()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        var firstChunkEmbeddings = ExpectedStreamingEmbeddings(FirstEncodeMaskedTokens, FirstEncodeTokens);
        Assert.Equal(firstChunkEmbeddings, EncodeOnesAndGetEmbeddings(executor, 10));

        // Reset() starts a new stream, so the next chunk is padded again.
        executor.Reset();
        Assert.Equal(firstChunkEmbeddings, EncodeOnesAndGetEmbeddings(executor, 10));

        // A new context starts a new stream, so the next chunk is padded again.
        var newContext = executor.CreateNewContext();
        Assert.True(newContext.IsFirstChunk);
        executor.RestoreContext(newContext);
        Assert.Equal(firstChunkEmbeddings, EncodeOnesAndGetEmbeddings(executor, 10));
    }

    [Fact]
    public void StreamingEncoder_CloneAndRestoreContextPreserveFirstChunkState()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        // Saved before any encode: the next chunk is the first chunk.
        var before = executor.CloneContext();
        Assert.True(before.IsFirstChunk);

        EncodeOnesAndGetEmbeddings(executor, 10);

        // Saved after the first encode: the next chunk is not the first chunk.
        var after = executor.CloneContext();
        Assert.False(after.IsFirstChunk);

        // AudioStreamingContext.Clone() carries the first-chunk state.
        Assert.True(before.Clone().IsFirstChunk);
        Assert.False(after.Clone().IsFirstChunk);

        // Restoring the context saved after the first encode does not pad.
        executor.RestoreContext(after);
        Assert.Equal(ExpectedStreamingEmbeddings(0, LaterEncodeTokens), EncodeOnesAndGetEmbeddings(executor, 10));

        // Restoring the context saved before any encode pads the next chunk again.
        executor.RestoreContext(before);
        Assert.Equal(ExpectedStreamingEmbeddings(FirstEncodeMaskedTokens, FirstEncodeTokens), EncodeOnesAndGetEmbeddings(executor, 10));
    }

    [Fact]
    public void StreamingEncoder_CloneAndRestoreContextPreservesBufferTypes()
    {
        // Port note: state buffers are host byte arrays, so the buffer type is always host memory; sizes and distinct
        // storage are checked as upstream does.
        using var executor = CreateAudioExecutor(AudioStreamingModelPath);
        var initial = executor.CreateNewContext();
        Assert.NotEmpty(initial.StateBuffers);
        var expectedSizes = initial.StateBuffers.ToDictionary(kv => kv.Key, kv => kv.Value.Length);

        TensorBuffer MakeChunk(float fill) => Spectrogram(Ones(10, fill), 10);

        // Session A: encode chunk 1, snapshot context, then encode chunk 2.
        executor.Encode(MakeChunk(1.0f));
        var contextA = executor.CloneContext();
        foreach (var (name, size) in expectedSizes)
        {
            Assert.True(contextA.StateBuffers.ContainsKey(name), $"for state buffer {name}");
            Assert.Equal(size, contextA.StateBuffers[name].Length);
        }
        var sessionAChunk2 = MakeChunk(2.0f);
        var expectedA = executor.Encode(sessionAChunk2);
        var expectedAEmbeddings = GetProjectedEmbeddings(expectedA);

        // Session B: restore fresh context, encode different chunk 1, snapshot, and encode chunk 2.
        executor.RestoreContext(initial);
        executor.Encode(MakeChunk(3.0f));
        var contextB = executor.CloneContext();
        foreach (var (name, size) in expectedSizes)
        {
            Assert.True(contextB.StateBuffers.ContainsKey(name), $"for state buffer {name}");
            Assert.Equal(size, contextB.StateBuffers[name].Length);
            Assert.False(ReferenceEquals(contextA.StateBuffers[name], contextB.StateBuffers[name]), $"for state buffer {name}");
        }
        var sessionBChunk2 = MakeChunk(0.5f);
        var expectedB = executor.Encode(sessionBChunk2);
        var expectedBEmbeddings = GetProjectedEmbeddings(expectedB);
        Assert.NotEqual(expectedAEmbeddings, expectedBEmbeddings);

        // Switch back to Session A and verify chunk 2 matches Session A's baseline.
        executor.RestoreContext(contextA);
        var restoredA = executor.Encode(sessionAChunk2);
        Assert.Equal(expectedA.ValidTokens, restoredA.ValidTokens);
        Assert.Equal(expectedAEmbeddings, GetProjectedEmbeddings(restoredA));

        // Switch back to Session B and verify chunk 2 matches Session B's baseline.
        executor.RestoreContext(contextB);
        var restoredB = executor.Encode(sessionBChunk2);
        Assert.Equal(expectedB.ValidTokens, restoredB.ValidTokens);
        Assert.Equal(expectedBEmbeddings, GetProjectedEmbeddings(restoredB));
    }

    [Fact]
    public void StreamingEncoder_LoRAInputNotPartOfStreamingState()
    {
        string modelPath = WriteModelWithLoRAInput(AudioStreamingModelPath, "segment_mask", "dummy_audio_streaming_lora_input.litertlm");
        try
        {
            using var executor = CreateAudioExecutor(modelPath, audioBufferingEnabled: true);
            // The LoRA input is not part of the streaming state, so contexts don't hold a copy of it that
            // RestoreContext() would write back over the LoRA buffer.
            var newContext = executor.CreateNewContext();
            Assert.False(newContext.StateBuffers.ContainsKey(TestAudioLoRAInputName));
            Assert.True(newContext.StateBuffers.ContainsKey("feature_state_0"));

            var cloned = executor.CloneContext();
            Assert.False(cloned.StateBuffers.ContainsKey(TestAudioLoRAInputName));
            Assert.True(cloned.StateBuffers.ContainsKey("feature_state_0"));

            executor.RestoreContext(newContext);
            executor.Reset();
            executor.UseLoRA(null);
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void Encode_PopulatesUnsharedAdapterHostMaskBuffer()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        var encoderMask = executor.EncoderOutputMaskBuffer;
        var adapterMask = executor.AdapterMaskBuffer;
        Assert.NotNull(encoderMask);
        Assert.NotNull(adapterMask);
        var encoderFeatures = executor.EncoderOutputFeaturesBuffer;

        // Replace the adapter's mask and features buffers with separate host buffers so they do not alias the
        // encoder's output buffers.
        byte[] initialAdapterMask = [0, 0, 0, 0, 0];
        executor.AdapterMaskBuffer = CreateTensorBuffer<byte>(initialAdapterMask, adapterMask.TensorType.ElementType,
            adapterMask.TensorType.Layout.Dimensions);
        adapterMask = executor.AdapterMaskBuffer!;
        Assert.False(ReferenceEquals(adapterMask, encoderMask));
        var featuresType = executor.AdapterFeaturesBuffer.TensorType;
        executor.AdapterFeaturesBuffer = CreateTensorBuffer<float>(new float[EmbeddingSequenceLength * 4], featuresType.ElementType,
            featuresType.Layout.Dimensions);
        var adapterFeatures = executor.AdapterFeaturesBuffer;
        Assert.False(ReferenceEquals(adapterFeatures, encoderFeatures));

        var spectrogram = Spectrogram(SpecFitWithMask, SpectrogramSequenceLength);
        var data = executor.Encode(spectrogram, BoolMask(PartialMask10));
        Assert.Equal(3, data.ValidTokens);
        Assert.False(ReferenceEquals(executor.AdapterMaskBuffer, executor.EncoderOutputMaskBuffer));
        Assert.False(ReferenceEquals(executor.AdapterFeaturesBuffer, executor.EncoderOutputFeaturesBuffer));

        var encoderMaskAfterPartial = GetDataAsBytes(encoderMask);
        var adapterMaskAfterPartial = GetDataAsBytes(adapterMask);
        Assert.Equal(encoderMaskAfterPartial, adapterMaskAfterPartial);
        Assert.Equal([1, 1, 1, 0, 0], adapterMaskAfterPartial);
        Assert.Equal(GetDataAsFloats(encoderFeatures), GetDataAsFloats(adapterFeatures));
        Assert.Equal([1, 2, 4, 6, 6, 6, 1, 3, 6, 9, 9, 9, 1, 3, 5, 8, 8, 8], GetProjectedEmbeddings(data));

        // A subsequent Encode with a full mask updates the unshared adapter mask buffer again.
        var full = executor.Encode(spectrogram);
        Assert.Equal(EmbeddingSequenceLength, full.ValidTokens);
        Assert.Equal([1, 1, 1, 1, 1], GetDataAsBytes(adapterMask));
    }

    [Fact]
    public void TrailingZeroPadding_OverwritesStaleInputBuffers_StaticModel()
    {
        // First executor encodes a full 10-frame window with all-ones, populating all input buffers.
        using var executor = CreateAudioExecutor(AudioModelPath);
        var full = Spectrogram(Ones(SpectrogramSequenceLength), SpectrogramSequenceLength);
        executor.Encode(full);
        // Next, encode a partial window (6 frames of ones, 4 masked out).
        var partialMask = BoolMask(PartialMask10);
        var reused = executor.Encode(full, partialMask);

        // Reference executor: freshly created, encodes only the partial window.
        using var clean = CreateAudioExecutor(AudioModelPath);
        var cleanData = clean.Encode(full, partialMask);
        Assert.Equal(GetProjectedEmbeddings(cleanData), GetProjectedEmbeddings(reused));
    }

    [Fact]
    public void TrailingZeroPadding_OverwritesStaleInputBuffers_StreamingModel()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        executor.Encode(Spectrogram(Ones(10), 10));
        // Reset executor to clear streaming state but keep buffers allocated/dirty.
        executor.Reset();
        var partial = Spectrogram(Ones(5), 5);
        executor.Encode(partial);
        var flushReused = executor.Flush();

        // Reference executor: freshly created.
        using var clean = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        clean.Encode(partial);
        var flushClean = clean.Flush();
        Assert.Equal(GetProjectedEmbeddings(flushClean), GetProjectedEmbeddings(flushReused));
    }

    [Fact]
    public void OutputTensorShape_FullVsPartialWindow_StaticModelWithAdapter()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        var mel = Spectrogram(Ones(SpectrogramSequenceLength), SpectrogramSequenceLength);

        // 1. Full unmasked window: buffer_tokens == max_tokens == 5.
        var full = executor.Encode(mel);
        Assert.Equal(5, full.ValidTokens);
        Assert.Equal([1, 5, EmbeddingDimensions], full.ProjectedAudioEmbeddings!.TensorType.Layout.Dimensions);
        Assert.Equal([1, 5, 4], full.AudioEmbeddings!.TensorType.Layout.Dimensions);

        // 2. Partial/masked window: buffer_tokens == 3 != max_tokens == 5.
        var partial = executor.Encode(mel, BoolMask(PartialMask10));
        Assert.Equal(3, partial.ValidTokens);
        Assert.Equal([1, 3, EmbeddingDimensions], partial.ProjectedAudioEmbeddings!.TensorType.Layout.Dimensions);
        Assert.Equal([1, 3, 4], partial.AudioEmbeddings!.TensorType.Layout.Dimensions);
    }

    [Fact]
    public void OutputTensorShape_FullVsPartialWindow_StaticModelWithoutAdapter()
    {
        using var executor = CreateAudioExecutor(AudioNoMaskModelPath);
        var mel = Spectrogram(Ones(SpectrogramSequenceLength), SpectrogramSequenceLength);

        var full = executor.Encode(mel);
        Assert.Equal(5, full.ValidTokens);
        Assert.Equal([1, 5, NoMaskEmbeddingDimensions], full.ProjectedAudioEmbeddings!.TensorType.Layout.Dimensions);
        Assert.Equal([1, 5, NoMaskEmbeddingDimensions], full.AudioEmbeddings!.TensorType.Layout.Dimensions);

        var partial = executor.Encode(mel, BoolMask(PartialMask10));
        Assert.Equal(3, partial.ValidTokens);
        Assert.Equal([1, 3, NoMaskEmbeddingDimensions], partial.ProjectedAudioEmbeddings!.TensorType.Layout.Dimensions);
        Assert.Equal([1, 3, NoMaskEmbeddingDimensions], partial.AudioEmbeddings!.TensorType.Layout.Dimensions);
    }

    [Fact]
    public void OutputTensorShape_FullVsPartialWindow_StreamingModel()
    {
        using var executor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        // 1. Partial window flush: 5 frames buffered -> flush pads to 8 frames -> 4 tokens.
        Assert.Equal(0, executor.Encode(Spectrogram(Ones(5), 5)).ValidTokens);
        var flush = executor.Flush();
        Assert.Equal(4, flush.ValidTokens);
        Assert.Equal([1, 4, EmbeddingDimensions], flush.ProjectedAudioEmbeddings!.TensorType.Layout.Dimensions);
    }

    [Fact]
    public void CreateExecutorUnsupportedBackendReturnsInvalidArgument()
    {
        // Port note: upstream uses Backend::GPU_ARTISAN; in the CPU-only port every non-CPU backend is unsupported.
        var e = Assert.ThrowsAny<LiteRtLmException>(() => CreateAudioExecutor(AudioModelPath, Backend.Gpu, adapterBackend: Backend.Cpu));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Unsupported backend for Audio Static Encoder", e.Message, StringComparison.Ordinal);

        e = Assert.ThrowsAny<LiteRtLmException>(() => CreateAudioExecutor(AudioModelPath, Backend.Cpu, adapterBackend: Backend.Gpu));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Unsupported backend for Audio Adapter", e.Message, StringComparison.Ordinal);

        e = Assert.ThrowsAny<LiteRtLmException>(() => CreateAudioExecutor(AudioStreamingModelPath, Backend.Gpu, adapterBackend: Backend.Cpu));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Unsupported backend for Audio Streaming Encoder", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticEncoderResetClearsInputsWhilePreservingLoRABuffers()
    {
        string modelPath = WriteModelWithLoRAInput(AudioModelPath, "mask", "dummy_audio_static_lora_input.litertlm");
        try
        {
            using var executor = CreateAudioExecutor(modelPath);
            var inputBuffers = executor.EncoderInputBuffersMap;
            Assert.True(inputBuffers.ContainsKey(TestAudioLoRAInputName));
            Assert.True(inputBuffers.ContainsKey("src_inputs"));

            var lora = inputBuffers[TestAudioLoRAInputName];
            lora.AsBytes()[..(int)lora.TensorType.Layout.NumElements].Fill(7);
            var src = inputBuffers["src_inputs"];
            src.AsSpan<float>()[..(int)src.TensorType.Layout.NumElements].Fill(3.5f);

            executor.Reset();

            Assert.All(GetDataAsBytes(inputBuffers[TestAudioLoRAInputName]), v => Assert.Equal((byte)7, v));
            Assert.All(GetDataAsFloats(inputBuffers["src_inputs"]), v => Assert.Equal(0.0f, v));
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void StreamingEncoderResetRestoresPrevMaskToOnesAndClearsState()
    {
        string modelPath = WriteStreamingModelWithPrevMaskInput("dummy_audio_streaming_reset_prev_mask.litertlm");
        try
        {
            using var executor = CreateAudioExecutor(modelPath);
            var inputBuffers = executor.EncoderInputBuffersMap;
            Assert.True(inputBuffers.ContainsKey("prev_mask"));
            Assert.True(inputBuffers.ContainsKey("feature_state_0"));

            var prevMaskInit = GetDataAsBytes(inputBuffers["prev_mask"]);
            Assert.All(prevMaskInit, v => Assert.Equal((byte)1, v));
            inputBuffers["prev_mask"].AsBytes()[..prevMaskInit.Length].Clear();
            var featureState = inputBuffers["feature_state_0"];
            featureState.AsSpan<float>()[..(int)featureState.TensorType.Layout.NumElements].Fill(5.0f);

            executor.Reset();

            Assert.All(GetDataAsBytes(inputBuffers["prev_mask"]), v => Assert.Equal((byte)1, v));
            Assert.All(GetDataAsFloats(inputBuffers["feature_state_0"]), v => Assert.Equal(0.0f, v));
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void InitializeBuffersPopulatesLoRAParamTensorWithoutLoRA()
    {
        using var executor = CreateAudioExecutor(AudioLoRAModelPath);
        // Without a LoRA, `lora_param_tensor` holds the LoRA channel range rather than zeros.
        var inputBuffers = executor.EncoderInputBuffersMap;
        Assert.True(inputBuffers.ContainsKey("lora_param_tensor"));
        var param = inputBuffers["lora_param_tensor"];
        int[] loraParams = param.AsSpan<int>()[..(int)param.TensorType.Layout.NumElements].ToArray();
        Assert.Equal([0, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd],
            loraParams);

        // The model adds a penalty to its output for any other `lora_param_tensor`, and the zeroed LoRA weights add
        // nothing.
        AssertNear(ExpectedLoRAModelFeatures(0.0f), EncodeOnesWithLoRAModel(executor), 1e-4f);
    }

    [Fact]
    public void UseLoRANulloptRepopulatesLoRAParamTensor()
    {
        using var executor = CreateAudioExecutor(AudioLoRAModelPath);
        executor.LoadLoRA(1, ModelAssets.Create(TestData.Runtime("test_lora_rank32_f16_all_ones.tflite")));
        executor.UseLoRA(1);

        // The all-ones LoRA weights add 2, and the LoRA's `lora_param_tensor` holds the LoRA channel range.
        AssertNear(ExpectedLoRAModelFeatures(2.0f), EncodeOnesWithLoRAModel(executor), 1e-4f);

        // Deactivating the LoRA rebinds zeroed LoRA weights and a new `lora_param_tensor`, which must hold the LoRA
        // channel range again.
        executor.UseLoRA(null);
        var inputBuffers = executor.EncoderInputBuffersMap;
        Assert.True(inputBuffers.ContainsKey("lora_param_tensor"));
        var param = inputBuffers["lora_param_tensor"];
        int[] loraParams = param.AsSpan<int>()[..(int)param.TensorType.Layout.NumElements].ToArray();
        Assert.Equal([0, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd, LoRAModelParamEnd],
            loraParams);

        AssertNear(ExpectedLoRAModelFeatures(0.0f), EncodeOnesWithLoRAModel(executor), 1e-4f);
    }

    [Fact]
    public void EncodeWithoutMaskMatchesExplicitAllOnesMask()
    {
        using var implicitExecutor = CreateAudioExecutor(AudioModelPath);
        using var explicitExecutor = CreateAudioExecutor(AudioModelPath);

        // A shorter-than-window sequence with non-constant frame values.
        const int ShortFrames = 6;
        var spectrogramData = new float[ShortFrames * SpectrogramFrequencySlots];
        for (int i = 0; i < spectrogramData.Length; i++) spectrogramData[i] = (float)((i % 17) + 1) * 0.1f;
        var spectrogram = Spectrogram(spectrogramData, ShortFrames);
        var mask = UInt8Mask(Enumerable.Repeat((byte)1, ShortFrames).ToArray(), [1, ShortFrames]);

        var implicitData = implicitExecutor.Encode(spectrogram);
        var explicitData = explicitExecutor.Encode(spectrogram, mask);
        Assert.Equal(implicitData.ValidTokens, explicitData.ValidTokens);
        Assert.Equal(GetProjectedEmbeddings(implicitData), GetProjectedEmbeddings(explicitData));

        // Wrong feature dimension is rejected.
        var badFeature = Spectrogram(Enumerable.Repeat(1.0f, ShortFrames * (SpectrogramFrequencySlots + 1)).ToArray(), ShortFrames,
            SpectrogramFrequencySlots + 1);
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => implicitExecutor.Encode(badFeature)).Code);
    }

    [Fact]
    public void StreamingBufferedEncodeWithoutMaskMatchesExplicitAllOnesMask()
    {
        using var implicitExecutor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);
        using var explicitExecutor = CreateAudioExecutor(AudioStreamingModelPath, audioBufferingEnabled: true);

        // Multiple small chunks with distinct per-frame values that exercise buffering, first-chunk overlap padding,
        // steady-state chunks, and Flush().
        int valueSeed = 0;
        foreach (int chunkFrames in new[] { 4, 10, 7, 5 })
        {
            var specData = new float[chunkFrames * SpectrogramFrequencySlots];
            for (int i = 0; i < specData.Length; i++) specData[i] = (float)((valueSeed++ % 23) + 1) * 0.1f;
            var spec = Spectrogram(specData, chunkFrames);
            var mask = UInt8Mask(Enumerable.Repeat((byte)1, chunkFrames).ToArray(), [1, chunkFrames]);
            var implicitData = implicitExecutor.Encode(spec);
            var explicitData = explicitExecutor.Encode(spec, mask);
            Assert.Equal(implicitData.ValidTokens, explicitData.ValidTokens);
            if (implicitData.ValidTokens > 0)
                Assert.Equal(GetProjectedEmbeddings(implicitData), GetProjectedEmbeddings(explicitData));
        }

        var implicitFlush = implicitExecutor.Flush();
        var explicitFlush = explicitExecutor.Flush();
        Assert.Equal(implicitFlush.ValidTokens, explicitFlush.ValidTokens);
        Assert.Equal(GetProjectedEmbeddings(implicitFlush), GetProjectedEmbeddings(explicitFlush));
    }

    [Fact]
    public void EncodeRejectsMultipleSequencesAndUnexpectedElementTypes()
    {
        using var executor = CreateAudioExecutor(AudioModelPath);
        const int Frames = SpectrogramSequenceLength;
        const int Bins = SpectrogramFrequencySlots;

        var spectrogram = Spectrogram(Enumerable.Repeat(1.0f, Frames * Bins).ToArray(), Frames);
        var mask = UInt8Mask(Enumerable.Repeat((byte)1, Frames).ToArray(), [1, Frames]);
        executor.Encode(spectrogram, mask);

        static void ExpectInvalidArgument(Action a) =>
            Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(a).Code);

        // A spectrogram with 2 sequences is rejected, with and without a mask.
        var batched = CreateTensorBuffer<float>(Enumerable.Repeat(1.0f, 2 * Frames * Bins).ToArray(), ElementType.Float32, [2, Frames, Bins]);
        ExpectInvalidArgument(() => executor.Encode(batched));
        ExpectInvalidArgument(() => executor.Encode(batched, mask));

        // A mask with 2 sequences is rejected, instead of counting valid frames beyond the frames of the spectrogram.
        var batchedMask = UInt8Mask(Enumerable.Repeat((byte)1, 2 * Frames).ToArray(), [2, Frames]);
        ExpectInvalidArgument(() => executor.Encode(spectrogram, batchedMask));

        // A spectrogram that is not float32 is rejected.
        var intSpectrogram = CreateTensorBuffer<int>(Enumerable.Repeat(1, Frames * Bins).ToArray(), ElementType.Int32, [1, Frames, Bins]);
        ExpectInvalidArgument(() => executor.Encode(intSpectrogram));

        // A mask that is not byte-wide is rejected.
        var intMask = CreateTensorBuffer<int>(Enumerable.Repeat(1, Frames).ToArray(), ElementType.Int32, [1, Frames]);
        ExpectInvalidArgument(() => executor.Encode(spectrogram, intMask));

        // The executor still encodes valid inputs after rejecting invalid ones.
        EncodeOnesAndGetEmbeddings(executor, Frames);
    }

    /// <summary>BenchmarkEncode: runs each scenario once as a smoke check (LITERT_LM_BENCHMARK_ITERS sets the
    /// iterations). Timing output is not ported.</summary>
    [Fact]
    public void BenchmarkEncode()
    {
        int iterations = 1;
        if (int.TryParse(System.Environment.GetEnvironmentVariable("LITERT_LM_BENCHMARK_ITERS"), out int parsed) && parsed > 0) iterations = parsed;

        using var staticExecutor = CreateAudioExecutor(AudioModelPath);
        var fullSpec = Spectrogram(Enumerable.Repeat(0.5f, SpectrogramSequenceLength * SpectrogramFrequencySlots).ToArray(), SpectrogramSequenceLength);
        for (int i = 0; i < iterations; i++) Assert.True(staticExecutor.Encode(fullSpec).ValidTokens > 0);

        int partialFrames = Math.Max(2, (SpectrogramSequenceLength * 3 / 5) & ~1);
        var partialSpec = Spectrogram(Enumerable.Repeat(0.5f, partialFrames * SpectrogramFrequencySlots).ToArray(), partialFrames);
        for (int i = 0; i < iterations; i++) Assert.True(staticExecutor.Encode(partialSpec).ValidTokens > 0);

        using var streamingExecutor = CreateAudioExecutor(AudioStreamingModelPath);
        const int StreamingFrames = 240;
        var streamSpec = Spectrogram(Enumerable.Repeat(0.5f, StreamingFrames * SpectrogramFrequencySlots).ToArray(), StreamingFrames);
        for (int i = 0; i < iterations; i++)
        {
            streamingExecutor.Reset();
            Assert.True(streamingExecutor.Encode(streamSpec).ValidTokens > 0);
        }
    }
}
