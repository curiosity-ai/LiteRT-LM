// Port of runtime/executor/embedding_litert_compiled_model_executor_test.cc (in-code ADD / CAST / SUM / RESHAPE
// models built like upstream's, with a FakeEmbeddingModelResources) and
// runtime/executor/embedding/embedding_executor_settings_test.cc.
// Not ported: Create_WithNpuBackend_PlumbsAppleCoreAiCacheDir (NPU), the settings' NPU and scoped cache file cases
// (not ported). Skipped: Create_BatchedSignaturesFailToLoad_FallsBackToSingleSignatures and
// Create_BatchedSignaturesFailToLoad_InterleavedSignatures (the C# LiteRT CompiledModel allocates every signature at
// creation, so the broken batched signatures fail the compilation instead of their buffer creation). Create_WithCache_Success only checks that a cache directory does not change the CPU executor (the C#
// LiteRT runtime has no weight cache).
using Litert.Lm.Proto;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Embedding;
using Xunit;
using static LiteRT.LM.Tests.TfLiteTestModels;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

/// <summary>Port of the test's <c>FakeEmbeddingModelResources</c>: in-memory embedder, text encoder and per-layer
/// embedder models.</summary>
internal sealed class FakeEmbeddingModelResources(Model? embedder, Model? encoder, Model? perLayerEmbedder = null) : ModelResources
{
    public override bool HasTFLiteModel(LlmModelType modelType) => HasTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override bool HasTFLiteModel(string modelTypeStr) => modelTypeStr switch
    {
        "tf_lite_embedder" => embedder is not null,
        "tf_lite_text_encoder" => encoder is not null,
        "tf_lite_per_layer_embedder" => perLayerEmbedder is not null,
        _ => false,
    };

    public override Model GetTFLiteModel(LlmModelType modelType) => GetTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override Model GetTFLiteModel(string modelTypeStr) => modelTypeStr switch
    {
        "tf_lite_embedder" => embedder ?? throw LiteRtLmException.NotFound("kTfLiteEmbedder model not found."),
        "tf_lite_text_encoder" => encoder ?? throw LiteRtLmException.NotFound("kTfLiteTextEncoder model not found."),
        "tf_lite_per_layer_embedder" => perLayerEmbedder ?? throw LiteRtLmException.NotFound("kTfLitePerLayerEmbedder model not found."),
        _ => throw LiteRtLmException.NotFound("Model type not found."),
    };

    public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("Unimplemented");

    public override LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("Unimplemented");

    protected override void Dispose(bool disposing) { }
}

/// <summary>The in-code models of embedding_litert_compiled_model_executor_test.cc.</summary>
internal static class EmbeddingTestModels
{
    public const int Add = 0, Reshape = 22, Cast = 53, Sum = 74;
    public const byte ReshapeOptionsType = 17;

    private static byte[] Zeros(int[] dims) => new byte[dims.Aggregate(1, (a, b) => a * b) * sizeof(float)];

    private static byte[] FloatBytes(float[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    /// <summary>Port of <c>BuildDummyTfLiteModelBuffer</c>: <c>output = input + zeros</c> (float32).</summary>
    public static byte[] BuildDummyTfLiteModelBuffer(string signatureKey, int[] inputDims, int[] outputDims) => Build("dummy_model",
        [new Subgraph("main", [new Tensor("input_tensor", inputDims), new Tensor("zeros_tensor", outputDims, Float32, Zeros(outputDims)),
            new Tensor("output_tensor", outputDims)], [0], [2], [new Op(Add, [0, 1], [2])])],
        [new TfLiteTestModels.Signature(signatureKey, 0, [("input", 0)], [("output", 2)])]);

    /// <summary>Port of <c>BuildDummyEncoderModelBuffer</c>: <c>output = embeddings + input_mask</c>.</summary>
    public static byte[] BuildDummyEncoderModelBuffer(string signatureKey, int[] embeddingsDims, int[] maskDims, int[] outputDims) => Build(
        "dummy_encoder_model",
        [new Subgraph("main", [new Tensor("embeddings", embeddingsDims), new Tensor("input_mask", maskDims), new Tensor("output_tensor", outputDims)],
            [0, 1], [2], [new Op(Add, [0, 1], [2])])],
        [new TfLiteTestModels.Signature(signatureKey, 0, [("embeddings", 0), ("input_mask", 1)], [("output", 2)])]);

    /// <summary>Port of <c>BuildDummyMultiSignatureEncoderModelBuffer</c>.</summary>
    public static byte[] BuildDummyMultiSignatureEncoderModelBuffer(string[] signatureKeys, int[] seqLengths, int embeddingDim)
    {
        var subgraphs = new List<Subgraph>();
        var signatures = new List<TfLiteTestModels.Signature>();
        for (int i = 0; i < signatureKeys.Length; i++)
        {
            int seqLen = seqLengths[i];
            subgraphs.Add(new Subgraph($"subgraph_{i}",
                [new Tensor($"embeddings_{i}", [1, seqLen, embeddingDim]), new Tensor($"input_mask_{i}", [1, seqLen, 1]),
                    new Tensor($"output_tensor_{i}", [1, seqLen, embeddingDim])], [0, 1], [2], [new Op(Add, [0, 1], [2])]));
            signatures.Add(new TfLiteTestModels.Signature(signatureKeys[i], i, [("embeddings", 0), ("input_mask", 1)], [("output", 2)]));
        }
        return Build("dummy_multi_sig_encoder_model", [.. subgraphs], [.. signatures]);
    }

    /// <summary>Port of <c>BuildCastEmbedderModelBuffer</c>: token <c>t</c> to a [1, 1, D] embedding of
    /// <c>float(t) + offset</c>.</summary>
    public static byte[] BuildCastEmbedderModelBuffer(int embeddingDim, float offset = 0.0f) => Build("cast_embedder_model",
        [new Subgraph("main", [new Tensor("token", [1], TfLiteTestModels.Int32), new Tensor("token_float", [1]),
            new Tensor("offsets", [1, 1, embeddingDim], Float32, FloatBytes(Enumerable.Repeat(offset, embeddingDim).ToArray())),
            new Tensor("embedding", [1, 1, embeddingDim])], [0], [3], [new Op(Cast, [0], [1]), new Op(Add, [1, 2], [3])])],
        [new TfLiteTestModels.Signature("embedder", 0, [("token", 0)], [("embedding", 3)])]);

    /// <summary>Port of <c>SumEncoderOptions</c>.</summary>
    public sealed record SumEncoderOptions
    {
        public int MaskRank { get; init; } = 3;
        public bool WithPerLayerInput { get; init; }
        public bool WithBatchedPerLayerInput { get; init; }
        public bool BrokenBatchedSignatures { get; init; }
        public bool BatchedMaskPerEmbeddingElement { get; init; }
        public bool BatchedUnpooledOutput { get; init; }
        public bool NoOutputs { get; init; }
        public float EmbedderOffset { get; init; }
        public bool WithPerLayerEmbedder { get; init; }
    }

    /// <summary>Port of <c>BuildBatchedSumEncoderModelBuffer</c>: one <c>encoder_{B}x{T}</c> signature per pair,
    /// <c>output[b, :] = sum_t(embeddings[b, t, :] + input_mask[b, t])</c>.</summary>
    public static byte[] BuildBatchedSumEncoderModelBuffer((int Batch, int SeqLen)[] batchAndSeqLengths, int embeddingDim, SumEncoderOptions? options = null)
    {
        options ??= new SumEncoderOptions();
        const int kEmbeddings = 0, kMask = 1, kMasked = 2, kAxis = 3, kEncodings = 4, kMask3d = 5, kPerLayer = 6, kEmbeddingsWithMask = 7;
        var subgraphs = new List<Subgraph>();
        var signatures = new List<TfLiteTestModels.Signature>();
        for (int i = 0; i < batchAndSeqLengths.Length; i++)
        {
            var (batch, seqLen) = batchAndSeqLengths[i];
            bool batched = batch > 1;
            int runtimeBatch = batch <= 0 ? 1 : batch;
            int runtimeSeqLen = seqLen <= 0 ? 1 : seqLen;
            int maskBatch = options.BrokenBatchedSignatures && batched ? batch + 1 : batch;
            int runtimeMaskBatch = maskBatch <= 0 ? 1 : maskBatch;
            int maskLastDim = options.BatchedMaskPerEmbeddingElement && batched ? embeddingDim : 1;
            bool hasPerLayerInput = options.WithPerLayerInput || (options.WithBatchedPerLayerInput && batched);
            bool unpooledOutput = options.BatchedUnpooledOutput && batched;

            Tensor FloatTensor(int[] dims, string name, int logicalBatch, int? logicalSeqLen = null)
            {
                int[] shapeSignature = (int[])dims.Clone();
                bool dynamic = false;
                if (logicalBatch <= 0)
                {
                    shapeSignature[0] = logicalBatch;
                    dynamic = true;
                }
                if (logicalSeqLen is int s && s <= 0)
                {
                    shapeSignature[1] = s;
                    dynamic = true;
                }
                return new Tensor(name, dims, Float32, null, dynamic ? shapeSignature : null);
            }
            int[] embeddingsDims = [runtimeBatch, runtimeSeqLen, embeddingDim];
            int[] mask3dDims = [runtimeMaskBatch, runtimeSeqLen, maskLastDim];
            int[] maskDims = options.MaskRank == 2 ? [runtimeMaskBatch, runtimeSeqLen] : mask3dDims;
            Tensor[] tensors =
            [
                FloatTensor(embeddingsDims, "embeddings", batch, seqLen),
                FloatTensor(maskDims, "input_mask", maskBatch, seqLen),
                FloatTensor(embeddingsDims, "masked", batch, seqLen),
                new Tensor("axis", [1], TfLiteTestModels.Int32, Int32Bytes(1)),
                FloatTensor([runtimeBatch, embeddingDim], "encodings", batch),
                FloatTensor(mask3dDims, "input_mask_3d", maskBatch, seqLen),
                FloatTensor(embeddingsDims, "per_layer_embeddings", batch, seqLen),
                FloatTensor(embeddingsDims, "embeddings_with_mask", batch, seqLen),
            ];
            var ops = new List<Op>();
            int maskForAdd = kMask;
            if (options.MaskRank == 2)
            {
                ops.Add(new Op(Reshape, [kMask], [kMask3d], ReshapeOptionsType, fb =>
                {
                    fb.StartVector(4, mask3dDims.Length, 4);
                    for (int d = mask3dDims.Length - 1; d >= 0; d--) fb.AddInt(mask3dDims[d]);
                    var newShape = fb.EndVector();
                    fb.StartTable(1);
                    fb.AddOffset(0, newShape.Value, 0);
                    return fb.EndTable();
                }));
                maskForAdd = kMask3d;
            }
            ops.Add(new Op(Add, [kEmbeddings, maskForAdd], [hasPerLayerInput ? kEmbeddingsWithMask : kMasked]));
            if (hasPerLayerInput) ops.Add(new Op(Add, [kEmbeddingsWithMask, kPerLayer], [kMasked]));
            int output = unpooledOutput ? kMasked : kEncodings;
            if (!unpooledOutput) ops.Add(new Op(Sum, [kMasked, kAxis], [kEncodings], ReducerOptionsType, fb => ReducerOptions(fb, keepDims: false)));
            var sgInputs = new List<int> { kEmbeddings, kMask };
            var inputMaps = new List<(string, int)> { ("embeddings", kEmbeddings), ("input_mask", kMask) };
            if (hasPerLayerInput)
            {
                sgInputs.Add(kPerLayer);
                inputMaps.Add(("per_layer_embeddings", kPerLayer));
            }
            subgraphs.Add(new Subgraph($"subgraph_{i}", tensors, [.. sgInputs], options.NoOutputs ? [] : [output], [.. ops]));
            string name = batch <= 0 ? $"encoder_{seqLen}" : $"encoder_{batch}x{seqLen}";
            signatures.Add(new TfLiteTestModels.Signature(name, i, [.. inputMaps], options.NoOutputs ? [] : [("encodings", output)]));
        }
        return Build("batched_sum_encoder_model", [.. subgraphs], [.. signatures]);
    }
}

public class EmbeddingExecutorTests
{
    private const int SumEmbeddingDim = 8;
    private const string PaddedTokensMetric = "(e2e) Embedding num padded tokens";

    private static T Throws<T>(Func<object?> f) where T : Exception => Assert.ThrowsAny<T>(() => f());

    private static LiteRtLmException Status(Func<object?> f) => Throws<LiteRtLmException>(f);

    private static EmbeddingExecutorSettings DefaultSettings() =>
        EmbeddingExecutorSettings.CreateDefault(ModelAssets.Create("dummy_model_path"), Backend.Cpu);

    private static Model DummyEmbedder() => Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyTfLiteModelBuffer("embedder", [1], [1, 1, 8]));

    private static Model DummyEncoder() => Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyTfLiteModelBuffer("encoder", [1, 1, 8], [1, 8]));

    private static Model MaskedEncoder() =>
        Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyEncoderModelBuffer("encoder", [1, 4, 8], [1, 4, 1], [1, 4, 8]));

    private static ExecutorInputs Tokens(params int[] tokens) => new(tokens);

    /// <summary>Port of <c>ExpectedSumEncoding</c>.</summary>
    private static float ExpectedSumEncoding(params int[] tokens)
    {
        float expected = tokens.Length;
        foreach (int token in tokens) expected += Math.Max(token, 0);
        return expected;
    }

    private static float[] SumEncoderOutput(float value) => Enumerable.Repeat(value, SumEmbeddingDim).ToArray();

    /// <summary>Port of <c>SumModels</c> / <c>CreateSumModels</c>.</summary>
    private sealed class SumModels : IDisposable
    {
        public required Model Embedder { get; init; }
        public required Model Encoder { get; init; }
        public Model? PerLayerEmbedder { get; init; }

        public void Dispose()
        {
            Embedder.Dispose();
            Encoder.Dispose();
            PerLayerEmbedder?.Dispose();
        }
    }

    private static SumModels CreateSumModels((int, int)[] batchAndSeqLengths, EmbeddingTestModels.SumEncoderOptions? options = null)
    {
        options ??= new EmbeddingTestModels.SumEncoderOptions();
        return new SumModels
        {
            Embedder = Model.CreateFromBuffer(EmbeddingTestModels.BuildCastEmbedderModelBuffer(SumEmbeddingDim, options.EmbedderOffset)),
            Encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildBatchedSumEncoderModelBuffer(batchAndSeqLengths, SumEmbeddingDim, options)),
            PerLayerEmbedder = options.WithPerLayerEmbedder ? Model.CreateFromBuffer(EmbeddingTestModels.BuildCastEmbedderModelBuffer(SumEmbeddingDim)) : null,
        };
    }

    private static EmbeddingLiteRtCompiledModelExecutor CreateSumExecutor(LiteRT.Environment env, SumModels models, params string[] selectedSignatures)
    {
        var settings = DefaultSettings();
        settings.SelectedSignatures = selectedSignatures;
        return EmbeddingLiteRtCompiledModelExecutor.Create(settings, env,
            new FakeEmbeddingModelResources(models.Embedder, models.Encoder, models.PerLayerEmbedder));
    }

    private static List<ExecutorInputs> CreateBatchInputs(params int[][] requests) => [.. requests.Select(r => new ExecutorInputs(r))];

    /// <summary>Port of <c>RunProfiledBatch</c>.</summary>
    private static (IReadOnlyList<EmbeddingOutput> Outputs, long PaddedTokens) RunProfiledBatch(EmbeddingLiteRtCompiledModelExecutor executor,
        IReadOnlyList<ExecutorInputs> batchInputs, ComputeEmbeddingOptions? options = null)
    {
        executor.StartProfiling();
        var outputs = executor.ComputeEmbeddingBatch(batchInputs, options ?? new ComputeEmbeddingOptions());
        var stats = executor.StopProfiling();
        return (outputs, stats.GetMetricAsInt64(PaddedTokensMetric));
    }

    private static void AssertSumOutputs(IReadOnlyList<EmbeddingOutput> outputs, int[][] requests)
    {
        Assert.Equal(requests.Length, outputs.Count);
        for (int i = 0; i < requests.Length; i++) Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[i])), outputs[i].Embedding);
    }

    private static Func<Options?> CountingRunOptionsFactory(Action count) => () =>
    {
        count();
        return new Options();
    };

    // ---------------------------------------------------------------- creation and single runs

    [Fact]
    public void CreateExecutorSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        Assert.Equal("CPU", executor.ExecutorBackendName);
        Assert.NotNull(executor.GetEnvironment());
    }

    [Fact]
    public void GetDimensionSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        Assert.Equal(8, executor.GetEmbeddingDimension());
        Assert.Equal([1, 1, 8], executor.GetExpectedInputDimension());
    }

    [Fact]
    public void ComputeEmbeddingSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        var output = executor.ComputeEmbedding(Tokens(42));
        Assert.Equal(8, output.Embedding.Length);
        Assert.Equal(1, output.InputLength);
        Assert.Null(output.TruncatedLength);
        Assert.Equal(1, output.NumChunks);
    }

    [Fact]
    public void ComputeEmbeddingBatchSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        var outputs = executor.ComputeEmbeddingBatch([Tokens(10), Tokens(20)], new ComputeEmbeddingOptions());
        Assert.Equal(2, outputs.Count);
        foreach (var output in outputs)
        {
            Assert.Equal(8, output.Embedding.Length);
            Assert.Equal(1, output.InputLength);
            Assert.Null(output.TruncatedLength);
            Assert.Equal(1, output.NumChunks);
        }
    }

    [Fact]
    public void ComputeEmbeddingWithRunOptions()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        float[] Compute() => executor.ComputeEmbedding(Tokens(42)).Embedding;
        var expected = Compute();
        // The CPU model ignores the run options, so the results don't change. Every text encoder run gets new options.
        int numCalls = 0;
        executor.SetRunOptions(CountingRunOptionsFactory(() => numCalls++));
        Assert.Equal(expected, Compute());
        Assert.Equal(1, numCalls);
        Assert.Equal(expected, Compute());
        Assert.Equal(2, numCalls);
        // Without a batched signature, a batch runs its inputs one at a time, each with new options.
        Assert.Equal(2, executor.ComputeEmbeddingBatch([Tokens(42), Tokens(42)], new ComputeEmbeddingOptions()).Count);
        Assert.Equal(4, numCalls);
        // A failure to create the options fails the call.
        executor.SetRunOptions(() => throw LiteRtLmException.InvalidArgument("bad options"));
        var e = Status(() => Compute());
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("bad options", e.Message);
        // An empty factory reverts to the compile-time options.
        executor.SetRunOptions(null);
        int before = numCalls;
        Assert.Equal(expected, Compute());
        Assert.Equal(before, numCalls);
    }

    [Fact]
    public void CreateNullResourcesReturnsInternalError()
    {
        using var env = LiteRT.Environment.Create();
        var e = Status(() => EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, (ModelResources?)null));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("ModelResources is null.", e.Message);
    }

    [Fact]
    public void CreateMissingEmbedderRejectsTokenInputs()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = DummyEncoder();
        // The embedder is optional: without it, only pre-computed input embeddings are supported.
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var e = Status(() => executor.ComputeEmbedding(Tokens(42)));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("requires the embedder model", e.Message);
        Assert.Equal(8, executor.ComputeEmbeddingFromInputEmbeddings(Enumerable.Repeat(1.0f, 8).ToArray()).Length);
    }

    [Fact]
    public void ComputeEmbeddingFromInputEmbeddingsPadsAndMasksTheSequence()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        // A sequence of 2 embeddings, padded to the signature length of 4.
        var inputEmbeddings = Enumerable.Range(0, 2 * 8).Select(i => 0.5f * i).ToArray();
        var output = executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings);
        Assert.Equal(4 * 8, output.Length);
        for (int i = 0; i < inputEmbeddings.Length; i++) Assert.Equal(inputEmbeddings[i] + 1.0f, output[i]);
        for (int i = inputEmbeddings.Length; i < output.Length; i++) Assert.Equal(0.0f, output[i]);
        // A full sequence reuses the same signature.
        output = executor.ComputeEmbeddingFromInputEmbeddings(Enumerable.Repeat(2.0f, 4 * 8).ToArray());
        Assert.All(output, v => Assert.Equal(3.0f, v));
    }

    [Fact]
    public void ComputeEmbeddingFromInputEmbeddingsCancellation()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var inputEmbeddings = Enumerable.Repeat(1.0f, 2 * 8).ToArray();
        // Not cancelled.
        executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => false);
        // Cancelled before the run.
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => true)).Code);
        // `should_cancel` is called once, then the result is latched.
        int numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () =>
        {
            ++numChecks;
            return true;
        })).Code);
        Assert.Equal(1, numChecks);
        // Cancelled during the run: the two checks before the run pass, then the check after the (only) op.
        numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => ++numChecks > 2)).Code);
        Assert.Equal(3, numChecks);
        // A one-shot `should_cancel` that returns true only once, during the run, still cancels the call.
        numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => ++numChecks == 3)).Code);
        // The executor is usable after a cancelled run.
        Assert.Equal(4 * 8, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings).Length);
    }

    [Fact]
    public void GetSupportedVariants()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_24", "encoder_12"], [24, 12], 8));
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        // Sorted by ascending sequence length, regardless of the signature order in the model.
        Assert.Equal([new TextEncoderVariant(1, 12), new TextEncoderVariant(1, 24)], executor.GetSupportedVariants());
    }

    [Fact]
    public void GetSupportedVariantsOnlyReportsSelectedSignatures()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_12", "encoder_24"], [12, 24], 8));
        var settings = DefaultSettings();
        settings.SelectedSignatures = ["encoder_24"];
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(settings, env, new FakeEmbeddingModelResources(null, encoder));
        Assert.Equal([new TextEncoderVariant(1, 24)], executor.GetSupportedVariants());
    }

    [Fact]
    public void ComputeEmbeddingFromInputEmbeddingsCancellationDoesNotLeakToOtherCalls()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var inputEmbeddings = Enumerable.Repeat(1.0f, 2 * 8).ToArray();
        int numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => ++numChecks > 2)).Code);
        int after = numChecks;
        var output = executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings);
        Assert.Equal(after, numChecks);
        Assert.Equal(output, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => false));
    }

    // TextEncoderCancellationScopeTest.

    [Fact]
    public void CancellationScopeLaterCallsDontUseTheCallback()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var inputEmbeddings = Enumerable.Repeat(1.0f, 2 * 8).ToArray();
        var expected = executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings);
        bool cancel = false;
        int numChecks = 0;
        bool ShouldCancel()
        {
            ++numChecks;
            return cancel;
        }
        Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, ShouldCancel));
        Assert.True(numChecks > 0);
        int after = numChecks;
        cancel = true;
        for (int i = 0; i < 3; i++) Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings));
        Assert.Equal(after, numChecks);
    }

    [Fact]
    public void CancellationScopeCallbackCanBeDroppedRightAfterTheCall()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var inputEmbeddings = Enumerable.Repeat(1.0f, 2 * 8).ToArray();
        var expected = executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings);
        foreach (bool cancelDuringRun in new[] { false, true })
        {
            int numChecks = 0;
            Func<bool>? shouldCancel = () => ++numChecks > 2 && cancelDuringRun;
            if (cancelDuringRun)
                Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, shouldCancel)).Code);
            else
                Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, shouldCancel));
            shouldCancel = null;
            Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings));
            Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => false));
        }
    }

    [Fact]
    public void CancellationScopeEachCallHasItsOwnLatch()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        var inputEmbeddings = Enumerable.Repeat(1.0f, 2 * 8).ToArray();
        var expected = executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings);
        int numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () => ++numChecks == 3)).Code);
        numChecks = 0;
        Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () =>
        {
            ++numChecks;
            return false;
        }));
        Assert.True(numChecks >= 2);
        numChecks = 0;
        Assert.Equal(StatusCode.Cancelled, Status(() => executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings, () =>
        {
            ++numChecks;
            return true;
        })).Code);
        Assert.Equal(1, numChecks);
        Assert.Equal(expected, executor.ComputeEmbeddingFromInputEmbeddings(inputEmbeddings));
    }

    [Fact]
    public void CreateNullCompiledTextEncoderReturnsError()
    {
        using var env = LiteRT.Environment.Create();
        var e = Status(() => EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, null, null, null, new CompiledTextEncoderInfo
        {
            CompiledModel = null!,
            Model = null!,
            ExpectedInputDimension = [],
            EmbeddingDimension = 0,
            EncoderSignatures = new(),
            BatchedEncoderSignatures = new(),
        }));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("The compiled text encoder is null.", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingFromInputEmbeddingsInvalidSizes()
    {
        using var env = LiteRT.Environment.Create();
        using var encoder = MaskedEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(null, encoder));
        Assert.Equal(StatusCode.InvalidArgument, Status(() => executor.ComputeEmbeddingFromInputEmbeddings([])).Code);
        var e = Status(() => executor.ComputeEmbeddingFromInputEmbeddings(Enumerable.Repeat(1.0f, 15).ToArray()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("multiple of the embedding dimension", e.Message);
        e = Status(() => executor.ComputeEmbeddingFromInputEmbeddings(Enumerable.Repeat(1.0f, 5 * 8).ToArray()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum supported signature", e.Message);
    }

    [Fact]
    public void CreateMissingTextEncoderReturnsNotFoundError()
    {
        using var env = LiteRT.Environment.Create();
        using var embedder = DummyEmbedder();
        var e = Status(() => EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, null)));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Equal("kTfLiteTextEncoder model not found.", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingNullTextDataReturnsError()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        Status(() => executor.ComputeEmbedding(Tokens()));
    }

    [Fact]
    public void ComputeEmbeddingWithMaskSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using var embedder = DummyEmbedder();
        using var encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyEncoderModelBuffer("encoder", [1, 1, 8], [1, 1], [1, 8]));
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        var output = executor.ComputeEmbedding(Tokens(42));
        Assert.Equal(8, output.Embedding.Length);
        Assert.Equal(1, output.InputLength);
        Assert.Null(output.TruncatedLength);
        Assert.Equal(1, output.NumChunks);
    }

    [Fact]
    public void ComputeEmbeddingMultipleSignaturesSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using var embedder = DummyEmbedder();
        using var encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_12", "encoder_24"], [12, 24], 8));
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(DefaultSettings(), env, new FakeEmbeddingModelResources(embedder, encoder));
        int[] Repeat(int n) => Enumerable.Repeat(42, n).ToArray();
        // Case 1: 8 tokens -> encoder_12.
        var output = executor.ComputeEmbedding(Tokens(Repeat(8)));
        Assert.Equal(12 * 8, output.Embedding.Length);
        Assert.Equal(8, output.InputLength);
        Assert.Null(output.TruncatedLength);
        Assert.Equal(1, output.NumChunks);
        // Case 2: 16 tokens -> encoder_24.
        output = executor.ComputeEmbedding(Tokens(Repeat(16)));
        Assert.Equal(24 * 8, output.Embedding.Length);
        Assert.Equal(16, output.InputLength);
        // Case 3: 48 tokens with kChunkAndAverage -> 2 chunks of 24.
        output = executor.ComputeEmbedding(Tokens(Repeat(48)), new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.ChunkAndAverage });
        Assert.Equal(24 * 8, output.Embedding.Length);
        Assert.Equal(48, output.InputLength);
        Assert.Null(output.TruncatedLength);
        Assert.Equal(2, output.NumChunks);
        // Case 4: 48 tokens with kTruncate -> 24.
        output = executor.ComputeEmbedding(Tokens(Repeat(48)), new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.Truncate });
        Assert.Equal(24 * 8, output.Embedding.Length);
        Assert.Equal(48, output.InputLength);
        Assert.Equal(24, output.TruncatedLength);
        Assert.Equal(1, output.NumChunks);
        // Case 5: 48 tokens with the default kError.
        var e = Status(() => executor.ComputeEmbedding(Tokens(Repeat(48))));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum supported signature length", e.Message);
        // Case 6: kTruncate preserving the EOS token.
        int[] tokens = [.. Enumerable.Range(0, 47), 999];
        output = executor.ComputeEmbedding(Tokens(tokens),
            new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.Truncate, EosTokenIds = [999] });
        Assert.Equal(24 * 8, output.Embedding.Length);
        Assert.Equal(48, output.InputLength);
        Assert.Equal(24, output.TruncatedLength);
        Assert.Equal(1, output.NumChunks);
    }

    [Fact]
    public void CreateWithCacheSuccess()
    {
        using var env = LiteRT.Environment.Create();
        using Model embedder = DummyEmbedder(), encoder = DummyEncoder();
        var settings = DefaultSettings();
        settings.CacheDir = Path.Combine(Path.GetTempPath(), "test_cache_dir");
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(settings, env, new FakeEmbeddingModelResources(embedder, encoder));
        Assert.Equal("CPU", executor.ExecutorBackendName);
        Assert.NotNull(executor.GetEnvironment());
    }

    [Fact]
    public void CreateWithSelectedSignaturesFiltersSignatures()
    {
        using var env = LiteRT.Environment.Create();
        using var embedder = DummyEmbedder();
        using var encoder = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_12", "encoder_24"], [12, 24], 8));
        var settings = DefaultSettings();
        settings.SelectedSignatures = ["encoder_12"];
        using var executor = EmbeddingLiteRtCompiledModelExecutor.Create(settings, env, new FakeEmbeddingModelResources(embedder, encoder));
        var output = executor.ComputeEmbedding(Tokens([.. Enumerable.Range(1, 24)]),
            new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.Truncate });
        Assert.Equal(12 * 8, output.Embedding.Length);
        Assert.Equal(24, output.InputLength);
        Assert.Equal(12, output.TruncatedLength);
    }

    // ---------------------------------------------------------------- batched signatures

    [Fact]
    public void BatchedSignatureMatchesSingleSequenceRuns()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4), (2, 8)]);
        using var executor = CreateSumExecutor(env, models);
        Assert.Equal([1, 8, SumEmbeddingDim], executor.GetExpectedInputDimension());
        int[][] requests = [[1, 2, 3], [5], [7, 11, 13, 17]];
        var batchInputs = CreateBatchInputs(requests);
        var (outputs, paddedTokens) = RunProfiledBatch(executor, batchInputs);
        // The two shortest requests run together on `encoder_2x4` and the longest one alone on `encoder_1x8`.
        Assert.Equal(16, paddedTokens);
        AssertSumOutputs(outputs, requests);
        for (int i = 0; i < requests.Length; i++)
        {
            Assert.Equal(requests[i].Length, outputs[i].InputLength);
            Assert.Equal(1, outputs[i].NumChunks);
            Assert.Equal(executor.ComputeEmbedding(batchInputs[i]).Embedding, outputs[i].Embedding);
        }
    }

    [Fact]
    public void TwoDimensionalMaskCascadesBatchSizes()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4), (4, 4)], new() { MaskRank = 2 });
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1], [2, 3], [4, 5, 6], [7, 8, 9, 10], [11], [12, 13], [14, 15, 16]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        Assert.Equal(4 * 4 + 2 * 4 + 8, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void SkipsBatchedSignaturesWithMorePadding()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 4), (1, 16), (4, 16)]);
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [3, 4], [5, 6], [7, 8]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        Assert.Equal(4 * 4, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void MixedLengthsSkipsBatchedWhenTotalPaddingIncreases()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 4), (1, 16), (4, 12)]);
        using var executor = CreateSumExecutor(env, models);
        int[][] mixed = [[1, 2], [3, 4], [5, 6], [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(mixed));
        Assert.Equal(4 + 4 + 4 + 16, paddedTokens);
        AssertSumOutputs(outputs, mixed);
        int[][] equal = [[.. Enumerable.Range(1, 10)], [.. Enumerable.Range(2, 10)], [.. Enumerable.Range(3, 10)], [.. Enumerable.Range(4, 10)]];
        (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(equal));
        Assert.Equal(4 * 12, paddedTokens);
        AssertSumOutputs(outputs, equal);
    }

    [Fact]
    public void MixedInputsKeepTheirOrder()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)]);
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [3, 4, 5], [6, -1]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests),
            new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.Truncate });
        // Requests 0 and 2 run together on `encoder_2x4`; 1 and 3 run alone on `encoder_1x8`.
        Assert.Equal(2 * 4 + 8 + 8, paddedTokens);
        Assert.Equal(4, outputs.Count);
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[0])), outputs[0].Embedding);
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(1, 2, 3, 4, 5, 6, 7, 8)), outputs[1].Embedding);
        Assert.Equal(10, outputs[1].InputLength);
        Assert.Equal(8, outputs[1].TruncatedLength);
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[2])), outputs[2].Embedding);
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[3])), outputs[3].Embedding);
    }

    [Fact]
    public void BatchedSignatureUsesRunOptions()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)]);
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [3, 4, 5]];
        int numCalls = 0;
        executor.SetRunOptions(CountingRunOptionsFactory(() => numCalls++));
        AssertSumOutputs(executor.ComputeEmbeddingBatch(CreateBatchInputs(requests), new ComputeEmbeddingOptions()), requests);
        // The single batched run got new options.
        Assert.Equal(1, numCalls);
        executor.SetRunOptions(() => throw LiteRtLmException.InvalidArgument("bad options"));
        var e = Status(() => executor.ComputeEmbeddingBatch(CreateBatchInputs(requests), new ComputeEmbeddingOptions()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("bad options", e.Message);
    }

    [Fact]
    public void LongInputsFallBackToSingleSequenceRuns()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 4), (1, 8), (2, 4)]);
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        Assert.Equal(16, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void UnselectedBatchedSignaturesAreNotUsed()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)]);
        using var executor = CreateSumExecutor(env, models, "encoder_1x8");
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs([1, 2], [3, 4]));
        Assert.Equal(2 * 8, paddedTokens);
        Assert.Equal(2, outputs.Count);
    }

    [Fact]
    public void CreateDynamicBatchDimensionRunsAsBatchSizeOne()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(-1, 8)]);
        using var executor = CreateSumExecutor(env, models);
        Assert.Equal([new TextEncoderVariant(1, 8)], executor.GetSupportedVariants());
        Assert.Equal([-1, 8, SumEmbeddingDim], executor.GetExpectedInputDimension());
        int[][] requests = [[1, 2, 3], [4, 5]];
        var batchInputs = CreateBatchInputs(requests);
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[0])), executor.ComputeEmbedding(batchInputs[0]).Embedding);
        var (outputs, paddedTokens) = RunProfiledBatch(executor, batchInputs);
        Assert.Equal(2 * 8, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void CreateOnlyBatchedSignaturesReturnsFailedPrecondition()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(2, 8)]);
        var e = Status(() => CreateSumExecutor(env, models));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("batch size 1", e.Message);
    }

    [Fact(Skip = "Not expressible: the C# LiteRT CompiledModel allocates the tensors of every signature when it is created, so a model with a signature whose tensors fail to allocate does not compile, unlike upstream (lazy per-signature allocation).")]
    public void CreateBatchedSignaturesFailToLoadFallsBackToSingleSignatures()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)], new() { BrokenBatchedSignatures = true });
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [3, 4]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        Assert.Equal(2 * 8, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void PerLayerInputWithoutEmbedderReturnsError()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)], new() { WithPerLayerInput = true });
        using var executor = CreateSumExecutor(env, models);
        var batchInputs = CreateBatchInputs([1, 2], [3, 4]);
        var e = Status(() => executor.ComputeEmbedding(batchInputs[0]));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("per-layer", e.Message);
        e = Status(() => executor.ComputeEmbeddingBatch(batchInputs, new ComputeEmbeddingOptions()));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("per-layer", e.Message);
    }

    [Fact(Skip = "Not expressible: the C# LiteRT CompiledModel allocates the tensors of every signature when it is created, so a model with a signature whose tensors fail to allocate does not compile, unlike upstream (lazy per-signature allocation).")]
    public void CreateBatchedSignaturesFailToLoadInterleavedSignatures()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 4), (2, 4), (1, 8), (2, 8)], new() { BrokenBatchedSignatures = true });
        using var executor = CreateSumExecutor(env, models);
        Assert.Equal([new TextEncoderVariant(1, 4), new TextEncoderVariant(1, 8)], executor.GetSupportedVariants());
        int[][] requests = [[1, 2], [3, 4, 5, 6, 7, 8], [9, 10]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        Assert.Equal(4 + 8 + 4, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void ReusedBatchedSignatureRewritesPaddingAndMask()
    {
        // Padding uses the default (token 0) embedding, which is 100 here.
        const float kOffset = 100.0f;
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 8)], new() { EmbedderOffset = kOffset });
        using var executor = CreateSumExecutor(env, models);
        float[] Expected(int[] tokens) => SumEncoderOutput(ExpectedSumEncoding(tokens) + 8 * kOffset);
        foreach (int[][] requests in new int[][][] { [[1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 8]], [[3], [4]] })
        {
            var batchInputs = CreateBatchInputs(requests);
            var (outputs, paddedTokens) = RunProfiledBatch(executor, batchInputs);
            Assert.Equal(2 * 8, paddedTokens);
            Assert.Equal(requests.Length, outputs.Count);
            for (int i = 0; i < requests.Length; i++)
            {
                Assert.Equal(Expected(requests[i]), outputs[i].Embedding);
                Assert.Equal(executor.ComputeEmbedding(batchInputs[i]).Embedding, outputs[i].Embedding);
            }
        }
    }

    [Fact]
    public void BatchedSignatureWithPerLayerEmbeddings()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)], new() { WithPerLayerInput = true, WithPerLayerEmbedder = true });
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [3, 4, 5]];
        var batchInputs = CreateBatchInputs(requests);
        var (outputs, paddedTokens) = RunProfiledBatch(executor, batchInputs);
        Assert.Equal(2 * 4, paddedTokens);
        Assert.Equal(requests.Length, outputs.Count);
        for (int i = 0; i < requests.Length; i++)
        {
            // The per-layer embeddings add the tokens a second time.
            Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(requests[i]) + requests[i].Sum()), outputs[i].Embedding);
            Assert.Equal(executor.ComputeEmbedding(batchInputs[i]).Embedding, outputs[i].Embedding);
        }
    }

    [Theory]
    [InlineData("mask_per_embedding_element")]
    [InlineData("unpooled_output")]
    [InlineData("per_layer_input_without_embedder")]
    public void CreateDropsBatchedSignaturesThatCannotRun(string name)
    {
        EmbeddingTestModels.SumEncoderOptions options = name switch
        {
            "mask_per_embedding_element" => new() { BatchedMaskPerEmbeddingElement = true },
            "unpooled_output" => new() { BatchedUnpooledOutput = true },
            _ => new() { WithBatchedPerLayerInput = true },
        };
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8), (2, 4)], options);
        using var executor = CreateSumExecutor(env, models);
        int[][] requests = [[1, 2], [3, 4]];
        var (outputs, paddedTokens) = RunProfiledBatch(executor, CreateBatchInputs(requests));
        // `encoder_2x4` is dropped, so both requests run alone on `encoder_1x8`.
        Assert.Equal(2 * 8, paddedTokens);
        AssertSumOutputs(outputs, requests);
    }

    [Fact]
    public void CreateSkipsSignaturesWithInvalidSequenceLength()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, -1), (1, 8)]);
        using var executor = CreateSumExecutor(env, models);
        Assert.Equal([new TextEncoderVariant(1, 8)], executor.GetSupportedVariants());
        Assert.Equal(SumEncoderOutput(ExpectedSumEncoding(1, 2, 3)), executor.ComputeEmbedding(Tokens(1, 2, 3)).Embedding);
    }

    [Fact]
    public void CreateSignatureWithoutOutputsReturnsFailedPrecondition()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 8)], new() { NoOutputs = true });
        var e = Status(() => CreateSumExecutor(env, models));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("has no output tensors", e.Message);
    }

    [Fact]
    public void OverflowErrorFailsBeforeAnyRun()
    {
        using var env = LiteRT.Environment.Create();
        using var models = CreateSumModels([(1, 4), (2, 4)]);
        using var executor = CreateSumExecutor(env, models);
        var batchInputs = CreateBatchInputs([1, 2], [3, 4], [1, 2, 3, 4, 5, 6]);
        executor.StartProfiling();
        var e = Status(() => executor.ComputeEmbeddingBatch(batchInputs, new ComputeEmbeddingOptions { InputOverflowStrategy = InputOverflowStrategy.Error }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum supported signature length", e.Message);
        Assert.Equal(0, executor.StopProfiling().GetMetricAsInt64(PaddedTokensMetric));
    }

    // ---------------------------------------------------------------- embedding_executor_settings_test.cc

    [Fact]
    public void SettingsGetModelAssets()
    {
        var settings = EmbeddingExecutorSettings.CreateDefault(ModelAssets.Create("test_model_path_1"), Backend.Cpu);
        Assert.Equal("test_model_path_1", settings.ModelAssets.GetPath());
    }

    [Fact]
    public void SettingsGetAndSetBackend()
    {
        var assets = ModelAssets.Create("");
        var settings = EmbeddingExecutorSettings.CreateDefault(assets, Backend.Cpu);
        Assert.Equal(Backend.Cpu, settings.Backend);
        Assert.Null(settings.ActivationDataType);
        settings.Backend = Backend.Gpu;
        Assert.Equal(Backend.Gpu, settings.Backend);
        var gpuSettings = EmbeddingExecutorSettings.CreateDefault(assets, Backend.Gpu);
        Assert.Equal(Backend.Gpu, gpuSettings.Backend);
        Assert.Null(gpuSettings.ActivationDataType);
    }

    [Fact]
    public void SettingsGetAndSetNumThreads()
    {
        var settings = EmbeddingExecutorSettings.CreateDefault(ModelAssets.Create(""), Backend.Cpu);
        Assert.Equal(4, settings.NumThreads);
        settings.NumThreads = 8;
        Assert.Equal(8, settings.NumThreads);
    }

    [Fact]
    public void SettingsStreamOutputFormatting() =>
        Assert.Contains("backend: ", EmbeddingExecutorSettings.CreateDefault(ModelAssets.Create(""), Backend.Cpu).ToString());

    [Fact]
    public void SettingsSelectedSignatures()
    {
        var settings = EmbeddingExecutorSettings.CreateDefault(ModelAssets.Create(""), Backend.Cpu);
        Assert.Empty(settings.SelectedSignatures);
        settings.SelectedSignatures = ["encoder_256", "encoder_512"];
        Assert.Equal(["encoder_256", "encoder_512"], settings.SelectedSignatures);
    }
}
