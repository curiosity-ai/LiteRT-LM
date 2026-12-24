// Ported from runtime/executor/llm_litert_compiled_model_executor_test.cc: the LlmLiteRtCompiledModelExecutorDynamic tests
// on runtime/testdata/test_lm_dynamic.litertlm (a model with dynamic sequence and context dimensions).
//
// The CreateExecutorTest_*ExternalWeights* cases use upstream's ExternalWeightsModelResources (ModelResourcesLitertLm with
// a configurable TFLiteWeights section and scoped file).
// Port notes: RejectsFp32AccumOnGpu is not ported (the port has no GPU executors); PrefillRecordsProgressPerChunk counts the prefill runs (the port's prefill has no progress counter);
// GetPrefillModelSignatures... is covered by GetModelSignaturesFromInputOutputNames (the port derives the prefill
// signatures from the prefill signature directly).
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using LiteRT.LM.Schema;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ExecutorDynamicTests
{
    private const int MaxNumTokens = 32;
    private const int NumThreads = 4;

    private static string TestDynamicModelPath => TestData.Runtime("test_lm_dynamic.litertlm");

    private static LiteRT.Model PrefillDecodeModel()
    {
        string path = TestDynamicModelPath;
        using var h = LitertlmHeader.Read(path);
        var s = h.Sections.First(x => x.DataType == AnySectionDataType.TFLiteModel);
        return LiteRT.Model.CreateFromFile(path, (long)s.BeginOffset, (long)s.Size);
    }

    private static LlmLiteRtCompiledModelExecutor CreateDynamicExecutor(int kvIncrementSize = 8, int prefillChunkSize = -1,
        EmbeddingLookupManager? embeddingLookup = null, LiteRT.Environment? env = null) =>
        LlmLiteRtCompiledModelExecutor.CreateDynamic(new LlmExecutorSettings
        {
            MaxNumTokens = MaxNumTokens, NumThreads = NumThreads, KvIncrementSize = kvIncrementSize, PrefillChunkSize = prefillChunkSize,
        }, env ?? LiteRT.Environment.Create(), PrefillDecodeModel(), embeddingLookup);

    [Fact]
    public void CreateExecutorAndPrefill()
    {
        using var executor = CreateDynamicExecutor();
        executor.Prefill([1, 2, 0]);
        Assert.Equal(3, executor.CurrentStep);
    }

    [Fact]
    public void KvIncrementSizeMustBePositive()
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(() => CreateDynamicExecutor(kvIncrementSize: 0));
        Assert.Contains("KV increment size must be greater than 0.", e.Message);
    }

    [Fact]
    public void PrefillTest()
    {
        using var executor = CreateDynamicExecutor();
        for (int i = 0; i < 10; i++)
        {
            executor.Prefill([1, 2, 0]);
            Assert.Equal(3 * (i + 1), executor.CurrentStep);
        }
    }

    [Fact]
    public void PrefillRunsPerChunk()
    {
        using var executor = CreateDynamicExecutor(prefillChunkSize: 2);
        int prefillRuns = 0;
        executor.PreGraphRunCallback = (signature, _, _) => prefillRuns += signature == "prefill" ? 1 : 0;
        executor.Prefill([1, 2, 3, 4, 5]);
        // 5 tokens with prefill_chunk_size = 2 run 3 chunks (2 + 2 + 1).
        Assert.Equal(3, prefillRuns);
        Assert.Equal(5, executor.CurrentStep);
    }

    [Fact]
    public void ResetTest()
    {
        using var executor = CreateDynamicExecutor();
        var prefillKvPackedSizes = new List<long>();
        long decodeKvPackedSize = 0;
        executor.PreGraphRunCallback = (signature, _, inputs) =>
        {
            if (!inputs.TryGetValue("kv_cache_k_0", out var kv)) return;
            if (signature == "prefill") prefillKvPackedSizes.Add(kv.PackedSize);
            else if (signature == "decode") decodeKvPackedSize = kv.PackedSize;
        };
        executor.Prefill([1, 2, 0]);
        executor.Decode();
        Assert.Equal(4, executor.CurrentStep);
        Assert.Single(prefillKvPackedSizes);
        Assert.True(decodeKvPackedSize > prefillKvPackedSizes[0]);

        executor.Reset();
        Assert.Equal(0, executor.CurrentStep);
        executor.Prefill([3, 4, 5]);
        Assert.Equal(3, executor.CurrentStep);
        Assert.Equal(2, prefillKvPackedSizes.Count);
        Assert.Equal(prefillKvPackedSizes[0], prefillKvPackedSizes[1]);
    }

    [Fact]
    public void DecodeTest()
    {
        using var executor = CreateDynamicExecutor();
        executor.Prefill([1, 2, 0]);
        Assert.Equal(3, executor.CurrentStep);
        for (int i = 0; i < 16; i++)
        {
            executor.Decode();
            Assert.Equal(3 + i + 1, executor.CurrentStep);
        }
    }

    [Fact]
    public void SingleTokenInitialPrefillWithTokenModelAndEmbeddingLookupTest()
    {
        var env = LiteRT.Environment.Create();
        var embedder = LiteRT.Model.CreateFromFile(TestData.Runtime("dummy_embedder.tflite"));
        var embeddingLookup = EmbeddingLookupManager.Create(env, embedder, fullySupportsMultiModal: false);
        using var executor = CreateDynamicExecutor(embeddingLookup: embeddingLookup, env: env);
        // A 1-token initial prefill on a token-input model that also has an embedding lookup (e.g. for MTP) must not
        // attach float embeddings to the pending token; otherwise the next prefill fails filling the int32 tokens.
        executor.Prefill([1]);
        executor.Prefill([2, 3]);
        Assert.Equal(3, executor.CurrentStep);
    }

    [Fact]
    public void DecodeAndPrefillWriteTokenIdWhenPendingTokenHasEmbeddingTest()
    {
        using var executor = CreateDynamicExecutor();
        executor.Prefill([1, 7]);
        var pending = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(7, Assert.Single(pending.Token).Id);
        // A pending token whose float embedding was populated for an embeddings-input prefill, before a tokens-input
        // decode / prefill.
        pending.Token[0].Embedding = [1.0f, 2.0f, 3.0f, 4.0f];
        int capturedDecodeToken = -1, capturedPrefillFirstToken = -1;
        executor.PreGraphRunCallback = (signature, _, buffers) =>
        {
            var tokens = buffers["tokens"].AsSpan<int>();
            Assert.False(tokens.IsEmpty);
            if (signature == "decode") capturedDecodeToken = tokens[0];
            else capturedPrefillFirstToken = tokens[0];
        };
        executor.DecodeLogits();
        Assert.Equal(7, capturedDecodeToken);

        executor.Prefill([9]);
        pending = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(9, Assert.Single(pending.Token).Id);
        pending.Token[0].Embedding = [5.0f, 6.0f, 7.0f, 8.0f];
        executor.Prefill([10, 11]);
        Assert.Equal(9, capturedPrefillFirstToken);
    }

    /// <summary>Port of <c>ExternalWeightsModelResources</c>: reports a TFLiteWeights section for the model, with
    /// configurable GetWeightsSectionOffset() and GetScopedFile() results; the by-name GetTFLiteModelBuffer() is
    /// unimplemented so that external weight resolution falls back to the model's own "tflite_weights" group.</summary>
    private sealed class ExternalWeightsModelResources : ModelResourcesLitertLm
    {
        private ExternalWeightsModelResources(LitertLmLoader loader) : base(loader, enableFileBackedModelLoading: false) { }

        public static ExternalWeightsModelResources Create(string modelPath) => new(LitertLmLoader.Create(ScopedFile.Open(modelPath)));

        public Func<(long, long)> WeightsSectionOffset { get; set; } = () => throw LiteRtLmException.NotFound("No TFLiteWeights section.");
        public LiteRtLmException? ScopedFileStatus { get; set; }
        public int GetScopedFileCallCount { get; private set; }

        public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType modelType) =>
            base.GetTFLiteModelBuffer(TfLiteModelTypeToWireString(modelType));

        public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(string modelTypeStr) =>
            throw LiteRtLmException.Unimplemented("GetTFLiteModelBuffer not implemented.");

        public override ScopedFile GetScopedFile()
        {
            ++GetScopedFileCallCount;
            if (ScopedFileStatus is not null) throw ScopedFileStatus;
            return base.GetScopedFile();
        }

        public override (long Begin, long End) GetWeightsSectionOffset(string modelTypeStr) => WeightsSectionOffset();
    }

    private static LlmLiteRtCompiledModelExecutor CreateDynamicExecutor(ModelResources resources) =>
        LlmLiteRtCompiledModelExecutor.CreateDynamic(new LlmExecutorSettings
        {
            MaxNumTokens = MaxNumTokens, NumThreads = NumThreads, KvIncrementSize = 8, PrefillChunkSize = -1,
        }, LiteRT.Environment.Create(), resources.GetTFLiteModel(Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode),
            resources: resources);

    [Fact]
    public void CreateExecutorTest_BindsExternalWeights()
    {
        using var modelResources = ExternalWeightsModelResources.Create(TestDynamicModelPath);
        // The test model references no external buffers, so any section in the file is accepted.
        modelResources.WeightsSectionOffset = () => (0, 16);
        using var executor = CreateDynamicExecutor(modelResources);
        // The external weights file is fetched only to bind the TFLiteWeights section to the compilation options.
        Assert.Equal(1, modelResources.GetScopedFileCallCount);
        executor.Prefill([1, 2, 0]);
    }

    [Fact]
    public void CreateExecutorTest_ExternalWeightsSectionErrorIsPropagated()
    {
        using var modelResources = ExternalWeightsModelResources.Create(TestDynamicModelPath);
        modelResources.WeightsSectionOffset = () => throw new LiteRtLmException(StatusCode.DataLoss, "Invalid TFLiteWeights section.");
        var e = Assert.Throws<LiteRtLmException>(() => CreateDynamicExecutor(modelResources));
        Assert.Equal(StatusCode.DataLoss, e.Code);
        Assert.Contains("Invalid TFLiteWeights section.", e.Message);
        Assert.Equal(0, modelResources.GetScopedFileCallCount);
    }

    [Fact]
    public void CreateExecutorTest_ExternalWeightsScopedFileErrorIsPropagated()
    {
        using var modelResources = ExternalWeightsModelResources.Create(TestDynamicModelPath);
        modelResources.WeightsSectionOffset = () => (0, 16);
        modelResources.ScopedFileStatus = LiteRtLmException.NotFound("Failed to open tflite_weights.");
        // NOT_FOUND round-trips through the LiteRT status in LITERT_ASSIGN_OR_RETURN.
        var e = Assert.Throws<LiteRtLmException>(() => CreateDynamicExecutor(modelResources));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Contains("Failed to open tflite_weights.", e.Message);
        Assert.Equal(1, modelResources.GetScopedFileCallCount);
    }
}
