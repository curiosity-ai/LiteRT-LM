// Port of runtime/core/embedding_engine_impl_test.cc on runtime/testdata/test_embedding.litertlm and
// dummy_audio_only.litertlm, with upstream's fakes (FakeModelResources, FakeEmbeddingExecutor, FakeVisionExecutor,
// FakeAudioExecutor, FakeImagePreprocessor, the dummy MEAN + TILE vision encoder) and a fake tokenizer in place of the
// gmock MockTokenizer.
// The non-streaming cases are here; the 11 CreateStreamingWeights* cases are in EmbeddingEngineStreamingTests.
// CreateStreamingWeightsWithExternalWeightsOnCpuMatchesInlineWeights also has a non-streaming counterpart,
// CreateWithExternalWeightsOnCpuMatchesInlineWeights (port addition) on test_embedding_external_weights.litertlm.
// Port notes: DummyVisionModelDeclaredOutputShapeMatchesRuntimeShape checks the output buffers' shapes after the run
// (the C# CompiledModel has no GetOutputTensorLayouts(update_allocation)); a few pairs of cases are xUnit theories.
// The embeddinggemma_v2_golden_*.json files are exported by runtime/testdata but used by no test in the repository
// (they need the real EmbeddingGemma model, which is not available).
using Litert.Lm.Proto;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Embedding;
using LiteRT.LM.Executor.Vision;
using LiteRT.LM.Tokenizer;
using LiteRT.LM.Util;
using Xunit;
using static LiteRT.LM.Tests.TfLiteTestModels;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

/// <summary>The gmock MockTokenizer of the test: TextToTokenIds returns the ids set for a text (or the default).</summary>
internal sealed class FakeTokenizer : Tokenizer.Tokenizer
{
    public Dictionary<string, int[]> Ids { get; } = new();
    public int[]? DefaultIds { get; set; }

    public override TokenizerType TokenizerType => TokenizerType.Unspecified;

    public override int[] TextToTokenIds(string text) =>
        Ids.TryGetValue(text, out var ids) ? (int[])ids.Clone()
        : DefaultIds is { } d ? (int[])d.Clone()
        : [];

    public override int TokenToId(string token) => throw LiteRtLmException.Unimplemented("TokenToId");

    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens) => "";

    public override IReadOnlyList<string> GetTokens() => [];

    public override int VocabSize => 0;
}

/// <summary>Port of the test's <c>FakeModelResources</c>: delegates to real resources, but can claim a vision or audio
/// encoder (served as a null model), serve in-memory vision models, audio models of other resources and a metadata,
/// and counts the GetTFLiteModel calls.</summary>
internal sealed class FakeEmbeddingEngineResources(ModelResources delegateResources, bool hasVision = false, bool hasAudio = false,
    bool overrideMetadata = false, EmbeddingMetadata? metadata = null, Model? visionModel = null, Model? visionAdapterModel = null) : ModelResources
{
    private readonly Dictionary<string, int> _callCounts = new();

    /// <summary>Serves the audio models (<c>tf_lite_audio_*</c>) from these resources (not owned).</summary>
    public ModelResources? AudioResources { get; set; }

    public int GetTFLiteModelCallCount(EmbeddingModelType modelType) =>
        _callCounts.GetValueOrDefault(TfLiteModelTypeToWireString(modelType));

    public override bool HasTFLiteModel(LlmModelType modelType) => HasTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override bool HasTFLiteModel(string modelType)
    {
        if (modelType == "tf_lite_vision_encoder" && (visionModel is not null || hasVision)) return true;
        if (modelType == "tf_lite_vision_adapter" && visionAdapterModel is not null) return true;
        if ((modelType == "tf_lite_audio_encoder_hw" || modelType == "tf_lite_audio_frontend") && hasAudio) return true;
        if (AudioResources is not null && modelType.StartsWith("tf_lite_audio", StringComparison.Ordinal)) return AudioResources.HasTFLiteModel(modelType);
        return delegateResources.HasTFLiteModel(modelType);
    }

    public override Model GetTFLiteModel(LlmModelType modelType) => GetTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override Model GetTFLiteModel(string modelType)
    {
        _callCounts[modelType] = _callCounts.GetValueOrDefault(modelType) + 1;
        if (modelType == "tf_lite_vision_encoder")
        {
            if (visionModel is not null) return visionModel;
            if (hasVision) return null!;
        }
        if (modelType == "tf_lite_vision_adapter" && visionAdapterModel is not null) return visionAdapterModel;
        if ((modelType == "tf_lite_audio_encoder_hw" || modelType == "tf_lite_audio_frontend") && hasAudio) return null!;
        if (AudioResources is not null && modelType.StartsWith("tf_lite_audio", StringComparison.Ordinal)) return AudioResources.GetTFLiteModel(modelType);
        return delegateResources.GetTFLiteModel(modelType);
    }

    public override string? GetTFLiteModelBackendConstraint(string modelTypeStr) => delegateResources.GetTFLiteModelBackendConstraint(modelTypeStr);

    public override string? GetTFLiteModelPreferActivationType(string modelTypeStr) => delegateResources.GetTFLiteModelPreferActivationType(modelTypeStr);

    public override Tokenizer.Tokenizer GetTokenizer() => delegateResources.GetTokenizer();

    public override LlmMetadata GetLlmMetadata() => delegateResources.GetLlmMetadata();

    public override EmbeddingMetadata GetEmbeddingMetadata() => overrideMetadata ? metadata! : delegateResources.GetEmbeddingMetadata();

    protected override void Dispose(bool disposing) => delegateResources.Dispose();
}

/// <summary>Port of the test's <c>FakeEmbeddingExecutor</c>.</summary>
internal sealed class FakeEmbeddingExecutor : EmbeddingExecutorBase
{
    public int[] LastTokenIds { get; private set; } = [];
    public ComputeEmbeddingOptions LastOptions { get; private set; } = new();
    public List<int> BatchSizes { get; } = [];
    public int EmbeddingDimension { get; set; } = 3;

    public override EmbeddingOutput ComputeEmbedding(ExecutorInputs inputs, ComputeEmbeddingOptions options)
    {
        LastTokenIds = (int[])inputs.TokenIds.Clone();
        LastOptions = options;
        return new EmbeddingOutput { Embedding = [1.0f, 2.0f, 3.0f], InputLength = LastTokenIds.Length, NumChunks = 1 };
    }

    public override IReadOnlyList<EmbeddingOutput> ComputeEmbeddingBatch(IReadOnlyList<ExecutorInputs> batchInputs, ComputeEmbeddingOptions options)
    {
        BatchSizes.Add(batchInputs.Count);
        return [.. batchInputs.Select(i => ComputeEmbedding(i, options))];
    }

    public override string ExecutorBackendName => "Fake";

    public override IReadOnlyList<int> GetExpectedInputDimension() => [1, 512];

    public override int GetEmbeddingDimension() => EmbeddingDimension;

    public override LiteRT.Environment GetEnvironment() => null!;

    public override void StartProfiling() { }

    public override ExecutorStats StopProfiling()
    {
        var stats = new ExecutorStats { ModuleName = "Embedding" };
        stats.Accumulate(ExecutorStats.TotalLatencyName, TimeSpan.FromMilliseconds(10));
        return stats;
    }
}

/// <summary>Port of the test's <c>FakeVisionExecutor</c>: 4 soft tokens of dimension 3.</summary>
internal sealed class FakeVisionExecutor : VisionExecutorBase
{
    public override ExecutorVisionData Encode(TensorBuffer inputImage, CancellationToken cancellation = default)
    {
        var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 4, 3])));
        float[] data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        data.CopyTo(tensor.AsSpan<float>());
        return new ExecutorVisionData(tensor);
    }

    public override IReadOnlyList<int> GetExpectedInputDimension() => [1, 224, 224, 3];

    public override ExecutorStats StopProfiling()
    {
        var stats = new ExecutorStats { ModuleName = "Vision" };
        stats.Accumulate(ExecutorStats.TotalLatencyName, TimeSpan.FromMilliseconds(5));
        return stats;
    }
}

/// <summary>Port of the test's <c>FakeAudioExecutor</c>: 3 valid tokens.</summary>
internal sealed class FakeAudioExecutor : AudioExecutorBase
{
    public override ExecutorAudioData Encode(TensorBuffer spectrogram)
    {
        var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, 3, 3])));
        float[] data = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        data.CopyTo(tensor.AsSpan<float>());
        return new ExecutorAudioData { ProjectedAudioEmbeddings = tensor, ValidTokens = 3 };
    }

    public override ExecutorStats StopProfiling()
    {
        var stats = new ExecutorStats { ModuleName = "Audio" };
        stats.Accumulate(ExecutorStats.TotalLatencyName, TimeSpan.FromMilliseconds(3));
        return stats;
    }
}

/// <summary>Port of the test's <c>FakeImagePreprocessor</c>: returns its tensor and records the parameter.</summary>
internal sealed class FakeImagePreprocessor(TensorBuffer tensor) : ImagePreprocessor
{
    public ImagePreprocessParameter? LastParameter { get; private set; }

    public override InputImage Preprocess(InputImage inputImage, ImagePreprocessParameter parameter)
    {
        LastParameter = parameter;
        return new InputImage(tensor);
    }
}

public class EmbeddingEngineTests
{
    private static readonly string ModelPath = TestData.Runtime("test_embedding.litertlm");
    private static readonly string AudioModelPath = TestData.Runtime("dummy_audio_only.litertlm");

    private static LiteRtLmException Status(Func<object?> f) => Assert.ThrowsAny<LiteRtLmException>(() => f());

    private static ModelResources CreateTestModelResources(string path) => ModelResourcesLitertLm.Create(LitertLmLoader.Create(ScopedFile.Open(path)));

    private static EmbeddingEngineSettings Settings(Backend? vision = null, Backend? audio = null) =>
        EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(ModelPath), Backend.Cpu, vision, audio);

    private static EmbeddingEngine CreateEngine(ModelResources resources, EmbeddingEngineSettings settings, Tokenizer.Tokenizer? tokenizer = null) =>
        EmbeddingEngineImpl.Create(resources, LiteRT.Environment.Create(), tokenizer ?? new FakeTokenizer(), settings);

    private static TensorBuffer CreateDummyTensorBuffer(params int[] dims) =>
        TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dims)));

    private static InputData[] Contents(params InputData[] items) => items;

    /// <summary>Port of <c>BuildDummyVisionModelBuffer</c>: per signature, <c>images</c> [1, num_tokens * 4, channels]
    /// to <c>features</c> [1, num_tokens, feature_dim] by MEAN (axes 1, 2, keep_dims) and TILE.</summary>
    internal static byte[] BuildDummyVisionModelBuffer(string[] signatureKeys, int[] numTokens, int featureDim, int imageChannels = 3)
    {
        const int Mean = 40, Tile = 69;
        var subgraphs = new List<Subgraph>();
        var signatures = new List<TfLiteTestModels.Signature>();
        for (int i = 0; i < signatureKeys.Length; i++)
        {
            int[] outputDims = [1, numTokens[i], featureDim];
            subgraphs.Add(new Subgraph($"subgraph_{i}",
                [
                    new Tensor($"images_{i}", [1, numTokens[i] * 4, imageChannels]),
                    new Tensor($"axes_{i}", [2], TfLiteTestModels.Int32, Int32Bytes(1, 2)),
                    new Tensor($"reduced_{i}", [1, 1, 1]),
                    new Tensor($"out_shape_{i}", [3], TfLiteTestModels.Int32, Int32Bytes(outputDims)),
                    new Tensor($"features_{i}", outputDims),
                ], [0], [4],
                [new Op(Mean, [0, 1], [2], ReducerOptionsType, fb => ReducerOptions(fb, keepDims: true)), new Op(Tile, [2, 3], [4])]));
            signatures.Add(new TfLiteTestModels.Signature(signatureKeys[i], i, [("images", 0)], [("features", 4)]));
        }
        return Build("dummy_vision_model", [.. subgraphs], [.. signatures]);
    }

    // ---------------------------------------------------------------- creation

    [Fact]
    public void CreateWithNullResourcesFails()
    {
        var e = Status(() => EmbeddingEngineImpl.Create(null, LiteRT.Environment.Create(), new FakeTokenizer(), Settings()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("ModelResources cannot be null.", e.Message);
    }

    [Fact]
    public void CreateWithNullEnvironmentFails()
    {
        var e = Status(() => EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), null, new FakeTokenizer(), Settings()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("OwnedEnvironment cannot be null.", e.Message);
    }

    [Fact]
    public void CreateWithNullTokenizerSuccess()
    {
        using (EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), Settings())) { }
        using (EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), (Tokenizer.Tokenizer?)null, Settings())) { }
    }

    [Fact]
    public void CreateWithAsyncTokenizerFromResourcesSuccess()
    {
        var resources = CreateTestModelResources(ModelPath);
        // The tokenizer is created from the resources on another thread while the engine creates the executors.
        var tokenizerTask = Task.Run(() => (Tokenizer.Tokenizer?)resources.GetTokenizer());
        using var engine = EmbeddingEngineImpl.Create(resources, LiteRT.Environment.Create(), tokenizerTask, Settings());
    }

    [Fact]
    public void CreateWithAsyncTokenizerErrorFails()
    {
        Func<Tokenizer.Tokenizer?> createTokenizer = () => throw LiteRtLmException.NotFound("No tokenizer.");
        var tokenizerTask = Task.Run(createTokenizer);
        var e = Status(() => EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), tokenizerTask, Settings()));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Contains("No tokenizer.", e.Message);
    }

    [Fact]
    public void CreateWithInvalidTokenizerFutureFails()
    {
        var e = Status(() => EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(),
            (Task<Tokenizer.Tokenizer?>?)null, Settings()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Tokenizer future must be valid.", e.Message);
    }

    [Fact]
    public void CreateFailureWaitsForAsyncTokenizer()
    {
        var resources = CreateTestModelResources(ModelPath);
        bool tokenizerDone = false;
        var tokenizerTask = Task.Run<Tokenizer.Tokenizer?>(() =>
        {
            Thread.Sleep(100);
            var tokenizer = resources.GetTokenizer();
            Volatile.Write(ref tokenizerDone, true);
            return tokenizer;
        });
        var e = Status(() => EmbeddingEngineImpl.Create(resources, null, tokenizerTask, Settings()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("OwnedEnvironment cannot be null.", e.Message);
        Assert.True(Volatile.Read(ref tokenizerDone));
    }

    [Fact]
    public void CreateWithSettingsAndBenchmarkRecordsTokenizer()
    {
        var settings = Settings();
        settings.GetMutableBenchmarkParams();
        using var engine = EmbeddingEngineImpl.Create(settings);
        var initPhases = engine.GetBenchmarkInfo()!.GetInitPhases();
        Assert.Contains("Init Total", initPhases.Keys);
        Assert.Contains("Init Executor", initPhases.Keys);
        Assert.Contains("Init Tokenizer", initPhases.Keys);
    }

    [Fact]
    public void CreateWithNullTokenizerAndTokenStrInMetadataSuccess()
    {
        var metadata = new EmbeddingMetadata { BosToken = new TokenUnion { TokenStr = "<bos>" } };
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), overrideMetadata: true, metadata: metadata);
        using var engine = (EmbeddingEngineImpl)EmbeddingEngineImpl.Create(resources, LiteRT.Environment.Create(), Settings());
        Assert.Empty(engine.GetSpecialTokens().BosTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithNullTokenizerAndTokenIdsSuccess()
    {
        using var engine = EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), Settings());
        var response = engine.ComputeEmbedding(Contents(new InputText([1, 2, 3])), new EmbeddingOptions { Normalize = false });
        Assert.NotEmpty(response.Embedding);
        Assert.Equal(3, response.InputLength);
    }

    /// <summary>Port addition, the non-streaming counterpart of
    /// CreateStreamingWeightsWithExternalWeightsOnCpuMatchesInlineWeights: test_embedding_external_weights.litertlm keeps
    /// its weights in TFLiteWeights sections, which Create hands to the text encoder and embedder through
    /// SetExternalWeightScopedFile; the embedding equals the inline-weights model's.</summary>
    [Fact]
    public void CreateWithExternalWeightsOnCpuMatchesInlineWeights()
    {
        string externalModelPath = TestData.Runtime("test_embedding_external_weights.litertlm");
        using (var resources = CreateTestModelResources(externalModelPath))
        {
            var weights = ExecutorUtils.GetExternalWeightResources(resources, EmbeddingModelType.TfLiteTextEncoder);
            using var _ = weights.ScopedFile;
            Assert.NotEmpty(weights.Sections);
        }
        using var externalEngine = EmbeddingEngineImpl.Create(CreateTestModelResources(externalModelPath), LiteRT.Environment.Create(),
            EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(externalModelPath), Backend.Cpu));
        using var inlineEngine = EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), Settings());
        var options = new EmbeddingOptions { Normalize = false };
        var externalResponse = externalEngine.ComputeEmbedding(Contents(new InputText([1, 2, 3])), options);
        var inlineResponse = inlineEngine.ComputeEmbedding(Contents(new InputText([1, 2, 3])), options);
        Assert.NotEmpty(externalResponse.Embedding);
        Assert.Equal(inlineResponse.Embedding.Length, externalResponse.Embedding.Length);
        for (int i = 0; i < inlineResponse.Embedding.Length; i++)
            Assert.True(MathF.Abs(externalResponse.Embedding[i] - inlineResponse.Embedding[i]) <= 1e-5f, $"[{i}]");
    }

    [Fact]
    public void ComputeEmbeddingBatchWithNullTokenizerAndTokenIdsSuccess()
    {
        using var engine = EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), Settings());
        var responses = engine.ComputeEmbeddingBatch([Contents(new InputText([1, 2, 3])), Contents(new InputText([4, 5]))],
            new EmbeddingOptions { Normalize = false });
        Assert.Equal(2, responses.Count);
        Assert.NotEmpty(responses[0].Embedding);
        Assert.Equal(3, responses[0].InputLength);
        Assert.NotEmpty(responses[1].Embedding);
        Assert.Equal(2, responses[1].InputLength);
    }

    [Fact]
    public void ComputeEmbeddingWithNullTokenizerAndRawTextFails()
    {
        using var engine = EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), Settings());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputText("hello world")), new EmbeddingOptions { Normalize = false }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Raw text input requires a tokenizer, but no tokenizer was provided.", e.Message);
    }

    [Fact]
    public void CreateSuccess()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings());
    }

    [Fact]
    public void CreateWithBenchmarkEnabledSuccess()
    {
        var settings = Settings();
        settings.GetMutableBenchmarkParams();
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings);
        var initPhases = engine.GetBenchmarkInfo()!.GetInitPhases();
        Assert.Contains("Init Total", initPhases.Keys);
        Assert.Contains("Init Executor", initPhases.Keys);
    }

    [Fact]
    public void BenchmarkDisabledReturnsNull()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings());
        Assert.Null(engine.GetBenchmarkInfo());
    }

    [Fact]
    public void CreateWithSettingsSuccess()
    {
        using var engine = EmbeddingEngineImpl.Create(Settings());
    }

    [Fact]
    public void GetEmbeddingMetadataFromSettings()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType();
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.NotNull(engine.GetEmbeddingMetadata()?.EmbeddingModelType);
    }

    [Fact]
    public void GetEmbeddingMetadataFromResources()
    {
        var metadata = new EmbeddingMetadata { EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType() };
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), overrideMetadata: true, metadata: metadata),
            Settings());
        Assert.NotNull(engine.GetEmbeddingMetadata()?.EmbeddingModelType);
    }

    [Fact]
    public void GetEmbeddingMetadataNullByDefault()
    {
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), overrideMetadata: true, metadata: null),
            Settings());
        Assert.Null(engine.GetEmbeddingMetadata());
    }

    [Fact]
    public void DefaultEmbeddingOptions()
    {
        var options = new EmbeddingOptions();
        Assert.True(options.Normalize);
        Assert.True(options.InsertSpecialTokens);
        Assert.Equal(InputOverflowStrategy.Error, options.InputOverflowStrategy);
        Assert.Null(options.VisionTokensPerImage);
        Assert.Null(options.OutputSize);
    }

    // ---------------------------------------------------------------- text embeddings on the test model

    private static FakeTokenizer HelloWorldTokenizer()
    {
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["hello"] = [1, 2, 3];
        tokenizer.Ids["world"] = [4, 5];
        return tokenizer;
    }

    [Fact]
    public void ComputeEmbeddingSuccess()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings(), HelloWorldTokenizer());
        var response = engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false });
        Assert.NotEmpty(response.Embedding);
        Assert.Equal(3, response.InputLength);
        Assert.Null(response.TruncatedLength);
        Assert.Equal(1, response.NumChunks);
    }

    [Fact]
    public void ComputeEmbeddingWithNormalization()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings(), HelloWorldTokenizer());
        var response = engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = true });
        Assert.NotEmpty(response.Embedding);
        Assert.Equal(3, response.InputLength);
        Assert.Equal(1.0f, response.Embedding.Sum(v => v * v), 1e-5f);
    }

    [Fact]
    public void ComputeEmbeddingBatchSuccess()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings(), HelloWorldTokenizer());
        var responses = engine.ComputeEmbeddingBatch([Contents(new InputText("hello")), Contents(new InputText("world"))],
            new EmbeddingOptions { Normalize = false });
        Assert.Equal(2, responses.Count);
        Assert.Equal(3, responses[0].InputLength);
        Assert.Equal(2, responses[1].InputLength);
        Assert.All(responses, r =>
        {
            Assert.NotEmpty(r.Embedding);
            Assert.Null(r.TruncatedLength);
            Assert.Equal(1, r.NumChunks);
        });
        // The batch computes the same embeddings as the single requests.
        Assert.Equal(engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false }).Embedding,
            responses[0].Embedding);
    }

    [Fact]
    public void ComputeEmbeddingWithBenchmarkEnabled()
    {
        var settings = Settings();
        settings.GetMutableBenchmarkParams();
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings, HelloWorldTokenizer());
        engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false });
        var info = engine.GetBenchmarkInfo()!;
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(3, info.GetPrefillTurn(0).NumTokens);
        Assert.True(info.GetPrefillTurn(0).Duration > TimeSpan.Zero);
    }

    [Fact]
    public void ComputeEmbeddingWithNumPrefillTokens()
    {
        var settings = Settings();
        settings.GetMutableBenchmarkParams().NumPrefillTokens = 5;
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings, HelloWorldTokenizer());
        engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false });
        var info = engine.GetBenchmarkInfo()!;
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(5, info.GetPrefillTurn(0).NumTokens);
    }

    [Fact]
    public void ComputeEmbeddingBatchWithBenchmarkEnabled()
    {
        var settings = Settings();
        settings.GetMutableBenchmarkParams();
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings, HelloWorldTokenizer());
        engine.ComputeEmbeddingBatch([Contents(new InputText("hello")), Contents(new InputText("world"))], new EmbeddingOptions { Normalize = false });
        var info = engine.GetBenchmarkInfo()!;
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(5, info.GetPrefillTurn(0).NumTokens);
        Assert.True(info.GetPrefillTurn(0).Duration > TimeSpan.Zero);
    }

    // ---------------------------------------------------------------- multimodal encoders

    [Fact]
    public void CreateWithVisionModelButNoVisionSettingsSucceedsButComputeFails()
    {
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), hasVision: true), Settings());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputImage("dummy"u8.ToArray())), new EmbeddingOptions { Normalize = false }));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Vision executor is not available", e.Message);
    }

    [Fact]
    public void CreateWithAudioModelButNoAudioSettingsSucceedsButComputeFails()
    {
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), hasAudio: true), Settings());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputAudio("dummy")), new EmbeddingOptions { Normalize = false }));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Audio executor is not available", e.Message);
    }

    [Fact]
    public void MultimodalEncodersAreReadDuringCreateByDefault()
    {
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath));
        using var engine = CreateEngine(resources, Settings(Backend.Cpu, Backend.Cpu));
        Assert.True(resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder) > 0);
        Assert.True(resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw) > 0);
    }

    [Fact]
    public void LazyLoadMultimodalEncodersDefersEncoderLoadToFirstUse()
    {
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath));
        var settings = Settings(Backend.Cpu, Backend.Cpu);
        settings.LazyLoadMultimodalEncoders = true;
        using var engine = CreateEngine(resources, settings);
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder));
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw));
        var options = new EmbeddingOptions { Normalize = false };
        // The first image input triggers the load of the vision encoder, which the test model does not bundle.
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputImage("dummy"u8.ToArray())), options));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Vision executor is not available", e.Message);
        Assert.True(resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder) > 0);
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw));
        e = Status(() => engine.ComputeEmbedding(Contents(new InputAudio("dummy")), options));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Audio executor is not available", e.Message);
        Assert.True(resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw) > 0);
    }

    [Fact]
    public void LazyLoadMultimodalEncodersSuccessfullyCompilesVisionOnFirstImage()
    {
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_70"], [70], 64));
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel);
        var settings = Settings(Backend.Cpu, Backend.Cpu);
        settings.VisionTokensPerImage = 70;
        settings.LazyLoadMultimodalEncoders = true;
        using var engine = CreateEngine(resources, settings);
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder));
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
        var options = new EmbeddingOptions { Normalize = false };
        var image = Contents(new InputImage("dummy"u8.ToArray()));
        try { engine.ComputeEmbedding(image, options); } catch (LiteRtLmException) { }
        Assert.NotNull(engine.GetSelectedVisionSignatureInfo());
        Assert.Equal(70, engine.GetSelectedVisionSignatureInfo()!.MaxNumPatches);
        int callCountAfterFirst = resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder);
        Assert.True(callCountAfterFirst > 0);
        // Subsequent image inputs reuse the compiled vision executor.
        try { engine.ComputeEmbedding(image, options); } catch (LiteRtLmException) { }
        Assert.Equal(callCountAfterFirst, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder));
    }

    [Fact]
    public void UnloadVisionEncoderReloadsOnNextImage()
    {
        // The dummy vision encoder produces embeddings of the text encoder's input embedding dimension.
        const int TextEncoderInputEmbeddingDim = 512, VisionTokensPerImage = 70;
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_70"], [VisionTokensPerImage], TextEncoderInputEmbeddingDim,
            TextEncoderInputEmbeddingDim));
        using var imagesTensor = CreateDummyTensorBuffer(1, VisionTokensPerImage * 4, TextEncoderInputEmbeddingDim);
        var imageContents = Contents(new InputImage(new Dictionary<string, TensorBuffer> { ["images"] = imagesTensor }));
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel);
        var settings = Settings(Backend.Cpu, Backend.Cpu);
        settings.VisionTokensPerImage = VisionTokensPerImage;
        settings.LazyLoadMultimodalEncoders = true;
        using var engine = CreateEngine(resources, settings);
        // Unloading encoders that are not loaded yet is a no-op.
        engine.UnloadVisionEncoder();
        engine.UnloadAudioEncoder();
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder));
        var options = new EmbeddingOptions { Normalize = false };
        engine.ComputeEmbedding(imageContents, options);
        int callCountAfterLoad = resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder);
        Assert.True(callCountAfterLoad > 0);
        engine.UnloadVisionEncoder();
        engine.ComputeEmbedding(imageContents, options);
        Assert.True(resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteVisionEncoder) > callCountAfterLoad);
        Assert.Equal(VisionTokensPerImage, engine.GetSelectedVisionSignatureInfo()!.MaxNumPatches);
    }

    [Fact]
    public void UnloadAudioEncoderReloadsOnNextAudio()
    {
        using var audioResources = CreateTestModelResources(AudioModelPath);
        using var spectrogram = CreateDummyTensorBuffer(1, 10, 8);
        var audioContents = Contents(new InputAudio(spectrogram));
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath)) { AudioResources = audioResources };
        var settings = Settings(Backend.Cpu, Backend.Cpu);
        settings.LazyLoadMultimodalEncoders = true;
        using var engine = CreateEngine(resources, settings);
        Assert.Equal(0, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw));
        var options = new EmbeddingOptions { Normalize = false };
        // The dummy audio model produces 6-dimensional embeddings, while the text encoder takes 512-dimensional ones,
        // so each request fails in the text encoder, after the audio encoder was loaded and run.
        void FailsInTextEncoder()
        {
            var e = Status(() => engine.ComputeEmbedding(audioContents, options));
            Assert.Equal(StatusCode.InvalidArgument, e.Code);
            Assert.Contains("The embedding buffer is not large enough to contain the number of requested tokens.", e.Message);
        }
        FailsInTextEncoder();
        int callCountAfterLoad = resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw);
        Assert.True(callCountAfterLoad > 0);
        FailsInTextEncoder();
        Assert.Equal(callCountAfterLoad, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw));
        engine.UnloadAudioEncoder();
        FailsInTextEncoder();
        int callCountAfterReload = resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw);
        Assert.True(callCountAfterReload > callCountAfterLoad);
        FailsInTextEncoder();
        Assert.Equal(callCountAfterReload, resources.GetTFLiteModelCallCount(EmbeddingModelType.TfLiteAudioEncoderHw));
    }

    [Fact]
    public void UnloadEncodersRequiresLazyLoading()
    {
        var settings = Settings(Backend.Cpu, Backend.Cpu);
        Assert.False(settings.LazyLoadMultimodalEncoders);
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath)), settings);
        var e = Status(() =>
        {
            engine.UnloadVisionEncoder();
            return null;
        });
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("requires lazy loading", e.Message);
        e = Status(() =>
        {
            engine.UnloadAudioEncoder();
            return null;
        });
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("requires lazy loading", e.Message);
    }

    // ---------------------------------------------------------------- engines on fake executors

    private static EmbeddingEngineImpl FakeEngine(FakeEmbeddingExecutor executor, FakeTokenizer? tokenizer = null, VisionExecutorBase? vision = null,
        AudioExecutorBase? audio = null, BenchmarkInfo? benchmarkInfo = null, SpecialTokens? specialTokens = null,
        ImagePreprocessor? imagePreprocessor = null, ImagePreprocessParameter? parameter = null) =>
        new(LiteRT.Environment.Create(), tokenizer ?? new FakeTokenizer(), executor, vision, audio, benchmarkInfo, specialTokens, imagePreprocessor,
            parameter);

    private static SpecialTokens ImageTokens(bool hasEndOfVisionModel = false) =>
        new() { StartOfImageTokenIds = [101], EndOfImageTokenIds = [102], HasEndOfVisionModel = hasEndOfVisionModel };

    private static SpecialTokens AudioTokens(bool hasEndOfAudioModel = false) =>
        new() { StartOfAudioTokenIds = [201], EndOfAudioTokenIds = [202], HasEndOfAudioModel = hasEndOfAudioModel };

    private static ImagePreprocessParameter PatchifyParameter() => new() { Patchify = new ImagePreprocessParameter.PatchifyConfig(16, 16, 2520, 3) };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ComputeEmbeddingWithInsertSpecialTokensImage(bool insertSpecialTokens)
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, vision: new FakeVisionExecutor(), specialTokens: ImageTokens());
        engine.ComputeEmbedding(Contents(new InputImage(imageTensor)), new EmbeddingOptions { InsertSpecialTokens = insertSpecialTokens });
        Assert.Equal(insertSpecialTokens ? [101, -1, -1, -1, -1, 102] : [-1, -1, -1, -1], executor.LastTokenIds);
    }

    private static FakeTokenizer Tokens123() => new() { DefaultIds = [1, 2, 3] };

    [Fact]
    public void ComputeEmbeddingWithOutputSize()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        var response = engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false, OutputSize = 2 });
        Assert.Equal([1.0f, 2.0f], response.Embedding);
    }

    [Fact]
    public void ComputeEmbeddingWithOutputSizeAndNormalization()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        var response = engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = true, OutputSize = 2 });
        Assert.Equal(2, response.Embedding.Length);
        float norm = MathF.Sqrt(5.0f);
        Assert.Equal(1.0f / norm, response.Embedding[0], 1e-5f);
        Assert.Equal(2.0f / norm, response.Embedding[1], 1e-5f);
        Assert.Equal(1.0f, response.Embedding[0] * response.Embedding[0] + response.Embedding[1] * response.Embedding[1], 1e-5f);
    }

    [Fact]
    public void ComputeEmbeddingWithOutputSizeEqualToDefault()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        Assert.Equal([1.0f, 2.0f, 3.0f],
            engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { Normalize = false, OutputSize = 3 }).Embedding);
    }

    [Fact]
    public void ComputeEmbeddingWithOutputSizeZero()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        Assert.Empty(engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { OutputSize = 0 }).Embedding);
    }

    [Fact]
    public void ComputeEmbeddingWithOutputSizeNegativeReturnsError()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { OutputSize = -1 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be negative", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingWithOutputSizeLargerThanDefaultReturnsError()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { OutputSize = 5 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be larger than default output embedding size", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingBatchWithOutputSizeAndNormalization()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), Tokens123());
        var responses = engine.ComputeEmbeddingBatch([Contents(new InputText("hello")), Contents(new InputText("world"))],
            new EmbeddingOptions { Normalize = true, OutputSize = 2 });
        Assert.Equal(2, responses.Count);
        float norm = MathF.Sqrt(5.0f);
        foreach (var response in responses)
        {
            Assert.Equal(2, response.Embedding.Length);
            Assert.Equal(1.0f / norm, response.Embedding[0], 1e-5f);
            Assert.Equal(2.0f / norm, response.Embedding[1], 1e-5f);
        }
    }

    [Fact]
    public void ComputeEmbeddingBatchPassesTextRequestsToExecutorInOneCall()
    {
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, Tokens123());
        var contents = Enumerable.Range(0, 3).Select(_ => (IReadOnlyList<InputData>)Contents(new InputText("hello"))).ToList();
        Assert.Equal(3, engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions()).Count);
        Assert.Equal([3], executor.BatchSizes);
    }

    [Fact]
    public void ComputeEmbeddingBatchWithImageRequestKeepsResponseOrder()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["text a"] = [1, 2];
        tokenizer.Ids["text b"] = [3, 4, 5, 6, 7];
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, tokenizer, new FakeVisionExecutor());
        var responses = engine.ComputeEmbeddingBatch(
            [Contents(new InputText("text a")), Contents(new InputImage(imageTensor)), Contents(new InputText("text b"))],
            new EmbeddingOptions { InsertSpecialTokens = false });
        Assert.Equal(3, responses.Count);
        Assert.Equal(2, responses[0].InputLength);
        // FakeVisionExecutor generates 4 soft tokens.
        Assert.Equal(4, responses[1].InputLength);
        Assert.Equal(5, responses[2].InputLength);
        // The image request runs on its own; the two text requests are batched.
        Assert.Equal([2], executor.BatchSizes);
    }

    [Fact]
    public void ComputeEmbeddingBatchPassesTextRequestsToExecutorInBoundedWindows()
    {
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, Tokens123());
        const int Window = EmbeddingEngineImpl.MaxTextRequestsPerExecutorBatch;
        var contents = Enumerable.Range(0, 2 * Window + 1).Select(_ => (IReadOnlyList<InputData>)Contents(new InputText("hello"))).ToList();
        Assert.Equal(contents.Count, engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions()).Count);
        Assert.Equal([Window, Window, 1], executor.BatchSizes);
    }

    [Fact]
    public void ComputeEmbeddingBatchWithInvalidOutputSizeFailsBeforeRunning()
    {
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, Tokens123());
        var contents = Enumerable.Range(0, 2).Select(_ => (IReadOnlyList<InputData>)Contents(new InputText("hello"))).ToList();
        var e = Status(() => engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions { OutputSize = 5 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be larger than default output embedding size", e.Message);
        e = Status(() => engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions { OutputSize = -1 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be negative", e.Message);
        Assert.Empty(executor.BatchSizes);
    }

    [Fact]
    public void ComputeEmbeddingBatchWithDynamicEmbeddingDimensionChecksOutputSizeLate()
    {
        var executor = new FakeEmbeddingExecutor { EmbeddingDimension = -1 };
        using var engine = FakeEngine(executor, Tokens123());
        var contents = Enumerable.Range(0, 2).Select(_ => (IReadOnlyList<InputData>)Contents(new InputText("hello"))).ToList();
        var responses = engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions { OutputSize = 2 });
        Assert.Equal(2, responses.Count);
        Assert.All(responses, r => Assert.Equal(2, r.Embedding.Length));
        var e = Status(() => engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions { OutputSize = 5 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be larger than default output embedding size", e.Message);
        e = Status(() => engine.ComputeEmbeddingBatch(contents, new EmbeddingOptions { OutputSize = -1 }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be negative", e.Message);
    }

    [Theory]
    [InlineData(null, 2520)]
    // max_num_patches = vision_tokens_per_image (70) * pooling_kernel_size^2 (9).
    [InlineData(70, 630)]
    public void ComputeEmbeddingWithRawImage(int? visionTokensPerImage, int expectedMaxNumPatches)
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var executor = new FakeEmbeddingExecutor();
        var preprocessor = new FakeImagePreprocessor(imageTensor);
        using var engine = FakeEngine(executor, vision: new FakeVisionExecutor(), specialTokens: new SpecialTokens(), imagePreprocessor: preprocessor,
            parameter: PatchifyParameter());
        engine.ComputeEmbedding(Contents(new InputImage("raw_image_bytes"u8.ToArray())),
            new EmbeddingOptions { InsertSpecialTokens = false, VisionTokensPerImage = visionTokensPerImage });
        Assert.Equal([-1, -1, -1, -1], executor.LastTokenIds);
        var patchify = preprocessor.LastParameter!.Patchify!;
        Assert.Equal(16, patchify.PatchWidth);
        Assert.Equal(16, patchify.PatchHeight);
        Assert.Equal(expectedMaxNumPatches, patchify.MaxNumPatches);
        Assert.Equal(3, patchify.PoolingKernelSize);
    }

    [Fact]
    public void ComputeEmbeddingWithInvalidVisionTokensPerImageFails()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), vision: new FakeVisionExecutor(), imagePreprocessor: new FakeImagePreprocessor(imageTensor),
            parameter: PatchifyParameter());
        var contents = Contents(new InputImage("raw_image_bytes"u8.ToArray()));
        Assert.Equal(StatusCode.InvalidArgument, Status(() => engine.ComputeEmbedding(contents, new EmbeddingOptions { VisionTokensPerImage = 0 })).Code);
        Assert.Equal(StatusCode.InvalidArgument, Status(() => engine.ComputeEmbedding(contents, new EmbeddingOptions { VisionTokensPerImage = -5 })).Code);
    }

    [Fact]
    public void ComputeEmbeddingWithRawImageNoPreprocessorFails()
    {
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), vision: new FakeVisionExecutor(), parameter: new ImagePreprocessParameter());
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputImage("raw_image_bytes"u8.ToArray())), new EmbeddingOptions()));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Image preprocessor is not available", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingWithRawImageNoPreprocessParameterFails()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), vision: new FakeVisionExecutor(), imagePreprocessor: new FakeImagePreprocessor(imageTensor));
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputImage("raw_image_bytes"u8.ToArray())), new EmbeddingOptions()));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Image preprocess parameter is not available", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingWithRawImageAndInsertSpecialTokens()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, vision: new FakeVisionExecutor(), specialTokens: ImageTokens(),
            imagePreprocessor: new FakeImagePreprocessor(imageTensor), parameter: PatchifyParameter());
        engine.ComputeEmbedding(Contents(new InputImage("raw_image_bytes"u8.ToArray())), new EmbeddingOptions { InsertSpecialTokens = true });
        Assert.Equal([101, -1, -1, -1, -1, 102], executor.LastTokenIds);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ComputeEmbeddingWithInsertSpecialTokensAudio(bool insertSpecialTokens)
    {
        using var audioTensor = CreateDummyTensorBuffer(1, 1, 100, 80);
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, audio: new FakeAudioExecutor(), specialTokens: AudioTokens());
        engine.ComputeEmbedding(Contents(new InputAudio(audioTensor)), new EmbeddingOptions { InsertSpecialTokens = insertSpecialTokens });
        Assert.Equal(insertSpecialTokens ? [201, -2, -2, -2, 202] : [-2, -2, -2], executor.LastTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensMultimodal()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        using var audioTensor = CreateDummyTensorBuffer(1, 1, 100, 80);
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["hello"] = [1, 2];
        var executor = new FakeEmbeddingExecutor();
        var special = ImageTokens();
        special.StartOfAudioTokenIds = [201];
        special.EndOfAudioTokenIds = [202];
        using var engine = FakeEngine(executor, tokenizer, new FakeVisionExecutor(), new FakeAudioExecutor(), specialTokens: special);
        engine.ComputeEmbedding(Contents(new InputText("hello"), new InputImage(imageTensor), new InputAudio(audioTensor)),
            new EmbeddingOptions { InsertSpecialTokens = true });
        Assert.Equal([1, 2, 101, -1, -1, -1, -1, 102, 201, -2, -2, -2, 202], executor.LastTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensImageEndOfVisionSubmodel()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, vision: new FakeVisionExecutor(), specialTokens: ImageTokens(hasEndOfVisionModel: true));
        engine.ComputeEmbedding(Contents(new InputImage(imageTensor)), new EmbeddingOptions { InsertSpecialTokens = true });
        Assert.Equal([101, -1, -1, -1, -1, -3], executor.LastTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensAudioEndOfAudioSubmodel()
    {
        using var audioTensor = CreateDummyTensorBuffer(1, 1, 100, 80);
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, audio: new FakeAudioExecutor(), specialTokens: AudioTokens(hasEndOfAudioModel: true));
        engine.ComputeEmbedding(Contents(new InputAudio(audioTensor)), new EmbeddingOptions { InsertSpecialTokens = true });
        Assert.Equal([201, -2, -2, -2, -4], executor.LastTokenIds);
    }

    private static (EmbeddingEngineImpl Engine, FakeEmbeddingExecutor Executor) BosEosEngine()
    {
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["hello"] = [10, 11];
        var executor = new FakeEmbeddingExecutor();
        return (FakeEngine(executor, tokenizer, specialTokens: new SpecialTokens { BosTokenIds = [2], EosTokenIds = [1] }), executor);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensBosEosTrue()
    {
        var (engine, executor) = BosEosEngine();
        using (engine) engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { InsertSpecialTokens = true });
        Assert.Equal([2, 10, 11, 1], executor.LastTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensBosEosFalse()
    {
        var (engine, executor) = BosEosEngine();
        using (engine) engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions { InsertSpecialTokens = false });
        Assert.Equal([10, 11], executor.LastTokenIds);
        Assert.Empty(executor.LastOptions.EosTokenIds);
    }

    [Fact]
    public void ComputeEmbeddingWithInsertSpecialTokensPassesEosTokenIdsToExecutor()
    {
        var (engine, executor) = BosEosEngine();
        using (engine)
            engine.ComputeEmbedding(Contents(new InputText("hello")),
                new EmbeddingOptions { InsertSpecialTokens = true, InputOverflowStrategy = InputOverflowStrategy.Truncate });
        Assert.Equal([2, 10, 11, 1], executor.LastTokenIds);
        Assert.Equal([1], executor.LastOptions.EosTokenIds);
        Assert.Equal(InputOverflowStrategy.Truncate, executor.LastOptions.InputOverflowStrategy);
    }

    // ---------------------------------------------------------------- metadata

    private static EmbeddingMetadata SpecialTokensMetadata()
    {
        var metadata = new EmbeddingMetadata
        {
            BosToken = new TokenUnion { TokenIds = new TokenIds { Ids = { 2 } } },
            EosToken = new TokenUnion { TokenStr = "<eos>" },
            EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType { EmbeddingGemmaV2 = new EmbeddingGemmaV2() },
        };
        var gemma = metadata.EmbeddingModelType.EmbeddingGemmaV2;
        gemma.StartOfImageToken = new TokenUnion { TokenIds = new TokenIds { Ids = { 101 } } };
        gemma.EndOfImageToken = new TokenUnion { TokenStr = "<image|>" };
        gemma.StartOfAudioToken = new TokenUnion { TokenStr = "<|audio>" };
        gemma.EndOfAudioToken = new TokenUnion { TokenIds = new TokenIds { Ids = { 202 } } };
        return metadata;
    }

    [Fact]
    public void CreateWithEmbeddingMetadataExtractsSpecialTokens()
    {
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["<eos>"] = [1];
        tokenizer.Ids["<image|>"] = [102];
        tokenizer.Ids["<|audio>"] = [201];
        var settings = Settings();
        settings.SetEmbeddingMetadata(SpecialTokensMetadata());
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings, tokenizer);
        var special = engine.GetSpecialTokens();
        Assert.Equal([2], special.BosTokenIds);
        Assert.Equal([1], special.EosTokenIds);
        Assert.Equal([101], special.StartOfImageTokenIds);
        Assert.Equal([102], special.EndOfImageTokenIds);
        Assert.Equal([201], special.StartOfAudioTokenIds);
        Assert.Equal([202], special.EndOfAudioTokenIds);
    }

    [Fact]
    public void CreateWithNullTokenizerDoesNotExtractSpecialTokens()
    {
        var settings = Settings();
        settings.SetEmbeddingMetadata(SpecialTokensMetadata());
        using var engine = (EmbeddingEngineImpl)EmbeddingEngineImpl.Create(CreateTestModelResources(ModelPath), LiteRT.Environment.Create(), settings);
        var special = engine.GetSpecialTokens();
        Assert.Empty(special.BosTokenIds);
        Assert.Empty(special.EosTokenIds);
        Assert.Empty(special.StartOfImageTokenIds);
        Assert.Empty(special.EndOfImageTokenIds);
        Assert.Empty(special.StartOfAudioTokenIds);
        Assert.Empty(special.EndOfAudioTokenIds);
    }

    [Fact]
    public void CreateWithEmbeddingMetadataExtractsImagePreprocessParameter()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType
        {
            EmbeddingGemmaV2 = new EmbeddingGemmaV2 { PatchWidth = 16, PatchHeight = 16, MaxNumPatches = 2520, PoolingKernelSize = 3 },
        };
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.NotNull(engine.GetImagePreprocessor());
        var patchify = engine.GetImagePreprocessParameter()!.Patchify!;
        Assert.Equal(16, patchify.PatchWidth);
        Assert.Equal(16, patchify.PatchHeight);
        Assert.Equal(2520, patchify.MaxNumPatches);
        Assert.Equal(3, patchify.PoolingKernelSize);
    }

    [Fact]
    public void CreateWithEmbeddingMetadataExtractsAudioPreprocessor()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().AudioPreprocessor = new Litert.Lm.Proto.AudioPreprocessorConfig
        {
            Miniaudio = new MiniAudioPreprocessorConfig
            {
                SampleRateHz = 16000, NumChannels = 1, FrameLength = 320, HopLength = 160, FftLength = 512, InputScale = 1.0f,
                PreEmphasisFactor = 0.0f, NumMelBins = 128, MelLowHz = 0.0f, MelHighHz = 8000.0f, MelFloor = 1e-3f, NormalizeMel = false,
                AddFloorToMelBeforeLog = true, SemicausalPadding = true, NonZeroHanning = false, PeriodicHanning = true,
                FftPaddingType = MiniAudioPreprocessorConfig.Types.FftPaddingType.Center, SkipMelSpectrogramExtraction = false,
            },
        };
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.NotNull(engine.GetAudioPreprocessor());
    }

    [Fact]
    public void CreateWithEmbeddingGemmaV2WithoutAudioConfigUsesDefaultGemma4Config()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType { EmbeddingGemmaV2 = new EmbeddingGemmaV2() };
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.NotNull(engine.GetAudioPreprocessor());
    }

    [Fact]
    public void CreateWithoutAudioParametersDoesNotInitializeAudioPreprocessor()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType { GenericModel = new GenericEmbeddingModel() };
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.Null(engine.GetAudioPreprocessor());
    }

    [Fact]
    public void CreateWithoutVisionParametersDoesNotInitializeImagePreprocessor()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata();
        using var engine = (EmbeddingEngineImpl)CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.Null(engine.GetImagePreprocessor());
        Assert.Null(engine.GetImagePreprocessParameter());
    }

    [Fact]
    public void ProfilingBenchmarkInfoAutoRecordsExecutorStats()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        using var audioTensor = CreateDummyTensorBuffer(1, 1, 100, 80);
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["hello"] = [1, 2];
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), tokenizer, new FakeVisionExecutor(), new FakeAudioExecutor(),
            new BenchmarkInfo(new BenchmarkParams()), new SpecialTokens());
        engine.ComputeEmbedding(Contents(new InputText("hello"), new InputImage(imageTensor), new InputAudio(audioTensor)),
            new EmbeddingOptions { InsertSpecialTokens = false });
        var stats = engine.GetBenchmarkInfo()!.GetExecutorStats()!;
        Assert.Equal("Embedding", stats.ModuleName);
        Assert.Equal(TimeSpan.FromMilliseconds(10), stats.TotalLatency);
        Assert.Equal(2, stats.Substats.Count);
        Assert.Equal("Vision", stats.Substats[0].ModuleName);
        Assert.Equal(TimeSpan.FromMilliseconds(5), stats.Substats[0].TotalLatency);
        Assert.Equal("Audio", stats.Substats[1].ModuleName);
        Assert.Equal(TimeSpan.FromMilliseconds(3), stats.Substats[1].TotalLatency);
    }

    // ---------------------------------------------------------------- signature selection

    private static SelectedTextSignaturesInfo? CreateAndGetTextSignatures(EmbeddingEngineSettings settings, EmbeddingMetadata? resourceMetadata = null)
    {
        ModelResources resources = CreateTestModelResources(ModelPath);
        if (resourceMetadata is not null) resources = new FakeEmbeddingEngineResources(resources, overrideMetadata: true, metadata: resourceMetadata);
        using var engine = CreateEngine(resources, settings);
        return engine.GetSelectedTextSignaturesInfo();
    }

    [Fact]
    public void CreateWithMaxInputLengthAutoSelectsSignatures()
    {
        var settings = Settings();
        settings.MaxInputLength = 128;
        var resources = CreateTestModelResources(ModelPath);
        using var engine = CreateEngine(resources, settings);
        Assert.NotEmpty(engine.GetSelectedTextSignaturesInfo()!.SignatureNames);
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
    }

    [Fact]
    public void CreateWithMetadataMaxInputLengthAutoSelectsSignatures()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MaxInputLength = 128;
        Assert.NotEmpty(CreateAndGetTextSignatures(settings)!.SignatureNames);
    }

    [Fact]
    public void CreateWithResourceMetadataMaxInputLengthAutoSelectsSignatures() =>
        Assert.NotEmpty(CreateAndGetTextSignatures(Settings(), new EmbeddingMetadata { MaxInputLength = 128 })!.SignatureNames);

    [Fact]
    public void CreateWithSettingsMaxInputLengthOverridesMetadata()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MaxInputLength = 64;
        settings.MaxInputLength = 128;
        Assert.NotEmpty(CreateAndGetTextSignatures(settings)!.SignatureNames);
    }

    [Fact]
    public void CreateWithInvalidMetadataMaxInputLengthReturnsError()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MaxInputLength = -1;
        Assert.Equal(StatusCode.InvalidArgument, Status(() => CreateAndGetTextSignatures(settings)).Code);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CreateWithMetadataMinInputLengthAutoSelectsSignatures(bool fromResources)
    {
        var settings = Settings();
        SelectedTextSignaturesInfo info;
        if (fromResources)
        {
            info = CreateAndGetTextSignatures(settings, new EmbeddingMetadata { MinInputLength = 128 })!;
        }
        else
        {
            settings.GetMutableEmbeddingMetadata().MinInputLength = 128;
            info = CreateAndGetTextSignatures(settings)!;
        }
        Assert.NotEmpty(info.SignatureNames);
        Assert.All(info.SignatureLengths, l => Assert.True(l >= 128));
    }

    [Fact]
    public void CreateWithSettingsMinInputLengthOverridesMetadata()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MinInputLength = 64;
        settings.MinInputLength = 128;
        var info = CreateAndGetTextSignatures(settings)!;
        Assert.NotEmpty(info.SignatureNames);
        Assert.All(info.SignatureLengths, l => Assert.True(l >= 128));
    }

    [Fact]
    public void CreateWithZeroMetadataMinInputLengthAutoSelectsSignatures()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MinInputLength = 0;
        Assert.NotEmpty(CreateAndGetTextSignatures(settings)!.SignatureNames);
    }

    [Fact]
    public void CreateWithInvalidMetadataMinInputLengthReturnsError()
    {
        var settings = Settings();
        settings.GetMutableEmbeddingMetadata().MinInputLength = -1;
        Assert.Equal(StatusCode.InvalidArgument, Status(() => CreateAndGetTextSignatures(settings)).Code);
    }

    [Fact]
    public void CreateWithoutAutoSelectionHasNullSignaturesInfo()
    {
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), Settings());
        Assert.Null(engine.GetSelectedTextSignaturesInfo());
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
    }

    [Fact]
    public void CreateWithInvalidMaxInputLengthReturnsError()
    {
        var settings = Settings();
        settings.MaxInputLength = 0;
        Assert.Equal(StatusCode.InvalidArgument, Status(() => CreateEngine(CreateTestModelResources(ModelPath), settings)).Code);
    }

    [Fact]
    public void CreateWithVisionTokensPerImageWithoutVisionBackendReturnsError()
    {
        var settings = Settings();
        settings.VisionTokensPerImage = 70;
        Assert.Equal(StatusCode.FailedPrecondition, Status(() => CreateEngine(CreateTestModelResources(ModelPath), settings)).Code);
    }

    [Fact]
    public void CreateWithInvalidVisionTokensPerImageReturnsError()
    {
        var settings = Settings(Backend.Cpu);
        settings.VisionTokensPerImage = 0;
        Assert.Equal(StatusCode.InvalidArgument, Status(() => CreateEngine(CreateTestModelResources(ModelPath), settings)).Code);
    }

    [Fact]
    public void CreateWithVisionTokensPerImageSucceedsIfNoVisionModel()
    {
        // The value may come from the model metadata, so a text-only model stays usable.
        var settings = Settings(Backend.Cpu);
        settings.VisionTokensPerImage = 70;
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings, HelloWorldTokenizer());
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
        Assert.NotEmpty(engine.ComputeEmbedding(Contents(new InputText("hello")), new EmbeddingOptions()).Embedding);
    }

    [Fact]
    public void CreateWithVisionTokensExceedingVisionAdapterSignaturesReturnsError()
    {
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_280"], [280], 64));
        using var adapterModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["adapter_70"], [70], 64));
        var settings = Settings(Backend.Cpu);
        settings.VisionTokensPerImage = 100;
        var e = Status(() => CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel,
            visionAdapterModel: adapterModel), settings));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum available signature length", e.Message);
    }

    [Fact]
    public void ComputeEmbeddingWithBenchmarkEnabledImageInput()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        using var engine = FakeEngine(new FakeEmbeddingExecutor(), vision: new FakeVisionExecutor(), benchmarkInfo: new BenchmarkInfo(new BenchmarkParams()),
            specialTokens: new SpecialTokens(), imagePreprocessor: new FakeImagePreprocessor(imageTensor), parameter: PatchifyParameter());
        engine.ComputeEmbedding(Contents(new InputImage("raw_image_bytes"u8.ToArray())), new EmbeddingOptions { InsertSpecialTokens = false });
        var marks = engine.GetBenchmarkInfo()!.GetMarkDurations();
        Assert.Contains("image_preprocessor", marks.Keys);
        Assert.Contains("vision_executor", marks.Keys);
    }

    [Fact]
    public void ComputeEmbeddingWithBenchmarkPrefillTokensMultimodal()
    {
        using var imageTensor = CreateDummyTensorBuffer(1, 224, 224, 3);
        var tokenizer = new FakeTokenizer();
        tokenizer.Ids["hello"] = [1, 2, 3];
        var executor = new FakeEmbeddingExecutor();
        using var engine = FakeEngine(executor, tokenizer, new FakeVisionExecutor(), benchmarkInfo: new BenchmarkInfo(new BenchmarkParams { NumPrefillTokens = 5 }),
            specialTokens: new SpecialTokens(), imagePreprocessor: new FakeImagePreprocessor(imageTensor), parameter: PatchifyParameter());
        engine.ComputeEmbedding(Contents(new InputText("hello"), new InputImage("raw_image_bytes"u8.ToArray())), new EmbeddingOptions { InsertSpecialTokens = false });
        // The text's 3 tokens are resized to 5, and the image adds 4 soft tokens; the total is not truncated.
        Assert.Equal(9, executor.LastTokenIds.Length);
        var info = engine.GetBenchmarkInfo()!;
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(9, info.GetPrefillTurn(0).NumTokens);
    }

    private static EmbeddingMetadata GemmaV2Metadata(int maxNumPatches, int poolingKernelSize = 0) => new()
    {
        EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType
        {
            EmbeddingGemmaV2 = new EmbeddingGemmaV2 { MaxNumPatches = maxNumPatches, PoolingKernelSize = poolingKernelSize },
        },
    };

    [Fact]
    public void CreateWithMetadataMaxNumPatchesWithVisionBackendSucceedsIfNoVisionModel()
    {
        // Vision metadata on a model without a vision encoder must not prevent text-only use.
        var settings = Settings(Backend.Cpu);
        settings.SetEmbeddingMetadata(GemmaV2Metadata(630, 3));
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
        // ComputeEmbedding() wraps the precondition failure as INTERNAL.
        var e = Status(() => engine.ComputeEmbedding(Contents(new InputImage("dummy"u8.ToArray())), new EmbeddingOptions()));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("Vision executor is not available", e.Message);
    }

    [Fact]
    public void CreateWithMetadataMaxNumPatchesWithoutVisionBackendIgnoresVisionSignatures()
    {
        var settings = Settings();
        settings.SetEmbeddingMetadata(GemmaV2Metadata(630, 3));
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
    }

    [Fact]
    public void CreateWithZeroMetadataMaxNumPatchesDoesNotSetVisionTokens()
    {
        var settings = Settings();
        settings.SetEmbeddingMetadata(GemmaV2Metadata(0, 3));
        using var engine = CreateEngine(CreateTestModelResources(ModelPath), settings);
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
    }

    [Fact]
    public void CreateWithMetadataMaxNumPatchesDefaultsPoolingKernelSize()
    {
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_280"], [280], 64));
        var settings = Settings(Backend.Cpu);
        settings.SetEmbeddingMetadata(GemmaV2Metadata(2520));
        using var engine = CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel), settings);
        var info = engine.GetSelectedVisionSignatureInfo()!;
        Assert.Equal(280, info.MaxSignatureLength);
        Assert.Equal([280], info.SignatureLengths);
        Assert.Equal(2520, info.MaxNumPatches);
    }

    [Fact]
    public void CreateWithMaxInputLengthExceedingAvailableSignaturesReturnsError()
    {
        var settings = Settings();
        settings.MaxInputLength = 1000;
        var e = Status(() => CreateEngine(CreateTestModelResources(ModelPath), settings));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum available signature length", e.Message);
    }

    [Fact]
    public void CreateWithVisionTokensExceedingVisionEncoderSignaturesReturnsError()
    {
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_70"], [70], 64));
        var settings = Settings(Backend.Cpu);
        settings.VisionTokensPerImage = 100;
        var e = Status(() => CreateEngine(new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel), settings));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("exceeds maximum available signature length", e.Message);
    }

    /// <summary>Port of <c>CreateAndGetSelectedVisionSignatureLengths</c>: an engine on a vision encoder with 70, 140 and
    /// 280 token signatures.</summary>
    private static IReadOnlyList<int> CreateAndGetSelectedVisionSignatureLengths(int? visionTokensPerImage, int? minVisionTokensPerImage,
        bool lazyLoadMultimodalEncoders = false, Backend visionBackend = Backend.Cpu, EmbeddingMetadata? metadata = null)
    {
        using var visionModel = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(["vision_70", "vision_140", "vision_280"], [70, 140, 280], 64));
        var resources = new FakeEmbeddingEngineResources(CreateTestModelResources(ModelPath), visionModel: visionModel);
        var settings = EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(ModelPath), Backend.Cpu, visionBackend);
        if (metadata is not null) settings.SetEmbeddingMetadata(metadata);
        settings.VisionTokensPerImage = visionTokensPerImage;
        settings.MinVisionTokensPerImage = minVisionTokensPerImage;
        settings.LazyLoadMultimodalEncoders = lazyLoadMultimodalEncoders;
        using var engine = CreateEngine(resources, settings);
        if (lazyLoadMultimodalEncoders)
        {
            // The vision signatures are selected when the first image is processed (the port's vision executor only
            // compiles on the CPU, which is why GPU / NPU use lazy loading here like upstream).
            try { engine.ComputeEmbedding(Contents(new InputImage("dummy"u8.ToArray())), new EmbeddingOptions()); } catch (LiteRtLmException) { }
        }
        return engine.GetSelectedVisionSignatureInfo()?.SignatureLengths ?? throw LiteRtLmException.NotFound("No vision signatures were selected.");
    }

    [Fact]
    public void CreateWithoutMinVisionTokensLoadsAllSmallerVisionSignatures() =>
        Assert.Equal([70, 140, 280], CreateAndGetSelectedVisionSignatureLengths(280, null));

    [Fact]
    public void CreateOnGpuWithoutMinVisionTokensLoadsAllSmallerVisionSignatures() =>
        Assert.Equal([70, 140, 280], CreateAndGetSelectedVisionSignatureLengths(280, null, true, Backend.Gpu));

    [Fact]
    public void CreateOnNpuWithoutMinVisionTokensLoadsSingleSignature()
    {
        Assert.Equal([280], CreateAndGetSelectedVisionSignatureLengths(280, null, true, Backend.Npu));
        // A budget between signature capacities selects only the smallest signature that fits it.
        Assert.Equal([140], CreateAndGetSelectedVisionSignatureLengths(100, null, true, Backend.Npu));
    }

    [Fact]
    public void CreateOnNpuWithZeroMinVisionTokensLoadsAllSmallerSignatures() =>
        Assert.Equal([70, 140, 280], CreateAndGetSelectedVisionSignatureLengths(280, 0, true, Backend.Npu));

    [Fact]
    public void CreateOnNpuWithExplicitMinVisionTokensRespectsOverride() =>
        Assert.Equal([140, 280], CreateAndGetSelectedVisionSignatureLengths(280, 140, true, Backend.Npu));

    [Fact]
    public void CreateOnNpuWithMetadataVisionTokensLoadsSingleSignature()
    {
        // 2520 patches with a 3x3 pooling kernel gives 280 vision tokens per image.
        var metadata = new EmbeddingMetadata
        {
            EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType { EmbeddingGemmaV2 = new EmbeddingGemmaV2 { MaxNumPatches = 2520, PoolingKernelSize = 3 } },
        };
        Assert.Equal([280], CreateAndGetSelectedVisionSignatureLengths(null, null, true, Backend.Npu, metadata));
    }

    [Fact]
    public void CreateWithMinVisionTokensSkipsSmallerVisionSignatures() =>
        Assert.Equal([140, 280], CreateAndGetSelectedVisionSignatureLengths(280, 140));

    [Fact]
    public void CreateWithMinVisionTokensEqualToVisionTokensLoadsSingleSignature() =>
        Assert.Equal([140], CreateAndGetSelectedVisionSignatureLengths(140, 140));

    [Fact]
    public void LazyLoadMultimodalEncodersAppliesMinVisionTokensOnFirstImage() =>
        Assert.Equal([140, 280], CreateAndGetSelectedVisionSignatureLengths(280, 140, true));

    [Fact]
    public void CreateWithMinVisionTokensGreaterThanVisionTokensReturnsError()
    {
        var e = Status(() => CreateAndGetSelectedVisionSignatureLengths(140, 280));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("cannot be greater than vision_tokens_per_image", e.Message);
    }

    [Fact]
    public void CreateWithMinVisionTokensGreaterThanMetadataVisionTokensReturnsError()
    {
        var settings = Settings(Backend.Cpu);
        // 630 patches with a 3x3 pooling kernel gives 70 vision tokens per image.
        settings.GetMutableEmbeddingMetadata().EmbeddingModelType = new Litert.Lm.Proto.EmbeddingModelType
        {
            EmbeddingGemmaV2 = new EmbeddingGemmaV2 { MaxNumPatches = 630, PoolingKernelSize = 3 },
        };
        settings.MinVisionTokensPerImage = 140;
        var e = Status(() => CreateEngine(CreateTestModelResources(ModelPath), settings));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("min_vision_tokens_per_image (140) cannot be greater than vision_tokens_per_image (70)", e.Message);
    }

    [Fact]
    public void DummyVisionModelDeclaredOutputShapeMatchesRuntimeShape()
    {
        using var env = LiteRT.Environment.Create();
        foreach (var (keys, numTokens, featureDim, channels) in new (string[], int[], int, int)[]
                 { (["vision_70", "vision_140"], [70, 140], 64, 3), (["vision_70"], [70], 512, 512) })
        {
            using var model = Model.CreateFromBuffer(BuildDummyVisionModelBuffer(keys, numTokens, featureDim, channels));
            using var compiled = CompiledModel.Create(env, model, new Options { HardwareAccelerators = HardwareAccelerator.Cpu });
            for (int i = 0; i < keys.Length; i++)
            {
                Assert.Equal([1, numTokens[i], featureDim], model.GetOutputTensorType(i, "features").Layout.Dimensions.ToArray());
                var inputs = compiled.CreateInputBuffers(i);
                var outputs = compiled.CreateOutputBuffers(i);
                compiled.Run(i, inputs, outputs);
                Assert.Equal([1, numTokens[i], featureDim], outputs[0].TensorType.Layout.Dimensions.ToArray());
                foreach (var b in inputs.Concat(outputs)) b.Dispose();
            }
        }
    }
}
