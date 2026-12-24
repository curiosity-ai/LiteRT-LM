// Port of the external weight cases of runtime/executor/litert_compiled_model_executor_utils_test.cc
// (GetExternalWeightResources_*, InitializeEmbeddingLookupsEndOfMultiModalTest.ResolvesExternalWeights,
// SetExternalWeightOptions_NoExternalWeights) with upstream's FakeExternalWeightModelResources and
// BuildModelWithExternalBufferGroups (TfLiteTestModels). The externalized end-of-multimodal model comes from
// ExternalWeightTestModels.
// Port addition: SetExternalWeightOptions_SectionPresent checks the branch upstream leaves untested (because of its heap
// checker): the options carry the section and the returned file.
// Not ported as an end-to-end case: test_lm_external_weights.litertlm, whose model names its external buffer group
// "weights.bin" (not "tflite_weights"), so GetExternalWeightResources skips it upstream too; only its sections are
// tested (ModelResourcesTests.InitializeWithExternalWeights).
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public sealed class ExecutorExternalWeightsTests
{
    /// <summary>Port of <c>FakeExternalWeightModelResources</c>: a configurable weight-section lookup and backing file.
    /// <paramref name="sectionOffset"/> returns the section, or throws the lookup's error.</summary>
    private sealed class FakeExternalWeightModelResources(Func<(long, long)> sectionOffset, ScopedFile? scopedFile) : ModelResources
    {
        private byte[]? _modelBuffer;
        private readonly Dictionary<LlmModelType, Model> _models = [];
        private readonly Dictionary<LlmModelType, byte[]> _modelBuffers = [];
        private readonly Dictionary<LlmModelType, (long, long)> _weightsSections = [];

        public void SetModelBuffer(byte[] modelBuffer) => _modelBuffer = modelBuffer;

        public void SetModel(LlmModelType modelType, Model model, byte[] modelBuffer)
        {
            _models[modelType] = model;
            _modelBuffers[modelType] = modelBuffer;
        }

        public void SetWeightsSection(LlmModelType modelType, (long, long) offsets) => _weightsSections[modelType] = offsets;

        public override bool HasTFLiteModel(LlmModelType modelType) => _models.ContainsKey(modelType);

        public override (long Begin, long End) GetWeightsSectionOffset(LlmModelType modelType) =>
            _weightsSections.TryGetValue(modelType, out var s) ? s : sectionOffset();

        public override ScopedFile GetScopedFile() => scopedFile ?? throw LiteRtLmException.Unimplemented("No scoped file.");

        public override Model GetTFLiteModel(LlmModelType modelType) =>
            _models.TryGetValue(modelType, out var m) ? m : throw LiteRtLmException.Unimplemented("Unimplemented");

        public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) =>
            _modelBuffers.TryGetValue(modelType, out var b) ? b : _modelBuffer ?? throw LiteRtLmException.Unimplemented("Unimplemented");

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("Unimplemented");

        public override Litert.Lm.Proto.LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("Unimplemented");

        protected override void Dispose(bool disposing) => scopedFile?.Dispose();
    }

    private static string TestModelPath() => TestData.Runtime("test_lm.task");

    private static Func<(long, long)> Section(long begin, long end) => () => (begin, end);

    private static Func<(long, long)> Error(LiteRtLmException e) => () => throw e;

    [Fact]
    public void GetExternalWeightResources_SectionNotFound()
    {
        // A missing section means the model simply has no external weights.
        using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.NotFound("No weights section.")), null);
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        Assert.Null(externalWeights.ScopedFile);
        Assert.Empty(externalWeights.Sections);
    }

    [Fact]
    public void GetExternalWeightResources_SectionUnimplemented()
    {
        using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.Unimplemented("Not supported.")), null);
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        Assert.Null(externalWeights.ScopedFile);
        Assert.Empty(externalWeights.Sections);
    }

    [Fact]
    public void GetExternalWeightResources_SectionErrorPropagated()
    {
        using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.InvalidArgument("Bad section.")), null);
        var e = Assert.Throws<LiteRtLmException>(() => ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void GetExternalWeightResources_SectionPresent()
    {
        // The section spans the byte range [100, 250), i.e. offset 100, length 150.
        using var resources = new FakeExternalWeightModelResources(Section(100, 250), ScopedFile.Open(TestModelPath()));
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        using var file = externalWeights.ScopedFile;
        Assert.NotNull(file);
        Assert.True(file!.IsValid);
        // A duplicate: the resources keep their own file.
        Assert.NotSame(resources.GetScopedFile(), file);
        Assert.Equal(new ScopedWeightSection(100, 150), externalWeights.Sections["tflite_weights"]);
    }

    [Theory]
    [InlineData(100, 100)]
    [InlineData(250, 100)]
    public void GetExternalWeightResources_EmptyOrInvertedSectionIsRejected(long begin, long end)
    {
        using var resources = new FakeExternalWeightModelResources(Section(begin, end), ScopedFile.Open(TestModelPath()));
        var e = Assert.Throws<LiteRtLmException>(() => ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("empty or invalid TFLiteWeights section", e.Message);
    }

    [Fact]
    public void GetExternalWeightResources_ModelWithoutExternalBuffersIgnoresSections()
    {
        using var resources = new FakeExternalWeightModelResources(Section(100, 250), ScopedFile.Open(TestModelPath()));
        // A model with embedded weights declares no external buffer groups.
        resources.SetModelBuffer(TfLiteTestModels.BuildModelWithExternalBufferGroups());
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        Assert.Null(externalWeights.ScopedFile);
        Assert.Empty(externalWeights.Sections);
    }

    [Fact]
    public void GetExternalWeightResources_MapsOtherModelWeightGroup()
    {
        using var resources = new FakeExternalWeightModelResources(Section(100, 250), ScopedFile.Open(TestModelPath()));
        // "tflite_weights" resolves to the model's own TFLiteWeights section and "tflite_weights:<model_type>" to the
        // TFLiteWeights section of that model.
        resources.SetModelBuffer(TfLiteTestModels.BuildModelWithExternalBufferGroups("tflite_weights", "tflite_weights:tf_lite_embedder"));
        resources.SetWeightsSection(LlmModelType.TfLiteEmbedder, (1000, 1600));
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        using var file = externalWeights.ScopedFile;
        Assert.True(file!.IsValid);
        Assert.Equal(2, externalWeights.Sections.Count);
        Assert.Equal(new ScopedWeightSection(100, 150), externalWeights.Sections["tflite_weights"]);
        Assert.Equal(new ScopedWeightSection(1000, 600), externalWeights.Sections["tflite_weights:tf_lite_embedder"]);
    }

    [Fact]
    public void GetExternalWeightResources_OtherModelWeightGroupOnly()
    {
        // E.g. an embedder whose only large weight is stored in the prefill/decode model's TFLiteWeights section.
        using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.NotFound("No weights section.")),
            ScopedFile.Open(TestModelPath()));
        resources.SetModelBuffer(TfLiteTestModels.BuildModelWithExternalBufferGroups("tflite_weights:tf_lite_prefill_decode"));
        resources.SetWeightsSection(LlmModelType.TfLitePrefillDecode, (1000, 1600));
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLiteEmbedder);
        using var file = externalWeights.ScopedFile;
        Assert.NotNull(file);
        Assert.Single(externalWeights.Sections);
        Assert.Equal(new ScopedWeightSection(1000, 600), externalWeights.Sections["tflite_weights:tf_lite_prefill_decode"]);
    }

    [Theory]
    [InlineData(LlmModelType.TfLiteEndOfAudio, MultiModalSpecialTokens.AudioEnd)]
    [InlineData(LlmModelType.TfLiteEndOfVision, MultiModalSpecialTokens.VisionEnd)]
    public void InitializeEmbeddingLookupsEndOfMultiModal_ResolvesExternalWeights(LlmModelType modelType, int endToken)
    {
        string componentsTestdata = Path.Combine(TestData.Root, "runtime", "components", "testdata");
        string embedderPath = Path.Combine(componentsTestdata, "dummy_embedding_cpu_model.tflite");
        var embedderBytes = File.ReadAllBytes(embedderPath);
        using var embedderModel = Model.CreateFromFile(embedderPath);
        // The end-of-multimodal model's constants live in the embedder's external weight group.
        var eoaBytes = ExternalWeightTestModels.ModelBytes;
        using var eoaModel = Model.CreateFromBuffer(eoaBytes);
        string weightsPath = ExternalWeightTestModels.WriteWeightsFile("eoa_shared_weights");
        try
        {
            // The end-of-multimodal model has no own weights section; its weights live in TF_LITE_EMBEDDER's weights
            // section while TF_LITE_EMBEDDER itself has no external buffers.
            using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.NotFound("No weights section.")),
                ScopedFile.Open(weightsPath));
            resources.SetModel(LlmModelType.TfLiteEmbedder, embedderModel, embedderBytes);
            resources.SetModel(modelType, eoaModel, eoaBytes);
            resources.SetWeightsSection(LlmModelType.TfLiteEmbedder, (0, ExternalWeightTestModels.ExternalWeights.Length));

            using var env = LiteRT.Environment.Create();
            var (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(env, resources);
            using var _ = embeddingLookup;
            Assert.NotNull(embeddingLookup);
            Assert.Null(perLayerEmbeddingLookup);
            ExternalWeightTestModels.AssertEndOfMultiModalEmbedding(embeddingLookup!.LookupPrefill(endToken));
        }
        finally
        {
            File.Delete(weightsPath);
        }
    }

    [Fact]
    public void GetExternalWeightResources_UnsupportedGroupIsSkipped()
    {
        using var resources = new FakeExternalWeightModelResources(Section(100, 250), ScopedFile.Open(TestModelPath()));
        // "tflite_weightsfoo" lacks the ':' separator and must not be treated as a reference to model type "foo".
        resources.SetModelBuffer(TfLiteTestModels.BuildModelWithExternalBufferGroups("tflite_weights", "unsupported", "tflite_weightsfoo"));
        var externalWeights = ExecutorUtils.GetExternalWeightResources(resources, LlmModelType.TfLitePrefillDecode);
        using var file = externalWeights.ScopedFile;
        Assert.Single(externalWeights.Sections);
        Assert.True(externalWeights.Sections.ContainsKey("tflite_weights"));
    }

    [Fact]
    public void SetExternalWeightOptions_NoExternalWeights()
    {
        var compilationOptions = new Options();
        using var resources = new FakeExternalWeightModelResources(Error(LiteRtLmException.NotFound("No weights section.")), null);
        // With no external weights, the call is a no-op that still succeeds.
        Assert.Null(ExecutorUtils.SetExternalWeightOptions(resources, LlmModelType.TfLitePrefillDecode, compilationOptions));
    }

    [Fact]
    public void SetExternalWeightOptions_SectionPresent()
    {
        var compilationOptions = new Options();
        using var resources = new FakeExternalWeightModelResources(Section(100, 250), ScopedFile.Open(TestModelPath()));
        using var file = ExecutorUtils.SetExternalWeightOptions(resources, LlmModelType.TfLitePrefillDecode, compilationOptions);
        Assert.NotNull(file);
        Assert.True(file!.IsValid);
    }
}
