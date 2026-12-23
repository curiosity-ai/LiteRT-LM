// Port of runtime/components/model_resources_test.cc, model_resources_litert_lm_test.cc,
// model_resources_streaming_test.cc and model_resources_hf_dir_test.cc.
// Not ported: GetTFLiteModelDoesNotCreateEnvironment (it intercepts LiteRT's log of the default Environment; the
// LiteRT port has no default Environment nor logging, and ModelResources creates none either).
using Google.Protobuf.WellKnownTypes;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public class ModelResourcesTests
{
    private static readonly string TestLm = TestData.Runtime("test_lm.litertlm");

    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    private static ModelResourcesLitertLm LitertLmResources(string path, bool fileBacked = false) =>
        ModelResourcesLitertLm.Create(LitertLmLoader.Create(ScopedFile.Open(path)), fileBacked);

    private static ModelResourcesTask TaskResources(string path) =>
        ModelResourcesTask.Create(ModelAssetBundleResources.Create("tag", ScopedFile.Open(path)));

    // ---------------------------------------------------------------- model_resources_litert_lm_test.cc

    [Fact]
    public void GetTFLiteModelWithFileBackedLoading()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        using var resources = ModelResourcesLitertLm.Create(loader, enableFileBackedModelLoading: true);
        Assert.True(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).NumSignatures > 0);
    }

    // ---------------------------------------------------------------- model_resources_test.cc

    [Fact]
    public void InitializeWithFileBackedLiteRtModel()
    {
        var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        using var resources = ModelResourcesLitertLm.Create(loader, enableFileBackedModelLoading: true);
        Assert.True(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).NumSignatures > 0);
    }

    [Fact]
    public void InitializeWithValidLitertLmLoader()
    {
        var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.True(loader.GetSentencePieceTokenizer()!.Value.Length > 0);
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        using var resources = ModelResourcesLitertLm.Create(loader);
        Assert.True(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).NumSignatures > 0);
        Assert.NotNull(resources.GetTokenizer());
        Assert.NotNull(resources.GetTokenizer(LlmModelType.TfLitePrefillDecode));
    }

    [Fact]
    public void InitializeWithExternalWeights()
    {
        var loader = LitertLmLoader.Create(ScopedFile.Open(TestData.Runtime("test_lm_external_weights.litertlm")));
        Assert.True(loader.GetSentencePieceTokenizer()!.Value.Length > 0);
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        Assert.True(loader.GetTFLiteWeights(LlmModelType.TfLitePrefillDecode).Length > 0);
        using var resources = ModelResourcesLitertLm.Create(loader);
        Assert.True(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).NumSignatures > 0);
        Assert.NotNull(resources.GetTokenizer());
    }

    [Fact]
    public void InitializeWithHuggingFaceTokenizer()
    {
        var loader = LitertLmLoader.Create(ScopedFile.Open(TestData.Runtime("test_hf_tokenizer.litertlm")));
        Assert.True(loader.GetHuggingFaceTokenizer()!.Length > 0);
        using var resources = ModelResourcesLitertLm.Create(loader);
        Assert.NotNull(resources.GetTokenizer());
    }

    [Fact]
    public void InitializeWithValidModelAssetBundleResources()
    {
        using var resources = TaskResources(TestData.Runtime("test_lm.task"));
        Assert.True(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).NumSignatures > 0);
        Assert.NotNull(resources.GetTokenizer());
    }

    [Fact]
    public void GetTFLiteModelNotFound()
    {
        using var resources = LitertLmResources(TestLm);
        // A model type the test file does not have.
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLiteEmbedder)));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModel(LlmModelType.TfLiteEmbedder)));
    }

    [Fact]
    public void GetTFLiteModelNotFoundTask()
    {
        using var resources = TaskResources(TestData.Runtime("test_lm.task"));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLiteEmbedder)));
    }

    [Fact]
    public void GetTFLiteModelSectionFileRegion()
    {
        using var resources = LitertLmResources(TestLm);
        var region = resources.GetTFLiteModelSectionFileRegion(LlmModelType.TfLitePrefillDecode);
        Assert.True(region.Offset > 0);
        Assert.True(region.Size > 0);
        Assert.Equal(region.Size, resources.GetTFLiteModelBuffer(LlmModelType.TfLitePrefillDecode).Length);
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModelSectionFileRegion(LlmModelType.TfLiteEmbedder)));
    }

    [Fact]
    public void GetTFLiteModelPropagatesSectionMapFailure()
    {
        using var resources = LitertLmResources(
            LitertLmLoaderTests.WriteTruncatedPerLayerEmbedderModelFile("model_resources_truncated_per_layer_embedder.litertlm", withEmptyAuxSection: true));
        // Present-but-unmappable sections are present and fail when loaded.
        Assert.True(resources.HasTFLiteModel(LlmModelType.TfLitePerLayerEmbedder));
        Assert.Equal(StatusCode.Internal, Code(() => resources.GetTFLiteModel(LlmModelType.TfLitePerLayerEmbedder)));
        Assert.Equal(StatusCode.Internal, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLitePerLayerEmbedder)));
        // Sections absent from the header (or of 0 bytes) are not found.
        Assert.False(resources.HasTFLiteModel(LlmModelType.TfLiteEmbedder));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModel(LlmModelType.TfLiteEmbedder)));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLiteEmbedder)));
        Assert.False(resources.HasTFLiteModel(LlmModelType.TfLiteAux));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModel(LlmModelType.TfLiteAux)));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLiteAux)));
    }

    [Fact]
    public void GetTFLiteModelPropagatesSectionMapFailureWithFileBackedLoading()
    {
        using var resources = LitertLmResources(
            LitertLmLoaderTests.WriteTruncatedPerLayerEmbedderModelFile("model_resources_truncated_per_layer_embedder_fb.litertlm", withEmptyAuxSection: true),
            fileBacked: true);
        Assert.Contains(Code(() => resources.GetTFLiteModel(LlmModelType.TfLitePerLayerEmbedder)), new[] { StatusCode.Unavailable, StatusCode.Internal });
    }

    [Fact]
    public void ParsesWireStringsCaseInsensitively()
    {
        Assert.Equal(LlmModelType.TfLitePrefillDecode, ModelResources.ParseLlmTfLiteModelType("tf_lite_prefill_decode"));
        Assert.Equal(LlmModelType.TfLitePrefillDecode, ModelResources.ParseLlmTfLiteModelType("TF_LITE_PREFILL_DECODE"));
        Assert.Equal(LlmModelType.TfLiteEmbedder, ModelResources.ParseLlmTfLiteModelType("Tf_Lite_Embedder"));
        Assert.Equal(LlmModelType.TfLiteArtisanTextDecoder, ModelResources.ParseLlmTfLiteModelType("tf_lite_artisan_text_decoder"));
        Assert.Equal(LlmModelType.TfLiteMtpDrafter, ModelResources.ParseLlmTfLiteModelType("tf_lite_mtp_drafter"));
    }

    [Fact]
    public void RejectsUnknownAndNonLlmTypes()
    {
        Assert.Equal(StatusCode.InvalidArgument, Code(() => ModelResources.ParseLlmTfLiteModelType("unknown")));
        // The text encoder belongs to the embedding capability only.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => ModelResources.ParseLlmTfLiteModelType("tf_lite_text_encoder")));
    }

    [Fact]
    public void ReturnsLowercaseEnumName()
    {
        Assert.Equal("tf_lite_prefill_decode", ModelResources.TfLiteModelTypeToWireString(LlmModelType.TfLitePrefillDecode));
        Assert.Equal("tf_lite_text_encoder", ModelResources.TfLiteModelTypeToWireString(EmbeddingMetadata.Types.TfLiteModelType.TfLiteTextEncoder));
        Assert.Equal("tf_lite_vq_image_embedder", ModelResources.TfLiteModelTypeToWireString(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageEmbedder));
        Assert.Equal("tf_lite_gen_head", ModelResources.TfLiteModelTypeToWireString(Any2AnyMetadata.Types.TfLiteModelType.TfLiteGenHead));
        Assert.Equal("tf_lite_vq_image_decoder", ModelResources.TfLiteModelTypeToWireString(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageDecoder));
    }

    /// <summary>Port of <c>WriteMetadataLitertLmFile</c>: one metadata section right after the header.</summary>
    private static string WriteMetadataLitertLmFile(string fileName, AnySectionDataType sectionType, byte[] payload)
    {
        ulong headerEnd = (ulong)(32 + LitertlmTestFiles.Metadata(new TestSection(1, 1 + (ulong)payload.Length, sectionType)).Length);
        var header = LitertlmTestFiles.Metadata(new TestSection(headerEnd, headerEnd + (ulong)payload.Length, sectionType));
        Assert.Equal(headerEnd, (ulong)(32 + header.Length));
        string path = LitertlmTestFiles.TempPath(fileName);
        LitertlmTestFiles.WriteDummyModelFile(path, header, payload);
        return path;
    }

    [Fact]
    public void RoundTripsCustomModelAnyInAny2AnyMetadata()
    {
        var input = new Any2AnyMetadata
        {
            InputSampleRateHz = 16000,
            Any2AnyModelType = new Any2AnyModelType { CustomModel = Any.Pack(new MiniCpmO { LlmHiddenSize = 4096, Voice = "custom_voice" }) },
        };
        using var resources = LitertLmResources(WriteMetadataLitertLmFile("any2any_custom_model.litertlm",
            AnySectionDataType.Any2AnyMetadataProto, Google.Protobuf.MessageExtensions.ToByteArray(input)));
        var loaded = resources.GetAny2AnyMetadata();
        Assert.Equal(16000, loaded.InputSampleRateHz);
        var customAny = loaded.Any2AnyModelType.CustomModel;
        Assert.NotNull(customAny);
        Assert.Equal("type.googleapis.com/litert.lm.proto.MiniCpmO", customAny.TypeUrl);
        Assert.True(customAny.Is(MiniCpmO.Descriptor));
        var unpacked = customAny.Unpack<MiniCpmO>();
        Assert.Equal(4096, unpacked.LlmHiddenSize);
        Assert.Equal("custom_voice", unpacked.Voice);
    }

    [Fact]
    public void RoundTripsCustomModelAnyAcrossOtherOmniCapabilities()
    {
        {
            var input = new Speech2TextMetadata { AsrModelType = new Speech2TextModelType { CustomModel = Any.Pack(new Whisper()) } };
            using var resources = LitertLmResources(WriteMetadataLitertLmFile("s2t_custom_model.litertlm",
                AnySectionDataType.Speech2TextMetadataProto, Google.Protobuf.MessageExtensions.ToByteArray(input)));
            var loaded = resources.GetSpeech2TextMetadata();
            Assert.NotNull(loaded.AsrModelType.CustomModel);
            Assert.True(loaded.AsrModelType.CustomModel.Is(Whisper.Descriptor));
        }
        {
            var input = new Text2SpeechMetadata { TtsModelType = new Text2SpeechModelType { CustomModel = Any.Pack(new Kokoro { VoiceName = "custom_kokoro" }) } };
            using var resources = LitertLmResources(WriteMetadataLitertLmFile("t2s_custom_model.litertlm",
                AnySectionDataType.Text2SpeechMetadataProto, Google.Protobuf.MessageExtensions.ToByteArray(input)));
            var loaded = resources.GetText2SpeechMetadata();
            Assert.Equal("custom_kokoro", loaded.TtsModelType.CustomModel.Unpack<Kokoro>().VoiceName);
        }
        {
            var input = new Text2ImageMetadata
            {
                ImageGenModelType = new ImageGenModelType { CustomModel = Any.Pack(new Flux2Klein { TextEmbedTableKey = "custom_embed_key" }) },
            };
            using var resources = LitertLmResources(WriteMetadataLitertLmFile("t2i_custom_model.litertlm",
                AnySectionDataType.Text2ImageMetadataProto, Google.Protobuf.MessageExtensions.ToByteArray(input)));
            var loaded = resources.GetText2ImageMetadata();
            Assert.Equal("custom_embed_key", loaded.ImageGenModelType.CustomModel.Unpack<Flux2Klein>().TextEmbedTableKey);
        }
    }

    [Fact]
    public void Any2AnySessionConfigVisualGenFieldsRoundTrip()
    {
        var config = new Any2AnySessionConfig { GenerateImage = true, CfgWeight = 5.0f, ImageTemperature = 0.8f, Seed = 42 };
        var parsed = Any2AnySessionConfig.Parser.ParseFrom(Google.Protobuf.MessageExtensions.ToByteArray(config));
        Assert.True(parsed.GenerateImage);
        Assert.Equal(5.0f, parsed.CfgWeight);
        Assert.Equal(0.8f, parsed.ImageTemperature);
        Assert.Equal(42, parsed.Seed);
    }

    private sealed class MinimalModelResources : ModelResources
    {
        private readonly LlmMetadata _llmMetadata = new();

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("Minimal test tokenizer");

        public override LlmMetadata GetLlmMetadata() => _llmMetadata;
    }

    [Fact]
    public void DefaultImplementationsForMinimalSubclass()
    {
        using var resources = new MinimalModelResources();
        Assert.False(resources.HasTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.False(resources.HasTFLiteModel("tf_lite_prefill_decode"));
        Assert.False(resources.HasTFLiteModel("unknown"));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode)));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetTFLiteModelBuffer(LlmModelType.TfLitePrefillDecode)));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetScopedFile()));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetWeightsSectionOffset(LlmModelType.TfLitePrefillDecode)));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetTFLiteModelSectionFileRegion(LlmModelType.TfLitePrefillDecode)));
        Assert.Null(resources.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
        Assert.Null(resources.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
        Assert.Equal(StatusCode.Unimplemented, Code(() => resources.GetExecutorMetadata()));
        Assert.NotNull(resources.GetLlmMetadata());
    }

    // ---------------------------------------------------------------- the task bundle and the engine's resources

    [Fact]
    public void TaskBundleMetadataAndFiles()
    {
        // test_lm.task's METADATA is the legacy LlmParameters proto, which upstream does not parse either.
        using (var legacy = TaskResources(TestData.Runtime("test_lm.task")))
            Assert.Equal(StatusCode.InvalidArgument, Code(() => legacy.GetLlmMetadata()));
        using var resources = TaskResources(TestData.Runtime("test_lm_new_metadata.task"));
        Assert.NotNull(resources.GetLlmMetadata().StartToken);
        Assert.True(resources.HasTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.False(resources.HasTFLiteModel(LlmModelType.TfLiteEmbedder));
        Assert.Same(resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode), resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode));
        using var bundle = ModelAssetBundleResources.Create("", ScopedFile.Open(TestData.Runtime("test_lm.task")));
        Assert.Equal(["METADATA", "TF_LITE_PREFILL_DECODE", "TOKENIZER_MODEL"], bundle.ListFiles().Order());
        var e = Assert.ThrowsAny<LiteRtLmException>(() => bundle.GetFile("missing"));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Contains("No file with name: missing.", e.Message);
    }

    /// <summary>The engine loads .task bundles through ModelResourcesTask.</summary>
    [Fact]
    public void EngineRunsTaskBundle()
    {
        static int[] GreedyTokens(string path)
        {
            using var engine = Engine.Engine.Create(new Engine.EngineSettings { ModelPath = path, MaxNumTokens = 64 });
            var config = Engine.SessionConfig.CreateDefault();
            config.ApplyPromptTemplateInSession = false;
            using var session = engine.CreateSession(config);
            session.RunPrefill([new Engine.InputText("Hello World!")]);
            return session.RunDecode(new Engine.DecodeConfig { MaxOutputTokens = 5 }).TokenIds[0].ToArray();
        }
        var fromTask = GreedyTokens(TestData.Runtime("test_lm_new_metadata.task"));
        Assert.Equal(5, fromTask.Length);
        // Deterministic: a second engine on the bundle decodes the same tokens.
        Assert.Equal(fromTask, GreedyTokens(TestData.Runtime("test_lm_new_metadata.task")));
    }

    [Fact]
    public void BuildLiteRtCompiledModelResourcesByFileFormat()
    {
        using (var litertLm = ExecutorUtils.BuildLiteRtCompiledModelResources(ModelAssets.Create(TestLm)))
            Assert.IsType<ModelResourcesLitertLm>(litertLm);
        using (var task = ExecutorUtils.BuildLiteRtCompiledModelResources(ModelAssets.Create(TestData.Runtime("test_lm.task"))))
            Assert.IsType<ModelResourcesTask>(task);
        Assert.Equal(StatusCode.InvalidArgument,
            Code(() => ExecutorUtils.BuildLiteRtCompiledModelResources(ModelAssets.Create(TestData.Runtime("checksum_fake_lm.tflite")))));
    }

    [Fact]
    public void GetOrCreateTokenizerIsCached()
    {
        using var resources = LitertLmResources(TestLm);
        Assert.Same(resources.GetOrCreateTokenizer(LlmModelType.TfLitePrefillDecode), resources.GetOrCreateTokenizer("TF_LITE_PREFILL_DECODE"));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTokenizer(LlmModelType.TfLiteEmbedder)));
    }

    // ---------------------------------------------------------------- model_resources_streaming_test.cc

    private sealed class MemoryDataStream(byte[] data) : DataStream
    {
        public override void ReadAndDiscard(Span<byte> buffer, ulong offset) => ReadAndPreserve(buffer, offset);

        public override void ReadAndPreserve(Span<byte> buffer, ulong offset)
        {
            if (offset + (ulong)buffer.Length > (ulong)data.Length) throw LiteRtLmException.OutOfRange("Read beyond end of stream");
            data.AsSpan((int)offset, buffer.Length).CopyTo(buffer);
        }

        public override void Discard(ulong offset, ulong size) { }
    }

    private static MemoryDataStream Stream(string s) => new(System.Text.Encoding.ASCII.GetBytes(s));

    [Fact]
    public void StreamingGetTFLiteModelNotFoundWhenUnset()
    {
        using var r = new ModelResourcesStreaming();
        Assert.Equal(StatusCode.NotFound, Code(() => r.GetTFLiteModel(LlmModelType.Unspecified)));
    }

    [Fact]
    public void StreamingSetAndGetModelBuffer()
    {
        using var r = new ModelResourcesStreaming();
        r.SetModelBuffer(LlmModelType.TfLitePrefillDecode, System.Text.Encoding.ASCII.GetBytes("dummy_tflite_model_content"));
        Assert.True(r.HasTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.Equal("dummy_tflite_model_content", System.Text.Encoding.ASCII.GetString(r.GetTFLiteModelBuffer(LlmModelType.TfLitePrefillDecode).Span));
    }

    [Fact]
    public void StreamingEmptyModelBufferTreatedAsNotFound()
    {
        using var r = new ModelResourcesStreaming();
        r.SetModelBuffer(LlmModelType.TfLitePrefillDecode, []);
        Assert.False(r.HasTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.Equal(StatusCode.NotFound, Code(() => r.GetTFLiteModel(LlmModelType.TfLitePrefillDecode)));
        Assert.Equal(StatusCode.NotFound, Code(() => r.GetTFLiteModelBuffer(LlmModelType.TfLitePrefillDecode)));
    }

    [Fact]
    public void StreamingUnimplementedAccessors()
    {
        using var r = new ModelResourcesStreaming();
        Assert.Equal(StatusCode.Unimplemented, Code(() => r.GetScopedFile()));
        Assert.Equal(StatusCode.Unimplemented, Code(() => r.GetWeightsSectionOffset(LlmModelType.Unspecified)));
        Assert.Equal(StatusCode.Unimplemented, Code(() => r.GetTokenizer()));
    }

    [Fact]
    public void StreamingSetAndGetSectionHints()
    {
        using var r = new ModelResourcesStreaming();
        Assert.Null(r.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
        r.SetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode, "gpu");
        Assert.Equal("gpu", r.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
        Assert.Null(r.GetTFLiteModelBackendConstraint(LlmModelType.Unspecified));

        Assert.Null(r.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
        r.SetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode, "fp16");
        Assert.Equal("fp16", r.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
        Assert.Null(r.GetTFLiteModelPreferActivationType(LlmModelType.Unspecified));
    }

    [Fact]
    public void StreamingSetAndGetMetadata()
    {
        using var r = new ModelResourcesStreaming();
        Assert.Equal(StatusCode.NotFound, Code(() => r.GetLlmMetadata()));
        r.SetLlmMetadata(new LlmMetadata { MaxNumTokens = 2048 });
        Assert.Equal(2048, r.GetLlmMetadata().MaxNumTokens);

        Assert.Equal(StatusCode.NotFound, Code(() => r.GetEmbeddingMetadata()));
        r.SetEmbeddingMetadata(new EmbeddingMetadata { BosToken = new TokenUnion { TokenStr = "<bos>" } });
        Assert.Equal("<bos>", r.GetEmbeddingMetadata().BosToken.TokenStr);

        Assert.Equal(StatusCode.NotFound, Code(() => r.GetExecutorMetadata()));
        var executorMetadata = new ExecutorMetadata
        {
            LlmExecutorMetadata = new LlmExecutorMetadata { AttentionMaskSettings = new AttentionMaskSettings { SlidingWindowSize = 512 } },
        };
        r.SetExecutorMetadata(executorMetadata);
        Assert.Equal(512, r.GetExecutorMetadata().LlmExecutorMetadata.AttentionMaskSettings.SlidingWindowSize);
    }

    [Fact]
    public void StreamingSetAndGetWeightsFromStream()
    {
        using var r = new ModelResourcesStreaming();
        Assert.Null(r.GetWeightInMemoryMap(LlmModelType.TfLiteVisionEncoder));
        const string weightData = "raw_weights_bytes_12345678";
        r.SetWeightsFromStream(LlmModelType.TfLiteVisionEncoder, Stream(weightData), (ulong)weightData.Length);
        var map = r.GetWeightInMemoryMap(LlmModelType.TfLiteVisionEncoder);
        Assert.NotNull(map);
        Assert.Equal(weightData.Length, map!["tflite_weights"].Length);
        // A model type without streamed weights.
        Assert.Null(r.GetWeightInMemoryMap(LlmModelType.TfLiteEmbedder));
    }

    [Fact]
    public void StreamingReleaseWeights()
    {
        using var r = new ModelResourcesStreaming();
        r.SetWeightsFromStream(LlmModelType.TfLiteVisionEncoder, Stream("vision_weights"), 14);
        r.SetWeightsFromStream(LlmModelType.TfLiteVisionAdapter, Stream("adapter_weights"), 15);
        r.ReleaseWeights(LlmModelType.TfLiteVisionEncoder);
        Assert.Null(r.GetWeightInMemoryMap(LlmModelType.TfLiteVisionEncoder));
        Assert.NotNull(r.GetWeightInMemoryMap(LlmModelType.TfLiteVisionAdapter));

        // Releasing nothing is a no-op.
        using var empty = new ModelResourcesStreaming();
        empty.ReleaseWeights(LlmModelType.TfLiteVisionEncoder);
        Assert.Null(empty.GetWeightInMemoryMap(LlmModelType.TfLiteVisionEncoder));
    }

    [Fact]
    public void StreamingWeightsCanBeSetAgainAfterRelease()
    {
        using var r = new ModelResourcesStreaming();
        r.SetWeightsFromStream(LlmModelType.TfLiteVisionEncoder, Stream("first_weights"), 13);
        r.ReleaseWeights(LlmModelType.TfLiteVisionEncoder);
        const string second = "second_weights_which_are_longer";
        r.SetWeightsFromStream(LlmModelType.TfLiteVisionEncoder, Stream(second), (ulong)second.Length);
        var weights = r.GetWeightInMemoryMap(LlmModelType.TfLiteVisionEncoder)!["tflite_weights"];
        Assert.Equal(second, System.Text.Encoding.ASCII.GetString(weights.Span));
    }

    [Fact]
    public unsafe void StreamingSetWeightsFromStreamSharesWeights()
    {
        using var r = new ModelResourcesStreaming();
        // prefill_decode reads a payload stored once in the embedder's section.
        r.SetModelBuffer(LlmModelType.TfLitePrefillDecode,
            TfLiteTestModels.BuildModelWithExternalBufferGroups("tflite_weights", "tflite_weights:tf_lite_embedder"));
        r.SetModelBuffer(LlmModelType.TfLiteEmbedder, TfLiteTestModels.BuildModelWithExternalBufferGroups("tflite_weights"));
        const string embedderData = "shared_embedding_table";
        r.SetWeightsFromStream(LlmModelType.TfLiteEmbedder, Stream(embedderData), (ulong)embedderData.Length);

        var embedderMap = r.GetWeightInMemoryMap(LlmModelType.TfLiteEmbedder)!;
        var prefillMap = r.GetWeightInMemoryMap(LlmModelType.TfLitePrefillDecode)!;
        Assert.NotNull(prefillMap);
        var shared = prefillMap["tflite_weights:tf_lite_embedder"];
        using (var a = shared.Pin())
        using (var b = embedderMap["tflite_weights"].Pin())
            Assert.True(a.Pointer == b.Pointer);
        Assert.Equal(embedderData.Length, shared.Length);
        // prefill_decode's own weights are not in host memory.
        Assert.False(prefillMap.ContainsKey("tflite_weights"));

        // Releasing the embedder's weights drops the shared span too.
        r.ReleaseWeights(LlmModelType.TfLiteEmbedder);
        var after = r.GetWeightInMemoryMap(LlmModelType.TfLitePrefillDecode);
        Assert.True(after is null || !after.ContainsKey("tflite_weights:tf_lite_embedder"));
    }

    [Fact]
    public void StreamingGetTFLiteModelLoadsAndCachesModel()
    {
        using var r = new ModelResourcesStreaming();
        // Port note: upstream's model has no subgraph; the LiteRT port's Model needs one (it synthesises the default
        // signature over subgraph 0), so the model here has an empty subgraph.
        r.SetModelBuffer(LlmModelType.TfLitePrefillDecode, TfLiteTestModels.Build("", [new TfLiteTestModels.Subgraph("main", [], [], [], [])], []));
        var model = r.GetTFLiteModel(LlmModelType.TfLitePrefillDecode);
        Assert.Same(model, r.GetTFLiteModel(LlmModelType.TfLitePrefillDecode));
    }

    [Fact]
    public void StreamingGetTFLiteModelFailsOnInvalidModelBuffer()
    {
        using var r = new ModelResourcesStreaming();
        r.SetModelBuffer(LlmModelType.TfLitePrefillDecode, System.Text.Encoding.ASCII.GetBytes("not_a_tflite_model"));
        Assert.Equal(StatusCode.Internal, Code(() => r.GetTFLiteModel(LlmModelType.TfLitePrefillDecode)));
    }

    [Fact]
    public void ResolveHostMemorySectionSizeRejectsInvertedOffsets()
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(() => ModelResourcesStreaming.ResolveHostMemorySectionSize(256, 128, "tf_lite_prefill_decode"));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("tf_lite_prefill_decode", e.Message);
    }

    [Fact]
    public void ResolveHostMemorySectionSizeEnforcesWasmHostLimit()
    {
        const ulong limit = ModelResourcesStreaming.WasmMaxHostSectionBytes;
        Assert.Equal(limit - 1, ModelResourcesStreaming.ResolveHostMemorySectionSize(1024, 1024 + limit - 1, "tf_lite_prefill_decode", 0, limit));
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            ModelResourcesStreaming.ResolveHostMemorySectionSize(1024, 1024 + limit, "tf_lite_prefill_decode", 0, limit, uint.MaxValue));
        Assert.Equal(StatusCode.ResourceExhausted, e.Code);
        Assert.Contains("tf_lite_prefill_decode", e.Message);
        Assert.Contains(limit.ToString(), e.Message);
        Assert.Contains("GPU", e.Message);
        Assert.Contains("smaller model", e.Message);
        var e2 = Assert.ThrowsAny<LiteRtLmException>(() => ModelResourcesStreaming.ResolveHostWeightsSectionSize(1024,
            1024 + limit - ModelResourcesStreaming.HostMemoryBufferAlignment, "tf_lite_mtp_drafter", limit, uint.MaxValue));
        Assert.Equal(StatusCode.ResourceExhausted, e2.Code);
        Assert.Contains("tf_lite_mtp_drafter", e2.Message);
    }

    [Fact]
    public void ResolveHostWeightsSectionSizeRejectsSizeTOverflowAndAlignmentWrap()
    {
        const ulong max32 = uint.MaxValue;
        const ulong alignment = ModelResourcesStreaming.HostMemoryBufferAlignment;
        Assert.Equal(StatusCode.InvalidArgument,
            Code(() => ModelResourcesStreaming.ResolveHostWeightsSectionSize(0, max32 + 16, "tf_lite_embedder", null, max32)));
        Assert.Equal(StatusCode.InvalidArgument,
            Code(() => ModelResourcesStreaming.ResolveHostWeightsSectionSize(0, max32 - alignment + 1, "tf_lite_embedder", null, max32)));
        Assert.Equal(max32 - alignment, ModelResourcesStreaming.ResolveHostWeightsSectionSize(0, max32 - alignment, "tf_lite_embedder", null, max32));
        // The native SIZE_MAX boundary.
        Assert.Equal(StatusCode.InvalidArgument,
            Code(() => ModelResourcesStreaming.ResolveHostWeightsSectionSize(0, ulong.MaxValue - alignment + 1, "tf_lite_prefill_decode")));
    }

    [Fact]
    public void StreamingSetWeightsFromStreamRejectsOversizedLengthWithoutReading()
    {
        using var r = new ModelResourcesStreaming();
        var empty = Stream("");
        Assert.Equal(StatusCode.InvalidArgument, Code(() =>
            r.SetWeightsFromStream(LlmModelType.TfLitePrefillDecode, empty, ulong.MaxValue - ModelResourcesStreaming.HostMemoryBufferAlignment + 1)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => r.SetWeightsFromStream(LlmModelType.TfLitePrefillDecode, empty, ulong.MaxValue)));
        Assert.Null(r.GetWeightInMemoryMap(LlmModelType.TfLitePrefillDecode));
    }

    // ---------------------------------------------------------------- real model (LITERT_LM_REAL_MODELS_DIR)

    /// <summary>Port addition: the resources of the real Qwen3 0.6B .litertlm (when LITERT_LM_REAL_MODELS_DIR holds it),
    /// memory-mapped and file-backed: the same metadata, tokenizer and prefill / decode model, as the engine reads them.</summary>
    [Fact]
    public void RealModelResourcesLitertLm()
    {
        string? dir = System.Environment.GetEnvironmentVariable("LITERT_LM_REAL_MODELS_DIR");
        string model = dir == null ? "" : Path.Combine(dir, "Qwen3-0.6B.litertlm");
        if (!File.Exists(model)) return; // Not available: nothing to check.
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(model, null));
        using var mapped = LitertLmResources(model);
        using var fileBacked = LitertLmResources(model, fileBacked: true);
        Assert.Equal(mapped.GetLlmMetadata(), fileBacked.GetLlmMetadata());
        var tokenizer = mapped.GetTokenizer();
        int[] ids = tokenizer.TextToTokenIds("Hello world");
        Assert.NotEmpty(ids);
        Assert.Equal("Hello world", tokenizer.TokenIdsToText(ids, skipSpecialTokens: false));
        Assert.Equal(ids, fileBacked.GetTokenizer().TextToTokenIds("Hello world"));
        Assert.Same(mapped.GetOrCreateTokenizer(LlmModelType.TfLitePrefillDecode), mapped.GetOrCreateTokenizer(LlmModelType.TfLitePrefillDecode));
        var m1 = mapped.GetTFLiteModel(LlmModelType.TfLitePrefillDecode);
        var m2 = fileBacked.GetTFLiteModel(LlmModelType.TfLitePrefillDecode);
        Assert.Same(m1, mapped.GetTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.True(m1.NumSignatures > 0);
        Assert.Equal(Enumerable.Range(0, m1.NumSignatures).Select(i => m1.GetSignature(i).Key),
            Enumerable.Range(0, m2.NumSignatures).Select(i => m2.GetSignature(i).Key));
        // The registry and the executor utils pick the .litertlm loader for it.
        using var built = ExecutorUtils.BuildLiteRtCompiledModelResources(ModelAssets.Create(model));
        Assert.IsType<ModelResourcesLitertLm>(built);
        Assert.Equal(mapped.GetLlmMetadata(), built.GetLlmMetadata());
    }
}
