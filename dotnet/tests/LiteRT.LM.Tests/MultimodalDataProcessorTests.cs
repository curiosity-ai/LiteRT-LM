// Ported from runtime/conversation/model_data_processor/gemma4_data_processor_test.cc (the image / dry-run tests),
// generic_data_processor_test.cc (ToInputDataVectorMultimodal, CloneStateMultimodal), model_data_processor_factory_test.cc
// (CreateGemma4DataProcessor, CreateGenericModelDataProcessorMultimodal, ValidateVisualTokenBudget) and
// runtime/core/engine_vision_utils_test.cc (MaybeSelectVisionSignatures; its dummy vision models are built by
// tools/golden/make_vision_signature_models.py, tests/golden/vision/budgets_*.tflite).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor.Vision;
using Litert.Lm.Proto;
using Xunit;
using AudioPreprocessorConfig = LiteRT.LM.Components.Preprocessor.AudioPreprocessorConfig;

namespace LiteRT.LM.Tests;

public sealed class MultimodalDataProcessorTests
{
    /// <summary>GetImageTestdataPath: support/preprocessor/testdata.</summary>
    private static string ImageTestdata(string name) => Path.Combine(TestData.Root, "support", "preprocessor", "testdata", name);

    private static JsonArray Messages(string json) => (JsonArray)JsonNode.Parse(json)!;

    private static void AssertText(string expected, InputData actual) => Assert.Equal(expected, Assert.IsType<InputText>(actual).GetRawTextString());

    /// <summary>HasInputImage(max_num_patches): a patchified image with positions and at most that many patches.</summary>
    private static void AssertPatchifiedImage(int maxNumPatches, InputData actual)
    {
        var image = Assert.IsType<InputImage>(actual);
        Assert.True(image.IsTensorBufferMap);
        Assert.True(image.TensorMap!.ContainsKey("images"));
        Assert.True(image.TensorMap.ContainsKey("positions_xy"));
        Assert.True(image.TensorMap["images"].TensorType.Layout.Dimensions[1] <= maxNumPatches);
    }

    // ---- gemma4_data_processor_test.cc ----

    [Fact]
    public void Gemma4ToInputDataVectorTextOnly()
    {
        var processor = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null);
        var inputs = processor.ToInputDataVector("<|turn>user\ntest prompt\n<turn|>", Messages("""[{"role": "user", "content": "test prompt"}]"""),
            new DataProcessorArguments());
        AssertText("<|turn>user\ntest prompt\n<turn|>", Assert.Single(inputs));
    }

    private static JsonArray ApplesMessages(string imageName) => new(new JsonObject
    {
        ["role"] = "user",
        ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = "Here is an image of apples " },
            new JsonObject { ["type"] = "image", ["path"] = ImageTestdata(imageName) }),
    });

    [Theory]
    [InlineData("apple.bmp")]
    [InlineData("apple.png")]
    public void Gemma4ToInputDataVectorTextAndImage(string imageName)
    {
        var processor = new Gemma4DataProcessor(new Gemma4DataProcessorConfig { MaxNumPatches = 2520 }, null);
        const string prompt = "<|turn>user\nHere is an image of apples <|image|><turn|>";
        // No budget, a budget of 100 tokens, and one of 300 tokens (above max_num_patches / 9: the budget wins).
        foreach (var (budget, maxPatches) in new (int?, int)[] { (null, 2520), (100, 900), (300, 2700) })
        {
            var inputs = processor.ToInputDataVector(prompt, ApplesMessages(imageName), new DataProcessorArguments { VisualTokenBudget = budget });
            Assert.Equal(4, inputs.Count);
            AssertText("<|turn>user\nHere is an image of apples <|image>", inputs[0]);
            AssertPatchifiedImage(maxPatches, inputs[1]);
            Assert.IsType<InputImageEnd>(inputs[2]);
            AssertText("<turn|>", inputs[3]);
        }
    }

    [Theory]
    [InlineData("apple.bmp")]
    [InlineData("apple.png")]
    public void Gemma4DryRunMatchesPatchGrid(string imageName)
    {
        var processor = new Gemma4DataProcessor(new Gemma4DataProcessorConfig { MaxNumPatches = 2520 }, null);
        const string prompt = "<|turn>user\nHere is an image of apples <|image|><turn|>";
        foreach (var args in new[] { new DataProcessorArguments(), new DataProcessorArguments { VisualTokenBudget = 100 } })
        {
            var full = processor.ToInputDataVector(prompt, ApplesMessages(imageName), args);
            var dryRun = processor.ToInputDataVector(prompt, ApplesMessages(imageName), processor.WithDryRun(args));
            Assert.Equal(4, dryRun.Count);
            AssertText("<|turn>user\nHere is an image of apples <|image>", dryRun[0]);
            Assert.IsType<InputImageEnd>(dryRun[2]);
            AssertText("<turn|>", dryRun[3]);
            Assert.Equal(full.Count, dryRun.Count);
            // Only the patch positions are computed in a dry run, with the same patch grid.
            var dryRunMap = ((InputImage)dryRun[1]).TensorMap!;
            Assert.False(dryRunMap.ContainsKey("images"));
            Assert.Equal(((InputImage)full[1]).TensorMap!["positions_xy"].TensorType.Layout.Dimensions,
                dryRunMap["positions_xy"].TensorType.Layout.Dimensions);
        }
    }

    [Fact]
    public void Gemma4WithDryRun()
    {
        var processor = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null);
        var args = processor.WithDryRun(new DataProcessorArguments());
        Assert.True(args.DryRun);
        Assert.Null(args.VisualTokenBudget);
        // Other arguments are preserved. (Upstream's check that another model's arguments are rejected has no
        // counterpart: DataProcessorArguments is one class.)
        args = processor.WithDryRun(new DataProcessorArguments { VisualTokenBudget = 100 });
        Assert.True(args.DryRun);
        Assert.Equal(100, args.VisualTokenBudget);
    }

    [Fact]
    public void Gemma4AudioUsesGemma4Config()
    {
        var processor = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null);
        string audio = ImageTestdata("audio_sample.wav");
        var inputs = processor.ToInputDataVector("<|turn>user\n<|audio|>Hi<turn|>", Messages(
            $$"""[{"role": "user", "content": [{"type": "audio", "path": {{JsonValue.Create(audio).ToJsonString()}}}, {"type": "text", "text": "Hi"}]}]"""),
            new DataProcessorArguments());
        Assert.Equal(4, inputs.Count);
        AssertText("<|turn>user\n<|audio>", inputs[0]);
        var expected = AudioPreprocessorMiniAudio.Create(AudioPreprocessorConfig.CreateDefaultGemma4Config())
            .Preprocess(new InputAudio(File.ReadAllBytes(audio))).GetPreprocessedAudioTensor().ToArray<float>();
        Assert.Equal(expected, Assert.IsType<InputAudio>(inputs[1]).GetPreprocessedAudioTensor().ToArray<float>());
        Assert.IsType<InputAudioEnd>(inputs[2]);
        AssertText("Hi<turn|>", inputs[3]);
    }

    // ---- model_data_processor_factory_test.cc ----

    private static DataProcessorConfig Config(LlmModelType type) =>
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(type, null, [], null);

    [Fact]
    public void CreateGemma4DataProcessor()
    {
        var modelType = new LlmModelType { Gemma4 = new Gemma4() };
        var config = Assert.IsType<Gemma4DataProcessorConfig>(Config(modelType));
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null);
        processor.ToInputDataVector("test prompt", [], new DataProcessorArguments());
        Assert.Equal(2520, config.MaxNumPatches);
        Assert.Equal("<|image>", config.BoiToken);

        // Ensure the config from the proto will override the default values.
        modelType.Gemma4.MaxNumPatches = 1280;
        modelType.Gemma4.PatchWidth = 8;
        modelType.Gemma4.PatchHeight = 8;
        var config2 = Assert.IsType<Gemma4DataProcessorConfig>(Config(modelType));
        Assert.Equal(1280, config2.MaxNumPatches);
        Assert.Equal(8, config2.PatchWidth);
        Assert.Equal(8, config2.PatchHeight);
        // Without channels, the tool call constraints don't accept a channel.
        Assert.Empty(config2.ChannelStart);
        Assert.Empty(config2.ChannelEnd);
    }

    /// <summary>The media fields of CreateGemma4DataProcessorConfig (not covered by an upstream test).</summary>
    [Fact]
    public void Gemma4MediaConfigFromProto()
    {
        var g = new Gemma4
        {
            StartOfImageToken = new TokenUnion { TokenStr = "<img>" },
            EndOfImageToken = new TokenUnion { TokenStr = "</img>" },
            StartOfAudioToken = new TokenUnion { TokenStr = "<aud>" },
            EndOfAudioToken = new TokenUnion { TokenStr = "</aud>" },
            PoolingKernelSize = 2,
            MergePatches = true,
            SkipMelSpectrogramExtraction = true,
        };
        var config = Assert.IsType<Gemma4DataProcessorConfig>(Config(new LlmModelType { Gemma4 = g }));
        Assert.Equal(("<img>", "</img>", "<aud>", "</aud>"), (config.BoiToken, config.EoiToken, config.BoaToken, config.EoaToken));
        Assert.Equal(2, config.PoolingKernelSize);
        Assert.True(config.MergePatches);
        Assert.True(config.SkipMelSpectrogramExtraction);
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() =>
            Config(new LlmModelType { Gemma4 = new Gemma4 { StartOfImageToken = new TokenUnion { TokenIds = new TokenIds() } } })).Code);
    }

    [Fact]
    public void CreateGenericModelDataProcessorMultimodal()
    {
        var generic = new GenericModel
        {
            ImageEnabled = true,
            AudioEnabled = true,
            ImageTensorHeight = 224,
            ImageTensorWidth = 128,
            AudioSampleRateHz = 16000,
            AudioFftPaddingType = FftPaddingType.Center,
        };
        var config = Assert.IsType<GenericDataProcessorConfig>(Config(new LlmModelType { GenericModel = generic }));
        Assert.NotNull(config.Multimodal);
        Assert.True(config.Multimodal!.ImageEnabled);
        Assert.True(config.Multimodal.AudioEnabled);
        // Check target dimensions are set correctly.
        var dims = config.Multimodal.ImagePreprocessParameter.TargetDimensions;
        Assert.True(dims.Length >= 3);
        Assert.Equal(224, dims[1]);
        Assert.Equal(128, dims[2]);
        // Check audio config fft padding type is set correctly.
        Assert.Equal(AudioPreprocessorConfig.FftPaddingType.Center, config.Multimodal.AudioPreprocessorConfig.PaddingType);
        Assert.NotNull(ModelDataProcessorFactory.CreateModelDataProcessor(config, null));
        // Without image or audio the generic processor is text only.
        Assert.Null(((GenericDataProcessorConfig)Config(new LlmModelType { GenericModel = new GenericModel() })).Multimodal);
    }

    [Fact]
    public void ValidateVisualTokenBudget()
    {
        ModelDataProcessorFactory.ValidateVisualTokenBudget(new DataProcessorArguments { VisualTokenBudget = 64 }, maxVisionTokensPerImage: 64);
        ModelDataProcessorFactory.ValidateVisualTokenBudget(new DataProcessorArguments(), maxVisionTokensPerImage: 64);
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            ModelDataProcessorFactory.ValidateVisualTokenBudget(new DataProcessorArguments { VisualTokenBudget = 128 }, maxVisionTokensPerImage: 64));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Visual token budget (128) cannot be larger than the engine's max vision tokens per image (64).", e.Message);
        e = Assert.ThrowsAny<LiteRtLmException>(() =>
            ModelDataProcessorFactory.ValidateVisualTokenBudget(new DataProcessorArguments { VisualTokenBudget = 0 }, maxVisionTokensPerImage: 64));
        Assert.Equal("Visual token budget must be positive.", e.Message);
    }

    // ---- generic_data_processor_test.cc ----

    private static AudioPreprocessorConfig GenericTestAudioConfig() => AudioPreprocessorConfig.Create(
        sampleRateHz: 16000, numChannels: 1, frameLength: 320, hopLength: 160, fftLength: 512, inputScale: 1.0f, preEmphasisFactor: 0.0f,
        numMelBins: 128, melLowHz: 0.0f, melHighHz: 8000.0f, melFloor: 1e-3f, normalizeMel: false, addFloorToMelBeforeLog: true,
        semicausalPadding: true, nonZeroHanning: false, periodicHanning: true, fftPaddingType: AudioPreprocessorConfig.FftPaddingType.Right,
        skipMelSpectrogramExtraction: false);

    [Fact]
    public void GenericToInputDataVectorMultimodal()
    {
        string imagePath = ImageTestdata("apple.bmp");
        string audioPath = ImageTestdata("audio_sample.wav");
        var config = new GenericDataProcessorConfig
        {
            Multimodal = new MultimodalConfig
            {
                ImageEnabled = true,
                ImagePreprocessParameter = new ImagePreprocessParameter { TargetDimensions = [1, 224, 128, 3] },
                AudioEnabled = true,
                AudioPreprocessorConfig = GenericTestAudioConfig(),
                ProcessingConfig = new MultimodalPromptProcessingConfig
                {
                    DelimiterRegex = "(<img>|<audio>)",
                    ImageTokenRegex = "<img>",
                    AudioTokenRegex = "<audio>",
                    BoiToken = "<boi>",
                    EoiToken = "<eoi>",
                    ImagePrefix = "img_",
                    ImageSuffix = "_img",
                    AddImageEnd = false,
                    BoaToken = "<boa>",
                    EoaToken = "<eoa>",
                    AudioPrefix = "aud_",
                    AudioSuffix = "_aud",
                    AddAudioEnd = true,
                },
            },
        };
        var processor = GenericDataProcessor.Create(config, null);
        var messages = new JsonArray(new JsonObject
        {
            ["role"] = "user",
            ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = "Show: " },
                new JsonObject { ["type"] = "image", ["path"] = imagePath }, new JsonObject { ["type"] = "text", ["text"] = ", Listen: " },
                new JsonObject { ["type"] = "audio", ["path"] = audioPath }, new JsonObject { ["type"] = "text", ["text"] = ". Finish." }),
        });
        var inputs = processor.ToInputDataVector("Show: <img>, Listen: <audio>. Finish.", messages, new DataProcessorArguments());

        var expectedImage = new StbImagePreprocessor().Preprocess(new InputImage(File.ReadAllBytes(imagePath)),
            new ImagePreprocessParameter { TargetDimensions = [1, 224, 128, 3] });
        var expectedAudio = AudioPreprocessorMiniAudio.Create(GenericTestAudioConfig()).Preprocess(new InputAudio(File.ReadAllBytes(audioPath)));
        Assert.Equal(8, inputs.Count);
        AssertText("Show: img_<boi>", inputs[0]);
        var image = Assert.IsType<InputImage>(inputs[1]);
        Assert.Equal(expectedImage.Tensor!.TensorType.Layout.Dimensions, image.Tensor!.TensorType.Layout.Dimensions);
        Assert.Equal(expectedImage.Tensor.ToArray<float>(), image.Tensor.ToArray<float>());
        AssertText("_img", inputs[2]);
        AssertText(", Listen: aud_<boa>", inputs[3]);
        Assert.Equal(expectedAudio.GetPreprocessedAudioTensor().ToArray<float>(),
            Assert.IsType<InputAudio>(inputs[4]).GetPreprocessedAudioTensor().ToArray<float>());
        Assert.IsType<InputAudioEnd>(inputs[5]);
        AssertText("_aud", inputs[6]);
        AssertText(". Finish.", inputs[7]);
    }

    [Fact]
    public void GenericCloneStateMultimodal()
    {
        var config = new GenericDataProcessorConfig { Multimodal = new MultimodalConfig { AudioEnabled = true, AudioPreprocessorConfig = GenericTestAudioConfig() } };
        var processor1 = GenericDataProcessor.Create(config, null);
        var processor2 = GenericDataProcessor.Create(config, null);
        // Verify that CloneState succeeds.
        processor2.CloneState(processor1);
        // Port: processors of another type are rejected, those without state are Unimplemented.
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => processor2.CloneState(new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null))).Code);
        var gemma4 = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null);
        Assert.Equal(StatusCode.Unimplemented,
            Assert.ThrowsAny<LiteRtLmException>(() => gemma4.CloneState(new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null))).Code);
    }

    /// <summary>An unset delimiter regex has no capturing group, so RE2::FindAndConsume never splits the prompt.</summary>
    [Fact]
    public void GenericWithoutDelimiterKeepsThePrompt()
    {
        var processor = GenericDataProcessor.Create(new GenericDataProcessorConfig
        {
            Multimodal = new MultimodalConfig { ImageEnabled = true, ImagePreprocessParameter = new ImagePreprocessParameter { TargetDimensions = [1, 8, 8, 3] } },
        }, null);
        AssertText("a <img> b", Assert.Single(processor.ToInputDataVector("a <img> b", [], new DataProcessorArguments())));
    }

    // ---- engine_vision_utils_test.cc ----

    private static Model VisionModel(string name) => Model.CreateFromFile(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "vision", name + ".tflite"));

    private static LlmMetadata Metadata(LlmModelType type) => new() { LlmModelType = type };

    [Fact]
    public void SelectsSignaturesFromGemma4Metadata()
    {
        var settings = new EngineSettings();
        var vision = new VisionExecutorSettings();
        // Default Gemma4 pooling_kernel_size is 3 -> 2520 / 9 = 280 tokens.
        EngineVisionUtils.MaybeSelectVisionSignatures(settings, vision, VisionModel("budgets_gemma4"), null,
            Metadata(new LlmModelType { Gemma4 = new Gemma4 { MaxNumPatches = 2520 } }));
        Assert.Equal(280, settings.MaxVisionTokensPerImage);
        Assert.Equal(["vision_70", "vision_280"], vision.EncoderSelectedSignatures);
    }

    [Fact]
    public void SelectsSignaturesFromLfm2Metadata()
    {
        var settings = new EngineSettings();
        var vision = new VisionExecutorSettings();
        // Default LFM2 pooling_kernel_size is 2 -> 1024 / 4 = 256 tokens.
        EngineVisionUtils.MaybeSelectVisionSignatures(settings, vision, VisionModel("budgets_lfm2"), null,
            Metadata(new LlmModelType { Lfm2 = new Lfm2 { MaxNumPatches = 1024 } }));
        Assert.Equal(256, settings.MaxVisionTokensPerImage);
        Assert.Equal(["vision_64", "vision_256"], vision.EncoderSelectedSignatures);
    }

    [Fact]
    public void SelectsSignaturesFromQwen4MetadataAndUserOverride()
    {
        var encoder = VisionModel("budgets_qwen4");
        var adapter = VisionModel("budgets_qwen4");
        // Default Qwen4 max_num_patches is 2304, pooling_kernel_size is 2 -> 576.
        var metadata = Metadata(new LlmModelType { Qwen4 = new Qwen4() });
        var defaults = new EngineSettings();
        var vision = new VisionExecutorSettings();
        EngineVisionUtils.MaybeSelectVisionSignatures(defaults, vision, encoder, adapter, metadata);
        Assert.Equal(576, defaults.MaxVisionTokensPerImage);
        Assert.Equal(["vision_64", "vision_256", "vision_576"], vision.EncoderSelectedSignatures);
        Assert.Equal(["vision_64", "vision_256", "vision_576"], vision.AdapterSelectedSignatures);

        // Explicit user override selects only signatures up to 256 tokens.
        var overridden = new EngineSettings { MaxVisionTokensPerImage = 256 };
        vision = new VisionExecutorSettings();
        EngineVisionUtils.MaybeSelectVisionSignatures(overridden, vision, encoder, adapter, metadata);
        Assert.Equal(["vision_64", "vision_256"], vision.EncoderSelectedSignatures);
        Assert.Equal(["vision_64", "vision_256"], vision.AdapterSelectedSignatures);

        // Text-only bundle without a vision encoder is a safe no-op.
        vision = new VisionExecutorSettings();
        EngineVisionUtils.MaybeSelectVisionSignatures(new EngineSettings(), vision, null, null, metadata);
        Assert.Empty(vision.EncoderSelectedSignatures);
    }

    [Fact]
    public void RejectsNonPositiveMaxVisionTokensPerImage()
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            EngineVisionUtils.MaybeSelectVisionSignatures(new EngineSettings { MaxVisionTokensPerImage = 0 }, new VisionExecutorSettings(), null, null, null));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void SkipsSelectionWhenVisionEncoderIsAbsent()
    {
        var vision = new VisionExecutorSettings();
        EngineVisionUtils.MaybeSelectVisionSignatures(new EngineSettings(), vision, null, null,
            Metadata(new LlmModelType { Gemma4 = new Gemma4 { MaxNumPatches = 2520 } }));
        Assert.Empty(vision.EncoderSelectedSignatures);
    }
}
