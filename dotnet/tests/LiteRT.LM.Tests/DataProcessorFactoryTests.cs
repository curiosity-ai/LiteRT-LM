// Ported from runtime/conversation/model_data_processor/model_data_processor_factory_test.cc (config creation and
// validation; the typed-arguments checks have no C# counterpart: DataProcessorArguments is one class).
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Channel = LiteRT.LM.Conversation.Channel;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class DataProcessorFactoryTests
{
    private static DataProcessorConfig Config(LlmModelType type, ToolCallConfig? tools = null, IReadOnlyList<Channel>? channels = null,
        TextContentConfig? text = null) =>
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(type, tools, channels ?? [], text);

    private static void AssertInvalid(Action a) => Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(a).Code);

    private static ToolCallConfig RegexConfig(string toolCallRegex, string argumentRegex = "") => new()
    {
        FenceStart = "<tool_call>",
        FenceEnd = "</tool_call>",
        RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = toolCallRegex, ArgumentRegex = argumentRegex },
    };

    [Fact]
    public void GenericWithToolCallConfigs()
    {
        var generic = new LlmModelType { GenericModel = new GenericModel() };
        Assert.IsType<GenericDataProcessorConfig>(Config(generic));
        var fc = new ToolCallConfig { FenceStart = "<|tool_call>", FenceEnd = "<tool_call|>", FcSyntax = new ToolCallConfig.Types.FcSyntax { EscapeTag = "<|\"|>" } };
        Assert.Equal("<|\"|>", ((GenericDataProcessorConfig)Config(generic, fc)).ToolCallConfig!.FcSyntax.EscapeTag);
        var regex = RegexConfig("(?s)<function=([^>]+)>(.*?)</function>", @"(?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>");
        var config = Config(generic, regex);
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, new JsonPreface
        {
            Tools = JsonNode.Parse("""[{"type": "function", "function": {"name": "get_weather"}}]"""),
        });
        var message = processor.ToMessage(new Responses(TaskState.Processing)
        {
            Texts = ["<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"],
        }, new DataProcessorArguments());
        Assert.Equal(JsonNode.Parse("""{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris"}}}]}""")!.ToJsonString(),
            message.ToJsonString());
    }

    [Fact]
    public void ToolCallConfigValidation()
    {
        var valid = RegexConfig("(?s)<function=([^>]+)>(.*?)</function>");
        AssertInvalid(() => Config(new LlmModelType { Gemma3 = new Gemma3() }, valid));
        AssertInvalid(() => Config(new LlmModelType { GenericModel = new GenericModel() }, new ToolCallConfig { FenceStart = "<tool_call>", FenceEnd = "</tool_call>" }));
    }

    [Fact]
    public void GenericWithJsonToolCallAndTextContentConfig()
    {
        var generic = new LlmModelType { GenericModel = new GenericModel() };
        var tools = new ToolCallConfig
        {
            FenceStart = "<|message_model|>",
            FenceEnd = "<|end_message|>",
            JsonSyntax = new ToolCallConfig.Types.JsonSyntax { PayloadMarker = "<|content_invoke_tool_json|>" },
        };
        var text = new TextContentConfig { Start = "<|message_model|><|content_text|>", End = "<|end_message|>" };
        var config = (GenericDataProcessorConfig)Config(generic, tools, text: text);
        Assert.Equal("<|content_invoke_tool_json|>", config.ToolCallConfig!.JsonSyntax.PayloadMarker);
        Assert.Equal("<|message_model|><|content_text|>", config.TextContentConfig!.Start);
        AssertInvalid(() => Config(new LlmModelType { Gemma3 = new Gemma3() }, text: text));
        AssertInvalid(() => Config(generic, text: new TextContentConfig { Start = "<|message_model|><|content_text|>" }));
        AssertInvalid(() => Config(generic, tools, text: new TextContentConfig { Start = "<|message_model|>", End = "<|end_message|>" }));
    }

    /// <summary>CreateGemma4DataProcessorConfig: merge_patches and skip_mel_spectrogram_extraction (the 12B layout,
    /// golden-tested in tests/golden/multimodal_gemma4_merged).</summary>
    [Fact]
    public void Gemma4MergePatchesAndSkipMel()
    {
        var plain = Assert.IsType<Gemma4DataProcessorConfig>(Config(new LlmModelType { Gemma4 = new Gemma4() }));
        Assert.Equal((false, false), (plain.MergePatches, plain.SkipMelSpectrogramExtraction));
        var g = Assert.IsType<Gemma4DataProcessorConfig>(Config(new LlmModelType
        {
            Gemma4 = new Gemma4 { MergePatches = true, SkipMelSpectrogramExtraction = true },
        }));
        Assert.Equal((true, true), (g.MergePatches, g.SkipMelSpectrogramExtraction));
    }

    /// <summary>CreateLfm2DataProcessor of model_data_processor_factory_test.cc, plus the image fields of the proto.</summary>
    [Fact]
    public void CreateLfm2DataProcessor()
    {
        var config = Assert.IsType<Lfm2DataProcessorConfig>(Config(new LlmModelType { Lfm2 = new Lfm2() }));
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null);
        Assert.Single(processor.ToInputDataVector("test prompt", [], new DataProcessorArguments()));
        Assert.Equal(16, config.PatchWidth);
        Assert.Equal(16, config.PatchHeight);
        Assert.Equal((1024, 2, 512, 512, 1.0f / 255), (config.MaxNumPatches, config.PoolingKernelSize, config.ImageHeight, config.ImageWidth,
            config.NormalizationRescaleFactor));
        Assert.Equal([0.5f, 0.5f, 0.5f], config.NormalizationMean);
        var lfm2 = new Lfm2
        {
            StartOfImageToken = new TokenUnion { TokenStr = "<boi>" }, EndOfImageToken = new TokenUnion { TokenStr = "<eoi>" },
            PatchWidth = 14, PatchHeight = 14, MaxNumPatches = 256, PoolingKernelSize = 4, ImageTensorHeight = 224, ImageTensorWidth = 336,
            NormalizationRescaleFactor = 0.5f, CodeFenceStart = "<tc>", CodeFenceEnd = "</tc>", EscapeFenceStrings = false,
        };
        lfm2.NormalizationMean.Add([0.1f, 0.2f, 0.3f]);
        lfm2.NormalizationStd.Add([0.4f, 0.5f, 0.6f]);
        var c = Assert.IsType<Lfm2DataProcessorConfig>(Config(new LlmModelType { Lfm2 = lfm2 }));
        Assert.Equal(("<boi>", "<eoi>", 14, 14, 256, 4, 224, 336, 0.5f), (c.BoiToken, c.EoiToken, c.PatchWidth, c.PatchHeight, c.MaxNumPatches,
            c.PoolingKernelSize, c.ImageHeight, c.ImageWidth, c.NormalizationRescaleFactor));
        Assert.Equal([0.1f, 0.2f, 0.3f], c.NormalizationMean);
        Assert.Equal([0.4f, 0.5f, 0.6f], c.NormalizationStd);
        Assert.Equal(("<tc>", "</tc>", false), (c.CodeFenceStart, c.CodeFenceEnd, c.EscapeFenceStrings));
    }

    [Fact]
    public void ModelSpecificConfigs()
    {
        Assert.IsType<Gemma3DataProcessorConfig>(Config(new LlmModelType { Gemma3N = new Gemma3N() }));
        Assert.IsType<Gemma3DataProcessorConfig>(Config(new LlmModelType { Gemma3 = new Gemma3() }));
        Assert.IsType<Qwen3DataProcessorConfig>(Config(new LlmModelType { Qwen3 = new Qwen3() }));
        Assert.IsType<Qwen3DataProcessorConfig>(Config(new LlmModelType { Qwen2P5 = new Qwen2p5() }));
        Assert.IsType<Lfm2DataProcessorConfig>(Config(new LlmModelType { Lfm2 = new Lfm2() }));
        Assert.IsType<MiniCpm5DataProcessorConfig>(Config(new LlmModelType { Minicpm5 = new MiniCPM5() }));
        var fg = (FunctionGemmaDataProcessorConfig)Config(new LlmModelType
        {
            FunctionGemma = new FunctionGemma { OpenQuote = "<<", CloseQuote = ">>", FunctionResponseStart = "<resp>" },
        });
        Assert.Equal(("<<", ">>", "<resp>"), (fg.OpenQuote, fg.CloseQuote, fg.FunctionResponseStart));
        var g4 = (Gemma4DataProcessorConfig)Config(new LlmModelType { Gemma4 = new Gemma4() });
        Assert.Equal(("", ""), (g4.ChannelStart, g4.ChannelEnd));
        g4 = (Gemma4DataProcessorConfig)Config(new LlmModelType { Gemma4 = new Gemma4() }, channels:
            [new Channel("thought", "<|channel>thought\n", "<channel|>"), new Channel("other", "<other>", "</other>")]);
        Assert.Equal(("<|channel>thought\n", "<channel|>"), (g4.ChannelStart, g4.ChannelEnd));
        foreach (var c in new DataProcessorConfig[]
                 {
                     Config(new LlmModelType { Qwen3 = new Qwen3() }), Config(new LlmModelType { Lfm2 = new Lfm2() }),
                     Config(new LlmModelType { Minicpm5 = new MiniCPM5() }), fg, g4,
                 })
        {
            var p = ModelDataProcessorFactory.CreateModelDataProcessor(c, null);
            Assert.Equal(["test prompt"], p.ToInputDataVector("test prompt", [], new DataProcessorArguments()));
            Assert.Equal("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""",
                p.ToMessage(new Responses(TaskState.Processing) { Texts = ["test response"] }, new DataProcessorArguments()).ToJsonString());
        }
    }

    [Fact]
    public void Qwen4Configs()
    {
        var regex = RegexConfig("(?s)<function=([^>\\n]+)>(.*?)</function>", "(?s)<parameter=([^>\\n]+)>\\n?(.*?)\\n?</parameter>");
        var config = (Qwen4DataProcessorConfig)Config(new LlmModelType { Qwen4 = new Qwen4 { PatchWidth = 16, MaxNumPatches = 256 } }, regex);
        Assert.NotNull(config.ToolCallConfig);
        Assert.Equal(1, config.TemporalPatchSize);
        Assert.Equal(["test prompt"], ModelDataProcessorFactory.CreateModelDataProcessor(config, null).ToInputDataVector("test prompt", [], new DataProcessorArguments()));
        Assert.Equal(2, ((Qwen4DataProcessorConfig)Config(new LlmModelType { Qwen4 = new Qwen4 { TemporalPatchSize = 2 } })).TemporalPatchSize);
        AssertInvalid(() => Config(new LlmModelType { Qwen4 = new Qwen4 { TemporalPatchSize = 3 } }));
    }
}
