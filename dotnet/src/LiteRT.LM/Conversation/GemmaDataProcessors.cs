// Port of runtime/conversation/model_data_processor/gemma3_data_processor.{h,cc}, gemma4_data_processor.{h,cc}, their
// configs and CreateGemma3DataProcessorConfig / CreateGemma4DataProcessorConfig (model_data_processor_factory_common.cc),
// with the image / audio prompts of Gemma 3 / 3n and Gemma 4 (ProcessMultimodalPrompt with StbImagePreprocessor and
// AudioPreprocessorMiniAudio).
//
// Port note: the LLGuidance tool-call constraints (CreateConstraint, constraint_mode) are not ported yet.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Components.ToolUse;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>Gemma3DataProcessorConfig.</summary>
public sealed class Gemma3DataProcessorConfig : DataProcessorConfig
{
    /// <summary>The string for beginning of image token.</summary>
    public string BoiToken { get; set; } = "<start_of_image>";
    /// <summary>The string for end of image token.</summary>
    public string EoiToken { get; set; } = "<end_of_image>";
    public int ImageTensorHeight { get; set; } = 768;
    public int ImageTensorWidth { get; set; } = 768;
    /// <summary>The string for beginning of audio token.</summary>
    public string BoaToken { get; set; } = "<start_of_audio>";
    /// <summary>The string for end of audio token.</summary>
    public string EoaToken { get; set; } = "<end_of_audio>";

    public string CodeFenceStart { get; set; } = "```tool_code\n";
    public string CodeFenceEnd { get; set; } = "\n```";
    public string SyntaxType { get; set; } = "python";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = @"print\((?:default_api\.)?(.+\(.*\))\)";
}

/// <summary>Gemma4DataProcessorConfig.</summary>
public sealed class Gemma4DataProcessorConfig : DataProcessorConfig
{
    /// <summary>The string for beginning of image token.</summary>
    public string BoiToken { get; set; } = "<|image>";
    /// <summary>The string for end of image token.</summary>
    public string EoiToken { get; set; } = "<image|>";
    /// <summary>The patch width that the image preprocessor should patchify the image to.</summary>
    public int PatchWidth { get; set; } = 16;
    /// <summary>The patch height that the image preprocessor should patchify the image to.</summary>
    public int PatchHeight { get; set; } = 16;
    /// <summary>The maximum number of patches of an image: larger images are downsampled (keeping the aspect ratio) to
    /// fit it before patchifying.</summary>
    public int MaxNumPatches { get; set; } = 2520;
    /// <summary>The pooling kernel size that the image preprocessor should use for patchifying the image.</summary>
    public int PoolingKernelSize { get; set; } = 3;
    /// <summary>Whether to perform 2-stage sub-patch merging in the image preprocessor (Gemma 4 12B).</summary>
    public bool MergePatches { get; set; }
    /// <summary>The string for beginning of audio token.</summary>
    public string BoaToken { get; set; } = "<|audio>";
    /// <summary>The string for end of audio token.</summary>
    public string EoaToken { get; set; } = "<audio|>";
    /// <summary>Whether to skip the Mel spectrogram extraction.</summary>
    public bool SkipMelSpectrogramExtraction { get; set; }

    public string CodeFenceStart { get; set; } = "<|tool_call>";
    public string CodeFenceEnd { get; set; } = "<tool_call|>";
    public string ChannelStart { get; set; } = "";
    public string ChannelEnd { get; set; } = "";
    public string OpenQuote { get; set; } = "<|\"|>";
    public string CloseQuote { get; set; } = "<|\"|>";
    public string FunctionResponseStart { get; set; } = "<|tool_response>";
    public string SyntaxType { get; set; } = "fc";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = "";
}

/// <summary>Shared text paths of the Gemma processors.</summary>
internal static class GemmaText
{
    /// <summary>ProcessMultimodalPrompt for prompts without media: validates the content items (LoadItemData) and
    /// returns the prompt as one text input (none for an empty prompt).</summary>
    public static List<InputData> ProcessTextPrompt(string prompt, JsonArray messages, Regex delimiter)
    {
        foreach (var m in messages)
        {
            if (m is not JsonObject msg || msg["content"] is not JsonArray content) continue;
            foreach (var item in content)
            {
                if (item is not JsonObject it || !it.ContainsKey("type")) continue;
                if (it["type"] is not JsonValue tv || !tv.TryGetValue(out string? type))
                    throw LiteRtLmException.InvalidArgument("Item `type` must be a string.");
                switch (type)
                {
                    case "text":
                        if (it["text"] is not JsonValue t || !t.TryGetValue(out string? _))
                            throw LiteRtLmException.InvalidArgument("Text item `text` must be a string.");
                        break;
                    case "tool_response":
                        break;
                    case "image":
                    case "audio":
                    case "video":
                        throw LiteRtLmException.Unimplemented("Image, audio and video inputs are not ported yet.");
                    default:
                        throw LiteRtLmException.Unimplemented($"Unsupported item type: {type}");
                }
            }
        }
        if (delimiter.IsMatch(prompt)) throw LiteRtLmException.Unimplemented("Image and audio placeholders are not ported yet.");
        return prompt.Length == 0 ? [] : [new InputText(prompt)];
    }

    public static bool IsToolMessage(JsonObject message) => message["role"] is JsonValue r && r.TryGetValue(out string? role) && role == "tool";
}

/// <summary>Gemma3DataProcessor (Gemma 3 and 3n).</summary>
public sealed class Gemma3DataProcessor : ModelDataProcessor
{
    private readonly Gemma3DataProcessorConfig _config;
    private readonly JsonPreface? _preface;
    private readonly StbImagePreprocessor _imagePreprocessor = new();
    private readonly AudioPreprocessorMiniAudio _audioPreprocessor = AudioPreprocessorMiniAudio.Create(Components.Preprocessor.AudioPreprocessorConfig.CreateDefaultUsmConfig());

    /// <summary>CloneStateImpl: copies the other processor's audio preprocessor.</summary>
    protected override void CloneStateImpl(ModelDataProcessor other) => _audioPreprocessor.CopyFrom(((Gemma3DataProcessor)other)._audioPreprocessor);

    public Gemma3DataProcessor(Gemma3DataProcessorConfig config, JsonPreface? preface)
    {
        _config = config;
        _preface = preface;
    }

    public override string CodeFenceStart => _config.CodeFenceStart;
    public override string CodeFenceEnd => _config.CodeFenceEnd;
    public override bool PushDummyUserMessageToPreface() => true;

    private static string FormatToolResponse(JsonNode? toolResponse)
    {
        if (toolResponse is JsonObject o)
        {
            if (o.ContainsKey("tool_response")) return PythonToolFormat.FormatValueAsPython(o["tool_response"]);
            if (o.ContainsKey("response")) return PythonToolFormat.FormatValueAsPython(o["response"]);
        }
        return PythonToolFormat.FormatValueAsPython(toolResponse);
    }

    public override JsonObject MessageToTemplateInput(JsonObject message)
    {
        bool hasToolCalls = message["tool_calls"] is JsonArray;
        bool isTool = GemmaText.IsToolMessage(message);
        if (!hasToolCalls && !isTool) return base.MessageToTemplateInput(message);
        var input = new JsonObject();
        if (message.ContainsKey("role")) input["role"] = message["role"]?.DeepClone();
        if (message.ContainsKey("content"))
        {
            var content = message["content"];
            if (isTool && content is JsonArray items)
            {
                var arr = new JsonArray();
                foreach (var item in items) arr.Add(new JsonObject { ["type"] = "text", ["text"] = FormatToolResponse(item) });
                input["content"] = arr;
            }
            else if (isTool && content is JsonObject)
                input["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = FormatToolResponse(content) });
            else input["content"] = DataUtils.NormalizeContent(content);
        }
        if (message.ContainsKey("tool_calls"))
            input["tool_calls"] = PythonToolFormat.FormatToolCalls(message["tool_calls"], PythonToolFormat.FormatValueAsPython);
        return input;
    }

    public override JsonNode? FormatTools(JsonNode? tools) => PythonToolFormat.FormatToolsArray(tools, PythonToolFormat.FormatToolAsPython);

    /// <summary>ToInputDataVectorImpl: the prompt split at its image / audio placeholders, with the media preprocessed
    /// (images resized to the configured tensor size).</summary>
    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var config = new MultimodalPromptProcessingConfig
        {
            DelimiterRegex = "(<start_of_image>|<image_soft_token>|<start_of_audio>|<audio_soft_token>)",
            ImageTokenRegex = "(<start_of_image>|<image_soft_token>)",
            AudioTokenRegex = "(<start_of_audio>|<audio_soft_token>)",
            BoiToken = _config.BoiToken,
            EoiToken = _config.EoiToken,
            ImagePrefix = "\n\n",
            ImageSuffix = "\n\n",
            AddImageEnd = false,
            BoaToken = _config.BoaToken,
            EoaToken = _config.EoaToken,
            AudioPrefix = "\n\n",
            AudioSuffix = "\n\n",
            AddAudioEnd = true,
        };
        var imageParameter = new ImagePreprocessParameter { TargetDimensions = [1, _config.ImageTensorHeight, _config.ImageTensorWidth, 3] };
        return MultimodalProcessorHelper.ProcessMultimodalPrompt(renderedTemplatePrompt, messages, _imagePreprocessor, _audioPreprocessor, config,
            imageParameter, visualTokenBudget: null, args.DryRun);
    }

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], _preface, _config.CodeFenceStart, _config.CodeFenceEnd,
            ToolCallParsing.GetSyntaxType(_config.SyntaxType),
            new ParserOptions { EscapeFenceStrings = _config.EscapeFenceStrings, ToolCodeRegex = _config.ToolCodeRegex, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>GetTokenString: a token's string; the token ids form is not accepted.</summary>
    internal static string GetTokenString(TokenUnion token) =>
        token.HasTokenStr ? token.TokenStr : throw LiteRtLmException.InvalidArgument("token_str field is not set in TokenUnion.");

    /// <summary>CreateGemma3DataProcessorConfig: the image / audio tokens and the image tensor size of the Gemma 3n
    /// or Gemma 3 model type (a proto field equal to its default keeps the config's default).</summary>
    public static Gemma3DataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        var config = new Gemma3DataProcessorConfig();
        if (modelType.ModelTypeCase == LlmModelType.ModelTypeOneofCase.Gemma3N)
        {
            var g = modelType.Gemma3N;
            if (g.StartOfImageToken is not null) config.BoiToken = GetTokenString(g.StartOfImageToken);
            if (g.EndOfImageToken is not null) config.EoiToken = GetTokenString(g.EndOfImageToken);
            if (g.StartOfAudioToken is not null) config.BoaToken = GetTokenString(g.StartOfAudioToken);
            if (g.EndOfAudioToken is not null) config.EoaToken = GetTokenString(g.EndOfAudioToken);
            var d = new Gemma3N();
            if (g.ImageTensorHeight != d.ImageTensorHeight) config.ImageTensorHeight = g.ImageTensorHeight;
            if (g.ImageTensorWidth != d.ImageTensorWidth) config.ImageTensorWidth = g.ImageTensorWidth;
        }
        else if (modelType.ModelTypeCase == LlmModelType.ModelTypeOneofCase.Gemma3)
        {
            var g = modelType.Gemma3;
            if (g.StartOfImageToken is not null) config.BoiToken = GetTokenString(g.StartOfImageToken);
            if (g.EndOfImageToken is not null) config.EoiToken = GetTokenString(g.EndOfImageToken);
            var d = new Gemma3();
            if (g.ImageTensorHeight != d.ImageTensorHeight) config.ImageTensorHeight = g.ImageTensorHeight;
            if (g.ImageTensorWidth != d.ImageTensorWidth) config.ImageTensorWidth = g.ImageTensorWidth;
        }
        else throw LiteRtLmException.InvalidArgument("Gemma3N or Gemma3 LlmModelType is required to create Gemma3DataProcessorConfig.");
        return config;
    }
}

/// <summary>Gemma4DataProcessor.</summary>
public sealed class Gemma4DataProcessor : ModelDataProcessor
{
    private readonly Gemma4DataProcessorConfig _config;
    private readonly JsonPreface? _preface;
    private readonly StbImagePreprocessor _imagePreprocessor = new();
    private readonly AudioPreprocessorMiniAudio _audioPreprocessor;

    public Gemma4DataProcessor(Gemma4DataProcessorConfig config, JsonPreface? preface)
    {
        _config = config;
        _preface = preface;
        // For Gemma4 models without mel-spectrogram extraction, 640 PCM samples make one audio token.
        _audioPreprocessor = AudioPreprocessorMiniAudio.Create(
            Components.Preprocessor.AudioPreprocessorConfig.CreateDefaultGemma4Config(config.SkipMelSpectrogramExtraction));
    }

    public override string CodeFenceStart => _config.CodeFenceStart;
    public override string CodeFenceEnd => _config.CodeFenceEnd;

    /// <summary>ToInputDataVectorImpl: the prompt split at its image / audio placeholders; images are patchified (at most
    /// max_num_patches patches, or the visual token budget times pooling_kernel_size^2) and end with an image end, audio
    /// ends with an audio end, without prefixes or suffixes.</summary>
    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var config = new MultimodalPromptProcessingConfig
        {
            DelimiterRegex = @"(<start_of_image>|<\|image\|>|<start_of_audio>|<\|audio\|>)",
            ImageTokenRegex = @"(<start_of_image>|<\|image\|>)",
            AudioTokenRegex = @"(<start_of_audio>|<\|audio\|>)",
            BoiToken = _config.BoiToken,
            EoiToken = _config.EoiToken,
            ImagePrefix = "",
            ImageSuffix = "",
            AddImageEnd = true,
            BoaToken = _config.BoaToken,
            EoaToken = _config.EoaToken,
            AudioPrefix = "",
            AudioSuffix = "",
            AddAudioEnd = true,
        };
        var imageParameter = new ImagePreprocessParameter
        {
            Patchify = new ImagePreprocessParameter.PatchifyConfig(_config.PatchWidth, _config.PatchHeight, _config.MaxNumPatches,
                _config.PoolingKernelSize, MergePatches: _config.MergePatches),
        };
        return MultimodalProcessorHelper.ProcessMultimodalPrompt(renderedTemplatePrompt, messages, _imagePreprocessor, _audioPreprocessor, config,
            imageParameter, args.VisualTokenBudget, args.DryRun);
    }

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], _preface, _config.CodeFenceStart, _config.CodeFenceEnd,
            ToolCallParsing.GetSyntaxType(_config.SyntaxType),
            new ParserOptions { EscapeFenceStrings = _config.EscapeFenceStrings, ToolCodeRegex = _config.ToolCodeRegex, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>CreateGemma4DataProcessorConfig.</summary>
    public static Gemma4DataProcessorConfig CreateConfig(LlmModelType modelType, IReadOnlyList<Channel> channels)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Gemma4)
            throw LiteRtLmException.InvalidArgument("Gemma4 LlmModelType is required to create Gemma4DataProcessorConfig.");
        var g = modelType.Gemma4;
        var config = new Gemma4DataProcessorConfig();
        // proto3 fields override the defaults when they differ from the proto default.
        if (g.CodeFenceStart.Length > 0) config.CodeFenceStart = g.CodeFenceStart;
        if (g.CodeFenceEnd.Length > 0) config.CodeFenceEnd = g.CodeFenceEnd;
        if (g.SyntaxType.Length > 0) config.SyntaxType = g.SyntaxType;
        if (g.EscapeFenceStrings) config.EscapeFenceStrings = true;
        if (g.ToolCodeRegex.Length > 0) config.ToolCodeRegex = g.ToolCodeRegex;
        if (g.OpenQuote.Length > 0) config.OpenQuote = g.OpenQuote;
        if (g.CloseQuote.Length > 0) config.CloseQuote = g.CloseQuote;
        if (g.FunctionResponseStart.Length > 0) config.FunctionResponseStart = g.FunctionResponseStart;
        if (g.StartOfImageToken is not null) config.BoiToken = Gemma3DataProcessor.GetTokenString(g.StartOfImageToken);
        if (g.EndOfImageToken is not null) config.EoiToken = Gemma3DataProcessor.GetTokenString(g.EndOfImageToken);
        if (g.StartOfAudioToken is not null) config.BoaToken = Gemma3DataProcessor.GetTokenString(g.StartOfAudioToken);
        if (g.EndOfAudioToken is not null) config.EoaToken = Gemma3DataProcessor.GetTokenString(g.EndOfAudioToken);
        if (g.PatchWidth != 0) config.PatchWidth = g.PatchWidth;
        if (g.PatchHeight != 0) config.PatchHeight = g.PatchHeight;
        if (g.MaxNumPatches != 0) config.MaxNumPatches = g.MaxNumPatches;
        if (g.PoolingKernelSize != 0) config.PoolingKernelSize = g.PoolingKernelSize;
        if (g.MergePatches) config.MergePatches = true;
        if (g.SkipMelSpectrogramExtraction) config.SkipMelSpectrogramExtraction = true;
        // As elsewhere, the first channel is the thinking channel.
        if (channels.Count > 0)
        {
            config.ChannelStart = channels[0].Start;
            config.ChannelEnd = channels[0].End;
        }
        return config;
    }
}
