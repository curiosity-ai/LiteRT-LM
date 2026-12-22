// Port of runtime/conversation/model_data_processor/gemma3_data_processor.{h,cc}, gemma4_data_processor.{h,cc}, their
// configs and CreateGemma3DataProcessorConfig / CreateGemma4DataProcessorConfig (model_data_processor_factory_common.cc),
// for text prompts.
//
// Port note: image / audio prompts (ProcessMultimodalPrompt with the image and audio preprocessors), tool-call parsing,
// Python-style tool formatting (FormatToolAsPython / FormatValueAsPython) and the LLGuidance tool-call constraints are
// not ported yet; they fail with Unimplemented.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>Gemma3DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Gemma3DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "```tool_code\n";
    public string CodeFenceEnd { get; set; } = "\n```";
}

/// <summary>Gemma4DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Gemma4DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "<|tool_call>";
    public string CodeFenceEnd { get; set; } = "<tool_call|>";
    public string ChannelStart { get; set; } = "";
    public string ChannelEnd { get; set; } = "";
}

/// <summary>Shared text paths of the Gemma processors.</summary>
internal static class GemmaText
{
    /// <summary>ProcessMultimodalPrompt for prompts without media: validates the content items (LoadItemData) and
    /// returns the prompt as one text input (none for an empty prompt).</summary>
    public static List<string> ProcessTextPrompt(string prompt, JsonArray messages, Regex delimiter)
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
        return prompt.Length == 0 ? [] : [prompt];
    }

    /// <summary>ResponseTextToMessage without tool-call parsing.</summary>
    public static JsonObject ResponseTextToMessage(string text, JsonPreface? preface)
    {
        if (preface?.Tools is JsonArray { Count: > 0 }) throw LiteRtLmException.Unimplemented("Tool-call parsing is not ported yet.");
        return DataUtils.TextMessage(text);
    }
}

/// <summary>Gemma3DataProcessor (Gemma 3 and 3n), text prompts.</summary>
public sealed class Gemma3DataProcessor : ModelDataProcessor
{
    private static readonly Regex Delimiter = new("(<start_of_image>|<image_soft_token>|<start_of_audio>|<audio_soft_token>)", RegexOptions.CultureInvariant);
    private readonly Gemma3DataProcessorConfig _config;
    private readonly JsonPreface? _preface;

    public Gemma3DataProcessor(Gemma3DataProcessorConfig config, JsonPreface? preface)
    {
        _config = config;
        _preface = preface;
    }

    public override string CodeFenceStart => _config.CodeFenceStart;
    public override string CodeFenceEnd => _config.CodeFenceEnd;
    public override bool PushDummyUserMessageToPreface() => true;

    public override JsonObject MessageToTemplateInput(JsonObject message)
    {
        bool hasToolCalls = message["tool_calls"] is JsonArray;
        bool isTool = message["role"] is JsonValue r && r.TryGetValue(out string? role) && role == "tool";
        if (!hasToolCalls && !isTool) return base.MessageToTemplateInput(message);
        throw LiteRtLmException.Unimplemented("Gemma 3 tool calls and tool responses (Python formatting) are not ported yet.");
    }

    public override JsonNode? FormatTools(JsonNode? tools)
    {
        // FormatToolsArray(FormatToolAsPython): an empty array stays empty.
        if (tools is JsonArray { Count: 0 }) return new JsonArray();
        throw LiteRtLmException.Unimplemented("Gemma 3 tool formatting (FormatToolAsPython) is not ported yet.");
    }

    public override List<string> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        GemmaText.ProcessTextPrompt(renderedTemplatePrompt, messages, Delimiter);

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        GemmaText.ResponseTextToMessage(responses.Texts[0], _preface);

    /// <summary>CreateGemma3DataProcessorConfig: the image / audio tokens it reads only matter for media prompts.</summary>
    public static Gemma3DataProcessorConfig CreateConfig(LlmModelType modelType) => new();
}

/// <summary>Gemma4DataProcessor, text prompts.</summary>
public sealed class Gemma4DataProcessor : ModelDataProcessor
{
    private static readonly Regex Delimiter = new(@"(<start_of_image>|<\|image\|>|<start_of_audio>|<\|audio\|>)", RegexOptions.CultureInvariant);
    private readonly Gemma4DataProcessorConfig _config;
    private readonly JsonPreface? _preface;

    public Gemma4DataProcessor(Gemma4DataProcessorConfig config, JsonPreface? preface)
    {
        _config = config;
        _preface = preface;
    }

    public override string CodeFenceStart => _config.CodeFenceStart;
    public override string CodeFenceEnd => _config.CodeFenceEnd;

    public override List<string> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        GemmaText.ProcessTextPrompt(renderedTemplatePrompt, messages, Delimiter);

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        GemmaText.ResponseTextToMessage(responses.Texts[0], _preface);

    /// <summary>CreateGemma4DataProcessorConfig.</summary>
    public static Gemma4DataProcessorConfig CreateConfig(LlmModelType modelType, IReadOnlyList<Channel> channels)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Gemma4)
            throw LiteRtLmException.InvalidArgument("Gemma4 LlmModelType is required to create Gemma4DataProcessorConfig.");
        var g = modelType.Gemma4;
        var config = new Gemma4DataProcessorConfig();
        if (g.CodeFenceStart.Length > 0) config.CodeFenceStart = g.CodeFenceStart;
        if (g.CodeFenceEnd.Length > 0) config.CodeFenceEnd = g.CodeFenceEnd;
        // As elsewhere, the first channel is the thinking channel.
        if (channels.Count > 0)
        {
            config.ChannelStart = channels[0].Start;
            config.ChannelEnd = channels[0].End;
        }
        return config;
    }
}
