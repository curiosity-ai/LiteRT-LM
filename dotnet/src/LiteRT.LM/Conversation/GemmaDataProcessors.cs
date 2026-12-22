// Port of runtime/conversation/model_data_processor/gemma3_data_processor.{h,cc}, gemma4_data_processor.{h,cc}, their
// configs and CreateGemma3DataProcessorConfig / CreateGemma4DataProcessorConfig (model_data_processor_factory_common.cc),
// for text prompts.
//
// Port note: image / audio prompts (ProcessMultimodalPrompt with the image and audio preprocessors) and the LLGuidance
// tool-call constraints are not ported yet; media prompts fail with Unimplemented.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.ToolUse;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>Gemma3DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Gemma3DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "```tool_code\n";
    public string CodeFenceEnd { get; set; } = "\n```";
    public string SyntaxType { get; set; } = "python";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = @"print\((?:default_api\.)?(.+\(.*\))\)";
}

/// <summary>Gemma4DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Gemma4DataProcessorConfig : DataProcessorConfig
{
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

    public static bool IsToolMessage(JsonObject message) => message["role"] is JsonValue r && r.TryGetValue(out string? role) && role == "tool";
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

    public override List<string> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        GemmaText.ProcessTextPrompt(renderedTemplatePrompt, messages, Delimiter);

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], _preface, _config.CodeFenceStart, _config.CodeFenceEnd,
            ToolCallParsing.GetSyntaxType(_config.SyntaxType),
            new ParserOptions { EscapeFenceStrings = _config.EscapeFenceStrings, ToolCodeRegex = _config.ToolCodeRegex, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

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
        // As elsewhere, the first channel is the thinking channel.
        if (channels.Count > 0)
        {
            config.ChannelStart = channels[0].Start;
            config.ChannelEnd = channels[0].End;
        }
        return config;
    }
}
