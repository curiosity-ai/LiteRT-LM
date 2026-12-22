// Port of runtime/conversation/model_data_processor/model_data_processor.h, generic_data_processor.{h,cc},
// generic_data_processor_config.h, data_utils.cc (NormalizeContent, NormalizeMessageContent) and
// model_data_processor_factory.cc (CreateDataProcessorConfigFromLlmModelType, CreateModelDataProcessor).
//
// Port note: text only for now. Multimodal prompts (images / audio), tool-call parsing (upstream's Rust fc / json /
// python parsers and the regex syntax) and the remaining model-specific processors (Qwen, FunctionGemma, LFM2,
// MiniCPM, FastVLM) are not ported yet; creating a conversation that needs one fails with Unimplemented.
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>Arguments a processor takes per message (GenericDataProcessorArguments; the variant of upstream's
/// DataProcessorArguments).</summary>
public sealed class DataProcessorArguments
{
    public int? VisualTokenBudget { get; set; }
    public bool DryRun { get; set; }
}

/// <summary>Configuration of a model data processor (one alternative of DataProcessorConfig).</summary>
public abstract class DataProcessorConfig;

/// <summary>GenericDataProcessorConfig.</summary>
public sealed class GenericDataProcessorConfig : DataProcessorConfig
{
    public ToolCallConfig? ToolCallConfig { get; set; }
    public TextContentConfig? TextContentConfig { get; set; }
    /// <summary>Whether the model takes images or audio (multimodal prompt processing is not ported yet).</summary>
    public bool Multimodal { get; set; }
}

/// <summary>Converts between conversation messages and model inputs / outputs (ModelDataProcessor).</summary>
public abstract class ModelDataProcessor
{
    /// <summary>ToInputDataVector: the model inputs for a rendered prompt (text only: the prompt itself).</summary>
    public abstract List<string> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args);

    /// <summary>WithDryRun.</summary>
    public virtual DataProcessorArguments WithDryRun(DataProcessorArguments args) =>
        new() { VisualTokenBudget = args.VisualTokenBudget, DryRun = true };

    /// <summary>ToMessage: the assistant message for a response.</summary>
    public abstract JsonObject ToMessage(Responses responses, DataProcessorArguments args);

    /// <summary>MessageToTemplateInput: the message as the chat template sees it.</summary>
    public virtual JsonObject MessageToTemplateInput(JsonObject message) => DataUtils.NormalizeMessageContent(message);

    public virtual bool PushDummyUserMessageToPreface() => false;

    /// <summary>FormatTools: the tools as the chat template sees them.</summary>
    public virtual JsonNode? FormatTools(JsonNode? tools) => tools?.DeepClone();

    public virtual string CodeFenceStart => "";
    public virtual string CodeFenceEnd => "";
    public virtual string TextContentStart => "";
    public virtual string TextContentEnd => "";

    public bool ReturnErrorOnParseFailure { get; set; } = true;
}

/// <summary>Port of data_utils.cc (message normalization).</summary>
public static class DataUtils
{
    /// <summary>NormalizeContent: a string becomes [{"type": "text", "text": ...}] ("" becomes []), an object becomes [object].</summary>
    public static JsonNode? NormalizeContent(JsonNode? content)
    {
        if (content is JsonValue v && v.TryGetValue(out string? s))
            return s.Length == 0 ? new JsonArray() : new JsonArray(new JsonObject { ["type"] = "text", ["text"] = s });
        if (content is JsonObject o) return new JsonArray(o.DeepClone());
        return content?.DeepClone();
    }

    public static JsonObject NormalizeMessageContent(JsonObject message)
    {
        var result = (JsonObject)message.DeepClone();
        if (!message.ContainsKey("content")) return result;
        result["content"] = NormalizeContent(message["content"]);
        return result;
    }

    /// <summary>The assistant text message upstream's processors build for a plain response.</summary>
    public static JsonObject TextMessage(string text) => new()
    {
        ["role"] = "assistant",
        ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text }),
    };
}

/// <summary>GenericDataProcessor (text only).</summary>
public sealed class GenericDataProcessor : ModelDataProcessor
{
    private readonly GenericDataProcessorConfig _config;
    private readonly JsonPreface? _preface;

    private GenericDataProcessor(GenericDataProcessorConfig config, JsonPreface? preface)
    {
        _config = config;
        _preface = preface;
    }

    /// <summary>ValidateToolCallConfig (fence and syntax checks).</summary>
    public static void ValidateToolCallConfig(ToolCallConfig config)
    {
        if (config.FenceStart.Length == 0 || config.FenceEnd.Length == 0)
            throw LiteRtLmException.InvalidArgument("ToolCallConfig must specify non-empty fence_start and fence_end.");
        switch (config.SyntaxConfigCase)
        {
            case ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax:
                if (config.RegexSyntax.ToolCallRegex.Length == 0)
                    throw LiteRtLmException.InvalidArgument("tool_call_regex must not be empty for RegexSyntax.");
                break;
            case ToolCallConfig.SyntaxConfigOneofCase.FcSyntax:
                if (config.FcSyntax.EscapeTag.Length == 0) throw LiteRtLmException.InvalidArgument("escape_tag must not be empty for FcSyntax.");
                break;
            case ToolCallConfig.SyntaxConfigOneofCase.JsonSyntax:
                break;
            default:
                throw LiteRtLmException.InvalidArgument("ToolCallConfig must specify a syntax_config.");
        }
    }

    public static void ValidateTextContentConfig(TextContentConfig config)
    {
        if (config.Start.Length == 0 || config.End.Length == 0)
            throw LiteRtLmException.InvalidArgument("TextContentConfig must specify non-empty start and end.");
    }

    public static GenericDataProcessor Create(GenericDataProcessorConfig config, JsonPreface? preface)
    {
        if (config.ToolCallConfig is not null) ValidateToolCallConfig(config.ToolCallConfig);
        if (config.TextContentConfig is not null)
        {
            ValidateTextContentConfig(config.TextContentConfig);
            if (config.ToolCallConfig is not null && config.TextContentConfig.Start == config.ToolCallConfig.FenceStart)
                throw LiteRtLmException.InvalidArgument("text_content_config.start and tool_call_config.fence_start must not be equal.");
        }
        if (config.Multimodal) throw LiteRtLmException.Unimplemented("Multimodal prompts are not ported yet.");
        return new GenericDataProcessor(config, preface);
    }

    public override List<string> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        [renderedTemplatePrompt];

    public override string CodeFenceStart => _config.ToolCallConfig?.FenceStart ?? "";
    public override string CodeFenceEnd => _config.ToolCallConfig?.FenceEnd ?? "";
    public override string TextContentStart => _config.TextContentConfig?.Start ?? "";
    public override string TextContentEnd => _config.TextContentConfig?.End ?? "";

    private bool HasDeclaredTools => _preface?.Tools is JsonArray { Count: > 0 };

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args)
    {
        if (responses.Texts.Count == 0) throw LiteRtLmException.Internal("No response text found.");
        string responseText = responses.Texts[0];
        if (_config.ToolCallConfig is null && _config.TextContentConfig is null) return DataUtils.TextMessage(responseText);
        if (_config.TextContentConfig is null)
        {
            // ResponseTextToMessage: tool calls are parsed only when the preface declares tools.
            if (HasDeclaredTools) throw LiteRtLmException.Unimplemented("Tool-call parsing is not ported yet.");
            return DataUtils.TextMessage(responseText);
        }
        var message = new JsonObject { ["role"] = "assistant" };
        if (responseText.Length == 0)
        {
            message["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = "" });
            return message;
        }
        string textStart = _config.TextContentConfig.Start, textEnd = _config.TextContentConfig.End;
        bool parseTools = _config.ToolCallConfig is not null && HasDeclaredTools;
        if (parseTools) throw LiteRtLmException.Unimplemented("Tool-call parsing is not ported yet.");
        var accumulated = new System.Text.StringBuilder();
        int pos = 0;
        while (pos < responseText.Length)
        {
            int textPos = responseText.IndexOf(textStart, pos, StringComparison.Ordinal);
            if (textPos < 0)
            {
                accumulated.Append(responseText, pos, responseText.Length - pos);
                break;
            }
            if (textPos > pos) accumulated.Append(responseText, pos, textPos - pos);
            int bodyStart = textPos + textStart.Length;
            int endPos = responseText.IndexOf(textEnd, bodyStart, StringComparison.Ordinal);
            if (endPos < 0)
            {
                accumulated.Append(responseText, bodyStart, responseText.Length - bodyStart);
                break;
            }
            accumulated.Append(responseText, bodyStart, endPos - bodyStart);
            pos = endPos + textEnd.Length;
        }
        if (accumulated.Length > 0)
            message["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = accumulated.ToString() });
        return message;
    }
}

/// <summary>Port of model_data_processor_factory.cc.</summary>
public static class ModelDataProcessorFactory
{
    /// <summary>CreateDataProcessorConfigFromLlmModelType.</summary>
    public static DataProcessorConfig CreateDataProcessorConfigFromLlmModelType(LlmModelType modelType, ToolCallConfig? toolCallConfig,
        IReadOnlyList<Channel> channels, TextContentConfig? textContentConfig)
    {
        var c = modelType.ModelTypeCase;
        if (toolCallConfig is not null && c != LlmModelType.ModelTypeOneofCase.GenericModel && c != LlmModelType.ModelTypeOneofCase.Qwen4)
            throw LiteRtLmException.InvalidArgument("tool_call_config is only supported for generic_model and qwen4.");
        if (textContentConfig is not null && c != LlmModelType.ModelTypeOneofCase.GenericModel)
            throw LiteRtLmException.InvalidArgument("text_content_config is only supported for generic_model.");
        switch (c)
        {
            case LlmModelType.ModelTypeOneofCase.GenericModel:
            {
                var config = new GenericDataProcessorConfig();
                if (toolCallConfig is not null)
                {
                    GenericDataProcessor.ValidateToolCallConfig(toolCallConfig);
                    config.ToolCallConfig = toolCallConfig;
                }
                if (textContentConfig is not null)
                {
                    GenericDataProcessor.ValidateTextContentConfig(textContentConfig);
                    if (toolCallConfig is not null && textContentConfig.Start == toolCallConfig.FenceStart)
                        throw LiteRtLmException.InvalidArgument("text_content_config.start and tool_call_config.fence_start must not be equal.");
                    config.TextContentConfig = textContentConfig;
                }
                var g = modelType.GenericModel;
                config.Multimodal = g.ImageEnabled || g.AudioEnabled;
                return config;
            }
            case LlmModelType.ModelTypeOneofCase.Gemma3:
            case LlmModelType.ModelTypeOneofCase.Gemma3N:
                return Gemma3DataProcessor.CreateConfig(modelType);
            case LlmModelType.ModelTypeOneofCase.Gemma4:
                return Gemma4DataProcessor.CreateConfig(modelType, channels);
            case LlmModelType.ModelTypeOneofCase.Lfm2:
            case LlmModelType.ModelTypeOneofCase.Minicpm5:
            case LlmModelType.ModelTypeOneofCase.Minicpmv4:
            case LlmModelType.ModelTypeOneofCase.Qwen4:
            case LlmModelType.ModelTypeOneofCase.Qwen3:
            case LlmModelType.ModelTypeOneofCase.Qwen2P5:
            case LlmModelType.ModelTypeOneofCase.FastVlm:
            case LlmModelType.ModelTypeOneofCase.FunctionGemma:
                throw LiteRtLmException.Unimplemented($"The {c} data processor is not ported yet.");
            default:
                throw LiteRtLmException.InvalidArgument("Unsupported model type");
        }
    }

    /// <summary>CreateModelDataProcessor.</summary>
    public static ModelDataProcessor CreateModelDataProcessor(DataProcessorConfig config, JsonPreface? preface) => config switch
    {
        GenericDataProcessorConfig g => GenericDataProcessor.Create(g, preface),
        Gemma3DataProcessorConfig g3 => new Gemma3DataProcessor(g3, preface),
        Gemma4DataProcessorConfig g4 => new Gemma4DataProcessor(g4, preface),
        _ => throw LiteRtLmException.Unimplemented("ModelDataProcessor for the requested model family is not registered or is disabled in this build."),
    };
}
