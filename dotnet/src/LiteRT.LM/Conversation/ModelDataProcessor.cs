// Port of runtime/conversation/model_data_processor/model_data_processor.h, generic_data_processor.{h,cc},
// generic_data_processor_config.h, data_utils.cc (NormalizeContent, NormalizeMessageContent, ResponseTextToMessage) and
// model_data_processor_factory.cc (CreateDataProcessorConfigFromLlmModelType, CreateModelDataProcessor).
//
// Port note: ToInputDataVector returns InputData (text, images, audio); of the processors, Gemma 3 / 3n splits image /
// audio prompts (GemmaDataProcessors.cs). The generic processor's multimodal prompts and the vision-only processors
// (MiniCPM-V, FastVLM) are not ported yet; creating a conversation that needs one fails with Unimplemented.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.ToolUse;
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
    /// <summary>ToInputDataVector: the model inputs for a rendered prompt (texts, preprocessed images and audio).</summary>
    public abstract List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args);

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

    /// <summary>ResponseTextToMessage (data_utils.cc): tool calls are parsed only when the preface declares tools.</summary>
    public static JsonObject ResponseTextToMessage(string responseText, JsonPreface? preface, string codeFenceStart, string codeFenceEnd,
        SyntaxType syntaxType, ParserOptions options)
    {
        if (preface?.Tools is not JsonArray { Count: > 0 } tools) return TextMessage(responseText);
        var withTools = options.Clone();
        if (withTools.RegexOptions is { } ro && ro.Tools is not JsonArray { Count: > 0 })
            withTools.RegexOptions = new RegexParserOptions { ToolCallRegex = ro.ToolCallRegex, ArgumentRegex = ro.ArgumentRegex, Tools = tools };
        var parsed = ToolCallParsing.ParseTextAndToolCalls(responseText, codeFenceStart, codeFenceEnd, syntaxType, withTools);
        var message = new JsonObject { ["role"] = "assistant" };
        if (parsed["content"] is { } content) message["content"] = content.DeepClone();
        if (parsed["tool_calls"] is { } calls) message["tool_calls"] = calls.DeepClone();
        return message;
    }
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

    /// <summary>A compiled tool-call regex with at least two capturing groups (RE2::NumberOfCapturingGroups).</summary>
    private static Regex? CompileToolRegex(string pattern, string what)
    {
        try
        {
            var re = new Regex(pattern, RegexOptions.CultureInvariant);
            if (re.GetGroupNumbers().Length - 1 >= 2) return re;
        }
        catch (ArgumentException)
        {
        }
        throw LiteRtLmException.InvalidArgument($"Invalid {what}: {pattern}");
    }

    /// <summary>ValidateAndCompileToolCallConfig (fence and syntax checks).</summary>
    public static void ValidateToolCallConfig(ToolCallConfig config) => ValidateToolCallConfig(config, out _, out _);

    private static void ValidateToolCallConfig(ToolCallConfig config, out Regex? toolCallRe, out Regex? argumentRe)
    {
        toolCallRe = null;
        argumentRe = null;
        if (config.FenceStart.Length == 0 || config.FenceEnd.Length == 0)
            throw LiteRtLmException.InvalidArgument("ToolCallConfig must specify non-empty fence_start and fence_end.");
        switch (config.SyntaxConfigCase)
        {
            case ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax:
                if (config.RegexSyntax.ToolCallRegex.Length == 0)
                    throw LiteRtLmException.InvalidArgument("tool_call_regex must not be empty for RegexSyntax.");
                toolCallRe = CompileToolRegex(config.RegexSyntax.ToolCallRegex, "tool_call_regex");
                if (config.RegexSyntax.ArgumentRegex.Length > 0) argumentRe = CompileToolRegex(config.RegexSyntax.ArgumentRegex, "argument_regex");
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
        Regex? toolCallRe = null, argumentRe = null;
        if (config.ToolCallConfig is not null) ValidateToolCallConfig(config.ToolCallConfig, out toolCallRe, out argumentRe);
        if (config.TextContentConfig is not null)
        {
            ValidateTextContentConfig(config.TextContentConfig);
            if (config.ToolCallConfig is not null && config.TextContentConfig.Start == config.ToolCallConfig.FenceStart)
                throw LiteRtLmException.InvalidArgument("text_content_config.start and tool_call_config.fence_start must not be equal.");
        }
        if (config.Multimodal) throw LiteRtLmException.Unimplemented("Multimodal prompts are not ported yet.");
        return new GenericDataProcessor(config, preface) { _toolCallRe = toolCallRe, _argumentRe = argumentRe };
    }

    private Regex? _toolCallRe, _argumentRe;

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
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
        var syntaxType = SyntaxType.Unknown;
        var options = new ParserOptions { ReturnErrorOnParseFailure = ReturnErrorOnParseFailure };
        if (_config.ToolCallConfig is { } tcc)
        {
            switch (tcc.SyntaxConfigCase)
            {
                case ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax:
                    syntaxType = SyntaxType.Regex;
                    options.RegexOptions = new RegexParserOptions { ToolCallRegex = _toolCallRe, ArgumentRegex = _argumentRe };
                    break;
                case ToolCallConfig.SyntaxConfigOneofCase.FcSyntax:
                    syntaxType = SyntaxType.Fc;
                    options.FcEscapeTag = tcc.FcSyntax.EscapeTag;
                    break;
                case ToolCallConfig.SyntaxConfigOneofCase.JsonSyntax:
                    syntaxType = SyntaxType.Json;
                    options.JsonPayloadMarker = tcc.JsonSyntax.PayloadMarker;
                    break;
            }
        }
        if (_config.TextContentConfig is null)
            return DataUtils.ResponseTextToMessage(responseText, _preface, _config.ToolCallConfig!.FenceStart, _config.ToolCallConfig.FenceEnd, syntaxType, options);
        var message = new JsonObject { ["role"] = "assistant" };
        if (responseText.Length == 0)
        {
            message["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = "" });
            return message;
        }
        string textStart = _config.TextContentConfig.Start, textEnd = _config.TextContentConfig.End;
        bool parseTools = _config.ToolCallConfig is not null && HasDeclaredTools;
        string fenceStart = parseTools ? _config.ToolCallConfig!.FenceStart : "";
        string fenceEnd = parseTools ? _config.ToolCallConfig!.FenceEnd : "";
        if (parseTools && options.RegexOptions is not null && options.RegexOptions.Tools is not JsonArray { Count: > 0 })
            options.RegexOptions = new RegexParserOptions { ToolCallRegex = _toolCallRe, ArgumentRegex = _argumentRe, Tools = _preface!.Tools };
        var accumulated = new System.Text.StringBuilder();
        var contentItems = new JsonArray();
        var toolCalls = new JsonArray();
        void FlushText()
        {
            if (accumulated.Length == 0) return;
            contentItems.Add(new JsonObject { ["type"] = "text", ["text"] = accumulated.ToString() });
            accumulated.Clear();
        }
        int pos = 0;
        while (pos < responseText.Length)
        {
            int textPos = responseText.IndexOf(textStart, pos, StringComparison.Ordinal);
            int toolPos = parseTools ? responseText.IndexOf(fenceStart, pos, StringComparison.Ordinal) : -1;
            if (textPos < 0 && toolPos < 0)
            {
                accumulated.Append(responseText, pos, responseText.Length - pos);
                break;
            }
            bool pickText = textPos >= 0 && (toolPos < 0 || textPos < toolPos || (textPos == toolPos && textStart.Length >= fenceStart.Length));
            if (pickText)
            {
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
                continue;
            }
            if (toolPos > pos) accumulated.Append(responseText, pos, toolPos - pos);
            int toolBody = toolPos + fenceStart.Length;
            int fenceEndPos = responseText.IndexOf(fenceEnd, toolBody, StringComparison.Ordinal);
            if (fenceEndPos < 0)
            {
                accumulated.Append(responseText, toolPos, responseText.Length - toolPos);
                break;
            }
            int blockEnd = fenceEndPos + fenceEnd.Length;
            var parsed = ToolCallParsing.ParseTextAndToolCalls(responseText[toolPos..blockEnd], fenceStart, fenceEnd, syntaxType, options);
            if (parsed["content"] is JsonArray { Count: > 0 } pc)
            {
                FlushText();
                foreach (var item in pc) contentItems.Add(item!.DeepClone());
            }
            if (parsed["tool_calls"] is JsonArray ptc)
                foreach (var tc in ptc) toolCalls.Add(tc!.DeepClone());
            pos = blockEnd;
        }
        FlushText();
        if (contentItems.Count > 0) message["content"] = contentItems;
        if (toolCalls.Count > 0) message["tool_calls"] = toolCalls;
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
                return Lfm2DataProcessor.CreateConfig(modelType);
            case LlmModelType.ModelTypeOneofCase.Minicpm5:
                return MiniCpm5DataProcessor.CreateConfig(modelType);
            case LlmModelType.ModelTypeOneofCase.Qwen4:
                return Qwen4DataProcessor.CreateConfig(modelType, toolCallConfig);
            case LlmModelType.ModelTypeOneofCase.Qwen3:
            case LlmModelType.ModelTypeOneofCase.Qwen2P5:
                return Qwen3DataProcessor.CreateConfig(modelType);
            case LlmModelType.ModelTypeOneofCase.FunctionGemma:
                return FunctionGemmaDataProcessor.CreateConfig(modelType);
            case LlmModelType.ModelTypeOneofCase.Minicpmv4:
            case LlmModelType.ModelTypeOneofCase.FastVlm:
                // Vision-only processors (image prompts).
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
        FunctionGemmaDataProcessorConfig fg => new FunctionGemmaDataProcessor(fg, preface),
        Qwen3DataProcessorConfig q3 => new Qwen3DataProcessor(q3, preface),
        Qwen4DataProcessorConfig q4 => Qwen4DataProcessor.Create(q4, preface),
        Lfm2DataProcessorConfig l => new Lfm2DataProcessor(l, preface),
        MiniCpm5DataProcessorConfig m => new MiniCpm5DataProcessor(m, preface),
        _ => throw LiteRtLmException.Unimplemented("ModelDataProcessor for the requested model family is not registered or is disabled in this build."),
    };
}
