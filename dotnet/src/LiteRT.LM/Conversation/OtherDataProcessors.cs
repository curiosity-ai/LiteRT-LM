// Port of runtime/conversation/model_data_processor/{function_gemma,qwen3,qwen4,lfm2,minicpm5}_data_processor.{h,cc},
// their configs and the matching Create*DataProcessorConfig functions (model_data_processor_factory.cc,
// model_data_processor_factory_common.cc), for text prompts.
//
// Port note: image / video prompts (ProcessMultimodalPrompt with the image preprocessor, Qwen 4's video expander and
// temporal frames) and the LLGuidance tool-call constraints are not ported; media prompts fail with Unimplemented.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Litert.Lm.Proto;
using LiteRT.LM.Components.ToolUse;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>FunctionGemmaDataProcessorConfig.</summary>
public sealed class FunctionGemmaDataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "<start_function_call>";
    public string CodeFenceEnd { get; set; } = "<end_function_call>";
    public string OpenQuote { get; set; } = "<escape>";
    public string CloseQuote { get; set; } = "<escape>";
    public string FunctionResponseStart { get; set; } = "<start_function_response>";
    public string SyntaxType { get; set; } = "fc";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = "";
    public bool UseTemplateForFcFormat { get; set; }
}

/// <summary>FunctionGemmaDataProcessor: FC-formatted tool declarations, calls and responses.</summary>
public sealed class FunctionGemmaDataProcessor(FunctionGemmaDataProcessorConfig config, JsonPreface? preface) : ModelDataProcessor
{
    public override string CodeFenceStart => config.CodeFenceStart;
    public override string CodeFenceEnd => config.CodeFenceEnd;

    private static string? StringField(JsonObject o, string key) => o[key] is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    /// <summary>FormatToolResponse: "NAME{fields}" in FC format when the response names its tool.</summary>
    private static string FormatToolResponse(JsonNode? toolResponse)
    {
        if (toolResponse is not JsonObject o) return FcToolFormat.FormatValueAsFc(toolResponse);
        string? toolName = StringField(o, "name") ?? StringField(o, "tool_name");
        if (toolName is null) return FcToolFormat.FormatValueAsFc(o);
        JsonNode? response = o["response"] as JsonObject ?? o["value"] as JsonObject;
        if (response is not null) return toolName + FcToolFormat.FormatValueAsFc(response);
        var fields = (JsonObject)o.DeepClone();
        fields.Remove("tool_name");
        fields.Remove("name");
        return toolName + FcToolFormat.FormatValueAsFc(fields);
    }

    private static JsonNode? FormatToolResponses(JsonNode? content)
    {
        if (content is JsonObject)
            return new JsonArray(new JsonObject { ["type"] = "text", ["text"] = FormatToolResponse(content) });
        if (content is JsonArray items)
        {
            var arr = new JsonArray();
            foreach (var item in items)
            {
                var response = item is JsonObject io && io.ContainsKey("tool_response") ? io["tool_response"] : item;
                arr.Add(new JsonObject { ["type"] = "text", ["text"] = FormatToolResponse(response) });
            }
            return arr;
        }
        return DataUtils.NormalizeContent(content);
    }

    public override JsonObject MessageToTemplateInput(JsonObject message)
    {
        if (config.UseTemplateForFcFormat) return base.MessageToTemplateInput(message);
        bool isToolRole = StringField(message, "role") == "tool";
        if (!message.ContainsKey("tool_calls") && !isToolRole) return base.MessageToTemplateInput(message);
        var input = new JsonObject();
        if (message.ContainsKey("role")) input["role"] = message["role"]?.DeepClone();
        if (message.ContainsKey("content"))
            input["content"] = isToolRole ? FormatToolResponses(message["content"]) : DataUtils.NormalizeContent(message["content"]);
        if (message.ContainsKey("tool_calls"))
            input["tool_calls"] = PythonToolFormat.FormatToolCalls(message["tool_calls"], v => FcToolFormat.FormatValueAsFc(v));
        return input;
    }

    public override JsonNode? FormatTools(JsonNode? tools) =>
        config.UseTemplateForFcFormat ? tools?.DeepClone() : PythonToolFormat.FormatToolsArray(tools, t => FcToolFormat.FormatToolAsFc(t));

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        [renderedTemplatePrompt];

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], preface, config.CodeFenceStart, config.CodeFenceEnd,
            ToolCallParsing.GetSyntaxType(config.SyntaxType),
            new ParserOptions { EscapeFenceStrings = config.EscapeFenceStrings, ToolCodeRegex = config.ToolCodeRegex, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>CreateFunctionGemmaDataProcessorConfig: proto3 fields override the defaults when they are not empty.</summary>
    public static FunctionGemmaDataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.FunctionGemma)
            throw LiteRtLmException.InvalidArgument("FunctionGemma LlmModelType is required to create FunctionGemmaDataProcessorConfig.");
        var f = modelType.FunctionGemma;
        var c = new FunctionGemmaDataProcessorConfig();
        if (f.CodeFenceStart.Length > 0) c.CodeFenceStart = f.CodeFenceStart;
        if (f.CodeFenceEnd.Length > 0) c.CodeFenceEnd = f.CodeFenceEnd;
        if (f.SyntaxType.Length > 0) c.SyntaxType = f.SyntaxType;
        if (f.EscapeFenceStrings) c.EscapeFenceStrings = true;
        if (f.ToolCodeRegex.Length > 0) c.ToolCodeRegex = f.ToolCodeRegex;
        if (f.UseTemplateForFcFormat) c.UseTemplateForFcFormat = true;
        if (f.OpenQuote.Length > 0) c.OpenQuote = f.OpenQuote;
        if (f.CloseQuote.Length > 0) c.CloseQuote = f.CloseQuote;
        if (f.FunctionResponseStart.Length > 0) c.FunctionResponseStart = f.FunctionResponseStart;
        return c;
    }
}

/// <summary>Qwen3DataProcessorConfig (also used for Qwen 2.5).</summary>
public sealed class Qwen3DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "<tool_call>";
    public string CodeFenceEnd { get; set; } = "</tool_call>";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = "";
}

/// <summary>Qwen3DataProcessor: JSON tool calls between &lt;tool_call&gt; fences.</summary>
public sealed class Qwen3DataProcessor(Qwen3DataProcessorConfig config, JsonPreface? preface) : ModelDataProcessor
{
    public override string CodeFenceStart => config.CodeFenceStart;
    public override string CodeFenceEnd => config.CodeFenceEnd;

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        [renderedTemplatePrompt];

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], preface, config.CodeFenceStart, config.CodeFenceEnd, SyntaxType.Json,
            new ParserOptions { EscapeFenceStrings = config.EscapeFenceStrings, ToolCodeRegex = config.ToolCodeRegex, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>CreateQwen3DataProcessorConfig.</summary>
    public static Qwen3DataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        var c = new Qwen3DataProcessorConfig();
        switch (modelType.ModelTypeCase)
        {
            case LlmModelType.ModelTypeOneofCase.Qwen3:
            {
                var q = modelType.Qwen3;
                if (q.HasCodeFenceStart) c.CodeFenceStart = q.CodeFenceStart;
                if (q.HasCodeFenceEnd) c.CodeFenceEnd = q.CodeFenceEnd;
                if (q.HasEscapeFenceStrings) c.EscapeFenceStrings = q.EscapeFenceStrings;
                if (q.HasToolCodeRegex) c.ToolCodeRegex = q.ToolCodeRegex;
                break;
            }
            case LlmModelType.ModelTypeOneofCase.Qwen2P5:
            {
                var q = modelType.Qwen2P5;
                if (q.HasCodeFenceStart) c.CodeFenceStart = q.CodeFenceStart;
                if (q.HasCodeFenceEnd) c.CodeFenceEnd = q.CodeFenceEnd;
                if (q.HasEscapeFenceStrings) c.EscapeFenceStrings = q.EscapeFenceStrings;
                if (q.HasToolCodeRegex) c.ToolCodeRegex = q.ToolCodeRegex;
                break;
            }
            default:
                throw LiteRtLmException.InvalidArgument("Qwen3 or Qwen2.5 LlmModelType is required to create Qwen3DataProcessorConfig.");
        }
        return c;
    }
}

/// <summary>Qwen4DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Qwen4DataProcessorConfig : DataProcessorConfig
{
    public string BoiToken { get; set; } = "";
    public string EoiToken { get; set; } = "";
    public int TemporalPatchSize { get; set; } = 1;
    public ToolCallConfig? ToolCallConfig { get; set; }
}

/// <summary>Qwen4DataProcessor, text prompts; tool calls use the metadata's regex syntax.</summary>
public sealed class Qwen4DataProcessor : ModelDataProcessor
{
    private static readonly Regex Delimiter = new(@"(<\|image_pad\|>|<image>|<start_of_image>|<\|vision_start\|><\|video_pad\|><\|vision_end\|>)",
        RegexOptions.CultureInvariant);
    private readonly Qwen4DataProcessorConfig _config;
    private readonly JsonPreface? _preface;
    private readonly Regex? _toolCallRe, _argumentRe;

    private Qwen4DataProcessor(Qwen4DataProcessorConfig config, JsonPreface? preface, Regex? toolCallRe, Regex? argumentRe)
    {
        _config = config;
        _preface = preface;
        _toolCallRe = toolCallRe;
        _argumentRe = argumentRe;
    }

    /// <summary>Qwen4DataProcessor::Create: only the regex tool-call syntax (or none) is accepted.</summary>
    public static Qwen4DataProcessor Create(Qwen4DataProcessorConfig config, JsonPreface? preface)
    {
        Regex? toolCallRe = null, argumentRe = null;
        if (config.ToolCallConfig is { } tcc)
        {
            GenericDataProcessor.ValidateToolCallConfig(tcc);
            if (tcc.SyntaxConfigCase is not (ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax or ToolCallConfig.SyntaxConfigOneofCase.None))
                throw LiteRtLmException.InvalidArgument("Qwen4DataProcessor only supports regex_syntax.");
            if (tcc.SyntaxConfigCase == ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax)
            {
                toolCallRe = new Regex(tcc.RegexSyntax.ToolCallRegex, RegexOptions.CultureInvariant);
                if (tcc.RegexSyntax.ArgumentRegex.Length > 0) argumentRe = new Regex(tcc.RegexSyntax.ArgumentRegex, RegexOptions.CultureInvariant);
            }
        }
        return new Qwen4DataProcessor(config, preface, toolCallRe, argumentRe);
    }

    public override string CodeFenceStart => _config.ToolCallConfig?.FenceStart ?? "";
    public override string CodeFenceEnd => _config.ToolCallConfig?.FenceEnd ?? "";

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        GemmaText.ProcessTextPrompt(renderedTemplatePrompt, messages, Delimiter);

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args)
    {
        if (responses.Texts.Count == 0) throw LiteRtLmException.Internal("No response text found.");
        string text = responses.Texts[0];
        if (_config.ToolCallConfig is not { } tcc) return DataUtils.TextMessage(text);
        var syntax = SyntaxType.Unknown;
        var options = new ParserOptions { ReturnErrorOnParseFailure = ReturnErrorOnParseFailure };
        if (tcc.SyntaxConfigCase == ToolCallConfig.SyntaxConfigOneofCase.RegexSyntax)
        {
            syntax = SyntaxType.Regex;
            options.RegexOptions = new RegexParserOptions { ToolCallRegex = _toolCallRe, ArgumentRegex = _argumentRe };
        }
        return DataUtils.ResponseTextToMessage(text, _preface, tcc.FenceStart, tcc.FenceEnd, syntax, options);
    }

    /// <summary>CreateQwen4DataProcessorConfig.</summary>
    public static Qwen4DataProcessorConfig CreateConfig(LlmModelType modelType, ToolCallConfig? toolCallConfig)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Qwen4)
            throw LiteRtLmException.InvalidArgument("Qwen4 LlmModelType is required to create Qwen4DataProcessorConfig.");
        var c = new Qwen4DataProcessorConfig();
        if (toolCallConfig is not null)
        {
            GenericDataProcessor.ValidateToolCallConfig(toolCallConfig);
            c.ToolCallConfig = toolCallConfig;
        }
        var q = modelType.Qwen4;
        if (q.StartOfImageToken is not null) c.BoiToken = GemmaConfigUtil.GetTokenString(q.StartOfImageToken);
        if (q.EndOfImageToken is not null) c.EoiToken = GemmaConfigUtil.GetTokenString(q.EndOfImageToken);
        if (q.HasTemporalPatchSize)
        {
            if (q.TemporalPatchSize is not (1 or 2))
                throw LiteRtLmException.InvalidArgument($"Unsupported Qwen4 temporal_patch_size: {q.TemporalPatchSize} (expected 1 or 2).");
            c.TemporalPatchSize = q.TemporalPatchSize;
        }
        return c;
    }
}

/// <summary>Lfm2DataProcessorConfig (the text-relevant fields).</summary>
public sealed class Lfm2DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "<|tool_call_start|>";
    public string CodeFenceEnd { get; set; } = "<|tool_call_end|>";
    public bool EscapeFenceStrings { get; set; } = true;
    public string BoiToken { get; set; } = "<|image_start|>";
    public string EoiToken { get; set; } = "<|image_end|>";
}

/// <summary>Lfm2DataProcessor, text prompts; Python-style tool calls.</summary>
public sealed class Lfm2DataProcessor(Lfm2DataProcessorConfig config, JsonPreface? preface) : ModelDataProcessor
{
    private static readonly Regex Delimiter = new(@"(<\|image_start\|>|<image>)", RegexOptions.CultureInvariant);

    public override string CodeFenceStart => config.CodeFenceStart;
    public override string CodeFenceEnd => config.CodeFenceEnd;

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        GemmaText.ProcessTextPrompt(renderedTemplatePrompt, messages, Delimiter);

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], preface, config.CodeFenceStart, config.CodeFenceEnd, SyntaxType.Python,
            new ParserOptions { EscapeFenceStrings = config.EscapeFenceStrings, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>CreateLfm2DataProcessorConfig (the image preprocessing fields only matter for image prompts).</summary>
    public static Lfm2DataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Lfm2)
            throw LiteRtLmException.InvalidArgument("Lfm2 LlmModelType is required to create Lfm2DataProcessorConfig.");
        var l = modelType.Lfm2;
        var c = new Lfm2DataProcessorConfig();
        if (l.StartOfImageToken is not null) c.BoiToken = GemmaConfigUtil.GetTokenString(l.StartOfImageToken);
        if (l.EndOfImageToken is not null) c.EoiToken = GemmaConfigUtil.GetTokenString(l.EndOfImageToken);
        if (l.HasCodeFenceStart) c.CodeFenceStart = l.CodeFenceStart;
        if (l.HasCodeFenceEnd) c.CodeFenceEnd = l.CodeFenceEnd;
        if (l.HasEscapeFenceStrings) c.EscapeFenceStrings = l.EscapeFenceStrings;
        return c;
    }
}

/// <summary>MiniCpm5DataProcessorConfig.</summary>
public sealed class MiniCpm5DataProcessorConfig : DataProcessorConfig
{
    public string CodeFenceStart { get; set; } = "<function name=";
    public string CodeFenceEnd { get; set; } = "</function>";
    public bool EscapeFenceStrings { get; set; } = true;
    public string ToolCodeRegex { get; set; } = "";
}

/// <summary>MiniCpm5DataProcessor: one XML-style function call per response.</summary>
public sealed class MiniCpm5DataProcessor(MiniCpm5DataProcessorConfig config, JsonPreface? preface) : ModelDataProcessor
{
    private const string CdataPrefix = "<![CDATA[";
    private const string CdataSuffix = "]]>";
    // RE2::Consume: anchored at the start of the remaining text.
    private static readonly Regex FuncRegex = new("""\G<function\s+name\s*=\s*["']([^"']+)["']\s*>""", RegexOptions.CultureInvariant);
    private static readonly Regex ParamRegex = new("""(?s)<param\s+name\s*=\s*["']([^"']+)["']\s*>(.*?)</param>""", RegexOptions.CultureInvariant);

    public override string CodeFenceStart => config.CodeFenceStart;
    public override string CodeFenceEnd => config.CodeFenceEnd;

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args) =>
        [renderedTemplatePrompt];

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args)
    {
        string text = responses.Texts[0];
        var message = new JsonObject { ["role"] = "assistant" };
        if (preface?.Tools is JsonArray { Count: > 0 })
        {
            int start = text.IndexOf("<function", StringComparison.Ordinal);
            if (start >= 0)
            {
                var fm = FuncRegex.Match(text, start);
                if (fm.Success)
                {
                    var argsObj = new JsonObject();
                    int pos = fm.Index + fm.Length;
                    for (var pm = ParamRegex.Match(text, pos); pm.Success; pm = ParamRegex.Match(text, pos))
                    {
                        string value = pm.Groups[2].Value;
                        if (value.Length >= CdataPrefix.Length + CdataSuffix.Length && value.StartsWith(CdataPrefix, StringComparison.Ordinal) &&
                            value.EndsWith(CdataSuffix, StringComparison.Ordinal))
                            value = value[CdataPrefix.Length..^CdataSuffix.Length];
                        argsObj[pm.Groups[1].Value] = value;
                        pos = pm.Index + pm.Length;
                    }
                    if (start > 0) message["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text[..start] });
                    message["tool_calls"] = new JsonArray(new JsonObject
                    {
                        ["type"] = "function",
                        ["function"] = new JsonObject { ["name"] = fm.Groups[1].Value, ["arguments"] = argsObj },
                    });
                    return message;
                }
            }
        }
        message["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text });
        return message;
    }

    /// <summary>CreateMiniCpm5DataProcessorConfig.</summary>
    public static MiniCpm5DataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Minicpm5)
            throw LiteRtLmException.InvalidArgument("MiniCPM5 LlmModelType is required to create MiniCpm5DataProcessorConfig.");
        var m = modelType.Minicpm5;
        var c = new MiniCpm5DataProcessorConfig();
        if (m.HasCodeFenceStart) c.CodeFenceStart = m.CodeFenceStart;
        if (m.HasCodeFenceEnd) c.CodeFenceEnd = m.CodeFenceEnd;
        if (m.HasEscapeFenceStrings) c.EscapeFenceStrings = m.EscapeFenceStrings;
        if (m.HasToolCodeRegex) c.ToolCodeRegex = m.ToolCodeRegex;
        return c;
    }
}

/// <summary>Shared config helpers (model_data_processor_factory_common.cc).</summary>
internal static class GemmaConfigUtil
{
    /// <summary>GetTokenString.</summary>
    public static string GetTokenString(TokenUnion token) =>
        token.TokenUnionCase == TokenUnion.TokenUnionOneofCase.TokenStr
            ? token.TokenStr
            : throw LiteRtLmException.InvalidArgument("token_str field is not set in TokenUnion.");
}
