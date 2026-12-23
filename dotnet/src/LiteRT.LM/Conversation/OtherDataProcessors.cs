// Port of runtime/conversation/model_data_processor/{function_gemma,qwen3,lfm2,minicpm5}_data_processor.{h,cc},
// their configs and the matching Create*DataProcessorConfig functions (model_data_processor_factory.cc,
// model_data_processor_factory_common.cc) (Qwen 4: Qwen4DataProcessor.cs). LFM2 prompts carry images (patchified with
// fixed target dimensions and the configured normalization, without patch positions).
//
// FunctionGemma's LLGuidance tool call constraints (CreateConstraint) are ported; the other processors have none.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Litert.Lm.Proto;
using LiteRT.LM.Components.Preprocessor;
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

    /// <summary>The constraint mode when constrained decoding is enabled (ConstraintMode).</summary>
    public enum ConstraintModeType
    {
        Unspecified,
        /// <summary>Both function call and text output are allowed.</summary>
        TextAndOr,
        /// <summary>Only function call is allowed.</summary>
        FunctionCallOnly,
    }

    /// <summary>The constraint mode when constrained decoding is enabled. Default is TextAndOr.</summary>
    public ConstraintModeType ConstraintMode { get; set; } = ConstraintModeType.TextAndOr;
}

/// <summary>FunctionGemmaDataProcessor: FC-formatted tool declarations, calls and responses.</summary>
public sealed class FunctionGemmaDataProcessor(FunctionGemmaDataProcessorConfig config, JsonPreface? preface,
    Components.ConstrainedDecoding.IConstraintProvider? constraintProvider = null) : ModelDataProcessor
{
    /// <summary>Create: with constrained decoding, the LLGuidance tool call constraint provider (the code fences,
    /// quotes and the function response start are special tokens).</summary>
    public static FunctionGemmaDataProcessor Create(FunctionGemmaDataProcessorConfig config, JsonPreface? preface, Tokenizer.Tokenizer? tokenizer,
        IReadOnlyList<int[]> stopTokenIds, bool enableConstrainedDecoding)
    {
        Components.ConstrainedDecoding.IConstraintProvider? provider = null;
        if (enableConstrainedDecoding)
            provider = Components.ConstrainedDecoding.LlgConstraintProvider.CreateLlgToolCallConstraintProvider(tokenizer, stopTokenIds, "<eos>",
                [config.CodeFenceStart, config.CodeFenceEnd, config.OpenQuote, config.CloseQuote, config.FunctionResponseStart]);
        return new FunctionGemmaDataProcessor(config, preface, provider);
    }

    /// <summary>CreateConstraint: the FC tool call grammar of the tools.</summary>
    public override Components.ConstrainedDecoding.IConstraint? CreateConstraint(JsonNode? tools, Components.ConstrainedDecoding.ToolChoice? toolChoice)
    {
        if (constraintProvider is null) return null;
        var functions = ToolFunctions(tools);
        var options = new Components.ConstrainedDecoding.LlgConstraintsOptions
        {
            FuncallFormat = Components.ConstrainedDecoding.FuncallFormat.Fc,
            CodeFenceStart = config.CodeFenceStart,
            CodeFenceEnd = config.CodeFenceEnd,
            OpenQuote = config.OpenQuote,
            CloseQuote = config.CloseQuote,
            FunctionResponseStart = config.FunctionResponseStart,
            ConstraintMode = config.ConstraintMode == FunctionGemmaDataProcessorConfig.ConstraintModeType.FunctionCallOnly
                ? Components.ConstrainedDecoding.LlgConstraintMode.FunctionCallsOnly
                : Components.ConstrainedDecoding.LlgConstraintMode.TextAndOrFunctionCalls,
        };
        if (toolChoice is not null) Components.ConstrainedDecoding.LlguidanceSchemaUtils.ApplyToolChoiceToOptions(toolChoice, options);
        string larkGrammar = Components.ConstrainedDecoding.LlgFcToolCalls.CreateLarkGrammarForFcToolCalls(functions, options);
        return constraintProvider.CreateConstraint(
            new Components.ConstrainedDecoding.LlGuidanceConstraintArg(Components.ConstrainedDecoding.LlgConstraintType.Lark, larkGrammar));
    }

    public override Components.ConstrainedDecoding.IConstraint? CreateConstraint(JsonNode? tools) => CreateConstraint(tools, null);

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
        if (f.ConstraintMode != ConstraintMode.Unspecified)
            c.ConstraintMode = f.ConstraintMode == ConstraintMode.FunctionCallOnly
                ? FunctionGemmaDataProcessorConfig.ConstraintModeType.FunctionCallOnly
                : FunctionGemmaDataProcessorConfig.ConstraintModeType.TextAndOr;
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

/// <summary>Lfm2DataProcessorConfig.</summary>
public sealed class Lfm2DataProcessorConfig : DataProcessorConfig
{
    /// <summary>Code fence delimiters enclosing tool call blocks.</summary>
    public string CodeFenceStart { get; set; } = "<|tool_call_start|>";
    public string CodeFenceEnd { get; set; } = "<|tool_call_end|>";
    public bool EscapeFenceStrings { get; set; } = true;
    /// <summary>The beginning / end of image tokens.</summary>
    public string BoiToken { get; set; } = "<|image_start|>";
    public string EoiToken { get; set; } = "<|image_end|>";
    /// <summary>The patch size, the maximum number of patches and the pooling kernel size of the patchify config.</summary>
    public int PatchWidth { get; set; } = 16;
    public int PatchHeight { get; set; } = 16;
    public int MaxNumPatches { get; set; } = 1024;
    public int PoolingKernelSize { get; set; } = 2;
    /// <summary>The dimensions the image preprocessor resizes the image to.</summary>
    public int ImageHeight { get; set; } = 512;
    public int ImageWidth { get; set; } = 512;
    /// <summary>Per-channel normalization: (pixel * rescale_factor - mean) / std.</summary>
    public float[] NormalizationMean { get; set; } = [0.5f, 0.5f, 0.5f];
    public float[] NormalizationStd { get; set; } = [0.5f, 0.5f, 0.5f];
    public float NormalizationRescaleFactor { get; set; } = 1.0f / 255.0f;
}

/// <summary>Lfm2DataProcessor: text and image prompts; Python-style tool calls.</summary>
public sealed class Lfm2DataProcessor : ModelDataProcessor
{
    /// <summary>kImageChannels: the number of channels (RGB) the image encoder expects.</summary>
    private const int ImageChannels = 3;

    private readonly Lfm2DataProcessorConfig _config;
    private readonly JsonPreface? _preface;
    private readonly StbImagePreprocessor _imagePreprocessor = new();

    public Lfm2DataProcessor(Lfm2DataProcessorConfig config, JsonPreface? preface = null)
    {
        _config = config;
        _preface = preface;
    }

    public Lfm2DataProcessorConfig Config => _config;
    public override string CodeFenceStart => _config.CodeFenceStart;
    public override string CodeFenceEnd => _config.CodeFenceEnd;

    /// <summary>ToInputDataVectorImpl: the prompt split at its image placeholders (<c>&lt;|image_start|&gt;</c> or
    /// <c>&lt;image&gt;</c>), each image preceded by the begin-of-image token and followed by the end-of-image token,
    /// resized to the configured size, normalized and patchified (no patch positions).</summary>
    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var multiConfig = new MultimodalPromptProcessingConfig
        {
            DelimiterRegex = @"(<\|image_start\|>|<image>)",
            ImageTokenRegex = @"(<\|image_start\|>|<image>)",
            BoiToken = _config.BoiToken,
            ImageSuffix = _config.EoiToken,
            AddImageEnd = false,
        };
        var imageParams = new ImagePreprocessParameter
        {
            // LFM2 VL has a single image encoder input and does not consume the per-patch positions tensor.
            Patchify = new ImagePreprocessParameter.PatchifyConfig(_config.PatchWidth, _config.PatchHeight, _config.MaxNumPatches,
                _config.PoolingKernelSize, EmitPositions: false),
            TargetDimensions = [1, _config.ImageHeight, _config.ImageWidth, ImageChannels],
            Normalization = new ImagePreprocessParameter.NormalizationConfig(_config.NormalizationMean, _config.NormalizationStd,
                _config.NormalizationRescaleFactor),
        };
        return MultimodalProcessorHelper.ProcessMultimodalPrompt(renderedTemplatePrompt, messages, _imagePreprocessor, audioPreprocessor: null,
            multiConfig, imageParams, visualTokenBudget: null, args.DryRun);
    }

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) =>
        DataUtils.ResponseTextToMessage(responses.Texts[0], _preface, _config.CodeFenceStart, _config.CodeFenceEnd, SyntaxType.Python,
            new ParserOptions { EscapeFenceStrings = _config.EscapeFenceStrings, ReturnErrorOnParseFailure = ReturnErrorOnParseFailure });

    /// <summary>CreateLfm2DataProcessorConfig: proto fields equal to their defaults keep the config's.</summary>
    public static Lfm2DataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Lfm2)
            throw LiteRtLmException.InvalidArgument("Lfm2 LlmModelType is required to create Lfm2DataProcessorConfig.");
        var l = modelType.Lfm2;
        var d = new Lfm2();
        var c = new Lfm2DataProcessorConfig();
        if (l.StartOfImageToken is not null) c.BoiToken = GemmaConfigUtil.GetTokenString(l.StartOfImageToken);
        if (l.EndOfImageToken is not null) c.EoiToken = GemmaConfigUtil.GetTokenString(l.EndOfImageToken);
        if (l.PatchWidth != d.PatchWidth) c.PatchWidth = l.PatchWidth;
        if (l.PatchHeight != d.PatchHeight) c.PatchHeight = l.PatchHeight;
        if (l.MaxNumPatches != d.MaxNumPatches) c.MaxNumPatches = l.MaxNumPatches;
        if (l.PoolingKernelSize != d.PoolingKernelSize) c.PoolingKernelSize = l.PoolingKernelSize;
        if (l.ImageTensorHeight != d.ImageTensorHeight) c.ImageHeight = l.ImageTensorHeight;
        if (l.ImageTensorWidth != d.ImageTensorWidth) c.ImageWidth = l.ImageTensorWidth;
        if (l.NormalizationMean.Count > 0) c.NormalizationMean = [.. l.NormalizationMean];
        if (l.NormalizationStd.Count > 0) c.NormalizationStd = [.. l.NormalizationStd];
        if (l.NormalizationRescaleFactor != d.NormalizationRescaleFactor) c.NormalizationRescaleFactor = l.NormalizationRescaleFactor;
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
