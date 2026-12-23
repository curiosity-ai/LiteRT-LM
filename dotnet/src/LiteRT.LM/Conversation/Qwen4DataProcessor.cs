// Port of runtime/conversation/model_data_processor/qwen4_data_processor.{h,cc} (with Qwen4VideoInputExpander),
// qwen4_data_processor_config.h and CreateQwen4DataProcessorConfig (model_data_processor_factory_common.cc).
//
// Port note: absl::StrFormat("<%.1f seconds>") rounds the exact binary value of the timestamp half to even (C printf);
// .NET's "F1" does not, so FormatFixed1 formats it from the double's exact value.
using System.Numerics;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Components.ToolUse;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;

namespace LiteRT.LM.Conversation;

/// <summary>Qwen4DataProcessorConfig.</summary>
public sealed class Qwen4DataProcessorConfig : DataProcessorConfig
{
    /// <summary>Start / end of image tokens emitted around each preprocessed image.</summary>
    public string BoiToken { get; set; } = "";
    public string EoiToken { get; set; } = "";
    /// <summary>ViT patchify configuration (Qwen4 vision_config: 16x16 patches, up to 2304 patches, 2x2 merge).</summary>
    public int PatchWidth { get; set; } = 16;
    public int PatchHeight { get; set; } = 16;
    public int MaxNumPatches { get; set; } = 2304;
    public int PoolingKernelSize { get; set; } = 2;
    /// <summary>Total 16x16 patch budget across all frame pairs of one video (768 merged tokens).</summary>
    public int VideoMaxNumPatches { get; set; } = 3072;
    /// <summary>Frames per vision patch of the encoder: 2 means every signature takes images + images_t1.</summary>
    public int TemporalPatchSize { get; set; } = 1;
    public ToolCallConfig? ToolCallConfig { get; set; }
}

/// <summary>Qwen4DataProcessor: image / video prompts and regex tool calls.</summary>
public sealed class Qwen4DataProcessor : ModelDataProcessor
{
    /// <summary>kQwen4ImageTokenRegex: Qwen4 <c>&lt;|image_pad|&gt;</c> and the <c>&lt;image&gt;</c> /
    /// <c>&lt;start_of_image&gt;</c> fallback templates.</summary>
    private const string ImageTokenRegex = @"(<\|image_pad\|>|<image>|<start_of_image>)";
    /// <summary>kQwen4VideoTokenRegex: the chat template's rendering of one video item.</summary>
    private const string VideoTokenRegex = @"(<\|vision_start\|><\|video_pad\|><\|vision_end\|>)";
    /// <summary>kQwen4MediaDelimiterRegex.</summary>
    private const string MediaDelimiterRegex = @"(<\|image_pad\|>|<image>|<start_of_image>|<\|vision_start\|><\|video_pad\|><\|vision_end\|>)";
    private const string VisionStart = "<|vision_start|>";
    private const string VisionEnd = "<|vision_end|>";
    /// <summary>kDefaultVideoFps: the HF Qwen3-VL video processor's default sampling rate.</summary>
    private const double DefaultVideoFps = 2.0;
    /// <summary>Qwen vision normalization: (pixel / 255 - 0.5) / 0.5.</summary>
    private const float NormalizationChannelValue = 0.5f;
    private const float NormalizationRescaleFactor = 1.0f / 255.0f;

    private readonly Qwen4DataProcessorConfig _config;
    private readonly JsonPreface? _preface;
    private readonly StbImagePreprocessor _imagePreprocessor = new();
    private readonly Regex? _toolCallRe, _argumentRe;

    private Qwen4DataProcessor(Qwen4DataProcessorConfig config, JsonPreface? preface, Regex? toolCallRe, Regex? argumentRe)
    {
        _config = config;
        _preface = preface;
        _toolCallRe = toolCallRe;
        _argumentRe = argumentRe;
    }

    public Qwen4DataProcessorConfig Config => _config;

    /// <summary>Qwen4DataProcessor::Create: only the regex tool-call syntax (or none) is accepted.</summary>
    public static Qwen4DataProcessor Create(Qwen4DataProcessorConfig? config = null, JsonPreface? preface = null)
    {
        config ??= new Qwen4DataProcessorConfig();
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

    /// <summary>Qwen4VideoInputExpander: frames 2k and 2k + 1 form one temporal patch group (an odd last frame pairs with
    /// itself), each <c>&lt;{t:.1f} seconds&gt;&lt;|vision_start|&gt;[image]&lt;|vision_end|&gt;</c> with t the mean timestamp of
    /// its two frames (HF Qwen3VLProcessor).</summary>
    private sealed class VideoExpander(StbImagePreprocessor imagePreprocessor, int temporalPatchSize, int videoMaxNumPatches) : IVideoInputExpander
    {
        public List<InputData> ExpandVideo(JsonObject videoItem, VideoExpandContext context)
        {
            if (temporalPatchSize != 2)
                throw LiteRtLmException.FailedPrecondition(
                    "This Qwen4 model does not support video input: its vision encoder takes a single frame (temporal_patch_size != 2). Re-export it with --vision_temporal_inputs.");
            var frames = MultimodalProcessorHelper.LoadVideoFrames(videoItem, DefaultVideoFps);

            // Per-frame parameters from a video-level patch budget (HF Qwen3VLVideoProcessor's total T*H*W cap).
            var frameParams = context.BaseImageParams.Clone();
            frameParams.DryRun = context.DryRun;
            if (frameParams.Patchify is { } basePatchify)
            {
                long patchesPerToken = (long)basePatchify.PoolingKernelSize * basePatchify.PoolingKernelSize;
                long totalVideoPatches = videoMaxNumPatches;
                if (context.VisualTokenBudget is int budget)
                {
                    if (budget <= 0) throw LiteRtLmException.InvalidArgument("Visual token budget must be positive.");
                    totalVideoPatches = budget * patchesPerToken;
                }
                long numPairs = (frames.Count + temporalPatchSize - 1) / temporalPatchSize;
                long perFramePatches = Math.Min(basePatchify.MaxNumPatches, Math.Max(patchesPerToken, totalVideoPatches / numPairs));
                frameParams.Patchify = basePatchify with { MaxNumPatches = (int)perFramePatches };
            }

            var images = MultimodalProcessorHelper.PreprocessVideoFrames(imagePreprocessor, frames, frameParams);
            var inputs = new List<InputData>((images.Count + 1) / 2 * 3);
            for (int k = 0; k < images.Count; k += 2)
            {
                // HF pads an odd frame count with a copy of the last frame.
                int k1 = Math.Min(k + 1, images.Count - 1);
                double timestamp = (frames[k].Timestamp + frames[k1].Timestamp) / 2;
                // A dry run only produces the patch positions, which a pair shares with its first frame.
                var pair = context.DryRun ? images[k] : MultimodalProcessorHelper.CreateTemporalPairImage(images[k], images[k1]);
                inputs.Add(new InputText($"<{FormatFixed1(timestamp)} seconds>{VisionStart}"));
                inputs.Add(pair);
                inputs.Add(new InputText(VisionEnd));
            }
            return inputs;
        }
    }

    /// <summary>printf("%.1f", value): the exact binary value rounded half to even to one decimal.</summary>
    internal static string FormatFixed1(double value)
    {
        if (double.IsNaN(value)) return "nan";
        if (double.IsInfinity(value)) return value > 0 ? "inf" : "-inf";
        long bits = BitConverter.DoubleToInt64Bits(value);
        bool negative = bits < 0;
        int exponent = (int)((bits >> 52) & 0x7FF);
        long mantissa = bits & 0xFFFFFFFFFFFFFL;
        if (exponent == 0) exponent = 1;
        else mantissa |= 1L << 52;
        exponent -= 1075;
        // q = round_half_even(|value| * 10).
        BigInteger q;
        if (exponent >= 0)
        {
            q = new BigInteger(mantissa) * 10 * BigInteger.Pow(2, exponent);
        }
        else
        {
            var numerator = new BigInteger(mantissa) * 10;
            var denominator = BigInteger.Pow(2, -exponent);
            q = BigInteger.DivRem(numerator, denominator, out var remainder);
            int cmp = (remainder * 2).CompareTo(denominator);
            if (cmp > 0 || (cmp == 0 && !q.IsEven)) q += 1;
        }
        var intPart = BigInteger.DivRem(q, 10, out var frac);
        return $"{(negative ? "-" : "")}{intPart}.{frac}";
    }

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var multiConfig = new MultimodalPromptProcessingConfig
        {
            DelimiterRegex = MediaDelimiterRegex,
            ImageTokenRegex = ImageTokenRegex,
            BoiToken = _config.BoiToken,
            ImageSuffix = _config.EoiToken,
            // <|vision_end|> is already emitted as text by the chat template (or via eoi_token).
            AddImageEnd = false,
            VideoTokenRegex = VideoTokenRegex,
        };
        var imageParams = new ImagePreprocessParameter
        {
            // Emit positions_xy (position embeddings, padding mask, token counts) and 32x32 super-patches (Qwen's 2x2
            // block-major 16x16 patch order).
            Patchify = new ImagePreprocessParameter.PatchifyConfig(_config.PatchWidth, _config.PatchHeight, _config.MaxNumPatches,
                _config.PoolingKernelSize, EmitPositions: true, MergePatches: true),
            Normalization = new ImagePreprocessParameter.NormalizationConfig(
                [NormalizationChannelValue, NormalizationChannelValue, NormalizationChannelValue],
                [NormalizationChannelValue, NormalizationChannelValue, NormalizationChannelValue], NormalizationRescaleFactor),
        };
        var videoExpander = new VideoExpander(_imagePreprocessor, _config.TemporalPatchSize, _config.VideoMaxNumPatches);
        var inputData = MultimodalProcessorHelper.ProcessMultimodalPrompt(renderedTemplatePrompt, messages, _imagePreprocessor, audioPreprocessor: null,
            multiConfig, new MultimodalPromptProcessingOptions
            {
                ImageParams = imageParams, VisualTokenBudget = args.VisualTokenBudget, DryRun = args.DryRun, VideoExpander = videoExpander,
            });
        if (_config.TemporalPatchSize == 2) MultimodalProcessorHelper.AddRepeatedTemporalFrame(inputData);
        return inputData;
    }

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
        if (q.HasPatchWidth) c.PatchWidth = q.PatchWidth;
        if (q.HasPatchHeight) c.PatchHeight = q.PatchHeight;
        if (q.HasMaxNumPatches) c.MaxNumPatches = q.MaxNumPatches;
        if (q.HasPoolingKernelSize) c.PoolingKernelSize = q.PoolingKernelSize;
        if (q.HasTemporalPatchSize)
        {
            if (q.TemporalPatchSize is not (1 or 2))
                throw LiteRtLmException.InvalidArgument($"Unsupported Qwen4 temporal_patch_size: {q.TemporalPatchSize} (expected 1 or 2).");
            c.TemporalPatchSize = q.TemporalPatchSize;
        }
        return c;
    }
}
