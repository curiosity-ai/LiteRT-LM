// Port of runtime/conversation/model_data_processor/minicpmv_data_processor.{h,cc}, minicpmv_data_processor_config.h,
// fastvlm_data_processor.{h,cc}, fastvlm_data_processor_config.h and the MiniCPM-V / FastVLM parts of
// model_data_processor_factory.cc (CreateMiniCpmVDataProcessorConfig, CreateFastVlmDataProcessorConfig).
//
// Port notes: both processors keep TypeSafeModelDataProcessor's defaults (ToMessage wraps the response text, CloneState
// copies nothing). Upstream's MiniCPM-V `bytes` item carries the encoded image as a std::string; a JSON string here,
// whose chars are taken as bytes (Latin-1), so that a binary string round-trips.
using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>MiniCpmVDataProcessorConfig: MiniCPM-V-4 has no runtime-configurable parameters (the slice geometry and
/// the token layout are fixed by the model).</summary>
public sealed class MiniCpmVDataProcessorConfig : DataProcessorConfig;

/// <summary>FastVlmDataProcessorConfig.</summary>
public sealed class FastVlmDataProcessorConfig : DataProcessorConfig
{
    public int ImageTensorHeight { get; set; } = 1024;
    public int ImageTensorWidth { get; set; } = 1024;
}

/// <summary>
/// MiniCpmVDataProcessor: MiniCPM-V-4 multi-slice vision (fused navit + resampler). Replaces each chat-template marker
/// "&lt;image_soft_token&gt;" with the official layout (a thumbnail plus optional &lt;slice&gt; cells) and one InputImage per
/// slice for the map-based Encode (images / positions_xy / vit_positions -> 64 soft tokens).
/// </summary>
public sealed class MiniCpmVDataProcessor : ModelDataProcessor
{
    /// <summary>The chat template renders each image as this literal, a boundary marker, not a vocabulary token.</summary>
    private const string ImageSoftToken = "<image_soft_token>";

    private readonly MiniCpmVDataProcessorConfig _config;
    // Decodes image bytes for PreprocessImageSliced; held so that the codec is set up once per model.
    private readonly StbImagePreprocessor? _imagePreprocessor;

    private MiniCpmVDataProcessor(MiniCpmVDataProcessorConfig config, StbImagePreprocessor? imagePreprocessor)
    {
        _config = config;
        _imagePreprocessor = imagePreprocessor;
    }

    /// <summary>Create: a null image preprocessor means the platform default.</summary>
    public static MiniCpmVDataProcessor Create(MiniCpmVDataProcessorConfig config, StbImagePreprocessor? imagePreprocessor = null) =>
        new(config, imagePreprocessor ?? new StbImagePreprocessor());

    public MiniCpmVDataProcessorConfig Config => _config;

    /// <summary>CreateMiniCpmVDataProcessorConfig.</summary>
    public static MiniCpmVDataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.Minicpmv4)
            throw LiteRtLmException.InvalidArgument("MiniCpmV4 LlmModelType is required to create MiniCpmVDataProcessorConfig.");
        return new MiniCpmVDataProcessorConfig();
    }

    /// <summary>BuildSliceImage: one preprocessed slice in the map-based Encode contract: images [1, L, 3*14*14] f32,
    /// positions_xy [1, L, 2] i32, vit_positions [1, L, 2] i32.</summary>
    private static InputImage BuildSliceImage(MiniCpmVSlice slice)
    {
        int numPatches = slice.NumPatches;
        const int patchDim = 3 * MiniCpmVImagePreprocess.PatchSize * MiniCpmVImagePreprocess.PatchSize;
        var packed = MiniCpmVImagePreprocess.PackSlicePatches(slice);
        var images = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, numPatches, patchDim])));
        packed.Images.CopyTo(images.AsSpan<float>());
        var positions = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([1, numPatches, 2])));
        packed.PositionsXy.CopyTo(positions.AsSpan<int>());
        var vitPositions = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([1, numPatches, 2])));
        packed.VitPositions.CopyTo(vitPositions.AsSpan<int>());
        return new InputImage(new Dictionary<string, TensorBuffer>
        {
            ["images"] = images,
            ["positions_xy"] = positions,
            ["vit_positions"] = vitPositions,
        });
    }

    /// <summary>ExtractAllImageBytes: the bytes of all image items in order, from "path", base64 "blob" or inline
    /// "bytes".</summary>
    private static List<byte[]> ExtractAllImageBytes(JsonArray messages)
    {
        var images = new List<byte[]>();
        foreach (var m in messages)
        {
            if (m is not JsonObject message || message["content"] is not JsonArray content) continue;
            foreach (var node in content)
            {
                if (node is not JsonObject item || !item.ContainsKey("type")) continue;
                if (item["type"] is not JsonValue tv || !tv.TryGetValue(out string? type) || type != "image") continue;
                if (item.ContainsKey("bytes"))
                {
                    if (item["bytes"] is not JsonValue bv || !bv.TryGetValue(out string? bytes))
                        throw LiteRtLmException.InvalidArgument("Image `bytes` must be a string.");
                    images.Add(Encoding.Latin1.GetBytes(bytes));
                    continue;
                }
                images.Add(MultimodalProcessorHelper.LoadItemData(item)
                    ?? throw LiteRtLmException.InvalidArgument("Failed to load image data from item."));
            }
        }
        return images;
    }

    /// <summary>AppendText: appends a text input, skipping empty segments.</summary>
    private static void AppendText(string text, List<InputData> output)
    {
        if (text.Length > 0) output.Add(new InputText(text));
    }

    /// <summary>ToInputDataVectorImpl: replaces each marker with
    /// <c>&lt;image_id&gt;i&lt;/image_id&gt;&lt;image&gt;{thumbnail}&lt;/image&gt;[&lt;slice&gt;{cell}&lt;/slice&gt;...]</c>, grid rows
    /// joined by a newline; every slice becomes 64 vision tokens.</summary>
    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var imageBytesList = ExtractAllImageBytes(messages);
        var markerPositions = new List<int>();
        for (int searchPos = 0; ;)
        {
            int pos = renderedTemplatePrompt.IndexOf(ImageSoftToken, searchPos, StringComparison.Ordinal);
            if (pos < 0) break;
            markerPositions.Add(pos);
            searchPos = pos + ImageSoftToken.Length;
        }
        if (markerPositions.Count != imageBytesList.Count)
            throw LiteRtLmException.InvalidArgument(
                $"MiniCPM-V: number of images in messages ({imageBytesList.Count}) does not match number of <image_soft_token> markers ({markerPositions.Count}) in rendered prompt.");

        var output = new List<InputData>();
        int textCursor = 0;
        var sliceConfig = new MiniCpmVSliceConfig();
        for (int imgIdx = 0; imgIdx < imageBytesList.Count; imgIdx++)
        {
            int markerPos = markerPositions[imgIdx];
            AppendText(renderedTemplatePrompt[textCursor..markerPos], output);
            textCursor = markerPos + ImageSoftToken.Length;

            // Slice, then pad each strip to the fused signature length (L = 1088 always yields 64 soft tokens).
            if (_imagePreprocessor is null) throw LiteRtLmException.Internal("Image preprocessor is null.");
            var sliced = MiniCpmVImagePreprocess.PreprocessImageSliced(imageBytesList[imgIdx], _imagePreprocessor, sliceConfig);
            int gridX = sliced.GridX, gridY = sliced.GridY;
            foreach (var slice in sliced.Slices)
            {
                if (slice.NumPatches > MiniCpmVImagePreprocess.MaxPatchLen)
                    throw LiteRtLmException.InvalidArgument(
                        $"MiniCPM-V slice has {slice.NumPatches} patches > fused signature capacity {MiniCpmVImagePreprocess.MaxPatchLen}");
                if (slice.NumPatches != MiniCpmVImagePreprocess.MaxPatchLen)
                    MiniCpmVImagePreprocess.PadSliceToSignatureLength(slice, MiniCpmVImagePreprocess.MaxPatchLen);
            }

            // Image id and thumbnail.
            AppendText($"<image_id>{imgIdx}</image_id><image>", output);
            output.Add(BuildSliceImage(sliced.Slices[0]));
            AppendText("</image>", output);

            // Sub-slices (index 1..N-1) in grid row-major order; rows are joined by a newline.
            int subSlice = 1;
            for (int row = 0; row < gridY; row++)
            {
                for (int col = 0; col < gridX; col++)
                {
                    if (subSlice >= sliced.Slices.Count) break;
                    AppendText("<slice>", output);
                    output.Add(BuildSliceImage(sliced.Slices[subSlice]));
                    AppendText("</slice>", output);
                    subSlice++;
                }
                if (row + 1 < gridY) AppendText("\n", output);
            }
        }
        AppendText(renderedTemplatePrompt[textCursor..], output);
        return output;
    }

    /// <summary>MiniCpmVDataProcessorArguments has no dry_run: WithDryRun returns the arguments unchanged.</summary>
    public override DataProcessorArguments WithDryRun(DataProcessorArguments args) => args;

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) => DataUtils.TextMessage(responses.Texts[0]);
}

/// <summary>FastVlmDataProcessor: image prompts split at "&lt;image_soft_token&gt;", images resized to the fixed
/// tensor size.</summary>
public sealed class FastVlmDataProcessor : ModelDataProcessor
{
    private readonly FastVlmDataProcessorConfig _config;
    private readonly StbImagePreprocessor _imagePreprocessor;

    private FastVlmDataProcessor(FastVlmDataProcessorConfig config, StbImagePreprocessor imagePreprocessor)
    {
        _config = config;
        _imagePreprocessor = imagePreprocessor;
    }

    public static FastVlmDataProcessor Create(FastVlmDataProcessorConfig config) => new(config, new StbImagePreprocessor());

    public FastVlmDataProcessorConfig Config => _config;

    /// <summary>CreateFastVlmDataProcessorConfig: proto fields equal to their defaults (0) keep the config's.</summary>
    public static FastVlmDataProcessorConfig CreateConfig(LlmModelType modelType)
    {
        if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.FastVlm)
            throw LiteRtLmException.InvalidArgument("FastVlm LlmModelType is required to create FastVlmDataProcessorConfig.");
        var config = new FastVlmDataProcessorConfig();
        var fastVlm = modelType.FastVlm;
        var defaults = new Litert.Lm.Proto.FastVlm();
        if (fastVlm.ImageTensorHeight != defaults.ImageTensorHeight) config.ImageTensorHeight = fastVlm.ImageTensorHeight;
        if (fastVlm.ImageTensorWidth != defaults.ImageTensorWidth) config.ImageTensorWidth = fastVlm.ImageTensorWidth;
        return config;
    }

    private static readonly MultimodalPromptProcessingConfig ProcessingConfig = new()
    {
        DelimiterRegex = "(<image_soft_token>)",
        ImageTokenRegex = "(<image_soft_token>)",
        AudioTokenRegex = "",
        AddImageEnd = false,
        AddAudioEnd = false,
    };

    public override List<InputData> ToInputDataVector(string renderedTemplatePrompt, JsonArray messages, DataProcessorArguments args)
    {
        var parameter = new ImagePreprocessParameter { TargetDimensions = [1, _config.ImageTensorHeight, _config.ImageTensorWidth, 3] };
        return MultimodalProcessorHelper.ProcessMultimodalPrompt(renderedTemplatePrompt, messages, _imagePreprocessor, audioPreprocessor: null,
            ProcessingConfig, parameter, visualTokenBudget: null, args.DryRun);
    }

    public override JsonObject ToMessage(Responses responses, DataProcessorArguments args) => DataUtils.TextMessage(responses.Texts[0]);
}
