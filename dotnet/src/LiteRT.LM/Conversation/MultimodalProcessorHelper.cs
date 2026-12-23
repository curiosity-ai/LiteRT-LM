// Port of runtime/conversation/model_data_processor/multimodal_processor_helper.{h,cc} (MultimodalPromptProcessingConfig,
// MultimodalPromptProcessingOptions, VideoInputExpander, ProcessMultimodalPrompt for images, audio and video,
// LoadVideoFrames, PreprocessVideoFrames, CreateTemporalPairImage, AddRepeatedTemporalFrame) and the media loading of
// data_utils.cc (LoadMediaBytes, LoadItemData).
//
// Port notes: MemoryMappedFile::Create becomes File.ReadAllBytes; its open() errors keep upstream's status codes and text
// ("open() failed: <path>: <strerror>"). absl::Base64Unescape becomes Convert.FromBase64String, which also skips
// whitespace but requires the padding. System.Text.Json has no binary JSON values, so a raw video frame's `pixels` is a
// base64 string only. VideoFrame refers to its JSON object like upstream's (JsonObject references); tensor buffers that
// upstream duplicates (shared handles) are shared references here.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>MultimodalPromptProcessingConfig: how a rendered prompt is split at its image / audio placeholders.</summary>
public sealed class MultimodalPromptProcessingConfig
{
    /// <summary>The delimiters between the modalities (one capturing group).</summary>
    public string DelimiterRegex { get; init; } = "";
    public string ImageTokenRegex { get; init; } = "";
    public string AudioTokenRegex { get; init; } = "";
    public string BoiToken { get; init; } = "";
    public string EoiToken { get; init; } = "";
    public string ImagePrefix { get; init; } = "";
    public string ImageSuffix { get; init; } = "";
    public bool AddImageEnd { get; init; }
    public string BoaToken { get; init; } = "";
    public string EoaToken { get; init; } = "";
    public string AudioPrefix { get; init; } = "";
    public string AudioSuffix { get; init; } = "";
    public bool AddAudioEnd { get; init; } = true;
    /// <summary>Regex for the video placeholders; each match is replaced with the inputs that
    /// <see cref="IVideoInputExpander.ExpandVideo"/> returns for the next video item. Empty: no video support.</summary>
    public string VideoTokenRegex { get; init; } = "";
}

/// <summary>VideoExpandContext: the context passed to <see cref="IVideoInputExpander.ExpandVideo"/>.</summary>
public sealed record VideoExpandContext(ImagePreprocessParameter BaseImageParams, int? VisualTokenBudget, bool DryRun);

/// <summary>VideoInputExpander: expands one <c>{"type": "video"}</c> content item into model inputs (implemented by the
/// processors that support video).</summary>
public interface IVideoInputExpander
{
    List<InputData> ExpandVideo(JsonObject videoItem, VideoExpandContext context);
}

/// <summary>MultimodalPromptProcessingOptions: the per-call options of ProcessMultimodalPrompt.</summary>
public sealed class MultimodalPromptProcessingOptions
{
    /// <summary>Base image preprocessing parameters (required with an image preprocessor).</summary>
    public ImagePreprocessParameter? ImageParams { get; init; }
    /// <summary>Visual token budget (per image for still images, per video for video items).</summary>
    public int? VisualTokenBudget { get; init; }
    public bool DryRun { get; init; }
    /// <summary>Expands the video items matched by the config's video regex; null rejects video items.</summary>
    public IVideoInputExpander? VideoExpander { get; init; }
}

/// <summary>VideoFrame: one frame of a video item; it refers to its JSON object, whose pixels are read when the frame is
/// preprocessed.</summary>
public sealed class VideoFrame
{
    public JsonObject? Item { get; init; }
    /// <summary>Whether the frame carries raw RGB888 HWC <c>pixels</c> (otherwise an encoded image as blob or path).</summary>
    public bool IsRaw { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    /// <summary>Presentation time in the source video, in seconds.</summary>
    public double Timestamp { get; set; }
}

/// <summary>Port of multimodal_processor_helper.cc.</summary>
public static class MultimodalProcessorHelper
{
    /// <summary>LoadMediaBytes: the bytes of a media item's <c>path</c> or base64 <c>blob</c>.</summary>
    public static byte[] LoadMediaBytes(JsonObject item)
    {
        if (item.ContainsKey("path"))
        {
            if (item["path"] is not JsonValue pv || !pv.TryGetValue(out string? path)) throw LiteRtLmException.InvalidArgument("Media `path` must be a string.");
            return ReadFile(path);
        }
        if (item.ContainsKey("blob"))
        {
            if (item["blob"] is not JsonValue bv || !bv.TryGetValue(out string? blob))
                throw LiteRtLmException.InvalidArgument("Media `blob` must be a base64 string or binary value.");
            try
            {
                return Convert.FromBase64String(blob);
            }
            catch (FormatException)
            {
                throw LiteRtLmException.InvalidArgument("Failed to decode base64 blob.");
            }
        }
        throw LiteRtLmException.InvalidArgument("Media item must contain a path or blob.");
    }

    /// <summary>MemoryMappedFile::Create(path): the file's bytes, or the status of the failed open().</summary>
    private static byte[] ReadFile(string path)
    {
        try
        {
            return File.ReadAllBytes(path);
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException)
        {
            throw LiteRtLmException.NotFound($"open() failed: {path}: No such file or directory");
        }
        catch (UnauthorizedAccessException)
        {
            throw new LiteRtLmException(StatusCode.PermissionDenied, $"open() failed: {path}: Permission denied");
        }
    }

    /// <summary>LoadItemData: validates a content item and loads the bytes of an image / audio item; null for items
    /// that carry none (no type, text, tool responses).</summary>
    public static byte[]? LoadItemData(JsonObject item)
    {
        if (!item.ContainsKey("type")) return null;
        if (item["type"] is not JsonValue tv || !tv.TryGetValue(out string? type)) throw LiteRtLmException.InvalidArgument("Item `type` must be a string.");
        switch (type)
        {
            case "text":
                if (item["text"] is not JsonValue t || !t.TryGetValue(out string? _)) throw LiteRtLmException.InvalidArgument("Text item `text` must be a string.");
                return null;
            case "image":
            case "audio":
                if (!item.ContainsKey("path") && !item.ContainsKey("blob"))
                    throw LiteRtLmException.InvalidArgument("Audio or image item must contain a path or blob.");
                return LoadMediaBytes(item);
            case "tool_response":
                return null;
            default:
                throw LiteRtLmException.Unimplemented($"Unsupported item type: {type}");
        }
    }

    /// <summary>
    /// ProcessMultimodalPrompt: splits <paramref name="renderedTemplatePrompt"/> at the image / audio placeholders into
    /// text inputs and the preprocessed media of the messages' content items, in order: text before + prefix + begin
    /// token, the image (and an image end when configured), the suffix; likewise for audio.
    /// </summary>
    public static List<InputData> ProcessMultimodalPrompt(string renderedTemplatePrompt, JsonArray messages, StbImagePreprocessor? imagePreprocessor,
        AudioPreprocessor? audioPreprocessor, MultimodalPromptProcessingConfig config, ImagePreprocessParameter? imageParams,
        int? visualTokenBudget = null, bool dryRun = false) =>
        ProcessMultimodalPrompt(renderedTemplatePrompt, messages, imagePreprocessor, audioPreprocessor, config,
            new MultimodalPromptProcessingOptions { ImageParams = imageParams, VisualTokenBudget = visualTokenBudget, DryRun = dryRun });

    /// <summary>ProcessMultimodalPrompt with per-call options (image parameters, budget, dry run, video expander).</summary>
    public static List<InputData> ProcessMultimodalPrompt(string renderedTemplatePrompt, JsonArray messages, StbImagePreprocessor? imagePreprocessor,
        AudioPreprocessor? audioPreprocessor, MultimodalPromptProcessingConfig config, MultimodalPromptProcessingOptions options)
    {
        var imageParams = options.ImageParams;
        int? visualTokenBudget = options.VisualTokenBudget;
        bool dryRun = options.DryRun;
        var inputData = new List<InputData>();
        var imageFiles = new Queue<byte[]>();
        var audioFiles = new Queue<byte[]>();
        // Video items are expanded by the video expander, so only references are kept.
        var videoItems = new Queue<JsonObject>();

        // 1. Find all images, audio and videos contained in the messages.
        foreach (var m in messages)
        {
            if (m is not JsonObject message || message["content"] is not JsonArray content) continue;
            foreach (var node in content)
            {
                if (node is not JsonObject item || !item.ContainsKey("type")) continue;
                if (item["type"] is JsonValue v && v.TryGetValue(out string? t) && t == "video")
                {
                    if (options.VideoExpander is null || config.VideoTokenRegex.Length == 0)
                        throw LiteRtLmException.Unimplemented("Video input is not supported by this model.");
                    videoItems.Enqueue(item);
                    continue;
                }
                var bytes = LoadItemData(item);
                string? type = (string?)item["type"];
                if (type == "image") imageFiles.Enqueue(bytes!);
                else if (type == "audio") audioFiles.Enqueue(bytes!);
            }
        }

        // 2. Setup regex delimiters and matchers (RE2 FullMatch is an anchored match).
        var delimiter = new Regex(config.DelimiterRegex, RegexOptions.CultureInvariant);
        var image = new Regex($"^(?:{config.ImageTokenRegex})\\z", RegexOptions.CultureInvariant);
        var audio = new Regex($"^(?:{config.AudioTokenRegex})\\z", RegexOptions.CultureInvariant);
        var video = new Regex($"^(?:{config.VideoTokenRegex})\\z", RegexOptions.CultureInvariant);

        // 3. Setup image preprocess parameters if preprocessor is present.
        ImagePreprocessParameter imgParams = new();
        if (imagePreprocessor is not null)
        {
            if (imageParams is null)
                throw LiteRtLmException.FailedPrecondition("Image preprocessor is configured but no image parameters are provided.");
            imgParams = imageParams.Clone();
            if (imageParams.Patchify is { } patchify)
            {
                int maxNumPatches = patchify.MaxNumPatches;
                if (visualTokenBudget is int budget)
                {
                    if (budget <= 0) throw LiteRtLmException.InvalidArgument("Visual token budget must be positive.");
                    // Overwrite the max_num_patches if the visual token budget is provided.
                    maxNumPatches = budget * patchify.PoolingKernelSize * patchify.PoolingKernelSize;
                }
                imgParams.Patchify = patchify with { MaxNumPatches = maxNumPatches };
            }
            imgParams.DryRun = dryRun;
        }

        // 4. Parse the rendered prompt and replace placeholders.
        // RE2::FindAndConsume(&input, re, &part) fails when the regex has no capturing group to fill (e.g. an unset
        // delimiter regex), so such a prompt stays one text.
        int start = 0;
        bool hasGroup = delimiter.GetGroupNumbers().Length > 1;
        for (var match = delimiter.Match(renderedTemplatePrompt); hasGroup && match.Success; match = match.NextMatch())
        {
            string part = match.Groups[1].Value;
            string textPart = renderedTemplatePrompt[start..(match.Index + match.Length - part.Length)];
            start = match.Index + match.Length;
            if (image.IsMatch(part))
            {
                if (imagePreprocessor is null) throw LiteRtLmException.FailedPrecondition("Image placeholder found but no image preprocessor is configured.");
                string text = textPart + config.ImagePrefix + config.BoiToken;
                if (text.Length > 0) inputData.Add(new InputText(text));
                if (imageFiles.Count == 0) throw LiteRtLmException.InvalidArgument("Provided less images than expected in the prompt.");
                inputData.Add(imagePreprocessor.Preprocess(new InputImage(imageFiles.Dequeue()), imgParams));
                if (config.AddImageEnd) inputData.Add(new InputImageEnd());
                if (config.ImageSuffix.Length > 0) inputData.Add(new InputText(config.ImageSuffix));
            }
            else if (audio.IsMatch(part))
            {
                if (audioPreprocessor is null) throw LiteRtLmException.FailedPrecondition("Audio placeholder found but no audio preprocessor is configured.");
                string text = textPart + config.AudioPrefix + config.BoaToken;
                if (text.Length > 0) inputData.Add(new InputText(text));
                if (audioFiles.Count == 0) throw LiteRtLmException.InvalidArgument("Provided less audio than expected in the prompt.");
                var rawAudio = new InputAudio(audioFiles.Dequeue());
                var preprocessed = dryRun ? audioPreprocessor.PreprocessDryRun(rawAudio) : audioPreprocessor.Preprocess(rawAudio);
                audioPreprocessor.Reset();
                inputData.Add(preprocessed);
                if (config.AddAudioEnd) inputData.Add(new InputAudioEnd());
                if (config.AudioSuffix.Length > 0) inputData.Add(new InputText(config.AudioSuffix));
            }
            else if (videoItems.Count > 0 && video.IsMatch(part))
            {
                if (imagePreprocessor is null) throw LiteRtLmException.FailedPrecondition("Video placeholder found but no image preprocessor is configured.");
                if (textPart.Length > 0) inputData.Add(new InputText(textPart));
                var videoItem = videoItems.Dequeue();
                var context = new VideoExpandContext(imageParams!, visualTokenBudget, dryRun);
                inputData.AddRange(options.VideoExpander!.ExpandVideo(videoItem, context));
            }
            else if (config.VideoTokenRegex.Length > 0 && video.IsMatch(part))
            {
                throw LiteRtLmException.InvalidArgument("Provided less videos than expected in the prompt.");
            }
        }

        // 5. Verification.
        if (imageFiles.Count > 0) throw LiteRtLmException.InvalidArgument("Provided more images than expected in the prompt.");
        if (audioFiles.Count > 0) throw LiteRtLmException.InvalidArgument("Provided more audio than expected in the prompt.");
        if (videoItems.Count > 0) throw LiteRtLmException.InvalidArgument("Provided more videos than expected in the prompt.");

        // 6. Append remaining prompt text.
        if (start < renderedTemplatePrompt.Length) inputData.Add(new InputText(renderedTemplatePrompt[start..]));
        return inputData;
    }

    // ---- Video (multimodal_processor_helper.cc) ----

    /// <summary>kMaxVideoFrameSide: the largest accepted width / height of a raw video frame.</summary>
    private const long MaxVideoFrameSide = 16384;

    /// <summary>Input names of two-frame vision encoders: images is the first frame, images_t1 the second.</summary>
    private const string VisionImagesInput = "images";
    private const string VisionImagesT1Input = "images_t1";

    private static bool IsNumber(JsonNode? node) => node is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.Number;

    /// <summary>nlohmann's is_number_integer: a number held as an integer.</summary>
    private static bool TryGetInteger(JsonNode? node, out long value)
    {
        value = 0;
        if (!IsNumber(node)) return false;
        var v = (JsonValue)node!;
        if (v.TryGetValue(out long l)) { value = l; return true; }
        if (v.TryGetValue(out int i)) { value = i; return true; }
        if (v.TryGetValue(out System.Text.Json.JsonElement e) && e.TryGetInt64(out l) && !e.GetRawText().Contains('.')
            && !e.GetRawText().Contains('e') && !e.GetRawText().Contains('E')) { value = l; return true; }
        return false;
    }

    private static double GetDouble(JsonNode node)
    {
        var v = (JsonValue)node;
        if (v.TryGetValue(out double d)) return d;
        if (v.TryGetValue(out long l)) return l;
        if (v.TryGetValue(out int i)) return i;
        if (v.TryGetValue(out float f)) return f;
        if (v.TryGetValue(out System.Text.Json.JsonElement e)) return e.GetDouble();
        throw LiteRtLmException.InvalidArgument("Expected a number.");
    }

    /// <summary>LoadVideoFrames: the frames of a video item (<c>frames</c> of <c>{"blob" | "path"}</c> or raw
    /// <c>{"pixels", "width", "height"}</c> objects, optional <c>timestamp</c>s and <c>fps</c>); only the metadata is read.</summary>
    public static List<VideoFrame> LoadVideoFrames(JsonObject videoItem, double defaultFps)
    {
        if (videoItem["frames"] is not JsonArray items || items.Count == 0)
            throw LiteRtLmException.InvalidArgument("A video item must have a non-empty `frames` array.");
        double fps = defaultFps;
        if (videoItem.ContainsKey("fps"))
        {
            if (!IsNumber(videoItem["fps"]) || GetDouble(videoItem["fps"]!) <= 0)
                throw LiteRtLmException.InvalidArgument("Video `fps` must be a positive number.");
            fps = GetDouble(videoItem["fps"]!);
        }
        var frames = new List<VideoFrame>(items.Count);
        for (int i = 0; i < items.Count; i++)
        {
            if (items[i] is not JsonObject item) throw LiteRtLmException.InvalidArgument("Each video frame must be an object.");
            bool isRaw = false;
            int frameWidth = 0, frameHeight = 0;
            if (item.ContainsKey("pixels"))
            {
                if (!item.ContainsKey("width") || !item.ContainsKey("height") || !TryGetInteger(item["width"], out long width) ||
                    !TryGetInteger(item["height"], out long height))
                    throw LiteRtLmException.InvalidArgument("A video frame with `pixels` must have integer `width` and `height`.");
                if (width <= 0 || height <= 0 || width > MaxVideoFrameSide || height > MaxVideoFrameSide)
                    throw LiteRtLmException.InvalidArgument(
                        $"Video frame `width` and `height` must be in [1, {MaxVideoFrameSide}], got {width}x{height}.");
                if (item["pixels"] is not JsonValue pv || pv.GetValueKind() != System.Text.Json.JsonValueKind.String)
                    throw LiteRtLmException.InvalidArgument("Video frame `pixels` must be a base64 string or binary value.");
                isRaw = true;
                frameWidth = (int)width;
                frameHeight = (int)height;
            }
            else if (!item.ContainsKey("path") && !item.ContainsKey("blob"))
            {
                throw LiteRtLmException.InvalidArgument("A video frame must contain `pixels`, `path` or `blob`.");
            }
            var frame = new VideoFrame { Item = item, IsRaw = isRaw, Width = frameWidth, Height = frameHeight, Timestamp = i / fps };
            if (item.ContainsKey("timestamp"))
            {
                if (!IsNumber(item["timestamp"])) throw LiteRtLmException.InvalidArgument("Video frame `timestamp` must be a number (seconds).");
                frame.Timestamp = GetDouble(item["timestamp"]!);
            }
            frames.Add(frame);
        }
        return frames;
    }

    /// <summary>Base64DecodedLengthFromCounts: the decoded byte count, or null if the length / padding is invalid.</summary>
    private static long? Base64DecodedLengthFromCounts(long nonWsLen, long pad)
    {
        if (pad > 2 || (pad > 0 && nonWsLen % 4 != 0)) return null;
        long dataLen = nonWsLen - pad;
        long rem = dataLen % 4;
        if (rem == 1) return null;
        return dataLen / 4 * 3 + (rem == 0 ? 0 : rem - 1);
    }

    /// <summary>Base64DecodedByteCount: the decoded byte count of a base64 string without decoding it (ASCII whitespace
    /// ignored, like absl::Base64Unescape).</summary>
    private static long? Base64DecodedByteCount(string encoded, long expectedBytes)
    {
        int pad = 0;
        while (pad < encoded.Length && pad < 3 && encoded[encoded.Length - 1 - pad] == '=') pad++;
        if (Base64DecodedLengthFromCounts(encoded.Length, pad) is long fast && fast == expectedBytes) return fast;
        if (encoded.Length < expectedBytes) return null;
        long nonWs = 0, trailingPad = 0;
        foreach (char c in encoded)
        {
            if (c is ' ' or '\t' or '\n' or '\v' or '\f' or '\r') continue;
            nonWs++;
            if (c == '=') trailingPad++;
            else if (trailingPad > 0) return null;
        }
        return Base64DecodedLengthFromCounts(nonWs, trailingPad);
    }

    /// <summary>ValidateRawVideoFrameSize: the frame's pixels carry width * height * 3 bytes.</summary>
    private static void ValidateRawVideoFrameSize(VideoFrame frame)
    {
        long expectedBytes = (long)frame.Width * frame.Height * 3;
        string encoded = (string)frame.Item!["pixels"]!;
        if (Base64DecodedByteCount(encoded, expectedBytes) is not long decodedBytes)
            throw LiteRtLmException.InvalidArgument("Video frame `pixels` has invalid base64 length or padding.");
        if (decodedBytes != expectedBytes)
            throw LiteRtLmException.InvalidArgument(
                $"Video frame `pixels` carries {decodedBytes} bytes, but {frame.Width}x{frame.Height} RGB needs {expectedBytes}.");
    }

    /// <summary>DecodeRawVideoFrame: the frame's raw RGB888 pixels.</summary>
    private static DecodedImage DecodeRawVideoFrame(VideoFrame frame)
    {
        try
        {
            return new DecodedImage(Convert.FromBase64String((string)frame.Item!["pixels"]!), frame.Width, frame.Height);
        }
        catch (FormatException)
        {
            throw LiteRtLmException.InvalidArgument("Failed to decode base64 video frame `pixels`.");
        }
    }

    private static void CheckVideoFrameSize(ImageSize size, ref ImageSize? videoSize)
    {
        if (videoSize is null) videoSize = size;
        else if (size.Width != videoSize.Value.Width || size.Height != videoSize.Value.Height)
            throw LiteRtLmException.InvalidArgument("All frames of a video must have the same size.");
    }

    /// <summary>PreprocessVideoFrames: one preprocessed image per frame; all frames must resize to the same size, which
    /// is checked from the frame dimensions (raw frames) or the image header (encoded frames) before decoding.</summary>
    public static List<InputImage> PreprocessVideoFrames(StbImagePreprocessor imagePreprocessor, IReadOnlyList<VideoFrame> frames,
        ImagePreprocessParameter parameter)
    {
        ImageSize? videoSize = null;
        var images = new List<InputImage>(frames.Count);
        foreach (var frame in frames)
        {
            if (frame.Item is null) throw LiteRtLmException.InvalidArgument("Video frame has no JSON item.");
            if (frame.IsRaw)
            {
                var size = ImagePreprocessorUtils.ComputeResizedImageSize(frame.Width, frame.Height, parameter);
                CheckVideoFrameSize(size, ref videoSize);
                ValidateRawVideoFrameSize(frame);
                if (parameter.DryRun)
                {
                    // Only the output shape matters, so the pixels are not decoded.
                    images.Add(ImagePreprocessorUtils.CreateDryRunImage(new InputImage([]), size, parameter));
                    continue;
                }
                images.Add(imagePreprocessor.Preprocess(DecodeRawVideoFrame(frame), parameter));
            }
            else
            {
                var encoded = new InputImage(LoadMediaBytes(frame.Item));
                var size = imagePreprocessor.GetResizedImageSize(encoded, parameter);
                CheckVideoFrameSize(size, ref videoSize);
                images.Add(imagePreprocessor.Preprocess(encoded, parameter));
            }
        }
        return images;
    }

    private static IReadOnlyDictionary<string, TensorBuffer> GetPatchifiedTensorMap(InputImage image) =>
        image.TensorMap ?? throw LiteRtLmException.InvalidArgument("Expected a patchified image (a tensor map with `images`).");

    /// <summary>CreateTemporalPairImage: the tensors of <paramref name="frame0"/> plus the images of
    /// <paramref name="frame1"/> as images_t1 (buffers shared).</summary>
    public static InputImage CreateTemporalPairImage(InputImage frame0, InputImage frame1)
    {
        var tensors0 = GetPatchifiedTensorMap(frame0);
        var tensors1 = GetPatchifiedTensorMap(frame1);
        if (!tensors1.TryGetValue(VisionImagesInput, out var images1)) throw LiteRtLmException.InvalidArgument("Preprocessed frame has no `images`.");
        var pair = new Dictionary<string, TensorBuffer>(StringComparer.Ordinal);
        foreach (var (name, buffer) in tensors0) pair[name] = buffer;
        pair[VisionImagesT1Input] = images1;
        return new InputImage(pair);
    }

    /// <summary>AddRepeatedTemporalFrame: gives every patchified still image an images_t1 equal to its images.</summary>
    public static void AddRepeatedTemporalFrame(List<InputData> inputData)
    {
        for (int i = 0; i < inputData.Count; i++)
        {
            if (inputData[i] is not InputImage { IsTensorBufferMap: true } image) continue;
            var tensors = image.TensorMap!;
            if (tensors.ContainsKey(VisionImagesT1Input) || !tensors.ContainsKey(VisionImagesInput)) continue;
            inputData[i] = CreateTemporalPairImage(image, image);
        }
    }
}
