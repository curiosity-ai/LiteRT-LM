// Port of runtime/conversation/model_data_processor/multimodal_processor_helper.{h,cc} (MultimodalPromptProcessingConfig,
// ProcessMultimodalPrompt for images and audio) and the media loading of data_utils.cc (LoadMediaBytes, LoadItemData).
//
// Port notes: video items (VideoInputExpander) are not ported; a prompt with a video fails like upstream's processors
// without a video expander. MemoryMappedFile::Create becomes File.ReadAllBytes; its open() errors keep upstream's
// status codes and text ("open() failed: <path>: <strerror>"). absl::Base64Unescape becomes Convert.FromBase64String,
// which also skips whitespace but requires the padding.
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
        int? visualTokenBudget = null, bool dryRun = false)
    {
        var inputData = new List<InputData>();
        var imageFiles = new Queue<byte[]>();
        var audioFiles = new Queue<byte[]>();

        // 1. Find all images and audio contained in the messages.
        foreach (var m in messages)
        {
            if (m is not JsonObject message || message["content"] is not JsonArray content) continue;
            foreach (var node in content)
            {
                if (node is not JsonObject item || !item.ContainsKey("type")) continue;
                if (item["type"] is JsonValue v && v.TryGetValue(out string? t) && t == "video")
                    throw LiteRtLmException.Unimplemented("Video input is not supported by this model.");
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
        }

        // 5. Verification.
        if (imageFiles.Count > 0) throw LiteRtLmException.InvalidArgument("Provided more images than expected in the prompt.");
        if (audioFiles.Count > 0) throw LiteRtLmException.InvalidArgument("Provided more audio than expected in the prompt.");

        // 6. Append remaining prompt text.
        if (start < renderedTemplatePrompt.Length) inputData.Add(new InputText(renderedTemplatePrompt[start..]));
        return inputData;
    }
}
