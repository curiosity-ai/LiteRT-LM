// Port of runtime/core/session_utils.{h,cc}: the BOS string, the tokenization of a prompt text, the session's prompt
// templates (user prefix / suffix and model prefix around a turn's chunks), the preprocessing of a turn's contents for
// the executor, and the number of tokens contents take in the context.
//
// Port notes: absl::Status errors are exceptions; a failed RET_CHECK is Internal ("RET_CHECK failure: <condition>").
// Preprocessed token ids are int arrays (upstream's int32 TensorBuffers). CalculateInputDataTokens takes the engine's
// tokenizer and property getters through an internal overload, which the tests drive like upstream's MockEngine.
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Vision;

namespace LiteRT.LM.Engine;

/// <summary>Port of session_utils.h.</summary>
public static class SessionUtils
{
    /// <summary>Port of <c>ContentType</c>: which chunk of the user's turn the contents are, for the prompt templates.
    /// NA when the session doesn't apply the prompt templates (ApplyPromptTemplateInSession is false).</summary>
    internal enum ContentType { First, Middle, Last, NA }

    private static LiteRtLmException RetCheckFailure(string condition) => LiteRtLmException.Internal($"RET_CHECK failure: {condition}");

    /// <summary>Port of <c>MaybeGetBosString</c>: the text of the session's start token, "" without one.</summary>
    internal static string MaybeGetBosString(SessionConfig sessionConfig, Tokenizer.Tokenizer tokenizer)
    {
        int bosTokenId = sessionConfig.StartTokenId;
        return bosTokenId >= 0 ? tokenizer.TokenIdsToText([bosTokenId]) : "";
    }

    /// <summary>Port of <c>StringToProcessedInputText</c>: the token ids of <paramref name="text"/>, with the start token
    /// if the text starts with the BOS string. A benchmark with num_prefill_tokens > 0 resizes the ids to that many
    /// (padding with zeros), times the tokenization and adds no start token.</summary>
    internal static InputText StringToProcessedInputText(string text, SessionConfig sessionConfig, Tokenizer.Tokenizer tokenizer,
        BenchmarkInfo? benchmarkInfo)
    {
        string bosString = MaybeGetBosString(sessionConfig, tokenizer);
        bool bosTokenFound = false;
        if (bosString.Length > 0 && text.StartsWith(bosString, StringComparison.Ordinal))
        {
            text = text[bosString.Length..];
            bosTokenFound = true;
        }
        int benchmarkPrefillTokenCount = 0;
        if (benchmarkInfo is not null)
        {
            benchmarkPrefillTokenCount = benchmarkInfo.GetBenchmarkParams().NumPrefillTokens;
            benchmarkInfo.TimeTextToTokenIdsStart();
        }
        var ids = tokenizer.TextToTokenIds(text);
        // With a benchmark, the benchmark's prefill token count sets the number of prefilled tokens (std::vector::resize).
        if (benchmarkPrefillTokenCount > 0) Array.Resize(ref ids, benchmarkPrefillTokenCount);
        else if (bosTokenFound) ids = [sessionConfig.StartTokenId, .. ids];
        benchmarkInfo?.TimeTextToTokenIdsEnd(ids.Length);
        return new InputText(ids);
    }

    /// <summary>Port of <c>ApplyPromptTemplates</c>: the BOS on the first turn, and the user prefix before the first chunk
    /// of a turn (kFirst) and the user suffix plus model prefix after each chunk of its last part (kLast). Non-text
    /// contents are copied through, with the prefix / suffix as their own text chunks. Without prompt templates in the
    /// session, only the BOS is added.</summary>
    internal static List<InputData> ApplyPromptTemplates(IReadOnlyList<InputData> contents, ContentType contentType, SessionConfig sessionConfig,
        Tokenizer.Tokenizer tokenizer, bool isFirstTurn)
    {
        string bosString = MaybeGetBosString(sessionConfig, tokenizer);
        var templatedContents = new List<InputData>();
        if (!sessionConfig.ApplyPromptTemplateInSession)
        {
            if (contentType != ContentType.NA) throw RetCheckFailure("content_type == ContentType::kNA");
            if (isFirstTurn && bosString.Length > 0) templatedContents.Add(new InputText(bosString));
            foreach (var content in contents) templatedContents.Add(content.CreateCopy());
            return templatedContents;
        }
        if (contentType == ContentType.NA) throw RetCheckFailure("content_type != ContentType::kNA");
        if (isFirstTurn && bosString.Length > 0) templatedContents.Add(new InputText(bosString));
        if (isFirstTurn && contentType != ContentType.First) throw RetCheckFailure("content_type == ContentType::kFirst");
        string turnPrefix = sessionConfig.PromptTemplates?.User?.Prefix ?? "";
        string turnSuffix = (sessionConfig.PromptTemplates?.User?.Suffix ?? "") + (sessionConfig.PromptTemplates?.Model?.Prefix ?? "");
        for (int i = 0; i < contents.Count; i++)
        {
            var content = contents[i];
            bool isFirstChunk = i == 0;
            if (content is InputText inputText)
            {
                string rawText = inputText.GetRawTextString();
                // The input must not start with the BOS string (the tokenizer treats it differently from other text); with
                // no BOS token there is nothing to check.
                if (bosString.Length > 0 && rawText.StartsWith(bosString, StringComparison.Ordinal))
                    throw LiteRtLmException.InvalidArgument("Input contains bos control token. Control token should not be included in the input.");
                string templatedText = isFirstChunk && contentType == ContentType.First ? turnPrefix + rawText
                    : contentType == ContentType.Last ? rawText + turnSuffix
                    : rawText;
                if (templatedText.Length > 0) templatedContents.Add(new InputText(templatedText));
            }
            else
            {
                if (isFirstChunk && contentType == ContentType.First && turnPrefix.Length > 0) templatedContents.Add(new InputText(turnPrefix));
                templatedContents.Add(content.CreateCopy());
                if (contentType == ContentType.Last && turnSuffix.Length > 0) templatedContents.Add(new InputText(turnSuffix));
            }
        }
        return templatedContents;
    }

    /// <summary>Port of <c>PreprocessContents</c>: raw texts become token ids (empty texts are dropped); images and audio
    /// must already be preprocessed tensors. With a benchmark, only the last non-empty raw text is resized to
    /// num_prefill_tokens and timed.</summary>
    internal static List<InputData> PreprocessContents(IReadOnlyList<InputData> contents, SessionConfig sessionConfig, Tokenizer.Tokenizer tokenizer,
        BenchmarkInfo? benchmarkInfo)
    {
        // When benchmarking multimodal inputs, ApplyPromptTemplates splits the turn into several InputText chunks around
        // the image / audio (BOS, user turn prefix, prompt + turn suffix): only the last non-empty raw InputText chunk is
        // resized to num_prefill_tokens and timed by TimeTextToTokenIds.
        int lastTextIndex = -1;
        if (benchmarkInfo is not null)
            for (int i = contents.Count - 1; i >= 0; i--)
                if (contents[i] is InputText { IsTensorBuffer: false } t && t.GetRawTextString().Length > 0)
                {
                    lastTextIndex = i;
                    break;
                }
        var preprocessedContents = new List<InputData>();
        for (int i = 0; i < contents.Count; i++)
        {
            switch (contents[i])
            {
                case InputText text when text.IsTensorBuffer:
                    preprocessedContents.Add(text.CreateCopy());
                    break;
                case InputText text:
                {
                    string templatedText = text.GetRawTextString();
                    // Empty input texts are skipped in the preprocessed contents.
                    if (templatedText.Length == 0) continue;
                    preprocessedContents.Add(StringToProcessedInputText(templatedText, sessionConfig, tokenizer,
                        i == lastTextIndex ? benchmarkInfo : null));
                    break;
                }
                case InputImage image:
                    if (!image.IsTensorBuffer && !image.IsTensorBufferMap)
                        throw LiteRtLmException.Internal("Image must be preprocessed before being used in SessionAdvanced.");
                    preprocessedContents.Add(image.CreateCopy());
                    break;
                case InputImageEnd:
                    preprocessedContents.Add(new InputImageEnd());
                    break;
                case InputAudio audio:
                    if (!audio.IsTensorBuffer && !audio.IsAudioEmbeddings)
                        throw LiteRtLmException.Internal("Audio must be preprocessed before being used in SessionAdvanced.");
                    preprocessedContents.Add(audio.CreateCopy());
                    break;
                case InputAudioEnd:
                    preprocessedContents.Add(new InputAudioEnd());
                    break;
                default:
                    throw LiteRtLmException.Internal("Unsupported input type in preprocessed_contents.");
            }
        }
        return preprocessedContents;
    }

    /// <summary>Port of <c>CalculateInputDataTokens</c>: the number of tokens the contents take in the model: text tokens,
    /// vision tokens per image (by patch count for ViT encoders), audio tokens per audio (streaming encoders count full
    /// chunks, or every frame when an audio end follows), and one per image / audio end.</summary>
    public static int CalculateInputDataTokens(IReadOnlyList<InputData> contents, Engine engine) =>
        CalculateInputDataTokens(contents, () => engine.Tokenizer, engine.GetVisionExecutorProperties, engine.GetAudioExecutorProperties);

    /// <summary>CalculateInputDataTokens over the engine's GetTokenizer, GetVisionExecutorProperties and
    /// GetAudioExecutorProperties (each called only when needed, the properties at most once).</summary>
    internal static int CalculateInputDataTokens(IReadOnlyList<InputData> contents, Func<Tokenizer.Tokenizer> getTokenizer,
        Func<VisionExecutorProperties> getVisionExecutorProperties, Func<AudioExecutorProperties> getAudioExecutorProperties)
    {
        int totalTokens = 0;
        VisionExecutorProperties? visionProps = null;
        AudioExecutorProperties? audioProps = null;
        for (int i = 0; i < contents.Count; i++)
        {
            switch (contents[i])
            {
                case InputText text:
                    totalTokens += text.IsTensorBuffer ? text.GetPreprocessedTextTensor().Length : getTokenizer().TextToTokenIds(text.GetRawTextString()).Length;
                    break;
                case InputImage image:
                    visionProps ??= getVisionExecutorProperties();
                    totalTokens += CalculateImageTokens(image, visionProps);
                    break;
                case InputAudio audio:
                    audioProps ??= getAudioExecutorProperties();
                    bool isFlush = i + 1 < contents.Count && contents[i + 1] is InputAudioEnd;
                    totalTokens += CalculateAudioTokens(audio, audioProps, isFlush);
                    break;
                case InputImageEnd:
                case InputAudioEnd:
                    totalTokens += 1;
                    break;
            }
        }
        return totalTokens;
    }

    /// <summary>Port of <c>CalculateImageTokens</c>.</summary>
    private static int CalculateImageTokens(InputImage image, VisionExecutorProperties props)
    {
        int tokenLength = props.NumTokensPerImage;
        if (props.PatchNumShrinkFactor is int shrink && image.IsTensorBufferMap && image.TensorMap!.TryGetValue("positions_xy", out var positions))
        {
            var dims = positions.TensorType.Layout.Dimensions;
            if (dims.Length >= 2)
            {
                int numPatches = dims[1];
                if (shrink <= 0) throw LiteRtLmException.InvalidArgument("vision_properties.patch_num_shrink_factor must be strictly positive.");
                tokenLength = (numPatches + shrink - 1) / shrink;
            }
        }
        return tokenLength;
    }

    /// <summary>Port of <c>CalculateStreamingAudioTokens</c>.</summary>
    private static int CalculateStreamingAudioTokens(int inputSequenceLength, AudioExecutorProperties props, bool isFlush)
    {
        int windowSize = props.StreamingChunkSize, overlapSize = props.StreamingChunkOverlapSize, stride = windowSize - overlapSize;
        int shrink = props.AudioShrinkFactor;
        if (stride <= 0 || windowSize <= overlapSize) throw LiteRtLmException.InvalidArgument("Invalid audio streaming chunk/overlap size.");
        int chunkOutputTokens = stride / shrink;
        if (!isFlush)
        {
            if (inputSequenceLength >= windowSize)
            {
                int numFullChunks = (inputSequenceLength - overlapSize) / stride;
                return numFullChunks * chunkOutputTokens;
            }
            return 0;
        }
        if (inputSequenceLength > overlapSize)
        {
            int numChunks = (inputSequenceLength - overlapSize + stride - 1) / stride;
            int lastChunkLen = Math.Min(windowSize, inputSequenceLength - (numChunks - 1) * stride);
            int lastChunkTokens = Math.Min(chunkOutputTokens, (lastChunkLen + shrink - 1) / shrink);
            return (numChunks - 1) * chunkOutputTokens + lastChunkTokens;
        }
        return 0;
    }

    /// <summary>Port of <c>CalculateAudioTokens</c>.</summary>
    private static int CalculateAudioTokens(InputAudio audio, AudioExecutorProperties props, bool isFlush)
    {
        var dims = audio.GetPreprocessedAudioTensor().TensorType.Layout.Dimensions;
        int inputSequenceLength = dims.Length >= 2 ? dims[^2] : 0;
        if (inputSequenceLength <= 0) throw LiteRtLmException.InvalidArgument("Invalid or empty audio sequence length in TensorBuffer.");
        int shrink = props.AudioShrinkFactor;
        if (shrink <= 0) throw LiteRtLmException.InvalidArgument("audio_properties.audio_shrink_factor must be strictly positive.");
        if (props.IsStreamingModel) return CalculateStreamingAudioTokens(inputSequenceLength, props, isFlush);
        return (inputSequenceLength + shrink - 1) / shrink;
    }
}
