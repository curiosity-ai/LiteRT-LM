// Port of runtime/components/model_resources_litert_lm.{h,cc}: the ModelResources of a .litertlm file, over a
// LitertLmLoader.
// Port notes: file-backed loading memory-maps the model's file range (Model.CreateFromFile(path, offset, size)), which
// needs a ScopedFile with a path; buffer-backed loading copies the mapped section into the model (the LiteRT port's
// CreateFromBuffer copies). The Windows CRT descriptor fallback does not apply.
using Litert.Lm.Proto;
using LiteRT.LM.Schema;
using LiteRT.LM.Tokenizer;
using LiteRT.LM.Util;
using Model = LiteRT.Model;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>ModelResourcesLitertLm</c>.</summary>
public sealed class ModelResourcesLitertLm : ModelResources
{
    private readonly LitertLmLoader _loader;
    private readonly bool _enableFileBackedModelLoading;
    private readonly object _lock = new();
    private readonly Dictionary<string, Model> _modelMap = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Tokenizer.Tokenizer> _tokenizerMap = new(StringComparer.Ordinal);
    private LlmMetadata? _llmMetadata;
    private ExecutorMetadata? _executorMetadata;
    private EmbeddingMetadata? _embeddingMetadata;
    private Text2SpeechMetadata? _text2SpeechMetadata;
    private Speech2TextMetadata? _speech2TextMetadata;
    private Text2ImageMetadata? _text2ImageMetadata;
    private Any2AnyMetadata? _any2AnyMetadata;

    private ModelResourcesLitertLm(LitertLmLoader loader, bool enableFileBackedModelLoading)
    {
        _loader = loader;
        _enableFileBackedModelLoading = enableFileBackedModelLoading;
    }

    /// <summary>Port of <c>ModelResourcesLitertLm::Create</c>: the resources own the loader.</summary>
    public static ModelResourcesLitertLm Create(LitertLmLoader litertLmLoader, bool enableFileBackedModelLoading = false) =>
        new(litertLmLoader, enableFileBackedModelLoading);

    /// <summary>The loader (upstream's <c>litert_lm_loader_</c>).</summary>
    public LitertLmLoader Loader => _loader;

    public override bool HasTFLiteModel(LlmModelType modelType) => HasTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override bool HasTFLiteModel(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        lock (_lock)
            return _modelMap.ContainsKey(key) || _loader.HasTFLiteModel(key);
    }

    public override Model GetTFLiteModel(LlmModelType modelType) => GetTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override Model GetTFLiteModel(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        lock (_lock)
        {
            if (_modelMap.TryGetValue(key, out var cached)) return cached;
            if (!_loader.HasTFLiteModel(key)) throw LiteRtLmException.NotFound($"{key} not found in the model.");
            if (_enableFileBackedModelLoading && TryGetScopedFile() is { } file)
            {
                var (begin, end) = _loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteModel, key));
                var fromSection = CreateModelFromFileSection(file, begin, end);
                _modelMap[key] = fromSection;
                return fromSection;
            }
            var bufferRef = GetTFLiteModelSectionBuffer(key);
            var model = CreateLiteRtModelFromBuffer(bufferRef.Span);
            _modelMap[key] = model;
            return model;
        }
    }

    /// <summary>Port of <c>CreateModelFromFileSection</c>.</summary>
    private static Model CreateModelFromFileSection(ScopedFile modelFile, ulong beginOffset, ulong endOffset)
    {
        if (endOffset <= beginOffset) throw LiteRtLmException.InvalidArgument($"Invalid LiteRT-LM section range: [{beginOffset}, {endOffset})");
        if ((long)endOffset > modelFile.GetSize())
            throw LiteRtLmException.Internal($"Failed to load model from fd: the section [{beginOffset}, {endOffset}) extends past the end of the file.");
        return CreateLiteRtModelFromFile(modelFile.Path, (long)beginOffset, (long)(endOffset - beginOffset));
    }

    private ScopedFile? TryGetScopedFile()
    {
        try
        {
            return _loader.GetScopedFile();
        }
        catch (LiteRtLmException)
        {
            return null;
        }
    }

    public override string? GetTFLiteModelBackendConstraint(LlmModelType modelType) =>
        GetTFLiteModelBackendConstraint(TfLiteModelTypeToWireString(modelType));

    public override string? GetTFLiteModelBackendConstraint(string modelTypeStr) => _loader.GetTFLiteModelBackendConstraint(modelTypeStr);

    public override string? GetTFLiteModelPreferActivationType(LlmModelType modelType) =>
        GetTFLiteModelPreferActivationType(TfLiteModelTypeToWireString(modelType));

    public override string? GetTFLiteModelPreferActivationType(string modelTypeStr) => _loader.GetTFLiteModelPreferActivationType(modelTypeStr);

    public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) => GetTFLiteModelBuffer(TfLiteModelTypeToWireString(modelType));

    public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(string modelTypeStr) => GetTFLiteModelSectionBuffer(modelTypeStr.ToLowerInvariant());

    /// <summary>Port of <c>GetTFLiteModelSectionBuffer</c>: a section that exists in the header but fails to map is a
    /// broken model file, not a missing section, so the error is propagated.</summary>
    private ReadOnlyMemory<byte> GetTFLiteModelSectionBuffer(string key)
    {
        if (!_loader.HasTFLiteModel(key)) throw LiteRtLmException.NotFound($"{key} not found in the model.");
        var bufferRef = _loader.GetSectionBuffer(new BufferKey(AnySectionDataType.TFLiteModel, key));
        if (bufferRef.Length == 0) throw LiteRtLmException.NotFound($"{key} not found in the model.");
        return bufferRef;
    }

    public override Tokenizer.Tokenizer GetTokenizer() => GetTokenizer(LlmModelType.TfLitePrefillDecode);

    public override Tokenizer.Tokenizer GetTokenizer(LlmModelType modelType) => GetTokenizer(TfLiteModelTypeToWireString(modelType));

    public override Tokenizer.Tokenizer GetTokenizer(string modelTypeStr)
    {
        if (_loader.GetSentencePieceTokenizer(modelTypeStr) is { } spTokenizer) return SentencePieceTokenizer.CreateFromBuffer(spTokenizer.Span);
        if (_loader.GetHuggingFaceTokenizer(modelTypeStr) is { } hfTokenizer)
            return HuggingFaceTokenizer.CreateFromJson(System.Text.Encoding.UTF8.GetString(hfTokenizer));
        throw LiteRtLmException.NotFound($"No tokenizer found in the model for model type: {modelTypeStr}");
    }

    public override Tokenizer.Tokenizer GetOrCreateTokenizer(LlmModelType modelType) => GetOrCreateTokenizer(TfLiteModelTypeToWireString(modelType));

    public override Tokenizer.Tokenizer GetOrCreateTokenizer(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        lock (_lock)
        {
            if (_tokenizerMap.TryGetValue(key, out var t)) return t;
            var tokenizer = GetTokenizer(key);
            _tokenizerMap[key] = tokenizer;
            return tokenizer;
        }
    }

    public override LlmMetadata GetLlmMetadata()
    {
        lock (_lock)
        {
            if (_llmMetadata is null)
            {
                // Non-LLM containers (e.g. TTS, ASR) carry no LlmMetadata section.
                if (!_loader.HasLlmMetadata()) throw LiteRtLmException.NotFound("LlmMetadata not found in the model file.");
                _llmMetadata = Parse(LlmMetadata.Parser, _loader.GetLlmMetadata(), "Failed to parse LlmMetadata");
            }
            return _llmMetadata;
        }
    }

    public override ExecutorMetadata GetExecutorMetadata()
    {
        lock (_lock)
            return _executorMetadata ??= Parse(ExecutorMetadata.Parser,
                _loader.GetExecutorMetadata() ?? throw LiteRtLmException.NotFound("ExecutorMetadata not found in the model file."),
                "Failed to parse ExecutorMetadata");
    }

    public override EmbeddingMetadata GetEmbeddingMetadata()
    {
        lock (_lock)
            return _embeddingMetadata ??= Parse(EmbeddingMetadata.Parser,
                _loader.GetEmbeddingMetadata() ?? throw LiteRtLmException.NotFound("No EmbeddingMetadata found in the model."),
                "Failed to parse EmbeddingMetadata");
    }

    public override Text2SpeechMetadata GetText2SpeechMetadata()
    {
        lock (_lock)
            return _text2SpeechMetadata ??= Parse(Text2SpeechMetadata.Parser,
                _loader.GetText2SpeechMetadata() ?? throw LiteRtLmException.NotFound("No Text2SpeechMetadata found in the model."),
                "Failed to parse Text2SpeechMetadata");
    }

    public override Speech2TextMetadata GetSpeech2TextMetadata()
    {
        lock (_lock)
            return _speech2TextMetadata ??= Parse(Speech2TextMetadata.Parser,
                _loader.GetSpeech2TextMetadata() ?? throw LiteRtLmException.NotFound("No Speech2TextMetadata found in the model."),
                "Failed to parse Speech2TextMetadata");
    }

    public override Text2ImageMetadata GetText2ImageMetadata()
    {
        lock (_lock)
            return _text2ImageMetadata ??= Parse(Text2ImageMetadata.Parser,
                _loader.GetText2ImageMetadata() ?? throw LiteRtLmException.NotFound("No Text2ImageMetadata found in the model."),
                "Failed to parse Text2ImageMetadata");
    }

    public override Any2AnyMetadata GetAny2AnyMetadata()
    {
        lock (_lock)
            return _any2AnyMetadata ??= Parse(Any2AnyMetadata.Parser,
                _loader.GetAny2AnyMetadata() ?? throw LiteRtLmException.NotFound("No Any2AnyMetadata found in the model."),
                "Failed to parse Any2AnyMetadata");
    }

    private static T Parse<T>(Google.Protobuf.MessageParser<T> parser, ReadOnlyMemory<byte> buffer, string error)
        where T : Google.Protobuf.IMessage<T>
    {
        try
        {
            return parser.ParseFrom(buffer.Span);
        }
        catch (Google.Protobuf.InvalidProtocolBufferException)
        {
            throw LiteRtLmException.Internal(error);
        }
    }

    public override ReadOnlyMemory<byte> GetGenericBinaryDataBuffer(string name) =>
        _loader.GetGenericBinaryData(name) is { Length: > 0 } b ? b : throw LiteRtLmException.NotFound("GenericBinaryData section not found in the model.");

    public override IReadOnlyList<string> GetGenericBinaryDataNames() => _loader.GetGenericBinaryDataNames();

    public override ScopedFile GetScopedFile() => _loader.GetScopedFile();

    public override (long Begin, long End) GetWeightsSectionOffset(LlmModelType modelType) => GetWeightsSectionOffset(TfLiteModelTypeToWireString(modelType));

    public override (long Begin, long End) GetWeightsSectionOffset(string modelTypeStr)
    {
        var (begin, end) = _loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteWeights, modelTypeStr));
        return ((long)begin, (long)end);
    }

    public override FileRegion GetTFLiteModelSectionFileRegion(LlmModelType modelType) =>
        GetTFLiteModelSectionFileRegion(TfLiteModelTypeToWireString(modelType));

    public override FileRegion GetTFLiteModelSectionFileRegion(string modelTypeStr)
    {
        var (begin, end) = _loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr));
        return new FileRegion((long)begin, (long)(end - begin));
    }

    protected override void Dispose(bool disposing)
    {
        lock (_lock)
        {
            foreach (var m in _modelMap.Values) m.Dispose();
            _modelMap.Clear();
        }
        _loader.Dispose();
    }
}
