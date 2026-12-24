// Port of runtime/util/litert_lm_loader.{h,cc}: reads the header of a .litertlm file and maps its sections on demand,
// keyed by data type and model type (BufferKey).
// Port notes: a section buffer is a ReadOnlyMemory<byte> over the mapping (upstream's BufferRef), so a section can be
// viewed only if it is under 2 GiB (TFLite models are loaded by file range instead, see ModelResourcesLitertLm). The
// mutex is a plain lock. Logging (ABSL_LOG / VLOG) is dropped.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Schema;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>BufferKey</c>: the data type of a section and, for TFLite models / weights / tokenizers, its
/// lower-case model type wire string, or for GenericBinaryData its name.</summary>
public readonly record struct BufferKey
{
    public AnySectionDataType DataType { get; }
    public string? ModelType { get; }

    /// <summary>A key without model type.</summary>
    public BufferKey(AnySectionDataType type)
    {
        DataType = type;
        ModelType = null;
    }

    /// <summary>A string-keyed TFLiteModel, TFLiteWeights, SP_Tokenizer, HF_Tokenizer_Zlib or GenericBinaryData key.</summary>
    public BufferKey(AnySectionDataType type, string modelTypeStr)
    {
        DataType = type;
        ModelType = type == AnySectionDataType.GenericBinaryData
            ? (modelTypeStr.Length == 0 ? null : modelTypeStr)
            : modelTypeStr.ToLowerInvariant();
    }

    /// <summary>A key of the LLM model type enum.</summary>
    public BufferKey(AnySectionDataType type, LlmModelType modelType)
        : this(type, ModelResources.TfLiteModelTypeToWireString(modelType)) { }

    public override string ToString() => DataType.ToName() + (ModelType is null ? "" : $" ({ModelType})");
}

/// <summary>Port of <c>TfLiteSectionHint</c>.</summary>
public sealed record TfLiteSectionHint(string? BackendConstraint = null, string? PreferActivationType = null);

/// <summary>Port of <c>LitertLmLoader</c>.</summary>
public sealed class LitertLmLoader : IDisposable
{
    /// <summary>Port of <c>kLitertLmHeaderMaxSize</c>.</summary>
    public const long LitertLmHeaderMaxSize = 16 * 1024;

    // The model source: a ScopedFile (sections mapped one by one) or a memory-mapped model file.
    private readonly ScopedFile? _scopedSource;
    private readonly MemoryMappedFile? _mappedSource;
    // A descriptor for the same file as a memory-mapped source (GetScopedFile), or null.
    private readonly ScopedFile? _scopedFile;
    private readonly bool _ownsSources;

    private readonly Dictionary<BufferKey, (ulong Begin, ulong End)> _sectionLocations = new();
    private readonly Dictionary<BufferKey, TfLiteSectionHint> _sectionHints = new();
    private readonly object _sectionBuffersMutex = new();
    private readonly Dictionary<BufferKey, MemoryMappedFile> _sectionMappedFiles = new();
    private readonly Dictionary<BufferKey, ReadOnlyMemory<byte>> _sectionBuffers = new();

    /// <summary>The header version (<c>header_.major_version</c> etc.).</summary>
    public (uint Major, uint Minor, uint Patch) Version { get; private set; }

    private LitertLmLoader(ScopedFile? scoped, MemoryMappedFile? mapped, ScopedFile? scopedFile, bool ownsSources)
    {
        _scopedSource = scoped;
        _mappedSource = mapped;
        _scopedFile = scopedFile;
        _ownsSources = ownsSources;
    }

    /// <summary>Port of <c>LitertLmLoader::Create(ScopedFile)</c>: the loader owns the file.</summary>
    public static LitertLmLoader Create(ScopedFile modelFile) => Initialize(new LitertLmLoader(modelFile, null, null, ownsSources: true));

    /// <summary>Port of <c>LitertLmLoader::Create(std::shared_ptr&lt;MemoryMappedFile&gt;, std::shared_ptr&lt;ScopedFile&gt;)</c>:
    /// sections are served from the mapping; <paramref name="scopedFile"/> only backs <see cref="GetScopedFile"/>. The
    /// loader owns both.</summary>
    public static LitertLmLoader Create(MemoryMappedFile memoryMappedModelFile, ScopedFile? scopedFile = null) =>
        Initialize(new LitertLmLoader(null, memoryMappedModelFile, scopedFile, ownsSources: true));

    private static LitertLmLoader Initialize(LitertLmLoader loader)
    {
        try
        {
            loader.InitializeHeader();
            return loader;
        }
        catch
        {
            loader.Dispose();
            throw;
        }
    }

    private void InitializeHeader()
    {
        LitertlmHeader header;
        if (_mappedSource is not null)
        {
            long headerSize = Math.Min(LitertLmHeaderMaxSize, _mappedSource.Length);
            header = ReadHeader(_mappedSource.Span[..(int)headerSize]);
        }
        else
        {
            long fileSize = _scopedSource!.GetSize();
            long headerSize = Math.Min(LitertLmHeaderMaxSize, fileSize);
            using var headerMap = MemoryMappedFile.Create(_scopedSource, 0, headerSize);
            header = ReadHeader(headerMap.Span);
        }
        using (header)
        {
            Version = (header.MajorVersion, header.MinorVersion, header.PatchVersion);
            // Loop through the sections and record the section locations.
            foreach (var section in header.Sections)
            {
                var (bufferKey, sectionHint) = ExtractBufferKeyAndTfLiteSectionHint(section);
                _sectionHints[bufferKey] = sectionHint;
                if (section.BeginOffset > section.EndOffset)
                    throw LiteRtLmException.InvalidArgument(
                        $"Section {section.Index} has invalid offsets: begin_offset ({section.BeginOffset}) > end_offset ({section.EndOffset}).");
                _sectionLocations[bufferKey] = (section.BeginOffset, section.EndOffset);
            }
        }
    }

    internal static LitertlmHeader ReadHeader(ReadOnlySpan<byte> data)
    {
        try
        {
            return LitertlmHeader.Read(data);
        }
        catch (LitertlmException e)
        {
            throw new LiteRtLmException(e.Kind switch
            {
                LitertlmErrorKind.Unimplemented => StatusCode.Unimplemented,
                LitertlmErrorKind.Internal => StatusCode.Internal,
                _ => StatusCode.InvalidArgument,
            }, e.Message, e);
        }
    }

    /// <summary>Port of <c>IsValidTfLiteModelTypeWireString</c>: the wire string of a model type (other than
    /// UNSPECIFIED) of one of the capability metadata protos.</summary>
    internal static bool IsValidTfLiteModelTypeWireString(string modelTypeStr)
    {
        string upper = modelTypeStr.ToUpperInvariant();
        return Valid<LlmModelType>(upper) || Valid<EmbeddingMetadata.Types.TfLiteModelType>(upper) ||
            Valid<Text2SpeechMetadata.Types.TfLiteModelType>(upper) || Valid<Speech2TextMetadata.Types.TfLiteModelType>(upper) ||
            Valid<Text2ImageMetadata.Types.TfLiteModelType>(upper) || Valid<Any2AnyMetadata.Types.TfLiteModelType>(upper);

        static bool Valid<T>(string upper) where T : struct, Enum =>
            ModelResources.TryParseTfLiteModelType(upper, out T t) && Convert.ToInt32(t) != 0;
    }

    /// <summary>Port of <c>ExtractBufferKeyAndTfLiteSectionHint</c>.</summary>
    public static (BufferKey Key, TfLiteSectionHint Hint) ExtractBufferKeyAndTfLiteSectionHint(LitertlmSection section)
    {
        var bufferKey = new BufferKey(section.DataType);
        string? backendConstraint = null, preferActivationType = null;
        var items = section.Items;
        if (section.DataType is AnySectionDataType.TFLiteModel or AnySectionDataType.TFLiteWeights or AnySectionDataType.SpTokenizer
            or AnySectionDataType.HfTokenizerZlib)
        {
            bool foundModelType = false;
            string modelType = "";
            foreach (var (rawKey, rawValue) in items)
            {
                // Only string values are read.
                if (rawValue is not string value) continue;
                string key = rawKey.ToLowerInvariant();
                if (key == "model_type")
                {
                    foundModelType = true;
                    modelType = value;
                }
                else if (key == "backend_constraint") backendConstraint = value;
                else if (key == "prefer_activation_type") preferActivationType = value;
            }
            if (foundModelType)
            {
                if (!IsValidTfLiteModelTypeWireString(modelType)) throw LiteRtLmException.InvalidArgument($"Unknown model type: {modelType}");
                bufferKey = new BufferKey(section.DataType, modelType);
            }
            else if (section.DataType is AnySectionDataType.TFLiteModel or AnySectionDataType.TFLiteWeights)
            {
                // For backward compatibility, the default model type is used if model_type is not found.
                bufferKey = new BufferKey(section.DataType, "tf_lite_prefill_decode");
            }
        }
        else if (section.DataType == AnySectionDataType.GenericBinaryData)
        {
            if (items.TryGetValue("name", out var name) && name is string n) bufferKey = new BufferKey(section.DataType, n);
        }
        return (bufferKey, new TfLiteSectionHint(backendConstraint, preferActivationType));
    }

    private void MapSection(BufferKey bufferKey, ulong beginOffset, ulong endOffset)
    {
        ulong sectionSize = endOffset - beginOffset;
        if (sectionSize > int.MaxValue)
            throw LiteRtLmException.OutOfRange($"Section {bufferKey} ({sectionSize} bytes) is too large to be mapped as a buffer.");
        ReadOnlyMemory<byte> buffer;
        unsafe
        {
            if (_mappedSource is not null)
            {
                // The whole file is mapped: a section is the base pointer plus its begin offset.
                if (endOffset > (ulong)_mappedSource.Length)
                    throw LiteRtLmException.OutOfRange(
                        $"Section [{beginOffset}, {endOffset}) extends past the end of the mapped model file ({_mappedSource.Length} bytes).");
                buffer = new UnmanagedMemoryManager(_mappedSource.Data + beginOffset, (int)sectionSize).Memory;
            }
            else
            {
                // The section can begin at any offset of the file; its length is not 0.
                var mapped = MemoryMappedFile.Create(_scopedSource!, (long)beginOffset, (long)sectionSize);
                _sectionMappedFiles[bufferKey] = mapped;
                buffer = new UnmanagedMemoryManager(mapped.Data, (int)sectionSize).Memory;
            }
        }
        _sectionBuffers[bufferKey] = buffer;
    }

    /// <summary>Port of <c>GetScopedFile</c>.</summary>
    public ScopedFile GetScopedFile() => _scopedSource ?? _scopedFile ??
        throw LiteRtLmException.InvalidArgument("Model source is not a ScopedFile, cannot get ScopedFile.");

    /// <summary>Port of <c>GetSharedScopedFile</c> (the loader keeps owning the file).</summary>
    public ScopedFile GetSharedScopedFile() => GetScopedFile();

    /// <summary>Port of <c>HasSection</c>: the section is declared and has bytes.</summary>
    public bool HasSection(BufferKey bufferKey) =>
        _sectionLocations.TryGetValue(bufferKey, out var l) && l.End > l.Begin;

    /// <summary>Port of <c>HasTFLiteModel</c>.</summary>
    public bool HasTFLiteModel(LlmModelType modelType) => HasTFLiteModel(ModelResources.TfLiteModelTypeToWireString(modelType));

    public bool HasTFLiteModel(string modelTypeStr) => HasSection(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr));

    public bool HasTFLiteModel<T>(T modelType) where T : struct, Enum => HasTFLiteModel(ModelResources.TfLiteModelTypeToWireString(modelType));

    /// <summary>Port of <c>GetSectionBuffer</c>: the section, mapped on first use. NotFound when the file has no such
    /// section (or it is empty); the mapping error when it cannot be mapped.</summary>
    public ReadOnlyMemory<byte> GetSectionBuffer(BufferKey bufferKey)
    {
        lock (_sectionBuffersMutex)
        {
            if (_sectionBuffers.TryGetValue(bufferKey, out var buffer)) return buffer;
            if (!_sectionLocations.TryGetValue(bufferKey, out var location) || location.End <= location.Begin)
                throw LiteRtLmException.NotFound($"Section not found: {bufferKey}");
            MapSection(bufferKey, location.Begin, location.End);
            return _sectionBuffers[bufferKey];
        }
    }

    /// <summary>Port of <c>GetOptionalSectionBuffer</c>: every failure is null.</summary>
    private ReadOnlyMemory<byte>? GetOptionalSectionBuffer(BufferKey bufferKey)
    {
        try
        {
            return GetSectionBuffer(bufferKey);
        }
        catch (LiteRtLmException)
        {
            return null;
        }
    }

    /// <summary>Port of <c>GetSectionLocation</c>: the begin and end offsets of the section.</summary>
    public (ulong Begin, ulong End) GetSectionLocation(BufferKey bufferKey) =>
        _sectionLocations.TryGetValue(bufferKey, out var l) ? l : throw LiteRtLmException.NotFound("Section not found.");

    /// <summary>Port of <c>GetSentencePieceTokenizer</c>; the tokenizer of the prefill / decode model falls back to the
    /// section without model type.</summary>
    public ReadOnlyMemory<byte>? GetSentencePieceTokenizer(LlmModelType modelType = LlmModelType.TfLitePrefillDecode) =>
        GetSentencePieceTokenizer(ModelResources.TfLiteModelTypeToWireString(modelType));

    public ReadOnlyMemory<byte>? GetSentencePieceTokenizer(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        var buf = GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.SpTokenizer, key));
        if (buf is null && key == "tf_lite_prefill_decode") buf = GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.SpTokenizer));
        return buf;
    }

    /// <summary>Port of <c>GetHuggingFaceTokenizer</c>: the decompressed tokenizer JSON, or null.</summary>
    public byte[]? GetHuggingFaceTokenizer(LlmModelType modelType = LlmModelType.TfLitePrefillDecode) =>
        GetHuggingFaceTokenizer(ModelResources.TfLiteModelTypeToWireString(modelType));

    public byte[]? GetHuggingFaceTokenizer(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        var section = GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.HfTokenizerZlib, key));
        if (section is null && key == "tf_lite_prefill_decode") section = GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.HfTokenizerZlib));
        if (section is null) return null;
        try
        {
            return LitertlmReader.DecompressData(section.Value.Span);
        }
        catch (LitertlmException)
        {
            // "Failed to decompress HuggingFace tokenizer data".
            return null;
        }
    }

    /// <summary>Port of <c>GetTFLiteModel</c>: the section, or an empty buffer when it is missing or cannot be mapped.</summary>
    public ReadOnlyMemory<byte> GetTFLiteModel(LlmModelType modelType) => GetTFLiteModel(ModelResources.TfLiteModelTypeToWireString(modelType));

    public ReadOnlyMemory<byte> GetTFLiteModel(string modelTypeStr) =>
        GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr)) ?? ReadOnlyMemory<byte>.Empty;

    public ReadOnlyMemory<byte> GetTFLiteModel<T>(T modelType) where T : struct, Enum => GetTFLiteModel(ModelResources.TfLiteModelTypeToWireString(modelType));

    /// <summary>Port of <c>GetTFLiteWeights</c>.</summary>
    public ReadOnlyMemory<byte> GetTFLiteWeights(LlmModelType modelType) => GetTFLiteWeights(ModelResources.TfLiteModelTypeToWireString(modelType));

    public ReadOnlyMemory<byte> GetTFLiteWeights(string modelTypeStr) =>
        GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.TFLiteWeights, modelTypeStr)) ?? ReadOnlyMemory<byte>.Empty;

    /// <summary>Port of <c>GetTFLiteModelBackendConstraint</c>.</summary>
    public string? GetTFLiteModelBackendConstraint(LlmModelType modelType) =>
        GetTFLiteModelBackendConstraint(ModelResources.TfLiteModelTypeToWireString(modelType));

    public string? GetTFLiteModelBackendConstraint(string modelTypeStr) =>
        _sectionHints.TryGetValue(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr), out var h) ? h.BackendConstraint : null;

    /// <summary>Port of <c>GetTFLiteModelPreferActivationType</c>.</summary>
    public string? GetTFLiteModelPreferActivationType(LlmModelType modelType) =>
        GetTFLiteModelPreferActivationType(ModelResources.TfLiteModelTypeToWireString(modelType));

    public string? GetTFLiteModelPreferActivationType(string modelTypeStr) =>
        _sectionHints.TryGetValue(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr), out var h) ? h.PreferActivationType : null;

    /// <summary>Port of <c>HasLlmMetadata</c>.</summary>
    public bool HasLlmMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.LlmMetadataProto)) is not null;

    /// <summary>Port of <c>GetLlmMetadata</c>; requires <see cref="HasLlmMetadata"/>.</summary>
    public ReadOnlyMemory<byte> GetLlmMetadata() => GetSectionBuffer(new BufferKey(AnySectionDataType.LlmMetadataProto));

    public ReadOnlyMemory<byte>? GetExecutorMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.ExecutorMetadataProto));

    public ReadOnlyMemory<byte>? GetEmbeddingMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.EmbeddingMetadataProto));

    public ReadOnlyMemory<byte>? GetText2SpeechMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.Text2SpeechMetadataProto));

    public ReadOnlyMemory<byte>? GetSpeech2TextMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.Speech2TextMetadataProto));

    public ReadOnlyMemory<byte>? GetText2ImageMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.Text2ImageMetadataProto));

    public ReadOnlyMemory<byte>? GetAny2AnyMetadata() => GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.Any2AnyMetadataProto));

    /// <summary>Port of <c>GetGenericBinaryData</c>.</summary>
    public ReadOnlyMemory<byte>? GetGenericBinaryData(string name) =>
        GetOptionalSectionBuffer(new BufferKey(AnySectionDataType.GenericBinaryData, name));

    /// <summary>Port of <c>GetGenericBinaryDataNames</c>.</summary>
    public IReadOnlyList<string> GetGenericBinaryDataNames() =>
        [.. _sectionLocations.Keys.Where(k => k.DataType == AnySectionDataType.GenericBinaryData && k.ModelType is not null).Select(k => k.ModelType!)];

    public void Dispose()
    {
        lock (_sectionBuffersMutex)
        {
            foreach (var m in _sectionMappedFiles.Values) m.Dispose();
            _sectionMappedFiles.Clear();
            _sectionBuffers.Clear();
        }
        if (_ownsSources)
        {
            _scopedSource?.Dispose();
            _mappedSource?.Dispose();
            _scopedFile?.Dispose();
        }
    }
}
