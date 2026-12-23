// Port of runtime/components/model_resources.{h,cc}: the interface to the resources of a model file (its TFLite models
// by model type, tokenizer and metadata), the model type wire strings and the LiteRT model loaders.
// Port notes: absl::StatusOr results become return values and LiteRtLmException errors. A TfLiteModelTypeT template
// overload is a generic method constrained to an enum (the LLM overload, which is not generic, wins for
// LlmMetadata.Types.TfLiteModelType). ModelResources owns the models it returns and disposes them.
using System.Collections.Concurrent;
using System.Reflection;
using Google.Protobuf.Reflection;
using Litert.Lm.Proto;
using LiteRT.LM.Util;
using Model = LiteRT.Model;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>FileRegion</c>: a byte range of the model file.</summary>
public readonly record struct FileRegion(long Offset, long Size);

/// <summary>Port of <c>ModelResources</c>.</summary>
public abstract class ModelResources : IDisposable
{
    /// <summary>Port of <c>kModelWeightGroupName</c>.</summary>
    public const string ModelWeightGroupName = "tflite_weights";

    /// <summary>Port of <c>kWeightGroupModelTypeSeparator</c>.</summary>
    public const string WeightGroupModelTypeSeparator = ":";

    // ---------------------------------------------------------------- model type wire strings

    private static readonly ConcurrentDictionary<Type, (Dictionary<int, string> ByValue, Dictionary<string, int> ByName)> EnumNames = new();

    private static (Dictionary<int, string> ByValue, Dictionary<string, int> ByName) NamesOf(Type enumType) =>
        EnumNames.GetOrAdd(enumType, static t =>
        {
            var byValue = new Dictionary<int, string>();
            var byName = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var f in t.GetFields(BindingFlags.Public | BindingFlags.Static))
            {
                string name = f.GetCustomAttribute<OriginalNameAttribute>()?.Name ?? f.Name;
                int value = Convert.ToInt32(f.GetValue(null));
                byValue.TryAdd(value, name);
                byName[name] = value;
            }
            return (byValue, byName);
        });

    /// <summary>The proto enum name of <paramref name="value"/> (<c>TfLiteModelType_Name</c>), or "" for a value the enum
    /// does not define.</summary>
    public static string TfLiteModelTypeName<T>(T value) where T : struct, Enum =>
        NamesOf(typeof(T)).ByValue.TryGetValue(Convert.ToInt32(value), out var n) ? n : "";

    /// <summary>Port of <c>TfLiteModelType_Parse</c>: the value named <paramref name="name"/> (exact proto name).</summary>
    public static bool TryParseTfLiteModelType<T>(string name, out T value) where T : struct, Enum
    {
        if (NamesOf(typeof(T)).ByName.TryGetValue(name, out int v))
        {
            value = (T)Enum.ToObject(typeof(T), v);
            return true;
        }
        value = default;
        return false;
    }

    /// <summary>Port of the <c>TfLiteModelTypeToWireString</c> overloads: the lower-case enum name (e.g.
    /// "tf_lite_prefill_decode").</summary>
    public static string TfLiteModelTypeToWireString<T>(T modelType) where T : struct, Enum =>
        TfLiteModelTypeName(modelType).ToLowerInvariant();

    /// <summary>Port of <c>ParseLlmTfLiteModelType</c>: the LLM model type of a wire string, case-insensitively.</summary>
    public static LlmModelType ParseLlmTfLiteModelType(string modelTypeStr) =>
        TryParseTfLiteModelType(modelTypeStr.ToUpperInvariant(), out LlmModelType t)
            ? t
            : throw LiteRtLmException.InvalidArgument($"Unknown model type: {modelTypeStr}");

    private static bool TryParseLlm(string modelTypeStr, out LlmModelType t) =>
        TryParseTfLiteModelType(modelTypeStr.ToUpperInvariant(), out t);

    /// <summary>Port of <c>CreateLiteRtModelFromBuffer</c>. Port note: the LiteRT port copies the buffer into aligned
    /// native memory.</summary>
    public static Model CreateLiteRtModelFromBuffer(ReadOnlySpan<byte> buffer)
    {
        try
        {
            return Model.CreateFromBuffer(buffer);
        }
        catch (Exception e) when (e is not LiteRtLmException)
        {
            throw LiteRtLmException.Internal($"Failed to load model from buffer: {e.Message}");
        }
    }

    /// <summary>Port of <c>CreateLiteRtModelFromFd</c>: the model in [offset, offset + size) of the file, memory-mapped.
    /// Port note: the LiteRT port maps the range by path.</summary>
    public static Model CreateLiteRtModelFromFile(string path, long offset, long size)
    {
        try
        {
            return Model.CreateFromFile(path, offset, size);
        }
        catch (Exception e) when (e is not LiteRtLmException)
        {
            throw LiteRtLmException.Internal($"Failed to load model from fd: {e.Message}");
        }
    }

    // ---------------------------------------------------------------- HasTFLiteModel

    /// <summary>Whether the resources hold a TFLite model of <paramref name="modelType"/>.</summary>
    public virtual bool HasTFLiteModel(LlmModelType modelType) => false;

    /// <summary>Whether the resources hold a TFLite model of the model type wire string.</summary>
    public virtual bool HasTFLiteModel(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t) && HasTFLiteModel(t);

    /// <summary>The capability-scoped overload.</summary>
    public bool HasTFLiteModel<T>(T modelType) where T : struct, Enum => HasTFLiteModel(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- GetTFLiteModel

    /// <summary>The model of <paramref name="modelType"/>, created (memory-mapped) on first use.</summary>
    public virtual Model GetTFLiteModel(LlmModelType modelType) => throw LiteRtLmException.Unimplemented("GetTFLiteModel is not implemented.");

    /// <summary>The model of the model type wire string.</summary>
    public virtual Model GetTFLiteModel(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetTFLiteModel(t)
        : throw LiteRtLmException.Unimplemented("GetTFLiteModel(absl::string_view) is not implemented.");

    /// <summary>The capability-scoped overload.</summary>
    public Model GetTFLiteModel<T>(T modelType) where T : struct, Enum => GetTFLiteModel(TfLiteModelTypeToWireString(modelType));

    /// <summary>Port note: <c>GetTFLiteModel(...).value_or(nullptr)</c> after <c>HasTFLiteModel</c>, which the
    /// executors use for optional models.</summary>
    public Model? TryGetTFLiteModel(string modelTypeStr) => HasTFLiteModel(modelTypeStr) ? GetTFLiteModel(modelTypeStr) : null;

    // ---------------------------------------------------------------- GetTFLiteModelBuffer

    /// <summary>The TFLite model bytes, valid until the resources are disposed.</summary>
    public virtual ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented("GetTFLiteModelBuffer is not implemented.");

    public virtual ReadOnlyMemory<byte> GetTFLiteModelBuffer(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetTFLiteModelBuffer(t)
        : throw LiteRtLmException.Unimplemented("GetTFLiteModelBuffer(absl::string_view) is not implemented.");

    public ReadOnlyMemory<byte> GetTFLiteModelBuffer<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelBuffer(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- files and sections

    /// <summary>The model file (for the external weights, which are not mapped).</summary>
    public virtual ScopedFile GetScopedFile() => throw LiteRtLmException.Unimplemented("GetScopedFile is not implemented.");

    /// <summary>The begin and end offsets of the weights section of <paramref name="modelType"/>.</summary>
    public virtual (long Begin, long End) GetWeightsSectionOffset(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented("GetWeightsSectionOffset is not implemented.");

    public virtual (long Begin, long End) GetWeightsSectionOffset(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetWeightsSectionOffset(t)
        : throw LiteRtLmException.Unimplemented("GetWeightsSectionOffset(absl::string_view) is not implemented.");

    public (long Begin, long End) GetWeightsSectionOffset<T>(T modelType) where T : struct, Enum =>
        GetWeightsSectionOffset(TfLiteModelTypeToWireString(modelType));

    /// <summary>The region of the model of <paramref name="modelType"/> in the model file.</summary>
    public virtual FileRegion GetTFLiteModelSectionFileRegion(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented("GetTFLiteModelSectionFileRegion is not implemented.");

    public virtual FileRegion GetTFLiteModelSectionFileRegion(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetTFLiteModelSectionFileRegion(t)
        : throw LiteRtLmException.Unimplemented("GetTFLiteModelSectionFileRegion(absl::string_view) is not implemented.");

    public FileRegion GetTFLiteModelSectionFileRegion<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelSectionFileRegion(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- section hints

    /// <summary>The backend constraint of the model, or null.</summary>
    public virtual string? GetTFLiteModelBackendConstraint(LlmModelType modelType) => null;

    public virtual string? GetTFLiteModelBackendConstraint(string modelTypeStr) =>
        TryParseLlm(modelTypeStr, out var t) ? GetTFLiteModelBackendConstraint(t) : null;

    public string? GetTFLiteModelBackendConstraint<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelBackendConstraint(TfLiteModelTypeToWireString(modelType));

    /// <summary>The preferred activation type of the model, or null.</summary>
    public virtual string? GetTFLiteModelPreferActivationType(LlmModelType modelType) => null;

    public virtual string? GetTFLiteModelPreferActivationType(string modelTypeStr) =>
        TryParseLlm(modelTypeStr, out var t) ? GetTFLiteModelPreferActivationType(t) : null;

    public string? GetTFLiteModelPreferActivationType<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelPreferActivationType(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- tokenizers

    /// <summary>Builds a tokenizer from the model.</summary>
    public abstract Tokenizer.Tokenizer GetTokenizer();

    /// <summary>Builds the tokenizer of <paramref name="modelType"/>; that of the model for TF_LITE_PREFILL_DECODE.</summary>
    public virtual Tokenizer.Tokenizer GetTokenizer(LlmModelType modelType) => modelType == LlmModelType.TfLitePrefillDecode
        ? GetTokenizer()
        : throw LiteRtLmException.Unimplemented($"GetTokenizer for model type {TfLiteModelTypeName(modelType)} is not implemented.");

    public virtual Tokenizer.Tokenizer GetTokenizer(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetTokenizer(t)
        : throw LiteRtLmException.Unimplemented($"GetTokenizer for model type {modelTypeStr} is not implemented.");

    public Tokenizer.Tokenizer GetTokenizer<T>(T modelType) where T : struct, Enum => GetTokenizer(TfLiteModelTypeToWireString(modelType));

    /// <summary>The tokenizer of <paramref name="modelType"/>, created on first use and owned by the resources.</summary>
    public virtual Tokenizer.Tokenizer GetOrCreateTokenizer(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented($"GetOrCreateTokenizer for model type {TfLiteModelTypeName(modelType)} is not implemented.");

    public virtual Tokenizer.Tokenizer GetOrCreateTokenizer(string modelTypeStr) => TryParseLlm(modelTypeStr, out var t)
        ? GetOrCreateTokenizer(t)
        : throw LiteRtLmException.Unimplemented($"GetOrCreateTokenizer for model type {modelTypeStr} is not implemented.");

    public Tokenizer.Tokenizer GetOrCreateTokenizer<T>(T modelType) where T : struct, Enum =>
        GetOrCreateTokenizer(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- metadata

    /// <summary>The LLM metadata (owned by the resources).</summary>
    public abstract LlmMetadata GetLlmMetadata();

    public virtual ExecutorMetadata GetExecutorMetadata() => throw LiteRtLmException.Unimplemented("GetExecutorMetadata is not implemented.");

    public virtual EmbeddingMetadata GetEmbeddingMetadata() => throw LiteRtLmException.Unimplemented("GetEmbeddingMetadata is not implemented.");

    public virtual Text2SpeechMetadata GetText2SpeechMetadata() =>
        throw LiteRtLmException.Unimplemented("GetText2SpeechMetadata is not implemented.");

    public virtual Speech2TextMetadata GetSpeech2TextMetadata() =>
        throw LiteRtLmException.Unimplemented("GetSpeech2TextMetadata is not implemented.");

    public virtual Text2ImageMetadata GetText2ImageMetadata() =>
        throw LiteRtLmException.Unimplemented("GetText2ImageMetadata is not implemented.");

    public virtual Any2AnyMetadata GetAny2AnyMetadata() => throw LiteRtLmException.Unimplemented("GetAny2AnyMetadata is not implemented.");

    // ---------------------------------------------------------------- generic data and in-memory weights

    /// <summary>A GenericBinaryData section by name.</summary>
    public virtual ReadOnlyMemory<byte> GetGenericBinaryDataBuffer(string name) =>
        throw LiteRtLmException.Unimplemented("GetGenericBinaryDataBuffer is not implemented.");

    /// <summary>The names of the named GenericBinaryData sections.</summary>
    public virtual IReadOnlyList<string> GetGenericBinaryDataNames() => [];

    /// <summary>The in-memory external weights of <paramref name="modelType"/> (group name → bytes), or null.</summary>
    public virtual IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? GetWeightInMemoryMap(LlmModelType modelType) => null;

    public virtual IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? GetWeightInMemoryMap(string modelTypeStr) =>
        TryParseLlm(modelTypeStr, out var t) ? GetWeightInMemoryMap(t) : null;

    public IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? GetWeightInMemoryMap<T>(T modelType) where T : struct, Enum =>
        GetWeightInMemoryMap(TfLiteModelTypeToWireString(modelType));

    // ---------------------------------------------------------------- lifetime

    protected virtual void Dispose(bool disposing) { }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}
