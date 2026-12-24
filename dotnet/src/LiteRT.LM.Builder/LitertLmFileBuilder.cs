// Port of python/litert_lm_builder/litertlm_builder.py: LitertLmFileBuilder (sections from files, metadata
// protos in binary or text format, model types, backend constraints, metadata validation, TOML configurations,
// SHA-256 of every section), populate_system_metadata, unpack / pack.
// Port notes:
//  - Python's exceptions map to .NET ones: ValueError -> ArgumentException (TomlDecodeException and
//    TextFormatParseException are FormatExceptions), AssertionError -> InvalidOperationException, KeyError ->
//    KeyNotFoundException, FileNotFoundError -> FileNotFoundException.
//  - Moving TFLite weights out of the model graphs uses ExternalizeTfliteFlatbuffer (externalize_tflite_flatbuffer.py),
//    which rewrites each TFLite FlatBuffer through the FlatBuffers C# object API instead of the Python one: the
//    rewritten models hold the same model as upstream's, not the same bytes (the TFLiteWeights sections are the same).
//  - The HF tokenizer JSON is compressed with .NET's zlib (zlib-ng), whose deflate output differs from CPython's
//    zlib at the same level: the section decompresses to the same JSON, but its bytes can differ from upstream's.
//    Every other byte of the file matches upstream's builder for the same inputs, SOURCE_DATE_EPOCH and uuid.
//  - SOURCE_DATE_EPOCH is read from the environment unless BuildOptions.SourceDateEpoch is given (for tests).
using System.Globalization;
using System.IO.Compression;
using System.Security.Cryptography;
using Google.FlatBuffers;
using Google.Protobuf;
using Google.Protobuf.Reflection;
using Litert.Lm.Proto;
using LiteRT.LM.Schema;

namespace LiteRT.LM.Builder;

/// <summary>Port of <c>DType</c>: the value types of the LiteRT-LM FlatBuffers schema.</summary>
public enum DType
{
    Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Double, Bool, String,
}

/// <summary>Port of <c>Metadata</c>: a key, a value and its type.</summary>
public sealed record Metadata(string Key, object Value, DType DType)
{
    /// <summary><c>DType(value)</c>: the type named by its lowercase value (<c>"string"</c>, <c>"int32"</c>, ...).</summary>
    public static DType ParseDType(string name) => name switch
    {
        "int8" => DType.Int8, "int16" => DType.Int16, "int32" => DType.Int32, "int64" => DType.Int64,
        "uint8" => DType.UInt8, "uint16" => DType.UInt16, "uint32" => DType.UInt32, "uint64" => DType.UInt64,
        "float32" => DType.Float32, "double" => DType.Double, "bool" => DType.Bool, "string" => DType.String,
        _ => throw new ArgumentException($"'{name}' is not a valid DType"),
    };

    /// <summary>Port of <c>from_key_value_pair</c>.</summary>
    public static Metadata FromKeyValuePair(LiteRT.LM.Schema.KeyValuePair kvp)
    {
        var dtype = kvp.ValueType switch
        {
            VDataType.UInt8 => DType.UInt8, VDataType.Int8 => DType.Int8, VDataType.UInt16 => DType.UInt16,
            VDataType.Int16 => DType.Int16, VDataType.UInt32 => DType.UInt32, VDataType.Int32 => DType.Int32,
            VDataType.UInt64 => DType.UInt64, VDataType.Int64 => DType.Int64, VDataType.Float32 => DType.Float32,
            VDataType.Double => DType.Double, VDataType.Bool => DType.Bool, VDataType.StringValue => DType.String,
            _ => throw new ArgumentException($"Unsupported value type: {kvp.ValueType}"),
        };
        return new Metadata(kvp.Key!, LitertlmHeader.Value(kvp)!, dtype);
    }

    /// <summary>Port of <c>to_key_value_pair</c>.</summary>
    public KeyValue ToKeyValuePair() => DType switch
    {
        DType.UInt8 => new(Key, VDataType.UInt8, Value),
        DType.Int8 => new(Key, VDataType.Int8, Value),
        DType.UInt16 => new(Key, VDataType.UInt16, Value),
        DType.Int16 => new(Key, VDataType.Int16, Value),
        DType.UInt32 => new(Key, VDataType.UInt32, Value),
        DType.Int32 => new(Key, VDataType.Int32, Value),
        DType.Float32 => new(Key, VDataType.Float32, Value),
        DType.Bool => new(Key, VDataType.Bool, Value),
        DType.String => new(Key, VDataType.StringValue, Value as string ?? throw new ArgumentException($"Metadata '{Key}' is not a string.")),
        DType.UInt64 => new(Key, VDataType.UInt64, Value),
        DType.Int64 => new(Key, VDataType.Int64, Value),
        DType.Double => new(Key, VDataType.Double, Value),
        _ => throw new ArgumentException($"Unsupported dtype: {DType}"),
    };
}

/// <summary>Port of <c>ExternalizationSummary</c>.</summary>
public sealed record ExternalizationSummary(int ModelsInspected, int ModelsWithExternalWeights, long NewlyExternalizedBytes,
    int RedirectedBuffers = 0, long DeduplicatedBytes = 0);

/// <summary>Port of <c>Backend</c>.</summary>
public static class Backend
{
    public const string Cpu = "cpu", Gpu = "gpu", Npu = "npu", GpuArtisan = "gpu_artisan";
    internal static readonly string[] All = [Cpu, Gpu, Npu, GpuArtisan];
}

/// <summary>A <c>model_type</c> argument: a TF-free or <c>tf_lite_</c>-prefixed string, or a capability-scoped proto
/// <c>TfLiteModelType</c> enum value (Python accepts <c>int | str</c>).</summary>
public readonly record struct ModelType
{
    private ModelType(string? name, int? number)
    {
        Name = name;
        Number = number;
    }

    public string? Name { get; }
    public int? Number { get; }

    public static implicit operator ModelType(string name) => new(name ?? throw new ArgumentNullException(nameof(name)), null);
    public static implicit operator ModelType(int number) => new(null, number);

    /// <summary>A proto enum value (e.g. <c>LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode</c>).</summary>
    public static ModelType FromEnum<TEnum>(TEnum value) where TEnum : struct, System.Enum => new(null, Convert.ToInt32(value, CultureInfo.InvariantCulture));

    /// <summary>A TOML or metadata value: a string or an integer.</summary>
    public static ModelType FromObject(object value) => value switch
    {
        string s => s,
        int i => i,
        long l => checked((int)l),
        ModelType m => m,
        _ => throw new ArgumentException($"Unsupported model_type type: {value.GetType().Name}"),
    };

    public override string ToString() => Name ?? Number!.Value.ToString(CultureInfo.InvariantCulture);
}

/// <summary>Port of <c>_PendingModelType</c>: a proto <c>TfLiteModelType</c> enum value whose capability is not known
/// yet; it is resolved to its wire string when the capability metadata is added or at build time.</summary>
public sealed record PendingModelType(int Value);

/// <summary>Options of <see cref="LitertLmFileBuilder.Build"/> (the keyword arguments of <c>build</c>).</summary>
public sealed record BuildOptions
{
    public bool ValidateMetadata { get; init; }
    public bool? WeightsInModelGraph { get; init; }
    public string? ExternalizationWorkDir { get; init; }
    public int NumElementsThreshold { get; init; } = 256;
    public string WeightGroupName { get; init; } = "tflite_weights";
    public bool? DedupeSharedWeights { get; init; }
    public bool MoeWeightsInModelGraph { get; init; } = true;

    /// <summary>The <c>SOURCE_DATE_EPOCH</c> to build with; null reads the environment variable, and an empty
    /// string means it is not set.</summary>
    public string? SourceDateEpoch { get; init; }
}

/// <summary>Port of <c>LitertLmFileBuilder</c>: the primary entry point for building a LiteRT-LM file.</summary>
public sealed class LitertLmFileBuilder
{
    /// <summary>Port of <c>DEFAULT_WEIGHTS_IN_MODEL_GRAPH</c> (OSS default: false, weights are externalized).</summary>
    public static bool DefaultWeightsInModelGraph => DefaultWeightsInModelGraphOverride.Value ?? false;

    /// <summary>Stands for upstream tests' <c>mock.patch.object(litertlm_builder, "DEFAULT_WEIGHTS_IN_MODEL_GRAPH", ...)</c>
    /// on the current async flow.</summary>
    internal static readonly AsyncLocal<bool?> DefaultWeightsInModelGraphOverride = new();

    /// <summary>Port of <c>DEFAULT_DEDUPE_SHARED_WEIGHTS</c>.</summary>
    public const bool DefaultDedupeSharedWeights = true;

    /// <summary>Port of <c>MIN_RUNTIME_VERSION_FOR_EXTERNAL_WEIGHTS</c>.</summary>
    public const string MinRuntimeVersionForExternalWeights = "0.19.0";

    private const string TfLiteModelTypePrefix = "tf_lite_";

    // ---- module-level helpers ----

    private static readonly AsyncLocal<List<string>?> CapturedWarnings = new();

    /// <summary>Collects the warnings Python's <c>logging.warning</c> calls print, on this async flow, until the
    /// returned scope is disposed (for tests; <c>assertLogs</c>).</summary>
    public static IDisposable CaptureWarnings(out List<string> warnings)
    {
        var previous = CapturedWarnings.Value;
        warnings = [];
        CapturedWarnings.Value = warnings;
        return new Scope(() => CapturedWarnings.Value = previous);
    }

    private sealed class Scope(Action dispose) : IDisposable
    {
        public void Dispose() => dispose();
    }

    private static void LogWarning(string message)
    {
        if (CapturedWarnings.Value is { } list) list.Add("WARNING:root:" + message);
        else Console.Error.WriteLine("WARNING: " + message);
    }

    /// <summary>Port of <c>populate_system_metadata</c>: replaces (or, with <c>SOURCE_DATE_EPOCH</c> set, keeps) the
    /// <c>uuid</c> and <c>creation_timestamp</c> entries; a missing creation timestamp is taken from
    /// <c>SOURCE_DATE_EPOCH</c> when it is set, else from the current time.</summary>
    public static List<Metadata> PopulateSystemMetadata(IReadOnlyList<Metadata> systemMetadata, string? sourceDateEpoch = null)
    {
        sourceDateEpoch ??= System.Environment.GetEnvironmentVariable("SOURCE_DATE_EPOCH");
        List<Metadata> result;
        string created;
        if (!string.IsNullOrEmpty(sourceDateEpoch))
        {
            created = IsoFormat(DateTimeOffset.FromUnixTimeSeconds(long.Parse(sourceDateEpoch, CultureInfo.InvariantCulture)));
            result = [.. systemMetadata];
        }
        else
        {
            created = IsoFormat(DateTimeOffset.UtcNow);
            result = [.. systemMetadata.Where(m => m.Key is not ("uuid" or "creation_timestamp"))];
        }
        var keys = result.Select(m => m.Key).ToHashSet();
        if (!keys.Contains("uuid")) result.Add(new Metadata("uuid", Guid.NewGuid().ToString(), DType.String));
        if (!keys.Contains("creation_timestamp")) result.Add(new Metadata("creation_timestamp", created, DType.String));
        return result;
    }

    // datetime.isoformat() of a UTC time: microseconds only when they are not 0.
    private static string IsoFormat(DateTimeOffset time)
    {
        long micros = time.Ticks % TimeSpan.TicksPerSecond / 10;
        string s = time.UtcDateTime.ToString("yyyy-MM-dd'T'HH:mm:ss", CultureInfo.InvariantCulture);
        if (micros != 0) s += "." + micros.ToString("000000", CultureInfo.InvariantCulture);
        return s + "+00:00";
    }

    /// <summary>Port of <c>_parse_version</c> (the runtime's <c>ParseVersion</c>): the leading digits of each
    /// dot-separated component; components without leading digits are skipped.</summary>
    internal static List<long> ParseVersion(string version)
    {
        var components = new List<long>();
        foreach (var component in version.Split('.'))
        {
            int n = 0;
            while (n < component.Length && char.IsAsciiDigit(component[n])) n++;
            if (n > 0) components.Add(long.Parse(component.AsSpan(0, n), CultureInfo.InvariantCulture));
        }
        return components;
    }

    /// <summary>Port of <c>_version_less_than</c> (the runtime's <c>CompareVersions</c>; missing trailing components
    /// count as 0).</summary>
    public static bool VersionLessThan(string version, string otherVersion)
    {
        var a = ParseVersion(version);
        var b = ParseVersion(otherVersion);
        int length = Math.Max(a.Count, b.Count);
        for (int i = 0; i < length; i++)
        {
            long x = i < a.Count ? a[i] : 0, y = i < b.Count ? b[i] : 0;
            if (x != y) return x < y;
        }
        return false;
    }

    /// <summary>Port of <c>_resolve_weight_externalization</c>: whether to externalize weights, and whether to
    /// deduplicate them.</summary>
    public static (bool Externalize, bool Dedupe) ResolveWeightExternalization(bool? weightsInModelGraph = null, bool? dedupeSharedWeights = null)
    {
        weightsInModelGraph ??= dedupeSharedWeights == true ? false : DefaultWeightsInModelGraph;
        if (weightsInModelGraph.Value)
        {
            if (dedupeSharedWeights == true)
                throw new ArgumentException("Deduplicating shared weights requires weights outside the model graph " +
                    "(weights_in_model_graph=False or --weights-in-model-graph=false).");
            return (false, false);
        }
        return (true, dedupeSharedWeights ?? DefaultDedupeSharedWeights);
    }

    // The capability-scoped proto TfLiteModelType enums (_CAPABILITY_TFLITE_MODEL_TYPE_ENUMS).
    private static readonly Dictionary<string, EnumDescriptor> CapabilityTfLiteModelTypeEnums = new()
    {
        ["llm"] = ModelTypeEnum(LlmMetadata.Descriptor),
        ["embedding"] = ModelTypeEnum(EmbeddingMetadata.Descriptor),
        ["speech2text"] = ModelTypeEnum(Speech2TextMetadata.Descriptor),
        ["text2speech"] = ModelTypeEnum(Text2SpeechMetadata.Descriptor),
        ["text2image"] = ModelTypeEnum(Text2ImageMetadata.Descriptor),
        ["any2any"] = ModelTypeEnum(Any2AnyMetadata.Descriptor),
    };

    private static EnumDescriptor ModelTypeEnum(MessageDescriptor d) => d.EnumTypes.Single(e => e.Name == "TfLiteModelType");

    private static readonly HashSet<string> AllCapabilityTfLiteModelTypes =
        [.. CapabilityTfLiteModelTypeEnums.Values.SelectMany(e => e.Values).Select(v => v.Name).Where(n => n != "TF_LITE_MODEL_TYPE_UNSPECIFIED")];

    private static readonly HashSet<int> AllCapabilityTfLiteModelTypeValues =
        [.. CapabilityTfLiteModelTypeEnums.Values.SelectMany(e => e.Values).Select(v => v.Number).Where(n => n != 0)];

    private static string LlmModelTypeName(LlmMetadata.Types.TfLiteModelType t) =>
        ModelTypeEnum(LlmMetadata.Descriptor).FindValueByNumber((int)t).Name.ToLowerInvariant();

    /// <summary>Port of <c>get_all_tflite_model_types</c>: every TF-free TFLite model type string, sorted.</summary>
    public static List<string> GetAllTfLiteModelTypes() =>
        [.. AllCapabilityTfLiteModelTypes.Select(n => ToTfFreeModelType(n.ToLowerInvariant())).Distinct().Order(StringComparer.Ordinal)];

    // _to_tf_free_model_type: strips the tf_lite_ prefix from a lowercase TFLite model type string.
    private static string ToTfFreeModelType(string wire) =>
        wire.StartsWith(TfLiteModelTypePrefix, StringComparison.Ordinal) ? wire[TfLiteModelTypePrefix.Length..] : wire;

    // _resolve_model_type_str.
    private static string ResolveModelTypeStr(string modelType)
    {
        string lower = modelType.ToLowerInvariant();
        string wire;
        if (lower.StartsWith(TfLiteModelTypePrefix, StringComparison.Ordinal))
        {
            // For handling old models. All new models should use the TF-free format.
            LogWarning($"Input '{modelType}' already starts with 'tf_lite_'.");
            wire = lower;
        }
        else
        {
            wire = TfLiteModelTypePrefix + lower;
        }
        if (!AllCapabilityTfLiteModelTypes.Contains(wire.ToUpperInvariant())) throw new ArgumentException($"Unknown TfLiteModelType: {modelType}");
        return wire;
    }

    // _resolve_model_type_wire_string.
    private static string ResolveModelTypeWireString(ModelType modelType, IReadOnlySet<string>? capabilityTypes)
    {
        if (modelType.Number is int number)
        {
            if (number == 0) throw new ArgumentException("TF_LITE_MODEL_TYPE_UNSPECIFIED (0) is not a valid model_type.");
            if (capabilityTypes == null || capabilityTypes.Count == 0)
                throw new ArgumentException("Capability metadata must be added before resolving an integer model_type, or pass a string model_type.");
            if (capabilityTypes.Count > 1)
                throw new ArgumentException("Ambiguous integer model_type when multiple capability metadata sections " +
                    $"([{string.Join(", ", capabilityTypes.Order(StringComparer.Ordinal).Select(c => $"'{c}'"))}]) are present; pass a string model_type.");
            string capability = capabilityTypes.First();
            if (!CapabilityTfLiteModelTypeEnums.TryGetValue(capability, out var enumType)) throw new ArgumentException($"Unknown capability_type: '{capability}'");
            var value = enumType.FindValueByNumber(number) ?? throw new ArgumentException($"Enum TfLiteModelType has no name defined for value {number}");
            return value.Name.ToLowerInvariant();
        }
        return ResolveModelTypeStr(modelType.Name!);
    }

    private static readonly AnySectionDataType[] TokenizerSectionTypes = [AnySectionDataType.SpTokenizer, AnySectionDataType.HfTokenizerZlib];

    // _check_and_record_tokenizer. A key is a wire string, a PendingModelType, or null for the default tokenizer.
    private static void CheckAndRecordTokenizer(object? modelTypeKey, HashSet<object?> tokenizersByModelType)
    {
        string prefillDecode = LlmModelTypeName(LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode);
        if (modelTypeKey == null || Equals(modelTypeKey, prefillDecode))
        {
            if (tokenizersByModelType.Contains(null) || tokenizersByModelType.Contains(prefillDecode)) throw new ArgumentException("Tokenizer already added.");
        }
        else if (tokenizersByModelType.Contains(modelTypeKey))
        {
            throw new ArgumentException($"Tokenizer already added for model_type: {modelTypeKey}.");
        }
        tokenizersByModelType.Add(modelTypeKey);
    }

    // ---- sections ----

    // Port of _SectionObject.
    internal sealed class SectionObject(List<Metadata> metadata, AnySectionDataType dataType, Action<Stream> dataWriter, string? sourcePath = null)
    {
        public List<Metadata> Metadata { get; set; } = metadata;
        public AnySectionDataType DataType { get; } = dataType;
        public Action<Stream> DataWriter { get; set; } = dataWriter;
        public string? SourcePath { get; } = sourcePath;
    }

    // _get_raw_model_type.
    private static object? GetRawModelType(SectionObject section)
    {
        var values = section.Metadata.Where(m => m.Key == "model_type").Select(m => m.Value).ToList();
        if (values.Count == 0) return null;
        if (values.Count != 1 || values[0] is not (string or PendingModelType) || values[0] is "")
            throw new ArgumentException("Section must have exactly one string model_type");
        return values[0];
    }

    // _get_model_type.
    private static string? GetModelType(SectionObject section)
    {
        var modelType = GetRawModelType(section);
        if (modelType is PendingModelType p) throw new ArgumentException($"Section has an unresolved integer model_type {p.Value}.");
        return (string?)modelType;
    }

    private static Action<Stream> BytesDataWriter(byte[] data) => stream => stream.Write(data);

    private static Action<Stream> FileDataWriter(string path) => stream =>
    {
        using var source = File.OpenRead(path);
        source.CopyTo(stream, 1024 * 1024);
    };

    private readonly List<Metadata> _systemMetadata = [];
    private readonly List<SectionObject> _sections = [];
    private bool _hasLlmMetadata;
    private LlmMetadata? _llmMetadata;
    private bool _hasExecutorMetadata;
    private bool _hasEmbeddingMetadata;
    private EmbeddingMetadata? _embeddingMetadata;
    private bool _hasSpeech2TextMetadata;
    private bool _hasText2SpeechMetadata;
    private bool _hasText2ImageMetadata;
    private bool _hasAny2AnyMetadata;
    private readonly SortedSet<string> _capabilityTypes = new(StringComparer.Ordinal);
    private HashSet<object?> _tokenizersByModelType = [];

    /// <summary>The sections added so far: their type and metadata (<c>_sections</c>, for tests and tools).</summary>
    public IReadOnlyList<(AnySectionDataType DataType, IReadOnlyList<Metadata> Metadata)> Sections =>
        [.. _sections.Select(s => (s.DataType, (IReadOnlyList<Metadata>)s.Metadata))];

    /// <summary>Whether LLM metadata was added (<c>_has_llm_metadata</c>).</summary>
    public bool HasLlmMetadata => _hasLlmMetadata;

    /// <summary>Whether embedding metadata was added (<c>_has_embedding_metadata</c>).</summary>
    public bool HasEmbeddingMetadata => _hasEmbeddingMetadata;

    // _check_no_capability_metadata_added.
    private void CheckNoCapabilityMetadataAdded(string newCapability)
    {
        var newSet = new HashSet<string>(_capabilityTypes) { newCapability };
        if (newSet.Count > 1 && !newSet.IsSubsetOf(["llm", "embedding"]))
            throw new ArgumentException("A .litertlm file can contain only one top-level capability metadata section. " +
                $"Already has '{string.Join(", ", _capabilityTypes)}', cannot add '{newCapability}'.");
        bool added = _capabilityTypes.Add(newCapability);
        if (_capabilityTypes.Count == 1)
        {
            try
            {
                ResolvePendingModelTypes();
            }
            catch (ArgumentException)
            {
                if (added) _capabilityTypes.Remove(newCapability);
                throw;
            }
        }
    }

    // _model_type_key: a wire string, or a PendingModelType if the integer cannot be resolved yet.
    private object ModelTypeKey(ModelType modelType)
    {
        if (modelType.Number is int number && _capabilityTypes.Count == 0)
        {
            if (number == 0) throw new ArgumentException("TF_LITE_MODEL_TYPE_UNSPECIFIED (0) is not a valid model_type.");
            if (!AllCapabilityTfLiteModelTypeValues.Contains(number)) throw new ArgumentException($"Unknown TfLiteModelType enum value: {number}");
            return new PendingModelType(number);
        }
        return ResolveModelTypeWireString(modelType, _capabilityTypes);
    }

    // _try_resolve_model_type.
    private object? TryResolveModelType(object? modelType) =>
        modelType is PendingModelType p && _capabilityTypes.Count == 1 ? ResolveModelTypeWireString(p.Value, _capabilityTypes) : modelType;

    // _section_model_type.
    private object? SectionModelType(SectionObject section) => TryResolveModelType(GetRawModelType(section));

    // _resolve_pending_model_types.
    private void ResolvePendingModelTypes()
    {
        bool hasPendingTokenizer = false;
        foreach (var section in _sections)
        {
            for (int i = 0; i < section.Metadata.Count; i++)
            {
                var item = section.Metadata[i];
                if (item.Key != "model_type" || item.Value is not PendingModelType pending) continue;
                string wire;
                try
                {
                    wire = ResolveModelTypeWireString(pending.Value, _capabilityTypes);
                }
                catch (ArgumentException e)
                {
                    throw new ArgumentException($"Cannot resolve integer model_type {pending.Value} at build time: {e.Message}", e);
                }
                section.Metadata[i] = item with { Value = wire };
                if (TokenizerSectionTypes.Contains(section.DataType)) hasPendingTokenizer = true;
            }
        }
        if (hasPendingTokenizer)
        {
            var tokenizers = new HashSet<object?>();
            foreach (var section in _sections)
            {
                if (!TokenizerSectionTypes.Contains(section.DataType)) continue;
                string? modelType = GetModelType(section);
                CheckAndRecordTokenizer(modelType != null ? ResolveModelTypeWireString(modelType, _capabilityTypes) : null, tokenizers);
            }
            _tokenizersByModelType = tokenizers;
        }
    }

    private bool HasTokenizer => _tokenizersByModelType.Count > 0;

    // _has_section_with_llm_model_type.
    private bool HasSectionWithLlmModelType(params LlmMetadata.Types.TfLiteModelType[] modelTypes)
    {
        var wireStrings = modelTypes.Select(LlmModelTypeName).ToHashSet();
        return _sections.Any(s => SectionModelType(s) is string mt && wireStrings.Contains(mt));
    }

    /// <summary>Port of <c>is_llm_model</c>.</summary>
    public bool IsLlmModel => _hasLlmMetadata || HasSectionWithLlmModelType(
        LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode, LlmMetadata.Types.TfLiteModelType.TfLiteArtisanTextDecoder);

    private static readonly HashSet<string> VisionTransformerModelTypes = ["gemma4", "lfm2"];
    private static readonly HashSet<string> EmbeddingVisionTransformerModelTypes = ["embedding_gemma_v2"];

    /// <summary>Port of <c>is_vision_model</c>.</summary>
    public bool IsVisionModel => HasSectionWithLlmModelType(LlmMetadata.Types.TfLiteModelType.TfLiteVisionAdapter,
        LlmMetadata.Types.TfLiteModelType.TfLiteVisionEncoder, LlmMetadata.Types.TfLiteModelType.TfLiteEndOfVision);

    // WhichOneof("model_type") of an llm_model_type / embedding_model_type message (null when unset).
    private static string? WhichModelType(IMessage? message)
    {
        if (message == null) return null;
        var oneof = message.Descriptor.Oneofs.Single(o => o.Name == "model_type");
        return oneof.Accessor.GetCaseFieldDescriptor(message)?.Name;
    }

    /// <summary>Port of <c>is_llm_vision_transformer_model</c>.</summary>
    public bool IsLlmVisionTransformerModel
    {
        get
        {
            if (!IsVisionModel || _llmMetadata == null) return false;
            string? activeType = WhichModelType(_llmMetadata.LlmModelType);
            if (activeType != null && VisionTransformerModelTypes.Contains(activeType)) return true;
            if (activeType is "generic_model" or null)
            {
                if (_llmMetadata.LlmModelType?.GenericModel is { } gm)
                    return gm.HasMaxNumPatches || gm.HasPoolingKernelSize || gm.HasPatchWidth || gm.HasPatchHeight;
            }
            return false;
        }
    }

    /// <summary>Port of <c>is_embedding_vision_transformer_model</c>.</summary>
    public bool IsEmbeddingVisionTransformerModel
    {
        get
        {
            if (!IsVisionModel || _embeddingMetadata == null) return false;
            string? activeType = WhichModelType(_embeddingMetadata.EmbeddingModelType);
            if (activeType != null && EmbeddingVisionTransformerModelTypes.Contains(activeType))
            {
                var eg = _embeddingMetadata.EmbeddingModelType.EmbeddingGemmaV2;
                bool hasVisionFields = eg.StartOfImageToken != null || eg.EndOfImageToken != null || eg.PatchWidth > 0 || eg.PatchHeight > 0
                    || eg.MaxNumPatches > 0 || eg.PoolingKernelSize > 0;
                if (hasVisionFields) return true;
                if (!IsLlmModel) return true;
            }
            return false;
        }
    }

    /// <summary>Port of <c>is_vision_transformer_model</c>.</summary>
    public bool IsVisionTransformerModel => IsLlmVisionTransformerModel || IsEmbeddingVisionTransformerModel;

    // _get_active_model_type_message: the active sub-message of llm_model_type, or generic_model. With `create`,
    // the message is set in its parent (Python's attribute assignment does that).
    private static IMessage ActiveModelTypeMessage(LlmMetadata msg, bool create)
    {
        var lmt = msg.LlmModelType;
        if (lmt == null)
        {
            if (!create) return new GenericModel();
            lmt = msg.LlmModelType = new LlmModelType();
        }
        var oneof = LlmModelType.Descriptor.Oneofs.Single(o => o.Name == "model_type");
        var field = oneof.Accessor.GetCaseFieldDescriptor(lmt);
        if (field != null) return (IMessage)field.Accessor.GetValue(lmt);
        if (!create) return lmt.GenericModel ?? new GenericModel();
        return lmt.GenericModel = new GenericModel();
    }

    // _has_max_num_patches / _has_pooling_kernel_size.
    private static bool HasPositiveField(LlmMetadata msg, string name)
    {
        var sub = ActiveModelTypeMessage(msg, create: false);
        var field = sub.Descriptor.FindFieldByName(name);
        if (field == null) return false;
        if (field.HasPresence && !field.Accessor.HasValue(sub)) return false;
        return Convert.ToInt64(field.Accessor.GetValue(sub), CultureInfo.InvariantCulture) > 0;
    }

    // _set_vision_patch_metadata.
    private static void SetVisionPatchMetadata(LlmMetadata msg, int? maxNumPatches, int? poolingKernelSize)
    {
        if (maxNumPatches == null && poolingKernelSize == null) return;
        var sub = ActiveModelTypeMessage(msg, create: true);
        if (maxNumPatches != null && sub.Descriptor.FindFieldByName("max_num_patches") is { } f1) f1.Accessor.SetValue(sub, maxNumPatches.Value);
        if (poolingKernelSize != null && sub.Descriptor.FindFieldByName("pooling_kernel_size") is { } f2) f2.Accessor.SetValue(sub, poolingKernelSize.Value);
    }

    /// <summary>Port of <c>validate_metadata</c>: checks the mandatory LLM and vision fields.</summary>
    public void ValidateMetadata()
    {
        if (IsLlmModel)
        {
            if (_llmMetadata == null) throw new ArgumentException("LLM model conversion requires `LlmMetadata` to be added.");
            if (!_llmMetadata.HasSupportsThinking) throw new ArgumentException("LLM model conversion error: `supports_thinking` is mandatory.");
            if (!_llmMetadata.HasSupportsFunctionCalling)
                throw new ArgumentException("LLM model conversion error: `supports_function_calling` is mandatory.");
            if (IsLlmVisionTransformerModel)
            {
                if (!HasPositiveField(_llmMetadata, "max_num_patches"))
                    throw new ArgumentException("Vision model conversion error: `max_num_patches` is mandatory when vision transformer model is present.");
                if (!HasPositiveField(_llmMetadata, "pooling_kernel_size"))
                    throw new ArgumentException("Vision model conversion error: `pooling_kernel_size` is mandatory when vision transformer model is present.");
            }
        }
        if (_hasEmbeddingMetadata && IsEmbeddingVisionTransformerModel && _embeddingMetadata?.EmbeddingModelType?.EmbeddingGemmaV2 is { } eg)
        {
            if (eg.MaxNumPatches <= 0)
                throw new ArgumentException("Vision model conversion error: `max_num_patches` is mandatory when vision transformer model is present.");
            if (eg.PoolingKernelSize <= 0)
                throw new ArgumentException("Vision model conversion error: `pooling_kernel_size` is mandatory when vision transformer model is present.");
        }
    }

    // ---- TOML ----

    /// <summary>Port of <c>from_toml_str</c>: a builder initialized from a TOML configuration. Relative data paths
    /// are resolved against <paramref name="parentDir"/>.</summary>
    public static LitertLmFileBuilder FromTomlStr(string tomlStr, string? parentDir = null, string? jinjaPromptTemplatePath = null)
    {
        var builder = new LitertLmFileBuilder();
        var tomlData = Toml.Loads(tomlStr);
        foreach (var key in tomlData.Keys)
            if (key is not ("section" or "system_metadata")) throw new ArgumentException($"Unexpected key: {key}");

        if (tomlData.TryGetValue("system_metadata", out var sysObj))
        {
            var sys = (Dictionary<string, object>)sysObj;
            if (!sys.TryGetValue("entries", out var entries)) throw new InvalidOperationException("System metadata does not have entries.");
            foreach (Dictionary<string, object> entry in (List<object>)entries)
                builder.AddSystemMetadata(new Metadata((string)entry["key"], entry["value"], Metadata.ParseDType(PyStr(entry["value_type"]).ToLowerInvariant())));
        }

        if (tomlData.TryGetValue("section", out var sectionsObj))
        {
            foreach (Dictionary<string, object> section in (List<object>)sectionsObj)
            {
                if (!section.ContainsKey("section_type")) throw new InvalidOperationException("Section does not have section_type.");
                if (!section.ContainsKey("data_path")) throw new InvalidOperationException("Section does not have data_path.");
                List<Metadata>? additional = null;
                if (section.TryGetValue("additional_metadata", out var am) && am is List<object> { Count: > 0 } amList)
                {
                    additional = [];
                    foreach (Dictionary<string, object> m in amList)
                        additional.Add(new Metadata((string)m["key"], m["value"], Metadata.ParseDType(PyStr(m["value_type"]).ToLowerInvariant())));
                }
                string Path() => ResolvePath((string)section["data_path"], parentDir);
                T? Get<T>(string key) where T : struct => section.TryGetValue(key, out var v) ? (T)Convert.ChangeType(v, typeof(T), CultureInfo.InvariantCulture) : null;
                string? GetStr(string key) => section.TryGetValue(key, out var v) ? (string)v : null;
                string sectionType = (string)section["section_type"];
                switch (sectionType)
                {
                    case "LlmMetadata":
                        builder.AddLlmMetadata(Path(), additional, jinjaPromptTemplatePath, GetStr("min_runtime_version"), Get<bool>("supports_thinking"),
                            Get<bool>("supports_function_calling"), Get<int>("max_num_patches"), Get<int>("pooling_kernel_size"));
                        break;
                    case "ExecutorMetadata": builder.AddExecutorMetadata(Path(), additional); break;
                    case "EmbeddingMetadata": builder.AddEmbeddingMetadata(Path(), additional); break;
                    case "Speech2TextMetadata": builder.AddSpeech2TextMetadata(Path(), additional); break;
                    case "Text2SpeechMetadata": builder.AddText2SpeechMetadata(Path(), additional); break;
                    case "Text2ImageMetadata": builder.AddText2ImageMetadata(Path(), additional); break;
                    case "Any2AnyMetadata": builder.AddAny2AnyMetadata(Path(), additional); break;
                    case "TFLiteModel":
                        if (!section.TryGetValue("model_type", out var tmt)) throw new ArgumentException("TFLiteModel section does not have model_type.");
                        builder.AddTfLiteModel(Path(), ModelType.FromObject(tmt), GetStr("backend_constraint"), GetStr("prefer_activation_type"), additional);
                        break;
                    case "TFLiteWeights":
                        if (!section.TryGetValue("model_type", out var wmt)) throw new ArgumentException("TFLiteWeights section does not have model_type.");
                        builder.AddTfLiteWeights(Path(), ModelType.FromObject(wmt), additional);
                        break;
                    case "SP_Tokenizer":
                        builder.AddSentencePieceTokenizer(Path(), section.TryGetValue("model_type", out var smt) ? ModelType.FromObject(smt) : (ModelType?)null, additional);
                        break;
                    case "HF_Tokenizer":
                        builder.AddHfTokenizer(Path(), section.TryGetValue("model_type", out var hmt) ? ModelType.FromObject(hmt) : (ModelType?)null, additional);
                        break;
                    case "GenericBinaryData": builder.AddGenericBinaryData(Path(), additional); break;
                    default: throw new ArgumentException($"Unexpected section type: {sectionType}");
                }
            }
        }

        if (jinjaPromptTemplatePath != null && !builder._hasLlmMetadata)
            throw new ArgumentException("Cannot apply chat template: TOML configuration does not contain an LlmMetadata section.");
        return builder;
    }

    // str(value) of a TOML value.
    private static string PyStr(object value) => value switch
    {
        string s => s,
        bool b => b ? "True" : "False",
        double d => TextFormat.PythonFloatRepr(d),
        _ => Convert.ToString(value, CultureInfo.InvariantCulture)!,
    };

    /// <summary>Port of <c>from_toml_file</c>.</summary>
    public static LitertLmFileBuilder FromTomlFile(string tomlPath, string? jinjaPromptTemplatePath = null)
    {
        string text = File.ReadAllText(tomlPath);
        string parent = System.IO.Path.GetDirectoryName(tomlPath) ?? "";
        return FromTomlStr(text, parent.Replace('\\', '/'), jinjaPromptTemplatePath);
    }

    /// <summary>Port of the <c>unpack</c> classmethod: unpacks a LiteRT-LM file into <paramref name="outputDir"/> and
    /// returns a builder initialized from the unpacked model.toml.</summary>
    public static LitertLmFileBuilder Unpack(string litertlmPath, string outputDir, string? jinjaPromptTemplatePath = null) =>
        FromTomlFile(UnpackFile(litertlmPath, outputDir, jinjaPromptTemplatePath));

    // ---- adding sections ----

    /// <summary>Port of <c>add_system_metadata</c>.</summary>
    public LitertLmFileBuilder AddSystemMetadata(Metadata metadata)
    {
        if (_systemMetadata.Any(m => m.Key == metadata.Key)) throw new ArgumentException($"System metadata already exists for key: {metadata.Key}");
        _systemMetadata.Add(metadata);
        return this;
    }

    /// <summary>Port of <c>add_llm_metadata</c>: LLM metadata from a binary or text proto file, with optional
    /// overrides.</summary>
    public LitertLmFileBuilder AddLlmMetadata(string llmMetadataPath, IReadOnlyList<Metadata>? additionalMetadata = null,
        string? jinjaPromptTemplatePath = null, string? minRuntimeVersion = null, bool? supportsThinking = null,
        bool? supportsFunctionCalling = null, int? maxNumPatches = null, int? poolingKernelSize = null)
    {
        if (_hasLlmMetadata) throw new InvalidOperationException("Llm metadata already added.");
        CheckNoCapabilityMetadataAdded("llm");
        _hasLlmMetadata = true;
        if (!File.Exists(llmMetadataPath)) throw new FileNotFoundException($"Llm metadata file not found: {llmMetadataPath}");
        if (!string.IsNullOrEmpty(jinjaPromptTemplatePath) && !File.Exists(jinjaPromptTemplatePath))
            throw new FileNotFoundException($"Jinja template file not found: {jinjaPromptTemplatePath}");

        bool binary = IsBinaryProto(llmMetadataPath, LlmMetadata.Parser);
        var msg = binary ? LlmMetadata.Parser.ParseFrom(File.ReadAllBytes(llmMetadataPath)) : TextFormat.Parse<LlmMetadata>(File.ReadAllText(llmMetadataPath));
        if (!string.IsNullOrEmpty(jinjaPromptTemplatePath)) msg.JinjaPromptTemplate = File.ReadAllText(jinjaPromptTemplatePath);
        if (!string.IsNullOrEmpty(minRuntimeVersion)) msg.MinRuntimeVersion = minRuntimeVersion;
        if (supportsThinking != null) msg.SupportsThinking = supportsThinking.Value;
        if (supportsFunctionCalling != null) msg.SupportsFunctionCalling = supportsFunctionCalling.Value;
        SetVisionPatchMetadata(msg, maxNumPatches, poolingKernelSize);
        _llmMetadata = msg;

        bool hasOverrides = !string.IsNullOrEmpty(jinjaPromptTemplatePath) || !string.IsNullOrEmpty(minRuntimeVersion) || supportsThinking != null
            || supportsFunctionCalling != null || maxNumPatches != null || poolingKernelSize != null;
        var dataWriter = binary && !hasOverrides ? FileDataWriter(llmMetadataPath) : BytesDataWriter(msg.ToByteArray());
        _sections.Add(new SectionObject([.. additionalMetadata ?? []], AnySectionDataType.LlmMetadataProto, dataWriter));
        return this;
    }

    // _add_proto_metadata_section.
    private LitertLmFileBuilder AddProtoMetadataSection(string metadataPath, MessageParser parser, AnySectionDataType dataType, string label,
        IReadOnlyList<Metadata>? additionalMetadata)
    {
        if (!File.Exists(metadataPath)) throw new FileNotFoundException($"{label} metadata file not found: {metadataPath}");
        Action<Stream> dataWriter = IsBinaryProto(metadataPath, parser)
            ? FileDataWriter(metadataPath)
            : stream =>
            {
                var msg = parser.ParseFrom(ByteString.Empty);
                TextFormat.Merge(File.ReadAllText(metadataPath), msg);
                stream.Write(msg.ToByteArray());
            };
        _sections.Add(new SectionObject([.. additionalMetadata ?? []], dataType, dataWriter));
        return this;
    }

    /// <summary>Port of <c>add_executor_metadata</c>.</summary>
    public LitertLmFileBuilder AddExecutorMetadata(string executorMetadataPath, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasExecutorMetadata) throw new InvalidOperationException("Executor metadata already added.");
        _hasExecutorMetadata = true;
        return AddProtoMetadataSection(executorMetadataPath, ExecutorMetadata.Parser, AnySectionDataType.ExecutorMetadataProto, "Executor", additionalMetadata);
    }

    /// <summary>Port of <c>add_embedding_metadata</c>.</summary>
    public LitertLmFileBuilder AddEmbeddingMetadata(string embeddingMetadataPath, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasEmbeddingMetadata) throw new InvalidOperationException("Embedding metadata already added.");
        CheckNoCapabilityMetadataAdded("embedding");
        _hasEmbeddingMetadata = true;
        if (!File.Exists(embeddingMetadataPath)) throw new FileNotFoundException($"Embedding metadata file not found: {embeddingMetadataPath}");
        var msg = IsBinaryProto(embeddingMetadataPath, EmbeddingMetadata.Parser)
            ? EmbeddingMetadata.Parser.ParseFrom(File.ReadAllBytes(embeddingMetadataPath))
            : TextFormat.Parse<EmbeddingMetadata>(File.ReadAllText(embeddingMetadataPath));
        _embeddingMetadata = msg;
        _sections.Add(new SectionObject([.. additionalMetadata ?? []], AnySectionDataType.EmbeddingMetadataProto, BytesDataWriter(msg.ToByteArray())));
        return this;
    }

    /// <summary>Port of <c>add_speech2text_metadata</c>.</summary>
    public LitertLmFileBuilder AddSpeech2TextMetadata(string path, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasSpeech2TextMetadata) throw new InvalidOperationException("Speech2Text metadata already added.");
        CheckNoCapabilityMetadataAdded("speech2text");
        _hasSpeech2TextMetadata = true;
        return AddProtoMetadataSection(path, Speech2TextMetadata.Parser, AnySectionDataType.Speech2TextMetadataProto, "Speech2Text", additionalMetadata);
    }

    /// <summary>Port of <c>add_text2speech_metadata</c>.</summary>
    public LitertLmFileBuilder AddText2SpeechMetadata(string path, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasText2SpeechMetadata) throw new InvalidOperationException("Text2Speech metadata already added.");
        CheckNoCapabilityMetadataAdded("text2speech");
        _hasText2SpeechMetadata = true;
        return AddProtoMetadataSection(path, Text2SpeechMetadata.Parser, AnySectionDataType.Text2SpeechMetadataProto, "Text2Speech", additionalMetadata);
    }

    /// <summary>Port of <c>add_text2image_metadata</c>.</summary>
    public LitertLmFileBuilder AddText2ImageMetadata(string path, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasText2ImageMetadata) throw new InvalidOperationException("Text2Image metadata already added.");
        CheckNoCapabilityMetadataAdded("text2image");
        _hasText2ImageMetadata = true;
        return AddProtoMetadataSection(path, Text2ImageMetadata.Parser, AnySectionDataType.Text2ImageMetadataProto, "Text2Image", additionalMetadata);
    }

    /// <summary>Port of <c>add_any2any_metadata</c>.</summary>
    public LitertLmFileBuilder AddAny2AnyMetadata(string path, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (_hasAny2AnyMetadata) throw new InvalidOperationException("Any2Any metadata already added.");
        CheckNoCapabilityMetadataAdded("any2any");
        _hasAny2AnyMetadata = true;
        return AddProtoMetadataSection(path, Any2AnyMetadata.Parser, AnySectionDataType.Any2AnyMetadataProto, "Any2Any", additionalMetadata);
    }

    /// <summary>Port of <c>add_tflite_model</c>.</summary>
    public LitertLmFileBuilder AddTfLiteModel(string tfliteModelPath, ModelType modelType, string? backendConstraint = null,
        string? preferActivationType = null, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (!File.Exists(tfliteModelPath)) throw new FileNotFoundException($"Tflite model file not found: {tfliteModelPath}");
        var metadata = new List<Metadata> { new("model_type", ModelTypeKey(modelType), DType.String) };
        if (!string.IsNullOrEmpty(backendConstraint))
        {
            ValidateBackendConstraints(backendConstraint);
            metadata.Add(new Metadata("backend_constraint", backendConstraint.ToLowerInvariant(), DType.String));
        }
        if (!string.IsNullOrEmpty(preferActivationType))
        {
            Console.WriteLine($"Adding prefer_activation_type: {preferActivationType}");
            metadata.Add(new Metadata("prefer_activation_type", preferActivationType.ToLowerInvariant(), DType.String));
        }
        if (additionalMetadata is { Count: > 0 })
        {
            foreach (var item in additionalMetadata)
            {
                if (item.Key == "model_type") throw new ArgumentException("Model type metadata cannot be overridden.");
                if (item.Key == "backend_constraint") throw new ArgumentException("Backend constraint metadata cannot be overridden.");
            }
            metadata.AddRange(additionalMetadata);
        }
        _sections.Add(new SectionObject(metadata, AnySectionDataType.TFLiteModel, FileDataWriter(tfliteModelPath), tfliteModelPath));
        return this;
    }

    /// <summary>Port of <c>add_tflite_weights</c>.</summary>
    public LitertLmFileBuilder AddTfLiteWeights(string tfliteWeightsPath, ModelType modelType, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (!File.Exists(tfliteWeightsPath)) throw new FileNotFoundException($"Tflite weights file not found: {tfliteWeightsPath}");
        var metadata = new List<Metadata> { new("model_type", ModelTypeKey(modelType), DType.String) };
        if (additionalMetadata != null)
        {
            if (additionalMetadata.Any(m => m.Key == "model_type")) throw new ArgumentException("Model type metadata cannot be overridden.");
            metadata.AddRange(additionalMetadata);
        }
        _sections.Add(new SectionObject(metadata, AnySectionDataType.TFLiteWeights, FileDataWriter(tfliteWeightsPath), tfliteWeightsPath));
        return this;
    }

    // _prepare_tokenizer_metadata.
    private List<Metadata> PrepareTokenizerMetadata(ModelType? modelType, IReadOnlyList<Metadata>? additionalMetadata)
    {
        object? key = modelType != null ? ModelTypeKey(modelType.Value) : null;
        var metadata = new List<Metadata>();
        if (key != null) metadata.Add(new Metadata("model_type", key, DType.String));
        if (additionalMetadata is { Count: > 0 })
        {
            foreach (var item0 in additionalMetadata)
            {
                var item = item0;
                if (item.Key == "model_type")
                {
                    if (key != null) throw new ArgumentException("Model type metadata cannot be overridden.");
                    key = ModelTypeKey(ModelType.FromObject(item.Value));
                    // Integers are stored as their (possibly pending) wire string.
                    if (item.Value is int or long) item = item with { Value = key };
                }
                metadata.Add(item);
            }
        }
        CheckAndRecordTokenizer(key, _tokenizersByModelType);
        return metadata;
    }

    /// <summary>Port of <c>add_sentencepiece_tokenizer</c>.</summary>
    public LitertLmFileBuilder AddSentencePieceTokenizer(string spTokenizerPath, ModelType? modelType = null, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (!File.Exists(spTokenizerPath)) throw new FileNotFoundException($"Sentencepiece tokenizer file not found: {spTokenizerPath}");
        var metadata = PrepareTokenizerMetadata(modelType, additionalMetadata);
        _sections.Add(new SectionObject(metadata, AnySectionDataType.SpTokenizer, FileDataWriter(spTokenizerPath)));
        return this;
    }

    /// <summary>Port of <c>add_hf_tokenizer</c>: a tokenizer.json (compressed, after its 8-byte little-endian size) or
    /// an already compressed .zlib file (stored as is).</summary>
    public LitertLmFileBuilder AddHfTokenizer(string hfTokenizerPath, ModelType? modelType = null, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (!File.Exists(hfTokenizerPath)) throw new FileNotFoundException($"HF tokenizer file not found: {hfTokenizerPath}");
        var metadata = PrepareTokenizerMetadata(modelType, additionalMetadata);
        void WriteAndCompress(Stream stream)
        {
            byte[] content = File.ReadAllBytes(hfTokenizerPath);
            if (hfTokenizerPath.EndsWith(".zlib", StringComparison.Ordinal))
            {
                stream.Write(content);
                return;
            }
            if (!hfTokenizerPath.EndsWith(".json", StringComparison.Ordinal))
                throw new InvalidOperationException("HF tokenizer file must be either .json or .zlib format.");
            stream.Write(BitConverter.GetBytes((ulong)content.LongLength));
            stream.Write(ZlibCompress(content));
        }
        _sections.Add(new SectionObject(metadata, AnySectionDataType.HfTokenizerZlib, WriteAndCompress));
        return this;
    }

    // zlib.compress(content): a zlib stream at the default level (6).
    private static byte[] ZlibCompress(byte[] content)
    {
        var ms = new MemoryStream();
        using (var z = new ZLibStream(ms, new ZLibCompressionOptions { CompressionLevel = 6 }, leaveOpen: true)) z.Write(content);
        return ms.ToArray();
    }

    /// <summary>Port of <c>add_generic_binary_data</c>.</summary>
    public LitertLmFileBuilder AddGenericBinaryData(string genericBinaryDataPath, IReadOnlyList<Metadata>? additionalMetadata = null)
    {
        if (!File.Exists(genericBinaryDataPath)) throw new FileNotFoundException($"Generic binary data file not found: {genericBinaryDataPath}");
        _sections.Add(new SectionObject([.. additionalMetadata ?? []], AnySectionDataType.GenericBinaryData, FileDataWriter(genericBinaryDataPath)));
        return this;
    }

    /// <summary>Port of <c>set_backend_constraint</c>: sets (or, with null, clears) the backend_constraint metadata of
    /// the sections of <paramref name="modelType"/>.</summary>
    public LitertLmFileBuilder SetBackendConstraint(ModelType modelType, string? backendConstraint)
    {
        object target = ModelTypeKey(modelType);
        if (backendConstraint != null) ValidateBackendConstraints(backendConstraint);
        bool matched = false, hasUnresolvedPending = false;
        foreach (var section in _sections)
        {
            var sectionModelType = SectionModelType(section);
            if (sectionModelType == null) continue;
            if (sectionModelType is PendingModelType != target is PendingModelType)
            {
                hasUnresolvedPending = true;
                continue;
            }
            if (Equals(sectionModelType, target))
            {
                matched = true;
                section.Metadata = [.. section.Metadata.Where(m => m.Key != "backend_constraint")];
                if (backendConstraint != null) section.Metadata.Add(new Metadata("backend_constraint", backendConstraint.ToLowerInvariant(), DType.String));
            }
        }
        if (!matched)
        {
            if (hasUnresolvedPending)
                throw new ArgumentException("Cannot match an integer model_type against a string model_type before capability metadata is added; " +
                    "add the capability metadata first.");
            throw new KeyNotFoundException($"No section found with model_type {target}");
        }
        return this;
    }

    /// <summary>Port of <c>remove_backend_constraint</c>.</summary>
    public LitertLmFileBuilder RemoveBackendConstraint(ModelType modelType) => SetBackendConstraint(modelType, null);

    // ---- building ----

    /// <summary>Port of <c>build</c>: writes the LiteRT-LM file to <paramref name="stream"/>, which must be seekable.
    /// Integer model types of sections added before any capability metadata are resolved here.</summary>
    public ExternalizationSummary? Build(Stream stream, BuildOptions? options = null)
    {
        options ??= new BuildOptions();
        var (externalize, dedupe) = ResolveWeightExternalization(options.WeightsInModelGraph, options.DedupeSharedWeights);
        ResolvePendingModelTypes();
        if (options.ValidateMetadata) ValidateMetadata();
        if (externalize)
        {
            string workDir = options.ExternalizationWorkDir ?? Directory.CreateTempSubdirectory("litertlm_externalize_").FullName;
            try
            {
                var (sections, summary) = ExternalizeSections(workDir, options.NumElementsThreshold, options.WeightGroupName,
                    dedupe, options.MoeWeightsInModelGraph);
                BuildSections(stream, sections, options.SourceDateEpoch);
                return summary;
            }
            finally
            {
                if (options.ExternalizationWorkDir is null) Directory.Delete(workDir, recursive: true);
            }
        }
        BuildSections(stream, _sections, options.SourceDateEpoch);
        return null;
    }

    private const string WeightGroupModelTypeSeparator = ":";

    // _SHARED_WEIGHT_OWNER_MODEL_TYPES: models that own payloads shared across models when deduplicating external
    // weights (every runtime keeps their weights in host memory).
    private static readonly HashSet<string> SharedWeightOwnerModelTypes = ["tf_lite_embedder", "tf_lite_per_layer_embedder"];

    private static SectionObject WithSource(SectionObject section, string path) =>
        new(section.Metadata, section.DataType, FileDataWriter(path), path);

    /// <summary>Port of <c>_externalize_sections</c>: externalizes the TFLite sections and returns the sections in file
    /// order (models first, then the per-model weights) and a summary of the pass.</summary>
    internal (List<SectionObject> Sections, ExternalizationSummary Summary) ExternalizeSections(string workDir, int numElementsThreshold,
        string weightGroupName, bool dedupeSharedWeights = false, bool moeWeightsInModelGraph = true)
    {
        if (numElementsThreshold < 0) throw new ArgumentException("num_elements_threshold must be non-negative");
        if (string.IsNullOrEmpty(weightGroupName) || weightGroupName is "." or ".." || System.IO.Path.GetFileName(weightGroupName) != weightGroupName
            || weightGroupName.Contains('/'))
            throw new ArgumentException("weight_group_name must be a non-empty file name, not a path");

        Directory.CreateDirectory(workDir);
        string externalizedDir = System.IO.Path.Combine(workDir, "externalized");
        var weightsByModel = new Dictionary<string, SectionObject>();
        foreach (var section in _sections)
        {
            if (section.DataType != AnySectionDataType.TFLiteWeights) continue;
            string modelType = GetModelType(section) ?? throw new ArgumentException("TFLiteWeights section has no model_type");
            weightsByModel[modelType] = section;
        }

        var modelSections = new List<SectionObject>();
        var modelOrder = new List<string>();
        var seenModelTypes = new HashSet<string>();
        long newlyExternalizedBytes = 0;
        for (int sectionIndex = 0; sectionIndex < _sections.Count; sectionIndex++)
        {
            var section = _sections[sectionIndex];
            if (section.DataType == AnySectionDataType.TFLiteWeights) continue;
            string? modelType = GetModelType(section);
            if (section.DataType == AnySectionDataType.TFLiteModel)
            {
                if (modelType is null) throw new ArgumentException("TFLiteModel section has no model_type");
                if (!seenModelTypes.Add(modelType)) throw new ArgumentException($"Duplicate TFLiteModel model_type: {modelType}");
                if (section.SourcePath is null) throw new ArgumentException($"TFLiteModel {modelType} has no externalizable source path");
                modelOrder.Add(modelType);

                string inputModel = section.SourcePath;
                if (!File.Exists(inputModel)) throw new FileNotFoundException($"TFLiteModel data path does not exist: {inputModel}");
                weightsByModel.TryGetValue(modelType, out var existingWeightsSection);
                string? existingWeights = null;
                if (existingWeightsSection is not null)
                {
                    existingWeights = existingWeightsSection.SourcePath ?? throw new ArgumentException($"TFLiteWeights {modelType} has no source path");
                    if (!File.Exists(existingWeights)) throw new FileNotFoundException($"TFLiteWeights data path does not exist: {existingWeights}");
                }

                string outputDir = System.IO.Path.Combine(externalizedDir, $"section_{sectionIndex}_{modelType}");
                ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, weightGroupName, numElementsThreshold, existingWeights,
                    externalizeMoeWeights: !moeWeightsInModelGraph);
                string processedModel = System.IO.Path.Combine(outputDir, "model.tflite");
                string processedWeights = System.IO.Path.Combine(outputDir, weightGroupName);
                if (!File.Exists(processedModel) || !File.Exists(processedWeights))
                    throw new ArgumentException($"Externalizer output is incomplete for {modelType}");

                long existingSize = existingWeights is null ? 0 : new FileInfo(existingWeights).Length;
                long processedSize = new FileInfo(processedWeights).Length;
                if (processedSize < existingSize) throw new ArgumentException($"Externalizer dropped existing weights for {modelType}");
                newlyExternalizedBytes += processedSize - existingSize;

                if (processedSize != 0)
                {
                    section = WithSource(section, processedModel);
                    weightsByModel[modelType] = existingWeightsSection is not null
                        ? WithSource(existingWeightsSection, processedWeights)
                        : new SectionObject([new Metadata("model_type", modelType, DType.String)], AnySectionDataType.TFLiteWeights,
                            FileDataWriter(processedWeights), processedWeights);
                }
            }
            modelSections.Add(section);
        }

        int redirectedBuffers = 0;
        long deduplicatedBytes = 0;
        if (dedupeSharedWeights)
            (redirectedBuffers, deduplicatedBytes) = DedupeExternalWeights(modelSections, weightsByModel, modelOrder,
                System.IO.Path.Combine(workDir, "deduped"), weightGroupName);

        var orderedWeights = modelOrder.Where(weightsByModel.ContainsKey).Select(mt => weightsByModel[mt]).ToList();
        // Write the owners' sections first so that a streaming loader has the shared payloads in memory before it loads
        // the models referencing them (Python's list.sort is stable, as is OrderBy).
        if (dedupeSharedWeights) orderedWeights = [.. orderedWeights.OrderBy(s => !SharedWeightOwnerModelTypes.Contains(GetModelType(s)!))];
        return ([.. modelSections, .. orderedWeights],
            new ExternalizationSummary(modelOrder.Count, orderedWeights.Count, newlyExternalizedBytes, redirectedBuffers, deduplicatedBytes));
    }

    /// <summary>Port of <c>_dedupe_external_weights</c>: keeps each byte-identical external payload in one TFLiteWeights
    /// section (the embedders first, then by decreasing weights size); later models reference the owner's copy
    /// through the group <c>&lt;weight_group_name&gt;:&lt;owner model_type&gt;</c>.</summary>
    private static (int RedirectedBuffers, long DeduplicatedBytes) DedupeExternalWeights(List<SectionObject> modelSections,
        Dictionary<string, SectionObject> weightsByModel, List<string> modelOrder, string workDir, string weightGroupName)
    {
        static string SourcePath(SectionObject section) =>
            section.SourcePath ?? throw new ArgumentException($"Section {GetModelType(section)} has no source path");

        var sectionIndexByModel = new Dictionary<string, int>();
        for (int i = 0; i < modelSections.Count; i++)
            if (modelSections[i].DataType == AnySectionDataType.TFLiteModel) sectionIndexByModel[GetModelType(modelSections[i])!] = i;

        var candidates = modelOrder.Where(weightsByModel.ContainsKey)
            .OrderBy(mt => !SharedWeightOwnerModelTypes.Contains(mt))
            .ThenBy(mt => -new FileInfo(SourcePath(weightsByModel[mt])).Length)
            .ThenBy(mt => modelOrder.IndexOf(mt)).ToList();

        var owners = new Dictionary<ExternalizeTfliteFlatbuffer.WeightDigest, (string Group, long Offset, long Length)>();
        int redirectedBuffers = 0;
        long deduplicatedBytes = 0;
        foreach (string modelType in candidates)
        {
            int modelIndex = sectionIndexByModel[modelType];
            string modelPath = SourcePath(modelSections[modelIndex]);
            string weightsPath = SourcePath(weightsByModel[modelType]);
            var placements = ExternalizeTfliteFlatbuffer.CollectExternalWeightDigests(modelPath, weightsPath, weightGroupName);
            var redirects = placements.Keys.Where(owners.ContainsKey).ToDictionary(d => d, d => owners[d]);
            if (redirects.Count != 0)
            {
                string outputDir = System.IO.Path.Combine(workDir, modelType);
                var result = ExternalizeTfliteFlatbuffer.RedirectExternalWeights(modelPath, weightsPath, outputDir, weightGroupName, redirects);
                redirectedBuffers += result.RedirectedBuffers;
                deduplicatedBytes += result.RemovedBytes;
                modelPath = System.IO.Path.Combine(outputDir, "model.tflite");
                weightsPath = System.IO.Path.Combine(outputDir, weightGroupName);
                modelSections[modelIndex] = WithSource(modelSections[modelIndex], modelPath);
                if (new FileInfo(weightsPath).Length != 0)
                {
                    weightsByModel[modelType] = WithSource(weightsByModel[modelType], weightsPath);
                    placements = ExternalizeTfliteFlatbuffer.CollectExternalWeightDigests(modelPath, weightsPath, weightGroupName);
                }
                else
                {
                    weightsByModel.Remove(modelType);
                    placements = [];
                }
            }
            string ownerGroup = $"{weightGroupName}{WeightGroupModelTypeSeparator}{modelType}";
            foreach (var (digest, (offset, length)) in placements) owners.TryAdd(digest, (ownerGroup, offset, length));
        }
        return (redirectedBuffers, deduplicatedBytes);
    }

    // _with_external_weights_min_runtime_version.
    private List<SectionObject> WithExternalWeightsMinRuntimeVersion(List<SectionObject> sections)
    {
        if (!sections.Any(s => s.DataType == AnySectionDataType.TFLiteWeights)) return sections;
        var result = new List<SectionObject>();
        foreach (var section in sections)
        {
            IMessage? metadata = section.DataType switch
            {
                AnySectionDataType.LlmMetadataProto => _llmMetadata,
                AnySectionDataType.EmbeddingMetadataProto => _embeddingMetadata,
                _ => null,
            };
            string? current = metadata switch
            {
                LlmMetadata l => l.MinRuntimeVersion,
                EmbeddingMetadata e => e.MinRuntimeVersion,
                _ => null,
            };
            var s = section;
            if (metadata != null && (string.IsNullOrEmpty(current) || VersionLessThan(current, MinRuntimeVersionForExternalWeights)))
            {
                byte[] bytes = metadata switch
                {
                    LlmMetadata l => new LlmMetadata(l) { MinRuntimeVersion = MinRuntimeVersionForExternalWeights }.ToByteArray(),
                    EmbeddingMetadata e => new EmbeddingMetadata(e) { MinRuntimeVersion = MinRuntimeVersionForExternalWeights }.ToByteArray(),
                    _ => throw new InvalidOperationException(),
                };
                s = new SectionObject(section.Metadata, section.DataType, BytesDataWriter(bytes), section.SourcePath);
            }
            result.Add(s);
        }
        return result;
    }

    // _build_sections: packs the metadata and the section data and writes the LiteRT-LM file.
    private void BuildSections(Stream stream, List<SectionObject> sections, string? sourceDateEpoch)
    {
        sections = WithExternalWeightsMinRuntimeVersion(sections);
        // Write a new uuid and creation_timestamp, or keep the caller's when SOURCE_DATE_EPOCH is set.
        var populated = PopulateSystemMetadata(_systemMetadata, sourceDateEpoch);
        _systemMetadata.Clear();
        _systemMetadata.AddRange(populated);
        var systemMetadata = _systemMetadata.Select(m => m.ToKeyValuePair()).ToList();

        // The section items, reserving a 64-char sha256 placeholder on each section so the packed FlatBuffer size is
        // fixed; offsets get a non-zero (non-default) placeholder.
        var items = sections.Select(s => s.Metadata.Where(m => m.Key != "sha256").Select(m => m.ToKeyValuePair())
            .Append(new KeyValue("sha256", VDataType.StringValue, new string('0', 64))).ToList()).ToList();
        var begins = new ulong[sections.Count];
        var ends = new ulong[sections.Count];
        Array.Fill(begins, 1UL);
        Array.Fill(ends, 1UL);

        byte[] Pack()
        {
            var b = new FlatBufferBuilder(LitertlmCore.BlockSize);
            int system = LitertlmHeaderBuilder.PackVectorTable(b, [.. systemMetadata.Select(kv => LitertlmHeaderBuilder.PackKeyValuePair(b, kv))]);
            var objects = new int[sections.Count];
            for (int i = 0; i < sections.Count; i++)
                objects[i] = LitertlmHeaderBuilder.PackSectionObject(b, items[i], begins[i], ends[i], sections[i].DataType);
            int sectionMetadata = LitertlmHeaderBuilder.PackVectorTable(b, objects);
            b.Finish(LitertlmHeaderBuilder.PackLiteRTLMMetaData(b, system, sectionMetadata));
            return b.SizedByteArray();
        }

        int packedMetadataSize = Pack().Length;

        // Write the section data and record the section offsets.
        long offset = RoundUpToBlockSize(LitertlmCore.HeaderBeginByteOffset + packedMetadataSize);
        for (int i = 0; i < sections.Count; i++)
        {
            stream.Seek(offset, SeekOrigin.Begin);
            begins[i] = (ulong)offset;
            sections[i].DataWriter(stream);
            offset = stream.Position;
            ends[i] = (ulong)offset;
            // The SHA-256 of the written section data.
            items[i][^1] = new KeyValue("sha256", VDataType.StringValue, ComputeSha256ForRange(stream, (long)begins[i], (long)ends[i]));
            offset = RoundUpToBlockSize(offset);
        }

        // Go back and write the header and the updated metadata at the start of the output file.
        byte[] packed = Pack();
        if (packed.Length != packedMetadataSize) throw new InvalidOperationException("The packed header changed size.");
        stream.Seek(0, SeekOrigin.Begin);
        stream.Write(LitertlmCore.HeaderMagicBytes);
        stream.Write(BitConverter.GetBytes(LitertlmCore.LitertlmMajorVersion));
        stream.Write(BitConverter.GetBytes(LitertlmCore.LitertlmMinorVersion));
        stream.Write(BitConverter.GetBytes(LitertlmCore.LitertlmPatchVersion));
        WritePadding(stream, LitertlmCore.HeaderEndLocationByteOffset);
        stream.Write(BitConverter.GetBytes((ulong)(LitertlmCore.HeaderBeginByteOffset + packedMetadataSize)));
        stream.Write(packed);
        stream.Flush();
    }

    /// <summary>Port of <c>_compute_sha256_for_range</c>: the hex SHA-256 of the bytes [start, end) of the stream,
    /// read back from it (or, for a write-only file stream, from its file); the position is kept.</summary>
    internal static string ComputeSha256ForRange(Stream stream, long start, long end, int bufferSize = 1024 * 1024)
    {
        stream.Flush();
        long current = stream.Position;
        using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Stream read = stream.CanRead ? stream
            : stream is FileStream fs ? new FileStream(fs.Name, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)
            : throw new ArgumentException("The output stream must be readable to compute section hashes.");
        try
        {
            read.Seek(start, SeekOrigin.Begin);
            long remaining = end - start;
            var buffer = new byte[(int)Math.Min(bufferSize, Math.Max(remaining, 1))];
            while (remaining > 0)
            {
                int n = read.Read(buffer, 0, (int)Math.Min(buffer.Length, remaining));
                if (n == 0) break;
                hasher.AppendData(buffer, 0, n);
                remaining -= n;
            }
        }
        finally
        {
            if (!ReferenceEquals(read, stream)) read.Dispose();
        }
        stream.Seek(current, SeekOrigin.Begin);
        return Convert.ToHexStringLower(hasher.GetHashAndReset());
    }

    // _round_up_to_block_size.
    private static long RoundUpToBlockSize(long offset) => (offset + LitertlmCore.BlockSize - 1) & ~(long)(LitertlmCore.BlockSize - 1);

    // _validate_backend_constraints.
    private static void ValidateBackendConstraints(string backendConstraint)
    {
        foreach (var backend in backendConstraint.Split(',').Select(b => b.Trim().ToLowerInvariant()))
            if (!Backend.All.Contains(backend))
                throw new ArgumentException($"Invalid backend constraint: {backend}. Must be one of [{string.Join(", ", Backend.All.Select(b => $"'{b}'"))}]");
    }

    /// <summary>Port of <c>_is_binary_proto</c>: true if the file parses as a binary proto of the parser's type,
    /// false if it parses as a text proto, else an ArgumentException.</summary>
    internal static bool IsBinaryProto(string filepath, MessageParser parser)
    {
        if (!File.Exists(filepath)) throw new InvalidOperationException($"File {filepath} does not exist.");
        byte[] content = File.ReadAllBytes(filepath);
        try
        {
            parser.ParseFrom(content);
            return true;
        }
        catch (InvalidProtocolBufferException)
        {
            // Expected if the file is in text format.
        }
        var message = parser.ParseFrom(ByteString.Empty);
        try
        {
            TextFormat.Merge(new System.Text.UTF8Encoding(false, throwOnInvalidBytes: true).GetString(content), message);
            return false;
        }
        catch (Exception e) when (e is TextFormatParseException or System.Text.DecoderFallbackException)
        {
            throw new ArgumentException($"Failed to parse {message.Descriptor.Name} from {filepath}. Exception: {e.Message}", e);
        }
    }

    // _write_padding.
    private static void WritePadding(Stream stream, int blockSize)
    {
        long padding = (blockSize - stream.Position % blockSize) % blockSize;
        if (padding > 0) stream.Write(new byte[padding]);
    }

    // _resolve_path.
    private static string ResolvePath(string path, string? parentDir)
    {
        bool isAbs = System.IO.Path.IsPathRooted(path);
        if (!isAbs && string.IsNullOrEmpty(parentDir)) throw new ArgumentException("Parent directory is required for relative path.");
        string absPath = isAbs ? path : System.IO.Path.Combine(parentDir!, path);
        if (!File.Exists(absPath) && !Directory.Exists(absPath)) throw new FileNotFoundException($"File {absPath} does not exist.");
        return absPath;
    }

    /// <summary>Port of the module-level <c>unpack</c>: unpacks a LiteRT-LM file into <paramref name="outputDir"/>
    /// and returns the path of the model.toml written there.</summary>
    public static string UnpackFile(string litertlmPath, string outputDir, string? jinjaPromptTemplatePath = null)
    {
        LitertlmPeek.PeekLitertlmFile(litertlmPath, outputDir, TextWriter.Null, jinjaPromptTemplatePath);
        return System.IO.Path.Combine(outputDir, "model.toml");
    }

    /// <summary>Port of <c>pack_with_summary</c>.</summary>
    public static (string OutputPath, ExternalizationSummary? Summary) PackWithSummary(string tomlPath, string outputPath,
        string? jinjaPromptTemplatePath = null, BuildOptions? options = null)
    {
        options ??= new BuildOptions();
        // Check the weight placement options before reading any input.
        ResolveWeightExternalization(options.WeightsInModelGraph, options.DedupeSharedWeights);
        string? outputDir = System.IO.Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(outputDir)) Directory.CreateDirectory(outputDir);
        var builder = FromTomlFile(tomlPath, jinjaPromptTemplatePath);
        using var f = new FileStream(outputPath, FileMode.Create, FileAccess.ReadWrite);
        var summary = builder.Build(f, options);
        return (outputPath, summary);
    }

    /// <summary>Port of <c>pack</c>: packs a TOML configuration and the files it references into a LiteRT-LM file and
    /// returns the output path.</summary>
    public static string Pack(string tomlPath, string outputPath, string? jinjaPromptTemplatePath = null, BuildOptions? options = null) =>
        PackWithSummary(tomlPath, outputPath, jinjaPromptTemplatePath, options).OutputPath;
}
