// Port of runtime/engine/embedding_engine_settings.{h,cc}: the settings of the embedding engine (its text encoder,
// vision and audio executor settings, input length bounds, vision tokens per image, metadata, benchmark parameters),
// the resolution of their defaults from the model and their validation.
// Port note: statuses are exceptions (Validate throws InvalidArgument where upstream returns it).
using Litert.Lm.Proto;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Embedding;
using LiteRT.LM.Executor.Vision;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>EmbeddingEngineSettings</c>.</summary>
public sealed class EmbeddingEngineSettings
{
    private EmbeddingEngineSettings(EmbeddingExecutorSettings mainExecutorSettings, VisionExecutorSettings? visionExecutorSettings,
        AudioExecutorSettings? audioExecutorSettings)
    {
        MainExecutorSettings = mainExecutorSettings;
        VisionExecutorSettings = visionExecutorSettings;
        AudioExecutorSettings = audioExecutorSettings;
    }

    /// <summary>Port of <c>CreateDefault</c>: an unspecified backend is the default backend (the CPU); the vision and
    /// audio settings are created for the backends given (their adapters on the CPU).</summary>
    public static EmbeddingEngineSettings CreateDefault(ModelAssets modelAssets, Backend backend = Backend.Unspecified,
        Backend? visionBackend = null, Backend? audioBackend = null)
    {
        if (backend == Backend.Unspecified) backend = ExecutorSettingsUtil.GetDefaultBackend();
        var main = EmbeddingExecutorSettings.CreateDefault(modelAssets, backend);
        var vision = visionBackend is Backend v ? new VisionExecutorSettings { EncoderBackend = v, AdapterBackend = Backend.Cpu } : null;
        var audio = audioBackend is Backend a ? new AudioExecutorSettings { Backend = a, AdapterBackend = Backend.Cpu } : null;
        return new EmbeddingEngineSettings(main, vision, audio);
    }

    /// <summary>Port of <c>GetMaxInputLength</c> / <c>SetMaxInputLength</c>.</summary>
    public int? MaxInputLength { get; set; }

    /// <summary>Port of <c>GetMinInputLength</c> / <c>SetMinInputLength</c>.</summary>
    public int? MinInputLength { get; set; }

    /// <summary>Port of <c>GetVisionTokensPerImage</c> / <c>SetVisionTokensPerImage</c>.</summary>
    public int? VisionTokensPerImage { get; set; }

    /// <summary>Port of <c>GetMinVisionTokensPerImage</c> / <c>SetMinVisionTokensPerImage</c>.</summary>
    public int? MinVisionTokensPerImage { get; set; }

    /// <summary>Port of <c>GetLazyLoadMultimodalEncoders</c> / <c>SetLazyLoadMultimodalEncoders</c>: compile the vision
    /// and audio encoders on their first use (and allow unloading them).</summary>
    public bool LazyLoadMultimodalEncoders { get; set; }

    /// <summary>Port of <c>GetMainExecutorSettings</c> / <c>GetMutableMainExecutorSettings</c>.</summary>
    public EmbeddingExecutorSettings MainExecutorSettings { get; }

    /// <summary>Port of <c>GetVisionExecutorSettings</c> / <c>GetMutableVisionExecutorSettings</c>.</summary>
    public VisionExecutorSettings? VisionExecutorSettings { get; set; }

    /// <summary>Port of <c>GetAudioExecutorSettings</c> / <c>GetMutableAudioExecutorSettings</c>.</summary>
    public AudioExecutorSettings? AudioExecutorSettings { get; set; }

    /// <summary>Port of <c>GetBenchmarkParams</c>.</summary>
    public BenchmarkParams? BenchmarkParams { get; private set; }

    /// <summary>Port of <c>IsBenchmarkEnabled</c>.</summary>
    public bool IsBenchmarkEnabled => BenchmarkParams is not null;

    /// <summary>Port of <c>GetMutableBenchmarkParams</c>: enables benchmarking.</summary>
    public BenchmarkParams GetMutableBenchmarkParams() => BenchmarkParams ??= new BenchmarkParams();

    /// <summary>Port of <c>GetEmbeddingMetadata</c>.</summary>
    public EmbeddingMetadata? EmbeddingMetadata { get; private set; }

    /// <summary>Port of <c>GetMutableEmbeddingMetadata</c>: the caller's metadata (which wins over the model's).</summary>
    public EmbeddingMetadata GetMutableEmbeddingMetadata() => EmbeddingMetadata ??= new EmbeddingMetadata();

    /// <summary>Sets the caller's metadata (upstream assigns <c>GetMutableEmbeddingMetadata()</c>).</summary>
    public void SetEmbeddingMetadata(EmbeddingMetadata? metadata) => EmbeddingMetadata = metadata;

    /// <summary>Port of <c>ResolveActivationDataType</c>: the caller's setting, else the model's preferred activation
    /// type, else FLOAT16 on the GPU.</summary>
    private static void ResolveActivationDataType(IExecutorSettingsBase executorSettings, string? preferActivationType)
    {
        if (executorSettings.ActivationDataType.HasValue) return;
        if (!string.IsNullOrEmpty(preferActivationType))
        {
            executorSettings.ApplyActivationPreference(preferActivationType);
            return;
        }
        if (executorSettings.Backend == Backend.Gpu) executorSettings.ActivationDataType = ActivationDataType.Float16;
    }

    private static void ValidateBackendConstraint(IExecutorSettingsBase executorSettings, string? backendConstraint, string modalityName)
    {
        if (string.IsNullOrEmpty(backendConstraint)) return;
        string backendStr = ExecutorSettingsUtil.GetBackendString(executorSettings.Backend);
        bool found = backendConstraint.Split(',').Any(c => string.Equals(c.Trim(), backendStr, StringComparison.OrdinalIgnoreCase));
        if (!found)
            throw LiteRtLmException.InvalidArgument(
                $"{modalityName} backend constraint mismatch. Model requires one of [{backendConstraint}] but {modalityName} backend is {backendStr}");
    }

    /// <summary>Port of <c>IsDirectoryWritable</c> (file_util): an existing directory a file can be created in.</summary>
    private static bool IsDirectoryWritable(string dir)
    {
        if (!Directory.Exists(dir)) return false;
        try
        {
            string probe = Path.Combine(dir, $".litert_lm_write_probe_{Guid.NewGuid():N}");
            using (File.Create(probe, 1, FileOptions.DeleteOnClose)) { }
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static void ValidateCacheDir(string cacheDir)
    {
        if (cacheDir.Length == 0 || cacheDir == ":nocache" || cacheDir == ":memory") return;
        if (!IsDirectoryWritable(cacheDir)) throw LiteRtLmException.InvalidArgument($"Cache directory does not exist or is not writable: {cacheDir}");
    }

    private static void ValidateInputLengths(int? minInputLength, int? maxInputLength)
    {
        if (maxInputLength is int max && max <= 0) throw LiteRtLmException.InvalidArgument($"max_input_length must be positive, got: {max}");
        if (minInputLength is int min && min < 0) throw LiteRtLmException.InvalidArgument($"min_input_length must be non-negative, got: {min}");
        if (minInputLength is int lo && maxInputLength is int hi && lo > hi)
            throw LiteRtLmException.InvalidArgument($"min_input_length ({lo}) cannot be greater than max_input_length ({hi})");
    }

    private static void ValidateMinVisionTokensPerImage(int? minVisionTokensPerImage, int? visionTokensPerImage)
    {
        if (minVisionTokensPerImage is not int min) return;
        if (min < 0) throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image must be non-negative, got: {min}");
        if (visionTokensPerImage is int v && min > v)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image ({min}) cannot be greater than vision_tokens_per_image ({v})");
    }

    /// <summary>Port of <c>ResolveDefaults</c>: adopts the model's metadata unless the caller set one, defaults the input
    /// length bounds from it and resolves the activation data types.</summary>
    public void ResolveDefaults(EmbeddingMetadata? metadataFromFile = null, string? textPreferActivationType = null,
        string? visionPreferActivationType = null, string? audioPreferActivationType = null)
    {
        // Unlike the LLM engine, metadata supplied by the caller wins over the model's.
        if (metadataFromFile is not null && EmbeddingMetadata is null) EmbeddingMetadata = metadataFromFile.Clone();
        if (EmbeddingMetadata is { } metadata)
        {
            if (!MinInputLength.HasValue && metadata.HasMinInputLength) MinInputLength = metadata.MinInputLength;
            if (!MaxInputLength.HasValue && metadata.HasMaxInputLength) MaxInputLength = metadata.MaxInputLength;
        }
        ResolveActivationDataType(MainExecutorSettings, textPreferActivationType);
        if (VisionExecutorSettings is not null) ResolveActivationDataType(VisionExecutorSettings, visionPreferActivationType);
        if (AudioExecutorSettings is not null) ResolveActivationDataType(AudioExecutorSettings, audioPreferActivationType);
    }

    /// <summary>Port of <c>Validate</c>: the backends against the model's constraints, the cache directories, the input
    /// lengths and the vision token bounds.</summary>
    public void Validate(string? textBackendConstraint = null, string? visionBackendConstraint = null, string? audioBackendConstraint = null)
    {
        ValidateBackendConstraint(MainExecutorSettings, textBackendConstraint, "Main");
        if (VisionExecutorSettings is not null) ValidateBackendConstraint(VisionExecutorSettings, visionBackendConstraint, "Vision");
        if (AudioExecutorSettings is not null) ValidateBackendConstraint(AudioExecutorSettings, audioBackendConstraint, "Audio");
        ValidateCacheDir(MainExecutorSettings.CacheDir);
        if (VisionExecutorSettings is not null) ValidateCacheDir(VisionExecutorSettings.CacheDir);
        if (AudioExecutorSettings is not null) ValidateCacheDir(AudioExecutorSettings.CacheDir);
        ValidateInputLengths(MinInputLength, MaxInputLength);
        ValidateMinVisionTokensPerImage(MinVisionTokensPerImage, VisionTokensPerImage);
    }

    /// <summary>Port of <c>operator&lt;&lt;</c>.</summary>
    public override string ToString()
    {
        var sb = new System.Text.StringBuilder();
        sb.Append("EmbeddingEngineSettings: \n");
        sb.Append(MainExecutorSettings).Append('\n');
        if (VisionExecutorSettings is not null)
            sb.Append($"encoder_backend: {ExecutorSettingsUtil.GetBackendString(VisionExecutorSettings.EncoderBackend)}\n").Append('\n');
        if (AudioExecutorSettings is not null)
            sb.Append($"backend: {ExecutorSettingsUtil.GetBackendString(AudioExecutorSettings.Backend)}\n").Append('\n');
        sb.Append("LazyLoadMultimodalEncoders: ").Append(LazyLoadMultimodalEncoders ? "true" : "false").Append('\n');
        return sb.ToString();
    }
}
