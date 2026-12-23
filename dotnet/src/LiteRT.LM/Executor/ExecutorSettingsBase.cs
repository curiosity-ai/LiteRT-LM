// Port of the parts of runtime/executor/executor_settings_base.{h,cc} that the embedding engine uses: the activation
// data type and its preference waterfall, the backend names and defaults.
// Port note: upstream's ExecutorSettingsBase is a base class; the port's executor settings classes implement
// IExecutorSettingsBase (their backends differ: the vision settings' base backend is the encoder's).
namespace LiteRT.LM.Executor;

/// <summary>Port of <c>ActivationDataType</c>.</summary>
public enum ActivationDataType { Float32, Float16, Int16, Int8 }

/// <summary>The backend names and defaults of executor_settings_base.{h,cc}.</summary>
public static class ExecutorSettingsUtil
{
    /// <summary>Port of <c>GetBackendString</c>.</summary>
    public static string GetBackendString(Backend backend) => backend switch
    {
        Backend.Cpu => "CPU",
        Backend.Gpu => "GPU",
        Backend.Npu => "NPU",
        _ => "UNSPECIFIED",
    };

    /// <summary>Port of <c>GetDefaultBackend</c>: the CPU (native builds).</summary>
    public static Backend GetDefaultBackend() => Backend.Cpu;

    /// <summary>Port of <c>LoadsSingleVisionSignatureByDefault</c>: on native builds, when the vision encoder runs on
    /// the NPU.</summary>
    public static bool LoadsSingleVisionSignatureByDefault(Backend visionEncoderBackend) => visionEncoderBackend == Backend.Npu;

    /// <summary>Port of <c>GetActivationDataTypeFromString</c>.</summary>
    public static ActivationDataType GetActivationDataTypeFromString(string s) => s.ToLowerInvariant() switch
    {
        "fp32" or "float32" or "fp32_fp16" => ActivationDataType.Float32,
        "fp16" or "float16" => ActivationDataType.Float16,
        "int16" => ActivationDataType.Int16,
        "int8" => ActivationDataType.Int8,
        _ => throw LiteRtLmException.InvalidArgument(
            $"Unsupported activation data type: {s}. Supported activation data types are: [FLOAT32, FLOAT16, INT16, INT8]"),
    };
}

/// <summary>Port of the activation / cache members of <c>ExecutorSettingsBase</c>.</summary>
public interface IExecutorSettingsBase
{
    /// <summary>Port of <c>GetBackend</c>.</summary>
    Backend Backend { get; }

    /// <summary>Port of <c>GetActivationDataType</c> / <c>SetActivationDataType</c>.</summary>
    ActivationDataType? ActivationDataType { get; set; }

    /// <summary>Port of <c>IsMixedPrecisionEnabled</c> / <c>SetEnableMixedPrecision</c>.</summary>
    bool EnableMixedPrecision { get; set; }

    /// <summary>Port of <c>fp16_fp32_accum_</c>.</summary>
    bool Fp16Fp32Accum { get; set; }

    /// <summary>Port of <c>GetCacheDir</c> / <c>SetCacheDir</c>.</summary>
    string CacheDir { get; set; }
}

/// <summary>The ExecutorSettingsBase methods over <see cref="IExecutorSettingsBase"/>.</summary>
public static class ExecutorSettingsBaseExtensions
{
    /// <summary>Port of <c>ApplyActivationPreference</c>: a model's preferred activation type, unless one is set.</summary>
    public static void ApplyActivationPreference(this IExecutorSettingsBase settings, string preference)
    {
        if (settings.ActivationDataType.HasValue) return;
        if (string.Equals(preference, "fp16_fp32_accum", StringComparison.OrdinalIgnoreCase))
        {
            settings.ActivationDataType = Executor.ActivationDataType.Float32;
            settings.Fp16Fp32Accum = !settings.EnableMixedPrecision;
            return;
        }
        settings.ActivationDataType = ExecutorSettingsUtil.GetActivationDataTypeFromString(preference);
        if (string.Equals(preference, "fp32_fp16", StringComparison.OrdinalIgnoreCase)) settings.EnableMixedPrecision = true;
    }

    /// <summary>Port of <c>UsesGpuFp16WithFp32Accum</c>.</summary>
    public static bool UsesGpuFp16WithFp32Accum(this IExecutorSettingsBase settings) =>
        settings.Backend == Backend.Gpu && settings.Fp16Fp32Accum && !settings.EnableMixedPrecision;
}
