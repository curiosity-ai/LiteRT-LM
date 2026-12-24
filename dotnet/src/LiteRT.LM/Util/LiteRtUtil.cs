// Port of runtime/util/litert_util.{h,cc}: CreateEnvironment for the engine and the embedding engine (the LiteRT
// environment with the magic number options of the main model, MagicNumberConfigsHelper::GetLiteRtEnvOptions, and the
// accelerators to auto-register).
// Port notes:
// - The NPU options (dispatch / compiler plugin library directories, the NPU compiler cache: PopulateNpuOptions) are
//   not ported: the port's executors run on the CPU and its settings have no library directories.
// - The minimum logger severity (GetMinLogSeverity) is not ported: the port has no LiteRT logger.
// - GPU_ARTISAN and custom backends are not in the port's Backend; the engine settings have no sampler backend, so it
//   counts as unspecified.
// - ModelHasExternalWeights is not ported (only the Web's streaming upgrade uses it).
using LiteRT.LM.Components;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>OwnedEnvironment</c>: the environment and the helper that made its magic number options.</summary>
public sealed record OwnedEnvironment(MagicNumberConfigsHelper MagicNumberConfigsHelper, LiteRT.Environment Env);

/// <summary>Port of the functions of runtime/util/litert_util.h.</summary>
public static class LiteRtUtil
{
    /// <summary>Upstream <c>kDefaultMaxNumTokens</c> (engine_defaults.h).</summary>
    public const int DefaultMaxNumTokens = 4096;

    private static bool UsesNpu(Backend backend, Backend? visionBackend, Backend? audioBackend) =>
        backend == Backend.Npu || visionBackend == Backend.Npu || audioBackend == Backend.Npu;

    private static bool UsesGpu(Backend backend, Backend samplerBackend, Backend? visionBackend, Backend? audioBackend) =>
        backend == Backend.Gpu || samplerBackend == Backend.Gpu || visionBackend == Backend.Gpu || audioBackend == Backend.Gpu;

    // PopulateAutoRegisterAccelerators: restricts LiteRT's automatic accelerator registration to the accelerators
    // configured by the engine.
    private static void PopulateAutoRegisterAccelerators(Backend backend, Backend samplerBackend, Backend? visionBackend, Backend? audioBackend,
        List<EnvironmentOptions.Option> envOptions)
    {
        var accelerators = HardwareAccelerator.Cpu;
        if (UsesGpu(backend, samplerBackend, visionBackend, audioBackend)) accelerators |= HardwareAccelerator.Gpu;
        if (UsesNpu(backend, visionBackend, audioBackend)) accelerators |= HardwareAccelerator.Npu;
        envOptions.Add(new EnvironmentOptions.Option(EnvironmentOptions.Tag.AutoRegisterAccelerators, (long)accelerators));
    }

    /// <summary>The main executor's max_num_tokens as upstream's <c>EngineSettings::MaybeUpdateAndValidate</c> sets it
    /// before the environment is created (without an input prompt hint): the settings' value, else the model's
    /// metadata's, else <see cref="DefaultMaxNumTokens"/>. Port note: the port's engine runs a max_num_tokens of 0 at the
    /// model's own context size; the magic numbers of that context are replaced by this value's target.</summary>
    public static int ResolveMaxNumTokens(int settingsMaxNumTokens, int metadataMaxNumTokens)
    {
        if (settingsMaxNumTokens != 0) return settingsMaxNumTokens;
        // ((num_prompt_tokens + 1023) / kDefaultMaxNumTokens + 1) * kDefaultMaxNumTokens with no prompt tokens.
        int maxNumTokens = (1023 / DefaultMaxNumTokens + 1) * DefaultMaxNumTokens;
        return metadataMaxNumTokens > 0 ? metadataMaxNumTokens : maxNumTokens;
    }

    /// <summary>Port of <c>CreateEnvironment(EngineSettings&amp;, ModelResources*)</c>: the magic number options of the
    /// prefill-decode model of <paramref name="resources"/> (for the CPU and GPU, and for an NPU model without a
    /// TF_LITE_AUX model, which the generic compiler plugin compiles), unless the advanced settings turn
    /// <see cref="AdvancedSettings.ConfigureMagicNumbers"/> off, and the accelerators to auto-register.
    /// <paramref name="maxNumTokens"/> is the main executor's max_num_tokens (<see cref="ResolveMaxNumTokens"/>).</summary>
    public static OwnedEnvironment CreateEnvironment(EngineSettings engineSettings, ModelResources? resources, int maxNumTokens)
    {
        var backend = engineSettings.Backend;
        var envOptions = new List<EnvironmentOptions.Option>();
        var helper = new MagicNumberConfigsHelper();

        bool usesGenericNpuCompilerPlugin = false;
        if (resources != null && backend == Backend.Npu)
        {
            try
            {
                usesGenericNpuCompilerPlugin = resources.GetTFLiteModelBuffer(LlmModelType.TfLiteAux).IsEmpty;
            }
            catch (LiteRtLmException)
            {
                usesGenericNpuCompilerPlugin = true;
            }
        }

        if (resources != null && (backend == Backend.Cpu || backend == Backend.Gpu || usesGenericNpuCompilerPlugin))
        {
            var advanced = engineSettings.AdvancedSettings;
            if (advanced is null || advanced.ConfigureMagicNumbers)
            {
                var mainExecutorSettings = new LlmExecutorSettings
                {
                    Backend = backend, MaxNumTokens = maxNumTokens, NumThreads = engineSettings.NumThreads, AdvancedSettings = advanced,
                };
                envOptions = helper.GetLiteRtEnvOptions(resources, mainExecutorSettings);
            }
        }

        PopulateAutoRegisterAccelerators(backend, Backend.Unspecified, engineSettings.VisionBackend, engineSettings.AudioBackend, envOptions);
        return new OwnedEnvironment(helper, LiteRT.Environment.Create(envOptions));
    }

    /// <summary>Port of <c>CreateEnvironment(EmbeddingEngineSettings&amp;, ModelResources*)</c>: only the accelerators to
    /// auto-register (no magic numbers).</summary>
    public static OwnedEnvironment CreateEnvironment(EmbeddingEngineSettings engineSettings, ModelResources? resources)
    {
        _ = resources;
        var envOptions = new List<EnvironmentOptions.Option>();
        var helper = new MagicNumberConfigsHelper();
        PopulateAutoRegisterAccelerators(engineSettings.MainExecutorSettings.Backend, Backend.Unspecified,
            engineSettings.VisionExecutorSettings?.EncoderBackend, engineSettings.AudioExecutorSettings?.Backend, envOptions);
        return new OwnedEnvironment(helper, LiteRT.Environment.Create(envOptions));
    }
}
