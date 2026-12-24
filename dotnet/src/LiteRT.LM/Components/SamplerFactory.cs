// Port of runtime/components/sampler_factory.{h,cc}: CreateSampler (CreateCpuSampler) and UpdateOrRecreateSampler.
//
// Port note: the GPU samplers (top_k_opencl_sampler, top_k_webgpu_sampler, top_k_metal_sampler, loaded through their C
// APIs) are not ported. A GPU sampler request needs the same arguments as upstream (a LiteRT environment and the
// vocabulary size) and then falls back to the CPU sampler, as upstream does when no GPU sampler is available for the
// environment.
using Litert.Lm.Proto;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Components;

public static class SamplerFactory
{
    /// <summary>Port of <c>CreateCpuSampler</c>: a <see cref="TopPSampler"/> for TOP_P parameters, null for
    /// TYPE_UNSPECIFIED (the LLM executor samples).</summary>
    private static Sampler? CreateCpuSampler(int batchSize, int sequenceSize, SamplerParameters samplerParams) => samplerParams.Type switch
    {
        // Sampler type is unspecified. Assume the LLM Executor handles the sampling logic.
        SamplerParameters.Types.Type.Unspecified => null,
        SamplerParameters.Types.Type.TopP => TopPSampler.Create(samplerParams.K, samplerParams.P, samplerParams.Temperature, batchSize,
            sequenceSize, samplerParams.ComputeExactLogProbs),
        _ => throw LiteRtLmException.Unimplemented($"Sampler type: {(int)samplerParams.Type} not implemented yet."),
    };

    /// <summary>Port of <c>CreateSampler</c>: creates a sampler for <paramref name="backend"/> (CPU / GPU) with
    /// <paramref name="batchSize"/> rows of logits. <paramref name="env"/>, <paramref name="sequenceSize"/> (default 1)
    /// and <paramref name="vocabSize"/> are only used by the GPU backend. Returns null for TYPE_UNSPECIFIED parameters
    /// (the LLM executor handles the sampling).</summary>
    /// <exception cref="LiteRtLmException">Unimplemented for an unsupported sampler type, InvalidArgument for invalid
    /// parameters or an unsupported backend, Internal when a GPU sampler misses its environment or vocabulary size.</exception>
    public static Sampler? CreateSampler(Backend backend, int batchSize, SamplerParameters samplerParams, LiteRT.Environment? env = null,
        int? sequenceSize = null, int? vocabSize = null)
    {
        samplerParams = SamplerParamsUtil.NormalizeSamplerParams(samplerParams);
        int sequenceSizeValue = sequenceSize ?? 1;
        switch (backend)
        {
            case Backend.Gpu:
                if (env is null) throw LiteRtLmException.Internal("LiteRT environment is needed for GPU sampling.");
                if (vocabSize is null) throw LiteRtLmException.Internal("Vocabulary size is needed for GPU sampling.");
                // CreateGpuSampler: unspecified and unsupported types are decided before the GPU samplers are tried.
                if (samplerParams.Type == SamplerParameters.Types.Type.Unspecified) return null;
                if (samplerParams.Type != SamplerParameters.Types.Type.TopP)
                    throw LiteRtLmException.Unimplemented($"Sampler type: {(int)samplerParams.Type} not implemented yet.");
                // Port note: no GPU sampler is available (kUnavailable), so the sampler falls back to the CPU.
                System.Diagnostics.Trace.TraceWarning("GPU sampler unavailable (the port has no GPU samplers). Falling back to CPU sampling.");
                goto case Backend.Cpu;
            case Backend.Cpu:
                return CreateCpuSampler(batchSize, sequenceSizeValue, samplerParams);
            default:
                throw LiteRtLmException.InvalidArgument($"Unsupported backend: {backend}");
        }
    }

    /// <summary>Port of <c>UpdateOrRecreateSampler</c>: reconfigures <paramref name="sampler"/> with
    /// <paramref name="samplerParams"/>. If the sampler is null or the parameters' top-k exceeds
    /// <paramref name="maxTopK"/> (the capacity of a GPU sampler), it is first recreated with
    /// <see cref="CreateSampler"/> and <paramref name="maxTopK"/> is updated; if recreation fails, both are left
    /// unchanged.</summary>
    public static void UpdateOrRecreateSampler(ref Sampler? sampler, ref int maxTopK, Backend backend, int batchSize,
        SamplerParameters samplerParams, LiteRT.Environment? env = null, int? sequenceSize = null, int? vocabSize = null)
    {
        var normalized = SamplerParamsUtil.NormalizeSamplerParams(samplerParams);
        if (sampler is null || normalized.K > maxTopK)
        {
            var newSampler = CreateSampler(backend, batchSize, normalized, env, sequenceSize, vocabSize)
                ?? throw LiteRtLmException.Internal($"No sampler for sampler type {(int)samplerParams.Type}");
            sampler = newSampler;
            maxTopK = normalized.K;
        }
        sampler.UpdateConfig(normalized, batchSize);
    }
}
