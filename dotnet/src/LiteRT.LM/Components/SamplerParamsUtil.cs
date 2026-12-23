// Port of runtime/components/sampler_params_util.{h,cc} and runtime/components/sampling_uniforms.{h,cc}.
using Litert.Lm.Proto;

namespace LiteRT.LM.Components;

public static class SamplerParamsUtil
{
    /// <summary>Port of <c>NormalizeSamplerParams</c>: GREEDY and TOP_K become the TOP_P parameters they mean.</summary>
    public static SamplerParameters NormalizeSamplerParams(SamplerParameters sampler)
    {
        var p = sampler.Clone();
        switch (p.Type)
        {
            case SamplerParameters.Types.Type.Greedy:
                p.Type = SamplerParameters.Types.Type.TopP;
                p.K = 1;
                p.P = 0.0f;
                p.Temperature = 1.0f;
                break;
            case SamplerParameters.Types.Type.TopK:
                p.Type = SamplerParameters.Types.Type.TopP;
                p.P = 1.0f;
                break;
        }
        return p;
    }

    /// <summary>Port of <c>ValidateTopPSamplingParams</c>.</summary>
    public static void ValidateTopPSamplingParams(SamplerParameters.Types.Type type, int k, float p, float temperature)
    {
        if (type != SamplerParameters.Types.Type.Unspecified && type != SamplerParameters.Types.Type.TopP)
            throw LiteRtLmException.Unimplemented($"Sampler type: {(int)type} not implemented yet.");
        if (k <= 0) throw LiteRtLmException.InvalidArgument("k must be positive.");
        if (!(p >= 0.0f && p <= 1.0f)) throw LiteRtLmException.InvalidArgument("p must be in [0, 1].");
        if (!(temperature >= 0.0f && float.IsFinite(temperature)))
            throw LiteRtLmException.InvalidArgument($"Temperature must be >= 0 and finite, but got {temperature}");
    }

    /// <summary>Port of <c>SamplerParamsEquivalent</c>: whether two (optional) sampler configurations sample alike; unset
    /// or TYPE_UNSPECIFIED parameters are only equivalent to each other.</summary>
    public static bool SamplerParamsEquivalent(SamplerParameters? a, SamplerParameters? b, bool ignoreSeed)
    {
        static bool IsDefault(SamplerParameters? p) => p is null || p.Type == SamplerParameters.Types.Type.Unspecified;
        bool aDefault = IsDefault(a), bDefault = IsDefault(b);
        if (aDefault || bDefault) return aDefault == bDefault;
        var na = NormalizeSamplerParams(a!);
        var nb = NormalizeSamplerParams(b!);
        return na.Type == nb.Type && na.K == nb.K && na.P == nb.P && na.Temperature == nb.Temperature && (ignoreSeed || na.Seed == nb.Seed) &&
               na.Backend == nb.Backend && na.ComputeExactLogProbs == nb.ComputeExactLogProbs;
    }

    /// <summary>Port of <c>GreedySamplerParams</c>.</summary>
    public static SamplerParameters GreedySamplerParams() =>
        new() { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.0f, Temperature = 1.0f, Seed = 0 };

    /// <summary>Port of <c>DrawUniforms</c>: one uniform in [0, 1) per row, clamped below 1 as a float.</summary>
    public static void DrawUniforms(MinstdEngine rng, Span<float> uniforms)
    {
        const float maxUniform = 0.99999994f; // 0x1.fffffep-1f
        for (int i = 0; i < uniforms.Length; i++) uniforms[i] = Math.Min((float)rng.UniformReal(0.0, 1.0), maxUniform);
    }

    /// <summary>Port of <c>SamplingDrawsUniforms</c>.</summary>
    public static bool SamplingDrawsUniforms(SamplerParameters p) => p.Type != SamplerParameters.Types.Type.Greedy && p.K > 1;

    /// <summary>Port of <c>DrawSamplingUniforms</c>.</summary>
    public static void DrawSamplingUniforms(SamplerParameters p, MinstdEngine? rng, Span<float> uniforms)
    {
        if (!SamplingDrawsUniforms(p))
        {
            uniforms.Clear();
            return;
        }
        if (rng == null) throw LiteRtLmException.FailedPrecondition("Sampling that isn't greedy needs the session's random state.");
        DrawUniforms(rng, uniforms);
    }

    /// <summary>Port of <c>ValidateUniforms</c>.</summary>
    public static void ValidateUniforms(ReadOnlySpan<float> uniforms, int expectedCount)
    {
        if (expectedCount <= 0) throw LiteRtLmException.Internal("expected_count must be positive.");
        if (uniforms.Length != expectedCount)
            throw LiteRtLmException.InvalidArgument($"Expected {expectedCount} uniform values, but got {uniforms.Length}.");
        foreach (float u in uniforms)
            if (!(u >= 0.0f && u < 1.0f)) throw LiteRtLmException.InvalidArgument($"Uniform values must be in [0, 1), but got {u}.");
    }
}
