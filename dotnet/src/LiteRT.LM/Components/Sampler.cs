// Port of runtime/components/sampler.h and runtime/components/top_p_cpu_sampler.{h,cc}.
using Litert.Lm.Proto;
using LiteRT;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>Sampler</c>: picks the next token ids from logits.</summary>
public abstract class Sampler
{
    /// <summary>Samples one id per row of <paramref name="logits"/> ([batch, seq, vocab]) into <paramref name="ids"/>
    /// ([batch, seq]), with optional scores, using one uniform per row.</summary>
    public abstract void SampleToIdAndScore(ReadOnlySpan<float> logits, Span<int> ids, Span<float> scores, ReadOnlySpan<float> uniforms);

    /// <summary>Port of <c>SampleToIdAndScoreBuffer</c> on host tensor buffers (float32 or float16 logits).</summary>
    public void SampleToIdAndScoreBuffer(TensorBuffer logits, TensorBuffer ids, TensorBuffer? scores, ReadOnlySpan<float> uniforms) =>
        SampleToIdAndScoreBuffer(logits, ids.AsSpan<int>(), scores != null ? scores.AsSpan<float>() : default, uniforms);

    /// <summary><see cref="SampleToIdAndScoreBuffer(TensorBuffer, TensorBuffer, TensorBuffer?, ReadOnlySpan{float})"/>
    /// with host spans for the ids ([batch, seq]) and the optional scores.</summary>
    public void SampleToIdAndScoreBuffer(TensorBuffer logits, Span<int> ids, Span<float> scores, ReadOnlySpan<float> uniforms)
    {
        ReadOnlySpan<float> l = logits.TensorType.ElementType switch
        {
            ElementType.Float32 => logits.AsSpan<float>(),
            ElementType.Float16 => ToFloat32(logits.AsSpan<Half>()),
            _ => throw LiteRtLmException.InvalidArgument("Unsupported logits data type for sampler."),
        };
        SampleToIdAndScore(l, ids, scores, uniforms);
    }

    private static float[] ToFloat32(ReadOnlySpan<Half> h)
    {
        var f = new float[h.Length];
        for (int i = 0; i < h.Length; i++) f[i] = (float)h[i];
        return f;
    }

    public abstract void UpdateConfig(SamplerParameters samplerParams, int batchSize);
    public virtual bool CanHandleInput => false;
    public virtual bool HandlesInput => false;
}

/// <summary>Port of <c>TopPSampler</c>: top-k then top-p sampling with temperature, on the CPU.</summary>
public sealed class TopPSampler : Sampler
{
    private int _k;
    private float _p, _temperature;
    private int _batchSize;
    private readonly int _sequenceSize;
    private bool _computeExactLogProbs;

    private TopPSampler(int k, float p, float temperature, int batchSize, int sequenceSize, bool computeExactLogProbs)
    {
        _k = k;
        _p = p;
        _temperature = temperature;
        _batchSize = batchSize;
        _sequenceSize = sequenceSize;
        _computeExactLogProbs = computeExactLogProbs;
    }

    private static void ValidateConfig(SamplerParameters.Types.Type type, int k, float p, float temperature, int batchSize, int sequenceSize)
    {
        SamplerParamsUtil.ValidateTopPSamplingParams(type, k, p, temperature);
        if (batchSize <= 0) throw LiteRtLmException.InvalidArgument("batch_size must be positive.");
        if (sequenceSize <= 0) throw LiteRtLmException.InvalidArgument("sequence_size must be positive.");
    }

    /// <summary>Port of <c>TopPSampler::Create</c>.</summary>
    public static TopPSampler Create(int k, float p, float temperature, int batchSize, int sequenceSize = 1, bool computeExactLogProbs = false)
    {
        ValidateConfig(SamplerParameters.Types.Type.TopP, k, p, temperature, batchSize, sequenceSize);
        return new TopPSampler(k, p, temperature, batchSize, sequenceSize, computeExactLogProbs);
    }

    public int BatchSize => _batchSize;

    /// <summary>Whether the scores are the exact log probabilities of the sampled tokens (ComputeExactLogProbs).</summary>
    public bool ComputeExactLogProbs => _computeExactLogProbs;

    public override void SampleToIdAndScore(ReadOnlySpan<float> logits, Span<int> ids, Span<float> scores, ReadOnlySpan<float> uniforms)
    {
        int rows = _batchSize * _sequenceSize;
        SamplerParamsUtil.ValidateUniforms(uniforms, rows);
        if (logits.Length % rows != 0)
            throw LiteRtLmException.InvalidArgument($"The input logits tensor must have the same batch size as the sampler, but got {logits.Length} values for {rows} rows");
        if (ids.Length < rows) throw LiteRtLmException.InvalidArgument("The output ids tensor is too small.");
        var sampled = SamplingCpuUtil.TopKTopPSampling(logits, _k, _p, _temperature, uniforms, _batchSize, _sequenceSize, out var sampledScores);
        for (int i = 0; i < _batchSize; i++)
            for (int j = 0; j < _sequenceSize; j++) ids[i * _sequenceSize + j] = sampled[i][j];
        if (scores.IsEmpty) return;
        if (scores.Length < rows) throw LiteRtLmException.InvalidArgument("The output scores tensor is too small.");
        int vocab = logits.Length / rows;
        for (int i = 0; i < _batchSize; i++)
            for (int j = 0; j < _sequenceSize; j++)
            {
                int idx = i * _sequenceSize + j, id = ids[idx];
                scores[idx] = _computeExactLogProbs && id >= 0 && id < vocab
                    ? ComputeTokenLogProb(logits.Slice(idx * vocab, vocab), id, _temperature)
                    : MathF.Log(sampledScores[i][j]);
            }
    }

    /// <summary>Port of <c>ComputeTokenLogProb</c>: log softmax of the sampled logit, in double precision.</summary>
    private static float ComputeTokenLogProb(ReadOnlySpan<float> logits, int sampledId, float temperature)
    {
        float temp = temperature <= 0.0f ? 1.0f : temperature;
        float maxLogit = logits[0];
        for (int v = 1; v < logits.Length; v++) if (logits[v] > maxLogit) maxLogit = logits[v];
        if (!float.IsFinite(maxLogit)) return logits[sampledId] == maxLogit ? 0.0f : float.NegativeInfinity;
        double sumExp = 0.0;
        for (int v = 0; v < logits.Length; v++) sumExp += Math.Exp((double)((logits[v] - maxLogit) / temp));
        if (!double.IsFinite(sumExp) || sumExp <= 0.0) return 0.0f;
        float logProb = (float)((double)(logits[sampledId] - maxLogit) / temp - Math.Log(sumExp));
        return Math.Min(0.0f, logProb);
    }

    public override void UpdateConfig(SamplerParameters samplerParams, int batchSize)
    {
        var n = SamplerParamsUtil.NormalizeSamplerParams(samplerParams);
        ValidateConfig(n.Type, n.K, n.P, n.Temperature, batchSize, _sequenceSize);
        _k = n.K;
        _p = n.P;
        _temperature = n.Temperature;
        _batchSize = batchSize;
        _computeExactLogProbs = n.ComputeExactLogProbs;
    }
}
