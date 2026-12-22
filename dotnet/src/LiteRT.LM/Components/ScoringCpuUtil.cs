// Port of runtime/components/scoring_cpu_util.{h,cc}.
namespace LiteRT.LM.Components;

public static class ScoringCpuUtil
{
    /// <summary>
    /// Port of <c>ComputeLogLikelihood</c>: per batch row, log softmax(logits / temperature) of the given id, computed
    /// over the whole vocabulary in upstream's order (top-k with k = vocab keeps the ids in order).
    /// </summary>
    public static float[] ComputeLogLikelihood(ReadOnlySpan<float> logits, ReadOnlySpan<int> sampledIds, float temperature)
    {
        int batch = sampledIds.Length;
        int vocab = logits.Length / batch;
        foreach (int id in sampledIds)
            if (id < 0 || id >= vocab) throw LiteRtLmException.InvalidArgument($"Invalid sampled id: {id}");
        var all = SamplingCpuUtil.TopKTokenIds(logits, vocab, batch, 1);
        var flat = new int[batch * vocab];
        for (int b = 0; b < batch; b++) all[b].CopyTo(flat, b * vocab);
        var probabilities = SamplingCpuUtil.Softmax(logits, flat, temperature, batch, 1, out _);
        var confidence = new float[batch];
        for (int b = 0; b < batch; b++)
        {
            int index = Array.IndexOf(all[b], sampledIds[b]);
            if (index < 0) throw LiteRtLmException.Internal("Sampled ID not found in top-k tokens");
            confidence[b] = MathF.Log(probabilities[b][index]);
        }
        return confidence;
    }
}
