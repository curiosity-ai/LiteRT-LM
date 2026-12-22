// Port of runtime/components/sampling_cpu_util.{h,cc}: top-k selection, softmax and top-k/top-p sampling on CPU.
// std::sort / nth_element / heap calls use the libc++ ports (Internal/LibcxxAlgorithms.cs) so that ties resolve as in
// LiteRT-LM's released, libc++-built binaries.
using System.Numerics.Tensors;
using LiteRT.LM.Internal;

namespace LiteRT.LM.Components;

public static class SamplingCpuUtil
{
    // std::numeric_limits<float / double>::epsilon() (.NET's float.Epsilon is the smallest denormal instead).
    private const float FltEpsilon = 1.1920929E-07f;
    private const double DblEpsilon = 2.220446049250313E-16;

    private struct LogitIndex
    {
        public float Logit;
        public int Index;
    }

    /// <summary>The min-heap comparator of <c>TopKMinHeapRow</c>.</summary>
    private readonly struct MinHeapLess(bool lowestIndexWinsTies) : IStdLess<LogitIndex>
    {
        public bool Less(in LogitIndex l, in LogitIndex r) =>
            lowestIndexWinsTies && l.Logit == r.Logit ? l.Index < r.Index : l.Logit > r.Logit;
    }

    private readonly struct LogitDescIndexAsc : IStdLess<LogitIndex>
    {
        public bool Less(in LogitIndex a, in LogitIndex b) => a.Logit != b.Logit ? a.Logit > b.Logit : a.Index < b.Index;
    }

    private readonly struct DescLogit(float[] row) : IStdLess<int>
    {
        public bool Less(in int i1, in int i2) => row[i1] > row[i2];
    }

    /// <summary>Port of <c>MaxElement</c>: the first index of the largest logit.</summary>
    public static int MaxElement(ReadOnlySpan<float> logits)
    {
        if (logits.Length <= 0) return 0;
        float m = TensorPrimitives.Max(logits);
        if (!float.IsNaN(m))
        {
            // Upstream only replaces the running maximum when a value is strictly greater, so the first maximum wins.
            int idx = logits.IndexOf(m);
            if (idx >= 0) return idx;
        }
        // Port note: with NaN logits, the scalar comparison chain (NaN never compares greater) gives the result.
        float max = logits[0];
        int maxIdx = 0;
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] > max) { max = logits[i]; maxIdx = i; }
        return maxIdx;
    }

    private static void TopKMinHeapRow(ReadOnlySpan<float> logits, int actualK, bool lowestIndexWinsTies, Span<LogitIndex> minHeap, Span<int> outIndices)
    {
        if (actualK <= 0) return;
        var comp = new MinHeapLess(lowestIndexWinsTies);
        for (int i = 0; i < actualK; i++) minHeap[i] = new LogitIndex { Logit = logits[i], Index = i };
        var heap = minHeap[..actualK];
        LibcxxAlgorithms.MakeHeap(heap, comp);
        float threshold = heap[0].Logit;
        for (int i = actualK; i < logits.Length; i++)
        {
            float val = logits[i];
            if (val > threshold)
            {
                LibcxxAlgorithms.PopHeap(heap, comp);
                heap[^1] = new LogitIndex { Logit = val, Index = i };
                LibcxxAlgorithms.PushHeap(heap, comp);
                threshold = heap[0].Logit;
            }
        }
        LibcxxAlgorithms.Sort(heap, new LogitDescIndexAsc());
        for (int idx = 0; idx < actualK; idx++) outIndices[idx] = heap[idx].Index;
    }

    /// <summary>Port of <c>TopKTokenIds</c>: per row, the k ids of the largest logits (row-major [batch][seq * k]).</summary>
    public static int[][] TopKTokenIds(ReadOnlySpan<float> logits, int k, int batchSize, int sequenceSize)
    {
        if (logits.Length % (batchSize * sequenceSize) != 0)
            throw LiteRtLmException.InvalidArgument($"Logits vector size must be a multiple of batch size * sequence_size. But got {logits.Length} and {batchSize} * {sequenceSize}.");
        int vocab = logits.Length / (batchSize * sequenceSize);
        var output = new int[batchSize][];
        for (int b = 0; b < batchSize; b++) output[b] = new int[sequenceSize * k];
        if (k == 1)
        {
            for (int b = 0; b < batchSize; b++)
                for (int s = 0; s < sequenceSize; s++)
                    output[b][s] = MaxElement(logits.Slice((b * sequenceSize + s) * vocab, vocab));
        }
        else if (k <= 1024)
        {
            int actualK = Math.Min(k, vocab);
            var minHeap = new LogitIndex[actualK];
            for (int b = 0; b < batchSize; b++)
                for (int s = 0; s < sequenceSize; s++)
                    TopKMinHeapRow(logits.Slice((b * sequenceSize + s) * vocab, vocab), actualK, false, minHeap, output[b].AsSpan(s * k));
        }
        else
        {
            // std::nth_element(indices, indices + k, end) on iota indices, by descending logit: libc++'s
            // algorithm is reproduced, so the order of the k ids matches upstream's releases (k == vocab keeps id order).
            var indices = new int[vocab];
            for (int b = 0; b < batchSize; b++)
                for (int s = 0; s < sequenceSize; s++)
                {
                    var row = logits.Slice((b * sequenceSize + s) * vocab, vocab).ToArray();
                    for (int i = 0; i < vocab; i++) indices[i] = i;
                    LibcxxAlgorithms.NthElement(indices.AsSpan(), k, new DescLogit(row));
                    Array.Copy(indices, 0, output[b], s * k, k);
                }
        }
        return output;
    }

    /// <summary>Port of <c>TopKCandidatesOfRow</c>.</summary>
    public static (int[] TokenIds, float[] Logits) TopKCandidatesOfRow(ReadOnlySpan<float> rowLogits, int k)
    {
        if (k <= 0 || k > rowLogits.Length) throw LiteRtLmException.InvalidArgument($"k must be in [1, {rowLogits.Length}], got {k}.");
        var ids = new int[k];
        TopKMinHeapRow(rowLogits, k, true, new LogitIndex[k], ids);
        var l = new float[k];
        for (int i = 0; i < k; i++) l[i] = rowLogits[ids[i]];
        return (ids, l);
    }

    /// <summary>Port of <c>Softmax</c> over the top-k logits of each row, with temperature.</summary>
    public static float[][] Softmax(ReadOnlySpan<float> logits, ReadOnlySpan<int> topkTokenIds, float temperature, int batchSize, int sequenceSize,
        out float[][] maxLogitValues)
    {
        if (logits.IsEmpty) throw LiteRtLmException.InvalidArgument("Logits vector cannot be empty.");
        if (logits.Length % (batchSize * sequenceSize) != 0)
            throw LiteRtLmException.InvalidArgument($"Logits vector size must be a multiple of batch size * sequence length. But got {logits.Length} and {batchSize} * {sequenceSize}.");
        if (temperature < 0.0) throw LiteRtLmException.InvalidArgument($"Temperature must be >= 0, but got {temperature}");
        int vocab = logits.Length / (batchSize * sequenceSize);
        int k = topkTokenIds.Length / (batchSize * sequenceSize);
        var probabilities = new float[batchSize][];
        maxLogitValues = new float[batchSize][];
        float currentTemp = Math.Max(temperature, FltEpsilon);
        for (int b = 0; b < batchSize; b++)
        {
            probabilities[b] = new float[sequenceSize * k];
            maxLogitValues[b] = new float[sequenceSize];
            for (int s = 0; s < sequenceSize; s++)
            {
                int offset = (b * sequenceSize + s) * vocab;
                int topkOffset = (b * sequenceSize + s) * k;
                // std::max_element with operator<: the first of the largest.
                int maxIdx = 0;
                for (int i = 1; i < k; i++)
                    if (logits[offset + topkTokenIds[topkOffset + maxIdx]] < logits[offset + topkTokenIds[topkOffset + i]]) maxIdx = i;
                float maxLogit = logits[offset + topkTokenIds[topkOffset + maxIdx]];
                maxLogitValues[b][s] = maxLogit;
                var pr = probabilities[b].AsSpan(s * k, k);
                float sumOfExps = 0.0f;
                for (int i = 0; i < k; i++)
                {
                    pr[i] = MathF.Exp((logits[offset + topkTokenIds[topkOffset + i]] - maxLogit) / currentTemp);
                    sumOfExps += pr[i];
                }
                if (sumOfExps <= FltEpsilon)
                {
                    float uniform = (float)(1.0 / (float)k);
                    pr.Fill(uniform);
                }
                else if (float.IsInfinity(sumOfExps))
                {
                    pr.Clear();
                    pr[maxIdx] = 1.0f;
                }
                else
                {
                    float invSum = (float)(1.0 / sumOfExps);
                    for (int i = 0; i < k; i++) pr[i] *= invSum;
                }
            }
        }
        return probabilities;
    }

    private readonly struct DescProb(float[] probs, int offset) : IStdLess<int>
    {
        public bool Less(in int i1, in int i2) => probs[offset + i1] > probs[offset + i2];
    }

    /// <summary>Port of <c>TopKTopPSampling</c>: one token per row, using <paramref name="uniforms"/>[row] as the draw.</summary>
    public static int[][] TopKTopPSampling(ReadOnlySpan<float> logits, int k, float p, float temperature, ReadOnlySpan<float> uniforms,
        int batchSize, int sequenceSize, out float[][] sampledScores)
    {
        if (logits.IsEmpty) throw LiteRtLmException.InvalidArgument("Logits vector cannot be empty.");
        if (logits.Length % (batchSize * sequenceSize) != 0)
            throw LiteRtLmException.InvalidArgument($"Logits vector size must be a multiple of batch size * sequence length. But got {logits.Length} and {batchSize} * {sequenceSize}.");
        if (k <= 0) throw LiteRtLmException.InvalidArgument("k must be greater than 0.");
        if (p < 0.0 || p > 1.0) throw LiteRtLmException.InvalidArgument("p must be in the range [0.0, 1.0].");
        if (!(temperature >= 0.0f)) throw LiteRtLmException.InvalidArgument($"Temperature must be >= 0, but got {temperature}");
        SamplerParamsUtil.ValidateUniforms(uniforms, batchSize * sequenceSize);
        int vocab = logits.Length / (batchSize * sequenceSize);
        k = Math.Min(k, vocab);
        var topk = TopKTokenIds(logits, k, batchSize, sequenceSize);
        if (k == 1)
        {
            sampledScores = new float[batchSize][];
            for (int b = 0; b < batchSize; b++) sampledScores[b] = Enumerable.Repeat(1.0f, sequenceSize).ToArray();
            return topk;
        }
        var flat = new int[batchSize * sequenceSize * k];
        for (int b = 0; b < batchSize; b++) topk[b].CopyTo(flat, b * sequenceSize * k);
        var probabilities = Softmax(logits, flat, temperature, batchSize, sequenceSize, out var maxLogitValues);
        var sampled = new int[batchSize][];
        sampledScores = new float[batchSize][];
        float currentTemp = Math.Max(temperature, FltEpsilon);
        var indexOfTopk = new int[k];
        for (int b = 0; b < batchSize; b++)
        {
            sampled[b] = new int[sequenceSize];
            sampledScores[b] = new float[sequenceSize];
            for (int s = 0; s < sequenceSize; s++)
            {
                var pr = probabilities[b];
                for (int i = 0; i < k; i++) indexOfTopk[i] = i;
                LibcxxAlgorithms.Sort(indexOfTopk.AsSpan(), new DescProb(pr, s * k));
                double cumulative = 0.0;
                int finalSampleSize = 0;
                for (int i = 0; i < k; i++)
                {
                    cumulative += pr[s * k + indexOfTopk[i]];
                    finalSampleSize = i + 1;
                    if (cumulative >= p) break;
                }
                int topkOffset = b * sequenceSize * k + s * k;
                int offset = (b * sequenceSize + s) * vocab;
                if (cumulative <= DblEpsilon)
                {
                    sampled[b][s] = flat[topkOffset + indexOfTopk[0]];
                    sampledScores[b][s] = MathF.Exp((logits[offset + sampled[b][s]] - maxLogitValues[b][s]) / currentTemp);
                    continue;
                }
                double randomSample = uniforms[b * sequenceSize + s] * cumulative;
                double current = 0.0;
                for (int i = 0; i < finalSampleSize; i++)
                {
                    current += pr[s * k + indexOfTopk[i]];
                    if (randomSample <= current)
                    {
                        sampled[b][s] = flat[topkOffset + indexOfTopk[i]];
                        sampledScores[b][s] = pr[s * k + indexOfTopk[i]];
                        break;
                    }
                }
            }
        }
        return sampled;
    }
}
