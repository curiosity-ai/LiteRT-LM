// Port of runtime/components/sampling_cpu_util_test.cc and top_p_cpu_sampler_test.cc (core cases).
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public class SamplingCpuUtilTests
{
    private static float[] UniformsFromSeed(int count)
    {
        var u = new float[count];
        SamplerParamsUtil.DrawUniforms(new MinstdRand0(0), u);
        return u;
    }

    private static int[] Sample(float[] logits, int k, float p, float temperature, float[] uniforms, int batch = 1, int seq = 1) =>
        SamplingCpuUtil.TopKTopPSampling(logits, k, p, temperature, uniforms, batch, seq, out _).SelectMany(r => r).ToArray();

    [Fact]
    public void TopKTokenIds()
    {
        float[] logits = [0.1f, 0.5f, 0.4f, 0.2f];
        Assert.Equal([1, 2], SamplingCpuUtil.TopKTokenIds(logits, 2, 1, 1)[0].Order());
        var b2 = SamplingCpuUtil.TopKTokenIds(logits, 1, 2, 1);
        Assert.Equal([1], b2[0]);
        Assert.Equal([0], b2[1]);
        Assert.Equal([1, 1], SamplingCpuUtil.TopKTokenIds([0.1f, 0.5f, 0.4f, 0.2f, 0.6f, 0.3f], 1, 1, 2)[0]);
    }

    [Fact]
    public void TopKCandidatesOfRow()
    {
        var (ids, l) = SamplingCpuUtil.TopKCandidatesOfRow([0.1f, 0.5f, 0.4f, 0.2f, 0.9f], 3);
        Assert.Equal([4, 1, 2], ids);
        Assert.Equal([0.9f, 0.5f, 0.4f], l);
        Assert.Equal([0, 2], SamplingCpuUtil.TopKCandidatesOfRow([0.5f, 0.1f, 0.5f, 0.5f], 2).TokenIds);
        Assert.Equal([3, 0], SamplingCpuUtil.TopKCandidatesOfRow([0.5f, 0.1f, 0.5f, 0.9f], 2).TokenIds);
        Assert.Equal([1, 2, 0], SamplingCpuUtil.TopKCandidatesOfRow([-1.0f, 3.0f, 2.0f], 3).TokenIds);
        foreach (int k in new[] { 3, 0, -1 })
            Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => SamplingCpuUtil.TopKCandidatesOfRow([0.1f, 0.5f], k)).Code);
        Assert.Throws<LiteRtLmException>(() => SamplingCpuUtil.TopKCandidatesOfRow([], 1));
    }

    [Fact]
    public void TopKCandidatesOfRowMatchesAStableSortOfTheRow()
    {
        float[] values = [float.NegativeInfinity, -1.0f, 0.0f, 1.0f, 2.0f];
        var rnd = new Random(1234);
        foreach (int size in new[] { 1, 7, 33, 129, 1003 })
            foreach (int k in new[] { 1, 2, 5, 40 })
            {
                if (k > size) continue;
                for (int trial = 0; trial < 8; trial++)
                {
                    var logits = Enumerable.Range(0, size).Select(_ => values[rnd.Next(values.Length)]).ToArray();
                    var expected = Enumerable.Range(0, size).OrderByDescending(i => logits[i]).Take(k).ToArray(); // stable
                    var c = SamplingCpuUtil.TopKCandidatesOfRow(logits, k);
                    Assert.Equal(expected, c.TokenIds);
                }
            }
    }

    [Fact]
    public void Softmax()
    {
        Assert.Equal([0.5f, 0.5f], SamplingCpuUtil.Softmax([0.1f, 0.1f], [0, 1], 1.0f, 1, 1, out var m)[0]);
        Assert.Equal([0.1f], m[0]);
        Assert.Equal([0.5f, 0.5f], SamplingCpuUtil.Softmax([0.0f, 0.0f], [0, 1], 1.0f, 1, 1, out _)[0]);
        Assert.Equal([0.0f, 0.0f, 1.0f], SamplingCpuUtil.Softmax([0.0f, 1.0f, 2.0f], [0, 1, 2], 0.00000001f, 1, 1, out _)[0]);
        Assert.Equal([0.0f, 0.0f, 1.0f], SamplingCpuUtil.Softmax([0.0f, 1.0f, 2.0f], [0, 1, 2], 0.0f, 1, 1, out _)[0]);
        Assert.Equal([0.25f, 0.25f, 0.25f, 0.25f], SamplingCpuUtil.Softmax([0.0f, 1.0f, 2.0f, 3.0f], [0, 1, 2, 3], 100000000000.0f, 1, 1, out _)[0]);
        var p3 = SamplingCpuUtil.Softmax([0.1f, 0.1f, 0.0f, 5.0f, 1.0f, 0.0f], [0, 1, 0, 1, 0, 1], 1.0f, 3, 1, out var m3);
        Assert.Equal([0.5f, 0.5f], p3[0]);
        Assert.Equal([0.00669285096f, 0.993307173f], p3[1]);
        Assert.Equal([0.731058598f, 0.268941432f], p3[2]);
        Assert.Equal([5.0f], m3[1]);
        var p22 = SamplingCpuUtil.Softmax([0.1f, 0.1f, 0.2f, 0.0f, 5.0f, 1.0f, 1.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f],
            [1, 2, 1, 2, 0, 2, 0, 1], 1.0f, 2, 2, out var m22);
        float[] e0 = [0.47502f, 0.52498f, 0.98201f, 0.017986f], e1 = [0.26894f, 0.73106f, 0.5f, 0.5f];
        for (int i = 0; i < 4; i++)
        {
            Assert.InRange(p22[0][i], e0[i] - 1e-4f, e0[i] + 1e-4f);
            Assert.InRange(p22[1][i], e1[i] - 1e-4f, e1[i] + 1e-4f);
        }
        Assert.Equal([0.2f, 5.0f], m22[0]);
        Assert.Equal([2.0f, 0.0f], m22[1]);
    }

    [Fact]
    public void TopKTopPSamplingInvalidInputs()
    {
        float[] pr = [0.0f, 0.0f, 0.3f];
        var u = UniformsFromSeed(1);
        Assert.Throws<LiteRtLmException>(() => Sample(pr, -1, 0.5f, 1.0f, u));
        Assert.Throws<LiteRtLmException>(() => Sample(pr, 1, -0.5f, 1.0f, u));
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => Sample(pr, 1, 0.5f, -0.1f, u)).Code);
        foreach (int k in new[] { 1, 2 })
            Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => Sample(pr, k, 0.5f, float.NaN, u)).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => Sample([0.1f, 0.2f, 0.3f, 0.1f, 0.2f, 0.3f], 3, 1.0f, 1.0f, [0.5f], 1, 2)).Code);
        foreach (float bad in new[] { -0.1f, 1.0f, 1.5f, float.NaN })
            Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => Sample([0.1f, 0.2f, 0.3f], 3, 1.0f, 1.0f, [bad])).Code);
    }

    [Fact]
    public void TopKTopPSampling()
    {
        SamplingCpuUtil.TopKTopPSampling([0.0f, 0.0f, 0.3f], 1, 0.5f, 1.0f, UniformsFromSeed(1), 1, 1, out var greedyScores);
        Assert.Equal([1.0f], greedyScores[0]);
        Assert.Equal([2], Sample([0.0f, 0.0f, 0.3f], 1, 0.5f, 1.0f, UniformsFromSeed(1)));
        Assert.Equal([1], Sample([-1.0e7f, 1.0f, -1e3f], 3, 1.0f, 1.0f, UniformsFromSeed(1)));
        float[] l = [MathF.Log(0.5f), MathF.Log(0.3f), MathF.Log(0.2f)];
        foreach (var (u, id) in new[] { (0.0f, 0), (0.1f, 0), (0.49f, 0), (0.51f, 1), (0.79f, 1), (0.81f, 2), (0.999f, 2) })
            Assert.Equal([id], Sample(l, 3, 1.0f, 1.0f, [u]));
        Assert.Equal([1], Sample(l, 3, 0.8f, 1.0f, [0.7f]));
        Assert.Equal([1], Sample(l, 3, 0.8f, 1.0f, [0.999f]));
        Assert.Equal([0, 1, 2, 0], Sample([.. l, .. l, .. l, .. l], 3, 1.0f, 1.0f, [0.1f, 0.6f, 0.9f, 0.3f], 2, 2));
        foreach (float u in new[] { 0.0f, 0.5f, 0.999f }) Assert.Equal([1], Sample([0.1f, 5.0f, 0.3f], 1, 1.0f, 1.0f, [u]));
        Assert.Equal([2, 1, 0], Sample([0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f], 2, 0.5f, 0.00001f, UniformsFromSeed(3), 3, 1));
        var big = Enumerable.Repeat(1.0f, 14).Append(10.0f).ToArray();
        var ids = SamplingCpuUtil.TopKTopPSampling(big, 15, 0.0001f, 1.0f, UniformsFromSeed(1), 1, 1, out var s);
        Assert.Equal([14], ids[0]);
        Assert.InRange(s[0][0], 0.99827528f - 1e-5f, 0.99827528f + 1e-5f);
        Assert.Equal([2, 0, 1, 2], Sample([0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1], 2, 0.5f, 0.00001f, UniformsFromSeed(4), 2, 2));
    }

    [Fact]
    public void GreedyMatchesScalarReference()
    {
        var rnd = new Random(7);
        foreach (int size in new[] { 1, 5, 127, 128, 129, 256, 1000, 262144 })
        {
            var logits = Enumerable.Range(0, size).Select(_ => (float)Math.Round(rnd.NextDouble() * 8, 1)).ToArray();
            int expected = 0;
            for (int i = 1; i < size; i++) if (logits[i] > logits[expected]) expected = i;
            Assert.Equal(expected, SamplingCpuUtil.MaxElement(logits));
        }
    }

    [Fact]
    public void TopPSamplerSamplesAndScores()
    {
        var sampler = TopPSampler.Create(k: 1, p: 0.5f, temperature: 1.0f, batchSize: 2);
        var ids = new int[2];
        var scores = new float[2];
        sampler.SampleToIdAndScore([0.0f, 0.0f, 0.3f, 0.5f, 0.1f, 0.0f], ids, scores, [0.0f, 0.0f]);
        Assert.Equal([2, 0], ids);
        Assert.Equal([0.0f, 0.0f], scores); // log(1)
        Assert.Throws<LiteRtLmException>(() => TopPSampler.Create(0, 0.5f, 1.0f, 1));
        Assert.Throws<LiteRtLmException>(() => TopPSampler.Create(1, 1.5f, 1.0f, 1));
        Assert.Throws<LiteRtLmException>(() => TopPSampler.Create(1, 0.5f, 1.0f, 0));
        var exact = TopPSampler.Create(k: 3, p: 1.0f, temperature: 1.0f, batchSize: 1, computeExactLogProbs: true);
        float[] l = [MathF.Log(0.5f), MathF.Log(0.3f), MathF.Log(0.2f)];
        var one = new int[1];
        var sc = new float[1];
        exact.SampleToIdAndScore(l, one, sc, [0.6f]);
        Assert.Equal(1, one[0]);
        Assert.InRange(sc[0], MathF.Log(0.3f) - 1e-6f, MathF.Log(0.3f) + 1e-6f);
    }
}
