// Executor golden tests: greedy decoding of fake_gemma4's prefill/decode model compared with upstream's TFLite
// interpreter running the builtin kernels (tools/golden/make_executor_golden.py), which the C# LiteRT port follows.
using System.Text.Json;
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public class ExecutorGoldenTests
{
    public static TheoryData<int> Cases() => [0, 1, 2];

    [Theory]
    [MemberData(nameof(Cases))]
    public void GreedyDecodeMatchesBuiltinKernels(int index)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "executor", "fake_gemma4.json")));
        var c = doc.RootElement.GetProperty("cases")[index];
        var prompt = c.GetProperty("prompt").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        using var e = ExecutorTests.CreateExecutor(ExecutorTests.FakeGemma4);
        e.Prefill(prompt);
        var logits = e.DecodeLogits();
        int step = 0;
        foreach (var s in c.GetProperty("builtin").EnumerateArray())
        {
            var l = logits.AsSpan<float>();
            var ids = s.GetProperty("top_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var values = s.GetProperty("top_logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < ids.Length; i++)
                Assert.True(Math.Abs(l[ids[i]] - values[i]) <= 1e-5f + 1e-5f * Math.Abs(values[i]), $"step {step} id {ids[i]}: expected {values[i]} got {l[ids[i]]}");
            int next = SamplingCpuUtil.MaxElement(l);
            Assert.Equal(ids[0], next);
            logits = e.DecodeLogits([next]);
            step++;
        }
    }
}
