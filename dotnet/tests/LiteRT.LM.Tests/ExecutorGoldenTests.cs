// Executor golden tests: greedy decoding of fake_gemma4's and test_lm's prefill/decode models compared with upstream's TFLite
// interpreter (tools/golden/make_executor_golden.py) with XNNPACK (the port's default, what LiteRT-LM's CPU engine
// runs) and with the builtin kernels (the port's exact mode).
//
// Default mode is checked to 1e-5. Exact mode gets a looser bound: the reference wheel's builtin float GEMM (Eigen,
// built without FMA) multiplies and adds separately while the port uses FMA (as XNNPACK does), and the model's
// dynamically quantized fully connected layers can amplify such 1-ULP differences to ~1e-3 in the logits; where the
// greedy tokens then differ, the step must be a near-tie.
using System.Text.Json;
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public class ExecutorGoldenTests
{
    public static TheoryData<string, int, bool> Cases()
    {
        // test_lm.json: make_executor_golden.py with its prefill_16 signature (test_lm has prefill_16 / prefill_64).
        var d = new TheoryData<string, int, bool>();
        foreach (string model in new[] { "fake_gemma4", "test_lm" })
            foreach (int i in new[] { 0, 1, 2, 3, 4 })
                foreach (bool exact in new[] { false, true }) d.Add(model, i, exact);
        return d;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void GreedyDecodeMatchesUpstreamKernels(string model, int index, bool exact)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "executor", model + ".json")));
        var c = doc.RootElement.GetProperty("cases")[index];
        var prompt = c.GetProperty("prompt").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        using var e = ExecutorTests.CreateExecutor(TestData.Runtime(model + ".litertlm"), exact: exact);
        e.Prefill(prompt);
        var logits = e.DecodeLogits();
        // test_lm's exact mode: the same FMA-vs-separate-multiply-add amplification grows with the decode steps
        // (6.6e-3 at step 2, 1.0e-2 at step 4 of prompt 4). Its default mode matches XNNPACK to ~5e-7.
        float tol = exact ? (model == "test_lm" ? 2e-2f : 5e-3f) : 1e-5f;
        int step = 0;
        foreach (var s in c.GetProperty(exact ? "builtin" : "xnnpack").EnumerateArray())
        {
            var l = logits.AsSpan<float>();
            var ids = s.GetProperty("top_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var values = s.GetProperty("top_logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < ids.Length; i++)
                Assert.True(Math.Abs(l[ids[i]] - values[i]) <= tol + 1e-5f * Math.Abs(values[i]), $"step {step} id {ids[i]}: expected {values[i]} got {l[ids[i]]}");
            int next = SamplingCpuUtil.MaxElement(l);
            if (exact && next != ids[0])
            {
                Assert.True(l[next] - l[ids[0]] <= tol, $"step {step}: greedy token {next} instead of {ids[0]} is no near-tie");
                return;
            }
            Assert.Equal(ids[0], next);
            logits = e.DecodeLogits([next]);
            step++;
        }
    }
}
