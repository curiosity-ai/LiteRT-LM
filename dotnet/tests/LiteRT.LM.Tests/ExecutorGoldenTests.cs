// Executor golden tests: greedy decoding of fake_gemma4's and test_lm's prefill/decode models compared with upstream's TFLite
// interpreter (tools/golden/make_executor_golden.py) with XNNPACK (the port's default, what LiteRT-LM's CPU engine
// runs) and with the builtin kernels (the port's exact mode).
//
// Default mode is checked to 1e-5 on AVX-512, where the xnnpack recordings were made. Off AVX-512 XNNPACK runs other
// micro-kernels, and the port runs the same ones with AVX / AVX2 (its SSE tier keeps the AVX order): odml.rms_norm's
// rsum2 and rsqrt are avx_u32_acc4 / avx_rsqrt_u16 instead of avx512f_u64_acc4 / avx512f_rsqrt_u32, which round
// differently in the last bit (checked against the pinned XNNPACK kernels on a test_lm layer: each ISA's kernels give
// that tier's output). Where such a one-ulp change moves the min / max of a row that a dynamic-range int4
// FULLY_CONNECTED quantizes (qd8), whole quantization steps change and the logits move by up to ~2e-2 (test_lm case 0,
// fake_gemma4 case 3; the greedy tokens stay the same), so off AVX-512 the tolerance is 5e-2. Exact mode reproduces the
// builtin kernels as the reference wheel's x86 build runs them (Eigen's GEMM order without FMA, Eigen's tanh / logistic
// / erfc, the NEON_2_SSE hybrid quantization), so its top-20 logits must equal upstream's bit for bit at every step,
// with the same greedy tokens (on every SIMD tier).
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
        // Default mode: test_lm matches XNNPACK to ~5e-7 (on AVX-512; see above for other ISAs).
        bool recordedIsa = System.Runtime.Intrinsics.X86.Avx512F.IsSupported;
        float tol = exact ? 0f : recordedIsa ? 1e-5f : 5e-2f, rel = exact ? 0f : 1e-5f;
        int step = 0;
        foreach (var s in c.GetProperty(exact ? "builtin" : "xnnpack").EnumerateArray())
        {
            var l = logits.AsSpan<float>();
            var ids = s.GetProperty("top_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var values = s.GetProperty("top_logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < ids.Length; i++)
                Assert.True(Math.Abs(l[ids[i]] - values[i]) <= tol + rel * Math.Abs(values[i]), $"step {step} id {ids[i]}: expected {values[i]} got {l[ids[i]]}");
            int next = SamplingCpuUtil.MaxElement(l);
            Assert.Equal(ids[0], next);
            logits = e.DecodeLogits([next]);
            step++;
        }
    }
}
