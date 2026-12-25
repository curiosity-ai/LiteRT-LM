// Tests of the LiteRT compiled-model executor on runtime/testdata/fake_gemma4.litertlm.
using LiteRT.LM.Executor;
using LiteRT.LM.Schema;
using Xunit;

namespace LiteRT.LM.Tests;

public class ExecutorTests
{
    internal static string FakeGemma4 => TestData.Runtime("fake_gemma4.litertlm");

    internal static LlmLiteRtCompiledModelExecutor CreateExecutor(string path, int maxNumTokens = 0, bool? exact = null)
    {
        using var h = LitertlmHeader.Read(path);
        var s = h.Sections.First(x => x.DataType == AnySectionDataType.TFLiteModel);
        var model = LiteRT.Model.CreateFromFile(path, (long)s.BeginOffset, (long)s.Size);
        return LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = maxNumTokens, ExactRequantization = exact }, LiteRT.Environment.Create(), model);
    }

    /// <summary>Port of llm_litert_compiled_model_executor_test.cc's CreateExecutorTest_SelectedSignatures: at least one
    /// prefill and decode must be selected, and the selection must be valid for the compiled model.</summary>
    [Fact]
    public void CreateExecutorWithSelectedSignatures()
    {
        (string[] Keys, bool Valid)[] cases =
        [
            ([], true),
            (["decode", "prefill_16"], true),
            (["prefill_64", "decode"], true),
            (["decode"], false),
            (["prefill_16"], false),
            (["decode", "missing"], false),
            (["decode", "prefill_16", "decode"], false),
        ];
        string path = TestData.Runtime("test_lm.litertlm");
        using var h = LitertlmHeader.Read(path);
        var s = h.Sections.First(x => x.DataType == AnySectionDataType.TFLiteModel);
        foreach (var (keys, valid) in cases)
        {
            using var model = LiteRT.Model.CreateFromFile(path, (long)s.BeginOffset, (long)s.Size);
            var settings = new LlmExecutorSettings { MaxNumTokens = 160, NumThreads = 1, SelectedSignatures = keys };
            Func<LlmLiteRtCompiledModelExecutor> create = () => LlmLiteRtCompiledModelExecutor.Create(settings, LiteRT.Environment.Create(), model);
            if (valid)
            {
                using var e = create();
                Assert.NotNull(e);
                continue;
            }
            // Port note: an error of LiteRT (an unknown or repeated key) is LiteRT's exception, the executor's own check a
            // LiteRT-LM status; both are InvalidArgument, like upstream's status.
            var error = Assert.ThrowsAny<Exception>(() => create().Dispose());
            switch (error)
            {
                case LiteRtLmException lm:
                    Assert.Equal(StatusCode.InvalidArgument, lm.Code);
                    break;
                case LiteRT.LiteRtException rt:
                    Assert.Equal(LiteRT.LiteRtStatus.ErrorInvalidArgument, rt.Status);
                    break;
                default:
                    Assert.Fail($"{string.Join(",", keys)}: {error}");
                    break;
            }
        }
    }

    private static int[] GreedyDecode(LlmLiteRtCompiledModelExecutor e, int[] prompt, int n)
    {
        e.Prefill(prompt);
        var output = new List<int>();
        for (int i = 0; i < n; i++) output.Add(e.Decode()[0][0]);
        return [.. output];
    }

    [Fact]
    public void PrefillAndGreedyDecode()
    {
        using var e = CreateExecutor(FakeGemma4);
        Assert.Equal(160, e.NumEntries);
        Assert.Equal(160, e.Settings.MaxNumTokens);
        Assert.Equal(262144, e.VocabSize);
        int[] prompt = [2, 9259, 1902, 236764, 672, 563, 496, 1594, 236761];
        var a = GreedyDecode(e, prompt, 8);
        Assert.Equal(prompt.Length + 8, e.CurrentStep);
        Assert.All(a, t => Assert.InRange(t, 0, 262143));
        // Deterministic after a reset.
        e.Reset();
        Assert.Equal(a, GreedyDecode(e, prompt, 8));
        // Feeding the prompt one token at a time through decode gives the same continuation: the prefill leaves
        // prompt[1] pending, DecodeLogits() feeds it, and DecodeLogits([t]) feeds t in place of a pending token.
        e.Reset();
        e.Prefill(prompt[..2]);
        var logits = e.DecodeLogits();
        foreach (int t in prompt[2..]) logits = e.DecodeLogits([t]);
        var b = new List<int>();
        for (int i = 0; i < 8; i++)
        {
            int next = LiteRT.LM.Components.SamplingCpuUtil.MaxElement(logits.AsSpan<float>());
            b.Add(next);
            if (i < 7) logits = e.DecodeLogits([next]);
        }
        Assert.Equal(a, b);
    }
}
