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
