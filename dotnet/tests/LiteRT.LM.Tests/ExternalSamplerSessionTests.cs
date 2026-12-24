// Port addition (upstream has no case on a model): sessions with an external sampler (SessionConfig.UseExternalSampler)
// on test_lm.litertlm. A greedy external sampler samples the logits of the compiled model executor's DecodeLogits; its
// turns must match the executor's own greedy sampling, also after a turn that ends with the re-prefill of its last
// sampled token (PrefillLastSampledTokens).
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ExternalSamplerSessionTests
{
    private static List<string> RunTurns(bool useExternalSampler, int numOutputCandidates = 1)
    {
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 64 });
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy };
        sessionConfig.NumOutputCandidates = numOutputCandidates;
        sessionConfig.UseExternalSampler = useExternalSampler;
        using var session = engine.CreateSession(sessionConfig);
        Assert.Equal(useExternalSampler, session.Sampler is not null);
        var texts = new List<string>();
        foreach (var prompt in new[] { "Hello", "How are you" })
        {
            session.RunPrefill(prompt);
            var responses = session.RunDecode(maxOutputTokens: 6);
            texts.AddRange(responses.Texts);
        }
        // The context after both turns.
        texts.Add(session.CurrentStep.ToString(System.Globalization.CultureInfo.InvariantCulture));
        return texts;
    }

    [Fact]
    public void GreedyExternalSamplerMatchesTheExecutorsSampler()
    {
        var expected = RunTurns(useExternalSampler: false);
        Assert.Equal(expected, RunTurns(useExternalSampler: true));
    }

    [Fact]
    public void ExternalSamplerNeedsTheCpuSamplerBackend()
    {
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 64 });
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.UseExternalSampler = true;
        sessionConfig.SamplerBackend = Backend.Gpu;
        var e = Assert.ThrowsAny<LiteRtLmException>(() => engine.CreateSession(sessionConfig));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("External sampler currently only supports CPU backend.", e.Message);
    }
}
