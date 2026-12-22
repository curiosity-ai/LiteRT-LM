// Golden tests of Engine / Session against upstream's engine (litert-lm-api 0.21.0, recorded by
// tools/golden/make_session_golden.py): decoded text with greedy and seeded sampling, and text scoring.
using System.Text.Json;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public class SessionGoldenTests
{
    private static readonly Lazy<LiteRT.LM.Engine.Engine> FakeGemma4Engine =
        new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings { ModelPath = ExecutorTests.FakeGemma4, MaxNumTokens = 160 }));

    public static TheoryData<int> ScoringCases() => CasesWhere(scoring: true);
    public static TheoryData<int> DecodeCases() => CasesWhere(scoring: false);

    private static TheoryData<int> CasesWhere(bool scoring)
    {
        var d = new TheoryData<int>();
        var cases = Golden().RootElement.GetProperty("cases");
        for (int i = 0; i < cases.GetArrayLength(); i++)
            if (cases[i].TryGetProperty("scoring", out _) == scoring) d.Add(i);
        return d;
    }

    [Theory]
    [MemberData(nameof(ScoringCases))]
    public void TextScoringMatchesUpstream(int index) => MatchesUpstream(index);

    /// <summary>
    /// The engine runs the model through XNNPACK, whose dynamic-range fully-connected kernels (int4 / int8
    /// weights, qd8 activations) round differently from the builtin hybrid kernels that the C# LiteRT port
    /// follows (logits differ by up to 2e-2 on this model; the port matches the builtin kernels to 2e-7, see
    /// ExecutorGoldenTests). Greedy and sampled text diverge at the first near-tie.
    /// </summary>
    [Theory(Skip = "Needs XNNPACK-compatible dynamic-range FULLY_CONNECTED in the LiteRT port (to-do.md).")]
    [MemberData(nameof(DecodeCases))]
    public void DecodeMatchesUpstream(int index) => MatchesUpstream(index);

    private static JsonDocument Golden() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "fake_gemma4.json")));

    /// <summary>The session config the Python binding builds: TOP_P with k = 1, p = 0.95, temperature 1, seed 0 by default.</summary>
    private static SessionConfig ConfigFor(JsonElement sampler, int? maxOutputTokens)
    {
        float Get(string name, float dflt) => sampler.TryGetProperty(name, out var v) ? v.GetSingle() : dflt;
        var p = new SamplerParameters
        {
            Type = SamplerParameters.Types.Type.TopP,
            K = sampler.TryGetProperty("top_k", out var k) ? k.GetInt32() : 1,
            P = Get("top_p", 0.95f),
            Temperature = Get("temperature", 1.0f),
            Seed = sampler.TryGetProperty("seed", out var s) ? s.GetInt32() : 0,
        };
        return new SessionConfig { ApplyPromptTemplateInSession = false, SamplerParams = p, MaxOutputTokens = maxOutputTokens ?? int.MaxValue };
    }

    private static void MatchesUpstream(int index)
    {
        using var doc = Golden();
        var c = doc.RootElement.GetProperty("cases")[index];
        var engine = FakeGemma4Engine.Value;
        lock (engine)
        {
            string prompt = c.GetProperty("prompt").GetString()!;
            if (c.TryGetProperty("scoring", out var targets))
            {
                var session = engine.CreateSession(ConfigFor(JsonDocument.Parse("{\"top_k\":1}").RootElement, null));
                session.RunPrefill(prompt);
                var r = session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
                Assert.Equal(c.GetProperty("token_lengths").EnumerateArray().Select(e => e.GetInt32()), r.TokenLengths);
                var expectedScores = c.GetProperty("scores").EnumerateArray().Select(e => e.GetSingle()).ToArray();
                for (int i = 0; i < expectedScores.Length; i++)
                    Assert.True(Math.Abs(expectedScores[i] - r.Scores[i]) <= 1e-3f * Math.Max(1, Math.Abs(expectedScores[i])),
                        $"score {i}: expected {expectedScores[i]} got {r.Scores[i]}");
                int t = 0;
                foreach (var ts in c.GetProperty("token_scores").EnumerateArray())
                {
                    var e = ts.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                    for (int i = 0; i < e.Length; i++)
                        Assert.True(Math.Abs(e[i] - r.TokenScores[t][i]) <= 1e-3f * Math.Max(1, Math.Abs(e[i])), $"token score {t}/{i}: expected {e[i]} got {r.TokenScores[t][i]}");
                    t++;
                }
            }
            else
            {
                var session = engine.CreateSession(ConfigFor(c.GetProperty("sampler"), c.GetProperty("max_output_tokens").GetInt32()));
                session.RunPrefill(prompt);
                var r = session.RunDecode();
                Assert.Equal(c.GetProperty("texts")[0].GetString(), r.Texts[0]);
            }
        }
    }
}
