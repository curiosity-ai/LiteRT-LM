// Golden tests of Engine / Session against upstream's engine (litert-lm-api 0.21.0, recorded by
// tools/golden/make_session_golden.py): decoded text with greedy and seeded sampling, and text scoring, on
// fake_gemma4 (tests/golden/session/fake_gemma4.json) and test_lm (test_lm.json: its odml.rms_norm composites, which
// the engine's XNNPACK lowers). The text-scoring log-probabilities, a direct view of the logits, equal the engine's
// (checked to 1e-6; they were bit-identical when recorded), so the port's CPU path computes the engine's logits.
using System.Text.Json;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public class SessionGoldenTests
{
    private static readonly Lazy<LiteRT.LM.Engine.Engine> FakeGemma4Engine =
        new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings { ModelPath = ExecutorTests.FakeGemma4, MaxNumTokens = 160 }));

    private static readonly Lazy<LiteRT.LM.Engine.Engine> TestLmEngine =
        new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 160 }));

    private static readonly string[] Models = ["fake_gemma4", "test_lm"];

    public static TheoryData<string, int> ScoringCases() => CasesWhere(scoring: true);
    public static TheoryData<string, int> DecodeCases() => CasesWhere(scoring: false);

    private static TheoryData<string, int> CasesWhere(bool scoring)
    {
        var d = new TheoryData<string, int>();
        foreach (string model in Models)
        {
            var cases = Golden(model).RootElement.GetProperty("cases");
            for (int i = 0; i < cases.GetArrayLength(); i++)
                if (cases[i].TryGetProperty("scoring", out _) == scoring) d.Add(model, i);
        }
        return d;
    }

    [Theory]
    [MemberData(nameof(ScoringCases))]
    public void TextScoringMatchesUpstream(string model, int index) => MatchesUpstream(model, index);

    /// <summary>
    /// Decoded text equals the engine's: the engine runs XNNPACK, whose dynamically quantized fully connected
    /// layers (qd8 activations x int4 / int8 weights) the C# LiteRT port reproduces by default. Off the recording's SIMD
    /// tier the text may leave upstream's at a near-tie (GoldenTextCheck).
    /// </summary>
    [Theory]
    [MemberData(nameof(DecodeCases))]
    public void DecodeMatchesUpstream(string model, int index) => MatchesUpstream(model, index);

    private static JsonDocument Golden(string model) =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", model + ".json")));

    /// <summary>The session config the Python binding builds: TOP_P with k = 1, p = 0.95, temperature 1, seed 0 by default.</summary>
    internal static SessionConfig ConfigFor(JsonElement sampler, int? maxOutputTokens)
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

    /// <summary>Relative tolerance of the text-scoring log-probabilities: 1e-6 on the recording's SIMD tier; off it
    /// (GoldenTextCheck) XNNPACK's other micro-kernels move them by up to 8.0e-4 (measured: 0 on the AVX2 tier, 1.8e-5
    /// on AVX, 8.0e-4 on SSE, where test_lm's rms_norm sums in sse2_u16_acc4 order), so 3e-3 there.</summary>
    private static float ScoreTolerance => GoldenTextCheck.IsRecordingTier ? 1e-6f : 3e-3f;

    private static void MatchesUpstream(string model, int index)
    {
        using var doc = Golden(model);
        var c = doc.RootElement.GetProperty("cases")[index];
        var engine = model == "test_lm" ? TestLmEngine.Value : FakeGemma4Engine.Value;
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
                    Assert.True(Math.Abs(expectedScores[i] - r.Scores[i]) <= ScoreTolerance * Math.Max(1, Math.Abs(expectedScores[i])),
                        $"score {i}: expected {expectedScores[i]} got {r.Scores[i]}");
                int t = 0;
                foreach (var ts in c.GetProperty("token_scores").EnumerateArray())
                {
                    var e = ts.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                    for (int i = 0; i < e.Length; i++)
                        Assert.True(Math.Abs(e[i] - r.TokenScores[t][i]) <= ScoreTolerance * Math.Max(1, Math.Abs(e[i])), $"token score {t}/{i}: expected {e[i]} got {r.TokenScores[t][i]}");
                    t++;
                }
            }
            else
            {
                var session = engine.CreateSession(ConfigFor(c.GetProperty("sampler"), c.GetProperty("max_output_tokens").GetInt32()));
                session.RunPrefill(prompt);
                using var trace = new SamplingTrace(engine);
                var r = session.RunDecode();
                string expected = c.GetProperty("texts")[0].GetString()!;
                GoldenTextCheck.TextMatches(expected, r.Texts[0], trace, engine.Tokenizer, $"session {model} case {index}");
            }
        }
    }

}
