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
    /// Decoded text equals the engine's: the engine runs XNNPACK, whose dynamically quantized fully connected
    /// layers (qd8 activations x int4 / int8 weights) the C# LiteRT port reproduces by default.
    /// </summary>
    [Theory]
    [MemberData(nameof(DecodeCases))]
    public void DecodeMatchesUpstream(int index) => MatchesUpstream(index);

    private static JsonDocument Golden() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "fake_gemma4.json")));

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
                string expected = c.GetProperty("texts")[0].GetString()!;
                if (r.Texts[0] != expected)
                    AssertDivergesAtNearTie(engine, prompt, c.GetProperty("sampler"), c.GetProperty("max_output_tokens").GetInt32(), expected, r.Texts[0]);
            }
        }
    }

    /// <summary>The largest logit difference between the port and the engine that a near-tie may hide.</summary>
    private const double NearTieTolerance = 5e-3;

    /// <summary>
    /// The C# kernels match XNNPACK's to a few ULP but not bit for bit (XNNPACK's float reductions and rsqrt are
    /// ISA-specific), and dynamically quantized fully connected layers can amplify such differences to ~1e-3 in the
    /// logits. So where the decoded text differs, this replays the decode with the executor (same prompt, sampler
    /// and random stream as the session) and requires that the two agree up to the first differing token, and that
    /// the engine's token there was a near-tie under the port's logits.
    /// </summary>
    private static void AssertDivergesAtNearTie(LiteRT.LM.Engine.Engine engine, string prompt, JsonElement sampler, int maxOutputTokens,
        string expected, string actual)
    {
        var p = ConfigFor(sampler, maxOutputTokens).SamplerParams;
        var tok = engine.Tokenizer;
        using var e = ExecutorTests.CreateExecutor(ExecutorTests.FakeGemma4, maxNumTokens: 160);
        e.Prefill([2, .. tok.TextToTokenIds(prompt)]);
        var rng = Components.RandomState.FromSeed(p.Seed).Sampling;
        var ids = new List<int>();
        var u = new float[1];
        for (int step = 0; step < maxOutputTokens; step++)
        {
            var logits = (step == 0 ? e.DecodeLogits() : e.DecodeLogits([ids[^1]])).AsSpan<float>().ToArray();
            Components.SamplerParamsUtil.DrawSamplingUniforms(p, rng, u);
            int chosen = Components.SamplingCpuUtil.TopKTopPSampling(logits, p.K, p.P, p.Temperature, u, 1, 1, out _)[0][0];
            string text = Prefix([.. ids, chosen]);
            if (expected.StartsWith(text, StringComparison.Ordinal) || text.StartsWith(expected, StringComparison.Ordinal))
            {
                ids.Add(chosen);
                if (text.Length >= expected.Length) break;
                continue;
            }
            // The engine chose another token here: one of the top candidates whose text continues the engine's.
            var (candidates, _) = Components.SamplingCpuUtil.TopKCandidatesOfRow(logits, Math.Max(p.K, 64));
            double best = double.PositiveInfinity;
            foreach (int t in candidates)
                if (t != chosen && expected.StartsWith(Prefix([.. ids, t]), StringComparison.Ordinal))
                    best = Math.Min(best, Margin(logits, p, u[0], chosen, t));
            Assert.True(best == 0,
                $"step {step}: the engine's text \"{expected}\" and the port's \"{actual}\" differ at a choice that is no near-tie (margin {best}).");
            return;
        }
        Assert.Fail($"The replayed decode matches the engine's text \"{expected}\" but the session produced \"{actual}\".");

        string Prefix(List<int> t) => tok.TokenIdsToText(t.ToArray()).TrimEnd('\uFFFD');
    }

    /// <summary>
    /// 0 if logits perturbed by at most <see cref="NearTieTolerance"/> could make the port's sampler (with the same
    /// uniform) choose <paramref name="other"/>, else how far from that it is. Greedy: the logit gap. Sampling: with
    /// such a perturbation, tokens whose probabilities are within a factor of e^(±2ε/T) of the other's may sort either
    /// way and every probability moves by that factor, which bounds where the other's interval can lie.
    /// </summary>
    private static double Margin(float[] logits, SamplerParameters p, float uniform, int chosen, int other)
    {
        if (p.K <= 1) return Math.Max(0, logits[chosen] - logits[other] - NearTieTolerance);
        var (ids, _) = Components.SamplingCpuUtil.TopKCandidatesOfRow(logits, p.K);
        var probs = Components.SamplingCpuUtil.Softmax(logits, ids, p.Temperature, 1, 1, out _)[0];
        int o = Array.IndexOf(ids, other);
        if (o < 0) return double.PositiveInfinity;
        double factor = Math.Exp(2 * NearTieTolerance / Math.Max(p.Temperature, 1e-6f));
        double po = probs[o], before = 0, upTo = 0, total = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            total += probs[i];
            if (probs[i] > po * factor) before += probs[i];
            if (probs[i] >= po / factor) upTo += probs[i];
        }
        if (before / factor > Math.Min(p.P * factor, total)) return double.PositiveInfinity; // outside any nucleus
        // The nucleus mass (the uniform's scale) lies between the smallest prefix reaching p and the whole top-k.
        double sampleLo = uniform * Math.Min(p.P / factor, total), sampleHi = uniform * total;
        double lo = before / factor, hi = upTo * factor;
        return sampleHi < lo ? lo - sampleHi : sampleLo > hi ? sampleLo - hi : 0;
    }
}
