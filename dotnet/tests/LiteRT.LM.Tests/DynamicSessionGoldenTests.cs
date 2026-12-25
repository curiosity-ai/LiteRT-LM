// Golden tests of Engine / Session on runtime/testdata/test_lm_dynamic.litertlm, the model with dynamic sequence and
// context dimensions that the engine runs with LlmLiteRtCompiledModelExecutorDynamic (upstream's engine, litert-lm-api
// 0.21.0, recorded by tools/golden/make_session_golden.py into tests/golden/session/test_lm_dynamic.json).
// The model's logits cover more ids than its 4000-piece tokenizer, so every decode fails detokenizing its first token:
// upstream's error names that token, which the port must decode too (greedy and seeded sampling). Text scoring of
// " the answer is 42" runs one prefill and the per-token scores over several dynamic prefill runs. Off the recording's
// SIMD tier (GoldenTextCheck) a decode may sample another first out-of-range token at a near-tie, and the scores have a
// looser tolerance (ScoreTolerance).
using System.Text.Json;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public class DynamicSessionGoldenTests
{
    private static readonly Lazy<LiteRT.LM.Engine.Engine> DynamicEngine =
        new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelPath = TestData.Runtime("test_lm_dynamic.litertlm"), MaxNumTokens = Golden().RootElement.GetProperty("max_num_tokens").GetInt32(),
        }));

    private static JsonDocument Golden() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "test_lm_dynamic.json")));

    public static TheoryData<int> Cases()
    {
        var d = new TheoryData<int>();
        int n = Golden().RootElement.GetProperty("cases").GetArrayLength();
        for (int i = 0; i < n; i++) d.Add(i);
        return d;
    }

    private static readonly System.Text.RegularExpressions.Regex OutOfRangeToken = new(@"Token id (\d+) is out of range");

    [Fact]
    public void TheEngineRunsTheDynamicExecutor() => Assert.True(DynamicEngine.Value.Executor.NumEntries < 128);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(int index)
    {
        using var doc = Golden();
        var c = doc.RootElement.GetProperty("cases")[index];
        var engine = DynamicEngine.Value;
        lock (engine)
        {
            string prompt = c.GetProperty("prompt").GetString()!;
            bool scoring = c.TryGetProperty("scoring", out var targets);
            var session = engine.CreateSession(SessionGoldenTests.ConfigFor(
                scoring ? JsonDocument.Parse("{\"top_k\":1}").RootElement : c.GetProperty("sampler"),
                scoring ? null : c.GetProperty("max_output_tokens").GetInt32()));
            session.RunPrefill(prompt);
            if (c.TryGetProperty("error", out var error))
            {
                string expected = error.GetString()!;
                using var trace = new SamplingTrace(engine);
                var e = Assert.ThrowsAny<LiteRtLmException>(() =>
                {
                    if (scoring) session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
                    else session.RunDecode();
                });
                // Upstream's message is "<C API call> failed with status <code>: <code name>: <message>".
                var portToken = OutOfRangeToken.Match(e.Message);
                var upstreamToken = OutOfRangeToken.Match(expected);
                if (!GoldenTextCheck.IsRecordingTier && !scoring && portToken.Success && upstreamToken.Success && portToken.Value != upstreamToken.Value)
                {
                    // Off the recording's SIMD tier (GoldenTextCheck) the decode may sample other tokens after a near-tie:
                    // the same error, naming the port's out-of-range token. The tokens before upstream's are unknown (the
                    // error drops their text) but were in the vocabulary, so at the port's failing step upstream's token
                    // was one of those or the one its error names.
                    Assert.EndsWith(": " + e.Message.Replace(portToken.Value, upstreamToken.Value), expected);
                    int step = trace.Steps.Count - 1;
                    Assert.Equal(int.Parse(portToken.Groups[1].Value), trace.Steps[step].Chosen);
                    var allowed = trace.Steps[step].TopIds.Where(t => t < engine.Tokenizer.VocabSize).Append(int.Parse(upstreamToken.Groups[1].Value)).ToList();
                    GoldenTextCheck.AssertTokenNearTie(trace, step, allowed, $"dynamic case {index}");
                    return;
                }
                Assert.EndsWith(": " + e.Message, expected);
                return;
            }
            var r = session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
            Assert.Equal(c.GetProperty("token_lengths").EnumerateArray().Select(x => x.GetInt32()), r.TokenLengths);
            float tol = ScoreTolerance;
            var expectedScores = c.GetProperty("scores").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < expectedScores.Length; i++)
                Assert.True(ScoreWithin(expectedScores[i], r.Scores[i], tol),
                    $"score {i}: expected {expectedScores[i]} got {r.Scores[i]}");
            int t = 0;
            foreach (var ts in c.GetProperty("token_scores").EnumerateArray())
            {
                var e = ts.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                for (int i = 0; i < e.Length; i++)
                    Assert.True(ScoreWithin(e[i], r.TokenScores[t][i], tol),
                        $"token score {t}/{i}: expected {e[i]} got {r.TokenScores[t][i]}");
                t++;
            }
        }
    }

    /// <summary>Relative tolerance of the text-scoring log-probabilities: 1e-3 on the recording's SIMD tier; off it
    /// (GoldenTextCheck) XNNPACK's other micro-kernels move them by up to 2.5e-3 (measured on the AVX2 / AVX / SSE
    /// tiers), so 5e-3 there.</summary>
    private static float ScoreTolerance => GoldenTextCheck.IsRecordingTier ? 1e-3f : 5e-3f;

    private static bool ScoreWithin(float expected, float actual, float tol) => Math.Abs(expected - actual) <= tol * Math.Max(1, Math.Abs(expected));
}
