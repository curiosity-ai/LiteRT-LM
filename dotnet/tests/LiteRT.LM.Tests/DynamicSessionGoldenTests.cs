// Golden tests of Engine / Session on runtime/testdata/test_lm_dynamic.litertlm, the model with dynamic sequence and
// context dimensions that the engine runs with LlmLiteRtCompiledModelExecutorDynamic (upstream's engine, litert-lm-api
// 0.21.0, recorded by tools/golden/make_session_golden.py into tests/golden/session/test_lm_dynamic.json).
// The model's logits cover more ids than its 4000-piece tokenizer, so every decode fails detokenizing its first token:
// upstream's error names that token, which the port must decode too (greedy and seeded sampling). Text scoring of
// " the answer is 42" runs one prefill and the per-token scores over several dynamic prefill runs.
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
                var e = Assert.ThrowsAny<LiteRtLmException>(() =>
                {
                    if (scoring) session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
                    else session.RunDecode();
                });
                // Upstream's message is "<C API call> failed with status <code>: <code name>: <message>".
                Assert.EndsWith(": " + e.Message, expected);
                return;
            }
            var r = session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
            Assert.Equal(c.GetProperty("token_lengths").EnumerateArray().Select(x => x.GetInt32()), r.TokenLengths);
            var expectedScores = c.GetProperty("scores").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < expectedScores.Length; i++)
                Assert.True(Math.Abs(expectedScores[i] - r.Scores[i]) <= 1e-3f * Math.Max(1, Math.Abs(expectedScores[i])),
                    $"score {i}: expected {expectedScores[i]} got {r.Scores[i]}");
            int t = 0;
            foreach (var ts in c.GetProperty("token_scores").EnumerateArray())
            {
                var e = ts.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                for (int i = 0; i < e.Length; i++)
                    Assert.True(Math.Abs(e[i] - r.TokenScores[t][i]) <= 1e-3f * Math.Max(1, Math.Abs(e[i])),
                        $"token score {t}/{i}: expected {e[i]} got {r.TokenScores[t][i]}");
                t++;
            }
        }
    }
}
