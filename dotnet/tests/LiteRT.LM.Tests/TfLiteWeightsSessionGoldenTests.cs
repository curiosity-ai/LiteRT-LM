// Golden tests of Engine / Session on runtime/testdata/test_lm_tflite_weights.litertlm, a small LLM packed with
// externalized weights (`litert-lm pack --weights-in-model-graph=false`): its prefill / decode model, embedder and MTP
// drafter keep their constants in TFLiteWeights sections, the prefill / decode model also in the embedder's
// ("tflite_weights:tf_lite_embedder"). Goldens from upstream's engine (litert-lm-api 0.21.0,
// tools/golden/make_session_golden.py into tests/golden/session/test_lm_tflite_weights.json, 64 tokens). Decoded texts
// are compared with GoldenTextCheck (exact on the recording's SIMD tier, near-ties allowed off it).
// Port addition: the file-backed counterparts of engine_advanced_impl_test's
// CreateEngine_StreamedModelLoading_ExternalWeightsOnCpuMatchesFileBacked and ..._ExternalWeightsMtpOnCpuMatchesFile
// (ported in StreamedEngineTests): the engine's decodes match upstream's, with speculative decoding (the MTP drafter's
// external weights) too; the streamed engine is checked against the goldens as well.
using System.Text.Json;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class TfLiteWeightsSessionGoldenTests
{
    private static string ModelPath => TestData.Runtime("test_lm_tflite_weights.litertlm");

    private static readonly Lazy<LiteRT.LM.Engine.Engine> TfLiteWeightsEngine =
        new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelPath = ModelPath, MaxNumTokens = Golden().RootElement.GetProperty("max_num_tokens").GetInt32(),
        }));

    private static JsonDocument Golden() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "test_lm_tflite_weights.json")));

    public static TheoryData<int> Cases()
    {
        var d = new TheoryData<int>();
        int n = Golden().RootElement.GetProperty("cases").GetArrayLength();
        for (int i = 0; i < n; i++) d.Add(i);
        return d;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(int index)
    {
        using var doc = Golden();
        var c = doc.RootElement.GetProperty("cases")[index];
        var engine = TfLiteWeightsEngine.Value;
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
                var e = Assert.ThrowsAny<LiteRtLmException>(() =>
                {
                    if (scoring) session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
                    else session.RunDecode();
                });
                // Upstream's message is "<C API call> failed with status <code>: <code name>: <message>".
                Assert.EndsWith(": " + e.Message, error.GetString()!);
                return;
            }
            if (!scoring)
            {
                using var trace = new SamplingTrace(engine);
                GoldenTextCheck.TextMatches(c.GetProperty("texts")[0].GetString()!, session.RunDecode().Texts[0], trace, engine.Tokenizer, $"tflite-weights case {index}");
                return;
            }
            var r = session.RunTextScoring([.. targets.EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
            Assert.Equal(c.GetProperty("token_lengths").EnumerateArray().Select(x => x.GetInt32()), r.TokenLengths);
            var expectedScores = c.GetProperty("scores").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            for (int i = 0; i < expectedScores.Length; i++)
                Assert.True(Math.Abs(expectedScores[i] - r.Scores[i]) <= 1e-3f * Math.Max(1, Math.Abs(expectedScores[i])),
                    $"score {i}: expected {expectedScores[i]} got {r.Scores[i]}");
        }
    }

    /// <summary>Speculative decoding loads the MTP drafter with its external weights: greedy decodes with speculative
    /// decoding off and on match upstream's (tests/golden/session/test_lm_tflite_weights_speculative.json, from
    /// tools/golden/make_external_weights_speculative_golden.py; upstream's two texts differ: on this random-weights
    /// model the verify passes' logits break near-ties differently than the decode steps').</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void ExternalWeightsMtpOnCpuMatchesUpstream(int index) => CheckSpeculativeGolden(index, streamed: false);

    /// <summary>The same with the model streamed (engine_advanced_impl_test's
    /// CreateEngine_StreamedModelLoading_ExternalWeightsMtpOnCpuMatchesFile): the weights are read from the
    /// TFLiteWeights sections' streams into host memory.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void StreamedExternalWeightsMtpOnCpuMatchesUpstream(int index) => CheckSpeculativeGolden(index, streamed: true);

    private static void CheckSpeculativeGolden(int index, bool streamed)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session",
            "test_lm_tflite_weights_speculative.json")));
        var c = doc.RootElement.GetProperty("cases")[index];
        var mode = c.GetProperty("mode").GetString() == "ON" ? SpeculativeDecodingMode.On : SpeculativeDecodingMode.Off;
        using var stream = streamed ? LiteRT.LM.Util.FileDataStream.Create(ModelPath) : null;
        using var engine = LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelPath = ModelPath, ModelAssets = stream is null ? null : ModelAssets.Create(stream),
            MaxNumTokens = doc.RootElement.GetProperty("max_num_tokens").GetInt32(),
            SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Mode = mode },
        });
        var session = engine.CreateSession(SessionGoldenTests.ConfigFor(JsonDocument.Parse("{\"top_k\":1}").RootElement, null));
        session.RunPrefill(doc.RootElement.GetProperty("prompt").GetString()!);
        var texts = session.RunDecode().Texts;
        Assert.Equal(c.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!), texts);
    }
}
