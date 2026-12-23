// Golden tests of constrained decoding against upstream's engine (tools/golden/make_constrained_decoding_golden.py,
// tests/golden/constrained_decoding/constrained_decoding.json): conversation replies with a response format (regex /
// JSON schema through the LLGuidance constraint provider) and with the model data processors' tool call constraints
// (enable_constrained_decoding, tool_choice), greedy and seeded, and the engine's errors (llguidance's grammar errors
// with their excerpts, unknown special tokens, unknown allowed functions).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class ConstrainedDecodingGoldenTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "constrained_decoding", "constrained_decoding.json")))!;

    public static TheoryData<string> Cases()
    {
        var data = new TheoryData<string>();
        foreach (var c in (JsonArray)Golden["cases"]!)
            if (c!["engine_error"] is null) data.Add((string)c["model"]! + ":" + (string)c["name"]!);
        return data;
    }

    /// <summary>The OptionalArgs the C API builds for a response format and an OpenAI tool choice.</summary>
    private static OptionalArgs Args(JsonObject turn, int maxOutput, JsonObject? extraContext = null)
    {
        var args = new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = (JsonObject?)extraContext?.DeepClone() ?? [] };
        if (turn["response_format"] is JsonObject rf)
            args.DecodingConstraint = new LlGuidanceConstraintArg((string)rf["type"]! == "regex" ? LlgConstraintType.Regex : LlgConstraintType.JsonSchema,
                (string)rf["value"]!);
        if (turn["tool_choice"] is { } tc) args.ToolChoice = ToolChoice.Parse(tc);
        return args;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string id)
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["model"]! + ":" + (string?)x["name"] == id)!;
        // The litert-lm-api 0.21.0 wheel predates the byte-level BPE token decoding of LlgConstraintProvider (issue
        // #3510): on byte-level vocabularies (the DeepSeek test model) its constraints treat "Ġ" / "Ċ" as text.
        LlgConstraintProvider.EmulateWithoutByteLevelBpe.Value = true;
        using var engine = Engine.Engine.Create(new EngineSettings
        {
            ModelPath = Path.Combine(TestData.Root, (string)c["model"]!),
            MaxNumTokens = (int)c["max_num_tokens"]!,
        });
        // The session config the Python binding builds for SamplerConfig(**sampler).
        var sampler = (JsonObject)c["sampler"]!;
        float Get(string key, float dflt) => sampler[key] is JsonValue v ? (float)v : dflt;
        var config = new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters
                {
                    Type = SamplerParameters.Types.Type.TopP, K = (int)sampler["top_k"]!, P = Get("top_p", 0.95f), Temperature = Get("temperature", 1.0f),
                    Seed = sampler["seed"] is JsonValue seed ? (int)seed : 0,
                },
            },
            EnableConstrainedDecoding = (bool)c["constrained"]!,
            // litert_lm_conversation_config_set_constraint_provider(LL_GUIDANCE): LlGuidanceConfig() with the session's
            // single-token stop sequences as EOS tokens.
            ConstraintProviderConfig = (bool)c["provider"]! && (bool)c["constrained"]! ? new LlGuidanceConfig() : null,
        };
        // The Python binding's extra_context goes to the preface and to every message.
        var extra = c["extra_context"] as JsonObject;
        if (c["tools"] is JsonArray || extra is not null)
            config.Preface = new JsonPreface { Tools = c["tools"]?.DeepClone(), ExtraContext = extra?.DeepClone() };
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        int maxOutput = (int)c["max_output_tokens"]!;
        int turnIndex = 0;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            var message = (JsonObject)turn["message"]!.DeepClone();
            if (turn["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(message, Args(turn, maxOutput, extra)));
                MultimodalGoldenTests.AssertUpstreamError((string)err!, e, message);
                break;
            }
            string rendered = conversation.RenderMessageIntoString(message);
            var reply = conversation.SendMessage(message, Args(turn, maxOutput, extra));
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            var expected = (JsonObject)turn["reply"]!;
            if (expected.ToJsonString() != reply.ToJsonString())
            {
                // Only the test_lm models (whose logits differ from the engine's by up to ~1.4e-2, see to-do.md) may
                // diverge, at the first turn, and only at a near-tie of the constrained logits.
                string model = (string)c["model"]!;
                Assert.True(model.Contains("test_lm", StringComparison.Ordinal) && turnIndex == 0,
                    $"{id} turn {turnIndex}:\nexpected {expected.ToJsonString()}\nactual   {reply.ToJsonString()}");
                int[] context = [conversation.Session.Config.StartTokenId, .. engine.Tokenizer.TextToTokenIds(rendered)];
                AssertDivergesAtNearTie(engine, model, (int)c["max_num_tokens"]!, config, turn, context, TextOf(expected), TextOf(reply), maxOutput);
                return;
            }
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
            turnIndex++;
        }
    }

    private static string TextOf(JsonNode reply) => string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

    /// <summary>The largest logit difference between the port and the engine on the test_lm models (see
    /// ConversationGoldenTests.CompositeNearTieTolerance).</summary>
    private const double Tolerance = 2e-2;

    /// <summary>Replays the constrained decode with the executor (same context, constraint, sampler and random stream as
    /// the session); at the first token where the engine's reply leaves the replay, the engine's token must be a
    /// near-tie of the port's under the masked logits.</summary>
    private static void AssertDivergesAtNearTie(Engine.Engine engine, string model, int maxNumTokens, ConversationConfig config, JsonObject turn,
        int[] context, string expected, string actual, int maxOutputTokens)
    {
        var tok = engine.Tokenizer;
        var stopTokenIds = config.ResolvedSessionConfig.StopTokenIds;
        IConstraint? constraint;
        if (turn["response_format"] is JsonObject)
            constraint = ConstraintProviderFactory.CreateConstraintProvider(new LlGuidanceConfig(), tok, stopTokenIds)
                .CreateConstraint(Args(turn, maxOutputTokens).DecodingConstraint!);
        else
        {
            var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config.ResolvedProcessorConfig, config.ResolvedPreface, tok,
                stopTokenIds, true);
            var toolChoice = Args(turn, maxOutputTokens).ToolChoice;
            constraint = toolChoice is null ? processor.CreateConstraint(config.ResolvedPreface.Tools) : processor.CreateConstraint(config.ResolvedPreface.Tools, toolChoice);
        }
        Assert.NotNull(constraint);
        var decoder = new ConstrainedDecoder(constraint!, 1);
        var p = config.ResolvedSessionConfig.SamplerParams;
        using var e = ExecutorTests.CreateExecutor(Path.Combine(TestData.Root, model), maxNumTokens: maxNumTokens);
        e.Prefill(context);
        var rng = Components.RandomState.FromSeed(p.Seed).Sampling;
        var ids = new List<int>();
        var u = new float[1];
        for (int step = 0; step < maxOutputTokens; step++)
        {
            var logits = (step == 0 ? e.DecodeLogits() : e.DecodeLogits([ids[^1]])).AsSpan<float>().ToArray();
            decoder.ProcessLogits(logits, 1, logits.Length);
            Components.SamplerParamsUtil.DrawSamplingUniforms(p, rng, u);
            int chosen = Components.SamplingCpuUtil.TopKTopPSampling(logits, p.K, p.P, p.Temperature, u, 1, 1, out _)[0][0];
            string text = Prefix([.. ids, chosen]);
            if (expected.StartsWith(text, StringComparison.Ordinal) || text.StartsWith(expected, StringComparison.Ordinal))
            {
                ids.Add(chosen);
                decoder.UpdateState([chosen]);
                if (text.Length >= expected.Length) break;
                continue;
            }
            // The engine chose another allowed token here, one whose text continues the engine's.
            var (candidates, _) = Components.SamplingCpuUtil.TopKCandidatesOfRow(logits, Math.Max(p.K, 64));
            double best = double.PositiveInfinity;
            foreach (int t in candidates)
                if (t != chosen && !float.IsNegativeInfinity(logits[t]) && expected.StartsWith(Prefix([.. ids, t]), StringComparison.Ordinal))
                    best = Math.Min(best, Margin(logits, p, u[0], chosen, t));
            Assert.True(best == 0, $"step {step}: the engine's \"{expected}\" and the port's \"{actual}\" differ at a choice that is no near-tie (margin {best}).");
            return;
        }
        Assert.Fail($"The replayed decode matches the engine's reply \"{expected}\" but the conversation produced \"{actual}\".");

        string Prefix(List<int> t) => tok.TokenIdsToText(t.ToArray()).TrimEnd('\uFFFD');
    }

    /// <summary>SessionGoldenTests.Margin with the test_lm tolerance: 0 if logits perturbed by at most
    /// <see cref="Tolerance"/> could make the sampler (with the same uniform) choose <paramref name="other"/>.</summary>
    private static double Margin(float[] logits, SamplerParameters p, float uniform, int chosen, int other)
    {
        if (p.K <= 1) return Math.Max(0, logits[chosen] - logits[other] - Tolerance);
        var (ids, _) = Components.SamplingCpuUtil.TopKCandidatesOfRow(logits, p.K);
        var probs = Components.SamplingCpuUtil.Softmax(logits, ids, p.Temperature, 1, 1, out _)[0];
        int o = Array.IndexOf(ids, other);
        if (o < 0) return double.PositiveInfinity;
        double factor = Math.Exp(2 * Tolerance / Math.Max(p.Temperature, 1e-6f));
        double po = probs[o], before = 0, upTo = 0, total = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            total += probs[i];
            if (probs[i] > po * factor) before += probs[i];
            if (probs[i] >= po / factor) upTo += probs[i];
        }
        if (before / factor > Math.Min(p.P * factor, total)) return double.PositiveInfinity; // outside any nucleus
        double sampleLo = uniform * Math.Min(p.P / factor, total), sampleHi = uniform * total;
        double lo = before / factor, hi = upTo * factor;
        return sampleHi < lo ? lo - sampleHi : sampleLo > hi ? sampleLo - hi : 0;
    }
}
