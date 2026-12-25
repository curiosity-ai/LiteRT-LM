// Golden tests of constrained decoding against upstream's engine (tools/golden/make_constrained_decoding_golden.py,
// tests/golden/constrained_decoding/constrained_decoding.json): conversation replies with a response format (regex /
// JSON schema through the LLGuidance constraint provider) and with the model data processors' tool call constraints
// (enable_constrained_decoding, tool_choice), greedy and seeded, and the engine's errors (llguidance's grammar errors
// with their excerpts, unknown special tokens, unknown allowed functions). Replies are compared with GoldenTextCheck.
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
        using var trace = new SamplingTrace(engine);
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
            trace.Clear();
            var reply = conversation.SendMessage(message, Args(turn, maxOutput, extra));
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            // Every reply, the test_lm models' included, is the engine's (their logits used to differ by up to 1.4e-2,
            // which needed a near-tie replay; with the LiteRT port's XNNPACK reductions and odml.rms_norm lowering they
            // equal the engine's) on the recording's SIMD tier; on the others the first differing token must be a
            // near-tie (GoldenTextCheck), and the rest of the conversation depends on it.
            if (!GoldenTextCheck.ReplyMatches(turn["reply"]!, reply, trace, engine.Tokenizer, $"constrained {id} turn {turnIndex}")) break;
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
            turnIndex++;
        }
    }
}
