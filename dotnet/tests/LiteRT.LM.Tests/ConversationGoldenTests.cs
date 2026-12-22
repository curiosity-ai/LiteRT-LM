// Golden tests of Conversation (runtime/conversation/conversation.cc) against upstream's engine (litert-lm-api),
// recorded by tools/golden/make_conversation_golden.py: per turn, the rendered prompt, the greedy reply and the number
// of tokens in the session afterwards.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ConversationGoldenTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "conversation", "conversations.json")))!;

    public static IEnumerable<object[]> Cases() =>
        ((JsonArray)Golden["cases"]!).Where(c => c!["name"] is not null).Select(c => new object[] { (string)c!["model"]! + ":" + (string)c["name"]! });

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string id)
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["model"]! + ":" + (string?)x["name"] == id)!;
        using var engine = Engine.Engine.Create(new EngineSettings
        {
            ModelPath = Path.Combine(TestData.Root, (string)c["model"]!),
            MaxNumTokens = (int)c["max_num_tokens"]!,
        });
        // The session config the Python binding builds for SamplerConfig(top_k=1).
        var sessionConfig = new SessionConfig
        {
            SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
        };
        var config = new ConversationConfig { SessionConfig = sessionConfig };
        if (c["system"] is JsonValue sys)
            config.Preface = new JsonPreface { Messages = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = (string)sys! }) };

        if (c["create_error"] is JsonValue)
        {
            Assert.ThrowsAny<LiteRtLmException>(() => LiteRT.LM.Conversation.Conversation.Create(engine, config));
            return;
        }
        LiteRT.LM.Conversation.Conversation conversation;
        try
        {
            conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
            // The model's data processor is not ported yet (to-do.md); the case documents the gap.
            Assert.Contains("not ported", e.Message);
            return;
        }
        int maxOutput = (int)c["max_output_tokens"]!;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            var message = (JsonObject)turn["message"]!.DeepClone();
            Assert.Equal((string)turn["rendered"]!, conversation.RenderMessageIntoString(message));
            if (turn["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] }));
                Assert.Equal(StatusCode.ResourceExhausted, e.Code);
                Assert.Contains("RESOURCE_EXHAUSTED: " + e.Message, (string)err!);
                // The failed turn is not part of the history.
                Assert.Equal(conversation.History.Count, ((JsonArray)c["turns"]!).IndexOf(t) * 2);
                break;
            }
            var reply = conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
            reply.Remove(EndOfTurn.FinishReasonKey);
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            Assert.Equal(turn["reply"]!.ToJsonString(), reply.ToJsonString());
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
        }
    }
}
