// Golden tests of several sessions on one engine (Engine.EnsureActive, a port of the resource manager's context
// switching) against upstream's engine (tools/golden/make_multi_session_golden.py): interleaved greedy conversations
// and a conversation created after another one is closed.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class MultiSessionGoldenTests
{
    private static readonly JsonArray Cases = (JsonArray)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "multi_session", "multi_session.json")))!["cases"]!;

    public static IEnumerable<object[]> Indices() => Enumerable.Range(0, Cases.Count).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Indices))]
    public void MatchesUpstream(int index)
    {
        var c = (JsonObject)Cases[index]!;
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)c["model"]!), MaxNumTokens = 256 });
        var convs = new Dictionary<int, LiteRT.LM.Conversation.Conversation>();
        LiteRT.LM.Conversation.Conversation Conv(int i)
        {
            if (!convs.TryGetValue(i, out var conv))
                convs[i] = conv = LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
                {
                    SessionConfig = new SessionConfig
                    {
                        SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
                    },
                });
            return conv;
        }
        Conv(0);
        Conv(1);
        int maxOutput = (int)c["max_output_tokens"]!;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            if (turn["close"] is JsonValue closed)
            {
                int i = (int)closed!;
                convs[i].Session.Close();
                convs.Remove(i);
                continue;
            }
            var conv = Conv((int)turn["conversation"]!);
            var message = new JsonObject { ["role"] = "user", ["content"] = (string)turn["message"]! };
            var args = new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] };
            if (turn["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() => conv.SendMessage(message, args));
                Assert.Contains(": " + e.Message, (string)err!);
                continue;
            }
            var reply = conv.SendMessage(message, args);
            Assert.Equal((string)turn["reply"]!, string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? "")));
            Assert.Equal((int)turn["token_count"]!, conv.GetTokenCount());
        }
    }
}
