// Golden tests of Conversation (runtime/conversation/conversation.cc) against upstream's engine (litert-lm-api),
// recorded by tools/golden/make_conversation_golden.py: per turn, the rendered prompt, the greedy reply and the number
// of tokens in the session afterwards. Replies are compared with GoldenTextCheck: exact on the recording's SIMD tier; off
// it a reply may leave upstream's at a near-tie, and the case's later turns (and that turn's token count) are skipped.
using System.Text.Json.Nodes;
using LiteRT.LM.Components;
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
        var prefaceMessages = new JsonArray();
        if (c["system"] is JsonValue sys) prefaceMessages.Add(new JsonObject { ["role"] = "system", ["content"] = (string)sys! });
        if (c["messages"] is JsonArray history)
            foreach (var m in history) prefaceMessages.Add(m!.DeepClone());
        if (prefaceMessages.Count > 0 || c["tools"] is JsonArray)
            config.Preface = new JsonPreface { Messages = prefaceMessages.Count > 0 ? prefaceMessages : null, Tools = c["tools"]?.DeepClone() };
        if (c["chat_template"] is JsonValue tpl)
            config.OverwritePromptTemplate = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, (string)tpl!)));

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
        using var trace = new SamplingTrace(engine);
        int turnIndex = 0;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            var message = (JsonObject)turn["message"]!.DeepClone();
            if (turn["rendered"] is null)
            {
                AssertUpstreamError((string)turn["error"]!, Assert.ThrowsAny<LiteRtLmException>(() => conversation.RenderMessageIntoString(message)));
                break;
            }
            Assert.Equal((string)turn["rendered"]!, conversation.RenderMessageIntoString(message));
            if (turn["error"] is JsonValue err)
            {
                int historyBefore = conversation.History.Count;
                AssertUpstreamError((string)err!, Assert.ThrowsAny<LiteRtLmException>(() =>
                    conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] })));
                // A turn whose input did not fit the context window is not part of the history; after any other error
                // upstream keeps the message.
                bool contextFull = ((string)err!).Contains("ContextLimitReached", StringComparison.Ordinal);
                Assert.Equal(historyBefore + (contextFull ? 0 : 1), conversation.History.Count);
                break;
            }
            var before = engine.Executor.ProcessedTokens.GetCopyOfTokens()[0];
            string rendered = (string)turn["rendered"]!;
            trace.Clear();
            var reply = conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
            reply.Remove(EndOfTurn.FinishReasonKey);
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            // Off the recording's SIMD tier a reply may leave upstream's at a near-tie (GoldenTextCheck); the later turns
            // depend on it.
            if (!GoldenTextCheck.ReplyMatches(turn["reply"]!, reply, trace, engine.Tokenizer, $"conversation {id} turn {turnIndex}")) break;
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
            turnIndex++;
        }
    }

    /// <summary>Checks a port exception against the engine's error text ("... failed with status NAME (n): NAME: message").</summary>
    private static void AssertUpstreamError(string upstream, LiteRtLmException e)
    {
        var m = System.Text.RegularExpressions.Regex.Match(upstream, @"status (\w+) \(\d+\): ");
        Assert.True(m.Success, upstream);
        string name = m.Groups[1].Value;
        Assert.Equal(name.Replace("_", ""), e.Code.ToString(), ignoreCase: true);
        Assert.Contains(name + ": " + e.Message, upstream);
    }

    private static string TextOf(JsonNode reply) =>
        string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

}
