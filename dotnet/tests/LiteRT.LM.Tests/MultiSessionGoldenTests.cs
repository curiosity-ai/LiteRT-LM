// Golden tests of several sessions on one engine (Engine.EnsureActive, a port of the resource manager's context
// switching) against upstream's engine (tools/golden/make_multi_session_golden.py): interleaved greedy conversations
// a conversation created after another one is closed, and conversation clones (greedy and seeded sampling). Off the
// recording's SIMD tier a reply may leave the engine's at a near-tie (GoldenTextCheck); that conversation (and its
// clones) is not compared afterwards.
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
        var sampler = (JsonObject)c["sampler"]!;
        float Get(string name, float dflt) => sampler[name] is JsonValue v ? (float)v : dflt;
        var samplerParams = new SamplerParameters
        {
            Type = SamplerParameters.Types.Type.TopP, K = (int)sampler["top_k"]!, P = Get("top_p", 0.95f),
            Temperature = Get("temperature", 1.0f), Seed = sampler["seed"] is JsonValue seed ? (int)seed : 0,
        };
        var convs = new Dictionary<int, LiteRT.LM.Conversation.Conversation>();
        // Conversations whose sampled reply differed from the engine's (see below): later turns are not compared.
        var diverged = new HashSet<int>();
        // The messages each conversation was sent, its clone source's included.
        var lineage = new Dictionary<int, List<JsonObject>>();
        LiteRT.LM.Conversation.Conversation Conv(int i)
        {
            if (!convs.TryGetValue(i, out var conv))
                convs[i] = conv = LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
                {
                    SessionConfig = new SessionConfig { SamplerParams = samplerParams.Clone() },
                });
            return conv;
        }
        Conv(0);
        Conv(1);
        using var trace = new SamplingTrace(engine);
        int maxOutput = (int)c["max_output_tokens"]!;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            if (turn["clone"] is JsonArray pair)
            {
                convs[(int)pair[1]!] = convs[(int)pair[0]!].Clone();
                lineage[(int)pair[1]!] = [.. lineage.GetValueOrDefault((int)pair[0]!) ?? []];
                if (diverged.Contains((int)pair[0]!)) diverged.Add((int)pair[1]!);
                continue;
            }
            if (turn["close"] is JsonValue closed)
            {
                int i = (int)closed!;
                convs[i].Dispose();
                convs.Remove(i);
                continue;
            }
            int who = (int)turn["conversation"]!;
            var conv = Conv(who);

            var message = new JsonObject { ["role"] = "user", ["content"] = (string)turn["message"]! };
            if (!lineage.TryGetValue(who, out var sentSoFar)) lineage[who] = sentSoFar = [];
            sentSoFar.Add(message);
            var args = new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] };
            if (turn["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() => conv.SendMessage(message, args));
                Assert.Contains(": " + e.Message, (string)err!);
                continue;
            }
            trace.Clear();
            var reply = conv.SendMessage(message, args);
            if (diverged.Contains(who)) continue;
            string text = string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));
            if (text != (string)turn["reply"]! && !GoldenTextCheck.IsRecordingTier)
            {
                // Off the recording's SIMD tier the reply may leave the engine's at a near-tie (GoldenTextCheck), greedy
                // or sampled; the port's own logits at that token show it, so a context switching error (which changes
                // them) still fails. The conversation's later turns depend on the reply.
                GoldenTextCheck.TextMatches((string)turn["reply"]!, text, trace, engine.Tokenizer, $"multi-session case {index} conversation {who}");
                diverged.Add(who);
                continue;
            }
            if (text != (string)turn["reply"]! && samplerParams.K > 1)
            {
                // A sampled reply can differ from the engine's at a near-tie of a single conversation (SessionGoldenTests
                // bounds those). That is no context-switching error only if the conversation's messages, sent to one
                // conversation alone, give the same reply in the port.
                using var solo = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)c["model"]!), MaxNumTokens = 256 });
                var alone = LiteRT.LM.Conversation.Conversation.Create(solo, new ConversationConfig { SessionConfig = new SessionConfig { SamplerParams = samplerParams.Clone() } });
                JsonObject soloReply = null!;
                foreach (var m in sentSoFar)
                    soloReply = alone.SendMessage((JsonObject)m.DeepClone(), new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
                Assert.Equal(string.Concat(((JsonArray)soloReply["content"]!).Select(i => (string?)i!["text"] ?? "")), text);
                diverged.Add(who);
                continue;
            }
            Assert.Equal((string)turn["reply"]!, text);
            Assert.Equal((int)turn["token_count"]!, conv.GetTokenCount());
        }
    }

    /// <summary>A clone continues from its source's KV cache and random state: like the engine (the clone turns of
    /// multi_session.json), a clone and its source sent the same message give the same sampled reply, and the source is
    /// unaffected by the clone's turns.</summary>
    [Fact]
    public void SampledCloneContinuesLikeItsSource()
    {
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 256 });
        var config = new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 40, P = 0.9f, Temperature = 1.0f, Seed = 7 },
            },
        };
        var args = new OptionalArgs { MaxOutputTokens = 8, ExtraContext = [] };
        JsonObject User(string text) => new() { ["role"] = "user", ["content"] = text };
        string Text(JsonObject r) => string.Concat(((JsonArray)r["content"]!).Select(i => (string?)i!["text"] ?? ""));
        var source = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        source.SendMessage(User("Hello"), args);
        var clone = source.Clone();
        Assert.Equal(source.History.Count, clone.History.Count);
        string fromClone = Text(clone.SendMessage(User("Go on"), args));
        string fromClone2 = Text(clone.SendMessage(User("Why?"), args));
        Assert.Equal(fromClone, Text(source.SendMessage(User("Go on"), args)));
        Assert.Equal(fromClone2, Text(source.SendMessage(User("Why?"), args)));
        Assert.Equal(clone.GetTokenCount(), source.GetTokenCount());
    }
}
