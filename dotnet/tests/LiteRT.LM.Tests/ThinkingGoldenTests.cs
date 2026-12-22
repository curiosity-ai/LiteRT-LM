// Golden tests of thinking configs and budgets in conversations against upstream's engine
// (tools/golden/make_thinking_golden.py): enable_thinking on and off, budgets -1 / 0 / 1 / 3, greedy and seeded, under the
// model's template and under a template whose prompt opens the thought channel.
using System.Text.Json.Nodes;
using LiteRT.LM.Components;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ThinkingGoldenTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "thinking", "thinking.json")))!;

    private static readonly List<JsonObject> SessionGolden = [.. ((JsonArray)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "fake_gemma4.json")))!["cases"]!).Cast<JsonObject>()];

    private static string TextOf(JsonNode reply) => string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

    public static IEnumerable<object[]> Indices() => Enumerable.Range(0, ((JsonArray)Golden["cases"]!).Count).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Indices))]
    public void MatchesUpstream(int index)
    {
        var c = (JsonObject)Golden["cases"]![index]!;
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)Golden["model"]!), MaxNumTokens = 160 });
        var sampler = (JsonObject)c["sampler"]!;
        float Get(string name, float dflt) => sampler[name] is JsonValue v ? (float)v : dflt;
        var config = new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters
                {
                    Type = SamplerParameters.Types.Type.TopP, K = (int)sampler["top_k"]!, P = Get("top_p", 0.95f),
                    Temperature = Get("temperature", 1.0f), Seed = sampler["seed"] is JsonValue seed ? (int)seed : 0,
                },
            },
        };
        if (c["template"] is JsonValue template) config.OverwritePromptTemplate = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, (string)template!)));
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        var args = new OptionalArgs { MaxOutputTokens = (int)c["max_output_tokens"]!, ExtraContext = [] };
        if (c["thinking"] is JsonObject t) args.ThinkingConfig = new ThinkingConfig((bool)t["enable_thinking"]!, (int)t["thinking_token_budget"]!);
        var message = new JsonObject { ["role"] = "user", ["content"] = "Hello" };
        if (c["error"] is JsonValue err)
        {
            var e = Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(message, args));
            Assert.Contains(": " + e.Message, (string)err!);
            return;
        }
        string rendered = conversation.RenderMessageIntoString(message, args);
        var reply = conversation.SendMessage(message, args);
        reply.Remove(EndOfTurn.FinishReasonKey);
        reply.Remove(EndOfTurn.ExecutorStatsKey);
        if (c["reply"]!.ToJsonString() != reply.ToJsonString() && (int)sampler["top_k"]! > 1)
        {
            // A sampled reply can differ at a near-tie. The session goldens hold this prompt and sampler and bound
            // that (SessionGoldenTests.AssertDivergesAtNearTie): the engine's reply must be its session decode, and the
            // port's the port's.
            var session = SessionGolden.Single(s => (string?)s["prompt"] == rendered && s["sampler"] is JsonObject so
                && (int)so["top_k"]! == (int)sampler["top_k"]! && (float?)so["top_p"] == (float?)sampler["top_p"] && (int?)so["seed"] == (int?)sampler["seed"]);
            string upstreamSession = (string)session["texts"]![0]!;
            Assert.StartsWith(TextOf(c["reply"]!), upstreamSession, StringComparison.Ordinal);
            var portSession = engine.CreateSession(conversation.Session.Config);
            portSession.RunPrefill(rendered);
            Assert.StartsWith(TextOf(reply), portSession.RunDecode().Texts[0], StringComparison.Ordinal);
            return;
        }
        Assert.Equal(c["reply"]!.ToJsonString(), reply.ToJsonString());
        Assert.Equal((int)c["token_count"]!, conversation.GetTokenCount());
    }

    /// <summary>With the thought channel configured (the engine's Python API cannot set channels, so this is a port-only
    /// check of Tasks::Decode's use of the constraint): a budget of N keeps the first N thought tokens of the unlimited
    /// reply, then forces the channel's end; a budget of 0 adds no constraint, like upstream (Tasks::Decode only
    /// applies it for a nonzero budget).</summary>
    [Fact]
    public void BudgetCutsTheThoughtChannel()
    {
        JsonObject Reply(int budget, out int tokens)
        {
            using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)Golden["model"]!), MaxNumTokens = 160 });
            var config = new ConversationConfig
            {
                SessionConfig = new SessionConfig
                {
                    SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f },
                },
                OverwritePromptTemplate = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "thinking", "thought_open.jinja"))),
                Channels = [new LiteRT.LM.Conversation.Channel("thought", "<|channel>thought\n", "<channel|>", true)],
            };
            var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
            var r = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Hello" },
                new OptionalArgs { MaxOutputTokens = 12, ExtraContext = [], ThinkingConfig = new ThinkingConfig(true, budget) });
            tokens = conversation.GetTokenCount();
            return r;
        }
        using var tokenizerEngine = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)Golden["model"]!), MaxNumTokens = 160 });
        var tok = tokenizerEngine.Tokenizer;
        var unlimited = Reply(-1, out _);
        string fullThought = (string)unlimited["channels"]!["thought"]!;
        Assert.Equal("", TextOf(unlimited));
        int[] thoughtIds = tok.TextToTokenIds(fullThought);
        Assert.Equal(unlimited.ToJsonString(), Reply(0, out _).ToJsonString());
        foreach (int budget in new[] { 1, 2, 5 })
        {
            var r = Reply(budget, out _);
            Assert.Equal(tok.TokenIdsToText(thoughtIds[..budget]), (string)r["channels"]!["thought"]!);
            Assert.NotEqual("", TextOf(r));
        }
    }
}
