// Golden tests of Conversation (runtime/conversation/conversation.cc) against upstream's engine (litert-lm-api),
// recorded by tools/golden/make_conversation_golden.py: per turn, the rendered prompt, the greedy reply and the number
// of tokens in the session afterwards.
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
            var reply = conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
            reply.Remove(EndOfTurn.FinishReasonKey);
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            string expectedReply = turn["reply"]!.ToJsonString();
            if (expectedReply != reply.ToJsonString())
            {
                int[] bos = before.Length == 0 && conversation.Session.Config.StartTokenId >= 0 ? [conversation.Session.Config.StartTokenId] : [];
                int[] context = [.. bos, .. before, .. engine.Tokenizer.TextToTokenIds(rendered)];
                string model = (string)c["model"]!;
                AssertGreedyDivergesAtNearTie(Path.Combine(TestData.Root, model), (int)c["max_num_tokens"]!, engine.Tokenizer, context,
                    TextOf(turn["reply"]!), TextOf(reply), maxOutput,
                    model.Contains("/test_lm", StringComparison.Ordinal) ? CompositeNearTieTolerance : NearTieTolerance);
                // The rest of the conversation continues from a different reply.
                break;
            }
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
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

    /// <summary>The largest logit difference between the port and the engine that a near-tie may hide
    /// (see SessionGoldenTests).</summary>
    private const double NearTieTolerance = 5e-3;

    /// <summary>On the test_lm models the port's default-mode logits match the XNNPACK interpreter's (ai-edge-litert,
    /// AUTO) to ~5e-7 (ExecutorGoldenTests), but upstream's engine differs from that interpreter by more than
    /// <see cref="NearTieTolerance"/> on some prompts: its CPU path lowers test_lm's odml.rms_norm composites, which
    /// the interpreter wheel leaves undelegated, and runs its own kernel builds (to-do.md).</summary>
    private const double CompositeNearTieTolerance = 2e-2;

    /// <summary>Where a greedy reply differs, replays the decode from the same context with the executor and requires
    /// that the engine's token at the first difference was within <paramref name="tolerance"/> of the port's.</summary>
    private static void AssertGreedyDivergesAtNearTie(string model, int maxNumTokens, Tokenizer.Tokenizer tok, int[] context, string expected, string actual,
        int maxOutputTokens, double tolerance)
    {
        using var e = ExecutorTests.CreateExecutor(model, maxNumTokens: maxNumTokens);
        e.Prefill(context);
        var ids = new List<int>();
        for (int step = 0; step < maxOutputTokens; step++)
        {
            var logits = (step == 0 ? e.DecodeLogits() : e.DecodeLogits([ids[^1]])).AsSpan<float>().ToArray();
            int chosen = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[chosen]) chosen = i;
            string text = Prefix([.. ids, chosen]);
            if (expected.StartsWith(text, StringComparison.Ordinal) || text.StartsWith(expected, StringComparison.Ordinal))
            {
                ids.Add(chosen);
                if (text.Length >= expected.Length) break;
                continue;
            }
            double best = double.PositiveInfinity;
            for (int t = 0; t < logits.Length; t++)
                if (t != chosen && logits[chosen] - logits[t] <= tolerance && expected.StartsWith(Prefix([.. ids, t]), StringComparison.Ordinal))
                    best = Math.Min(best, logits[chosen] - logits[t]);
            Assert.True(best <= tolerance,
                $"step {step}: the engine's reply \"{expected}\" and the port's \"{actual}\" differ at a choice that is no near-tie.");
            return;
        }
        Assert.Fail($"The replayed decode matches the engine's reply \"{expected}\" but the conversation produced \"{actual}\".");

        string Prefix(List<int> t) => tok.TokenIdsToText(t.ToArray()).TrimEnd('\uFFFD');
    }
}
