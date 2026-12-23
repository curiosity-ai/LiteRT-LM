// Golden tests of speculative decoding (MTP) through the Conversation API against upstream's engine (litert-lm-api,
// CPU), recorded by tools/golden/make_speculative_golden.py on tests/golden/speculative/speculative_test.litertlm (a tiny
// model with verify signatures and an MTP drafter, see the README there): per turn the streamed chunks (a speculative
// round streams all its tokens at once), the reply, the token count and the turn's executor stats (MTP rounds, drafted,
// accepted and emitted tokens, plain steps). Greedy speculative decoding must give the replies of plain decoding.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SpeculativeGoldenTests
{
    private static readonly JsonObject Golden =
        (JsonObject)JsonNode.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "speculative", "speculative.json")))!;

    public static IEnumerable<object[]> Cases() => ((JsonArray)Golden["cases"]!).Select(c => new object[] { (string)c!["name"]! });

    /// <summary>The counters the golden compares (the latencies are wall-clock times).</summary>
    private static readonly string[] Metrics =
    [
        ExecutorStats.PlainStepsMetric, ExecutorStats.MtpRoundsMetric, ExecutorStats.MtpNumDraftTokensMetric, ExecutorStats.MtpNumAcceptedTokensMetric,
        ExecutorStats.MtpEmittedTokensMetric, ExecutorStats.MtpLenientAcceptedTokensMetric, ExecutorStats.MtpModeSwitchesMetric,
    ];

    private static SpeculativeDecodingConfig ParseConfig(JsonNode? node)
    {
        if (node is not JsonObject o) return new SpeculativeDecodingConfig();
        SpeculativeDecodingMode? mode = o["mode"] is JsonValue m
            ? (string)m! switch { "ON" => SpeculativeDecodingMode.On, "OFF" => SpeculativeDecodingMode.Off, _ => SpeculativeDecodingMode.Adaptive }
            : null;
        return new SpeculativeDecodingConfig { Mode = mode, Lenience = o["lenience"] is JsonValue l ? (float)l : null };
    }

    private static LiteRT.LM.Conversation.Conversation NewConversation(Engine.Engine engine, JsonObject c, SpeculativeDecodingConfig sessionConfig)
    {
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
                SpeculativeDecodingConfig = sessionConfig,
            },
        };
        return LiteRT.LM.Conversation.Conversation.Create(engine, config);
    }

    private static Engine.Engine NewEngine(JsonObject c, SpeculativeDecodingConfig engineConfig) => Engine.Engine.Create(new EngineSettings
    {
        ModelPath = Path.Combine(TestData.Root, (string)Golden["model"]!),
        MaxNumTokens = (int)c["max_num_tokens"]!,
        SpeculativeDecodingConfig = engineConfig,
    });

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name)
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["name"]! == name)!;
        bool timingDependent = (bool)c["timing_dependent"]!;
        using var engine = NewEngine(c, ParseConfig(c["engine_config"]));
        var conversation = NewConversation(engine, c, ParseConfig(c["session_config"]));
        int maxOutput = (int)c["max_output_tokens"]!;
        int turnIndex = 0;
        var replies = new List<string>();
        foreach (var node in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)node!;
            string at = $"{name} turn {turnIndex++}";
            var message = (JsonObject)turn["message"]!.DeepClone();
            var chunks = new List<string>();
            string? finishReason = null;
            JsonObject? endOfTurn = null;
            LiteRtLmException? error = null;
            try
            {
                conversation.SendMessageStream(message, m =>
                {
                    if (m[EndOfTurn.FinishReasonKey] is JsonValue f)
                    {
                        finishReason = (string)f!;
                        endOfTurn = m;
                        return;
                    }
                    if (m["content"] is JsonArray items)
                        chunks.Add(string.Concat(items.Where(i => (string?)i!["type"] == "text").Select(i => (string)i!["text"]!)));
                }, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
            }
            catch (LiteRtLmException e)
            {
                error = e;
            }
            // The golden's stats are the end-of-turn message's, like the turn's here.
            var stats = EndOfTurn.GetExecutorStats(endOfTurn);
            var expectedChunks = ((JsonArray)turn["chunks"]!).Select(x => (string)x!).ToList();
            if (turn["finish_reason"] is null && expectedChunks.Count == 0)
            {
                // The Python binding ends the stream without an error when the context is full.
                Assert.NotNull(error);
                Assert.Contains("Max number of tokens reached", error!.Message);
                Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
                replies.Add("");
                continue;
            }
            Assert.True(error is null, $"{at}: {error}");
            replies.Add(string.Concat(chunks));
            Assert.Equal((string)turn["reply"]!, string.Concat(chunks));
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
            Assert.Equal((string?)turn["finish_reason"], finishReason);
            if (timingDependent) continue;
            Assert.Equal(expectedChunks, chunks);
            var expectedStats = (JsonObject)turn["executor_stats"]!;
            foreach (var metric in Metrics)
                Assert.True((expectedStats[metric] is JsonValue v ? (long)v : 0) == (stats?.GetMetricAsInt64(metric) ?? 0),
                    $"{at}: {metric} {stats?.GetMetricAsInt64(metric)} != {expectedStats[metric]?.ToJsonString() ?? "0"}");
        }
        if (c["plain_replies"] is JsonArray plain) Assert.Equal(plain.Select(p => (string)p!), replies);
    }

    /// <summary>Greedy speculative decoding gives the tokens of plain decoding (the port against itself, every case's
    /// turns, more output tokens).</summary>
    [Fact]
    public void GreedySpeculativeDecodingMatchesPlainDecoding()
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["name"]! == "greedy_engine_on")!;
        string[] turns = ["Hello", "Tell me more about the weather today.", "Thanks", "What is in this picture?", "Count the objects."];
        List<string> Run(SpeculativeDecodingMode mode)
        {
            using var engine = NewEngine(c, new SpeculativeDecodingConfig { Mode = mode });
            var conversation = NewConversation(engine, c, new SpeculativeDecodingConfig());
            var replies = new List<string>();
            foreach (var t in turns)
                replies.Add(conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = t },
                    new OptionalArgs { MaxOutputTokens = 48, ExtraContext = [] })["content"]?.ToJsonString() ?? "");
            if (mode == SpeculativeDecodingMode.On) Assert.True(engine.Executor.Stats.MtpNumAcceptedTokens > 0);
            return replies;
        }
        Assert.Equal(Run(SpeculativeDecodingMode.Off), Run(SpeculativeDecodingMode.On));
    }

    /// <summary>Port of session_advanced_test.cc's RunDecodeVerifiesTheDraft / RunDecodeVerifiesTheDraftTokensThatFit on the
    /// real executor: a draft that plain greedy decoding would produce is verified by the first decode step and the reply is
    /// the plain one; the output budget trims the draft.</summary>
    [Fact]
    public void RunDecodeVerifiesTheDraft()
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["name"]! == "greedy_engine_off")!;
        using var engine = NewEngine(c, new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.Off });
        Assert.True(engine.Executor.SupportsDraftVerification);
        var greedy = new SessionConfig { SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy, K = 1 } };
        string plain;
        int[] plainIds;
        {
            var session = engine.CreateSession(greedy);
            session.RunPrefill("Hello World!");
            var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 12 });
            plain = responses.Texts[0];
            plainIds = engine.Tokenizer.TextToTokenIds(plain).ToArray();
        }
        Assert.True(plainIds.Length >= 4, plain);
        {
            var session = engine.CreateSession(greedy);
            session.RunPrefill("Hello World!");
            var before = engine.Executor.Stats.Snapshot();
            var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 12, DraftTokenIds = plainIds[..3] });
            Assert.Equal(plain, responses.Texts[0]);
            var stats = ExecutorStats.Subtract(engine.Executor.Stats.Snapshot(), before);
            Assert.Equal((1, 3, 3), (stats.DraftVerifications, stats.DraftVerifyDraftTokens, stats.DraftVerifyAcceptedTokens));
        }
        {
            var session = engine.CreateSession(greedy);
            session.RunPrefill("Hello World!");
            var before = engine.Executor.Stats.Snapshot();
            session.RunDecode(new DecodeConfig { MaxOutputTokens = 3, DraftTokenIds = plainIds[..3] });
            // The 3 output tokens leave room for 2 draft tokens and the token after them.
            Assert.Equal(2, ExecutorStats.Subtract(engine.Executor.Stats.Snapshot(), before).DraftVerifyDraftTokens);
        }
    }
}
