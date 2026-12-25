// Golden tests of streaming audio across turns and conversations against upstream's engine (litert-lm-api, CPU),
// recorded by tools/golden/make_streaming_audio_golden.py on tests/golden/streaming_audio (a generic model with a
// streaming audio encoder; README there): every conversation's session has the audio modality on (the C API's
// EnableConfiguredModalities) and so its own streaming encoder context, which carries the encoder's recurrent state and
// first-chunk flag from turn to turn, switches with the LLM context between conversations, is cloned with the
// conversation and is reset when the only session closes. Per message: the rendered prompt, the reply and the token
// count, and for the marked steps every LLM run's inputs (the audio embedding rows bit for bit on the recording's SIMD
// tier, see MultimodalGoldenTests) and logits. Replies are compared with GoldenTextCheck; a conversation whose reply
// left upstream's at a near-tie (off the recording's tier) still runs its later steps but is not compared any more.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class StreamingAudioGoldenTests
{
    private static readonly JsonObject Golden =
        (JsonObject)JsonNode.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "streaming_audio", "streaming_audio.json")))!;

    public static IEnumerable<object[]> Cases() => ((JsonArray)Golden["cases"]!).Select(c => new object[] { (string)c!["name"]! });

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name)
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["name"]! == name)!;
        using var engine = Engine.Engine.Create(new EngineSettings
        {
            ModelPath = Path.Combine(TestData.Root, (string)Golden["model"]!),
            MaxNumTokens = (int)c["max_num_tokens"]!,
            AudioBackend = Backend.Cpu,
        });
        var sampler = (JsonObject)c["sampler"]!;
        float Get(string key, float dflt) => sampler[key] is JsonValue v ? (float)v : dflt;
        ConversationConfig NewConfig()
        {
            var sessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters
                {
                    Type = SamplerParameters.Types.Type.TopP, K = (int)sampler["top_k"]!, P = Get("top_p", 0.95f), Temperature = Get("temperature", 1.0f),
                    Seed = sampler["seed"] is JsonValue seed ? (int)seed : 0,
                },
            };
            SessionConfig.EnableConfiguredModalities(engine.Settings, sessionConfig);
            return new ConversationConfig { SessionConfig = sessionConfig };
        }
        var conversations = new Dictionary<string, LiteRT.LM.Conversation.Conversation>();
        LiteRT.LM.Conversation.Conversation Conv(string n)
        {
            if (!conversations.TryGetValue(n, out var conv)) conversations[n] = conv = LiteRT.LM.Conversation.Conversation.Create(engine, NewConfig());
            return conv;
        }

        var runs = new List<MultimodalGoldenTests.Run>();
        var executor = engine.Executor;
        executor.PreGraphRunCallback = (signature, step, inputs) => runs.Add(MultimodalGoldenTests.Capture(signature, step, inputs, executor.ProcessedTokens.GetCopyOfTokens()[0]));
        executor.PostGraphRunCallback = (_, _, outputs) =>
        {
            if (outputs.TryGetValue("logits", out var logits)) runs[^1].Logits = logits.AsSpan<float>()[..(int)logits.TensorType.Layout.NumElements].ToArray();
        };
        int maxOutput = (int)c["max_output_tokens"]!;
        using var trace = new SamplingTrace(engine);
        // Conversations whose reply left upstream's at a near-tie off the recording's SIMD tier (GoldenTextCheck), and
        // their clones: their later steps depend on it and are not compared.
        var diverged = new HashSet<string>();
        int stepIndex = 0;
        foreach (var node in (JsonArray)c["steps"]!)
        {
            var step = (JsonObject)node!;
            string at = $"{name} step {stepIndex++}";
            if (step["close"] is JsonValue close)
            {
                conversations[(string)close!].Dispose();
                conversations.Remove((string)close!);
                continue;
            }
            if (step["clone"] is JsonArray clone)
            {
                conversations[(string)clone[1]!] = Conv((string)clone[0]!).Clone();
                if (diverged.Contains((string)clone[0]!)) diverged.Add((string)clone[1]!);
                continue;
            }
            string convName = (string)step["conv"]!;
            var conversation = Conv(convName);
            if (diverged.Contains(convName))
            {
                // Still run the step (the other conversations' context switches go on), without comparing it.
                try
                {
                    conversation.SendMessage(MultimodalGoldenTests.Resolve((JsonObject)step["message"]!), new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
                }
                catch (LiteRtLmException)
                {
                    // E.g. the context is full now; upstream's step depended on its own reply.
                }
                continue;
            }
            var message = MultimodalGoldenTests.Resolve((JsonObject)step["message"]!);
            Assert.Equal((string)step["rendered"]!, conversation.RenderMessageIntoString(message));
            runs.Clear();
            if (step["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] }));
                MultimodalGoldenTests.AssertUpstreamError((string)err!, e, (JsonObject)step["message"]!);
                Assert.Equal((int)step["token_count_after_error"]!, conversation.GetTokenCount());
                continue;
            }
            trace.Clear();
            var reply = conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [] });
            reply.Remove(EndOfTurn.FinishReasonKey);
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            if (step["executor_runs"] is JsonArray expectedRuns) MultimodalGoldenTests.AssertRunsMatch(expectedRuns, runs, at);
            if (!GoldenTextCheck.ReplyMatches(step["reply"]!, reply, trace, engine.Tokenizer, "streaming audio " + at))
            {
                diverged.Add(convName);
                continue;
            }
            Assert.Equal((int)step["token_count"]!, conversation.GetTokenCount());
        }
    }
}
