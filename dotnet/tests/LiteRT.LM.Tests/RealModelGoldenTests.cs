// Real models from HuggingFace (too large to commit), checked against upstream's engine when they are present: set
// LITERT_LM_REAL_MODELS_DIR to a directory holding them. Goldens: tools/golden/make_real_model_golden.py (litert-lm-api).
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class RealModelGoldenTests
{
    /// <summary>The near-tie margin off the recording's SIMD tier (GoldenTextCheck): this model's logits differ by up
    /// to 2.2 between the tiers, and the divergences measured needed moves of up to 0.33.</summary>
    private const double RealModelMargin = 0.5;

    /// <summary>
    /// litert-community/Qwen3-0.6B (Qwen3-0.6B.litertlm: 28 layers, int8 dynamic-range weights, odml.rms_norm
    /// composites, thinking channel): greedy multi-turn conversations give upstream's replies and token counts exactly.
    /// The model's dynamic-range layers amplify last-bit differences into different tokens, so this checks the LiteRT
    /// port's XNNPACK-arithmetic kernels end to end. Off the recording's SIMD tier, a reply may leave upstream's at a
    /// near-tie (GoldenTextCheck); that conversation's later turns are not compared.
    /// </summary>
    [Fact]
    public void Qwen3GreedyConversationsMatchUpstream()
    {
        string? dir = System.Environment.GetEnvironmentVariable("LITERT_LM_REAL_MODELS_DIR");
        string model = dir == null ? "" : Path.Combine(dir, "Qwen3-0.6B.litertlm");
        if (!File.Exists(model)) return; // Not available: nothing to check.
        var golden = (JsonArray)JsonNode.Parse(File.ReadAllText(
            Path.Combine(TestData.Root, "dotnet", "tests", "golden", "real_models", "qwen3_0_6b_greedy.json")))!;
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = model, MaxNumTokens = 1024 });
        using var trace = new SamplingTrace(engine);
        int conversationIndex = 0;
        foreach (JsonArray turns in golden.Cast<JsonArray>())
        {
            // The session config the Python binding builds for SamplerConfig(top_k=1).
            var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
            {
                SessionConfig = new SessionConfig
                {
                    SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
                },
            });
            int turnIndex = 0;
            foreach (JsonObject turn in turns.Cast<JsonObject>())
            {
                trace.Clear();
                var reply = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = (string)turn["prompt"]! },
                    new OptionalArgs { MaxOutputTokens = 160 });
                // The repository's conversation.cc adds finish_reason / executor_stats; litert-lm-api 0.21.0 predates them.
                reply.Remove(EndOfTurn.FinishReasonKey);
                reply.Remove(EndOfTurn.ExecutorStatsKey);
                // Exact on the recording's SIMD tier; on the others the first differing token must be a near-tie
                // (GoldenTextCheck), and the conversation's later turns depend on it.
                if (!GoldenTextCheck.ReplyMatches(turn["reply"]!, reply, trace, engine.Tokenizer, $"real model conversation {conversationIndex} turn {turnIndex}", RealModelMargin)) break;
                Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
                turnIndex++;
            }
            conversationIndex++;
        }
    }
}
