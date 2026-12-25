// Golden tests of the decoding constraints (Components/ConstrainedDecoding) against upstream's engine
// (tools/golden/make_decoding_golden.py): greedy conversation replies with repetition / presence / frequency
// penalties, no-repeat n-grams and suppressed tokens. Replies are compared with GoldenTextCheck (exact on the recording's
// SIMD tier; off it a near-tie in the port's logits after the constraints may change them).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class DecodingConstraintGoldenTests
{
    private static readonly JsonArray Cases = (JsonArray)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "decoding", "decoding.json")))!["cases"]!;

    public static IEnumerable<object[]> Indices() => Enumerable.Range(0, Cases.Count).Select(i => new object[] { i });

    private static float F(JsonNode? n, float d) => n is null ? d : (float)(double)n;

    private static int I(JsonNode? n, int d) => n is null ? d : (int)n;

    [Theory]
    [MemberData(nameof(Indices))]
    public void MatchesUpstream(int index)
    {
        var c = (JsonObject)Cases[index]!;
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, (string)c["model"]!), MaxNumTokens = 256 });
        var config = new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
            },
        };
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        var args = new OptionalArgs { MaxOutputTokens = (int)c["max_output_tokens"]!, ExtraContext = [] };
        if (c["repetition_penalty"] is JsonObject rp)
            args.RepetitionPenaltyConfig = new RepetitionPenaltyConfig(F(rp["repetition_penalty"], 1), F(rp["presence_penalty"], 0),
                F(rp["frequency_penalty"], 0), I(rp["window_size"], 0));
        if (c["no_repeat_ngram"] is JsonObject nr)
            args.NoRepeatNgramConfig = new NoRepeatNgramConfig(I(nr["no_repeat_ngram_size"], 0), I(nr["window_size"], 0));
        if (c["suppress_tokens"] is JsonArray st)
            args.SuppressTokensConfig = new SuppressTokensConfig(st.Select(t => (int)t!));
        var message = new JsonObject { ["role"] = "user", ["content"] = (string)c["prompt"]! };
        if (c["error"] is JsonValue err)
        {
            var e = Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(message, args));
            Assert.Contains(e.Code.ToString().ToUpperInvariant() is var _ ? ": " + e.Message : "", (string)err!);
            return;
        }
        string rendered = conversation.RenderMessageIntoString(message);
        using var trace = new SamplingTrace(engine);
        var reply = conversation.SendMessage(message, args);
        string text = string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));
        string expected = (string)c["reply"]!;
        GoldenTextCheck.TextMatches(expected, text, trace, engine.Tokenizer, $"decoding case {index}");
    }

}
