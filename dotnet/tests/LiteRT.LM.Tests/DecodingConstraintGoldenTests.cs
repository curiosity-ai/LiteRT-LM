// Golden tests of the decoding constraints (Components/ConstrainedDecoding) against upstream's engine
// (tools/golden/make_decoding_golden.py): greedy conversation replies with repetition / presence / frequency
// penalties, no-repeat n-grams and suppressed tokens.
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
        var reply = conversation.SendMessage(message, args);
        string text = string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));
        string expected = (string)c["reply"]!;
        if (text == expected) return;
        // Only the test_lm models (whose logits differ from the engine's by up to ~1.4e-2, see to-do.md) may diverge,
        // and only at a near-tie of the constrained logits.
        string model = Path.Combine(TestData.Root, (string)c["model"]!);
        Assert.True(model.Contains("test_lm", StringComparison.Ordinal), $"\"{expected}\" vs \"{text}\"");
        int[] context = [conversation.Session.Config.StartTokenId, .. engine.Tokenizer.TextToTokenIds(rendered)];
        AssertDivergesAtNearTie(model, engine.Tokenizer, context, args, expected, text, (int)c["max_output_tokens"]!);
    }

    private const double Tolerance = 2e-2;

    /// <summary>Replays the constrained greedy decode with the executor; at the first token where the engine's reply
    /// leaves the replay, the engine's token must be within <see cref="Tolerance"/> of the replay's.</summary>
    private static void AssertDivergesAtNearTie(string model, Tokenizer.Tokenizer tok, int[] context, OptionalArgs args, string expected,
        string actual, int maxOutputTokens)
    {
        using var e = ExecutorTests.CreateExecutor(model, maxNumTokens: 256);
        var composite = new CompositeConstraint();
        if (args.RepetitionPenaltyConfig is { Enabled: true } rp) composite.AddConstraint(new RepetitionPenaltyConstraint(tok.VocabSize, rp));
        if (args.NoRepeatNgramConfig is { Enabled: true } nr) composite.AddConstraint(new NoRepeatNgramConstraint(tok.VocabSize, nr));
        if (args.SuppressTokensConfig is { Enabled: true } st) composite.AddConstraint(new SuppressTokensConstraint(tok.VocabSize, st));
        var decoder = new ConstrainedDecoder(composite, 1);
        e.Prefill(context);
        var ids = new List<int>();
        for (int step = 0; step < maxOutputTokens; step++)
        {
            var buffer = step == 0 ? e.DecodeLogits() : e.DecodeLogits([ids[^1]]);
            if (step > 0) decoder.UpdateState([ids[^1]]);
            var logits = buffer.AsSpan<float>().ToArray();
            decoder.ProcessLogits(logits, 1, logits.Length);
            int chosen = 0;
            for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[chosen]) chosen = i;
            string prefix = Prefix([.. ids, chosen]);
            if (expected.StartsWith(prefix, StringComparison.Ordinal))
            {
                ids.Add(chosen);
                if (prefix.Length >= expected.Length) break;
                continue;
            }
            double best = double.PositiveInfinity;
            for (int t = 0; t < logits.Length; t++)
                if (t != chosen && !float.IsNegativeInfinity(logits[t]) && logits[chosen] - logits[t] <= Tolerance &&
                    expected.StartsWith(Prefix([.. ids, t]), StringComparison.Ordinal))
                    best = Math.Min(best, logits[chosen] - logits[t]);
            Assert.True(best <= Tolerance, $"step {step}: the engine's \"{expected}\" and the port's \"{actual}\" differ at a choice that is no near-tie.");
            return;
        }
        Assert.Fail($"The replayed decode matches the engine's reply \"{expected}\" but the conversation produced \"{actual}\".");

        string Prefix(List<int> t) => tok.TokenIdsToText(t.ToArray()).TrimEnd('\uFFFD');
    }
}
