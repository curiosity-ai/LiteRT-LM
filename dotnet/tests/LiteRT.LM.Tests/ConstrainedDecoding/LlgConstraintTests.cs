// Port of runtime/components/constrained_decoding/llg_constraint_test.cc.
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;
using static LiteRT.LM.Tests.ConstrainedDecoding.ConstraintTestUtil;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class LlgConstraintTests
{
    private static IConstraintProvider CreateProvider()
    {
        var tokenizer = new FakeTokenizer(["<pad>", "<eos>", "a", "b", "\""], text => text switch
        {
            "a" => [2],
            "b" => [3],
            "\"" => [4],
            "ab" => [2, 3],
            _ => [],
        });
        return LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [1] });
    }

    private static IConstraint Create(LlgConstraintType type, string s) => CreateProvider().CreateConstraint(new LlGuidanceConstraintArg(type, s));

    [Fact]
    public void GetVocabularySize() => Assert.Equal(5, Create(LlgConstraintType.Regex, "a+").VocabularySize);

    [Fact]
    public void ComputeBitmapTest()
    {
        var constraint = Create(LlgConstraintType.Regex, "a+");
        var bitmap = ComputeBitmap(constraint, constraint.Start());
        Assert.True(bitmap.Get(2)); // a
        Assert.False(bitmap.Get(3)); // b
    }

    [Fact]
    public void ComputeMask()
    {
        var constraint = Create(LlgConstraintType.Regex, "a+");
        var mask = constraint.ComputeMask(constraint.Start());
        var bitmapMask = Assert.IsType<BitmapLogitMask>(mask);
        Assert.True(bitmapMask.IsAllowed(2)); // a
        Assert.False(bitmapMask.IsAllowed(3)); // b
        // Verify Apply on logits.
        var logits = new float[5];
        mask!.Apply(logits);
        Assert.Equal(0.0f, logits[2]);
        Assert.True(float.IsNegativeInfinity(logits[3]));
    }

    [Fact]
    public void TransitionAndEnd()
    {
        var constraint = Create(LlgConstraintType.Regex, "a");
        var state = constraint.Start();
        Assert.False(constraint.IsEnded(state));
        ComputeBitmap(constraint, state);
        state = constraint.ComputeNext(state, 2);
        ComputeBitmap(constraint, state);
        Assert.True(constraint.IsEnded(state));
    }

    [Fact]
    public void InvalidTransition()
    {
        var constraint = Create(LlgConstraintType.Regex, "a");
        var state = constraint.Start();
        // Upstream ignores the result: committing a disallowed token may fail.
        try
        {
            constraint.ComputeNext(state, 3); // b
        }
        catch (LiteRtLmException)
        {
        }
    }

    [Fact]
    public void LarkConstraint()
    {
        var constraint = Create(LlgConstraintType.Lark, "start: \"a\"");
        Assert.True(ComputeBitmap(constraint, constraint.Start()).Get(2)); // a allowed
    }

    [Fact]
    public void JsonConstraint()
    {
        var constraint = Create(LlgConstraintType.JsonSchema, """{"type": "string"}""");
        Assert.True(ComputeBitmap(constraint, constraint.Start()).Get(4)); // " allowed
    }

    private static void CheckSequenceAb(IConstraint constraint)
    {
        var state = constraint.Start();
        // 1. Check start: expect 'a'.
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(2));
        Assert.False(bitmap.Get(3));
        // 2. Consume 'a'.
        state = constraint.ComputeNext(state, 2);
        Assert.False(constraint.IsEnded(state));
        // 3. Check middle: expect 'b'.
        bitmap = ComputeBitmap(constraint, state);
        Assert.False(bitmap.Get(2));
        Assert.True(bitmap.Get(3));
        // 4. Consume 'b'.
        state = constraint.ComputeNext(state, 3);
        // 5. Check end.
        ComputeBitmap(constraint, state);
        Assert.True(constraint.IsEnded(state));
    }

    [Fact]
    public void RegexSequenceTest() => CheckSequenceAb(Create(LlgConstraintType.Regex, "ab"));

    [Fact]
    public void LarkSequenceTest() => CheckSequenceAb(Create(LlgConstraintType.Lark, "start: \"a\" \"b\""));

    [Fact]
    public void JsonSequenceTest()
    {
        var constraint = Create(LlgConstraintType.JsonSchema, """{"type": "string"}""");
        var state = constraint.Start();
        Assert.True(ComputeBitmap(constraint, state).Get(4));
        state = constraint.ComputeNext(state, 4);
        Assert.False(constraint.IsEnded(state));
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(2));
        Assert.True(bitmap.Get(4));
        state = constraint.ComputeNext(state, 2);
        Assert.False(constraint.IsEnded(state));
        bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(2));
        Assert.True(bitmap.Get(4));
        state = constraint.ComputeNext(state, 4);
        ComputeBitmap(constraint, state);
        Assert.True(constraint.IsEnded(state));
    }

    [Fact]
    public void ComputeNextDoesNotMutateInputState()
    {
        var constraint = Create(LlgConstraintType.Regex, "ab");
        var state0 = constraint.Start();
        var mask0 = constraint.ComputeMask(state0);
        Assert.True(IsAllowed(mask0, 2));
        Assert.False(IsAllowed(mask0, 3));

        // Speculatively advance from state_0 -> state_1 ('a') -> state_2 ('b').
        var state1 = constraint.ComputeNext(state0, 2);
        var mask1 = constraint.ComputeMask(state1);
        Assert.False(IsAllowed(mask1, 2));
        Assert.True(IsAllowed(mask1, 3));

        var state2 = constraint.ComputeNext(state1, 3);
        var mask2 = constraint.ComputeMask(state2);
        Assert.True(IsAllowed(mask2, 1)); // <eos>
        Assert.False(IsAllowed(mask2, 2));
        Assert.False(IsAllowed(mask2, 3));
        Assert.True(constraint.IsEnded(state2));

        // state_0 and state_1 were not mutated in place by ComputeNext.
        Assert.False(constraint.IsEnded(state0));
        var mask0Recomputed = constraint.ComputeMask(state0);
        Assert.True(IsAllowed(mask0Recomputed, 2));
        Assert.False(IsAllowed(mask0Recomputed, 3));
        Assert.False(constraint.IsEnded(state1));
        var mask1Recomputed = constraint.ComputeMask(state1);
        Assert.False(IsAllowed(mask1Recomputed, 2));
        Assert.True(IsAllowed(mask1Recomputed, 3));

        // Branching from state_0 again after rejecting speculative draft tokens must succeed.
        var state1Retry = constraint.ComputeNext(state0, 2);
        var bitmap1Retry = ComputeBitmap(constraint, state1Retry);
        Assert.False(bitmap1Retry.Get(2));
        Assert.True(bitmap1Retry.Get(3));
    }

    [Fact]
    public void ComputeMaskAndBitmapAreIdempotentAfterStop()
    {
        var constraint = Create(LlgConstraintType.Regex, "a");
        var state = constraint.ComputeNext(constraint.Start(), 2); // 'a'
        // The first ComputeMask transitions llguidance to its stopped state and returns the EOS-only mask.
        var mask1 = constraint.ComputeMask(state);
        Assert.True(constraint.IsEnded(state));
        Assert.True(IsAllowed(mask1, 1));
        Assert.False(IsAllowed(mask1, 2));
        // Later ComputeMask and ComputeBitmap calls on the stopped state succeed and return the EOS-only mask.
        var mask2 = constraint.ComputeMask(state);
        Assert.True(IsAllowed(mask2, 1));
        Assert.False(IsAllowed(mask2, 2));
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(1));
        Assert.False(bitmap.Get(2));
    }

    [Fact]
    public void SpeculativeDecodingDraftRejectionOnJsonSchemaPreservesGrammar()
    {
        // 0: <pad>, 1: <eos>, 2: {, 3: }, 4: ", 5: :, 6: ,, 7: "intent", 8: "slots", 9: UN, 10: SUPPORTED, 11: KNOWN
        string[] vocab = ["<pad>", "<eos>", "{", "}", "\"", ":", ",", "\"intent\"", "\"slots\"", "UN", "SUPPORTED", "KNOWN"];
        var tokenizer = new FakeTokenizer(vocab, text =>
        {
            var ids = new List<int>();
            while (text.Length > 0)
            {
                int bestId = -1;
                int bestLen = 0;
                for (int id = 2; id < vocab.Length; id++)
                    if (vocab[id].Length > bestLen && text.StartsWith(vocab[id], StringComparison.Ordinal))
                    {
                        bestId = id;
                        bestLen = vocab[id].Length;
                    }
                if (bestId < 0) return [];
                ids.Add(bestId);
                text = text[bestLen..];
            }
            return [.. ids];
        });
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [1] });
        const string schema = """
            {
              "type": "object",
              "additionalProperties": false,
              "required": ["intent", "slots"],
              "properties": {
                "intent": {"type": "string", "enum": ["UNSUPPORTED", "UNKNOWN"]},
                "slots": {"type": "object", "additionalProperties": {"type": "string"}}
              }
            }
            """;
        var constraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.JsonSchema, schema));

        // Advance the verified state through {"intent":" (tokens 2, 7, 5, 4).
        var verified = constraint.Start();
        foreach (int token in new[] { 2, 7, 5, 4 }) verified = constraint.ComputeNext(verified, token);

        // An MTP round (gamma = 3) at {"intent":": the drafter proposes 9 ("UN"), 11 ("KNOWN"), 4 ('"').
        Assert.True(IsAllowed(constraint.ComputeMask(verified), 9));
        var draft0 = constraint.ComputeNext(verified, 9);
        var draftMask1 = constraint.ComputeMask(draft0);
        Assert.True(IsAllowed(draftMask1, 10));
        Assert.True(IsAllowed(draftMask1, 11));
        var draft1 = constraint.ComputeNext(draft0, 11);
        Assert.True(IsAllowed(constraint.ComputeMask(draft1), 4));
        _ = constraint.ComputeNext(draft1, 4);

        // The verifier accepts 9, rejects 11 and samples the bonus token 10 ("SUPPORTED"): draft_state_0's mask must
        // still reflect {"intent":"UN.
        var recomputed = constraint.ComputeMask(draft0);
        Assert.True(IsAllowed(recomputed, 10));
        Assert.False(IsAllowed(recomputed, 6));

        verified = constraint.ComputeNext(draft0, 10);
        // The rest, ","slots":{}} (4, 6, 8, 5, 2, 3, 3), is allowed and ends in a state that allows only <eos>.
        foreach (int token in new[] { 4, 6, 8, 5, 2, 3, 3 })
        {
            Assert.True(IsAllowed(constraint.ComputeMask(verified), token));
            verified = constraint.ComputeNext(verified, token);
        }
        var finalMask = constraint.ComputeMask(verified);
        Assert.True(constraint.IsEnded(verified));
        Assert.True(IsAllowed(finalMask, 1));
        Assert.False(IsAllowed(finalMask, 3));
    }

    /// <summary>CreateTwoEosProvider: a vocabulary with two EOS tokens, "&lt;eos&gt;" and "&lt;end&gt;", neither listed
    /// as a special token.</summary>
    private static IConstraintProvider CreateTwoEosProvider()
    {
        var tokenizer = new FakeTokenizer(["<pad>", "<eos>", "a", "b", "<end>"], text => text switch
        {
            "a" => [2],
            "b" => [3],
            _ => [],
        });
        return LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [1, 4] });
    }

    [Fact]
    public void LlgConstraintMultipleEosTest_AnyEosTokenEndsTheOutput()
    {
        var constraint = CreateTwoEosProvider().CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "a+"));
        var state = constraint.Start();
        var startBitmap = ComputeBitmap(constraint, state);
        Assert.False(startBitmap.Get(1));
        Assert.False(startBitmap.Get(4));
        state = constraint.ComputeNext(state, 2);
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(1));
        Assert.True(bitmap.Get(4));
        state = constraint.ComputeNext(state, 4);
        // llguidance applies the stop when it computes the next mask.
        var endBitmap = ComputeBitmap(constraint, state);
        Assert.True(constraint.IsEnded(state));
        Assert.False(endBitmap.Get(2));
    }

    [Fact]
    public void LlgConstraintMultipleEosTest_EosTokensAreNotText()
    {
        // Text, then 'b'. As plain text, "<eos>" and "<end>" would match the text.
        var constraint = CreateTwoEosProvider().CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "[^b]*b"));
        var state = constraint.ComputeNext(constraint.Start(), 2);
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(2));
        Assert.True(bitmap.Get(3));
        Assert.False(bitmap.Get(1));
        Assert.False(bitmap.Get(4));
    }

    [Fact]
    public void LlgConstraintMultipleEosTest_EndedConstraintAllowsEveryEosToken()
    {
        var constraint = CreateTwoEosProvider().CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "a"));
        var state = constraint.ComputeNext(constraint.Start(), 2);
        var mask = constraint.ComputeMask(state);
        Assert.True(constraint.IsEnded(state));
        Assert.True(IsAllowed(mask, 1));
        Assert.True(IsAllowed(mask, 4));
        Assert.False(IsAllowed(mask, 2));
        var bitmap = ComputeBitmap(constraint, state);
        Assert.True(bitmap.Get(1));
        Assert.True(bitmap.Get(4));
        Assert.False(bitmap.Get(2));
    }
}
