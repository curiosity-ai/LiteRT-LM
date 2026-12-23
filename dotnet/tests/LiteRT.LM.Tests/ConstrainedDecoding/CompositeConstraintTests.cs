// Port of runtime/components/constrained_decoding/composite_constraint_test.cc. The CompositeConstraintParamTest cases
// run with float and half logits.
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class CompositeConstraintTests
{
    private static void Eq(float expected, float actual) => LogitsVariant.ExpectFloatEq(expected, actual);

    private static void ExpectMaskedOut(float value, bool half = false) => LogitsVariant.ExpectMaskedOut(value, half);

    private static StatusCode Code(Action action) => Assert.Throws<LiteRtLmException>(action).Code;

    private static float[] Filled(int n, float v)
    {
        var a = new float[n];
        Array.Fill(a, v);
        return a;
    }

    private static SuppressTokensConstraint Suppress(int vocabSize, params int[] tokens) => new(vocabSize, new SuppressTokensConfig(tokens));

    [Fact]
    public void EmptyCompositeConstraint()
    {
        const int vocabSize = 10;
        var composite = CompositeConstraint.Create(vocabSize);
        Assert.Equal(vocabSize, composite.VocabularySize);
        Assert.True(composite.IsEmpty);
        Assert.Equal(0, composite.Count);

        var state = composite.Start();
        Assert.NotNull(state);
        Assert.False(composite.IsEnded(state));

        var nextState = composite.ComputeNext(state, 3);
        Assert.NotNull(nextState);
        Assert.False(composite.IsEnded(nextState));

        var mask = composite.ComputeMask(state);
        Assert.NotNull(mask);
        Assert.Equal(MaskType.Composite, mask.Type);
        var logits = Filled(vocabSize, 1.0f);
        mask.Apply(logits);
        foreach (float l in logits) Eq(1.0f, l);
    }

    [Fact]
    public void AddConstraintPopulatesVocabSize()
    {
        var composite = CompositeConstraint.Create();
        Assert.Equal(0, composite.VocabularySize);
        composite.AddConstraint(Suppress(50, 1, 2));
        Assert.Equal(50, composite.VocabularySize);
        Assert.Equal(1, composite.Count);
        Assert.False(composite.IsEmpty);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void SingleConstraintDelegation(bool half)
    {
        const int vocabSize = 5;
        var composite = CompositeConstraint.Create(vocabSize);
        composite.AddConstraint(new FakeConstraint([1, 3, 0], vocabSize));

        var state = composite.Start();
        Assert.False(composite.IsEnded(state));

        // Step 1: the initial state expects token 1.
        var logits = LogitsVariant.Apply(composite.ComputeMask(state)!, Filled(vocabSize, 0.0f), half);
        Eq(0.0f, logits[1]);
        ExpectMaskedOut(logits[0], half);
        ExpectMaskedOut(logits[2], half);
        ExpectMaskedOut(logits[3], half);

        state = composite.ComputeNext(state, 1);
        Assert.False(composite.IsEnded(state));

        // Step 2: next expects token 3.
        logits = LogitsVariant.Apply(composite.ComputeMask(state)!, Filled(vocabSize, 2.0f), half);
        Eq(2.0f, logits[3]);
        ExpectMaskedOut(logits[1], half);

        state = composite.ComputeNext(state, 3);
        Assert.False(composite.IsEnded(state));
        state = composite.ComputeNext(state, 0);
        Assert.True(composite.IsEnded(state));
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void MultipleHardConstraintsChaining(bool half)
    {
        const int vocabSize = 6;
        var composite = CompositeConstraint.Create([Suppress(vocabSize, 1, 2), Suppress(vocabSize, 2, 4)]);
        var logits = LogitsVariant.Apply(composite.ComputeMask(composite.Start())!, Filled(vocabSize, 5.0f), half);
        // Allowed: 0, 3, 5 -> untouched; disallowed: 1, 2, 4 -> masked out.
        Eq(5.0f, logits[0]);
        Eq(5.0f, logits[3]);
        Eq(5.0f, logits[5]);
        ExpectMaskedOut(logits[1], half);
        ExpectMaskedOut(logits[2], half);
        ExpectMaskedOut(logits[4], half);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void HardAndSoftConstraintsChaining(bool half)
    {
        const int vocabSize = 4;
        var composite = CompositeConstraint.Create([
            Suppress(vocabSize, 1),
            new RepetitionPenaltyConstraint(vocabSize, new RepetitionPenaltyConfig(2.0f, 1.0f, 0.5f, 0)),
        ]);
        var state = composite.Start();
        // Feed tokens: 0 (once), 1 (once), 2 (twice).
        foreach (int t in new[] { 0, 1, 2, 2 }) state = composite.ComputeNext(state, t);
        var logits = LogitsVariant.Apply(composite.ComputeMask(state)!, Filled(vocabSize, 10.0f), half);
        // Token 0: (10.0 / 2.0) - (1.0 + 1 * 0.5) = 3.5
        Eq(3.5f, logits[0]);
        // Token 1: suppressed by the hard constraint -> MUST remain masked out.
        ExpectMaskedOut(logits[1], half);
        // Token 2: (10.0 / 2.0) - (1.0 + 2 * 0.5) = 3.0
        Eq(3.0f, logits[2]);
        Eq(10.0f, logits[3]);
    }

    [Theory]
    [MemberData(nameof(LogitsVariant.Values), MemberType = typeof(LogitsVariant))]
    public void NoRepeatNgramAndRepetitionPenaltyChaining(bool half)
    {
        const int vocabSize = 5;
        var composite = CompositeConstraint.Create(vocabSize);
        composite.AddConstraint(new NoRepeatNgramConstraint(vocabSize, new NoRepeatNgramConfig(2, 0)));
        composite.AddConstraint(new RepetitionPenaltyConstraint(vocabSize, new RepetitionPenaltyConfig(1.5f, 0.0f, 0.0f, 0)));
        var state = composite.Start();
        // Bigram (1, 2), then 3, then 1 again (the prefix of the bigram).
        foreach (int t in new[] { 1, 2, 3, 1 }) state = composite.ComputeNext(state, t);
        var logits = LogitsVariant.Apply(composite.ComputeMask(state)!, Filled(vocabSize, 6.0f), half);
        Eq(6.0f, logits[0]);
        Eq(6.0f, logits[4]);
        // Token 2 would repeat the bigram (1, 2).
        ExpectMaskedOut(logits[2], half);
        // Tokens 1 and 3: 6.0 / 1.5 = 4.0
        Eq(4.0f, logits[1]);
        Eq(4.0f, logits[3]);
    }

    /// <summary>Chained execution of a JSON schema constraint, a repetition penalty and a thinking budget
    /// constraint (a TEST_F upstream: float logits only).</summary>
    [Fact]
    public void ChainedExecution_JsonSchema_RepetitionPenalty_ThinkingBudget()
    {
        const int vocabSize = 7;
        // 0: <pad>, 1: <eos>, 2: "a", 3: "b", 4: "\"", 5: <start_thought>, 6: <end_thought>
        var tokenizer = new FakeTokenizer(["<pad>", "<eos>", "a", "b", "\"", "<start_thought>", "<end_thought>"], text => text switch
        {
            "a" => [2],
            "b" => [3],
            "\"" => [4],
            "<start_thought>" => [5],
            "<end_thought>" => [6],
            "ab" => [2, 3],
            _ => [],
        });
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [1] });
        Assert.Equal(1, tokenizer.GetTokensCalls);

        // 1. JSON schema constraint: accepts a JSON string (e.g. "a").
        var jsonConstraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.JsonSchema, """{"type": "string"}"""));
        // 2. Thinking budget of 2 thinking tokens, start = {5}, end = {6}, wrapping the JSON schema constraint.
        var thinking = new ThinkingBudgetConstraint(jsonConstraint, 2, [5], [6], vocabSize);
        // 3. Repetition penalty factor 2.0.
        var repetition = new RepetitionPenaltyConstraint(vocabSize, new RepetitionPenaltyConfig(2.0f, 0.0f, 0.0f, 0));

        var composite = CompositeConstraint.Create(vocabSize);
        composite.AddConstraint(thinking);
        composite.AddConstraint(repetition);

        var state = composite.Start();
        Assert.False(composite.IsEnded(state));

        // Step 0: the mask allows the start token and the tokens the JSON schema allows.
        var logits0 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits0);
        Eq(4.0f, logits0[5]);
        state = composite.ComputeNext(state, 5);
        Assert.False(composite.IsEnded(state));

        // Step 1: thinking; the repetition penalty has seen token 5.
        var logits1 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits1);
        Eq(4.0f, logits1[2]);
        Eq(2.0f, logits1[5]);
        state = composite.ComputeNext(state, 2);
        Assert.False(composite.IsEnded(state));

        // Step 2: thinking (the budget of 2 is hit by the next token).
        var logits2 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits2);
        Eq(4.0f, logits2[3]);
        state = composite.ComputeNext(state, 3);
        Assert.False(composite.IsEnded(state));

        // Step 3: the budget is reached: only the forced end token <end_thought> (6).
        var logits3 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits3);
        Eq(4.0f, logits3[6]);
        ExpectMaskedOut(logits3[0]);
        ExpectMaskedOut(logits3[2]);
        ExpectMaskedOut(logits3[3]);
        ExpectMaskedOut(logits3[4]);
        state = composite.ComputeNext(state, 6);
        Assert.False(composite.IsEnded(state));

        // Step 4: the content phase: the JSON string needs its opening quote.
        var logits4 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits4);
        Eq(4.0f, logits4[4]);
        ExpectMaskedOut(logits4[2]);
        ExpectMaskedOut(logits4[3]);
        state = composite.ComputeNext(state, 4);
        Assert.False(composite.IsEnded(state));

        // Step 5: inside the string; "a" and '"' were both seen, so both are penalized.
        var logits5 = Filled(vocabSize, 4.0f);
        composite.ComputeMask(state)!.Apply(logits5);
        Eq(2.0f, logits5[2]);
        Eq(2.0f, logits5[4]);
        state = composite.ComputeNext(state, 2);
        Assert.False(composite.IsEnded(state));

        // Step 6: close the string.
        composite.ComputeMask(state);
        state = composite.ComputeNext(state, 4);
        // Compute the mask on the terminal state so the parser recognizes completion.
        composite.ComputeMask(state);
        Assert.True(composite.IsEnded(state));
    }

    [Fact]
    public void ErrorHandlingInvalidTokenAndMismatchedState()
    {
        var composite = CompositeConstraint.Create(10);
        composite.AddConstraint(Suppress(10, 1));
        var state = composite.Start();

        // Invalid token bounds.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeNext(state, -1)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeNext(state, 10)));

        // Mismatched sub-state count.
        var invalidState = new CompositeConstraint.CompositeState();
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeNext(invalidState, 0)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeMask(invalidState)));

        // Null sub-state in the composite state.
        var nullSubState = new CompositeConstraint.CompositeState();
        nullSubState.SubStates.Add(null);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeNext(nullSubState, 0)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeMask(nullSubState)));
    }

    [Fact]
    public void AddConstraintNullAndMismatchErrors()
    {
        var composite = CompositeConstraint.Create(10);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.AddConstraint(null)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.AddUnownedConstraint(null)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.AddConstraint(Suppress(20, 1))));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.AddUnownedConstraint(Suppress(20, 1))));
    }

    [Fact]
    public void AddConstraintInferredVocabSizeMismatch()
    {
        var composite = CompositeConstraint.Create();
        composite.AddConstraint(Suppress(10, 1));
        Assert.Equal(10, composite.VocabularySize);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.AddConstraint(Suppress(20, 1))));
    }

    [Fact]
    public void AddUnownedConstraintExecution()
    {
        const int vocabSize = 6;
        var c2 = Suppress(vocabSize, 2, 4);
        var composite = CompositeConstraint.Create(vocabSize);
        composite.AddConstraint(Suppress(vocabSize, 1, 2));
        composite.AddUnownedConstraint(c2);
        Assert.Equal(2, composite.Count);
        var logits = Filled(vocabSize, 5.0f);
        composite.ComputeMask(composite.Start())!.Apply(logits);
        Eq(5.0f, logits[0]);
        Eq(5.0f, logits[3]);
        Eq(5.0f, logits[5]);
        ExpectMaskedOut(logits[1]);
        ExpectMaskedOut(logits[2]);
        ExpectMaskedOut(logits[4]);
    }

    [Fact]
    public void CreateValidationFailsOnNullConstraint()
    {
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CompositeConstraint.Create([null])));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CompositeConstraint.Create([Suppress(10, 1), null])));
    }

    [Fact]
    public void CreateValidationFailsOnVocabSizeMismatch() =>
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CompositeConstraint.Create([Suppress(10, 1), Suppress(20, 1)])));

    [Fact]
    public void CreateValidationFailsOnNegativeVocabSize() =>
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CompositeConstraint.Create(-5)));

    [Fact]
    public void CreateInfersVocabSizeFromConstraints()
    {
        var composite = CompositeConstraint.Create([Suppress(10, 1), Suppress(10, 2)]);
        Assert.Equal(10, composite.VocabularySize);
        Assert.Equal(2, composite.Count);
    }

    private sealed class SimpleState;

    /// <summary>LegacyBitmapTestConstraint: implements ComputeBitmap only.</summary>
    private sealed class LegacyBitmapTestConstraint(int vocabSize, int allowedToken) : IConstraint
    {
        public object Start() => new SimpleState();
        public bool IsEnded(object state) => false;
        public int VocabularySize => vocabSize;
        public object ComputeNext(object state, int token) => new SimpleState();
        public IBitmap? ComputeBitmap(object state) => new SingleAllowedTokenBitmap(allowedToken);
    }

    /// <summary>ErrorBitmapTestConstraint: ComputeBitmap fails.</summary>
    private sealed class ErrorBitmapTestConstraint : IConstraint
    {
        public object Start() => new SimpleState();
        public bool IsEnded(object state) => false;
        public int VocabularySize => 10;
        public object ComputeNext(object state, int token) => new SimpleState();
        public IBitmap? ComputeBitmap(object state) => throw LiteRtLmException.Internal("Simulated ComputeBitmap failure");
    }

    /// <summary>CustomMaskTestConstraint: a mask of type kCustom.</summary>
    private sealed class CustomMaskTestConstraint : IConstraint
    {
        private sealed class CustomLogitMask : LogitMask
        {
            public override MaskType Type => MaskType.Custom;
            public override void Apply(Span<float> logits) { }
            public override void Apply(Span<Half> logits) { }
        }

        public object Start() => new SimpleState();
        public bool IsEnded(object state) => false;
        public int VocabularySize => 10;
        public object ComputeNext(object state, int token) => new SimpleState();
        public LogitMask? ComputeMask(object state) => new CustomLogitMask();
    }

    [Fact]
    public void ComputeBitmapEmptyReturnsAllAllowed()
    {
        var composite = CompositeConstraint.Create(5);
        var bitmap = composite.ComputeBitmap(composite.Start());
        Assert.NotNull(bitmap);
        for (int i = 0; i < 5; i++) Assert.True(bitmap.Get(i));
    }

    [Fact]
    public void ComputeBitmapLegacyConstraint()
    {
        var composite = CompositeConstraint.Create(5);
        composite.AddConstraint(new LegacyBitmapTestConstraint(5, 3));
        var bitmap = composite.ComputeBitmap(composite.Start());
        Assert.NotNull(bitmap);
        for (int i = 0; i < 5; i++) Assert.Equal(i == 3, bitmap.Get(i));
    }

    [Fact]
    public void ComputeBitmapUnownedLegacyConstraint()
    {
        var legacy = new LegacyBitmapTestConstraint(5, 2);
        var composite = CompositeConstraint.Create(5);
        composite.AddUnownedConstraint(legacy);
        var bitmap = composite.ComputeBitmap(composite.Start());
        Assert.NotNull(bitmap);
        for (int i = 0; i < 5; i++) Assert.Equal(i == 2, bitmap.Get(i));
    }

    [Fact]
    public void ComputeBitmapModernMaskConstraintFallback()
    {
        var composite = CompositeConstraint.Create(5);
        composite.AddConstraint(Suppress(5, 1, 3));
        var bitmap = composite.ComputeBitmap(composite.Start());
        Assert.NotNull(bitmap);
        for (int i = 0; i < 5; i++) Assert.Equal(i is not (1 or 3), bitmap.Get(i));
    }

    [Fact]
    public void ComputeBitmapMultipleConstraintsChaining()
    {
        var composite = CompositeConstraint.Create(5);
        composite.AddConstraint(Suppress(5, 1));
        composite.AddConstraint(new LegacyBitmapTestConstraint(5, 2));
        composite.AddConstraint(Suppress(5, 4));
        var bitmap = composite.ComputeBitmap(composite.Start());
        Assert.NotNull(bitmap);
        for (int i = 0; i < 5; i++) Assert.Equal(i == 2, bitmap.Get(i));
    }

    [Fact]
    public void ComputeBitmapPropagatesError()
    {
        var composite = CompositeConstraint.Create(10);
        composite.AddConstraint(new ErrorBitmapTestConstraint());
        var e = Assert.Throws<LiteRtLmException>(() => composite.ComputeBitmap(composite.Start()));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Simulated ComputeBitmap failure", e.Message);
    }

    [Fact]
    public void ComputeBitmapUnsupportedMaskTypeReturnsError()
    {
        var composite = CompositeConstraint.Create(10);
        composite.AddConstraint(new CustomMaskTestConstraint());
        var e = Assert.Throws<LiteRtLmException>(() => composite.ComputeBitmap(composite.Start()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Cannot convert non-bitmap LogitMask to Bitmap.", e.Message);
    }

    [Fact]
    public void ComputeBitmapStateValidationErrors()
    {
        var composite = CompositeConstraint.Create(10);
        composite.AddConstraint(Suppress(10, 1));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeBitmap(new CompositeConstraint.CompositeState())));
        var nullSubState = new CompositeConstraint.CompositeState();
        nullSubState.SubStates.Add(null);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => composite.ComputeBitmap(nullSubState)));
    }
}
