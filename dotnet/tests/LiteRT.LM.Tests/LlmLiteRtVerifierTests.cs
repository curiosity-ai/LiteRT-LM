// Ported from runtime/executor/llm_litert_verifier_test.cc on upstream's checksum fake LMs (runtime/testdata/
// checksum_fake_lm*.tflite: vocabulary 32, KV cache 64, verify signatures of width 4 and 8; the next token after a
// context is (sum + length - 1) % 32).
//
// Port notes: NoSignatureIsUsableWithALocalKvCache (needs executor metadata) and WidthMustNotExceedTheKvCacheSize (a
// StateInterface fake; the port's FindVerifySignatures takes the LitertState) are not ported. Status matchers become
// exception codes; std::default_random_engine is the port's MinstdRand engines.
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LlmLiteRtVerifierTests : IDisposable
{
    internal const int VocabSize = 32;
    internal const int ContextSize = 64;
    internal const int VerifyWidth = 4;

    public sealed record FakeLm(string Name, string ModelFile, string? EmbedderFile)
    {
        public override string ToString() => Name;
    }

    internal static readonly FakeLm TokenInputLm = new("TokenInput", "checksum_fake_lm.tflite", null);
    internal static readonly FakeLm EmbeddingInputLm = new("EmbeddingInput", "checksum_fake_lm_embedding_input.tflite", "checksum_fake_lm_embedder.tflite");
    internal static readonly FakeLm NoVerifyLm = new("NoVerify", "checksum_fake_lm_no_verify.tflite", null);
    internal static readonly FakeLm RecurrentStateLm = new("RecurrentState", "checksum_fake_lm_recurrent.tflite", null);
    internal static readonly FakeLm InvalidVerifyLm = new("InvalidVerify", "checksum_fake_lm_invalid_verify.tflite", null);
    internal static readonly FakeLm EmbeddingInputInvalidVerifyLm = new("EmbeddingInputInvalidVerify",
        "checksum_fake_lm_embedding_input_invalid_verify.tflite", "checksum_fake_lm_embedder.tflite");

    public static IEnumerable<object[]> FakeLms() => [[TokenInputLm], [EmbeddingInputLm]];

    internal static string FakeLmModelPath(string file) => Path.Combine(TestData.Root, "runtime", "testdata", file);

    /// <summary>The token that the fake LM predicts after <paramref name="context"/>.</summary>
    internal static int FakeLmNextToken(ReadOnlySpan<int> context)
    {
        int sum = 0;
        foreach (int t in context) sum += t;
        return (sum + context.Length - 1) % VocabSize;
    }

    /// <summary>What a pass over context[position, position + numTokens) returns.</summary>
    internal static int[] FakeLmPassTokens(int[] context, int position, int numTokens = VerifyWidth) =>
        [.. Enumerable.Range(0, numTokens).Select(i => FakeLmNextToken(context.AsSpan(0, position + i + 1)))];

    internal static SamplerParameters SampledParams(int seed) =>
        new() { Type = SamplerParameters.Types.Type.TopP, K = VocabSize, P = 1.0f, Temperature = 1.0f, Seed = seed };

    internal static int[] FakeLmContinuation(int[] start, int numTokens)
    {
        var tokens = start.ToList();
        for (int i = 0; i < numTokens; i++) tokens.Add(FakeLmNextToken(tokens.ToArray()));
        return [.. tokens];
    }

    /// <summary>FakeConstraint: forces a sequence of tokens (the state is the number of forced tokens).</summary>
    internal class FakeConstraint(int[] tokenIds, int vocabularySize = VocabSize) : IConstraint
    {
        protected readonly int[] TokenIds = tokenIds;
        public int VocabularySize => vocabularySize;
        public object Start() => 0;
        public bool IsEnded(object state) => (int)state == TokenIds.Length;

        public virtual object ComputeNext(object state, int token)
        {
            if ((int)state >= TokenIds.Length) throw LiteRtLmException.InvalidArgument("Invalid state");
            return (int)state + 1;
        }

        public virtual LogitMask? ComputeMask(object state) =>
            (int)state >= TokenIds.Length
                ? BitmapLogitMask.CreateFromDisallowedTokens(vocabularySize, Enumerable.Range(0, vocabularySize))
                : BitmapLogitMask.CreateFromDisallowedTokens(vocabularySize, Enumerable.Range(0, vocabularySize).Where(t => t != TokenIds[(int)state]));
    }

    /// <summary>StrictFakeConstraint: also fails the transitions by the tokens it disallows; counts its masks.</summary>
    internal sealed class StrictFakeConstraint(int[] tokenIds) : FakeConstraint(tokenIds)
    {
        public int NumMasks { get; private set; }

        public override object ComputeNext(object state, int token)
        {
            int index = (int)state;
            if (index < TokenIds.Length && token != TokenIds[index]) throw LiteRtLmException.InvalidArgument($"The constraint disallows token {token}.");
            return base.ComputeNext(state, token);
        }

        public override LogitMask? ComputeMask(object state)
        {
            ++NumMasks;
            return base.ComputeMask(state);
        }
    }

    /// <summary>A custom mask that disallows one token.</summary>
    private sealed class DisallowTokenMask(int token) : LogitMask
    {
        public override void Apply(Span<float> logits) => logits[token] = float.NegativeInfinity;
        public override void Apply(Span<Half> logits) => logits[token] = Half.MinValue;
    }

    /// <summary>Disallows token 0 only through its masks (sparse with a -inf bias, or custom).</summary>
    private sealed class MaskOnlyConstraint(bool sparse) : IConstraint
    {
        public object Start() => this;
        public bool IsEnded(object state) => false;
        public int VocabularySize => VocabSize;
        public object ComputeNext(object state, int token) => this;
        public LogitMask? ComputeMask(object state) =>
            sparse ? new SparseLogitMask([new SparseLogitMask.Entry(0, 1.0f, float.NegativeInfinity)]) : new DisallowTokenMask(0);
    }

    internal static bool AllowsOnly(LogitMask? mask, int token) =>
        mask is BitmapLogitMask bitmap && Enumerable.Range(0, VocabSize).All(t => bitmap.IsAllowed(t) == (t == token));

    private LiteRT.Environment? _env;
    private Model? _desc;
    private CompiledModel? _model;
    private Model? _embedder;
    private EmbeddingLookupManager? _embeddingLookup;
    private LitertState? _state;
    private FakeLm _lm = TokenInputLm;

    private void LoadFakeLm(FakeLm lm)
    {
        _lm = lm;
        _env = LiteRT.Environment.Create();
        _desc = Model.CreateFromFile(FakeLmModelPath(lm.ModelFile));
        _model = CompiledModel.Create(_env, _desc, HardwareAccelerator.Cpu);
        if (lm.EmbedderFile is not null)
        {
            _embedder = Model.CreateFromFile(FakeLmModelPath(lm.EmbedderFile));
            _embeddingLookup = EmbeddingLookupManager.Create(_env, _embedder, fullySupportsMultiModal: false);
        }
        _state = LitertState.Create(_model, _desc, "prefill_8", LitertState.AllocationPolicy.Inplace, batchSize: 1, clearKvCacheBeforePrefill: true);
    }

    public void Dispose()
    {
        _state?.Dispose();
        _embeddingLookup?.Dispose();
        _model?.Dispose();
    }

    private LlmLiteRtVerifier CreateVerifier(string signatureKey, int padTokenId = -1, LlmLiteRtVerifier.PassRunner? passRunner = null) =>
        LlmLiteRtVerifier.Create(_desc!, _model!, signatureKey, new LlmExecutorSettings { PadTokenId = padTokenId }, _embeddingLookup, null, passRunner);

    private void RunPass(LlmLiteRtVerifier verifier, int[] context, int position, int numTokens)
    {
        verifier.Run(position, context.AsSpan(position, numTokens), _state!);
        _state!.CommitRun();
    }

    private static void AssertCode(StatusCode code, Action action) => Assert.Equal(code, Assert.ThrowsAny<LiteRtLmException>(action).Code);

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void CreateReadsWidthAndVocabSize(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        Assert.Equal(("verify", VerifyWidth, VocabSize), (verifier.SignatureKey, verifier.Width, verifier.VocabSize));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void CreateFailsForMissingSignatureOrLogits(FakeLm lm)
    {
        LoadFakeLm(lm);
        AssertCode(StatusCode.NotFound, () => CreateVerifier("verify_16"));
        AssertCode(StatusCode.InvalidArgument, () => CreateVerifier("prefill_8"));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void FullPassesReturnTheNextTokenOfEveryRow(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        int[] context = [3, 1, 4, 1, 5, 9, 2, 6];
        foreach (int position in new[] { 0, 4 })
        {
            RunPass(verifier, context, position, VerifyWidth);
            Assert.Equal(FakeLmPassTokens(context, position), verifier.MaskAndSample([], null));
        }
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void PaddedPassesReturnTheNextTokenOfTheirRows(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify", padTokenId: 7);
        int[] context = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
        foreach (var (position, numTokens) in new[] { (0, 2), (2, 1), (3, 4), (7, 3), (10, 1) })
        {
            RunPass(verifier, context, position, numTokens);
            Assert.Equal(FakeLmPassTokens(context, position, numTokens), verifier.MaskAndSample([], null));
        }
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void MaskAndSampleAppliesTheMaskOfEachRow(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        int[] context = [3, 1, 4, 1];
        var expected = FakeLmPassTokens(context, 0);
        int forced = (expected[1] + 1) % VocabSize;
        var masks = new LogitMask?[VerifyWidth];
        masks[1] = BitmapLogitMask.CreateFromDisallowedTokens(VocabSize, Enumerable.Range(0, VocabSize).Where(t => t != forced));
        expected[1] = forced;
        RunPass(verifier, context, 0, VerifyWidth);
        Assert.Equal(expected, verifier.MaskAndSample(masks, null));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void MaskAndSampleRejectsPartialMasksAndFailsBeforeAnyPass(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        AssertCode(StatusCode.FailedPrecondition, () => verifier.MaskAndSample([], null));
        RunPass(verifier, [3, 1, 4], 0, 3);
        AssertCode(StatusCode.InvalidArgument, () => verifier.MaskAndSample(new LogitMask?[3], null));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void RunRejectsEmptyAndOversizedPasses(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        AssertCode(StatusCode.InvalidArgument, () => verifier.Run(0, [], _state!));
        AssertCode(StatusCode.InvalidArgument, () => verifier.Run(0, [3, 1, 4, 1, 5], _state!));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void PassRunnerStartsThePasses(FakeLm lm)
    {
        LoadFakeLm(lm);
        var runSignatures = new List<string>();
        var verifier = CreateVerifier("verify", passRunner: (key, inputs, outputs) =>
        {
            runSignatures.Add(key);
            Assert.True(inputs.ContainsKey("kv_cache_k_0"));
            Assert.True(outputs.ContainsKey("kv_cache_k_0"));
            Assert.True(outputs.ContainsKey("logits"));
            _model!.Run(key, inputs, outputs);
        });
        int[] context = [3, 1, 4, 1, 5, 9, 2, 6];
        foreach (int position in new[] { 0, 4 })
        {
            RunPass(verifier, context, position, VerifyWidth);
            Assert.Equal(FakeLmPassTokens(context, position), verifier.MaskAndSample([], null));
        }
        Assert.Equal(["verify", "verify"], runSignatures);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void RunFailsIfThePassRunnerFails(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify", passRunner: (_, _, _) => throw new LiteRtLmException(StatusCode.Unavailable, "The pass can't start."));
        AssertCode(StatusCode.Unavailable, () => RunPass(verifier, [3, 1, 4, 1], 0, VerifyWidth));
        AssertCode(StatusCode.FailedPrecondition, () => verifier.MaskAndSample([], null));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void GetOutputBufferReturnsNonKvCacheOutputs(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        Assert.NotNull(verifier.GetOutputBuffer("logits"));
        AssertCode(StatusCode.NotFound, () => verifier.GetOutputBuffer("kv_cache_k_0"));
        AssertCode(StatusCode.NotFound, () => verifier.GetOutputBuffer("activations"));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void SamplerSamplesWithTheGivenGenerator(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        verifier.UpdateSamplerConfig(SampledParams(0));
        RunPass(verifier, [3, 1, 4, 1], 0, VerifyWidth);
        var rng = new MinstdRand(7);
        verifier.MaskAndSample([], rng);
        Assert.NotEqual(new MinstdRand(7).Next(), rng.Next());
        // Without a generator, sampling fails.
        RunPass(verifier, [3, 1, 4, 1], 0, VerifyWidth);
        AssertCode(StatusCode.FailedPrecondition, () => verifier.MaskAndSample([], null));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void SampledVerifyNeedsAGenerator(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        verifier.UpdateSamplerConfig(SampledParams(0));
        AssertCode(StatusCode.FailedPrecondition, () => verifier.Verify(0, 3, [1, 4], _state!, null, null));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => verifier.MaskAndSample([], null));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("No pass has been run", e.Message);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void FailedSamplerConfigUpdateKeepsTheSampler(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        verifier.UpdateSamplerConfig(SampledParams(0));
        var invalid = SampledParams(0);
        invalid.K = VocabSize + 1;
        invalid.P = 2.0f;
        AssertCode(StatusCode.InvalidArgument, () => verifier.UpdateSamplerConfig(invalid));
        RunPass(verifier, [3, 1, 4, 1], 0, VerifyWidth);
        var rng = new MinstdRand(7);
        verifier.MaskAndSample([], rng);
        Assert.NotEqual(new MinstdRand(7).Next(), rng.Next());
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void GreedySamplerConfigKeepsExactPredictions(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        verifier.UpdateSamplerConfig(SampledParams(0));
        verifier.UpdateSamplerConfig(SamplerParamsUtil.GreedySamplerParams());
        int[] context = [3, 1, 4, 1];
        RunPass(verifier, context, 0, VerifyWidth);
        Assert.Equal(FakeLmPassTokens(context, 0), verifier.MaskAndSample([], null));
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyAcceptsPredictedDraftsAndCorrectsMismatches(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var context = FakeLmContinuation([3], 5);
        var drafts = context[1..];
        // The pass takes 3 draft tokens, and its last row accepts the fourth, which becomes the next pending token.
        var result = verifier.Verify(0, context[0], drafts, _state!, null, null);
        Assert.Equal(new VerifyPassOutcome(4, null, 0), result.Outcome);
        Assert.Null(result.ConstraintState);

        Dispose();
        LoadFakeLm(lm);
        verifier = CreateVerifier("verify");
        var mismatched = (int[])drafts.Clone();
        mismatched[1] = (mismatched[1] + 1) % VocabSize;
        Assert.Equal(new VerifyPassOutcome(1, context[2], 0), verifier.Verify(0, context[0], mismatched, _state!, null, null).Outcome);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyPadsAPassOfAShortDraft(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var context = FakeLmContinuation([3], 3);
        Assert.Equal(new VerifyPassOutcome(2, context[3], 0), verifier.Verify(0, context[0], [context[1], context[2]], _state!, null, null).Outcome);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyAcceptsMismatchesWithLenience(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var context = FakeLmContinuation([3], 1);
        var rng = new Mt19937_64(1);
        var outcome = verifier.Verify(0, context[0], [(context[1] + 1) % VocabSize], _state!, null, null, new LlmLiteRtVerifier.Lenience(1.0f, rng)).Outcome;
        Assert.Equal((1, 1), (outcome.NumAccepted, outcome.NumLenientAccepted));
        Assert.NotNull(outcome.NextToken);
        // One uniform drawn, for the mismatching draft token.
        var expected = new Mt19937_64(1);
        expected.Next();
        Assert.Equal(expected.Next(), rng.Next());
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyMasksTheRowsWithTheConstraint(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var constraint = new StrictFakeConstraint([10, 11, 12, 13, 14]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        var result = verifier.Verify(0, 3, [10, 11, 12, 13], _state!, states, null);
        Assert.Equal(new VerifyPassOutcome(4, null, 0), result.Outcome);
        Assert.Equal(3, (int)result.ConstraintState!);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyEndsTheDraftAtATokenThatTheConstraintDisallows(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var constraint = new StrictFakeConstraint([10, 11, 12, 13]);
        var result = verifier.Verify(0, 3, [10, 0, 12], _state!, new DraftConstraintStates(constraint, constraint.Start()), null);
        Assert.Equal(new VerifyPassOutcome(1, 11, 0), result.Outcome);
        Assert.Equal(1, (int)result.ConstraintState!);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void VerifyUsesTheMasksOfAppendedDraftTokens(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var constraint = new StrictFakeConstraint([10, 11, 12, 13]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        int[] drafts = [10, 11, 12];
        foreach (int t in drafts) states.Append(t);
        Assert.Equal(3, constraint.NumMasks);
        var result = verifier.Verify(0, 3, drafts, _state!, states, null);
        Assert.Equal(new VerifyPassOutcome(3, 13, 0), result.Outcome);
        Assert.Equal(4, constraint.NumMasks);
        Assert.Equal(3, (int)result.ConstraintState!);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void LenienceAcceptsNoDraftTokenThatTheConstraintDisallows(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        foreach (IConstraint constraint in new IConstraint[] { new FakeConstraint([10, 11, 12, 13]), new StrictFakeConstraint([10, 11, 12, 13]) })
        {
            var result = verifier.Verify(0, 3, [10, 0, 12], _state!, new DraftConstraintStates(constraint, constraint.Start()), null,
                new LlmLiteRtVerifier.Lenience(1.0f, new Mt19937_64(1)));
            Assert.Equal(new VerifyPassOutcome(1, 11, 0), result.Outcome);
            Assert.Equal(1, (int)result.ConstraintState!);
        }
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void LenienceChecksTheDraftTokenAfterTheInputsWithTheConstraint(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var constraint = new StrictFakeConstraint([10, 11, 12, 13, 14]);
        var result = verifier.Verify(0, 3, [10, 11, 12, 0, 14], _state!, new DraftConstraintStates(constraint, constraint.Start()), null,
            new LlmLiteRtVerifier.Lenience(1.0f, new Mt19937_64(1)));
        Assert.Equal(new VerifyPassOutcome(3, 13, 0), result.Outcome);
        Assert.Equal(3, (int)result.ConstraintState!);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void LenienceAcceptsTheDraftTokensThatTheConstraintAllows(FakeLm lm)
    {
        LoadFakeLm(lm);
        var verifier = CreateVerifier("verify");
        var suppress = CompositeConstraint.Create();
        suppress.AddConstraint(new SuppressTokensConstraint(VocabSize, new SuppressTokensConfig([0])));
        foreach (IConstraint constraint in new IConstraint[] { suppress, new MaskOnlyConstraint(sparse: true), new MaskOnlyConstraint(sparse: false) })
        {
            // The fake LM predicts 3 after the pending token 3, and 9 after 3, 5.
            var rng = new Mt19937_64(1);
            var outcome = verifier.Verify(0, 3, [5, 0, 7], _state!, new DraftConstraintStates(constraint, constraint.Start()), null,
                new LlmLiteRtVerifier.Lenience(1.0f, rng)).Outcome;
            Assert.Equal(new VerifyPassOutcome(1, 9, 1), outcome);
            var expected = new Mt19937_64(1);
            expected.Next();
            Assert.Equal(expected.Next(), rng.Next());
        }
    }

    [Fact]
    public void SignaturesOfDifferentWidthsShareTheKvCache()
    {
        LoadFakeLm(TokenInputLm);
        var verifier = CreateVerifier("verify");
        var wide = CreateVerifier("verify_8");
        Assert.Equal(8, wide.Width);
        int[] context = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9];
        RunPass(wide, context, 0, 8);
        Assert.Equal(FakeLmPassTokens(context, 0, 8), wide.MaskAndSample([], null));
        RunPass(verifier, context, 8, VerifyWidth);
        Assert.Equal(FakeLmPassTokens(context, 8), verifier.MaskAndSample([], null));
        RunPass(wide, context, 12, 1);
        Assert.Equal(FakeLmPassTokens(context, 12, 1), wide.MaskAndSample([], null));
    }

    [Fact]
    public void CreateFailsWithoutTheEmbeddingLookup()
    {
        LoadFakeLm(EmbeddingInputLm);
        _embeddingLookup!.Dispose();
        _embeddingLookup = null;
        AssertCode(StatusCode.FailedPrecondition, () => CreateVerifier("verify"));
    }

    [Fact]
    public void PositionsInputMayBeNamedPositions()
    {
        LoadFakeLm(InvalidVerifyLm);
        var verifier = CreateVerifier("verify_positions");
        Assert.Equal(VerifyWidth, verifier.Width);
        int[] context = [3, 1, 4];
        RunPass(verifier, context, 0, 3);
        Assert.Equal(FakeLmPassTokens(context, 0, 3), verifier.MaskAndSample([], null));
    }

    // ---- FindVerifySignatures ----

    private List<VerifySignatureInfo> Find(IReadOnlyCollection<string>? selected = null, bool hasEmbeddingLookup = false) =>
        DraftVerification.FindVerifySignatures(_desc!, _model!, "decode", _state!, selected ?? [], hasEmbeddingLookup, false);

    private static void AssertUsable(List<VerifySignatureInfo> infos, string key, int width)
    {
        var info = Assert.Single(infos, i => i.Key == key);
        Assert.True(info.IsOk, $"{key}: {info.Error}");
        Assert.Equal(width, info.Width);
    }

    private static void AssertUnusable(List<VerifySignatureInfo> infos, string key, string reason)
    {
        var info = Assert.Single(infos, i => i.Key == key);
        Assert.Equal(0, info.Width);
        Assert.NotNull(info.Error);
        Assert.Contains(reason, info.Error);
    }

    [Fact]
    public void FindsEveryVerifySignature()
    {
        LoadFakeLm(TokenInputLm);
        var infos = Find();
        Assert.Equal(2, infos.Count);
        AssertUsable(infos, "verify", 4);
        AssertUsable(infos, "verify_8", 8);
    }

    [Fact]
    public void FindsNoneInAModelWithoutVerifySignatures()
    {
        LoadFakeLm(NoVerifyLm);
        Assert.Empty(Find());
    }

    [Fact]
    public void OnlySelectedSignaturesAreUsable()
    {
        LoadFakeLm(TokenInputLm);
        var infos = Find(["prefill_8", "decode", "verify_8"]);
        Assert.Equal(2, infos.Count);
        AssertUnusable(infos, "verify", "selected");
        AssertUsable(infos, "verify_8", 8);
    }

    [Fact]
    public void EmbeddingInputsNeedTheEmbeddingLookup()
    {
        LoadFakeLm(EmbeddingInputLm);
        AssertUsable(Find(hasEmbeddingLookup: true), "verify", 4);
        AssertUnusable(Find(hasEmbeddingLookup: false), "verify", "embedding lookup");
    }

    [Fact]
    public void ReportsWhySignaturesBreakTheContract()
    {
        LoadFakeLm(InvalidVerifyLm);
        var infos = Find();
        Assert.Equal(13, infos.Count);
        AssertUsable(infos, "verify", 4);
        AssertUsable(infos, "verify_positions", 4);
        AssertUnusable(infos, "verify_vocab_16", "vocabulary size of decode");
        AssertUnusable(infos, "verify_rank2", "shape [W]");
        AssertUnusable(infos, "verify_int64_positions", "positions must be int32");
        AssertUnusable(infos, "verify_int64_tokens", "tokens must be int32");
        AssertUnusable(infos, "verify_short_kv", "same KV cache tensors");
        AssertUnusable(infos, "verify_no_logits", "no logits output");
        AssertUnusable(infos, "verify_local_mask", "local attention mask");
        AssertUnusable(infos, "verify_lora", "same LoRA inputs");
        AssertUnusable(infos, "verify_tokens_and_embeddings", "both tokens and embeddings");
        AssertUnusable(infos, "verify_param_tensor", "param tensor");
        AssertUnusable(infos, "verify_unknown_input", "unknown input: unknown");
    }

    [Fact]
    public void NoSignatureIsUsableWithARecurrentState()
    {
        LoadFakeLm(RecurrentStateLm);
        var infos = Find();
        AssertUnusable(infos, "verify", "cannot be rewound");
        Assert.Single(infos);
    }

    [Fact]
    public void EmbeddingsMustHaveTheShapeOfDecodes()
    {
        LoadFakeLm(EmbeddingInputInvalidVerifyLm);
        var infos = Find(hasEmbeddingLookup: true);
        Assert.Equal(3, infos.Count);
        AssertUsable(infos, "verify", 4);
        AssertUnusable(infos, "verify_embedding_rows", "embeddings must have the shape [1, 4, 4]");
        AssertUnusable(infos, "verify_embedding_dim", "embeddings must have the shape [1, 4, 4]");
    }

    // ---- LlmLiteRtDraftVerifier ----

    private LlmLiteRtDraftVerifier? _draftVerifier;
    private readonly List<string> _passes = [];

    private void CreateDraftVerifier(FakeLm lm, IReadOnlyCollection<string>? selected = null)
    {
        LoadFakeLm(lm);
        _draftVerifier = LlmLiteRtDraftVerifier.Create(_desc!, _model!, "decode", _state!, new LlmExecutorSettings { SelectedSignatures = selected ?? [] },
            _embeddingLookup, null, (key, inputs, outputs) =>
            {
                _passes.Add(key);
                _model!.Run(key, inputs, outputs);
            });
    }

    [Fact]
    public void DraftVerifierSupport()
    {
        CreateDraftVerifier(TokenInputLm);
        Assert.True(_draftVerifier!.IsSupported);
        _draftVerifier.CheckSupport();
        Dispose();
        CreateDraftVerifier(NoVerifyLm);
        Assert.False(_draftVerifier!.IsSupported);
        var e = Assert.ThrowsAny<LiteRtLmException>(_draftVerifier.CheckSupport);
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains("has none", e.Message);
        Dispose();
        CreateDraftVerifier(TokenInputLm, ["prefill_8", "decode"]);
        Assert.False(_draftVerifier!.IsSupported);
        e = Assert.ThrowsAny<LiteRtLmException>(_draftVerifier.CheckSupport);
        Assert.Contains("verify: ", e.Message);
        Assert.Contains("verify_8: ", e.Message);
    }

    [Fact]
    public void ChecksWhetherAPassFitsIntoTheKvCache()
    {
        CreateDraftVerifier(TokenInputLm);
        Assert.True(_draftVerifier!.PassFits(3, ContextSize));
        Assert.True(_draftVerifier.PassFits(60, ContextSize));
        Assert.False(_draftVerifier.PassFits(61, ContextSize));
    }

    [Fact]
    public void PassesUseTheNarrowestWidthThatTakesTheDraft()
    {
        CreateDraftVerifier(TokenInputLm);
        var context = FakeLmContinuation([3], 11);
        var drafts = context.AsSpan(1, 10).ToArray();
        Assert.Equal(new VerifyPassOutcome(8, null, 0), _draftVerifier!.VerifyPass(0, context[0], drafts, _state!, null, false, null));
        Assert.Equal(new VerifyPassOutcome(2, context[11], 0), _draftVerifier.VerifyPass(8, context[8], drafts[8..], _state!, null, false, null));
        Assert.Equal(["verify_8", "verify"], _passes);
    }

    [Fact]
    public void PassesFailIfNoneFitsIntoTheKvCache()
    {
        CreateDraftVerifier(TokenInputLm);
        AssertCode(StatusCode.ResourceExhausted, () => _draftVerifier!.VerifyPass(61, 3, [1], _state!, null, false, null));
        Assert.Empty(_passes);
    }

    [Fact]
    public void PassesSampleWithTheSamplerConfigAndNeedARandomState()
    {
        CreateDraftVerifier(TokenInputLm);
        _draftVerifier!.SetSamplerConfig(SampledParams(0));
        AssertCode(StatusCode.FailedPrecondition, () => _draftVerifier.VerifyPass(0, 3, [1, 4], _state!, null, false, null));
        Assert.Empty(_passes);
        var randomState = RandomState.FromSeed(7);
        _draftVerifier.VerifyPass(0, 3, [1, 4], _state!, null, false, randomState);
        Assert.NotEqual(RandomState.FromSeed(7).Sampling.Next(), randomState.Sampling.Next());
    }

    [Fact]
    public void PassesMaskTheRowsWithTheConstrainedDecoder()
    {
        CreateDraftVerifier(TokenInputLm);
        var constraint = new FakeConstraint([10, 11, 12, 13, 14, 15]);
        var decoder = new ConstrainedDecoder(constraint, 1);
        // A pending token from a prefill is not fed to the decoder.
        Assert.Equal(new VerifyPassOutcome(2, 12, 0), _draftVerifier!.VerifyPass(0, 3, [10, 11], _state!, decoder, false, null));
        Assert.Equal(2, (int)decoder.GetState(0));
        // A decoded pending token is fed to the decoder first.
        Assert.Equal(new VerifyPassOutcome(1, 14, 0), _draftVerifier.VerifyPass(3, 12, [13, 0], _state!, decoder, true, null));
        Assert.Equal(4, (int)decoder.GetState(0));
    }

    [Fact]
    public void PassesKeepTheDecodersStateIfNoDraftTokenIsAccepted()
    {
        CreateDraftVerifier(TokenInputLm);
        var constraint = new FakeConstraint([10, 11, 12]);
        var decoder = new ConstrainedDecoder(constraint, 1);
        var state = decoder.GetState(0);
        Assert.Equal(new VerifyPassOutcome(0, 10, 0), _draftVerifier!.VerifyPass(0, 3, [0], _state!, decoder, false, null));
        Assert.Same(state, decoder.GetState(0));
        Assert.Equal(0, (int)decoder.GetState(0));
    }

    [Fact]
    public void PassesAcceptDraftTokensWithTheLenience()
    {
        CreateDraftVerifier(TokenInputLm);
        _draftVerifier!.SetLenience(1.0f);
        var randomState = new RandomState();
        Assert.Equal(new VerifyPassOutcome(2, FakeLmNextToken([3, 5, 0]), 2), _draftVerifier.VerifyPass(0, 3, [5, 0], _state!, null, false, randomState));
        _draftVerifier.SetLenience(0.0f);
        Assert.Equal(new VerifyPassOutcome(0, FakeLmNextToken([3, 5, 0, 10]), 0), _draftVerifier.VerifyPass(3, 10, [5, 0], _state!, null, false, null));
    }

    [Fact]
    public void LenientPassesDrawFromTheDraftVerifierLenienceStream()
    {
        CreateDraftVerifier(TokenInputLm);
        _draftVerifier!.SetLenience(0.5f);
        List<int> LenientAccepts(RandomState randomState) =>
            [.. Enumerable.Range(0, 32).Select(_ => _draftVerifier.VerifyPass(0, 3, [0], _state!, null, false, randomState).NumLenientAccepted)];
        var randomState = RandomState.FromSeed(0);
        var copy = randomState.Clone();
        var first = LenientAccepts(randomState);
        Assert.Contains(0, first);
        Assert.Contains(1, first);
        Assert.Equal(copy.Clone().Sampling.Next(), randomState.Clone().Sampling.Next());
        Assert.Equal(copy.Clone().DrafterLenience.Next(), randomState.Clone().DrafterLenience.Next());
        Assert.NotEqual(copy.Clone().DraftVerifierLenience.Next(), randomState.Clone().DraftVerifierLenience.Next());
        Assert.NotEqual(first, LenientAccepts(randomState));
        Assert.Equal(first, LenientAccepts(copy.Clone()));
    }

    [Fact]
    public void LenientPassesNeedARandomStateAndLenienceIsBounded()
    {
        CreateDraftVerifier(TokenInputLm);
        _draftVerifier!.SetLenience(0.5f);
        AssertCode(StatusCode.FailedPrecondition, () => _draftVerifier.VerifyPass(0, 3, [0], _state!, null, false, null));
        Assert.Empty(_passes);
        _draftVerifier.SetLenience(0.0f);
        _draftVerifier.SetLenience(1.0f);
        foreach (float c in new[] { -0.1f, 1.1f, float.NaN }) AssertCode(StatusCode.InvalidArgument, () => _draftVerifier.SetLenience(c));
    }

    // ---- DraftConstraintStates ----

    [Fact]
    public void DraftConstraintStatesMasksFollowTheDraftTokens()
    {
        var constraint = new StrictFakeConstraint([5, 6, 7, 8]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        Assert.Equal(0, states.NumTokens);
        Assert.True(AllowsOnly(states.NextMask(), 5));
        states.Append(5);
        states.Append(6);
        Assert.Equal(2, states.NumTokens);
        var masks = states.PassMasks(4);
        Assert.Equal(4, masks.Count);
        Assert.True(AllowsOnly(masks[0], 5));
        Assert.True(AllowsOnly(masks[1], 6));
        Assert.True(AllowsOnly(masks[2], 7));
        Assert.Null(masks[3]);
        Assert.Equal(3, constraint.NumMasks);
    }

    [Fact]
    public void DraftConstraintStatesAppendFailsForADisallowedToken()
    {
        var constraint = new StrictFakeConstraint([5, 6, 7]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        states.Append(5);
        AssertCode(StatusCode.InvalidArgument, () => states.Append(9));
        Assert.Equal(1, states.NumTokens);
        states.Append(6);
        Assert.Equal(2, states.NumTokens);
    }

    [Fact]
    public void DraftConstraintStatesPassMasksNeedARowForEveryAppendedToken()
    {
        var constraint = new StrictFakeConstraint([5, 6, 7]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        states.Append(5);
        states.Append(6);
        var masks = states.PassMasks(2);
        Assert.Equal(2, masks.Count);
        Assert.True(AllowsOnly(masks[0], 5));
        Assert.True(AllowsOnly(masks[1], 6));
        Assert.Equal(2, constraint.NumMasks);
        AssertCode(StatusCode.Internal, () => states.PassMasks(1));
    }

    [Fact]
    public void DraftConstraintStatesTakeState()
    {
        var constraint = new StrictFakeConstraint([5, 6, 7]);
        var states = new DraftConstraintStates(constraint, constraint.Start());
        states.Append(5);
        states.Append(6);
        Assert.Equal(1, (int)states.TakeState(1)!);
        AssertCode(StatusCode.Internal, () => states.TakeState(3));
        // The caller's start state.
        Assert.Null(states.TakeState(0));
        // An owned start state.
        var owned = new DraftConstraintStates(constraint, constraint.ComputeNext(constraint.Start(), 5), ownsStart: true);
        Assert.True(AllowsOnly(owned.NextMask(), 6));
        Assert.Equal(1, (int)owned.TakeState(0)!);
    }

    // ---- SelectVerifyWidth, EvaluateVerifyPass, ValidateDraftTokenIds ----

    [Fact]
    public void SelectVerifyWidthPicksTheSmallestCompleteOrTheLargestFittingWidth()
    {
        const int large = 1000;
        Assert.Equal(4, DraftVerification.SelectVerifyWidth([4, 8, 16], 3, 0, large));
        Assert.Equal(8, DraftVerification.SelectVerifyWidth([4, 8, 16], 4, 0, large));
        Assert.Equal(16, DraftVerification.SelectVerifyWidth([16, 8, 4], 15, 0, large));
        Assert.Equal(16, DraftVerification.SelectVerifyWidth([4, 16, 8], 16, 0, large));
        Assert.Equal(8, DraftVerification.SelectVerifyWidth([4, 8, 16], 10, 50, 64));
        Assert.Equal(4, DraftVerification.SelectVerifyWidth([4, 8, 16], 10, 60, 64));
        Assert.Null(DraftVerification.SelectVerifyWidth([4, 8, 16], 1, 61, 64));
        Assert.Null(DraftVerification.SelectVerifyWidth([], 1, 0, large));
    }

    [Fact]
    public void EvaluateVerifyPassExact()
    {
        Assert.Equal(new VerifyPassOutcome(1, 25), DraftVerification.EvaluateVerifyPass([10, 25, 30, 40], [10, 20, 30, 40], 3));
        Assert.Equal(new VerifyPassOutcome(0, 11), DraftVerification.EvaluateVerifyPass([11, 20, 30, 40], [10, 20, 30], 3));
        Assert.Equal(new VerifyPassOutcome(2, 99), DraftVerification.EvaluateVerifyPass([10, 20, 99], [10, 20], 2));
        Assert.Equal(new VerifyPassOutcome(4, null), DraftVerification.EvaluateVerifyPass([10, 20, 30, 40], [10, 20, 30, 40, 50], 3));
        Assert.Equal(new VerifyPassOutcome(3, 41), DraftVerification.EvaluateVerifyPass([10, 20, 30, 41], [10, 20, 30, 40, 50], 3));
        Assert.Equal(new VerifyPassOutcome(1, null), DraftVerification.EvaluateVerifyPass([7], [7], 0));
        Assert.Equal(new VerifyPassOutcome(0, 7), DraftVerification.EvaluateVerifyPass([7], [], 0));
    }

    [Fact]
    public void EvaluateVerifyPassWithLenience()
    {
        var rng = new Mt19937_64(42);
        int Token(Mt19937_64 r, int n) => (int)(r.Next() % (ulong)n);
        for (int trial = 0; trial < 1000; trial++)
        {
            int[] drafts = [.. Enumerable.Range(0, 4).Select(_ => Token(rng, 4))];
            int[] pass = [.. Enumerable.Range(0, 5).Select(_ => Token(rng, 4))];
            int calls = 0;
            var outcome = DraftVerification.EvaluateVerifyPass(pass, drafts, 4, 0.0f, _ =>
            {
                calls++;
                return 0.0;
            });
            var exact = DraftVerification.EvaluateVerifyPass(pass, drafts, 4);
            Assert.Equal((exact.NumAccepted, exact.NextToken, 0, 0), (outcome.NumAccepted, outcome.NextToken, outcome.NumLenientAccepted, calls));
        }
        Assert.Equal(new VerifyPassOutcome(3, 99, 2), DraftVerification.EvaluateVerifyPass([11, 21, 30, 99], [10, 20, 30], 3, 1.0f, _ => 0.999999));
        var positions = new List<int>();
        Assert.Equal(new VerifyPassOutcome(2, 31, 1), DraftVerification.EvaluateVerifyPass([10, 25, 31, 99], [10, 20, 30], 3, 0.5f, i =>
        {
            positions.Add(i);
            return i == 1 ? 0.1 : 0.9;
        }));
        Assert.Equal([1, 2], positions);
        Assert.Equal(new VerifyPassOutcome(3, null, 1), DraftVerification.EvaluateVerifyPass([10, 20, 31], [10, 20, 30, 40], 2, 0.5f, _ => 0.1));
        // Acceptance is monotone in the lenience for the same uniforms.
        float[] lenience = [0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 1.0f];
        for (int trial = 0; trial < 2000; trial++)
        {
            int[] drafts = [.. Enumerable.Range(0, 5).Select(_ => Token(rng, 3))];
            int[] pass = [.. Enumerable.Range(0, 6).Select(_ => Token(rng, 3))];
            double[] uniforms = [.. Enumerable.Range(0, 5).Select(_ => LlmLiteRtVerifier.UniformUnit(rng))];
            int previous = -1;
            foreach (float c in lenience)
            {
                int accepted = DraftVerification.EvaluateVerifyPass(pass, drafts, 5, c, i => uniforms[i]).NumAccepted;
                Assert.True(accepted >= previous);
                previous = accepted;
            }
        }
    }

    [Fact]
    public void ValidateDraftTokenIds()
    {
        DraftVerification.ValidateDraftTokenIds([0, 5, 31], 32);
        AssertCode(StatusCode.InvalidArgument, () => DraftVerification.ValidateDraftTokenIds([], 32));
        AssertCode(StatusCode.InvalidArgument, () => DraftVerification.ValidateDraftTokenIds([1, 32], 32));
        AssertCode(StatusCode.InvalidArgument, () => DraftVerification.ValidateDraftTokenIds([-1], 32));
    }
}
