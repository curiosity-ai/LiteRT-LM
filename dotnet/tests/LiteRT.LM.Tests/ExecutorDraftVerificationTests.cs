// Ported from runtime/executor/llm_litert_compiled_model_executor_checksum_fake_lm_test.cc: the draft verification
// (FakeLmDraftVerificationTest, DoesNotVerifyDraftsWithoutSupport, DraftVerificationNeedsASelectedVerifySignature) and
// speculative decoding (FakeLmMtpTest) tests of the compiled-model executor on the checksum fake LMs of runtime/testdata.
//
// Port notes: the graph-run-callback tests (GraphRunCallbacksSeeTheVerifyPasses, ReturnsTheCommittedPassesWhenCancelled)
// and the multimodal-placeholder test are not ported: the port has no graph run callbacks, and its prefill takes no
// multimodal sentinel tokens on these models. The LoRA variant (no verify signature) runs DoesNotVerifyDraftsWithoutSupport; the
// ring-buffer variant, which needs its executor metadata, runs the decode cases in ExecutorFakeLmTests. Cancellation is a
// CancellationToken.
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;
using static LiteRT.LM.Tests.LlmLiteRtVerifierTests;

namespace LiteRT.LM.Tests;

public sealed class ExecutorDraftVerificationTests
{
    private static readonly int[] ForcedTokens = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];

    public sealed record Case(string Name, string ModelFile, string? EmbedderFile, bool SupportsDraftVerification = true,
        string WhyNot = "has none", int WidestVerifyWidth = 4, bool Recurrent = false)
    {
        public override string ToString() => Name;
    }

    private static readonly Case TokenInput = new("TokenInput", "checksum_fake_lm.tflite", null, WidestVerifyWidth: 8);
    private static readonly Case InvalidVerify = new("TokenInputWithInvalidVerify", "checksum_fake_lm_invalid_verify.tflite", null);
    private static readonly Case EmbeddingInput = new("EmbeddingInput", "checksum_fake_lm_embedding_input.tflite", "checksum_fake_lm_embedder.tflite");

    public static IEnumerable<object[]> Verifying() => [[TokenInput], [InvalidVerify], [EmbeddingInput]];

    public static IEnumerable<object[]> NotVerifying() =>
    [
        [new Case("TokenInputWithoutVerify", "checksum_fake_lm_no_verify.tflite", null, false)],
        [new Case("TokenInputWithLoraParamTensor", "checksum_fake_lm_lora.tflite", null, false)],
        [new Case("RecurrentState", "checksum_fake_lm_recurrent.tflite", null, false, "cannot be rewound", Recurrent: true)],
    ];

    private sealed class Fixture : IDisposable
    {
        private readonly LiteRT.Environment _env = LiteRT.Environment.Create();
        private readonly EmbeddingLookupManager? _embeddingLookup;
        private readonly bool _recurrent;
        public readonly LlmLiteRtCompiledModelExecutor Executor;
        public readonly List<int> Context = [];

        public Fixture(Case c, int maxNumTokens = ContextSize, List<string>? selectedSignatures = null)
        {
            _recurrent = c.Recurrent;
            var model = Model.CreateFromFile(FakeLmModelPath(c.ModelFile));
            if (c.EmbedderFile is not null)
                _embeddingLookup = EmbeddingLookupManager.Create(_env, Model.CreateFromFile(FakeLmModelPath(c.EmbedderFile)), fullySupportsMultiModal: false);
            var settings = new LlmExecutorSettings { MaxNumTokens = maxNumTokens, NumThreads = 1 };
            if (selectedSignatures is not null) settings.SelectedSignatures = selectedSignatures;
            Executor = LlmLiteRtCompiledModelExecutor.Create(settings, _env, model, _embeddingLookup);
        }

        public void Prefill(params int[] tokens)
        {
            Executor.Prefill(tokens);
            Context.AddRange(tokens);
        }

        public void DecodeAndExpectFakeLmTokens(int numSteps, ConstrainedDecoder? decoder = null)
        {
            for (int step = 0; step < numSteps; step++)
            {
                Assert.Equal(Context.Count, Executor.CurrentStep);
                var output = Executor.Decode(null, decoder);
                Assert.Single(output);
                Assert.Single(output[0]);
                Assert.Equal(NextToken(Context), output[0][0]);
                Context.Add(output[0][0]);
            }
            Assert.Equal(Context.Count, Executor.CurrentStep);
        }

        /// <summary>FakeLmNextToken of the upstream test: the recurrent variant's state adds sum + (sum + size).</summary>
        private int NextToken(List<int> context)
        {
            if (!_recurrent) return FakeLmNextToken(context.ToArray());
            int sum = context.Sum(), size = context.Count;
            return (sum + size - 1 + sum + (sum + size)) % VocabSize;
        }

        public void Rewind(int step)
        {
            Executor.SetCurrentStep(step);
            Context.RemoveRange(step, Context.Count - step);
        }

        public int[] Continuation(int numTokens) => FakeLmContinuation(Context.ToArray(), numTokens)[Context.Count..];

        public DraftVerificationResult VerifyDraft(int[] draft, RandomState? randomState = null, ConstrainedDecoder? decoder = null,
            SpeculativeDecodingConfig? config = null)
        {
            var result = Executor.VerifyDraft(draft, randomState, decoder, config);
            Context.AddRange(result.Tokens);
            Assert.Equal(Context.Count, Executor.CurrentStep);
            return result;
        }

        public void Dispose()
        {
            Executor.Dispose();
            _embeddingLookup?.Dispose();
        }
    }

    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    private static int[] Prefix(int[] tokens, int n) => tokens[..n];

    [Theory]
    [MemberData(nameof(Verifying))]
    public void AcceptsTheTokensThatDecodingProduces(Case c)
    {
        using var f = new Fixture(c);
        Assert.True(f.Executor.SupportsDraftVerification);
        f.Prefill(3, 1, 4);
        foreach (int draftSize in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 12, 20 })
        {
            var continuation = f.Continuation(draftSize + 1);
            var draft = continuation[..draftSize];
            var result = f.VerifyDraft(draft);
            Assert.Equal(draftSize, result.NumAccepted);
            Assert.Contains(result.Tokens.Count, new[] { draftSize, draftSize + 1 });
            Assert.Equal(Prefix(continuation, result.Tokens.Count), result.Tokens);
            f.DecodeAndExpectFakeLmTokens(2);
            f.Rewind(3);
        }
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void AcceptsTheLastDraftTokenAtAPassBoundary(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        var draft = f.Continuation(c.WidestVerifyWidth);
        var result = f.VerifyDraft(draft);
        Assert.Equal(draft, result.Tokens);
        Assert.Equal(c.WidestVerifyWidth, result.NumAccepted);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void ReturnsTheCorrectionOfTheFirstMismatch(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        foreach (int mismatch in new[] { 0, 1, 3, 4, 7, 8, 11 })
        {
            var continuation = f.Continuation(12);
            var draft = (int[])continuation.Clone();
            draft[mismatch] = (draft[mismatch] + 1) % VocabSize;
            var result = f.VerifyDraft(draft);
            Assert.Equal(Prefix(continuation, mismatch + 1), result.Tokens);
            Assert.Equal(mismatch, result.NumAccepted);
            f.DecodeAndExpectFakeLmTokens(3);
            f.Rewind(3);
        }
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void VerifiesAfterDecode(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        f.DecodeAndExpectFakeLmTokens(2);
        Assert.Equal(5, f.VerifyDraft(f.Continuation(5)).NumAccepted);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    private static int[] LongPrompt(int n) => [.. Enumerable.Range(0, n).Select(i => (5 * i + 1) % VocabSize)];

    [Theory]
    [MemberData(nameof(Verifying))]
    public void FailsIfNoPassFits(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(LongPrompt(62));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => f.Executor.VerifyDraft(f.Continuation(1)));
        Assert.Equal(StatusCode.ResourceExhausted, e.Code);
        Assert.Contains("No verify pass fits", e.Message);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void StopsAtThePassThatDoesntFit(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(LongPrompt(58));
        var draft = f.Continuation(5);
        var result = f.VerifyDraft(draft);
        Assert.Equal(Prefix(draft, 4), result.Tokens);
        Assert.Equal(4, result.NumAccepted);
        Assert.Equal(1, f.Executor.Stats.DraftVerifyPasses);
        Assert.Equal(4, f.Executor.Stats.DraftVerifyDraftTokens);
        f.DecodeAndExpectFakeLmTokens(2);
        Assert.Equal(ContextSize, f.Context.Count);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void FailsEarlyIfTheDraftDoesntFitIntoTheContext(Case c)
    {
        foreach (int maxNumTokens in new[] { ContextSize, ContextSize / 2 })
        {
            using var f = new Fixture(c, maxNumTokens);
            f.Prefill(LongPrompt(maxNumTokens - 3));
            var e = Assert.ThrowsAny<LiteRtLmException>(() => f.Executor.VerifyDraft(f.Continuation(3)));
            Assert.Equal(StatusCode.ResourceExhausted, e.Code);
            Assert.Contains("no room for the token after it", e.Message);
            f.VerifyDraft(f.Continuation(2));
            Assert.Equal(maxNumTokens, f.Context.Count);
        }
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void RejectsInvalidDrafts(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => f.Executor.VerifyDraft([])));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => f.Executor.VerifyDraft([1, VocabSize])));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => f.Executor.VerifyDraft([-1])));
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void AcceptsMismatchesWithTheLenience(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        var draft = f.Continuation(12);
        draft[1] = (draft[1] + 1) % VocabSize;
        draft[6] = (draft[6] + 1) % VocabSize;
        int numMismatches = 0;
        var context = new List<int>(f.Context);
        foreach (int token in draft)
        {
            numMismatches += token != FakeLmNextToken(context.ToArray()) ? 1 : 0;
            context.Add(token);
        }
        var result = f.VerifyDraft(draft, new RandomState(), config: new SpeculativeDecodingConfig { Lenience = 1.0f });
        Assert.Equal(draft.Length, result.NumAccepted);
        Assert.Contains(result.Tokens.Count, new[] { draft.Length, draft.Length + 1 });
        Assert.Equal(draft, result.Tokens.Take(draft.Length));
        Assert.Equal(draft.Length, f.Executor.Stats.DraftVerifyAcceptedTokens);
        Assert.Equal(numMismatches, f.Executor.Stats.DraftVerifyLenientAcceptedTokens);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void LenienceAndSamplingNeedTheSessionRandomState(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        Assert.Equal(StatusCode.FailedPrecondition,
            Code(() => f.Executor.VerifyDraft(f.Continuation(3), speculativeDecodingConfig: new SpeculativeDecodingConfig { Lenience = 0.5f })));
        f.DecodeAndExpectFakeLmTokens(2);

        var greedy = new RuntimeConfig { SamplerParams = f.Executor.RuntimeConfig.SamplerParams, OutputHeads = f.Executor.RuntimeConfig.OutputHeads };
        var sampled = new RuntimeConfig
        {
            SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 4, P = 1.0f, Temperature = 1.0f },
            OutputHeads = greedy.OutputHeads,
        };
        f.Executor.UpdateRuntimeConfig(sampled);
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => f.Executor.VerifyDraft(f.Continuation(3))));
        f.Executor.UpdateRuntimeConfig(greedy);
        f.DecodeAndExpectFakeLmTokens(2);

        // With the state, the passes sample with its sampling stream only.
        f.Executor.UpdateRuntimeConfig(sampled);
        var randomState = RandomState.FromSeed(7);
        f.VerifyDraft(f.Continuation(3), randomState);
        var initial = RandomState.FromSeed(7);
        Assert.NotEqual(initial.Sampling.Next(), randomState.Sampling.Next());
        Assert.Equal(initial.DraftVerifierLenience.Next(), randomState.DraftVerifierLenience.Next());
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void RejectsALenienceOutsideZeroToOne(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        foreach (float lenience in new[] { -0.5f, 1.5f, float.NaN })
            Assert.Equal(StatusCode.InvalidArgument,
                Code(() => f.Executor.VerifyDraft(f.Continuation(3), speculativeDecodingConfig: new SpeculativeDecodingConfig { Lenience = lenience })));
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void StopsWhenCancelled(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        Assert.Equal(StatusCode.Cancelled, Code(() => f.Executor.VerifyDraft(f.Continuation(5), cancellation: new CancellationToken(true))));
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void CancelledVerificationKeepsThePendingTokenFromThePrefill(Case c)
    {
        using var f = new Fixture(c);
        var constraint = new StrictFakeConstraint(ForcedTokens);
        f.Prefill(3, 1, 4);
        var decoder = new ConstrainedDecoder(constraint, 1);
        Assert.Equal(StatusCode.Cancelled,
            Code(() => f.Executor.VerifyDraft(ForcedTokens, null, decoder, null, new CancellationToken(true))));
        Assert.Equal(ForcedTokens[0], Assert.Single(Assert.Single(f.Executor.Decode(null, decoder))));
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void AccumulatesTheCompletedVerifications(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        int width = c.WidestVerifyWidth;
        var draft = f.Continuation(width + 2);
        draft[^1] = (draft[^1] + 1) % VocabSize;
        f.VerifyDraft(draft);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => f.Executor.VerifyDraft([VocabSize])));
        var s = f.Executor.Stats;
        Assert.Equal((1, 2, width + 2, width + 1, width + 2, 0),
            (s.DraftVerifications, s.DraftVerifyPasses, s.DraftVerifyDraftTokens, s.DraftVerifyAcceptedTokens, s.DraftVerifyEmittedTokens,
                s.PlainSteps));
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void ConstraintCutsTheDraftAtTheFirstDisallowedToken(Case c)
    {
        foreach (bool strict in new[] { false, true })
            foreach (float lenience in new[] { 0.0f, 1.0f })
                foreach (int cut in new[] { 0, 2, 3, 5 })
                {
                    using var f = new Fixture(c);
                    f.Prefill(3, 1, 4);
                    IConstraint constraint = strict ? new StrictFakeConstraint(ForcedTokens) : new LlmLiteRtVerifierTests.FakeConstraint(ForcedTokens);
                    var decoder = new ConstrainedDecoder(constraint, 1);
                    var randomState = new RandomState();
                    var config = new SpeculativeDecodingConfig { Lenience = lenience };
                    var draft = ForcedTokens[..8];
                    draft[cut] = 0;
                    var result = f.VerifyDraft(draft, randomState, decoder, config);
                    Assert.Equal(Prefix(ForcedTokens, cut + 1), result.Tokens);
                    Assert.Equal(cut, result.NumAccepted);
                    Assert.Equal(ForcedTokens[cut + 1], Assert.Single(Assert.Single(f.Executor.Decode(randomState, decoder, config))));
                }
    }

    [Theory]
    [MemberData(nameof(Verifying))]
    public void ConstraintAcceptsTheDraftsThatFollowIt(Case c)
    {
        using var f = new Fixture(c);
        var decoder = new ConstrainedDecoder(new StrictFakeConstraint(ForcedTokens), 1);
        f.Prefill(3, 1, 4);
        Assert.Equal(ForcedTokens[0], Assert.Single(Assert.Single(f.Executor.Decode(null, decoder))));
        f.Context.Add(ForcedTokens[0]);
        int numForced = 1;
        foreach (int draftSize in new[] { 10, 2 })
        {
            var result = f.VerifyDraft(ForcedTokens[numForced..(numForced + draftSize)], decoder: decoder);
            Assert.Equal(draftSize, result.NumAccepted);
            Assert.Equal(ForcedTokens[numForced..(numForced + result.Tokens.Count)], result.Tokens);
            numForced += result.Tokens.Count;
        }
        Assert.Equal(ForcedTokens[numForced], Assert.Single(Assert.Single(f.Executor.Decode(null, decoder))));
    }

    [Theory]
    [MemberData(nameof(NotVerifying))]
    public void DoesNotVerifyDraftsWithoutSupport(Case c)
    {
        using var f = new Fixture(c);
        Assert.False(f.Executor.SupportsDraftVerification);
        f.Prefill(3, 1, 4);
        var draft = f.Continuation(3);
        draft[1] = (draft[1] + 1) % VocabSize;
        var e = Assert.ThrowsAny<LiteRtLmException>(() => f.Executor.VerifyDraft(draft));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Contains(c.WhyNot, e.Message);
        f.DecodeAndExpectFakeLmTokens(3);
    }

    [Fact]
    public void DraftVerificationNeedsASelectedVerifySignature()
    {
        using var f = new Fixture(TokenInput, selectedSignatures: ["decode", "prefill_8"]);
        f.Prefill(3, 1, 4);
        f.DecodeAndExpectFakeLmTokens(1);
        Assert.False(f.Executor.SupportsDraftVerification);
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => f.Executor.VerifyDraft(f.Continuation(2))));
    }
}

/// <summary>FakeLmMtpTest: speculative decoding with the fake MTP base model, the fake embedder and the fake drafter.</summary>
public sealed class ExecutorMtpTests : IDisposable
{
    private const int NumDrafts = 3;
    private const int MisleadingToken = 31;

    private readonly LiteRT.Environment _env = LiteRT.Environment.Create();
    private readonly EmbeddingLookupManager _embeddingLookup;
    private readonly LlmLiteRtCompiledModelExecutor _executor;
    private readonly List<int> _context = [];

    public ExecutorMtpTests()
    {
        var model = Model.CreateFromFile(FakeLmModelPath("checksum_fake_lm_mtp.tflite"));
        _embeddingLookup = EmbeddingLookupManager.Create(_env, Model.CreateFromFile(FakeLmModelPath("checksum_fake_lm_embedder.tflite")),
            fullySupportsMultiModal: false);
        var drafter = Model.CreateFromFile(FakeLmModelPath("checksum_fake_lm_mtp_drafter.tflite"));
        _executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1 }, _env, model,
            _embeddingLookup, getModel: name => name == "tf_lite_mtp_drafter" ? drafter : null);
    }

    public void Dispose()
    {
        _executor.Dispose();
        _embeddingLookup.Dispose();
    }

    private void Prefill(params int[] tokens)
    {
        _executor.Prefill(tokens);
        _context.AddRange(tokens);
    }

    private void DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode mode, int numTokens, ConstrainedDecoder? decoder = null)
    {
        var output = _executor.Decode(null, decoder, new SpeculativeDecodingConfig { Mode = mode });
        Assert.Single(output);
        var expected = new List<int>();
        for (int i = 0; i < numTokens; i++)
        {
            _context.Add(FakeLmNextToken(_context.ToArray()));
            expected.Add(_context[^1]);
        }
        Assert.Equal(expected, output[0]);
        Assert.Equal(_context.Count, _executor.CurrentStep);
    }

    [Fact]
    public void AcceptsTheRightDrafts()
    {
        Prefill(3, 1, 4);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        const int laterRounds = 5;
        for (int round = 0; round < laterRounds; round++) DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, NumDrafts + 1);
        var s = _executor.Stats;
        Assert.Equal((1, 1 + laterRounds, (1 + laterRounds) * NumDrafts, (1 + laterRounds) * NumDrafts, (1 + laterRounds) * (NumDrafts + 1)),
            (s.PlainSteps, s.MtpRounds, s.MtpNumDraftTokens, s.MtpNumAcceptedTokens, s.MtpEmittedTokens));
    }

    [Fact]
    public void AcceptsTheDraftsBeforeTheFirstWrongOne()
    {
        Prefill(MisleadingToken, 1, 4);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + 1 + 1);
        const int laterRounds = 5;
        for (int round = 0; round < laterRounds; round++) DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + 1);
        var s = _executor.Stats;
        Assert.Equal((1 + laterRounds, (1 + laterRounds) * NumDrafts, 1 + laterRounds), (s.MtpRounds, s.MtpNumDraftTokens, s.MtpNumAcceptedTokens));
    }

    [Fact]
    public void DraftsTheTokensThatAConstraintForces()
    {
        int[] forced = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];
        Prefill(3, 1, 4);
        var decoder = new ConstrainedDecoder(new StrictFakeConstraint(forced), 1);
        var config = new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.On };
        const int roundSize = NumDrafts + 1;
        int numForced = 0, numRounds = 0;
        for (int stepSize = 1 + roundSize; numForced + stepSize <= forced.Length; stepSize = roundSize)
        {
            Assert.Equal(forced[numForced..(numForced + stepSize)], Assert.Single(_executor.Decode(null, decoder, config)));
            numForced += stepSize;
            ++numRounds;
        }
        Assert.Equal((numRounds, numRounds * NumDrafts), (_executor.Stats.MtpRounds, _executor.Stats.MtpNumAcceptedTokens));
    }

    [Fact]
    public void StartsOverFromAPlainStepAfterAPlainStepOrAPrefill()
    {
        Prefill(3, 1, 4);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.Off, 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, NumDrafts + 1);
        Prefill(1, 5, 9);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, NumDrafts + 1);
    }

    [Fact]
    public void DecodesPlainlyWhenARoundDoesNotFitIntoTheContext()
    {
        Prefill(3, 1, 4, 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        while (_context.Count + NumDrafts + 1 <= ContextSize) DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, NumDrafts + 1);
        Assert.Equal(ContextSize - NumDrafts, _context.Count);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1);
    }

    [Fact]
    public void VerifyDraftInvalidatesTheMtpDrafterState()
    {
        Prefill(3, 1, 4);
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
        var draft = FakeLmContinuation(_context.ToArray(), 3)[_context.Count..];
        var result = _executor.VerifyDraft(draft);
        _context.AddRange(result.Tokens);
        // The round after a verification starts over from a plain step.
        DecodeAndExpectFakeLmTokens(SpeculativeDecodingMode.On, 1 + NumDrafts + 1);
    }
}
