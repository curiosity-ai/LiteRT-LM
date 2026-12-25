// Ported from runtime/executor/llm_litert_mtp_drafter_test.cc: the speculative sampling properties of exact and lenient
// verification (toy first-order models; the same chi-squared bounds) and the rounds of the fake MTP drafter on the fake
// MTP base model of runtime/testdata (checksum_fake_lm_mtp.tflite, checksum_fake_lm_mtp_drafter.tflite), with the
// kInplace and kPingPong KV caches.
//
// Port notes: the model-resources creation tests (missing verify signature / selected signatures on
// magic_test_decode_batch.tflite) and UpdateCompilationOptions (GPU options) are not ported: the port's drafter is created
// from the drafter model and the executor's CPU options (and looks for the verify signature before compiling), so
// CreateFromModelResources_SelectedSignaturesOfTheBaseModel becomes a check of the drafter's compilation options. std::discrete_distribution over mt19937_64 becomes an inverse-CDF
// draw from the port's Mt19937_64 (the tests only check distributions).
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LlmLiteRtMtpDrafterTests
{
    private const int Vocab = 5;

    private static readonly double[][] Target =
    [
        [0.10, 0.40, 0.20, 0.20, 0.10],
        [0.30, 0.05, 0.25, 0.10, 0.30],
        [0.15, 0.15, 0.15, 0.40, 0.15],
        [0.50, 0.10, 0.10, 0.10, 0.20],
        [0.05, 0.20, 0.45, 0.10, 0.20],
    ];

    private static readonly int[] Draft = [2, 0, 3, 4, 1];

    private static double Unit(Mt19937_64 rng) => LlmLiteRtVerifier.UniformUnit(rng);

    private static int SampleFrom(double[] p, Mt19937_64 rng)
    {
        double u = Unit(rng), c = 0;
        for (int i = 0; i < p.Length - 1; i++)
        {
            c += p[i];
            if (u < c) return i;
        }
        return p.Length - 1;
    }

    private static int Argmax(double[] p) => Array.IndexOf(p, p.Max());

    private static List<int> GenerateWithMtpRounds(int start, int numTokens, int numDraftSteps, bool sampled, Mt19937_64 rng)
    {
        var emitted = new List<int>();
        int last = start;
        while (emitted.Count < numTokens)
        {
            var drafted = new int[numDraftSteps];
            for (int i = 0; i < numDraftSteps; i++) drafted[i] = Draft[i == 0 ? last : drafted[i - 1]];
            var verifierIds = new int[numDraftSteps + 1];
            for (int i = 0; i <= numDraftSteps; i++)
            {
                int previous = i == 0 ? last : drafted[i - 1];
                verifierIds[i] = sampled ? SampleFrom(Target[previous], rng) : Argmax(Target[previous]);
            }
            var outcome = DraftVerification.EvaluateVerifyPass(verifierIds, drafted, numDraftSteps);
            emitted.AddRange(drafted.Take(outcome.NumAccepted));
            emitted.Add(outcome.NextToken!.Value);
            last = emitted[^1];
        }
        return emitted.GetRange(0, numTokens);
    }

    private static long[] CountFirstTokens(int start, bool sampled, long trials, Mt19937_64 rng)
    {
        var counts = new long[Vocab];
        for (long t = 0; t < trials; t++) ++counts[GenerateWithMtpRounds(start, 1, 3, sampled, rng)[0]];
        return counts;
    }

    private static double ChiSquared(long[] observed, double[] expectedProbs, long trials)
    {
        double chi2 = 0;
        for (int i = 0; i < observed.Length; i++)
        {
            double expected = expectedProbs[i] * trials, diff = observed[i] - expected;
            chi2 += diff * diff / expected;
        }
        return chi2;
    }

    [Fact]
    public void SampledVerificationFirstTokenFollowsTarget()
    {
        const long trials = 200000;
        var counts = CountFirstTokens(0, sampled: true, trials, new Mt19937_64(1234));
        Assert.True(ChiSquared(counts, Target[0], trials) < 18.47);
    }

    [Fact]
    public void SampledVerificationJointOfTwoTokensFollowsTarget()
    {
        const long trials = 200000;
        const int start = 3;
        var rng = new Mt19937_64(5678);
        var counts = new long[Vocab * Vocab];
        for (long t = 0; t < trials; t++)
        {
            var tokens = GenerateWithMtpRounds(start, 2, 3, sampled: true, rng);
            ++counts[tokens[0] * Vocab + tokens[1]];
        }
        var expected = new double[Vocab * Vocab];
        for (int a = 0; a < Vocab; a++)
            for (int b = 0; b < Vocab; b++) expected[a * Vocab + b] = Target[start][a] * Target[a][b];
        Assert.True(ChiSquared(counts, expected, trials) < 51.18);
    }

    [Fact]
    public void GreedyVerificationDoesNotFollowTarget()
    {
        const long trials = 200000;
        var counts = CountFirstTokens(0, sampled: false, trials, new Mt19937_64(1234));
        Assert.Equal(trials, counts[Argmax(Target[0])]);
        Assert.True(ChiSquared(counts, Target[0], trials) > 18.47);
    }

    [Fact]
    public void LenientAcceptanceSamplesFromMixture()
    {
        const long trials = 200000;
        const float lenience = 0.3f;
        var rng = new Mt19937_64(2468);
        var p = Target[0];
        int[] drafted = [Draft[0]];
        var counts = new long[Vocab];
        for (long t = 0; t < trials; t++)
        {
            int[] verifierIds = [SampleFrom(p, rng), 0];
            var outcome = DraftVerification.EvaluateVerifyPass(verifierIds, drafted, 1, lenience, _ => Unit(rng));
            ++counts[outcome.NumAccepted == 1 ? drafted[0] : verifierIds[0]];
        }
        var expected = Enumerable.Range(0, Vocab).Select(v => (1.0 - lenience) * p[v] + (v == drafted[0] ? lenience : 0)).ToArray();
        Assert.True(ChiSquared(counts, expected, trials) < 18.47);
        Assert.True(ChiSquared(counts, p, trials) > 18.47);
    }

    // ---- The fake MTP drafter on the fake MTP base model ----

    private const int NumDrafts = 3;

    /// <summary>CreateFromModelResources_SelectedSignaturesOfTheBaseModel: the selected signatures name signatures of the
    /// base model; the drafter model has its own and compiles all of them.</summary>
    [Fact]
    public void DrafterCompilesWithoutTheSelectedSignaturesOfTheBaseModel()
    {
        var settings = new LlmExecutorSettings { SelectedSignatures = ["prefill", "decode", "verify"] };
        using var env = LiteRT.Environment.Create();
        using var drafterDesc = Model.CreateFromFile(LlmLiteRtVerifierTests.FakeLmModelPath("checksum_fake_lm_mtp_drafter.tflite"));
        // The base model's selection does not fit the drafter model.
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, drafterDesc, LlmLiteRtCompiledModelExecutor.CreateCpuOptions(settings)).Dispose());
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        var drafterSettings = LlmLiteRtCompiledModelExecutor.DrafterSettings(settings);
        Assert.Empty(drafterSettings.SelectedSignatures);
        Assert.Equal(["prefill", "decode", "verify"], settings.SelectedSignatures);
        using var compiled = CompiledModel.Create(env, drafterDesc, LlmLiteRtCompiledModelExecutor.CreateCpuOptions(drafterSettings));
        foreach (var key in compiled.GetSignatureKeys()) compiled.CreateInputBuffers(key).ToList().ForEach(b => b.Dispose());
    }

    public static IEnumerable<object[]> Policies() => [[LitertState.AllocationPolicy.Inplace], [LitertState.AllocationPolicy.PingPong]];

    private sealed class FakeMtp : IDisposable
    {
        public readonly LiteRT.Environment Env = LiteRT.Environment.Create();
        public readonly Model BaseDesc = Model.CreateFromFile(LlmLiteRtVerifierTests.FakeLmModelPath("checksum_fake_lm_mtp.tflite"));
        public readonly CompiledModel BaseModel;
        public readonly EmbeddingLookupManager EmbeddingLookup;
        public readonly LitertState State;
        public readonly LlmExecutorSettings Settings = new();
        public readonly LlmLiteRtMtpDrafter Drafter;

        public FakeMtp(LitertState.AllocationPolicy policy)
        {
            BaseModel = CompiledModel.Create(Env, BaseDesc, HardwareAccelerator.Cpu);
            EmbeddingLookup = EmbeddingLookupManager.Create(Env, Model.CreateFromFile(LlmLiteRtVerifierTests.FakeLmModelPath("checksum_fake_lm_embedder.tflite")),
                fullySupportsMultiModal: false);
            State = LitertState.Create(BaseModel, BaseDesc, "prefill_8", policy, batchSize: 1, clearKvCacheBeforePrefill: true);
            var drafterDesc = Model.CreateFromFile(LlmLiteRtVerifierTests.FakeLmModelPath("checksum_fake_lm_mtp_drafter.tflite"));
            Drafter = LlmLiteRtMtpDrafter.Create(Env, drafterDesc, new Options { HardwareAccelerators = HardwareAccelerator.Cpu }, Settings, BaseDesc,
                BaseModel, EmbeddingLookup, null);
        }

        /// <summary>Processes the context like decode steps would, appends the base model's next token and returns the
        /// activation that goes with it.</summary>
        public TensorBuffer ProcessContext(List<int> context)
        {
            var verifier = LlmLiteRtVerifier.Create(BaseDesc, BaseModel, "verify", Settings, EmbeddingLookup, null);
            verifier.Run(0, context.ToArray(), State);
            State.CommitRun();
            var rowTokens = verifier.MaskAndSample([], null);
            var rowActivations = verifier.GetOutputBuffer("activations").AsSpan<float>();
            int activationSize = rowActivations.Length / verifier.Width;
            int lastRow = context.Count - 1;
            context.Add(rowTokens[lastRow]);
            var activation = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, activationSize])));
            rowActivations.Slice(lastRow * activationSize, activationSize).CopyTo(activation.AsSpan<float>());
            return activation;
        }

        public void Dispose()
        {
            Drafter.Dispose();
            State.Dispose();
            EmbeddingLookup.Dispose();
            BaseModel.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(Policies))]
    public void RoundsAcceptAllTheDrafts(LitertState.AllocationPolicy policy)
    {
        using var fake = new FakeMtp(policy);
        var context = new List<int> { 3, 1, 4, 1 };
        TensorBuffer? activation = fake.ProcessContext(context);
        Assert.Equal(LlmLiteRtVerifierTests.FakeLmNextToken(context.ToArray().AsSpan(0, context.Count - 1)), context[^1]);
        for (int round = 0; round < 6; round++)
        {
            int position = context.Count - 1;
            var output = fake.Drafter.Draft(position, context[^1], activation, fake.State, randomState: null);
            activation = null;
            var expected = new List<int>();
            for (int i = 0; i < NumDrafts + 1; i++)
            {
                context.Add(LlmLiteRtVerifierTests.FakeLmNextToken(context.ToArray()));
                expected.Add(context[^1]);
            }
            Assert.Single(output);
            Assert.Equal(expected, output[0]);
            Assert.Equal(NumDrafts, fake.Drafter.LastRoundStats.AcceptedTokens);
        }
    }

    [Theory]
    [MemberData(nameof(Policies))]
    public void FirstRoundNeedsAnActivation(LitertState.AllocationPolicy policy)
    {
        using var fake = new FakeMtp(policy);
        var context = new List<int> { 3, 1, 4, 1 };
        fake.ProcessContext(context);
        Assert.Equal(StatusCode.FailedPrecondition,
            Assert.ThrowsAny<LiteRtLmException>(() => fake.Drafter.Draft(context.Count - 1, context[^1], null, fake.State, null)).Code);
    }

    [Theory]
    [MemberData(nameof(Policies))]
    public void RejectsAnActivationOfTheWrongSize(LitertState.AllocationPolicy policy)
    {
        using var fake = new FakeMtp(policy);
        var context = new List<int> { 3, 1, 4, 1 };
        fake.ProcessContext(context);
        using var shortActivation = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, 1])));
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => fake.Drafter.Draft(context.Count - 1, context[^1], shortActivation, fake.State, null)).Code);
    }

    [Fact]
    public void LenienceMustBeBetweenZeroAndOne()
    {
        using var fake = new FakeMtp(LitertState.AllocationPolicy.Inplace);
        fake.Drafter.SetLenience(0.0f);
        fake.Drafter.SetLenience(1.0f);
        foreach (float c in new[] { -0.1f, 1.1f, float.NaN })
            Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => fake.Drafter.SetLenience(c)).Code);
        Assert.Equal(NumDrafts, fake.Drafter.NumDraftSteps);
    }
}
