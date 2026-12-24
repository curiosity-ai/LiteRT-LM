// Port of runtime/components/constrained_decoding/constrained_decoder_test.cc.
//
// The tests that pass force_graph_on_host run LiteRtLogitMaskRunner's mask graphs on LiteRT's CPU, like upstream.
using LiteRT;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class ConstrainedDecoderTests
{
    // The masking graphs express "disallowed" as a large negative bias rather than -inf.
    private const float DisallowedLogitThreshold = -1e8f;

    // Token ids of a toy vocabulary: <pad>, <eos>, "a", "b", "c", <unk>.
    private const int EosId = 1;
    private const int TokenA = 2;
    private const int TokenB = 3;
    private const int TokenC = 4;
    private const int VocabSize = 6;

    /// <summary>Accepts either ("a", "b", &lt;eos&gt;) or ("c", &lt;eos&gt;), so batched tests can check independent
    /// constraint states per batch row.</summary>
    private sealed class BranchingConstraint(int vocabularySize) : IConstraint
    {
        public enum Step { Start, AfterA, ExpectEos, Ended }

        public sealed record BranchingState(Step Step);

        public object Start() => new BranchingState(Step.Start);

        public bool IsEnded(object state) => ((BranchingState)state).Step == Step.Ended;

        public int VocabularySize => vocabularySize;

        public object ComputeNext(object state, int token) => ((BranchingState)state).Step switch
        {
            Step.Start when token == TokenA => new BranchingState(Step.AfterA),
            Step.Start when token == TokenC => new BranchingState(Step.ExpectEos),
            Step.Start => throw LiteRtLmException.InvalidArgument("Unexpected first token"),
            Step.AfterA when token == TokenB => new BranchingState(Step.ExpectEos),
            Step.AfterA => throw LiteRtLmException.InvalidArgument("Expected token b"),
            Step.ExpectEos when token == EosId => new BranchingState(Step.Ended),
            Step.ExpectEos => throw LiteRtLmException.InvalidArgument("Expected <eos>"),
            Step.Ended => throw LiteRtLmException.InvalidArgument("Constraint already ended"),
            _ => throw LiteRtLmException.Internal("Invalid state"),
        };

        public LogitMask? ComputeMask(object state) => ((BranchingState)state).Step switch
        {
            Step.Start => BitmapLogitMask.CreateFromAllowedTokens(vocabularySize, [TokenA, TokenC]),
            Step.AfterA => BitmapLogitMask.CreateSingleAllowedToken(vocabularySize, TokenB),
            Step.ExpectEos => BitmapLogitMask.CreateSingleAllowedToken(vocabularySize, EosId),
            Step.Ended => BitmapLogitMask.CreateAllDisallowed(vocabularySize),
            _ => throw LiteRtLmException.Internal("Invalid state"),
        };
    }

    private static TensorBuffer CreateTensorBuffer<T>(T[] data, int[] dims)
        where T : unmanaged
    {
        var type = typeof(T) == typeof(int) ? ElementType.Int32 : typeof(T) == typeof(Half) ? ElementType.Float16 : ElementType.Float32;
        var buffer = TensorBuffer.CreateManaged(new RankedTensorType(type, new Layout(dims)));
        data.AsSpan().CopyTo(buffer.AsSpan<T>());
        return buffer;
    }

    private static readonly LiteRT.Environment Env = LiteRT.Environment.Create();

    /// <summary>ConstrainedDecoder::Create(..., HwAccelerators::kCpu, force_graph_on_host=true): the mask graphs on the
    /// CPU.</summary>
    private static ConstrainedDecoder GraphDecoder(IConstraint constraint, int batchSize) =>
        ConstrainedDecoder.Create(constraint, batchSize, Env, HardwareAccelerator.Cpu, forceGraphOnHost: true);

    /// <summary>A constraint that only accepts the token sequence "a", "b", &lt;eos&gt;.</summary>
    private static IConstraint CreateAbConstraint() => new FakeConstraint([TokenA, TokenB, EosId], VocabSize);

    private static float[] Filled(int n, float v)
    {
        var a = new float[n];
        Array.Fill(a, v);
        return a;
    }

    [Fact]
    public void UpdateStateAndProcessLogitsBatchSize1()
    {
        var constraint = CreateAbConstraint();
        using var decoder = GraphDecoder(constraint, 1);

        using var tokenIds = CreateTensorBuffer([TokenA], [1, 1]);
        decoder.UpdateState(tokenIds);

        using var logits = CreateTensorBuffer(Filled(VocabSize, 2.0f), [1, 1, VocabSize]);
        decoder.ProcessLogits(logits);
        // Only "b" is allowed.
        var masked = logits.AsSpan<float>();
        for (int i = 0; i < VocabSize; i++)
        {
            if (i == TokenB) Assert.Equal(2.0f, masked[i]);
            else Assert.True(masked[i] < DisallowedLogitThreshold);
        }

        using var newTokenIds = CreateTensorBuffer([TokenB], [1, 1]);
        decoder.UpdateState(newTokenIds);
        using var newLogits = CreateTensorBuffer(Filled(VocabSize, 3.0f), [1, 1, VocabSize]);
        decoder.ProcessLogits(newLogits);
        // Only "<eos>" is allowed.
        masked = newLogits.AsSpan<float>();
        for (int i = 0; i < VocabSize; i++)
        {
            if (i == EosId) Assert.Equal(3.0f, masked[i]);
            else Assert.True(masked[i] < DisallowedLogitThreshold);
        }
    }

    [Fact]
    public void UpdateStateAndProcessLogitsBatchSize2()
    {
        using var decoder = GraphDecoder(new BranchingConstraint(VocabSize), 2);
        // Feed different tokens ("a" and "c") to batch rows 0 and 1.
        using var tokenIds = CreateTensorBuffer([TokenA, TokenC], [2, 1]);
        decoder.UpdateState(tokenIds);
        using var logits = CreateTensorBuffer(Filled(VocabSize * 2, 1.0f), [2, 1, VocabSize]);
        decoder.ProcessLogits(logits);
        // Row 0 allows only "b", row 1 only "<eos>".
        var masked = logits.AsSpan<float>();
        int[] expectedAllowedTokens = [TokenB, EosId];
        for (int row = 0; row < 2; row++)
        {
            for (int tokenId = 0; tokenId < VocabSize; tokenId++)
            {
                float logit = masked[row * VocabSize + tokenId];
                if (tokenId == expectedAllowedTokens[row]) Assert.Equal(1.0f, logit);
                else Assert.True(logit < DisallowedLogitThreshold);
            }
        }
    }

    [Fact]
    public void UpdateStateFailsWithWrongBatchSize()
    {
        using var decoder = GraphDecoder(CreateAbConstraint(), 2);
        using var tokenIds = CreateTensorBuffer([TokenA], [1, 1]);
        Assert.Equal(StatusCode.Internal, Assert.Throws<LiteRtLmException>(() => decoder.UpdateState(tokenIds)).Code);
    }

    [Fact]
    public void ProcessLogitsFailsWithWrongBatchSize()
    {
        using var decoder = GraphDecoder(CreateAbConstraint(), 1);
        using var tokenIds = CreateTensorBuffer([TokenA], [1, 1]);
        decoder.UpdateState(tokenIds);
        using var logits = CreateTensorBuffer(Filled(VocabSize * 2, 1.0f), [2, 1, VocabSize]);
        Assert.Equal(StatusCode.Internal, Assert.Throws<LiteRtLmException>(() => decoder.ProcessLogits(logits)).Code);
    }

    [Fact]
    public void ProcessLogitsWithPaddedVocabSize()
    {
        using var decoder = GraphDecoder(CreateAbConstraint(), 1);
        using var tokenIds = CreateTensorBuffer([TokenA], [1, 1]);
        decoder.UpdateState(tokenIds);
        // Padded model vocabulary dimension (larger than the constraint's vocabulary size).
        int paddedVocabSize = VocabSize + 16;
        using var logits = CreateTensorBuffer(Filled(paddedVocabSize, 2.0f), [1, 1, paddedVocabSize]);
        decoder.ProcessLogits(logits);
        var masked = logits.AsSpan<float>();
        for (int i = 0; i < paddedVocabSize; i++)
        {
            if (i == TokenB) Assert.Equal(2.0f, masked[i]);
            else Assert.True(masked[i] < DisallowedLogitThreshold);
        }
    }

    [Fact]
    public void ProcessLogitsOnHostMemorySucceedsWithoutAccel()
    {
        var decoder = ConstrainedDecoder.CreateForHost(CreateAbConstraint(), 1);
        using var logits = CreateTensorBuffer(Filled(VocabSize, 2.0f), [1, 1, VocabSize]);
        decoder.ProcessLogits(logits);
        // The constraint only permits "a" at the start.
        var masked = logits.AsSpan<float>();
        for (int i = 0; i < VocabSize; i++)
        {
            if (i == TokenA) Assert.Equal(2.0f, masked[i]);
            else Assert.True(masked[i] < DisallowedLogitThreshold);
        }
    }

    /// <summary>Not upstream: the host path's float16 branch (ApplySlices masks half logits with
    /// LogitMask::Apply(absl::Span&lt;tflite::half&gt;)).</summary>
    [Fact]
    public void ProcessLogitsMasksFloat16Logits()
    {
        var decoder = ConstrainedDecoder.CreateForHost(CreateAbConstraint(), 1);
        var data = new Half[VocabSize];
        Array.Fill(data, (Half)2.0f);
        using var logits = CreateTensorBuffer(data, [1, 1, VocabSize]);
        decoder.ProcessLogits(logits);
        var masked = logits.AsSpan<Half>();
        for (int i = 0; i < VocabSize; i++) Assert.Equal(i == TokenA ? (Half)2.0f : Half.MinValue, masked[i]);
    }

    private const int FakeVocabSize = 32;

    private static int FakeStateIndex(object state) => ((FakeConstraint.FakeState)state).Index;

    [Fact]
    public void GetStateStartsAtStartState()
    {
        var decoder = ConstrainedDecoder.CreateForHost(new FakeConstraint([10, 20], FakeVocabSize));
        Assert.Equal(0, FakeStateIndex(decoder.GetState(0)));
    }

    [Fact]
    public void GetStateReflectsUpdateState()
    {
        var decoder = ConstrainedDecoder.CreateForHost(new FakeConstraint([10, 20], FakeVocabSize));
        decoder.UpdateState([10]);
        Assert.Equal(1, FakeStateIndex(decoder.GetState(0)));
        // The second token ends the constraint, which restarts it.
        decoder.UpdateState([20]);
        Assert.Equal(0, FakeStateIndex(decoder.GetState(0)));
    }

    [Fact]
    public void GetStateRejectsOutOfRangeIndex()
    {
        var decoder = ConstrainedDecoder.CreateForHost(new FakeConstraint([10, 20], FakeVocabSize), 2);
        decoder.GetState(1);
        Assert.Equal(StatusCode.OutOfRange, Assert.Throws<LiteRtLmException>(() => decoder.GetState(-1)).Code);
        Assert.Equal(StatusCode.OutOfRange, Assert.Throws<LiteRtLmException>(() => decoder.GetState(2)).Code);
    }

    [Fact]
    public void SetStateReplacesStateOfOneSequence()
    {
        var decoder = ConstrainedDecoder.CreateForHost(new FakeConstraint([10, 20], FakeVocabSize), 2);
        decoder.SetState(1, new FakeConstraint.FakeState(1));
        Assert.Equal(0, FakeStateIndex(decoder.GetState(0)));
        Assert.Equal(1, FakeStateIndex(decoder.GetState(1)));
        // UpdateState() continues from the state that was set.
        decoder.UpdateState([10, 20]);
        Assert.Equal(1, FakeStateIndex(decoder.GetState(0)));
        Assert.Equal(0, FakeStateIndex(decoder.GetState(1)));
    }

    [Fact]
    public void SetStateRejectsInvalidArguments()
    {
        var decoder = ConstrainedDecoder.CreateForHost(new FakeConstraint([10, 20], FakeVocabSize));
        Assert.Equal(StatusCode.OutOfRange,
            Assert.Throws<LiteRtLmException>(() => decoder.SetState(1, new FakeConstraint.FakeState(1))).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => decoder.SetState(0, null!)).Code);
        // The state is unchanged after the failed calls.
        Assert.Equal(0, FakeStateIndex(decoder.GetState(0)));
    }

    [Fact]
    public void AdvanceConstraintStateReturnsNextStateWithoutModifyingInput()
    {
        var constraint = new FakeConstraint([10, 20], FakeVocabSize);
        var start = constraint.Start();
        var next = ConstrainedDecoder.AdvanceConstraintState(constraint, start, 10);
        Assert.Equal(1, FakeStateIndex(next));
        Assert.Equal(0, FakeStateIndex(start));
    }

    [Fact]
    public void AdvanceConstraintStateRestartsWhenConstraintEnds()
    {
        var constraint = new FakeConstraint([10, 20], FakeVocabSize);
        Assert.Equal(0, FakeStateIndex(ConstrainedDecoder.AdvanceConstraintState(constraint, new FakeConstraint.FakeState(1), 20)));
    }

    [Fact]
    public void AdvanceConstraintStatePropagatesComputeNextErrors()
    {
        var constraint = new FakeConstraint([10, 20], FakeVocabSize);
        // FakeConstraint.ComputeNext rejects states past the end of its sequence.
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.Throws<LiteRtLmException>(() => ConstrainedDecoder.AdvanceConstraintState(constraint, new FakeConstraint.FakeState(2), 10)).Code);
    }

    [Fact]
    public void AdvanceConstraintStateMatchesUpdateState()
    {
        var constraint = new FakeConstraint([10, 20, 30], FakeVocabSize);
        var decoder = ConstrainedDecoder.CreateForHost(constraint);
        var state = constraint.Start();
        foreach (int token in new[] { 10, 20, 30, 10, 20 })
        {
            decoder.UpdateState([token]);
            state = ConstrainedDecoder.AdvanceConstraintState(constraint, state, token);
            Assert.Equal(FakeStateIndex(state), FakeStateIndex(decoder.GetState(0)));
        }
    }
}
