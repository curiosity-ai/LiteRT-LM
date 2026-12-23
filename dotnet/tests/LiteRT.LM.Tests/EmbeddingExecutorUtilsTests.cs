// Port of runtime/executor/embedding_litert_compiled_model_executor_utils_test.cc.
// Port note: the C# LiteRT Model reports a tensor's static shape (a dynamic dimension is its placeholder, 1), not the
// shape signature that upstream's Model reports; GetTextEncoderSignatureMaps reads the shape signature from a compiled
// model, so MapsDynamicBatchToOneAndSkipsNonPositiveSequenceLength passes one.
using LiteRT;
using LiteRT.LM.Executor.Embedding;
using Xunit;
using static LiteRT.LM.Tests.TfLiteTestModels;

namespace LiteRT.LM.Tests;

public class EmbeddingExecutorUtilsTests
{
    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    /// <summary>Upstream's SignatureSpec: pairs of (input name, shape signature), non-positive entries dynamic.</summary>
    internal sealed record SignatureSpec(string Key, (string Name, int[] Shape)[] Inputs, bool HasOutput = true);

    /// <summary>Port of <c>BuildSignatureTestModelBuffer</c>.</summary>
    internal static byte[] BuildSignatureTestModelBuffer(params SignatureSpec[] specs)
    {
        var subgraphs = new List<Subgraph>();
        var signatures = new List<TfLiteTestModels.Signature>();
        for (int i = 0; i < specs.Length; i++)
        {
            var spec = specs[i];
            var tensors = new List<Tensor>();
            var inputs = new List<(string, int)>();
            for (int j = 0; j < spec.Inputs.Length; j++)
            {
                var (name, shapeSig) = spec.Inputs[j];
                bool dynamic = shapeSig.Any(d => d <= 0);
                tensors.Add(new Tensor($"{name}_{i}_{j}", [.. shapeSig.Select(d => d <= 0 ? 1 : d)], Float32, null, dynamic ? shapeSig : null));
                inputs.Add((name, j));
            }
            var outputs = new List<(string, int)>();
            int[] sgOutputs = [];
            if (spec.HasOutput)
            {
                tensors.Add(new Tensor($"output_{i}", [1, 4]));
                outputs.Add(("output", tensors.Count - 1));
                sgOutputs = [tensors.Count - 1];
            }
            subgraphs.Add(new Subgraph($"subgraph_{i}", [.. tensors], [.. Enumerable.Range(0, spec.Inputs.Length)], sgOutputs, []));
            signatures.Add(new TfLiteTestModels.Signature(spec.Key, i, [.. inputs], [.. outputs]));
        }
        return Build("signature_test_model", [.. subgraphs], [.. signatures]);
    }

    private static Model CreateModel(params SignatureSpec[] specs) => Model.CreateFromBuffer(BuildSignatureTestModelBuffer(specs));

    private static TensorBuffer MakeHostBuffer(ElementType elementType, params int[] dims) =>
        TensorBuffer.CreateManaged(new RankedTensorType(elementType, new Layout(dims)));

    private static SortedList<int, int> Single(params (int Length, int Index)[] entries)
    {
        var map = new SortedList<int, int>();
        foreach (var (l, i) in entries) map[l] = i;
        return map;
    }

    private static SortedList<int, SortedList<int, int>> Batched(params (int BatchSize, (int Length, int Index)[] Signatures)[] entries)
    {
        var map = new SortedList<int, SortedList<int, int>>();
        foreach (var (b, s) in entries) map[b] = Single(s);
        return map;
    }

    [Fact]
    public void GroupsSingleAndBatchedSignaturesAndIgnoresNonEncoder()
    {
        using var model = CreateModel(
            new("embedder", [("tokens", [1, 8])]),
            new("encoder_1x8", [("input_mask", [1, 8]), ("embeddings", [1, 8, 4])]),
            new("encoder_1x16", [("embeddings", [1, 16, 4])]),
            new("encoder_4x8", [("embeddings", [4, 8, 4])]),
            new("encoder_2x16", [("embeddings", [2, 16, 4])]));
        var maps = EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model);
        Assert.Equal([new(8, 1), new(16, 2)], maps.Single.ToList());
        Assert.Equal([2, 4], maps.Batched.Keys);
        Assert.Equal([new(16, 4)], maps.Batched[2].ToList());
        Assert.Equal([new(8, 3)], maps.Batched[4].ToList());
    }

    [Fact]
    public void FiltersBySelectedSignatures()
    {
        using var model = CreateModel(
            new("encoder_1x8", [("embeddings", [1, 8, 4])]),
            new("encoder_1x16", [("embeddings", [1, 16, 4])]),
            new("encoder_4x8", [("embeddings", [4, 8, 4])]));
        var maps = EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model, ["encoder_1x16", "encoder_4x8"]);
        Assert.Equal([new(16, 1)], maps.Single.ToList());
        Assert.Equal([4], maps.Batched.Keys);
        Assert.Equal([new(8, 2)], maps.Batched[4].ToList());
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model, ["encoder_4x8"])));
    }

    [Fact]
    public void SupportsRank2EmbeddingsAndFallbackToFirstInput()
    {
        using var model = CreateModel(new SignatureSpec("encoder_rank2", [("tokens_in", [12, 4])]));
        var maps = EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model);
        Assert.Equal([new(12, 0)], maps.Single.ToList());
        Assert.Empty(maps.Batched);
    }

    [Fact]
    public void MapsDynamicBatchToOneAndSkipsNonPositiveSequenceLength()
    {
        using var model = CreateModel(
            new("encoder_dyn_seq", [("embeddings", [1, -1, 4])]),
            new("encoder_dyn_batch", [("embeddings", [-1, 8, 4])]));
        using var env = LiteRT.Environment.Create();
        using var compiled = CompiledModel.Create(env, model, new Options { HardwareAccelerators = HardwareAccelerator.Cpu });
        var maps = EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model, null, compiled);
        Assert.Equal([new(8, 1)], maps.Single.ToList());
        Assert.Empty(maps.Batched);
    }

    [Fact]
    public void RejectsEmptyInputsEmptyOutputsAndUnsupportedRank()
    {
        using (var model = CreateModel(new SignatureSpec("encoder_no_inputs", [])))
            Assert.Equal(StatusCode.FailedPrecondition, Code(() => EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model)));
        using (var model = CreateModel(new SignatureSpec("encoder_no_outputs", [("embeddings", [1, 8, 4])], HasOutput: false)))
            Assert.Equal(StatusCode.FailedPrecondition, Code(() => EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model)));
        using (var model = CreateModel(new SignatureSpec("encoder_rank4", [("embeddings", [1, 8, 4, 1])])))
            Assert.Equal(StatusCode.FailedPrecondition, Code(() => EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model)));
    }

    [Fact]
    public void RejectsModelWithoutBatchSizeOneSignature()
    {
        using var model = CreateModel(new SignatureSpec("encoder_4x8", [("embeddings", [4, 8, 4])]));
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(model)));
    }

    [Fact]
    public void GetEncoderInputIndicesIdentifiesAllInputs()
    {
        var indices = EmbeddingExecutorUtils.GetEncoderInputIndices(["input_mask", "per_layer_embeddings", "embeddings"]);
        Assert.Equal(2, indices.Embeddings);
        Assert.Equal(0, indices.InputMask);
        Assert.Equal(1, indices.PerLayerEmbeddings);
    }

    [Fact]
    public void GetEncoderInputIndicesDefaultsAndOmitsMissingOptionals()
    {
        var indices = EmbeddingExecutorUtils.GetEncoderInputIndices(["tokens_input"]);
        Assert.Equal(0, indices.Embeddings);
        Assert.Null(indices.InputMask);
        Assert.Null(indices.PerLayerEmbeddings);
    }

    [Fact]
    public void GetMaxBatchedSequenceLengthReturnsZeroForEmptyOrInvalidSignatures()
    {
        Assert.Equal(0, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single(), Batched((2, [(8, 0)]))));
        Assert.Equal(0, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((8, 0)), Batched()));
        Assert.Equal(0, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((-4, 0), (0, 1)), Batched((2, [(8, 2)]))));
        Assert.Equal(0, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((8, 0)), Batched((-1, [(8, 1)]), (1, [(8, 2)]))));
        Assert.Equal(0, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((8, 0)), Batched((2, []))));
    }

    [Fact]
    public void GetMaxBatchedSequenceLengthCapsByMaxSingleSignatureLength()
    {
        Assert.Equal(16, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((8, 0), (16, 1)), Batched((2, [(4, 2), (32, 3)]), (4, [(12, 4)]))));
        Assert.Equal(16, EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(Single((8, 0), (32, 1)), Batched((2, [(4, 2)]), (4, [(16, 3)]))));
    }

    [Fact]
    public void GetFloat32ElementsReturnsElementCountForFloat32Buffer()
    {
        using var buffer = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        Assert.Equal(64, EmbeddingExecutorUtils.GetFloat32Elements(buffer, "embeddings"));
    }

    [Fact]
    public void GetFloat32ElementsRejectsNonFloat32Buffer()
    {
        using var buffer = MakeHostBuffer(ElementType.Int32, 2, 4);
        Assert.Equal(StatusCode.Unimplemented, Code(() => EmbeddingExecutorUtils.GetFloat32Elements(buffer, "embeddings")));
    }

    private static void Validate(EncoderInputIndices indices, TensorBuffer[] inputs, TensorBuffer[] outputs, int batchSize = 2,
        int sequenceLength = 4, long? perLayerFloatsPerToken = null) =>
        EmbeddingExecutorUtils.ValidateBatchedSignature(indices, inputs, outputs, batchSize, sequenceLength, 8, perLayerFloatsPerToken, 6);

    [Fact]
    public void ValidateBatchedSignatureAcceptsValid2DAnd3DMasksWithPerLayer()
    {
        using var emb = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        using var mask2d = MakeHostBuffer(ElementType.Float32, 2, 4);
        using var mask3d = MakeHostBuffer(ElementType.Float32, 2, 4, 1);
        using var perLayer = MakeHostBuffer(ElementType.Float32, 2, 4, 3);
        using var output = MakeHostBuffer(ElementType.Float32, 2, 6);
        var indices = new EncoderInputIndices(0, 1, 2);
        Validate(indices, [emb, mask2d, perLayer], [output], perLayerFloatsPerToken: 3);
        Validate(indices, [emb, mask3d, perLayer], [output], perLayerFloatsPerToken: 3);
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsInvalidBatchSizeOrSequenceLength()
    {
        var indices = new EncoderInputIndices();
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [], [], batchSize: 1)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [], [], sequenceLength: 0)));
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsMissingPerLayerEmbedder()
    {
        using var emb = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        using var perLayer = MakeHostBuffer(ElementType.Float32, 2, 4, 3);
        using var output = MakeHostBuffer(ElementType.Float32, 2, 6);
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => Validate(new EncoderInputIndices(0, null, 1), [emb, perLayer], [output])));
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsInvalidInputMaskRank()
    {
        using var emb = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        using var badMask = MakeHostBuffer(ElementType.Float32, 2, 4, 1, 1);
        using var output = MakeHostBuffer(ElementType.Float32, 2, 6);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(new EncoderInputIndices(0, 1, null), [emb, badMask], [output])));
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsEmptyOrMismatchedOutput()
    {
        using var emb = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        var indices = new EncoderInputIndices(0, null, null);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [emb], [])));
        using var wrongOut = MakeHostBuffer(ElementType.Float32, 2, 5);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [emb], [wrongOut])));
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsInputShapeAndTypeMismatch()
    {
        using var output = MakeHostBuffer(ElementType.Float32, 2, 6);
        var indices = new EncoderInputIndices(0, null, null);
        using var wrongType = MakeHostBuffer(ElementType.Int32, 2, 4, 8);
        Assert.Equal(StatusCode.Unimplemented, Code(() => Validate(indices, [wrongType], [output])));
        using var wrongShape = MakeHostBuffer(ElementType.Float32, 2, 4, 7);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [wrongShape], [output])));
        // Same element count (2 x 4 x 8), but the batch and sequence dimensions are swapped.
        using var swapped = MakeHostBuffer(ElementType.Float32, 4, 2, 8);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [swapped], [output])));
        // Same element count, but of rank 1.
        using var rank1 = MakeHostBuffer(ElementType.Float32, 64);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => Validate(indices, [rank1], [output])));
    }

    [Fact]
    public void ValidateBatchedSignatureRejectsOutOfRangeInputIndex()
    {
        using var emb = MakeHostBuffer(ElementType.Float32, 2, 4, 8);
        using var output = MakeHostBuffer(ElementType.Float32, 2, 6);
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => Validate(new EncoderInputIndices(1, null, null), [emb], [output])));
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => Validate(new EncoderInputIndices(0, 3, null), [emb], [output])));
    }

    private static List<BatchedTextEncoderGroup> Group(int[] lengths, SortedList<int, int> single, SortedList<int, SortedList<int, int>> batched) =>
        EmbeddingExecutorUtils.GroupInputsForBatchedSignatures(lengths, single, batched);

    [Fact]
    public void GroupInputsNoSignatures()
    {
        Assert.Empty(Group([1, 2], Single(), Batched()));
        Assert.Empty(Group([1, 2], Single(), Batched((2, [(4, 1)]))));
        Assert.Empty(Group([1, 2], Single((4, 0)), Batched()));
        Assert.Empty(Group([1, 2], Single((4, 0)), Batched((2, []))));
    }

    [Fact]
    public void GroupInputsIgnoresInvalidBatchSizeOrLength()
    {
        Assert.Empty(Group([1, 2], Single((4, 0)), Batched((-1, [(4, 1)]), (0, [(4, 2)]), (1, [(4, 3)]))));
        Assert.Empty(Group([1, 2], Single((4, 0)), Batched((2, [(-4, 1), (0, 2)]))));
        Assert.Empty(Group([1, 2], Single((-4, 0), (0, 1)), Batched((2, [(4, 2)]))));
        // Valid batched entries still match alongside invalid ones.
        Assert.Equal([new BatchedTextEncoderGroup(3, 4, [0, 1])],
            Group([1, 2], Single((4, 0)), Batched((0, [(4, 1)]), (1, [(4, 2)]), (2, [(4, 3)]))));
    }

    [Fact]
    public void GroupInputsSkipsGroupsWithMorePadding()
    {
        // The four 2-token inputs would process 4 x 16 padded tokens on `encoder_4x16` instead of 4 x 4 alone, but the
        // four 10-token inputs fill `encoder_4x16` with as many padded tokens as alone.
        Assert.Equal([new BatchedTextEncoderGroup(2, 16, [1, 3, 5, 7])],
            Group([2, 10, 2, 10, 2, 10, 2, 10], Single((4, 0), (16, 1)), Batched((4, [(16, 2)]))));
    }

    [Fact]
    public void GroupInputsPrefersLargerBatchesOnTies()
    {
        // Input 1 is not batchable (0), and input 3 is longer than any batched signature.
        Assert.Equal([new BatchedTextEncoderGroup(2, 4, [2, 6, 4, 0])],
            Group([3, 0, 1, 9, 2, 4, 1], Single((8, 0), (16, 4)), Batched((2, [(4, 1), (8, 3)]), (4, [(4, 2)]))));
    }

    [Fact]
    public void GroupInputsCascadesBatchSizes()
    {
        Assert.Equal([new BatchedTextEncoderGroup(2, 4, [0, 4, 1, 5]), new BatchedTextEncoderGroup(1, 4, [2, 6])],
            Group([1, 2, 3, 4, 1, 2, 3], Single((8, 0)), Batched((2, [(4, 1)]), (4, [(4, 2)]))));
    }
}
