// Port of runtime/executor/embedding_litert_compiled_model_executor_utils.{h,cc} (the text encoder signature maps,
// encoder input indices, batched signature validation and grouping).
// Port note: absl::btree_map<int, size_t> becomes a SortedList<int, int> (lower_bound is a binary search on its keys).
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Engine;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Executor.Embedding;

/// <summary>Port of <c>TextEncoderSignatureMaps</c>.</summary>
public sealed class TextEncoderSignatureMaps
{
    /// <summary>Sequence length → signature index, for the signatures with batch size 1.</summary>
    public SortedList<int, int> Single { get; } = new();

    /// <summary>Batch size (&gt; 1) → sequence length → signature index.</summary>
    public SortedList<int, SortedList<int, int>> Batched { get; } = new();
}

/// <summary>Port of <c>EncoderInputIndices</c>.</summary>
public readonly record struct EncoderInputIndices(int Embeddings, int? InputMask, int? PerLayerEmbeddings);

/// <summary>Port of <c>BatchedTextEncoderGroup</c>.</summary>
public sealed record BatchedTextEncoderGroup(int SignatureIndex, int PaddedSequenceLength, IReadOnlyList<int> Inputs)
{
    public bool Equals(BatchedTextEncoderGroup? other) =>
        other is not null && SignatureIndex == other.SignatureIndex && PaddedSequenceLength == other.PaddedSequenceLength &&
        Inputs.SequenceEqual(other.Inputs);

    public override int GetHashCode() => HashCode.Combine(SignatureIndex, PaddedSequenceLength, Inputs.Count);
}

public static class EmbeddingExecutorUtils
{
    /// <summary>Port of <c>kPerLayerEmbeddingsName</c>.</summary>
    public const string PerLayerEmbeddingsName = "per_layer";

    /// <summary>Port of <c>kInputMaskName</c>.</summary>
    public const string InputMaskName = "input_mask";

    /// <summary>Port of <c>kEmbeddingsName</c>.</summary>
    public const string EmbeddingsName = "embeddings";

    private const string EncoderSignatureRunner = "encoder";

    /// <summary>The index of the first key not less than <paramref name="key"/> (<c>lower_bound</c>), or Count.</summary>
    public static int LowerBound(SortedList<int, int> map, int key)
    {
        var keys = map.Keys;
        int lo = 0, hi = keys.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (keys[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    /// <summary>The dimensions of the <c>embeddings</c> input of a signature (or of its first input). Port note: the
    /// LiteRT port's Model reports a tensor's static shape (a dynamic dimension is its placeholder, usually 1), so with
    /// <paramref name="compiled"/> the shape signature (-1 for dynamic dimensions, as upstream's Model reports it) is
    /// read from the compiled model.</summary>
    private static int[] EmbeddingsDims(Model model, int signatureIndex, CompiledModel? compiled)
    {
        var signature = model.GetSignature(signatureIndex);
        string name = signature.InputNames.FirstOrDefault(n => n.Contains(EmbeddingsName, StringComparison.Ordinal)) ?? signature.InputNames[0];
        if (compiled is not null) return DynamicShapes.GetInputShapeSignature(compiled, signature.Key, name);
        return [.. model.GetInputTensorType(signatureIndex, name).Layout.Dimensions];
    }

    /// <summary>Port of <c>GetTextEncoderSignatureMaps</c>: the "encoder*" signatures (of
    /// <paramref name="selectedSignatures"/>, if not empty) by batch size and sequence length.</summary>
    public static TextEncoderSignatureMaps GetTextEncoderSignatureMaps(Model model, IReadOnlyList<string>? selectedSignatures = null,
        CompiledModel? compiled = null)
    {
        var maps = new TextEncoderSignatureMaps();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var signature = model.GetSignature(i);
            string key = signature.Key;
            if (!key.StartsWith(EncoderSignatureRunner, StringComparison.Ordinal)) continue;
            if (selectedSignatures is { Count: > 0 } && !selectedSignatures.Contains(key)) continue;
            if (signature.InputNames.Count == 0)
                throw LiteRtLmException.FailedPrecondition($"Text encoder signature has no input tensors: {key}");
            if (signature.OutputNames.Count == 0)
                throw LiteRtLmException.FailedPrecondition($"Text encoder signature has no output tensors: {key}");
            var dims = EmbeddingsDims(model, i, compiled);
            int batchSize = 1, sequenceLength;
            if (dims.Length == 3)
            {
                // [batch_size, seq_len, embed_dim]
                batchSize = dims[0];
                sequenceLength = dims[1];
            }
            else if (dims.Length == 2)
            {
                // [seq_len, embed_dim]
                sequenceLength = dims[0];
            }
            else
            {
                throw LiteRtLmException.FailedPrecondition($"Embedding input tensor has unsupported dimension: {dims.Length}");
            }
            // A signature with a dynamic sequence length cannot be selected by input length (upstream logs a warning).
            if (sequenceLength <= 0) continue;
            // A dynamic (non-positive) batch dimension is run with a batch size of 1.
            if (batchSize <= 0) batchSize = 1;
            if (batchSize == 1)
            {
                maps.Single[sequenceLength] = i;
            }
            else
            {
                if (!maps.Batched.TryGetValue(batchSize, out var batched)) maps.Batched[batchSize] = batched = new SortedList<int, int>();
                batched[sequenceLength] = i;
            }
        }
        if (maps.Single.Count == 0)
            throw LiteRtLmException.FailedPrecondition($"No signature with batch size 1 found with prefix {EncoderSignatureRunner}");
        return maps;
    }

    /// <summary>Port of <c>GetEncoderInputIndices</c>: the inputs named like per-layer embeddings, the input mask and the
    /// embeddings (later names win).</summary>
    public static EncoderInputIndices GetEncoderInputIndices(IReadOnlyList<string> inputNames)
    {
        int embeddings = 0;
        int? inputMask = null, perLayer = null;
        for (int i = 0; i < inputNames.Count; i++)
        {
            string name = inputNames[i];
            if (name.Contains(PerLayerEmbeddingsName, StringComparison.Ordinal)) perLayer = i;
            else if (name.Contains(InputMaskName, StringComparison.Ordinal)) inputMask = i;
            else if (name.Contains(EmbeddingsName, StringComparison.Ordinal)) embeddings = i;
        }
        return new EncoderInputIndices(embeddings, inputMask, perLayer);
    }

    /// <summary>Port of <c>GetFloat32Elements</c>: the float32 elements of the buffer.</summary>
    public static long GetFloat32Elements(TensorBuffer buffer, string name)
    {
        var type = buffer.TensorType;
        if (type.ElementType != ElementType.Float32)
            throw LiteRtLmException.Unimplemented($"Unsupported text encoder {name} element type: {(int)type.ElementType}. Only float32 is supported.");
        return buffer.PackedSize / sizeof(float);
    }

    /// <summary>Port of <c>GetMaxBatchedSequenceLength</c>: the longest batched sequence length that a batch size 1
    /// signature also fits.</summary>
    public static int GetMaxBatchedSequenceLength(SortedList<int, int> singleSignatures, SortedList<int, SortedList<int, int>> batchedSignatures)
    {
        if (singleSignatures.Count == 0) return 0;
        int maxSingleSeqLen = singleSignatures.Keys[^1];
        if (maxSingleSeqLen <= 0) return 0;
        int maxBatchedSeqLen = 0;
        foreach (var (batchSize, signatures) in batchedSignatures)
        {
            if (batchSize <= 1 || signatures.Count == 0) continue;
            maxBatchedSeqLen = Math.Max(maxBatchedSeqLen, signatures.Keys[^1]);
        }
        // Longer inputs would need the input overflow handling of the single-sequence path.
        return Math.Min(maxBatchedSeqLen, maxSingleSeqLen);
    }

    /// <summary>Port of <c>ValidateBatchedSignature</c>: the batched signature's inputs are float32 rows of the batch
    /// size 1 shape and its output is <paramref name="batchSize"/> batch size 1 outputs.</summary>
    public static void ValidateBatchedSignature(EncoderInputIndices inputs, IReadOnlyList<TensorBuffer> inputBuffers,
        IReadOnlyList<TensorBuffer> outputBuffers, int batchSize, int sequenceLength, long embeddingFloatsPerToken, long? perLayerFloatsPerToken,
        long singleOutputElements)
    {
        if (batchSize <= 1 || sequenceLength <= 0)
            throw LiteRtLmException.InvalidArgument(
                $"Batched text encoder signature must have batch_size > 1 and sequence_length > 0, got {batchSize} x {sequenceLength}");
        void CheckInput(int index, string name, long floatsPerToken)
        {
            if (index >= inputBuffers.Count)
                throw LiteRtLmException.FailedPrecondition(
                    $"The {name} input index {index} is out of range for a signature with {inputBuffers.Count} inputs.");
            var buffer = inputBuffers[index];
            long elements = GetFloat32Elements(buffer, name);
            var dims = buffer.TensorType.Layout.Dimensions;
            if (dims.Length < 2 || dims[0] != batchSize || dims[1] != sequenceLength || elements != (long)batchSize * sequenceLength * floatsPerToken)
                throw LiteRtLmException.InvalidArgument(
                    $"Unexpected {name} input shape: expected {batchSize} x {sequenceLength} x {floatsPerToken} floats, got {elements} floats of rank {dims.Length}");
        }
        CheckInput(inputs.Embeddings, "embeddings", embeddingFloatsPerToken);
        if (inputs.PerLayerEmbeddings is int perLayer)
        {
            if (perLayerFloatsPerToken is not long perLayerFloats)
                throw LiteRtLmException.FailedPrecondition("The signature requires per-layer embeddings, but the model has no per-layer embedder.");
            CheckInput(perLayer, "per-layer embeddings", perLayerFloats);
        }
        if (inputs.InputMask is int mask)
        {
            // [B, T] or [B, T, 1].
            CheckInput(mask, "input mask", 1);
            int maskRank = inputBuffers[mask].TensorType.Layout.Rank;
            if (maskRank != 2 && maskRank != 3) throw LiteRtLmException.InvalidArgument($"Unexpected input mask rank: {maskRank}");
        }
        if (outputBuffers.Count == 0) throw LiteRtLmException.InvalidArgument("The signature has no output.");
        long outputElements = GetFloat32Elements(outputBuffers[0], "output");
        if (outputElements != batchSize * singleOutputElements)
            throw LiteRtLmException.InvalidArgument(
                $"Unexpected output size: expected {batchSize} x {singleOutputElements} floats (the output of the batch size 1 signatures), got {outputElements}");
    }

    /// <summary>Port of <c>GroupInputsForBatchedSignatures</c>: groups of inputs (by ascending length) that fill all the
    /// rows of a batched signature without padding more tokens than running them one at a time.</summary>
    public static List<BatchedTextEncoderGroup> GroupInputsForBatchedSignatures(IReadOnlyList<int> lengths, SortedList<int, int> singleSignatures,
        SortedList<int, SortedList<int, int>> batchedSignatures)
    {
        int maxBatchedSeqLen = GetMaxBatchedSequenceLength(singleSignatures, batchedSignatures);
        var batchable = new List<int>();
        for (int i = 0; i < lengths.Count; i++)
            if (lengths[i] > 0 && lengths[i] <= maxBatchedSeqLen) batchable.Add(i);
        // absl::c_stable_sort by length.
        batchable = [.. batchable.OrderBy(i => lengths[i])];
        // The padded length of a sequence run alone; batchable lengths always fit a batch size 1 signature.
        int SinglePaddedLength(int length) => singleSignatures.Keys[LowerBound(singleSignatures, length)];

        var groups = new List<BatchedTextEncoderGroup>();
        int pos = 0;
        while (pos < batchable.Count)
        {
            int remaining = batchable.Count - pos;
            (int Length, int SignatureIndex)? best = null;
            int bestBatchSize = 0;
            foreach (var (batchSize, signatures) in batchedSignatures)
            {
                if (batchSize <= 1) continue;
                if (batchSize > remaining) break;
                // Inputs are sorted by length, so the last one is the longest.
                int maxLen = lengths[batchable[pos + batchSize - 1]];
                int sig = LowerBound(signatures, maxLen);
                if (sig == signatures.Count) continue;
                long singlePaddedTokens = 0;
                for (int j = 0; j < batchSize; j++) singlePaddedTokens += SinglePaddedLength(lengths[batchable[pos + j]]);
                int sigLength = signatures.Keys[sig];
                if ((long)batchSize * sigLength > singlePaddedTokens) continue;
                if (best is null || sigLength <= best.Value.Length)
                {
                    best = (sigLength, signatures.Values[sig]);
                    bestBatchSize = batchSize;
                }
            }
            if (best is null)
            {
                // The shortest remaining input cannot start a batch; it runs alone.
                pos++;
                continue;
            }
            groups.Add(new BatchedTextEncoderGroup(best.Value.SignatureIndex, best.Value.Length, batchable.GetRange(pos, bestBatchSize)));
            pos += bestBatchSize;
        }
        return groups;
    }
}
