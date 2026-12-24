// Port of ExecutorInputs (runtime/executor/llm_executor_io_types.h) and runtime/util/executor_data_util.cc
// (CombineExecutorVisionData, CombineExecutorAudioData).
//
// Port note: ExecutorTextData's token id tensor is an int[] with its batch size (the tensor's first dimension, one per
// output head for a decode of several heads; <see cref="ExecutorInputs.TokenIdsBatchSize"/>); the vision / audio data are the executors' own
// ExecutorVisionData / ExecutorAudioData (per-layer multimodal embeddings are not ported).
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Vision;

namespace LiteRT.LM.Executor;

/// <summary>ExecutorInputs: the token ids of a prefill (negative ids are multimodal placeholders) and the vision /
/// audio embeddings that fill them.</summary>
public sealed class ExecutorInputs(int[] tokenIds, ExecutorVisionData? visionData = null, ExecutorAudioData? audioData = null)
{
    /// <summary>ExecutorTextData::GetTokenIds.</summary>
    public int[] TokenIds { get; } = tokenIds;

    /// <summary>The first dimension of ExecutorTextData's token id tensor: 1 for a [1, n] tensor, the number of output
    /// heads for the [heads, 1] tokens of a decode of several heads (a prefill reads only the first row).</summary>
    public int TokenIdsBatchSize { get; init; } = 1;
    public ExecutorVisionData? VisionData { get; } = visionData;
    public ExecutorAudioData? AudioData { get; } = audioData;

    /// <summary>GetVisionEmbeddingsPtr (null when there is no vision data).</summary>
    public TensorBuffer? VisionEmbeddings => VisionData?.Embeddings;

    /// <summary>GetProjectedAudioEmbeddingsPtr (null when there is no audio data).</summary>
    public TensorBuffer? ProjectedAudioEmbeddings => AudioData?.ProjectedAudioEmbeddings;

    /// <summary>GetAudioEmbeddingsPtr (null when there is no audio data).</summary>
    public TensorBuffer? AudioEmbeddings => AudioData?.AudioEmbeddings;

    /// <summary>GetVisionPerLayerEmbeddingsPtr.</summary>
    public TensorBuffer? VisionPerLayerEmbeddings => VisionData?.PerLayerEmbeddings;

    /// <summary>GetAudioPerLayerEmbeddingsPtr.</summary>
    public TensorBuffer? AudioPerLayerEmbeddings => AudioData?.PerLayerEmbeddings;
}

/// <summary>Port of executor_data_util.cc.</summary>
public static class ExecutorDataUtil
{
    /// <summary>CombineExecutorVisionData: one image as is, or the images' embeddings concatenated into a
    /// [batch, 1, tokens, dim] (or [batch, d1, tokens, dim]) tensor.</summary>
    public static ExecutorVisionData CombineExecutorVisionData(IReadOnlyList<ExecutorVisionData> data)
    {
        if (data.Count == 0) throw LiteRtLmException.InvalidArgument("Executor data is empty.");
        if (data.Count == 1) return data[0];
        var combined = new ExecutorVisionData(Combine([.. data.Select(d => d.Embeddings)], isAudio: false));
        if (data.Any(d => d.VisionGridSizes.Count > 0))
        {
            var grids = new List<VisionGridSize>();
            foreach (var d in data)
            {
                if (d.VisionGridSizes.Count > 0) grids.AddRange(d.VisionGridSizes);
                else grids.Add(new VisionGridSize(0, 0));
            }
            combined.VisionGridSizes = grids;
        }
        return combined;
    }

    /// <summary>CombineExecutorAudioData: one audio as is, or the projected embeddings concatenated into a
    /// [batch, tokens, dim] tensor with the sum of the valid tokens.</summary>
    public static ExecutorAudioData CombineExecutorAudioData(IReadOnlyList<ExecutorAudioData> data)
    {
        if (data.Count == 0) throw LiteRtLmException.InvalidArgument("Executor data is empty.");
        if (data.Count == 1) return data[0];
        var embeddings = data.Select(d => d.ProjectedAudioEmbeddings
            ?? throw LiteRtLmException.FailedPrecondition("Projected audio embeddings are not set.")).ToArray();
        return new ExecutorAudioData { ProjectedAudioEmbeddings = Combine(embeddings, isAudio: true), ValidTokens = data.Sum(d => d.ValidTokens) };
    }

    private static TensorBuffer Combine(TensorBuffer[] tensors, bool isAudio)
    {
        var firstType = tensors[0].TensorType;
        var first = firstType.Layout.Dimensions;
        int totalTokens = 0;
        long totalSize = 0;
        foreach (var t in tensors)
        {
            var dims = t.TensorType.Layout.Dimensions;
            if (dims.Length != 3 && dims.Length != 4) throw LiteRtLmException.InvalidArgument("The embedding tensor type must have 3 or 4 dimensions.");
            totalTokens += dims[^2];
            totalSize += t.PackedSize;
        }
        int[] layout = isAudio ? [first[0], totalTokens, first[2]]
            : first.Length == 3 ? [first[0], 1, totalTokens, first[2]] : [first[0], first[1], totalTokens, first[3]];
        var combined = TensorBuffer.CreateManaged(new RankedTensorType(firstType.ElementType, new Layout(layout)), totalSize);
        var dst = combined.AsBytes();
        int offset = 0;
        foreach (var t in tensors)
        {
            var src = t.AsBytes()[..(int)t.PackedSize];
            src.CopyTo(dst[offset..]);
            offset += src.Length;
        }
        return combined;
    }
}
