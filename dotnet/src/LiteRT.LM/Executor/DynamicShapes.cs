// Port of the dynamic-shape helpers of runtime/executor/llm_litert_compiled_model_executor.cc (HasDynamicDim,
// ResolveDynamicShape) and runtime/executor/litert/state.cc (GetDynamicDimIndex, ResolveDynamicShape,
// ResizeTensorBuffer), of ExpandBuffer (runtime/executor/common_utils.cc), and of IsDynamicModel
// (runtime/executor/llm_litert_compiled_model_executor_factory.cc, without executor metadata).
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>Dynamic input dimensions (-1 in the model's shape signature) and their resolution.</summary>
public static class DynamicShapes
{
    /// <summary>kDynamicDimValue.</summary>
    public const int DynamicDimValue = -1;

    /// <summary>Port of <c>HasDynamicDim</c>.</summary>
    public static bool HasDynamicDim(CompiledModel compiled, string signature, string tensorName) =>
        Array.IndexOf(compiled.GetInputTensorType(signature, tensorName).Layout.Dimensions, DynamicDimValue) >= 0;

    /// <summary>Port of <c>GetDynamicDimIndex</c> (state.cc): the index of the one dynamic dimension, if any.</summary>
    public static int? GetDynamicDimIndex(CompiledModel compiled, string signature, string tensorName)
    {
        var dims = compiled.GetInputTensorType(signature, tensorName).Layout.Dimensions;
        int? index = null;
        for (int i = 0; i < dims.Length; i++)
        {
            if (dims[i] != DynamicDimValue) continue;
            if (index.HasValue) throw LiteRtLmException.Internal("Multiple dynamic dimensions are not supported.");
            index = i;
        }
        return index;
    }

    /// <summary>Port of <c>ResolveDynamicShape</c>: resizes the input to its declared shape with every dynamic
    /// dimension set to <paramref name="newValue"/> (nothing for an input without one).</summary>
    public static void ResolveDynamicShape(CompiledModel compiled, string signature, string tensorName, int newValue)
    {
        var dims = (int[])compiled.GetInputTensorType(signature, tensorName).Layout.Dimensions.Clone();
        bool hasDynamicDim = false;
        for (int i = 0; i < dims.Length; i++)
        {
            if (dims[i] != DynamicDimValue) continue;
            hasDynamicDim = true;
            dims[i] = newValue;
        }
        if (hasDynamicDim) compiled.ResizeInputTensor(signature, tensorName, dims);
    }

    /// <summary>Port of <c>IsDynamicModel</c> (IsDynamicModelImpl without executor metadata, IsDynamicPrefillSignature):
    /// whether the KV cache and the sequence length of the model's first prefill signature are dynamic.</summary>
    public static bool IsDynamicModel(Model model, CompiledModel compiled)
    {
        string prefillKey = model.Signatures.Select(s => s.Key).FirstOrDefault(k => k.StartsWith("prefill", StringComparison.Ordinal))
            ?? throw LiteRtLmException.NotFound("No prefill signature found.");
        var prefill = model.GetSignature(prefillKey);
        var inputNames = prefill.InputNames;
        var (kRoot, vRoot) = ExecutorUtils.GetKVCacheRootNames(inputNames, prefill.OutputNames);
        if (!inputNames.Any(n => n.StartsWith(kRoot, StringComparison.Ordinal) || n.StartsWith(vRoot, StringComparison.Ordinal))) return false;
        bool IsCacheDynamic(string root)
        {
            foreach (var n in inputNames)
                if (n.StartsWith(root, StringComparison.Ordinal)) return HasDynamicDim(compiled, prefillKey, n);
            throw LiteRtLmException.FailedPrecondition($"No cache input tensor found for prefix: {root}");
        }
        bool isKDynamic = IsCacheDynamic(kRoot), isVDynamic = IsCacheDynamic(vRoot);
        if (isKDynamic != isVDynamic) throw LiteRtLmException.Internal("KV cache k and v need to be dynamic or static at the same time.");
        var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(inputNames, prefill.OutputNames, strict: false);
        bool isSeqLenDynamic = HasDynamicDim(compiled, prefillKey, signatures.InputPositions);
        if (isKDynamic != isSeqLenDynamic) throw LiteRtLmException.Internal("KV cache and seq len need to be dynamic or static at the same time.");
        return isKDynamic;
    }

    /// <summary>Port of <c>ResizeTensorBuffer</c> (state.cc): a new buffer whose dimension
    /// <paramref name="dynamicDimIndex"/> is <paramref name="numEntriesToInsert"/> larger, holding the old contents.</summary>
    public static TensorBuffer ResizeTensorBuffer(TensorBuffer buffer, int dynamicDimIndex, int numEntriesToInsert)
    {
        var type = buffer.TensorType;
        var dims = type.Layout.Dimensions.ToArray();
        var newDims = (int[])dims.Clone();
        newDims[dynamicDimIndex] += numEntriesToInsert;
        var resized = TensorBuffer.CreateManaged(new RankedTensorType(type.ElementType, new Layout(newDims)));
        resized.AsSpan<byte>().Clear();
        int elementSize = (int)(buffer.PackedSize / Math.Max(1, dims.Aggregate(1L, (a, d) => a * d)));
        ExpandBuffer(buffer.AsSpan<byte>(), dims, resized.AsSpan<byte>(), newDims, elementSize);
        return resized;
    }

    /// <summary>Port of <c>ExpandBuffer</c>: copies <paramref name="src"/> into the zeroed <paramref name="dst"/>, which
    /// is larger along exactly one axis.</summary>
    public static void ExpandBuffer(ReadOnlySpan<byte> src, ReadOnlySpan<int> srcShape, Span<byte> dst, ReadOnlySpan<int> dstShape, int elementSize)
    {
        if (srcShape.Length != dstShape.Length) throw LiteRtLmException.Internal("Check failed: src_shape.size() == dst_shape.size()");
        int axis = -1;
        for (int i = 0; i < srcShape.Length; i++)
        {
            if (srcShape[i] == dstShape[i]) continue;
            if (axis != -1) throw LiteRtLmException.InvalidArgument("Tensors differ in more than one dimension.");
            if (dstShape[i] < srcShape[i])
                throw LiteRtLmException.InvalidArgument("Destination tensor dimension is smaller than source along an axis.");
            axis = i;
        }
        if (axis == -1) throw LiteRtLmException.InvalidArgument("No expansion axis found.");
        long destTotal = 1;
        foreach (int d in dstShape) destTotal *= d;
        dst[..(int)(destTotal * elementSize)].Clear();
        long inner = 1;
        for (int i = axis + 1; i < srcShape.Length; i++) inner *= srcShape[i];
        int innerBytes = (int)(inner * elementSize);
        long outer = 1;
        for (int i = 0; i < axis; i++) outer *= srcShape[i];
        long srcStride = srcShape[axis] * inner, dstStride = dstShape[axis] * inner;
        for (long i = 0; i < outer; i++)
        {
            int srcStart = (int)(i * srcStride * elementSize), dstStart = (int)(i * dstStride * elementSize);
            int bytes = srcShape[axis] * innerBytes;
            src.Slice(srcStart, bytes).CopyTo(dst.Slice(dstStart, bytes));
        }
    }
}
