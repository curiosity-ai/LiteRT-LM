// Ports from runtime/executor/litert_compiled_model_executor_utils.{h,cc} and
// llm_litert_compiled_model_cache_utils.cc: signature detection, prefill work groups, attention masks, the model
// resources of a model file (BuildLiteRtCompiledModelResources) and the embedding lookups of a model's resources
// (InitializeEmbeddingLookups).
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>ModelSignatures</c>: the roles of a prefill / decode signature's tensors.</summary>
public sealed record ModelSignatures
{
    public string InputTokens { get; init; } = "";
    public string InputPositions { get; init; } = "";
    public string? InputAttnMask { get; init; }
    public string? InputAttnMaskLocal { get; init; }
    public string? InputEmbeddings { get; init; }
    public string? InputPerLayerEmbeddings { get; init; }
    public string? InputInt32Param { get; init; }
    public string? InputMropePositions { get; init; }
    public string OutputLogits { get; init; } = "";
}

/// <summary>The masks the executor fills (<c>RingBufferAttentionMaskMode</c>).</summary>
public enum RingBufferAttentionMaskMode { Prefill, Decode, Verify }

/// <summary>Upstream <c>proto::AttentionMaskType</c> values the CPU masks distinguish.</summary>
public enum AttentionMaskType { Unspecified = 0, Causal = 1, Bidirectional = 2, VisionBidirectional = 3 }

public static class ExecutorUtils
{
    /// <summary>Port of <c>kPrefilDecodeModelNameInTaskBundle</c>.</summary>
    public const string PrefilDecodeModelNameInTaskBundle = "TF_LITE_PREFILL_DECODE";

    /// <summary>Port of <c>BuildModelResourcesFromTaskFormat</c>.</summary>
    private static ModelResources BuildModelResourcesFromTaskFormat(ModelAssets modelAssets)
    {
        // Port note: a memory-mapped asset is mapped again from its path (the assets do not own their mapping).
        ScopedFile file = modelAssets.HasMemoryMappedFile
            ? ScopedFile.Open(modelAssets.GetMemoryMappedFile().Path ?? throw LiteRtLmException.InvalidArgument("Cannot load a memory-mapped model without a path."))
            : modelAssets.GetOrCreateScopedFile();
        var resources = ModelAssetBundleResources.Create("", file);
        if (!resources.ListFiles().Contains(PrefilDecodeModelNameInTaskBundle))
        {
            resources.Dispose();
            throw LiteRtLmException.Internal($"{PrefilDecodeModelNameInTaskBundle} model file not found in task bundle.");
        }
        return ModelResourcesTask.Create(resources);
    }

    /// <summary>Port of <c>BuildModelResourcesFromLitertLmFormat</c>.</summary>
    private static ModelResources BuildModelResourcesFromLitertLmFormat(ModelAssets modelAssets, bool enableFileBackedModelLoading,
        bool enableFileBackedForAotNpu)
    {
        LitertLmLoader loader;
        if (modelAssets.HasMemoryMappedFile)
        {
            // Sections are served from the mapping; a descriptor for the same file is attached when there is one.
            var mapped = modelAssets.GetMemoryMappedFile();
            string path = mapped.Path ?? throw LiteRtLmException.InvalidArgument("Cannot load a memory-mapped model without a path.");
            ScopedFile? scopedFile = null;
            try { scopedFile = modelAssets.GetOrCreateScopedFile(); } catch (LiteRtLmException) { }
            loader = LitertLmLoader.Create(MemoryMappedFile.Create(path), scopedFile);
        }
        else
        {
            loader = LitertLmLoader.Create(modelAssets.GetOrCreateScopedFile());
        }
        // AOT NPU models carry a non-empty TF_LITE_AUX and keep the file-backed model source.
        if (!enableFileBackedModelLoading && enableFileBackedForAotNpu)
        {
            try
            {
                var aux = loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteModel,
                    Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType.TfLiteAux));
                enableFileBackedModelLoading = aux.End > aux.Begin;
            }
            catch (LiteRtLmException) { }
        }
        return ModelResourcesLitertLm.Create(loader, enableFileBackedModelLoading);
    }

    /// <summary>Port of <c>BuildLiteRtCompiledModelResources</c>: the model resources of a .task or .litertlm file.</summary>
    public static ModelResources BuildLiteRtCompiledModelResources(ModelAssets modelAssets, bool enableFileBackedModelLoading = false,
        bool enableFileBackedForAotNpu = false) => FileFormatUtil.GetFileFormat(modelAssets) switch
    {
        FileFormat.Task => BuildModelResourcesFromTaskFormat(modelAssets),
        FileFormat.LitertLm => BuildModelResourcesFromLitertLmFormat(modelAssets, enableFileBackedModelLoading, enableFileBackedForAotNpu),
        _ => throw LiteRtLmException.InvalidArgument("Unsupported file format."),
    };

    /// <summary><see cref="InitializeEmbeddingLookups(LiteRT.Environment, Func{string, Model?})"/> over the models of
    /// <paramref name="resources"/>.</summary>
    public static (EmbeddingLookupManager? EmbeddingLookup, EmbeddingLookupManager? PerLayerEmbeddingLookup) InitializeEmbeddingLookups(
        LiteRT.Environment env, ModelResources resources) => InitializeEmbeddingLookups(env, resources.TryGetTFLiteModel);

    public const string DecodeSignatureRunner = "decode";
    public const string PrefillSignatureRunner = "prefill";

    private static readonly string[] InputTokensNames = ["token_ids", "tokens"];
    private static readonly string[] InputPositionsNames = ["positions", "input_pos"];
    private static readonly string[] InputAttnMaskNames = ["attn_mask", "mask"];
    private static readonly string[] InputLocalAttnMaskNames = ["local_mask", "attn_mask_local", "local_attn_mask"];
    private static readonly string[] EmbeddingNames = ["embeddings"];
    private static readonly string[] PerLayerEmbeddingNames = ["per_layer_embeddings"];
    private static readonly string[] InputInt32ParamNames = ["param_tensor"];
    private static readonly string[] InputMropePositionsNames = ["mrope_pos"];
    private static readonly string[] OutputLogitsNames = ["logits"];

    /// <summary>Port of <c>GetModelSignaturesFromInputOutputNames</c>.</summary>
    public static ModelSignatures GetModelSignaturesFromInputOutputNames(IReadOnlyList<string> inputNames, IReadOnlyList<string> outputNames, bool strict = true)
    {
        var s = new ModelSignatures();
        foreach (var n in inputNames)
        {
            if (InputTokensNames.Contains(n)) s = s with { InputTokens = n };
            else if (InputPositionsNames.Contains(n)) s = s with { InputPositions = n };
            else if (InputAttnMaskNames.Contains(n)) s = s with { InputAttnMask = n };
            else if (InputLocalAttnMaskNames.Contains(n)) s = s with { InputAttnMaskLocal = n };
            else if (EmbeddingNames.Contains(n)) s = s with { InputEmbeddings = n };
            else if (PerLayerEmbeddingNames.Contains(n)) s = s with { InputPerLayerEmbeddings = n };
            else if (InputInt32ParamNames.Contains(n)) s = s with { InputInt32Param = n };
            else if (InputMropePositionsNames.Contains(n)) s = s with { InputMropePositions = n };
        }
        foreach (var n in outputNames)
            if (OutputLogitsNames.Contains(n)) s = s with { OutputLogits = n };
        if (strict)
        {
            if (s.InputTokens.Length == 0 && s.InputEmbeddings == null) throw LiteRtLmException.FailedPrecondition("Input tokens or embeddings not found.");
            if (s.InputPositions.Length == 0) throw LiteRtLmException.FailedPrecondition("Input positions not found.");
            if (s.OutputLogits.Length == 0) throw LiteRtLmException.FailedPrecondition("Output logits not found.");
        }
        return s;
    }

    /// <summary>Port of <c>IsKVCacheTensor</c>.</summary>
    public static bool IsKVCacheTensor(string name) => name.StartsWith("kv_cache_", StringComparison.Ordinal) ||
        name.StartsWith("k_cache_", StringComparison.Ordinal) || name.StartsWith("v_cache_", StringComparison.Ordinal);

    /// <summary>Port of <c>IsLinearAttentionStateName</c>.</summary>
    public static bool IsLinearAttentionStateName(string name) =>
        name.StartsWith("kv_cache_c_", StringComparison.Ordinal) || name.StartsWith("kv_cache_r_", StringComparison.Ordinal);

    /// <summary>Port of <c>GetKVCacheRootNames</c>.</summary>
    public static (string K, string V) GetKVCacheRootNames(IReadOnlyList<string> inputNames, IReadOnlyList<string> outputNames)
    {
        foreach (var names in new[] { inputNames, outputNames })
            foreach (var n in names)
            {
                if (n.StartsWith("kv_cache_k_", StringComparison.Ordinal)) return ("kv_cache_k_", "kv_cache_v_");
                if (n.StartsWith("k_cache_", StringComparison.Ordinal)) return ("k_cache_", "v_cache_");
            }
        foreach (var names in new[] { inputNames, outputNames })
            foreach (var n in names)
            {
                if (n.StartsWith("kv_cache_c_", StringComparison.Ordinal)) return ("kv_cache_c_", "kv_cache_c_");
                if (n.StartsWith("kv_cache_r_", StringComparison.Ordinal)) return ("kv_cache_r_", "kv_cache_r_");
            }
        throw LiteRtLmException.FailedPrecondition("No KV cache inputs found.");
    }

    /// <summary>Port of <c>GetPrefillRunnerSetFromModel</c>: prefill signatures by their sequence length.</summary>
    /// <summary>SortedPrefillSignatureMap: an absl::btree_map ordered by std::greater, i.e. the longest prefill first.</summary>
    public static SortedDictionary<int, string> NewPrefillSignatureMap() => new(Comparer<int>.Create((a, b) => b.CompareTo(a)));

    public static SortedDictionary<int, string> GetPrefillRunnerSetFromModel(Model model, CompiledModel compiled, string signatureNameBase,
        string inputPositionsName, IReadOnlyCollection<string>? selectedSignatures = null)
    {
        var set = NewPrefillSignatureMap();
        foreach (var sig in model.Signatures)
        {
            if (selectedSignatures is { Count: > 0 } && !selectedSignatures.Contains(sig.Key)) continue;
            if (!sig.Key.StartsWith(signatureNameBase, StringComparison.Ordinal)) continue;
            var dims = compiled.GetInputTensorType(sig.Key, inputPositionsName).Layout.Dimensions;
            set[dims.Length switch
            {
                2 => dims[1],
                1 => dims[0],
                _ => throw LiteRtLmException.FailedPrecondition("Unsupported input tokens tensor dimension."),
            }] = sig.Key;
        }
        return set;
    }

    /// <summary>Port of <c>ContextLimitReachedError</c> (a RESOURCE_EXHAUSTED status tagged as a context-limit error).</summary>
    public static LiteRtLmException ContextLimitReachedError(string message) => new ContextLimitReachedException(message);

    /// <summary>Port of <c>IsContextLimitReachedError</c>: whether <paramref name="error"/> is a
    /// <see cref="ContextLimitReachedError"/>.</summary>
    public static bool IsContextLimitReachedError(Exception? error) => error is ContextLimitReachedException;

    /// <summary>Port of <c>GetOptimizedPrefillWorkGroups</c>: how to split a prefill over the available signatures.</summary>
    public static List<(string Signature, int Length)> GetOptimizedPrefillWorkGroups(SortedDictionary<int, string> prefillRunnerSet,
        int inputLength, int? maxPrefillSequenceLength, bool useGreedyChunking)
    {
        var available = prefillRunnerSet.Where(kv => maxPrefillSequenceLength == null || kv.Key <= maxPrefillSequenceLength.Value).ToList();
        if (maxPrefillSequenceLength.HasValue && available.Count == 0)
            throw ContextLimitReachedError($"Chosen prefill work group size exceeds available state entries ({maxPrefillSequenceLength.Value}).");
        var workGroups = new List<(string, int)>();
        int remaining = maxPrefillSequenceLength ?? int.MaxValue;
        for (int it = 0; it < available.Count; it++)
        {
            if (inputLength <= 0) break;
            int cur = available[it].Key;
            if (cur > remaining) continue;
            int fullChunks = Math.Min(inputLength / cur, remaining / cur);
            int remainder = inputLength - fullChunks * cur;
            for (int i = 0; i < fullChunks; i++)
            {
                workGroups.Add((available[it].Value, cur));
                remaining -= cur;
            }
            inputLength = remainder;
            if (inputLength == 0) break;
            if (it + 1 == available.Count)
            {
                if (cur <= remaining)
                {
                    workGroups.Add((available[it].Value, inputLength));
                    remaining -= cur;
                    inputLength = 0;
                }
                break;
            }
            if (useGreedyChunking) continue;
            int next = available[it + 1].Key;
            if (next * 2 >= cur && inputLength <= next) continue;
            if (inputLength * 2 >= cur && cur <= remaining)
            {
                workGroups.Add((available[it].Value, inputLength));
                remaining -= cur;
                inputLength = 0;
                break;
            }
        }
        if (inputLength > 0)
            throw ContextLimitReachedError($"Prefill input length exceeds available state entries (remaining capacity: {maxPrefillSequenceLength ?? 0}).");
        return workGroups;
    }

    /// <summary>Port of <c>InitializeAttentionMaskBuffer</c>: every position masked.</summary>
    private static void InitializeAttentionMaskBuffer(TensorBuffer mask, bool isF16)
    {
        switch (mask.TensorType.ElementType)
        {
            case ElementType.Bool: mask.AsSpan<byte>().Clear(); break;
            case ElementType.Float32: mask.AsSpan<float>().Fill(isF16 ? -45824 : -0.7f * float.MaxValue); break;
            case ElementType.Float16: mask.AsSpan<Half>().Fill((Half)(-45824.0f)); break;
            default: throw LiteRtLmException.InvalidArgument("Unsupported attention mask data type.");
        }
    }

    /// <summary>Port of <c>InitializeAttentionMask</c>.</summary>
    public static void InitializeAttentionMask(TensorBuffer mask, bool isF16) => InitializeAttentionMaskBuffer(mask, isF16);

    /// <summary>Port of <c>FillRange</c>: positions [start, end) attend.</summary>
    private static void FillRange(TensorBuffer mask, int start, int end)
    {
        if (end <= start) return;
        switch (mask.TensorType.ElementType)
        {
            case ElementType.Bool: mask.AsSpan<byte>()[start..end].Fill(1); break;
            case ElementType.Float16: mask.AsSpan<Half>()[start..end].Fill((Half)0.0f); break;
            default: mask.AsSpan<float>()[start..end].Fill(0.0f); break;
        }
    }

    /// <summary>
    /// Port of <c>FillAttentionMaskImpl</c> (causal and bidirectional masks, with an optional sliding window).
    /// Port note: the ring-buffer local masks and the vision-bidirectional mask are not ported yet.
    /// </summary>
    public static void InitializeAndFillAttentionMask(TensorBuffer mask, bool? initIsF16, int startTimestep, int steps,
        AttentionMaskType type, int? slidingWindowSize = null)
    {
        var dims = mask.TensorType.Layout.Dimensions;
        if (dims.Length != 4) throw LiteRtLmException.InvalidArgument("Attention mask must be 4D.");
        int batch = dims[0], contextSize = dims[3];
        if (initIsF16.HasValue) InitializeAttentionMaskBuffer(mask, initIsF16.Value);
        else if (mask.TensorType.ElementType == ElementType.Bool) mask.AsSpan<byte>().Clear();
        long elements = 1;
        foreach (int d in dims) elements *= d;
        int batchOffset = (int)(elements / batch);
        if (type == AttentionMaskType.VisionBidirectional) throw LiteRtLmException.Unimplemented("Vision bidirectional attention masks are not ported yet.");
        for (int b = 0; b < batch; b++)
            for (int step = 0; step < steps; step++)
            {
                int queryStep = startTimestep + step;
                int offset = b * batchOffset + step * contextSize;
                int causalStart = slidingWindowSize.HasValue ? Math.Max(0, queryStep - slidingWindowSize.Value + 1) : 0;
                int causalEnd = queryStep + 1;
                if (type == AttentionMaskType.Bidirectional)
                {
                    causalEnd = Math.Min(contextSize, startTimestep + steps);
                    if (slidingWindowSize.HasValue) causalEnd = Math.Min(causalEnd, queryStep + slidingWindowSize.Value);
                }
                FillRange(mask, offset + causalStart, offset + causalEnd);
            }
    }

    /// <summary>Port of <c>InitializeEmbeddingLookups</c>: the text embedding lookup (with the end-of-audio and
    /// end-of-vision embeddings) from the tf_lite_embedder model and the per-layer embedding lookup from the
    /// tf_lite_per_layer_embedder model, each null when the model is absent. <paramref name="getModel"/> returns the
    /// TFLite model of a model type (e.g. "tf_lite_embedder"), or null.</summary>
    /// <remarks>Port note: external weights (GetExternalWeightResources) are not ported; the models carry their
    /// weights.</remarks>
    public static (EmbeddingLookupManager? EmbeddingLookup, EmbeddingLookupManager? PerLayerEmbeddingLookup) InitializeEmbeddingLookups(
        LiteRT.Environment env, Func<string, Model?> getModel)
    {
        var endOfMultiModal = new Dictionary<int, Model>();
        foreach (var (modelType, endToken) in new[] { ("tf_lite_end_of_audio", MultiModalSpecialTokens.AudioEnd), ("tf_lite_end_of_vision", MultiModalSpecialTokens.VisionEnd) })
            if (getModel(modelType) is { } m) endOfMultiModal[endToken] = m;
        EmbeddingLookupManager? embeddingLookup = null, perLayerEmbeddingLookup = null;
        try
        {
            if (getModel("tf_lite_embedder") is { } text)
                embeddingLookup = EmbeddingLookupManager.Create(env, text, endOfMultiModal, fullySupportsMultiModal: true);
            if (getModel("tf_lite_per_layer_embedder") is { } perLayer)
                perLayerEmbeddingLookup = EmbeddingLookupManager.Create(env, perLayer, fullySupportsMultiModal: false);
        }
        catch
        {
            embeddingLookup?.Dispose();
            throw;
        }
        return (embeddingLookup, perLayerEmbeddingLookup);
    }

    /// <summary>Port of <c>MropePositionResult</c>.</summary>
    public sealed class MropePositionResult
    {
        /// <summary>Per-token 3D logical positions, aligned with the input ids.</summary>
        public MropePosition[] Positions { get; init; } = [];
        /// <summary>The cumulative delta (running_max_pos - physical_step) after each token.</summary>
        public int[] DeltasAfterStep { get; init; } = [];
        /// <summary>The next logical RoPE position after the last token.</summary>
        public int NextRopePos { get; set; }
    }

    /// <summary>Port of <c>ComputeMropePositions</c>: 3D (T, H, W) positions for <paramref name="tokenIds"/>; contiguous runs
    /// of vision tokens (-1) consume the grid sizes in order, other tokens advance all axes by 1.</summary>
    public static MropePositionResult ComputeMropePositions(ReadOnlySpan<int> tokenIds, IReadOnlyList<Vision.VisionGridSize> visionGridSizes,
        int startPhysicalStep, int startRopePos)
    {
        var result = new MropePositionResult { Positions = new MropePosition[tokenIds.Length], DeltasAfterStep = new int[tokenIds.Length] };
        int curPos = startRopePos;
        int runningMax = startRopePos - 1;
        int gridIdx = 0;
        int i = 0;
        while (i < tokenIds.Length)
        {
            if (tokenIds[i] != Components.EmbeddingLookup.MultiModalSpecialTokens.Vision)
            {
                result.Positions[i] = new MropePosition(curPos, curPos, curPos);
                runningMax = Math.Max(runningMax, curPos);
                result.DeltasAfterStep[i] = runningMax - (startPhysicalStep + i);
                curPos++;
                i++;
                continue;
            }
            int runEnd = i;
            while (runEnd < tokenIds.Length && tokenIds[runEnd] == Components.EmbeddingLookup.MultiModalSpecialTokens.Vision) runEnd++;
            while (i < runEnd)
            {
                if (gridIdx < visionGridSizes.Count)
                {
                    int gridH = visionGridSizes[gridIdx].Height, gridW = visionGridSizes[gridIdx].Width;
                    gridIdx++;
                    if (gridH > 0 && gridW > 0)
                    {
                        ulong gridTokens = (ulong)gridH * (ulong)gridW;
                        if (gridTokens <= (ulong)(runEnd - i))
                        {
                            for (int h = 0; h < gridH; h++)
                            {
                                for (int w = 0; w < gridW; w++)
                                {
                                    var pos = new MropePosition(curPos, curPos + h, curPos + w);
                                    result.Positions[i] = pos;
                                    runningMax = Math.Max(runningMax, Math.Max(pos.T, Math.Max(pos.H, pos.W)));
                                    result.DeltasAfterStep[i] = runningMax - (startPhysicalStep + i);
                                    i++;
                                }
                            }
                            curPos += Math.Max(gridH, gridW);
                            continue;
                        }
                    }
                    // Sentinel or mismatched grid entry: 1D for the rest of this vision run.
                    while (i < runEnd)
                    {
                        result.Positions[i] = new MropePosition(curPos, curPos, curPos);
                        runningMax = Math.Max(runningMax, curPos);
                        result.DeltasAfterStep[i] = runningMax - (startPhysicalStep + i);
                        curPos++;
                        i++;
                    }
                    break;
                }
                // 1D sequential positions when grid metadata is unavailable.
                result.Positions[i] = new MropePosition(curPos, curPos, curPos);
                runningMax = Math.Max(runningMax, curPos);
                result.DeltasAfterStep[i] = runningMax - (startPhysicalStep + i);
                curPos++;
                i++;
            }
        }
        result.NextRopePos = curPos;
        return result;
    }
}

/// <summary>Upstream's <c>ContextLimitReachedError</c>: RESOURCE_EXHAUSTED, tagged as a full context window.</summary>
public sealed class ContextLimitReachedException(string message) : LiteRtLmException(StatusCode.ResourceExhausted, message);
