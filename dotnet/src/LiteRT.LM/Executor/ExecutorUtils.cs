// Ports from runtime/executor/litert_compiled_model_executor_utils.{h,cc} and
// llm_litert_compiled_model_cache_utils.cc: signature detection, prefill work groups, attention masks, the model
// resources of a model file (BuildLiteRtCompiledModelResources) and the embedding lookups of a model's resources
// (InitializeEmbeddingLookups).
using System.Runtime.InteropServices;
using Litert.Lm.Proto;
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

/// <summary>Port of <c>ExternalWeightResources</c>.</summary>
public sealed class ExternalWeightResources
{
    /// <summary>The file that backs the sections (a duplicate of the resources' file); null when the model has no
    /// external weights.</summary>
    public ScopedFile? ScopedFile { get; set; }

    /// <summary>Each external buffer group name's region (offset, length) in <see cref="ScopedFile"/>.</summary>
    public Dictionary<string, ScopedWeightSection> Sections { get; } = new(StringComparer.Ordinal);

    /// <summary>The configuration of an embedding lookup over these weights (which then owns the file).</summary>
    public ExternalWeightConfig ToConfig(IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? weightInMemoryMap) =>
        new() { ExternalWeightFile = ScopedFile, ExternalWeightSections = Sections, WeightInMemoryMap = weightInMemoryMap };
}

/// <summary>The masks the executor fills (<c>RingBufferAttentionMaskMode</c>).</summary>
public enum RingBufferAttentionMaskMode { Prefill, Decode, Verify }

/// <summary>Port of <c>AttentionMaskParams</c>: the attention mask parameters of the <c>ExecutorMetadata</c>.</summary>
public sealed record AttentionMaskParams
{
    public AttentionMaskType GlobalType { get; init; } = AttentionMaskType.Causal;
    public AttentionMaskType LocalType { get; init; } = AttentionMaskType.Causal;
    public int? SlidingWindowSize { get; init; }
    /// <summary>Write a finite FP16-representable value at masked positions.</summary>
    public bool UseFp16MaskValue { get; init; }
}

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

    /// <summary>Port of <c>InitializeEmbeddingLookups</c>: the text embedding lookup (with the end-of-audio and
    /// end-of-vision embeddings) from the tf_lite_embedder model and the per-layer embedding lookup from the
    /// tf_lite_per_layer_embedder model of <paramref name="resources"/>, each with its external weights
    /// (<see cref="GetExternalWeightResources"/>, <c>GetWeightInMemoryMap</c>); null when the model is absent.</summary>
    public static (EmbeddingLookupManager? EmbeddingLookup, EmbeddingLookupManager? PerLayerEmbeddingLookup) InitializeEmbeddingLookups(
        LiteRT.Environment env, ModelResources resources)
    {
        var endOfMultiModal = new Dictionary<int, Model>();
        var endOfMultiModalExternalWeights = new Dictionary<int, ExternalWeightConfig>();
        EmbeddingLookupManager? embeddingLookup = null, perLayerEmbeddingLookup = null;
        try
        {
            foreach (var (modelType, endToken) in new[] { ("tf_lite_end_of_audio", MultiModalSpecialTokens.AudioEnd), ("tf_lite_end_of_vision", MultiModalSpecialTokens.VisionEnd) })
            {
                if (!resources.HasTFLiteModel(modelType)) continue;
                endOfMultiModal[endToken] = resources.GetTFLiteModel(modelType);
                var weights = GetExternalWeightResources(resources, modelType);
                endOfMultiModalExternalWeights[endToken] = weights.ToConfig(resources.GetWeightInMemoryMap(modelType));
            }
            if (resources.HasTFLiteModel("tf_lite_embedder"))
            {
                var text = resources.GetTFLiteModel("tf_lite_embedder");
                var weights = GetExternalWeightResources(resources, "tf_lite_embedder");
                embeddingLookup = EmbeddingLookupManager.Create(env, text, endOfMultiModal, fullySupportsMultiModal: true, signatureKey: null,
                    weights.ToConfig(resources.GetWeightInMemoryMap("tf_lite_embedder")), endOfMultiModalExternalWeights);
            }
            if (resources.HasTFLiteModel("tf_lite_per_layer_embedder"))
            {
                var perLayer = resources.GetTFLiteModel("tf_lite_per_layer_embedder");
                var weights = GetExternalWeightResources(resources, "tf_lite_per_layer_embedder");
                perLayerEmbeddingLookup = EmbeddingLookupManager.Create(env, perLayer, null, fullySupportsMultiModal: false, signatureKey: null,
                    weights.ToConfig(resources.GetWeightInMemoryMap("tf_lite_per_layer_embedder")), null);
            }
        }
        catch
        {
            embeddingLookup?.Dispose();
            throw;
        }
        finally
        {
            // Files of lookups that were not created (each lookup closes its own once compiled).
            if (embeddingLookup is null)
                foreach (var w in endOfMultiModalExternalWeights.Values) w.ExternalWeightFile?.Dispose();
        }
        return (embeddingLookup, perLayerEmbeddingLookup);
    }

    // ---------------------------------------------------------------- external weights

    /// <summary>Port of <c>GetExternalBufferGroupNames</c>: the names of the external buffer groups a serialized TFLite
    /// model declares, in declaration order (empty names skipped).</summary>
    public static unsafe List<string> GetExternalBufferGroupNames(ReadOnlySpan<byte> modelBuffer)
    {
        var names = new List<string>();
        // Port note: upstream reads the root table unverified; the port only guards against buffers too short to hold one.
        if (modelBuffer.Length < 8) return names;
        fixed (byte* p = modelBuffer)
        {
            var model = LiteRT.Schema.FlatBuffers.FlatBufferRoot.GetRoot<LiteRT.Schema.Tflite.Model>(p, modelBuffer.Length);
            if (!model.HasExternalBufferGroups) return names;
            var groups = model.ExternalBufferGroups;
            for (int i = 0; i < groups.Length; i++)
                if (groups[i].Name is { Length: > 0 } name) names.Add(name);
        }
        return names;
    }

    /// <summary>Port of <c>GetExternalWeightResources</c>: the external weights of the model type wire string
    /// <paramref name="modelTypeStr"/>. Each external buffer group the serialized model declares maps to a TFLiteWeights
    /// section: <c>"tflite_weights"</c> to the model's own, <c>"tflite_weights:&lt;model_type&gt;"</c> to that model's.
    /// An empty result means the model has embedded weights or its resource format has no weight sections.</summary>
    public static ExternalWeightResources GetExternalWeightResources(ModelResources resources, string modelTypeStr)
    {
        var externalWeights = new ExternalWeightResources();
        List<string> groupNames;
        try
        {
            groupNames = GetExternalBufferGroupNames(resources.GetTFLiteModelBuffer(modelTypeStr).Span);
        }
        catch (LiteRtLmException e) when (e.Code is StatusCode.NotFound or StatusCode.Unimplemented)
        {
            groupNames = [ModelResources.ModelWeightGroupName];
        }
        foreach (string groupName in groupNames)
        {
            (long Begin, long End) sectionOffset;
            try
            {
                if (groupName == ModelResources.ModelWeightGroupName)
                    sectionOffset = resources.GetWeightsSectionOffset(modelTypeStr);
                else if (groupName.StartsWith(ModelResources.ModelWeightGroupName + ModelResources.WeightGroupModelTypeSeparator, StringComparison.Ordinal))
                    sectionOffset = resources.GetWeightsSectionOffset(
                        groupName[(ModelResources.ModelWeightGroupName.Length + ModelResources.WeightGroupModelTypeSeparator.Length)..]);
                else
                {
                    // Port note: ABSL_LOG(WARNING) is a trace warning here (the port has no logging library).
                    System.Diagnostics.Trace.TraceWarning($"Model {modelTypeStr} references unsupported external buffer group '{groupName}'.");
                    continue;
                }
            }
            catch (LiteRtLmException e) when (e.Code is StatusCode.NotFound or StatusCode.Unimplemented)
            {
                if (groupName != ModelResources.ModelWeightGroupName)
                    System.Diagnostics.Trace.TraceWarning($"Model {modelTypeStr} references external buffer group '{groupName}' but the model " +
                        "container has no matching TFLiteWeights section.");
                continue;
            }
            if (sectionOffset.End <= sectionOffset.Begin)
                throw LiteRtLmException.InvalidArgument($"Model {modelTypeStr} has an empty or invalid TFLiteWeights section for external buffer " +
                    $"group '{groupName}': [{sectionOffset.Begin}, {sectionOffset.End}).");
            externalWeights.Sections[groupName] = new ScopedWeightSection((ulong)sectionOffset.Begin, (ulong)(sectionOffset.End - sectionOffset.Begin));
        }
        if (externalWeights.Sections.Count == 0) return externalWeights;
        var scopedFile = LiteRtStatusMacros.Propagate(resources.GetScopedFile);
        externalWeights.ScopedFile = LiteRtStatusMacros.Propagate(scopedFile.Duplicate);
        return externalWeights;
    }

    /// <summary>The capability-scoped overload.</summary>
    public static ExternalWeightResources GetExternalWeightResources<T>(ModelResources resources, T modelType) where T : struct, Enum =>
        GetExternalWeightResources(resources, ModelResources.TfLiteModelTypeToWireString(modelType));

    /// <summary>Port of <c>SetExternalWeightOptions</c>: adds the in-memory weights and the external weight sections of
    /// the model type to <paramref name="compilationOptions"/>.</summary>
    /// <returns>The file that backs the sections (null without any): the caller keeps it open until the model is
    /// compiled (port note: upstream moves it into the options).</returns>
    public static ScopedFile? SetExternalWeightOptions(ModelResources resources, string modelTypeStr, Options compilationOptions)
    {
        if (resources.GetWeightInMemoryMap(modelTypeStr) is { } weightMap) compilationOptions.SetWeightInMemoryMap(weightMap);
        var externalWeights = GetExternalWeightResources(resources, modelTypeStr);
        if (externalWeights.ScopedFile is null) return null;
        foreach (var (groupName, section) in externalWeights.Sections)
            System.Diagnostics.Trace.WriteLine($"External weights for model type {modelTypeStr}, group {groupName}: offset {section.Offset}, length {section.Length}");
        try
        {
            compilationOptions.SetExternalWeightScopedFile(externalWeights.ScopedFile.Handle, externalWeights.Sections);
        }
        catch (LiteRtException e)
        {
            externalWeights.ScopedFile.Dispose();
            throw LiteRtLmException.Internal(e.Message);
        }
        return externalWeights.ScopedFile;
    }

    /// <summary>The capability-scoped overload.</summary>
    public static ScopedFile? SetExternalWeightOptions<T>(ModelResources resources, T modelType, Options compilationOptions) where T : struct, Enum =>
        SetExternalWeightOptions(resources, ModelResources.TfLiteModelTypeToWireString(modelType), compilationOptions);

    /// <summary>Port of <c>SetCpuOptions</c>: the thread count, and the XNNPACK delegate's default flags plus
    /// DYNAMIC_FULLY_CONNECTED and ENABLE_LATEST_OPERATORS (a float FULLY_CONNECTED with runtime weights runs on XNNPACK).</summary>
    public static void SetCpuOptions(CpuOptions cpuOptions, int numThreads)
    {
        cpuOptions.NumThreads = numThreads;
        cpuOptions.SetXNNPackFlags((uint)(LiteRT.Runtime.XnnPackFlags.Default | LiteRT.Runtime.XnnPackFlags.DynamicFullyConnected |
                                          LiteRT.Runtime.XnnPackFlags.EnableLatestOperators));
    }

    /// <summary>Compiles the model of <paramref name="modelTypeStr"/> with its external weights from
    /// <paramref name="resources"/> (SetExternalWeightOptions, then CompiledModel::Create); without resources, as is.</summary>
    internal static CompiledModel CompileWithExternalWeights(LiteRT.Environment env, Model model, Options options, ModelResources? resources,
        string modelTypeStr)
    {
        using var file = resources is null ? null : SetExternalWeightOptions(resources, modelTypeStr, options);
        return CompiledModel.Create(env, model, options);
    }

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

    /// <summary>Port of <c>FillRange</c>: elements [start, end) of the mask attend (true for bool, 0 for float).</summary>
    private static void FillRange(ElementType type, Span<byte> mask, int start, int end)
    {
        if (end <= start) return;
        switch (type)
        {
            case ElementType.Bool: mask[start..end].Fill(1); break;
            case ElementType.Float16: MemoryMarshal.Cast<byte, Half>(mask)[start..end].Fill((Half)0.0f); break;
            default: MemoryMarshal.Cast<byte, float>(mask)[start..end].Fill(0.0f); break;
        }
    }

    /// <summary>
    /// Port of <c>FillRingBufferPrefillAttentionMask</c>: the [batch, 1, chunk_len, ring_buffer_size + chunk_len] mask
    /// of a prefill chunk over a ring-buffer KV cache. Cache columns attend when they hold an already written key inside
    /// the sliding window; chunk columns follow the mask type (vision tokens attend bidirectionally to contiguous vision
    /// tokens within the window).
    /// </summary>
    private static void FillRingBufferPrefillAttentionMask(ElementType elemType, Span<byte> mask, int batchSize, int batchOffset, int contextSize,
        int startTimestep, int steps, int ringBufferSize, int slidingWindowSize, AttentionMaskType attentionMaskType, int[]? tokenIds)
    {
        int windowSize = slidingWindowSize;
        for (int batchIdx = 0; batchIdx < batchSize; ++batchIdx)
            for (int stepIdx = 0; stepIdx < steps; ++stepIdx)
            {
                int queryStep = startTimestep + stepIdx;
                int offset = batchIdx * batchOffset + stepIdx * contextSize;
                // Left mask: cache columns [0, ring_buffer_size - 1].
                if (startTimestep > 0)
                {
                    int lastCachedStep = startTimestep - 1;
                    int currentCacheCol = ((lastCachedStep % ringBufferSize) + ringBufferSize) % ringBufferSize;
                    for (int col = 0; col < ringBufferSize; ++col)
                    {
                        int rawDiff = currentCacheCol - col;
                        int wrappedDiff = rawDiff >= 0 ? rawDiff : rawDiff + ringBufferSize;
                        int colStep = lastCachedStep - wrappedDiff;
                        bool isValidCachedCol = colStep >= 0 && colStep < startTimestep;
                        bool isCausal = colStep <= queryStep;
                        bool isWithinWindow = colStep >= queryStep - windowSize + 1;
                        if (isValidCachedCol && isCausal && isWithinWindow) FillRange(elemType, mask, offset + col, offset + col + 1);
                    }
                }
                // Right mask: the chunk's columns [ring_buffer_size, ring_buffer_size + steps - 1].
                if (attentionMaskType == AttentionMaskType.VisionBidirectional && tokenIds is not null && queryStep < tokenIds.Length &&
                    tokenIds[queryStep] == MultiModalSpecialTokens.Vision)
                {
                    int startChunkIdx = Math.Max(0, stepIdx - windowSize + 1);
                    int endTokenIdx = Math.Min(tokenIds.Length, queryStep + windowSize);
                    int firstFutureNonVisionToken = FirstNonVision(tokenIds, queryStep, endTokenIdx);
                    int endChunkIdx = Math.Min(steps, firstFutureNonVisionToken - startTimestep);
                    if (endChunkIdx > startChunkIdx)
                        FillRange(elemType, mask, offset + ringBufferSize + startChunkIdx, offset + ringBufferSize + endChunkIdx);
                }
                else
                {
                    for (int chunkKeyIdx = 0; chunkKeyIdx < steps; ++chunkKeyIdx)
                    {
                        bool isCausal = chunkKeyIdx <= stepIdx;
                        if (attentionMaskType == AttentionMaskType.Bidirectional) isCausal = true;
                        bool isWithinWindow = chunkKeyIdx >= stepIdx - windowSize + 1 && chunkKeyIdx <= stepIdx + windowSize - 1;
                        if (isCausal && isWithinWindow)
                            FillRange(elemType, mask, offset + ringBufferSize + chunkKeyIdx, offset + ringBufferSize + chunkKeyIdx + 1);
                    }
                }
            }
    }

    /// <summary>
    /// Port of <c>FillRingBufferDecodeAttentionMask</c>: the [batch, 1, steps, ring_buffer_size] decode / verifier mask.
    /// A query attends to the cache slots within the sliding window that are written (distance &lt;= query step) and
    /// not overwritten by the later steps of the run (distance &lt;= ring_buffer_size - steps).
    /// </summary>
    private static void FillRingBufferDecodeAttentionMask(ElementType elemType, Span<byte> mask, int batchSize, int batchOffset, int ringBufferSize,
        int startTimestep, int steps, int slidingWindowSize)
    {
        int windowSize = slidingWindowSize;
        for (int batchIdx = 0; batchIdx < batchSize; ++batchIdx)
            for (int stepIdx = 0; stepIdx < steps; ++stepIdx)
            {
                int queryStep = startTimestep + stepIdx;
                int offset = batchIdx * batchOffset + stepIdx * ringBufferSize;
                for (int col = 0; col < ringBufferSize; ++col)
                {
                    int diff = queryStep - col;
                    int distance = ((diff % ringBufferSize) + ringBufferSize) % ringBufferSize;
                    if (distance <= windowSize - 1 && distance <= queryStep && distance <= ringBufferSize - steps)
                        FillRange(elemType, mask, offset + col, offset + col + 1);
                }
            }
    }

    /// <summary>std::find_if over [begin, end) for the first non-vision token; end when there is none.</summary>
    private static int FirstNonVision(int[] tokenIds, int begin, int end)
    {
        for (int i = begin; i < end; i++)
            if (tokenIds[i] != MultiModalSpecialTokens.Vision) return i;
        return end;
    }

    /// <summary>Port of <c>GetAttentionMaskParams</c>: the global / local mask types and the sliding window size of the
    /// executor metadata; causal masks without metadata, and a local type that defaults to the global one.</summary>
    public static AttentionMaskParams GetAttentionMaskParams(ExecutorMetadata? executorMetadata)
    {
        var p = new AttentionMaskParams();
        if (executorMetadata is { LlmExecutorMetadata.AttentionMaskSettings: { } maskSettings })
        {
            if (maskSettings.HasAttentionMaskType && maskSettings.AttentionMaskType != AttentionMaskType.Unspecified)
                p = p with { GlobalType = maskSettings.AttentionMaskType };
            p = maskSettings.HasLocalAttentionMaskType && maskSettings.LocalAttentionMaskType != AttentionMaskType.Unspecified
                ? p with { LocalType = maskSettings.LocalAttentionMaskType }
                : p with { LocalType = p.GlobalType };
            if (maskSettings.HasSlidingWindowSize) p = p with { SlidingWindowSize = maskSettings.SlidingWindowSize };
        }
        return p;
    }

    /// <summary>Port of <c>IsPrunedBoolHostMask</c>: a boolean mask that fell back to host memory.</summary>
    private static bool IsPrunedBoolHostMask(TensorBuffer? buffer) =>
        buffer is not null && buffer.TensorType.ElementType == ElementType.Bool && buffer.BufferType == TensorBufferType.HostMemory;

    private static bool IsBidirectionalMaskType(AttentionMaskType type) =>
        type is AttentionMaskType.Bidirectional or AttentionMaskType.VisionBidirectional;

    /// <summary>Port of <c>ShouldSkipGlobalCausalAttentionMask</c>: whether the host-side masks can be left alone because
    /// the GPU graph computes causal masking from the param tensor (pruned boolean masks on host memory).</summary>
    public static bool ShouldSkipGlobalCausalAttentionMask(Backend backend, bool gpuOptimizedSingleBufferCache, ModelSignatures signatures,
        AttentionMaskParams attnParams, TensorBuffer? attnMaskBuffer = null, TensorBuffer? attnMaskLocalBuffer = null)
    {
        if (backend != Backend.Gpu || !gpuOptimizedSingleBufferCache || signatures.InputAttnMask is null || signatures.InputInt32Param is null ||
            IsBidirectionalMaskType(attnParams.GlobalType))
            return false;
        if (!IsPrunedBoolHostMask(attnMaskBuffer)) return false;
        if (signatures.InputAttnMaskLocal is not null)
            return !IsBidirectionalMaskType(attnParams.LocalType) && IsPrunedBoolHostMask(attnMaskLocalBuffer);
        return true;
    }

    /// <summary>
    /// Port of <c>FillAttentionMaskImpl</c>: causal, bidirectional and vision-bidirectional masks with an optional sliding
    /// window, and the ring-buffer local masks (<paramref name="mode"/>) of models with a sliding-window KV cache. The
    /// mask is [batch, seq_len, 1, max_kv_len] ([batch, 1, chunk_len, kv_len] for ring-buffer masks).
    /// <paramref name="tokenIds"/> are the token ids of the full context (vision-bidirectional masks).
    /// </summary>
    private static void FillAttentionMaskImpl(TensorBuffer mask, bool? initIsF16, int startTimestep, int steps, AttentionMaskType attentionMaskType,
        int[]? tokenIds, int? slidingWindowSize, RingBufferAttentionMaskMode? mode)
    {
        var dims = mask.TensorType.Layout.Dimensions;
        if (dims.Length != 4) throw LiteRtLmException.InvalidArgument("Attention mask must be 4D.");
        int batchSize = dims[0], contextSize = dims[3];
        var elemType = mask.TensorType.ElementType;
        if (initIsF16.HasValue) InitializeAttentionMaskBuffer(mask, initIsF16.Value);
        long maskSize = mask.PackedSize;
        int batchOffset = (int)(maskSize / batchSize);
        var raw = mask.AsBytes();
        switch (elemType)
        {
            case ElementType.Bool:
                if (!initIsF16.HasValue) raw.Clear();
                break;
            case ElementType.Float32: batchOffset /= sizeof(float); break;
            case ElementType.Float16: batchOffset /= 2; break;
            default: throw LiteRtLmException.InvalidArgument("Unsupported attention mask data type.");
        }
        int chunkLen = dims[2];
        int ringBufferSize = contextSize - chunkLen;
        if (slidingWindowSize is int window && mode is { } m && dims[1] == 1)
        {
            if (m == RingBufferAttentionMaskMode.Prefill && dims[2] > 1 && ringBufferSize > 0 && ringBufferSize >= window)
            {
                FillRingBufferPrefillAttentionMask(elemType, raw, batchSize, batchOffset, contextSize, startTimestep, steps, ringBufferSize, window,
                    attentionMaskType, tokenIds);
                return;
            }
            if (m == RingBufferAttentionMaskMode.Decode && dims[2] == 1 && contextSize >= window)
            {
                FillRingBufferDecodeAttentionMask(elemType, raw, batchSize, batchOffset, contextSize, startTimestep, steps, window);
                return;
            }
            if (m == RingBufferAttentionMaskMode.Verify && contextSize >= window)
            {
                FillRingBufferDecodeAttentionMask(elemType, raw, batchSize, batchOffset, contextSize, startTimestep, steps, window);
                return;
            }
        }
        if (attentionMaskType == AttentionMaskType.VisionBidirectional && tokenIds is null)
            throw LiteRtLmException.InvalidArgument("Empty token ids with vision bidirectional attention mask type is not allowed.");
        for (int b = 0; b < batchSize; b++)
            for (int step = 0; step < steps; step++)
            {
                int queryStep = startTimestep + step;
                int offset = b * batchOffset + step * contextSize;
                if (attentionMaskType == AttentionMaskType.VisionBidirectional && queryStep < tokenIds!.Length &&
                    tokenIds[queryStep] == MultiModalSpecialTokens.Vision)
                {
                    int startK = slidingWindowSize is int w0 ? Math.Max(0, queryStep - w0 + 1) : 0;
                    int endK = tokenIds.Length;
                    if (slidingWindowSize is int w1) endK = Math.Min(endK, queryStep + w1 + 1);
                    // Image tokens attend to all past tokens, but not to future non-vision tokens.
                    int firstFutureNonVisionToken = FirstNonVision(tokenIds, queryStep, endK);
                    FillRange(elemType, raw, offset + startK, offset + firstFutureNonVisionToken);
                }
                else
                {
                    int causalStart = slidingWindowSize.HasValue ? Math.Max(0, queryStep - slidingWindowSize.Value + 1) : 0;
                    int causalEnd = queryStep + 1;
                    if (attentionMaskType == AttentionMaskType.Bidirectional)
                    {
                        causalEnd = Math.Min(contextSize, startTimestep + steps);
                        if (slidingWindowSize.HasValue) causalEnd = Math.Min(causalEnd, queryStep + slidingWindowSize.Value);
                    }
                    FillRange(elemType, raw, offset + causalStart, offset + causalEnd);
                }
            }
    }

    /// <summary>Port of <c>FillAttentionMask</c>: fills the mask over what it holds (a bool mask is cleared first).</summary>
    public static void FillAttentionMask(TensorBuffer mask, int startTimestep, int steps, AttentionMaskType attentionMaskType,
        int[]? tokenIds = null, int? slidingWindowSize = null, RingBufferAttentionMaskMode? mode = null) =>
        FillAttentionMaskImpl(mask, null, startTimestep, steps, attentionMaskType, tokenIds, slidingWindowSize, mode);

    /// <summary>Port of <c>InitializeAndFillAttentionMask</c>: masks every position (the FP16 floor for a float mask when
    /// <paramref name="isF16"/>), then fills the mask.</summary>
    public static void InitializeAndFillAttentionMask(TensorBuffer mask, bool isF16, int startTimestep, int steps, AttentionMaskType attentionMaskType,
        int[]? tokenIds = null, int? slidingWindowSize = null, RingBufferAttentionMaskMode? mode = null) =>
        FillAttentionMaskImpl(mask, isF16, startTimestep, steps, attentionMaskType, tokenIds, slidingWindowSize, mode);

    /// <summary>Port of <c>InitializeEmbeddingLookups</c>: the text embedding lookup (with the end-of-audio and
    /// end-of-vision embeddings) from the tf_lite_embedder model and the per-layer embedding lookup from the
    /// tf_lite_per_layer_embedder model, each null when the model is absent. <paramref name="getModel"/> returns the
    /// TFLite model of a model type (e.g. "tf_lite_embedder"), or null.</summary>
    /// <remarks>Port addition: without model resources there are no TFLiteWeights sections, so the models' external
    /// weights resolve only from files next to them (see the <see cref="ModelResources"/> overload).</remarks>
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
