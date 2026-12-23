// Port of runtime/components/model_resources_streaming.{h,cc}: ModelResources filled by a streaming loader (model
// flatbuffers and external weights read from a DataStream into host memory, metadata set by the caller).
// Port notes: the weights' host storage is 64-byte aligned native memory (LITERT_HOST_MEMORY_BUFFER_ALIGNMENT), freed
// by ReleaseWeights / Dispose. The external buffer groups of a model buffer are read with the LiteRT port's schema
// reader.
using System.Runtime.InteropServices;
using Litert.Lm.Proto;
using LiteRT.LM.Util;
using Model = LiteRT.Model;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>ModelResourcesStreaming</c>.</summary>
public sealed unsafe class ModelResourcesStreaming : ModelResources
{
    /// <summary>Port of <c>LITERT_HOST_MEMORY_BUFFER_ALIGNMENT</c>.</summary>
    public const int HostMemoryBufferAlignment = 64;

    /// <summary>Port of <c>kWasmMaxHostSectionBytes</c>.</summary>
    public const ulong WasmMaxHostSectionBytes = 4UL << 30;

    private LlmMetadata? _llmMetadata;
    private EmbeddingMetadata? _embeddingMetadata;
    private ExecutorMetadata? _executorMetadata;
    // All per-model maps are keyed by the lower-case model type wire string.
    private readonly Dictionary<string, string> _backendConstraints = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _preferActivationTypes = new(StringComparer.Ordinal);
    private readonly Dictionary<string, byte[]> _modelBuffers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Model> _models = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (nint Pointer, int Size)> _weightsStorage = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Dictionary<string, ReadOnlyMemory<byte>>> _weightsInMemoryPerModel = new(StringComparer.Ordinal);

    public ModelResourcesStreaming() { }

    public ModelResourcesStreaming(LlmMetadata llmMetadata) => _llmMetadata = llmMetadata;

    public ModelResourcesStreaming(EmbeddingMetadata embeddingMetadata) => _embeddingMetadata = embeddingMetadata;

    /// <summary>Port of <c>ResolveHostMemorySectionSize</c>: the size of [begin, end) when it fits a host buffer with
    /// <paramref name="alignmentPadding"/> extra bytes (and the WebAssembly limit, if given).</summary>
    public static ulong ResolveHostMemorySectionSize(ulong beginOffset, ulong endOffset, string sectionName, ulong alignmentPadding = 0,
        ulong? wasmHostLimitBytes = null, ulong maxSize = ulong.MaxValue)
    {
        if (endOffset < beginOffset)
            throw LiteRtLmException.InvalidArgument($"Section '{sectionName}' has end_offset ({endOffset}) < begin_offset ({beginOffset}).");
        ulong length = endOffset - beginOffset;
        if (wasmHostLimitBytes is ulong limit && (alignmentPadding >= limit || length >= limit - alignmentPadding))
            throw new LiteRtLmException(StatusCode.ResourceExhausted,
                $"Section '{sectionName}' ({length} bytes) exceeds the 4 GB WebAssembly memory limit on CPU; switch to the GPU backend " +
                "or use a smaller model.");
        if (alignmentPadding > maxSize || length > maxSize - alignmentPadding)
            throw LiteRtLmException.InvalidArgument($"Section '{sectionName}' size ({length} bytes) overflows host buffer allocation.");
        return length;
    }

    /// <summary>Port of <c>ResolveHostWeightsSectionSize</c>.</summary>
    public static ulong ResolveHostWeightsSectionSize(ulong beginOffset, ulong endOffset, string sectionName, ulong? wasmHostLimitBytes = null,
        ulong maxSize = ulong.MaxValue) =>
        ResolveHostMemorySectionSize(beginOffset, endOffset, sectionName, HostMemoryBufferAlignment, wasmHostLimitBytes, maxSize);

    /// <summary>Port of <c>GetExternalBufferGroupNames</c>: the external buffer groups a serialized TFLite model declares
    /// (none if it is not a valid model).</summary>
    private static List<string> GetExternalBufferGroupNames(byte[] buffer)
    {
        var names = new List<string>();
        LiteRT.Runtime.FlatBufferModel fb;
        try
        {
            fb = LiteRT.Runtime.FlatBufferModel.VerifyAndBuildFromBuffer(buffer);
        }
        catch (Exception e) when (e is InvalidDataException or ArgumentException)
        {
            return names;
        }
        using (fb)
        {
            var model = fb.Model;
            if (!model.HasExternalBufferGroups) return names;
            var groups = model.ExternalBufferGroups;
            for (int i = 0; i < groups.Length; i++)
                if (groups[i].Name is { } name) names.Add(name);
        }
        return names;
    }

    public override bool HasTFLiteModel(LlmModelType modelType) => HasTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override bool HasTFLiteModel(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        return _models.ContainsKey(key) || (_modelBuffers.TryGetValue(key, out var b) && b.Length > 0);
    }

    public override Model GetTFLiteModel(LlmModelType modelType) => GetTFLiteModel(TfLiteModelTypeToWireString(modelType));

    public override Model GetTFLiteModel(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        if (_models.TryGetValue(key, out var cached)) return cached;
        if (!_modelBuffers.TryGetValue(key, out var buffer) || buffer.Length == 0)
            throw LiteRtLmException.NotFound($"Model buffer not found for type: {key}");
        Model model;
        try
        {
            model = CreateLiteRtModelFromBuffer(buffer);
        }
        catch (LiteRtLmException e)
        {
            throw LiteRtLmException.Internal($"Failed to create model from buffer for type: {key}: {e.Message}");
        }
        _models[key] = model;
        return model;
    }

    public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) => GetTFLiteModelBuffer(TfLiteModelTypeToWireString(modelType));

    public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        return _modelBuffers.TryGetValue(key, out var b) && b.Length > 0 ? b : throw LiteRtLmException.NotFound($"Model buffer not found for type: {key}");
    }

    public override ScopedFile GetScopedFile() => throw LiteRtLmException.Unimplemented("GetScopedFile not implemented.");

    public override (long Begin, long End) GetWeightsSectionOffset(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented("GetWeightsSectionOffset not implemented.");

    public override (long Begin, long End) GetWeightsSectionOffset(string modelTypeStr) =>
        throw LiteRtLmException.Unimplemented("GetWeightsSectionOffset not implemented.");

    public override string? GetTFLiteModelBackendConstraint(LlmModelType modelType) =>
        GetTFLiteModelBackendConstraint(TfLiteModelTypeToWireString(modelType));

    public override string? GetTFLiteModelBackendConstraint(string modelTypeStr) =>
        _backendConstraints.TryGetValue(modelTypeStr.ToLowerInvariant(), out var v) ? v : null;

    public override string? GetTFLiteModelPreferActivationType(LlmModelType modelType) =>
        GetTFLiteModelPreferActivationType(TfLiteModelTypeToWireString(modelType));

    public override string? GetTFLiteModelPreferActivationType(string modelTypeStr) =>
        _preferActivationTypes.TryGetValue(modelTypeStr.ToLowerInvariant(), out var v) ? v : null;

    public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("GetTokenizer not implemented.");

    public override LlmMetadata GetLlmMetadata() => _llmMetadata ?? throw LiteRtLmException.NotFound("LlmMetadata not set.");

    public override EmbeddingMetadata GetEmbeddingMetadata() => _embeddingMetadata ?? throw LiteRtLmException.NotFound("EmbeddingMetadata not set.");

    public override ExecutorMetadata GetExecutorMetadata() => _executorMetadata ?? throw LiteRtLmException.NotFound("ExecutorMetadata not set.");

    public override FileRegion GetTFLiteModelSectionFileRegion(LlmModelType modelType) =>
        throw LiteRtLmException.Unimplemented("GetTFLiteModelSectionFileRegion not implemented.");

    public override FileRegion GetTFLiteModelSectionFileRegion(string modelTypeStr) =>
        throw LiteRtLmException.Unimplemented("GetTFLiteModelSectionFileRegion not implemented.");

    public override IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? GetWeightInMemoryMap(LlmModelType modelType) =>
        GetWeightInMemoryMap(TfLiteModelTypeToWireString(modelType));

    public override IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? GetWeightInMemoryMap(string modelTypeStr) =>
        _weightsInMemoryPerModel.TryGetValue(modelTypeStr.ToLowerInvariant(), out var m) ? m : null;

    public void SetLlmMetadata(LlmMetadata llmMetadata) => _llmMetadata = llmMetadata.Clone();

    public void SetEmbeddingMetadata(EmbeddingMetadata embeddingMetadata) => _embeddingMetadata = embeddingMetadata;

    public void SetExecutorMetadata(ExecutorMetadata executorMetadata) => _executorMetadata = executorMetadata;

    public void SetTFLiteModelBackendConstraint(string modelTypeStr, string backendConstraint) =>
        _backendConstraints[modelTypeStr.ToLowerInvariant()] = backendConstraint;

    public void SetTFLiteModelBackendConstraint<T>(T modelType, string backendConstraint) where T : struct, Enum =>
        SetTFLiteModelBackendConstraint(TfLiteModelTypeToWireString(modelType), backendConstraint);

    public void SetTFLiteModelPreferActivationType(string modelTypeStr, string preferActivationType) =>
        _preferActivationTypes[modelTypeStr.ToLowerInvariant()] = preferActivationType;

    public void SetTFLiteModelPreferActivationType<T>(T modelType, string preferActivationType) where T : struct, Enum =>
        SetTFLiteModelPreferActivationType(TfLiteModelTypeToWireString(modelType), preferActivationType);

    /// <summary>Port of <c>SetModelBuffer</c>: the raw flatbuffer of the model type.</summary>
    public void SetModelBuffer(string modelTypeStr, byte[] buffer) => _modelBuffers[modelTypeStr.ToLowerInvariant()] = buffer;

    public void SetModelBuffer<T>(T modelType, byte[] buffer) where T : struct, Enum => SetModelBuffer(TfLiteModelTypeToWireString(modelType), buffer);

    /// <summary>Port of <c>SetWeightsFromStream</c>: reads <paramref name="size"/> bytes of <paramref name="stream"/> into
    /// 64-byte aligned host memory, mapped under "tflite_weights" for the model type and under
    /// "tflite_weights:&lt;model type&gt;" for every other model whose flatbuffer references that group.</summary>
    public void SetWeightsFromStream(string modelTypeStr, DataStream stream, ulong size)
    {
        string key = modelTypeStr.ToLowerInvariant();
        // Port note: host buffers are limited to int.MaxValue bytes (spans).
        ulong byteSize = ResolveHostWeightsSectionSize(0, size, key, maxSize: int.MaxValue);
        FreeStorage(key);
        byte* aligned = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(byteSize, 1), HostMemoryBufferAlignment);
        _weightsStorage[key] = ((nint)aligned, (int)byteSize);
        const int chunkSize = 1024 * 1024 * 16;
        ulong remaining = byteSize, offset = 0;
        while (remaining > 0)
        {
            int readSize = (int)Math.Min(remaining, chunkSize);
            stream.ReadAndDiscard(new Span<byte>(aligned + offset, readSize), offset);
            remaining -= (ulong)readSize;
            offset += (ulong)readSize;
        }
        var span = new UnmanagedMemoryManager(aligned, (int)byteSize).Memory;
        if (!_weightsInMemoryPerModel.TryGetValue(key, out var own)) _weightsInMemoryPerModel[key] = own = new(StringComparer.Ordinal);
        own[ModelWeightGroupName] = span;
        // Expose the weights to the other models that reference this model's section.
        string sharedGroupName = ModelWeightGroupName + WeightGroupModelTypeSeparator + key;
        foreach (var (modelKey, buffer) in _modelBuffers)
        {
            if (modelKey == key) continue;
            foreach (string groupName in GetExternalBufferGroupNames(buffer))
            {
                if (groupName.ToLowerInvariant() != sharedGroupName) continue;
                if (!_weightsInMemoryPerModel.TryGetValue(modelKey, out var m)) _weightsInMemoryPerModel[modelKey] = m = new(StringComparer.Ordinal);
                m[groupName] = span;
            }
        }
    }

    public void SetWeightsFromStream<T>(T modelType, DataStream stream, ulong size) where T : struct, Enum =>
        SetWeightsFromStream(TfLiteModelTypeToWireString(modelType), stream, size);

    /// <summary>Port of <c>ReleaseWeights</c>: frees the host memory of the model type's weights and drops every span
    /// over it (also those mapped for other models).</summary>
    public void ReleaseWeights(string modelTypeStr)
    {
        string key = modelTypeStr.ToLowerInvariant();
        _weightsInMemoryPerModel.Remove(key);
        string sharedGroupName = ModelWeightGroupName + WeightGroupModelTypeSeparator + key;
        foreach (var weightMap in _weightsInMemoryPerModel.Values)
            foreach (var name in weightMap.Keys.Where(k => k.ToLowerInvariant() == sharedGroupName).ToList()) weightMap.Remove(name);
        FreeStorage(key);
    }

    public void ReleaseWeights<T>(T modelType) where T : struct, Enum => ReleaseWeights(TfLiteModelTypeToWireString(modelType));

    private void FreeStorage(string key)
    {
        if (_weightsStorage.Remove(key, out var storage)) NativeMemory.AlignedFree((void*)storage.Pointer);
    }

    protected override void Dispose(bool disposing)
    {
        foreach (var m in _models.Values) m.Dispose();
        _models.Clear();
        _weightsInMemoryPerModel.Clear();
        foreach (var key in _weightsStorage.Keys.ToList()) FreeStorage(key);
    }
}
