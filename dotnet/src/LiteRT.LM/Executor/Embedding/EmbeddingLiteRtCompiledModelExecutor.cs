// Port of runtime/executor/embedding_litert_compiled_model_executor.{h,cc}: the two-stage embedding pipeline. The
// embedder (EmbeddingLookupManager) maps token ids and multimodal soft tokens to sequence embeddings, and the text
// encoder (a LiteRT CompiledModel) turns them into one embedding vector, picking the signature with the smallest
// sequence length that fits the input; batched (B > 1) signatures run several text-only inputs at once.
// Port notes:
// - CPU only (like the rest of the port); the GPU / NPU options, weight caches and streamed weight
//   uploads are not ported. The selected signatures restrict which signatures get buffers (the C# CompiledModel
//   prepares its signatures lazily), so compiling cannot fail on a batched signature and there is no retry without
//   them.
// - The cancellable ComputeEmbeddingFromInputEmbeddings checks its callback before and after the text encoder run:
//   the C# interpreter has no per-op cancellation hook (CancellationLatch).
// - The compiled model metrics (CollectCompiledModelMetrics) are not collected.
using System.Diagnostics;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Util;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Executor.Embedding;

/// <summary>Port of <c>CompiledTextEncoderInfo</c>.</summary>
public sealed class CompiledTextEncoderInfo : IDisposable
{
    /// <summary>Releases the compiled model and its buffers (port addition: upstream's members free themselves).</summary>
    public void Dispose()
    {
        foreach (var buffers in InputBuffersCache.Values.Concat(OutputBuffersCache.Values))
            foreach (var b in buffers) b.Dispose();
        InputBuffersCache.Clear();
        OutputBuffersCache.Clear();
        CompiledModel.Dispose();
    }

    public required CompiledModel CompiledModel { get; init; }
    public required Model Model { get; init; }
    public required int[] ExpectedInputDimension { get; init; }
    public required int EmbeddingDimension { get; init; }
    public required SortedList<int, int> EncoderSignatures { get; init; }
    public required SortedList<int, SortedList<int, int>> BatchedEncoderSignatures { get; init; }
    public Dictionary<int, TensorBuffer[]> InputBuffersCache { get; init; } = new();
    public Dictionary<int, TensorBuffer[]> OutputBuffersCache { get; init; } = new();
}

/// <summary>Port of <c>TextEncoderVariant</c>.</summary>
public readonly record struct TextEncoderVariant(int BatchSize, int SequenceLength);

/// <summary>Port of <c>EmbeddingLiteRtCompiledModelExecutor</c>.</summary>
public sealed class EmbeddingLiteRtCompiledModelExecutor : EmbeddingExecutorBase
{
    private const string EmbedderLookupLatency = "Embedder lookup";
    private const string MaskPreparationLatency = "Mask preparation";
    private const string PerLayerEmbedderLookupLatency = "Per-layer embedder lookup";
    private const string TextEncoderInferenceLatency = "Text encoder inference";
    private const string OutputCopyLatency = "Output copy";
    private const string EmbeddingNumTokensMetric = "(e2e) Embedding num tokens";
    private const string EmbeddingNumPaddedTokensMetric = "(e2e) Embedding num padded tokens";
    private const string EmbeddingE2eTokensPerSecondMetric = "(e2e) Embedding tokens per second";
    private const string EmbeddingE2ePaddedTokensPerSecondMetric = "(e2e) Embedding tokens per second (padded)";
    private const string EmbeddingEncoderStackTokensPerSecondMetric = "(EncoderStackOnly) Embedding tokens per second";
    private const string EmbeddingEncoderStackPaddedTokensPerSecondMetric = "(EncoderStackOnly) Embedding tokens per second (padded)";

    /// <summary>Port of <c>kEmbeddingModuleName</c>.</summary>
    public const string EmbeddingModuleName = "Embedding";

    private readonly EmbeddingExecutorSettings _settings;
    private readonly LiteRT.Environment _env;
    private readonly ModelResources? _resources;
    private readonly EmbeddingLookupManager? _embeddingLookup;
    private readonly EmbeddingLookupManager? _perLayerEmbeddingLookup;
    private readonly CompiledModel _compiledModel;
    private readonly Model _model;
    private Func<Options?>? _runOptionsFactory;
    private readonly int[] _expectedInputDimension;
    private readonly int _embeddingDimension;
    private readonly SortedList<int, int> _encoderSignatures;
    private readonly SortedList<int, SortedList<int, int>> _batchedEncoderSignatures;
    private readonly Dictionary<int, TensorBuffer[]> _inputBuffersCache;
    private readonly Dictionary<int, TensorBuffer[]> _outputBuffersCache;
    private ExecutorStats? _latencyStats;

    private EmbeddingLiteRtCompiledModelExecutor(EmbeddingExecutorSettings settings, LiteRT.Environment env, ModelResources? resources,
        EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, CompiledTextEncoderInfo info)
    {
        _settings = settings;
        _env = env;
        _resources = resources;
        _embeddingLookup = embeddingLookup;
        _perLayerEmbeddingLookup = perLayerEmbeddingLookup;
        _compiledModel = info.CompiledModel;
        _model = info.Model;
        _expectedInputDimension = info.ExpectedInputDimension;
        _embeddingDimension = info.EmbeddingDimension;
        _encoderSignatures = info.EncoderSignatures;
        _batchedEncoderSignatures = info.BatchedEncoderSignatures;
        _inputBuffersCache = info.InputBuffersCache;
        _outputBuffersCache = info.OutputBuffersCache;
        ExecutorBackendName = ExecutorSettingsUtil.GetBackendString(settings.Backend);
    }

    /// <summary>Port of <c>CompileTextEncoder</c>: compiles the text encoder of <paramref name="resources"/> and creates
    /// the buffers of its selected signatures. The external weights not in host memory are uploaded from
    /// <paramref name="weightsStream"/> while the model compiles (StreamedWeightsUploader, which drops the stream after
    /// the compilation; it uploads nothing off the Web).</summary>
    public static CompiledTextEncoderInfo CompileTextEncoder(EmbeddingExecutorSettings settings, LiteRT.Environment env, ModelResources resources,
        DataStream? weightsStream = null)
    {
        // The uploader must outlive the compilation; disposing it drops the stream, which discards what was not read.
        using var weightsUploader = weightsStream is null ? null : new StreamedWeightsUploader(weightsStream);
        var textEncoderModel = resources.GetTFLiteModel(EmbeddingModelType.TfLiteTextEncoder);
        if (settings.Backend != Backend.Cpu)
            throw LiteRtLmException.InvalidArgument($"Unsupported backend: {ExecutorSettingsUtil.GetBackendString(settings.Backend)}");
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        options.Cpu.NumThreads = settings.NumThreads;
        if (settings.ExactRequantization is bool exact) options.Cpu.ExactRequantization = exact;
        weightsUploader?.SetOnOptions(options);
        // Port note: compiled before the signature maps are read, which take the shape signatures from it (see
        // EmbeddingExecutorUtils.GetTextEncoderSignatureMaps).
        var compiled = ExecutorUtils.CompileWithExternalWeights(env, textEncoderModel, options, resources,
            ModelResources.TfLiteModelTypeToWireString(EmbeddingModelType.TfLiteTextEncoder));
        var inputs = new Dictionary<int, TensorBuffer[]>();
        var outputs = new Dictionary<int, TensorBuffer[]>();
        try
        {
            var signatureMaps = EmbeddingExecutorUtils.GetTextEncoderSignatureMaps(textEncoderModel, settings.SelectedSignatures, compiled);
            // The buffers of every loaded encoder signature.
            var signatureIndices = signatureMaps.Single.Values.Concat(signatureMaps.Batched.Values.SelectMany(s => s.Values));
            foreach (int signatureIndex in signatureIndices)
            {
                inputs[signatureIndex] = compiled.CreateInputBuffers(signatureIndex);
                outputs[signatureIndex] = compiled.CreateOutputBuffers(signatureIndex);
            }
            int defaultSignatureIndex = signatureMaps.Single.Values[0];
            // Port note: the shape signature (-1 for a dynamic dimension), which upstream's Model::GetInputTensorType reports.
            var defaultSignature = textEncoderModel.GetSignature(defaultSignatureIndex);
            int[] expectedInputDimension = DynamicShapes.GetInputShapeSignature(compiled, defaultSignature.Key, defaultSignature.InputNames[0]);
            var outputDims = textEncoderModel.GetOutputTensorType(defaultSignatureIndex, 0).Layout.Dimensions;
            if (outputDims.Length == 0) throw LiteRtLmException.Internal("Output dimensions cannot be empty.");
            return new CompiledTextEncoderInfo
            {
                CompiledModel = compiled,
                Model = textEncoderModel,
                ExpectedInputDimension = expectedInputDimension,
                EmbeddingDimension = outputDims[^1],
                EncoderSignatures = signatureMaps.Single,
                BatchedEncoderSignatures = signatureMaps.Batched,
                InputBuffersCache = inputs,
                OutputBuffersCache = outputs,
            };
        }
        catch
        {
            DisposeBuffers(inputs);
            DisposeBuffers(outputs);
            compiled.Dispose();
            throw;
        }
    }

    private static void DisposeBuffers(Dictionary<int, TensorBuffer[]> cache)
    {
        foreach (var buffers in cache.Values)
            foreach (var b in buffers) b.Dispose();
        cache.Clear();
    }

    /// <summary>Port of <c>Create(settings, env, resources)</c>: the embedding lookups of the resources (optional: without
    /// an embedder, only <see cref="ComputeEmbeddingFromInputEmbeddings(ReadOnlySpan{float})"/> works) and the text
    /// encoder. The executor does not own <paramref name="resources"/>.</summary>
    public static EmbeddingLiteRtCompiledModelExecutor Create(EmbeddingExecutorSettings settings, LiteRT.Environment env, ModelResources? resources)
    {
        if (resources is null) throw LiteRtLmException.Internal("ModelResources is null.");
        var (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(env, resources);
        CompiledTextEncoderInfo info;
        try
        {
            info = CompileTextEncoder(settings, env, resources);
        }
        catch
        {
            embeddingLookup?.Dispose();
            perLayerEmbeddingLookup?.Dispose();
            throw;
        }
        return Create(settings, env, resources, embeddingLookup, perLayerEmbeddingLookup, info);
    }

    /// <summary>Port of <c>Create(settings, env, resources, embedding_lookup, per_layer_embedding_lookup,
    /// compiled_text_encoder_info)</c>: drops the batched signatures the executor cannot run.</summary>
    public static EmbeddingLiteRtCompiledModelExecutor Create(EmbeddingExecutorSettings settings, LiteRT.Environment env, ModelResources? resources,
        EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, CompiledTextEncoderInfo info)
    {
        if (info.CompiledModel is null) throw LiteRtLmException.Internal("The compiled text encoder is null.");
        (TensorBuffer[] Inputs, TensorBuffer[] Outputs) GetBuffers(int signatureIndex)
        {
            if (!info.InputBuffersCache.TryGetValue(signatureIndex, out var ins))
                info.InputBuffersCache[signatureIndex] = ins = info.CompiledModel.CreateInputBuffers(signatureIndex);
            if (!info.OutputBuffersCache.TryGetValue(signatureIndex, out var outs))
                info.OutputBuffersCache[signatureIndex] = outs = info.CompiledModel.CreateOutputBuffers(signatureIndex);
            return (ins, outs);
        }

        if (info.BatchedEncoderSignatures.Count > 0 && info.EncoderSignatures.Count > 0)
        {
            long embeddingFloatsPerToken = 0;
            if (embeddingLookup is not null) embeddingFloatsPerToken = embeddingLookup.TextEmbeddingLookup.FloatsPerToken;
            else if (info.ExpectedInputDimension is { Length: > 0 } dims && dims[^1] > 0) embeddingFloatsPerToken = dims[^1];
            long? perLayerFloatsPerToken = perLayerEmbeddingLookup?.TextEmbeddingLookup.FloatsPerToken;
            foreach (var (batchSize, signatures) in info.BatchedEncoderSignatures)
            {
                foreach (var (sequenceLength, signatureIndex) in signatures.ToList())
                {
                    // The batch size 1 signature that the same inputs would otherwise run on.
                    int single = EmbeddingExecutorUtils.LowerBound(info.EncoderSignatures, sequenceLength);
                    if (single == info.EncoderSignatures.Count) single--;
                    try
                    {
                        var singleOutputs = GetBuffers(info.EncoderSignatures.Values[single]).Outputs;
                        if (singleOutputs.Length == 0) throw LiteRtLmException.Internal("The batch size 1 signature has no output.");
                        long singleOutputElements = EmbeddingExecutorUtils.GetFloat32Elements(singleOutputs[0], "output");
                        var (batchedInputs, batchedOutputs) = GetBuffers(signatureIndex);
                        EmbeddingExecutorUtils.ValidateBatchedSignature(
                            EmbeddingExecutorUtils.GetEncoderInputIndices(info.Model.GetSignature(signatureIndex).InputNames), batchedInputs,
                            batchedOutputs, batchSize, sequenceLength, embeddingFloatsPerToken, perLayerFloatsPerToken, singleOutputElements);
                    }
                    catch (LiteRtLmException)
                    {
                        // "Not using the batched text encoder signature ..." (upstream logs a warning).
                        if (info.InputBuffersCache.Remove(signatureIndex, out var ins)) foreach (var b in ins) b.Dispose();
                        if (info.OutputBuffersCache.Remove(signatureIndex, out var outs)) foreach (var b in outs) b.Dispose();
                        signatures.Remove(sequenceLength);
                    }
                }
            }
        }
        foreach (int batchSize in info.BatchedEncoderSignatures.Where(e => e.Value.Count == 0).Select(e => e.Key).ToList())
            info.BatchedEncoderSignatures.Remove(batchSize);
        return new EmbeddingLiteRtCompiledModelExecutor(settings, env, resources, embeddingLookup, perLayerEmbeddingLookup, info);
    }

    /// <summary>Port of <c>Create(settings, env)</c>: the model resources of the settings' model assets (owned by the
    /// executor).</summary>
    public static EmbeddingLiteRtCompiledModelExecutor Create(EmbeddingExecutorSettings settings, LiteRT.Environment env)
    {
        var resources = ExecutorUtils.BuildLiteRtCompiledModelResources(settings.ModelAssets);
        try
        {
            var executor = Create(settings, env, resources);
            executor._ownedResources = resources;
            return executor;
        }
        catch
        {
            resources.Dispose();
            throw;
        }
    }

    private ModelResources? _ownedResources;

    public override void SetRunOptions(Func<Options?>? runOptionsFactory) => _runOptionsFactory = runOptionsFactory;

    /// <summary>The buffers and input indices of a text encoder run.</summary>
    private readonly record struct EncoderRun(int SignatureIndex, int PaddedSequenceLength, TensorBuffer[] InputBuffers, TensorBuffer[] OutputBuffers,
        int EmbeddingsBufferIndex, int? InputMaskBufferIndex, int? PerLayerEmbeddingsBufferIndex);

    /// <summary>Port of <c>PrepareEncoderRun</c>: the smallest signature that fits <paramref name="sequenceLength"/>.</summary>
    private EncoderRun PrepareEncoderRun(int sequenceLength)
    {
        int it = EmbeddingExecutorUtils.LowerBound(_encoderSignatures, sequenceLength);
        if (it == _encoderSignatures.Count) throw LiteRtLmException.Internal($"No suitable signature found for sequence length {sequenceLength}");
        return PrepareEncoderRunForSignature(_encoderSignatures.Values[it], _encoderSignatures.Keys[it]);
    }

    /// <summary>Port of <c>PrepareEncoderRunForSignature</c>: gets (or creates) the buffers of the signature.</summary>
    private EncoderRun PrepareEncoderRunForSignature(int signatureIndex, int paddedSequenceLength)
    {
        if (!_inputBuffersCache.TryGetValue(signatureIndex, out var inputs))
            _inputBuffersCache[signatureIndex] = inputs = _compiledModel.CreateInputBuffers(signatureIndex);
        if (!_outputBuffersCache.TryGetValue(signatureIndex, out var outputs))
            _outputBuffersCache[signatureIndex] = outputs = _compiledModel.CreateOutputBuffers(signatureIndex);
        var indices = EmbeddingExecutorUtils.GetEncoderInputIndices(_model.GetSignature(signatureIndex).InputNames);
        return new EncoderRun(signatureIndex, paddedSequenceLength, inputs, outputs, indices.Embeddings, indices.InputMask, indices.PerLayerEmbeddings);
    }

    /// <summary>ScopedLatency: accumulates the elapsed time into the profile when profiling.</summary>
    private readonly struct ScopedLatency(ExecutorStats? stats, string name) : IDisposable
    {
        private readonly long _start = Stopwatch.GetTimestamp();

        public void Dispose()
        {
            if (stats is not null) stats.Accumulate(name, Stopwatch.GetElapsedTime(_start));
        }
    }

    private void RunCompiledModel(EncoderRun run)
    {
        // Port note: run options (e.g. an NPU performance mode) have no effect on the CPU; the factory is called like
        // upstream's CreateRunOptions.
        _ = _runOptionsFactory?.Invoke();
        using var scoped = new ScopedLatency(_latencyStats, TextEncoderInferenceLatency);
        _compiledModel.Run(run.SignatureIndex, run.InputBuffers, run.OutputBuffers);
    }

    /// <summary>Port of <c>FinishEncoderRun</c>: fills the input mask, runs the text encoder and returns its output.</summary>
    private float[] FinishEncoderRun(EncoderRun run, int sequenceLength, Func<bool>? shouldCancel)
    {
        // The mask masks out the tokens beyond the input, which can be shorter than the graph's static size.
        if (run.InputMaskBufferIndex is int maskIndex)
        {
            using var scoped = new ScopedLatency(_latencyStats, MaskPreparationLatency);
            var mask = run.InputBuffers[maskIndex].AsSpan<float>();
            int maskElements = (int)(run.InputBuffers[maskIndex].PackedSize / sizeof(float));
            int active = Math.Min(sequenceLength, maskElements);
            mask[..active].Fill(1.0f);
            mask[active..maskElements].Clear();
        }
        if (shouldCancel is not null && shouldCancel()) throw new LiteRtLmException(StatusCode.Cancelled, "The text encoder run was cancelled.");
        RunCompiledModel(run);
        if (shouldCancel is not null && shouldCancel()) throw new LiteRtLmException(StatusCode.Cancelled, "The text encoder run was cancelled.");
        float[] output;
        using (new ScopedLatency(_latencyStats, OutputCopyLatency))
            output = run.OutputBuffers[0].ToArray<float>();
        _latencyStats?.Accumulate(EmbeddingNumTokensMetric, (long)sequenceLength);
        _latencyStats?.Accumulate(EmbeddingNumPaddedTokensMetric, (long)run.PaddedSequenceLength);
        return output;
    }

    /// <summary>Port of <c>RunEncoderForTokens</c>.</summary>
    private float[] RunEncoderForTokens(ReadOnlySpan<int> tokens)
    {
        using var total = new ScopedLatency(_latencyStats, ExecutorStats.TotalLatencyName);
        if (_embeddingLookup is null) throw LiteRtLmException.Internal("Check failed: embedding_lookup_ != nullptr");
        var run = PrepareEncoderRun(tokens.Length);
        using (new ScopedLatency(_latencyStats, EmbedderLookupLatency))
            _embeddingLookup.LookupPrefill(tokens, run.InputBuffers[run.EmbeddingsBufferIndex], 0);
        if (run.PerLayerEmbeddingsBufferIndex is int perLayer)
        {
            if (_perLayerEmbeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition("The text encoder requires per-layer embeddings, but the model has no per-layer embedder.");
            using var scoped = new ScopedLatency(_latencyStats, PerLayerEmbedderLookupLatency);
            _perLayerEmbeddingLookup.LookupPrefill(tokens, run.InputBuffers[perLayer], 0);
        }
        return FinishEncoderRun(run, tokens.Length, shouldCancel: null);
    }

    /// <summary>Port of <c>ComputeEmbeddingFromInputEmbeddings</c>: runs the text encoder on
    /// [sequence_length, embed_dim] pre-computed input embeddings (padded with zeros and masked out).</summary>
    public float[] ComputeEmbeddingFromInputEmbeddings(ReadOnlySpan<float> inputEmbeddings) => EncodeInputEmbeddings(inputEmbeddings, null);

    /// <summary>Port of the cancellable <c>ComputeEmbeddingFromInputEmbeddings</c>: Cancelled once
    /// <paramref name="shouldCancel"/> returns true (checked before and after the run, see the port notes).</summary>
    public float[] ComputeEmbeddingFromInputEmbeddings(ReadOnlySpan<float> inputEmbeddings, Func<bool> shouldCancel)
    {
        bool cancelled = false;
        bool Latch() => cancelled || (cancelled = shouldCancel());
        if (Latch()) throw new LiteRtLmException(StatusCode.Cancelled, "The text encoder run was cancelled.");
        return EncodeInputEmbeddings(inputEmbeddings, Latch);
    }

    /// <summary>Port of <c>EncodeInputEmbeddings</c>.</summary>
    private float[] EncodeInputEmbeddings(ReadOnlySpan<float> inputEmbeddings, Func<bool>? shouldCancel)
    {
        using var total = new ScopedLatency(_latencyStats, ExecutorStats.TotalLatencyName);
        if (_expectedInputDimension.Length == 0 || _expectedInputDimension[^1] <= 0)
            throw LiteRtLmException.FailedPrecondition("The embedding dimension of the text encoder input is unknown.");
        int embedDim = _expectedInputDimension[^1];
        if (inputEmbeddings.IsEmpty || inputEmbeddings.Length % embedDim != 0)
            throw LiteRtLmException.InvalidArgument(
                $"The size of the input embeddings ({inputEmbeddings.Length}) must be a positive multiple of the embedding dimension ({embedDim}).");
        int sequenceLength = inputEmbeddings.Length / embedDim;
        if (_encoderSignatures.Count == 0) throw LiteRtLmException.FailedPrecondition("No encoder signatures available.");
        int maxSeqLen = _encoderSignatures.Keys[^1];
        if (sequenceLength > maxSeqLen)
            throw LiteRtLmException.InvalidArgument($"Input sequence length ({sequenceLength}) exceeds maximum supported signature length ({maxSeqLen}).");
        var run = PrepareEncoderRun(sequenceLength);
        if (run.PerLayerEmbeddingsBufferIndex.HasValue)
            throw LiteRtLmException.Unimplemented(
                "The text encoder requires per-layer embeddings, which are computed from token IDs. Use ComputeEmbedding instead.");
        using (new ScopedLatency(_latencyStats, EmbedderLookupLatency))
        {
            var buffer = run.InputBuffers[run.EmbeddingsBufferIndex];
            long bufferElements = EmbeddingExecutorUtils.GetFloat32Elements(buffer, "input embeddings");
            if (inputEmbeddings.Length > bufferElements) throw LiteRtLmException.Internal("The text encoder input buffer is too small.");
            var dst = buffer.AsSpan<float>();
            inputEmbeddings.CopyTo(dst);
            dst[inputEmbeddings.Length..(int)bufferElements].Clear();
        }
        return FinishEncoderRun(run, sequenceLength, shouldCancel);
    }

    public override EmbeddingOutput ComputeEmbedding(ExecutorInputs inputs, ComputeEmbeddingOptions options)
    {
        if (_embeddingLookup is null)
            throw LiteRtLmException.FailedPrecondition("Computing embeddings from token IDs requires the embedder model (kTfLiteEmbedder), which the " +
                "model does not contain. Use ComputeEmbeddingFromInputEmbeddings instead.");
        _embeddingLookup.UpdateMultiModalEmbeddings(inputs.VisionEmbeddings, inputs.ProjectedAudioEmbeddings);
        try
        {
            _perLayerEmbeddingLookup?.UpdateMultiModalEmbeddings(inputs.VisionEmbeddings, inputs.ProjectedAudioEmbeddings);
            return ComputeEmbeddingTokens(inputs, options);
        }
        finally
        {
            // CleanupMultiModalEmbeddings (failures are only logged upstream).
            _embeddingLookup.CleanupMultiModalEmbeddings();
            _perLayerEmbeddingLookup?.CleanupMultiModalEmbeddings();
        }
    }

    private EmbeddingOutput ComputeEmbeddingTokens(ExecutorInputs inputs, ComputeEmbeddingOptions options)
    {
        // Port note: the C# ExecutorInputs always holds the token ids; empty ones stand for upstream's missing text data
        // (GetTextDataPtr fails).
        if (inputs.TokenIds.Length == 0) throw LiteRtLmException.FailedPrecondition("ExecutorInputs has no text token ids.");
        int[] tokenIds = (int[])inputs.TokenIds.Clone();
        int inputLength = tokenIds.Length;
        if (_encoderSignatures.Count == 0) throw LiteRtLmException.FailedPrecondition("No encoder signatures available.");
        int maxSeqLen = _encoderSignatures.Keys[^1];
        if (tokenIds.Length > maxSeqLen)
        {
            switch (options.InputOverflowStrategy)
            {
                case InputOverflowStrategy.Error:
                    throw LiteRtLmException.InvalidArgument(
                        $"Input sequence length ({tokenIds.Length}) exceeds maximum supported signature length ({maxSeqLen}).");
                case InputOverflowStrategy.Truncate:
                {
                    var truncated = tokenIds[..maxSeqLen];
                    if (options.EosTokenIds.Count > 0 && options.EosTokenIds.Count < maxSeqLen)
                        for (int i = 0; i < options.EosTokenIds.Count; i++) truncated[maxSeqLen - options.EosTokenIds.Count + i] = options.EosTokenIds[i];
                    return new EmbeddingOutput { Embedding = RunEncoderForTokens(truncated), InputLength = inputLength, TruncatedLength = maxSeqLen, NumChunks = 1 };
                }
                case InputOverflowStrategy.ChunkAndAverage:
                {
                    int numChunks = (tokenIds.Length + maxSeqLen - 1) / maxSeqLen;
                    float[] accumulated = [];
                    for (int i = 0; i < numChunks; i++)
                    {
                        int start = i * maxSeqLen;
                        int end = Math.Min(start + maxSeqLen, tokenIds.Length);
                        var chunk = RunEncoderForTokens(tokenIds.AsSpan(start, end - start));
                        if (i == 0)
                        {
                            accumulated = chunk;
                        }
                        else
                        {
                            if (accumulated.Length != chunk.Length) throw LiteRtLmException.Internal("Mismatch in embedding output dimensions between chunks.");
                            for (int j = 0; j < accumulated.Length; j++) accumulated[j] += chunk[j];
                        }
                    }
                    float scale = 1.0f / numChunks;
                    for (int j = 0; j < accumulated.Length; j++) accumulated[j] *= scale;
                    return new EmbeddingOutput { Embedding = accumulated, InputLength = inputLength, TruncatedLength = null, NumChunks = numChunks };
                }
            }
        }
        return new EmbeddingOutput { Embedding = RunEncoderForTokens(tokenIds), InputLength = inputLength, TruncatedLength = null, NumChunks = 1 };
    }

    public override IReadOnlyList<EmbeddingOutput> ComputeEmbeddingBatch(IReadOnlyList<ExecutorInputs> batchInputs, ComputeEmbeddingOptions options)
    {
        int numInputs = batchInputs.Count;
        if (_encoderSignatures.Count == 0) throw LiteRtLmException.FailedPrecondition("No encoder signatures available.");
        int maxSeqLen = _encoderSignatures.Keys[^1];
        bool canBatch = _batchedEncoderSignatures.Count > 0 && _embeddingLookup is not null && numInputs > 1;
        bool failOnOverflow = options.InputOverflowStrategy == InputOverflowStrategy.Error;
        int maxBatchedSeqLen = canBatch ? EmbeddingExecutorUtils.GetMaxBatchedSequenceLength(_encoderSignatures, _batchedEncoderSignatures) : 0;
        // The lengths of the inputs that can be batched (0 for the others).
        var batchLengths = new int[numInputs];
        if (canBatch || failOnOverflow)
        {
            for (int i = 0; i < numInputs; i++)
            {
                var inputs = batchInputs[i];
                int numTokens = inputs.TokenIds.Length;
                // Fail before running any text encoder, as ComputeEmbedding would.
                if (failOnOverflow && numTokens > maxSeqLen)
                    throw LiteRtLmException.InvalidArgument($"Input sequence length ({numTokens}) exceeds maximum supported signature length ({maxSeqLen}).");
                // Multimodal inputs need per-input embedding updates, so they run one at a time below.
                if (!canBatch || numTokens == 0 || numTokens > maxBatchedSeqLen || inputs.VisionData is not null || inputs.AudioData is not null) continue;
                // Negative tokens are multimodal placeholders, which the batched path does not resolve.
                if (inputs.TokenIds.Any(t => t < 0)) continue;
                batchLengths[i] = numTokens;
            }
        }
        var outputs = new EmbeddingOutput?[numInputs];
        foreach (var group in EmbeddingExecutorUtils.GroupInputsForBatchedSignatures(batchLengths, _encoderSignatures, _batchedEncoderSignatures))
        {
            var batchTokens = group.Inputs.Select(i => batchInputs[i].TokenIds).ToArray();
            var embeddings = RunBatchedEncoderForTokens(group.SignatureIndex, group.PaddedSequenceLength, batchTokens);
            if (embeddings.Count != group.Inputs.Count) throw LiteRtLmException.Internal("Check failed: embeddings.size() == group.inputs.size()");
            for (int j = 0; j < group.Inputs.Count; j++)
            {
                int index = group.Inputs[j];
                outputs[index] = new EmbeddingOutput { Embedding = embeddings[j], InputLength = batchLengths[index], TruncatedLength = null, NumChunks = 1 };
            }
        }
        // The remaining inputs, one at a time.
        var batchOutputs = new List<EmbeddingOutput>(numInputs);
        for (int i = 0; i < numInputs; i++) batchOutputs.Add(outputs[i] ??= ComputeEmbedding(batchInputs[i], options));
        return batchOutputs;
    }

    /// <summary>Port of <c>RunBatchedEncoderForTokens</c>: one sequence per row of a batched signature.</summary>
    private List<float[]> RunBatchedEncoderForTokens(int signatureIndex, int paddedSequenceLength, IReadOnlyList<int[]> batchTokens)
    {
        using var total = new ScopedLatency(_latencyStats, ExecutorStats.TotalLatencyName);
        if (_embeddingLookup is null) throw LiteRtLmException.Internal("Check failed: embedding_lookup_ != nullptr");
        int batchSize = batchTokens.Count;
        if (batchSize <= 0) throw LiteRtLmException.Internal("Check failed: batch_size > 0");
        var run = PrepareEncoderRunForSignature(signatureIndex, paddedSequenceLength);
        if (run.OutputBuffers.Length == 0) throw LiteRtLmException.Internal("The batched text encoder has no output buffers.");
        if (run.PerLayerEmbeddingsBufferIndex.HasValue && _perLayerEmbeddingLookup is null)
            throw LiteRtLmException.Internal("The batched text encoder requires per-layer embeddings, but the model has no per-layer embedder.");

        // Writes the embeddings of every sequence into its row, padding each row with the default embedding.
        void FillEmbeddings(EmbeddingLookupManager lookup, TensorBuffer buffer)
        {
            var textLookup = lookup.TextEmbeddingLookup;
            int floatsPerToken = textLookup.FloatsPerToken;
            var defaultEmbedding = textLookup.DefaultEmbeddingVector;
            if (defaultEmbedding.Length != floatsPerToken) throw LiteRtLmException.Internal("Check failed: default_embedding.size() == floats_per_token");
            int floatsPerRow = paddedSequenceLength * floatsPerToken;
            long bufferElements = EmbeddingExecutorUtils.GetFloat32Elements(buffer, "embeddings");
            if (bufferElements != (long)batchSize * floatsPerRow)
                throw LiteRtLmException.InvalidArgument(
                    $"Unexpected batched text encoder input size: {bufferElements} floats, expected {batchSize} x {paddedSequenceLength} x {floatsPerToken}.");
            var dst = buffer.AsSpan<float>();
            int row = 0;
            foreach (var tokens in batchTokens)
            {
                if (tokens.Length > paddedSequenceLength) throw LiteRtLmException.Internal("Check failed: tokens.size() <= padded_sequence_length");
                int p = row;
                foreach (int token in tokens)
                {
                    lookup.LookupPrefill(token).CopyTo(dst.Slice(p, floatsPerToken));
                    p += floatsPerToken;
                }
                for (int t = tokens.Length; t < paddedSequenceLength; t++)
                {
                    defaultEmbedding.CopyTo(dst.Slice(p, floatsPerToken));
                    p += floatsPerToken;
                }
                row += floatsPerRow;
            }
        }

        using (new ScopedLatency(_latencyStats, EmbedderLookupLatency))
            FillEmbeddings(_embeddingLookup, run.InputBuffers[run.EmbeddingsBufferIndex]);
        if (run.PerLayerEmbeddingsBufferIndex is int perLayer)
        {
            using var scoped = new ScopedLatency(_latencyStats, PerLayerEmbedderLookupLatency);
            FillEmbeddings(_perLayerEmbeddingLookup!, run.InputBuffers[perLayer]);
        }
        // The mask has exactly padded_sequence_length elements per row ([B, T] or [B, T, 1]).
        if (run.InputMaskBufferIndex is int maskIndex)
        {
            using var scoped = new ScopedLatency(_latencyStats, MaskPreparationLatency);
            var maskBuffer = run.InputBuffers[maskIndex];
            long maskElements = EmbeddingExecutorUtils.GetFloat32Elements(maskBuffer, "input mask");
            if (maskElements != (long)batchSize * paddedSequenceLength)
                throw LiteRtLmException.InvalidArgument(
                    $"Unexpected batched text encoder input mask size: {maskElements} floats, expected {batchSize} x {paddedSequenceLength}.");
            var mask = maskBuffer.AsSpan<float>();
            for (int b = 0; b < batchSize; b++)
            {
                var row = mask.Slice(b * paddedSequenceLength, paddedSequenceLength);
                int active = batchTokens[b].Length;
                row[..active].Fill(1.0f);
                row[active..].Clear();
            }
        }
        RunCompiledModel(run);
        var embeddings = new List<float[]>(batchSize);
        using (new ScopedLatency(_latencyStats, OutputCopyLatency))
        {
            float[] output = run.OutputBuffers[0].ToArray<float>();
            if (output.Length % batchSize != 0)
                throw LiteRtLmException.Internal($"The batched text encoder output size ({output.Length}) is not a multiple of the batch size ({batchSize}).");
            int rowSize = output.Length / batchSize;
            for (int b = 0; b < batchSize; b++) embeddings.Add(output.AsSpan(b * rowSize, rowSize).ToArray());
        }
        _latencyStats?.Accumulate(EmbeddingNumTokensMetric, (long)batchTokens.Sum(t => t.Length));
        _latencyStats?.Accumulate(EmbeddingNumPaddedTokensMetric, (long)batchSize * paddedSequenceLength);
        return embeddings;
    }

    public override string ExecutorBackendName { get; }

    public override IReadOnlyList<int> GetExpectedInputDimension() => _expectedInputDimension;

    /// <summary>Port of <c>GetSupportedVariants</c>: the batch size 1 variants by ascending sequence length.</summary>
    public IReadOnlyList<TextEncoderVariant> GetSupportedVariants()
    {
        // [batch, seq_len, embed_dim] or [seq_len, embed_dim]; a dynamic batch dimension runs with a batch size of 1.
        int batchSize = _expectedInputDimension.Length == 3 && _expectedInputDimension[0] > 0 ? _expectedInputDimension[0] : 1;
        return [.. _encoderSignatures.Keys.Select(sequenceLength => new TextEncoderVariant(batchSize, sequenceLength))];
    }

    public override int GetEmbeddingDimension() => _embeddingDimension;

    public override LiteRT.Environment GetEnvironment() => _env;

    /// <summary>The model resources the executor was created from (shared, not owned, unless created from the
    /// settings' model assets).</summary>
    public ModelResources? Resources => _resources;

    public override void StartProfiling() => _latencyStats = new ExecutorStats();

    public override ExecutorStats StopProfiling()
    {
        var stats = _latencyStats ?? throw LiteRtLmException.FailedPrecondition("Profiling has not been started.");
        _latencyStats = null;
        stats.ModuleName = EmbeddingModuleName;
        long numTokens = stats.GetMetric(EmbeddingNumTokensMetric) is { IsInt64: true } t ? t.Int64Value : 0;
        long numPaddedTokens = stats.GetMetric(EmbeddingNumPaddedTokensMetric) is { IsInt64: true } p ? p.Int64Value : 0;
        var totalLatency = stats.TotalLatency;
        if (totalLatency > TimeSpan.Zero)
        {
            double totalSeconds = totalLatency.TotalSeconds;
            if (totalSeconds > 0.0)
            {
                if (numTokens > 0) stats.Accumulate(EmbeddingE2eTokensPerSecondMetric, numTokens / totalSeconds);
                if (numPaddedTokens > 0) stats.Accumulate(EmbeddingE2ePaddedTokensPerSecondMetric, numPaddedTokens / totalSeconds);
            }
        }
        if (stats.GetLatency(TextEncoderInferenceLatency) is { } encoderLatency && encoderLatency > TimeSpan.Zero)
        {
            double encoderSeconds = encoderLatency.TotalSeconds;
            if (encoderSeconds > 0.0)
            {
                if (numTokens > 0) stats.Accumulate(EmbeddingEncoderStackTokensPerSecondMetric, numTokens / encoderSeconds);
                if (numPaddedTokens > 0) stats.Accumulate(EmbeddingEncoderStackPaddedTokensPerSecondMetric, numPaddedTokens / encoderSeconds);
            }
        }
        return stats;
    }

    protected override void Dispose(bool disposing)
    {
        DisposeBuffers(_inputBuffersCache);
        DisposeBuffers(_outputBuffersCache);
        _compiledModel.Dispose();
        _embeddingLookup?.Dispose();
        _perLayerEmbeddingLookup?.Dispose();
        _ownedResources?.Dispose();
    }
}
