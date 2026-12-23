// Port of runtime/executor/llm_litert_compiled_model_executor.{h,cc}: LlmLiteRtCompiledModelExecutorBase and
// LlmLiteRtCompiledModelExecutorStatic on the CPU (kInplace KV cache), for models with token inputs or with embedding
// (and per-layer embedding) inputs filled by the embedding lookups, including the vision / audio embeddings of
// multimodal prefills.
// including 3D multimodal RoPE (mrope_pos inputs: ComputeMropePositions, the mRoPE runtime state, its rollback / save /
// restore).
// Prefills and decodes of models with embedding inputs but no embedding lookup take the embeddings (and per-layer
// embeddings) of the inputs' vision / audio data (GetEmbeddingsFromInputs, GetPerLayerEmbeddingsFromInputs).
// Port note: CopyOrAssignTensorBuffer assigns a duplicate of the input tensor to the prefill buffer when type and size
// match; the port always copies (same bytes, the executor keeps its own buffer).
// Not ported yet: LoRA, speculative decoding (MTP drafter, verifier), multiple output heads, samplers that handle
// the decode input, dynamic-shape models.
using System.Diagnostics;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic</c>.</summary>
public sealed class LlmLiteRtCompiledModelExecutor : IDisposable
{
    private readonly LlmExecutorSettings _settings;
    private readonly Model _model;
    private readonly CompiledModel _compiled;
    private readonly LitertState _state;
    private readonly ModelSignatures _signatures;
    private readonly ModelSignatures _prefillSignatures;
    private readonly SortedDictionary<int, string> _prefillSignatureMap;
    private readonly Dictionary<string, TensorBuffer> _decodeInputBuffers;
    private readonly Dictionary<string, TensorBuffer> _decodeOutputBuffers;
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _prefillInputBuffers = [];
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _prefillOutputBuffers = [];
    private readonly AttentionMaskType _globalMaskType = AttentionMaskType.Causal;
    private readonly EmbeddingLookupManager? _embeddingLookup;
    private readonly EmbeddingLookupManager? _perLayerEmbeddingLookup;
    private ProcessedTokens _processedTokens = new();
    private Sampler? _sampler;
    private float[] _samplingUniforms = [];
    private bool _forcePrepareNeeded;

    public RuntimeState RuntimeState { get; } = new();
    public RuntimeConfig RuntimeConfig { get; private set; } = new();
    public ExecutorStats Stats { get; } = new();

    /// <summary>Called before / after each graph run with (signature, current step, buffers): upstream's
    /// pre_graph_run_callback_ / post_graph_run_callback_.</summary>
    public Action<string, int, IReadOnlyDictionary<string, TensorBuffer>>? PreGraphRunCallback { get; set; }
    public Action<string, int, IReadOnlyDictionary<string, TensorBuffer>>? PostGraphRunCallback { get; set; }

    private LlmLiteRtCompiledModelExecutor(LlmExecutorSettings settings, Model model, CompiledModel compiled, LitertState state,
        ModelSignatures signatures, ModelSignatures prefillSignatures, SortedDictionary<int, string> prefillMap,
        Dictionary<string, TensorBuffer> decodeInputs, Dictionary<string, TensorBuffer> decodeOutputs,
        EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup)
    {
        _settings = settings;
        _embeddingLookup = embeddingLookup;
        _perLayerEmbeddingLookup = perLayerEmbeddingLookup;
        _model = model;
        _compiled = compiled;
        _state = state;
        _signatures = signatures;
        _prefillSignatures = prefillSignatures;
        _prefillSignatureMap = prefillMap;
        _decodeInputBuffers = decodeInputs;
        _decodeOutputBuffers = decodeOutputs;
    }

    public LlmExecutorSettings Settings => _settings;
    public ProcessedTokens ProcessedTokens => _processedTokens;
    public int NumEntries => _state.NumEntries;

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Create</c>. The embedding lookups (from
    /// <c>InitializeEmbeddingLookups</c>, see <see cref="ExecutorUtils.InitializeEmbeddingLookups"/>) fill the
    /// embedding inputs of models without a token input; the executor owns them.</summary>
    public static LlmLiteRtCompiledModelExecutor Create(LlmExecutorSettings settings, LiteRT.Environment env, Model model,
        EmbeddingLookupManager? embeddingLookup = null, EmbeddingLookupManager? perLayerEmbeddingLookup = null)
    {
        if (settings.Backend != Backend.Cpu && settings.Backend != Backend.Unspecified)
            throw LiteRtLmException.Unimplemented($"Backend {settings.Backend} is not ported yet; use the CPU.");
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        options.Cpu.NumThreads = settings.NumThreads;
        if (settings.ExactRequantization is bool exact) options.Cpu.ExactRequantization = exact;
        var compiled = CompiledModel.Create(env, model, options);
        try
        {
            var selected = settings.SelectedSignatures;
            string prefillKey = model.Signatures.Select(s => s.Key)
                .FirstOrDefault(k => k.StartsWith(ExecutorUtils.PrefillSignatureRunner, StringComparison.Ordinal) && (selected.Count == 0 || selected.Contains(k))) ?? "";
            if (prefillKey.Length == 0 || (selected.Count > 0 && !selected.Contains(ExecutorUtils.DecodeSignatureRunner)))
                throw LiteRtLmException.InvalidArgument("Selected signatures must include decode and an available prefill.");
            var decodeSig = model.GetSignature(ExecutorUtils.DecodeSignatureRunner);
            var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(decodeSig.InputNames, decodeSig.OutputNames);
            if (signatures.InputInt32Param != null)
                throw LiteRtLmException.Unimplemented("GPU single-buffer caches are not ported yet.");
            bool clear = settings.AdvancedSettings?.ClearKvCacheBeforePrefill ?? true;
            var state = LitertState.Create(compiled, model, prefillKey, LitertState.AllocationPolicy.Inplace, batchSize: 1, clear);
            ClampMaxNumTokens(settings, state.NumEntries);
            var decodeInputs = new Dictionary<string, TensorBuffer>();
            foreach (var n in decodeSig.InputNames)
            {
                if (IsLoRABufferInputName(n) || state.Contains(n)) continue;
                decodeInputs[n] = compiled.CreateInputBuffer(ExecutorUtils.DecodeSignatureRunner, n);
            }
            var decodeOutputs = new Dictionary<string, TensorBuffer>();
            foreach (var n in decodeSig.OutputNames)
            {
                if (state.Contains(n)) continue;
                decodeOutputs[n] = compiled.CreateOutputBuffer(ExecutorUtils.DecodeSignatureRunner, n);
            }
            var logitsDims = decodeOutputs[signatures.OutputLogits].TensorType.Layout.Dimensions;
            if (logitsDims.Length != 3) throw LiteRtLmException.Internal("Output logits must be (batch, seq, vocab)");
            if (logitsDims[0] != 1) throw LiteRtLmException.Unimplemented("Decode with several output heads is not ported yet.");
            var prefillSig = model.GetSignature(prefillKey);
            var prefillSignatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(prefillSig.InputNames, prefillSig.OutputNames, strict: false);
            var prefillMap = ExecutorUtils.GetPrefillRunnerSetFromModel(model, compiled, ExecutorUtils.PrefillSignatureRunner,
                prefillSignatures.InputPositions, selected);
            if (prefillMap.Count == 0) throw LiteRtLmException.Internal("No prefill runner available.");
            return new LlmLiteRtCompiledModelExecutor(settings, model, compiled, state, signatures, prefillSignatures, prefillMap, decodeInputs, decodeOutputs,
                embeddingLookup, perLayerEmbeddingLookup);
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
    }

    private static bool IsLoRABufferInputName(string name) => name.StartsWith("lora_", StringComparison.Ordinal);

    /// <summary>Port of <c>ClampMaxNumTokens</c>.</summary>
    private static void ClampMaxNumTokens(LlmExecutorSettings settings, int modelMaxNumTokens)
    {
        if (modelMaxNumTokens > 0 && modelMaxNumTokens != int.MaxValue)
        {
            if (settings.MaxNumTokens > modelMaxNumTokens || settings.MaxNumTokens == 0) settings.MaxNumTokens = modelMaxNumTokens;
        }
    }

    /// <summary>Port of <c>GetVocabSize</c>.</summary>
    public int VocabSize => _decodeOutputBuffers[_signatures.OutputLogits].TensorType.Layout.Dimensions[2];

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public int CurrentStep => RuntimeState.CurrentStep;

    // ---- Prefill ------------------------------------------------------------------------------------------

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Prefill</c> for token ids.</summary>
    public void Prefill(ReadOnlySpan<int> ids) => Prefill(new ExecutorInputs(ids.ToArray()));

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Prefill</c>: the token ids, whose negative
    /// placeholders take the vision / audio embeddings of <paramref name="inputs"/> in order.</summary>
    public void Prefill(ExecutorInputs inputs)
    {
        PrepareFirstPrefillAfterDecode();
        if (inputs.TokenIds.Length == 0) throw LiteRtLmException.Internal("Prefill token ids must be non-empty.");
        _embeddingLookup?.UpdateMultiModalEmbeddings(inputs.VisionEmbeddings, inputs.ProjectedAudioEmbeddings);
        try
        {
            PrefillTokens(inputs.TokenIds, inputs.VisionData?.VisionGridSizes ?? [], inputs);
        }
        finally
        {
            // Port note: upstream returns on the first error without cleaning up (the next prefill's update adds to
            // the stale lookups); the port drops them either way so that a failed prefill does not leak embeddings
            // into the next one.
            _embeddingLookup?.CleanupMultiModalEmbeddings();
        }
    }

    private void PrefillTokens(ReadOnlySpan<int> ids, IReadOnlyList<Vision.VisionGridSize> visionGrids, ExecutorInputs? executorInputs = null)
    {
        int remaining = _state.NumEntries - RuntimeState.CurrentStep;
        var workGroups = ExecutorUtils.GetOptimizedPrefillWorkGroups(_prefillSignatureMap, ids.Length, remaining,
            useGreedyChunking: _settings.Backend == Backend.Cpu || _settings.Backend == Backend.Unspecified);
        ExecutorUtils.MropePositionResult? mropeResult = null;
        int mropeStartPhys = 0;
        if (_prefillSignatures.InputMropePositions is not null)
        {
            RollBackProcessedTokens();
            mropeStartPhys = RuntimeState.CurrentStep;
            int startRope = mropeStartPhys + RuntimeState.MropePositionDelta;
            mropeResult = ExecutorUtils.ComputeMropePositions(ids, visionGrids, mropeStartPhys, startRope);
        }
        int mropeOffset = 0;
        try
        {
            foreach (var (signature, length) in workGroups)
            {
                if (!_prefillInputBuffers.TryGetValue(signature, out var inputs))
                    _prefillInputBuffers[signature] = inputs = CreatePrefillInputBuffers(signature);
                if (!_prefillOutputBuffers.TryGetValue(signature, out var outputs))
                    _prefillOutputBuffers[signature] = outputs = CreatePrefillOutputBuffers(signature);
                ReadOnlySpan<MropePosition> chunkMrope = default;
                if (mropeResult is not null)
                {
                    chunkMrope = mropeResult.Positions.AsSpan(mropeOffset, length);
                    mropeOffset += length;
                }
                PrefillInternal(signature, inputs, outputs, ids[..length], chunkMrope, executorInputs);
                ids = ids[length..];
            }
            if (!ids.IsEmpty) throw LiteRtLmException.Internal("Work groups not covering the entire prefill input.");
        }
        finally
        {
            // absl::Cleanup commit_mrope: the positions of the steps that ran are committed even on an error.
            if (mropeResult is not null) CommitMropePrefix(RuntimeState, mropeResult, mropeStartPhys);
        }
    }

    /// <summary>Port of <c>ValidateMropeBuffer</c>: an int32 [3, T] buffer; returns T.</summary>
    private static int ValidateMropeBuffer(TensorBuffer mropeBuf)
    {
        var type = mropeBuf.TensorType;
        if (type.ElementType != ElementType.Int32) throw LiteRtLmException.Internal("mrope_pos must have Int32 element type.");
        var dims = type.Layout.Dimensions;
        if (dims.Length != 2) throw LiteRtLmException.Internal("mrope_pos must have rank 2 ([3, T]).");
        if (dims[0] != 3) throw LiteRtLmException.Internal("mrope_pos dim 0 must be 3 ([T, H, W]).");
        if (dims[1] <= 0) throw LiteRtLmException.Internal("mrope_pos dim 1 must be positive.");
        long size = mropeBuf.PackedSize;
        if (size <= 0) throw LiteRtLmException.Internal("mrope_pos packed size must be positive.");
        if (size != 3L * dims[1] * sizeof(int)) throw LiteRtLmException.Internal("mrope_pos packed size does not match [3, T] int32.");
        return dims[1];
    }

    /// <summary>Port of <c>CommitMropePrefix</c>: records the positions / deltas of the steps a prefill committed.</summary>
    private static void CommitMropePrefix(RuntimeState runtimeState, ExecutorUtils.MropePositionResult mropeResult, int mropeStartPhys)
    {
        int committed = Math.Clamp(runtimeState.CurrentStep - mropeStartPhys, 0, mropeResult.Positions.Length);
        while (runtimeState.MropeDeltaAfterStep.Count < mropeStartPhys) runtimeState.MropeDeltaAfterStep.Add(runtimeState.MropePositionDelta);
        Truncate(runtimeState.MropeDeltaAfterStep, mropeStartPhys);
        runtimeState.MropeDeltaAfterStep.AddRange(mropeResult.DeltasAfterStep.AsSpan(0, committed));
        while (runtimeState.MropePosHistory.Count < mropeStartPhys)
        {
            int p = runtimeState.MropePosHistory.Count + runtimeState.MropePositionDelta;
            runtimeState.MropePosHistory.Add(new MropePosition(p, p, p));
        }
        Truncate(runtimeState.MropePosHistory, mropeStartPhys);
        runtimeState.MropePosHistory.AddRange(mropeResult.Positions.AsSpan(0, committed));
        if (committed == mropeResult.Positions.Length) runtimeState.MropePositionDelta = mropeResult.NextRopePos - runtimeState.CurrentStep;
        else if (committed > 0) runtimeState.MropePositionDelta = mropeResult.DeltasAfterStep[committed - 1];
    }

    /// <summary>std::vector::resize(n) to a smaller or equal size.</summary>
    private static void Truncate<T>(List<T> list, int count)
    {
        if (list.Count > count) list.RemoveRange(count, list.Count - count);
    }

    /// <summary>Port of <c>CreatePrefillInputBuffers</c> (static shapes).</summary>
    private Dictionary<string, TensorBuffer> CreatePrefillInputBuffers(string signature)
    {
        var b = new Dictionary<string, TensorBuffer>();
        if (_prefillSignatures.InputTokens.Length > 0)
            b[_prefillSignatures.InputTokens] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputTokens);
        else
        {
            if (_prefillSignatures.InputEmbeddings is not string embeddings)
                throw LiteRtLmException.FailedPrecondition("Input tokens or embeddings must be provided.");
            b[embeddings] = _compiled.CreateInputBuffer(signature, embeddings);
            if (_prefillSignatures.InputPerLayerEmbeddings is string perLayer)
                b[perLayer] = _compiled.CreateInputBuffer(signature, perLayer);
        }
        b[_prefillSignatures.InputPositions] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputPositions);
        if (_prefillSignatures.InputMropePositions is string mrope) b[mrope] = _compiled.CreateInputBuffer(signature, mrope);
        if (_prefillSignatures.InputAttnMask != null)
        {
            b[_prefillSignatures.InputAttnMask] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputAttnMask);
            if (_prefillSignatures.InputAttnMaskLocal != null)
                b[_prefillSignatures.InputAttnMaskLocal] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputAttnMaskLocal);
        }
        return b;
    }

    /// <summary>Port of <c>CreatePrefillOutputBuffers</c>: every output but the KV cache.</summary>
    private Dictionary<string, TensorBuffer> CreatePrefillOutputBuffers(string signature)
    {
        var b = new Dictionary<string, TensorBuffer>();
        foreach (var n in _model.GetSignature(signature).OutputNames)
            if (!ExecutorUtils.IsKVCacheTensor(n)) b[n] = _compiled.CreateOutputBuffer(signature, n);
        return b;
    }

    /// <summary>
    /// Port of <c>PrefillInternal</c>: feeds the pending token (if any) and all but the last of
    /// <paramref name="ids"/>; the last one becomes the pending token that the next decode (or prefill) feeds.
    /// </summary>
    private void PrefillInternal(string signature, Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs, ReadOnlySpan<int> ids,
        ReadOnlySpan<MropePosition> mropePositions = default, ExecutorInputs? executorInputs = null)
    {
        RollBackProcessedTokens();
        var posSpan = inputs[_prefillSignatures.InputPositions].AsSpan<int>();
        posSpan.Clear();
        int prefillLength = ids.Length - 1;
        var (internalStartStep, pending) = _processedTokens.GetNextUnprocessedToken();
        if (pending.Count > 1) throw LiteRtLmException.Internal("A prefill has one pending token at most.");
        int startStep = internalStartStep;
        bool hasPending = pending.Count > 0;
        bool useTokenAsLookup = _prefillSignatures.InputTokens.Length > 0;
        bool usePerLayerEmbedding = _prefillSignatures.InputPerLayerEmbeddings is not null;
        bool skipPrefill = !hasPending && prefillLength == 0;
        if (!skipPrefill)
        {
            int inputIdx = 0;
            if (hasPending)
            {
                if (useTokenAsLookup) FillInputBufferWithToken(pending, inputs[_prefillSignatures.InputTokens], writeTokenId: true);
                else
                {
                    LookupPendingTokenEmbeddings(pending[0]);
                    FillInputBufferWithToken(pending, inputs[_prefillSignatures.InputEmbeddings!]);
                    if (usePerLayerEmbedding)
                        FillInputBufferWithToken(pending, inputs[_prefillSignatures.InputPerLayerEmbeddings!], isPerLayerEmbedding: true);
                }
                posSpan[0] = internalStartStep;
                _processedTokens.MarkPendingInputTokenAsProcessed();
                RuntimeState.CurrentStep = internalStartStep + 1;
                inputIdx = 1;
            }
            for (int i = 0; i < prefillLength; i++) posSpan[inputIdx + i] = RuntimeState.CurrentStep++;
            if (_prefillSignatures.InputMropePositions is string mropeName)
            {
                var mropeBuf = inputs[mropeName];
                int seqStride = ValidateMropeBuffer(mropeBuf);
                var mrope = mropeBuf.AsSpan<int>()[..(3 * seqStride)];
                mrope.Clear();
                void WriteMrope(Span<int> m, int slot, MropePosition pos)
                {
                    if (slot >= seqStride) return;
                    m[slot] = pos.T;
                    m[seqStride + slot] = pos.H;
                    m[2 * seqStride + slot] = pos.W;
                }
                if (hasPending)
                {
                    int fallbackPos = internalStartStep + RuntimeState.MropePositionDelta;
                    WriteMrope(mrope, 0, RuntimeState.PendingMropePos ?? new MropePosition(fallbackPos, fallbackPos, fallbackPos));
                }
                for (int k = 0; k < prefillLength; k++)
                {
                    if (k < mropePositions.Length) WriteMrope(mrope, inputIdx + k, mropePositions[k]);
                    else
                    {
                        int p = startStep + inputIdx + k + RuntimeState.MropePositionDelta;
                        WriteMrope(mrope, inputIdx + k, new MropePosition(p, p, p));
                    }
                }
            }
            var processed = ids[..prefillLength].ToArray();
            _processedTokens.AddProcessedTokens(processed);
            if (useTokenAsLookup)
            {
                var tokens = inputs[_prefillSignatures.InputTokens].AsSpan<int>();
                processed.CopyTo(tokens[inputIdx..]);
                int pad = _settings.PadTokenId == -1 ? 0 : _settings.PadTokenId;
                tokens[(inputIdx + processed.Length)..].Fill(pad);
            }
            else
            {
                // If not using token as lookup, we must have input_embeddings.
                var embeddingsBuffer = inputs[_prefillSignatures.InputEmbeddings!];
                if (_embeddingLookup is not null) _embeddingLookup.LookupPrefill(processed, embeddingsBuffer, inputIdx);
                else if (executorInputs is null) throw LiteRtLmException.InvalidArgument("Prefill requires inputs when embedding_lookup_ is null.");
                else
                {
                    var (embeddings, _) = GetEmbeddingsFromInputs(executorInputs);
                    CopyOrAssignTensorBuffer(embeddings, embeddingsBuffer);
                }
                if (usePerLayerEmbedding)
                {
                    var perLayerBuffer = inputs[_prefillSignatures.InputPerLayerEmbeddings!];
                    if (_perLayerEmbeddingLookup is not null)
                    {
                        int historySize = GetTokenWindowSize(_perLayerEmbeddingLookup) - 1;
                        if (historySize > 0)
                            _perLayerEmbeddingLookup.LookupPrefill(processed, perLayerBuffer, inputIdx,
                                GetPrecedingTokens(_processedTokens, historySize, numTrailingTokensToSkip: processed.Length));
                        else _perLayerEmbeddingLookup.LookupPrefill(processed, perLayerBuffer, inputIdx);
                    }
                    else if (executorInputs is null)
                        throw LiteRtLmException.InvalidArgument("Prefill requires inputs when per_layer_embedding_lookup_ is null.");
                    else
                    {
                        var (perLayer, _) = GetPerLayerEmbeddingsFromInputs(executorInputs);
                        CopyOrAssignTensorBuffer(perLayer, perLayerBuffer);
                    }
                }
            }
            PrepareAttentionMasks(inputs, _prefillSignatures, startStep, prefillLength + inputIdx);
        }
        // The last token of the input becomes the pending input token, used in the next prefill or decode. Its
        // embeddings are looked up now so that multimodal embeddings are consumed in order.
        var lastInputToken = new TokenData(ids[^1]);
        if (!useTokenAsLookup)
        {
            lastInputToken.Embedding = PopulateLastTokenEmbedding(lastInputToken.Id, ids.Length, _embeddingLookup, executorInputs, GetEmbeddingsFromInputs);
            if (usePerLayerEmbedding)
            {
                int historySize = GetTokenWindowSize(_perLayerEmbeddingLookup) - 1;
                lastInputToken.PerLayerEmbedding = PopulateLastTokenEmbedding(lastInputToken.Id, ids.Length, _perLayerEmbeddingLookup, executorInputs,
                    GetPerLayerEmbeddingsFromInputs, GetPrecedingTokens(_processedTokens, historySize));
            }
        }
        _processedTokens.AddPendingInputToken([lastInputToken]);
        RuntimeState.CurrentStep++;
        if (_prefillSignatures.InputMropePositions is not null)
            RuntimeState.PendingMropePos = mropePositions.IsEmpty ? null : mropePositions[^1];
        if (skipPrefill) return;
        BindTensorsAndRunPrefill(signature, inputs, outputs);
    }

    /// <summary>Port of <c>GetTokenWindowSize</c>.</summary>
    private static int GetTokenWindowSize(EmbeddingLookupManager? lookup) => lookup is null ? 1 : lookup.TextEmbeddingLookup.TokenWindowSize;

    /// <summary>Port of <c>GetPrecedingTokens</c>: up to <paramref name="numTokens"/> token ids before the last
    /// <paramref name="numTrailingTokensToSkip"/> tokens.</summary>
    private static int[] GetPrecedingTokens(ProcessedTokens processedTokens, int numTokens, int numTrailingTokensToSkip = 0, int candidateIndex = 0)
    {
        if (numTokens <= 0) return [];
        int end = processedTokens.TokenCount - numTrailingTokensToSkip;
        if (end <= 0) return [];
        var preceding = new List<int>(numTokens);
        for (int step = Math.Max(0, end - numTokens); step < end; step++)
        {
            var token = processedTokens.GetTokenAtStep(step);
            preceding.Add(candidateIndex >= 0 && candidateIndex < token.Length ? token[candidateIndex] : -1);
        }
        return [.. preceding];
    }

    /// <summary>Port of <c>PopulateLastTokenEmbedding</c>: the last token's embedding from the lookup or, without one,
    /// the last of the <paramref name="numTokens"/> chunks of the inputs' embeddings.</summary>
    private static float[] PopulateLastTokenEmbedding(int tokenId, int numTokens, EmbeddingLookupManager? lookup, ExecutorInputs? inputs,
        Func<ExecutorInputs, (TensorBuffer Embeddings, int PlaceholderTokenId)> getFromInputs, int[]? precedingTokens = null)
    {
        if (lookup is not null)
        {
            if (precedingTokens is not { Length: > 0 }) return lookup.LookupPrefill(tokenId);
            return lookup.LookupPrefill([.. precedingTokens, tokenId]);
        }
        if (inputs is null) throw LiteRtLmException.InvalidArgument("Prefill requires inputs when embedding lookup is null.");
        var (embeddings, _) = getFromInputs(inputs);
        if (numTokens <= 0) return [];
        // GetSpanForChunk(span, num_tokens, num_tokens - 1).
        var span = embeddings.AsSpan<float>()[..(int)(embeddings.PackedSize / sizeof(float))];
        int chunkSize = span.Length / numTokens;
        return span.Slice(chunkSize * (numTokens - 1), chunkSize).ToArray();
    }

    /// <summary>Port of <c>GetEmbeddingsFromInputs</c>: the vision embeddings, else the projected audio embeddings, else
    /// the audio embeddings, with their placeholder token id.</summary>
    private static (TensorBuffer Embeddings, int PlaceholderTokenId) GetEmbeddingsFromInputs(ExecutorInputs inputs)
    {
        if (inputs.VisionEmbeddings is { } vision) return (vision, MultiModalSpecialTokens.Vision);
        if (inputs.ProjectedAudioEmbeddings is { } projected) return (projected, MultiModalSpecialTokens.Audio);
        if (inputs.AudioEmbeddings is { } audio) return (audio, MultiModalSpecialTokens.Audio);
        throw LiteRtLmException.NotFound("No embeddings found in inputs.");
    }

    /// <summary>Port of <c>GetPerLayerEmbeddingsFromInputs</c>.</summary>
    private static (TensorBuffer Embeddings, int PlaceholderTokenId) GetPerLayerEmbeddingsFromInputs(ExecutorInputs inputs)
    {
        if (inputs.VisionPerLayerEmbeddings is { } vision) return (vision, MultiModalSpecialTokens.Vision);
        if (inputs.AudioPerLayerEmbeddings is { } audio) return (audio, MultiModalSpecialTokens.Audio);
        throw LiteRtLmException.NotFound("No per-layer embeddings found in inputs.");
    }

    /// <summary>Port of <c>CopyOrAssignTensorBuffer</c>: copies min(src, dst) bytes and zero-fills the rest of dst.</summary>
    private static void CopyOrAssignTensorBuffer(TensorBuffer src, TensorBuffer dst)
    {
        var from = src.AsBytes()[..(int)src.PackedSize];
        var to = dst.AsBytes()[..(int)dst.PackedSize];
        int n = Math.Min(from.Length, to.Length);
        from[..n].CopyTo(to);
        to[n..].Clear();
    }

    /// <summary>Port of <c>LookupPendingTokenEmbeddings</c>: looks up the embeddings of a pending token that has
    /// none (e.g. a sampled token, or one restored by a rollback).</summary>
    private void LookupPendingTokenEmbeddings(TokenData token)
    {
        if (_prefillSignatures.InputTokens.Length > 0) return;
        if (token.Embedding.Length == 0)
        {
            if (_embeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition("Pending input token requires embedding_lookup_ when input_embeddings are used, but " +
                    "embedding_lookup_ is null.");
            token.Embedding = _embeddingLookup.LookupPrefill(token.Id);
        }
        if (_prefillSignatures.InputPerLayerEmbeddings is not null && token.PerLayerEmbedding.Length == 0)
        {
            if (_perLayerEmbeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition("Pending input token requires per_layer_embedding_lookup_ when required by signature, " +
                    "but per_layer_embedding_lookup_ is null.");
            int historySize = GetTokenWindowSize(_perLayerEmbeddingLookup) - 1;
            if (historySize > 0)
            {
                var next = _processedTokens.GetNextUnprocessedToken();
                // Skipping the pending token (if any) assumes that it is `token` itself: the window must end before it.
                int skip = next.Token.Count > 0 ? 1 : 0;
                if (next.Token.Count > 0 && !next.Token.Any(t => ReferenceEquals(t, token)))
                    throw LiteRtLmException.Internal("Pending token embeddings must be looked up for the pending token itself.");
                token.PerLayerEmbedding = _perLayerEmbeddingLookup.LookupPrefill([.. GetPrecedingTokens(_processedTokens, historySize, skip), token.Id]);
            }
            else token.PerLayerEmbedding = _perLayerEmbeddingLookup.LookupPrefill(token.Id);
        }
    }

    private void BindTensorsAndRunPrefill(string signature, Dictionary<string, TensorBuffer> prefillInputs, Dictionary<string, TensorBuffer> prefillOutputs)
    {
        var inputs = new Dictionary<string, TensorBuffer>(prefillInputs);
        var outputs = new Dictionary<string, TensorBuffer>();
        _state.AddStateBuffers(inputs, outputs);
        foreach (var (n, b) in prefillOutputs) outputs[n] = b;
        RunSignature(signature, inputs, outputs);
        _state.CommitRun();
    }

    private void RunSignature(string signature, Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs)
    {
        PreGraphRunCallback?.Invoke(signature, RuntimeState.CurrentStep, inputs);
        _compiled.Run(signature, inputs, outputs);
        PostGraphRunCallback?.Invoke(signature, RuntimeState.CurrentStep, outputs);
    }

    /// <summary>Port of <c>FillInputBufferWithToken</c>: per token, its id (when <paramref name="writeTokenId"/> or
    /// it has no embedding) or its (per-layer) embedding, zero-padded to the token's stride.</summary>
    private static void FillInputBufferWithToken(IReadOnlyList<TokenData> tokens, TensorBuffer buffer, bool isPerLayerEmbedding = false,
        bool writeTokenId = false)
    {
        if (tokens.Count == 0) throw LiteRtLmException.InvalidArgument("Unprocessed token is null.");
        var bytes = buffer.AsSpan<byte>()[..(int)buffer.PackedSize];
        int stride = bytes.Length / tokens.Count;
        for (int i = 0; i < tokens.Count; i++)
        {
            var slot = bytes.Slice(i * stride, stride);
            var token = tokens[i];
            int sizeToFill;
            if (writeTokenId || token.Embedding.Length == 0)
            {
                sizeToFill = sizeof(int);
                if (stride < sizeToFill) throw LiteRtLmException.Internal("Check failed: stride >= size_to_fill");
                System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(slot, token.Id);
            }
            else
            {
                var embedding = isPerLayerEmbedding ? token.PerLayerEmbedding : token.Embedding;
                var src = System.Runtime.InteropServices.MemoryMarshal.AsBytes(embedding.AsSpan());
                sizeToFill = src.Length;
                if (stride < sizeToFill) throw LiteRtLmException.Internal("Check failed: stride >= size_to_fill");
                src.CopyTo(slot);
            }
            slot[sizeToFill..].Clear();
        }
    }

    /// <summary>Port of <c>PrepareAttentionMasks</c> (masks of the model's global type; no executor metadata yet).</summary>
    private void PrepareAttentionMasks(Dictionary<string, TensorBuffer> buffers, ModelSignatures signatures, int startTimestep, int steps)
    {
        if (signatures.InputAttnMask == null) return;
        ExecutorUtils.InitializeAndFillAttentionMask(buffers[signatures.InputAttnMask], false, startTimestep, steps, _globalMaskType);
        if (signatures.InputAttnMaskLocal != null)
            throw LiteRtLmException.Unimplemented("Local (sliding-window) attention masks need the executor metadata, which is not ported yet.");
    }

    /// <summary>Port of <c>RollBackProcessedTokens</c>: drops processed tokens past the current step.</summary>
    private void RollBackProcessedTokens()
    {
        int step = RuntimeState.CurrentStep;
        if (step == _processedTokens.TokenCount) return;
        var runtimeState = RuntimeState;
        if (step == 0)
        {
            _processedTokens.RollBackToStep(0);
            runtimeState.ClearMrope();
            return;
        }
        var tokenAtStep = _processedTokens.GetTokenAtStep(step - 1);
        _processedTokens.RollBackToStep(step - 1);
        if (step <= runtimeState.MropeDeltaAfterStep.Count)
        {
            runtimeState.MropePositionDelta = runtimeState.MropeDeltaAfterStep[step - 1];
            Truncate(runtimeState.MropeDeltaAfterStep, step);
        }
        if (step <= runtimeState.MropePosHistory.Count) Truncate(runtimeState.MropePosHistory, step);
        if (tokenAtStep.Length > 0)
        {
            if (tokenAtStep.Length != 1) throw LiteRtLmException.Internal("One token per step is expected.");
            // Multimodal input (negative sentinel token ids) cannot become a pending input token.
            if (tokenAtStep[0] >= 0)
            {
                var pendingToken = new TokenData(tokenAtStep[0]);
                LookupPendingTokenEmbeddings(pendingToken);
                _processedTokens.AddPendingInputToken([pendingToken]);
                runtimeState.PendingMropePos = step <= runtimeState.MropePosHistory.Count ? runtimeState.MropePosHistory[step - 1] : null;
            }
            else
            {
                _processedTokens.AddProcessedTokens([tokenAtStep[0]]);
                runtimeState.PendingMropePos = null;
            }
        }
    }

    /// <summary>Port of <c>PrepareFirstPrefillAfterDecode</c> (one output head).</summary>
    private void PrepareFirstPrefillAfterDecode()
    {
        if (!RuntimeState.RanDecode && !_forcePrepareNeeded) return;
        _forcePrepareNeeded = false;
        RuntimeState.RanDecode = false;
    }

    // ---- Decode -------------------------------------------------------------------------------------------

    /// <summary>Port of <c>PrepareFirstDecode</c> (one output head).</summary>
    private void PrepareFirstDecode()
    {
        if (RuntimeState.RanDecode && !_forcePrepareNeeded) return;
        _forcePrepareNeeded = false;
        RuntimeState.RanDecode = true;
    }

    /// <summary>Port of <c>GetTokenToDecode</c>: the given token replaces the pending one when it is set.</summary>
    private ProcessedTokens.StepAndToken GetTokenToDecode(ReadOnlySpan<int> inputTokenIds, ExecutorInputs? inputs = null)
    {
        RollBackProcessedTokens();
        if (!inputTokenIds.IsEmpty)
        {
            if (inputTokenIds.Length != 1) throw LiteRtLmException.Internal("Decode takes one token per output head.");
            if (inputTokenIds[0] >= 0)
            {
                _processedTokens.InvalidatePendingInputToken();
                _processedTokens.AddPendingInputToken([new TokenData(inputTokenIds[0])]);
            }
        }
        // Multimodal embeddings given in the inputs become the pending input token decoding consumes.
        if (inputs is not null && (inputs.VisionEmbeddings ?? inputs.ProjectedAudioEmbeddings ?? inputs.AudioEmbeddings) is not null)
        {
            var (embeddings, placeholder) = GetEmbeddingsFromInputs(inputs);
            var values = embeddings.AsSpan<float>()[..(int)(embeddings.PackedSize / sizeof(float))].ToArray();
            _processedTokens.InvalidatePendingInputToken();
            _processedTokens.AddPendingInputToken([new TokenData(placeholder, values)]);
        }
        // A token without embedding gets its embeddings looked up here.
        var pendingTokens = _processedTokens.GetNextUnprocessedToken().Token;
        for (int i = 0; i < pendingTokens.Count; i++)
        {
            var token = pendingTokens[i];
            if (_signatures.InputEmbeddings is null || token.Embedding.Length != 0) continue;
            if (_embeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition("Decode requires embedding_lookup_ when input_embeddings are used, but embedding_lookup_ is null.");
            token.Embedding = _embeddingLookup.LookupDecode(token.Id);
            if (_signatures.InputPerLayerEmbeddings is not null)
            {
                if (_perLayerEmbeddingLookup is null)
                    throw LiteRtLmException.FailedPrecondition("Decode requires per_layer_embedding_lookup_ when required by signature, but " +
                        "per_layer_embedding_lookup_ is null.");
                int historySize = GetTokenWindowSize(_perLayerEmbeddingLookup) - 1;
                token.PerLayerEmbedding = historySize > 0
                    ? _perLayerEmbeddingLookup.LookupDecode([.. GetPrecedingTokens(_processedTokens, historySize, numTrailingTokensToSkip: 1, candidateIndex: i), token.Id])
                    : _perLayerEmbeddingLookup.LookupDecode(token.Id);
            }
        }
        return _processedTokens.GetNextUnprocessedToken();
    }

    /// <summary>Port of <c>ConsumePendingOrAddProcessedToken</c>.</summary>
    private void ConsumePendingOrAddProcessedToken(IReadOnlyList<TokenData> token)
    {
        if (_processedTokens.TryMarkPendingInputTokenAsProcessed()) return;
        _processedTokens.AddProcessedTokens([.. token.Select(t => t.Id)]);
        RuntimeState.CurrentStep++;
    }

    /// <summary>Port of <c>DecodeInternal</c>: runs the decode signature on one token at step current_step - 1.</summary>
    private void DecodeInternal(IReadOnlyList<TokenData> token, TensorBuffer outputLogits)
    {
        int step = RuntimeState.CurrentStep - 1;
        if (_signatures.InputTokens.Length > 0) FillInputBufferWithToken(token, _decodeInputBuffers[_signatures.InputTokens], writeTokenId: true);
        else
        {
            if (_signatures.InputEmbeddings is null) throw LiteRtLmException.InvalidArgument("Input tokens or embeddings must be provided.");
            FillInputBufferWithToken(token, _decodeInputBuffers[_signatures.InputEmbeddings]);
            if (_signatures.InputPerLayerEmbeddings is not null)
                FillInputBufferWithToken(token, _decodeInputBuffers[_signatures.InputPerLayerEmbeddings], isPerLayerEmbedding: true);
        }
        var pos = _decodeInputBuffers[_signatures.InputPositions];
        var posDims = pos.TensorType.Layout.Dimensions;
        if (posDims[0] != 1) throw LiteRtLmException.Internal("Decode positions for several output heads are not ported yet.");
        pos.AsSpan<int>()[0] = step;
        {
            var runtimeState = RuntimeState;
            var pendingMrope = runtimeState.PendingMropePos;
            // Always clear pending_mrope_pos on decode so asymmetric prefill / decode signatures cannot leak it.
            runtimeState.PendingMropePos = null;
            if (_signatures.InputMropePositions is string mropeName)
            {
                var mropeBuf = _decodeInputBuffers[mropeName];
                int stride = ValidateMropeBuffer(mropeBuf);
                var mrope = mropeBuf.AsSpan<int>();
                int defaultPos = step + runtimeState.MropePositionDelta;
                var mropePos = pendingMrope ?? new MropePosition(defaultPos, defaultPos, defaultPos);
                for (int i = 0; i < stride; i++)
                {
                    mrope[i] = mropePos.T;
                    mrope[stride + i] = mropePos.H;
                    mrope[2 * stride + i] = mropePos.W;
                }
                if (step >= 0)
                {
                    while (runtimeState.MropePosHistory.Count < step)
                    {
                        int p = runtimeState.MropePosHistory.Count + runtimeState.MropePositionDelta;
                        runtimeState.MropePosHistory.Add(new MropePosition(p, p, p));
                    }
                    if (runtimeState.MropePosHistory.Count == step) runtimeState.MropePosHistory.Add(mropePos);
                    else runtimeState.MropePosHistory[step] = mropePos;
                    while (runtimeState.MropeDeltaAfterStep.Count <= step) runtimeState.MropeDeltaAfterStep.Add(runtimeState.MropePositionDelta);
                    runtimeState.MropeDeltaAfterStep[step] = runtimeState.MropePositionDelta;
                }
            }
        }
        PrepareAttentionMasks(_decodeInputBuffers, _signatures, step, 1);
        var inputs = new Dictionary<string, TensorBuffer>(_decodeInputBuffers);
        var outputs = new Dictionary<string, TensorBuffer>(_decodeOutputBuffers) { [_signatures.OutputLogits] = outputLogits };
        _state.AddStateBuffers(inputs, outputs);
        RunSignature(ExecutorUtils.DecodeSignatureRunner, inputs, outputs);
        _state.CommitRun();
    }

    /// <summary>
    /// Port of <c>DecodeLogits</c>: feeds the pending token (or <paramref name="inputTokenIds"/>[0] when given) and
    /// returns the logits buffer ([1, 1, vocab]), owned by the executor and overwritten by the next decode.
    /// </summary>
    public TensorBuffer DecodeLogits(ReadOnlySpan<int> inputTokenIds = default)
    {
        long start = Stopwatch.GetTimestamp();
        var logits = DecodeLogitsImpl(inputTokenIds);
        Stats.AccumulateLogitsStep(Stopwatch.GetElapsedTime(start));
        return logits;
    }

    /// <summary>Port of <c>DecodeLogits(inputs)</c>: decodes the inputs' token id, or the vision / audio embeddings they
    /// carry, or the pending token.</summary>
    public TensorBuffer DecodeLogits(ExecutorInputs inputs)
    {
        long start = Stopwatch.GetTimestamp();
        var logits = DecodeLogitsImpl(inputs.TokenIds, inputs: inputs);
        Stats.AccumulateLogitsStep(Stopwatch.GetElapsedTime(start));
        return logits;
    }

    private TensorBuffer DecodeLogitsImpl(ReadOnlySpan<int> inputTokenIds, Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder = null,
        ExecutorInputs? inputs = null)
    {
        var logits = _decodeOutputBuffers[_signatures.OutputLogits];
        bool lastRunIsDecode = RuntimeState.RanDecode;
        PrepareFirstDecode();
        var stepAndToken = GetTokenToDecode(inputTokenIds, inputs);
        if (stepAndToken.Token.Count == 0) throw LiteRtLmException.FailedPrecondition("There is no token to decode: prefill first.");
        DecodeInternal(stepAndToken.Token, logits);
        ConsumePendingOrAddProcessedToken(stepAndToken.Token);
        if (constrainedDecoder is not null)
        {
            // The constraint state only advances with decode ids: the token fed by the first step after a prefill
            // comes from the prompt.
            if (lastRunIsDecode) constrainedDecoder.UpdateState([.. stepAndToken.Token.Select(t => t.Id)]);
            var dims = logits.TensorType.Layout.Dimensions;
            if (dims.Length != 3 || dims[1] != 1) throw LiteRtLmException.Internal("Only support logits with dimensions [batch_size, 1, vocab_size].");
            if (logits.TensorType.ElementType != ElementType.Float32)
                throw LiteRtLmException.Unimplemented("Constrained decoding of non-float32 logits is not ported.");
            constrainedDecoder.ProcessLogits(logits.AsSpan<float>(), dims[0], dims[2]);
        }
        RuntimeState.CurrentStep++;
        return logits;
    }

    /// <summary>
    /// Port of <c>Decode(decode_params)</c> without speculation: decodes one step, samples the next token with the
    /// runtime config's sampler parameters and makes it the pending token. Returns the tokens per output head.
    /// </summary>
    public int[][] Decode(RandomState? randomState = null, Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder = null)
    {
        long start = Stopwatch.GetTimestamp();
        var logits = DecodeLogitsImpl(default, constrainedDecoder);
        var dims = logits.TensorType.Layout.Dimensions;
        if (dims.Length != 3) throw LiteRtLmException.Internal("Output logits must be (batch, seq, vocab)");
        var ids = new int[dims[0] * dims[1]];
        SampleLogits(logits, ids, randomState);
        Stats.AccumulatePlainStep(Stopwatch.GetElapsedTime(start));
        bool invalid = false;
        for (int i = 0; i < ids.Length; i++)
            if (ids[i] < 0) { invalid = true; ids[i] = 0; }
        if (invalid && _settings.AdvancedSettings?.ErrorOnInvalidSampledTokenId == true)
            throw LiteRtLmException.Internal("Invalid decode and sample result. The sampled token is negative. This is caused by invalid " +
                "sampling or sampling from an invalid logits tensor, usually an overflowed logits tensor.");
        var output = new int[dims[0]][];
        for (int b = 0; b < dims[0]; b++) output[b] = ids.AsSpan(b * dims[1], dims[1]).ToArray();
        _processedTokens.AddPendingInputToken([.. output.Select(row => new TokenData(row[^1]))]);
        return output;
    }

    /// <summary>Port of <c>ResolveExecutorSamplerParams</c>: greedy unless the runtime config sets parameters.</summary>
    private SamplerParameters ResolveSamplerParams() =>
        RuntimeConfig.SamplerParams is { Type: not SamplerParameters.Types.Type.Unspecified } p ? p : SamplerParamsUtil.GreedySamplerParams();

    /// <summary>Port of <c>SampleLogits</c> (CPU sampler).</summary>
    private void SampleLogits(TensorBuffer logits, Span<int> ids, RandomState? randomState)
    {
        var p = ResolveSamplerParams();
        if (_sampler == null)
        {
            var n = SamplerParamsUtil.NormalizeSamplerParams(p);
            _sampler = TopPSampler.Create(n.K, n.P, n.Temperature, RuntimeConfig.OutputHeads ?? 1, 1, n.ComputeExactLogProbs);
        }
        int heads = RuntimeConfig.OutputHeads ?? 1;
        if (_samplingUniforms.Length != heads) _samplingUniforms = new float[heads];
        SamplerParamsUtil.DrawSamplingUniforms(p, randomState?.Sampling, _samplingUniforms);
        var l = logits.TensorType.ElementType == ElementType.Float32 ? logits.AsSpan<float>() : throw LiteRtLmException.InvalidArgument("Unsupported logits data type for sampler.");
        _sampler.SampleToIdAndScore(l, ids, default, _samplingUniforms);
    }

    /// <summary>Port of <c>UpdateRuntimeConfig</c>.</summary>
    public void UpdateRuntimeConfig(RuntimeConfig config)
    {
        RuntimeConfig = config;
        _sampler?.UpdateConfig(ResolveSamplerParams(), config.OutputHeads ?? 1);
    }

    /// <summary>Port of <c>SetCurrentStep</c>.</summary>
    public void SetCurrentStep(int newStep)
    {
        int oldStep = RuntimeState.CurrentStep;
        if (oldStep == newStep) return;
        int maxStep = _processedTokens.TokenCount;
        if (newStep > maxStep) throw LiteRtLmException.InvalidArgument($"New step cannot be greater than the max step: {maxStep}");
        if (newStep < 0) throw LiteRtLmException.InvalidArgument("New step cannot be negative.");
        void RestoreMropeState(int targetStep, bool restorePending)
        {
            var runtimeState = RuntimeState;
            if (targetStep > 0 && runtimeState.MropeDeltaAfterStep.Count > 0)
                runtimeState.MropePositionDelta = runtimeState.MropeDeltaAfterStep[Math.Min(targetStep, runtimeState.MropeDeltaAfterStep.Count) - 1];
            // The delta / position histories stay untrimmed: ProcessedTokens rolls back lazily (RollBackProcessedTokens).
            runtimeState.PendingMropePos = restorePending && targetStep > 0 && targetStep <= runtimeState.MropePosHistory.Count
                ? runtimeState.MropePosHistory[targetStep - 1] : null;
        }
        if (newStep == maxStep)
        {
            RuntimeState.CurrentStep = newStep;
            RestoreMropeState(newStep, restorePending: _processedTokens.GetNextUnprocessedToken().Token.Count > 0);
            return;
        }
        if (newStep == 0)
        {
            Reset();
            return;
        }
        RuntimeState.CurrentStep = newStep;
        RestoreMropeState(newStep, restorePending: true);
    }

    /// <summary>The saved context of the executor (LlmProcessedContext): processed tokens and decode state.</summary>
    public sealed class SavedContext
    {
        internal ProcessedTokens Tokens = new();
        internal bool RanDecode;
        internal RuntimeState Mrope = new();
    }

    /// <summary>Port of <c>SaveContext</c>.</summary>
    /// <remarks>Port note: upstream also clones local (sliding-window) and recurrent state; the port's executor has
    /// neither (global-attention KV caches keep entries before the step intact, so restoring the step is enough).</remarks>
    public SavedContext SaveContext()
    {
        var saved = new SavedContext { Tokens = _processedTokens.Clone(), RanDecode = RuntimeState.RanDecode };
        saved.Mrope.CopyMropeFrom(RuntimeState);
        return saved;
    }

    /// <summary>Port of <c>RestoreContext(ProcessedContext)</c>.</summary>
    public void RestoreContext(SavedContext context)
    {
        _processedTokens = context.Tokens.Clone();
        RuntimeState.CurrentStep = _processedTokens.TokenCount;
        RuntimeState.RanDecode = context.RanDecode;
        RuntimeState.CopyMropeFrom(context.Mrope);
        _forcePrepareNeeded = false;
    }

    /// <summary>LlmContext: everything a session owns on the shared executor (processed tokens, KV state, runtime
    /// config and state).</summary>
    public sealed class LlmContext
    {
        internal ProcessedTokens Tokens = new();
        internal Dictionary<string, byte[]>? State;
        internal RuntimeConfig Config = new();
        internal int CurrentStep;
        internal bool RanDecode;
        /// <summary>The mRoPE fields of the context's runtime state.</summary>
        internal RuntimeState Mrope = new();
    }

    /// <summary>A fresh context with <paramref name="config"/> (what a new session's context handler holds).</summary>
    public static LlmContext CreateContext(RuntimeConfig config) => new() { Config = config };

    /// <summary>Port of <c>CloneContext</c>.</summary>
    public LlmContext CloneContext()
    {
        var context = new LlmContext
        {
            Tokens = _processedTokens.Clone(),
            State = _state.CloneActive(),
            Config = new RuntimeConfig { SamplerParams = RuntimeConfig.SamplerParams?.Clone(), OutputHeads = RuntimeConfig.OutputHeads },
            CurrentStep = RuntimeState.CurrentStep,
            RanDecode = RuntimeState.RanDecode,
        };
        context.Mrope.CopyMropeFrom(RuntimeState);
        return context;
    }

    /// <summary>A deep copy of a saved context.</summary>
    public static LlmContext CopyContext(LlmContext c)
    {
        var copy = new LlmContext
        {
            Tokens = c.Tokens.Clone(),
            State = c.State?.ToDictionary(kv => kv.Key, kv => (byte[])kv.Value.Clone()),
            Config = new RuntimeConfig { SamplerParams = c.Config.SamplerParams?.Clone(), OutputHeads = c.Config.OutputHeads },
            CurrentStep = c.CurrentStep,
            RanDecode = c.RanDecode,
        };
        copy.Mrope.CopyMropeFrom(c.Mrope);
        return copy;
    }

    /// <summary>Port of <c>RestoreContext(LlmContext)</c>: a context past step 0 brings its state back, otherwise
    /// the executor is reset.</summary>
    public void RestoreContext(LlmContext context)
    {
        UpdateRuntimeConfig(context.Config);
        if (context.CurrentStep > 0 && context.State is not null)
        {
            _processedTokens = context.Tokens.Clone();
            RuntimeState.CurrentStep = context.CurrentStep;
            RuntimeState.RanDecode = context.RanDecode;
            RuntimeState.CopyMropeFrom(context.Mrope);
            _state.RestoreActive(context.State);
        }
        else Reset();
        _forcePrepareNeeded = true;
    }

    /// <summary>Port of <c>Reset</c>.</summary>
    public void Reset()
    {
        RuntimeState.CurrentStep = 0;
        RuntimeState.RanDecode = false;
        RuntimeState.ClearMrope();
        _processedTokens = new ProcessedTokens();
        _forcePrepareNeeded = false;
        _state.Reset();
    }

    public void Dispose()
    {
        foreach (var b in _decodeInputBuffers.Values) b.Dispose();
        foreach (var b in _decodeOutputBuffers.Values) b.Dispose();
        foreach (var m in _prefillInputBuffers.Values) foreach (var b in m.Values) b.Dispose();
        foreach (var m in _prefillOutputBuffers.Values) foreach (var b in m.Values) b.Dispose();
        _state.Dispose();
        _compiled.Dispose();
        _embeddingLookup?.Dispose();
        _perLayerEmbeddingLookup?.Dispose();
    }
}
