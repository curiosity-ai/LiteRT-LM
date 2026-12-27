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
// Speculative decoding: the MTP drafter (loaded at creation when the engine's mode is not Off, otherwise on the first
// speculative step from the model resources), the SpeculativeDecodingController (On / Adaptive), the rounds of Decode and
// VerifyDraft with the draft verifier of the model's verify signatures.
// LlmLiteRtCompiledModelExecutorDynamic (CreateDynamic): models whose prefill / decode inputs and KV cache have dynamic
// dimensions; the KV cache grows with the context (LitertState::Resize), a prefill runs in chunks of
// prefill_chunk_size, a decode into a full cache adds kv_increment_size entries.
// Port note: upstream's Base / Static / Dynamic classes are one class here; the dynamic-shape executor is the same
// class in its dynamic mode, whose Prefill, PrefillInternal, DecodeInternal and Reset follow the Dynamic overrides.
// Executor metadata (from the model resources): the global / local attention mask types and sliding window
// (GetAttentionMaskParams; ring-buffer local masks for sliding-window KV caches) and the state buffers of the
// LitertState (MetadataBasedCreate). The resources also give the external weights (SetExternalWeightOptions).
// Several output heads (a decode signature whose logits have a batch dimension > 1): the decode state (decode_state_, a
// LitertState of the decode signature with one batch entry per head) takes the prefill state broadcast to every head on
// the first decode (PrepareFirstDecode, with ProcessedTokens::BroadcastTokenCandidates), and the first prefill after a
// decode selects head 0 back into the batch-1 state (PrepareFirstPrefillAfterDecode, ReduceTokenCandidates).
// LoRA: the LoRA inputs (lora_util.h IsLoRABufferInputName) get no decode / prefill buffers of their own; every graph
// run binds the buffers of the LoRA of the current context (LoraManager, created by the first LoadLoRA, for the decode
// signature) or, without one, zero LoRA weights and the lora_param_tensor channel range (BindZeroLoRABuffers). The
// LoRA id belongs to the processed context (CreateNewProcessedContext(lora_id), cloned / saved / restored with it).
// Port note: upstream's open-source build strips the block of RunSignature that binds the LoRA manager's buffers
// ("internal-only LoRA manager"), along with LoadLoRA / UseLoRA of the LLM executor and the lora id of cloned / saved
// contexts; the litert-lm-api wheel the goldens come from applies a session's LoRA, and the port follows it (see
// tools/golden/make_lora_golden.py). Bound buffers are not duplicated per run (upstream duplicates the handles), so
// that graph runs do not allocate.
// Not ported yet: samplers that handle the decode input.
using System.Diagnostics;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Util;
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic</c> and (<see cref="CreateDynamic"/>)
/// <c>LlmLiteRtCompiledModelExecutorDynamic</c>.</summary>
public sealed class LlmLiteRtCompiledModelExecutor : LlmExecutor
{
    private readonly LlmExecutorSettings _settings;
    private readonly Model _model;
    private readonly CompiledModel _compiled;
    private LitertState _state;
    // decode_state_: the decode signature's state with one batch entry per output head (null with one head).
    private readonly LitertState? _decodeState;
    // LlmLiteRtCompiledModelExecutorDynamic: kv_increament_size_, prefill_chunk_size_.
    private readonly bool _dynamic;
    private readonly int _kvIncrementSize;
    private readonly int _prefillChunkSize;
    private readonly ModelSignatures _signatures;
    private readonly ModelSignatures _prefillSignatures;
    private readonly SortedDictionary<int, string> _prefillSignatureMap;
    private readonly Dictionary<string, TensorBuffer> _decodeInputBuffers;
    private readonly Dictionary<string, TensorBuffer> _decodeOutputBuffers;
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _prefillInputBuffers = [];
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _prefillOutputBuffers = [];
    // Port of executor_metadata_ (from the resources, when they have it) and the attention mask parameters it gives
    // (GetAttentionMaskParams; port note: computed once, the metadata does not change).
    private ExecutorMetadata? _executorMetadata;
    private AttentionMaskParams _attnParams = new();
    private readonly EmbeddingLookupManager? _embeddingLookup;
    private readonly EmbeddingLookupManager? _perLayerEmbeddingLookup;
    private ProcessedTokens _processedTokens = new();
    private Sampler? _sampler;
    private float[] _samplingUniforms = [];
    private bool _forcePrepareNeeded;
    private readonly LiteRT.Environment _env;
    private readonly Options _options;
    /// <summary>ModelResources::GetTFLiteModel: the models of the file by model type; null without resources.</summary>
    private readonly Func<string, Model?>? _getModel;
    // The model resources the executor was created from (for the drafter's external weights), or null.
    private ModelResources? _resources;
    private LlmLiteRtMtpDrafter? _mtpDrafter;
    private LlmLiteRtDraftVerifier? _draftVerifier;
    /// <summary>mtp_primed_: the last step was a committed speculative round, whose verify pass holds the activations
    /// of the pending token.</summary>
    private bool _mtpPrimed;
    private readonly SpeculativeDecodingController _speculativeDecodingController;
    // The LoRAs loaded with LoadLoRA (lora_manager_; null until the first), the LoRA id of the current context
    // (llm_context_->processed_context().lora_id()) and zero_lora_buffers_by_signature_.
    private LoraManager? _loraManager;
    private uint? _loraId;
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _zeroLoraBuffersBySignature = new(StringComparer.Ordinal);

    public RuntimeState RuntimeState { get; } = new();
    public RuntimeConfig RuntimeConfig { get; private set; } = new();
    /// <summary>The accumulated executor statistics since creation (executor_stats_, GetCumulativeExecutorStats).</summary>
    public ExecutorStats Stats { get; } = new() { ModuleName = ExecutorStats.LlmModuleName };

    /// <summary>executor_stats_at_reset_: <see cref="Stats"/> at the last <see cref="ResetExecutorStats"/>.</summary>
    private ExecutorStats _statsAtReset = new() { ModuleName = ExecutorStats.LlmModuleName };

    /// <summary>Port of <c>GetExecutorStats</c>: the statistics accumulated since creation or the last
    /// <see cref="ResetExecutorStats"/>; null when there are none.</summary>
    public override ExecutorStats? GetExecutorStats()
    {
        var stats = ExecutorStats.Subtract(Stats, _statsAtReset);
        return stats.IsEmpty ? null : stats;
    }

    /// <summary>Port of <c>ResetExecutorStats</c>: restarts <see cref="GetExecutorStats"/> from empty statistics (the
    /// cumulative <see cref="Stats"/> are kept).</summary>
    public override void ResetExecutorStats() => _statsAtReset = Stats.Snapshot();

    /// <summary>Port of <c>GetCumulativeExecutorStats</c>: a copy of the statistics accumulated since creation.</summary>
    public override ExecutorStats? GetCumulativeExecutorStats() => Stats.Snapshot();

    /// <summary>Called before / after each graph run with (signature, current step, buffers): upstream's
    /// pre_graph_run_callback_ / post_graph_run_callback_.</summary>
    public Action<string, int, IReadOnlyDictionary<string, TensorBuffer>>? PreGraphRunCallback { get; set; }
    public Action<string, int, IReadOnlyDictionary<string, TensorBuffer>>? PostGraphRunCallback { get; set; }

    /// <summary>The logits a CPU sampling saw (after the constrained decoder processed them), its uniforms, the sampled ids
    /// and the sampler parameters.</summary>
    internal delegate void SamplingCallback(ReadOnlySpan<float> logits, ReadOnlySpan<float> uniforms, ReadOnlySpan<int> ids, SamplerParameters samplerParams);

    /// <summary>
    /// Called after each sampling of <see cref="SampleLogits"/>.
    /// Port note: no upstream counterpart; the golden tests use it to check, on SIMD tiers other than the recording's,
    /// that a token where the port's text leaves upstream's was a near-tie in the port's logits.
    /// </summary>
    internal SamplingCallback? PostSamplingCallback { get; set; }

    private LlmLiteRtCompiledModelExecutor(LlmExecutorSettings settings, Model model, CompiledModel compiled, LitertState state,
        ModelSignatures signatures, ModelSignatures prefillSignatures, SortedDictionary<int, string> prefillMap,
        Dictionary<string, TensorBuffer> decodeInputs, Dictionary<string, TensorBuffer> decodeOutputs,
        EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, LiteRT.Environment env, Options options,
        Func<string, Model?>? getModel, bool dynamic = false, int kvIncrementSize = 0, int prefillChunkSize = -1, LitertState? decodeState = null,
        int outputBatchSize = 1)
    {
        _decodeState = decodeState;
        // The runtime config starts with one output head per batch entry of the decode signature.
        RuntimeConfig = new RuntimeConfig { OutputHeads = outputBatchSize };
        _dynamic = dynamic;
        _kvIncrementSize = kvIncrementSize;
        _prefillChunkSize = prefillChunkSize;
        _settings = settings;
        _env = env;
        _options = options;
        _getModel = getModel;
        // Steps that request no mode follow the creation-time configuration: the engine's mode if the drafter is loaded
        // at creation (with resources), plain decoding otherwise.
        _speculativeDecodingController = new SpeculativeDecodingController(settings.AdvancedSettings?.MtpGatingConfig,
            getModel is not null ? settings.EffectiveSpeculativeDecodingMode : SpeculativeDecodingMode.Off);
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

    public override LlmExecutorSettings Settings => _settings;
    public override ProcessedTokens ProcessedTokens => _processedTokens;

    /// <summary>Port of <c>ExecutorBackendName</c>.</summary>
    public override string ExecutorBackendName => "LiteRT Compiled Model";
    public int NumEntries => _state.NumEntries;

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Create</c>. The embedding lookups (from
    /// <c>InitializeEmbeddingLookups</c>, see <see cref="ExecutorUtils.InitializeEmbeddingLookups"/>) fill the
    /// embedding inputs of models without a token input; the executor owns them. <paramref name="getModel"/> gives the
    /// model resources' TFLite models by model type (the MTP drafter, tf_lite_mtp_drafter); null without resources.
    /// <paramref name="resources"/> (upstream's <c>ModelResources&amp;</c>) supplies the models' external weights
    /// (SetExternalWeightOptions) and, when <paramref name="getModel"/> is null, the other models.</summary>
    public static LlmLiteRtCompiledModelExecutor Create(LlmExecutorSettings settings, LiteRT.Environment env, Model model,
        EmbeddingLookupManager? embeddingLookup = null, EmbeddingLookupManager? perLayerEmbeddingLookup = null, Func<string, Model?>? getModel = null,
        ModelResources? resources = null)
    {
        if (settings.Backend != Backend.Cpu && settings.Backend != Backend.Unspecified)
            throw LiteRtLmException.Unimplemented($"Backend {settings.Backend} is not ported yet; use the CPU.");
        var options = CreateCpuOptions(settings);
        getModel ??= resources is null ? null : resources.TryGetTFLiteModel;
        return CreateStatic(settings, env, model, Compile(env, model, options, resources), options, embeddingLookup, perLayerEmbeddingLookup, getModel,
            resources);
    }

    /// <summary>The resources and, when they have one, their executor metadata
    /// (InitializeAuxiliaryExecutorComponents).</summary>
    private void SetResources(ModelResources? resources)
    {
        _resources = resources;
        _executorMetadata = GetExecutorMetadata(resources);
        _attnParams = ExecutorUtils.GetAttentionMaskParams(_executorMetadata);
    }

    /// <summary>The executor metadata of the resources, or null without resources or metadata.</summary>
    private static ExecutorMetadata? GetExecutorMetadata(ModelResources? resources)
    {
        if (resources is null) return null;
        try
        {
            return resources.GetExecutorMetadata();
        }
        catch (LiteRtLmException)
        {
            return null;
        }
    }

    /// <summary>CompiledModel::Create after SetExternalWeightOptions(resources, TF_LITE_PREFILL_DECODE, options).</summary>
    private static CompiledModel Compile(LiteRT.Environment env, Model model, Options options, ModelResources? resources) =>
        ExecutorUtils.CompileWithExternalWeights(env, model, options, resources, "tf_lite_prefill_decode");

    /// <summary>Port of <c>CreateCompilationOptions</c> for the CPU (with the gated delta net custom ops registered): the
    /// CPU options, the runtime options (compressed zero points, delegate clustering, profiling) and the selected
    /// signatures of <paramref name="settings"/>.</summary>
    internal static Options CreateCpuOptions(LlmExecutorSettings settings)
    {
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        LiteRT.Experimental.GatedDeltaNet.GatedDeltaNetCustomOps.RegisterGatedDeltaNetCustomOps(options);
        ExecutorUtils.SetCpuOptions(options.Cpu, settings.NumThreads);
        if (settings.ExactRequantization is bool exact) options.Cpu.ExactRequantization = exact;
        var advanced = settings.AdvancedSettings ?? new AdvancedSettings();
        options.Runtime.SetCompressQuantizationZeroPoints(true);
        options.Runtime.SetDisableDelegateClustering(advanced.DisableDelegateClustering);
        if (advanced.EnableProfiling) options.Runtime.SetEnableProfiling(true);
        // Port note: an invalid selection (empty or repeated keys) throws LiteRT's LiteRtException, like the other LiteRT
        // errors the executors pass on (upstream: an InvalidArgument status).
        if (settings.SelectedSignatures.Count > 0) options.Runtime.SetSelectedSignatures(settings.SelectedSignatures);
        return options;
    }

    /// <summary>Port of <c>CreateCpuOrGpuLlmLiteRtCompiledModelExecutor</c> (llm_litert_compiled_model_executor_factory.cc)
    /// on the CPU: the dynamic-shape executor for a model whose prefill KV cache and sequence length are dynamic, the
    /// static one otherwise. The model is compiled once.</summary>
    public static LlmLiteRtCompiledModelExecutor CreateForModel(LlmExecutorSettings settings, LiteRT.Environment env, Model model,
        EmbeddingLookupManager? embeddingLookup = null, EmbeddingLookupManager? perLayerEmbeddingLookup = null, Func<string, Model?>? getModel = null,
        ModelResources? resources = null)
    {
        if (settings.Backend != Backend.Cpu && settings.Backend != Backend.Unspecified)
            throw LiteRtLmException.Unimplemented($"Backend {settings.Backend} is not ported yet; use the CPU.");
        var options = CreateCpuOptions(settings);
        getModel ??= resources is null ? null : resources.TryGetTFLiteModel;
        var compiled = Compile(env, model, options, resources);
        bool isDynamic;
        try
        {
            isDynamic = DynamicShapes.IsDynamicModel(model, compiled);
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
        return isDynamic
            ? CreateDynamic(settings, env, model, compiled, options, embeddingLookup, perLayerEmbeddingLookup, getModel, resources)
            : CreateStatic(settings, env, model, compiled, options, embeddingLookup, perLayerEmbeddingLookup, getModel, resources);
    }

    private static LlmLiteRtCompiledModelExecutor CreateStatic(LlmExecutorSettings settings, LiteRT.Environment env, Model model, CompiledModel compiled,
        Options options, EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, Func<string, Model?>? getModel,
        ModelResources? resources)
    {
        LitertState? decodeState = null;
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
            var state = LitertState.Create(compiled, model, prefillKey, GetExecutorMetadata(resources), LitertState.AllocationPolicy.Inplace,
                batchSize: 1, clear);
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
            int batchSize = logitsDims[0];
            bool loadMtpDrafter = LoadsMtpDrafterAtCreation(settings, getModel);
            if (loadMtpDrafter && batchSize != 1)
                throw LiteRtLmException.Internal("Check failed: batch_size == 1: Speculative decoding (MTP) only supports a single output head.");
            // A decode batch larger than 1 gets decode-only KV cache buffers.
            if (batchSize > 1)
                decodeState = LitertState.Create(compiled, model, ExecutorUtils.DecodeSignatureRunner, GetExecutorMetadata(resources),
                    LitertState.AllocationPolicy.Inplace, batchSize, clear);
            var prefillSig = model.GetSignature(prefillKey);
            var prefillSignatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(prefillSig.InputNames, prefillSig.OutputNames, strict: false);
            var prefillMap = ExecutorUtils.GetPrefillRunnerSetFromModel(model, compiled, ExecutorUtils.PrefillSignatureRunner,
                prefillSignatures.InputPositions, selected);
            if (prefillMap.Count == 0) throw LiteRtLmException.Internal("No prefill runner available.");
            var executor = new LlmLiteRtCompiledModelExecutor(settings, model, compiled, state, signatures, prefillSignatures, prefillMap, decodeInputs,
                decodeOutputs, embeddingLookup, perLayerEmbeddingLookup, env, options, getModel, decodeState: decodeState, outputBatchSize: batchSize);
            executor.SetResources(resources);
            executor._draftVerifier = LlmLiteRtDraftVerifier.Create(model, compiled, ExecutorUtils.DecodeSignatureRunner, state, settings,
                embeddingLookup, perLayerEmbeddingLookup, executor.RunSignature, executor._executorMetadata);
            // Created after the executor, so that the drafter's verify passes run with the executor's pass runner.
            if (loadMtpDrafter) executor._mtpDrafter = executor.CreateMtpDrafter();
            return executor;
        }
        catch
        {
            decodeState?.Dispose();
            compiled.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorDynamic::Create</c>: a model with "prefill" and "decode"
    /// signatures whose sequence and KV-cache dimensions are dynamic.</summary>
    public static LlmLiteRtCompiledModelExecutor CreateDynamic(LlmExecutorSettings settings, LiteRT.Environment env, Model model,
        EmbeddingLookupManager? embeddingLookup = null, EmbeddingLookupManager? perLayerEmbeddingLookup = null, Func<string, Model?>? getModel = null,
        ModelResources? resources = null)
    {
        if (settings.Backend != Backend.Cpu && settings.Backend != Backend.Unspecified)
            throw LiteRtLmException.Internal("LlmLiteRtCompiledModelExecutorDynamic only supports CPU backend.");
        var options = CreateCpuOptions(settings);
        getModel ??= resources is null ? null : resources.TryGetTFLiteModel;
        return CreateDynamic(settings, env, model, Compile(env, model, options, resources), options, embeddingLookup, perLayerEmbeddingLookup,
            getModel, resources);
    }

    private static LlmLiteRtCompiledModelExecutor CreateDynamic(LlmExecutorSettings settings, LiteRT.Environment env, Model model, CompiledModel compiled,
        Options options, EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, Func<string, Model?>? getModel,
        ModelResources? resources)
    {
        try
        {
            if (settings.Backend != Backend.Cpu && settings.Backend != Backend.Unspecified)
                throw LiteRtLmException.Internal("LlmLiteRtCompiledModelExecutorDynamic only supports CPU backend.");
            int kvIncrementSize = settings.KvIncrementSize;
            int prefillChunkSize = settings.PrefillChunkSize;
            if (kvIncrementSize <= 0) throw LiteRtLmException.Internal("KV increment size must be greater than 0.");
            var decodeSig = model.GetSignature(ExecutorUtils.DecodeSignatureRunner);
            var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(decodeSig.InputNames, decodeSig.OutputNames);
            var logitsDims = compiled.GetOutputTensorType(ExecutorUtils.DecodeSignatureRunner, signatures.OutputLogits).Layout.Dimensions;
            if (logitsDims.Length != 3) throw LiteRtLmException.Internal("Output logits must be (batch, seq, vocab)");
            if (logitsDims[0] != 1) throw LiteRtLmException.Internal("Only support batch size 1 for now.");
            bool clear = settings.AdvancedSettings?.ClearKvCacheBeforePrefill ?? true;
            var state = LitertState.Create(compiled, model, DynamicPrefillSignature, GetExecutorMetadata(resources), LitertState.AllocationPolicy.Inplace,
                batchSize: 1, clear);
            var decodeInputs = new Dictionary<string, TensorBuffer>();
            foreach (var n in decodeSig.InputNames)
            {
                if (IsLoRABufferInputName(n) || state.Contains(n)) continue;
                // The attention mask is created at every decode, for the current KV cache size.
                if (signatures.InputAttnMask is string mask && n.StartsWith(mask, StringComparison.Ordinal)) continue;
                decodeInputs[n] = compiled.CreateInputBuffer(ExecutorUtils.DecodeSignatureRunner, n);
            }
            var decodeOutputs = new Dictionary<string, TensorBuffer>();
            foreach (var n in decodeSig.OutputNames)
            {
                if (state.Contains(n)) continue;
                decodeOutputs[n] = compiled.CreateOutputBuffer(ExecutorUtils.DecodeSignatureRunner, n);
            }
            var prefillSig = model.GetSignature(DynamicPrefillSignature);
            var prefillSignatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(prefillSig.InputNames, prefillSig.OutputNames, strict: false);
            bool loadMtpDrafter = LoadsMtpDrafterAtCreation(settings, getModel);
            var executor = new LlmLiteRtCompiledModelExecutor(settings, model, compiled, state, signatures, prefillSignatures, [], decodeInputs,
                decodeOutputs, embeddingLookup, perLayerEmbeddingLookup, env, options, getModel, dynamic: true, kvIncrementSize, prefillChunkSize);
            executor.SetResources(resources);
            executor._draftVerifier = LlmLiteRtDraftVerifier.Create(model, compiled, ExecutorUtils.DecodeSignatureRunner, state, settings,
                embeddingLookup, perLayerEmbeddingLookup, executor.RunSignature, executor._executorMetadata);
            if (loadMtpDrafter) executor._mtpDrafter = executor.CreateMtpDrafter();
            return executor;
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
    }

    /// <summary>The prefill signature of a dynamic-shape model (kPrefillSignatureRunner).</summary>
    private const string DynamicPrefillSignature = "prefill";

    private static bool IsLoRABufferInputName(string name) => LoraUtil.IsLoRABufferInputName(name);

    /// <summary>Port of <c>LoadsMtpDrafterAtCreation</c>.</summary>
    private static bool LoadsMtpDrafterAtCreation(LlmExecutorSettings settings, Func<string, Model?>? getModel) =>
        getModel is not null && settings.EffectiveSpeculativeDecodingMode != SpeculativeDecodingMode.Off;

    /// <summary>The settings the MTP drafter compiles with (LlmLiteRtMtpDrafter::Create): the selected signatures name
    /// signatures of the base model; the drafter model has its own, and compiles all of them.</summary>
    internal static LlmExecutorSettings DrafterSettings(LlmExecutorSettings settings)
    {
        var drafterSettings = settings.Clone();
        drafterSettings.SelectedSignatures = [];
        return drafterSettings;
    }

    /// <summary>Port of <c>CreateMtpDrafter</c>: the drafter of the tf_lite_mtp_drafter model of the resources, whose
    /// verify passes run like the executor's other graph runs.</summary>
    private LlmLiteRtMtpDrafter CreateMtpDrafter()
    {
        if (_embeddingLookup is null) throw LiteRtLmException.Internal("Check failed: embedding_lookup != nullptr: Speculative decoding requires embedding lookup.");
        var drafterModel = _getModel!("tf_lite_mtp_drafter") ?? throw LiteRtLmException.NotFound("TF_LITE_MTP_DRAFTER not found in the model.");
        // The drafter compiles with options of its own (CreateCompilationOptions) and its own external weights.
        return LlmLiteRtMtpDrafter.Create(_env, drafterModel, CreateCpuOptions(DrafterSettings(_settings)), _settings, _model, _compiled, _embeddingLookup,
            _perLayerEmbeddingLookup, RunSignature, _resources, _executorMetadata);
    }

    /// <summary>Port of <c>EnsureMtpDrafterLoaded</c>.</summary>
    private void EnsureMtpDrafterLoaded()
    {
        if (_mtpDrafter is not null) return;
        if (_getModel is null) throw LiteRtLmException.FailedPrecondition("Cannot lazily load MTP drafter: ModelResources is not available.");
        if ((RuntimeConfig.OutputHeads ?? 1) != 1)
            throw LiteRtLmException.Internal("Check failed: output_heads == 1: Speculative decoding (MTP) only supports a single output head.");
        _mtpDrafter = CreateMtpDrafter();
        MaybeUpdateVerifierSamplerConfig();
    }

    /// <summary>Port of <c>MaybeUpdateVerifierSamplerConfig</c>.</summary>
    private void MaybeUpdateVerifierSamplerConfig()
    {
        if (_mtpDrafter is null || _sampler is null) return;
        _mtpDrafter.UpdateVerifierSamplerConfig(ResolveSamplerParams());
    }

    /// <summary>Port of <c>CheckRandomState</c>.</summary>
    private void CheckRandomState(RandomState? randomState, float lenience)
    {
        if (randomState is null && (SamplerParamsUtil.SamplingDrawsUniforms(ResolveSamplerParams()) || lenience > 0.0f))
            throw LiteRtLmException.FailedPrecondition("Sampling that isn't greedy, and lenient speculative decoding, need the session's random " +
                "state (`ExecutorDecodeParams::SetRandomState`).");
    }

    /// <summary>The MTP drafter, null until it is loaded.</summary>
    public LlmLiteRtMtpDrafter? MtpDrafter => _mtpDrafter;

    /// <summary>The draft verifier of the model's verify signatures.</summary>
    public LlmLiteRtDraftVerifier DraftVerifier => _draftVerifier!;

    /// <summary>The speculative decoding controller.</summary>
    public SpeculativeDecodingController SpeculativeDecodingController => _speculativeDecodingController;

    /// <summary>Port of <c>GetLlmExecutorProperties</c>: whether the executor can verify a caller's draft.</summary>
    public override LlmExecutorProperties GetLlmExecutorProperties() => new()
    {
        SupportsDraftVerification = _signatures.InputMropePositions is null && _prefillSignatures.InputMropePositions is null &&
                                    _draftVerifier!.IsSupported,
    };

    /// <summary>Port of <c>ClampMaxNumTokens</c>.</summary>
    private static void ClampMaxNumTokens(LlmExecutorSettings settings, int modelMaxNumTokens)
    {
        if (modelMaxNumTokens > 0 && modelMaxNumTokens != int.MaxValue)
        {
            if (settings.MaxNumTokens > modelMaxNumTokens || settings.MaxNumTokens == 0) settings.MaxNumTokens = modelMaxNumTokens;
        }
    }

    /// <summary>Port of <c>GetVocabSize</c>.</summary>
    public override int VocabSize => _decodeOutputBuffers[_signatures.OutputLogits].TensorType.Layout.Dimensions[2];

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public override int CurrentStep => RuntimeState.CurrentStep;

    // ---- Prefill ------------------------------------------------------------------------------------------

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Prefill</c> for token ids.</summary>
    public void Prefill(ReadOnlySpan<int> ids) => Prefill(new ExecutorInputs(ids.ToArray()));

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Prefill(inputs)</c>: with the default parameters.</summary>
    public override void Prefill(ExecutorInputs inputs) => Prefill(inputs, new ExecutorPrefillParams());

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorStatic::Prefill</c>: the token ids, whose negative
    /// placeholders take the vision / audio embeddings of <paramref name="inputs"/> in order. Each prefill chunk records
    /// progress in <paramref name="prefillParams"/>.</summary>
    public override void Prefill(ExecutorInputs inputs, ExecutorPrefillParams prefillParams)
    {
        // For now, the input and processed tokens are reduced for prefill to the first candidate. This should be
        // updated if the user selects the decode output candidate.
        const int TokenIndexToReduce = 0;
        PrepareFirstPrefillAfterDecode(TokenIndexToReduce);
        ReadOnlySpan<int> ids = inputs.TokenIds;
        if (!_dynamic)
        {
            // Accept batch size 1 or output_heads, though prefill handles only the first batch element.
            int inputBatchSize = inputs.TokenIdsBatchSize;
            if (inputBatchSize != 1 && inputBatchSize != OutputHeads)
                throw LiteRtLmException.Internal($"Check failed: input_batch_size == output_heads ({inputBatchSize} vs. {OutputHeads})");
            int inputLength = ids.Length / inputBatchSize;
            ids = ids.Slice(TokenIndexToReduce * inputLength, inputLength);
        }
        if (ids.Length == 0) throw LiteRtLmException.Internal("Prefill token ids must be non-empty.");
        _embeddingLookup?.UpdateMultiModalEmbeddings(inputs.VisionEmbeddings, inputs.ProjectedAudioEmbeddings);
        try
        {
            if (_dynamic) PrefillTokensDynamic(ids, inputs.VisionData?.VisionGridSizes ?? [], inputs, prefillParams);
            else PrefillTokens(ids, inputs.VisionData?.VisionGridSizes ?? [], inputs, prefillParams);
        }
        finally
        {
            // Port note: upstream returns on the first error without cleaning up (the next prefill's update adds to
            // the stale lookups); the port drops them either way so that a failed prefill does not leak embeddings
            // into the next one.
            _embeddingLookup?.CleanupMultiModalEmbeddings();
        }
    }

    private void PrefillTokens(ReadOnlySpan<int> ids, IReadOnlyList<Vision.VisionGridSize> visionGrids, ExecutorInputs? executorInputs = null,
        ExecutorPrefillParams? prefillParams = null)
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
                prefillParams?.RecordProgress();
            }
            if (!ids.IsEmpty) throw LiteRtLmException.Internal("Work groups not covering the entire prefill input.");
        }
        finally
        {
            // absl::Cleanup commit_mrope: the positions of the steps that ran are committed even on an error.
            if (mropeResult is not null) CommitMropePrefix(RuntimeState, mropeResult, mropeStartPhys);
        }
    }

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorDynamic::Prefill</c>: one run, or runs of prefill_chunk_size
    /// tokens.</summary>
    private void PrefillTokensDynamic(ReadOnlySpan<int> ids, IReadOnlyList<Vision.VisionGridSize> visionGrids, ExecutorInputs? executorInputs,
        ExecutorPrefillParams prefillParams)
    {
        ExecutorUtils.MropePositionResult? mropeResult = null;
        int mropeStartPhys = 0;
        if (_prefillSignatures.InputMropePositions is not null)
        {
            RollBackProcessedTokens();
            mropeStartPhys = RuntimeState.CurrentStep;
            int startRope = mropeStartPhys + RuntimeState.MropePositionDelta;
            mropeResult = ExecutorUtils.ComputeMropePositions(ids, visionGrids, mropeStartPhys, startRope);
        }
        try
        {
            if (_prefillChunkSize <= 0)
            {
                PrefillInternalDynamic(ids, mropeResult is null ? default : mropeResult.Positions, executorInputs);
                prefillParams.RecordProgress();
                return;
            }
            int mropeOffset = 0;
            while (!ids.IsEmpty)
            {
                int chunkSize = Math.Min(ids.Length, _prefillChunkSize);
                var chunkIds = ids[..chunkSize];
                ids = ids[chunkSize..];
                ReadOnlySpan<MropePosition> chunkMrope = default;
                if (mropeResult is not null)
                {
                    chunkMrope = mropeResult.Positions.AsSpan(mropeOffset, chunkSize);
                    mropeOffset += chunkSize;
                }
                PrefillInternalDynamic(chunkIds, chunkMrope, executorInputs);
                prefillParams.RecordProgress();
            }
        }
        finally
        {
            // absl::Cleanup commit_mrope.
            if (mropeResult is not null) CommitMropePrefix(RuntimeState, mropeResult, mropeStartPhys);
        }
    }

    /// <summary>Port of <c>LlmLiteRtCompiledModelExecutorDynamic::PrefillInternal</c>: grows the KV cache to fit the
    /// prefill, then runs it with input buffers of its length.</summary>
    private void PrefillInternalDynamic(ReadOnlySpan<int> ids, ReadOnlySpan<MropePosition> mropePositions, ExecutorInputs? executorInputs)
    {
        RollBackProcessedTokens();
        var stepAndToken = _processedTokens.GetNextUnprocessedToken();
        bool hasPendingInputToken = stepAndToken.Token.Count > 0;
        int prefillLength = hasPendingInputToken ? ids.Length : ids.Length - 1;
        // Without a pending input token and with one token to prefill, the token becomes the pending input token.
        if (!hasPendingInputToken && prefillLength == 0)
        {
            var pendingToken = new TokenData(ids[0]);
            LookupPendingTokenEmbeddings(pendingToken);
            _processedTokens.AddPendingInputToken([pendingToken]);
            if (_prefillSignatures.InputMropePositions is not null)
            {
                if (!mropePositions.IsEmpty) RuntimeState.PendingMropePos = mropePositions[0];
                else
                {
                    int p = RuntimeState.CurrentStep + RuntimeState.MropePositionDelta;
                    RuntimeState.PendingMropePos = new MropePosition(p, p, p);
                }
            }
            ++RuntimeState.CurrentStep;
            return;
        }
        int kvLength = _state.NumEntries;
        if (kvLength == 1 && stepAndToken.Step == 0)
        {
            _state.Resize(_compiled, DynamicPrefillSignature, prefillLength);
            kvLength = prefillLength;
        }
        else
        {
            int freeKvEntries = kvLength - stepAndToken.Step;
            if (prefillLength > freeKvEntries)
            {
                int newKvSeqLen = kvLength + prefillLength;
                _state.Resize(_compiled, DynamicPrefillSignature, newKvSeqLen);
                kvLength = newKvSeqLen;
            }
        }
        var inputs = CreatePrefillInputBuffers(DynamicPrefillSignature, prefillLength, kvLength);
        var outputs = CreatePrefillOutputBuffers(DynamicPrefillSignature);
        try
        {
            PrefillInternal(DynamicPrefillSignature, inputs, outputs, ids, mropePositions, executorInputs);
        }
        finally
        {
            foreach (var b in inputs.Values) b.Dispose();
            foreach (var b in outputs.Values) b.Dispose();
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

    /// <summary>Port of <c>CreatePrefillInputBuffers</c>: the dynamic dimensions of the inputs are resolved to
    /// <paramref name="sequenceLength"/> (the attention mask's to [1, 1, sequence, context]) first; a static model's
    /// inputs have none.</summary>
    private Dictionary<string, TensorBuffer> CreatePrefillInputBuffers(string signature, int sequenceLength = 0, int contextLength = 0)
    {
        void Resolve(string tensorName)
        {
            if (_dynamic) DynamicShapes.ResolveDynamicShape(_compiled, signature, tensorName, sequenceLength);
        }
        var b = new Dictionary<string, TensorBuffer>();
        if (_prefillSignatures.InputTokens.Length > 0)
        {
            Resolve(_prefillSignatures.InputTokens);
            b[_prefillSignatures.InputTokens] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputTokens);
        }
        else
        {
            if (_prefillSignatures.InputEmbeddings is not string embeddings)
                throw LiteRtLmException.FailedPrecondition("Input tokens or embeddings must be provided.");
            Resolve(embeddings);
            b[embeddings] = _compiled.CreateInputBuffer(signature, embeddings);
            if (_prefillSignatures.InputPerLayerEmbeddings is string perLayer)
            {
                Resolve(perLayer);
                b[perLayer] = _compiled.CreateInputBuffer(signature, perLayer);
            }
        }
        Resolve(_prefillSignatures.InputPositions);
        b[_prefillSignatures.InputPositions] = _compiled.CreateInputBuffer(signature, _prefillSignatures.InputPositions);
        if (_prefillSignatures.InputMropePositions is string mrope)
        {
            Resolve(mrope);
            b[mrope] = _compiled.CreateInputBuffer(signature, mrope);
        }
        if (_prefillSignatures.InputAttnMask != null)
        {
            if (_dynamic && DynamicShapes.HasDynamicDim(_compiled, signature, _prefillSignatures.InputAttnMask))
                _compiled.ResizeInputTensor(signature, _prefillSignatures.InputAttnMask, [1, 1, sequenceLength, contextLength]);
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
            PrepareAttentionMasks(inputs, startStep, prefillLength + inputIdx, RingBufferAttentionMaskMode.Prefill);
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
        if (_state.IsDynamic) _state.SyncShapes(_compiled, signature);
        _state.AddStateBuffers(inputs, outputs);
        foreach (var (n, b) in prefillOutputs) outputs[n] = b;
        RunSignature(signature, inputs, outputs);
        _state.CommitRun();
    }

    private void RunSignature(string signature, Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs)
    {
        // Binds the buffers of the current context's LoRA, otherwise zero LoRA buffers.
        bool boundActiveLora = false;
        if (_loraManager is not null && _loraId is uint loraId)
        {
            _loraManager.UseLoRA(loraId);
            foreach (var (name, buffer) in _loraManager.GetSignatureBuffers(signature)) inputs[name] = buffer;
            boundActiveLora = true;
        }
        if (!boundActiveLora) BindZeroLoRABuffers(signature, inputs);
        PreGraphRunCallback?.Invoke(signature, RuntimeState.CurrentStep, inputs);
        _compiled.Run(signature, inputs, outputs);
        PostGraphRunCallback?.Invoke(signature, RuntimeState.CurrentStep, outputs);
    }

    /// <summary>Port of <c>BindZeroLoRABuffers</c>: binds zero LoRA weight buffers (and a populated lora_param_tensor
    /// channel range) in <paramref name="signatureName"/> when no LoRA is active, created once per signature and shared
    /// between signatures whose buffer types allow it.</summary>
    private void BindZeroLoRABuffers(string signatureName, Dictionary<string, TensorBuffer> inputBuffers)
    {
        if (!_zeroLoraBuffersBySignature.TryGetValue(signatureName, out var signatureBuffers))
        {
            signatureBuffers = new Dictionary<string, TensorBuffer>(StringComparer.Ordinal);
            foreach (string inputName in _compiled.GetSignatureInputNames(signatureName))
            {
                if (!IsLoRABufferInputName(inputName)) continue;
                TensorBuffer? reusable = null;
                var supportedTypes = _compiled.GetInputBufferRequirements(signatureName, inputName).SupportedTypes;
                foreach (var otherBuffers in _zeroLoraBuffersBySignature.Values)
                    if (otherBuffers.TryGetValue(inputName, out var other) && supportedTypes.Contains(other.BufferType))
                    {
                        reusable = other;
                        break;
                    }
                TensorBuffer buffer;
                if (reusable is not null) buffer = reusable.Duplicate();
                else
                {
                    buffer = _compiled.CreateInputBuffer(signatureName, inputName);
                    if (inputName == LoraUtil.LoRAParamTensorName) LoraUtil.PopulateLoRAParamTensor(_compiled, signatureName, buffer);
                    else buffer.AsBytes()[..(int)buffer.PackedSize].Clear();
                }
                signatureBuffers[inputName] = buffer;
            }
            _zeroLoraBuffersBySignature[signatureName] = signatureBuffers;
        }
        foreach (var (loraName, loraBuffer) in signatureBuffers) inputBuffers[loraName] = loraBuffer;
    }

    /// <summary>Port of <c>LoadLoRA</c> (see the port note at the top of the file): reads the LoRA of
    /// <paramref name="modelAssets"/> under <paramref name="loraId"/> into the LoRA manager, which the first call
    /// creates for the decode signature.</summary>
    public override void LoadLoRA(uint loraId, ModelAssets modelAssets)
    {
        _loraManager ??= LoraManager.Create(_compiled, ExecutorUtils.DecodeSignatureRunner);
        _loraManager.LoadLoRA(loraId, modelAssets);
    }

    /// <summary>Port of <c>UseLoRA</c>: the current context uses the LoRA of <paramref name="loraId"/> (null: none).</summary>
    public override void UseLoRA(uint? loraId)
    {
        if (loraId.HasValue)
        {
            if (_loraManager is null) throw LiteRtLmException.FailedPrecondition("LoRA manager is not initialized. Please load LoRA first.");
            _loraManager.UseLoRA(loraId);
        }
        else _loraManager?.UseLoRA(null);
        _loraId = loraId;
    }

    /// <summary>The LoRA id of the current context (lora_id of its processed context).</summary>
    public uint? CurrentLoraId => _loraId;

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

    /// <summary>Port of <c>PrepareAttentionMasks</c>: the global mask and, for models with a local (sliding-window)
    /// attention mask, the ring-buffer local mask of <paramref name="localMaskMode"/>, with the mask types and window of
    /// the executor metadata. Vision-bidirectional masks read the processed tokens.</summary>
    private void PrepareAttentionMasks(Dictionary<string, TensorBuffer> buffers, int startTimestep, int steps, RingBufferAttentionMaskMode localMaskMode)
    {
        var signatures = localMaskMode == RingBufferAttentionMaskMode.Prefill ? _prefillSignatures : _signatures;
        var attnParams = _attnParams;
        bool skipCpuGlobalCausalMask = ExecutorUtils.ShouldSkipGlobalCausalAttentionMask(_settings.Backend, gpuOptimizedSingleBufferCache: false,
            signatures, attnParams, signatures.InputAttnMask is { } m ? buffers.GetValueOrDefault(m) : null,
            signatures.InputAttnMaskLocal is { } l ? buffers.GetValueOrDefault(l) : null);
        if (signatures.InputAttnMask is null || skipCpuGlobalCausalMask) return;
        bool needsTokenIds = attnParams.GlobalType == AttentionMaskType.VisionBidirectional ||
            (signatures.InputAttnMaskLocal is not null && attnParams.LocalType == AttentionMaskType.VisionBidirectional);
        int[]? tokenIds = null;
        if (needsTokenIds)
        {
            var tokensCopy = _processedTokens.GetCopyOfTokens();
            tokenIds = tokensCopy.Count == 0 ? [] : tokensCopy[0];
        }
        // Port note: use_fp16_precision_ is false on the CPU (the port's activations are float32).
        ExecutorUtils.InitializeAndFillAttentionMask(buffers[signatures.InputAttnMask], false, startTimestep, steps, attnParams.GlobalType, tokenIds);
        if (signatures.InputAttnMaskLocal is not null)
            ExecutorUtils.InitializeAndFillAttentionMask(buffers[signatures.InputAttnMaskLocal], false, startTimestep, steps, attnParams.LocalType,
                tokenIds, attnParams.SlidingWindowSize, localMaskMode);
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

    /// <summary>The runtime config's output heads (output_heads.value_or(1)).</summary>
    private int OutputHeads => RuntimeConfig.OutputHeads ?? 1;

    /// <summary>The state the decode signature runs on: decode_state_ with several output heads, state_ otherwise.</summary>
    private LitertState ActiveDecodeState =>
        OutputHeads > 1 ? _decodeState ?? throw LiteRtLmException.Internal("Check failed: active_state != nullptr") : _state;

    /// <summary>Port of <c>PrepareFirstPrefillAfterDecode</c>: with several output heads, the candidate
    /// <paramref name="tokenIndexToReduce"/> of the processed tokens and of the decode state becomes the batch-1
    /// state the prefill continues.</summary>
    private void PrepareFirstPrefillAfterDecode(int tokenIndexToReduce)
    {
        _mtpPrimed = false;
        // A prefill into an empty KV cache starts a new conversation (a new session, or a session that was reset).
        _speculativeDecodingController.OnPrefill(newConversation: RuntimeState.CurrentStep == 0);
        if (!RuntimeState.RanDecode && !_forcePrepareNeeded) return;
        _forcePrepareNeeded = false;
        RuntimeState.RanDecode = false;
        if (OutputHeads > 1)
        {
            _processedTokens.ReduceTokenCandidates(tokenIndexToReduce);
            if (_decodeState is null) throw LiteRtLmException.Internal("Check failed: decode_state_ != nullptr");
            _state.SelectAndCopyFrom(_decodeState, tokenIndexToReduce);
        }
    }

    // ---- Decode -------------------------------------------------------------------------------------------

    /// <summary>Port of <c>PrepareFirstDecode</c>: with several output heads, the processed tokens and the batch-1 state
    /// are broadcast to every head (the decode state).</summary>
    private void PrepareFirstDecode()
    {
        if (RuntimeState.RanDecode && !_forcePrepareNeeded) return;
        _forcePrepareNeeded = false;
        // Mark that decode ran at least once.
        RuntimeState.RanDecode = true;
        int outputHeads = OutputHeads;
        if (outputHeads <= 1) return;
        _processedTokens.BroadcastTokenCandidates(outputHeads);
        if (_decodeState is null) throw LiteRtLmException.Internal("Check failed: decode_state_ != nullptr");
        _decodeState.BroadcastAndCopyFrom(_state);
    }

    /// <summary>Port of <c>GetTokenToDecode</c>: the given token replaces the pending one when it is set.</summary>
    private ProcessedTokens.StepAndToken GetTokenToDecode(ReadOnlySpan<int> inputTokenIds, ExecutorInputs? inputs = null)
    {
        RollBackProcessedTokens();
        if (!inputTokenIds.IsEmpty)
        {
            int outputHeads = OutputHeads;
            // Input token ids provided (one per output head), so use them regardless of a pending input token.
            if (inputTokenIds.Length != outputHeads)
                throw LiteRtLmException.Internal($"Check failed: input_tensor_size == output_heads * sizeof(int32_t) ({inputTokenIds.Length * sizeof(int)} " +
                    $"vs. {outputHeads * sizeof(int)})");
            if (inputTokenIds[0] >= 0)
            {
                // The token is provided by the user: it replaces the pending input token.
                _processedTokens.InvalidatePendingInputToken();
                var token = new TokenData[outputHeads];
                for (int i = 0; i < outputHeads; i++) token[i] = new TokenData(inputTokenIds[i]);
                _processedTokens.AddPendingInputToken(token);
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
        if (_dynamic) PrepareDynamicDecode();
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
        if (posDims[0] == 1) pos.AsSpan<int>()[0] = step;
        else
        {
            int outputHeads = OutputHeads;
            if (posDims[0] != outputHeads) throw LiteRtLmException.Internal($"Check failed: {posDims[0]} == {outputHeads}");
            int offset = (int)(pos.PackedSize / outputHeads / sizeof(int));
            var posSpan = pos.AsSpan<int>();
            for (int i = 0; i < outputHeads; i++) posSpan[i * offset] = step;
        }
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
        PrepareAttentionMasks(_decodeInputBuffers, step, 1, RingBufferAttentionMaskMode.Decode);
        var inputs = new Dictionary<string, TensorBuffer>(_decodeInputBuffers);
        var outputs = new Dictionary<string, TensorBuffer>(_decodeOutputBuffers) { [_signatures.OutputLogits] = outputLogits };
        // BindTensorsAndRunDecode: the decode state with several output heads.
        var activeState = ActiveDecodeState;
        if (activeState.IsDynamic) activeState.SyncShapes(_compiled, ExecutorUtils.DecodeSignatureRunner);
        activeState.AddStateBuffers(inputs, outputs);
        RunSignature(ExecutorUtils.DecodeSignatureRunner, inputs, outputs);
        activeState.CommitRun();
    }

    /// <summary>Port of the part of <c>LlmLiteRtCompiledModelExecutorDynamic::DecodeInternal</c> before the base
    /// decode: a full KV cache grows by kv_increment_size entries, and the attention mask is created for its size.</summary>
    private void PrepareDynamicDecode()
    {
        int currentKvLen = _state.NumEntries;
        if (currentKvLen <= RuntimeState.CurrentStep - 1)
        {
            int newKvLen = currentKvLen + _kvIncrementSize;
            _state.Resize(_compiled, ExecutorUtils.DecodeSignatureRunner, newKvLen);
            currentKvLen = newKvLen;
        }
        string mask = _signatures.InputAttnMask ?? throw LiteRtLmException.Internal("Check failed: signatures_.input_attn_mask.has_value()");
        DynamicShapes.ResolveDynamicShape(_compiled, ExecutorUtils.DecodeSignatureRunner, mask, currentKvLen);
        var maskBuffer = _compiled.CreateInputBuffer(ExecutorUtils.DecodeSignatureRunner, mask);
        if (_decodeInputBuffers.Remove(mask, out var old)) old.Dispose();
        _decodeInputBuffers[mask] = maskBuffer;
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
    public override TensorBuffer DecodeLogits(ExecutorInputs inputs)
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
        _mtpPrimed = false;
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
            constrainedDecoder.ProcessLogits(logits);
        }
        RuntimeState.CurrentStep++;
        return logits;
    }

    /// <summary>
    /// Port of <c>Decode(decode_params)</c>: decodes one step, or runs one speculative (MTP) round, sampling with the
    /// runtime config's sampler parameters and the session's <paramref name="randomState"/>; the last token becomes the
    /// pending token. Returns the tokens per output head (several per head after a speculative round).
    /// <paramref name="speculativeDecodingConfig"/> is the step's (the session's) speculative decoding config.
    /// </summary>
    public override int[][] Decode(ExecutorDecodeParams decodeParams) =>
        Decode(decodeParams.RandomState, decodeParams.ConstrainedDecoder, decodeParams.SpeculativeDecodingConfig);

    /// <summary><see cref="Decode(ExecutorDecodeParams)"/> with the decode params' fields. Port note: the max number
    /// of tokens to emit only bounds NVIDIA's drafter upstream (not ported); the caller rolls back the tokens beyond
    /// it.</summary>
    public int[][] Decode(RandomState? randomState = null, Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder = null,
        SpeculativeDecodingConfig? speculativeDecodingConfig = null)
    {
        speculativeDecodingConfig ??= new SpeculativeDecodingConfig();
        // The drafter can only continue from its own last verified state if the previous step was a committed round.
        bool wasMtpPrimed = _mtpPrimed;
        _mtpPrimed = false;
        var speculation = _speculativeDecodingController.Decide(speculativeDecodingConfig.Mode, drafterLoaded: _mtpDrafter is not null,
            loadDrafter: EnsureMtpDrafterLoaded, RuntimeConfig.SamplerParams);
        bool drafterIsPrimed = RuntimeState.RanDecode && wasMtpPrimed;
        // A round advances by up to num_draft_steps + 1 tokens (+ 1 for the priming decode); near the end of the context
        // window, decode plainly instead.
        if (speculation.Speculate)
        {
            if (_signatures.InputMropePositions is not null || _prefillSignatures.InputMropePositions is not null)
                throw LiteRtLmException.Unimplemented("Speculative decoding is not yet supported for 3D mRoPE models.");
            int maxRoundTokens = _mtpDrafter!.NumDraftSteps + (drafterIsPrimed ? 1 : 2);
            int remainingTokens = _settings.MaxNumTokens - RuntimeState.CurrentStep;
            if (maxRoundTokens > remainingTokens) speculation = new SpeculativeDecodingController.Decision();
        }
        bool enableMtpDrafter = speculation.Speculate;
        float lenience = enableMtpDrafter ? speculativeDecodingConfig.Lenience ?? 0.0f : 0.0f;
        CheckRandomState(randomState, lenience);

        int[][] output;
        TimeSpan stepElapsed;
        if (!enableMtpDrafter)
        {
            long start = Stopwatch.GetTimestamp();
            output = DecodeAndSample(randomState, constrainedDecoder);
            stepElapsed = Stopwatch.GetElapsedTime(start);
            Stats.AccumulatePlainStep(stepElapsed);
        }
        else
        {
            long roundStart = Stopwatch.GetTimestamp();
            var primingTime = TimeSpan.Zero;
            _mtpDrafter!.SetLenience(lenience);
            if (drafterIsPrimed)
            {
                var stepAndToken = GetTokenToDecode(default);
                ConsumePendingOrAddProcessedToken(stepAndToken.Token);
                output = _mtpDrafter.Draft(stepAndToken.Step, stepAndToken.Token[0].Id, activations: null, _state, randomState, constrainedDecoder);
                if (output.Length != 1) throw LiteRtLmException.Internal("Check failed: output_tokens_vector.size() == 1");
                RuntimeState.CurrentStep += output[0].Length;
            }
            else
            {
                // The priming decode is a plain step.
                long primingStart = Stopwatch.GetTimestamp();
                var primed = DecodeAndSample(randomState, constrainedDecoder);
                if (primed.Length != 1 || primed[0].Length != 1) throw LiteRtLmException.Internal("Check failed: one priming token");
                int tokenId = primed[0][0];
                primingTime = Stopwatch.GetElapsedTime(primingStart);
                Stats.AccumulatePlainStep(primingTime);
                if (!_decodeOutputBuffers.TryGetValue("activations", out var activations))
                    throw LiteRtLmException.Internal("Check failed: decode_output_buffers_.contains(\"activations\")");
                // The new pending token is at current_step - 1 (DecodeLogits already advanced the step).
                output = _mtpDrafter.Draft(RuntimeState.CurrentStep - 1, tokenId, activations, _state, randomState, constrainedDecoder);
                RuntimeState.CurrentStep += output[0].Length;
                output[0] = [tokenId, .. output[0]];
            }
            stepElapsed = Stopwatch.GetElapsedTime(roundStart);
            var round = _mtpDrafter.LastRoundStats;
            Stats.AccumulateMtpRound(round.DraftedTokens, round.AcceptedTokens, round.EmittedTokens, round.DraftingTime, round.VerifyTime,
                stepElapsed - primingTime);
            Stats.AccumulateMtpLenientAccepted(round.LenientAcceptedTokens);
        }
        if (speculation.Adaptive)
        {
            long switches = _speculativeDecodingController.Observe(speculation, output[0].Length, stepElapsed);
            if (switches > 0) Stats.Accumulate(ExecutorStats.MtpModeSwitchesMetric, switches);
        }
        bool invalid = false;
        foreach (var head in output)
            for (int i = 0; i < head.Length; i++)
                if (head[i] < 0) { invalid = true; head[i] = 0; }
        if (invalid && _settings.AdvancedSettings?.ErrorOnInvalidSampledTokenId == true)
            throw LiteRtLmException.Internal("Invalid decode and sample result. The sampled token is negative. This is caused by invalid " +
                "sampling or sampling from an invalid logits tensor, usually an overflowed logits tensor.");
        // The last token of each head is the pending input token; the others are processed.
        var processed = new List<int>();
        var pending = new List<TokenData>();
        foreach (var head in output)
            for (int i = 0; i < head.Length; i++)
            {
                if (i == head.Length - 1) pending.Add(new TokenData(head[i]));
                else processed.Add(head[i]);
            }
        if (processed.Count > 0) _processedTokens.AddProcessedTokens(processed);
        _processedTokens.AddPendingInputToken(pending);
        _mtpPrimed = enableMtpDrafter;
        return output;
    }

    /// <summary>The plain branch of Decode: DecodeLogitsImpl and SampleLogits, the tokens per output head.</summary>
    private int[][] DecodeAndSample(RandomState? randomState, Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder)
    {
        var logits = DecodeLogitsImpl(default, constrainedDecoder);
        var dims = logits.TensorType.Layout.Dimensions;
        if (dims.Length != 3) throw LiteRtLmException.Internal("Output logits must be (batch, seq, vocab)");
        var ids = new int[dims[0] * dims[1]];
        SampleLogits(logits, ids, randomState);
        var output = new int[dims[0]][];
        for (int b = 0; b < dims[0]; b++) output[b] = ids.AsSpan(b * dims[1], dims[1]).ToArray();
        return output;
    }

    /// <summary>
    /// Port of <c>LlmLiteRtCompiledModelExecutorStatic::VerifyDraft</c>: verifies the caller's draft after the pending
    /// token in verify passes, commits the accepted draft tokens and the token decoded after them (the new pending token).
    /// The lenience comes from <paramref name="speculativeDecodingConfig"/>; <paramref name="cancellation"/> stops between
    /// passes.
    /// </summary>
    public override DraftVerificationResult VerifyDraft(ReadOnlySpan<int> draftTokenIds, ExecutorDecodeParams decodeParams) =>
        VerifyDraft(draftTokenIds, decodeParams.RandomState, decodeParams.ConstrainedDecoder, decodeParams.SpeculativeDecodingConfig,
            decodeParams.Cancelled);

    /// <summary><see cref="VerifyDraft(ReadOnlySpan{int}, ExecutorDecodeParams)"/> with the decode params' fields.</summary>
    public DraftVerificationResult VerifyDraft(ReadOnlySpan<int> draftTokenIds, RandomState? randomState = null,
        Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder = null, SpeculativeDecodingConfig? speculativeDecodingConfig = null,
        CancellationToken cancellation = default)
    {
        if (_signatures.InputMropePositions is not null || _prefillSignatures.InputMropePositions is not null)
            throw LiteRtLmException.Unimplemented("Draft verification is not yet supported for 3D mRoPE models.");
        var verifier = _draftVerifier ?? throw LiteRtLmException.Internal("Check failed: draft_verifier_ != nullptr");
        verifier.CheckSupport();
        if ((RuntimeConfig.OutputHeads ?? 1) != 1) throw LiteRtLmException.FailedPrecondition("Draft verification supports a single output candidate only.");
        DraftVerification.ValidateDraftTokenIds(draftTokenIds, VocabSize);
        float lenience = speculativeDecodingConfig?.Lenience ?? 0.0f;
        verifier.SetLenience(lenience);
        CheckRandomState(randomState, lenience);
        // Applies a pending rewind, as a decode would.
        RollBackProcessedTokens();
        var pending = _processedTokens.GetNextUnprocessedToken();
        if (pending.Token.Count != 1) throw LiteRtLmException.FailedPrecondition("Draft verification needs a pending token from a prefill or decode.");
        int pendingId = pending.Token[0].Id;
        bool isEndOfMultimodalToken = pendingId is MultiModalSpecialTokens.AudioEnd or MultiModalSpecialTokens.VisionEnd &&
                                      _signatures.InputEmbeddings is not null;
        if (pendingId < 0 && !isEndOfMultimodalToken) throw LiteRtLmException.FailedPrecondition("Draft verification can't follow multimodal input directly.");
        int currentStep = RuntimeState.CurrentStep;
        int maxNumTokens = _settings.MaxNumTokens;
        if (currentStep + draftTokenIds.Length + 1 > maxNumTokens)
            throw ExecutorUtils.ContextLimitReachedError($"The draft of {draftTokenIds.Length} tokens leaves no room for the token after it in the " +
                $"context: {currentStep} of {maxNumTokens} tokens are used.");
        int kvCacheSize = _state.NumEntries;
        if (!verifier.PassFits(pending.Step, kvCacheSize))
            throw ExecutorUtils.ContextLimitReachedError($"No verify pass fits into the KV cache of {kvCacheSize} entries at position {pending.Step}.");

        long start = Stopwatch.GetTimestamp();
        bool feedPendingToken = RuntimeState.RanDecode;
        _mtpPrimed = false;
        verifier.SetSamplerConfig(ResolveSamplerParams());
        var tokens = new List<int>();
        int numAccepted = 0, numPasses = 0, numVerifiedDrafts = draftTokenIds.Length, numLenientAccepted = 0;
        var drafts = draftTokenIds;
        while (true)
        {
            if (cancellation.IsCancellationRequested)
            {
                if (numPasses == 0) throw new LiteRtLmException(StatusCode.Cancelled, "Draft verification was cancelled.");
                return new DraftVerificationResult(tokens, numAccepted);
            }
            var stepAndToken = _processedTokens.GetNextUnprocessedToken();
            if (stepAndToken.Token.Count != 1) throw LiteRtLmException.Internal("Check failed: step_and_token.token.size() == 1");
            if (numPasses > 0 && !verifier.PassFits(stepAndToken.Step, kvCacheSize))
            {
                numVerifiedDrafts -= drafts.Length;
                break;
            }
            var outcome = verifier.VerifyPass(stepAndToken.Step, stepAndToken.Token[0].Id, drafts, _state, constrainedDecoder, feedPendingToken, randomState);
            ++numPasses;
            var newTokens = new List<int>(drafts[..outcome.NumAccepted].ToArray());
            if (outcome.NextToken is int next) newTokens.Add(next);
            if (newTokens.Count == 0) throw LiteRtLmException.Internal("Check failed: !new_tokens.empty()");
            PrepareFirstDecode();
            ConsumePendingOrAddProcessedToken(stepAndToken.Token);
            if (newTokens.Count > 1) _processedTokens.AddProcessedTokens(newTokens.GetRange(0, newTokens.Count - 1));
            _processedTokens.AddPendingInputToken([new TokenData(newTokens[^1])]);
            RuntimeState.CurrentStep += newTokens.Count;
            feedPendingToken = true;
            tokens.AddRange(newTokens);
            numAccepted += outcome.NumAccepted;
            numLenientAccepted += outcome.NumLenientAccepted;
            drafts = drafts[outcome.NumAccepted..];
            if (outcome.NextToken.HasValue || drafts.IsEmpty) break;
        }
        Stats.AccumulateDraftVerification(numPasses, numVerifiedDrafts, numAccepted, tokens.Count, Stopwatch.GetElapsedTime(start));
        Stats.AccumulateDraftVerifyLenientAccepted(numLenientAccepted);
        return new DraftVerificationResult(tokens, numAccepted);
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
            MaybeUpdateVerifierSamplerConfig();
        }
        int heads = RuntimeConfig.OutputHeads ?? 1;
        if (_samplingUniforms.Length != heads) _samplingUniforms = new float[heads];
        SamplerParamsUtil.DrawSamplingUniforms(p, randomState?.Sampling, _samplingUniforms);
        var l = logits.TensorType.ElementType == ElementType.Float32 ? logits.AsSpan<float>() : throw LiteRtLmException.InvalidArgument("Unsupported logits data type for sampler.");
        _sampler.SampleToIdAndScore(l, ids, default, _samplingUniforms);
        PostSamplingCallback?.Invoke(l, _samplingUniforms, ids, p);
    }

    /// <summary>Port of <c>UpdateRuntimeConfig</c>.</summary>
    public override void UpdateRuntimeConfig(RuntimeConfig config)
    {
        RuntimeConfig = config;
        if (_sampler is null) return;
        _sampler.UpdateConfig(ResolveSamplerParams(), config.OutputHeads ?? 1);
        MaybeUpdateVerifierSamplerConfig();
    }

    /// <summary>Port of <c>SetCurrentStep</c>.</summary>
    public override void SetCurrentStep(int newStep)
    {
        // Moving the step (e.g. rewinding) invalidates the MTP drafter state.
        _mtpPrimed = false;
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
    public sealed class SavedContext : ExecutorProcessedContext
    {
        internal ProcessedTokens Tokens = new();
        internal bool RanDecode;
        internal RuntimeState Mrope = new();
        /// <summary>CloneLocalOrRecurrentState: the recurrent state at the save.</summary>
        internal Dictionary<string, byte[]>? LocalOrRecurrentState;
        /// <summary>The batch size of the state it was copied from (GetBatchSize: the decode state's with several heads).</summary>
        internal int LocalOrRecurrentStateBatchSize = 1;
        /// <summary>lora_id: the LoRA of the context.</summary>
        internal uint? LoraId;
    }

    /// <summary>Port of <c>CloneLocalOrRecurrentState</c>: the decode state's when several output heads ran decode last,
    /// the batch-1 state's otherwise.</summary>
    private (Dictionary<string, byte[]> State, int BatchSize) CloneLocalOrRecurrentState()
    {
        bool useDecodeState = OutputHeads > 1 && RuntimeState.RanDecode && _decodeState is not null;
        var activeState = useDecodeState ? _decodeState! : _state;
        return (activeState.CopyLocalOrRecurrentState(), activeState.BatchSize);
    }

    /// <summary>Port of <c>RestoreLocalOrRecurrentState</c>: into the state of the saved state's batch size.</summary>
    private void RestoreLocalOrRecurrentState(Dictionary<string, byte[]>? state, int batchSize)
    {
        _mtpPrimed = false;
        if (state is null) return;
        var target = batchSize > 1 ? _decodeState ?? throw LiteRtLmException.Internal("Check failed: target != nullptr") : _state;
        target.RestoreLocalOrRecurrentState(state);
    }

    /// <summary>Port of <c>CloneState</c>: a copy of the decode state with several output heads, of the batch-1 state
    /// otherwise, with its batch size.</summary>
    private (Dictionary<string, byte[]> State, int BatchSize) CloneState()
    {
        var activeState = ActiveDecodeState;
        return (activeState.CloneActive(), activeState.BatchSize);
    }

    /// <summary>Port of <c>RestoreState</c>: into the state of the snapshot's batch size (CPU buffers are copied in
    /// place).</summary>
    private void RestoreState(Dictionary<string, byte[]>? state, int batchSize)
    {
        _mtpPrimed = false;
        if (state is null) return;
        var target = batchSize > 1 ? _decodeState ?? throw LiteRtLmException.Internal("Check failed: decode_state_ != nullptr") : _state;
        target.RestoreActive(state);
    }

    /// <summary>Port of <c>SaveContext</c>: the processed tokens, the decode flag, the mRoPE state and the recurrent state
    /// (CloneLocalOrRecurrentState; global-attention KV caches keep the entries before the step intact). Port note: the
    /// port has no local (sliding-window) caches.</summary>
    public override SavedContext SaveContext()
    {
        var (localOrRecurrentState, batchSize) = CloneLocalOrRecurrentState();
        var saved = new SavedContext
        {
            Tokens = _processedTokens.Clone(), RanDecode = RuntimeState.RanDecode, LocalOrRecurrentState = localOrRecurrentState,
            LocalOrRecurrentStateBatchSize = batchSize, LoraId = _loraId,
        };
        saved.Mrope.CopyMropeFrom(RuntimeState);
        return saved;
    }

    /// <summary>Port of <c>RestoreContext(ProcessedContext)</c>.</summary>
    public override void RestoreContext(ExecutorProcessedContext processedContext) =>
        RestoreContext(processedContext as SavedContext ?? throw LiteRtLmException.InvalidArgument("Invalid processed context."));

    /// <summary>Port of <c>RestoreContext(ProcessedContext)</c> of a context that <see cref="SaveContext"/> saved.</summary>
    public void RestoreContext(SavedContext context)
    {
        _loraId = context.LoraId;
        RestoreLocalOrRecurrentState(context.LocalOrRecurrentState, context.LocalOrRecurrentStateBatchSize);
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
        /// <summary>The batch size of the state (GetBatchSize: the decode state's with several heads).</summary>
        internal int StateBatchSize = 1;
        internal RuntimeConfig Config = new();
        internal int CurrentStep;
        internal bool RanDecode;
        /// <summary>The mRoPE fields of the context's runtime state.</summary>
        internal RuntimeState Mrope = new();
        /// <summary>The LoRA of the context's processed context.</summary>
        internal uint? LoraId;
    }

    /// <summary>A fresh context with <paramref name="config"/> (what a new session's context handler holds).</summary>
    public static LlmContext CreateContext(RuntimeConfig config, uint? loraId = null) => new() { Config = config, LoraId = loraId };

    /// <summary>Port of <c>CloneContext</c>.</summary>
    public LlmContext CloneContext()
    {
        var (state, batchSize) = CloneState();
        var context = new LlmContext
        {
            Tokens = _processedTokens.Clone(),
            State = state,
            StateBatchSize = batchSize,
            Config = new RuntimeConfig { SamplerParams = RuntimeConfig.SamplerParams?.Clone(), OutputHeads = RuntimeConfig.OutputHeads },
            CurrentStep = RuntimeState.CurrentStep,
            RanDecode = RuntimeState.RanDecode,
            LoraId = _loraId,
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
            StateBatchSize = c.StateBatchSize,
            Config = new RuntimeConfig { SamplerParams = c.Config.SamplerParams?.Clone(), OutputHeads = c.Config.OutputHeads },
            CurrentStep = c.CurrentStep,
            RanDecode = c.RanDecode,
            LoraId = c.LoraId,
        };
        copy.Mrope.CopyMropeFrom(c.Mrope);
        return copy;
    }

    /// <summary>Port of <c>ProcessedContext</c> (LlmProcessedContext): the processed tokens and the KV state of a
    /// context, which context handlers can share (SharedProcessedContext); null state for a fresh context.</summary>
    public sealed class ProcessedContext : ExecutorProcessedContext
    {
        internal ProcessedTokens Tokens = new();
        internal Dictionary<string, byte[]>? State;
        internal int StateBatchSize = 1;
        /// <summary>lora_id: the LoRA of the context.</summary>
        internal uint? LoraId;
    }

    /// <summary>CloneContext()->RetrieveProcessedContext(): a copy of the processed tokens and KV state.</summary>
    public override ProcessedContext CloneProcessedContext()
    {
        var (state, batchSize) = CloneState();
        return new() { Tokens = _processedTokens.Clone(), State = state, StateBatchSize = batchSize, LoraId = _loraId };
    }

    /// <summary>Port of <c>GetRuntimeConfig</c>: a copy.</summary>
    public override RuntimeConfig GetRuntimeConfig() =>
        new() { SamplerParams = RuntimeConfig.SamplerParams?.Clone(), OutputHeads = RuntimeConfig.OutputHeads };

    /// <summary>Port of <c>GetRuntimeState</c>: a copy.</summary>
    public override RuntimeState GetRuntimeState() => RuntimeState.Clone();

    /// <summary>Port of <c>UpdateRuntimeState</c>: switches to another runtime state (the step) on the same processed
    /// context, as context handlers that share it do.</summary>
    public override void UpdateRuntimeState(RuntimeState runtimeState)
    {
        RuntimeState.CopyFrom(runtimeState);
        OnContextSwitch();
    }

    /// <summary>RestoreContext of an LlmContext made of a processed context (null: a fresh one), a runtime config and a
    /// runtime state.</summary>
    public override void RestoreContext(ExecutorProcessedContext? executorProcessedContext, RuntimeConfig runtimeConfig, RuntimeState runtimeState)
    {
        var processedContext = executorProcessedContext is null ? null
            : executorProcessedContext as ProcessedContext ?? throw LiteRtLmException.InvalidArgument("Invalid processed context.");
        var context = new LlmContext
        {
            Tokens = processedContext?.Tokens ?? new ProcessedTokens(), State = processedContext?.State,
            StateBatchSize = processedContext?.StateBatchSize ?? 1, Config = runtimeConfig, LoraId = processedContext?.LoraId,
            CurrentStep = runtimeState.CurrentStep, RanDecode = runtimeState.RanDecode,
        };
        context.Mrope.CopyMropeFrom(runtimeState);
        RestoreContext(context);
    }

    /// <summary>Port of <c>RestoreContext(LlmContext)</c>: a context past step 0 brings its state back, otherwise
    /// the executor is reset.</summary>
    public void RestoreContext(LlmContext context)
    {
        _loraId = context.LoraId;
        UpdateRuntimeConfig(context.Config);
        OnContextSwitch();
        if (context.CurrentStep > 0 && context.State is not null)
        {
            _processedTokens = context.Tokens.Clone();
            RuntimeState.CurrentStep = context.CurrentStep;
            RuntimeState.RanDecode = context.RanDecode;
            RuntimeState.CopyMropeFrom(context.Mrope);
            RestoreState(context.State, context.StateBatchSize);
        }
        else Reset();
        _forcePrepareNeeded = true;
    }

    /// <summary>Port of <c>OnContextSwitch</c>: the drafter's activations and the adaptive policy's content estimates
    /// come from the previous context's decode steps.</summary>
    private void OnContextSwitch()
    {
        _mtpPrimed = false;
        _speculativeDecodingController.OnContextSwitch();
    }

    /// <summary>The processed context of <c>CreateNewContext(lora_id, ...)</c>: no processed tokens and no KV state.</summary>
    public override ProcessedContext CreateNewProcessedContext(uint? loraId) => new() { LoraId = loraId };

    /// <summary>Port of <c>Reset</c>.</summary>
    public override void Reset()
    {
        _mtpPrimed = false;
        RuntimeState.CurrentStep = 0;
        RuntimeState.RanDecode = false;
        RuntimeState.ClearMrope();
        _processedTokens = new ProcessedTokens();
        _forcePrepareNeeded = false;
        if (_dynamic)
        {
            // LlmLiteRtCompiledModelExecutorDynamic::Reset: a new state, with one KV cache entry.
            _state.Dispose();
            _state = LitertState.Create(_compiled, _model, DynamicPrefillSignature, _executorMetadata, LitertState.AllocationPolicy.Inplace, batchSize: 1,
                clearKvCacheBeforePrefill: true);
        }
        else _state.Reset();
        _decodeState?.Reset();
    }

    public override void Dispose()
    {
        foreach (var b in _decodeInputBuffers.Values) b.Dispose();
        foreach (var b in _decodeOutputBuffers.Values) b.Dispose();
        foreach (var m in _prefillInputBuffers.Values) foreach (var b in m.Values) b.Dispose();
        foreach (var m in _prefillOutputBuffers.Values) foreach (var b in m.Values) b.Dispose();
        _mtpDrafter?.Dispose();
        _state.Dispose();
        _decodeState?.Dispose();
        _compiled.Dispose();
        _embeddingLookup?.Dispose();
        _perLayerEmbeddingLookup?.Dispose();
        foreach (var m in _zeroLoraBuffersBySignature.Values) foreach (var b in m.Values) b.Dispose();
        _loraManager?.Dispose();
    }
}
