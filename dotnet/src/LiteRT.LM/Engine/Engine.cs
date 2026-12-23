// Port of runtime/core/engine_advanced_impl.cc and runtime/core/session_advanced.cc, with the session utilities of
// runtime/core/session_utils.cc, the vision / audio executor handling of
// runtime/framework/resource_management/resource_manager.cc (AcquireVisionExecutor, AcquireAudioExecutor) and
// SerialExecutionManager::ProcessAndCombineContents / EncodeAudio / ResetAudio / FlushAudio, and the audio contexts of
// ResourceManager::CreateContextHandler / CloneContextHandler / AcquireExecutorWithContextHandler (each session with the
// audio modality on a streaming encoder has its own streaming state, switched with the LLM context), and the LLM context
// handling of those (ContextHandler.cs: a clone shares its source's processed context). The sessions' prefill, decode,
// scoring and clone tasks run on the engine's ExecutionManager (ExecutionManager.cs, ThreadedExecutionManager), which
// switches the executor's context to the task's session (EnsureActive); the synchronous session API queues a task and
// waits for the session, like upstream.
// With EngineSettings.BenchmarkParams set, the engine times its init phases and each session records into its own
// BenchmarkInfo (the execution manager's SessionInfo::benchmark_info). Port note: without session ids,
// GetMutableBenchmarkInfo fails with "Session does not have benchmark info." (upstream names the session id).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Vision;
using LiteRT.LM.Schema;
using LiteRT.LM.Tokenizer;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>EngineSettings</c> (the CPU settings).</summary>
public sealed class EngineSettings
{
    public string ModelPath { get; set; } = "";
    public Backend Backend { get; set; } = Backend.Cpu;
    /// <summary>The context size; 0 uses the model's.</summary>
    public int MaxNumTokens { get; set; }
    public int NumThreads { get; set; } = -1;
    /// <summary>The vision executor's backend (its VisionExecutorSettings); null disables image input.</summary>
    public Backend? VisionBackend { get; set; }
    /// <summary>The audio executor's backend (its AudioExecutorSettings); null disables audio input.</summary>
    public Backend? AudioBackend { get; set; }
    /// <summary>The most vision tokens an image may take (GetMaxVisionTokensPerImage); by default the model type's
    /// patch budget, set when the engine is created (MaybeSelectVisionSignatures).</summary>
    public int? MaxVisionTokensPerImage { get; set; }
    /// <summary>The fewest vision tokens of the vision signatures to load (GetMinVisionTokensPerImage).</summary>
    public int? MinVisionTokensPerImage { get; set; }
    /// <summary>The default speculative decoding (MTP) configuration of the engine's sessions
    /// (SetSpeculativeDecodingConfig); a mode other than Off loads the MTP drafter with the engine.</summary>
    public SpeculativeDecodingConfig SpeculativeDecodingConfig { get; set; } = new();

    /// <summary>The benchmark parameters (GetBenchmarkParams); benchmarking is enabled when they are set.</summary>
    public BenchmarkParams? BenchmarkParams { get; set; }

    /// <summary>Port of <c>IsBenchmarkEnabled</c>.</summary>
    public bool IsBenchmarkEnabled => BenchmarkParams is not null;

    /// <summary>Port of <c>GetMutableBenchmarkParams</c>: the benchmark parameters, set (enabling benchmarking) to
    /// defaults if they were not.</summary>
    public BenchmarkParams GetMutableBenchmarkParams() => BenchmarkParams ??= new BenchmarkParams();

    /// <summary>A copy (upstream's engine keeps its EngineSettings by value).</summary>
    public EngineSettings Clone()
    {
        var c = (EngineSettings)MemberwiseClone();
        c.BenchmarkParams = BenchmarkParams?.Clone();
        return c;
    }
}

/// <summary>Port of <c>Engine</c> (EngineAdvancedImpl): loads a .litertlm model and creates sessions.</summary>
public sealed class Engine : IDisposable
{
    private readonly LlmExecutor _executor;
    private readonly VisionLiteRtCompiledModelExecutor? _visionExecutor;
    private readonly AudioLiteRtCompiledModelExecutor? _audioExecutor;
    private readonly Func<string, Model?> _getModel;
    /// <summary>The engine's benchmark info (init phases); each session starts with a copy. Null when benchmarking is
    /// disabled.</summary>
    private readonly BenchmarkInfo? _benchmarkInfo;
    private Session? _activeSession;
    /// <summary>The sessions that are not closed (the execution manager's session list).</summary>
    private readonly HashSet<Session> _livingSessions = new(ReferenceEqualityComparer.Instance);

    public Tokenizer.Tokenizer Tokenizer { get; }
    public LlmMetadata? LlmMetadata { get; }
    public EngineSettings Settings { get; }

    private Engine(EngineSettings settings, Tokenizer.Tokenizer tokenizer, LlmMetadata? metadata, LlmExecutor executor,
        VisionLiteRtCompiledModelExecutor? visionExecutor, AudioLiteRtCompiledModelExecutor? audioExecutor, Func<string, Model?> getModel,
        BenchmarkInfo? benchmarkInfo = null)
    {
        _benchmarkInfo = benchmarkInfo;
        Settings = settings;
        Tokenizer = tokenizer;
        LlmMetadata = metadata;
        _executor = executor;
        _visionExecutor = visionExecutor;
        _audioExecutor = audioExecutor;
        _getModel = getModel;
        ExecutionManager = new ExecutionManager(this);
    }

    /// <summary>Port of <c>Engine::kDefaultTimeout</c>: how long a wait for a session's tasks may see no progress.</summary>
    public static readonly TimeSpan DefaultTimeout = TimeSpan.FromMinutes(10);

    /// <summary>The engine's execution manager (ThreadedExecutionManager): the task graph of its sessions.</summary>
    internal ExecutionManager ExecutionManager { get; }

    /// <summary>The resource manager's executor mutex: held while a task or a session operation uses the executor.</summary>
    internal object ExecutorLock { get; } = new();

    private int _nextSessionId;

    /// <summary>Port of <c>EngineT::WaitUntilDone</c> (WaitUntilAllDone): waits until the engine is done with all the
    /// tasks; DeadlineExceeded when <paramref name="timeout"/> is reached first.</summary>
    public void WaitUntilDone(TimeSpan timeout) => ExecutionManager.WaitUntilAllDone(timeout);

    /// <summary>Test seam, like upstream's resource manager tests (ResourceManager::Create without model resources): an
    /// engine over <paramref name="executor"/> without tokenizer or metadata, whose sessions are driven through
    /// <see cref="EnsureActive"/> and <see cref="Locked"/>.</summary>
    internal static Engine CreateForExecutorTesting(LlmExecutor executor) =>
        new(new EngineSettings(), null!, null, executor, null, null, _ => null);

    /// <summary>Test seam, like upstream's session tests (a ThreadedExecutionManager over <paramref name="executor"/>
    /// without model resources): an engine over <paramref name="tokenizer"/> and <paramref name="executor"/> (e.g. a fake
    /// executor) without metadata or vision executor, and with <paramref name="audioExecutor"/> if given. Its sessions come from
    /// <see cref="CreateSessionAdvanced"/> (SessionAdvanced::Create).</summary>
    internal static Engine CreateForTesting(Tokenizer.Tokenizer tokenizer, LlmExecutor executor, EngineSettings? settings = null,
        AudioLiteRtCompiledModelExecutor? audioExecutor = null) =>
        new(settings ?? new EngineSettings(), tokenizer, null, executor, null, audioExecutor, _ => null);

    /// <summary>Creates an engine from a .litertlm file (port of <c>EngineFactory::CreateDefault</c> on the CPU).</summary>
    public static Engine Create(EngineSettings settings)
    {
        // The engine updates its own copy (e.g. MaybeSelectVisionSignatures sets the max vision tokens per image).
        settings = settings.Clone();
        BenchmarkInfo? benchmarkInfo = settings.BenchmarkParams is { } benchmarkParams ? new BenchmarkInfo(benchmarkParams) : null;
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets);
        string path = settings.ModelPath;
        using var header = LitertlmHeader.Read(path, new ReadHeaderOptions { Verify = true });
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.ModelAssets);
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.LlmMetadata);
        LlmMetadata? metadata = null;
        var mdSection = header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.LlmMetadataProto);
        if (mdSection != null) metadata = LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadSectionBytes(path, mdSection));
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.LlmMetadata);
        // Port note: upstream loads the tokenizer in parallel with the executor and records its duration
        // (InitPhaseRecord); the port loads it first, on the calling thread.
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
        Tokenizer.Tokenizer tokenizer;
        var sp = header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.SpTokenizer);
        if (sp != null) tokenizer = SentencePieceTokenizer.CreateFromBuffer(LitertlmReader.ReadSectionBytes(path, sp));
        else if (header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.HfTokenizerZlib) is { } hf)
            tokenizer = HuggingFaceTokenizer.CreateFromJson(LitertlmReader.ReadHfTokenizerJson(path, hf));
        else throw LiteRtLmException.NotFound("The model has no tokenizer.");
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
        if (metadata != null)
        {
            ResolveTokenStrings(metadata, tokenizer);
            Conversation.ModelTypeUtils.FillMetadataDefaults(metadata, tokenizer);
        }
        // The prefill / decode model: the TFLite section of model type tf_lite_prefill_decode (or the only one).
        var models = header.Sections.Where(s => s.DataType == AnySectionDataType.TFLiteModel).ToList();
        var main = models.FirstOrDefault(s => s.Items.TryGetValue("model_type", out var t) &&
                       string.Equals(t as string, "tf_lite_prefill_decode", StringComparison.OrdinalIgnoreCase))
                   ?? (models.Count == 1 ? models[0] : throw LiteRtLmException.NotFound("No prefill / decode model in the file."));
        var model = LiteRT.Model.CreateFromFile(path, (long)main.BeginOffset, (long)main.Size);
        // ModelResources::GetTFLiteModel: the models of the other TFLite sections, by model type (loaded once).
        var loaded = new Dictionary<string, Model?>(StringComparer.OrdinalIgnoreCase);
        Model? GetModel(string modelType)
        {
            if (loaded.TryGetValue(modelType, out var m)) return m;
            var section = models.FirstOrDefault(s => s.Items.TryGetValue("model_type", out var t) &&
                string.Equals(t as string, modelType, StringComparison.OrdinalIgnoreCase));
            return loaded[modelType] = section is null ? null : LiteRT.Model.CreateFromFile(path, (long)section.BeginOffset, (long)section.Size);
        }
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Executor);
        int maxNumTokens = settings.MaxNumTokens;
        if (maxNumTokens == 0 && metadata is { MaxNumTokens: > 0 }) maxNumTokens = metadata.MaxNumTokens;
        var env = LiteRT.Environment.Create();
        // InitializeAuxiliaryExecutorComponents: the embedding lookups of models that take embeddings.
        var (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(env, GetModel);
        LlmLiteRtCompiledModelExecutor executor;
        try
        {
            SpeculativeDecodingConfig.Validate(settings.SpeculativeDecodingConfig);
            executor = LlmLiteRtCompiledModelExecutor.CreateForModel(
                new LlmExecutorSettings
                {
                    Backend = settings.Backend, MaxNumTokens = maxNumTokens, NumThreads = settings.NumThreads,
                    SpeculativeDecodingConfig = settings.SpeculativeDecodingConfig,
                },
                env, model, embeddingLookup, perLayerEmbeddingLookup, GetModel);
        }
        catch
        {
            embeddingLookup?.Dispose();
            perLayerEmbeddingLookup?.Dispose();
            throw;
        }
        VisionLiteRtCompiledModelExecutor? vision = null;
        AudioLiteRtCompiledModelExecutor? audio = null;
        try
        {
            // Vision / audio executor settings on a model without the encoder disable the modality (upstream logs a
            // warning).
            if (settings.VisionBackend is Backend visionBackend && GetModel("tf_lite_vision_encoder") is { } visionEncoder)
            {
                var visionSettings = new VisionExecutorSettings { EncoderBackend = visionBackend };
                var visionAdapter = GetModel("tf_lite_vision_adapter");
                EngineVisionUtils.MaybeSelectVisionSignatures(settings, visionSettings, visionEncoder, visionAdapter, metadata);
                vision = VisionLiteRtCompiledModelExecutor.Create(visionSettings, env, visionEncoder, visionAdapter);
            }
            if (settings.AudioBackend is Backend audioBackend && GetModel("tf_lite_audio_encoder_hw") is { } audioEncoder)
                audio = AudioLiteRtCompiledModelExecutor.Create(new AudioExecutorSettings { Backend = audioBackend }, env, audioEncoder,
                    GetModel("tf_lite_audio_adapter"));
        }
        catch
        {
            vision?.Dispose();
            executor.Dispose();
            throw;
        }
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Executor);
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);
        return new Engine(settings, tokenizer, metadata, executor, vision, audio, GetModel, benchmarkInfo);
    }

    /// <summary>Port of <c>ResourceManager::AcquireVisionExecutor</c>.</summary>
    internal VisionLiteRtCompiledModelExecutor AcquireVisionExecutor() => _visionExecutor ??
        throw LiteRtLmException.InvalidArgument("Vision executor should not be null, please TryLoadingVisionExecutor() first.");

    /// <summary>Port of <c>ResourceManager::AcquireAudioExecutor</c>.</summary>
    internal AudioLiteRtCompiledModelExecutor AcquireAudioExecutor() => _audioExecutor ??
        throw LiteRtLmException.InvalidArgument("Audio executor should not be null, please TryLoadingAudioExecutor() first.");

    /// <summary>The vision executor, null when image input is disabled.</summary>
    public VisionLiteRtCompiledModelExecutor? VisionExecutor => _visionExecutor;

    /// <summary>The audio executor, null when audio input is disabled.</summary>
    public AudioLiteRtCompiledModelExecutor? AudioExecutor => _audioExecutor;

    /// <summary>Port of <c>GetVisionExecutorProperties</c> (GetVisionExecutorPropertiesFromModelResources).</summary>
    public VisionExecutorProperties GetVisionExecutorProperties() =>
        VisionLiteRtCompiledModelExecutor.GetVisionExecutorProperties(
            _getModel("tf_lite_vision_encoder") ?? throw LiteRtLmException.NotFound("TF_LITE_VISION_ENCODER not found in the model."),
            _getModel("tf_lite_vision_adapter"));

    /// <summary>Port of <c>GetAudioExecutorProperties</c> (GetAudioExecutorPropertiesFromModelResources).</summary>
    public AudioExecutorProperties GetAudioExecutorProperties() =>
        AudioLiteRtCompiledModelExecutor.GetAudioExecutorProperties(
            _getModel("tf_lite_audio_encoder_hw") ?? throw LiteRtLmException.NotFound("TF_LITE_AUDIO_ENCODER_HW not found in the model."),
            _getModel("tf_lite_audio_adapter"));

    /// <summary>Port of <c>SerialExecutionManager::ProcessAndCombineContents</c>: token ids of the text, the
    /// images' and audios' embeddings (encoded by the vision / audio executors) with their placeholder ids, and the
    /// end tokens.</summary>
    internal ExecutorInputs ProcessAndCombineContents(IReadOnlyList<InputData> preprocessedContents, BenchmarkInfo? benchmarkInfo = null)
    {
        var combined = new List<int>();
        var images = new List<ExecutorVisionData>();
        var audios = new List<ExecutorAudioData>();
        foreach (var content in preprocessedContents)
        {
            switch (content)
            {
                case InputText text:
                    combined.AddRange(text.GetPreprocessedTextTensor());
                    break;
                case InputImage image:
                {
                    benchmarkInfo?.TimeMarkDelta("vision_executor");
                    ExecutorVisionData data;
                    if (image.IsTensorBuffer) data = AcquireVisionExecutor().Encode(image.Tensor!);
                    else if (image.IsTensorBufferMap) data = AcquireVisionExecutor().Encode(image.TensorMap!);
                    else throw LiteRtLmException.FailedPrecondition("Image tensor or tensor map is null in preprocessed_contents.");
                    benchmarkInfo?.TimeMarkDelta("vision_executor");
                    // The last two dimensions are [..., image_token_num, model_dimension].
                    var dims = data.Embeddings.TensorType.Layout.Dimensions;
                    combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Vision, dims[^2]));
                    images.Add(data);
                    break;
                }
                case InputImageEnd:
                    combined.Add(MultiModalSpecialTokens.VisionEnd);
                    break;
                case InputAudio audio:
                {
                    ExecutorAudioData data;
                    if (audio.IsAudioEmbeddings)
                    {
                        var tensor = audio.GetPreprocessedAudioTensor();
                        var dims = tensor.TensorType.Layout.Dimensions;
                        int validTokens = dims.Length == 5 ? dims[2] : dims.Length >= 2 ? dims[^2] : 0;
                        data = new ExecutorAudioData { ProjectedAudioEmbeddings = tensor, ValidTokens = validTokens };
                    }
                    else
                    {
                        if (!audio.IsTensorBuffer) throw LiteRtLmException.FailedPrecondition("The audio is not a preprocessed tensor.");
                        var spectrogram = audio.GetPreprocessedAudioTensor();
                        benchmarkInfo?.TimeMarkDelta("audio_executor");
                        data = AcquireAudioExecutor().Encode(spectrogram);
                        benchmarkInfo?.TimeMarkDelta("audio_executor");
                    }
                    if (data.ValidTokens > 0)
                    {
                        audios.Add(data);
                        combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, data.ValidTokens));
                    }
                    break;
                }
                case InputAudioEnd:
                    // The audio end token is allowed without an audio executor; with one, the frames a streaming
                    // encoder buffered are flushed first.
                    if (_audioExecutor is not null)
                    {
                        var flushed = _audioExecutor.Flush();
                        if (flushed.ValidTokens > 0)
                        {
                            audios.Add(flushed);
                            combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, flushed.ValidTokens));
                        }
                    }
                    combined.Add(MultiModalSpecialTokens.AudioEnd);
                    break;
                default:
                    throw LiteRtLmException.InvalidArgument("Unsupported input type in preprocessed_contents.");
            }
        }
        if (combined.Count == 0) throw LiteRtLmException.InvalidArgument("No token IDs found in preprocessed_contents.");
        return new ExecutorInputs([.. combined],
            images.Count > 0 ? ExecutorDataUtil.CombineExecutorVisionData(images) : null,
            audios.Count > 0 ? ExecutorDataUtil.CombineExecutorAudioData(audios) : null);
    }

    /// <summary>Port of the token-string resolution of <c>EngineSettings::MaybeUpdateAndValidate</c>.</summary>
    private static void ResolveTokenStrings(LlmMetadata metadata, Tokenizer.Tokenizer tokenizer)
    {
        void Resolve(TokenUnion t)
        {
            if (!t.HasTokenStr) return;
            // Read the string first: token_str and token_ids are a oneof, so setting the ids clears it.
            string str = t.TokenStr;
            int[] ids;
            try { ids = [tokenizer.TokenToId(str)]; }
            catch (LiteRtLmException) { ids = tokenizer.TextToTokenIds(str); }
            t.TokenIds = new TokenIds();
            t.TokenIds.Ids.Add(ids);
        }
        foreach (var s in metadata.StopTokens) Resolve(s);
        if (metadata.StartToken != null) Resolve(metadata.StartToken);
    }

    /// <summary>The engine's compiled model executor. Port note: upstream's engine doesn't expose its executor; tests use
    /// it to check the executor's state.</summary>
    public LlmLiteRtCompiledModelExecutor Executor =>
        _executor as LlmLiteRtCompiledModelExecutor ?? throw LiteRtLmException.FailedPrecondition("The engine's executor is not a compiled model executor.");

    /// <summary>The engine's LLM executor.</summary>
    internal LlmExecutor LlmExecutor => _executor;

    /// <summary>Port of <c>Engine::CreateSession</c>.</summary>
    public Session CreateSession(SessionConfig? config = null)
    {
        config ??= SessionConfig.CreateDefault();
        // Each session has its own benchmark info, which is populated with the session-specific information.
        var sessionBenchmarkInfo = _benchmarkInfo?.Clone();
        sessionBenchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Session);
        config.MaybeUpdateAndValidate(LlmMetadata, Settings);
        var session = CreateSessionAdvanced(config, sessionBenchmarkInfo);
        sessionBenchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Session);
        return session;
    }

    /// <summary>Port of <c>SessionAdvanced::Create</c> (with ResourceManager::CreateContextHandler and
    /// RegisterNewSession): a session over <paramref name="config"/> as is.</summary>
    internal Session CreateSessionAdvanced(SessionConfig config, BenchmarkInfo? sessionBenchmarkInfo = null)
    {
        if (sessionBenchmarkInfo is not null && sessionBenchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0 && config.ApplyPromptTemplateInSession)
        {
            // SessionAdvanced::Create: "Benchmark has num_prefill_tokens > 0; forcing apply_prompt_template_in_session to
            // false."
            config.ApplyPromptTemplateInSession = false;
        }
        Session session = config.EnableAudioSessionAdvanced ? new AudioSessionAdvanced(this, config) : new Session(this, config);
        return RegisterNewSession(session, config, sessionBenchmarkInfo);
    }

    /// <summary>Port of <c>RegisterNewSession</c> (with ResourceManager::CreateContextHandler): gives
    /// <paramref name="session"/> a context handler with a fresh context and registers it.</summary>
    internal Session RegisterNewSession(Session session, SessionConfig config, BenchmarkInfo? benchmarkInfo)
    {
        // The session's context handler starts with a fresh context; it is restored when the session first runs. The
        // audio context needs no executor state (CreateNewContext builds a fresh one).
        // CreateContextHandler loads the audio executor first; RegisterNewSession then checks both modalities.
        if (config.AudioModalityEnabled) TryLoadingAudioExecutor();
        var audioContext = CreateAudioContext(config);
        if (config.VisionModalityEnabled) TryLoadingVisionExecutor();
        // ContextHandler::Create(CreateNewContext(...)): a fresh processed context of its own, the session's runtime config
        // and a new runtime state.
        session.InitializeContextHandler(new SharedProcessedContext(_executor.CreateNewProcessedContext()),
            new RuntimeConfig { SamplerParams = config.SamplerParams, OutputHeads = config.NumOutputCandidates }, new RuntimeState());
        session.AudioContext = audioContext;
        session.BenchmarkInfo = benchmarkInfo;
        Register(session);
        return session;
    }

    /// <summary>Port of <c>ResourceManager::TryLoadingAudioExecutor</c> (the port loads the executor with the engine).</summary>
    private void TryLoadingAudioExecutor()
    {
        if (_audioExecutor is not null) return;
        if (Settings.AudioBackend is null) throw LiteRtLmException.InvalidArgument("Audio options should not be null.");
        throw LiteRtLmException.NotFound("tf_lite_audio_encoder_hw not found in the model.");
    }

    /// <summary>Port of <c>ResourceManager::TryLoadingVisionExecutor</c>.</summary>
    private void TryLoadingVisionExecutor()
    {
        if (_visionExecutor is not null) return;
        if (Settings.VisionBackend is null) throw LiteRtLmException.InvalidArgument("Vision options should not be null.");
        throw LiteRtLmException.NotFound("tf_lite_vision_encoder not found in the model.");
    }

    /// <summary>The audio context of ResourceManager::CreateContextHandler: a new streaming state for a session with the
    /// audio modality on a streaming encoder, none otherwise.</summary>
    private AudioStreamingContext? CreateAudioContext(SessionConfig config)
    {
        if (!config.AudioModalityEnabled) return null;
        var audio = AcquireAudioExecutor();
        return audio.GetAudioExecutorProperties().IsStreamingModel ? audio.CreateNewContext() : null;
    }

    /// <summary>Port of <c>ResourceManager::AcquireExecutorWithContextHandler</c>: gives the executor to
    /// <paramref name="s"/>, saving the context of the session that had it (unless it was closed) and restoring
    /// <paramref name="s"/>'s.</summary>
    /// <summary>Serializes the work of the engine's sessions, like upstream's execution manager runs one task at a
    /// time on the shared executor.</summary>
    internal SemaphoreSlim Gate { get; } = new(1, 1);

    /// <summary>Runs <paramref name="work"/> on the thread pool once the engine is free. Cancelling while the work
    /// waits fails it with Cancelled ("Task cancelled") before it starts.</summary>
    internal async Task<T> RunSerializedAsync<T>(Func<T> work, CancellationToken cancellation)
    {
        try
        {
            await Gate.WaitAsync(cancellation).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw new LiteRtLmException(StatusCode.Cancelled, "Task cancelled");
        }
        try
        {
            return await Task.Run(work, CancellationToken.None).ConfigureAwait(false);
        }
        finally
        {
            Gate.Release();
        }
    }

    internal T RunSerialized<T>(Func<T> work)
    {
        Gate.Wait();
        try
        {
            return work();
        }
        finally
        {
            Gate.Release();
        }
    }

    /// <summary>Port of <c>ResourceManager::AcquireExecutorWithContextHandler</c>: loads <paramref name="s"/>'s context in
    /// the executor. Between sessions that share a processed context only the runtime config and state are switched;
    /// otherwise the outgoing session's context is saved (unless it was closed and shares it with no other session) and
    /// the incoming one's restored.</summary>
    internal void EnsureActive(Session s)
    {
        if (s.IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        if (ReferenceEquals(_activeSession, s)) return;
        var current = _activeSession;
        // A released handler needs no snapshot once no other handler shares its processed context.
        bool discardCurrentHandler = current is { IsClosed: true } && current.Shared.NumHandlers == 1;
        if (current is not null && ReferenceEquals(s.Shared, current.Shared))
        {
            current.SavedConfig = _executor.GetRuntimeConfig();
            current.SavedState = _executor.GetRuntimeState();
            var (newConfig, newState) = s.RetrieveRuntimeConfigAndState();
            _executor.UpdateRuntimeConfig(newConfig);
            _executor.UpdateRuntimeState(newState);
        }
        else
        {
            // Save the outgoing context if it can still be used, then restore the incoming context.
            if (current is not null && !discardCurrentHandler)
            {
                current.SavedConfig = _executor.GetRuntimeConfig();
                current.SavedState = _executor.GetRuntimeState();
                current.Shared.SetProcessedContext(_executor.CloneProcessedContext());
            }
            var (newConfig, newState) = s.RetrieveRuntimeConfigAndState();
            _executor.RestoreContext(s.Shared.RetrieveProcessedContext(), newConfig, newState);
        }
        // Save the outgoing audio context (the audio executor holds its live state) if its handler is still needed, then
        // restore the incoming one.
        if (current is not null && !discardCurrentHandler && current.AudioContext is not null) current.AudioContext = AcquireAudioExecutor().CloneContext();
        if (s.AudioContext is { } audioContext) AcquireAudioExecutor().RestoreContext(audioContext.Clone());
        // The engine drops its reference to a released handler, which leaves the sessions sharing its context.
        if (current is { IsClosed: true }) current.Shared.RemoveHandler(current);
        _activeSession = s;
    }

    /// <summary>Port of <c>ResourceManager::CloneContextHandler</c>: <paramref name="clone"/> shares
    /// <paramref name="source"/>'s processed context, with copies of its runtime config and state (live from the executor
    /// when the source is loaded).</summary>
    internal void CloneContextHandler(Session source, Session clone)
    {
        // The clone's own (fresh) context is replaced: the engine no longer holds it.
        if (ReferenceEquals(_activeSession, clone))
        {
            clone.Shared.RemoveHandler(clone);
            _activeSession = null;
        }
        RuntimeConfig runtimeConfig;
        RuntimeState runtimeState;
        if (source.SavedConfig is not null && source.SavedState is not null)
        {
            runtimeConfig = new RuntimeConfig { SamplerParams = source.SavedConfig.SamplerParams?.Clone(), OutputHeads = source.SavedConfig.OutputHeads };
            runtimeState = source.SavedState.Clone();
        }
        else
        {
            if (!ReferenceEquals(_activeSession, source))
                throw LiteRtLmException.Internal("The provided context handler does not have the runtime config and runtime state, assuming it is " +
                                                 "loaded by the manager, but the manager does not have the same handler.");
            runtimeConfig = _executor.GetRuntimeConfig();
            runtimeState = _executor.GetRuntimeState();
        }
        clone.InitializeContextHandler(source.Shared, runtimeConfig, runtimeState);
    }

    /// <summary>The executor as <paramref name="s"/> uses it (the LockedLlmExecutor of its context handler).</summary>
    internal LockedLlmExecutor Locked(Session s) => new(_executor, s);

    /// <summary>The audio context of ResourceManager::CloneContextHandler: live from the audio executor when the session
    /// is loaded, otherwise a copy of its stored one.</summary>
    internal AudioStreamingContext? CloneAudioContextOf(Session s)
    {
        if (s.AudioContext is null) return null;
        return ReferenceEquals(_activeSession, s) ? AcquireAudioExecutor().CloneContext() : s.AudioContext.Clone();
    }

    /// <summary>Registers a session (RegisterNewSession): it gets a session id.</summary>
    private void Register(Session s)
    {
        s.SessionId = Interlocked.Increment(ref _nextSessionId) - 1;
        lock (_livingSessions) _livingSessions.Add(s);
    }

    /// <summary>ReleaseSession: drops the session's context; when it is the only session and has the audio modality,
    /// the audio executor is reset so that a streaming encoder starts clean for the next use.</summary>
    internal void Release(Session s)
    {
        bool resetAudio, empty;
        lock (_livingSessions)
        {
            resetAudio = _livingSessions.Count == 1 && _livingSessions.Contains(s) && s.Config.AudioModalityEnabled;
            _livingSessions.Remove(s);
            empty = _livingSessions.Count == 0;
        }
        if (resetAudio) _audioExecutor?.Reset();
        // The session drops its context handler: unless the engine has it loaded (it keeps it until another session
        // runs), it leaves the sessions sharing its processed context. ResetCurrentHandler: with no session left the
        // executor is reset and holds no handler.
        if (!ReferenceEquals(_activeSession, s)) s.Shared.RemoveHandler(s);
        if (empty)
        {
            _executor.Reset();
            _activeSession?.Shared.RemoveHandler(_activeSession);
            _activeSession = null;
        }
    }

    public void Dispose()
    {
        // ~ThreadedExecutionManager: waits until all the tasks are done.
        try
        {
            ExecutionManager.WaitUntilAllDone(DefaultTimeout);
        }
        catch (Exception e)
        {
            System.Diagnostics.Trace.TraceError($"Waiting for the engine's tasks failed: {e.Message}");
        }
        _executor.Dispose();
        _visionExecutor?.Dispose();
        _audioExecutor?.Dispose();
    }
}

/// <summary>Port of <c>SessionInterface::TaskController</c>: controls an asynchronous task.</summary>
public class TaskController
{
    /// <summary>Waits until the task is done (and its callback returned); DeadlineExceeded when
    /// <paramref name="timeout"/> is reached first.</summary>
    public virtual void WaitUntilDone(TimeSpan timeout) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Cancels the task (a no-op once it is done).</summary>
    public virtual void Cancel() => throw LiteRtLmException.Unimplemented("Not implemented.");
}

/// <summary>Port of <c>SessionAdvanced</c>.</summary>
/// <remarks>Port note: upstream's asynchronous API takes <c>absl::AnyInvocable&lt;void(absl::StatusOr&lt;Responses&gt;)&gt;</c>
/// callbacks that see every state of a task (Created, Queued, Processing, the streamed responses, the end state or the
/// error); the port keeps that callback API (<see cref="StatusOr{T}"/>) rather than Tasks, whose single completion
/// cannot carry those calls. The synchronous methods are the asynchronous ones followed by <see cref="WaitUntilDone()"/>,
/// like upstream.</remarks>
public class Session
{
    /// <summary>Port of <c>SessionAdvanced::SessionState</c>.</summary>
    private enum SessionState { Fresh, Prefilled, Decoded }

    /// <summary>Port of <c>AdvancedTaskController</c>.</summary>
    private sealed class AdvancedTaskController(int taskId, CancellationTokenSource cancelled, ExecutionManager executionManager, Session session)
        : TaskController
    {
        public override void WaitUntilDone(TimeSpan timeout)
        {
            try
            {
                executionManager.WaitUntilDone(taskId, timeout);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded && timeout >= Engine.DefaultTimeout)
            {
                session._waitTimedOut = true;
                throw;
            }
        }

        public override void Cancel() => ExecutionManager.Cancel(cancelled);
    }

    private readonly Engine _engine;
    // mutex_: protects the session state and the last task ids.
    private readonly object _mutex = new();
    private SessionState _state = SessionState.Fresh;
    /// <summary>last_task_ids_: the last tasks that might be executing in the session.</summary>
    private HashSet<int> _lastTaskIds = [];
    /// <summary>Set when WaitUntilDone times out, so that Close cancels and releases at once.</summary>
    private volatile bool _waitTimedOut;

    // ---- SessionInfo (the execution manager's state of the session) ----

    /// <summary>The session id (RegisterNewSession).</summary>
    internal int SessionId { get; set; }

    /// <summary>The session's active tasks (SessionInfo::active_tasks, under the execution manager's lock).</summary>
    internal HashSet<int> ActiveTasks { get; } = [];

    /// <summary>Set by ReleaseSession (SessionInfo::is_released).</summary>
    internal volatile bool IsReleased;

    internal RandomState RandomState { get; set; }

    internal int LastPrefillTokenId { get; set; } = -1;

    internal StopTokenDetector StopTokenDetector { get; }

    /// <summary>Whether the session's last tasks ended with TaskState kMaxNumTokensReached: the tasks that follow them
    /// then get that state without running (a full context stays full until the session rewinds).</summary>
    internal bool MaxNumTokensReached
    {
        get
        {
            HashSet<int> lastTaskIds;
            lock (_mutex) lastTaskIds = [.. _lastTaskIds];
            return _engine.ExecutionManager.AnyTaskInState(lastTaskIds, TaskState.MaxNumTokensReached);
        }
    }

    public SessionConfig Config { get; }

    /// <summary>The processed context the session shares (its context handler's shared_processed_context_).</summary>
    internal SharedProcessedContext Shared { get; private set; } = null!;

    /// <summary>The session's runtime config and state while the executor does not have them (null while it does).</summary>
    internal RuntimeConfig? SavedConfig { get; set; }
    internal RuntimeState? SavedState { get; set; }

    /// <summary>Gives the session a context handler over <paramref name="shared"/> (leaving the one it had).</summary>
    internal void InitializeContextHandler(SharedProcessedContext shared, RuntimeConfig runtimeConfig, RuntimeState runtimeState)
    {
        Shared?.RemoveHandler(this);
        Shared = shared;
        shared.AddHandler(this);
        SavedConfig = runtimeConfig;
        SavedState = runtimeState;
    }

    /// <summary>Port of <c>ContextHandler::UpdateSharedProcessedContext</c>.</summary>
    internal void UpdateSharedProcessedContext(SharedProcessedContext newShared)
    {
        if (ReferenceEquals(Shared, newShared)) return;
        Shared.RemoveHandler(this);
        Shared = newShared;
        newShared.AddHandler(this);
    }

    /// <summary>RetrieveRuntimeConfig / RetrieveRuntimeState: the executor takes them.</summary>
    internal (RuntimeConfig Config, RuntimeState State) RetrieveRuntimeConfigAndState()
    {
        var config = SavedConfig ?? throw LiteRtLmException.Internal("Runtime config not found.");
        var state = SavedState ?? throw LiteRtLmException.Internal("Runtime state not found.");
        SavedConfig = null;
        SavedState = null;
        return (config, state);
    }

    /// <summary>The session's audio context (the context handler's): the streaming encoder's state while another session
    /// has the audio executor; null for sessions without the audio modality or with a static encoder.</summary>
    internal AudioStreamingContext? AudioContext { get; set; }

    internal Engine Engine => _engine;

    /// <summary>The session's benchmark info (the execution manager's SessionInfo::benchmark_info); null when
    /// benchmarking is disabled.</summary>
    internal BenchmarkInfo? BenchmarkInfo { get; set; }

    /// <summary>Port of <c>GetBenchmarkInfo</c>: a copy of the session's benchmark info.</summary>
    public BenchmarkInfo GetBenchmarkInfo() => BenchmarkInfo?.Clone() ??
        throw LiteRtLmException.Internal("Benchmark is not enabled. Please make sure the BenchmarkParams is set in the EngineSettings.");

    /// <summary>Port of <c>GetMutableBenchmarkInfo</c> (ExecutionManager::GetMutableBenchmarkInfo): the session's
    /// benchmark info itself.</summary>
    public BenchmarkInfo GetMutableBenchmarkInfo() => BenchmarkInfo ??
        throw LiteRtLmException.InvalidArgument("Session does not have benchmark info.");

    public bool IsClosed { get; private set; }

    internal Session(Engine engine, SessionConfig config)
    {
        _engine = engine;
        Config = config;
        // RegisterNewSession: the stop token detector of the session's stop token sequences.
        StopTokenDetector = new StopTokenDetector(config.NumOutputCandidates);
        foreach (var s in config.StopTokenIds) StopTokenDetector.AddStopTokenSequence(s);
        RandomState = RandomState.FromSeed(config.SamplerParams.Seed);
    }

    private ExecutionManager ExecutionManager => _engine.ExecutionManager;

    private ExecutionManager CheckedExecutionManager()
    {
        if (IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        return _engine.ExecutionManager;
    }

    private enum ContentType { NA, First, Middle, Last }

    private string BosString => Config.StartTokenId >= 0 ? _engine.Tokenizer.TokenIdsToText([Config.StartTokenId]) : "";

    /// <summary>Port of <c>ApplyPromptTemplates</c>: the BOS on the first turn, and the user prefix / user suffix plus
    /// model prefix around the contents.</summary>
    private List<InputData> ApplyPromptTemplates(IReadOnlyList<InputData> contents, ContentType type, bool isFirstTurn)
    {
        string bos = BosString;
        var templated = new List<InputData>();
        if (!Config.ApplyPromptTemplateInSession)
        {
            if (isFirstTurn && bos.Length > 0) templated.Add(new InputText(bos));
            foreach (var c in contents) templated.Add(c.CreateCopy());
            return templated;
        }
        if (isFirstTurn && bos.Length > 0) templated.Add(new InputText(bos));
        string prefix = Config.PromptTemplates?.User?.Prefix ?? "";
        string suffix = (Config.PromptTemplates?.User?.Suffix ?? "") + (Config.PromptTemplates?.Model?.Prefix ?? "");
        for (int i = 0; i < contents.Count; i++)
        {
            bool isFirstChunk = i == 0;
            if (contents[i] is InputText inputText)
            {
                string raw = inputText.GetRawTextString();
                if (bos.Length > 0 && raw.StartsWith(bos, StringComparison.Ordinal))
                    throw LiteRtLmException.InvalidArgument("Input contains bos control token. Control token should not be included in the input.");
                string text = isFirstChunk && type == ContentType.First ? prefix + raw : type == ContentType.Last ? raw + suffix : raw;
                if (text.Length > 0) templated.Add(new InputText(text));
            }
            else
            {
                if (isFirstChunk && type == ContentType.First && prefix.Length > 0) templated.Add(new InputText(prefix));
                templated.Add(contents[i].CreateCopy());
                if (type == ContentType.Last && suffix.Length > 0) templated.Add(new InputText(suffix));
            }
        }
        return templated;
    }

    /// <summary>Port of <c>PreprocessContents</c> / <c>StringToProcessedInputText</c>: raw texts become token ids
    /// (empty texts are dropped); images and audio must already be preprocessed tensors.</summary>
    private List<InputData> PreprocessContents(IReadOnlyList<InputData> contents)
    {
        string bos = BosString;
        // When benchmarking multimodal inputs, ApplyPromptTemplates splits the turn into several InputText chunks around
        // the image / audio (BOS, user turn prefix, prompt + turn suffix): only the last non-empty raw InputText chunk
        // is resized to num_prefill_tokens and timed by TimeTextToTokenIds.
        int lastTextIndex = -1;
        if (BenchmarkInfo is not null)
            for (int i = contents.Count - 1; i >= 0; i--)
                if (contents[i] is InputText { IsTensorBuffer: false } t && t.GetRawTextString().Length > 0)
                {
                    lastTextIndex = i;
                    break;
                }
        var preprocessed = new List<InputData>();
        for (int index = 0; index < contents.Count; index++)
        {
            var content = contents[index];
            switch (content)
            {
                case InputText text when text.IsTensorBuffer:
                    preprocessed.Add(text.CreateCopy());
                    break;
                case InputText text:
                {
                    string raw = text.GetRawTextString();
                    if (raw.Length == 0) continue;
                    bool bosFound = bos.Length > 0 && raw.StartsWith(bos, StringComparison.Ordinal);
                    if (bosFound) raw = raw[bos.Length..];
                    // StringToProcessedInputText.
                    var benchmarkInfo = index == lastTextIndex ? BenchmarkInfo : null;
                    int benchmarkPrefillTokenCount = 0;
                    if (benchmarkInfo is not null)
                    {
                        benchmarkPrefillTokenCount = benchmarkInfo.GetBenchmarkParams().NumPrefillTokens;
                        benchmarkInfo.TimeTextToTokenIdsStart();
                    }
                    var ids = _engine.Tokenizer.TextToTokenIds(raw);
                    // A benchmark with num_prefill_tokens prefills that many tokens: the ids are truncated or padded with
                    // zeros (std::vector::resize).
                    if (benchmarkPrefillTokenCount > 0) Array.Resize(ref ids, benchmarkPrefillTokenCount);
                    else if (bosFound) ids = [Config.StartTokenId, .. ids];
                    benchmarkInfo?.TimeTextToTokenIdsEnd(ids.Length);
                    preprocessed.Add(new InputText(ids));
                    break;
                }
                case InputImage image:
                    if (!image.IsTensorBuffer && !image.IsTensorBufferMap)
                        throw LiteRtLmException.Internal("Image must be preprocessed before being used in SessionAdvanced.");
                    preprocessed.Add(image.CreateCopy());
                    break;
                case InputImageEnd:
                    preprocessed.Add(new InputImageEnd());
                    break;
                case InputAudio audio:
                    if (!audio.IsTensorBuffer && !audio.IsAudioEmbeddings)
                        throw LiteRtLmException.Internal("Audio must be preprocessed before being used in SessionAdvanced.");
                    preprocessed.Add(audio.CreateCopy());
                    break;
                case InputAudioEnd:
                    preprocessed.Add(new InputAudioEnd());
                    break;
                default:
                    throw LiteRtLmException.Internal("Unsupported input type in preprocessed_contents.");
            }
        }
        return preprocessed;
    }

    /// <summary>Port of <c>ForgetPrefillIfInputDoesNotFit</c>: the callback of prefill task <paramref name="taskId"/>,
    /// which calls <paramref name="callback"/>. A prefill whose input does not fit in the context window fails with
    /// ResourceExhausted before it changes the context; if no task follows it yet, the session goes back to the state and
    /// the task dependencies it had before the prefill, so that the next task does not depend on the failed one.</summary>
    private Action<StatusOr<Responses>> ForgetPrefillIfInputDoesNotFit(int taskId, Action<StatusOr<Responses>>? callback)
    {
        var stateBeforePrefill = _state;
        var taskIdsBeforePrefill = _lastTaskIds;
        return responses =>
        {
            if (responses.Code == StatusCode.ResourceExhausted)
            {
                lock (_mutex)
                {
                    if (_lastTaskIds.Count == 1 && _lastTaskIds.Contains(taskId))
                    {
                        _state = stateBeforePrefill;
                        _lastTaskIds = taskIdsBeforePrefill;
                    }
                }
            }
            callback?.Invoke(responses);
        };
    }

    /// <summary>Port of <c>RunPrefill</c>: prefills <paramref name="contents"/> (BOS and prompt templates applied) and
    /// waits until the session is done. An input that doesn't fit in the space left in the context window fails with
    /// ResourceExhausted and leaves the context unchanged; the session can still be used.</summary>
    public void RunPrefill(IReadOnlyList<InputData> contents)
    {
        StatusOr<Responses> status = new Responses(TaskState.Unknown);
        RunPrefillAsync(contents, r => status = r);
        // Waits on the session, whose timeout restarts on progress, rather than on the task, whose timeout is a total
        // deadline.
        WaitOrCancel();
        _ = status.Value;
    }

    /// <summary>RunPrefill of raw texts.</summary>
    public void RunPrefill(IReadOnlyList<string> contents) => RunPrefill(contents.Select(c => (InputData)new InputText(c)).ToList());

    public void RunPrefill(string text) => RunPrefill([new InputText(text)]);

    /// <summary>Waits until the session is done; if that fails, cancels its tasks and rethrows.</summary>
    private void WaitOrCancel()
    {
        try
        {
            WaitUntilDone();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded)
        {
            CancelProcess();
            throw;
        }
    }

    /// <summary>Port of <c>RunPrefillAsync</c>: queues the prefill of <paramref name="contents"/> and returns at once;
    /// <paramref name="callback"/> receives the task's states and finally its end state or error.</summary>
    public TaskController RunPrefillAsync(IReadOnlyList<InputData> contents, Action<StatusOr<Responses>>? callback)
    {
        if (contents.Count == 0) throw LiteRtLmException.InvalidArgument("Input is empty.");
        lock (_mutex)
        {
            var cancelled = new CancellationTokenSource();
            var executionManager = CheckedExecutionManager();
            List<InputData> preprocessedContents;
            // A benchmark with num_prefill_tokens > 0 prefills the contents without prompt templates (and BOS).
            if (BenchmarkInfo is not null && BenchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0)
                preprocessedContents = PreprocessContents(contents);
            else
            {
                bool isFirstTurn = _state == SessionState.Fresh;
                var contentType = Config.ApplyPromptTemplateInSession
                    ? isFirstTurn || _state == SessionState.Decoded ? ContentType.First : ContentType.Middle
                    : ContentType.NA;
                preprocessedContents = PreprocessContents(ApplyPromptTemplates(contents, contentType, isFirstTurn));
            }
            int taskId = executionManager.GetNewTaskId();
            executionManager.AddPrefillTask(this, taskId, preprocessedContents, _lastTaskIds, cancelled,
                ForgetPrefillIfInputDoesNotFit(taskId, callback));
            _state = SessionState.Prefilled;
            _lastTaskIds = [taskId];
            return new AdvancedTaskController(taskId, cancelled, executionManager, this);
        }
    }

    /// <summary>Port of <c>PrefillPreprocessedContents</c>: like <see cref="RunPrefillAsync"/>, for contents that are
    /// already preprocessed (token ids, image / audio tensors): no BOS or prompt templates are added.</summary>
    public TaskController PrefillPreprocessedContents(IReadOnlyList<InputData> preprocessedContents, Action<StatusOr<Responses>>? callback)
    {
        lock (_mutex)
        {
            var cancelled = new CancellationTokenSource();
            var executionManager = CheckedExecutionManager();
            int taskId = executionManager.GetNewTaskId();
            executionManager.AddPrefillTask(this, taskId, [.. preprocessedContents], _lastTaskIds, cancelled,
                ForgetPrefillIfInputDoesNotFit(taskId, callback));
            _state = SessionState.Prefilled;
            _lastTaskIds = [taskId];
            return new AdvancedTaskController(taskId, cancelled, executionManager, this);
        }
    }

    /// <summary>Port of <c>RunDecode</c>: decodes until a stop token, the output budget or the context limit.</summary>
    public Responses RunDecode(int? maxOutputTokens = null, Action<Responses>? onStep = null, CancellationToken cancellation = default) =>
        RunDecode(new DecodeConfig { MaxOutputTokens = maxOutputTokens }, onStep, cancellation);

    /// <summary>Port of <c>RunDecode(decode_config)</c>: decodes with the config's output limit and decoding constraints
    /// and waits until the session is done; the streamed responses are collected into one.</summary>
    /// <remarks>Port note: <paramref name="onStep"/> (each streamed response) and <paramref name="cancellation"/> are the
    /// port's. A decode that <paramref name="cancellation"/> cancels fails with Cancelled ("Process cancelled."), and one
    /// whose <paramref name="onStep"/> throws ends before its next step with that exception; either is then, like a
    /// prefill that doesn't fit, dropped from the session's task dependencies, so that the session's next tasks run (a
    /// decode cancelled by <see cref="CancelProcess"/> returns its Cancelled state like upstream).</remarks>
    public Responses RunDecode(DecodeConfig decodeConfig, Action<Responses>? onStep = null, CancellationToken cancellation = default)
    {
        int numCandidates = Config.NumOutputCandidates;
        var collected = new Responses(TaskState.Created)
        {
            Texts = [.. Enumerable.Repeat("", numCandidates)],
            Scores = [.. new float[numCandidates]],
            TokenIds = [.. Enumerable.Range(0, numCandidates).Select(_ => Array.Empty<int>())],
        };
        Exception? error = null;
        Exception? onStepError = null;
        using var onStepFailed = new CancellationTokenSource();
        using var decodeCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellation, onStepFailed.Token);
        int numDecodeTokens = 0;
        var tokenIds = Enumerable.Range(0, numCandidates).Select(_ => new List<int>()).ToArray();
        void DecodeSyncCallback(StatusOr<Responses> result)
        {
            if (error is not null || onStepError is not null) return;
            if (!result.Ok)
            {
                error = result.Error;
                return;
            }
            var responses = result.Value;
            collected.TaskState = responses.TaskState;
            bool isEnd = TaskStates.IsTaskEndState(responses.TaskState);
            // A response of a task that is not completed and has no text or score adds nothing.
            if (!isEnd && responses.Texts.Count == 0 && responses.Scores.Count == 0) return;
            if (!isEnd && responses.Texts.Count > 0 && onStep is not null)
            {
                try
                {
                    onStep(responses);
                }
                catch (Exception e)
                {
                    // The step callback's failure ends the decode like a cancellation (before its next step) and is
                    // rethrown.
                    onStepError = e;
                    onStepFailed.Cancel();
                    return;
                }
            }
            // Accumulates the scores, the texts and the token ids.
            if (collected.Scores.Count == responses.Scores.Count)
                for (int i = 0; i < responses.Scores.Count; i++) collected.Scores[i] += responses.Scores[i];
            if (collected.Texts.Count == responses.Texts.Count)
            {
                numDecodeTokens++;
                for (int i = 0; i < responses.Texts.Count; i++) collected.Texts[i] += responses.Texts[i];
            }
            else if (responses.Texts.Count > 0)
            {
                error = LiteRtLmException.Internal($"Decode responses size mismatch: {collected.Texts.Count} vs {responses.Texts.Count}");
                return;
            }
            if (tokenIds.Length == responses.TokenIds.Count)
                for (int i = 0; i < responses.TokenIds.Count; i++) tokenIds[i].AddRange(responses.TokenIds[i]);
            // Normalizes the scores by the number of decode tokens once the task is completed.
            if (isEnd)
            {
                collected.ExecutorStats = responses.ExecutorStats;
                for (int i = 0; i < responses.Scores.Count; i++) collected.Scores[i] /= Math.Max(1, numDecodeTokens);
            }
        }
        HashSet<int> taskIdsBeforeDecode;
        int decodeTaskId;
        lock (_mutex)
        {
            taskIdsBeforeDecode = _lastTaskIds;
            RunDecodeAsyncLocked(DecodeSyncCallback, decodeConfig, decodeCancellation.Token);
            decodeTaskId = _lastTaskIds.Single();
        }
        WaitOrCancel();
        void ForgetDecode()
        {
            lock (_mutex)
            {
                if (_lastTaskIds.Count == 1 && _lastTaskIds.Contains(decodeTaskId)) _lastTaskIds = taskIdsBeforeDecode;
            }
        }
        if (onStepError is not null)
        {
            ForgetDecode();
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(onStepError);
        }
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
        if (collected.TaskState == TaskState.Cancelled && cancellation.IsCancellationRequested)
        {
            ForgetDecode();
            throw new LiteRtLmException(StatusCode.Cancelled, "Process cancelled.");
        }
        for (int i = 0; i < numCandidates; i++) collected.TokenIds[i] = [.. tokenIds[i]];
        return collected;
    }

    /// <summary>Port of <c>RunDecodeAsync</c>: queues the decode (after the prompt template's model prefix) and returns
    /// at once; <paramref name="callback"/> receives the task's states, each streamed response and finally the end state
    /// (with the turn's executor stats) or the error.</summary>
    public TaskController RunDecodeAsync(Action<StatusOr<Responses>>? callback, DecodeConfig? decodeConfig = null)
    {
        lock (_mutex) return RunDecodeAsyncLocked(callback, decodeConfig ?? new DecodeConfig(), default);
    }

    private TaskController RunDecodeAsyncLocked(Action<StatusOr<Responses>>? callback, DecodeConfig decodeConfig, CancellationToken extraCancellation)
    {
        if (_state != SessionState.Prefilled) throw LiteRtLmException.Internal("Session is not prefilled yet.");
        var cancelled = new CancellationTokenSource();
        var executionManager = CheckedExecutionManager();
        // A last prefill before the decode sets the prompt up for it (the model turn prefix).
        if (Config.ApplyPromptTemplateInSession)
        {
            var templatedContents = ApplyPromptTemplates([new InputText("")], ContentType.Last, isFirstTurn: false);
            if (templatedContents.Count > 0)
            {
                var preprocessedContents = PreprocessContents(templatedContents);
                int prefillTaskId = executionManager.GetNewTaskId();
                executionManager.AddPrefillTask(this, prefillTaskId, preprocessedContents, _lastTaskIds, cancelled, _ => { });
                _lastTaskIds = [prefillTaskId];
            }
        }
        _state = SessionState.Decoded;
        int taskId = executionManager.GetNewTaskId();
        // AddDecodeTask: the decode config's suppress tokens, or else the session config's.
        if (decodeConfig.SuppressTokensConfig is null && Config.SuppressTokens.Count > 0)
        {
            decodeConfig = decodeConfig.Clone();
            decodeConfig.SuppressTokensConfig = new SuppressTokensConfig(Config.SuppressTokens);
        }
        executionManager.AddDecodeTask(this, taskId, _lastTaskIds, decodeConfig, decodeConfig.MaxOutputTokens ?? Config.MaxOutputTokens, cancelled,
            callback, extraCancellation);
        _lastTaskIds = [taskId];
        return new AdvancedTaskController(taskId, cancelled, executionManager, this);
    }

    /// <summary>Port of <c>ValidateScoringTargets</c>: one target text, or several that are each a single token (with
    /// one output candidate).</summary>
    private void ValidateScoringTargets(IReadOnlyList<string> targetText)
    {
        if (targetText.Count == 0) throw LiteRtLmException.InvalidArgument("Target text must not be empty.");
        if (targetText.Count == 1) return;
        if (Config.NumOutputCandidates != 1)
            throw LiteRtLmException.InvalidArgument("Scoring several target texts requires num_output_candidates == 1.");
        bool allSingleToken = targetText.All(text =>
        {
            try
            {
                return _engine.Tokenizer.TextToTokenIds(text).Length == 1;
            }
            catch (LiteRtLmException)
            {
                return false;
            }
        });
        if (!allSingleToken) throw LiteRtLmException.InvalidArgument("Target text size should be 1 unless every target text is a single token.");
    }

    /// <summary>Port of <c>RunTextScoring</c>: log-likelihoods of the target texts after the prefilled context.</summary>
    public Responses RunTextScoring(IReadOnlyList<string> targetTexts, bool storeTokenLengths = false)
    {
        StatusOr<Responses>? collected = null;
        RunTextScoringAsync(targetTexts, r => collected = r, storeTokenLengths);
        WaitOrCancel();
        return collected?.Value ?? throw LiteRtLmException.Internal("The scoring task gave no responses.");
    }

    /// <summary>Port of <c>RunTextScoringAsync</c>: queues the scoring of <paramref name="targetText"/> (rejected before
    /// any work is queued if the targets are invalid) and returns at once.</summary>
    public TaskController RunTextScoringAsync(IReadOnlyList<string> targetText, Action<StatusOr<Responses>>? callback, bool storeTokenLengths = false)
    {
        lock (_mutex)
        {
            ValidateScoringTargets(targetText);
            var executionManager = CheckedExecutionManager();
            var cancelled = new CancellationTokenSource();
            int taskId = executionManager.GetNewTaskId();
            executionManager.AddTextScoringTask(this, taskId, _lastTaskIds, [.. targetText], storeTokenLengths, cancelled, callback);
            return new AdvancedTaskController(taskId, cancelled, executionManager, this);
        }
    }

    /// <summary>Port of <c>GenerateContent</c> (deprecated upstream in favour of Conversation or RunPrefill /
    /// RunDecode): prefill then decode.</summary>
    public Responses GenerateContent(IReadOnlyList<InputData> contents)
    {
        RunPrefill(contents);
        return RunDecode(new DecodeConfig());
    }

    /// <summary>Port of <c>GenerateContentStream</c> (deprecated upstream): queues the prefill and, once it is done, the
    /// decode, whose responses stream to <paramref name="callback"/>; returns at once. A prefill that fails passes its
    /// error to the callback; one that ends otherwise than done, Cancelled ("Prefill task finished in cancelled state.").</summary>
    public void GenerateContentStream(IReadOnlyList<InputData> contents, Action<StatusOr<Responses>> callback, DecodeConfig? decodeConfig = null)
    {
        decodeConfig ??= new DecodeConfig();
        void PrefillCallback(StatusOr<Responses> prefillResponses)
        {
            if (!prefillResponses.Ok)
            {
                callback(prefillResponses);
                return;
            }
            var state = prefillResponses.Value.TaskState;
            if (state == TaskState.Done)
            {
                try
                {
                    RunDecodeAsync(callback, decodeConfig);
                }
                catch (LiteRtLmException e)
                {
                    System.Diagnostics.Trace.TraceError($"Failed to start decode task: {e.Message}");
                }
            }
            else if (TaskStates.IsTaskEndState(state))
            {
                callback(new LiteRtLmException(StatusCode.Cancelled, "Prefill task finished in cancelled state."));
            }
        }
        RunPrefillAsync(contents, PrefillCallback);
    }

    /// <summary>Port of <c>CancelProcess</c>: cancels the session's ongoing and queued tasks (they end with
    /// Cancelled; the tasks that depend on them with DependentTaskCancelled). Reusing the session afterwards is not
    /// supported upstream (its next tasks depend on the cancelled ones).</summary>
    public void CancelProcess()
    {
        if (IsClosed) return;
        try
        {
            ExecutionManager.CancelAllTasksInSession(this);
        }
        catch (LiteRtLmException e)
        {
            System.Diagnostics.Trace.TraceError($"Failed to cancel all tasks in session: {e.Message}");
        }
    }

    /// <summary>Port of <c>WaitUntilDone</c>: waits until all tasks of the session are done; DeadlineExceeded only if no
    /// task made progress for <see cref="Engine.DefaultTimeout"/>.</summary>
    public void WaitUntilDone()
    {
        var executionManager = CheckedExecutionManager();
        try
        {
            executionManager.WaitUntilSessionDone(this, Engine.DefaultTimeout);
            _waitTimedOut = false;
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded)
        {
            _waitTimedOut = true;
            throw;
        }
    }

    /// <summary>Port of <c>SessionAdvanced::Clone</c>: <see cref="CloneAsync"/>, then waits until the clone is done.</summary>
    /// <remarks>Port note: the clone is serialized with the engine's other work (like a conversation turn), so that it
    /// doesn't fall between the prefill and decode of a turn running on another thread.</remarks>
    public Session Clone() => _engine.RunSerialized(() =>
    {
        Exception? error = null;
        Session clone;
        lock (_mutex) clone = CloneAsyncLocked(r => error = r.Error);
        try
        {
            clone.WaitUntilDone();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded)
        {
            clone.CancelProcess();
            throw;
        }
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
        return clone;
    });

    /// <summary>Port of <c>CloneAsync</c>: a new session on the same engine that gets, once this session's queued tasks
    /// are done (AddCloneSessionTask), this session's processed context (shared, CloneContextHandler), copies of its
    /// runtime config and state, random state, last prefill token and benchmark info; it has this session's config and
    /// state now. Checkpoints are not copied. Returns at once; <paramref name="callback"/> receives the clone task's
    /// states.</summary>
    public Session CloneAsync(Action<StatusOr<Responses>>? callback)
    {
        lock (_mutex) return CloneAsyncLocked(callback);
    }

    /// <summary>A new session of this session's kind (CloneAsyncLocked).</summary>
    private protected virtual Session CreateClone() => new(_engine, Config);

    private Session CloneAsyncLocked(Action<StatusOr<Responses>>? callback)
    {
        var executionManager = CheckedExecutionManager();
        int taskId = executionManager.GetNewTaskId();
        // RegisterNewSession: the clone starts with a context of its own, which the clone task replaces.
        var clone = _engine.RegisterNewSession(CreateClone(), Config, BenchmarkInfo?.Clone());
        executionManager.AddCloneSessionTask(this, taskId, _lastTaskIds, clone, new CancellationTokenSource(), callback);
        _lastTaskIds = [taskId];
        clone._state = _state;
        clone._lastTaskIds = [taskId];
        return clone;
    }

    /// <summary>Closes the session (~SessionAdvanced): waits for its tasks (cancels them if that times out, or if a wait
    /// timed out before), then releases it; its context is dropped.</summary>
    public void Close()
    {
        if (IsClosed) return;
        var executionManager = ExecutionManager;
        if (_waitTimedOut) executionManager.CancelAllTasksInSession(this);
        else
        {
            try
            {
                executionManager.WaitUntilSessionDone(this, Engine.DefaultTimeout);
            }
            catch (LiteRtLmException e)
            {
                System.Diagnostics.Trace.TraceWarning($"Waiting for in-flight tasks while closing the session failed: {e.Message}");
                executionManager.CancelAllTasksInSession(this);
            }
            catch (Exception e)
            {
                // A callback's exception is the caller's to observe, not the release's.
                System.Diagnostics.Trace.TraceWarning($"A callback of the session failed: {e.Message}");
            }
        }
        executionManager.ReleaseSession(this);
        lock (_engine.ExecutorLock) _engine.Release(this);
        IsClosed = true;
    }

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public int CurrentStep
    {
        get
        {
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                return _engine.LlmExecutor.CurrentStep;
            }
        }
    }

    /// <summary>Port of <c>CheckpointInfo</c>.</summary>
    private sealed record Checkpoint(int Step, SessionState State, HashSet<int> LastTaskIds, int LastPrefillTokenId, ExecutorProcessedContext? Context);

    private readonly Dictionary<string, Checkpoint> _checkpoints = new(StringComparer.Ordinal);

    private void DropCheckpointsAfter(int step)
    {
        foreach (var k in _checkpoints.Where(p => p.Value.Step > step).Select(p => p.Key).ToList()) _checkpoints.Remove(k);
    }

    /// <summary>Port of <c>SaveCheckpoint</c>: remembers the current step under <paramref name="label"/>.</summary>
    public void SaveCheckpoint(string label)
    {
        lock (_mutex)
        lock (_engine.ExecutorLock)
        {
            _engine.EnsureActive(this);
            _checkpoints[label] = new Checkpoint(_engine.LlmExecutor.CurrentStep, _state, _lastTaskIds, LastPrefillTokenId, null);
        }
    }

    /// <summary>Port of <c>RewindToCheckpoint</c>: also restores the task dependencies of the checkpoint, so that a task
    /// that failed after it doesn't fail the tasks that follow the rewind.</summary>
    public void RewindToCheckpoint(string label)
    {
        lock (_mutex)
        {
            if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
            _state = cp.State;
            _lastTaskIds = cp.LastTaskIds;
            DropCheckpointsAfter(cp.Step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                LastPrefillTokenId = cp.LastPrefillTokenId;
                _engine.Locked(this).SetCurrentStep(cp.Step);
            }
        }
    }

    /// <summary>Port of <c>RewindToStep</c>: moves the session to <paramref name="step"/> (prefilled past step 0, fresh
    /// at it) and drops the checkpoints after it. It breaks the dependency chain: the end states of the earlier tasks
    /// no longer carry over.</summary>
    public void RewindToStep(int step)
    {
        lock (_mutex)
        {
            CheckedExecutionManager();
            _state = step > 0 ? SessionState.Prefilled : SessionState.Fresh;
            _lastTaskIds = [];
            DropCheckpointsAfter(step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                _engine.Locked(this).SetCurrentStep(step);
            }
        }
    }

    /// <summary>Port of <c>SaveContext</c>: saves the executor context under <paramref name="label"/>.</summary>
    public void SaveContext(string label)
    {
        lock (_mutex)
        lock (_engine.ExecutorLock)
        {
            _engine.EnsureActive(this);
            int currentStep = _engine.LlmExecutor.CurrentStep;
            // The context saved with the same label is released first, so that both are not alive at once.
            _checkpoints.Remove(label);
            _checkpoints[label] = new Checkpoint(currentStep, _state, _lastTaskIds, LastPrefillTokenId, _engine.Locked(this).SaveContext());
        }
    }

    /// <summary>Port of <c>RestoreContext</c>: restores and consumes the context saved under <paramref name="label"/>.</summary>
    public void RestoreContext(string label)
    {
        lock (_mutex)
        {
            if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
            if (cp.Context is null) throw LiteRtLmException.FailedPrecondition($"Checkpoint does not contain context: {label}");
            _state = cp.State;
            _lastTaskIds = cp.LastTaskIds;
            _checkpoints.Remove(label);
            DropCheckpointsAfter(cp.Step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                LastPrefillTokenId = cp.LastPrefillTokenId;
                var executor = _engine.Locked(this);
                executor.SetCurrentStep(cp.Step);
                executor.RestoreContext(cp.Context);
            }
        }
    }
}

/// <summary>Port of <c>CalculateInputDataTokens</c> (session_utils.cc): the number of tokens a prompt's inputs take in
/// the context.</summary>
public static class SessionUtils
{
    public static int CalculateInputDataTokens(IReadOnlyList<InputData> contents, Engine engine)
    {
        int total = 0;
        VisionExecutorProperties? visionProps = null;
        AudioExecutorProperties? audioProps = null;
        for (int i = 0; i < contents.Count; i++)
        {
            switch (contents[i])
            {
                case InputText text:
                    total += text.IsTensorBuffer ? text.GetPreprocessedTextTensor().Length : engine.Tokenizer.TextToTokenIds(text.GetRawTextString()).Length;
                    break;
                case InputImage image:
                    visionProps ??= engine.GetVisionExecutorProperties();
                    total += CalculateImageTokens(image, visionProps);
                    break;
                case InputAudio audio:
                    audioProps ??= engine.GetAudioExecutorProperties();
                    bool isFlush = i + 1 < contents.Count && contents[i + 1] is InputAudioEnd;
                    total += CalculateAudioTokens(audio, audioProps, isFlush);
                    break;
                case InputImageEnd:
                case InputAudioEnd:
                    total += 1;
                    break;
            }
        }
        return total;
    }

    private static int CalculateImageTokens(InputImage image, VisionExecutorProperties props)
    {
        int tokens = props.NumTokensPerImage;
        if (props.PatchNumShrinkFactor is int shrink && image.IsTensorBufferMap && image.TensorMap!.TryGetValue("positions_xy", out var positions))
        {
            var dims = positions.TensorType.Layout.Dimensions;
            if (dims.Length >= 2)
            {
                if (shrink <= 0) throw LiteRtLmException.InvalidArgument("vision_properties.patch_num_shrink_factor must be strictly positive.");
                tokens = (dims[1] + shrink - 1) / shrink;
            }
        }
        return tokens;
    }

    private static int CalculateStreamingAudioTokens(int inputSequenceLength, AudioExecutorProperties props, bool isFlush)
    {
        int window = props.StreamingChunkSize, overlap = props.StreamingChunkOverlapSize, stride = window - overlap, shrink = props.AudioShrinkFactor;
        if (stride <= 0 || window <= overlap) throw LiteRtLmException.InvalidArgument("Invalid audio streaming chunk/overlap size.");
        int chunkOutputTokens = stride / shrink;
        if (!isFlush) return inputSequenceLength >= window ? (inputSequenceLength - overlap) / stride * chunkOutputTokens : 0;
        if (inputSequenceLength <= overlap) return 0;
        int numChunks = (inputSequenceLength - overlap + stride - 1) / stride;
        int lastChunkLength = Math.Min(window, inputSequenceLength - (numChunks - 1) * stride);
        int lastChunkTokens = Math.Min(chunkOutputTokens, (lastChunkLength + shrink - 1) / shrink);
        return (numChunks - 1) * chunkOutputTokens + lastChunkTokens;
    }

    private static int CalculateAudioTokens(InputAudio audio, AudioExecutorProperties props, bool isFlush)
    {
        var dims = audio.GetPreprocessedAudioTensor().TensorType.Layout.Dimensions;
        int inputSequenceLength = dims.Length >= 2 ? dims[^2] : 0;
        if (inputSequenceLength <= 0) throw LiteRtLmException.InvalidArgument("Invalid or empty audio sequence length in TensorBuffer.");
        int shrink = props.AudioShrinkFactor;
        if (shrink <= 0) throw LiteRtLmException.InvalidArgument("audio_properties.audio_shrink_factor must be strictly positive.");
        if (props.IsStreamingModel) return CalculateStreamingAudioTokens(inputSequenceLength, props, isFlush);
        return (inputSequenceLength + shrink - 1) / shrink;
    }
}
