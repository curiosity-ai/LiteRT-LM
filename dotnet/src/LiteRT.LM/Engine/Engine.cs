// Port of runtime/core/engine_advanced_impl.cc and runtime/core/session_advanced.cc, with the session utilities of
// runtime/core/session_utils.cc, the vision / audio executor handling of
// runtime/framework/resource_management/resource_manager.cc (AcquireVisionExecutor, AcquireAudioExecutor) and
// SerialExecutionManager::ProcessAndCombineContents / EncodeAudio / ResetAudio / FlushAudio, and the audio contexts of
// ResourceManager::CreateContextHandler / CloneContextHandler / AcquireExecutorWithContextHandler (each session with the
// audio modality on a streaming encoder has its own streaming state, switched with the LLM context). Port note: upstream
// schedules prefill / decode tasks on an execution manager and switches executor contexts between sessions; this port
// runs the tasks synchronously and switches contexts when a session runs.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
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

    /// <summary>A copy (upstream's engine keeps its EngineSettings by value).</summary>
    public EngineSettings Clone() => (EngineSettings)MemberwiseClone();
}

/// <summary>Port of <c>Engine</c> (EngineAdvancedImpl): loads a .litertlm model and creates sessions.</summary>
public sealed class Engine : IDisposable
{
    private readonly LlmLiteRtCompiledModelExecutor _executor;
    private readonly VisionLiteRtCompiledModelExecutor? _visionExecutor;
    private readonly AudioLiteRtCompiledModelExecutor? _audioExecutor;
    private readonly Func<string, Model?> _getModel;
    private Session? _activeSession;
    /// <summary>The sessions that are not closed (the execution manager's session list).</summary>
    private readonly HashSet<Session> _livingSessions = new(ReferenceEqualityComparer.Instance);

    public Tokenizer.Tokenizer Tokenizer { get; }
    public LlmMetadata? LlmMetadata { get; }
    public EngineSettings Settings { get; }

    private Engine(EngineSettings settings, Tokenizer.Tokenizer tokenizer, LlmMetadata? metadata, LlmLiteRtCompiledModelExecutor executor,
        VisionLiteRtCompiledModelExecutor? visionExecutor, AudioLiteRtCompiledModelExecutor? audioExecutor, Func<string, Model?> getModel)
    {
        Settings = settings;
        Tokenizer = tokenizer;
        LlmMetadata = metadata;
        _executor = executor;
        _visionExecutor = visionExecutor;
        _audioExecutor = audioExecutor;
        _getModel = getModel;
    }

    /// <summary>Creates an engine from a .litertlm file (port of <c>EngineFactory::CreateDefault</c> on the CPU).</summary>
    public static Engine Create(EngineSettings settings)
    {
        // The engine updates its own copy (e.g. MaybeSelectVisionSignatures sets the max vision tokens per image).
        settings = settings.Clone();
        string path = settings.ModelPath;
        using var header = LitertlmHeader.Read(path, new ReadHeaderOptions { Verify = true });
        LlmMetadata? metadata = null;
        var mdSection = header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.LlmMetadataProto);
        if (mdSection != null) metadata = LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadSectionBytes(path, mdSection));
        Tokenizer.Tokenizer tokenizer;
        var sp = header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.SpTokenizer);
        if (sp != null) tokenizer = SentencePieceTokenizer.CreateFromBuffer(LitertlmReader.ReadSectionBytes(path, sp));
        else if (header.Sections.FirstOrDefault(s => s.DataType == AnySectionDataType.HfTokenizerZlib) is { } hf)
            tokenizer = HuggingFaceTokenizer.CreateFromJson(LitertlmReader.ReadHfTokenizerJson(path, hf));
        else throw LiteRtLmException.NotFound("The model has no tokenizer.");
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
        int maxNumTokens = settings.MaxNumTokens;
        if (maxNumTokens == 0 && metadata is { MaxNumTokens: > 0 }) maxNumTokens = metadata.MaxNumTokens;
        var env = LiteRT.Environment.Create();
        // InitializeAuxiliaryExecutorComponents: the embedding lookups of models that take embeddings.
        var (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(env, GetModel);
        LlmLiteRtCompiledModelExecutor executor;
        try
        {
            executor = LlmLiteRtCompiledModelExecutor.Create(
                new LlmExecutorSettings { Backend = settings.Backend, MaxNumTokens = maxNumTokens, NumThreads = settings.NumThreads },
                env, model, embeddingLookup, perLayerEmbeddingLookup);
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
        return new Engine(settings, tokenizer, metadata, executor, vision, audio, GetModel);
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
    internal ExecutorInputs ProcessAndCombineContents(IReadOnlyList<InputData> preprocessedContents)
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
                    ExecutorVisionData data;
                    if (image.IsTensorBuffer) data = AcquireVisionExecutor().Encode(image.Tensor!);
                    else if (image.IsTensorBufferMap) data = AcquireVisionExecutor().Encode(image.TensorMap!);
                    else throw LiteRtLmException.FailedPrecondition("Image tensor or tensor map is null in preprocessed_contents.");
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
                        data = AcquireAudioExecutor().Encode(audio.GetPreprocessedAudioTensor());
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

    public LlmLiteRtCompiledModelExecutor Executor => _executor;

    /// <summary>Port of <c>Engine::CreateSession</c>.</summary>
    public Session CreateSession(SessionConfig? config = null)
    {
        config ??= SessionConfig.CreateDefault();
        config.MaybeUpdateAndValidate(LlmMetadata);
        // The session's context handler starts with a fresh context; it is restored when the session first runs. The
        // audio context needs no executor state (CreateNewContext builds a fresh one).
        var llmContext = LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = config.SamplerParams, OutputHeads = config.NumOutputCandidates });
        // CreateContextHandler loads the audio executor first; RegisterNewSession then checks both modalities.
        if (config.AudioModalityEnabled) TryLoadingAudioExecutor();
        var audioContext = CreateAudioContext(config);
        if (config.VisionModalityEnabled) TryLoadingVisionExecutor();
        Session session = config.EnableAudioSessionAdvanced ? new AudioSessionAdvanced(this, config) : new Session(this, config);
        session.SavedContext = llmContext;
        session.AudioContext = audioContext;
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

    internal void EnsureActive(Session s)
    {
        if (s.IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        if (ReferenceEquals(_activeSession, s)) return;
        var previous = _activeSession is { IsClosed: false } p ? p : null;
        if (previous is not null) previous.SavedContext = _executor.CloneContext();
        _executor.RestoreContext(s.SavedContext!);
        s.SavedContext = null;
        // Save the outgoing audio context (the audio executor holds its live state), then restore the incoming one.
        if (previous?.AudioContext is not null) previous.AudioContext = AcquireAudioExecutor().CloneContext();
        if (s.AudioContext is { } audioContext) AcquireAudioExecutor().RestoreContext(audioContext.Clone());
        _activeSession = s;
    }

    /// <summary>ResourceManager::CloneContextHandler: the session's context, live from the executor when it has it.</summary>
    internal LlmLiteRtCompiledModelExecutor.LlmContext CloneContextOf(Session s) =>
        ReferenceEquals(_activeSession, s) ? _executor.CloneContext() : LlmLiteRtCompiledModelExecutor.CopyContext(s.SavedContext!);

    /// <summary>The audio context of ResourceManager::CloneContextHandler: live from the audio executor when the session
    /// is loaded, otherwise a copy of its stored one.</summary>
    internal AudioStreamingContext? CloneAudioContextOf(Session s)
    {
        if (s.AudioContext is null) return null;
        return ReferenceEquals(_activeSession, s) ? AcquireAudioExecutor().CloneContext() : s.AudioContext.Clone();
    }

    /// <summary>Registers a cloned session (RegisterNewSession).</summary>
    internal void Register(Session s)
    {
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
        if (ReferenceEquals(_activeSession, s) || empty) _activeSession = null;
        s.SavedContext = null;
        s.AudioContext = null;
    }

    public void Dispose()
    {
        _executor.Dispose();
        _visionExecutor?.Dispose();
        _audioExecutor?.Dispose();
    }
}

/// <summary>Port of <c>SessionAdvanced</c>.</summary>
public class Session
{
    private enum SessionState { Fresh, Prefilled, Decoded }

    private readonly Engine _engine;
    private readonly StopTokenDetector _stopTokenDetector;
    private RandomState _randomState;
    private SessionState _state = SessionState.Fresh;
    private int _lastPrefillTokenId = -1;

    public SessionConfig Config { get; }

    /// <summary>The session's executor context while another session has the executor.</summary>
    internal LlmLiteRtCompiledModelExecutor.LlmContext? SavedContext { get; set; }

    /// <summary>The session's audio context (the context handler's): the streaming encoder's state while another session
    /// has the audio executor; null for sessions without the audio modality or with a static encoder.</summary>
    internal AudioStreamingContext? AudioContext { get; set; }

    internal Engine Engine => _engine;

    public bool IsClosed { get; private set; }

    /// <summary>Port of <c>SessionAdvanced::Clone</c> (AddCloneSessionTask): a new session on the same engine with a
    /// copy of this session's context, config, session state, random state and last prefill token; checkpoints are not
    /// copied.</summary>
    public Session Clone() => _engine.RunSerialized(() =>
    {
        if (IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        var clone = CreateClone();
        clone.SavedContext = _engine.CloneContextOf(this);
        clone.AudioContext = _engine.CloneAudioContextOf(this);
        clone._state = _state;
        clone._lastPrefillTokenId = _lastPrefillTokenId;
        clone._randomState = _randomState.Clone();
        _engine.Register(clone);
        return clone;
    });

    /// <summary>A new session of this session's kind (CloneAsyncLocked).</summary>
    private protected virtual Session CreateClone() => new(_engine, Config);

    /// <summary>Closes the session; its context is dropped.</summary>
    public void Close()
    {
        if (IsClosed) return;
        _engine.Release(this);
        IsClosed = true;
    }

    internal Session(Engine engine, SessionConfig config)
    {
        _engine = engine;
        Config = config;
        _stopTokenDetector = new StopTokenDetector(config.NumOutputCandidates);
        foreach (var s in config.StopTokenIds) _stopTokenDetector.AddStopTokenSequence(s);
        _randomState = RandomState.FromSeed(config.SamplerParams.Seed);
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
        var preprocessed = new List<InputData>();
        foreach (var content in contents)
        {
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
                    var ids = _engine.Tokenizer.TextToTokenIds(raw);
                    preprocessed.Add(new InputText(bosFound ? [Config.StartTokenId, .. ids] : ids));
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

    /// <summary>Port of <c>RunPrefill</c>.</summary>
    public void RunPrefill(IReadOnlyList<InputData> contents)
    {
        if (contents.Count == 0) throw LiteRtLmException.InvalidArgument("Input is empty.");
        _engine.EnsureActive(this);
        bool isFirstTurn = _state == SessionState.Fresh;
        var type = Config.ApplyPromptTemplateInSession ? (isFirstTurn || _state == SessionState.Decoded ? ContentType.First : ContentType.Middle) : ContentType.NA;
        var preprocessed = PreprocessContents(ApplyPromptTemplates(contents, type, isFirstTurn));
        // SessionAdvanced marks the session prefilled when it queues the task; the execution manager
        // (ProcessAndCombineContents) then encodes the media and fails a prefill without any token.
        _state = SessionState.Prefilled;
        ExecutorInputs inputs;
        try
        {
            inputs = _engine.ProcessAndCombineContents(preprocessed);
        }
        catch (LiteRtLmException e) when (e.Message == "No token IDs found in preprocessed_contents." && Config.AudioModalityEnabled &&
                                          _engine.AcquireAudioExecutor().GetAudioExecutorProperties().IsStreamingModel)
        {
            // ThreadedExecutionManager: an audio chunk smaller than the streaming encoder's input is buffered for the next
            // chunk; the empty prefill is skipped.
            return;
        }
        Tasks.Prefill(_engine.Executor, inputs);
        _lastPrefillTokenId = inputs.TokenIds[^1];
    }

    /// <summary>RunPrefill of raw texts.</summary>
    public void RunPrefill(IReadOnlyList<string> contents) => RunPrefill(contents.Select(c => (InputData)new InputText(c)).ToList());

    public void RunPrefill(string text) => RunPrefill([new InputText(text)]);

    /// <summary>Port of <c>RunDecode</c>: decodes until a stop token, the output budget or the context limit.</summary>
    public Responses RunDecode(int? maxOutputTokens = null, Action<Responses>? onStep = null, CancellationToken cancellation = default) =>
        RunDecode(new DecodeConfig { MaxOutputTokens = maxOutputTokens }, onStep, cancellation);

    /// <summary>Port of <c>RunDecode(decode_config)</c>: decodes with the config's output limit and decoding constraints.</summary>
    public Responses RunDecode(DecodeConfig decodeConfig, Action<Responses>? onStep = null, CancellationToken cancellation = default)
    {
        int? maxOutputTokens = decodeConfig.MaxOutputTokens;
        _engine.EnsureActive(this);
        if (_state != SessionState.Prefilled) throw LiteRtLmException.Internal("Session is not prefilled yet.");
        if (Config.ApplyPromptTemplateInSession)
        {
            var suffix = PreprocessContents(ApplyPromptTemplates([new InputText("")], ContentType.Last, isFirstTurn: false));
            if (suffix.Count > 0) Tasks.Prefill(_engine.Executor, _engine.ProcessAndCombineContents(suffix));
        }
        _state = SessionState.Decoded;
        _stopTokenDetector.ResetBatch();
        var r = Tasks.Decode(_engine.Executor, _engine.Tokenizer, _stopTokenDetector, Config.NumOutputCandidates, _randomState,
            maxOutputTokens ?? Config.MaxOutputTokens, onStep, cancellation, decodeConfig);
        return r;
    }

    /// <summary>Port of <c>RunTextScoring</c>: log-likelihoods of the target texts after the prefilled context.</summary>
    public Responses RunTextScoring(IReadOnlyList<string> targetTexts, bool storeTokenLengths = false)
    {
        _engine.EnsureActive(this);
        if (targetTexts.Count == 0) throw LiteRtLmException.InvalidArgument("Target text must not be empty.");
        if (targetTexts.Count > 1)
        {
            if (Config.NumOutputCandidates != 1)
                throw LiteRtLmException.InvalidArgument("Scoring several target texts requires num_output_candidates == 1.");
            if (!targetTexts.All(t => _engine.Tokenizer.TextToTokenIds(t).Length == 1))
                throw LiteRtLmException.InvalidArgument("Target text size should be 1 unless every target text is a single token.");
        }
        // Upstream hardcodes the scoring temperature to 1 (TODO b/435040163).
        var r = Tasks.Score(_engine.Executor, _engine.Tokenizer, targetTexts, 1.0f, _lastPrefillTokenId, storeTokenLengths);
        r.Texts.AddRange(targetTexts);
        return r;
    }

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public int CurrentStep => _engine.Executor.CurrentStep;

    private sealed record Checkpoint(int Step, SessionState State, int LastPrefillTokenId, LlmLiteRtCompiledModelExecutor.SavedContext? Context);

    private readonly Dictionary<string, Checkpoint> _checkpoints = new(StringComparer.Ordinal);

    private void DropCheckpointsAfter(int step)
    {
        foreach (var k in _checkpoints.Where(p => p.Value.Step > step).Select(p => p.Key).ToList()) _checkpoints.Remove(k);
    }

    /// <summary>Port of <c>SaveCheckpoint</c>: remembers the current step under <paramref name="label"/>.</summary>
    public void SaveCheckpoint(string label)
    {
        _engine.EnsureActive(this);
        _checkpoints[label] = new Checkpoint(CurrentStep, _state, _lastPrefillTokenId, null);
    }

    /// <summary>Port of <c>RewindToCheckpoint</c>.</summary>
    public void RewindToCheckpoint(string label)
    {
        _engine.EnsureActive(this);
        if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
        _state = cp.State;
        _lastPrefillTokenId = cp.LastPrefillTokenId;
        DropCheckpointsAfter(cp.Step);
        _engine.Executor.SetCurrentStep(cp.Step);
    }

    /// <summary>Port of <c>SaveContext</c>: saves the executor context under <paramref name="label"/>.</summary>
    public void SaveContext(string label)
    {
        _engine.EnsureActive(this);
        _checkpoints[label] = new Checkpoint(CurrentStep, _state, _lastPrefillTokenId, _engine.Executor.SaveContext());
    }

    /// <summary>Port of <c>RestoreContext</c>.</summary>
    public void RestoreContext(string label)
    {
        _engine.EnsureActive(this);
        if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
        if (cp.Context is null) throw LiteRtLmException.FailedPrecondition($"Checkpoint does not contain context: {label}");
        _state = cp.State;
        _lastPrefillTokenId = cp.LastPrefillTokenId;
        _checkpoints.Remove(label);
        DropCheckpointsAfter(cp.Step);
        _engine.Executor.SetCurrentStep(cp.Step);
        _engine.Executor.RestoreContext(cp.Context);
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
