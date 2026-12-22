// Port of the text path of runtime/core/engine_advanced_impl.cc and runtime/core/session_advanced.cc, with the
// session utilities of runtime/core/session_utils.cc. Port note: upstream schedules prefill / decode tasks on an
// execution manager and switches executor contexts between sessions; this port runs the tasks synchronously
// and gives the most recently created session the executor (creating a session resets the context).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using LiteRT.LM.Schema;
using LiteRT.LM.Tokenizer;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>EngineSettings</c> (the CPU text settings).</summary>
public sealed class EngineSettings
{
    public string ModelPath { get; set; } = "";
    public Backend Backend { get; set; } = Backend.Cpu;
    /// <summary>The context size; 0 uses the model's.</summary>
    public int MaxNumTokens { get; set; }
    public int NumThreads { get; set; } = -1;
}

/// <summary>Port of <c>Engine</c> (EngineAdvancedImpl): loads a .litertlm model and creates sessions.</summary>
public sealed class Engine : IDisposable
{
    private readonly LlmLiteRtCompiledModelExecutor _executor;
    private Session? _activeSession;

    public Tokenizer.Tokenizer Tokenizer { get; }
    public LlmMetadata? LlmMetadata { get; }
    public EngineSettings Settings { get; }

    private Engine(EngineSettings settings, Tokenizer.Tokenizer tokenizer, LlmMetadata? metadata, LlmLiteRtCompiledModelExecutor executor)
    {
        Settings = settings;
        Tokenizer = tokenizer;
        LlmMetadata = metadata;
        _executor = executor;
    }

    /// <summary>Creates an engine from a .litertlm file (port of <c>EngineFactory::CreateDefault</c> on the CPU).</summary>
    public static Engine Create(EngineSettings settings)
    {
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
        int maxNumTokens = settings.MaxNumTokens;
        if (maxNumTokens == 0 && metadata is { MaxNumTokens: > 0 }) maxNumTokens = metadata.MaxNumTokens;
        var executor = LlmLiteRtCompiledModelExecutor.Create(
            new LlmExecutorSettings { Backend = settings.Backend, MaxNumTokens = maxNumTokens, NumThreads = settings.NumThreads },
            LiteRT.Environment.Create(), model);
        return new Engine(settings, tokenizer, metadata, executor);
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
        // The session's context handler starts with a fresh context; it is restored when the session first runs.
        return new Session(this, config)
        {
            SavedContext = LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = config.SamplerParams, OutputHeads = config.NumOutputCandidates }),
        };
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
        if (_activeSession is { IsClosed: false } previous) previous.SavedContext = _executor.CloneContext();
        _executor.RestoreContext(s.SavedContext!);
        s.SavedContext = null;
        _activeSession = s;
    }

    /// <summary>ResourceManager::CloneContextHandler: the session's context, live from the executor when it has it.</summary>
    internal LlmLiteRtCompiledModelExecutor.LlmContext CloneContextOf(Session s) =>
        ReferenceEquals(_activeSession, s) ? _executor.CloneContext() : LlmLiteRtCompiledModelExecutor.CopyContext(s.SavedContext!);

    internal void Release(Session s)
    {
        if (ReferenceEquals(_activeSession, s)) _activeSession = null;
        s.SavedContext = null;
    }

    public void Dispose() => _executor.Dispose();
}

/// <summary>Port of <c>SessionAdvanced</c> for text input.</summary>
public sealed class Session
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

    public bool IsClosed { get; private set; }

    /// <summary>Port of <c>SessionAdvanced::Clone</c> (AddCloneSessionTask): a new session on the same engine with a
    /// copy of this session's context, config, session state, random state and last prefill token; checkpoints are not
    /// copied.</summary>
    public Session Clone() => _engine.RunSerialized(() =>
    {
        if (IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        var clone = new Session(_engine, Config)
        {
            SavedContext = _engine.CloneContextOf(this),
            _state = _state,
            _lastPrefillTokenId = _lastPrefillTokenId,
            _randomState = _randomState.Clone(),
        };
        return clone;
    });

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

    /// <summary>Port of <c>ApplyPromptTemplates</c> for text contents.</summary>
    private List<string> ApplyPromptTemplates(IReadOnlyList<string> contents, ContentType type, bool isFirstTurn)
    {
        string bos = BosString;
        var templated = new List<string>();
        if (!Config.ApplyPromptTemplateInSession)
        {
            if (isFirstTurn && bos.Length > 0) templated.Add(bos);
            templated.AddRange(contents);
            return templated;
        }
        if (isFirstTurn && bos.Length > 0) templated.Add(bos);
        string prefix = Config.PromptTemplates?.User?.Prefix ?? "";
        string suffix = (Config.PromptTemplates?.User?.Suffix ?? "") + (Config.PromptTemplates?.Model?.Prefix ?? "");
        for (int i = 0; i < contents.Count; i++)
        {
            string raw = contents[i];
            if (bos.Length > 0 && raw.StartsWith(bos, StringComparison.Ordinal))
                throw LiteRtLmException.InvalidArgument("Input contains bos control token. Control token should not be included in the input.");
            string text = i == 0 && type == ContentType.First ? prefix + raw : type == ContentType.Last ? raw + suffix : raw;
            if (text.Length > 0) templated.Add(text);
        }
        return templated;
    }

    /// <summary>Port of <c>PreprocessContents</c> / <c>StringToProcessedInputText</c>: text to token ids.</summary>
    private int[] PreprocessContents(IReadOnlyList<string> contents)
    {
        string bos = BosString;
        var ids = new List<int>();
        foreach (var c in contents)
        {
            if (c.Length == 0) continue;
            string text = c;
            bool bosFound = bos.Length > 0 && text.StartsWith(bos, StringComparison.Ordinal);
            if (bosFound) text = text[bos.Length..];
            var t = _engine.Tokenizer.TextToTokenIds(text);
            if (bosFound) ids.Add(Config.StartTokenId);
            ids.AddRange(t);
        }
        return [.. ids];
    }

    /// <summary>Port of <c>RunPrefill</c>.</summary>
    public void RunPrefill(IReadOnlyList<string> contents)
    {
        if (contents.Count == 0) throw LiteRtLmException.InvalidArgument("Input is empty.");
        _engine.EnsureActive(this);
        bool isFirstTurn = _state == SessionState.Fresh;
        var type = Config.ApplyPromptTemplateInSession ? (isFirstTurn || _state == SessionState.Decoded ? ContentType.First : ContentType.Middle) : ContentType.NA;
        var ids = PreprocessContents(ApplyPromptTemplates(contents, type, isFirstTurn));
        // SessionAdvanced marks the session prefilled when it queues the task; the execution manager
        // (ProcessAndCombineContents) then fails a prefill without any token.
        _state = SessionState.Prefilled;
        if (ids.Length == 0) throw LiteRtLmException.InvalidArgument("No token IDs found in preprocessed_contents.");
        Tasks.Prefill(_engine.Executor, ids);
        _lastPrefillTokenId = ids[^1];
    }

    public void RunPrefill(string text) => RunPrefill([text]);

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
            var suffix = PreprocessContents(ApplyPromptTemplates([""], ContentType.Last, isFirstTurn: false));
            if (suffix.Length > 0) Tasks.Prefill(_engine.Executor, suffix);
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
