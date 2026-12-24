// Port of runtime/conversation/conversation.{h,cc}: ConversationConfig (CreateInternal), OptionalArgs and Conversation
// (Create, SendMessage / SendMessageAsync, the single-turn and full-history prompt rendering, channel-content
// filtering from the KV cache, RenderMessageIntoString, RenderPrefaceIntoString, CountTokens, RunTextScoring,
// WaitUntilDone, AccessHistory, CancelProcess, CancelGroup and ~Conversation as Dispose / Close).
//
// Port notes:
// - The engine runs one session at a time on the calling thread, so SendMessageAsync's prefill / decode tasks run
//   synchronously: SendMessage returns when the turn is done and SendMessageStream calls back on the calling thread.
//   A turn (SendMessage*, sync or async) is queued on the engine's gate, so the conversation also counts its turns in
//   flight: WaitUntilDone and Dispose wait for them (upstream's session tasks of a queued turn exist at once, so the
//   session's WaitUntilDone covers them). Dispose from inside a turn (e.g. in its callback, or after the end-of-turn
//   chunk of a synchronous stream) completes when that turn returns, since the turn holds the engine and the
//   conversation's queued turns cannot run before.
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>Optional arguments of a message (OptionalArgs).</summary>
public sealed class OptionalArgs
{
    /// <summary>Groups the async message's work so that <see cref="Conversation.CancelGroup"/> can cancel it.</summary>
    public string? TaskGroupId { get; set; }
    /// <summary>Only prefill the message and wait for more (templates that support single turns only).</summary>
    public bool HasPendingMessage { get; set; }
    /// <summary>Extra template variables for this message.</summary>
    public JsonObject? ExtraContext { get; set; }
    /// <summary>Overrides the conversation's thinking configuration for this message.</summary>
    public ThinkingConfig? ThinkingConfig { get; set; }
    /// <summary>The maximum number of output tokens of the reply.</summary>
    public int? MaxOutputTokens { get; set; }
    /// <summary>Arguments for the model data processor.</summary>
    public DataProcessorArguments? Args { get; set; }
    /// <summary>Decoding constraints for the reply.</summary>
    public Components.ConstrainedDecoding.RepetitionPenaltyConfig? RepetitionPenaltyConfig { get; set; }
    public Components.ConstrainedDecoding.NoRepeatNgramConfig? NoRepeatNgramConfig { get; set; }
    public Components.ConstrainedDecoding.SuppressTokensConfig? SuppressTokensConfig { get; set; }
    /// <summary>The constraint to be used for constrained decoding (e.g. a regex or JSON schema for the conversation's
    /// constraint provider, see <see cref="ConversationConfig.ConstraintProviderConfig"/>).</summary>
    public ConstraintArg? DecodingConstraint { get; set; }
    /// <summary>Whether the model may, must, or must not call the tools for this message, and which of them it may call.
    /// It only applies to this message, and only when constrained decoding is enabled and the preface has tools.
    /// Without it, the model's default tool call constraint is used. <see cref="DecodingConstraint"/> takes precedence
    /// over it.</summary>
    public ToolChoice? ToolChoice { get; set; }
}

/// <summary>Configuration of a conversation (ConversationConfig). Set the properties, then call <see cref="Build"/>.</summary>
public sealed class ConversationConfig
{
    public SessionConfig SessionConfig { get; set; } = SessionConfig.CreateDefault();
    public JsonPreface? Preface { get; set; }
    public PromptTemplate? OverwritePromptTemplate { get; set; }
    public DataProcessorConfig? OverwriteProcessorConfig { get; set; }
    public bool PrefillPrefaceOnInit { get; set; }
    public List<Channel>? Channels { get; set; }
    public bool FilterChannelContentFromKvCache { get; set; } = true;
    public bool ReturnErrorOnParseFailure { get; set; } = true;
    public bool ReturnErrorOnMaxTokensReached { get; set; }
    public ThinkingConfig? ThinkingConfig { get; set; }
    public bool StreamToolCalls { get; set; }
    public string StreamToolCallsChannelName { get; set; } = "tool_call";
    public bool? EnableRewinding { get; set; }
    /// <summary>Whether a failed refill of the KV cache after channel content filtering fails the turn (its error
    /// replaces the end-of-turn message). By default the refill's failure is only logged, like upstream's detached
    /// refill.</summary>
    /// <remarks>Port note: the port's turns run synchronously, so the end-of-turn message always follows the refill;
    /// this only decides whether the refill's error reaches the caller.</remarks>
    public bool WaitForChannelContentRefill { get; set; }
    /// <summary>Whether to enable constrained decoding: the model data processor's tool call constraints (LLGuidance)
    /// for the tools in the preface.</summary>
    public bool EnableConstrainedDecoding { get; set; }
    /// <summary>The constraint provider for <see cref="OptionalArgs.DecodingConstraint"/> (LlGuidanceConfig or
    /// ExternalConstraintConfig); null: decoding constraints are ignored.</summary>
    public ConstraintProviderConfig? ConstraintProviderConfig { get; set; }

    // Resolved by Build.
    internal SessionConfig ResolvedSessionConfig { get; private set; } = SessionConfig.CreateDefault();
    internal JsonPreface ResolvedPreface { get; private set; } = new();
    internal PromptTemplate ResolvedPromptTemplate { get; private set; } = new("");
    internal DataProcessorConfig ResolvedProcessorConfig { get; private set; } = new GenericDataProcessorConfig();
    internal List<Channel> ResolvedChannels { get; private set; } = [];
    internal bool ResolvedEnableRewinding { get; private set; }
    /// <summary>filter_channel_content_from_kv_cache as resolved by Build (off in a benchmark with num_prefill_tokens &gt; 0).</summary>
    internal bool ResolvedFilterChannelContentFromKvCache { get; private set; }
    internal bool Built { get; private set; }

    public static ConversationConfig CreateDefault(Engine.Engine engine) => new ConversationConfig().Build(engine);

    /// <summary>ConversationConfig::CreateInternal: validates the settings against the engine and resolves the
    /// prompt template, channels and data processor config from the model's metadata.</summary>
    public ConversationConfig Build(Engine.Engine engine)
    {
        if (Preface is not null) PromptUtils.ValidatePreface(Preface);
        var session = CloneSessionConfig(SessionConfig);
        session.ApplyPromptTemplateInSession = false;
        session.MaybeUpdateAndValidate(engine.LlmMetadata, engine.Settings);

        var metadata = engine.LlmMetadata;
        PromptTemplate template;
        if (OverwritePromptTemplate is not null) template = OverwritePromptTemplate;
        else if (metadata is not null)
        {
            if (metadata.HasJinjaPromptTemplate) template = new PromptTemplate(metadata.JinjaPromptTemplate);
            else if (metadata.PromptTemplates is not null)
                template = new PromptTemplate(DefaultPromptTemplates.Get(metadata.PromptTemplates, metadata.LlmModelType ?? new LlmModelType()));
            else throw LiteRtLmException.InvalidArgument("Failed to select jinja prompt template from llm metadata.");
        }
        else throw LiteRtLmException.InvalidArgument("Failed to select jinja prompt template. No llm metadata provided.");

        List<Channel> channels;
        if (Channels is not null) channels = [.. Channels];
        else
        {
            channels = [];
            if (metadata is not null)
                foreach (var c in metadata.Channels) channels.Add(new Channel(c.ChannelName, c.Start, c.End, c.IsReasoningChannel));
        }
        foreach (var c in channels)
            if (c.ChannelName.Length == 0) throw LiteRtLmException.InvalidArgument("Custom channel must have a non-empty channel_name.");

        // A benchmark with num_prefill_tokens > 0 resizes every prefill to that many tokens. Prefilling a reply again
        // without its channel content would then prefill that many tokens of a truncated or padded history, and record
        // it as the last prefill turn of the benchmark instead of the prompt.
        bool filterChannelContentFromKvCache = FilterChannelContentFromKvCache;
        if (engine.Settings.BenchmarkParams is { NumPrefillTokens: > 0 }) filterChannelContentFromKvCache = false;

        DataProcessorConfig processorConfig = OverwriteProcessorConfig ?? ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(
            session.LlmModelType ?? new LlmModelType { GenericModel = new GenericModel() }, metadata?.ToolCallConfig, channels, metadata?.TextContentConfig);

        ResolvedSessionConfig = session;
        ResolvedPreface = Preface?.Clone() ?? new JsonPreface();
        ResolvedPromptTemplate = template;
        ResolvedProcessorConfig = processorConfig;
        ResolvedChannels = channels;
        ResolvedFilterChannelContentFromKvCache = filterChannelContentFromKvCache;
        // ShouldEnableRewindingByDefault: false on CPU (and GPU / NPU), where contexts are saved and restored instead.
        ResolvedEnableRewinding = EnableRewinding ?? engine.Settings.Backend is not (Executor.Backend.Cpu or Executor.Backend.Gpu or Executor.Backend.Npu);
        Built = true;
        return this;
    }

    private static SessionConfig CloneSessionConfig(SessionConfig c) => new()
    {
        SamplerParams = c.SamplerParams.Clone(),
        MaxOutputTokens = c.MaxOutputTokens,
        ApplyPromptTemplateInSession = c.ApplyPromptTemplateInSession,
        StartTokenId = c.StartTokenId,
        StopTokenIds = [.. c.StopTokenIds],
        NumOutputCandidates = c.NumOutputCandidates,
        SamplerBackend = c.SamplerBackend,
        UseExternalSampler = c.UseExternalSampler,
        PromptTemplates = c.PromptTemplates,
        LlmModelType = c.LlmModelType,
        SuppressTokens = [.. c.SuppressTokens],
        AudioModalityEnabled = c.AudioModalityEnabled,
        VisionModalityEnabled = c.VisionModalityEnabled,
        EnableAudioSessionAdvanced = c.EnableAudioSessionAdvanced,
        SpeculativeDecodingConfig = c.SpeculativeDecodingConfig,
    };
}

/// <summary>A multi-turn conversation with a model (Conversation).</summary>
public sealed class Conversation : IDisposable
{
    private const string ChannelContentCheckpoint = "channel_content_checkpoint";

    /// <summary>The turn running on this thread (inside the engine's gate) and the conversations disposed during it.</summary>
    private sealed class TurnScope
    {
        public List<Conversation>? Deferred;
    }

    [ThreadStatic] private static TurnScope? t_turnScope;

    // Guards the count of turns in flight and the disposal state.
    private readonly object _turnLock = new();
    /// <summary>The turns that are queued or running.</summary>
    private int _turnsInFlight;
    private bool _disposed;
    /// <summary>Set once Dispose has waited: a turn that starts later fails with FailedPrecondition.</summary>
    private volatile bool _closed;
    /// <summary>Cancelled when the conversation is disposed: the streams then drop the chunks their consumer does not
    /// read, rather than blocking the turn that Dispose waits for.</summary>
    private readonly CancellationTokenSource _closing = new();
    /// <summary>Set when WaitUntilDone times out, so that Dispose cancels without waiting a second
    /// <see cref="Engine.Engine.DefaultTimeout"/> (wait_timed_out_).</summary>
    private volatile bool _waitTimedOut;

    private readonly Engine.Engine _engine;
    private readonly Session _session;
    private readonly ModelDataProcessor _processor;
    private readonly JsonPreface _preface;
    private readonly PromptTemplate _promptTemplate;
    private readonly ConversationConfig _config;
    private readonly List<JsonObject> _history = [];
    private bool _isAppendingMessage;
    private int? _checkpointMessageIndex;
    private bool _checkpointAfterUserPrefill;

    private readonly IConstraintProvider? _constraintProvider;
    /// <summary>The default tool call constraint (from the preface's tools) or the last decoding constraint.</summary>
    private IConstraint? _constraint;
    /// <summary>The tool choice constraint of the current message.</summary>
    private IConstraint? _toolChoiceConstraint;

    private Conversation(Engine.Engine engine, Session session, ModelDataProcessor processor, ConversationConfig config,
        IConstraintProvider? constraintProvider = null)
    {
        _engine = engine;
        _session = session;
        _processor = processor;
        _constraintProvider = constraintProvider;
        _preface = config.ResolvedPreface;
        _promptTemplate = config.ResolvedPromptTemplate;
        _config = config;
    }

    /// <summary>The messages of the conversation so far (without the preface).</summary>
    public IReadOnlyList<JsonObject> History => _history;

    /// <summary>The session the conversation runs on.</summary>
    public Session Session => _session;

    /// <summary>Port of <c>AccessHistory</c>: runs <paramref name="visitor"/> on the history without copying it.</summary>
    public void AccessHistory(Action<IReadOnlyList<JsonObject>> visitor) => visitor(_history);

    /// <summary>Port of <c>WaitUntilDone</c>: waits for the conversation's turns in flight and the session's pending
    /// tasks. A DeadlineExceeded (the session's stall timeout) makes <see cref="Dispose"/> cancel without waiting again;
    /// a wait that succeeds clears that.</summary>
    /// <remarks>Port note: called inside a turn (a callback), it does not wait for the conversation's other turns, which
    /// cannot run before the turn returns.</remarks>
    public void WaitUntilDone()
    {
        if (t_turnScope is null) WaitForTurns();
        WaitForSession();
    }

    /// <summary>The session's WaitUntilDone, which records whether it timed out (the body of upstream's
    /// WaitUntilDone).</summary>
    private void WaitForSession()
    {
        try
        {
            _session.WaitUntilDone();
            _waitTimedOut = false;
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded)
        {
            _waitTimedOut = true;
            throw;
        }
    }

    /// <summary>Waits until the conversation has no turn queued or running.</summary>
    private void WaitForTurns()
    {
        lock (_turnLock)
        {
            while (_turnsInFlight > 0) Monitor.Wait(_turnLock);
        }
    }

    /// <summary>Test seam: called when <see cref="Dispose"/> starts waiting (e.g. to release a decode it waits
    /// for).</summary>
    internal Action? OnDisposeWaitForTesting { get; set; }

    /// <summary>Port of <c>~Conversation</c>: waits for the turns in flight and the session's tasks, cancelling them if
    /// that fails (e.g. on the stall timeout), or, if a wait already timed out, cancels them without waiting again; then
    /// closes the session. Later turns fail with FailedPrecondition. Disposing twice does nothing.</summary>
    /// <remarks>Port note: inside a turn of the engine (e.g. in a callback of the conversation's turn), the disposal runs
    /// when that turn returns (see the file header).</remarks>
    public void Dispose()
    {
        if (t_turnScope is { } scope)
        {
            var deferred = scope.Deferred ??= [];
            if (!deferred.Contains(this)) deferred.Add(this);
            return;
        }
        DisposeCore();
    }

    /// <summary><see cref="Dispose"/>.</summary>
    public void Close() => Dispose();

    private void DisposeCore()
    {
        lock (_turnLock)
        {
            if (_disposed) return;
            _disposed = true;
        }
        OnDisposeWaitForTesting?.Invoke();
        _closing.Cancel();
        if (_waitTimedOut)
        {
            System.Diagnostics.Trace.TraceWarning("Session already timed out waiting for in-flight tasks; cancelling in ~Conversation() without waiting again.");
            CancelProcess();
        }
        else
        {
            WaitForTurns();
            try
            {
                _session.WaitUntilDone();
            }
            catch (LiteRtLmException e)
            {
                System.Diagnostics.Trace.TraceWarning($"Waiting for in-flight tasks during ~Conversation() failed: {e.Message}");
                CancelProcess();
            }
            catch (Exception e)
            {
                // A callback's exception (port only) is the caller's to observe, not the disposal's.
                System.Diagnostics.Trace.TraceWarning($"A callback of the conversation failed: {e.Message}");
            }
        }
        _closed = true;
        _session.Close();
    }

    private TurnScope EnterTurn()
    {
        lock (_turnLock) _turnsInFlight++;
        return new TurnScope();
    }

    /// <summary>Ends a turn (after it released the engine's gate) and runs the disposals requested inside it.</summary>
    private void ExitTurn(TurnScope scope)
    {
        lock (_turnLock)
        {
            _turnsInFlight--;
            Monitor.PulseAll(_turnLock);
        }
        if (scope.Deferred is { } deferred)
            foreach (var conversation in deferred) conversation.DisposeCore();
    }

    private static T InTurn<T>(TurnScope scope, Func<T> work)
    {
        var previous = t_turnScope;
        t_turnScope = scope;
        try
        {
            return work();
        }
        finally
        {
            t_turnScope = previous;
        }
    }

    /// <summary>Runs a synchronous turn on the engine.</summary>
    private T RunTurn<T>(Func<T> work)
    {
        var scope = EnterTurn();
        try
        {
            return _engine.RunSerialized(() => InTurn(scope, work));
        }
        finally
        {
            ExitTurn(scope);
        }
    }

    /// <summary>Queues an asynchronous turn on the engine (counted at once); <paramref name="linked"/> is its
    /// cancellation, disposed when the turn ends.</summary>
    private async Task<T> RunTurnAsync<T>(Func<T> work, CancellationTokenSource linked)
    {
        var scope = EnterTurn();
        try
        {
            return await _engine.RunSerializedAsync(() => InTurn(scope, work), linked.Token).ConfigureAwait(false);
        }
        finally
        {
            linked.Dispose();
            ExitTurn(scope);
        }
    }

    /// <summary>Port of <c>RunTextScoring</c>: scores <paramref name="targetText"/> after the conversation so far, on a
    /// clone of the session (the history and the context stay as they are). The texts are scored raw, without prompt
    /// templates.</summary>
    public Responses RunTextScoring(IReadOnlyList<string> targetText, OptionalArgs? args = null)
    {
        var clonedSession = _session.Clone();
        try
        {
            return clonedSession.RunTextScoring(targetText, storeTokenLengths: true);
        }
        finally
        {
            clonedSession.Close();
        }
    }

    /// <summary>Port of <c>RunTextScoringAsync</c>: <see cref="RunTextScoring"/> on a clone of the session, queued
    /// after the session's tasks; <paramref name="callback"/> receives the scoring task's states and result. The task is
    /// cancelled by <see cref="CancelGroup"/> with the task group id of <paramref name="args"/>.</summary>
    /// <remarks>Port note: like upstream, whose cloned session is destroyed when the call returns (~SessionAdvanced
    /// waits for its tasks), the clone is closed before returning, so the call returns once the scoring is done.</remarks>
    public void RunTextScoringAsync(IReadOnlyList<string> targetText, Action<StatusOr<Responses>> callback, OptionalArgs? args = null)
    {
        var clonedSession = _session.CloneAsync(null);
        try
        {
            var controller = clonedSession.RunTextScoringAsync(targetText, callback, storeTokenLengths: true);
            using var registration = args?.TaskGroupId is { } group ? GroupToken(group).Register(controller.Cancel) : default;
            clonedSession.WaitUntilDone();
        }
        finally
        {
            clonedSession.Close();
        }
    }

    private CancellationToken GroupToken(string group)
    {
        lock (_groups)
        {
            if (!_groups.TryGetValue(group, out var g)) _groups[group] = g = new CancellationTokenSource();
            return g.Token;
        }
    }

    /// <summary>Test seam: sees the decode config of each turn before its decode (upstream's tests check it on their
    /// MockSession's RunDecodeAsync).</summary>
    internal Action<DecodeConfig>? OnDecodeConfigForTesting { get; set; }

    private IReadOnlyList<Channel> Channels => _config.ResolvedChannels;

    /// <summary>Conversation::Create.</summary>
    public static Conversation Create(Engine.Engine engine, ConversationConfig? config = null)
    {
        long startTime = System.Diagnostics.Stopwatch.GetTimestamp();
        config ??= ConversationConfig.CreateDefault(engine);
        if (!config.Built) config.Build(engine);
        PromptUtils.ValidatePreface(config.ResolvedPreface);
        var session = engine.CreateSession(config.ResolvedSessionConfig);
        Conversation conversation;
        try
        {
            var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config.ResolvedProcessorConfig, config.ResolvedPreface, engine.Tokenizer,
                session.Config.StopTokenIds, config.EnableConstrainedDecoding);
            processor.ReturnErrorOnParseFailure = config.ReturnErrorOnParseFailure;
            IConstraintProvider? constraintProvider = config.ConstraintProviderConfig is { } cpc
                ? ConstraintProviderFactory.CreateConstraintProvider(cpc, engine.Tokenizer, session.Config.StopTokenIds)
                : null;
            conversation = new Conversation(engine, session, processor, config, constraintProvider);
        }
        catch
        {
            // The session's unique_ptr is destroyed (~SessionAdvanced).
            session.Close();
            throw;
        }
        try
        {
            conversation.Initialize(startTime);
        }
        catch (LiteRtLmException e)
        {
            // A preface prefill that timed out was cancelled: ~Conversation cancels without waiting again.
            if (e.Code == StatusCode.DeadlineExceeded) conversation._waitTimedOut = true;
            conversation.Dispose();
            throw;
        }
        catch
        {
            conversation.Dispose();
            throw;
        }
        return conversation;
    }

    /// <summary>The rest of Conversation::Create: the preface prefill (with prefill_preface_on_init) and the benchmark's
    /// init phase.</summary>
    private void Initialize(long startTime)
    {
        var config = _config;
        if (config.PrefillPrefaceOnInit && !IsEmptyPreface(config.ResolvedPreface))
        {
            string text;
            if (_promptTemplate.Capabilities.SupportsSingleTurn)
            {
                JsonObject? extra = config.ThinkingConfig is null ? null : new JsonObject { ["enable_thinking"] = config.ThinkingConfig.EnableThinking };
                text = PromptUtils.RenderSingleTurnTemplate(_processor, [], config.ResolvedPreface, null, _promptTemplate, false, false, extra).Text;
            }
            else
            {
                var input = new PromptTemplateInput();
                PromptUtils.FillPrefaceForPromptTemplateInput(config.ResolvedPreface, _processor, input);
                if (config.ThinkingConfig is not null) PromptUtils.SetExtra(input, "enable_thinking", config.ThinkingConfig.EnableThinking);
                input.AddGenerationPrompt = false;
                text = ApplyTemplate(input);
            }
            var inputs = _processor.ToInputDataVector(text, config.ResolvedPreface.Messages as JsonArray ?? [], new DataProcessorArguments());
            if (inputs.Count > 0) _session.RunPrefill(inputs);
        }
        if (_engine.Settings.IsBenchmarkEnabled)
            GetMutableBenchmarkInfo().InitPhaseRecord(BenchmarkInfo.InitPhase.Conversation, System.Diagnostics.Stopwatch.GetElapsedTime(startTime));
    }

    /// <summary>Conversation::Clone: a conversation on a clone of the session, with a fresh data processor and a copy of
    /// the history.</summary>
    public Conversation Clone()
    {
        var session = _session.Clone();
        ModelDataProcessor processor;
        IConstraintProvider? constraintProvider;
        try
        {
            processor = ModelDataProcessorFactory.CreateModelDataProcessor(_config.ResolvedProcessorConfig, _config.ResolvedPreface, _engine.Tokenizer,
                session.Config.StopTokenIds, _config.EnableConstrainedDecoding);
            processor.ReturnErrorOnParseFailure = _config.ReturnErrorOnParseFailure;
            try
            {
                processor.CloneState(_processor);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
            {
            }
            constraintProvider = _config.ConstraintProviderConfig is { } cpc
                ? ConstraintProviderFactory.CreateConstraintProvider(cpc, _engine.Tokenizer, session.Config.StopTokenIds)
                : null;
        }
        catch
        {
            // The cloned session's unique_ptr is destroyed (~SessionAdvanced).
            session.Close();
            throw;
        }
        var clone = new Conversation(_engine, session, processor, _config, constraintProvider) { _isAppendingMessage = _isAppendingMessage };
        foreach (var m in _history) clone._history.Add((JsonObject)m.DeepClone());
        return clone;
    }

    private static bool IsEmptyPreface(JsonPreface p) =>
        (p.Messages is null || p.Messages is JsonArray { Count: 0 }) && (p.Tools is null || p.Tools is JsonArray { Count: 0 })
        && (p.ExtraContext is null || p.ExtraContext is JsonObject { Count: 0 });

    private ThinkingConfig? ResolveThinkingConfig(OptionalArgs args) => args.ThinkingConfig ?? _config.ThinkingConfig;

    private string ApplyTemplate(PromptTemplateInput input)
    {
        PromptUtils.StripBlobsFromTemplateInput(input);
        try
        {
            return _promptTemplate.Apply(input);
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
            return ApplyFallbackPromptTemplate(input, _config);
        }
    }

    /// <summary>Lightweight fallback for rendering turn-based prompts when the template engine is disabled (upstream's
    /// <c>:conversation_lite</c>; here a template whose Apply fails with Unimplemented, i.e. the noop template): the
    /// session config's prompt templates, with Gemma 3 / Gemma 4 turn markers for the roles they leave unset.</summary>
    internal static string ApplyFallbackPromptTemplate(PromptTemplateInput input, ConversationConfig config)
    {
        var promptTemplates = config.ResolvedSessionConfig.PromptTemplates ?? new PromptTemplates();
        var modelType = config.ResolvedSessionConfig.LlmModelType?.ModelTypeCase ?? LlmModelType.ModelTypeOneofCase.None;
        var processorConfig = config.ResolvedProcessorConfig;

        bool isGemma4 = modelType == LlmModelType.ModelTypeOneofCase.Gemma4 || processorConfig is Gemma4DataProcessorConfig;
        bool isGemma3 = modelType is LlmModelType.ModelTypeOneofCase.Gemma3 or LlmModelType.ModelTypeOneofCase.Gemma3N
            || processorConfig is Gemma3DataProcessorConfig;

        string userPrefix = promptTemplates.User?.Prefix ?? "";
        string userSuffix = promptTemplates.User?.Suffix ?? "";
        string modelPrefix = promptTemplates.Model?.Prefix ?? "";
        string modelSuffix = promptTemplates.Model?.Suffix ?? "";
        string systemPrefix = promptTemplates.System?.Prefix ?? "";
        string systemSuffix = promptTemplates.System?.Suffix ?? "";

        if (isGemma4)
        {
            if (promptTemplates.User is null) { userPrefix = "<|turn>user\n"; userSuffix = "<turn|>\n"; }
            if (promptTemplates.Model is null) { modelPrefix = "<|turn>model\n"; modelSuffix = "<turn|>\n"; }
            if (promptTemplates.System is null) { systemPrefix = "<|turn>system\n"; systemSuffix = "<turn|>\n"; }
        }
        else if (isGemma3)
        {
            if (promptTemplates.User is null) { userPrefix = "<start_of_turn>user\n"; userSuffix = "<end_of_turn>\n"; }
            if (promptTemplates.Model is null) { modelPrefix = "<start_of_turn>model\n"; modelSuffix = "<end_of_turn>\n"; }
            if (promptTemplates.System is null) { systemPrefix = "<start_of_turn>system\n"; systemSuffix = "<end_of_turn>\n"; }
        }

        var output = new System.Text.StringBuilder();
        if (AsString(input.BosToken) is { } bos) output.Append(bos);
        if (input.Messages is JsonArray messages)
        {
            foreach (var node in messages)
            {
                if (node is not JsonObject message) continue;
                string role = message.TryGetPropertyValue("role", out var roleNode) ? AsString(roleNode) ?? "" : "";
                if (role == "user") output.Append(userPrefix);
                else if (role is "assistant" or "model") output.Append(modelPrefix);
                else if (role == "system") output.Append(systemPrefix);

                if (message.TryGetPropertyValue("content", out var content))
                {
                    if (AsString(content) is { } text) output.Append(text);
                    else if (content is JsonArray items)
                    {
                        foreach (var item in items)
                        {
                            if (AsString(item) is { } itemText) output.Append(itemText);
                            else if (item is JsonObject obj)
                            {
                                string type = obj.TryGetPropertyValue("type", out var typeNode) ? AsString(typeNode) ?? "" : "";
                                if (type == "text" && obj.TryGetPropertyValue("text", out var textNode) && AsString(textNode) is { } t)
                                    output.Append(t);
                                else if (type == "image") output.Append("<start_of_image>");
                                else if (type == "audio") output.Append("<start_of_audio>");
                            }
                        }
                    }
                }

                if (role == "user") output.Append(userSuffix);
                else if (role is "assistant" or "model") output.Append(modelSuffix);
                else if (role == "system") output.Append(systemSuffix);
            }
        }
        if (input.AddGenerationPrompt) output.Append(modelPrefix);
        return output.ToString();

        static string? AsString(JsonNode? node) =>
            node is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String ? v.GetValue<string>() : null;
    }

    private static JsonArray BuildMessagesForConversion(JsonPreface preface, IEnumerable<JsonObject> messages, bool includePreface)
    {
        var rv = new JsonArray();
        if (includePreface && preface.Messages is JsonArray pm)
            foreach (var m in pm) rv.Add(m?.DeepClone());
        foreach (var m in messages) rv.Add(m.DeepClone());
        return rv;
    }

    private string GetSingleTurnTextFromSingleTurnTemplate(JsonObject message, OptionalArgs args)
    {
        var extra = args.ExtraContext is null ? new JsonObject() : (JsonObject)args.ExtraContext.DeepClone();
        var thinking = ResolveThinkingConfig(args);
        if (thinking is not null && !extra.ContainsKey("enable_thinking")) extra["enable_thinking"] = thinking.EnableThinking;
        var result = PromptUtils.RenderSingleTurnTemplate(_processor, _history, _config.PrefillPrefaceOnInit ? new JsonPreface() : _preface, message,
            _promptTemplate, _isAppendingMessage, args.HasPendingMessage, extra);
        _isAppendingMessage = result.IsAppendingMessage;
        return result.Text;
    }

    private string GetSingleTurnTextFromFullHistory(JsonObject message, OptionalArgs args)
    {
        var oldInput = new PromptTemplateInput();
        PromptUtils.FillPrefaceForPromptTemplateInput(_preface, _processor, oldInput);
        var thinking = ResolveThinkingConfig(args);
        if (thinking is not null) PromptUtils.SetExtra(oldInput, "enable_thinking", thinking.EnableThinking);
        if (args.ExtraContext is not null)
            foreach (var (k, v) in args.ExtraContext) PromptUtils.SetExtra(oldInput, k, v?.DeepClone());
        foreach (var h in _history) PromptUtils.AddMessage(oldInput, _processor.MessageToTemplateInput(h));
        var messageInput = _processor.MessageToTemplateInput(message);
        if (_history.Count == 0 && !_config.PrefillPrefaceOnInit)
        {
            PromptUtils.AddMessage(oldInput, messageInput);
            oldInput.AddGenerationPrompt = true;
            return ApplyTemplate(oldInput);
        }
        string oldString = "";
        if (!IsEmptyPreface(_preface) || _history.Count > 0)
        {
            oldInput.AddGenerationPrompt = false;
            oldString = ApplyTemplate(CloneInput(oldInput));
        }
        PromptUtils.AddMessage(oldInput, messageInput);
        oldInput.AddGenerationPrompt = true;
        string newString = ApplyTemplate(oldInput);
        if (!newString.StartsWith(oldString, StringComparison.Ordinal))
            throw LiteRtLmException.Internal("The new rendered template string does not start with the previous rendered template string. \n"
                + $"old_string: {oldString}\nnew_string: {newString}");
        return newString[oldString.Length..];
    }

    private static PromptTemplateInput CloneInput(PromptTemplateInput i) => new()
    {
        Messages = i.Messages?.DeepClone(),
        Tools = i.Tools?.DeepClone(),
        AddGenerationPrompt = i.AddGenerationPrompt,
        ExtraContext = i.ExtraContext?.DeepClone(),
        Now = i.Now,
        BosToken = i.BosToken?.DeepClone(),
        EosToken = i.EosToken?.DeepClone(),
    };

    private string GetSingleTurnText(JsonObject message, OptionalArgs args)
    {
        bool singleTurn = _promptTemplate.Capabilities.SupportsSingleTurn;
        if (!singleTurn && args.HasPendingMessage)
            throw LiteRtLmException.InvalidArgument("The prompt template does not support single turn template, but has_pending_message is true. "
                + "`has_pending_message` is only valid for model templates and ModelDataProcessor that supports single turn prompt rendering.");
        return singleTurn ? GetSingleTurnTextFromSingleTurnTemplate(message, args) : GetSingleTurnTextFromFullHistory(message, args);
    }

    /// <summary>RenderMessageIntoString: the prompt text the message would be prefilled with.</summary>
    public string RenderMessageIntoString(JsonObject message, OptionalArgs? args = null) => GetSingleTurnText(message, args ?? new OptionalArgs());

    /// <summary>RenderPrefaceIntoString.</summary>
    public string RenderPrefaceIntoString(OptionalArgs? args = null)
    {
        args ??= new OptionalArgs();
        var input = new PromptTemplateInput();
        PromptUtils.FillPrefaceForPromptTemplateInput(_preface, _processor, input);
        var thinking = ResolveThinkingConfig(args);
        if (thinking is not null) PromptUtils.SetExtra(input, "enable_thinking", thinking.EnableThinking);
        if (args.ExtraContext is not null)
            foreach (var (k, v) in args.ExtraContext) PromptUtils.SetExtra(input, k, v?.DeepClone());
        input.AddGenerationPrompt = false;
        return ApplyTemplate(input);
    }

    /// <summary>GetTokenCount: the number of tokens in the session.</summary>
    public int GetTokenCount() => _session.CurrentStep;

    /// <summary>Port of <c>GetBenchmarkInfo</c>: the session's benchmark info (a copy); fails with Internal when
    /// benchmarking is not enabled.</summary>
    public BenchmarkInfo GetBenchmarkInfo() => _session.GetBenchmarkInfo();

    /// <summary>Port of <c>GetMutableBenchmarkInfo</c>.</summary>
    public BenchmarkInfo GetMutableBenchmarkInfo() => _session.GetMutableBenchmarkInfo();

    /// <summary>SendMessage: sends a message and returns the reply (or the end-of-turn message of an appended message).</summary>
    public JsonObject SendMessage(JsonObject message, OptionalArgs? args = null) =>
        RunTurn(() => SendMessageCore(message, args, CancellationToken.None));

    /// <summary>SendMessageAsync: like <see cref="SendMessage"/>, run after the engine's other work. Cancelling fails the
    /// turn with Cancelled and removes it from the history, like <c>CancelProcess</c>.</summary>
    public Task<JsonObject> SendMessageAsync(JsonObject message, OptionalArgs? args = null, CancellationToken cancellation = default)
    {
        var linked = Link(cancellation, args?.TaskGroupId);
        var token = linked.Token;
        return RunTurnAsync(() => SendMessageCore(message, args, token), linked);
    }

    /// <summary>SendMessageAsync with streaming: yields the reply's chunks and finally the end-of-turn message.</summary>
    public async IAsyncEnumerable<JsonObject> SendMessageStreamAsync(JsonObject message, OptionalArgs? args = null,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellation = default)
    {
        // Port note: upstream calls the stream callback synchronously on the engine thread, so decoding waits for the
        // consumer. A capacity-1 channel keeps that backpressure (an unbounded one let the whole reply finish before the
        // consumer saw its first chunk, so cancelling from the consumer raced the decoder).
        var channel = System.Threading.Channels.Channel.CreateBounded<JsonObject>(new System.Threading.Channels.BoundedChannelOptions(1)
        {
            SingleReader = true, SingleWriter = true, FullMode = System.Threading.Channels.BoundedChannelFullMode.Wait,
        });
        var linked = Link(cancellation, args?.TaskGroupId);
        var token = linked.Token;
        var run = RunTurnAsync(() =>
        {
            // The writes also stop blocking when the conversation is disposed (its consumer may be the one disposing it).
            using var writeCancellation = CancellationTokenSource.CreateLinkedTokenSource(token, _closing.Token);
            var writeToken = writeCancellation.Token;
            SendMessageStreamCore(message, m =>
            {
                try
                {
                    channel.Writer.WriteAsync(m, writeToken).AsTask().GetAwaiter().GetResult();
                }
                catch (OperationCanceledException)
                {
                    // The decoder sees the cancelled token at its next check and fails the turn with Cancelled (or, when
                    // the conversation is being disposed, the chunk is dropped).
                }
            }, args, token);
            return true;
        }, linked);
        _ = run.ContinueWith(t => channel.Writer.TryComplete(t.Exception?.InnerException), TaskScheduler.Default);
        bool finished = false;
        try
        {
            await foreach (var m in channel.Reader.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
            {
                // A consumer that stops at the end-of-turn message has seen the whole turn: let it finish.
                if (EndOfTurn.IsEndOfTurnMessage(m)) finished = true;
                yield return m;
            }
            finished = true;
        }
        finally
        {
            if (!run.IsCompleted)
            {
                if (finished)
                {
                    // Stopped at the end-of-turn message: wait for the turn to be committed to the history.
                    try { await run.ConfigureAwait(false); } catch (LiteRtLmException) { }
                }
                else
                {
                    // The consumer stopped reading early: cancel the turn so the engine thread is not left waiting.
                    try { linked.Cancel(); } catch (ObjectDisposedException) { }
                    try { await run.ConfigureAwait(false); } catch (LiteRtLmException) { }
                }
            }
        }
        await run.ConfigureAwait(false);
    }

    private CancellationTokenSource _cancelAll = new();
    private readonly Dictionary<string, CancellationTokenSource> _groups = new(StringComparer.Ordinal);

    private CancellationTokenSource Link(CancellationToken cancellation, string? group)
    {
        if (group is null) return CancellationTokenSource.CreateLinkedTokenSource(cancellation, _cancelAll.Token);
        return CancellationTokenSource.CreateLinkedTokenSource(cancellation, _cancelAll.Token, GroupToken(group));
    }

    /// <summary>CancelGroup: cancels the queued and running messages sent with <paramref name="taskGroupId"/>; later
    /// messages with that id start a new group.</summary>
    public void CancelGroup(string taskGroupId)
    {
        CancellationTokenSource? g;
        lock (_groups)
        {
            if (!_groups.Remove(taskGroupId, out g)) return;
        }
        g.Cancel();
    }

    /// <summary>CancelProcess: cancels the conversation's running and queued messages and the session's tasks
    /// (session_->CancelProcess()).</summary>
    public void CancelProcess()
    {
        var old = _cancelAll;
        _cancelAll = new CancellationTokenSource();
        old.Cancel();
        old.Dispose();
        _session.CancelProcess();
    }

    private JsonObject SendMessageCore(JsonObject message, OptionalArgs? args, CancellationToken cancellation)
    {
        args ??= new OptionalArgs();
        JsonObject? endOfTurn = null;
        SendMessageStreamCore(message, m =>
        {
            if (EndOfTurn.IsEndOfTurnMessage(m)) endOfTurn = m;
        }, args, cancellation);
        if (args.HasPendingMessage) return endOfTurn!;
        if (_history.Count == 0) throw LiteRtLmException.Internal("History is empty after SendMessage");
        var response = (JsonObject)_history[^1].DeepClone();
        if (endOfTurn is not null)
        {
            foreach (string key in new[] { EndOfTurn.FinishReasonKey, EndOfTurn.ExecutorStatsKey })
                if (endOfTurn.ContainsKey(key)) response[key] = endOfTurn[key]?.DeepClone();
        }
        return response;
    }

    /// <summary>SendMessageAsync, run synchronously: <paramref name="callback"/> receives the streamed chunks and finally
    /// the end-of-turn message.</summary>
    public void SendMessageStream(JsonObject message, Action<JsonObject> callback, OptionalArgs? args = null) =>
        RunTurn(() =>
        {
            SendMessageStreamCore(message, callback, args, CancellationToken.None);
            return true;
        });

    private void SendMessageStreamCore(JsonObject message, Action<JsonObject> callback, OptionalArgs? args, CancellationToken cancellation)
    {
        args ??= new OptionalArgs();
        if (_closed) throw LiteRtLmException.FailedPrecondition("The conversation is closed.");
        ValidateVisualTokenBudgetForEngine(args);
        bool prevIsAppending = _isAppendingMessage;
        string singleTurnText = GetSingleTurnText(message, args);
        string? openChannelName = ChannelUtil.GetOpenChannelName(singleTurnText, Channels);
        bool wasHistoryEmpty = _history.Count == 0;
        _history.Add((JsonObject)message.DeepClone());
        bool isAppending = _isAppendingMessage;

        bool turnRemoved = false;
        void RemoveTurnFromHistory()
        {
            if (turnRemoved) return;
            turnRemoved = true;
            if (_history.Count > 0) _history.RemoveAt(_history.Count - 1);
            _isAppendingMessage = prevIsAppending;
            _checkpointMessageIndex = null;
            _checkpointAfterUserPrefill = false;
        }

        // SendMessage's WaitUntilDone (here: each wait of the turn): if it fails (e.g. on the stall timeout), the
        // session's tasks are cancelled; the cancelled turn is not part of the conversation (upstream's late callbacks of
        // the cancelled tasks remove it).
        bool waitFailed = false;
        bool messageCompleted = false;
        void WaitForTurnTasks()
        {
            try
            {
                WaitForSession();
            }
            catch (LiteRtLmException)
            {
                waitFailed = true;
                CancelProcess();
                throw;
            }
        }

        try
        {
            if (_config.ResolvedFilterChannelContentFromKvCache && Channels.Count > 0 && !isAppending && openChannelName is not null)
            {
                SaveCheckpoint();
                _checkpointMessageIndex = _history.Count - 1;
                _checkpointAfterUserPrefill = false;
            }

            var messagesForConversion = BuildMessagesForConversion(_preface, [message], wasHistoryEmpty && !_config.PrefillPrefaceOnInit);
            var processorArgs = args.Args ?? new DataProcessorArguments();
            var sessionInputs = _processor.ToInputDataVector(singleTurnText, messagesForConversion, processorArgs);

            // An empty message that closes an appended turn only prefills the closing prompt template tokens. Prefill them as
            // token ids so that a benchmark with num_prefill_tokens > 0 does not pad them to that many tokens and record them
            // as an extra full-size prefill turn.
            if (prevIsAppending && !args.HasPendingMessage && _engine.Settings.BenchmarkParams is { NumPrefillTokens: > 0 } && HasEmptyContent(message))
                ConvertRawTextInputsToTokenIds(_engine.Tokenizer, sessionInputs);

            if (isAppending)
            {
                if (sessionInputs.Count > 0) PrefillAppendedTurn(sessionInputs, cancellation, RemoveTurnFromHistory, WaitForTurnTasks);
                callback(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, executorStats: null));
                return;
            }

            int? maxOutputTokens = args.MaxOutputTokens;
            var thinking = ResolveThinkingConfig(args);
            var decodeConfig = CreateDecodeConfig(args, maxOutputTokens, thinking, openChannelName);

            void CompleteMessage(JsonObject complete)
            {
                _history.Add(complete);
                messageCompleted = true;
                if (!_config.ResolvedFilterChannelContentFromKvCache || !complete.ContainsKey(ChannelUtil.ChannelsKey))
                {
                    _checkpointMessageIndex = null;
                    _checkpointAfterUserPrefill = false;
                    return;
                }
                var refill = RewindAndGetInputDataVector(args);
                if (refill.Count > 0) Refill(refill, WaitForTurnTasks);
            }

            var internalCallback = new InternalCallback(_processor, processorArgs, Channels, callback, RemoveTurnFromHistory, CompleteMessage,
                openChannelName, _config.ReturnErrorOnMaxTokensReached, _config.StreamToolCalls, _config.StreamToolCallsChannelName);

            if (cancellation.IsCancellationRequested)
            {
                // The execution manager does not start a cancelled task (TaskState kCancelled): the turn is removed.
                RemoveTurnFromHistory();
                throw new LiteRtLmException(StatusCode.Cancelled, "Task cancelled");
            }
            if (sessionInputs.Count > 0)
            {
                PrefillTurn(sessionInputs, cancellation, RemoveTurnFromHistory, internalCallback, WaitForTurnTasks);
                if (_config.ResolvedFilterChannelContentFromKvCache && Channels.Count > 0 && openChannelName is null)
                {
                    SaveCheckpoint();
                    _checkpointMessageIndex = _history.Count;
                    _checkpointAfterUserPrefill = true;
                }
            }
            OnDecodeConfigForTesting?.Invoke(decodeConfig);
            Responses final;
            try
            {
                final = _session.RunDecode(decodeConfig, internalCallback.OnResponses, cancellation, WaitForTurnTasks);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.Cancelled)
            {
                // The internal callback's cancel callback: a cancelled turn is not part of the conversation.
                RemoveTurnFromHistory();
                throw;
            }
            // The terminal response, with the executor stats of the decode (the turn's).
            internalCallback.OnResponses(new Responses(final.TaskState) { ExecutorStats = final.ExecutorStats });
        }
        catch (LiteRtLmException) when (waitFailed && !messageCompleted)
        {
            RemoveTurnFromHistory();
            throw;
        }
    }

    /// <summary>Port of <c>HasEmptyContent</c>: whether the message has no content, or only empty texts.</summary>
    private static bool HasEmptyContent(JsonObject message)
    {
        if (!message.TryGetPropertyValue("content", out var content) || content is null) return true;
        if (content is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String) return ((string)v!).Length == 0;
        if (content is not JsonArray items) return false;
        foreach (var item in items)
        {
            if (item is not JsonObject o) return false;
            if (!o.TryGetPropertyValue("type", out var type) || type is not JsonValue tv || tv.GetValueKind() != System.Text.Json.JsonValueKind.String ||
                (string)tv! != "text")
                return false;
            if (o.TryGetPropertyValue("text", out var text) && text is JsonValue xv && xv.GetValueKind() == System.Text.Json.JsonValueKind.String &&
                ((string)xv!).Length > 0)
                return false;
        }
        return true;
    }

    /// <summary>Port of <c>ConvertRawTextInputsToTokenIds</c>: the non-empty raw texts become token ids.</summary>
    private static void ConvertRawTextInputsToTokenIds(Tokenizer.Tokenizer tokenizer, List<InputData> inputs)
    {
        for (int i = 0; i < inputs.Count; i++)
        {
            if (inputs[i] is not InputText { IsTensorBuffer: false } text) continue;
            string raw = text.GetRawTextString();
            if (raw.Length == 0) continue;
            inputs[i] = new InputText(tokenizer.TextToTokenIds(raw));
        }
    }

    /// <summary>CreateDecodeConfig: the decoding constraints of the message, the thinking budget (or, for a channel the
    /// prompt already opened while thinking is off, an unlimited budget that holds the constraint back until the model
    /// closes the channel), and the decoding constraint: the message's, else the tool choice constraint of the message,
    /// else the default tool call constraint of the preface's tools.</summary>
    private DecodeConfig CreateDecodeConfig(OptionalArgs args, int? maxOutputTokens, ThinkingConfig? thinking, string? openChannelName)
    {
        var decodeConfig = new DecodeConfig
        {
            MaxOutputTokens = maxOutputTokens,
            RepetitionPenaltyConfig = args.RepetitionPenaltyConfig,
            NoRepeatNgramConfig = args.NoRepeatNgramConfig,
            SuppressTokensConfig = args.SuppressTokensConfig,
        };
        if (thinking is { EnableThinking: true })
        {
            // The thinking channel is the first configured channel; a prompt that already opened it starts in the
            // thinking phase.
            decodeConfig.ThinkingTokenBudget = thinking.ThinkingTokenBudget;
            if (Channels.Count > 0)
            {
                var channel = Channels[0];
                decodeConfig.ThinkingStartTokenIds = openChannelName == channel.ChannelName ? [] : _engine.Tokenizer.TextToTokenIds(channel.Start);
                decodeConfig.ThinkingEndTokenIds = _engine.Tokenizer.TextToTokenIds(channel.End);
                string emptyBodyEnd = ChannelUtil.GetEmptyBodyChannelEnd(channel);
                if (emptyBodyEnd.Length > 0) decodeConfig.ThinkingEmptyBodyEndTokenIds = _engine.Tokenizer.TextToTokenIds(emptyBodyEnd);
            }
        }
        else
        {
            // If the prompt already opened a channel (e.g. Gemma 4's thought channel after a tool response when only the
            // extra context enables thinking), hold the constraint back until the model closes it, as for thinking. The
            // tool call constraints only accept channels that the model opens itself.
            Channel? openChannel = null;
            if (openChannelName is not null && (args.DecodingConstraint is not null || _config.EnableConstrainedDecoding))
                openChannel = Channels.FirstOrDefault(c => c.ChannelName == openChannelName);
            if (openChannel is not null)
            {
                decodeConfig.ThinkingTokenBudget = -1; // Unlimited.
                decodeConfig.ThinkingStartTokenIds = [];
                decodeConfig.ThinkingEndTokenIds = _engine.Tokenizer.TextToTokenIds(openChannel.End);
                string emptyBodyEnd = ChannelUtil.GetEmptyBodyChannelEnd(openChannel);
                if (emptyBodyEnd.Length > 0) decodeConfig.ThinkingEmptyBodyEndTokenIds = _engine.Tokenizer.TextToTokenIds(emptyBodyEnd);
            }
            else decodeConfig.ThinkingTokenBudget = 0;
        }
        if (args.DecodingConstraint is not null && _constraintProvider is not null)
        {
            _constraint = _constraintProvider.CreateConstraint(args.DecodingConstraint);
        }
        else if (_config.EnableConstrainedDecoding)
        {
            // A constraint from the tools defined in the preface, if any.
            var tools = _preface.Tools;
            if (tools is not null && args.ToolChoice is not null)
            {
                // The tool choice only applies to this message, so its constraint doesn't replace the default one.
                try
                {
                    _toolChoiceConstraint = _processor.CreateConstraint(tools, args.ToolChoice);
                    decodeConfig.Constraint = _toolChoiceConstraint;
                    return decodeConfig;
                }
                catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
                {
                }
            }
            else if (tools is not null && _constraint is null)
            {
                try
                {
                    _constraint = _processor.CreateConstraint(tools);
                }
                catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
                {
                }
            }
        }
        decodeConfig.Constraint = _constraint;
        return decodeConfig;
    }

    /// <summary>Port of <c>IsEmptyInputError</c>.</summary>
    private static bool IsEmptyInputError(Exception? error) =>
        error is LiteRtLmException { Code: StatusCode.InvalidArgument } e && e.Message.Contains("Input is empty", StringComparison.Ordinal);

    /// <summary>Port of <c>IsContextWindowFull</c>: whether a prefill did not run because its input does not fit in the
    /// context window, or because the window was already full (the prefill then inherits the kMaxNumTokensReached end
    /// state of the decode that filled it).</summary>
    private static bool IsContextWindowFull(StatusOr<Responses> responses) =>
        responses.Ok ? responses.Value.TaskState == TaskState.MaxNumTokensReached : LiteRT.LM.Executor.ExecutorUtils.IsContextLimitReachedError(responses.Error);

    /// <summary>Port of <c>ContextWindowFullError</c>.</summary>
    private static Exception ContextWindowFullError(StatusOr<Responses> responses) =>
        responses.Ok ? LiteRT.LM.Executor.ExecutorUtils.ContextLimitReachedError("Max number of tokens reached, the context window is full.") : responses.Error!;

    private static void Throw(Exception e) => System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e);

    /// <summary>The prefill of a turn, as upstream's RunPrefillAsync callback in SendMessageAsync handles it: a prefill
    /// whose input does not fit (or that follows a full context) fails with the context-limit error and removes the
    /// turn; another error fails the turn and leaves the message in the history (a cancellation removes it, through the
    /// internal callback's cancel callback); an end state other than kDone goes to the internal callback (kDependentTaskFailed
    /// removes the turn first).</summary>
    private void PrefillTurn(List<InputData> inputs, CancellationToken cancellation, Action removeTurnFromHistory, InternalCallback internalCallback,
        Action wait)
    {
        StatusOr<Responses> responses;
        try
        {
            responses = _session.RunPrefillAndGetFinalStatus(inputs, cancellation, wait);
        }
        catch (LiteRtLmException e) when (IsEmptyInputError(e))
        {
            // Prefill was skipped due to empty input: the decode starts.
            return;
        }
        if (IsContextWindowFull(responses))
        {
            // The input was not prefilled, so it is not part of the conversation.
            removeTurnFromHistory();
            Throw(ContextWindowFullError(responses));
        }
        if (!responses.Ok)
        {
            if (IsEmptyInputError(responses.Error)) return;
            if (responses.Code == StatusCode.Cancelled) removeTurnFromHistory();
            Throw(responses.Error!);
        }
        var state = responses.Value.TaskState;
        if (TaskStates.IsTaskEndState(state) && state != TaskState.Done)
        {
            if (state == TaskState.DependentTaskFailed) removeTurnFromHistory();
            internalCallback.OnResponses(responses.Value);
        }
    }

    /// <summary>The prefill of an appended message, as upstream's RunPrefillAsync callback for appended messages
    /// handles it.</summary>
    private void PrefillAppendedTurn(List<InputData> inputs, CancellationToken cancellation, Action removeTurnFromHistory, Action wait)
    {
        StatusOr<Responses> responses;
        try
        {
            responses = _session.RunPrefillAndGetFinalStatus(inputs, cancellation, wait);
        }
        catch (LiteRtLmException e) when (IsEmptyInputError(e))
        {
            return;
        }
        if (IsContextWindowFull(responses))
        {
            // The input was not prefilled, so it is not part of the conversation.
            removeTurnFromHistory();
            Throw(ContextWindowFullError(responses));
        }
        if (!responses.Ok)
        {
            if (IsEmptyInputError(responses.Error)) return;
            if (responses.Code == StatusCode.Cancelled) removeTurnFromHistory();
            Throw(responses.Error!);
        }
        var state = responses.Value.TaskState;
        switch (state)
        {
            case TaskState.Done:
                return;
            case TaskState.Cancelled or TaskState.DependentTaskCancelled:
                removeTurnFromHistory();
                throw new LiteRtLmException(StatusCode.Cancelled, "Task cancelled");
            case TaskState.DependentTaskFailed:
                removeTurnFromHistory();
                throw LiteRtLmException.DependentTaskFailedError($"Prefill failed with task state: {state}");
            default:
                if (TaskStates.IsTaskEndState(state)) throw LiteRtLmException.Internal($"Prefill failed with task state: {state}");
                return;
        }
    }

    /// <summary>Port of <c>GetRefillTerminalStatus</c>: null when the refill is done (or its input was empty), else its
    /// error or cancellation.</summary>
    private static Exception? GetRefillTerminalStatus(StatusOr<Responses> responses)
    {
        if (IsContextWindowFull(responses)) return ContextWindowFullError(responses);
        if (!responses.Ok) return IsEmptyInputError(responses.Error) ? null : responses.Error;
        var state = responses.Value.TaskState;
        if (!TaskStates.IsTaskEndState(state) || state == TaskState.Done) return null;
        if (state is TaskState.Cancelled or TaskState.DependentTaskCancelled)
            return new LiteRtLmException(StatusCode.Cancelled, "KV-cache refill cancelled");
        return LiteRtLmException.Internal($"KV-cache refill failed with task state: {state}");
    }

    /// <summary>The refill of the KV cache with the reply without its channel content (the complete message callback's
    /// RunPrefillAsync). It is not part of the message's task group. An error that prevents it from being queued fails
    /// the turn (no end-of-turn message); a refill that fails is logged, and fails the turn only with
    /// <see cref="ConversationConfig.WaitForChannelContentRefill"/>.</summary>
    private void Refill(List<InputData> inputs, Action wait)
    {
        StatusOr<Responses> responses;
        try
        {
            responses = _session.RunPrefillAndGetFinalStatus(inputs, CancellationToken.None, wait);
        }
        catch (LiteRtLmException e) when (IsEmptyInputError(e))
        {
            return;
        }
        var status = GetRefillTerminalStatus(responses);
        if (status is null) return;
        System.Diagnostics.Trace.TraceWarning($"KV-cache refill after channel filtering failed: {status.Message}");
        if (_config.WaitForChannelContentRefill) Throw(status);
    }

    private void SaveCheckpoint()
    {
        if (_config.ResolvedEnableRewinding) _session.SaveCheckpoint(ChannelContentCheckpoint);
        else _session.SaveContext(ChannelContentCheckpoint);
    }

    /// <summary>RewindAndGetInputDataVector: rewinds to the checkpoint saved before the reply and renders the turn again
    /// without the channel content.</summary>
    private List<InputData> RewindAndGetInputDataVector(OptionalArgs args)
    {
        if (_checkpointMessageIndex is not int index) return [];
        bool addGenerationPromptToOld = _checkpointAfterUserPrefill;
        if (_config.ResolvedEnableRewinding) _session.RewindToCheckpoint(ChannelContentCheckpoint);
        else _session.RestoreContext(ChannelContentCheckpoint);
        var inputs = GetInputDataVectorForMessages(_history.GetRange(0, index), _history.GetRange(index, _history.Count - index), args,
            !_config.PrefillPrefaceOnInit, addGenerationPromptToOld);
        _checkpointMessageIndex = null;
        _checkpointAfterUserPrefill = false;
        return inputs;
    }

    private string GetPrefillTextForMessages(List<JsonObject> oldMessages, List<JsonObject> newMessages, OptionalArgs args, bool includePreface,
        bool addGenerationPromptToOld = false)
    {
        var oldContext = new PromptTemplateInput { AddGenerationPrompt = addGenerationPromptToOld };
        PromptUtils.FillPrefaceForPromptTemplateInput(_preface, _processor, oldContext);
        var thinking = ResolveThinkingConfig(args);
        if (thinking is not null) PromptUtils.SetExtra(oldContext, "enable_thinking", thinking.EnableThinking);
        if (args.ExtraContext is not null)
            foreach (var (k, v) in args.ExtraContext) PromptUtils.SetExtra(oldContext, k, v?.DeepClone());
        foreach (var m in oldMessages) PromptUtils.AddMessage(oldContext, _processor.MessageToTemplateInput(m));
        string oldString = "";
        if (oldMessages.Count > 0 || !includePreface) oldString = ApplyTemplate(CloneInput(oldContext));
        var newContext = CloneInput(oldContext);
        newContext.AddGenerationPrompt = false;
        foreach (var m in newMessages) PromptUtils.AddMessage(newContext, _processor.MessageToTemplateInput(m));
        string newString = ApplyTemplate(newContext);
        if (oldString.Length > newString.Length)
            throw LiteRtLmException.Internal($"The new rendered string is shorter than the previous rendered string. \nold_string: {oldString}\nnew_string: {newString}");
        if (!newString.StartsWith(oldString, StringComparison.Ordinal))
            throw LiteRtLmException.Internal($"The new rendered string does not start with the previous rendered string. \nold_string: {oldString}\nnew_string: {newString}");
        return newString[oldString.Length..];
    }

    private List<InputData> GetInputDataVectorForMessages(List<JsonObject> oldMessages, List<JsonObject> newMessages, OptionalArgs args,
        bool includePreface, bool addGenerationPromptToOld)
    {
        string text = GetPrefillTextForMessages(oldMessages, newMessages, args, includePreface, addGenerationPromptToOld);
        var conversion = BuildMessagesForConversion(_preface, newMessages, oldMessages.Count == 0 && includePreface);
        return _processor.ToInputDataVector(text, conversion, args.Args ?? new DataProcessorArguments());
    }

    /// <summary>ValidateVisualTokenBudgetForEngine: the visual token budget of <paramref name="args"/>, if any, against the
    /// engine's max vision tokens per image, if set.</summary>
    private void ValidateVisualTokenBudgetForEngine(OptionalArgs args)
    {
        if (args.Args is { } processorArgs && _engine.Settings.MaxVisionTokensPerImage is int max)
            ModelDataProcessorFactory.ValidateVisualTokenBudget(processorArgs, max);
    }

    /// <summary>CountTokens: the number of tokens <paramref name="messages"/> would add to the conversation.</summary>
    public int CountTokens(IReadOnlyList<JsonObject> messages, OptionalArgs? args = null)
    {
        args ??= new OptionalArgs();
        ValidateVisualTokenBudgetForEngine(args);
        if (messages.Count == 0) return 0;
        var dryRun = _processor.WithDryRun(args.Args ?? new DataProcessorArguments());
        bool includePreface = _history.Count == 0 && !_config.PrefillPrefaceOnInit;
        string text = GetPrefillTextForMessages(_history, [.. messages], args, includePreface);
        var inputs = _processor.ToInputDataVector(text, BuildMessagesForConversion(_preface, messages, includePreface), dryRun);
        return SessionUtils.CalculateInputDataTokens(inputs, _engine);
    }
}
