// Port of runtime/conversation/conversation.{h,cc}: ConversationConfig (CreateInternal), OptionalArgs and Conversation
// (Create, SendMessage / SendMessageAsync, the single-turn and full-history prompt rendering, channel-content
// filtering from the KV cache, RenderMessageIntoString, RenderPrefaceIntoString, CountTokens, RunTextScoring(Async),
// WaitUntilDone, AccessHistory, CancelProcess, CancelGroup and ~Conversation as Dispose / Close).
//
// A turn is a chain of the session's asynchronous calls, like upstream: SendMessageAsync queues the prefill
// (RunPrefillAsync), whose callback queues the decode (RunDecodeAsync) with the internal callback, whose complete
// message callback commits the reply to the history and queues the KV-cache refill after channel filtering. The task
// controllers of a turn are added to its task group (CancelGroup). SendMessage is SendMessageAsync plus WaitUntilDone.
//
// Port notes:
// - Besides upstream's callback API, SendMessageAsync returns a Task and SendMessageStreamAsync an IAsyncEnumerable;
//   both take a CancellationToken (see SendMessageAsync).
// - Errors that upstream returns from SendMessageAsync before queuing anything are thrown.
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
    /// <summary>Whether the end-of-turn message waits for the refill of the KV cache after channel content filtering
    /// (a failed refill's error replaces it). By default the end-of-turn message is sent while the detached refill runs,
    /// whose failure is only logged.</summary>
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

    /// <summary>Set by the first <see cref="Dispose"/>.</summary>
    private int _disposeStarted;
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
    // history_mutex_: guards the history, the appending state and the channel content checkpoint.
    private readonly object _historyLock = new();
    private readonly List<JsonObject> _history = [];
    private bool _isAppendingMessage;
    private int? _checkpointMessageIndex;
    private bool _checkpointAfterUserPrefill;

    // task_controllers_mutex_ and task_controllers_: the task controllers of each task group.
    private readonly object _taskControllersLock = new();
    private readonly Dictionary<string, List<TaskController>> _taskControllers = new(StringComparer.Ordinal);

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

    /// <summary>Port of <c>GetHistory</c>: a copy of the messages of the conversation so far (without the
    /// preface).</summary>
    public IReadOnlyList<JsonObject> History
    {
        get
        {
            lock (_historyLock) return [.. _history];
        }
    }

    /// <summary>The session the conversation runs on.</summary>
    public Session Session => _session;

    /// <summary>Port of <c>AccessHistory</c>: runs <paramref name="visitor"/> on the history without copying it.</summary>
    public void AccessHistory(Action<IReadOnlyList<JsonObject>> visitor)
    {
        lock (_historyLock) visitor(_history);
    }

    /// <summary>Port of <c>WaitUntilDone</c>: waits for the session's tasks (those of the conversation's turns, the
    /// KV-cache refills after channel filtering). A DeadlineExceeded (the session's stall timeout) makes
    /// <see cref="Dispose"/> cancel without waiting again; a wait that succeeds clears that.</summary>
    public void WaitUntilDone()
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

    /// <summary>Test seam: called when <see cref="Dispose"/> starts waiting (e.g. to release a decode it waits
    /// for).</summary>
    internal Action? OnDisposeWaitForTesting { get; set; }

    /// <summary>Port of <c>~Conversation</c>: waits for the session's tasks, cancelling them if that fails (e.g. on the
    /// stall timeout), or, if a wait already timed out, cancels them without waiting again; then closes the session
    /// (~SessionAdvanced). It may be called in a callback of the conversation's turns (the session's wait runs the
    /// remaining tasks, e.g. a KV-cache refill). Later turns fail with FailedPrecondition. Disposing twice does
    /// nothing.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposeStarted, 1) != 0) return;
        OnDisposeWaitForTesting?.Invoke();
        _closing.Cancel();
        if (_waitTimedOut)
        {
            System.Diagnostics.Trace.TraceWarning("Session already timed out waiting for in-flight tasks; cancelling in ~Conversation() without waiting again.");
            CancelProcess();
        }
        else
        {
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

    /// <summary><see cref="Dispose"/>.</summary>
    public void Close() => Dispose();

    /// <summary>Test seam: called after <see cref="AddTaskController"/> added a task controller to a task group.</summary>
    internal Action<string>? OnAddTaskControllerForTesting { get; set; }

    /// <summary>Port of <c>AddTaskController</c>: adds <paramref name="taskController"/> to the controllers of
    /// <paramref name="taskGroupId"/>, if any, so that <see cref="CancelGroup"/> can cancel it.</summary>
    private void AddTaskController(string? taskGroupId, TaskController? taskController)
    {
        if (taskGroupId is null || taskController is null) return;
        lock (_taskControllersLock)
        {
            if (!_taskControllers.TryGetValue(taskGroupId, out var controllers)) _taskControllers[taskGroupId] = controllers = [];
            controllers.Add(taskController);
        }
        OnAddTaskControllerForTesting?.Invoke(taskGroupId);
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
    /// added to the task group of <paramref name="args"/> (<see cref="CancelGroup"/>). Like upstream, whose cloned
    /// session is destroyed when the call returns (~SessionAdvanced waits for its tasks), the call returns once the
    /// scoring is done.</summary>
    public void RunTextScoringAsync(IReadOnlyList<string> targetText, Action<StatusOr<Responses>> callback, OptionalArgs? args = null)
    {
        var clonedSession = _session.CloneAsync(null);
        try
        {
            var taskController = clonedSession.RunTextScoringAsync(targetText, callback, storeTokenLengths: true);
            AddTaskController(args?.TaskGroupId, taskController);
        }
        finally
        {
            clonedSession.Close();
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
        var clone = new Conversation(_engine, session, processor, _config, constraintProvider);
        lock (_historyLock)
        {
            clone._isAppendingMessage = _isAppendingMessage;
            foreach (var m in _history) clone._history.Add((JsonObject)m.DeepClone());
        }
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
        lock (_historyLock)
        {
            var extra = args.ExtraContext is null ? new JsonObject() : (JsonObject)args.ExtraContext.DeepClone();
            var thinking = ResolveThinkingConfig(args);
            if (thinking is not null && !extra.ContainsKey("enable_thinking")) extra["enable_thinking"] = thinking.EnableThinking;
            var result = PromptUtils.RenderSingleTurnTemplate(_processor, _history, _config.PrefillPrefaceOnInit ? new JsonPreface() : _preface, message,
                _promptTemplate, _isAppendingMessage, args.HasPendingMessage, extra);
            _isAppendingMessage = result.IsAppendingMessage;
            return result.Text;
        }
    }

    private string GetSingleTurnTextFromFullHistory(JsonObject message, OptionalArgs args)
    {
        var oldInput = new PromptTemplateInput();
        PromptUtils.FillPrefaceForPromptTemplateInput(_preface, _processor, oldInput);
        var thinking = ResolveThinkingConfig(args);
        if (thinking is not null) PromptUtils.SetExtra(oldInput, "enable_thinking", thinking.EnableThinking);
        if (args.ExtraContext is not null)
            foreach (var (k, v) in args.ExtraContext) PromptUtils.SetExtra(oldInput, k, v?.DeepClone());
        lock (_historyLock) return GetSingleTurnTextFromFullHistoryLocked(message, oldInput);
    }

    private string GetSingleTurnTextFromFullHistoryLocked(JsonObject message, PromptTemplateInput oldInput)
    {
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

    /// <summary>The state of a synchronous <see cref="SendMessage"/> (SyncState).</summary>
    private sealed class SyncState
    {
        public bool Finished;
        public Exception? Error;
        public JsonObject? EndOfTurn;
    }

    /// <summary>Port of <c>SendMessage</c>: <see cref="SendMessageAsync(JsonObject, Action{StatusOr{JsonObject}}, OptionalArgs?)"/>,
    /// then <see cref="WaitUntilDone"/> (which cancels the session's tasks if it fails); returns the reply with the
    /// end-of-turn fields (finish reason, executor stats), or the end-of-turn message of an appended message.</summary>
    public JsonObject SendMessage(JsonObject message, OptionalArgs? args = null)
    {
        args ??= new OptionalArgs();
        var state = new SyncState();
        bool appending = args.HasPendingMessage;
        SendMessageAsync(message, m =>
        {
            lock (state)
            {
                if (state.Finished) return;
                if (!m.Ok) state.Error = m.Error;
                else if (EndOfTurn.IsEndOfTurnMessage(m.Value)) state.EndOfTurn = m.Value;
                else return;
                state.Finished = true;
                Monitor.PulseAll(state);
            }
        }, args);

        // Runs the turn's tasks (the waiting thread runs them while the execution manager's pump is idle).
        WaitForTurn();

        Exception? error;
        JsonObject? endOfTurn;
        lock (state)
        {
            while (!state.Finished) Monitor.Wait(state);
            error = state.Error;
            endOfTurn = state.EndOfTurn;
        }
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
        if (appending) return endOfTurn!;
        return ReplyWithEndOfTurnFields(endOfTurn);
    }

    /// <summary>The wait of the synchronous turns: <see cref="WaitUntilDone"/>; if it fails, the session's tasks are
    /// cancelled.</summary>
    private void WaitForTurn()
    {
        try
        {
            WaitUntilDone();
        }
        catch (LiteRtLmException)
        {
            CancelProcess();
            throw;
        }
    }

    /// <summary>The last message of the history (the reply) with the end-of-turn fields of
    /// <paramref name="endOfTurn"/>, which the history leaves out so that they never reach the prompt.</summary>
    private JsonObject ReplyWithEndOfTurnFields(JsonObject? endOfTurn)
    {
        JsonObject response;
        lock (_historyLock)
        {
            if (_history.Count == 0) throw LiteRtLmException.Internal("History is empty after SendMessage");
            response = (JsonObject)_history[^1].DeepClone();
        }
        if (endOfTurn is not null)
        {
            foreach (string key in new[] { EndOfTurn.FinishReasonKey, EndOfTurn.ExecutorStatsKey })
                if (endOfTurn.ContainsKey(key)) response[key] = endOfTurn[key]?.DeepClone();
        }
        return response;
    }

    /// <summary>Port of <c>SendMessageAsync</c>: queues the turn on the session and returns at once.
    /// <paramref name="userCallback"/> receives the reply's chunks and finally the end-of-turn message, or an error
    /// (nothing follows an error). Errors found before anything is queued (an invalid message or prompt) are
    /// thrown.</summary>
    /// <remarks>The message is added to the history at once and the reply when it is complete; a turn that is cancelled or
    /// whose input could not be prefilled is removed again. The callback runs on the thread that runs the session's tasks
    /// (the streamed chunks inside the decode task).</remarks>
    public void SendMessageAsync(JsonObject message, Action<StatusOr<JsonObject>> userCallback, OptionalArgs? args = null) =>
        SendMessageAsyncCore(message, userCallback, args ?? new OptionalArgs(), CancellationToken.None);

    /// <summary>SendMessageAsync as a task: completes with what <see cref="SendMessage"/> returns once the turn ends, or
    /// fails with its error.</summary>
    /// <remarks>Port note: <paramref name="cancellation"/> (the port's) cancels the turn's tasks like
    /// <see cref="CancelGroup"/> (the turn fails with Cancelled and is removed from the history), but the cancelled tasks
    /// are then dropped from the session's task dependencies, so that the conversation can be used again (after
    /// <see cref="CancelProcess"/> or <see cref="CancelGroup"/>, like upstream, the next turn depends on the cancelled
    /// tasks and is cancelled too).</remarks>
    public Task<JsonObject> SendMessageAsync(JsonObject message, OptionalArgs? args = null, CancellationToken cancellation = default)
    {
        args ??= new OptionalArgs();
        var result = new TaskCompletionSource<JsonObject>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool appending = args.HasPendingMessage;
        try
        {
            SendMessageAsyncCore(message, m =>
            {
                if (!m.Ok)
                {
                    result.TrySetException(m.Error!);
                    return;
                }
                if (!EndOfTurn.IsEndOfTurnMessage(m.Value)) return;
                if (appending)
                {
                    result.TrySetResult(m.Value);
                    return;
                }
                try
                {
                    result.TrySetResult(ReplyWithEndOfTurnFields(m.Value));
                }
                catch (Exception e)
                {
                    result.TrySetException(e);
                }
            }, args, cancellation);
        }
        catch (Exception e)
        {
            return Task.FromException<JsonObject>(e);
        }
        return result.Task;
    }

    /// <summary>SendMessageAsync as a stream: yields the reply's chunks and finally the end-of-turn message; an error of
    /// the turn is thrown. A consumer that stops before the end-of-turn message cancels the turn (see
    /// <see cref="SendMessageAsync(JsonObject, OptionalArgs?, CancellationToken)"/> for <paramref name="cancellation"/>).</summary>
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
        var turnCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
        // The writes also stop blocking when the conversation is disposed (its consumer may be the one disposing it).
        var writeCancellation = CancellationTokenSource.CreateLinkedTokenSource(turnCancellation.Token, _closing.Token);
        var writeToken = writeCancellation.Token;
        var turnEnded = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        void EndTurn(Exception? error)
        {
            turnEnded.TrySetResult();
            channel.Writer.TryComplete(error);
        }
        try
        {
            SendMessageAsyncCore(message, m =>
            {
                if (!m.Ok)
                {
                    EndTurn(m.Error);
                    return;
                }
                try
                {
                    channel.Writer.WriteAsync(m.Value, writeToken).AsTask().GetAwaiter().GetResult();
                }
                catch (OperationCanceledException)
                {
                    // The turn's tasks see the cancellation (or, when the conversation is being disposed, the chunk is
                    // dropped).
                }
                if (EndOfTurn.IsEndOfTurnMessage(m.Value)) EndTurn(null);
            }, args ?? new OptionalArgs(), turnCancellation.Token);
        }
        catch
        {
            writeCancellation.Dispose();
            turnCancellation.Dispose();
            throw;
        }
        bool finished = false;
        try
        {
            await foreach (var m in channel.Reader.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
            {
                // A consumer that stops at the end-of-turn message has seen the whole turn.
                if (EndOfTurn.IsEndOfTurnMessage(m)) finished = true;
                yield return m;
            }
            finished = true;
        }
        finally
        {
            // The consumer stopped reading early: cancel the turn (so the engine thread is not left waiting, and the turn
            // is removed from the history).
            if (!finished) turnCancellation.Cancel();
            await turnEnded.Task.ConfigureAwait(false);
            writeCancellation.Dispose();
            turnCancellation.Dispose();
        }
    }

    /// <summary>A synchronous SendMessageAsync: <paramref name="callback"/> receives the streamed chunks and finally the
    /// end-of-turn message; the turn's error is thrown when it is done.</summary>
    public void SendMessageStream(JsonObject message, Action<JsonObject> callback, OptionalArgs? args = null)
    {
        Exception? error = null;
        SendMessageAsync(message, m =>
        {
            if (m.Ok) callback(m.Value);
            else error ??= m.Error;
        }, args);
        WaitForTurn();
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
    }

    /// <summary>Port of <c>CancelGroup</c>: cancels the tasks of the messages (and text scorings) sent with
    /// <paramref name="taskGroupId"/>; later messages with that id start a new group.</summary>
    public void CancelGroup(string taskGroupId)
    {
        lock (_taskControllersLock)
        {
            if (!_taskControllers.Remove(taskGroupId, out var controllers)) return;
            foreach (var taskController in controllers)
            {
                try
                {
                    taskController.Cancel();
                }
                catch (LiteRtLmException)
                {
                }
            }
        }
    }

    /// <summary>Port of <c>CancelProcess</c>: cancels the session's running and queued tasks
    /// (session_->CancelProcess()).</summary>
    public void CancelProcess() => _session.CancelProcess();

    /// <summary>The state of the end-of-turn message of a turn whose reply is refilled into the KV cache without its
    /// channel content (RefillCompletionState, guarded by its lock).</summary>
    private sealed class RefillCompletionState
    {
        public bool SuppressCompletion;
        public bool DeferCompletion;
        /// <summary>The refill's terminal status (null: OK), once it has one.</summary>
        public Exception? RefillError;
        public bool HasRefillResult;
        public JsonObject? DeferredEndOfTurn;
    }

    private void SendMessageAsyncCore(JsonObject message, Action<StatusOr<JsonObject>> userCallback, OptionalArgs args, CancellationToken cancellation)
    {
        // Port note: a disposed conversation fails its turns (upstream's would be destroyed).
        if (_closed) throw LiteRtLmException.FailedPrecondition("The conversation is closed.");
        ValidateVisualTokenBudgetForEngine(args);

        bool prevIsAppendingMessage;
        lock (_historyLock) prevIsAppendingMessage = _isAppendingMessage;
        string singleTurnText = GetSingleTurnText(message, args);
        string? openChannelName = ChannelUtil.GetOpenChannelName(singleTurnText, Channels);

        bool wasHistoryEmpty;
        bool isAppendingMessage;
        lock (_historyLock)
        {
            wasHistoryEmpty = _history.Count == 0;
            _history.Add((JsonObject)message.DeepClone());
            isAppendingMessage = _isAppendingMessage;
        }

        // Removes the messages of this turn from the history, e.g. when the turn is cancelled or its input could not be
        // prefilled.
        void RemoveTurnFromHistory()
        {
            lock (_historyLock)
            {
                if (_history.Count > 0) _history.RemoveAt(_history.Count - 1);
                _isAppendingMessage = prevIsAppendingMessage;
                _checkpointMessageIndex = null;
                _checkpointAfterUserPrefill = false;
            }
        }

        // If the prompt template itself opens a channel at the end of the user prefill (e.g. `<think>\n`), save the
        // checkpoint before prefilling the user message so that the open channel start tag can also be stripped on
        // rewind. Otherwise, the checkpoint is saved after prefilling the user message, right before decoding starts.
        if (_config.ResolvedFilterChannelContentFromKvCache && Channels.Count > 0 && !isAppendingMessage && openChannelName is not null)
        {
            // SaveCheckpoint and SaveContext read the session state synchronously on the calling thread rather than
            // scheduling a dependent task, so wait for any background KV-cache refill of the previous turn first.
            WaitUntilDone();
            SaveCheckpoint();
            lock (_historyLock)
            {
                _checkpointMessageIndex = _history.Count - 1;
                _checkpointAfterUserPrefill = false;
            }
        }

        var messagesForConversion = BuildMessagesForConversion(_preface, [message], wasHistoryEmpty && !_config.PrefillPrefaceOnInit);
        var processorArgs = args.Args ?? new DataProcessorArguments();
        var sessionInputs = _processor.ToInputDataVector(singleTurnText, messagesForConversion, processorArgs);

        // An empty message that closes an appended turn only prefills the closing prompt template tokens. Prefill them as
        // token ids so that a benchmark with num_prefill_tokens > 0 does not pad them to that many tokens and record them
        // as an extra full-size prefill turn.
        if (prevIsAppendingMessage && !args.HasPendingMessage && _engine.Settings.BenchmarkParams is { NumPrefillTokens: > 0 } && HasEmptyContent(message))
            ConvertRawTextInputsToTokenIds(_engine.Tokenizer, sessionInputs);

        if (isAppendingMessage)
        {
            if (sessionInputs.Count == 0)
            {
                userCallback(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, executorStats: null));
                return;
            }
            var appendTaskController = _session.RunPrefillAsync(sessionInputs, responses =>
            {
                if (IsContextWindowFull(responses))
                {
                    // The input was not prefilled, so it is not part of the conversation.
                    RemoveTurnFromHistory();
                    userCallback(ContextWindowFullError(responses));
                    return;
                }
                if (!responses.Ok)
                {
                    if (!IsEmptyInputError(responses.Error))
                    {
                        if (responses.Code == StatusCode.Cancelled) RemoveTurnFromHistory();
                        userCallback(responses.Error!);
                    }
                    else
                    {
                        userCallback(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, executorStats: null));
                    }
                    return;
                }
                var state = responses.Value.TaskState;
                if (state == TaskState.Done)
                {
                    userCallback(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, executorStats: null));
                }
                else if (state is TaskState.Cancelled or TaskState.DependentTaskCancelled)
                {
                    RemoveTurnFromHistory();
                    userCallback(new LiteRtLmException(StatusCode.Cancelled, "Task cancelled"));
                }
                else if (state == TaskState.DependentTaskFailed)
                {
                    RemoveTurnFromHistory();
                    userCallback(LiteRtLmException.DependentTaskFailedError($"Prefill failed with task state: {state}"));
                }
                else if (TaskStates.IsTaskEndState(state))
                {
                    userCallback(LiteRtLmException.Internal($"Prefill failed with task state: {state}"));
                }
            }, cancellation);
            AddTaskController(args.TaskGroupId, appendTaskController);
            return;
        }

        var decodeConfig = CreateDecodeConfig(args, args.MaxOutputTokens, ResolveThinkingConfig(args), openChannelName);

        // The internal callback's SendCompleteMessage invokes the complete message callback synchronously right before
        // sending the end-of-turn message. When channel content must be stripped from the KV cache, the complete message
        // callback rewinds to the checkpoint and queues the refill (RunPrefillAsync). With
        // wait_for_channel_content_refill, DeferCompletion holds the end-of-turn message until the refill reaches a
        // terminal state (delivering the refill's error or cancellation instead if it fails).
        var refillState = new RefillCompletionState();

        void WrappedUserCallback(StatusOr<JsonObject> m)
        {
            if (m.Ok && EndOfTurn.IsEndOfTurnMessage(m.Value))
            {
                StatusOr<JsonObject> toDeliver;
                lock (refillState)
                {
                    if (refillState.SuppressCompletion) return;
                    if (refillState.DeferCompletion)
                    {
                        if (!refillState.HasRefillResult)
                        {
                            refillState.DeferredEndOfTurn = m.Value;
                            return;
                        }
                        toDeliver = refillState.RefillError is null ? m : refillState.RefillError;
                    }
                    else
                    {
                        toDeliver = m;
                    }
                }
                userCallback(toDeliver);
                return;
            }
            userCallback(m);
        }

        string? taskGroupId = args.TaskGroupId;

        void CompleteMessageCallback(JsonObject completeMessage)
        {
            List<InputData> refillSessionInputs;
            LiteRtLmException? rewindError = null;
            lock (_historyLock)
            {
                _history.Add(completeMessage);
                if (!_config.ResolvedFilterChannelContentFromKvCache || !completeMessage.ContainsKey(ChannelUtil.ChannelsKey))
                {
                    _checkpointMessageIndex = null;
                    _checkpointAfterUserPrefill = false;
                    return;
                }
                // Rewind to the checkpoint and prepare to refill the model response without channel content.
                try
                {
                    refillSessionInputs = RewindAndGetInputDataVector(args);
                }
                catch (LiteRtLmException e)
                {
                    refillSessionInputs = [];
                    rewindError = e;
                }
            }
            if (rewindError is not null)
            {
                lock (refillState) refillState.SuppressCompletion = true;
                userCallback(rewindError);
                return;
            }
            if (refillSessionInputs.Count == 0) return;

            bool waitForRefill = _config.WaitForChannelContentRefill;
            if (waitForRefill)
            {
                lock (refillState) refillState.DeferCompletion = true;
            }
            // The refill is not added to the task group: the complete message is already committed to the history, so
            // CancelGroup must not cancel the refill and desync the KV cache.
            try
            {
                _session.RunPrefillAsync(refillSessionInputs, responses =>
                {
                    if (!GetRefillTerminalStatus(responses, out var status)) return;
                    if (status is not null) System.Diagnostics.Trace.TraceWarning($"KV-cache refill after channel filtering failed: {status.Message}");
                    if (!waitForRefill) return;
                    StatusOr<JsonObject>? toDeliver = null;
                    lock (refillState)
                    {
                        if (refillState.HasRefillResult) return;
                        refillState.HasRefillResult = true;
                        refillState.RefillError = status;
                        if (refillState.DeferredEndOfTurn is { } deferred)
                        {
                            toDeliver = status is null ? deferred : status;
                            refillState.DeferredEndOfTurn = null;
                        }
                    }
                    if (toDeliver is { } delivered) userCallback(delivered);
                });
            }
            catch (LiteRtLmException e)
            {
                Exception? status = IsEmptyInputError(e) ? null : e;
                lock (refillState)
                {
                    refillState.DeferCompletion = false;
                    refillState.HasRefillResult = true;
                    refillState.RefillError = status;
                    if (status is not null) refillState.SuppressCompletion = true;
                }
                if (status is not null) userCallback(status);
            }
        }

        var internalCallback = new InternalCallback(_processor, processorArgs, Channels, WrappedUserCallback, RemoveTurnFromHistory,
            CompleteMessageCallback, openChannelName, _config.ReturnErrorOnMaxTokensReached, _config.StreamToolCalls,
            _config.StreamToolCallsChannelName);

        void RunDecode()
        {
            OnDecodeConfigForTesting?.Invoke(decodeConfig);
            TaskController decodeTaskController;
            try
            {
                decodeTaskController = _session.RunDecodeAsync(internalCallback.OnResponses, decodeConfig, cancellation);
            }
            catch (LiteRtLmException e)
            {
                // RunDecodeAsync failed to schedule the decode.
                internalCallback.OnResponses(e);
                return;
            }
            // The decode was scheduled: add its controller to the task group, if any, so that it can be cancelled.
            AddTaskController(taskGroupId, decodeTaskController);
        }

        if (sessionInputs.Count == 0)
        {
            RunDecode();
            return;
        }

        var prefillTaskController = _session.RunPrefillAsync(sessionInputs, responses =>
        {
            // Errors caused by an empty input are ignored: the input then only triggers the decode.
            bool isEmptyInputError = !responses.Ok && IsEmptyInputError(responses.Error);
            if (IsContextWindowFull(responses))
            {
                // The input was not prefilled, so it is not part of the conversation.
                RemoveTurnFromHistory();
                internalCallback.OnResponses(ContextWindowFullError(responses));
            }
            else if (!responses.Ok && !isEmptyInputError)
            {
                // The prefill failed with an unexpected error: the decode does not run.
                internalCallback.OnResponses(responses);
            }
            else if (responses.Ok && TaskStates.IsTaskEndState(responses.Value.TaskState) && responses.Value.TaskState != TaskState.Done)
            {
                if (responses.Value.TaskState == TaskState.DependentTaskFailed) RemoveTurnFromHistory();
                internalCallback.OnResponses(responses);
            }
            else if (isEmptyInputError || (responses.Ok && responses.Value.TaskState == TaskState.Done))
            {
                // The prefill was skipped (empty input) or is done: the decode starts.
                if (_config.ResolvedFilterChannelContentFromKvCache && Channels.Count > 0 && openChannelName is null)
                {
                    try
                    {
                        SaveCheckpoint();
                    }
                    catch (LiteRtLmException e)
                    {
                        internalCallback.OnResponses(e);
                        return;
                    }
                    lock (_historyLock)
                    {
                        _checkpointMessageIndex = _history.Count;
                        _checkpointAfterUserPrefill = true;
                    }
                }
                RunDecode();
            }
        }, cancellation);
        AddTaskController(taskGroupId, prefillTaskController);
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

    /// <summary>Port of <c>GetRefillTerminalStatus</c>: classifies a response of the refill after channel filtering:
    /// false for non-terminal states; true at the end, with <paramref name="status"/> null when it is done (or its empty
    /// input was ignored), else its error or cancellation.</summary>
    private static bool GetRefillTerminalStatus(StatusOr<Responses> responses, out Exception? status)
    {
        status = null;
        if (IsContextWindowFull(responses))
        {
            status = ContextWindowFullError(responses);
            return true;
        }
        if (!responses.Ok)
        {
            if (!IsEmptyInputError(responses.Error)) status = responses.Error;
            return true;
        }
        var state = responses.Value.TaskState;
        if (!TaskStates.IsTaskEndState(state)) return false;
        if (state == TaskState.Done) return true;
        status = state is TaskState.Cancelled or TaskState.DependentTaskCancelled
            ? new LiteRtLmException(StatusCode.Cancelled, "KV-cache refill cancelled")
            : LiteRtLmException.Internal($"KV-cache refill failed with task state: {state}");
        return true;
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
        lock (_historyLock)
        {
            ValidateVisualTokenBudgetForEngine(args);
            if (messages.Count == 0) return 0;
            var dryRun = _processor.WithDryRun(args.Args ?? new DataProcessorArguments());
            bool includePreface = _history.Count == 0 && !_config.PrefillPrefaceOnInit;
            string text = GetPrefillTextForMessages(_history, [.. messages], args, includePreface);
            var inputs = _processor.ToInputDataVector(text, BuildMessagesForConversion(_preface, messages, includePreface), dryRun);
            return SessionUtils.CalculateInputDataTokens(inputs, _engine);
        }
    }
}
