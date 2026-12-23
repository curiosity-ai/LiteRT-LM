// Port of runtime/framework/resource_management/context_handler/context_handler.{h,cc} (ContextHandler::
// SharedProcessedContext), of the LockedLlmExecutor and SaveProcessedContextAndSeparateLoadedHandler of
// runtime/framework/resource_management/resource_manager.cc, and of RemoveMatchingTokens
// (runtime/framework/resource_management/utils/resource_manager_utils.cc).
//
// A session is its own context handler (Session.Shared, Session.SavedConfig / SavedState). A clone shares its source's
// processed context (the processed tokens and the KV cache); each keeps its own runtime config and state (the step).
// Switching between sessions that share a processed context only swaps the runtime config and state; a prefill that
// finds processed tokens past the session's step reuses the ones that match its input, and a session that is not the
// longest of those sharing the context, or that rewinds, resets or restores, separates from the others first.
using LiteRT.LM.Executor;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>ContextHandler::SharedProcessedContext</c>: the processed context of the sessions that share it,
/// while none of them is loaded in the executor (null while one is: the executor holds it).</summary>
internal sealed class SharedProcessedContext(LlmLiteRtCompiledModelExecutor.ProcessedContext? processedContext)
{
    // handlers_: a chain of sessions that share this context, where handlers[i] is copied from handlers[i-1].
    private readonly List<Session> _handlers = [];
    private LlmLiteRtCompiledModelExecutor.ProcessedContext? _processedContext = processedContext;

    public void AddHandler(Session handler)
    {
        lock (_handlers) _handlers.Add(handler);
    }

    public void RemoveHandler(Session handler)
    {
        lock (_handlers) _handlers.RemoveAll(h => ReferenceEquals(h, handler));
    }

    public int NumHandlers
    {
        get
        {
            lock (_handlers) return _handlers.Count;
        }
    }

    public bool HasMultipleHandlers => NumHandlers > 1;

    /// <summary>Port of <c>LongestHandlerTimeStep</c>: the largest step of the sessions sharing this context (the
    /// executor's for the loaded one).</summary>
    public int LongestHandlerTimeStep(LlmLiteRtCompiledModelExecutor executor)
    {
        lock (_handlers)
        {
            int maxTokens = 0;
            foreach (var handler in _handlers)
            {
                // A handler without a runtime state is the one the executor is using.
                int currentStep = handler.SavedState is null ? executor.CurrentStep : handler.SavedState.CurrentStep;
                maxTokens = Math.Max(maxTokens, currentStep);
            }
            return maxTokens;
        }
    }

    public bool HasProcessedContext => _processedContext is not null;

    public void SetProcessedContext(LlmLiteRtCompiledModelExecutor.ProcessedContext processedContext)
    {
        if (HasProcessedContext) throw LiteRtLmException.Internal("The processed context is already set.");
        _processedContext = processedContext;
    }

    /// <summary>Takes the processed context (it is no longer held here).</summary>
    public LlmLiteRtCompiledModelExecutor.ProcessedContext? RetrieveProcessedContext()
    {
        var context = _processedContext;
        _processedContext = null;
        return context;
    }
}

/// <summary>Port of <c>LockedLlmExecutor</c>: the executor as the session that the engine loaded uses it.</summary>
internal sealed class LockedLlmExecutor(LlmLiteRtCompiledModelExecutor executor, Session currentHandler)
{
    public LlmLiteRtCompiledModelExecutor Executor => executor;
    public int CurrentStep => executor.CurrentStep;
    public int VocabSize => executor.VocabSize;
    public bool SupportsDraftVerification => executor.SupportsDraftVerification;
    public LlmExecutorSettings Settings => executor.Settings;
    public ExecutorStats? GetExecutorStats() => executor.GetExecutorStats();
    public void ResetExecutorStats() => executor.ResetExecutorStats();

    /// <summary>Port of <c>LockedLlmExecutor::Prefill</c>: the input tokens that match the processed tokens past the
    /// step are skipped (their KV entries are already there).</summary>
    public void Prefill(ExecutorInputs inputs)
    {
        if (inputs.TokenIds.Length == 0) return;
        int currentStep = executor.CurrentStep;
        var processedTokens = executor.ProcessedTokens;
        // At the step right after the last processed token there is nothing to reuse.
        if (processedTokens.TokenCount == currentStep)
        {
            executor.Prefill(inputs);
            return;
        }
        var inputIds = new List<int>(inputs.TokenIds);
        RemoveMatchingTokens(processedTokens.GetCopyOfTokens()[0], inputIds, ref currentStep);
        // All the tokens were processed before: only the step moves.
        if (inputIds.Count == 0)
        {
            executor.SetCurrentStep(currentStep);
            return;
        }
        // Port note: upstream duplicates the vision / audio data; the executor only reads them, so they are shared.
        var newInputs = new ExecutorInputs([.. inputIds], inputs.VisionData, inputs.AudioData);
        if (processedTokens.TokenCount == currentStep)
        {
            executor.SetCurrentStep(currentStep);
            executor.Prefill(newInputs);
            return;
        }
        // Part of the processed tokens does not match the input. Unless this session is the longest of those sharing
        // the processed context, the others keep it and this one goes on with its own copy.
        int largestTimeStep = currentHandler.Shared.LongestHandlerTimeStep(executor);
        if (largestTimeStep != currentStep) SaveProcessedContextAndSeparateLoadedHandler(currentHandler, executor);
        executor.SetCurrentStep(currentStep);
        executor.Prefill(newInputs);
    }

    public int[][] Decode(Components.RandomState? randomState, Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder,
        SpeculativeDecodingConfig? speculativeDecodingConfig)
    {
        MaybeTruncateProcessedTokens();
        return executor.Decode(randomState, constrainedDecoder, speculativeDecodingConfig);
    }

    public TensorBuffer DecodeLogits(ReadOnlySpan<int> inputTokenIds)
    {
        MaybeTruncateProcessedTokens();
        return executor.DecodeLogits(inputTokenIds);
    }

    public DraftVerificationResult VerifyDraft(ReadOnlySpan<int> draftTokenIds, Components.RandomState? randomState,
        Components.ConstrainedDecoding.ConstrainedDecoder? constrainedDecoder, SpeculativeDecodingConfig? speculativeDecodingConfig,
        CancellationToken cancellation)
    {
        MaybeTruncateProcessedTokens();
        return executor.VerifyDraft(draftTokenIds, randomState, constrainedDecoder, speculativeDecodingConfig, cancellation);
    }

    /// <summary>Port of <c>LockedLlmExecutor::SetCurrentStep</c>: a rewind diverges from a shared context, so the session
    /// gets its own copy first.</summary>
    public void SetCurrentStep(int newStep)
    {
        if (newStep < executor.CurrentStep) CopyContextIfShared();
        executor.SetCurrentStep(newStep);
    }

    /// <summary>Port of <c>LockedLlmExecutor::RestoreContext(ProcessedContext)</c>.</summary>
    public void RestoreContext(LlmLiteRtCompiledModelExecutor.SavedContext context)
    {
        CopyContextIfShared();
        executor.RestoreContext(context);
    }

    public LlmLiteRtCompiledModelExecutor.SavedContext SaveContext() => executor.SaveContext();

    /// <summary>Port of <c>LockedLlmExecutor::Reset</c>.</summary>
    public void Reset()
    {
        CopyContextIfShared();
        executor.Reset();
    }

    /// <summary>Port of <c>MaybeTruncateProcessedTokens</c>: before a decode over processed tokens past the step, a
    /// session that is not the longest separates from the others sharing the context.</summary>
    private void MaybeTruncateProcessedTokens()
    {
        int currentStep = executor.CurrentStep;
        if (executor.ProcessedTokens.TokenCount == currentStep) return;
        int largestTimeStep = currentHandler.Shared.LongestHandlerTimeStep(executor);
        if (largestTimeStep != currentStep) SaveProcessedContextAndSeparateLoadedHandler(currentHandler, executor);
        executor.SetCurrentStep(currentStep);
    }

    /// <summary>Port of <c>CopyContextIfShared</c>: sessions that share a context never change it for each other.</summary>
    private void CopyContextIfShared()
    {
        if (!currentHandler.Shared.HasMultipleHandlers) return;
        SaveProcessedContextAndSeparateLoadedHandler(currentHandler, executor);
    }

    /// <summary>Port of <c>SaveProcessedContextAndSeparateLoadedHandler</c>: the executor's processed context goes to the
    /// sessions that shared it with <paramref name="contextHandler"/>, which gets a context of its own (the one loaded in
    /// the executor).</summary>
    internal static void SaveProcessedContextAndSeparateLoadedHandler(Session contextHandler, LlmLiteRtCompiledModelExecutor executor)
    {
        if (contextHandler.SavedConfig is not null || contextHandler.SavedState is not null || contextHandler.Shared.HasProcessedContext)
            throw LiteRtLmException.Internal("The context_handler should not own any RuntimeState, RuntimeConfig and actual ProcessedContext " +
                                             "within it, as they should all be owned by the llm_executor when calling " +
                                             "SaveProcessedContextAndSeparateLoadedHandler.");
        contextHandler.Shared.SetProcessedContext(executor.CloneProcessedContext());
        contextHandler.UpdateSharedProcessedContext(new SharedProcessedContext(null));
    }

    /// <summary>Port of <c>RemoveMatchingTokens</c>: drops the input tokens that match the processed tokens from
    /// <paramref name="timeStep"/> on (up to the first multimodal placeholder, which never matches) and moves the step
    /// past them.</summary>
    internal static void RemoveMatchingTokens(IReadOnlyList<int> processedTokens, List<int> inputIds, ref int timeStep)
    {
        if (timeStep < 0) throw LiteRtLmException.Internal("Time step is negative.");
        if (processedTokens.Count < timeStep) throw LiteRtLmException.Internal("The processed tokens size is smaller than the time step.");
        int comparableLength = inputIds.Count;
        for (int i = 0; i < inputIds.Count; i++)
            if (inputIds[i] < 0)
            {
                comparableLength = i;
                break;
            }
        int comparisonLength = Math.Min(processedTokens.Count - timeStep, comparableLength);
        int matching = 0;
        while (matching < comparisonLength && inputIds[matching] == processedTokens[timeStep + matching]) matching++;
        inputIds.RemoveRange(0, matching);
        timeStep += matching;
    }
}
