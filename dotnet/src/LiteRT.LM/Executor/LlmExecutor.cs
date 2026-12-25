// Port of runtime/executor/llm_executor_base.h (LlmExecutorBase, CheckSupportsDraftVerification) and of the executor
// call parameters of runtime/executor/llm_executor_io_types.h (ExecutorPrefillParams, ExecutorDecodeParams,
// LlmExecutorProperties).
//
// Port note: absl::Status results become exceptions; the virtual methods that upstream implements as
// UnimplementedError("<method> not implemented for backend: <name>") throw that error. The executor's contexts are
// opaque ExecutorProcessedContext objects (upstream's ProcessedContext): the processed context that SaveContext
// returns, and the one that context handlers share (CloneContext / RestoreContext(LlmContext), split into a processed
// context, a runtime config and a runtime state as the port's resource management keeps them). LoadLoRA / UseLoRA:
// port note, upstream's open-source LlmExecutorBase has no LoRA loading (it is internal-only there, like the audio
// executor's in AudioExecutorBase); the port adds them with the audio executor's defaults. Not ported:
// FillVisionEmbeddings, SetRunOptions, profiling and the cumulative stats (the compiled model executor exposes them
// itself).
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LlmExecutorProperties</c>.</summary>
public sealed record LlmExecutorProperties
{
    /// <summary>Whether <see cref="LlmExecutor.VerifyDraft"/> can verify a caller's draft.</summary>
    public bool SupportsDraftVerification { get; init; }
}

/// <summary>Port of <c>ExecutorPrefillParams</c> (llm_executor_io_types.{h,cc}).</summary>
public sealed class ExecutorPrefillParams
{
    /// <summary>The default parameters: current step -1, no wait, no cancel flag, no maximum prefill length.</summary>
    public ExecutorPrefillParams() { }

    /// <summary>The parameterized constructor (leaves <see cref="RandomState"/> null).</summary>
    public ExecutorPrefillParams(int currentStep, bool waitForCompletion, CancellationToken? cancelFlag, int? maxPrefillSequenceLength = null)
    {
        CurrentStep = currentStep;
        WaitForCompletion = waitForCompletion;
        CancelFlag = cancelFlag;
        MaxPrefillSequenceLength = maxPrefillSequenceLength;
    }

    /// <summary>The step to prefill at (GetCurrentStep / SetCurrentStep); -1 is the executor's current step.</summary>
    public int CurrentStep { get; set; } = -1;
    /// <summary>Whether the prefill must complete before the call returns (GetWaitForCompletion).</summary>
    public bool WaitForCompletion { get; set; }
    /// <summary>The flag that cancels the prefill remotely (GetCancelFlag / SetCancelFlag). Port note: upstream's
    /// <c>const std::atomic_bool*</c> becomes a cancellation token; null is nullptr.</summary>
    public CancellationToken? CancelFlag { get; set; }
    /// <summary>The longest prefill signature this call may use (SetMaxPrefillSequenceLength); null for any.</summary>
    public int? MaxPrefillSequenceLength { get; set; }
    /// <summary>The session's random state (GetRandomState).</summary>
    public RandomState? RandomState { get; set; }
    /// <summary>Optional monotonic counter incremented after each prefill chunk (GetProgressCounter /
    /// SetProgressCounter). Port note: upstream's <c>std::atomic&lt;uint64_t&gt;*</c> becomes a shared box, incremented
    /// atomically; copies of the parameters share it.</summary>
    public System.Runtime.CompilerServices.StrongBox<ulong>? ProgressCounter { get; set; }

    /// <summary>Port of <c>GetMaxPrefillSequenceLength</c>: NotFound when it is not set.</summary>
    public int GetMaxPrefillSequenceLength() => MaxPrefillSequenceLength
        ?? throw LiteRtLmException.NotFound("ExecutorPrefillParams::max_prefill_sequence_length_ is not set.");

    /// <summary>Port of <c>RecordProgress</c>: increments the progress counter, if any.</summary>
    public void RecordProgress()
    {
        if (ProgressCounter is { } counter) Interlocked.Increment(ref counter.Value);
    }

    /// <summary>A copy (upstream copies the parameters by value; the pointers stay shared).</summary>
    public ExecutorPrefillParams Copy() => (ExecutorPrefillParams)MemberwiseClone();

    /// <summary>Port of <c>operator&lt;&lt;(std::ostream&amp;, const ExecutorPrefillParams&amp;)</c>.</summary>
    public override string ToString() =>
        "ExecutorPrefillParams: {\n" +
        $"  CurrentStep: {CurrentStep}\n" +
        $"  WaitForCompletion: {(WaitForCompletion ? "true" : "false")}\n" +
        $"  CancelFlag: {(CancelFlag is { } c ? (c.IsCancellationRequested ? "true (atomic)" : "false (atomic)") : "nullptr")}\n" +
        $"  MaxPrefillSequenceLength: {(MaxPrefillSequenceLength is { } m ? m.ToString(System.Globalization.CultureInfo.InvariantCulture) : "nullopt")}\n" +
        "}";
}

/// <summary>Port of <c>ExecutorDecodeParams</c>.</summary>
public sealed class ExecutorDecodeParams
{
    /// <summary>Port of <c>operator&lt;&lt;(std::ostream&amp;, const ExecutorDecodeParams&amp;)</c>.</summary>
    public override string ToString() =>
        "ExecutorDecodeParams: {\n" +
        $"  ConstrainedDecoder: {(ConstrainedDecoder != null ? "set" : "not set")}\n" +
        $"  SpeculativeDecodingConfig: {SpeculativeDecodingConfig}\n" +
        "}";

    /// <summary>The constrained decoder whose masks the step applies (GetConstrainedDecoder); null for none.</summary>
    public ConstrainedDecoder? ConstrainedDecoder { get; set; }
    /// <summary>The session's random state, which sampling draws from (GetRandomState).</summary>
    public RandomState? RandomState { get; set; }
    /// <summary>The step's speculative decoding config (GetSpeculativeDecodingConfig).</summary>
    public SpeculativeDecodingConfig SpeculativeDecodingConfig { get; set; } = new();
    /// <summary>The cancellation of the decode (GetCancelled; upstream's std::atomic&lt;bool&gt;*).</summary>
    public CancellationToken Cancelled { get; set; }
    /// <summary>The most tokens the step may emit (GetMaxNumTokensToEmit); null when unbounded.</summary>
    public int? MaxNumTokensToEmit { get; set; }
}

/// <summary>An executor's processed context (upstream's opaque <c>ProcessedContext</c>), owned by the caller between
/// <see cref="LlmExecutor.SaveContext"/> / <see cref="LlmExecutor.CloneProcessedContext"/> and the restore.</summary>
public abstract class ExecutorProcessedContext;

/// <summary>Port of <c>LlmExecutorBase</c> (<c>LlmExecutor</c>): the interface of the LLM executors that the tasks,
/// sessions and resource management drive.</summary>
public abstract class LlmExecutor : IDisposable
{
    /// <summary>Port of <c>ExecutorBackendName</c>.</summary>
    public abstract string ExecutorBackendName { get; }

    private LiteRtLmException NotImplemented(string method) =>
        LiteRtLmException.Unimplemented($"{method} not implemented for backend: {ExecutorBackendName}");

    /// <summary>Port of <c>Prefill(inputs)</c>.</summary>
    public abstract void Prefill(ExecutorInputs inputs);

    /// <summary>Port of <c>Prefill(inputs, prefill_params)</c>.</summary>
    public virtual void Prefill(ExecutorInputs inputs, ExecutorPrefillParams prefillParams) => Prefill(inputs);

    /// <summary>Port of <c>Decode(decode_params)</c>: decodes one step and samples with the executor's sampler;
    /// returns the tokens per output candidate (several after a speculative round).</summary>
    public abstract int[][] Decode(ExecutorDecodeParams decodeParams);

    /// <summary>Port of <c>DecodeLogits(inputs)</c>: decodes the inputs' token ids and returns the logits
    /// ([batch, 1, vocab]).</summary>
    public abstract TensorBuffer DecodeLogits(ExecutorInputs inputs);

    /// <summary>Port of <c>GetLlmExecutorProperties</c>.</summary>
    public virtual LlmExecutorProperties GetLlmExecutorProperties() => new();

    /// <summary>Whether the executor can verify a caller's draft (GetLlmExecutorProperties().supports_draft_verification).</summary>
    public bool SupportsDraftVerification => GetLlmExecutorProperties().SupportsDraftVerification;

    /// <summary>Port of <c>VerifyDraft</c>: verifies <paramref name="draftTokenIds"/> after the pending token.</summary>
    public virtual DraftVerificationResult VerifyDraft(ReadOnlySpan<int> draftTokenIds, ExecutorDecodeParams decodeParams) =>
        throw NotImplemented("VerifyDraft");

    /// <summary>Port of <c>GetVocabSize</c>.</summary>
    public virtual int VocabSize => throw NotImplemented("GetVocabSize");

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public virtual int CurrentStep => throw NotImplemented("GetCurrentStep");

    /// <summary>Port of <c>SetCurrentStep</c>.</summary>
    public virtual void SetCurrentStep(int newStep) => throw NotImplemented("SetCurrentStep");

    /// <summary>Port of <c>GetExecutorSettings</c> / <c>GetMutableExecutorSettings</c>: the executor's settings (the
    /// instance itself).</summary>
    public virtual LlmExecutorSettings Settings => throw NotImplemented("GetExecutorSettings");

    /// <summary>Port of <c>UpdateExecutorSettings</c>.</summary>
    public virtual void UpdateExecutorSettings(LlmExecutorSettings executorSettings) { }

    /// <summary>Port of <c>GetRuntimeConfig</c>: a copy.</summary>
    public virtual RuntimeConfig GetRuntimeConfig() => throw NotImplemented("GetRuntimeConfig");

    /// <summary>Port of <c>UpdateRuntimeConfig</c>.</summary>
    public virtual void UpdateRuntimeConfig(RuntimeConfig runtimeConfig) => throw NotImplemented("UpdateRuntimeConfig");

    /// <summary>Port of <c>GetRuntimeState</c>: a copy.</summary>
    public virtual RuntimeState GetRuntimeState() => throw NotImplemented("GetRuntimeState");

    /// <summary>Port of <c>UpdateRuntimeState</c>.</summary>
    public virtual void UpdateRuntimeState(RuntimeState runtimeState) => throw NotImplemented("UpdateRuntimeState");

    /// <summary>Port of <c>GetProcessedTokens</c>.</summary>
    public virtual ProcessedTokens ProcessedTokens => throw NotImplemented("processed_tokens");

    /// <summary>Port of <c>Reset</c>.</summary>
    public virtual void Reset() => throw NotImplemented("Reset");

    /// <summary>The processed context of <c>CreateNewContext(lora_id, runtime_config)</c>: a fresh one, which uses the
    /// LoRA of <paramref name="loraId"/> (null: none).</summary>
    public virtual ExecutorProcessedContext CreateNewProcessedContext(uint? loraId) => throw NotImplemented("CreateNewContext");

    /// <summary>Loads the LoRA of <paramref name="modelAssets"/> under <paramref name="loraId"/> without using it (see the
    /// port note at the top of the file).</summary>
    public virtual void LoadLoRA(uint loraId, ModelAssets modelAssets) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Makes the current context use the LoRA of <paramref name="loraId"/> (null: no LoRA).</summary>
    public virtual void UseLoRA(uint? loraId) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>The processed context of <c>CloneContext</c>: a copy of the executor's.</summary>
    public virtual ExecutorProcessedContext CloneProcessedContext() => throw NotImplemented("GetContext");

    /// <summary>Port of <c>RestoreContext(LlmContext)</c> for an LlmContext made of a processed context (null: a fresh
    /// one), a runtime config and a runtime state.</summary>
    public virtual void RestoreContext(ExecutorProcessedContext? processedContext, RuntimeConfig runtimeConfig, RuntimeState runtimeState) =>
        throw NotImplemented("RestoreContext");

    /// <summary>Port of <c>SaveContext</c>.</summary>
    public virtual ExecutorProcessedContext SaveContext() => throw NotImplemented("SaveContext");

    /// <summary>Port of <c>RestoreContext(ProcessedContext)</c>.</summary>
    public virtual void RestoreContext(ExecutorProcessedContext processedContext) => throw NotImplemented("RestoreContext");

    /// <summary>Port of <c>GetExecutorStats</c>: null when the executor reports none.</summary>
    public virtual ExecutorStats? GetExecutorStats() => null;

    /// <summary>Port of <c>ResetExecutorStats</c>.</summary>
    public virtual void ResetExecutorStats() { }

    /// <summary>Port of <c>GetCumulativeExecutorStats</c>: the statistics accumulated since the executor was created
    /// (<see cref="ResetExecutorStats"/> doesn't clear them), so the difference of two snapshots is the work done between
    /// them; null when the executor reports none.</summary>
    public virtual ExecutorStats? GetCumulativeExecutorStats() => null;

    public virtual void Dispose() => GC.SuppressFinalize(this);

    /// <summary>Port of <c>CheckSupportsDraftVerification</c>.</summary>
    public static void CheckSupportsDraftVerification(LlmExecutor executor)
    {
        if (!executor.GetLlmExecutorProperties().SupportsDraftVerification)
            throw LiteRtLmException.FailedPrecondition($"Draft verification is not supported by backend: {executor.ExecutorBackendName}");
    }
}
