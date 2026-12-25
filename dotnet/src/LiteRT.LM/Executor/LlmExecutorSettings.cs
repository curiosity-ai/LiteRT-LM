// Port of the parts of runtime/executor/llm_executor_settings.{h,cc} and llm_executor_io_types.h that the CPU
// executor reads.
using Litert.Lm.Proto;

namespace LiteRT.LM.Executor;

/// <summary>Upstream <c>Backend</c>.</summary>
public enum Backend { Unspecified, Cpu, Gpu, Npu }

/// <summary>Port of <c>AdvancedSettings</c> (the fields the CPU executor uses).</summary>
public sealed class AdvancedSettings
{
    public bool ClearKvCacheBeforePrefill { get; set; } = true;
    public bool ErrorOnInvalidSampledTokenId { get; set; }
    /// <summary>Diagnostic override of the adaptive speculative decoding policy configuration (null: the defaults).</summary>
    public MtpGatingConfig? MtpGatingConfig { get; set; }
    /// <summary>The prefill lengths the magic numbers of the prefill signatures are matched with
    /// (MagicNumberConfigsHelper), in ascending order.</summary>
    public SortedSet<int> PrefillBatchSizes { get; set; } = [];
    /// <summary>The target number of the decode batch size magic number.</summary>
    public int NumOutputCandidates { get; set; } = 1;
    /// <summary>Whether a max_num_tokens above the exported context magic number expands the context (the caller
    /// validates the model's position support).</summary>
    public bool AllowContextLengthExpansion { get; set; }
    /// <summary>Whether the LiteRT environment gets the magic number configs of the model (CreateEnvironment).</summary>
    public bool ConfigureMagicNumbers { get; set; } = true;
    /// <summary>Whether the magic number configs are verified against the model's test_* signatures.</summary>
    public bool VerifyMagicNumbers { get; set; }
    /// <summary>Whether the executor enables per-op profiling (RuntimeOptions::SetEnableProfiling).</summary>
    public bool EnableProfiling { get; set; }
    /// <summary>Whether the executor disables delegate clustering (RuntimeOptions::SetDisableDelegateClustering).</summary>
    public bool DisableDelegateClustering { get; set; }
}

/// <summary>Port of <c>LlmExecutorSettings</c>.</summary>
public sealed class LlmExecutorSettings
{
    public Backend Backend { get; set; } = Backend.Cpu;
    /// <summary>The context size: 0 means the model's own limit.</summary>
    public int MaxNumTokens { get; set; }
    /// <summary>CPU threads (upstream <c>CpuConfig::number_of_threads</c>); -1 lets the runtime choose.</summary>
    public int NumThreads { get; set; } = -1;
    /// <summary>The token prefill pads with (upstream <c>GetPadTokenId</c>; -1 pads with 0).</summary>
    public int PadTokenId { get; set; } = -1;
    /// <summary>Upstream <c>CpuConfig::kv_increment_size</c>: the entries a decode adds to a full dynamic KV cache (the
    /// dynamic-shape executor).</summary>
    public int KvIncrementSize { get; set; } = 16;
    /// <summary>Upstream <c>CpuConfig::prefill_chunk_size</c>: the longest prefill run of the dynamic-shape executor;
    /// 0 or less prefills in one run.</summary>
    public int PrefillChunkSize { get; set; } = -1;
    public IReadOnlyCollection<string> SelectedSignatures { get; set; } = [];
    /// <summary>
    /// Port option: run the C# LiteRT kernels in exact mode (TFLite's builtin kernels, bit for bit) instead of the
    /// default, which reproduces XNNPACK, the kernels LiteRT-LM's CPU engine runs (dynamically quantized fully
    /// connected layers, fp32 requantization). Null keeps the process default.
    /// </summary>
    public bool? ExactRequantization { get; set; }
    public AdvancedSettings? AdvancedSettings { get; set; }
    /// <summary>The engine's default speculative decoding (MTP) configuration.</summary>
    public SpeculativeDecodingConfig SpeculativeDecodingConfig { get; set; } = new();
    /// <summary>Port of <c>GetLoraRank</c> / <c>SetLoraRank</c>: the LoRA rank, 0 when LoRA is disabled (the default).
    /// Upstream's GPU backends size their LoRA inputs with it; the CPU executor takes the rank from the model's LoRA
    /// inputs.</summary>
    public uint LoraRank { get; set; }

    /// <summary>Port of <c>GetEffectiveSpeculativeDecodingMode</c>: the configured mode, otherwise Off. Port note: the
    /// deprecated <c>AdvancedSettings::enable_speculative_decoding</c> is not ported.</summary>
    public SpeculativeDecodingMode EffectiveSpeculativeDecodingMode => SpeculativeDecodingConfig.Mode ?? SpeculativeDecodingMode.Off;

    /// <summary>A copy of these settings (upstream copies the settings object); the members are shared.</summary>
    public LlmExecutorSettings Clone() => (LlmExecutorSettings)MemberwiseClone();
}

/// <summary>Port of <c>DraftVerificationResult</c>: the new context tokens (the accepted prefix of the draft, then the
/// token decoded after it, if any; the last is the new pending token) and how many come from the draft.</summary>
public sealed record DraftVerificationResult(List<int> Tokens, int NumAccepted);

/// <summary>Port of <c>RuntimeConfig</c>.</summary>
public sealed class RuntimeConfig
{
    public SamplerParameters? SamplerParams { get; set; }
    /// <summary>The number of output heads (always 1 for now).</summary>
    public int? OutputHeads { get; set; }
    /// <summary>The number of tokens per decode function call.</summary>
    public int? TokensPerDecode { get; set; }
}

/// <summary>Port of <c>MropePosition</c>: a 3D (T, H, W) multimodal RoPE position.</summary>
public readonly record struct MropePosition(int T, int H, int W);

/// <summary>Port of <c>RuntimeState</c>.</summary>
public sealed class RuntimeState
{
    /// <summary>The step of the next token: the processed tokens and the pending one.</summary>
    public int CurrentStep { get; set; }
    public bool RanDecode { get; set; }
    /// <summary>mrope_position_delta: logical RoPE position minus physical step (models with mrope_pos).</summary>
    public int MropePositionDelta { get; set; }
    /// <summary>mrope_delta_after_step: the delta after each physical step, to restore it on rollback.</summary>
    public List<int> MropeDeltaAfterStep { get; set; } = [];
    /// <summary>mrope_pos_history: the 3D position of each physical step, to restore the pending position on rollback.</summary>
    public List<MropePosition> MropePosHistory { get; set; } = [];
    /// <summary>pending_mrope_pos: the 3D position of the pending input token.</summary>
    public MropePosition? PendingMropePos { get; set; }

    /// <summary>A copy of this runtime state.</summary>
    public RuntimeState Clone()
    {
        var copy = new RuntimeState { CurrentStep = CurrentStep, RanDecode = RanDecode };
        copy.CopyMropeFrom(this);
        return copy;
    }

    /// <summary>Takes every field of <paramref name="other"/> (llm_context_->runtime_state() = runtime_state).</summary>
    internal void CopyFrom(RuntimeState other)
    {
        CurrentStep = other.CurrentStep;
        RanDecode = other.RanDecode;
        CopyMropeFrom(other);
    }

    /// <summary>A copy of the mRoPE fields of <paramref name="other"/>.</summary>
    internal void CopyMropeFrom(RuntimeState other)
    {
        MropePositionDelta = other.MropePositionDelta;
        MropeDeltaAfterStep = [.. other.MropeDeltaAfterStep];
        MropePosHistory = [.. other.MropePosHistory];
        PendingMropePos = other.PendingMropePos;
    }

    internal void ClearMrope()
    {
        MropePositionDelta = 0;
        MropeDeltaAfterStep.Clear();
        MropePosHistory.Clear();
        PendingMropePos = null;
    }
}
