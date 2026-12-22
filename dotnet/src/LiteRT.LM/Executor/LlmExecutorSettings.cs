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
    public IReadOnlyCollection<string> SelectedSignatures { get; set; } = [];
    /// <summary>
    /// Port option: run the C# LiteRT kernels in exact mode (TFLite's builtin kernels, bit for bit) instead of the
    /// default, which reproduces XNNPACK, the kernels LiteRT-LM's CPU engine runs (dynamically quantized fully
    /// connected layers, fp32 requantization). Null keeps the process default.
    /// </summary>
    public bool? ExactRequantization { get; set; }
    public AdvancedSettings? AdvancedSettings { get; set; }
}

/// <summary>Port of <c>RuntimeConfig</c>.</summary>
public sealed class RuntimeConfig
{
    public SamplerParameters? SamplerParams { get; set; }
    public int? OutputHeads { get; set; }
}

/// <summary>Port of <c>RuntimeState</c> (without the mRoPE fields).</summary>
public sealed class RuntimeState
{
    /// <summary>The step of the next token: the processed tokens and the pending one.</summary>
    public int CurrentStep { get; set; }
    public bool RanDecode { get; set; }
}
