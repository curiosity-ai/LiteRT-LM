// Port of runtime/executor/embedding/embedding_executor_settings.{h,cc} and
// runtime/executor/embedding/embedding_executor_base.h: the settings of the embedding executor and its interface.
// Port notes: of ExecutorSettingsBase, the settings keep the model assets, backend, activation data type and cache
// directory; the NPU options and the scoped weight / program cache files are not ported (the C# LiteRT runtime has no
// XNNPACK weight cache nor NPU). Statuses are exceptions.
namespace LiteRT.LM.Executor.Embedding;

/// <summary>Port of <c>EmbeddingExecutorSettings</c>.</summary>
public sealed class EmbeddingExecutorSettings : IExecutorSettingsBase
{
    /// <summary>Port of <c>kEncoderName</c> (<c>GetCacheModelName(CacheModel::kTextEncoder)</c>).</summary>
    public const string EncoderName = ".text_encoder";

    public EmbeddingExecutorSettings(ModelAssets modelAssets) => ModelAssets = modelAssets;

    /// <summary>Port of <c>CreateDefault</c>.</summary>
    public static EmbeddingExecutorSettings CreateDefault(ModelAssets modelAssets, Backend backend) =>
        new(modelAssets) { Backend = backend };

    /// <summary>Port of <c>GetModelAssets</c>.</summary>
    public ModelAssets ModelAssets { get; }

    /// <summary>Port of <c>GetBackend</c> / <c>SetBackend</c>.</summary>
    public Backend Backend { get; set; } = Backend.Cpu;

    /// <summary>Port of <c>GetNumThreads</c> / <c>SetNumThreads</c> (CPU).</summary>
    public int NumThreads { get; set; } = 4;

    /// <summary>Port of <c>GetActivationDataType</c> / <c>SetActivationDataType</c>.</summary>
    public ActivationDataType? ActivationDataType { get; set; }

    /// <summary>Port of <c>GetEnableMixedPrecision</c> / <c>SetEnableMixedPrecision</c>.</summary>
    public bool EnableMixedPrecision { get; set; }

    /// <summary>Port of <c>GetCacheDir</c> / <c>SetCacheDir</c>.</summary>
    public string CacheDir { get; set; } = "";

    /// <summary>Port of <c>GetSelectedSignatures</c> / <c>SetSelectedSignatures</c>: the text encoder signatures to
    /// load (all when empty).</summary>
    public IReadOnlyList<string> SelectedSignatures { get; set; } = [];

    /// <summary>Port option: the C# LiteRT kernels' exact mode (see <see cref="LlmExecutorSettings.ExactRequantization"/>).</summary>
    public bool? ExactRequantization { get; set; }

    /// <summary>Port of <c>fp16_fp32_accum_</c> (set by ApplyActivationPreference).</summary>
    public bool Fp16Fp32Accum { get; set; }

    /// <summary>Port of <c>operator&lt;&lt;</c>.</summary>
    public override string ToString() => $"backend: {ExecutorSettingsUtil.GetBackendString(Backend)}\n";
}

/// <summary>Port of <c>InputOverflowStrategy</c>.</summary>
public enum InputOverflowStrategy
{
    /// <summary>Chunks the input, embeds each chunk and returns the mean embedding.</summary>
    ChunkAndAverage = 0,
    /// <summary>Truncates the input to the longest signature length.</summary>
    Truncate,
    /// <summary>Fails when the input exceeds the longest signature length.</summary>
    Error,
}

/// <summary>Port of <c>ComputeEmbeddingOptions</c>.</summary>
public sealed record ComputeEmbeddingOptions
{
    public InputOverflowStrategy InputOverflowStrategy { get; init; } = InputOverflowStrategy.Error;

    /// <summary>With <see cref="InputOverflowStrategy.Truncate"/>, the EOS token ids kept at the end of the truncated
    /// input.</summary>
    public IReadOnlyList<int> EosTokenIds { get; init; } = [];
}

/// <summary>Port of <c>EmbeddingOutput</c>.</summary>
public sealed class EmbeddingOutput
{
    public float[] Embedding { get; set; } = [];
    public int InputLength { get; set; }
    public int? TruncatedLength { get; set; }
    public int NumChunks { get; set; } = 1;
}

/// <summary>Port of <c>EmbeddingExecutorBase</c>.</summary>
public abstract class EmbeddingExecutorBase : IDisposable
{
    /// <summary>ComputeEmbedding with the default options.</summary>
    public EmbeddingOutput ComputeEmbedding(ExecutorInputs inputs) => ComputeEmbedding(inputs, new ComputeEmbeddingOptions());

    public abstract EmbeddingOutput ComputeEmbedding(ExecutorInputs inputs, ComputeEmbeddingOptions options);

    /// <summary>ComputeEmbeddingBatch with the default options.</summary>
    public IReadOnlyList<EmbeddingOutput> ComputeEmbeddingBatch(IReadOnlyList<ExecutorInputs> batchInputs) =>
        ComputeEmbeddingBatch(batchInputs, new ComputeEmbeddingOptions());

    public abstract IReadOnlyList<EmbeddingOutput> ComputeEmbeddingBatch(IReadOnlyList<ExecutorInputs> batchInputs, ComputeEmbeddingOptions options);

    public abstract string ExecutorBackendName { get; }

    /// <summary>The expected input dimension of the text encoder model.</summary>
    public abstract IReadOnlyList<int> GetExpectedInputDimension();

    /// <summary>The embedding dimension output by the text encoder model.</summary>
    public abstract int GetEmbeddingDimension();

    /// <summary>The LiteRT environment of the executor.</summary>
    public abstract LiteRT.Environment? GetEnvironment();

    public virtual void StartProfiling() =>
        throw LiteRtLmException.Unimplemented($"StartProfiling not implemented for backend: {ExecutorBackendName}");

    public virtual ExecutorStats StopProfiling() =>
        throw LiteRtLmException.Unimplemented($"StopProfiling not implemented for backend: {ExecutorBackendName}");

    /// <summary>Port of <c>SetRunOptions</c>: the factory of the LiteRT options of every model run (null reverts to the
    /// compile-time options).</summary>
    public virtual void SetRunOptions(Func<LiteRT.Options?>? runOptionsFactory) =>
        throw LiteRtLmException.Unimplemented($"SetRunOptions not implemented for backend: {ExecutorBackendName}");

    protected virtual void Dispose(bool disposing) { }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}
