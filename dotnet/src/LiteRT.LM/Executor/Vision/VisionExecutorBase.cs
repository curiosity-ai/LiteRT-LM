// Port of runtime/executor/vision/vision_executor_base.h: the interface of the vision executors (the engines take it,
// so that tests can substitute fakes).
// Port note: statuses are exceptions; profiling and run options are not ported (see VisionLiteRtCompiledModelExecutor).
namespace LiteRT.LM.Executor.Vision;

/// <summary>Port of <c>VisionExecutorBase</c>.</summary>
public abstract class VisionExecutorBase : IDisposable
{
    /// <summary>Encodes a preprocessed image tensor.</summary>
    public abstract ExecutorVisionData Encode(TensorBuffer inputImage, CancellationToken cancellation = default);

    /// <summary>Encodes named preprocessed image tensors (e.g. patches and their positions).</summary>
    public virtual ExecutorVisionData Encode(IReadOnlyDictionary<string, TensorBuffer> inputMaps, CancellationToken cancellation = default) =>
        throw LiteRtLmException.Unimplemented("Encode with input maps is not implemented.");

    /// <summary>The dimensions of the encoder input.</summary>
    public virtual IReadOnlyList<int> GetExpectedInputDimension() =>
        throw LiteRtLmException.Unimplemented("GetExpectedInputDimension is not implemented.");

    /// <summary>Starts profiling the vision executor. Port note: upstream's default is Unimplemented, but the port's
    /// LiteRT vision executor does not profile; it reports empty stats, which the engines leave out.</summary>
    public virtual void StartProfiling() { }

    /// <summary>Stops profiling and returns the collected latency statistics.</summary>
    public virtual ExecutorStats StopProfiling() => new();

    public virtual void Dispose() => GC.SuppressFinalize(this);
}
