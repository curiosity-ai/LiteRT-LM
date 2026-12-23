// Port of runtime/executor/audio/audio_executor_base.h: the interface of the audio executors (the engines take it, so
// that tests can substitute fakes).
// Port note: statuses are exceptions; contexts, LoRA, profiling and run options stay on AudioLiteRtCompiledModelExecutor.
namespace LiteRT.LM.Executor.Audio;

/// <summary>Port of <c>AudioExecutorBase</c>.</summary>
public abstract class AudioExecutorBase : IDisposable
{
    /// <summary>Encodes a spectrogram.</summary>
    public abstract ExecutorAudioData Encode(TensorBuffer spectrogram);

    /// <summary>Encodes a spectrogram with its mask.</summary>
    public virtual ExecutorAudioData Encode(TensorBuffer spectrogram, TensorBuffer mask) =>
        throw LiteRtLmException.Unimplemented("Encode with a mask is not implemented.");

    /// <summary>Resets the state of a streaming encoder.</summary>
    public virtual void Reset() { }

    /// <summary>Encodes the audio a streaming encoder still buffers (nothing for a non-streaming encoder).</summary>
    public virtual ExecutorAudioData Flush() => new();

    /// <summary>Starts profiling the audio executor. Port note: upstream's default is Unimplemented, but the port's
    /// LiteRT audio executor does not profile; it reports empty stats, which the engines leave out.</summary>
    public virtual void StartProfiling() { }

    /// <summary>Stops profiling and returns the collected latency statistics.</summary>
    public virtual ExecutorStats StopProfiling() => new();

    public virtual void Dispose() => GC.SuppressFinalize(this);
}
