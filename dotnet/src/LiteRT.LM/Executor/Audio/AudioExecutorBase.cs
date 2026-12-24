// Port of runtime/executor/audio/audio_executor_base.h: the interface of the audio executors (the engines take it, so
// that tests can substitute fakes).
// Port note: statuses are exceptions; run options are not ported. The contexts are AudioStreamingContexts (upstream's
// AudioContext).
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

    /// <summary>Port of <c>CreateNewContext</c>.</summary>
    public virtual AudioStreamingContext CreateNewContext() => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Port of <c>CloneContext()</c>.</summary>
    public virtual AudioStreamingContext CloneContext() => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Port of <c>RestoreContext</c>.</summary>
    public virtual void RestoreContext(AudioStreamingContext audioContext) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Port of <c>GetAudioExecutorProperties</c>.</summary>
    public virtual AudioExecutorProperties GetAudioExecutorProperties() => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Port of <c>LoadLoRA</c>: loads the LoRA of <paramref name="modelAssets"/> under <paramref name="loraId"/>.</summary>
    public virtual void LoadLoRA(uint loraId, ModelAssets modelAssets) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Port of <c>UseLoRA</c>: uses the LoRA of <paramref name="loraId"/> (null: no LoRA).</summary>
    public virtual void UseLoRA(uint? loraId) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Starts profiling the audio executor. Port note: upstream's default is Unimplemented, but the port's
    /// LiteRT audio executor does not profile; it reports empty stats, which the engines leave out.</summary>
    public virtual void StartProfiling() { }

    /// <summary>Stops profiling and returns the collected latency statistics.</summary>
    public virtual ExecutorStats StopProfiling() => new();

    public virtual void Dispose() => GC.SuppressFinalize(this);
}
