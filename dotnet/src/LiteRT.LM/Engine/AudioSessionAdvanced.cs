// Port of runtime/core/audio_session_advanced.{h,cc} and the audio tasks of SerialExecutionManager (EncodeAudio,
// ResetAudio, FlushAudio): a session that encodes audio spectrograms with its own streaming encoder state, resets or
// flushes that state, and prefills encoded audio.
//
// Port notes: the port's sessions always belong to an engine, which has the LiteRT environment, so upstream's
// "LiteRT environment is not available" (NotFound) cases cannot occur. Tensor slicing creates managed host buffers.
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Executor.Audio;

namespace LiteRT.LM.Engine;

/// <summary>AudioSessionAdvanced: synchronous audio encoding, audio encoder state reset and audio frame flushing.</summary>
public sealed class AudioSessionAdvanced : Session
{
    internal AudioSessionAdvanced(Engine engine, SessionConfig config) : base(engine, config)
    {
    }

    private protected override Session CreateClone() => new AudioSessionAdvanced(Engine, Config);

    /// <summary>FromSession: the session as an AudioSessionAdvanced, if it is one.</summary>
    public static AudioSessionAdvanced FromSession(Session? session)
    {
        if (session is null) throw LiteRtLmException.InvalidArgument("Session cannot be null.");
        if (!session.Config.EnableAudioSessionAdvanced || session is not AudioSessionAdvanced audioSession)
            throw LiteRtLmException.InvalidArgument(
                "Session is not an AudioSessionAdvanced instance. Make sure EnableAudioSessionAdvanced is set in SessionConfig.");
        return audioSession;
    }

    /// <summary>Runs <paramref name="work"/> on the executor with this session loaded (serialized with the engine's
    /// other work and holding the executor lock).</summary>
    private T WithAudioExecutor<T>(Func<AudioLiteRtCompiledModelExecutor, T> work) => Engine.RunSerialized(() =>
    {
        lock (Engine.ExecutorLock)
        {
            Engine.EnsureActive(this);
            return work(Engine.AcquireAudioExecutor());
        }
    });

    /// <summary>EncodeAudio: encodes a spectrogram into audio soft tokens within this session's streaming context.</summary>
    // The audio context is not cloned back here: the audio executor keeps the live state of the loaded session.
    public ExecutorAudioData EncodeAudio(TensorBuffer spectrogramTensor) => WithAudioExecutor(audio => audio.Encode(spectrogramTensor));

    /// <summary>EncodeAudio of a sequence of spectrograms, in order.</summary>
    public List<ExecutorAudioData> EncodeAudio(IReadOnlyList<TensorBuffer> spectrogramTensors) => WithAudioExecutor(audio =>
    {
        var results = new List<ExecutorAudioData>(spectrogramTensors.Count);
        foreach (var tensor in spectrogramTensors) results.Add(audio.Encode(tensor));
        return results;
    });

    /// <summary>ResetAudio: resets the streaming audio encoder state of this session.</summary>
    public void ResetAudio() => WithAudioExecutor(audio =>
    {
        try
        {
            audio.Reset();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
        }
        return 0;
    });

    /// <summary>FlushAudio: encodes the audio frames the streaming encoder buffered for this session (none: 0 valid
    /// tokens).</summary>
    public ExecutorAudioData FlushAudio() => WithAudioExecutor(audio =>
    {
        try
        {
            return audio.Flush();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
            return new ExecutorAudioData { ValidTokens = 0 };
        }
    });

    /// <summary>RunPrefill(audio_data): prefills the projected audio embeddings (or the unprojected ones when there are
    /// none), sliced to the valid tokens so that padded tokens do not leak into the prompt.</summary>
    public void RunPrefill(ExecutorAudioData audioData)
    {
        var tensor = audioData.ProjectedAudioEmbeddings ?? audioData.AudioEmbeddings
            ?? throw LiteRtLmException.InvalidArgument("ExecutorAudioData does not contain audio embeddings.");
        var sliced = SliceAudioEmbeddingTensor(tensor, audioData.ValidTokens);
        RunPrefill([new InputAudio(sliced, isEmbeddings: true)]);
    }

    /// <summary>ExtractAudioEmbeddings: the unprojected audio embeddings sliced to the valid tokens.</summary>
    public TensorBuffer ExtractAudioEmbeddings(ExecutorAudioData audioData)
    {
        var tensor = audioData.AudioEmbeddings
            ?? throw LiteRtLmException.InvalidArgument("ExecutorAudioData does not contain unprojected audio embeddings.");
        return SliceAudioEmbeddingTensor(tensor, audioData.ValidTokens);
    }

    /// <summary>GetAudioSequenceDimensionIndex: width (2) of a 5D BHWDC tensor, otherwise the penultimate dimension.</summary>
    private static int GetAudioSequenceDimensionIndex(ReadOnlySpan<int> dims)
    {
        if (dims.Length == 5) return 2;
        if (dims.Length >= 2) return dims.Length - 2;
        throw LiteRtLmException.InvalidArgument($"Unsupported audio embeddings tensor dimensions rank: {dims.Length}. Expected rank >= 2.");
    }

    /// <summary>SliceAudioEmbeddingTensor: the tensor sliced along its sequence dimension to valid_tokens; the same
    /// tensor when valid_tokens is -1 or already the sequence length.</summary>
    internal static TensorBuffer SliceAudioEmbeddingTensor(TensorBuffer source, int validTokens)
    {
        var type = source.TensorType;
        var dims = type.Layout.Dimensions;
        int seqDimIdx = GetAudioSequenceDimensionIndex(dims);
        for (int i = 0; i < seqDimIdx; i++)
            if (dims[i] != 1)
                throw LiteRtLmException.InvalidArgument($"Audio embedding slicing requires unit batch/leading dimensions, got dim {i} = {dims[i]}");
        if (validTokens == -1 || dims[seqDimIdx] == validTokens) return source;
        if (validTokens <= 0 || validTokens > dims[seqDimIdx])
            throw LiteRtLmException.InvalidArgument($"Invalid valid_tokens ({validTokens}) for sequence dimension length ({dims[seqDimIdx]}).");
        var slicedDims = dims.ToArray();
        slicedDims[seqDimIdx] = validTokens;
        var slicedType = new RankedTensorType(type.ElementType, new Layout(slicedDims));
        var sliced = TensorBuffer.CreateManaged(slicedType);
        int bytes = (int)sliced.PackedSize;
        // The leading dimensions are 1, so the first `bytes` bytes are the valid rows.
        source.AsBytes()[..bytes].CopyTo(sliced.AsBytes());
        return sliced;
    }
}
