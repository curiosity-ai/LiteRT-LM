// Port of support/preprocessor/by_pass_audio_preprocessor.h: an audio preprocessor that returns already preprocessed
// audio as is.
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>ByPassAudioPreprocessor.</summary>
public sealed class ByPassAudioPreprocessor : AudioPreprocessor
{
    /// <summary>Create (the config is ignored).</summary>
    public static ByPassAudioPreprocessor Create(AudioPreprocessorConfig config) => new();

    /// <summary>Preprocess: returns a preprocessed tensor input (sharing the buffer, like TensorBuffer::Duplicate);
    /// anything else is an error.</summary>
    public override InputAudio Preprocess(InputAudio inputAudio)
    {
        if (inputAudio.IsTensorBuffer) return new InputAudio(inputAudio.GetPreprocessedAudioTensor());
        throw LiteRtLmException.InvalidArgument("Input audio is not preprocessed.");
    }

    /// <summary>No-op for the bypass preprocessor.</summary>
    public override void Reset()
    {
    }
}
