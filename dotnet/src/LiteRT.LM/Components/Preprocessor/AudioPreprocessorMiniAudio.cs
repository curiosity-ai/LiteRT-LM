// Port of support/preprocessor/audio_preprocessor_miniaudio.{h,cc} (AudioPreprocessorMiniAudio: decode with miniaudio,
// STFT with kissfft's real FFT, log-mel with MelFilterbank) and runtime/components/preprocessor/audio_preprocessor_miniaudio.h
// (its litert::lm alias). This is the audio preprocessor the runtime creates (Gemma3 / Gemma4 / generic data processors
// and the embedding engine).
//
// Port note: upstream logs warnings (ABSL_LOG) when fewer frames are read than the header promised and when the copy
// constructor fails to initialize the mel filterbank; the port has no logging. Like upstream's copy constructor, Clone()
// re-initializes an HTK mel filterbank even for Slaney configs.
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>AudioPreprocessorMiniAudio.</summary>
public sealed class AudioPreprocessorMiniAudio : AudioPreprocessor
{
    private AudioPreprocessorConfig _config;
    private MelFilterbank _melFilterbank;
    private List<float> _inputQueue = [];
    private int _samplesToNextStep;

    private AudioPreprocessorMiniAudio(AudioPreprocessorConfig config, MelFilterbank melFilterbank)
    {
        _config = config.Clone();
        _melFilterbank = melFilterbank;
        if (config.SemicausalPadding)
        {
            _samplesToNextStep = config.FrameLength - config.HopLength;
            AudioPreprocessorUtils.Resize(_inputQueue, config.HopLength);
        }
        else
        {
            _samplesToNextStep = config.FrameLength;
        }
    }

    /// <summary>Copy constructor (cloning the audio preprocessor).</summary>
    public AudioPreprocessorMiniAudio(AudioPreprocessorMiniAudio other)
    {
        _config = other._config.Clone();
        _melFilterbank = NewHtkFilterbank(other._config);
        _inputQueue = [.. other._inputQueue];
        _samplesToNextStep = other._samplesToNextStep;
    }

    /// <summary>Copy assignment.</summary>
    public void CopyFrom(AudioPreprocessorMiniAudio other)
    {
        _config = other._config.Clone();
        _melFilterbank = NewHtkFilterbank(other._config);
        _inputQueue = [.. other._inputQueue];
        _samplesToNextStep = other._samplesToNextStep;
    }

    private static MelFilterbank NewHtkFilterbank(AudioPreprocessorConfig config)
    {
        var filterbank = new MelFilterbank();
        try
        {
            filterbank.Initialize(config.FftBins, config.SampleRateHz, config.NumMelBins, config.MelLowHz, config.MelHighHz);
        }
        catch (LiteRtLmException)
        {
            // Upstream logs "Failed to initialize mel filterbank" and keeps the uninitialized filterbank.
        }
        return filterbank;
    }

    /// <summary>Create.</summary>
    public static AudioPreprocessorMiniAudio Create(AudioPreprocessorConfig config)
    {
        if (config.FrameLength <= 0) throw LiteRtLmException.InvalidArgument("Frame length must be positive.");
        var melFilterbank = new MelFilterbank();
        if (config.SlaneyMel)
        {
            melFilterbank.InitializeSlaney(config.FftBins, config.SampleRateHz, config.NumMelBins, config.MelLowHz, config.MelHighHz,
                config.PowerSpectrum);
        }
        else
        {
            if (config.PowerSpectrum) throw LiteRtLmException.InvalidArgument("Power spectrum is only supported with Slaney mel filterbanks.");
            melFilterbank.Initialize(config.FftBins, config.SampleRateHz, config.NumMelBins, config.MelLowHz, config.MelHighHz);
        }
        return new AudioPreprocessorMiniAudio(config, melFilterbank);
    }

    /// <summary>Reset.</summary>
    public override void Reset()
    {
        _inputQueue.Clear();
        if (_config.SemicausalPadding)
        {
            _samplesToNextStep = _config.FrameLength - _config.HopLength;
            AudioPreprocessorUtils.Resize(_inputQueue, _config.HopLength);
        }
        else
        {
            _samplesToNextStep = _config.FrameLength;
        }
    }

    /// <summary>GetDecodedFrameCount: the number of mono PCM frames audioBytes decodes to at sampleRateHz, reading only
    /// the header / stream metadata.</summary>
    internal static int GetDecodedFrameCount(byte[] audioBytes, int numChannels, int sampleRateHz)
    {
        if (numChannels != 1) throw LiteRtLmException.InvalidArgument("Only mono audio is supported.");
        MaResult decodeResult = MaDecoder.InitMemory(audioBytes, numChannels, sampleRateHz, out MaDecoder? decoder);
        if (decodeResult != MaResult.Success)
            throw LiteRtLmException.Internal($"Failed to initialize miniaudio decoder, error code: {(int)decodeResult}");
        MaResult getCountResult = decoder!.GetLengthInPcmFrames(out ulong frameCount);
        if (getCountResult == MaResult.Success && decoder.HasResampler)
        {
            if (decoder.Backend.GetLengthInPcmFrames(out ulong internalFrameCount) == MaResult.Success)
                frameCount = Math.Min(frameCount, decoder.GetExpectedOutputFrameCount(internalFrameCount));
        }
        if (getCountResult != MaResult.Success)
            throw LiteRtLmException.Internal($"Failed to get frame count, error code: {(int)getCountResult}");
        return (int)frameCount;
    }

    /// <summary>DecodeAudio: decodes raw audio bytes (WAV or FLAC, see MiniAudio.Decoder.cs) to mono PCM frames at
    /// sampleRateHz.</summary>
    public static float[] DecodeAudio(byte[] audioBytes, int numChannels, int sampleRateHz)
    {
        if (numChannels != 1) throw LiteRtLmException.InvalidArgument("Only mono audio is supported.");
        MaResult decodeResult = MaDecoder.InitMemory(audioBytes, numChannels, sampleRateHz, out MaDecoder? decoder);
        if (decodeResult != MaResult.Success)
            throw LiteRtLmException.Internal($"Failed to initialize miniaudio decoder, error code: {(int)decodeResult}");
        MaResult getCountResult = decoder!.GetLengthInPcmFrames(out ulong frameCount);
        if (getCountResult != MaResult.Success)
            throw LiteRtLmException.Internal($"Failed to get frame count, error code: {(int)getCountResult}");
        var pcmFrames = new float[frameCount];
        MaResult readFrameResult = decoder.ReadPcmFrames(pcmFrames, frameCount, out ulong framesRead);
        if (readFrameResult != MaResult.Success)
            throw LiteRtLmException.Internal($"Failed to read pcm frames, error code: {(int)readFrameResult}");
        if (framesRead != frameCount) Array.Resize(ref pcmFrames, (int)framesRead); // Upstream also logs a warning.
        return pcmFrames;
    }

    /// <summary>DecodeAudio into a vector (the out-parameter overload of upstream's signature).</summary>
    public static void DecodeAudio(byte[] audioBytes, int numChannels, int sampleRateHz, out float[] pcmFrames) =>
        pcmFrames = DecodeAudio(audioBytes, numChannels, sampleRateHz);

    /// <summary>PcmFramesToSpectrogram: power spectrogram of the windowed frames (kiss_fftr), appended to spectrograms.</summary>
    private void PcmFramesToSpectrogram(ReadOnlySpan<float> pcmFrames, List<float> spectrograms)
    {
        List<float[]> windowedSignals = AudioPreprocessorUtils.GetWindowedSignalsForFft(_config, pcmFrames, _inputQueue, ref _samplesToNextStep);
        var fft = new KissFftr(_config.FftLength, inverse: false);
        var tempOut = new KissFftCpx[_config.FftBins];
        int fftBins = _config.FftBins;
        foreach (float[] currentFrame in windowedSignals)
        {
            fft.Transform(currentFrame, tempOut);
            for (int j = 0; j < fftBins; ++j) spectrograms.Add(tempOut[j].R * tempOut[j].R + tempOut[j].I * tempOut[j].I);
        }
    }

    /// <summary>Exposes PcmFramesToSpectrogram for testing.</summary>
    internal void PcmFramesToSpectrogramForTesting(ReadOnlySpan<float> pcmFrames, List<float> spectrograms) =>
        PcmFramesToSpectrogram(pcmFrames, spectrograms);

    /// <summary>Preprocess: decode (raw bytes), STFT, log-mel; returns a [1, num_frames, num_mel_bins] tensor, or
    /// [1, num_frames, frame_length] frames when mel spectrogram extraction is skipped. Preprocessed tensors are returned
    /// as is.</summary>
    public override InputAudio Preprocess(InputAudio inputAudio)
    {
        if (inputAudio.IsTensorBuffer) return new InputAudio(inputAudio.GetPreprocessedAudioTensor());
        float[] pcmFrames;
        if (inputAudio.IsPcmFrames) pcmFrames = inputAudio.GetPcmFrames();
        else
        {
            try
            {
                pcmFrames = DecodeAudio(inputAudio.GetRawAudioBytes(), _config.NumChannels, _config.SampleRateHz);
            }
            catch (LiteRtLmException e) when (e.Code != StatusCode.Unknown)
            {
                // Port note: upstream calls DecodeAudio through LITERT_RETURN_IF_ERROR, whose litert::Error drops the
                // absl status code: the error surfaces as UNKNOWN, its message prefixed with the macro's source location
                // ("ERROR: [.../audio_preprocessor_miniaudio.cc:263]\n└ "), which the port leaves out.
                throw new LiteRtLmException(StatusCode.Unknown, e.Message);
            }
        }
        return AudioPreprocessorCommon.PreprocessPcm(_config, pcmFrames, _inputQueue, ref _samplesToNextStep, _melFilterbank,
            PcmFramesToSpectrogram);
    }

    /// <summary>GetPreprocessedAudioDimensions.</summary>
    public override int[] GetPreprocessedAudioDimensions(InputAudio inputAudio)
    {
        if (inputAudio.IsTensorBuffer) return [.. inputAudio.GetPreprocessedAudioTensor().TensorType.Layout.Dimensions];
        int numSamples = inputAudio.IsPcmFrames
            ? inputAudio.GetPcmFrames().Length
            : GetDecodedFrameCount(inputAudio.GetRawAudioBytes(), _config.NumChannels, _config.SampleRateHz);
        return AudioPreprocessorUtils.GetPreprocessedAudioDimensionsForNumSamples(_config, numSamples, _inputQueue.Count, _samplesToNextStep);
    }
}

/// <summary>The Preprocess() tail shared verbatim by AudioPreprocessorMiniAudio and AudioPreprocessorPffft.</summary>
internal static class AudioPreprocessorCommon
{
    internal delegate void SpectrogramFn(ReadOnlySpan<float> pcmFrames, List<float> spectrograms);

    public static InputAudio PreprocessPcm(AudioPreprocessorConfig config, float[] pcmFrames, List<float> inputQueue, ref int samplesToNextStep,
        MelFilterbank melFilterbank, SpectrogramFn pcmFramesToSpectrogram)
    {
        if (!config.SkipMelSpectrogramExtraction)
        {
            var spectrograms = new List<float>();
            pcmFramesToSpectrogram(pcmFrames, spectrograms);
            var logMelSpectrograms = new List<float>();
            AudioPreprocessorUtils.ToLogMelSpectrogram(config, melFilterbank, CollectionsMarshal.AsSpan(spectrograms), logMelSpectrograms);
            int numFrames = logMelSpectrograms.Count / config.NumMelBins;
            var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, numFrames, config.NumMelBins])));
            tensor.Write<float>(CollectionsMarshal.AsSpan(logMelSpectrograms));
            return new InputAudio(tensor);
        }
        else
        {
            List<float[]> windowedSignals = AudioPreprocessorUtils.GetFramedSegments(config, pcmFrames, inputQueue, ref samplesToNextStep);
            int numFrames = windowedSignals.Count;
            if (numFrames == 0) throw LiteRtLmException.FailedPrecondition("Not enough samples to form any frame.");
            var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, numFrames, config.FrameLength])));
            var flatFrames = new float[numFrames * config.FrameLength];
            for (int i = 0; i < numFrames; i++) windowedSignals[i].CopyTo(flatFrames, i * config.FrameLength);
            tensor.Write<float>(flatFrames);
            return new InputAudio(tensor);
        }
    }
}
