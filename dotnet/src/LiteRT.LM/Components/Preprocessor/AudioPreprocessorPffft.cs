// Port of support/preprocessor/audio_preprocessor_pffft.{h,cc} (AudioPreprocessorPffft: a dependency-light WAV parser,
// STFT with PFFFT's ordered real FFT, log-mel with MelFilterbank).
//
// Port note: upstream's copy constructor logs (ABSL_LOG) when the mel filterbank fails to initialize; the port has no
// logging. Like upstream's copy constructor, Clone() re-initializes an HTK mel filterbank even for Slaney configs.
using System.Buffers.Binary;
using System.Text;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>AudioPreprocessorPffft.</summary>
public sealed class AudioPreprocessorPffft : AudioPreprocessor
{
    // RIFF/WAVE header and chunk constants.
    private const string RiffChunkId = "RIFF";
    private const string WavFormatId = "WAVE";
    private const string FmtChunkId = "fmt ";
    private const string DataChunkId = "data";
    // A RIFF header consists of "RIFF" (4 bytes), 4-byte file size, and "WAVE" (4 bytes).
    private const int RiffHeaderSizeBytes = 4 + sizeof(uint) + 4;
    // The size of a chunk header in WAV format (4-byte tag + 4-byte chunk length).
    private const int ChunkHeaderSizeBytes = 8;
    // The minimum size of the "fmt " chunk for basic PCM or IEEE float formats.
    private const int FmtChunkMinimumSizeBytes = 16;
    private const ushort WavFormatPcm = 1;
    private const ushort WavFormatIeeeFloat = 3;
    // Normalization factor for 16-bit signed PCM audio samples.
    private const float Pcm16Range = 32768.0f;

    private AudioPreprocessorConfig _config;
    private MelFilterbank _melFilterbank;
    private List<float> _inputQueue = [];
    private int _samplesToNextStep;

    private AudioPreprocessorPffft(AudioPreprocessorConfig config, MelFilterbank melFilterbank)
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
    public AudioPreprocessorPffft(AudioPreprocessorPffft other)
    {
        _config = other._config.Clone();
        _melFilterbank = NewHtkFilterbank(other._config);
        _inputQueue = [.. other._inputQueue];
        _samplesToNextStep = other._samplesToNextStep;
    }

    /// <summary>Copy assignment.</summary>
    public void CopyFrom(AudioPreprocessorPffft other)
    {
        if (ReferenceEquals(this, other)) return;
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
    public static AudioPreprocessorPffft Create(AudioPreprocessorConfig config)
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
        return new AudioPreprocessorPffft(config, melFilterbank);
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

    /// <summary>PcmFramesToSpectrogram: power spectra (DC, bins 1..N/2-1, Nyquist) of the windowed frames, appended.</summary>
    private void PcmFramesToSpectrogram(ReadOnlySpan<float> pcmFrames, List<float> spectrograms)
    {
        int fftLength = _config.FftLength;
        int fftBins = _config.FftBins;
        if (fftLength <= 0) throw LiteRtLmException.InvalidArgument("FFT length must be positive.");
        if (fftLength / 2 + 1 != fftBins)
            throw LiteRtLmException.InvalidArgument($"fft_bins ({fftBins}) must equal fft_length ({fftLength}) / 2 + 1, but do not.");
        try
        {
            int expectedFrames = AudioPreprocessorUtils.CountFramedSegments(_config, pcmFrames.Length, _inputQueue.Count, _samplesToNextStep);
            spectrograms.Capacity = Math.Max(spectrograms.Capacity, spectrograms.Count + expectedFrames * fftBins);
        }
        catch (LiteRtLmException)
        {
            // Upstream only reserves when the count succeeds.
        }

        Pffft setup = Pffft.NewSetup(fftLength) ?? throw LiteRtLmException.Internal("Failed to create PFFFT setup.");
        var data = new float[fftLength];
        AudioPreprocessorUtils.ForEachWindowedSignalForFft(_config, pcmFrames, _inputQueue, ref _samplesToNextStep, currentWindow =>
        {
            setup.TransformOrderedForward(currentWindow, data);
            // The DC and half-frequency bins are stashed together as the real and imaginary values in the first output bin.
            float firstBin = data[0];
            spectrograms.Add(firstBin * firstBin);
            for (int i = 2; i < data.Length; i += 2)
            {
                float real = data[i];
                float imag = data[i + 1];
                spectrograms.Add(real * real + imag * imag);
            }
            float lastBin = data[1];
            spectrograms.Add(lastBin * lastBin);
        });
    }

    /// <summary>PcmFramesToSpectrogramForTesting.</summary>
    public void PcmFramesToSpectrogramForTesting(ReadOnlySpan<float> pcmFrames, List<float> spectrograms) =>
        PcmFramesToSpectrogram(pcmFrames, spectrograms);

    /// <summary>The layout of the sample data in a WAV file.</summary>
    private readonly record struct WavDataInfo(ushort AudioFormat, ushort NumChannels, ushort BitsPerSample, int DataOffset, long NumFrames);

    private static bool TagEquals(byte[] bytes, long offset, string tag) =>
        offset + 4 <= bytes.Length && Encoding.ASCII.GetString(bytes, (int)offset, 4) == tag;

    /// <summary>ParseWavHeader: parses and validates the WAV header without reading the sample data.</summary>
    private static WavDataInfo ParseWavHeader(byte[] audioBytes, int numChannels, int sampleRateHz)
    {
        if (numChannels != 1) throw LiteRtLmException.InvalidArgument("Only mono audio is supported.");
        if (audioBytes.Length < RiffHeaderSizeBytes) throw LiteRtLmException.InvalidArgument("Audio data is too small to be a valid WAV file.");
        // RIFF header: "RIFF" <4-byte file size> "WAVE"
        if (!TagEquals(audioBytes, 0, RiffChunkId) || !TagEquals(audioBytes, RiffChunkId.Length + sizeof(uint), WavFormatId))
            throw LiteRtLmException.InvalidArgument("Audio data is not a valid RIFF/WAVE file.");

        long offset = RiffHeaderSizeBytes;
        bool fmtFound = false, dataFound = false;
        ushort audioFormat = 0, wavChannels = 0, bitsPerSample = 0;
        uint wavSampleRate;
        long dataOffset = 0, dataBytes = 0;
        while (offset + ChunkHeaderSizeBytes <= audioBytes.Length)
        {
            string chunkId = Encoding.Latin1.GetString(audioBytes, (int)offset, 4);
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(audioBytes.AsSpan((int)offset + 4));
            offset += ChunkHeaderSizeBytes;

            if (chunkSize > audioBytes.Length - offset)
            {
                if (chunkId == DataChunkId) chunkSize = (uint)(audioBytes.Length - offset);
                else throw LiteRtLmException.InvalidArgument("Corrupted WAV chunk size.");
            }

            if (chunkId == FmtChunkId)
            {
                if (chunkSize < FmtChunkMinimumSizeBytes) throw LiteRtLmException.InvalidArgument("Invalid WAV fmt chunk size.");
                ReadOnlySpan<byte> fmtData = audioBytes.AsSpan((int)offset);
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(fmtData);
                wavChannels = BinaryPrimitives.ReadUInt16LittleEndian(fmtData[2..]);
                wavSampleRate = BinaryPrimitives.ReadUInt32LittleEndian(fmtData[4..]);
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmtData[14..]);

                if (audioFormat != WavFormatPcm && audioFormat != WavFormatIeeeFloat)
                    throw LiteRtLmException.InvalidArgument(
                        $"Unsupported WAV audio format: {audioFormat}. Only PCM ({WavFormatPcm}) and IEEE float ({WavFormatIeeeFloat}) are supported.");
                if (wavSampleRate != (uint)sampleRateHz)
                    throw LiteRtLmException.InvalidArgument($"Unsupported WAV sample rate: {wavSampleRate}, expected: {sampleRateHz}");
                if (wavChannels != 1 && wavChannels != 2)
                    throw LiteRtLmException.InvalidArgument(
                        $"Unsupported WAV channel count: {wavChannels}. Only mono (1) and stereo (2) are supported.");
                if (audioFormat == WavFormatPcm && bitsPerSample != 16)
                    throw LiteRtLmException.InvalidArgument(
                        $"Unsupported WAV bit depth for integer PCM: {bitsPerSample}. Only 16-bit is supported.");
                if (audioFormat == WavFormatIeeeFloat && bitsPerSample != 32)
                    throw LiteRtLmException.InvalidArgument(
                        $"Unsupported WAV bit depth for IEEE float: {bitsPerSample}. Only 32-bit float is supported.");
                fmtFound = true;
            }
            else if (chunkId == DataChunkId)
            {
                dataOffset = offset;
                dataBytes = chunkSize;
                dataFound = true;
            }
            if (fmtFound && dataFound) break;

            long paddedChunkSize = (long)chunkSize + chunkSize % 2;
            offset += paddedChunkSize;
        }

        if (!fmtFound || !dataFound) throw LiteRtLmException.InvalidArgument("Missing fmt or data chunk in WAV file.");
        int bytesPerSample = bitsPerSample / 8;
        int bytesPerFrame = wavChannels * bytesPerSample;
        if (bytesPerFrame == 0) throw LiteRtLmException.InvalidArgument("Invalid WAV frame size.");
        return new WavDataInfo(audioFormat, wavChannels, bitsPerSample, (int)dataOffset, dataBytes / bytesPerFrame);
    }

    /// <summary>DecodeAudio: decodes WAV bytes (16-bit PCM or 32-bit float, mono or stereo) to PCM frames in [-1, 1].</summary>
    public static float[] DecodeAudio(byte[] audioBytes, int numChannels, int sampleRateHz)
    {
        WavDataInfo wavInfo = ParseWavHeader(audioBytes, numChannels, sampleRateHz);
        var pcmFrames = new float[wavInfo.NumFrames];
        ReadOnlySpan<byte> ptr = audioBytes.AsSpan(wavInfo.DataOffset);
        long numFrames = wavInfo.NumFrames;
        if (wavInfo.AudioFormat == WavFormatPcm && wavInfo.BitsPerSample == 16)
        {
            if (wavInfo.NumChannels == 1)
            {
                for (long i = 0; i < numFrames; ++i)
                    pcmFrames[i] = BinaryPrimitives.ReadInt16LittleEndian(ptr[(int)(2 * i)..]) / Pcm16Range;
            }
            else // stereo downmix
            {
                for (long i = 0; i < numFrames; ++i)
                {
                    short left = BinaryPrimitives.ReadInt16LittleEndian(ptr[(int)(4 * i)..]);
                    short right = BinaryPrimitives.ReadInt16LittleEndian(ptr[(int)(4 * i + 2)..]);
                    pcmFrames[i] = ((float)left + (float)right) / (2.0f * Pcm16Range);
                }
            }
        }
        else if (wavInfo.AudioFormat == WavFormatIeeeFloat && wavInfo.BitsPerSample == 32)
        {
            if (wavInfo.NumChannels == 1)
            {
                for (long i = 0; i < numFrames; ++i) pcmFrames[i] = BinaryPrimitives.ReadSingleLittleEndian(ptr[(int)(4 * i)..]);
            }
            else // stereo downmix
            {
                for (long i = 0; i < numFrames; ++i)
                {
                    float left = BinaryPrimitives.ReadSingleLittleEndian(ptr[(int)(8 * i)..]);
                    float right = BinaryPrimitives.ReadSingleLittleEndian(ptr[(int)(8 * i + 4)..]);
                    pcmFrames[i] = (left + right) * 0.5f;
                }
            }
        }
        return pcmFrames;
    }

    /// <summary>DecodeAudio from the bytes of a std::string.</summary>
    public static float[] DecodeAudio(string audioBytes, int numChannels, int sampleRateHz) =>
        DecodeAudio(Encoding.Latin1.GetBytes(audioBytes), numChannels, sampleRateHz);

    /// <summary>Preprocess.</summary>
    public override InputAudio Preprocess(InputAudio inputAudio)
    {
        if (inputAudio.IsTensorBuffer) return new InputAudio(inputAudio.GetPreprocessedAudioTensor());
        float[] pcmFrames = inputAudio.IsPcmFrames
            ? inputAudio.GetPcmFrames()
            : DecodeAudio(inputAudio.GetRawAudioBytes(), _config.NumChannels, _config.SampleRateHz);
        return AudioPreprocessorCommon.PreprocessPcm(_config, pcmFrames, _inputQueue, ref _samplesToNextStep, _melFilterbank,
            PcmFramesToSpectrogram);
    }

    /// <summary>GetPreprocessedAudioDimensions: only the WAV header is parsed.</summary>
    public override int[] GetPreprocessedAudioDimensions(InputAudio inputAudio)
    {
        if (inputAudio.IsTensorBuffer) return [.. inputAudio.GetPreprocessedAudioTensor().TensorType.Layout.Dimensions];
        int numSamples = inputAudio.IsPcmFrames
            ? inputAudio.GetPcmFrames().Length
            : (int)ParseWavHeader(inputAudio.GetRawAudioBytes(), _config.NumChannels, _config.SampleRateHz).NumFrames;
        return AudioPreprocessorUtils.GetPreprocessedAudioDimensionsForNumSamples(_config, numSamples, _inputQueue.Count, _samplesToNextStep);
    }
}
