// Port of support/preprocessor/audio_preprocessor_pffft_test.cc. The ground truth of the preprocessing tests is the
// TFLite frontend models of the upstream test data, run with the C# LiteRT runtime (FrontendModelWrapper).
using System.Buffers.Binary;
using LiteRT.LM.Components.Preprocessor;
using Xunit;
using static LiteRT.LM.Tests.AudioTestData;

namespace LiteRT.LM.Tests;

public sealed class AudioPreprocessorPffftTests
{
    private static void AssertNear(float expected, float actual, double tolerance, string what = "") =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"{what} expected {expected} but got {actual} (tolerance {tolerance})");

    private static void AssertAllNear(float[] expected, float[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) AssertNear(expected[i], actual[i], tolerance, $"[{i}]");
    }

    private static void AssertStatus(StatusCode code, string substring, Action action)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        Assert.Contains(substring, e.Message);
    }

    /// <summary>CreateWav.</summary>
    internal static byte[] CreateWav(ushort audioFormat, ushort numChannels, uint sampleRate, ushort bitsPerSample, byte[] pcmPayload)
    {
        uint fmtSize = 16;
        uint byteRate = sampleRate * numChannels * (uint)(bitsPerSample / 8);
        ushort blockAlign = (ushort)(numChannels * (bitsPerSample / 8));
        uint dataSize = (uint)pcmPayload.Length;
        uint riffSize = 4 + (8 + fmtSize) + (8 + dataSize);
        var wav = new List<byte>();
        void U16(ushort v) { var b = new byte[2]; BinaryPrimitives.WriteUInt16LittleEndian(b, v); wav.AddRange(b); }
        void U32(uint v) { var b = new byte[4]; BinaryPrimitives.WriteUInt32LittleEndian(b, v); wav.AddRange(b); }
        void Tag(string s) => wav.AddRange(System.Text.Encoding.ASCII.GetBytes(s));
        Tag("RIFF"); U32(riffSize); Tag("WAVE");
        Tag("fmt "); U32(fmtSize); U16(audioFormat); U16(numChannels); U32(sampleRate); U32(byteRate); U16(blockAlign); U16(bitsPerSample);
        Tag("data"); U32(dataSize); wav.AddRange(pcmPayload);
        return [.. wav];
    }

    private static byte[] Bytes<T>(T[] values) where T : unmanaged =>
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    private static AudioPreprocessorConfig SlV1Config() => AudioPreprocessorConfig.Create(
        sampleRateHz: 16000, numChannels: 1, frameLength: 320, hopLength: 160, fftLength: 512, inputScale: 1.0f, preEmphasisFactor: 0.0f,
        numMelBins: 128, melLowHz: 0.0f, melHighHz: 8000.0f, melFloor: (float)1e-3, normalizeMel: false, addFloorToMelBeforeLog: true,
        semicausalPadding: true, nonZeroHanning: false, periodicHanning: true, fftPaddingType: AudioPreprocessorConfig.FftPaddingType.Center);

    [Fact]
    public void VerifyPcmFramesToSpectrogram()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        var preprocessor = AudioPreprocessorPffft.Create(config);
        // A synthesized signal with energy at DC (0 Hz), mid frequency, and Nyquist (fs / 2) frequency.
        var pcmFrames = new float[config.FftLength];
        for (int i = 0; i < pcmFrames.Length; ++i)
            pcmFrames[i] = (1.0f + (i % 4 == 0 ? 0.5f : (i % 4 == 2 ? -0.5f : 0.0f)) + 0.25f * (i % 2 == 0 ? 1.0f : -1.0f)) / 163840.0f;
        var spectrograms = new List<float>();
        preprocessor.PcmFramesToSpectrogramForTesting(pcmFrames, spectrograms);
        int fftBins = config.FftBins;
        Assert.True(spectrograms.Count >= fftBins);
        Assert.Equal(0, spectrograms.Count % fftBins);
        // Exact values for DC (bin 0) and Nyquist (bin fft_bins - 1).
        AssertNear(2.359288f, spectrograms[0], 1e-4);
        AssertNear(0.0f, spectrograms[fftBins / 4], 1e-4);
        AssertNear(635.846558f, spectrograms[fftBins - 1], 1e-4);
    }

    [Fact]
    public void PcmFramesToSpectrogramIsBitIdenticalToWindowedSignalsReference()
    {
        float[] pcmFrames = GetDecodedAudioData();
        foreach (var config in new[] { AudioPreprocessorConfig.CreateDefaultUsmConfig(), AudioPreprocessorConfig.CreateDefaultGemma4Config() })
        {
            var preprocessor = AudioPreprocessorPffft.Create(config);
            var spectrograms = new List<float>();
            preprocessor.PcmFramesToSpectrogramForTesting(pcmFrames, spectrograms);

            var inputQueue = new List<float>();
            int samplesToNextStep = config.FrameLength;
            if (config.SemicausalPadding)
            {
                samplesToNextStep = config.FrameLength - config.HopLength;
                inputQueue.AddRange(new float[config.HopLength]);
            }
            var windowedSignals = AudioPreprocessorUtils.GetWindowedSignalsForFft(config, pcmFrames, inputQueue, ref samplesToNextStep);

            int fftLength = config.FftLength;
            Pffft setup = Pffft.NewSetup(fftLength)!;
            Assert.NotNull(setup);
            var data = new float[fftLength];
            var expectedSpectrograms = new List<float>();
            foreach (float[] currentWindow in windowedSignals)
            {
                setup.TransformOrderedForward(currentWindow, data);
                float firstBin = data[0];
                expectedSpectrograms.Add(firstBin * firstBin);
                for (int i = 2; i < data.Length; i += 2) expectedSpectrograms.Add(data[i] * data[i] + data[i + 1] * data[i + 1]);
                float lastBin = data[1];
                expectedSpectrograms.Add(lastBin * lastBin);
            }
            Assert.Equal(expectedSpectrograms, spectrograms);
        }
    }

    [Fact]
    public void UsmPreprocessingWithPcmFrames()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        float[] pcmFrames = GetDecodedAudioData();
        using var frontendModel = FrontendModelWrapper.Create(FrontendModelPath, FrontendModelWrapper.UsmInputTensorLength);
        float[] frontendMelSpectrogram = frontendModel.RunAndTruncate(pcmFrames, config.NumMelBins);

        var preprocessor = AudioPreprocessorPffft.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(pcmFrames)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);
    }

    [Fact]
    public void SlV1Preprocessing()
    {
        var config = SlV1Config();
        float[] pcmFrames = GetDecodedAudioData();
        using var frontendModel = FrontendModelWrapper.Create(SlV1FrontendModelPath, FrontendModelWrapper.SlV1InputTensorLength);
        float[] paddedPcmFrames = [.. new float[config.HopLength], .. pcmFrames];
        float[] frontendMelSpectrogram = frontendModel.RunAndTruncate(paddedPcmFrames, config.NumMelBins, dropLastFrames: 1);

        var preprocessor = AudioPreprocessorPffft.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(pcmFrames)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 2e-3);
    }

    [Fact]
    public void InvalidFrameLength()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.FrameLength = 0;
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => AudioPreprocessorPffft.Create(config)).Code);
    }

    [Fact]
    public void PreprocessWithTensorBufferInput()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        var inputTensorBuffer = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 10, 128])),
            1 * 10 * 128 * sizeof(float));
        InputAudio result = preprocessor.Preprocess(new InputAudio(inputTensorBuffer));
        Assert.True(result.IsTensorBuffer);
    }

    [Fact]
    public void DecodeAudio()
    {
        float[] pcmFrames = AudioPreprocessorPffft.DecodeAudio(GetRawAudioData(), numChannels: 1, sampleRateHz: 16000);
        float[] decodedAudioData = GetDecodedAudioData();
        Assert.Equal(decodedAudioData.Length, pcmFrames.Length);
        for (int i = 0; i < pcmFrames.Length; ++i) AssertNear(decodedAudioData[i], pcmFrames[i], 1e-6);
    }

    [Fact]
    public void PreprocessWithWavBytes()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        InputAudio wavResult = preprocessor.Preprocess(new InputAudio(GetRawAudioData()));
        preprocessor.Reset();
        InputAudio pcmResult = preprocessor.Preprocess(new InputAudio(GetDecodedAudioData()));
        AssertAllNear(GetDataAsVector(pcmResult.GetPreprocessedAudioTensor()), GetDataAsVector(wavResult.GetPreprocessedAudioTensor()), 1e-5);
    }

    [Fact]
    public void PreprocessWithRawBytesFails()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.Preprocess(new InputAudio("\x01\x02\x03\x04")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void DecodeAudioStereo16BitPcm()
    {
        short[] stereoSamples =
        [
            16384, 16384, // left, right -> (0.5 + 0.5) / 2 = 0.5
            -16384, 16384, // left, right -> (-0.5 + 0.5) / 2 = 0.0
            0, 0, // 0.0
            32767, -32768, // (32767 - 32768) / (2 * 32768) ~= -0.00001525
        ];
        byte[] wav = CreateWav(1, 2, 16000, 16, Bytes(stereoSamples));
        float[] pcmFrames = AudioPreprocessorPffft.DecodeAudio(wav, numChannels: 1, sampleRateHz: 16000);
        Assert.Equal(4, pcmFrames.Length);
        AssertNear(0.5f, pcmFrames[0], 1e-4);
        AssertNear(0.0f, pcmFrames[1], 1e-4);
        AssertNear(0.0f, pcmFrames[2], 1e-4);
        AssertNear(-1.0f / 65536.0f, pcmFrames[3], 1e-4);
    }

    [Fact]
    public void DecodeAudioMono32BitFloat()
    {
        float[] monoSamples = [-0.5f, 0.0f, 0.25f, 0.75f];
        byte[] wav = CreateWav(3, 1, 16000, 32, Bytes(monoSamples));
        float[] pcmFrames = AudioPreprocessorPffft.DecodeAudio(wav, numChannels: 1, sampleRateHz: 16000);
        Assert.Equal(monoSamples, pcmFrames); // EXPECT_FLOAT_EQ (within 4 ULP); the values are copied exactly.
    }

    [Fact]
    public void DecodeAudioStereo32BitFloat()
    {
        float[] stereoSamples = [-0.5f, 0.5f, 0.2f, 0.4f, 1.0f, 0.0f];
        byte[] wav = CreateWav(3, 2, 16000, 32, Bytes(stereoSamples));
        float[] pcmFrames = AudioPreprocessorPffft.DecodeAudio(wav, numChannels: 1, sampleRateHz: 16000);
        Assert.Equal(3, pcmFrames.Length);
        AssertNear(0.0f, pcmFrames[0], 1e-6);
        AssertNear(0.3f, pcmFrames[1], 1e-6);
        AssertNear(0.5f, pcmFrames[2], 1e-6);
    }

    [Fact]
    public void PreprocessWithStereoAndFloatWavBytes()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        byte[] stereo16Wav = CreateWav(1, 2, 16000, 16, Bytes(Enumerable.Repeat((short)16384, 2048).ToArray()));
        Assert.True(preprocessor.Preprocess(new InputAudio(stereo16Wav)).IsTensorBuffer);
        preprocessor.Reset();
        byte[] monoFloatWav = CreateWav(3, 1, 16000, 32, Bytes(Enumerable.Repeat(0.5f, 1024).ToArray()));
        Assert.True(preprocessor.Preprocess(new InputAudio(monoFloatWav)).IsTensorBuffer);
        preprocessor.Reset();
        byte[] stereoFloatWav = CreateWav(3, 2, 16000, 32, Bytes(Enumerable.Repeat(0.5f, 2048).ToArray()));
        Assert.True(preprocessor.Preprocess(new InputAudio(stereoFloatWav)).IsTensorBuffer);
    }

    [Fact]
    public void DecodeAudioValidationErrors()
    {
        static float[] Decode(byte[] b, int channels = 1) => AudioPreprocessorPffft.DecodeAudio(b, channels, 16000);
        static byte[] S(string s) => System.Text.Encoding.Latin1.GetBytes(s);
        static byte[] U32(uint v) { var b = new byte[4]; BinaryPrimitives.WriteUInt32LittleEndian(b, v); return b; }
        static byte[] U16(ushort v) { var b = new byte[2]; BinaryPrimitives.WriteUInt16LittleEndian(b, v); return b; }

        // Invalid target num_channels != 1.
        AssertStatus(StatusCode.InvalidArgument, "Only mono audio is supported", () => Decode(S("dummy"), 2));
        // Data too short (< 12 bytes).
        AssertStatus(StatusCode.InvalidArgument, "too small to be a valid WAV file", () => Decode(S("RIFF1234")));
        // Invalid RIFF header.
        AssertStatus(StatusCode.InvalidArgument, "not a valid RIFF/WAVE file", () => Decode(S("NOT_RIFF_123456")));
        // Invalid WAVE header.
        AssertStatus(StatusCode.InvalidArgument, "not a valid RIFF/WAVE file", () => Decode(S("RIFF1234NOTW")));
        // Corrupted non-data chunk size.
        byte[] corruptedChunk = [.. S("RIFF"), .. U32(32), .. S("WAVE"), .. S("JUNK"), .. U32(65535)];
        AssertStatus(StatusCode.InvalidArgument, "Corrupted WAV chunk size", () => Decode(corruptedChunk));

        byte[] dummyPayload = Bytes(new short[] { 0, 0 });
        // fmt chunk size < 16.
        byte[] smallFmtWav = [.. S("RIFF"), .. U32(32), .. S("WAVE"), .. S("fmt "), .. U32(8), 1, 0, 1, 0, 0x80, 0x3e, 0, 0];
        AssertStatus(StatusCode.InvalidArgument, "Invalid WAV fmt chunk size", () => Decode(smallFmtWav));
        // Unsupported audio format (e.g. format 7 = mu-law).
        AssertStatus(StatusCode.InvalidArgument, "Unsupported WAV audio format", () => Decode(CreateWav(7, 1, 16000, 16, dummyPayload)));
        // Unsupported sample rate.
        AssertStatus(StatusCode.InvalidArgument, "Unsupported WAV sample rate", () => Decode(CreateWav(1, 1, 44100, 16, dummyPayload)));
        // Unsupported channel count (e.g. 4 channels).
        AssertStatus(StatusCode.InvalidArgument, "Unsupported WAV channel count", () => Decode(CreateWav(1, 4, 16000, 16, dummyPayload)));
        // Unsupported bit depth for integer PCM (e.g. 8-bit).
        AssertStatus(StatusCode.InvalidArgument, "Unsupported WAV bit depth for integer PCM",
            () => Decode(CreateWav(1, 1, 16000, 8, dummyPayload)));
        // Unsupported bit depth for IEEE float (e.g. 64-bit).
        AssertStatus(StatusCode.InvalidArgument, "Unsupported WAV bit depth for IEEE float",
            () => Decode(CreateWav(3, 1, 16000, 64, dummyPayload)));
        // Missing data chunk (only fmt chunk present).
        byte[] missingDataWav =
        [
            .. S("RIFF"), .. U32(28), .. S("WAVE"), .. S("fmt "), .. U32(16), .. U16(1), .. U16(1), .. U32(16000), .. U32(32000),
            .. U16(2), .. U16(16),
        ];
        AssertStatus(StatusCode.InvalidArgument, "Missing fmt or data chunk", () => Decode(missingDataWav));
    }

    [Fact]
    public void PreprocessWithSkipMelSpectrogramExtraction()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        var preprocessor = AudioPreprocessorPffft.Create(config);
        InputAudio preprocessedAudio = preprocessor.Preprocess(new InputAudio(GetDecodedAudioData()));
        Assert.True(preprocessedAudio.IsTensorBuffer);
        Assert.NotEmpty(GetDataAsVector(preprocessedAudio.GetPreprocessedAudioTensor()));
    }

    [Fact]
    public void SkipMelSpectrogramNotEnoughSamples()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SemicausalPadding = false;
        config.SkipMelSpectrogramExtraction = true;
        config.BufferLastFrame = true;
        var preprocessor = AudioPreprocessorPffft.Create(config);
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.Preprocess(new InputAudio(new float[10])));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
    }

    [Fact]
    public void CopyAndResetOperations()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        float[] pcmFrames = GetDecodedAudioData();
        preprocessor.Preprocess(new InputAudio(pcmFrames));
        preprocessor.Reset();
        var copiedPreprocessor = new AudioPreprocessorPffft(preprocessor);
        var assignedPreprocessor = new AudioPreprocessorPffft(copiedPreprocessor);
        assignedPreprocessor.CopyFrom(preprocessor);
        assignedPreprocessor.Preprocess(new InputAudio(pcmFrames));
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsMatchesPreprocess()
    {
        foreach (var config in new[] { AudioPreprocessorConfig.CreateDefaultUsmConfig(), AudioPreprocessorConfig.CreateDefaultGemma4Config() })
        {
            var preprocessor = AudioPreprocessorPffft.Create(config);
            InputAudio[] inputs = [new(GetRawAudioData()), new(GetDecodedAudioData()), new(Enumerable.Repeat(0.25f, 1000).ToArray())];
            foreach (var input in inputs)
            {
                int[] dimensions = preprocessor.GetPreprocessedAudioDimensions(input);
                InputAudio preprocessed = preprocessor.Preprocess(input);
                preprocessor.Reset();
                Assert.Equal(dimensions, Dims(preprocessed));
            }
        }
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsWithSkipMelSpectrogramExtraction()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        var preprocessor = AudioPreprocessorPffft.Create(config);
        var input = new InputAudio(Enumerable.Repeat(0.25f, 1000).ToArray());
        int[] dimensions = preprocessor.GetPreprocessedAudioDimensions(input);
        Assert.Equal(dimensions, Dims(preprocessor.Preprocess(input)));
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsDoesNotChangeState()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        var input = new InputAudio(Enumerable.Repeat(0.25f, 1000).ToArray());
        Assert.Equal(preprocessor.GetPreprocessedAudioDimensions(input), preprocessor.GetPreprocessedAudioDimensions(input));
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsInvalidWav()
    {
        var preprocessor = AudioPreprocessorPffft.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.GetPreprocessedAudioDimensions(new InputAudio("\x01\x02\x03\x04")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }
}
