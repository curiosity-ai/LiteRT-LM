// Port of support/preprocessor/audio_preprocessor_miniaudio_test.cc. The ground truth of the preprocessing tests is the
// TFLite frontend models of the upstream test data, run here with the C# LiteRT runtime (FrontendModelWrapper).
using LiteRT.LM.Components.Preprocessor;
using Xunit;
using static LiteRT.LM.Tests.AudioTestData;

namespace LiteRT.LM.Tests;

public sealed class AudioPreprocessorMiniAudioTests
{
    private static void AssertNear(float expected, float actual, double tolerance, string what = "") =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"{what} expected {expected} but got {actual} (tolerance {tolerance})");

    private static void AssertAllNear(float[] expected, float[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) AssertNear(expected[i], actual[i], tolerance, $"[{i}]");
    }

    private static AudioPreprocessorConfig SlV1Config() => AudioPreprocessorConfig.Create(
        sampleRateHz: 16000, numChannels: 1, frameLength: 320, hopLength: 160, fftLength: 512, inputScale: 1.0f, preEmphasisFactor: 0.0f,
        numMelBins: 128, melLowHz: 0.0f, melHighHz: 8000.0f, melFloor: (float)1e-3, normalizeMel: false, addFloorToMelBeforeLog: true,
        semicausalPadding: true, nonZeroHanning: false, periodicHanning: true, fftPaddingType: AudioPreprocessorConfig.FftPaddingType.Center);

    private static float[] UsmFrontendMelSpectrogram(float[] pcmFrames)
    {
        using var frontendModel = FrontendModelWrapper.Create(FrontendModelPath, FrontendModelWrapper.UsmInputTensorLength);
        return frontendModel.RunAndTruncate(pcmFrames, AudioPreprocessorConfig.CreateDefaultUsmConfig().NumMelBins);
    }

    [Fact]
    public void DecodeAudio()
    {
        byte[] rawAudioData = GetRawAudioData();
        AudioPreprocessorMiniAudio.DecodeAudio(rawAudioData, numChannels: 1, sampleRateHz: 16000, out float[] pcmFrames);
        float[] decodedAudioData = GetDecodedAudioData();
        Assert.Equal(decodedAudioData.Length, pcmFrames.Length);
        for (int i = 0; i < pcmFrames.Length; ++i) AssertNear(decodedAudioData[i], pcmFrames[i], 1e-6);
    }

    [Fact]
    public void UsmPreprocessing()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        byte[] rawAudioData = GetRawAudioData();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(rawAudioData, config.NumChannels, config.SampleRateHz);
        float[] frontendMelSpectrogram = UsmFrontendMelSpectrogram(pcmFrames);

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(rawAudioData)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);
    }

    [Fact]
    public void SlV1Preprocessing()
    {
        var config = SlV1Config();
        byte[] rawAudioData = GetRawAudioData();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(rawAudioData, config.NumChannels, config.SampleRateHz);

        // Semicausal padding. The front end model expects the input to be padded.
        float[] paddedPcmFrames = [.. new float[config.HopLength], .. pcmFrames];
        using var frontendModel = FrontendModelWrapper.Create(SlV1FrontendModelPath, FrontendModelWrapper.SlV1InputTensorLength);
        // We drop the last frame for frontend model because in audio preprocessor, the last uncomplete frame is buffered
        // and will not be output.
        float[] frontendMelSpectrogram = frontendModel.RunAndTruncate(paddedPcmFrames, config.NumMelBins, dropLastFrames: 1);

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(rawAudioData)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 2e-3);
    }

    [Fact]
    public void UsmPreprocessingWithPcmFrames()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(GetRawAudioData(), config.NumChannels, config.SampleRateHz);
        float[] frontendMelSpectrogram = UsmFrontendMelSpectrogram(pcmFrames);

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(pcmFrames)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);
    }

    [Fact]
    public void UsmPreprocessingTwice()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        byte[] rawAudioData = GetRawAudioData();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(rawAudioData, config.NumChannels, config.SampleRateHz);
        float[] frontendMelSpectrogram = UsmFrontendMelSpectrogram(pcmFrames);

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        float[] preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(rawAudioData)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);

        // Preprocess the same audio data again without resetting the preprocessor.
        preprocessor.Preprocess(new InputAudio(rawAudioData));

        // Preprocess the same audio data again after resetting the preprocessor.
        preprocessor.Reset();
        preprocessed = GetDataAsVector(preprocessor.Preprocess(new InputAudio(rawAudioData)).GetPreprocessedAudioTensor());
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);
    }

    [Fact]
    public void UsmPreprocessingCopy()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(GetRawAudioData(), config.NumChannels, config.SampleRateHz);
        float[] frontendMelSpectrogram = UsmFrontendMelSpectrogram(pcmFrames);
        float[] frontHalf = pcmFrames[..(pcmFrames.Length / 2)];
        float[] backHalf = pcmFrames[(pcmFrames.Length / 2)..];

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        InputAudio preprocessedFrontHalf = preprocessor.Preprocess(new InputAudio(frontHalf));

        // Copy the preprocessor and reset the original preprocessor. The copy should not be affected by the reset.
        var preprocessorCopy = new AudioPreprocessorMiniAudio(preprocessor);
        preprocessor.Reset();

        // Preprocess the back half of the audio data with the new preprocessor.
        InputAudio preprocessedBackHalf = preprocessorCopy.Preprocess(new InputAudio(backHalf));

        float[] preprocessed = [.. GetDataAsVector(preprocessedFrontHalf.GetPreprocessedAudioTensor()),
            .. GetDataAsVector(preprocessedBackHalf.GetPreprocessedAudioTensor())];
        AssertAllNear(frontendMelSpectrogram, preprocessed, 5e-4);
    }

    [Fact]
    public void SkipMelSpectrogramExtraction()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        byte[] rawAudioData = GetRawAudioData();
        float[] pcmFrames = AudioPreprocessorMiniAudio.DecodeAudio(rawAudioData, config.NumChannels, config.SampleRateHz);

        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        TensorBuffer preprocessedTensor = preprocessor.Preprocess(new InputAudio(rawAudioData)).GetPreprocessedAudioTensor();
        Assert.Equal(ElementType.Float32, preprocessedTensor.TensorType.ElementType);
        int[] dims = preprocessedTensor.TensorType.Layout.Dimensions;
        Assert.Equal(3, dims.Length);
        Assert.Equal(1, dims[0]);
        // C++: 1 + (pcm_frames.size() - frame_length) / hop_length in size_t arithmetic.
        int expectedNumFrames = (int)(1 + ((ulong)pcmFrames.Length - (ulong)config.FrameLength) / (ulong)config.HopLength);
        Assert.Equal(expectedNumFrames, dims[1]);
        Assert.Equal(config.FrameLength, dims[2]);

        // Verify target content: the written pcm_frames matches the decoded audio.
        float[] data = GetDataAsVector(preprocessedTensor);
        Assert.Equal(expectedNumFrames * config.FrameLength, data.Length);
        int frameLength = config.FrameLength, hopLength = config.HopLength;
        for (int f = 0; f < expectedNumFrames; ++f)
            for (int offset = 0; offset < frameLength; ++offset)
            {
                int pcmIdx = f * hopLength + offset;
                int dataIdx = f * frameLength + offset;
                AssertNear(pcmIdx < pcmFrames.Length ? pcmFrames[pcmIdx] : 0.0f, data[dataIdx], 1e-6);
            }
    }

    private static float[] Sequential(int n, int start = 0) => [.. Enumerable.Range(start, n).Select(i => (float)i)];

    [Fact]
    public void SkipMelSpectrogramExtractionStreaming()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        config.BufferLastFrame = true;
        config.FrameLength = 640;
        config.HopLength = 640; // No overlap.
        var preprocessor = AudioPreprocessorMiniAudio.Create(config);

        float[] pcmData = Sequential(1000);
        // Chunk 1: First 600 floats.
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.Preprocess(new InputAudio(pcmData[..600])));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);

        // Chunk 2: Next 400 floats (making 1000 total) yields 1 frame (600 + 400 = 1000 >= 640).
        TensorBuffer tensor2 = preprocessor.Preprocess(new InputAudio(pcmData[600..])).GetPreprocessedAudioTensor();
        Assert.Equal([1, 1, 640], tensor2.TensorType.Layout.Dimensions);

        // Verify the single frame starts with chunk1, then chunk2.
        float[] data = GetDataAsVector(tensor2);
        Assert.Equal(640, data.Length);
        for (int i = 0; i < 640; ++i) AssertNear(pcmData[i], data[i], 1e-6);
    }

    [Fact]
    public void SkipMelSpectrogramExtractionWithTrailingZeroPadding()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        config.BufferLastFrame = false;
        config.FrameLength = 640;
        config.HopLength = 640; // No overlap.
        var preprocessor = AudioPreprocessorMiniAudio.Create(config);

        float[] pcmData = Sequential(1000);
        float[] chunk1 = pcmData[..600];
        TensorBuffer tensor1 = preprocessor.Preprocess(new InputAudio(chunk1)).GetPreprocessedAudioTensor();
        // Chunk 1 yields exactly 1 frame (padded from 600 to 640).
        Assert.Equal([1, 1, 640], tensor1.TensorType.Layout.Dimensions);
        float[] data1 = GetDataAsVector(tensor1);
        Assert.Equal(640, data1.Length);
        for (int i = 0; i < 600; ++i) AssertNear(chunk1[i], data1[i], 1e-6);
        for (int i = 600; i < 640; ++i) AssertNear(0.0f, data1[i], 1e-6);

        float[] chunk2 = pcmData[600..];
        TensorBuffer tensor2 = preprocessor.Preprocess(new InputAudio(chunk2)).GetPreprocessedAudioTensor();
        // Chunk 2 yields exactly 1 frame (padded from 400 to 640).
        Assert.Equal([1, 1, 640], tensor2.TensorType.Layout.Dimensions);
        float[] data2 = GetDataAsVector(tensor2);
        Assert.Equal(640, data2.Length);
        for (int i = 0; i < 400; ++i) AssertNear(chunk2[i], data2[i], 1e-6);
        for (int i = 400; i < 640; ++i) AssertNear(0.0f, data2[i], 1e-6);
    }

    [Fact]
    public void SkipMelSpectrogramExtractionWithSemicausalPadding()
    {
        var config = AudioPreprocessorConfig.Create(
            sampleRateHz: 16000, numChannels: 1, frameLength: 640, hopLength: 160, fftLength: 1024, inputScale: 1.0f, preEmphasisFactor: 0.0f,
            numMelBins: 128, melLowHz: 0.0f, melHighHz: 8000.0f, melFloor: (float)1e-3, normalizeMel: false, addFloorToMelBeforeLog: true,
            semicausalPadding: true, nonZeroHanning: false, periodicHanning: true, fftPaddingType: AudioPreprocessorConfig.FftPaddingType.Center,
            skipMelSpectrogramExtraction: true, bufferLastFrame: false);
        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        float[] pcmData = Sequential(480, start: 1);
        TensorBuffer tensor = preprocessor.Preprocess(new InputAudio(pcmData)).GetPreprocessedAudioTensor();
        // Exactly 1 frame (160 zeros prepended + 480 data = 640).
        Assert.Equal([1, 1, 640], tensor.TensorType.Layout.Dimensions);
        float[] data = GetDataAsVector(tensor);
        Assert.Equal(640, data.Length);
        for (int i = 0; i < 160; ++i) AssertNear(0.0f, data[i], 1e-6);
        for (int i = 160; i < 640; ++i) AssertNear(pcmData[i - 160], data[i], 1e-6);
    }

    [Fact]
    public void InvalidFrameLength()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.FrameLength = 0;
        var e = Assert.ThrowsAny<LiteRtLmException>(() => AudioPreprocessorMiniAudio.Create(config));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsMatchesPreprocess()
    {
        byte[] rawAudioData = GetRawAudioData();
        float[] pcmFrames = GetDecodedAudioData();
        foreach (var config in new[] { AudioPreprocessorConfig.CreateDefaultUsmConfig(), AudioPreprocessorConfig.CreateDefaultGemma4Config() })
        {
            var preprocessor = AudioPreprocessorMiniAudio.Create(config);
            InputAudio[] inputs = [new(rawAudioData), new(pcmFrames), new(Enumerable.Repeat(0.25f, 1000).ToArray())];
            foreach (var input in inputs)
            {
                preprocessor.Reset();
                int[] dimensions = preprocessor.GetPreprocessedAudioDimensions(input);
                InputAudio preprocessed = preprocessor.Preprocess(input);
                Assert.Equal(dimensions, Dims(preprocessed));
            }
        }
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsWithSkipMelSpectrogramExtraction()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.SkipMelSpectrogramExtraction = true;
        var preprocessor = AudioPreprocessorMiniAudio.Create(config);
        byte[] rawAudioData = GetRawAudioData();
        int[] dimensions = preprocessor.GetPreprocessedAudioDimensions(new InputAudio(rawAudioData));
        InputAudio preprocessed = preprocessor.Preprocess(new InputAudio(rawAudioData));
        Assert.Equal(dimensions, Dims(preprocessed));

        // Too few samples for a single frame when buffering the last frame fails the same way as Preprocess().
        config.BufferLastFrame = true;
        preprocessor = AudioPreprocessorMiniAudio.Create(config);
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            preprocessor.GetPreprocessedAudioDimensions(new InputAudio(Enumerable.Repeat(0.1f, 10).ToArray())));
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsInvalidAudio()
    {
        var preprocessor = AudioPreprocessorMiniAudio.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.GetPreprocessedAudioDimensions(new InputAudio("not an audio file")));
        Assert.Equal(StatusCode.Internal, e.Code);
    }

    [Fact]
    public void PreprocessDryRunMatchesPreprocessShape()
    {
        var preprocessor = AudioPreprocessorMiniAudio.Create(AudioPreprocessorConfig.CreateDefaultUsmConfig());
        byte[] rawAudioData = GetRawAudioData();
        InputAudio dryRun = preprocessor.PreprocessDryRun(new InputAudio(rawAudioData));
        // The dry run does not modify the preprocessor's state, so preprocessing the same audio afterwards produces a
        // tensor of the same shape.
        InputAudio preprocessed = preprocessor.Preprocess(new InputAudio(rawAudioData));
        Assert.Equal(Dims(dryRun), Dims(preprocessed));
    }

    [Fact]
    public void DecodeNativeFlacAndResampledAudio()
    {
        // Minimal 32-sample, 16 kHz, 16-bit mono Rice-coded native FLAC sine wave.
        byte[] minimalNativeFlac =
        [
            0x66, 0x4c, 0x61, 0x43, 0x80, 0x00, 0x00, 0x22, 0x04, 0x80, 0x04, 0x80,
            0x00, 0x00, 0x3e, 0x00, 0x00, 0x3e, 0x03, 0xe8, 0x00, 0xf0, 0x00, 0x00,
            0x00, 0x20, 0xa1, 0x9c, 0x23, 0x87, 0xfb, 0xc1, 0x38, 0x3c, 0x53, 0x25,
            0x15, 0x92, 0x80, 0xaa, 0xe7, 0x4d, 0xff, 0xf8, 0x65, 0x08, 0x00, 0x1f,
            0xa8, 0x4a, 0x00, 0x00, 0x06, 0x1f, 0x0b, 0x50, 0x0e, 0xc7, 0x0f, 0xff,
            0x0e, 0xc7, 0xe6, 0x2c, 0xb1, 0x98, 0xf8, 0x79, 0x93, 0x9d, 0xb8, 0x5d,
            0x5f, 0xb8, 0x80, 0x36, 0x36, 0x72, 0x39, 0x8c, 0xb6, 0xfa, 0xa7, 0x3f,
            0x33, 0x51, 0x28, 0xcc, 0x5e, 0x20, 0x2b, 0x52, 0xc6, 0xce, 0x47, 0x31,
            0x96, 0xdf, 0x54, 0xe7, 0xe6, 0x6a, 0x96, 0xce,
        ];

        AudioPreprocessorMiniAudio.DecodeAudio(minimalNativeFlac, numChannels: 1, sampleRateHz: 16000, out float[] flacPcm);
        Assert.Equal(32, flacPcm.Length);
        AssertNear(0.0f, flacPcm[0], 1e-6f);
        AssertNear(0.12496948f, flacPcm[4], 1e-5f);
        AssertNear(-0.12496948f, flacPcm[12], 1e-5f);

        // Resampling path (16 kHz WAV -> 24 kHz) exercises GetDecodedFrameCount's resampler length calculation as well
        // as DecodeAudio's data converter.
        byte[] rawWav = GetRawAudioData();
        var resampledConfig = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        resampledConfig.SampleRateHz = 24000;
        var preprocessor = AudioPreprocessorMiniAudio.Create(resampledConfig);
        int[] resampledDims = preprocessor.GetPreprocessedAudioDimensions(new InputAudio(rawWav));
        InputAudio resampledPreprocessed = preprocessor.Preprocess(new InputAudio(rawWav));
        Assert.Equal(resampledDims, Dims(resampledPreprocessed));

        // FLAC frame CRC-16 validation remains enabled and rejects corrupted frames.
        byte[] corruptedFlac = (byte[])minimalNativeFlac.Clone();
        corruptedFlac[^1] ^= 0xff;
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            AudioPreprocessorMiniAudio.DecodeAudio(corruptedFlac, numChannels: 1, sampleRateHz: 16000, out _));
        Assert.Equal(StatusCode.Internal, e.Code);
    }
}
