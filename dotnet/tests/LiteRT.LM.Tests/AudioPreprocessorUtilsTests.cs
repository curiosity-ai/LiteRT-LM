// Port of support/preprocessor/audio_preprocessor_utils_test.cc.
using LiteRT.LM.Components.Preprocessor;
using Xunit;
using PaddingType = LiteRT.LM.Components.Preprocessor.AudioPreprocessorConfig.FftPaddingType;

namespace LiteRT.LM.Tests;

public sealed class AudioPreprocessorUtilsTests
{
    private static void AssertNear(float expected, float actual, double tolerance) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected} but got {actual}");

    private static void AssertStatus(StatusCode code, Action action) => Assert.Equal(code, Assert.ThrowsAny<LiteRtLmException>(action).Code);

    private static void AssertFramesEqual(List<float[]> expected, List<float[]> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++) Assert.Equal(expected[i], actual[i]);
    }

    [Fact]
    public void HanningWindowLengthZeroOrNegative()
    {
        Assert.Empty(AudioPreprocessorUtils.GetHanningWindow(0));
        Assert.Empty(AudioPreprocessorUtils.GetHanningWindow(-5));
    }

    [Fact]
    public void HanningWindowValues()
    {
        float[] window = AudioPreprocessorUtils.GetHanningWindow(4, usePeriodicHanning: true, nonZeroHanning: false);
        Assert.Equal(4, window.Length);
        // With periodic hanning (n=4) and non_zero_hanning=false (shift=0): arg = 2*pi/4 = pi/2.
        AssertNear(0.0f, window[0], 1e-5);
        AssertNear(0.5f, window[1], 1e-5);
        AssertNear(1.0f, window[2], 1e-5);
        AssertNear(0.5f, window[3], 1e-5);
    }

    [Fact]
    public void PadOrTruncateRightPadding()
    {
        List<float> frame = [1.0f, 2.0f, 3.0f];
        AudioPreprocessorUtils.PadOrTruncateForFft(5, PaddingType.Right, frame);
        Assert.Equal([1.0f, 2.0f, 3.0f, 0.0f, 0.0f], frame);
    }

    [Fact]
    public void PadOrTruncateCenterPadding()
    {
        List<float> frame = [1.0f, 2.0f, 3.0f];
        AudioPreprocessorUtils.PadOrTruncateForFft(5, PaddingType.Center, frame);
        Assert.Equal([0.0f, 1.0f, 2.0f, 3.0f, 0.0f], frame);
    }

    [Fact]
    public void PadOrTruncateCenterTruncate()
    {
        List<float> frame = [1.0f, 2.0f, 3.0f, 4.0f, 5.0f];
        AudioPreprocessorUtils.PadOrTruncateForFft(3, PaddingType.Center, frame);
        // Trim left = (5 - 3) / 2 = 1. Erase 1, resize to 3.
        Assert.Equal([2.0f, 3.0f, 4.0f], frame);
    }

    [Fact]
    public void GetWindowedSignalsForFftSuccess()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        float[] pcmData = Enumerable.Repeat(1.0f, 1000).ToArray();
        var inputQueue = new List<float>();
        int samplesToNextStep = config.FrameLength;
        var windowedSignals = AudioPreprocessorUtils.GetWindowedSignalsForFft(config, pcmData, inputQueue, ref samplesToNextStep);
        Assert.NotEmpty(windowedSignals);
        foreach (var sig in windowedSignals) Assert.Equal(config.FftLength, sig.Length);
    }

    [Fact]
    public void ForEachWindowedSignalForFftMatchesGetWindowedSignalsAndReference()
    {
        foreach (var paddingType in new[] { PaddingType.Right, PaddingType.Center })
        foreach (var (frameLength, fftLength) in new[] { (320, 512), (512, 512), (640, 512) })
        foreach (bool semicausalPadding in new[] { false, true })
        foreach (bool bufferLastFrame in new[] { false, true })
        foreach (int numSamples in new[] { 0, 100, 320, 480, 500, 1000 })
        {
            var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
            config.FrameLength = frameLength;
            config.FftLength = fftLength;
            config.PaddingType = paddingType;
            config.SemicausalPadding = semicausalPadding;
            config.BufferLastFrame = bufferLastFrame;

            var pcmData = new float[numSamples];
            for (int i = 0; i < numSamples; ++i) pcmData[i] = (float)((i * 17) % 113 - 56) / 64.0f;

            (List<float> Queue, int Step) MakeInitialState()
            {
                var queue = new List<float>();
                int step = config.FrameLength;
                if (semicausalPadding)
                {
                    step = config.FrameLength - config.HopLength;
                    queue.AddRange(new float[config.HopLength]);
                }
                return (queue, step);
            }

            var (queueVec, stepVec) = MakeInitialState();
            var windowedSignals = AudioPreprocessorUtils.GetWindowedSignalsForFft(config, pcmData, queueVec, ref stepVec);

            var (queueStream, stepStream) = MakeInitialState();
            var streamedSignals = new List<float[]>();
            nint firstBufferPtr = 0;
            AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, queueStream, ref stepStream, window =>
            {
                Assert.Equal(config.FftLength, window.Length);
                nint ptr = AddressOf(window);
                // Verify a single buffer is reused across all frames.
                if (firstBufferPtr == 0) firstBufferPtr = ptr;
                else Assert.Equal(firstBufferPtr, ptr);
                streamedSignals.Add(window.ToArray());
            });

            AssertFramesEqual(windowedSignals, streamedSignals);
            Assert.Equal(queueVec, queueStream);
            Assert.Equal(stepVec, stepStream);

            // Also verify against the step-by-step reference implementation using GetFramedSegments +
            // PadOrTruncateForFft.
            var (queueRef, stepRef) = MakeInitialState();
            var scaledPcm = new float[pcmData.Length];
            for (int i = 0; i < pcmData.Length; ++i) scaledPcm[i] = pcmData[i] * config.InputScale;
            var rawFrames = AudioPreprocessorUtils.GetFramedSegments(config, scaledPcm, queueRef, ref stepRef);
            float[] hanning = AudioPreprocessorUtils.GetHanningWindow(config.FrameLength, config.PeriodicHanning, config.NonZeroHanning);
            var refSignals = new List<float[]>();
            foreach (float[] inputFrame in rawFrames)
            {
                var frame = new float[config.FrameLength];
                frame[0] = inputFrame[0] * (1.0f - config.PreEmphasisFactor);
                for (int j = 1; j < config.FrameLength; ++j) frame[j] = inputFrame[j] - config.PreEmphasisFactor * inputFrame[j - 1];
                for (int j = 0; j < config.FrameLength; ++j) frame[j] *= hanning[j];
                var frameList = new List<float>(frame);
                AudioPreprocessorUtils.PadOrTruncateForFft(config.FftLength, config.PaddingType, frameList);
                refSignals.Add([.. frameList]);
            }
            AssertFramesEqual(refSignals, streamedSignals);
            Assert.Equal(queueRef, queueStream);
            Assert.Equal(stepRef, stepStream);
        }
    }

    private static unsafe nint AddressOf(ReadOnlySpan<float> span)
    {
        fixed (float* p = span) return (nint)p;
    }

    [Fact]
    public void ForEachWindowedSignalForFftRejectsInvalidArguments()
    {
        float[] pcmData = Enumerable.Repeat(0.5f, 1000).ToArray();
        bool callbackInvoked = false;
        void RecordCall(ReadOnlySpan<float> _) => callbackInvoked = true;

        {
            var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
            config.PaddingType = (PaddingType)99;
            var inputQueue = new List<float>();
            int samplesToNextStep = config.FrameLength;
            AssertStatus(StatusCode.InvalidArgument,
                () => AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, inputQueue, ref samplesToNextStep, RecordCall));
        }
        foreach (int invalidValue in new[] { 0, -1 })
        {
            {
                var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
                config.FrameLength = invalidValue;
                var inputQueue = new List<float>();
                int samplesToNextStep = 512;
                AssertStatus(StatusCode.InvalidArgument,
                    () => AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, inputQueue, ref samplesToNextStep, RecordCall));
            }
            {
                var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
                config.FftLength = invalidValue;
                var inputQueue = new List<float>();
                int samplesToNextStep = config.FrameLength;
                AssertStatus(StatusCode.InvalidArgument,
                    () => AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, inputQueue, ref samplesToNextStep, RecordCall));
            }
            {
                var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
                config.HopLength = invalidValue;
                var inputQueue = new List<float>();
                int samplesToNextStep = config.FrameLength;
                AssertStatus(StatusCode.InvalidArgument,
                    () => AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, inputQueue, ref samplesToNextStep, RecordCall));
            }
            {
                var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
                var inputQueue = new List<float>();
                int samplesToNextStep = invalidValue;
                AssertStatus(StatusCode.InvalidArgument,
                    () => AudioPreprocessorUtils.ForEachWindowedSignalForFft(config, pcmData, inputQueue, ref samplesToNextStep, RecordCall));
            }
        }
        Assert.False(callbackInvoked);
    }

    [Fact]
    public void CountFramedSegmentsMatchesGetFramedSegments()
    {
        foreach (bool semicausalPadding in new[] { false, true })
        foreach (bool bufferLastFrame in new[] { false, true })
        {
            var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
            config.SemicausalPadding = semicausalPadding;
            config.BufferLastFrame = bufferLastFrame;
            foreach (int numSamples in new[] { 0, 1, 159, 160, 161, 319, 320, 321, 480, 1000, 16000, 16001 })
            {
                // Start from the initial state of AudioPreprocessorPffft.
                var inputQueue = new List<float>();
                int samplesToNextStep = config.FrameLength;
                if (semicausalPadding)
                {
                    samplesToNextStep = config.FrameLength - config.HopLength;
                    inputQueue.AddRange(new float[config.HopLength]);
                }
                int count = AudioPreprocessorUtils.CountFramedSegments(config, numSamples, inputQueue.Count, samplesToNextStep);
                float[] pcmFrames = Enumerable.Repeat(0.5f, numSamples).ToArray();
                var segments = AudioPreprocessorUtils.GetFramedSegments(config, pcmFrames, inputQueue, ref samplesToNextStep);
                Assert.Equal(count, segments.Count);
            }
        }
    }

    [Fact]
    public void CountFramedSegmentsInvalidHopLength()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        config.HopLength = 0;
        AssertStatus(StatusCode.InvalidArgument, () => AudioPreprocessorUtils.CountFramedSegments(config, 1000, 0, 1));
    }

    [Fact]
    public void GetPreprocessedAudioDimensionsForNumSamples()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        int samplesToNextStep = config.FrameLength;
        int numFrames = AudioPreprocessorUtils.CountFramedSegments(config, 16000, 0, samplesToNextStep);
        Assert.True(numFrames > 0);

        Assert.Equal([1, numFrames, config.NumMelBins],
            AudioPreprocessorUtils.GetPreprocessedAudioDimensionsForNumSamples(config, 16000, 0, samplesToNextStep));

        config.SkipMelSpectrogramExtraction = true;
        Assert.Equal([1, numFrames, config.FrameLength],
            AudioPreprocessorUtils.GetPreprocessedAudioDimensionsForNumSamples(config, 16000, 0, samplesToNextStep));

        // Without any frame to emit, fails as Preprocess() does when mel spectrogram extraction is skipped.
        config.BufferLastFrame = true;
        AssertStatus(StatusCode.FailedPrecondition,
            () => AudioPreprocessorUtils.GetPreprocessedAudioDimensionsForNumSamples(config, 10, 0, samplesToNextStep));
    }

    [Fact]
    public void CountFramedSegmentsInvalidStateArguments()
    {
        var config = AudioPreprocessorConfig.CreateDefaultUsmConfig();
        AssertStatus(StatusCode.InvalidArgument, () => AudioPreprocessorUtils.CountFramedSegments(config, -1, 0, 1));
        AssertStatus(StatusCode.InvalidArgument, () => AudioPreprocessorUtils.CountFramedSegments(config, 1000, -1, 1));
        AssertStatus(StatusCode.InvalidArgument, () => AudioPreprocessorUtils.CountFramedSegments(config, 1000, 0, 0));
        AssertStatus(StatusCode.InvalidArgument, () => AudioPreprocessorUtils.CountFramedSegments(config, 1000, 0, -1));
    }
}
