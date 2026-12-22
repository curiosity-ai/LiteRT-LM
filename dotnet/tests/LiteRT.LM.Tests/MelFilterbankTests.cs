// Port of support/preprocessor/mel_filterbank_test.cc.
//
// Port note: InverseIsCloseToOriginal draws its random mel values with absl::BitGen (unseeded); the port uses a fixed
// System.Random seed. The test checks a statistical bound that holds for any draw.
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class MelFilterbankTests
{
    private static void AssertNear(double expected, double actual, double tolerance) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected} but got {actual}");

    private static double[] OneBased(int n) => [.. Enumerable.Range(1, n).Select(i => (double)i)];

    [Fact]
    public void AgreesWithPythonGoldenValues()
    {
        // Golden values are from an independent Python Mel implementation.
        var filterbank = new MelFilterbank();
        double[] input = OneBased(513);
        const int channelCount = 20;
        filterbank.Initialize(input.Length, sampleRate: 22050, channelCount, lowerFrequencyLimit: 20.0, upperFrequencyLimit: 4000.0);
        var output = new List<double>();
        filterbank.ToMelSpectrum(input, output);
        double[] expected =
        [
            7.38894574, 10.30330648, 13.72703292, 17.24158686, 21.35253118,
            25.77781089, 31.30624108, 37.05877236, 43.9436536, 51.80306637,
            60.79867148, 71.14363376, 82.90910141, 96.50069158, 112.08428368,
            129.96721968, 150.4277597, 173.74997634, 200.86037462, 231.59802942,
        ];
        Assert.Equal(channelCount, output.Count);
        for (int i = 0; i < channelCount; ++i) AssertNear(expected[i], output[i], 1e-04);
    }

    [Fact]
    public void IgnoresExistingContentOfOutputVector()
    {
        // Test for bug where the output vector was not cleared before accumulating next frame's weighted spectral values.
        var filterbank = new MelFilterbank();
        const int sampleCount = 513;
        const int channelCount = 20;
        filterbank.Initialize(sampleCount, sampleRate: 22050, channelCount, lowerFrequencyLimit: 20.0, upperFrequencyLimit: 4000.0);
        var output = new List<double>();

        // First call with nonzero input value, and an empty output vector, will resize the output and fill it with the
        // correct, nonzero outputs.
        filterbank.ToMelSpectrum(Enumerable.Repeat(1.0, sampleCount).ToArray(), output);
        Assert.All(output, v => Assert.True(v > 0.0));

        // Second call with zero input should also generate zero output.
        filterbank.ToMelSpectrum(new double[sampleCount], output);
        Assert.All(output, v => Assert.Equal(0.0, v));

        // Perform similar test for Invert().
        output.Clear();
        output.AddRange(Enumerable.Repeat(1.0, sampleCount));
        filterbank.ToSquaredMagnitudeFft(new double[channelCount], output);
        Assert.All(output, v => Assert.Equal(0.0, v));
    }

    [Fact]
    public void LowerEdgeAtZeroIsOk()
    {
        // Original code objected to lower_frequency_edge == 0, but it's OK really.
        var filterbank = new MelFilterbank();
        double[] input = OneBased(513);
        const int channelCount = 20;
        filterbank.Initialize(input.Length, sampleRate: 22050, channelCount, lowerFrequencyLimit: 0.0, upperFrequencyLimit: 4000.0);
        var output = new List<double>();
        filterbank.ToMelSpectrum(input, output);
        Assert.Equal(channelCount, output.Count);
        foreach (double v in output)
        {
            float t = (float)v;
            Assert.False(float.IsNaN(t) || float.IsInfinity(t));
        }
        // Golden values for min_frequency=0.0 from mfcc_mel.py.
        double[] expected =
        [
            6.55410799, 9.56411605, 13.01286477, 16.57608704, 20.58962488,
            25.13380881, 30.52101218, 36.27805982, 43.40116347, 51.30065013,
            60.04552778, 70.85208474, 82.60955902, 96.41872603, 112.26929653,
            130.46661761, 151.28700221, 175.39139009, 202.84483315, 234.63080493,
        ];
        for (int i = 0; i < channelCount; ++i) AssertNear(expected[i], output[i], 1e-4);
    }

    [Fact]
    public void UpperEdgeAtFftBintIsOk()
    {
        // Test for bug where the upper frequency limit falls on an FFT bin.
        const int sampleCount = 257; // An FFT size of 512.
        const int channelCount = 40;
        const int sampleRateHz = 16000;
        const double lowerFrequencyLimit = 125.0;
        // The frequency resolution is 16kHz / 512 = 31.25Hz and 7.5kHz / 31.25Hz = 240.
        const double upperFrequencyLimit = 7500.0;
        var filterbank = new MelFilterbank();
        filterbank.Initialize(sampleCount, sampleRateHz, channelCount, lowerFrequencyLimit, upperFrequencyLimit);
        var output = new List<double>();
        filterbank.ToMelSpectrum(new double[sampleCount], output);
        Assert.Equal(channelCount, output.Count);
    }

    [Fact]
    public void InverseIsCloseToOriginal()
    {
        var filterbank = new MelFilterbank();
        const int fftLength = 513;
        const int channelCount = 20;
        const double maxFractionalError = 0.08;
        var melFilterbank = new double[channelCount];
        var estimatedSquaredMagnitudeFft = new List<double>();
        var recomputedMelFilterbank = new List<double>();
        filterbank.Initialize(fftLength, sampleRate: 22050, channelCount, lowerFrequencyLimit: 20.0, upperFrequencyLimit: 4000.0);

        // Test with all mel bins equal to zero.
        filterbank.ToSquaredMagnitudeFft(melFilterbank, estimatedSquaredMagnitudeFft);
        filterbank.ToMelSpectrum(estimatedSquaredMagnitudeFft.ToArray(), recomputedMelFilterbank);
        Assert.All(recomputedMelFilterbank, v => Assert.Equal(0.0, v));

        // Generate array of smoothed random mel values.
        var gen = new Random(12345);
        for (int i = 1; i < channelCount - 1; ++i) melFilterbank[i] = gen.NextDouble();
        SignalVectorUtil.SmoothVector(SignalVectorUtil.SmootherCoefficientFromScale(2.0f), melFilterbank);

        filterbank.ToSquaredMagnitudeFft(melFilterbank, estimatedSquaredMagnitudeFft);
        filterbank.ToMelSpectrum(estimatedSquaredMagnitudeFft.ToArray(), recomputedMelFilterbank);

        double absoluteErrorSum = 0.0;
        double melChannelSum = 0.0;
        for (int i = 0; i < channelCount; ++i)
        {
            absoluteErrorSum += Math.Abs(melFilterbank[i] - recomputedMelFilterbank[i]);
            melChannelSum += melFilterbank[i];
        }
        Assert.True(absoluteErrorSum < maxFractionalError * melChannelSum);
    }

    [Fact]
    public void InitializeSlaneyWithPowerSpectrum()
    {
        var filterbank = new MelFilterbank();
        const int sampleCount = 201; // n_fft = 400
        const int channelCount = 80;
        filterbank.InitializeSlaney(sampleCount, sampleRate: 16000.0, channelCount, lowerFrequencyLimit: 0.0, upperFrequencyLimit: 8000.0,
            usePower: true);
        var output1 = new List<double>();
        filterbank.ToMelSpectrum(Enumerable.Repeat(1.0, sampleCount).ToArray(), output1);
        Assert.Equal(channelCount, output1.Count);
        Assert.All(output1, v => Assert.True(v > 0.0));

        // With power_spectrum=true, ToMelSpectrum is linear in the squared-magnitude input (no internal sqrt).
        var output4 = new List<double>();
        filterbank.ToMelSpectrum(Enumerable.Repeat(4.0, sampleCount).ToArray(), output4);
        Assert.Equal(channelCount, output4.Count);
        for (int i = 0; i < channelCount; ++i) AssertNear(4.0 * output1[i], output4[i], 1e-6);

        Assert.ThrowsAny<LiteRtLmException>(() => filterbank.ToSquaredMagnitudeFft(output1.ToArray(), new List<double>()));
    }

    [Fact]
    public void InitializeSlaneyWithMagnitudeSpectrum()
    {
        var filterbank = new MelFilterbank();
        const int sampleCount = 201; // n_fft = 400
        const int channelCount = 80;
        filterbank.InitializeSlaney(sampleCount, sampleRate: 16000.0, channelCount, lowerFrequencyLimit: 0.0, upperFrequencyLimit: 8000.0,
            usePower: false);
        var output1 = new List<double>();
        filterbank.ToMelSpectrum(Enumerable.Repeat(1.0, sampleCount).ToArray(), output1);
        Assert.Equal(channelCount, output1.Count);
        Assert.All(output1, v => Assert.True(v > 0.0));

        // With use_power=false, ToMelSpectrum takes sqrt of the squared-magnitude input, so scaling input by 4 scales
        // output by 2.
        var output4 = new List<double>();
        filterbank.ToMelSpectrum(Enumerable.Repeat(4.0, sampleCount).ToArray(), output4);
        Assert.Equal(channelCount, output4.Count);
        for (int i = 0; i < channelCount; ++i) AssertNear(2.0 * output1[i], output4[i], 1e-6);
    }
}
