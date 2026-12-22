// Port of support/preprocessor/signal_vector_util_test.cc.
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SignalVectorUtilTests
{
    private const double MSqrt2 = 1.41421356237309504880;

    private static void AssertNear(double expected, double actual, double tolerance) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected} but got {actual}");

    [Fact]
    public void SmootherCoefficientFromScale()
    {
        // scale1 is the smoothing scale of one forward/backward pass. The net smoothing scale is scale1 * sqrt(2.0).
        float scale1 = 2;
        float coefficient = SignalVectorUtil.SmootherCoefficientFromScale((float)(scale1 * MSqrt2));
        // This is one coincidentally simple value that we know:
        AssertNear(1 / scale1, coefficient, 1e-6);
        // Other values we can bound:
        scale1 = 1;
        coefficient = SignalVectorUtil.SmootherCoefficientFromScale((float)(scale1 * MSqrt2));
        Assert.True(coefficient < 1 / scale1);
        scale1 = 4;
        coefficient = SignalVectorUtil.SmootherCoefficientFromScale((float)(scale1 * MSqrt2));
        Assert.True(coefficient > 1 / scale1);
        // Small-scale approximation.
        scale1 = 0.1f;
        coefficient = SignalVectorUtil.SmootherCoefficientFromScale((float)(scale1 * MSqrt2));
        AssertNear(1.0 - 0.5 * scale1 * scale1, coefficient, 1e-4);
        // Large-scale approximation.
        scale1 = 1000;
        coefficient = SignalVectorUtil.SmootherCoefficientFromScale((float)(scale1 * MSqrt2));
        AssertNear(Math.Sqrt(2.0) / scale1, coefficient, 1e-4);
    }

    [Fact]
    public void ForwardSmoothVector()
    {
        float[] v1 = [0, 0, 1, 0, 0]; // Impulse input.
        float state = 1; // initial_state
        SignalVectorUtil.ForwardSmoothVector(0.5f, ref state, v1);
        Assert.Equal(0.5f, v1[0]); // initial_state * coefficient.
        Assert.Equal(0.25f, v1[1]); // Decay by factor 0.5.
        Assert.Equal(0.5f + 0.125f, v1[2]); // The impulse comes in here.
        Assert.Equal(v1[2] / 2, v1[3]);
        Assert.Equal(v1[3] / 2, v1[4]);
        Assert.Equal(v1[4], state); // Final state is last value stored.
    }

    [Fact]
    public void BackwardSmoothVector()
    {
        float[] v1 = [0, 0, 1, 0, 0]; // Impulse input.
        float state = 1;
        SignalVectorUtil.BackwardSmoothVector(0.5f, ref state, v1);
        // Just reversed indices from the ForwardSmoother test.
        Assert.Equal(0.5f, v1[4]);
        Assert.Equal(0.25f, v1[3]);
        Assert.Equal(0.5f + 0.125f, v1[2]);
        Assert.Equal(v1[2] / 2, v1[1]);
        Assert.Equal(v1[1] / 2, v1[0]);
        Assert.Equal(v1[0], state);
    }

    [Fact]
    public void SmoothVector()
    {
        float[] v1 = [0, 0, 0, 1, 0, 0, 0];
        SignalVectorUtil.SmoothVector(0.5f, v1);
        float[] expectedHalf = [0.07f, 0.105f, 0.15f, 0.19f];
        for (int i = 0; i < expectedHalf.Length; ++i)
        {
            // Expect the result to be pretty nearly symmetric.
            AssertNear(expectedHalf[i], v1[i], 5e-3);
            AssertNear(v1[v1.Length - 1 - i], v1[i], 3e-3);
        }
        // std::accumulate(v1.begin(), v1.end(), 0.0) sums in double.
        AssertNear(0.83, v1.Aggregate(0.0, (a, x) => a + x), 5e-3);
        // Try more room to allow sum to be closer to 1.
        float[] v2 = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        SignalVectorUtil.SmoothVector(0.5f, v2);
        AssertNear(0.97, v2.Aggregate(0.0, (a, x) => a + x), 5e-3);
    }
}
