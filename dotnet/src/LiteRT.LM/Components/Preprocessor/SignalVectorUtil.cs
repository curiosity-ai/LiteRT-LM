// Port of support/preprocessor/signal_vector_util.h: one-pole smoothers for 1D (audio) signals.
//
// Port note: upstream's smoothers are templates over reversible containers of real or complex samples; the port
// provides the float and double (real) instantiations over spans, which are what the preprocessors and tests use.
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>signal_vector_util.h.</summary>
public static class SignalVectorUtil
{
    /// <summary>SmootherCoefficientFromScale: the coefficient of the smoothers, where scale is the standard deviation (in
    /// samples) of the approximately-Gaussian impulse response of the 4-pass smoother.</summary>
    public static float SmootherCoefficientFromScale(float scale)
    {
        if (scale <= 0.01) return 1.0f; // Negligible smoothing requested.
        float t = scale * scale; // Kernel variance, TP Lindeberg's t notation.
        // C++: std::sqrt(powf(1.0 + 2.0 / t, 2) - 1.0) - 2.0 / t, with powf's argument narrowed to float.
        float p = MathF.Pow((float)(1.0 + 2.0 / t), 2);
        float coefficient = (float)(Math.Sqrt(p - 1.0) - 2.0 / t);
        return coefficient;
    }

    /// <summary>ForwardSmoothVector: a causal one-pole smoother; updates state.</summary>
    public static void ForwardSmoothVector(float coefficient, ref float state, Span<float> signal)
    {
        float localState = state;
        for (int i = 0; i < signal.Length; i++)
        {
            localState += coefficient * (signal[i] - localState);
            signal[i] = localState;
        }
        state = localState;
    }

    /// <summary>BackwardSmoothVector: the one-pole smoother run in reverse; updates state.</summary>
    public static void BackwardSmoothVector(float coefficient, ref float state, Span<float> signal)
    {
        float localState = state;
        for (int i = signal.Length - 1; i >= 0; i--)
        {
            localState += coefficient * (signal[i] - localState);
            signal[i] = localState;
        }
        state = localState;
    }

    /// <summary>SmoothVector: a Gaussian-like zero-phase smoother made of two forward and two backward passes.</summary>
    public static void SmoothVector(float coefficient, Span<float> signal)
    {
        float state = signal[0];
        for (int count = 0; count < 2; ++count)
        {
            state *= 1.0f - coefficient; // A compromise starting edge state.
            ForwardSmoothVector(coefficient, ref state, signal);
            state *= 1.0f - coefficient; // A compromise ending edge state.
            BackwardSmoothVector(coefficient, ref state, signal);
        }
    }
    /// <summary>ForwardSmoothVector over doubles (the std::vector&lt;double&gt; instantiation).</summary>
    public static void ForwardSmoothVector(float coefficient, ref double state, Span<double> signal)
    {
        double localState = state;
        for (int i = 0; i < signal.Length; i++)
        {
            localState += coefficient * (signal[i] - localState);
            signal[i] = localState;
        }
        state = localState;
    }

    /// <summary>BackwardSmoothVector over doubles.</summary>
    public static void BackwardSmoothVector(float coefficient, ref double state, Span<double> signal)
    {
        double localState = state;
        for (int i = signal.Length - 1; i >= 0; i--)
        {
            localState += coefficient * (signal[i] - localState);
            signal[i] = localState;
        }
        state = localState;
    }

    /// <summary>SmoothVector over doubles.</summary>
    public static void SmoothVector(float coefficient, Span<double> signal)
    {
        double state = signal[0];
        for (int count = 0; count < 2; ++count)
        {
            state *= 1.0f - coefficient;
            ForwardSmoothVector(coefficient, ref state, signal);
            state *= 1.0f - coefficient;
            BackwardSmoothVector(coefficient, ref state, signal);
        }
    }
}
