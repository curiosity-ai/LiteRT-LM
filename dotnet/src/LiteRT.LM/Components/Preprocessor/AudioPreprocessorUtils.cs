// Port of support/preprocessor/audio_preprocessor_utils.{h,cc}: framing, Hanning windowing, pre-emphasis and FFT padding
// of PCM frames, segment counting, and the log-mel conversion shared by the audio preprocessors.
//
// Port note: the streaming framing state (input_queue, samples_to_next_step) is a List<float> and a ref int, mirroring
// the std::vector<float>& and int& that upstream updates in place. absl::FunctionRef callbacks are SpanCallback
// delegates; the span passed to them aliases a reusable buffer exactly like upstream's.
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>A callback receiving one frame (absl::FunctionRef&lt;void(absl::Span&lt;const float&gt;)&gt;).</summary>
public delegate void SpanCallback(ReadOnlySpan<float> frame);

/// <summary>audio_preprocessor_utils.h.</summary>
public static class AudioPreprocessorUtils
{
    /// <summary>ForEachFramedSegment: frames pcm_frames into segments of config.FrameLength, invoking onSegment for each
    /// full or zero-padded trailing frame while updating inputQueue and samplesToNextStep in place.</summary>
    private static void ForEachFramedSegment(AudioPreprocessorConfig config, ReadOnlySpan<float> pcmFrames, List<float> inputQueue,
        ref int samplesToNextStep, SpanCallback onSegment)
    {
        int frameLength = config.FrameLength;
        int inputStart = 0;
        while (GetNextWindowOfSamples(config, pcmFrames, ref inputStart, inputQueue, ref samplesToNextStep))
        {
            if (inputQueue.Count != frameLength)
                throw LiteRtLmException.Internal($"Input queue size is not equal to frame length: {inputQueue.Count} vs {frameLength}");
            onSegment(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(inputQueue));
        }

        if (!config.BufferLastFrame && inputQueue.Count != 0 && inputQueue.Count < frameLength)
        {
            Resize(inputQueue, frameLength);
            onSegment(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(inputQueue));
            inputQueue.Clear();
            if (config.SemicausalPadding)
            {
                samplesToNextStep = frameLength - config.HopLength;
                Resize(inputQueue, config.HopLength);
            }
            else
            {
                samplesToNextStep = frameLength;
            }
        }
    }

    /// <summary>std::vector::resize(n, 0.0f).</summary>
    internal static void Resize(List<float> list, int n)
    {
        if (n < list.Count) list.RemoveRange(n, list.Count - n);
        else while (list.Count < n) list.Add(0.0f);
    }

    /// <summary>PadOrTruncateForFft: pads or truncates the frame in place to fftLength.</summary>
    public static void PadOrTruncateForFft(int fftLength, AudioPreprocessorConfig.FftPaddingType paddingType, List<float> frame)
    {
        int inputDim = frame.Count;
        if (inputDim == fftLength) return;

        if (inputDim < fftLength)
        {
            int padAmount = fftLength - inputDim;
            if (paddingType == AudioPreprocessorConfig.FftPaddingType.Center)
            {
                int padLeft = padAmount / 2;
                int padRight = padAmount - padLeft;
                frame.InsertRange(0, new float[padLeft]);
                frame.AddRange(new float[padRight]);
            }
            else if (paddingType == AudioPreprocessorConfig.FftPaddingType.Right)
            {
                Resize(frame, fftLength);
            }
            else
            {
                throw LiteRtLmException.InvalidArgument($"Unsupported padding: {(int)paddingType}");
            }
        }
        else
        {
            int trimLeft;
            if (paddingType == AudioPreprocessorConfig.FftPaddingType.Center) trimLeft = (inputDim - fftLength) / 2;
            else if (paddingType == AudioPreprocessorConfig.FftPaddingType.Right) trimLeft = 0;
            else throw LiteRtLmException.InvalidArgument($"Unsupported padding: {(int)paddingType}");
            frame.RemoveRange(0, trimLeft);
            Resize(frame, fftLength);
        }
    }

    /// <summary>GetHanningWindow: a Hanning window of length windowLength.</summary>
    /// <remarks>Port note: upstream computes <c>0.5 - (0.5 * cos(arg * (i + shift)))</c> with a float argument. As
    /// upstream ships it (litert-lm-api 0.21.0), that <c>cos</c> is a single-precision, correctly rounded cosine (the
    /// float overload of <c>cos</c>, as libc++ declares it, with a correctly rounded cosf) whose result is widened for
    /// the double arithmetic; with it (and a correctly rounded logf in <see cref="ToLogMelSpectrogram"/>) the port
    /// reproduces the engine's log-mel spectrograms bit for bit (EngineLogMelGoldenTests: USM, Gemma 4 and a custom
    /// config). Built with GCC / libstdc++ / glibc, as the golden harness of tools/golden/audio_preprocessor builds it,
    /// it is the double <c>cos</c>: <paramref name="libstdcxxMath"/>.</remarks>
    public static float[] GetHanningWindow(int windowLength, bool usePeriodicHanning = true, bool nonZeroHanning = true,
        bool libstdcxxMath = false)
    {
        if (windowLength <= 0) return [];
        int n = usePeriodicHanning && windowLength % 2 == 0 ? windowLength : windowLength - 1;
        float arg = (float)(Math.PI * 2.0 / n);
        var hanningWindow = new float[windowLength];
        float shift = nonZeroHanning ? 0.5f : 0.0f;
        for (int i = 0; i < windowLength; ++i)
        {
            float x = arg * (i + shift);
            double cos = libstdcxxMath ? Math.Cos(x) : CorrectlyRoundedCosF(x);
            hanningWindow[i] = (float)(0.5 - 0.5 * cos);
        }
        return hanningWindow;
    }

    /// <summary>cosf, correctly rounded (the cosf of upstream's shipped build): the double cosine rounded to float.
    /// It can only differ from the exact rounding when the double result is within an ulp (2^-53) of a float midpoint.
    /// </summary>
    internal static float CorrectlyRoundedCosF(float x) => (float)Math.Cos(x);

    /// <summary>logf, correctly rounded (the logf of upstream's shipped build), like <see cref="CorrectlyRoundedCosF"/>.
    /// </summary>
    internal static float CorrectlyRoundedLogF(float x) => (float)Math.Log(x);

    /// <summary>GetNextWindowOfSamples: fills inputQueue with the next window of samples from pcmFrames; returns true if a
    /// full window is available in inputQueue.</summary>
    public static bool GetNextWindowOfSamples(AudioPreprocessorConfig config, ReadOnlySpan<float> pcmFrames, ref int inputStart,
        List<float> inputQueue, ref int samplesToNextStep)
    {
        int inputRemaining = pcmFrames.Length - inputStart;
        if (samplesToNextStep > inputRemaining)
        {
            // Copy in as many samples are left and return false, no full window.
            AddRange(inputQueue, pcmFrames[inputStart..]);
            inputStart += inputRemaining; // Increases it to input.size().
            samplesToNextStep -= inputRemaining;
            return false; // Not enough for a full window.
        }
        // Copy just enough into queue to make a new window.
        if (samplesToNextStep < config.FrameLength)
        {
            inputQueue.RemoveRange(0, inputQueue.Count - (config.FrameLength - samplesToNextStep));
            AddRange(inputQueue, pcmFrames.Slice(inputStart, samplesToNextStep));
        }
        else
        {
            inputQueue.Clear();
            AddRange(inputQueue, pcmFrames.Slice(inputStart + samplesToNextStep - config.FrameLength, config.FrameLength));
        }
        inputStart += samplesToNextStep;
        samplesToNextStep = config.HopLength; // Be ready for next step.
        return true; // Yes, input_queue now contains exactly a window-full.
    }

    private static void AddRange(List<float> list, ReadOnlySpan<float> values)
    {
        // List<T>.AddRange(ReadOnlySpan<T>) (CollectionExtensions).
        System.Collections.Generic.CollectionExtensions.AddRange(list, values);
    }

    /// <summary>GetFramedSegments: frames pcmFrames into segments according to config.</summary>
    public static List<float[]> GetFramedSegments(AudioPreprocessorConfig config, ReadOnlySpan<float> pcmFrames, List<float> inputQueue,
        ref int samplesToNextStep)
    {
        var windowedSignals = new List<float[]>();
        if (TryCountFramedSegments(config, pcmFrames.Length, inputQueue.Count, samplesToNextStep, out int expectedFrames))
            windowedSignals.Capacity = expectedFrames;
        ForEachFramedSegment(config, pcmFrames, inputQueue, ref samplesToNextStep, segment => windowedSignals.Add(segment.ToArray()));
        return windowedSignals;
    }

    private static bool TryCountFramedSegments(AudioPreprocessorConfig config, int numSamples, int inputQueueSize, int samplesToNextStep,
        out int count)
    {
        try
        {
            count = CountFramedSegments(config, numSamples, inputQueueSize, samplesToNextStep);
            return true;
        }
        catch (LiteRtLmException)
        {
            count = 0;
            return false;
        }
    }

    /// <summary>CountFramedSegments: the number of segments GetFramedSegments() produces for numSamples samples, starting
    /// from a state with inputQueueSize queued samples and samplesToNextStep, without copying any samples.</summary>
    public static int CountFramedSegments(AudioPreprocessorConfig config, int numSamples, int inputQueueSize, int samplesToNextStep)
    {
        int frameLength = config.FrameLength;
        int hopLength = config.HopLength;
        if (frameLength <= 0 || hopLength <= 0) throw LiteRtLmException.InvalidArgument("Frame length and hop length must be positive.");
        if (numSamples < 0 || inputQueueSize < 0 || samplesToNextStep <= 0)
            throw LiteRtLmException.InvalidArgument(
                "num_samples and input_queue_size must be non-negative, and samples_to_next_step must be positive.");
        // Mirrors GetNextWindowOfSamples(): every time enough samples are available to reach the next step, the queue is
        // topped up to exactly one frame.
        int numSegments = 0;
        int remainingSamples = numSamples;
        int queueSize = inputQueueSize;
        while (samplesToNextStep <= remainingSamples)
        {
            remainingSamples -= samplesToNextStep;
            queueSize = frameLength;
            samplesToNextStep = hopLength;
            ++numSegments;
        }
        queueSize += remainingSamples;
        // Mirrors the zero-padded trailing frame in GetFramedSegments().
        if (!config.BufferLastFrame && queueSize > 0 && queueSize < frameLength) ++numSegments;
        return numSegments;
    }

    /// <summary>GetPreprocessedAudioDimensionsForNumSamples: [1, num_frames, num_mel_bins] for log-mel spectrograms, or
    /// [1, num_frames, frame_length] if mel spectrogram extraction is skipped.</summary>
    public static int[] GetPreprocessedAudioDimensionsForNumSamples(AudioPreprocessorConfig config, int numSamples, int inputQueueSize,
        int samplesToNextStep)
    {
        int numFrames = CountFramedSegments(config, numSamples, inputQueueSize, samplesToNextStep);
        if (!config.SkipMelSpectrogramExtraction) return [1, numFrames, config.NumMelBins];
        // Mirrors Preprocess(), which fails without any frame to emit when mel spectrogram extraction is skipped.
        if (numFrames == 0) throw LiteRtLmException.FailedPrecondition("Not enough samples to form any frame.");
        return [1, numFrames, config.FrameLength];
    }

    /// <summary>ForEachWindowedSignalForFft: streams each FFT-ready windowed frame (scaled, pre-emphasized, Hanning-windowed
    /// and padded / truncated to config.FftLength) through onWindow using a single reusable buffer of size fft_length.</summary>
    public static void ForEachWindowedSignalForFft(AudioPreprocessorConfig config, ReadOnlySpan<float> pcmFrames, List<float> inputQueue,
        ref int samplesToNextStep, SpanCallback onWindow)
    {
        int frameLength = config.FrameLength;
        int fftLength = config.FftLength;
        int hopLength = config.HopLength;
        if (frameLength <= 0 || fftLength <= 0 || hopLength <= 0)
            throw LiteRtLmException.InvalidArgument(
                $"Frame length ({frameLength}), FFT length ({fftLength}), and hop length ({hopLength}) must be positive.");
        if (samplesToNextStep <= 0)
            throw LiteRtLmException.InvalidArgument($"samples_to_next_step ({samplesToNextStep}) must be positive.");
        var paddingType = config.PaddingType;
        if (paddingType != AudioPreprocessorConfig.FftPaddingType.Center && paddingType != AudioPreprocessorConfig.FftPaddingType.Right)
            throw LiteRtLmException.InvalidArgument($"Unsupported padding: {(int)paddingType}");

        int padLeft = 0;
        int trimLeft = 0;
        int copyLen = frameLength;
        if (frameLength < fftLength)
        {
            if (paddingType == AudioPreprocessorConfig.FftPaddingType.Center) padLeft = (fftLength - frameLength) / 2;
        }
        else if (frameLength > fftLength)
        {
            copyLen = fftLength;
            if (paddingType == AudioPreprocessorConfig.FftPaddingType.Center) trimLeft = (frameLength - fftLength) / 2;
        }

        float inputScale = config.InputScale;
        float preEmphasisFactor = config.PreEmphasisFactor;
        var scaledPcmFrames = new float[pcmFrames.Length];
        for (int i = 0; i < pcmFrames.Length; i++) scaledPcmFrames[i] = pcmFrames[i] * inputScale;

        float[] hanningWindow = GetHanningWindow(frameLength, config.PeriodicHanning, config.NonZeroHanning, config.LibstdcxxMath);
        var windowedSignal = new float[fftLength];

        // `windowedSignal` is zero-initialized once; [padLeft, padLeft + copyLen) is overwritten every frame while the
        // padding outside that range stays zero.
        void EmitFrame(ReadOnlySpan<float> rawFrame)
        {
            int startI = 0;
            if (trimLeft == 0)
            {
                float preEmphasized = rawFrame[0] * (1.0f - preEmphasisFactor);
                windowedSignal[padLeft] = preEmphasized * hanningWindow[0];
                startI = 1;
            }
            for (int i = startI; i < copyLen; ++i)
            {
                int j = trimLeft + i;
                float preEmphasized = rawFrame[j] - preEmphasisFactor * rawFrame[j - 1];
                windowedSignal[padLeft + i] = preEmphasized * hanningWindow[j];
            }
            onWindow(windowedSignal);
        }

        ForEachFramedSegment(config, scaledPcmFrames, inputQueue, ref samplesToNextStep, EmitFrame);
    }

    /// <summary>GetWindowedSignalsForFft: scaling, framing, pre-emphasis, Hanning windowing and FFT padding / truncating.</summary>
    public static List<float[]> GetWindowedSignalsForFft(AudioPreprocessorConfig config, ReadOnlySpan<float> pcmFrames, List<float> inputQueue,
        ref int samplesToNextStep)
    {
        var windowedSignals = new List<float[]>();
        if (TryCountFramedSegments(config, pcmFrames.Length, inputQueue.Count, samplesToNextStep, out int expectedFrames))
            windowedSignals.Capacity = expectedFrames;
        ForEachWindowedSignalForFft(config, pcmFrames, inputQueue, ref samplesToNextStep, window => windowedSignals.Add(window.ToArray()));
        return windowedSignals;
    }

    private static float LogF(float x, bool libstdcxxMath) => libstdcxxMath ? MathF.Log(x) : CorrectlyRoundedLogF(x);

    /// <summary>ToLogMelSpectrogram: converts power spectrograms to log mel spectrograms (appended to logMelSpectrograms).</summary>
    public static void ToLogMelSpectrogram(AudioPreprocessorConfig config, MelFilterbank melFilterbank, ReadOnlySpan<float> spectrograms,
        List<float> logMelSpectrograms)
    {
        var spectrogramsDouble = new double[spectrograms.Length];
        for (int i = 0; i < spectrograms.Length; i++) spectrogramsDouble[i] = spectrograms[i];
        int fftBins = config.FftBins;
        int frames = spectrograms.Length / fftBins;
        int numMelBins = config.NumMelBins;
        logMelSpectrograms.Capacity = Math.Max(logMelSpectrograms.Capacity, frames * numMelBins);
        var tmpLogMel = new double[numMelBins];
        float melFloor = config.MelFloor;
        for (int i = 0; i < frames; ++i)
        {
            melFilterbank.ToMelSpectrum(spectrogramsDouble.AsSpan(i * fftBins, fftBins), tmpLogMel);
            for (int j = 0; j < numMelBins; ++j)
            {
                float logMel;
                // std::log(float): logf, correctly rounded as upstream ships it (see GetHanningWindow); glibc's logf with
                // config.LibstdcxxMath, like the golden harness.
                if (config.AddFloorToMelBeforeLog) logMel = LogF((float)tmpLogMel[j] + melFloor, config.LibstdcxxMath);
                else
                {
                    // std::max(a, b) returns a unless a < b.
                    float a = LogF((float)tmpLogMel[j], config.LibstdcxxMath);
                    logMel = a < melFloor ? melFloor : a;
                }
                if (config.NormalizeMel)
                    logMel = (logMel - AudioPreprocessorConfig.UsmMelMean[j]) / AudioPreprocessorConfig.UsmMelStdDev[j];
                logMelSpectrograms.Add(logMel);
            }
        }
    }
}
