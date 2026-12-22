// Port of support/preprocessor/mel_filterbank.{h,cc}: converts a squared-magnitude spectrogram slice to a
// triangular-mel-weighted linear-magnitude filterbank (HTK-style, or librosa-compatible Slaney), and back.
//
// Port note: Initialize() logs a warning (ABSL_LOG(WARNING)) when some mel channels get almost no FFT bins; the port
// has no logging and skips the warning. The output vectors are List<double> so that ToMelSpectrum() /
// ToSquaredMagnitudeFft() can "assign" (resize and overwrite) them like upstream, including the null-pointer check.
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>MelFilterbank.</summary>
public sealed class MelFilterbank
{
    private bool _initialized;
    private int _numMelChannels;
    private double _sampleRate;
    private int _fftLength;

    // Each FFT bin b contributes to two triangular mel channels, with proportion weights_[b] going into mel channel
    // band_mapper_[b], and proportion (1 - weights_[b]) going into channel band_mapper_[b] + 1.
    private double[] _weights = [];
    private int[] _bandMapper = [];
    private double[] _channelWeightsSum = [];

    private int _startIndex; // Lowest FFT bin used to calculate mel spectrum.
    private int _endIndex; // Highest FFT bin used to calculate mel spectrum.
    private bool _slaney;
    private bool _usePower;
    private int _slaneyBins;
    private double[] _slaneyWeights = [];

    // librosa's Slaney mel scale (hz_to_mel / mel_to_hz with htk=False).
    private static double SlaneyHzToMel(double hz)
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = minLogHz / fSp;
        double logstep = Math.Log(6.4) / 27.0;
        if (hz >= minLogHz) return minLogMel + Math.Log(hz / minLogHz) / logstep;
        return hz / fSp;
    }

    private static double SlaneyMelToHz(double mel)
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = minLogHz / fSp;
        double logstep = Math.Log(6.4) / 27.0;
        if (mel >= minLogMel) return minLogHz * Math.Exp(logstep * (mel - minLogMel));
        return fSp * mel;
    }

    /// <summary>Initialize. fftLength is the number of unique FFT bins (fftsize / 2 + 1).</summary>
    public void Initialize(int fftLength, double sampleRate, int melChannelCount, double lowerFrequencyLimit, double upperFrequencyLimit)
    {
        _numMelChannels = melChannelCount;
        _sampleRate = sampleRate;
        _fftLength = fftLength;

        if (_numMelChannels < 1) throw LiteRtLmException.InvalidArgument("Number of mel filterbank channels must be positive.");
        if (_sampleRate <= 0) throw LiteRtLmException.InvalidArgument("Sample rate must be positive.");
        if (_fftLength < 2) throw LiteRtLmException.InvalidArgument("FFT length must greater than 1.");
        if (lowerFrequencyLimit < 0) throw LiteRtLmException.InvalidArgument("Lower frequency limit must be nonnegative.");
        if (upperFrequencyLimit <= lowerFrequencyLimit)
            throw LiteRtLmException.InvalidArgument(
                $"Upper frequency limit must be greater than lower frequency limit.{Fmt(lowerFrequencyLimit)} vs {Fmt(upperFrequencyLimit)}");

        double melLow = FreqToMel(lowerFrequencyLimit);
        double melHi = FreqToMel(upperFrequencyLimit);
        double melSpacing = (melHi - melLow) / (_numMelChannels + 1);

        // Always exclude DC; emulate HTK.
        double hzPerSbin = _sampleRate / (2.0 * (_fftLength - 1));
        _startIndex = (int)(1.5 + lowerFrequencyLimit / hzPerSbin);
        _endIndex = (int)(upperFrequencyLimit / hzPerSbin);

        _channelWeightsSum = new double[_numMelChannels];
        _bandMapper = new int[_fftLength];
        _weights = new double[_fftLength];
        for (int i = 0; i < _fftLength; ++i)
        {
            if (i < _startIndex || i > _endIndex)
            {
                _bandMapper[i] = -2; // Indicate an unused Fourier coefficient.
                _weights[i] = 0.0;
            }
            else
            {
                double melPosition = (FreqToMel(i * hzPerSbin) - melLow) / melSpacing - 1;
                int channel = (int)Math.Ceiling(melPosition) - 1;
                _bandMapper[i] = channel;
                if (channel < -2 || channel >= _numMelChannels) throw LiteRtLmException.Internal($"Invalid mel channel: {channel}");
                _weights[i] = 1.0 - (melPosition - channel);

                // Accumulate the sum of all the weights pertaining to a channel.
                if (channel + 1 < _numMelChannels) _channelWeightsSum[channel + 1] += 1.0 - _weights[i]; // Left side of triangle.
                if (channel >= 0) _channelWeightsSum[channel] += _weights[i]; // Right side of the triangle.
            }
        }
        // Upstream logs a warning for channels whose weight sum is < 0.5 (see the port note above).
        _slaney = false;
        _initialized = true;
    }

    /// <summary>InitializeSlaney: a librosa-compatible filterbank (Slaney mel scale, fractional triangle weights, Slaney
    /// area normalization). usePower sums squared magnitudes instead of magnitudes.</summary>
    public void InitializeSlaney(int fftLength, double sampleRate, int melChannelCount, double lowerFrequencyLimit,
        double upperFrequencyLimit, bool usePower)
    {
        if (melChannelCount < 1 || sampleRate <= 0 || fftLength < 2 || lowerFrequencyLimit < 0 || upperFrequencyLimit <= lowerFrequencyLimit)
            throw LiteRtLmException.InvalidArgument("Invalid Slaney mel filterbank config.");
        _numMelChannels = melChannelCount;
        _sampleRate = sampleRate;
        _fftLength = fftLength;
        // `fft_length` here is the number of spectrum bins handed to ToMelSpectrum (n_fft / 2 + 1).
        _slaneyBins = fftLength;
        int nFft = 2 * (fftLength - 1);
        double melLo = SlaneyHzToMel(lowerFrequencyLimit);
        double melHi = SlaneyHzToMel(upperFrequencyLimit);
        var hz = new double[_numMelChannels + 2];
        for (int i = 0; i < _numMelChannels + 2; ++i) hz[i] = SlaneyMelToHz(melLo + (melHi - melLo) * i / (_numMelChannels + 1));
        _slaneyWeights = new double[(long)_numMelChannels * _slaneyBins];
        for (int m = 0; m < _numMelChannels; ++m)
        {
            double enorm = 2.0 / (hz[m + 2] - hz[m]);
            for (int k = 0; k < _slaneyBins; ++k)
            {
                double f = (double)k * sampleRate / nFft;
                double lower = (f - hz[m]) / (hz[m + 1] - hz[m]);
                double upper = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1]);
                double w = Math.Max(0.0, Math.Min(lower, upper));
                _slaneyWeights[(long)m * _slaneyBins + k] = w * enorm;
            }
        }
        _startIndex = 0;
        _endIndex = _slaneyBins - 1;
        _slaney = true;
        _usePower = usePower;
        _initialized = true;
    }

    /// <summary>ToMelSpectrum: square root of the squared-magnitude FFT, summed under triangular windows; the result is
    /// num_mel_channels values in mel.</summary>
    public void ToMelSpectrum(ReadOnlySpan<double> squaredMagnitudeFft, List<double>? mel)
    {
        if (!_initialized) throw LiteRtLmException.Internal("Mel Filterbank not initialized.");
        if (mel is null) throw LiteRtLmException.InvalidArgument("mel output pointer must not be null.");
        if (_slaney)
        {
            ToMelSpectrumSlaney(squaredMagnitudeFft, mel);
            return;
        }
        if (squaredMagnitudeFft.Length <= _endIndex) throw LiteRtLmException.Internal("FFT too short to compute filterbank");

        // Ensure mel is right length and reset all values.
        Assign(mel, _numMelChannels, 0.0);
        for (int i = _startIndex; i <= _endIndex; i++) // For each FFT bin
        {
            double specVal = Math.Sqrt(squaredMagnitudeFft[i]);
            double weighted = specVal * _weights[i];
            int channel = _bandMapper[i];
            if (channel >= 0) mel[channel] += weighted; // Right side of triangle, downward slope
            channel++;
            if (channel < _numMelChannels) mel[channel] += specVal - weighted; // Left side of triangle
        }
    }

    /// <summary>ToMelSpectrum into an array of num_mel_channels values (the preprocessors' hot path).</summary>
    internal void ToMelSpectrum(ReadOnlySpan<double> squaredMagnitudeFft, Span<double> mel)
    {
        if (!_initialized) throw LiteRtLmException.Internal("Mel Filterbank not initialized.");
        if (_slaney)
        {
            ToMelSpectrumSlaney(squaredMagnitudeFft, mel);
            return;
        }
        if (squaredMagnitudeFft.Length <= _endIndex) throw LiteRtLmException.Internal("FFT too short to compute filterbank");
        mel[.._numMelChannels].Clear();
        for (int i = _startIndex; i <= _endIndex; i++)
        {
            double specVal = Math.Sqrt(squaredMagnitudeFft[i]);
            double weighted = specVal * _weights[i];
            int channel = _bandMapper[i];
            if (channel >= 0) mel[channel] += weighted;
            channel++;
            if (channel < _numMelChannels) mel[channel] += specVal - weighted;
        }
    }

    private void ToMelSpectrumSlaney(ReadOnlySpan<double> squaredMagnitudeFft, List<double> mel)
    {
        var result = new double[_numMelChannels];
        ToMelSpectrumSlaney(squaredMagnitudeFft, result);
        mel.Clear();
        mel.AddRange(result);
    }

    private void ToMelSpectrumSlaney(ReadOnlySpan<double> squaredMagnitudeFft, Span<double> mel)
    {
        if (squaredMagnitudeFft.Length < _slaneyBins) throw LiteRtLmException.Internal("FFT too short to compute filterbank");
        double[]? linearMag = null;
        if (!_usePower)
        {
            linearMag = new double[_slaneyBins];
            for (int k = 0; k < _slaneyBins; ++k) linearMag[k] = Math.Sqrt(squaredMagnitudeFft[k]);
        }
        ReadOnlySpan<double> spec = _usePower ? squaredMagnitudeFft : linearMag;
        for (int m = 0; m < _numMelChannels; ++m)
        {
            ReadOnlySpan<double> w = _slaneyWeights.AsSpan(m * _slaneyBins, _slaneyBins);
            double acc = 0.0;
            for (int k = 0; k < _slaneyBins; ++k) acc += w[k] * spec[k];
            mel[m] = acc;
        }
    }

    /// <summary>ToSquaredMagnitudeFft: estimates the squared-magnitude spectrogram slice of a mel spectrum (fft_length
    /// values).</summary>
    public void ToSquaredMagnitudeFft(ReadOnlySpan<double> mel, List<double>? squaredMagnitudeFft)
    {
        if (!_initialized) throw LiteRtLmException.Internal("Mel Filterbank not initialized.");
        if (_slaney) throw LiteRtLmException.Unimplemented("ToSquaredMagnitudeFft is not supported for Slaney mel filterbanks.");
        if (squaredMagnitudeFft is null) throw LiteRtLmException.InvalidArgument("squared_magnitude_fft output pointer must not be null.");
        if (mel.Length != _numMelChannels) throw LiteRtLmException.Internal("Mel size does not match number of mel channels.");

        // Ensure squared-magnitude FFT is right length and reset all values.
        Assign(squaredMagnitudeFft, _fftLength, 0.0);

        // fft[i] ~ (weights_[i] * mel[c] / channel_weights_sum_[c] +
        //          (1 - weights_[i]) * mel[c + 1] / channel_weights_sum_[c + 1]) ^ 2
        for (int i = _startIndex; i <= _endIndex; ++i)
        {
            int channel = _bandMapper[i];
            if (channel + 1 < _numMelChannels)
                squaredMagnitudeFft[i] += (1 - _weights[i]) * mel[channel + 1] / _channelWeightsSum[channel + 1]; // Left side of triangle.
            if (channel >= 0)
                squaredMagnitudeFft[i] += _weights[i] * mel[channel] / _channelWeightsSum[channel]; // Right side of the triangle.
            // Squared magnitude.
            squaredMagnitudeFft[i] *= squaredMagnitudeFft[i];
        }
    }

    private static double FreqToMel(double freq) => 1127.0 * Math.Log(1.0 + freq / 700.0);

    private static void Assign(List<double> list, int count, double value)
    {
        list.Clear();
        for (int i = 0; i < count; i++) list.Add(value);
    }

    /// <summary>absl::StrCat formatting of a double (%.6g).</summary>
    private static string Fmt(double v) => v.ToString("G6", System.Globalization.CultureInfo.InvariantCulture).ToLowerInvariant();
}
