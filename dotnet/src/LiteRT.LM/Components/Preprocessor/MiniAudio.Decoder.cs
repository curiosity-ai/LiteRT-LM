// Port of the parts of miniaudio 0.11.22 that AudioPreprocessorMiniAudio's decoding uses: ma_decoder (ma_decoder_init_memory
// with an f32 / mono / fixed-rate output config, ma_decoder_get_length_in_pcm_frames, ma_decoder_read_pcm_frames), the
// ma_data_converter it sets up (f32 in, f32 out, the mono-out channel converter, the linear resampler), and
// ma_linear_resampler with its low-pass filter (ma_lpf of order MA_DEFAULT_RESAMPLER_LPF_ORDER = 4: two ma_lpf2 biquads,
// transposed direct form 2, f32), plus ma_calculate_frame_count_after_resampling.
//
// Port note: miniaudio tries its WAV, FLAC and MP3 backends in that order (first through their memory entry points, then
// again through its read/seek abstraction). The port tries WAV and FLAC; MP3 decoding (dr_mp3) is not ported, so
// non-WAV/FLAC input fails like an undecodable file does upstream, with MA_INVALID_FILE (the error dr_mp3's backend reports).
// The backends always produce f32 (the decoder passes its output format as the preferred backend format), so the data
// converter never needs a format conversion.
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>ma_biquad (f32, transposed direct form 2).</summary>
internal sealed class MaBiquad
{
    private readonly float _b0, _b1, _b2, _a1, _a2;
    private readonly float[] _r1, _r2;

    public MaBiquad(int channels, double b0, double b1, double b2, double a0, double a1, double a2)
    {
        // Normalize (ma_biquad_reinit).
        _b0 = (float)(b0 / a0);
        _b1 = (float)(b1 / a0);
        _b2 = (float)(b2 / a0);
        _a1 = (float)(a1 / a0);
        _a2 = (float)(a2 / a0);
        _r1 = new float[channels];
        _r2 = new float[channels];
    }

    /// <summary>ma_biquad_process_pcm_frame_f32__direct_form_2_transposed (in place).</summary>
    public void ProcessFrame(Span<float> frame)
    {
        for (int c = 0; c < frame.Length; c += 1)
        {
            float r1 = _r1[c];
            float r2 = _r2[c];
            float x = frame[c];
            float y = _b0 * x + r1;
            r1 = _b1 * x - _a1 * y + r2;
            r2 = _b2 * x - _a2 * y;
            frame[c] = y;
            _r1[c] = r1;
            _r2[c] = r2;
        }
    }
}

/// <summary>ma_lpf of an even order: order / 2 second-order sections with Butterworth Q values.</summary>
/// <remarks>Port note: the resampler always uses order 4, so the first-order section (ma_lpf1) of odd orders is not ported.</remarks>
internal sealed class MaLpf
{
    private const double PiD = 3.14159265358979323846; // MA_PI_D
    private readonly MaBiquad[] _lpf2;

    public MaLpf(int channels, int sampleRate, double cutoffFrequency, int order)
    {
        // ma_lpf_calculate_sub_lpf_counts: lpf1Count = order % 2, lpf2Count = order / 2.
        if (order % 2 != 0) throw LiteRtLmException.Unimplemented("Odd-order low-pass filters are not ported.");
        int lpf2Count = order / 2;
        _lpf2 = new MaBiquad[lpf2Count];
        for (int i = 0; i < lpf2Count; i++)
        {
            // Tempting to use 0.707107, but won't result in a Butterworth filter if the order is > 2. (Even order.)
            double a = (1 + i * 2) * (PiD / (order * 2));
            double q = 1 / (2 * Math.Cos(a));
            if (q == 0) q = 0.707107; // ma_lpf2_config_init
            // ma_lpf2__get_biquad_config
            double w = 2 * PiD * cutoffFrequency / sampleRate;
            double s = Math.Sin(w);
            double c = Math.Cos(w);
            double alpha = s / (2 * q);
            _lpf2[i] = new MaBiquad(channels, (1 - c) / 2, 1 - c, (1 - c) / 2, 1 + alpha, -2 * c, 1 - alpha);
        }
    }

    /// <summary>ma_lpf_process_pcm_frame_f32 (in place).</summary>
    public void ProcessFrame(Span<float> frame)
    {
        foreach (var bq in _lpf2) bq.ProcessFrame(frame);
    }
}

/// <summary>ma_linear_resampler (f32, lpfOrder = 4, lpfNyquistFactor = 1).</summary>
internal sealed class MaLinearResampler
{
    private const int LpfOrder = 4; // ma_min(MA_DEFAULT_RESAMPLER_LPF_ORDER, MA_MAX_FILTER_ORDER)
    private readonly int _channels;
    private readonly uint _sampleRateIn; // Simplified by the gcf.
    private readonly uint _sampleRateOut;
    private readonly uint _inAdvanceInt;
    private readonly uint _inAdvanceFrac;
    private ulong _inTimeInt;
    private uint _inTimeFrac;
    private readonly float[] _x0;
    private readonly float[] _x1;
    private readonly MaLpf _lpf;

    public MaLinearResampler(int channels, uint sampleRateIn, uint sampleRateOut)
    {
        _channels = channels;
        _x0 = new float[channels];
        _x1 = new float[channels];
        // ma_linear_resampler_set_rate_internal
        uint gcf = Gcf(sampleRateIn, sampleRateOut);
        _sampleRateIn = sampleRateIn / gcf;
        _sampleRateOut = sampleRateOut / gcf;
        uint lpfSampleRate = Math.Max(_sampleRateIn, _sampleRateOut);
        double lpfCutoffFrequency = Math.Min(_sampleRateIn, _sampleRateOut) * 0.5 * 1;
        _lpf = new MaLpf(channels, (int)lpfSampleRate, lpfCutoffFrequency, LpfOrder);
        _inAdvanceInt = _sampleRateIn / _sampleRateOut;
        _inAdvanceFrac = _sampleRateIn % _sampleRateOut;
        // ma_linear_resampler_adjust_timer_for_new_rate with a zero timer is a no-op.
        _inTimeInt = 1; // Set this to one to force an input sample to always be loaded for the first output frame.
        _inTimeFrac = 0;
    }

    /// <summary>ma_gcf_u32.</summary>
    private static uint Gcf(uint a, uint b)
    {
        for (;;)
        {
            if (b == 0) break;
            uint t = a;
            a = b;
            b = t % a;
        }
        return a;
    }

    private void InterpolateFrame(Span<float> frameOut)
    {
        float a = (float)_inTimeFrac / _sampleRateOut;
        for (int c = 0; c < _channels; c += 1)
        {
            // ma_mix_f32_fast
            float r0 = _x1[c] - _x0[c];
            float r1 = r0 * a;
            frameOut[c] = _x0[c] + r1;
        }
    }

    /// <summary>ma_linear_resampler_process_pcm_frames (f32): consumes up to frameCountIn frames, produces up to
    /// frameCountOut frames.</summary>
    public void Process(ReadOnlySpan<float> framesIn, ref ulong frameCountIn, Span<float> framesOut, ref ulong frameCountOut)
    {
        bool downsample = _sampleRateIn > _sampleRateOut;
        ulong framesProcessedIn = 0;
        ulong framesProcessedOut = 0;
        int inPos = 0, outPos = 0;
        while (framesProcessedOut < frameCountOut)
        {
            // Before interpolating we need to load the buffers.
            while (_inTimeInt > 0 && frameCountIn > framesProcessedIn)
            {
                for (int c = 0; c < _channels; c += 1)
                {
                    _x0[c] = _x1[c];
                    _x1[c] = framesIn[inPos + c];
                }
                inPos += _channels;
                // Filter (downsampling filters the input). Not applied if the sample rates are the same.
                if (downsample && _sampleRateIn != _sampleRateOut) _lpf.ProcessFrame(_x1);
                framesProcessedIn += 1;
                _inTimeInt -= 1;
            }
            if (_inTimeInt > 0) break; // Ran out of input data.

            Span<float> frameOut = framesOut.Slice(outPos, _channels);
            InterpolateFrame(frameOut);
            // Upsampling filters the output.
            if (!downsample && _sampleRateIn != _sampleRateOut) _lpf.ProcessFrame(frameOut);
            outPos += _channels;
            framesProcessedOut += 1;

            // Advance time forward.
            _inTimeInt += _inAdvanceInt;
            _inTimeFrac += _inAdvanceFrac;
            if (_inTimeFrac >= _sampleRateOut)
            {
                _inTimeFrac -= _sampleRateOut;
                _inTimeInt += 1;
            }
        }
        frameCountIn = framesProcessedIn;
        frameCountOut = framesProcessedOut;
    }

    /// <summary>ma_linear_resampler_get_required_input_frame_count.</summary>
    public ulong GetRequiredInputFrameCount(ulong outputFrameCount)
    {
        if (outputFrameCount == 0) return 0;
        // Any whole input frames are consumed before the first output frame is generated.
        ulong inputFrameCount = _inTimeInt;
        outputFrameCount -= 1;
        // The rest of the output frames can be calculated in constant time.
        inputFrameCount += outputFrameCount * _inAdvanceInt;
        inputFrameCount += (_inTimeFrac + outputFrameCount * _inAdvanceFrac) / _sampleRateOut;
        return inputFrameCount;
    }

    /// <summary>ma_linear_resampler_get_expected_output_frame_count.</summary>
    public ulong GetExpectedOutputFrameCount(ulong inputFrameCount)
    {
        ulong outputFrameCount = inputFrameCount * _sampleRateOut / _sampleRateIn;
        ulong preliminaryInputFrameCountFromFrac = (_inTimeFrac + outputFrameCount * _inAdvanceFrac) / _sampleRateOut;
        ulong preliminaryInputFrameCount = _inTimeInt + outputFrameCount * _inAdvanceInt + preliminaryInputFrameCountFromFrac;
        if (preliminaryInputFrameCount <= inputFrameCount) outputFrameCount += 1;
        return outputFrameCount;
    }
}

/// <summary>ma_decoder with an f32 output format (and the ma_data_converter it creates).</summary>
internal sealed class MaDecoder
{
    private const int DataConverterStackBufferSize = 4096; // MA_DATA_CONVERTER_STACK_BUFFER_SIZE

    private readonly IMaDataSource _backend;
    private readonly int _outputChannels;
    private readonly uint _outputSampleRate;
    private readonly bool _hasChannelConverter;
    private readonly MaLinearResampler? _resampler;

    private MaDecoder(IMaDataSource backend, int outputChannels, uint outputSampleRate)
    {
        _backend = backend;
        _outputChannels = outputChannels == 0 ? backend.Channels : outputChannels;
        _outputSampleRate = outputSampleRate == 0 ? (uint)backend.SampleRate : outputSampleRate;
        // The channel converter is a passthrough when the channel counts (and default maps) agree. Only mono output is
        // supported by the preprocessors, which is the mono-out path (an average of the input channels).
        _hasChannelConverter = backend.Channels != _outputChannels;
        if (_hasChannelConverter && _outputChannels != 1)
            throw LiteRtLmException.Internal("Port note: only mono output channel conversion is ported.");
        if ((uint)backend.SampleRate != _outputSampleRate) _resampler = new MaLinearResampler(_outputChannels, (uint)backend.SampleRate, _outputSampleRate);
    }

    /// <summary>converter.hasResampler.</summary>
    public bool HasResampler => _resampler is not null;

    public IMaDataSource Backend => _backend;

    /// <summary>ma_decoder_init_memory(pData, dataSize, ma_decoder_config_init(ma_format_f32, channels, sampleRate)).</summary>
    public static MaResult InitMemory(byte[] data, int outputChannels, int outputSampleRate, out MaDecoder? decoder)
    {
        decoder = null;
        if (data.Length == 0) return MaResult.InvalidArgs;
        IMaDataSource? backend = DrWav.InitMemory(data);
        backend ??= DrFlac.InitMemory(data);
        if (backend is null) return MaResult.InvalidFile; // See the port note on MP3 above.
        decoder = new MaDecoder(backend, outputChannels, (uint)outputSampleRate);
        return MaResult.Success;
    }

    /// <summary>ma_decoder_get_length_in_pcm_frames.</summary>
    public MaResult GetLengthInPcmFrames(out ulong length)
    {
        length = 0;
        MaResult result = _backend.GetLengthInPcmFrames(out ulong internalLength);
        if (result != MaResult.Success) return result;
        uint internalSampleRate = (uint)_backend.SampleRate;
        length = internalSampleRate == _outputSampleRate ? internalLength
            : CalculateFrameCountAfterResampling(_outputSampleRate, internalSampleRate, internalLength);
        return MaResult.Success;
    }

    /// <summary>ma_data_converter_get_expected_output_frame_count.</summary>
    public ulong GetExpectedOutputFrameCount(ulong inputFrameCount) =>
        _resampler is not null ? _resampler.GetExpectedOutputFrameCount(inputFrameCount) : inputFrameCount;

    /// <summary>ma_calculate_frame_count_after_resampling.</summary>
    public static ulong CalculateFrameCountAfterResampling(uint sampleRateOut, uint sampleRateIn, ulong frameCountIn)
    {
        if (sampleRateIn == 0 || sampleRateOut == 0 || frameCountIn == 0) return 0;
        if (sampleRateOut == sampleRateIn) return frameCountIn;
        ulong outputFrameCount = frameCountIn * sampleRateOut / sampleRateIn;
        ulong preliminaryInputFrameCountFromFrac = outputFrameCount * (sampleRateIn / sampleRateOut) / sampleRateOut;
        ulong preliminaryInputFrameCount = outputFrameCount * (sampleRateIn % sampleRateOut) + preliminaryInputFrameCountFromFrac;
        if (preliminaryInputFrameCount <= frameCountIn) outputFrameCount += 1;
        return outputFrameCount;
    }

    /// <summary>ma_decoder_read_pcm_frames.</summary>
    public MaResult ReadPcmFrames(Span<float> framesOut, ulong frameCount, out ulong framesRead)
    {
        framesRead = 0;
        if (frameCount == 0) return MaResult.InvalidArgs;
        MaResult result = MaResult.Success;
        ulong totalFramesReadOut;
        if (!_hasChannelConverter && _resampler is null)
        {
            // Fast path (the converter is a passthrough).
            result = _backend.ReadPcmFrames(framesOut, frameCount, out totalFramesReadOut);
        }
        else
        {
            int internalChannels = _backend.Channels;
            ulong intermediaryBufferCap = (ulong)(DataConverterStackBufferSize / (sizeof(float) * internalChannels));
            var intermediary = new float[intermediaryBufferCap * (ulong)internalChannels];
            var mono = new float[intermediaryBufferCap * (ulong)_outputChannels];
            totalFramesReadOut = 0;
            int outPos = 0;
            while (totalFramesReadOut < frameCount)
            {
                ulong framesToReadThisIterationOut = frameCount - totalFramesReadOut;
                ulong framesToReadThisIterationIn = Math.Min(framesToReadThisIterationOut, intermediaryBufferCap);
                ulong requiredInputFrameCount = _resampler?.GetRequiredInputFrameCount(framesToReadThisIterationOut) ?? framesToReadThisIterationOut;
                if (framesToReadThisIterationIn > requiredInputFrameCount) framesToReadThisIterationIn = requiredInputFrameCount;

                ulong framesReadThisIterationIn = 0;
                if (requiredInputFrameCount > 0)
                {
                    result = _backend.ReadPcmFrames(intermediary, framesToReadThisIterationIn, out framesReadThisIterationIn);
                    // Even at the end there may be more output frames from cached input data when resampling.
                    if (result != MaResult.Success && result != MaResult.AtEnd) break;
                }

                ulong framesReadThisIterationOut = framesToReadThisIterationOut;
                Span<float> outSpan = framesOut[outPos..];
                ProcessPcmFrames(intermediary, ref framesReadThisIterationIn, mono, outSpan, ref framesReadThisIterationOut);
                result = MaResult.Success;
                totalFramesReadOut += framesReadThisIterationOut;
                outPos += (int)framesReadThisIterationOut * _outputChannels;
                if (framesReadThisIterationIn == 0 && framesReadThisIterationOut == 0) break; // We're done.
            }
        }
        framesRead = totalFramesReadOut;
        if (result == MaResult.Success && totalFramesReadOut == 0) result = MaResult.AtEnd;
        return result;
    }

    /// <summary>ma_data_converter_process_pcm_frames (channels_first / channels_only / resample_only paths, f32).</summary>
    private void ProcessPcmFrames(ReadOnlySpan<float> framesIn, ref ulong frameCountIn, Span<float> mid, Span<float> framesOut,
        ref ulong frameCountOut)
    {
        int channelsIn = _backend.Channels;
        ReadOnlySpan<float> resamplerIn = framesIn;
        if (_hasChannelConverter)
        {
            // ma_channel_converter_process_pcm_frames__mono_out (f32): the average of the input channels.
            ulong n = _resampler is null ? Math.Min(frameCountIn, frameCountOut) : frameCountIn;
            for (int f = 0; f < (int)n; ++f)
            {
                float t = 0;
                for (int c = 0; c < channelsIn; c += 1) t += framesIn[f * channelsIn + c];
                mid[f] = t / channelsIn;
            }
            if (_resampler is null)
            {
                mid[..(int)n].CopyTo(framesOut);
                frameCountIn = n;
                frameCountOut = n;
                return;
            }
            resamplerIn = mid;
        }
        _resampler!.Process(resamplerIn, ref frameCountIn, framesOut, ref frameCountOut);
    }
}
