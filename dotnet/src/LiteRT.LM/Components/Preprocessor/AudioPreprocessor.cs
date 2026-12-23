// Port of support/preprocessor/audio_preprocessor.h (AudioPreprocessorConfig, AudioPreprocessor) and
// runtime/components/preprocessor/audio_preprocessor.h (its litert::lm aliases), plus the InputAudio of
// support/util/io_types.{h,cc} that the audio preprocessors consume and produce.
using System.Globalization;
using System.Text;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>AudioPreprocessorConfig: configuration for audio preprocessing.</summary>
public sealed class AudioPreprocessorConfig
{
    /// <summary>The padding type for FFT bins.</summary>
    public enum FftPaddingType
    {
        /// <summary>The FFT frame is right padded with zeros or truncated to the FFT length.</summary>
        Right = 0,
        /// <summary>The FFT frame is padded / truncated by the same amount on the left and right.</summary>
        Center = 1,
    }

    private AudioPreprocessorConfig(int sampleRateHz, int numChannels, int frameLength, int hopLength, int fftLength, float inputScale,
        float preEmphasisFactor, int numMelBins, float melLowHz, float melHighHz, float melFloor, bool normalizeMel,
        bool addFloorToMelBeforeLog, bool semicausalPadding, bool nonZeroHanning, bool periodicHanning, FftPaddingType fftPaddingType,
        bool skipMelSpectrogramExtraction, bool bufferLastFrame)
    {
        SampleRateHz = sampleRateHz;
        NumChannels = numChannels;
        FftLength = fftLength;
        FrameLength = frameLength;
        HopLength = hopLength;
        NumMelBins = numMelBins;
        MelLowHz = melLowHz;
        MelHighHz = melHighHz;
        MelFloor = melFloor;
        InputScale = inputScale;
        PreEmphasisFactor = preEmphasisFactor;
        NormalizeMel = normalizeMel;
        AddFloorToMelBeforeLog = addFloorToMelBeforeLog;
        SemicausalPadding = semicausalPadding;
        NonZeroHanning = nonZeroHanning;
        PeriodicHanning = periodicHanning;
        PaddingType = fftPaddingType;
        SkipMelSpectrogramExtraction = skipMelSpectrogramExtraction;
        BufferLastFrame = bufferLastFrame;
    }

    /// <summary>CreateDefaultUsmConfig: Google's Universal Speech Model (USM) audio preprocessing configuration.</summary>
    public static AudioPreprocessorConfig CreateDefaultUsmConfig() => new(
        sampleRateHz: 16000, numChannels: 1, frameLength: 512, hopLength: 160, fftLength: 1024, inputScale: 32768,
        preEmphasisFactor: (float)0.97, numMelBins: 128, melLowHz: (float)125.0, melHighHz: (float)7500.0, melFloor: (float)1e-6,
        normalizeMel: true, addFloorToMelBeforeLog: false, semicausalPadding: false, nonZeroHanning: true, periodicHanning: true,
        fftPaddingType: FftPaddingType.Right, skipMelSpectrogramExtraction: false, bufferLastFrame: false);

    /// <summary>CreateDefaultGemma4Config.</summary>
    public static AudioPreprocessorConfig CreateDefaultGemma4Config(bool skipMelSpectrogramExtraction = false)
    {
        int frameLength = skipMelSpectrogramExtraction ? 640 : 320;
        int hopLength = skipMelSpectrogramExtraction ? 640 : 160;
        return new(sampleRateHz: 16000, numChannels: 1, frameLength: frameLength, hopLength: hopLength, fftLength: 512, inputScale: (float)1.0,
            preEmphasisFactor: (float)0.0, numMelBins: 128, melLowHz: (float)0.0, melHighHz: (float)8000.0, melFloor: (float)1e-3,
            normalizeMel: false, addFloorToMelBeforeLog: true, semicausalPadding: true, nonZeroHanning: false, periodicHanning: true,
            fftPaddingType: FftPaddingType.Center, skipMelSpectrogramExtraction: skipMelSpectrogramExtraction, bufferLastFrame: false);
    }

    /// <summary>Create.</summary>
    public static AudioPreprocessorConfig Create(int sampleRateHz, int numChannels, int frameLength, int hopLength, int fftLength,
        float inputScale, float preEmphasisFactor, int numMelBins, float melLowHz, float melHighHz, float melFloor, bool normalizeMel,
        bool addFloorToMelBeforeLog, bool semicausalPadding, bool nonZeroHanning, bool periodicHanning, FftPaddingType fftPaddingType,
        bool skipMelSpectrogramExtraction = false, bool bufferLastFrame = false) =>
        new(sampleRateHz, numChannels, frameLength, hopLength, fftLength, inputScale, preEmphasisFactor, numMelBins, melLowHz, melHighHz,
            melFloor, normalizeMel, addFloorToMelBeforeLog, semicausalPadding, nonZeroHanning, periodicHanning, fftPaddingType,
            skipMelSpectrogramExtraction, bufferLastFrame);

    /// <summary>Port note: the float math of upstream's sources as GCC / libstdc++ / glibc build them (the double
    /// <c>cos</c> in the Hanning window, glibc's <c>logf</c>), which the golden harness of
    /// tools/golden/audio_preprocessor compiles; false (the default) is the math of upstream's shipped build
    /// (litert-lm-api: correctly rounded <c>cosf</c> / <c>logf</c>), see <see cref="AudioPreprocessorUtils.GetHanningWindow"/>.</summary>
    internal bool LibstdcxxMath { get; set; }

    /// <summary>Copies the config (upstream copies it by value).</summary>
    public AudioPreprocessorConfig Clone() => (AudioPreprocessorConfig)MemberwiseClone();

    /// <summary>The sample rate the audio is resampled to when decoded.</summary>
    public int SampleRateHz { get; set; }
    /// <summary>The number of audio channels the preprocessor expects.</summary>
    public int NumChannels { get; set; }
    /// <summary>The scale applied to the PCM frames before computing the spectrogram.</summary>
    public float InputScale { get; set; }
    /// <summary>The pre-emphasis factor.</summary>
    public float PreEmphasisFactor { get; set; }
    /// <summary>The FFT length (must be even for the real FFT). Setting it also sets FftBins = FftLength / 2 + 1.</summary>
    public int FftLength { get => _fftLength; set { _fftLength = value; FftBins = value / 2 + 1; } }
    private int _fftLength;
    /// <summary>The number of real FFT bins (FftLength / 2 + 1).</summary>
    public int FftBins { get; private set; }
    /// <summary>The frame length of each STFT frame.</summary>
    public int FrameLength { get; set; }
    /// <summary>The hop length of the STFT sliding window.</summary>
    public int HopLength { get; set; }
    public int NumMelBins { get; set; }
    public float MelLowHz { get; set; }
    public float MelHighHz { get; set; }
    public float MelFloor { get; set; }
    /// <summary>Whether to normalize the mel spectrogram with the precalculated USM mean and std dev.</summary>
    public bool NormalizeMel { get; set; }
    public bool AddFloorToMelBeforeLog { get; set; }
    public bool SemicausalPadding { get; set; }
    public bool NonZeroHanning { get; set; }
    public bool PeriodicHanning { get; set; }
    /// <summary>GetFftPaddingType.</summary>
    public FftPaddingType PaddingType { get; set; }
    /// <summary>librosa-compatible mel filterbank (Slaney scale and normalization); off by default.</summary>
    public bool SlaneyMel { get; set; }
    /// <summary>Power-spectrum summation (only with SlaneyMel).</summary>
    public bool PowerSpectrum { get; set; }
    public bool SkipMelSpectrogramExtraction { get; set; }
    /// <summary>Whether to buffer the last PCM frame instead of padding (true for streaming input).</summary>
    public bool BufferLastFrame { get; set; }

    /// <summary>operator&lt;&lt;(FftPaddingType).</summary>
    public static string ToString(FftPaddingType paddingType) => paddingType switch
    {
        FftPaddingType.Right => "right",
        FftPaddingType.Center => "center",
        _ => "unknown",
    };

    /// <summary>operator&lt;&lt;(AudioPreprocessorConfig).</summary>
    public override string ToString()
    {
        static string B(bool b) => b ? "1" : "0";
        // std::ostream prints floats like %g (six significant digits, lower-case exponent).
        static string F(float f) => f.ToString("G6", CultureInfo.InvariantCulture).ToLowerInvariant();
        var sb = new StringBuilder();
        sb.Append("AudioPreprocessorConfig {\n");
        sb.Append("  sample_rate_hz: ").Append(SampleRateHz).Append('\n');
        sb.Append("  num_channels: ").Append(NumChannels).Append('\n');
        sb.Append("  input_scale: ").Append(F(InputScale)).Append('\n');
        sb.Append("  pre_emphasis_factor: ").Append(F(PreEmphasisFactor)).Append('\n');
        sb.Append("  fft_length: ").Append(FftLength).Append('\n');
        sb.Append("  fft_bins: ").Append(FftBins).Append('\n');
        sb.Append("  frame_length: ").Append(FrameLength).Append('\n');
        sb.Append("  hop_length: ").Append(HopLength).Append('\n');
        sb.Append("  num_mel_bins: ").Append(NumMelBins).Append('\n');
        sb.Append("  mel_low_hz: ").Append(F(MelLowHz)).Append('\n');
        sb.Append("  mel_high_hz: ").Append(F(MelHighHz)).Append('\n');
        sb.Append("  mel_floor: ").Append(F(MelFloor)).Append('\n');
        sb.Append("  normalize_mel: ").Append(B(NormalizeMel)).Append('\n');
        sb.Append("  add_floor_to_mel_before_log: ").Append(B(AddFloorToMelBeforeLog)).Append('\n');
        sb.Append("  semicausal_padding: ").Append(B(SemicausalPadding)).Append('\n');
        sb.Append("  non_zero_hanning: ").Append(B(NonZeroHanning)).Append('\n');
        sb.Append("  periodic_hanning: ").Append(B(PeriodicHanning)).Append('\n');
        sb.Append("  fft_padding_type: ").Append(ToString(PaddingType)).Append('\n');
        sb.Append("  slaney_mel: ").Append(B(SlaneyMel)).Append('\n');
        sb.Append("  power_spectrum: ").Append(B(PowerSpectrum)).Append('\n');
        sb.Append("  skip_mel_spectrogram_extraction: ").Append(B(SkipMelSpectrogramExtraction)).Append('\n');
        sb.Append("  buffer_last_frame: ").Append(B(BufferLastFrame)).Append('\n');
        sb.Append('}');
        return sb.ToString();
    }

    // Port note: upstream declares the tables as std::array<float, 128> initialized from double literals; they are kept
    // as the same double literals here and converted to float like the C++ initializer does (decimal -> double -> float).
    private static readonly double[] UsmMelMeanDouble =
    [
        6.398797734146062, 6.5292966718485665, 6.636971307272159, 6.73283598251503,
        6.83729192594687, 6.955722303271236, 7.102944890730766, 7.114182036087843,
        7.1506544101153, 7.174958993259514, 7.1890256978077804, 7.196835788986042,
        7.211737590554171, 7.365040287042535, 7.350661707754529, 7.34752702412618,
        7.370936184320344, 7.552167274579683, 7.4736985912567455, 7.461733145619613,
        7.655010083032587, 7.537023586741711, 7.59332033698754, 7.678828995158089,
        7.573545549481997, 7.721706263812856, 7.548489195294597, 7.647480899467908,
        7.546350507038094, 7.552359044394656, 7.60142267532906, 7.510803537242497,
        7.547512749381739, 7.5734628575808145, 7.516065818981327, 7.544310572169082,
        7.556128732606547, 7.578428971230521, 7.565946473157099, 7.565821431053628,
        7.582146705201401, 7.5917054493764775, 7.59647680034444, 7.612909043144701,
        7.642191074647679, 7.682020208604412, 7.669657702288002, 7.636762908696176,
        7.645613169792156, 7.687786852309006, 7.733375349074729, 7.705414197270183,
        7.773851002316419, 7.767855696186511, 7.804625030416079, 7.8095583241565505,
        7.845300151068656, 7.832030482713495, 7.876477438621265, 7.886595835981996,
        7.907747879286325, 7.926010325946424, 7.927971987569718, 7.94765994925662,
        7.9609369675109205, 7.977485334083968, 7.995276449058029, 8.020093867153456,
        8.026893789702653, 8.036394113138993, 8.072079269745391, 8.072009510709744,
        8.15832987882215, 8.169035932109242, 8.201262910500471, 8.203176911295596,
        8.237251381186532, 8.265968214462914, 8.278791003594298, 8.279921657260331,
        8.303751782080207, 8.323985266369666, 8.358499418073363, 8.368121771923692,
        8.392162333974197, 8.40529917133684, 8.421934604788884, 8.43307981480797,
        8.416437732709245, 8.380481381138022, 8.313028108945332, 8.172698101608145,
        7.987087868524417, 7.775018865353218, 7.587469885918491, 7.485680948258058,
        7.425561455270659, 7.426161453764725, 7.500171657170674, 7.473711809407939,
        7.497915553109761, 7.555291079941853, 7.5404297094497155, 7.554637855844384,
        7.5536294881940025, 7.597411437015373, 7.620857310821611, 7.622024042245356,
        7.643684482318661, 7.651806604022742, 7.647768200868812, 7.619968160658521,
        7.663675433728041, 7.770133777809638, 7.775737195054957, 7.756637821283381,
        7.7958903182806445, 7.824714343764584, 7.8699194044250325, 7.857690367947652,
        7.854133456399421, 7.83057312917979, 7.780062155284722, 7.687571300835443,
        7.626255596158039, 7.475138444832542, 7.31241576045514, 7.162930372619685,
    ];

    private static readonly double[] UsmMelStdDevDouble =
    [
        1.6785894541269812, 1.6687138672328043, 1.6906522689607268, 1.7375192957945016,
        1.7755335232132188, 1.7945350399969586, 1.8160038735261768, 1.8455822079478754,
        1.854889301328728, 1.8544058257314018, 1.8531530795826658, 1.8568193392072,
        1.8568580559801775, 1.8403822120311448, 1.8311156303932052, 1.8381223837390877,
        1.8582757939740133, 1.8751353033960765, 1.8940031697532662, 1.9045566324594227,
        1.9114104933328382, 1.9234409916967738, 1.932244372950416, 1.9354540832886058,
        1.9196173248258872, 1.8884371698304272, 1.8666212011400265, 1.851852265212217,
        1.8466309429379515, 1.8370433682382064, 1.8312948374209728, 1.8233918348681029,
        1.8162900339615862, 1.813554336166136, 1.7988012203002604, 1.7783664628243725,
        1.762995373099593, 1.754638830337111, 1.7562192553046327, 1.7570134298011308,
        1.748103676233597, 1.7420266564237143, 1.7433799765791382, 1.7405273444710188,
        1.7681605535143332, 1.7928765468247894, 1.7832784911754684, 1.7556019331853459,
        1.734978397119943, 1.7251193027145706, 1.711577677561937, 1.7077475454470532,
        1.702793505675667, 1.7087228728780646, 1.7055479598955696, 1.7048659481569446,
        1.7136985315687527, 1.7003759527643025, 1.7038510617369829, 1.712407460050622,
        1.7195395708962748, 1.715985369102956, 1.7047382463157097, 1.6858892841332958,
        1.6803980138770978, 1.6883086163746897, 1.678822586089551, 1.6704169259147215,
        1.6824154866833487, 1.7002006169486261, 1.7095077608591729, 1.7127719919531275,
        1.7007540237588394, 1.7007030789334565, 1.7006801726721705, 1.7084333739135957,
        1.7080081837410785, 1.7088852843730529, 1.7058124003569382, 1.7104967128913229,
        1.7017088898161998, 1.6946290530635235, 1.6886895951157692, 1.6913609136330663,
        1.6802034976166595, 1.6778644057956866, 1.6844856225324205, 1.6919889285341483,
        1.6918548241011255, 1.6771215766236411, 1.6753742459089904, 1.6732896439517075,
        1.665104739745144, 1.682512689327978, 1.7001049276791989, 1.71496232533367,
        1.751371703351037, 1.7589949482516734, 1.7274831977280356, 1.7428303906628124,
        1.7427952258580872, 1.7072930970436015, 1.72696991469254, 1.7128335116767701,
        1.7266508365456639, 1.699287147275948, 1.6860698274507981, 1.6862991003373358,
        1.683393071329867, 1.687619365543026, 1.7100825041856975, 1.7407356256589301,
        1.7218710733945026, 1.6776658140019411, 1.6864518015922916, 1.7273244787326472,
        1.6992470398169233, 1.6800806970795965, 1.6579370965601807, 1.6647055065206582,
        1.65766768806214, 1.6294301234765352, 1.5918612004781831, 1.5335441292387613,
        1.3949765253217616, 1.2628815962896491, 1.1053653031914006, 0.9263256925938697,
    ];

    /// <summary>kUsmMelMean: the mel spectrogram means used for USM preprocessing.</summary>
    public static readonly float[] UsmMelMean = Array.ConvertAll(UsmMelMeanDouble, d => (float)d);
    /// <summary>kUsmMelStdDev: the mel spectrogram standard deviations used for USM preprocessing.</summary>
    public static readonly float[] UsmMelStdDev = Array.ConvertAll(UsmMelStdDevDouble, d => (float)d);
}

/// <summary>InputAudio (support/util/io_types.h): raw audio bytes, PCM frames, or a preprocessed audio tensor.</summary>
public sealed class InputAudio : Engine.InputData
{
    private readonly byte[]? _rawBytes;
    private readonly float[]? _pcmFrames;
    private readonly TensorBuffer? _tensor;

    /// <summary>Raw (undecoded) audio bytes.</summary>
    public InputAudio(byte[] rawAudioBytes) => _rawBytes = rawAudioBytes;
    /// <summary>Raw (undecoded) audio bytes; upstream holds them in a std::string.</summary>
    public InputAudio(string rawAudioBytes) => _rawBytes = Encoding.Latin1.GetBytes(rawAudioBytes);
    /// <summary>Mono PCM frames.</summary>
    public InputAudio(float[] pcmFrames) => _pcmFrames = pcmFrames;
    /// <summary>A preprocessed audio tensor or pre-computed audio embeddings.</summary>
    public InputAudio(TensorBuffer tensor, bool isEmbeddings = false)
    {
        _tensor = tensor;
        IsAudioEmbeddings = isEmbeddings;
    }

    /// <summary>Whether the audio is preprocessed into a TensorBuffer.</summary>
    public bool IsTensorBuffer => _tensor is not null;
    /// <summary>Whether the audio is PCM frames.</summary>
    public bool IsPcmFrames => _pcmFrames is not null;
    /// <summary>Whether the audio is pre-computed audio embeddings.</summary>
    public bool IsAudioEmbeddings { get; }

    /// <summary>GetRawAudioBytes.</summary>
    public byte[] GetRawAudioBytes() => _rawBytes ?? throw LiteRtLmException.FailedPrecondition("The audio is not raw audio bytes.");

    /// <summary>GetPreprocessedAudioTensor.</summary>
    public TensorBuffer GetPreprocessedAudioTensor() =>
        _tensor ?? throw LiteRtLmException.FailedPrecondition("The audio is not a preprocessed tensor.");

    /// <summary>GetPcmFrames.</summary>
    public float[] GetPcmFrames() => _pcmFrames ?? throw LiteRtLmException.FailedPrecondition("The audio is not a float vector.");

    /// <summary>CreateCopy: tensors are shared (upstream duplicates the buffer handle), PCM frames and bytes are copied.</summary>
    public override Engine.InputData CreateCopy() => CreateAudioCopy();

    /// <summary>CreateCopy as an InputAudio.</summary>
    public InputAudio CreateAudioCopy()
    {
        if (_rawBytes is not null) return new InputAudio((byte[])_rawBytes.Clone());
        if (_tensor is not null) return new InputAudio(_tensor, IsAudioEmbeddings);
        return new InputAudio((float[])_pcmFrames!.Clone());
    }
}

/// <summary>AudioPreprocessor: interface for audio preprocessing.</summary>
public abstract class AudioPreprocessor
{
    /// <summary>Preprocesses the audio and returns the preprocessed audio.</summary>
    public abstract InputAudio Preprocess(InputAudio inputAudio);

    /// <summary>Resets the preprocessor to its initial state.</summary>
    public abstract void Reset();

    /// <summary>The dimensions of the tensor Preprocess() would produce for the audio in the current state, without
    /// computing it or modifying the state.</summary>
    public virtual int[] GetPreprocessedAudioDimensions(InputAudio inputAudio) =>
        throw LiteRtLmException.Unimplemented("Getting the preprocessed audio dimensions is not implemented.");

    /// <summary>PreprocessDryRun: an InputAudio holding an uninitialized tensor with the shape Preprocess() would produce.
    /// Falls back to Preprocess() when GetPreprocessedAudioDimensions() is not implemented.</summary>
    public InputAudio PreprocessDryRun(InputAudio inputAudio)
    {
        int[] dimensions;
        try
        {
            dimensions = GetPreprocessedAudioDimensions(inputAudio);
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
            return Preprocess(inputAudio);
        }
        return new InputAudio(TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dimensions))));
    }
}
