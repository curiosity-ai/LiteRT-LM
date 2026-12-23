// Bit-exactness tests of the audio preprocessing port against upstream's code: golden data recorded with
// tools/golden/audio_preprocessor/make_audio_preprocessor_golden.py, whose harness compiles upstream's
// audio_preprocessor_utils.cc and mel_filterbank.cc unmodified with kissfft 131.1.0, PFFFT v1.0.0 (SSE build) and
// miniaudio 0.11.22 (the versions upstream pins). Covers kiss_fftr and pffft power spectra, the full log-mel pipelines
// of AudioPreprocessorMiniAudio (kissfft) and AudioPreprocessorPffft, and miniaudio decoding (WAV in its sample formats,
// channel downmix, the linear resampler, native FLAC). The harness builds with GCC / libstdc++ / glibc, whose float math
// differs from upstream's shipped build (AudioPreprocessorConfig.LibstdcxxMath).
using System.Security.Cryptography;
using System.Text.Json;
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class AudioPreprocessorGoldenTests
{
    private static readonly string Dir = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "audio_preprocessor");
    private static readonly byte[] Data = File.ReadAllBytes(Path.Combine(Dir, "data.bin"));
    private static readonly JsonElement[] Cases =
        [.. JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "cases.json"))).RootElement.GetProperty("cases").EnumerateArray()];

    public static TheoryData<string> CaseNames(string kind) => [.. Cases.Where(c => c.GetProperty("kind").GetString() == kind)
        .Select(c => c.GetProperty("name").GetString()!)];

    public static TheoryData<string> KissCases => CaseNames("kissfft");
    public static TheoryData<string> PffftCases => CaseNames("pffft");
    public static TheoryData<string> MelCases => CaseNames("mel");
    public static TheoryData<string> DecodeCases => CaseNames("decode");

    private static JsonElement Case(string name) => Cases.Single(c => c.GetProperty("name").GetString() == name);

    private static byte[] Blob(JsonElement blob)
    {
        if (blob.TryGetProperty("testdata", out var file))
        {
            byte[] bytes = File.ReadAllBytes(AudioTestData.Preprocessor(file.GetString()!));
            return blob.TryGetProperty("num_samples", out var n) ? bytes[..(n.GetInt32() * sizeof(float))] : bytes;
        }
        return Data.AsSpan(blob.GetProperty("offset").GetInt32(), blob.GetProperty("size").GetInt32()).ToArray();
    }

    private static float[] Floats(byte[] bytes)
    {
        var f = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, f, 0, f.Length * sizeof(float));
        return f;
    }

    private static string Sha256(float[] values) =>
        Convert.ToHexStringLower(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan())));

    /// <summary>Bitwise equality (NaN-safe, distinguishes -0).</summary>
    private static void AssertBitExact(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"[{i}] expected {expected[i]:R} but got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(KissCases))]
    public void KissFftrPowerSpectrumIsBitExact(string name)
    {
        var c = Case(name);
        int n = c.GetProperty("fft_length").GetInt32();
        float[] frames = Floats(Blob(c.GetProperty("input")));
        var fft = new KissFftr(n, inverse: false);
        var bins = new KissFftCpx[n / 2 + 1];
        var power = new List<float>();
        for (int f = 0; f + n <= frames.Length; f += n)
        {
            fft.Transform(frames.AsSpan(f, n), bins);
            foreach (var b in bins) power.Add(b.R * b.R + b.I * b.I);
        }
        AssertBitExact(Floats(Blob(c.GetProperty("output"))), [.. power]);
    }

    [Theory]
    [MemberData(nameof(PffftCases))]
    public void PffftPowerSpectrumIsBitExact(string name)
    {
        var c = Case(name);
        int n = c.GetProperty("fft_length").GetInt32();
        float[] frames = Floats(Blob(c.GetProperty("input")));
        Pffft setup = Pffft.NewSetup(n)!;
        var data = new float[n];
        var power = new List<float>();
        for (int f = 0; f + n <= frames.Length; f += n)
        {
            setup.TransformOrderedForward(frames.AsSpan(f, n), data);
            power.Add(data[0] * data[0]);
            for (int i = 2; i < n; i += 2) power.Add(data[i] * data[i] + data[i + 1] * data[i + 1]);
            power.Add(data[1] * data[1]);
        }
        AssertBitExact(Floats(Blob(c.GetProperty("output"))), [.. power]);
    }

    /// <summary>The harness's config: built with GCC / libstdc++ / glibc, so with their float math (the port's
    /// LibstdcxxMath; the default math is the engine's, checked by MultimodalGoldenTests).</summary>
    private static AudioPreprocessorConfig Config(string name)
    {
        var config = DefaultMathConfig(name);
        config.LibstdcxxMath = true;
        return config;
    }

    private static AudioPreprocessorConfig DefaultMathConfig(string name)
    {
        switch (name)
        {
            case "usm": return AudioPreprocessorConfig.CreateDefaultUsmConfig();
            case "gemma4": return AudioPreprocessorConfig.CreateDefaultGemma4Config();
            case "slv1":
                return AudioPreprocessorConfig.Create(16000, 1, 320, 160, 512, 1.0f, 0.0f, 128, 0.0f, 8000.0f, (float)1e-3, false, true, true,
                    false, true, AudioPreprocessorConfig.FftPaddingType.Center);
            default:
                var c = AudioPreprocessorConfig.CreateDefaultUsmConfig();
                c.SlaneyMel = true;
                c.PowerSpectrum = name == "usm_slaney_power";
                return c;
        }
    }

    private static float[] LogMel(AudioPreprocessorConfig config, string fft, float[] pcm)
    {
        AudioPreprocessor preprocessor = fft == "kiss" ? AudioPreprocessorMiniAudio.Create(config) : AudioPreprocessorPffft.Create(config);
        return preprocessor.Preprocess(new InputAudio(pcm)).GetPreprocessedAudioTensor().ToArray<float>();
    }

    [Theory]
    [MemberData(nameof(MelCases))]
    public void LogMelSpectrogramIsBitExact(string name)
    {
        var c = Case(name);
        var config = Config(c.GetProperty("config").GetString()!);
        string fft = c.GetProperty("fft").GetString()!;
        AssertBitExact(Floats(Blob(c.GetProperty("output"))), LogMel(config, fft, Floats(Blob(c.GetProperty("input")))));

        // The whole test audio file, by digest.
        float[] full = LogMel(config, fft, AudioTestData.GetDecodedAudioData());
        Assert.Equal(c.GetProperty("full_output_floats").GetInt32(), full.Length);
        Assert.Equal(c.GetProperty("full_output_sha256").GetString(), Sha256(full));
    }

    [Theory]
    [MemberData(nameof(DecodeCases))]
    public void MiniAudioDecodeIsBitExact(string name)
    {
        var c = Case(name);
        byte[] audio = Blob(c.GetProperty("audio"));
        int rate = c.GetProperty("sample_rate_hz").GetInt32();
        if (c.TryGetProperty("error_code", out var errorCode))
        {
            var e = Assert.ThrowsAny<LiteRtLmException>(() => AudioPreprocessorMiniAudio.DecodeAudio(audio, 1, rate));
            Assert.Equal(StatusCode.Internal, e.Code);
            Assert.Equal($"Failed to initialize miniaudio decoder, error code: {errorCode.GetInt32()}", e.Message);
            return;
        }
        float[] pcm = AudioPreprocessorMiniAudio.DecodeAudio(audio, 1, rate);
        Assert.Equal(c.GetProperty("num_frames").GetInt32(), pcm.Length);
        float[] head = Floats(Blob(c.GetProperty("output_head")));
        AssertBitExact(head, pcm[..head.Length]);
        Assert.Equal(c.GetProperty("sha256").GetString(), Sha256(pcm));
        Assert.Equal(c.GetProperty("frame_count").GetInt32(), AudioPreprocessorMiniAudio.GetDecodedFrameCount(audio, 1, rate));
    }
}
