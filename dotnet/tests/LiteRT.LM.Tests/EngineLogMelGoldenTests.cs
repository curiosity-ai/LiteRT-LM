// Bit-exactness of the port's log-mel spectrograms against upstream's engine (litert-lm-api, CPU): golden data recorded
// by tools/golden/make_engine_log_mel_golden.py through log-mel probe models (generic models that pass each log-mel
// frame to the LLM as one audio token; the engine debugger's dumps of the LLM inputs hold the engine's frames). Covers
// the USM config (Gemma 3n), the Gemma 4 config and the custom config of the generic test model, on 16 kHz and
// resampled 24 kHz audio. The engine's build computes the Hanning window with a correctly rounded cosf and the log with
// a correctly rounded logf (AudioPreprocessorUtils.GetHanningWindow), unlike upstream's sources built with GCC /
// libstdc++ / glibc (AudioPreprocessorGoldenTests).
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Conversation;
using LiteRT.LM.Schema;
using LlmMetadata = Litert.Lm.Proto.LlmMetadata;
using AudioPreprocessorConfig = LiteRT.LM.Components.Preprocessor.AudioPreprocessorConfig;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class EngineLogMelGoldenTests
{
    private static readonly JsonArray Cases = (JsonArray)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "audio_preprocessor", "engine_log_mel.json")))!["cases"]!;

    public static TheoryData<string, string> CaseNames()
    {
        var data = new TheoryData<string, string>();
        foreach (var c in Cases) data.Add((string)c!["config"]!, (string)c["audio"]!);
        return data;
    }

    /// <summary>The audio config of the processor that uses it: Gemma 3n's (USM), Gemma 4's, or the generic test model's
    /// from its metadata (CreateDataProcessorConfigFromLlmModelType).</summary>
    private static AudioPreprocessorConfig Config(string name)
    {
        switch (name)
        {
            case "usm": return AudioPreprocessorConfig.CreateDefaultUsmConfig();
            case "gemma4": return AudioPreprocessorConfig.CreateDefaultGemma4Config();
            default:
            {
                string path = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "multimodal_generic", "multimodal_generic_test.litertlm");
                using var header = LitertlmHeader.Read(path);
                var section = header.Sections.First(s => s.DataType == AnySectionDataType.LlmMetadataProto);
                var metadata = LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadSectionBytes(path, section));
                var config = (GenericDataProcessorConfig)ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(
                    metadata.LlmModelType, null, [], null);
                return config.Multimodal!.AudioPreprocessorConfig;
            }
        }
    }

    private static float[] LogMel(AudioPreprocessorConfig config, string audio) =>
        AudioPreprocessorMiniAudio.Create(config).Preprocess(new InputAudio(File.ReadAllBytes(Path.Combine(TestData.Root, audio))))
            .GetPreprocessedAudioTensor().ToArray<float>();

    private static string Sha256(float[] values) =>
        Convert.ToHexStringLower(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan())));

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void LogMelMatchesEngine(string config, string audio)
    {
        var c = (JsonObject)Cases.First(x => (string)x!["config"]! == config && (string)x["audio"]! == audio)!;
        var cfg = Config(config);
        float[] logMel = LogMel(cfg, audio);
        int bins = (int)c["mel_bins"]!;
        Assert.Equal(cfg.NumMelBins, bins);
        Assert.Equal((int)c["frames"]! * bins, logMel.Length);
        var first = ((JsonArray)c["first_frame"]!).Select(x => (float)(double)x!).ToArray();
        for (int k = 0; k < bins; k++)
            Assert.True(BitConverter.SingleToInt32Bits(first[k]) == BitConverter.SingleToInt32Bits(logMel[k]), $"frame 0 bin {k}: {logMel[k]:R} != {first[k]:R}");
        Assert.Equal((string)c["sha256"]!, Sha256(logMel));
    }

    /// <summary>With the float math of a GCC / libstdc++ / glibc build (the audio golden harness's), the spectrograms
    /// are not the engine's.</summary>
    [Fact]
    public void LibstdcxxMathDiffersFromEngine()
    {
        foreach (var node in Cases)
        {
            var c = (JsonObject)node!;
            var cfg = Config((string)c["config"]!);
            cfg.LibstdcxxMath = true;
            Assert.NotEqual((string)c["sha256"]!, Sha256(LogMel(cfg, (string)c["audio"]!)));
        }
    }
}
