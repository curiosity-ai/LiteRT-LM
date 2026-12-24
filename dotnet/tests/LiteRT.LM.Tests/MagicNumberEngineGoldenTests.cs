// Engine golden on a model with magic numbers: upstream's engine (litert-lm-api) replaces the magic numbers of
// runtime/testdata/magic_test_both.tflite with CreateEnvironment's configs (context 8209 -> 1280, prefill 4099 -> 1280
// for max_num_tokens 1280); the port's engine must decode the same text. tools/golden/make_magic_number_engine_golden.py
// builds the .litertlm with upstream's builder; the test builds it with the port's (same sections).
using System.Text.Json;
using Litert.Lm.Proto;
using LiteRT.LM.Builder;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class MagicNumberEngineGoldenTests : IDisposable
{
    private readonly string _tempDir = Directory.CreateTempSubdirectory("magic_engine_test").FullName;

    public void Dispose() => Directory.Delete(_tempDir, recursive: true);

    [Fact]
    public void GreedyDecodeMatchesUpstream()
    {
        using var golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "magic_numbers",
            "engine_magic_test_both.json")));
        var root = golden.RootElement;
        string metadata = Path.Combine(_tempDir, "llm_metadata.textproto");
        File.WriteAllText(metadata, root.GetProperty("metadata").GetString());
        string model = Path.Combine(_tempDir, "magic_test_both.litertlm");
        var builder = new LitertLmFileBuilder()
            .AddSystemMetadata(new Metadata("Authors", "LiteRT-LM C# port test model", DType.String))
            .AddLlmMetadata(metadata)
            .AddSentencePieceTokenizer(Path.Combine(TestData.Root, "runtime", "components", "testdata", "gemma3_sentencepiece.model"))
            .AddTfLiteModel(TestData.Runtime("magic_test_both.tflite"), "prefill_decode");
        using (var f = File.Create(model)) builder.Build(f, new BuildOptions { WeightsInModelGraph = true });

        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = model, MaxNumTokens = root.GetProperty("max_num_tokens").GetInt32() });
        // The magic numbers were replaced: the KV cache has the target context length (the model was exported with
        // 8209). The decoded text is the same either way (the magic numbers do not change the results), so this is what
        // tells that the replacement happened.
        var executor = Assert.IsType<Executor.LlmLiteRtCompiledModelExecutor>(engine.LlmExecutor);
        Assert.Equal(1280, executor.NumEntries);
        int maxOutputTokens = root.GetProperty("max_output_tokens").GetInt32();
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            var session = engine.CreateSession(new SessionConfig
            {
                ApplyPromptTemplateInSession = false, MaxOutputTokens = maxOutputTokens,
                SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1 },
            });
            session.RunPrefill(c.GetProperty("prompt").GetString()!);
            var r = session.RunDecode();
            Assert.Equal(c.GetProperty("texts")[0].GetString(), r.Texts[0]);
            session.Dispose();
        }
    }
}
