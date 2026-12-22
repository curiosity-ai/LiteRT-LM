// Engine golden with a HuggingFace tokenizer: test_lm_deepseek_metadata_tokenizer.litertlm (DeepSeek's tokenizer.json in
// an HF_Tokenizer_Zlib section, the fake Gemma prefill / decode model) vs litert-lm-api 0.21.0: tokenization and greedy
// decode text (tools/golden/make_hf_engine_golden.py).
using System.Text.Json;
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public class HfEngineGoldenTests
{
    [Fact]
    public void TokenizesAndDecodesLikeTheEngine()
    {
        var engine = LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelPath = TestData.Runtime("test_lm_deepseek_metadata_tokenizer.litertlm"), MaxNumTokens = 160,
        });
        Assert.Equal(LiteRT.LM.Tokenizer.TokenizerType.HuggingFace, engine.Tokenizer.TokenizerType);
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "session", "deepseek_hf_tokenizer.json")));
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string prompt = c.GetProperty("prompt").GetString()!;
            Assert.Equal(c.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()), engine.Tokenizer.TextToTokenIds(prompt));
            var session = engine.CreateSession(new SessionConfig
            {
                ApplyPromptTemplateInSession = false, MaxOutputTokens = 16,
                SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1 },
            });
            session.RunPrefill(prompt);
            Assert.Equal(c.GetProperty("text").GetString(), session.RunDecode().Texts[0]);
        }
    }
}
