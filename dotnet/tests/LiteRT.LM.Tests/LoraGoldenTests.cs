// Golden tests of sessions with LoRAs against upstream's engine (litert-lm-api 0.21.0, recorded by
// tools/golden/make_lora_golden.py on test_lm_lora.litertlm): decodes and text scoring with the all-ones / all-twos /
// no LoRA, sessions with different LoRAs taking turns on one engine (the executor switches the LoRA with the context),
// and a clone of a LoRA session. Like the Python binding (litert_lm_session_config_set_lora_path), each session opens
// its LoRA file as a scoped file; sessions given the same file share the loaded LoRA.
using System.Text.Json;
using LiteRT.LM.Engine;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LoraGoldenTests
{
    private static readonly Lazy<JsonDocument> GoldenDoc = new(() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "lora", "test_lm_lora.json"))));

    private static readonly Lazy<LiteRT.LM.Engine.Engine> LoraEngine = new(() => LiteRT.LM.Engine.Engine.Create(new EngineSettings
    {
        ModelPath = Path.Combine(TestData.Root, GoldenDoc.Value.RootElement.GetProperty("model").GetString()!),
        MaxNumTokens = GoldenDoc.Value.RootElement.GetProperty("max_num_tokens").GetInt32(),
    }));

    private static JsonElement Case(int index) => GoldenDoc.Value.RootElement.GetProperty("cases")[index];

    public static TheoryData<int> CasesWith(string property)
    {
        var d = new TheoryData<int>();
        var cases = GoldenDoc.Value.RootElement.GetProperty("cases");
        for (int i = 0; i < cases.GetArrayLength(); i++)
        {
            bool isScoring = cases[i].TryGetProperty("scoring", out _);
            bool match = property switch
            {
                "decode" => cases[i].TryGetProperty("prompt", out _) && !isScoring,
                _ => cases[i].TryGetProperty(property, out _),
            };
            if (match) d.Add(i);
        }
        return d;
    }

    /// <summary>A session config with the LoRA file of <paramref name="lora"/> (null: no LoRA), opened like the Python
    /// binding does for every session; the caller disposes the file.</summary>
    private static SessionConfig ConfigWithLora(JsonElement sampler, int? maxOutputTokens, JsonElement lora, List<ScopedFile> files)
    {
        var config = SessionGoldenTests.ConfigFor(sampler, maxOutputTokens);
        if (lora.ValueKind == JsonValueKind.String)
        {
            var file = ScopedFile.Open(Path.Combine(TestData.Root, lora.GetString()!));
            files.Add(file);
            config.ScopedLoraFile = file;
        }
        return config;
    }

    private static JsonElement Greedy => JsonDocument.Parse("{\"top_k\":1}").RootElement;

    [Theory]
    [MemberData(nameof(CasesWith), "decode")]
    public void DecodeMatchesUpstream(int index)
    {
        var c = Case(index);
        var engine = LoraEngine.Value;
        var files = new List<ScopedFile>();
        lock (engine)
        {
            try
            {
                using var session = engine.CreateSession(ConfigWithLora(c.GetProperty("sampler"), c.GetProperty("max_output_tokens").GetInt32(),
                    c.GetProperty("lora"), files));
                session.RunPrefill(c.GetProperty("prompt").GetString()!);
                var r = session.RunDecode();
                Assert.Equal(c.GetProperty("texts").EnumerateArray().Select(t => t.GetString()), r.Texts);
            }
            finally
            {
                foreach (var f in files) f.Dispose();
            }
        }
    }

    [Theory]
    [MemberData(nameof(CasesWith), "scoring")]
    public void TextScoringMatchesUpstream(int index)
    {
        var c = Case(index);
        var engine = LoraEngine.Value;
        var files = new List<ScopedFile>();
        lock (engine)
        {
            try
            {
                using var session = engine.CreateSession(ConfigWithLora(Greedy, null, c.GetProperty("lora"), files));
                session.RunPrefill(c.GetProperty("prompt").GetString()!);
                var r = session.RunTextScoring([.. c.GetProperty("scoring").EnumerateArray().Select(t => t.GetString()!)], storeTokenLengths: true);
                Assert.Equal(c.GetProperty("token_lengths").EnumerateArray().Select(e => e.GetInt32()), r.TokenLengths);
                var expected = c.GetProperty("scores").EnumerateArray().Select(e => e.GetSingle()).ToArray();
                for (int i = 0; i < expected.Length; i++)
                    Assert.True(Math.Abs(expected[i] - r.Scores[i]) <= 1e-3f * Math.Max(1, Math.Abs(expected[i])), $"score {i}: expected {expected[i]} got {r.Scores[i]}");
            }
            finally
            {
                foreach (var f in files) f.Dispose();
            }
        }
    }

    /// <summary>Sessions with different LoRAs prefill and decode in turns on one engine: each decode uses its session's
    /// LoRA.</summary>
    [Theory]
    [MemberData(nameof(CasesWith), "interleaved")]
    public void InterleavedSessionsMatchUpstream(int index)
    {
        var c = Case(index);
        int maxOutputTokens = c.GetProperty("max_output_tokens").GetInt32();
        var engine = LoraEngine.Value;
        var files = new List<ScopedFile>();
        var sessions = new Dictionary<int, Session>();
        lock (engine)
        {
            try
            {
                foreach (var turn in c.GetProperty("interleaved").EnumerateArray())
                {
                    int who = turn.GetProperty("session").GetInt32();
                    if (!sessions.TryGetValue(who, out var session))
                        sessions[who] = session = engine.CreateSession(ConfigWithLora(Greedy, maxOutputTokens, turn.GetProperty("lora"), files));
                    if (turn.TryGetProperty("prefill", out var prompt)) session.RunPrefill(prompt.GetString()!);
                    else Assert.Equal(turn.GetProperty("decode").EnumerateArray().Select(t => t.GetString()), session.RunDecode().Texts);
                }
            }
            finally
            {
                foreach (var s in sessions.Values) s.Dispose();
                foreach (var f in files) f.Dispose();
            }
        }
    }

    /// <summary>A clone of a LoRA session decodes with the LoRA, as does the original.</summary>
    [Theory]
    [MemberData(nameof(CasesWith), "clone")]
    public void CloneKeepsTheLoraOfItsSession(int index)
    {
        var c = Case(index);
        var clone = c.GetProperty("clone");
        var engine = LoraEngine.Value;
        var files = new List<ScopedFile>();
        lock (engine)
        {
            try
            {
                using var session = engine.CreateSession(ConfigWithLora(Greedy, c.GetProperty("max_output_tokens").GetInt32(), clone.GetProperty("lora"), files));
                session.RunPrefill(clone.GetProperty("prompt").GetString()!);
                using var cloned = session.Clone();
                Assert.Equal(clone.GetProperty("clone").EnumerateArray().Select(t => t.GetString()), cloned.RunDecode().Texts);
                Assert.Equal(clone.GetProperty("original").EnumerateArray().Select(t => t.GetString()), session.RunDecode().Texts);
            }
            finally
            {
                foreach (var f in files) f.Dispose();
            }
        }
    }
}
