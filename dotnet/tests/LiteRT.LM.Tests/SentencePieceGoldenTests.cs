// Golden tests of the SentencePiece port against upstream: tools/golden/make_tokenizer_golden.py records the ids
// and decoded text that the sentencepiece wheel and LiteRT-LM's engine (litert-lm-api) produce.
using System.Text.Json;
using LiteRT.LM.Schema;
using LiteRT.LM.Tokenizer.SentencePiece;
using Xunit;

namespace LiteRT.LM.Tests;

public class SentencePieceGoldenTests
{
    public static TheoryData<string> Goldens() => ["sentencepiece", "gemma3_sentencepiece", "fake_gemma4_tokenizer"];

    internal static string GoldenDir => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "tokenizer");

    private static SentencePieceProcessor LoadModel(string model) =>
        model.EndsWith(".litertlm", StringComparison.Ordinal)
            ? SentencePieceProcessor.LoadFromSerializedProto(LitertlmReader.ReadAnySPTokenizer(Path.Combine(TestData.Root, model)))
            : SentencePieceProcessor.Load(Path.Combine(TestData.Root, model));

    [Theory]
    [MemberData(nameof(Goldens))]
    public void MatchesUpstream(string name)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(GoldenDir, name + ".json")));
        var root = doc.RootElement;
        var sp = LoadModel(root.GetProperty("model").GetString()!);
        Assert.Equal(root.GetProperty("vocab_size").GetInt32(), sp.GetPieceSize());
        var failures = new List<string>();
        // Goldens recorded through the engine's Python binding stop at the first NUL (see make_tokenizer_golden.py).
        bool truncatedAtNul = root.TryGetProperty("truncated_at_nul", out var t) && t.GetBoolean();
        string Cut(string s) => truncatedAtNul && s.IndexOf('\0') is int k and >= 0 ? s[..k] : s;
        foreach (var c in root.GetProperty("encode").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            if (truncatedAtNul && text.Contains('\0')) continue;
            var expected = c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var ids = sp.Encode(text).ToArray();
            if (!ids.SequenceEqual(expected))
                failures.Add($"encode {JsonSerializer.Serialize(text)}: expected [{string.Join(",", expected)}] got [{string.Join(",", ids)}]");
            string decoded = Cut(sp.Decode(expected));
            if (decoded != c.GetProperty("decoded").GetString())
                failures.Add($"decode of {JsonSerializer.Serialize(text)}: expected {JsonSerializer.Serialize(c.GetProperty("decoded").GetString())} got {JsonSerializer.Serialize(decoded)}");
        }
        foreach (var c in root.GetProperty("decode").EnumerateArray())
        {
            var ids = c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            string decoded = Cut(sp.Decode(ids));
            if (decoded != c.GetProperty("decoded").GetString())
                failures.Add($"decode [{string.Join(",", ids.Take(12))}...]: expected {JsonSerializer.Serialize(c.GetProperty("decoded").GetString())} got {JsonSerializer.Serialize(decoded)}");
        }
        Assert.True(failures.Count == 0, $"{failures.Count} mismatches:\n" + string.Join("\n", failures.Take(15)));
    }
}
