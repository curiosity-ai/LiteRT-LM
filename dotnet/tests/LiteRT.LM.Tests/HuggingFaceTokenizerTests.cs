// Port of support/tokenizer/huggingface_tokenizer_test.cc, plus goldens from the `tokenizers` wheel 0.21.0 (the crate
// version upstream links; tools/golden/make_hf_tokenizer_golden.py) for the test tokenizer.json and small tokenizers
// covering each family of components.
using System.Text.Json;
using LiteRT.LM.Tokenizer;
using Xunit;

namespace LiteRT.LM.Tests;

public class HuggingFaceTokenizerTests
{
    private static string ModelPath => Path.Combine(TestData.Root, "support", "tokenizer", "testdata", "tokenizer.json");
    private static readonly Lazy<HuggingFaceTokenizer> Repo = new(() => HuggingFaceTokenizer.CreateFromFile(ModelPath));
    private static string GoldenDir => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "tokenizer", "hf");

    [Fact]
    public void CreateFromFile() => Assert.NotNull(HuggingFaceTokenizer.CreateFromFile(ModelPath));

    [Fact]
    public void CreateFromBuffer() => Assert.Equal(49152, HuggingFaceTokenizer.CreateFromJson(File.ReadAllText(ModelPath)).VocabSize);

    // Not upstream: malformed JSON is rejected with InvalidArgument.
    [Fact]
    public void CreateFromBufferInvalidJson() =>
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => HuggingFaceTokenizer.CreateFromJson("{not json")).Code);

    [Fact]
    public void Create() => Assert.NotNull(HuggingFaceTokenizer.CreateFromFile(ModelPath));

    [Fact]
    public void GetTokenizerType() => Assert.Equal(TokenizerType.HuggingFace, HuggingFaceTokenizer.CreateFromFile(ModelPath).TokenizerType);

    [Fact]
    public void TextToTokenIds() => Assert.Equal([2020, 506, 357, 2045, 47], Repo.Value.TextToTokenIds("How's it going?"));

    [Fact]
    public void TextToTokenIdsOnConstTokenizer()
    {
        // Tokenizers are shared through the base class (e.g. by Engine.GetTokenizer()), so encoding must work there.
        Tokenizer.Tokenizer baseTokenizer = Repo.Value;
        Assert.Equal([2020, 506, 357, 2045, 47], baseTokenizer.TextToTokenIds("How's it going?"));
    }

    [Fact]
    public void TokenToId() => Assert.Equal(72, Repo.Value.TokenToId("X"));

    [Fact]
    public void TokenToIdMissingToken() =>
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => Repo.Value.TokenToId("NON_EXISTENT_TOKEN")).Code);

    [Fact]
    public void TokenToIdEmpty() => Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => Repo.Value.TokenToId("")).Code);

    [Fact]
    public void TokenIdsToText() => Assert.Equal("How's it going?", Repo.Value.TokenIdsToText([2020, 506, 357, 2045, 47]));

    [Fact]
    public void TokenIdsToTextSkipSpecialTokens()
    {
        // Token ID 0 is <|endoftext|>, Token ID 1 is <|im_start|>
        int[] ids = [0, 2020, 506, 357, 2045, 47, 1];
        Assert.Equal("<|endoftext|>How's it going?<|im_start|>", Repo.Value.TokenIdsToText(ids, skipSpecialTokens: false));
        Assert.Equal("How's it going?", Repo.Value.TokenIdsToText(ids, skipSpecialTokens: true));
    }

    [Fact]
    public void GetTokens()
    {
        var tokens = Repo.Value.GetTokens();
        Assert.Equal(49152, tokens.Count);
        Assert.Equal("<|endoftext|>", tokens[0]);
        Assert.Equal("<|im_start|>", tokens[1]);
        Assert.Equal("<repo_name>", tokens[3]);
        Assert.Equal("!", tokens[17]);
        Assert.Equal("?", tokens[47]);
        Assert.Equal("X", tokens[72]);
    }

    [Fact]
    public void ConcurrentEncodeAndDecodeIsThreadSafe()
    {
        var tok = Repo.Value;
        var expectedTokens = tok.GetTokens();
        var texts = Enumerable.Range(0, 4).Select(t => $"Thread {t} asks: how's item {t * 7} going?").ToArray();
        var expectedIds = texts.Select(tok.TextToTokenIds).ToArray();
        var expectedTexts = expectedIds.Select(ids => tok.TokenIdsToText(ids, skipSpecialTokens: true)).ToArray();
        Parallel.For(0, 4, t =>
        {
            Assert.Equal(expectedTokens, tok.GetTokens());
            for (int i = 0; i < 50; i++)
            {
                var ids = tok.TextToTokenIds(texts[t]);
                Assert.Equal(expectedIds[t], ids);
                Assert.Equal(expectedTexts[t], tok.TokenIdsToText(ids, skipSpecialTokens: true));
                Assert.Equal(49152, tok.VocabSize);
            }
        });
    }

    private const string SpmModel = "runtime/components/testdata/sentencepiece.model";

    /// <summary>Puts the precompiled_charsmap of <see cref="SpmModel"/> back into a tokenizer.json (SPM_CHARSMAP_PLACEHOLDER).</summary>
    internal static string WithSpmCharsmap(string json)
    {
        var proto = Sentencepiece.ModelProto.Parser.ParseFrom(File.ReadAllBytes(Path.Combine(TestData.Root, SpmModel)));
        string placeholder = "\"@" + SpmModel + "\"";
        Assert.Contains(placeholder, json);
        return json.Replace(placeholder, "\"" + Convert.ToBase64String(proto.NormalizerSpec.PrecompiledCharsmap.Span) + "\"");
    }

    public static TheoryData<string> Goldens()
    {
        var d = new TheoryData<string>();
        foreach (var f in Directory.EnumerateFiles(GoldenDir, "*.golden.json").Order()) d.Add(Path.GetFileName(f)[..^".golden.json".Length]);
        return d;
    }

    [Theory]
    [MemberData(nameof(Goldens))]
    public void MatchesTokenizersCrate(string name)
    {
        var tok = name switch
        {
            "repo_smollm" => Repo.Value,
            "litertlm_test_hf_tokenizer" => HuggingFaceTokenizer.CreateFromJson(LiteRT.LM.Schema.LitertlmReader.ReadAnyHfTokenizerJson(TestData.Runtime("test_hf_tokenizer.litertlm"))),
            "litertlm_deepseek" => HuggingFaceTokenizer.CreateFromJson(
                LiteRT.LM.Schema.LitertlmReader.ReadAnyHfTokenizerJson(TestData.Runtime("test_lm_deepseek_metadata_tokenizer.litertlm"))),
            // The converted SentencePiece tokenizers: the generator leaves out the charsmap of the model they come from.
            _ when name.StartsWith("spm_", StringComparison.Ordinal) => HuggingFaceTokenizer.CreateFromJson(WithSpmCharsmap(
                File.ReadAllText(Path.Combine(GoldenDir, name + ".tokenizer.json")))),
            _ => HuggingFaceTokenizer.CreateFromFile(Path.Combine(GoldenDir, name + ".tokenizer.json")),
        };
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(GoldenDir, name + ".golden.json")));
        var g = doc.RootElement;
        Assert.Equal(g.GetProperty("vocab_size").GetInt32(), tok.VocabSize);
        var tokens = tok.GetTokens();
        foreach (var sample in g.GetProperty("token_samples").EnumerateArray())
            Assert.Equal(sample[1].GetString(), tokens[sample[0].GetInt32()]);
        foreach (var e in g.GetProperty("encodings").EnumerateArray())
        {
            string text = e.GetProperty("text").GetString()!;
            var expected = e.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var actual = tok.TextToTokenIds(text);
            Assert.True(expected.SequenceEqual(actual),
                $"{name}: encode \"{text}\": expected [{string.Join(",", expected)}] got [{string.Join(",", actual)}]");
        }
        foreach (var d in g.GetProperty("decodes").EnumerateArray())
        {
            var ids = d.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            bool skip = d.GetProperty("skip").GetBoolean();
            Assert.True(d.GetProperty("text").GetString() == tok.TokenIdsToText(ids, skip),
                $"{name}: decode [{string.Join(",", ids)}] skip={skip}: expected \"{d.GetProperty("text").GetString()}\" got \"{tok.TokenIdsToText(ids, skip)}\"");
        }
        foreach (var l in g.GetProperty("lookups").EnumerateArray())
        {
            string token = l.GetProperty("token").GetString()!;
            var id = l.GetProperty("id");
            if (id.ValueKind == JsonValueKind.Null)
                Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => tok.TokenToId(token)).Code);
            else Assert.Equal(id.GetInt32(), tok.TokenToId(token));
        }
    }
}
