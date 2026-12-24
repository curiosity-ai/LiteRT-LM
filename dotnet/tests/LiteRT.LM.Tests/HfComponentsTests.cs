// Ports of the tokenizers crate 0.21.0's unit tests for the components the C# port added last: pre_tokenizers/unicode_scripts/{pre_tokenizer.rs, scripts.rs} (basic,
// spaces_are_included_in_every_script, test_unicode_script) and models/bpe/model.rs
// (test_tokenize_with_and_without_dropout, test_bpe_with_dropout_0), plus a component golden from the `tokenizers`
// 0.21.0 wheel (tools/golden/make_hf_tokenizer_golden.py, components.json): Precompiled.normalize_str with the
// repository's SentencePiece charsmap and UnicodeScripts.pre_tokenize_str over a sweep of the code points.
using System.Text;
using System.Text.Json;
using LiteRT.LM.Tokenizer.HuggingFace;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class HfComponentsTests
{
    private static string GoldenDir => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "tokenizer", "hf");

    private static readonly Lazy<IHfNormalizer> RepoPrecompiled = new(() =>
    {
        using var doc = JsonDocument.Parse(HuggingFaceTokenizerTests.WithSpmCharsmap(
            "{\"type\": \"Precompiled\", \"precompiled_charsmap\": \"@runtime/components/testdata/sentencepiece.model\"}"));
        return HfNormalizers.Parse(doc.RootElement)!;
    });

    private static List<string> PreTokenize(IHfPreTokenizer preTokenizer, string text)
    {
        var pieces = new List<Piece> { new(text, atOriginalStart: true) };
        preTokenizer.PreTokenize(pieces);
        return [.. pieces.Select(p => p.Text)];
    }

    [Fact]
    public void ComponentsMatchTokenizersCrate()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(GoldenDir, "components.json")));
        var scripts = new HfPreTokenizers.UnicodeScripts();
        int n = 0;
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            string expected = c.GetProperty("precompiled").GetString()!;
            string actual = RepoPrecompiled.Value.Normalize(text);
            Assert.True(expected == actual, $"Precompiled \"{text}\": expected \"{expected}\" got \"{actual}\"");
            Assert.Equal(c.GetProperty("unicode_scripts").EnumerateArray().Select(x => x.GetString()!), PreTokenize(scripts, text));
            n++;
        }
        Assert.True(n > 100);
    }

    // precompiled.rs: expansion_followed_by_removal is not ported: it drives the alignment helper `replace` and
    // NormalizedString::transform by hand with a made-up removal, and the port tracks no alignments. The same text
    // through the real normalizer (the nmt_nfkc charsmap expands U+2122 and keeps U+001E; the crate agrees, see
    // components.json) checks the expansion.
    [Fact]
    public void Precompiled_Expansion()
    {
        Assert.Equal("TM\x1eg", RepoPrecompiled.Value.Normalize("™\x1eg"));
    }

    [Fact]
    public void Precompiled_InvalidCharsmapIsAnError()
    {
        foreach (string charsmap in new[] { "", "AAA=", Convert.ToBase64String([8, 0, 0, 0, 1, 2, 3]), "not base64!" })
        {
            using var doc = JsonDocument.Parse($"{{\"type\": \"Precompiled\", \"precompiled_charsmap\": \"{charsmap}\"}}");
            Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => HfNormalizers.Parse(doc.RootElement)).Code);
        }
    }

    // unicode_scripts/pre_tokenizer.rs: basic.
    [Fact]
    public void UnicodeScripts_Basic()
    {
        Assert.Equal(["どこで生れ", "。", "Yes"], PreTokenize(new HfPreTokenizers.UnicodeScripts(), "どこで生れ。Yes"));
    }

    // unicode_scripts/pre_tokenizer.rs: spaces_are_included_in_every_script.
    [Fact]
    public void UnicodeScripts_SpacesAreIncludedInEveryScript()
    {
        Assert.Equal(["Apples are ", "りんご 林檎"], PreTokenize(new HfPreTokenizers.UnicodeScripts(), "Apples are りんご 林檎"));
    }

    // scripts.rs and pre_tokenizer.rs: test_unicode_script.
    [Fact]
    public void UnicodeScripts_Scripts()
    {
        HfScript Get(char c) => HfUnicodeScripts.GetScript(c);
        Assert.Equal(HfScript.Han, Get('京'));
        Assert.Equal(HfScript.Han, Get('太'));
        Assert.Equal(HfScript.Hiragana, Get('い'));
        Assert.Equal(HfScript.Katakana, Get('グ'));
        Assert.Equal(HfScript.Common, Get('ー'));
        Assert.Equal(HfScript.Latin, Get('a'));
        Assert.Equal(HfScript.Latin, Get('A'));
        Assert.Equal(HfScript.Common, Get('0'));
        Assert.Equal(HfScript.Common, Get('$'));
        Assert.Equal(HfScript.Common, Get('@'));
        Assert.Equal(HfScript.Common, Get('-'));
        Assert.Equal(HfScript.Common, Get(' '));
        Assert.Equal(HfScript.Common, Get('�'));

        HfScript Fixed(char c) => HfUnicodeScripts.FixedScript(new Rune(c));
        Assert.Equal(HfScript.Han, Fixed('京'));
        Assert.Equal(HfScript.Han, Fixed('太'));
        Assert.Equal(HfScript.Han, Fixed('い'));
        Assert.Equal(HfScript.Han, Fixed('グ'));
        Assert.Equal(HfScript.Han, Fixed('ー'));
        Assert.Equal(HfScript.Latin, Fixed('a'));
        Assert.Equal(HfScript.Latin, Fixed('A'));
        Assert.Equal(HfScript.Common, Fixed('0'));
        Assert.Equal(HfScript.Common, Fixed('$'));
        Assert.Equal(HfScript.Common, Fixed('@'));
        Assert.Equal(HfScript.Common, Fixed('-'));
        Assert.Equal(HfScript.Any, Fixed(' '));
    }

    private static HfModels.Bpe UnrelatedBpe(float? dropout)
    {
        string[] tokens = ["u", "n", "r", "e", "l", "a", "t", "d", "re", "at", "ed", "un", "ated", "rel", "related", "unrelated"];
        var vocab = tokens.Select((t, i) => (t, i)).ToDictionary(x => x.t, x => x.i);
        List<(string, string)> merges = [("r", "e"), ("a", "t"), ("e", "d"), ("u", "n"), ("at", "ed"), ("re", "l"), ("rel", "ated"), ("un", "related")];
        return HfModels.Bpe.Create(vocab, merges, dropout);
    }

    private static List<int> Tokenize(HfModels.Bpe bpe, string s)
    {
        var ids = new List<int>();
        bpe.Tokenize(s, ids);
        return ids;
    }

    // model.rs: test_tokenize_with_and_without_dropout.
    [Fact]
    public void Bpe_TokenizeWithAndWithoutDropout()
    {
        // With no dropout, and with dropout = 0.0 (the same).
        Assert.Equal([15], Tokenize(UnrelatedBpe(null), "unrelated"));
        Assert.Equal([15], Tokenize(UnrelatedBpe(0f), "unrelated"));
        // Dropout 1.0: no merges.
        Assert.Equal([0, 1, 2, 3, 4, 5, 6, 3, 7], Tokenize(UnrelatedBpe(1f), "unrelated"));
        // Dropout between 0 and 1.
        var bpe = UnrelatedBpe(0.5f);
        var seen = new HashSet<string>();
        for (int i = 0; i < 200; i++)
        {
            var ids = Tokenize(bpe, "unrelated");
            Assert.True(ids.Count > 0 && ids.Count <= 9);
            seen.Add(string.Join(",", ids));
        }
        // Port addition: dropout is random per call (the port does not cache dropout tokenizations).
        Assert.True(seen.Count > 1);
    }

    // model.rs: test_bpe_with_dropout_0, and BpeBuilder::build's InvalidDropout.
    [Fact]
    public void Bpe_DropoutValidation()
    {
        _ = UnrelatedBpe(0f);
        _ = UnrelatedBpe(1f);
        foreach (float d in new[] { -0.1f, 1.5f, float.NaN })
        {
            var e = Assert.Throws<LiteRtLmException>(() => UnrelatedBpe(d));
            Assert.Equal("Dropout should be between 0 and 1, inclusive", e.Message);
        }
    }
}
