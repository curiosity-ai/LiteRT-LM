// Ports of llguidance-1.9.1/tests/test_bias_cache.rs and tests/test_stop.rs, over llg_test_utils' Phi-3.5 token env
// (LlgTestUtils.cs).

using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

/// <summary>Port of test_bias_cache.rs: the bias cache does not change the computed masks (each step compares the
/// mask of the matcher with that of a deep clone whose cache was invalidated).</summary>
public sealed class LlgCrateBiasCacheTests
{
    private static readonly Lazy<ParserFactory> Factory = new(() =>
        new ParserFactory(LlgTestUtils.GetTokEnv(), new InferenceCapabilities { FfTokens = true, Backtrack = false },
            SlicedBiasComputer.GeneralSlices()).Quiet());

    private static Matcher CreateMatcher(string grammar, int? maxTokens)
    {
        var grm = TopLevelGrammar.FromLark(grammar);
        grm.MaxTokens = maxTokens;
        return Matcher.Create(() => Factory.Value.CreateParser(grm));
    }

    private static void AssertCacheConsistent(Matcher matcher)
    {
        // Clone the matcher to get a fresh copy at the same state.
        var uncached = matcher.DeepClone();
        uncached.InvalidateBiasCache();
        var maskCached = matcher.ComputeMaskOrEos();
        var maskUncached = uncached.ComputeMaskOrEos();
        Assert.True(maskCached.AsSlice().SequenceEqual(maskUncached.AsSlice()), "Cache inconsistency detected: cached and uncached masks differ");
    }

    private static void Run(string grammar, params string[] inputs)
    {
        var m = CreateMatcher(grammar, null);
        AssertCacheConsistent(m);
        foreach (var input in inputs)
        {
            foreach (var tok in LlgTestUtils.GetTokEnv().Tokenize(input))
            {
                m.ConsumeToken(tok);
                AssertCacheConsistent(m);
            }
        }
    }

    // Greedy lexemes
    [Fact] public void test_cache_greedy_lexeme_ambiguous() => Run("""start: /.+/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_greedy_lexeme_ambiguous_nullable() => Run("""start: /.*/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_greedy_lexeme_unambiguous() => Run("""start: /[a-z]+/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_greedy_lexeme_unambiguous_nullable() => Run("""start: /[a-z]*/ "END" """, "abcdefghijklmnopEND");

    // EOS token edge cases
    [Fact] public void test_cache_eos_allowed() => Run("start: /[a-z]*/", "abcdefghijklmnop");
    [Fact] public void test_cache_eos_not_allowed() => Run("start: /[a-z]+/", "abcdefghijklmnop");

    // Lazy lexemes
    [Fact] public void test_cache_lazy_lexeme_ambiguous() => Run("""start[lazy]: /.+/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_lazy_lexeme_ambiguous_nullable() => Run("""start[lazy]: /.*/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_lazy_lexeme_unambiguous() => Run("""start[lazy]: /[a-z]+/ "END" """, "abcdefghijklmnopEND");
    [Fact] public void test_cache_lazy_lexeme_unambiguous_nullable() => Run("""start[lazy]: /[a-z]*/ "END" """, "abcdefghijklmnopEND");

    // Lexeme boundaries
    [Fact]
    public void test_cache_multiple_lexemes_sequential() => Run("""

        start: a b c
        a[lazy]: /.*/ "A"
        b[lazy]: /.*/ "B"  
        c[lazy]: /.*/ "C"

""", "first content hereA", "second content hereB", "third content hereC");

    // Mixed greedy / lazy
    [Fact]
    public void test_cache_greedy_then_lazy() => Run("""

        start: greedy lazy_part
        greedy: /[0-9]+/
        lazy_part[lazy]: /.*/ "END"

""", "1234567890", "some lazy content here END");

    [Fact]
    public void test_cache_lazy_then_greedy() => Run("""

        start: lazy_part greedy
        lazy_part[lazy]: /[^0-9]*/ "X"
        greedy: /[0-9]+/

""", "lazy content before terminatorX", "1234567890");

    // Max tokens
    [Fact]
    public void test_cache_with_max_tokens()
    {
        var m = CreateMatcher("start: /[a-z]+[0-9]+/", 10);
        foreach (var tok in LlgTestUtils.GetTokEnv().Tokenize("abcdefgh12345678910")[..10])
        {
            m.ConsumeToken(tok);
            AssertCacheConsistent(m);
        }
    }
}

/// <summary>Port of test_stop.rs: StopController over the Phi-3.5 token env.</summary>
public sealed class LlgCrateStopTests
{
    private static void CheckStop(string s, string[] expSs, string stopRx) => CheckStopTok(s, expSs, stopRx, [], []);

    private static void CheckStopTok(string s, string[] expSs, string stopRx, List<uint> stopTokens, List<string> stopStrings)
    {
        var tokEnv = LlgTestUtils.GetTokEnv();
        var tokens = tokEnv.Tokenize(s);
        var stopCtrl = new StopController(tokEnv, stopTokens, stopRx.Length == 0 ? null : stopRx, stopStrings);
        var ss = new List<string>();
        foreach (var t in tokens)
        {
            ss.Add(stopCtrl.CommitToken(t));
            if (stopCtrl.IsStopped) break;
        }
        Assert.Equal(expSs, ss);
    }

    private static void CheckUtf8(string s, string[] expSs) => CheckStop(s, expSs, "");

    [Fact]
    public void test_stop_controller_utf()
    {
        CheckUtf8("hello", ["hello"]);
        CheckUtf8("hello world", ["hello", " world"]);
        CheckUtf8("🫠", ["", "", "", "🫠"]);
        CheckUtf8("hello🫠🪱world", ["hello", "", "", "", "🫠", "", "", "", "🪱", "world"]);
    }

    [Fact]
    public void test_stop_controller_stop()
    {
        CheckStop("h e l l o w o r l d h e l l a",
            ["", "", "", "", "h e l l o", " w", " o", " r", " l", " d", " ", "", "", "", ""], "h e l l a");
        CheckStop("heLLo world heLLa", ["", "", "heLLo", " world", " ", "", ""], "heLLa");
        CheckStop("heLL🫠world heLLa", ["", "", "heLL", "", "", "🫠", "world", " ", "", ""], "heLLa");
        CheckStop("heLLo world heXLa", ["", "", "heLLo", " world", " ", "", ""], "he[XL]La");
        CheckStop("heLLo wOrLd heXLa", ["", "", "heLLo", " ", "", "wOrL", "d", " ", "", ""], "(he[XL]La|wOrld)");
        CheckStop("heLLLLLLL🫠world heLLLLLLLLLLLa",
            ["", "", "", "", "", "heLLLLLLL", "", "", "🫠", "world", " ", "", "", "", "", "", ""], "he(L+)a");
        CheckStopTok("heLLo world heLLa", ["", "", "heLLo", " world", " ", "", ""], "", [], ["heLLa"]);
        CheckStopTok("heQLo world heLLa", ["", "", "heQLo", " world", " ", "", ""], "", [], ["heLLa", "heQLa"]);
        CheckStopTok("heLLo world heQLa", ["", "", "heLLo", " world", " ", "", ""], "", [], ["heLLa", "heQLa"]);
        CheckStopTok("heLLo wOr[123]ld heQLa", ["", "", "heLLo", " ", "wOr", "[", "1", "2", "3", "]", "ld", " ", "", ""],
            "wor[123]", [], ["heLLa", "heQLa"]);
        CheckStopTok("heLLo world he+La", ["", "", "heLLo", " world", " ", "he+", "La"], "", [], ["heLLa", "he+La"]);
    }

    [Fact]
    public void test_stop_controller_tokens()
    {
        var stopTokens = LlgTestUtils.GetTokEnv().TokenizeSpecial("<|end|><|user|>");
        CheckStopTok("hello<|system|><|end|>", ["hello", "<|system|>", ""], "", stopTokens, []);
        CheckStopTok("heLLo world heXL<|user|>", ["", "", "heLLo", " world", " ", "", "", "heXL"], "he[XL]La", stopTokens, []);
        CheckStopTok("heLLo world heXLa", ["", "", "heLLo", " world", " ", "", ""], "he[XL]La", stopTokens, []);
        CheckStopTok("he<|system|>LLo world heXLa", ["", "he<|system|>", "LL", "o", " world", " ", "", ""], "he[XL]La", stopTokens, []);
    }
}
