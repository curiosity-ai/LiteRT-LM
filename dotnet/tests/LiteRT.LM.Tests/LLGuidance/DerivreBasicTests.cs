// Port of derivre-0.3.13/tests/basic.rs (and the checks of src/derivre.rs main()).

using LiteRT.LM.LLGuidance.Derivre;
using Xunit;
using RegexSyntaxParserBuilder = LiteRT.LM.LLGuidance.RegexSyntax.ParserBuilder;

namespace LiteRT.LM.Tests.LLGuidance;

internal static class Rx
{
    public static void CheckIsMatch(Regex rx, string s, bool exp)
    {
        if (rx.IsMatch(s) != exp)
            throw new Xunit.Sdk.XunitException($"error for: {s}; expected {(exp ? "match" : "no match")}");
    }

    public static void Match(Regex rx, string s) => CheckIsMatch(rx, s, true);

    public static void MatchMany(Regex rx, params string[] ss)
    {
        foreach (var s in ss) Match(rx, s);
    }

    public static void NoMatch(Regex rx, string s) => CheckIsMatch(rx, s, false);

    public static void NoMatchMany(Regex rx, params string[] ss)
    {
        foreach (var s in ss) NoMatch(rx, s);
    }

    public static void Look(Regex rx, string s, int? exp)
    {
        var res = rx.LookaheadLen(s);
        if (res != exp)
            throw new Xunit.Sdk.XunitException($"lookahead len error for: {s}; expected {exp}, got {res}");
    }
}

public class DerivreBasicTests
{
    [Fact]
    public void TestBasic()
    {
        var rx = Regex.New("a[bc](de|fg)");
        Rx.NoMatch(rx, "abd");
        Rx.Match(rx, "abde");
        Rx.NoMatch(rx, "abdea");

        rx = Regex.New("a[bc]*(de|fg)*x");
        Rx.NoMatchMany(rx, "", "a", "b", "axb");
        Rx.MatchMany(rx, "ax", "abdex", "abcbcbcbcdex", "adefgdefgx");

        rx = Regex.New("(A|foo)*");
        Rx.MatchMany(rx, "", "A", "foo", "Afoo", "fooA", "foofoo", "AfooA", "Afoofoo");

        rx = Regex.New("[abcquv][abdquv]");
        Rx.MatchMany(rx, "aa", "ab", "ba", "ca", "cd", "ad", "aq", "qa", "qd");
        Rx.NoMatchMany(rx, "cc", "dd", "ac", "ac", "bc");

        rx = Regex.New("ab{3,5}c");
        Rx.MatchMany(rx, "abbbc", "abbbbc", "abbbbbc");
        Rx.NoMatchMany(rx, "", "ab", "abc", "abbc", "abbb", "abbbx", "abbbbbbc");

        rx = Regex.New("x*A[0-9]{5}");
        Rx.MatchMany(rx, "A12345", "xxxxxA12345", "xA12345");
        Rx.NoMatchMany(rx, "A1234", "xxxxxA123456", "xA123457");
    }

    [Fact]
    public void TestDerivreMain()
    {
        var rx = Regex.New("[ab]c");
        Assert.True(rx.IsMatch("ac"));
        Assert.True(rx.IsMatch("bc"));
        Assert.False(rx.IsMatch("xxac"));
        Assert.False(rx.IsMatch("acxx"));

        rx = Regex.New("[abx]*(?P<stop>[xq]*y)");
        Assert.Equal(1, rx.LookaheadLen("axxxxxxxy"));
        Assert.Equal(4, rx.LookaheadLen("axxxxxxxqqqy"));
        Assert.Null(rx.LookaheadLen("axxxxxxxqqq"));
        Assert.Null(rx.LookaheadLen("ccqy"));

        rx = Regex.New("a[bc](de|fg)");
        Rx.Look(rx, "abde", 0);

        rx = Regex.NewWithParser(new RegexSyntaxParserBuilder().Build(), "a(bc+|b[eh])g|.h");
        Rx.NoMatch(rx, "abh");
    }

    [Fact]
    public void TestUnicode()
    {
        var rx = Regex.New("źółw");
        Rx.NoMatch(rx, "zolw");
        Rx.Match(rx, "źółw");
        Rx.NoMatch(rx, "źół");

        rx = Regex.New("[źó]łw");
        Rx.Match(rx, "ółw");
        Rx.Match(rx, "źłw");
        Rx.NoMatch(rx, "źzłw");

        rx = Regex.New("x[©ª«]y");
        Rx.MatchMany(rx, "x©y", "xªy", "x«y");
        Rx.NoMatchMany(rx, "x®y", "x¶y", "x°y", "x¥y");

        rx = Regex.New("x[ab«\u07ff\u0800]y");
        Rx.MatchMany(rx, "xay", "xby", "x«y", "x\u07ffy", "x\u0800y");
        Rx.NoMatchMany(rx, "xcy", "xªy", "x\u07fey", "x\u0801y");

        rx = Regex.New("x[ab«\u07ff-\u0801]y");
        Rx.MatchMany(rx, "xay", "xby", "x«y", "x\u07ffy", "x\u0800y", "x\u0801y");
        Rx.NoMatchMany(rx, "xcy", "xªy", "x\u07fey", "x\u0802y");

        rx = Regex.New(".");
        Rx.NoMatch(rx, "\n");
        Rx.MatchMany(rx, "a", "1", " ", "\r");

        rx = Regex.New("a.*b");
        Rx.MatchMany(rx, "ab", "a123b", "a \r\t123b");
        Rx.NoMatchMany(rx, "a", "a\nb", "a1\n2b");
    }

    [Fact]
    public void TestLookaround()
    {
        var rx = Regex.New("[ab]*(?P<stop>xx)");
        Rx.Match(rx, "axx");
        Rx.Look(rx, "axx", 2);
        Rx.Look(rx, "ax", null);

        rx = Regex.New("[ab]*(?P<stop>x*y)");
        Rx.Look(rx, "axy", 2);
        Rx.Look(rx, "ay", 1);
        Rx.Look(rx, "axxy", 3);
        Rx.Look(rx, "aaaxxy", 3);
        Rx.Look(rx, "abaxxy", 3);
        Rx.NoMatchMany(rx, "ax", "bx", "aaayy", "axb", "axyxx");

        rx = Regex.New("[abx]*(?P<stop>[xq]*y)");
        Rx.Look(rx, "axxxxxxxy", 1);
        Rx.Look(rx, "axxxxxxxqy", 2);
        Rx.Look(rx, "axxxxxxxqqqy", 4);

        rx = Regex.New("(f|foob)(?P<stop>o*y)");
        Rx.Look(rx, "fooby", 1);
        Rx.Look(rx, "fooy", 3);
        Rx.Look(rx, "fy", 1);
    }

    [Fact]
    public void Utf8Dfa()
    {
        var parser = new RegexSyntaxParserBuilder().Unicode(false).Utf8(false).IgnoreWhitespace(true).Build();
        const string utf8Rx = """
               ( [\x00-\x7F]                        # ASCII
               | [\xC2-\xDF][\x80-\xBF]             # non-overlong 2-byte
               |  \xE0[\xA0-\xBF][\x80-\xBF]        # excluding overlongs
               | [\xE1-\xEC\xEE\xEF][\x80-\xBF]{2}  # straight 3-byte
               |  \xED[\x80-\x9F][\x80-\xBF]        # excluding surrogates
               |  \xF0[\x90-\xBF][\x80-\xBF]{2}     # planes 1-3
               | [\xF1-\xF3][\x80-\xBF]{3}          # planes 4-15
               |  \xF4[\x80-\x8F][\x80-\xBF]{2}     # plane 16
               )*
            """;
        var rx = Regex.NewWithParser(parser, utf8Rx);
        var compiled = rx.Dfa();
        Assert.True(compiled.Length > 256);
        // the DFA accepts exactly valid UTF-8
        Assert.True(rx.IsMatch("aąę≈ø¬\U0001f600"));
        Assert.False(rx.IsMatchBytes([0xC0, 0x80]));
        Assert.False(rx.IsMatchBytes([0xED, 0xA0, 0x80]));
    }

    [Fact]
    public void Utf8Restrictions()
    {
        var rx = Regex.New("(.|\n)*");
        Rx.MatchMany(rx, "", "a", "\n", "\n\n", "\x00", "\x7f");
        var s0 = rx.InitialState();
        Assert.True(rx.Transition(s0, 0x80).IsDead);
        Assert.True(rx.Transition(s0, 0xC0).IsDead);
        Assert.True(rx.Transition(s0, 0xC1).IsDead);
        // more overlong:
        Assert.True(rx.TransitionBytes(s0, [0xE0, 0x80]).IsDead);
        Assert.True(rx.TransitionBytes(s0, [0xE0, 0x9F]).IsDead);
        Assert.True(rx.TransitionBytes(s0, [0xF0, 0x80]).IsDead);
        Assert.True(rx.TransitionBytes(s0, [0xF0, 0x8F]).IsDead);
        // surrogates:
        Assert.True(rx.TransitionBytes(s0, [0xED, 0xA0]).IsDead);
        Assert.True(rx.TransitionBytes(s0, [0xED, 0xAF]).IsDead);
        Assert.True(rx.TransitionBytes(s0, [0xED, 0xBF]).IsDead);
    }

    [Fact]
    public void Trie()
    {
        var rx = Regex.New("(foo|far|bar|baz)");
        Rx.MatchMany(rx, "foo", "far", "bar", "baz");
        Rx.NoMatchMany(rx, "fo", "fa", "b", "ba", "baa", "f", "faz");

        rx = Regex.New("(foobarbazqux123|foobarbazqux124)");
        Rx.MatchMany(rx, "foobarbazqux123", "foobarbazqux124");
        Rx.NoMatchMany(rx, "foobarbazqux12", "foobarbazqux125", "foobarbazqux12x");

        rx = Regex.New("(1a|12a|123a|1234a|12345a|123456a)");
        Rx.MatchMany(rx, "1a", "12a", "123a", "1234a", "12345a", "123456a");
        Rx.NoMatchMany(rx, "1234567a", "123456", "12345", "1234", "123", "12", "1");
    }

    [Fact]
    public void UnicodeCase()
    {
        var rx = Regex.New("(?i)Żółw");
        Rx.MatchMany(rx, "Żółw", "żółw", "ŻÓŁW", "żóŁw");
        Rx.NoMatchMany(rx, "zółw");

        rx = Regex.New("Żółw");
        Rx.Match(rx, "Żółw");
        Rx.NoMatchMany(rx, "żółw", "ŻÓŁW", "żóŁw");
    }

    private static void ValidateNextByte(Regex rx, (NextByte, byte)[] data)
    {
        var s = rx.InitialState();
        foreach (var (exp, b) in data)
        {
            var nb = rx.GetNextByte(s);
            Assert.Equal(exp, nb);
            if (nb == NextByte.ForcedEOI) Assert.True(rx.IsAccepting(s));
            else if (nb == NextByte.Dead) Assert.True(s.IsDead);
            s = rx.Transition(s, b);
            if (nb == NextByte.ForcedEOI)
            {
                Assert.True(s.IsDead);
                Assert.Equal(NextByte.Dead, rx.GetNextByte(s));
            }
        }
    }

    [Fact]
    public void NextByteTest()
    {
        ValidateNextByte(Regex.New("a[bc]*dx"),
        [
            (NextByte.ForcedByte((byte)'a'), (byte)'a'),
            (NextByte.SomeBytes2((byte)'b', (byte)'c'), (byte)'b'),
            (NextByte.SomeBytes2((byte)'b', (byte)'c'), (byte)'d'),
            (NextByte.ForcedByte((byte)'x'), (byte)'x'),
            (NextByte.ForcedEOI, (byte)'x'),
        ]);
        ValidateNextByte(Regex.New("abdx|aBDy"),
        [
            (NextByte.ForcedByte((byte)'a'), (byte)'a'),
            (NextByte.SomeBytes2((byte)'B', (byte)'b'), (byte)'B'),
            (NextByte.ForcedByte((byte)'D'), (byte)'D'),
        ]);
        ValidateNextByte(Regex.New("foo|bar"),
        [
            (NextByte.SomeBytes2((byte)'b', (byte)'f'), (byte)'f'),
            (NextByte.ForcedByte((byte)'o'), (byte)'o'),
            (NextByte.ForcedByte((byte)'o'), (byte)'o'),
            (NextByte.ForcedEOI, (byte)'X'),
        ]);
    }

    private static Regex CheckOneQuote(string rxs, JsonQuoteOptions options, bool allowNl)
    {
        string[] validAnyString = ["a", "A", "!", " ", "\\\"", "\\b", "\\f", "\\r", "\\t", "\\\\"];
        string[] validAnyStringUnicode = ["\\u001A", "\\u001a", "\\u0000", "\\u0001", "\\u0008"];
        string[] invalidAnyString = ["\n", "\t", "\"", "\\", "\\'", "aa"];
        string[] stringAllowingNl = options.IsAllowed((byte)'u')
            ? ["\\n", "\\u000A", "\\u000a"]
            : ["\\n", "\\n", "\\n"];

        var b = new RegexBuilder();
        var e = b.MkRegex(rxs);
        e = b.JsonQuote(e, options);
        var rx = b.ToRegex(e);
        Rx.MatchMany(rx, validAnyString);
        Rx.NoMatchMany(rx, invalidAnyString);
        if (options.IsAllowed((byte)'u')) Rx.MatchMany(rx, validAnyStringUnicode);
        else Rx.NoMatchMany(rx, validAnyStringUnicode);
        if (allowNl) Rx.MatchMany(rx, stringAllowingNl);
        else Rx.NoMatchMany(rx, stringAllowingNl);
        return rx;
    }

    private static void CheckJsonQuote(JsonQuoteOptions options, string rxs, string[] shouldMatch, string[] shouldNotMatch)
    {
        var b = new RegexBuilder();
        var e = b.Mk(new RegexAst.JsonQuote(new RegexAst.Regex(rxs), options));
        var rx = b.ToRegex(e);
        Rx.MatchMany(rx, shouldMatch);
        Rx.NoMatchMany(rx, shouldNotMatch);
    }

    [Fact]
    public void TestJsonQuote()
    {
        var b = new RegexBuilder();
        foreach (var options in new[] { JsonQuoteOptions.NoUnicodeRaw(), JsonQuoteOptions.WithUnicodeRaw() })
        {
            var e = b.MkRegex("[abc\"]");
            e = b.JsonQuote(e, options);
            var rx = b.ToRegex(e);
            Rx.MatchMany(rx, "a", "b", "c", "\\\"");
            Rx.NoMatchMany(rx, "A", "\"", "\\");

            CheckJsonQuote(options, "\"", ["\\\""], ["\"", "a", ""]);
            CheckJsonQuote(options, "\\\\", ["\\\\"], ["\\", "a", ""]);
            if (options.IsAllowed((byte)'u')) CheckJsonQuote(options, "\\x7F", ["\\u007F"], ["\x7F", "a", ""]);

            CheckOneQuote(".", options, false);
            CheckOneQuote(".|\n", options, true);

            rx = CheckOneQuote("[^\\u0017]", options, true);
            Rx.NoMatchMany(rx, "\\u0017");
        }
    }

    [Fact]
    public void TestJsonQbig()
    {
        var b = new RegexBuilder();
        var options = JsonQuoteOptions.WithUnicodeRaw();
        const string rx = "\\w+[\\\\](\\w+\\.)*\\w+\\.dll";
        var e0 = b.MkRegex(rx);
        var c0 = b.Exprset.Cost;
        var e = b.JsonQuote(e0, options);
        var c1 = b.Exprset.Cost;
        Assert.True(c1 >= c0);
        Assert.NotEmpty(b.Exprset.ExprToString(e));
        var r = b.ToRegex(e);
        Rx.MatchMany(r, "foo\\\\bar.dll", "a\\\\b.c.dll");
        Rx.NoMatchMany(r, "foo\\bar.dll");
    }

    [Fact]
    public void TestJsonUxxxx()
    {
        var b = new RegexBuilder();
        var options = JsonQuoteOptions.WithUnicodeRaw();
        var e0 = b.MkRegex(".");
        var e = b.JsonQuote(e0, options);
        var rx = b.ToRegex(e);
        for (var x = 0; x <= 0xffff; x++)
        {
            foreach (var s in new[] { $"\\u{x:X4}", $"\\u{x:x4}" })
            {
                if (x == 0x007f || (x <= 0x001f && x != 0x000a)) Rx.Match(rx, s);
                else Rx.NoMatch(rx, s);
            }
        }
    }

    [Fact]
    public void TestJsonAnd()
    {
        var b = new RegexBuilder();
        var options = JsonQuoteOptions.WithUnicodeRaw();

        var e0 = b.MkRegexAnd(["[a-z]+", "(foo|bar|Baz)"]);
        var e = b.JsonQuote(e0, options);
        var rx = b.ToRegex(e);
        Rx.MatchMany(rx, "foo", "bar");
        Rx.NoMatchMany(rx, "xoo", "Baz");

        e0 = b.MkRegexAnd(["[a-z\n]+", "(foo\n|bar|Baz)"]);
        e = b.JsonQuote(e0, options);
        rx = b.ToRegex(e);
        Rx.MatchMany(rx, "foo\\n", "bar");
        Rx.NoMatchMany(rx, "foo\n", "xoo", "Baz");

        // contained_in(a,b) == a & ~b
        e0 = b.MkContainedIn("[a-z\n]+", "(foo\n|bar|Baz)");
        e = b.JsonQuote(e0, options);
        rx = b.ToRegex(e);
        Rx.NoMatchMany(rx, "foo\\n", "q\n", "foo\\u000a", "bar", "Baz", "QUX");
        Rx.MatchMany(rx, "foo", "fooo\\n", "baar");
    }

    private static Regex MkSearchRegex(string rx)
    {
        var b = new RegexBuilder();
        return b.ToRegex(b.MkRegexForSerach(rx));
    }

    private static void AssertSearch(string searchRx, string matchRx)
    {
        var b = new RegexBuilder();
        var e0 = b.MkRegexForSerach(searchRx);
        var e1 = b.MkRegex($"(?s:{matchRx})");
        if (e0 != e1)
            throw new Xunit.Sdk.XunitException(
                $"search regex {b.Exprset.ExprToString(e0)} != match regex {b.Exprset.ExprToString(e1)} (based on {searchRx} != {matchRx})");
    }

    [Fact]
    public void TestSearch()
    {
        var rx = MkSearchRegex("foo");
        Rx.MatchMany(rx, "foo", "fooa", "afoo", "afooa");
        Rx.NoMatchMany(rx, "fo", "foO", "");

        rx = MkSearchRegex("^foo");
        Rx.MatchMany(rx, "foo", "fooa");
        Rx.NoMatchMany(rx, "fo", "foO", "afoo", "afooa");

        AssertSearch("foo", ".*foo.*");
        AssertSearch("^foo", "foo.*");
        AssertSearch("foo$", ".*foo");
        AssertSearch("[ab]$", ".*[ab]");
        AssertSearch("^$|foo", "|.*foo.*");
        AssertSearch("^$|foo$", "|.*foo");
        AssertSearch("^$|^foo$", "|foo");
        AssertSearch("^$|^foo", "|foo.*");
        AssertSearch("(^$)|(foo$)", "|.*foo");
        AssertSearch("(?s:a.*b)", ".*a.*b.*");
        AssertSearch("(abc)", ".*(abc).*");
        AssertSearch("baz|qux", ".*(baz|qux).*");
        AssertSearch("^hello", "hello.*");
        AssertSearch("world$", ".*world");
        AssertSearch("^hello$", "hello");
        AssertSearch("\\d+", ".*\\d+.*");
        AssertSearch("(?:abc)+", ".*(?:abc)+.*");
        AssertSearch("^[a-z]*$", "[a-z]*");
        AssertSearch("^(a|b)$", "a|b");
        AssertSearch("^(foo)*$", "(foo)*");
        AssertSearch("^(^foo$)$|^$", "foo|");
        AssertSearch("colou?r", ".*colou?r.*");
        AssertSearch("[0-9]{2,4}", ".*[0-9]{2,4}.*");
        AssertSearch("^[^a-z]+$", "[^a-z]+");
        AssertSearch("file\\.txt", ".*file\\.txt.*");
    }

    /// <summary>Regression test for guidance-ai/llguidance#326 (json_quote of a long literal with \n).</summary>
    [Fact]
    public void TestJsonQuoteLongLiteralWithNewline()
    {
        var options = JsonQuoteOptions.Regular();
        const string longStr = "Welcome, dear Rosencrantz and Guildenstern!\nMoreover that we much did long to ";
        var b = new RegexBuilder();
        var lit = b.Mk(new RegexAst.Literal(longStr));
        var quoted = b.JsonQuote(lit, options);
        var rx = b.ToRegex(quoted);
        Rx.Match(rx, "\"Welcome, dear Rosencrantz and Guildenstern!\\nMoreover that we much did long to \"");
        Rx.NoMatch(rx, "\"Welcome, dear Rosencrantz and Guildenstern!\\nMore\"");
    }
}
