// Port of derivre-0.3.13/tests/emptiness.rs.

using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Derivre;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public class DerivreEmptinessTests
{
    private const ulong REL_FUEL = 1_000_000;

    private static Regex MkAnd(string a, string b, bool json, ulong fuel)
    {
        var bld = new RegexBuilder();
        RegexAst ast = new RegexAst.And([new RegexAst.ExprRef(bld.MkRegex(a)), new RegexAst.ExprRef(bld.MkRegex(b))]);
        if (json) ast = new RegexAst.JsonQuote(ast, JsonQuoteOptions.Regular());
        var r = bld.Mk(ast);
        return bld.ToRegexLimited(r, fuel);
    }

    private static bool IsContainedIn(string small, string big) => new RegexBuilder().IsContainedIn(small, big, REL_FUEL);

    private static bool IsContainedInPrefixes(string small, string big) => IsContainedInPrefixesExcept(small, big, "");

    private static bool IsContainedInPrefixesExcept(string small, string big, string except)
    {
        var bld = new RegexBuilder();
        RegexAst bigAst = new RegexAst.Regex(big);
        if (except.Length != 0) bigAst = new RegexAst.And([bigAst, new RegexAst.Not(new RegexAst.Regex(except))]);
        var bigE = bld.Mk(bigAst);
        var smallE = bld.MkRegex(small);
        return Regex.IsContainedInPrefixes(bld.Exprset.Clone(), smallE, bigE, REL_FUEL);
    }

    private static void CheckEmpty(string a, string b) => CheckEmptyLimited(a, b, false, ulong.MaxValue);

    private static void CheckEmptyLimited(string a, string b, bool json, ulong fuel)
    {
        Assert.True(MkAnd(a, b, json, fuel).AlwaysEmpty());
        Assert.False(Regex.New(a).AlwaysEmpty());
        Assert.False(Regex.New(b).AlwaysEmpty());
    }

    private static void CheckEmptyOrFailingLimited(string a, string b, bool json, ulong fuel)
    {
        Regex? r = null;
        try
        {
            r = MkAnd(a, b, json, fuel);
        }
        catch (LLGuidanceException)
        {
        }
        if (r is not null) Assert.True(r.AlwaysEmpty());
        Assert.False(Regex.New(a).AlwaysEmpty());
        Assert.False(Regex.New(b).AlwaysEmpty());
    }

    private static void CheckNonEmptyLimited(string a, string b, bool json, ulong fuel) =>
        Assert.False(MkAnd(a, b, json, fuel).AlwaysEmpty(), $"NON-EMPTY {a} and {b}");

    private static void CheckNonEmpty(string a, string b) => CheckNonEmptyLimited(a, b, false, ulong.MaxValue);

    private static void CheckContains(string small, string big)
    {
        Assert.True(IsContainedIn(small, big), $"{small} is not contained in {big}");
        Assert.False(IsContainedIn(big, small), $"{big} is contained in {small}");
    }

    private static void CheckNotContains(string small, string big)
    {
        Assert.False(IsContainedIn(small, big), $"{small} is contained in {big}");
        Assert.False(IsContainedIn(big, small), $"{big} is contained in {small}");
    }

    private static void CheckContainsPrefixes(string small, string big)
    {
        Assert.True(IsContainedInPrefixes(small, big), $"{small} is not contained in {big}");
        Assert.False(IsContainedInPrefixes(big, small), $"{big} is contained in {small}");
    }

    private static void CheckContainsPrefixesExcept(string small, string big, string except) =>
        Assert.True(IsContainedInPrefixesExcept(small, big, except), $"{small} is not contained in {big} - {except}");

    private static void CheckNotContainsPrefixesExcept(string small, string big, string except) =>
        Assert.False(IsContainedInPrefixesExcept(small, big, except), $"{small} is contained in {big} - {except}");

    private static void CheckNotContainsPrefixes(string small, string big)
    {
        Assert.False(IsContainedInPrefixes(small, big), $"{small} is contained in {big}");
        Assert.False(IsContainedInPrefixes(big, small), $"{big} is contained in {small}");
    }

    [Fact]
    public void TestRelevance()
    {
        CheckNonEmpty("[a-z]*X", "[a-b]*X");
        CheckEmpty("[a-z]*X", "[a-z]*Y");
        CheckEmpty("[a-z]+X", "[a-z]+Y");
        CheckNonEmpty("[a-z]+X", "[a-z]+[XY]");
        CheckNonEmpty("[a-z]+X", "[a-z]+q*X");

        // doesn't seem exponential
        CheckEmpty(".*A.{135}", ".*B.{135}");
        CheckNonEmpty(".*A.{135}", ".*B.{134}");
        CheckEmpty(".*A.{135}", "[B-Z]+");
        CheckNonEmpty(".*A.{135}", "[A-Z]+");
    }

    private const string JsonStr = """(\\([\"\\\/bfnrt]|u[a-fA-F0-9]{4})|[^\"\\\x00-\x1F\x7F])*""";

    [Fact]
    public void TestContains()
    {
        CheckContains("[a-b]", "[a-z]");
        CheckContains("[a-b]*", "[a-z]*");
        CheckContains("[a-b]+", "[a-z]+");
        CheckContains("aX", "[a-z]X");
        CheckContains("aX", "[a-z]*X");
        CheckContains("[a-b]*X", "[a-z]*X");

        CheckContains("[a-z]+", JsonStr);
        CheckContains("[a-z\\u{0080}-\\u{FFFF}]+", JsonStr);
        CheckContains("[a-zA-Z\\u{0080}-\\u{10FFFF}]+", JsonStr);
        CheckContains(" [a-zA-Z\\u{0080}-\\u{10FFFF}]*", JsonStr);

        CheckNotContains("[\\\\a-z\\u{0080}-\\u{FFFF}]+", JsonStr);
        CheckNotContains("[\"a-z\\u{0080}-\\u{FFFF}]+", JsonStr);
        CheckNotContains("[\\na-z\\u{0080}-\\u{FFFF}]+", JsonStr);
        CheckNotContains("[\\\\a-z]+", JsonStr);

        CheckContains("[Bb]*B[Bb]{4}", "[BQb]*B[Bb]{4}");
        CheckContains("[B]*B[Bb]", "[BC]*B[Bb]");

        CheckContains("[aA]{0,1}A", "[abA]{0,1}A");
        CheckContains(".*A.{15}", ".+");
        // exponential
        CheckContains(".*A.{8}", ".*[AB].{8}");

        // expecting this to be exponential; the actual cost is around 1M
        Assert.Throws<LLGuidanceException>(() => new RegexBuilder().IsContainedIn(".*A.{8}", ".*[AB].{8}", 100_000));
        Assert.True(new RegexBuilder().IsContainedIn(".*A.{8}", ".*[AB].{8}", 5_000_000));
    }

    private const string JsonStrQ = """(\\([\"\\\/bfnrt]|u[a-fA-F0-9]{4})|[^\"\\\x00-\x1F\x7F])*" """;

    [Fact]
    public void TestPrefixesNormal()
    {
        // note the final "
        var jsonStr = JsonStrQ.TrimEnd();
        CheckContainsPrefixes("[a-z]+", "[a-z]+BBB");

        CheckContainsPrefixes("[a-z]+", jsonStr);
        CheckContainsPrefixes("[a-z\\u{0080}-\\u{FFFF}]+", jsonStr);
        CheckContainsPrefixes("[a-zA-Z\\u{0080}-\\u{10FFFF}]+", jsonStr);
        CheckContainsPrefixes(" [a-zA-Z\\u{0080}-\\u{10FFFF}]*", jsonStr);
        CheckNotContainsPrefixes("[\\\\a-z\\u{0080}-\\u{FFFF}]+", jsonStr);
        CheckNotContainsPrefixes("[\\\\a-z\\u{0080}-\\u{FFFF}]+", jsonStr);
        CheckNotContainsPrefixes("[\"a-z\\u{0080}-\\u{FFFF}]+", jsonStr);
        CheckNotContainsPrefixes("[\\na-z\\u{0080}-\\u{FFFF}]+", jsonStr);
        CheckNotContainsPrefixes("[\\\\a-z]+", jsonStr);

        CheckContainsPrefixes("[a-z]+", jsonStr);

        CheckContainsPrefixesExcept("[abc]+", "[abcd]+Q", "aQ");
        CheckContainsPrefixesExcept("[a-z]+", jsonStr, "(foo|bar)\"");
    }

    [Fact]
    public void TestPrefixesNum()
    {
        CheckContainsPrefixes("[1-9][0-9]*", "[0-9]*");
        CheckContainsPrefixes("[1-9][0-9]*", "([1-9][0-9]*|0)");
        CheckContainsPrefixes("[1-9][0-9]*", "-?[1-9][0-9]*");
        CheckContainsPrefixes("[1-9][0-9]*", "-?(0|[1-9][0-9]*)");
        CheckContainsPrefixes("[1-9][0-9]*", "-?(0|[1-9][0-9]*)");
        CheckContainsPrefixes("[1-9][0-9]*", "-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?");
        CheckContainsPrefixes("[1-9][0-9]*", "([0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?");
    }

    [Fact]
    public void TestPrefixesExcept()
    {
        CheckNotContainsPrefixesExcept("f", "fQ", "fQ");

        CheckContainsPrefixesExcept("[a-z]+", "[a-zB]+Q", "(foo|bar)Q");
        CheckContainsPrefixesExcept("[a-z]{0,5}", "[a-zB]{0,6}Q", "(foox|bar)Q");
        CheckContainsPrefixesExcept("[a-z]{0,5}", "[a-zB]{0,5}Q", "(foox|bar)Q");
        CheckNotContainsPrefixesExcept("[a-z]{0,5}", "[a-zB]{0,5}Q", "(fooxx|bar)Q");
        CheckContainsPrefixesExcept("[a-z]+", "[a-zB]+", "(foo|bar)");

        CheckContainsPrefixesExcept("[a-z]{0,5}", "[a-zB]{0,5}Q", "(fooQ|barQ)");
        // we're not smart enough to factor Q out of the expression, so this one may be fixed in future
        CheckNotContainsPrefixesExcept("[a-z]{0,4}", "[a-zB]{0,4}Q", "(fooQ|barQ)");
        // but this one should fail
        CheckNotContainsPrefixesExcept("[a-z]{0,4}", "[a-zB]{0,4}Q", "(foozQ|barQ)");

        CheckContainsPrefixesExcept("[a-z]{0,5}", "[a-zB]{0,6}Q", "(foo|bar)M");
    }

    [Fact]
    public void TestEmptinessRepeats()
    {
        const ulong lim = 5000;
        foreach (var json in new[] { false, true })
        {
            CheckNonEmptyLimited(".*(.+[@].+[.]___).*", "(?s:.{10,200})", json, lim);
            CheckNonEmptyLimited("[A-Z0-9]*([RD][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][XYZ])[A-Z0-9]*",
                "(?s:.{0,36})", json, lim);
            CheckNonEmptyLimited(".*([a-zA-Z0-9_.-]+).*", "(?s:.{3,255})", json, lim);
            CheckNonEmptyLimited("([\\+\\w-]{5,96})", "(?s:.{5,96})", json, lim);
            CheckNonEmptyLimited("([\\w\\-]+)", "(?s:.{8,256})", json, lim);
            CheckNonEmptyLimited("([\\+\\w-]{50,})", "(?s:.{3,50})", json, lim);
            CheckNonEmptyLimited("(([a-z0-9])+)", "(?s:.{10000,})", json, lim);
            CheckNonEmptyLimited(".*([RD][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][KMRASPDHEG]).*",
                "(?s:.{0,36})", json, lim);
            CheckNonEmptyLimited(".*([RD][0-9]{30}[KMRASPDHEG]).*", "(?s:.{0,36})", json, lim);
            CheckEmptyOrFailingLimited("([abc]{5,96})", "(?s:[def]{5,96})", json, lim);
            CheckEmptyOrFailingLimited("([\\+\\w-]{50,})", "(?s:.{3,30})", json, lim);
            CheckEmptyOrFailingLimited("([\\+\\w-]{50,})", "(?s:.{3,49})", json, lim);
        }
    }

    [Fact]
    public void TestMultipleOf()
    {
        for (uint d = 1; d <= 300; d++)
        {
            var r = new RegexBuilder();
            var id = r.Mk(new RegexAst.MultipleOf(d, 0));
            var rx = r.ToRegex(id);
            Assert.False(rx.IsMatch(""));
            Assert.False(rx.IsMatch("-1"));
            for (uint t = 0; t < 7 * d; t++)
                Assert.True(rx.IsMatch(t.ToString()) == (t % d == 0), $"{t} % {d} == {t % d}");
        }
    }

    [Fact]
    public void TestMultipleOfFractional()
    {
        for (uint d = 1; d <= 300; d++)
        {
            for (uint scale = 1; scale <= 5; scale++)
            {
                var r = new RegexBuilder();
                var id = r.Mk(new RegexAst.MultipleOf(d, scale));
                var rx = r.ToRegex(id);
                Assert.False(rx.IsMatch(""));
                Assert.False(rx.IsMatch("-1"));
                var scaleFactor = ExprSetTestAccess.Pow10(scale);
                for (uint t = 0; t < 7 * d; t++)
                {
                    var s = $"{t / scaleFactor}.{(t % scaleFactor).ToString().PadLeft((int)scale, '0')}";
                    Assert.True(rx.IsMatch(s) == (t % d == 0), $"{t} % {d} == {t % d}");
                }
            }
        }
    }

    private static void RemainderIsCheck(bool shouldBeEmpty, uint d, uint s, string otherRx)
    {
        var bld = new RegexBuilder();
        var id = bld.Mk(new RegexAst.And([new RegexAst.Regex(otherRx), new RegexAst.MultipleOf(d, s)]));
        var rx = bld.ToRegex(id);
        Assert.True(rx.AlwaysEmpty() == shouldBeEmpty, $"empty({d} % & {otherRx}) != {shouldBeEmpty}");
    }

    private static void RemainderIsEmpty(uint d, uint s, string otherRx) => RemainderIsCheck(true, d, s, otherRx);

    private static void RemainderIsNonEmpty(uint d, uint s, string otherRx) => RemainderIsCheck(false, d, s, otherRx);

    [Fact]
    public void TestRemainderIsRelevance()
    {
        RemainderIsNonEmpty(2, 0, "[0-9]+");
        RemainderIsNonEmpty(3, 0, "[2]+");
        RemainderIsEmpty(3, 0, "[a-z]*");
        RemainderIsEmpty(2, 0, "[3579]+");
    }

    [Fact]
    public void TestRemainderIsRelevanceFractional()
    {
        RemainderIsNonEmpty(2, 1, "[0-9]+\\.[0-9]");
        RemainderIsNonEmpty(3, 1, "[0-9]+\\.[0369]"); // e.g. 3.0, 3.3, ...
        RemainderIsNonEmpty(3, 1, "[0-9]+\\.2"); // e.g. 1.2
        RemainderIsEmpty(2, 1, "[0-9]+\\.[3579]");
        RemainderIsEmpty(3, 1, "[12]\\.[0369]");

        // 2.x can be a multiple of 2.125
        RemainderIsNonEmpty(2125, 3, "2\\.[0-9]+");
        // 1.x can never be a multiple of 2.125
        RemainderIsEmpty(2125, 3, "1(\\.[0-9]+)?");

        // 2.1x can be a multiple of 2.125
        RemainderIsNonEmpty(2125, 3, "2\\.1[0-9]*");
        // 2.0x can never be a multiple of 2.125
        RemainderIsEmpty(2125, 3, "2\\.0[0-9]*");
        // 2.2x can never be a multiple of 2.125
        RemainderIsEmpty(2125, 3, "2\\.2[0-9]*");

        // 2.12x can be a multiple of 2.125
        RemainderIsNonEmpty(2125, 3, "2\\.12[0-9]*");
        // 2.11x can never be a multiple of 2.125
        RemainderIsEmpty(2125, 3, "2\\.11[0-9]*");
        // 2.13x can never be a multiple of 2.125
        RemainderIsEmpty(2125, 3, "2\\.13[0-9]*");
    }
}

internal static class ExprSetTestAccess
{
    public static uint Pow10(uint s) => ExprSet.Pow10(s);
}
