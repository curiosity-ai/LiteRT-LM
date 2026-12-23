// Ports of llguidance-1.9.1's inline unit tests: regex_rewrite.rs, substring.rs, json/numeric.rs (test_ranges,
// test_decimal, test_number_bounds), plus serde_json-compatibility checks of Json/SerdeJson.cs.

using System.Globalization;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Json;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public class LLGuidanceUnitTests
{
    // ---- regex_rewrite.rs ----

    [Theory]
    [InlineData(@"\d", "d", "[0-9]")]
    [InlineData(@"\D", "d", "[^0-9]")]
    [InlineData(@"\w", "w", "[0-9a-zA-Z_]")]
    [InlineData(@"\W", "w", "[^0-9a-zA-Z_]")]
    [InlineData(@"\s", "s", "[ \\t\\n\\r\\f\\v]")]
    [InlineData(@"\S", "s", "[^ \\t\\n\\r\\f\\v]")]
    [InlineData(@"\d", "", @"\d")]
    [InlineData(@"\w", "d", @"\w")]
    [InlineData("/a\nb\rc\td", "dws", @"\/a\nb\rc\td")]
    [InlineData(@"\d\w\s\D\W\S", "dws", "[0-9][0-9a-zA-Z_][ \\t\\n\\r\\f\\v][^0-9][^0-9a-zA-Z_][^ \\t\\n\\r\\f\\v]")]
    [InlineData(@"\X", "", @"\X")]
    [InlineData(@"\@", "", @"\@")]
    [InlineData("/", "", @"\/")]
    [InlineData(@"\/", "", @"\/")]
    [InlineData(@"\//", "", @"\/\/")]
    [InlineData(@"/\//", "", @"\/\/\/")]
    [InlineData(@"\\", "", @"\\")]
    [InlineData("\"", "", "\"")]
    [InlineData("a\"b", "", "a\"b")]
    public void RegexToLark(string input, string ascii, string expected) => Assert.Equal(expected, RegexRewrite.RegexToLark(input, ascii));

    // ---- substring.rs ----

    private const string Fox = "The quick brown fox jumps over the lazy dog.";
    private const string Korean = "빠른 갈색 여우가 게으른 개를 뛰어넘었다.";

    [Fact]
    public void TokenizeChars()
    {
        var tokens = Substring.ChunkIntoChars(Fox);
        Assert.Equal(Fox, string.Concat(tokens));
        Assert.Equal(Fox.Select(c => c.ToString()), tokens);
        var k = Substring.ChunkIntoChars(Korean);
        Assert.Equal(Korean, string.Concat(k));
        Assert.Equal(Korean.Select(c => c.ToString()), k);
    }

    [Fact]
    public void TokenizeWords()
    {
        Assert.Equal(["The", " ", "quick", " ", "brown", " ", "fox", " ", "jumps", " ", "over", " ", "the", " ", "lazy", " ", "dog", "."],
            Substring.ChunkIntoWords(Fox));
        Assert.Equal(["빠른", " ", "갈색", " ", "여우가", " ", "게으른", " ", "개를", " ", "뛰어넘었다", "."], Substring.ChunkIntoWords(Korean));
    }

    private static Regex SubstringRegex(List<string> chunks)
    {
        var builder = new RegexBuilder();
        var expr = Substring.Build(builder, chunks);
        return builder.ToRegex(expr);
    }

    [Fact]
    public void SubstringChars()
    {
        var rx = SubstringRegex(Substring.ChunkIntoChars(Fox));
        Assert.True(rx.IsMatch(Fox));
        Assert.True(rx.IsMatch("The quick brown fox"));
        Assert.True(rx.IsMatch("he quick brow"));
        Assert.True(rx.IsMatch("fox jump"));
        Assert.True(rx.IsMatch("dog."));
        Assert.False(rx.IsMatch("brown fx"));
        var k = SubstringRegex(Substring.ChunkIntoChars(Korean));
        Assert.True(k.IsMatch(Korean));
        Assert.True(k.IsMatch("빠른 갈색 여우가 게으른"));
        Assert.True(k.IsMatch("른 갈색 여우"));
        Assert.True(k.IsMatch("여우가 게으"));
        Assert.True(k.IsMatch("뛰어넘었다."));
        Assert.False(k.IsMatch("갈색 여가"));
    }

    [Fact]
    public void SubstringWords()
    {
        var rx = SubstringRegex(Substring.ChunkIntoWords(Fox));
        Assert.True(rx.IsMatch(Fox));
        Assert.True(rx.IsMatch("The quick brown fox"));
        Assert.False(rx.IsMatch("he quick brow"));
        Assert.False(rx.IsMatch("fox jump"));
        Assert.True(rx.IsMatch("dog."));
        Assert.False(rx.IsMatch("brown fx"));
        var k = SubstringRegex(Substring.ChunkIntoWords(Korean));
        Assert.True(k.IsMatch(Korean));
        Assert.True(k.IsMatch("빠른 갈색 여우가 게으른"));
        Assert.False(k.IsMatch("른 갈색 여우"));
        Assert.False(k.IsMatch("여우가 게으"));
        Assert.True(k.IsMatch("뛰어넘었다."));
        Assert.False(k.IsMatch("갈색 여가"));
    }

    // ---- json/numeric.rs: test_ranges ----

    private static void DoTestIntRange(string rx, long? left, long? right)
    {
        var re = Regex.New(rx);
        for (var n = (left ?? 0) - 1000; n <= (right ?? 0) + 1000; n++)
        {
            var matches = re.IsMatch(n.ToString(CultureInfo.InvariantCulture));
            var expected = (left == null || left <= n) && (right == null || n <= right);
            Assert.True(expected == matches, $"{n}: expected {expected} for [{left}, {right}] with {rx}");
        }
    }

    [Fact]
    public void IntRange()
    {
        (long?, long?)[] cases =
        [
            (0, 9), (1, 7), (0, 99), (13, 170), (13, 17), (13, 27), (13, 57), (72, 91), (723, 915), (23, 915), (-1, 915),
            (-9, 9), (-3, 3), (-3, 0), (-72, 13), (null, 0), (null, 7), (null, 23), (null, 725), (null, -1), (null, -17),
            (null, -283), (0, null), (2, null), (33, null), (234, null), (-1, null), (-87, null), (-329, null), (null, null),
            (-13, -13), (-1, -1), (0, 0), (1, 1), (13, 13),
        ];
        foreach (var (l, r) in cases) DoTestIntRange(Numeric.RxIntRange(l, r), l, r);
    }

    private static void DoTestFloatRange(string rx, double? left, double? right, bool leftInclusive, bool rightInclusive)
    {
        var re = Regex.New(rx);
        long? leftInt = left is { } x0 ? (!leftInclusive && x0 == Math.Ceiling(x0) ? (long)Math.Ceiling(x0) + 1 : (long)Math.Ceiling(x0)) : null;
        long? rightInt = right is { } y0 ? (!rightInclusive && y0 == Math.Floor(y0) ? (long)Math.Floor(y0) - 1 : (long)Math.Floor(y0)) : null;
        DoTestIntRange(rx, leftInt, rightInt);
        const double eps1 = 0.0000001, eps2 = 0.01;
        double[] tests = [left ?? -1000.0, right ?? 1000.0, 0.0, leftInt ?? -1000, rightInt ?? 1000];
        foreach (var x in tests)
        {
            foreach (var offset in new[] { 0.0, -eps1, eps1, -eps2, eps2, 1.0, -1.0 })
            {
                var n = x + offset;
                var matches = re.IsMatch(RustFmt.F64(n));
                var leftCond = left == null || left < n || (left == n && leftInclusive);
                var rightCond = right == null || right > n || (right == n && rightInclusive);
                Assert.True((leftCond && rightCond) == matches, $"{RustFmt.F64(n)} with {rx} ({left} {right} {leftInclusive} {rightInclusive})");
            }
        }
    }

    [Fact]
    public void FloatRange()
    {
        (double?, double?)[] cases =
        [
            (0.0, 10.0), (-10.0, 0.0), (0.5, 0.72), (0.5, 1.72), (0.5, 1.32), (0.45, 0.5), (0.3245, 0.325), (0.443245, 0.44325),
            (1.0, 2.34), (1.33, 2.0), (1.0, 10.34), (1.33, 10.0), (-1.33, 10.0), (-17.23, -1.33), (-1.23, -1.221),
            (-10.2, 45293.9), (null, 0.0), (null, 1.0), (null, 1.5), (null, 1.55), (null, -17.23), (null, -1.33), (null, -1.23),
            (null, 103.74), (null, 100.0), (0.0, null), (1.0, null), (1.5, null), (1.55, null), (-17.23, null), (-1.33, null),
            (-1.23, null), (103.74, null), (100.0, null), (null, null), (-103.4, -103.4), (-27.0, -27.0), (-1.5, -1.5),
            (-1.0, -1.0), (0.0, 0.0), (1.0, 1.0), (1.5, 1.5), (27.0, 27.0), (103.4, 103.4),
        ];
        foreach (var (l, r) in cases)
        {
            foreach (var li in new[] { true, false })
            {
                foreach (var ri in new[] { true, false })
                {
                    if (l is { } a && r is { } b && a == b && !(li && ri))
                    {
                        Assert.Throws<LLGuidanceException>(() => Numeric.RxFloatRange(l, r, li, ri));
                        continue;
                    }
                    DoTestFloatRange(Numeric.RxFloatRange(l, r, li, ri), l, r, li, ri);
                }
            }
        }
    }

    // ---- json/numeric.rs: test_decimal ----

    [Fact]
    public void DecimalFromF64()
    {
        (double, uint, uint)[] cases =
        [
            (0.0, 0, 0), (1.0, 1, 0), (10.0, 10, 0), (100.0, 100, 0), (0.1, 1, 1), (0.01, 1, 2), (1.1, 11, 1), (1.01, 101, 2),
            (10.1, 101, 1), (10.01, 1001, 2), (100.1, 1001, 1), (100.01, 10001, 2),
        ];
        foreach (var (f, c, e) in cases) Assert.Equal(JsonDecimal.New(c, e), JsonDecimal.TryFrom(f));
        foreach (var (f, c, e) in cases)
        {
            var d = JsonDecimal.TryFrom(f);
            Assert.Equal((c, e), (d.Coef, d.Exp));
        }
    }

    [Fact]
    public void DecimalSimplified()
    {
        (uint, uint, uint)[] cases = [(10, 1, 1), (100, 2, 1), (100, 1, 10), (1000, 3, 1), (1000, 2, 10), (1000, 1, 100), (10000, 4, 1),
            (10000, 3, 10), (10000, 2, 100), (10000, 1, 1000)];
        foreach (var (c, e, s) in cases)
        {
            var d = JsonDecimal.New(c, e);
            Assert.Equal((s, 0u), (d.Coef, d.Exp));
        }
    }

    [Fact]
    public void DecimalLcm()
    {
        (double, double, double)[] cases = [(2.0, 3.0, 6.0), (0.5, 1.5, 1.5), (0.5, 0.5, 0.5), (0.5, 0.25, 0.5), (0.3, 0.2, 0.6),
            (0.3, 0.4, 1.2), (0.05, 0.36, 1.8), (0.3, 14.0, 42.0)];
        foreach (var (a, b, c) in cases) Assert.Equal(JsonDecimal.TryFrom(c), JsonDecimal.TryFrom(a).Lcm(JsonDecimal.TryFrom(b)));
    }

    // ---- json/numeric.rs: test_number_bounds ----

    private static JsonDecimal? TryDec(double v)
    {
        try
        {
            return JsonDecimal.TryFrom(v);
        }
        catch (LLGuidanceException)
        {
            return null;
        }
    }

    [Fact]
    public void CheckNumberBounds()
    {
        (double? Min, double? Max, bool XMin, bool XMax, bool Integer, JsonDecimal? MultipleOf, bool Ok)[] cases =
        [
        (0.0, 1.0, true, true, true, null, false),
        (0.0, 1.0, true, true, false, null, true),
        (0.1, 0.9, false, false, true, null, false),
        (0.1, 0.9, false, false, false, null, true),
        (0.0, 1.0, true, false, true, null, true),
        (0.0, 1.0, false, true, true, null, true),
        (5.5, 6.0, false, false, false, TryDec(0.5), true),
        (5.5, 6.0, true, false, false, TryDec(0.5), true),
        (5.5, 6.0, false, true, false, TryDec(0.5), true),
        (5.5, 6.0, true, true, false, TryDec(0.5), false),
        (5.5, 6.0, false, false, true, TryDec(0.5), true),
        (5.5, 6.0, true, false, true, TryDec(0.5), true),
        (5.5, 6.0, false, true, true, TryDec(0.5), false),
        (5.5, 6.0, true, true, true, TryDec(0.5), false),
        (0.0, 10.0, false, false, true, TryDec(2.0), true),
        (0.0, 10.0, true, false, true, TryDec(2.0), true),
        (0.0, 10.0, true, true, true, TryDec(2.0), true),
        (-10.0, -5.0, false, false, true, TryDec(1.0), true),
        (-10.0, -5.0, false, false, false, TryDec(0.1), true),
        (1.0, 1.01, false, false, false, TryDec(0.005), true),
        (1.0, 1.01, true, true, false, TryDec(0.005), true),
        (1.0, 1.01, false, false, false, TryDec(0.01), true),
        (1.0, 1.01, true, true, false, TryDec(0.01), false),
        (1.0, 1e9, false, false, true, TryDec(100000.0), true),
        (double.NegativeInfinity, 10.0, false, false, true, TryDec(1.0), true),
        (0.0, double.PositiveInfinity, false, false, true, TryDec(1.0), true),
        (1.0, 10.0, false, false, false, TryDec(1.0), true),
        (1.0, 10.0, false, false, false, TryDec(0.3), true),
        (1.0, 10.0, false, false, false, TryDec(0.0), false),
        (0.0, 10.0, true, false, false, TryDec(0.0), false),
        (0.0, 10.0, false, false, false, TryDec(0.0), true),
        ];
        Assert.Equal(31, cases.Length);
        foreach (var c in cases)
        {
            var ns = new NumberSchema
            {
                Minimum = c.XMin ? null : c.Min,
                Maximum = c.XMax ? null : c.Max,
                ExclusiveMinimum = c.XMin ? c.Min : null,
                ExclusiveMaximum = c.XMax ? c.Max : null,
                Integer = c.Integer,
                MultipleOf = c.MultipleOf,
            };
            var err = Numeric.CheckNumberBounds(ns);
            Assert.True((err == null) == c.Ok, $"{c}: {err}");
        }
    }

    // ---- serde_json compatibility ----

    [Theory]
    [InlineData("{\"a\":1,\"b\":[true,null,-0,1.5e3,18446744073709551615,-9223372036854775808]}",
        "{\"a\":1,\"b\":[true,null,-0.0,1500.0,18446744073709551615,-9223372036854775808]}")]
    [InlineData("{\"a\":1,\"b\":2,\"a\":3}", "{\"a\":3,\"b\":2}")]
    [InlineData("\"\\ud83d\\ude00\\u00e9\\n\"", "\"😀é\\n\"")]
    [InlineData("123456789012345678901234567890", "1.2345678901234568e29")]
    [InlineData("1e-400", "0.0")]
    public void SerdeParse(string input, string expected) => Assert.Equal(expected, JsonUtil.ToJsonString(JsonUtil.Parse(input)));

    [Theory]
    [InlineData("", "EOF while parsing a value at line 1 column 0")]
    [InlineData("[1,2", "EOF while parsing a list at line 1 column 4")]
    [InlineData("{\"a\":1} x", "trailing characters at line 1 column 9")]
    [InlineData("[1,]", "trailing comma at line 1 column 4")]
    [InlineData("\n\n  nul", "EOF while parsing a value at line 3 column 5")]
    [InlineData("1e400", "number out of range at line 1 column 5")]
    public void SerdeParseErrors(string input, string expected) =>
        Assert.Equal(expected, Assert.ThrowsAny<LLGuidanceException>(() => JsonUtil.Parse(input)).Message);

    [Fact]
    public void SerdeRecursionLimit()
    {
        Assert.NotNull(JsonUtil.Parse(new string('[', 127) + new string(']', 127)));
        var e = Assert.ThrowsAny<LLGuidanceException>(() => JsonUtil.Parse(new string('[', 128) + new string(']', 128)));
        Assert.Equal("recursion limit exceeded at line 1 column 128", e.Message);
    }
}
