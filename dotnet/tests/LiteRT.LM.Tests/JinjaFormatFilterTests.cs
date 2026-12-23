// Port of minijinja 3.1.0's tests/test_format_filter.rs (the printf-style format filter, src/formatting.rs), case for
// case; expressions are evaluated as `{{ expr }}` in a template (Expression::eval, then Display).
using System.Numerics;
using LiteRT.LM.Components.Jinja;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class JinjaFormatFilterTests
{
    private static JinjaValue Int(BigInteger v) => JinjaValue.FromInt(v);
    private static JinjaValue Flt(double v) => JinjaValue.FromFloat(v);
    private static JinjaValue Str(string v) => JinjaValue.FromString(v);

    private static string Render(string source, JinjaValue? val = null)
    {
        var env = new JinjaEnvironment();
        env.AddTemplate("expr", source);
        var ctx = new JinjaMap();
        if (val is not null) ctx.Set("val", val);
        return JinjaInterpreter.Render(env, "expr", JinjaValue.FromMap(ctx));
    }

    /// <summary>format_val: `'%{spec}' | format(val)`.</summary>
    private static string FormatVal(JinjaValue val, string spec) => Render("{{ '%" + spec + "' | format(val) }}", val);

    private static string EvalExpr(string expr) => Render("{{ " + expr + " }}");

    private static string EvalErr(string expr) => Assert.Throws<JinjaException>(() => EvalExpr(expr)).Message;

    [Fact]
    public void TestFormatIntegerInDecimal()
    {
        Assert.Equal("      1234", EvalExpr("'%10d' | format(1234)"));
        Assert.Equal("0000001234", EvalExpr("'%010d' | format(1234)"));
        Assert.Equal("horses: 123", EvalExpr("'horses: %03d' | format(123)"));
        Assert.Equal("123 rabbits", EvalExpr("'%02d rabbits' | format(123)"));
        Assert.Equal(" 123", EvalExpr("'%4.5d' | format(123)"));
        Assert.Equal("+123", FormatVal(Int(BigInteger.Parse("123")), "+d"));
        Assert.Equal("+0123", FormatVal(Int(BigInteger.Parse("123")), "+05d"));
        Assert.Equal("-123", FormatVal(Int(BigInteger.Parse("-123")), "04d"));
        Assert.Equal("-0123", FormatVal(Int(BigInteger.Parse("-123")), "05d"));
        Assert.Equal("-0123", FormatVal(Int(BigInteger.Parse("-123")), "+05d"));
        Assert.Equal(" 123", FormatVal(Int(BigInteger.Parse("123")), " d"));
        Assert.Equal("-123", FormatVal(Int(BigInteger.Parse("-123")), " d"));
        Assert.Equal("+123", FormatVal(Int(BigInteger.Parse("123")), " +d"));
        Assert.Equal("-123", FormatVal(Int(BigInteger.Parse("-123")), " +d"));
        Assert.Equal("123  ", FormatVal(Int(BigInteger.Parse("123")), "-5d"));
        Assert.Equal("123  ", FormatVal(Int(BigInteger.Parse("123")), "-05d"));
        Assert.Equal("123", FormatVal(Int(BigInteger.Parse("123")), "0d"));
        Assert.Equal("123", FormatVal(Int(BigInteger.Parse("123")), "-0d"));
        Assert.Equal("+9223372036854775807", FormatVal(Int(long.MaxValue), "+d"));
        Assert.Equal("-9223372036854775808", FormatVal(Int(long.MinValue), "+d"));
        Assert.Equal("-9223372036854775809", FormatVal(Int((BigInteger)long.MinValue - 1), "+d"));
        Assert.Equal("+18446744073709551615", FormatVal(Int(ulong.MaxValue), "+d"));
        Assert.Equal("+18446744073709551616", FormatVal(Int((BigInteger)ulong.MaxValue + 1), "+d"));
        Assert.Equal("horses: 123", EvalExpr("'horses: %i' | format(123)"));
        Assert.Equal("1, 2, 3", EvalExpr("'%ld, %0hi, %Ld' | format(1,2,3)"));
    }

    [Fact]
    public void TestFormatIntegerAsString()
    {
        Assert.Equal("123", FormatVal(Int(BigInteger.Parse("123")), "s"));
        Assert.Equal("-123", FormatVal(Int(BigInteger.Parse("-123")), "s"));
        Assert.Equal("123", FormatVal(Int(BigInteger.Parse("123")), "+s"));
        Assert.Equal("-123", FormatVal(Int(BigInteger.Parse("-123")), "+s"));
    }

    [Fact]
    public void TestFormatFloatAsString()
    {
        Assert.Equal("1.5", FormatVal(Flt(1.5), "s"));
        Assert.Equal("0.0", FormatVal(Flt(0.0), "s"));
        Assert.Equal("-0.0", FormatVal(Flt(-0.0), "s"));
        Assert.Equal("1234567.5", FormatVal(Flt(1234567.5), "s"));
        Assert.Equal("1000000000000000.0", FormatVal(Flt(1e15), "s"));
        Assert.Equal("1e+16", FormatVal(Flt(1e16), "s"));
        Assert.Equal("1e+100", FormatVal(Flt(1e100), "s"));
        Assert.Equal("0.0001", FormatVal(Flt(0.0001), "s"));
        Assert.Equal("1e-05", FormatVal(Flt(0.00001), "s"));
        Assert.Equal("1.5e-10", FormatVal(Flt(1.5e-10), "s"));
        Assert.Equal("nan", FormatVal(Flt(double.NaN), "s"));
        Assert.Equal("inf", FormatVal(Flt(double.PositiveInfinity), "s"));
        Assert.Equal("-inf", FormatVal(Flt(double.NegativeInfinity), "s"));
        Assert.Equal("   1.5", FormatVal(Flt(1.5), "6s"));
        Assert.Equal("1.5   ", FormatVal(Flt(1.5), "-6s"));
        Assert.Equal("  -1.5", FormatVal(Flt(-1.5), "06s"));
        Assert.Equal("1.5", FormatVal(Flt(1.5), "+s"));
        Assert.Equal("1.5", FormatVal(Flt(1.5), " s"));
        Assert.Equal("1.", FormatVal(Flt(1.2345), ".2s"));
    }

    [Fact]
    public void TestFormatIntegerInOctal()
    {
        Assert.Equal("71", FormatVal(Int(BigInteger.Parse("57")), "o"));
        Assert.Equal("0o71", FormatVal(Int(BigInteger.Parse("57")), "#o"));
        Assert.Equal("0o0071", FormatVal(Int(BigInteger.Parse("57")), "#06o"));
        Assert.Equal("  0o71", FormatVal(Int(BigInteger.Parse("57")), "#6o"));
        Assert.Equal("+0o777", FormatVal(Int(BigInteger.Parse("511")), "+#o"));
        Assert.Equal("-0o71", FormatVal(Int(BigInteger.Parse("-57")), "+#o"));
        Assert.Equal("7  ", FormatVal(Int(BigInteger.Parse("7")), "-3o"));
        Assert.Equal("0o7  ", FormatVal(Int(BigInteger.Parse("7")), "-#5o"));
    }

    [Fact]
    public void TestFormatIntegerInHex()
    {
        Assert.Equal("ff", FormatVal(Int(BigInteger.Parse("255")), "x"));
        Assert.Equal("0XFF", FormatVal(Int(BigInteger.Parse("255")), "#X"));
        Assert.Equal("0x7f", FormatVal(Int(BigInteger.Parse("127")), "#x"));
        Assert.Equal("+0x7f", FormatVal(Int(BigInteger.Parse("127")), "+#x"));
        Assert.Equal("-0x7f", FormatVal(Int(BigInteger.Parse("-127")), "#x"));
        Assert.Equal("-007f", FormatVal(Int(BigInteger.Parse("-127")), "05x"));
        Assert.Equal("7fffffff", FormatVal(Int(int.MaxValue), "05x"));
        Assert.Equal("0x7ffffffe  ", FormatVal(Int(int.MaxValue - 1), "-#12x"));
        Assert.Equal("0x7fffffffffffffffffffffffffffffff", FormatVal(Int(Int128.MaxValue), "#x"));
        Assert.Equal("0x0", FormatVal(Int(0), "#x"));
    }

    [Fact]
    public void TestFormatIntegerAsFloat()
    {
        Assert.Equal("42.000000", FormatVal(Int(BigInteger.Parse("42")), "f"));
        Assert.Equal("42.000000", FormatVal(Int(BigInteger.Parse("42")), "F"));
        Assert.Equal("4.200000e+01", FormatVal(Int(BigInteger.Parse("42")), "e"));
        Assert.Equal("4.200000E+01", FormatVal(Int(BigInteger.Parse("42")), "E"));
        Assert.Equal("42.000", FormatVal(Int(BigInteger.Parse("42")), ".3f"));
        Assert.Equal("4.20e+01", FormatVal(Int(BigInteger.Parse("42")), ".2e"));
        Assert.Equal("4.20e+02", FormatVal(Int(BigInteger.Parse("420")), ".2e"));
        Assert.Equal("1.84e+19", FormatVal(Int(ulong.MaxValue), ".2e"));
        Assert.Equal("-42.00", FormatVal(Int(BigInteger.Parse("-42")), ".2f"));
        Assert.Equal("42", FormatVal(Int(BigInteger.Parse("42")), ".0f"));
        Assert.Equal("42.", FormatVal(Int(BigInteger.Parse("42")), "#.0f"));
        Assert.Equal("4e+01", FormatVal(Int(BigInteger.Parse("42")), ".0e"));
        Assert.Equal("4.e+01", FormatVal(Int(BigInteger.Parse("42")), "#.0e"));
        Assert.Equal("4E+01", FormatVal(Int(BigInteger.Parse("42")), ".0E"));
        Assert.Equal("4.E+01", FormatVal(Int(BigInteger.Parse("42")), "#.0E"));
    }

    [Fact]
    public void TestFormatFloat()
    {
        Assert.Equal("3.141593", FormatVal(Flt(Math.PI), "f"));
        Assert.Equal("3.14", FormatVal(Flt(Math.PI), ".2f"));
        Assert.Equal("3.141593e+00", FormatVal(Flt(Math.PI), "e"));
        Assert.Equal("3.14E+00", FormatVal(Flt(Math.PI), ".2E"));
        Assert.Equal("00003.1416", FormatVal(Flt(Math.PI), "010.4f"));
        Assert.Equal("003.1416e+00", FormatVal(Flt(Math.PI), "012.4e"));
        Assert.Equal("  3.14", FormatVal(Flt(Math.PI), "6.2f"));
        Assert.Equal("3.14  ", FormatVal(Flt(Math.PI), "-6.2f"));
        Assert.Equal("0.200000", FormatVal(Flt(1.0 / 5.0), "f"));
        Assert.Equal("0.333", FormatVal(Flt(1.0 / 3.0), ".3f"));
        Assert.Equal("3", FormatVal(Flt(Math.PI), ".0f"));
        Assert.Equal("3.", FormatVal(Flt(Math.PI), "#.0f"));
        Assert.Equal("3e+00", FormatVal(Flt(Math.PI), ".0e"));
        Assert.Equal("3.e+00", FormatVal(Flt(Math.PI), "#.0e"));
        Assert.Equal("inf", FormatVal(Flt(double.PositiveInfinity), "f"));
        Assert.Equal("+inf", FormatVal(Flt(double.PositiveInfinity), "+f"));
        Assert.Equal("inf", FormatVal(Flt(double.PositiveInfinity), "e"));
        Assert.Equal("000inf", FormatVal(Flt(double.PositiveInfinity), "06e"));
        Assert.Equal("-inf", FormatVal(Flt(double.NegativeInfinity), "+f"));
        Assert.Equal("-inf", FormatVal(Flt(double.NegativeInfinity), "f"));
        Assert.Equal("-00inf", FormatVal(Flt(double.NegativeInfinity), "06f"));
        Assert.Equal("0.000000", FormatVal(Flt(0.0), "f"));
        Assert.Equal("+0.000000", FormatVal(Flt(0.0), "+f"));
        Assert.Equal("-0.000000", FormatVal(Flt(-0.0), "+f"));
        Assert.Equal("-00.0", FormatVal(Flt(-0.0), "+05.1f"));
        Assert.Equal("nan", FormatVal(Flt(double.NaN), "f"));
        Assert.Equal("NAN", FormatVal(Flt(double.NaN), "F"));
        Assert.Equal("nan", FormatVal(Flt(double.NaN), "e"));
        Assert.Equal("NAN", FormatVal(Flt(double.NaN), "E"));
        Assert.Equal("-1.7977e+308", FormatVal(Flt(double.MinValue), ".4e"));
        Assert.Equal("2.2251e-308", FormatVal(Flt(2.2250738585072014E-308), ".4e"));
        Assert.Equal("1.80e+308", FormatVal(Flt(double.MaxValue), ".2e"));
        Assert.Equal("-3.40282E+38", FormatVal(Flt((double)float.MinValue), ".5E"));
        Assert.Equal("1.1755E-38", FormatVal(Flt((double)1.17549435E-38f), ".4E"));
        Assert.Equal("3.40E+38", FormatVal(Flt((double)float.MaxValue), ".2E"));
    }

    [Fact]
    public void TestFormatGeneral()
    {
        Assert.Equal("123.456", FormatVal(Flt(123.456), "g"));
        Assert.Equal("123", FormatVal(Flt(123.000), "g"));
        Assert.Equal("120", FormatVal(Flt(120.0), "g"));
        Assert.Equal("1234.01", FormatVal(Flt(1234.012), "g"));
        Assert.Equal("12345.1", FormatVal(Flt(12345.1234), "g"));
        Assert.Equal("123456", FormatVal(Flt(123456.1234), "g"));
        Assert.Equal("1.23456e+06", FormatVal(Flt(1234564.1234), "g"));
        Assert.Equal("1.23457e+07", FormatVal(Flt(12345678.1234), "g"));
        Assert.Equal("1.2345e+07", FormatVal(Flt(12345000.00), "g"));
        Assert.Equal("1.2345E+07", FormatVal(Flt(12345000.00), "G"));
        Assert.Equal("0.123456", FormatVal(Flt(0.123456), "g"));
        Assert.Equal("0.0123456", FormatVal(Flt(0.0123456), "g"));
        Assert.Equal("0.00123456", FormatVal(Flt(0.00123456), "g"));
        Assert.Equal("0.000123456", FormatVal(Flt(0.000123456), "g"));
        Assert.Equal("0.000123", FormatVal(Flt(0.000123), "g"));
        Assert.Equal("1.23456e-05", FormatVal(Flt(0.0000123456), "g"));
        Assert.Equal("1.23e-05", FormatVal(Flt(0.0000123), "g"));
        Assert.Equal("1.23457e-05", FormatVal(Flt(0.0000123456789), "g"));
        Assert.Equal("4.56789e-08", FormatVal(Flt(0.0000000456789), "g"));
        Assert.Equal("4.5678e-08", FormatVal(Flt(0.0000000456780), "g"));
        Assert.Equal("4e-08", FormatVal(Flt(0.00000004), "g"));
        Assert.Equal("4.00000e-08", FormatVal(Flt(0.00000004), "#g"));
        Assert.Equal("1.2e+02", FormatVal(Flt(123.456), ".2g"));
        Assert.Equal("1.2e+02", FormatVal(Flt(123.456), ".2g"));
        Assert.Equal("1000", FormatVal(Int(BigInteger.Parse("1000")), ".4g"));
        Assert.Equal("1e+03", FormatVal(Int(BigInteger.Parse("1000")), ".3g"));
        Assert.Equal("1000", FormatVal(Flt(1000.00), ".4g"));
        Assert.Equal("1000.1", FormatVal(Flt(1000.10), ".5g"));
        Assert.Equal("1000.1", FormatVal(Flt(1000.10), ".6g"));
        Assert.Equal("1.23457e+08", FormatVal(Flt(123456789.1234), ".6g"));
        Assert.Equal("123456789.1", FormatVal(Flt(123456789.1234), ".10g"));
        Assert.Equal("0.12", FormatVal(Flt(0.123456), ".2g"));
        Assert.Equal("0.0001234", FormatVal(Flt(0.00012345), ".4g"));
        Assert.Equal("1.234e-05", FormatVal(Flt(0.000012345), ".4g"));
        Assert.Equal("1e+02", FormatVal(Flt(123.456), ".0g"));
        Assert.Equal("0.5", FormatVal(Flt(0.456), ".0g"));
        Assert.Equal("-123.456", FormatVal(Flt(-123.456), "g"));
        Assert.Equal("-1.2e+02", FormatVal(Flt(-123.456), ".2g"));
        Assert.Equal("-1000", FormatVal(Int(BigInteger.Parse("-1000")), ".4g"));
        Assert.Equal("-100.1", FormatVal(Flt(-100.100), ".4g"));
        Assert.Equal("   -1.23457e+08", FormatVal(Flt(-123456789.1234), "15g"));
        Assert.Equal("-0001.23457e+08", FormatVal(Flt(-123456789.1234), "015g"));
        Assert.Equal("-0.123456", FormatVal(Flt(-0.123456), "g"));
        Assert.Equal("-1.23456e-05", FormatVal(Flt(-0.0000123456), "g"));
        Assert.Equal("-01.2e-05", FormatVal(Flt(-0.0000123456), "09.2g"));
        Assert.Equal("0", FormatVal(Flt(0.0), "g"));
        Assert.Equal("-0", FormatVal(Flt(-0.0), "g"));
        Assert.Equal("nan", FormatVal(Flt(double.NaN), "g"));
        Assert.Equal("NAN", FormatVal(Flt(double.NaN), "G"));
        Assert.Equal("inf", FormatVal(Flt(double.PositiveInfinity), "g"));
        Assert.Equal("INF", FormatVal(Flt(double.PositiveInfinity), "G"));
        Assert.Equal("-inf", FormatVal(Flt(double.NegativeInfinity), "g"));
        Assert.Equal("-INF", FormatVal(Flt(double.NegativeInfinity), "G"));
    }

    [Fact]
    public void TestFormatBool()
    {
        Assert.Equal("False", FormatVal(JinjaValue.False, "s"));
        Assert.Equal("True", FormatVal(JinjaValue.True, "s"));
        Assert.Equal("1", FormatVal(JinjaValue.True, ".2d"));
        Assert.Equal("1    ", FormatVal(JinjaValue.True, "-5d"));
        Assert.Equal("    0", FormatVal(JinjaValue.False, "5d"));
        Assert.Equal("1", FormatVal(JinjaValue.True, "d"));
        Assert.Equal("0x1", FormatVal(JinjaValue.True, "#x"));
        Assert.Equal("0o0", FormatVal(JinjaValue.False, "#o"));
        Assert.Equal("0001", FormatVal(JinjaValue.True, "04d"));
    }

    [Fact]
    public void TestFormatChar()
    {
        Assert.Equal("A", FormatVal(Int(BigInteger.Parse("65")), "c"));
        Assert.Equal("a", FormatVal(Int(BigInteger.Parse("97")), "c"));
        Assert.Equal("😀", FormatVal(Int(BigInteger.Parse("128512")), "c"));
        Assert.Equal("a", FormatVal(Str("a"), "c"));
        Assert.Equal("    a", FormatVal(Int(BigInteger.Parse("97")), "5c"));
        Assert.Equal("    a", FormatVal(Int(BigInteger.Parse("97")), "05c"));
        Assert.Equal("a    ", FormatVal(Int(BigInteger.Parse("97")), "-5c"));
        Assert.Equal("a    ", FormatVal(Int(BigInteger.Parse("97")), "-05c"));
        Assert.Equal("    😀", FormatVal(Int(BigInteger.Parse("128512")), "5c"));
        Assert.Equal("\u0001", FormatVal(JinjaValue.True, "c"));
        Assert.Equal("\u0000", FormatVal(JinjaValue.False, "c"));
    }

    [Fact]
    public void TestFormatCharError()
    {
        Assert.Contains("character format ('c') requires integer or char", EvalErr("'%c' | format('abc')"));
        Assert.Contains("character format ('c') requires integer or char", EvalErr("'%c' | format('')"));
        Assert.Contains("'float' cannot be formatted in character format ('c')", EvalErr("'%c' | format(97.0)"));
        Assert.Contains("character format ('c') arg not in range(0x110000)", EvalErr("'%c' | format(2000000)"));
        Assert.Contains("character format ('c') arg not in range(0x110000)", EvalErr("'%c' | format(-1)"));
    }

    [Fact]
    public void TestFormatStr()
    {
        Assert.Equal("Hello world!", FormatVal(Str("Hello world!"), "s"));
        Assert.Equal("    Hello", FormatVal(Str("Hello"), "9s"));
        Assert.Equal("Hello    ", FormatVal(Str("Hello"), "-9s"));
        Assert.Equal("He", FormatVal(Str("Hello"), ".2s"));
        Assert.Equal("  He", FormatVal(Str("Hello"), "4.2s"));
        Assert.Equal("Hello Bob and Alice!", EvalExpr("'Hello %s and %s!'|format('Bob','Alice')"));
    }

    [Fact]
    public void TestFormatWithMappingArg()
    {
        const string mapping = "{ 'key' : 42, '1' : 'magic' }";
        Assert.Equal("read from mapping: 42", EvalExpr($"'read from mapping: %(key)d' | format({mapping})"));
        Assert.Equal("42 is magic number", EvalExpr($"'%(key)d is %(1)s number' | format({mapping})"));
        Assert.Contains("format argument must be a mapping", EvalErr("'%(key)d must be in mapping' | format(42)"));
        Assert.Contains("missing an argument for format spec", EvalErr($"'%(bad-key)d must be in mapping' | format({mapping})"));
    }

    [Fact]
    public void TestFormatEscaping()
    {
        Assert.Equal("% 42", EvalExpr("'%% %d'|format(42)"));
        Assert.Equal("%42", EvalExpr("'%%%d'|format(42)"));
        Assert.Equal("first % second % consecutive %% 42", EvalExpr("'first %% second %% consecutive %%%% %d'|format(42)"));
    }

    [Fact]
    public void TestFormatLargePrecision()
    {
        string rv = EvalExpr("'%.65536f' | format(1.0)");
        Assert.Equal(65_538, rv.Length);
        Assert.StartsWith("1.000", rv);
        Assert.EndsWith("00000", rv);
    }

    [Fact]
    public void TestFormatError()
    {
        Assert.Contains("missing conversion type", EvalErr("'missing type: %04' | format('arg')"));
        Assert.Contains("invalid conversion type 'a' in format spec", EvalErr("'missing type: %a' | format('arg')"));
        Assert.Contains("invalid conversion type '%' in format spec", EvalErr("'% %s' | format('arg')"));
    }
}
