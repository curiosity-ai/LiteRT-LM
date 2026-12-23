// Port of llguidance-1.9.1/src/json/numeric.rs (Decimal for multipleOf, integer / float range regexes, bounds checks).

using System.Globalization;

namespace LiteRT.LM.LLGuidance.Json;

/// <summary>coef * 10^-exp</summary>
public readonly record struct JsonDecimal
{
    public uint Coef { get; }
    public uint Exp { get; }

    private JsonDecimal(uint coef, uint exp, bool _)
    {
        Coef = coef;
        Exp = exp;
    }

    public static JsonDecimal New(uint coef, uint exp)
    {
        if (coef == 0) return new JsonDecimal(0, 0, false);
        // reduce to simplest form
        while (exp > 0 && coef % 10 == 0)
        {
            coef /= 10;
            exp--;
        }
        return new JsonDecimal(coef, exp, false);
    }

    // Port note: Rust release builds wrap on u32 overflow; so does this.
    private static uint Pow10(uint e)
    {
        uint r = 1;
        for (uint i = 0; i < e; i++) r = unchecked(r * 10);
        return r;
    }

    public JsonDecimal Lcm(JsonDecimal other)
    {
        if (Coef == 0 || other.Coef == 0) return New(0, 0);
        var a = unchecked(Coef * Pow10(other.Exp > Exp ? other.Exp - Exp : 0));
        var b = unchecked(other.Coef * Pow10(Exp > other.Exp ? Exp - other.Exp : 0));
        var coef = unchecked(a * b) / Gcd(a, b);
        return New(coef, Math.Max(Exp, other.Exp));
    }

    public double ToF64() => Coef / Math.Pow(10.0, Exp);

    public static JsonDecimal TryFrom(double value)
    {
        if (value < 0.0) throw new LLGuidanceException("Value for 'multipleOf' must be non-negative");
        uint exp = 0;
        while (value - Math.Truncate(value) != 0.0)
        {
            value *= 10.0;
            exp++;
        }
        if (value > uint.MaxValue) throw new LLGuidanceException($"Value for 'multipleOf' has too many digits: {RustFmt.F64(value)}");
        return New(Numeric.SatU32(value), exp);
    }

    private static uint Gcd(uint a, uint b) => b == 0 ? a : Gcd(b, a % b);
}

public static class Numeric
{
    internal static uint SatU32(double v) => double.IsNaN(v) ? 0 : v <= 0 ? 0 : v >= uint.MaxValue ? uint.MaxValue : (uint)v;

    internal static long SatI64(double v) => double.IsNaN(v) ? 0 : v <= long.MinValue ? long.MinValue : v >= long.MaxValue ? long.MaxValue : (long)v;

    private static string MkOr(List<string> parts) => parts.Count == 1 ? parts[0] : $"({string.Join("|", parts)})";

    private static int NumDigits(long n) => unchecked(n < 0 ? -n : n).ToString(CultureInfo.InvariantCulture).Length;

    private static string I(long v) => v.ToString(CultureInfo.InvariantCulture);

    public static string RxIntRange(long? left, long? right)
    {
        switch (left, right)
        {
            case (null, null):
                return "-?(0|[1-9][0-9]*)";
            case ({ } l, null):
            {
                if (l < 0) return MkOr([RxIntRange(l, -1), RxIntRange(0, null)]);
                var nines = new string('9', NumDigits(l));
                if (!long.TryParse(nines, NumberStyles.None, CultureInfo.InvariantCulture, out var maxValue))
                    throw new LLGuidanceException($"Failed to parse max value for left {l}: number too large to fit in target type");
                return MkOr([RxIntRange(l, maxValue), $"[1-9][0-9]{{{NumDigits(l)},}}"]);
            }
            case (null, { } r):
                if (r >= 0) return MkOr([RxIntRange(0, r), RxIntRange(null, -1)]);
                return $"-{RxIntRange(-r, null)}";
            default:
            {
                var l = left!.Value;
                var r = right!.Value;
                if (l > r) throw new LLGuidanceException($"Invalid range: left ({l}) cannot be greater than right ({r})");
                if (l < 0)
                {
                    if (r < 0) return $"(-{RxIntRange(-r, -l)})";
                    return $"(-{RxIntRange(0, -l)}|{RxIntRange(0, r)})";
                }
                if (NumDigits(l) == NumDigits(r))
                {
                    var ls = I(l);
                    var rs = I(r);
                    if (l == r) return $"({ls})";
                    var lpref = ls[..^1];
                    var lx = ls[^1..];
                    var rpref = rs[..^1];
                    var rx = rs[^1..];
                    if (lpref == rpref) return $"({lpref}[{lx}-{rx}])";
                    var leftRec = long.TryParse(lpref, NumberStyles.None, CultureInfo.InvariantCulture, out var lr) ? lr : 0;
                    var rightRec = long.TryParse(rpref, NumberStyles.None, CultureInfo.InvariantCulture, out var rr) ? rr : 0;
                    if (leftRec >= rightRec)
                        throw new LLGuidanceException($"Invalid recursive range: left_rec ({leftRec}) must be less than right_rec ({rightRec})");
                    var parts = new List<string>();
                    if (lx != "0")
                    {
                        leftRec++;
                        parts.Add($"{lpref}[{lx}-9]");
                    }
                    if (rx != "9")
                    {
                        rightRec--;
                        parts.Add($"{rpref}[0-{rx}]");
                    }
                    if (leftRec <= rightRec)
                    {
                        var inner = RxIntRange(leftRec, rightRec);
                        parts.Add($"{inner}[0-9]");
                    }
                    return MkOr(parts);
                }
                var nd = NumDigits(l);
                long breakPoint;
                try
                {
                    breakPoint = checked((long)BigPow10(nd)) - 1;
                }
                catch (OverflowException)
                {
                    throw new LLGuidanceException("Overflow when calculating break point");
                }
                return MkOr([RxIntRange(l, breakPoint), RxIntRange(breakPoint + 1, r)]);
            }
        }
    }

    private static System.Numerics.BigInteger BigPow10(int n) => System.Numerics.BigInteger.Pow(10, n);

    private static int Digit(char c) =>
        c is >= '0' and <= '9' ? c - '0' : throw new LLGuidanceException("Failed to parse character as digit");

    private static string LexiXTo9(string x, bool incl)
    {
        if (incl)
        {
            if (x.Length == 0) return "[0-9]*";
            if (x.Length == 1) return $"[{x}-9][0-9]*";
        }
        else if (x.Length == 0)
        {
            return "[0-9]*[1-9]";
        }
        var x0 = Digit(x[0]);
        var xRest = x[1..];
        var parts = new List<string> { $"{x[0]}{LexiXTo9(xRest, incl)}" };
        if (x0 < 9) parts.Add($"[{x0 + 1}-9][0-9]*");
        return MkOr(parts);
    }

    private static string Lexi0ToX(string x, bool incl)
    {
        if (x.Length == 0)
        {
            if (incl) return "";
            throw new LLGuidanceException("Inclusive flag must be true for an empty string");
        }
        var x0 = Digit(x[0]);
        var xRest = x[1..];
        if (!incl && x.Length == 1)
        {
            if (x0 == 0) throw new LLGuidanceException("x0 must be greater than 0 for non-inclusive single character");
            return $"[0-{x0 - 1}][0-9]*";
        }
        var parts = new List<string> { $"{x[0]}{Lexi0ToX(xRest, incl)}" };
        if (x0 > 0) parts.Add($"[0-{x0 - 1}][0-9]*");
        return MkOr(parts);
    }

    private static string LexiRange(string ld, string rd, bool ldIncl, bool rdIncl)
    {
        if (ld.Length != rd.Length) throw new LLGuidanceException("ld and rd must have the same length");
        if (ld == rd)
        {
            if (ldIncl && rdIncl) return ld;
            throw new LLGuidanceException("Empty range when ld equals rd and not both inclusive");
        }
        var l0 = Digit(ld[0]);
        var r0 = Digit(rd[0]);
        if (l0 == r0) return $"{ld[0]}{LexiRange(ld[1..], rd[1..], ldIncl, rdIncl)}";
        if (l0 >= r0) throw new LLGuidanceException("l0 must be less than r0");
        var ldRest = ld[1..].TrimEnd('0');
        var parts = new List<string> { $"{ld[0]}{LexiXTo9(ldRest, ldIncl)}" };
        if (l0 + 1 < r0) parts.Add($"[{l0 + 1}-{r0 - 1}][0-9]*");
        var rdRest = rd[1..].TrimEnd('0');
        if (rdRest.Length != 0 || rdIncl) parts.Add($"{rd[0]}{Lexi0ToX(rdRest, rdIncl)}");
        return MkOr(parts);
    }

    private static string FloatToStr(double f) => RustFmt.F64(f);

    public static string RxFloatRange(double? left, double? right, bool leftInclusive, bool rightInclusive)
    {
        switch (left, right)
        {
            case (null, null):
                return "-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?";
            case ({ } l, null):
            {
                if (l < 0.0) return MkOr([RxFloatRange(l, 0.0, leftInclusive, false), RxFloatRange(0.0, null, true, false)]);
                var leftIntPart = SatI64(l);
                return MkOr(
                [
                    RxFloatRange(l, Math.Pow(10.0, NumDigits(leftIntPart)), leftInclusive, false),
                    $"[1-9][0-9]{{{NumDigits(leftIntPart)},}}(\\.[0-9]+)?",
                ]);
            }
            case (null, { } r):
            {
                if (r == 0.0)
                {
                    var rr = $"-{RxFloatRange(0.0, null, false, false)}";
                    return rightInclusive ? MkOr([rr, "0"]) : rr;
                }
                if (r > 0.0) return MkOr([$"-{RxFloatRange(0.0, null, false, false)}", RxFloatRange(0.0, r, true, rightInclusive)]);
                return $"-{RxFloatRange(-r, null, rightInclusive, false)}";
            }
            default:
            {
                var l = left!.Value;
                var r = right!.Value;
                if (l > r) throw new LLGuidanceException($"Invalid range: left ({RustFmt.F64(l)}) cannot be greater than right ({RustFmt.F64(r)})");
                if (l == r)
                {
                    if (leftInclusive && rightInclusive) return $"({RegexSyntax.Parser.Escape(FloatToStr(l))})";
                    throw new LLGuidanceException("Empty range when left equals right and not both inclusive");
                }
                if (l < 0.0)
                {
                    if (r < 0.0) return $"(-{RxFloatRange(-r, -l, rightInclusive, leftInclusive)})";
                    var parts0 = new List<string>();
                    var negPart = RxFloatRange(0.0, -l, false, leftInclusive);
                    parts0.Add($"(-{negPart})");
                    if (r > 0.0 || rightInclusive) parts0.Add(RxFloatRange(0.0, r, true, rightInclusive));
                    return MkOr(parts0);
                }
                var ls = FloatToStr(l);
                var rs = FloatToStr(r);
                if (ls == rs) throw new LLGuidanceException("Unexpected equality of left and right string representations");
                if (!double.IsFinite(l) || !double.IsFinite(r)) throw new LLGuidanceException("Infinite numbers not supported");

                var leftRec = ParseIntPart(ls, "left");
                var rightRec = ParseIntPart(rs, "right");
                var lsp = ls.Split('.');
                var rsp = rs.Split('.');
                var ld = lsp.Length > 1 ? lsp[1] : "";
                var rd = rsp.Length > 1 ? rsp[1] : "";

                if (leftRec == rightRec)
                {
                    while (ld.Length < rd.Length) ld += "0";
                    while (rd.Length < ld.Length) rd += "0";
                    var suff = $"\\.{LexiRange(ld, rd, leftInclusive, rightInclusive)}";
                    var ldv = long.TryParse(ld, NumberStyles.None, CultureInfo.InvariantCulture, out var lv) ? lv : 0;
                    return ldv == 0 ? $"({leftRec}({suff})?)" : $"({leftRec}{suff})";
                }
                var parts = new List<string>();
                if (ld.Length != 0 || !leftInclusive)
                {
                    parts.Add($"({leftRec}\\.{LexiXTo9(ld, leftInclusive)})");
                    leftRec++;
                }
                if (rightRec > leftRec)
                {
                    var inner = RxIntRange(leftRec, rightRec - 1);
                    parts.Add($"({inner}(\\.[0-9]+)?)");
                }
                if (rd.Length != 0) parts.Add($"({rightRec}(\\.{Lexi0ToX(rd, rightInclusive)})?)");
                else if (rightInclusive) parts.Add($"{rightRec}(\\.0+)?");
                return MkOr(parts);
            }
        }
    }

    private static long ParseIntPart(string s, string side)
    {
        var p = s.Split('.')[0];
        if (!RustParse.TryParseInt(p, true, long.MinValue, long.MaxValue, out var v, out var err))
            throw new LLGuidanceException($"Failed to parse {side} integer part: {err}");
        return (long)v;
    }

    internal static (long?, long?) NormalizeIntegerBounds(NumberSchema num)
    {
        long? minimum = num.GetMinimum() switch
        {
            ({ } minVal, true) => SatI64(minVal - Math.Truncate(minVal) != 0.0 ? Math.Ceiling(minVal) : minVal + 1.0),
            ({ } minVal, false) => SatI64(Math.Ceiling(minVal)),
            _ => null,
        };
        long? maximum = num.GetMaximum() switch
        {
            ({ } maxVal, true) => SatI64(maxVal - Math.Truncate(maxVal) != 0.0 ? Math.Floor(maxVal) : maxVal - 1.0),
            ({ } maxVal, false) => SatI64(Math.Floor(maxVal)),
            _ => null,
        };
        return (minimum, maximum);
    }

    /// <summary>Returns an error message, or null if the bounds are satisfiable.</summary>
    internal static string? CheckNumberBounds(NumberSchema num)
    {
        var (minimum, exclusiveMinimum) = num.GetMinimum();
        var (maximum, exclusiveMaximum) = num.GetMaximum();
        if (minimum is { } min && maximum is { } max)
        {
            var minimumRepr = exclusiveMinimum ? "exclusiveMinimum" : "minimum";
            var maximumRepr = exclusiveMaximum ? "exclusiveMaximum" : "maximum";
            if (min > max) return $"{minimumRepr} ({RustFmt.F64(min)}) is greater than {maximumRepr} ({RustFmt.F64(max)})";
            if (min == max && (exclusiveMinimum || exclusiveMaximum))
                return $"{minimumRepr} ({RustFmt.F64(min)}) is equal to {maximumRepr} ({RustFmt.F64(max)})";
            if (num.Integer)
            {
                var (imin, imax) = NormalizeIntegerBounds(num);
                if (imin is { } a && imax is { } b && a > b)
                {
                    var lb = exclusiveMinimum ? '(' : '[';
                    var rb = exclusiveMaximum ? ')' : ']';
                    return $"integer interval {lb}{RustFmt.F64(min)}, {RustFmt.F64(max)}{rb} contains no integer values";
                }
            }
        }
        if (num.MultipleOf is { } d)
        {
            if (d.Coef == 0)
            {
                if (minimum is { } mn && (mn > 0.0 || (exclusiveMinimum && mn >= 0.0)))
                    return $"minimum ({RustFmt.F64(mn)}) is greater than 0, but multipleOf is 0";
                if (maximum is { } mx && (mx < 0.0 || (exclusiveMaximum && mx <= 0.0)))
                    return $"maximum ({RustFmt.F64(mx)}) is less than 0, but multipleOf is 0";
                return null;
            }
            // If interval is not unbounded in at least one direction, check if the range contains a multiple
            if (minimum is { } min2 && maximum is { } max2)
            {
                var step = d.ToF64();
                var firstNumGeMin = Math.Ceiling(min2 / step) * step;
                var adjustedMin = exclusiveMinimum && firstNumGeMin == min2 ? firstNumGeMin + step : firstNumGeMin;
                var amin = num.Integer ? Math.Ceiling(adjustedMin) : adjustedMin;
                var firstNumLeMax = Math.Floor(max2 / step) * step;
                var adjustedMax = exclusiveMaximum && firstNumLeMax == max2 ? firstNumLeMax - step : firstNumLeMax;
                var amax = num.Integer ? Math.Floor(adjustedMax) : adjustedMax;
                if (amin > amax)
                {
                    return
                        $"range {(exclusiveMinimum ? "(" : "[")}{RustFmt.F64(amin)}, {RustFmt.F64(amax)}{(exclusiveMaximum ? ")" : "]")} does not contain a multiple of {RustFmt.F64(step)}";
                }
            }
        }
        return null;
    }
}
