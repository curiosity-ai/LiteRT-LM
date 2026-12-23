// printf-style formatting of minijinja 3.1.0's format filter (src/formatting.rs: FormatSpec, the Tokenizer / Cursor,
// parse_number, parse_type, parse_till and the printf_style module).
//
// Port note: formatting.rs also implements the str.format() style for minijinja-contrib; only the printf style the
// format filter uses is ported (FormatSpec keeps the printf branches). Rust's exact float / integer formatting with a
// precision (`{:.N}`, `{:.Ne}`, round half to even on exact ties) is reproduced with exact decimal arithmetic.
using System.Globalization;
using System.Numerics;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

internal static class JinjaFormat
{
    private enum Align { Left, Right, Center }

    private enum FType { Default, Decimal, Octal, LowerHex, UpperHex, LowerE, UpperE, LowerF, UpperF, LowerG, UpperG, Char, String }

    private static string Description(FType t) => t switch
    {
        FType.Default => "",
        FType.Octal => "octal format ('o')",
        FType.LowerHex => "hex format ('x')",
        FType.UpperHex => "hex format ('X')",
        FType.Decimal => "decimal format ('d')",
        FType.LowerE => "scientific notation ('e')",
        FType.UpperE => "scientific notation ('E')",
        FType.LowerF => "fixed-point notation ('f')",
        FType.UpperF => "fixed-point notation ('F')",
        FType.LowerG => "general format ('g')",
        FType.UpperG => "general format ('G')",
        FType.Char => "character format ('c')",
        _ => "string format ('s')",
    };

    /// <summary>FormatConversion: whether a field is a character conversion (`%c`).</summary>
    public enum Conversion { Other, Character }

    private sealed class Spec
    {
        public Align? FillAlign;
        public bool PrintSign;
        public bool SpaceBeforePositiveNum;
        public bool AlternateForm;
        public bool ZeroPadded;
        public int? Width;
        public int? Precision;
        public FType Ty;
        public int Location;

        public JinjaException TypeConversionErr(string kind, FType ty) =>
            JinjaException.InvalidOperation($"invalid format spec at offset {Location}; '{kind}' cannot be formatted in {Description(ty)}");

        /// <summary>FormatSpec::format.</summary>
        public string Format(JinjaValue val)
        {
            if (val.Tag == JinjaTag.Bool) return FormatBool(val.BoolValue);
            if (val.Tag == JinjaTag.Int) return FormatInteger(BigInteger.Abs((BigInteger)val.IntValue), val.IntValue < 0);
            if (val.Tag == JinjaTag.Float) return FormatFloat(val.FloatValue);
            return FormatStr(val.Display());
        }

        private string FormatBool(bool val)
        {
            if (Ty == FType.String) return ApplyPadding(val ? "True" : "False", Align.Right);
            return FormatInteger(val ? 1 : 0, false);
        }

        private string FormatStr(string text)
        {
            switch (Ty)
            {
                case FType.Default:
                case FType.String:
                    if (Precision is int p)
                    {
                        var chars = JinjaValue.Chars(text);
                        if (p < chars.Count) return ApplyPadding(string.Concat(chars.Take(p)), Align.Right);
                    }
                    return ApplyPadding(text, Align.Right);
                case FType.Char:
                {
                    var chars = JinjaValue.Chars(text);
                    if (chars.Count == 1) return FormatChar(chars[0]);
                    throw JinjaException.InvalidOperation($"{Description(Ty)} requires integer or char");
                }
                default:
                    throw TypeConversionErr("string", Ty);
            }
        }

        private string FixDecimalPoint(string num) => Precision == 0 && AlternateForm ? num + "." : num;

        private string RemoveInsignificants(string num) =>
            !AlternateForm && num.Contains('.') ? num.TrimEnd('0').TrimEnd('.') : num;

        private string NumberInGeneralFormat(Exact val, bool isUppercase)
        {
            int precision = Precision is int p ? (p == 0 ? 1 : p) : 6;
            var (manti, exp) = MantissaAndExp(val, precision - 1);
            if (exp >= -4 && exp < precision)
            {
                int decimalPlaces = precision - 1 - exp;
                return RemoveInsignificants(FormatFixed(val, decimalPlaces));
            }
            return RemoveInsignificants(manti) + (isUppercase ? 'E' : 'e') + ExpSuffix(exp);
        }

        private string FormatInteger(BigInteger val, bool isNegative)
        {
            string sign = isNegative ? "-" : PrintSign ? "+" : SpaceBeforePositiveNum ? " " : "";
            string number;
            var exact = Exact.FromInteger(val);
            switch (Ty)
            {
                case FType.Octal: number = ToBase(val, 8, false); break;
                case FType.LowerHex: number = ToBase(val, 16, false); break;
                case FType.UpperHex: number = ToBase(val, 16, true); break;
                case FType.Default:
                case FType.Decimal: number = val.ToString(CultureInfo.InvariantCulture); break;
                case FType.Char:
                {
                    if (isNegative || val > 0x10FFFF || (val >= 0xD800 && val <= 0xDFFF))
                        throw JinjaException.InvalidOperation($"{Description(Ty)} arg not in range(0x110000)");
                    return FormatChar(char.ConvertFromUtf32((int)val));
                }
                case FType.String:
                    // printf-style formatting in Python ignores the '+' flag with 's'.
                    sign = isNegative ? "-" : "";
                    number = val.ToString(CultureInfo.InvariantCulture);
                    break;
                case FType.LowerE:
                case FType.UpperE:
                {
                    var (mant, exp) = MantissaAndExp(exact, Precision ?? 6);
                    number = FixDecimalPoint(mant) + (Ty == FType.LowerE ? 'e' : 'E') + ExpSuffix(exp);
                    break;
                }
                case FType.LowerF:
                case FType.UpperF:
                {
                    int prec = Precision ?? 6;
                    string num = prec != 0 ? val.ToString(CultureInfo.InvariantCulture) + "." + new string('0', prec) : val.ToString(CultureInfo.InvariantCulture);
                    number = FixDecimalPoint(num);
                    break;
                }
                default:
                    number = NumberInGeneralFormat(exact, Ty == FType.UpperG);
                    break;
            }
            return FormatNumber(number, sign);
        }

        private string FormatFloat(double val)
        {
            bool neg = double.IsNegative(val);
            string sign = neg ? "-" : PrintSign && Ty != FType.String ? "+" : !neg && SpaceBeforePositiveNum ? " " : "";
            switch (Ty)
            {
                case FType.String:
                    // printf-style formatting in Python formats floats with str() for 's'.
                    return FormatStr(PythonFloatStr(val));
                case FType.LowerE:
                case FType.UpperE:
                {
                    bool upper = Ty == FType.UpperE;
                    if (double.IsNaN(val)) return FormatNumber(upper ? "NAN" : "nan", "");
                    if (double.IsInfinity(val)) return FormatNumber(upper ? "INF" : "inf", sign);
                    var (mant, exp) = MantissaAndExp(Exact.FromDouble(Math.Abs(val)), Precision ?? 6);
                    return FormatNumber(FixDecimalPoint(mant) + (upper ? 'E' : 'e') + ExpSuffix(exp), sign);
                }
                case FType.LowerF:
                case FType.UpperF:
                {
                    bool upper = Ty == FType.UpperF;
                    if (double.IsNaN(val)) return FormatNumber(upper ? "NAN" : "nan", "");
                    if (double.IsInfinity(val)) return FormatNumber(upper ? "INF" : "inf", sign);
                    return FormatNumber(FixDecimalPoint(FormatFixed(Exact.FromDouble(Math.Abs(val)), Precision ?? 6)), sign);
                }
                case FType.LowerG:
                case FType.UpperG:
                {
                    bool upper = Ty == FType.UpperG;
                    if (double.IsNaN(val)) return FormatNumber(upper ? "NAN" : "nan", "");
                    if (double.IsInfinity(val)) return FormatNumber(upper ? "INF" : "inf", sign);
                    if (val == 0) return FormatNumber("0", sign);
                    return FormatNumber(NumberInGeneralFormat(Exact.FromDouble(Math.Abs(val)), upper), sign);
                }
                default:
                    throw TypeConversionErr("float", Ty);
            }
        }

        private string FormatNumber(string number, string sign)
        {
            string radix = AlternateForm ? Ty switch { FType.Octal => "0o", FType.LowerHex => "0x", FType.UpperHex => "0X", _ => "" } : "";
            if (ZeroPadded)
            {
                int minWidth = Width!.Value;
                int currWidth = Utf8Len(sign) + radix.Length + Utf8Len(number);
                if (currWidth < minWidth) return sign + radix + new string('0', minWidth - currWidth) + number;
                return sign + radix + number;
            }
            return ApplyPadding(sign + radix + number, Align.Right);
        }

        private string FormatChar(string c) => ApplyPaddingWithWidth(c, FillAlign ?? Align.Right, 1);

        private string ApplyPaddingWithWidth(string text, Align defaultAlign, int currWidth)
        {
            if (Width is int minWidth && currWidth < minWidth)
            {
                int fill = minWidth - currWidth;
                var align = FillAlign ?? defaultAlign;
                return align switch
                {
                    Align.Left => text + new string(' ', fill),
                    Align.Right => new string(' ', fill) + text,
                    _ => new string(' ', fill / 2) + text + new string(' ', fill - fill / 2),
                };
            }
            return text;
        }

        // Rust's str::len counts UTF-8 bytes.
        private string ApplyPadding(string text, Align defaultAlign) => ApplyPaddingWithWidth(text, defaultAlign, Utf8Len(text));
    }

    private static int Utf8Len(string s) => Encoding.UTF8.GetByteCount(s);

    private static string ExpSuffix(int exp) => (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00", CultureInfo.InvariantCulture);

    private static string ToBase(BigInteger v, int b, bool upper)
    {
        if (v.IsZero) return "0";
        var sb = new StringBuilder();
        string digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
        while (!v.IsZero)
        {
            sb.Insert(0, digits[(int)(v % b)]);
            v /= b;
        }
        return sb.ToString();
    }

    /// <summary>python_float_str: Rust's `{:?}` with Python's exponent layout (`1e+16`, `1.5e-07`).</summary>
    public static string PythonFloatStr(double val)
    {
        if (double.IsNaN(val)) return "nan";
        if (double.IsPositiveInfinity(val)) return "inf";
        if (double.IsNegativeInfinity(val)) return "-inf";
        string rv = FloatFormat.RustDebug(val);
        int e = rv.IndexOf('e');
        if (e < 0) return rv;
        int exp = int.Parse(rv.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        return rv[..e] + "e" + ExpSuffix(exp);
    }

    /// <summary>A non-negative exact value Num / Den.</summary>
    private readonly record struct Exact(BigInteger Num, BigInteger Den)
    {
        public static Exact FromInteger(BigInteger v) => new(v, BigInteger.One);

        public static Exact FromDouble(double v)
        {
            long bits = BitConverter.DoubleToInt64Bits(v);
            int exp = (int)((bits >> 52) & 0x7FF);
            long mant = bits & 0xFFFFFFFFFFFFFL;
            if (exp == 0) exp++;
            else mant |= 1L << 52;
            exp -= 1075;
            return exp >= 0 ? new(new BigInteger(mant) << exp, BigInteger.One) : new(new BigInteger(mant), BigInteger.One << -exp);
        }

        public bool IsZero => Num.IsZero;
    }

    /// <summary>Num / Den rounded to an integer, ties to even.</summary>
    private static BigInteger RoundHalfEven(BigInteger num, BigInteger den)
    {
        var q = BigInteger.DivRem(num, den, out var r);
        int c = (r * 2).CompareTo(den);
        if (c > 0 || (c == 0 && !q.IsEven)) q += 1;
        return q;
    }

    /// <summary>Rust's `{:.prec$}` of a finite non-negative double.</summary>
    public static string FixedExact(double v, int prec) => FormatFixed(Exact.FromDouble(v), prec);

    /// <summary>A finite non-negative double divided by 10^e, rounded to an integer half to even.</summary>
    public static BigInteger RoundToPowerOfTen(double v, int e)
    {
        var x = Exact.FromDouble(v);
        return e >= 0 ? RoundHalfEven(x.Num, x.Den * BigInteger.Pow(10, e)) : RoundHalfEven(x.Num * BigInteger.Pow(10, -e), x.Den);
    }

    /// <summary>Rust's `{:.prec$}`.</summary>
    private static string FormatFixed(Exact v, int prec)
    {
        var scaled = RoundHalfEven(v.Num * BigInteger.Pow(10, prec), v.Den);
        string digits = scaled.ToString(CultureInfo.InvariantCulture);
        if (prec == 0) return digits;
        if (digits.Length <= prec) digits = new string('0', prec - digits.Length + 1) + digits;
        return digits[..^prec] + "." + digits[^prec..];
    }

    /// <summary>Rust's `{:.prec$e}` split into the mantissa and the exponent (mantissa_and_exp).</summary>
    private static (string Mantissa, int Exp) MantissaAndExp(Exact v, int prec)
    {
        if (v.IsZero) return (prec == 0 ? "0" : "0." + new string('0', prec), 0);
        // e = floor(log10(v)).
        int e = (int)Math.Floor(BigInteger.Log10(v.Num) - BigInteger.Log10(v.Den));
        while (Compare(v, e) < 0) e--;
        while (Compare(v, e + 1) >= 0) e++;
        int shift = prec - e;
        BigInteger n = shift >= 0 ? RoundHalfEven(v.Num * BigInteger.Pow(10, shift), v.Den) : RoundHalfEven(v.Num, v.Den * BigInteger.Pow(10, -shift));
        if (n >= BigInteger.Pow(10, prec + 1))
        {
            n /= 10;
            e++;
        }
        string digits = n.ToString(CultureInfo.InvariantCulture);
        return (prec == 0 ? digits : digits[..1] + "." + digits[1..], e);
    }

    /// <summary>Compares v with 10^e.</summary>
    private static int Compare(Exact v, int e) =>
        e >= 0 ? v.Num.CompareTo(v.Den * BigInteger.Pow(10, e)) : (v.Num * BigInteger.Pow(10, -e)).CompareTo(v.Den);

    // --------------------------------------------------------------------------------------------- parsing

    private sealed class Cursor(string source)
    {
        public readonly string Source = source;
        public int Pos;
        public bool IsEnd => Pos >= Source.Length;
        public char? Peek => Pos < Source.Length ? Source[Pos] : null;

        public bool AdvanceIf(char c)
        {
            if (Peek == c)
            {
                Pos++;
                return true;
            }
            return false;
        }
    }

    // Offsets in error messages are UTF-8 byte offsets like Rust's.
    private static int ByteOffset(Cursor c, int pos) => Encoding.UTF8.GetByteCount(c.Source.AsSpan(0, pos));

    private static int? ParseNumber(Cursor cursor)
    {
        int start = cursor.Pos;
        while (cursor.Peek is char ch && ch is >= '0' and <= '9') cursor.Pos++;
        if (cursor.Pos == start) return null;
        if (!int.TryParse(cursor.Source.AsSpan(start, cursor.Pos - start), NumberStyles.None, CultureInfo.InvariantCulture, out int n))
            throw JinjaException.InvalidOperation($"invalid integer in the format string at offset {ByteOffset(cursor, cursor.Pos)}");
        return n;
    }

    private static FType ParseType(Cursor cursor)
    {
        FType t = cursor.Peek switch
        {
            'd' or 'i' => FType.Decimal,
            'e' => FType.LowerE,
            'E' => FType.UpperE,
            'f' => FType.LowerF,
            'F' => FType.UpperF,
            'g' => FType.LowerG,
            'G' => FType.UpperG,
            'o' => FType.Octal,
            'x' => FType.LowerHex,
            'X' => FType.UpperHex,
            'c' => FType.Char,
            's' => FType.String,
            char c => throw JinjaException.InvalidOperation(
                $"invalid conversion type '{FirstByteChar(cursor.Source, cursor.Pos)}' in format spec at offset {ByteOffset(cursor, cursor.Pos)}"),
            null => throw JinjaException.InvalidOperation(
                $"incomplete format spec at offset {ByteOffset(cursor, cursor.Pos)}; missing conversion type"),
        };
        cursor.Pos++;
        return t;
    }

    // `*c as char` of the first UTF-8 byte (Latin-1 for bytes >= 0x80).
    private static string FirstByteChar(string s, int pos)
    {
        var bytes = Encoding.UTF8.GetBytes(s.Substring(pos, char.IsHighSurrogate(s[pos]) && pos + 1 < s.Length ? 2 : 1));
        return ((char)bytes[0]).ToString();
    }

    private static string ParseTill(Cursor cursor, char endDelim)
    {
        int start = cursor.Pos;
        while (true)
        {
            if (cursor.AdvanceIf(endDelim)) break;
            if (cursor.IsEnd)
                throw JinjaException.InvalidOperation($"incomplete format key at offset {ByteOffset(cursor, start)}; missing closing '{endDelim}'");
            cursor.Pos++;
        }
        return cursor.Source[start..(cursor.Pos - 1)];
    }

    private static Spec ParseFormatSpec(Cursor cursor)
    {
        var spec = new Spec { Location = ByteOffset(cursor, cursor.Pos) };
        while (true)
        {
            switch (cursor.Peek)
            {
                case '#': spec.AlternateForm = true; break;
                case '0': spec.ZeroPadded = true; break;
                case '-': spec.FillAlign = Align.Left; break;
                case ' ': spec.SpaceBeforePositiveNum = true; break;
                case '+': spec.PrintSign = true; break;
                default: goto doneFlags;
            }
            cursor.Pos++;
        }
    doneFlags:
        // '+' overrides ' ', '-' overrides '0'.
        if (spec.PrintSign) spec.SpaceBeforePositiveNum = false;
        if (spec.FillAlign == Align.Left) spec.ZeroPadded = false;
        spec.Width = ParseNumber(cursor);
        if (spec.ZeroPadded && spec.Width is null)
        {
            // a '0' not followed by a width is a width of zero, not zero padding.
            spec.ZeroPadded = false;
            spec.Width = 0;
        }
        if (cursor.AdvanceIf('.')) spec.Precision = ParseNumber(cursor);
        // The length modifier is ignored like in Python.
        if (cursor.Peek is 'h' or 'l' or 'L') cursor.Pos++;
        spec.Ty = ParseType(cursor);
        return spec;
    }

    /// <summary>printf_style::format_with: applies the arguments to the fields; <paramref name="transform"/> may replace a
    /// value before it is formatted.</summary>
    public static string FormatWith(string formatStr, List<JinjaValue> args, Func<JinjaValue, Conversion, JinjaValue?> transform)
    {
        var cursor = new Cursor(formatStr);
        var result = new StringBuilder();
        int argIndex = 0;
        while (!cursor.IsEnd)
        {
            // Tokenizer::next_token: literal text up to a '%' (a "%%" pair emits one '%').
            int start = cursor.Pos;
            int offset = start;
            bool escape = false, foundSpec = false;
            while (offset < formatStr.Length)
            {
                if (formatStr[offset] == '%')
                {
                    if (offset + 1 < formatStr.Length && formatStr[offset + 1] == '%')
                    {
                        escape = true;
                        offset++;
                    }
                    else foundSpec = true;
                    break;
                }
                offset++;
            }
            if (offset > start)
            {
                result.Append(formatStr, start, offset - start);
                cursor.Pos = offset + (escape ? 1 : 0);
                continue;
            }
            if (!foundSpec) break;

            // printf_style::replacement_field: '%' [key] format_spec
            int location = ByteOffset(cursor, cursor.Pos);
            cursor.Pos++;
            string? key = cursor.AdvanceIf('(') ? ParseTill(cursor, ')') : null;
            var spec = ParseFormatSpec(cursor);
            JinjaException MissingArg() => JinjaException.InvalidOperation($"missing an argument for format spec at offset '{spec.Location}'");
            JinjaValue arg;
            if (key is not null)
            {
                if (args.Count == 0) throw MissingArg();
                if (args[0].Kind != JinjaKind.Map) throw JinjaException.InvalidOperation("format argument must be a mapping");
                var val = args[0].GetAttrFast(key);
                if (val is null || val.IsUndefined) throw MissingArg();
                arg = val;
            }
            else if (argIndex < args.Count) arg = args[argIndex++];
            else throw MissingArg();
            _ = location;
            var transformed = transform(arg, spec.Ty == FType.Char ? Conversion.Character : Conversion.Other);
            result.Append(spec.Format(transformed ?? arg));
        }
        return result.ToString();
    }
}
