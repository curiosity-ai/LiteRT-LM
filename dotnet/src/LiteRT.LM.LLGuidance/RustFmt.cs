// Helpers reproducing Rust's `{:?}` formatting of str/char/u8 (core::fmt Debug impls, char::escape_debug_ext),
// used where llguidance/derivre/toktrie embed Debug output in strings.
//
// Port note: Rust decides "printable" with its own internal tables; this port treats general categories
// Cc/Cf/Cs/Co/Cn/Zl/Zp and Zs other than U+0020 as non-printable, which is what those tables encode.

using System.Text;
using LiteRT.LM.LLGuidance.RegexSyntax;

namespace LiteRT.LM.LLGuidance;

public static class RustFmt
{
    /// <summary><c>format!("{:?}", s)</c> for a str.</summary>
    public static string DebugStr(string s)
    {
        var sb = new StringBuilder(s.Length + 2);
        sb.Append('"');
        foreach (var r in s.EnumerateRunes()) AppendEscaped(sb, (uint)r.Value, escapeSingleQuote: false, escapeDoubleQuote: true);
        sb.Append('"');
        return sb.ToString();
    }

    /// <summary><c>format!("{:?}", c)</c> for a char.</summary>
    public static string DebugChar(uint c)
    {
        var sb = new StringBuilder();
        sb.Append('\'');
        AppendEscaped(sb, c, escapeSingleQuote: true, escapeDoubleQuote: false);
        sb.Append('\'');
        return sb.ToString();
    }

    private static void AppendEscaped(StringBuilder sb, uint c, bool escapeSingleQuote, bool escapeDoubleQuote)
    {
        switch (c)
        {
            case 0: sb.Append("\\0"); return;
            case '\t': sb.Append("\\t"); return;
            case '\r': sb.Append("\\r"); return;
            case '\n': sb.Append("\\n"); return;
            case '\\': sb.Append("\\\\"); return;
            case '"' when escapeDoubleQuote: sb.Append("\\\""); return;
            case '\'' when escapeSingleQuote: sb.Append("\\'"); return;
        }
        if (IsGraphemeExtended(c) || !IsPrintable(c))
        {
            sb.Append("\\u{").Append(c.ToString("x")).Append('}');
            return;
        }
        sb.Append(char.ConvertFromUtf32((int)c));
    }

    private static bool IsGraphemeExtended(uint c) =>
        c >= 0x300 && Unicode.InTable(UnicodeTables.Get("PropertyBool", "Grapheme_Extend")!, c);

    private static bool IsPrintable(uint c)
    {
        if (c is >= 0x20 and < 0x7F) return true;
        if (c < 0x20 || c == 0x7F) return false;
        foreach (var cat in NonPrintable)
            if (Unicode.InTable(UnicodeTables.Get("GeneralCategory", cat)!, c)) return false;
        return true;
    }

    /// <summary><c>format!("{:w$}", s)</c>: left-aligned, padded with spaces to <paramref name="width"/> chars.</summary>
    public static string PadRight(string s, int width)
    {
        var n = 0;
        foreach (var _ in s.EnumerateRunes()) n++;
        return n >= width ? s : s + new string(' ', width - n);
    }

    /// <summary><c>format!("{}", b)</c> for a bool.</summary>
    public static string Bool(bool b) => b ? "true" : "false";

    /// <summary><c>format!("{:.N}", f)</c> for an f32 / f64.</summary>
    public static string FixedF32(double f, int decimals) =>
        f.ToString("F" + decimals, System.Globalization.CultureInfo.InvariantCulture);

    /// <summary><c>format!("{}", f)</c> for an f32: shortest round-trip digits, never in exponent form.</summary>
    public static string F32(float f) => ExpandExponent(f.ToString("R", System.Globalization.CultureInfo.InvariantCulture));

    /// <summary><c>format!("{}", f)</c> for an f64: shortest round-trip digits, never in exponent form.</summary>
    public static string F64(double f) => ExpandExponent(f.ToString("R", System.Globalization.CultureInfo.InvariantCulture));

    /// <summary><c>format!("{:?}", f)</c> for an f64 (like Display, but integral values get ".0", and very large /
    /// small magnitudes use exponent form, e.g. 1e16, 1e-7).</summary>
    public static string F64Debug(double f)
    {
        if (double.IsNaN(f)) return "NaN";
        if (double.IsInfinity(f)) return f > 0 ? "inf" : "-inf";
        var a = Math.Abs(f);
        if (a != 0 && (a >= 1e16 || a < 1e-4))
        {
            // shortest digits in exponent form
            var shortest = f.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
            var (mant, exp) = SplitExp(shortest);
            return mant + "e" + exp;
        }
        var s = F64(f);
        if (!s.Contains('.') && !s.Contains("inf") && !s.Contains("NaN")) s += ".0";
        return s;
    }

    private static (string Mantissa, int Exp) SplitExp(string s)
    {
        // s is the shortest round-trip form; normalise to d.ddd and exponent
        var neg = s.StartsWith('-');
        if (neg) s = s[1..];
        var exp = 0;
        var e = s.IndexOfAny(['E', 'e']);
        if (e >= 0)
        {
            exp = int.Parse(s[(e + 1)..], System.Globalization.CultureInfo.InvariantCulture);
            s = s[..e];
        }
        var dot = s.IndexOf('.');
        var digits = dot >= 0 ? s.Remove(dot, 1) : s;
        var intLen = dot >= 0 ? dot : s.Length;
        var lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0') { lead++; }
        digits = digits[lead..];
        exp += intLen - lead - 1;
        digits = digits.TrimEnd('0');
        if (digits.Length == 0) digits = "0";
        var mant = digits.Length == 1 ? digits : digits[0] + "." + digits[1..];
        return ((neg ? "-" : "") + mant, exp);
    }

    private static string ExpandExponent(string s)
    {
        var e = s.IndexOfAny(['E', 'e']);
        if (e < 0) return s;
        var neg = s.StartsWith('-');
        var mant = s[(neg ? 1 : 0)..e];
        var exp = int.Parse(s[(e + 1)..], System.Globalization.CultureInfo.InvariantCulture);
        var dot = mant.IndexOf('.');
        var digits = dot >= 0 ? mant.Remove(dot, 1) : mant;
        var pointPos = (dot >= 0 ? dot : mant.Length) + exp;
        string res;
        if (pointPos <= 0) res = "0." + new string('0', -pointPos) + digits;
        else if (pointPos >= digits.Length) res = digits + new string('0', pointPos - digits.Length);
        else res = digits[..pointPos] + "." + digits[pointPos..];
        return (neg ? "-" : "") + res;
    }

    /// <summary><c>format!("{:?}", bytes)</c> for a byte slice / Vec&lt;u8&gt;.</summary>
    public static string DebugBytes(ReadOnlySpan<byte> b)
    {
        var sb = new StringBuilder("[");
        for (var i = 0; i < b.Length; i++)
        {
            if (i > 0) sb.Append(", ");
            sb.Append(b[i]);
        }
        return sb.Append(']').ToString();
    }

    private static readonly string[] NonPrintable =
        ["Control", "Format", "Private_Use", "Unassigned", "Line_Separator", "Paragraph_Separator", "Space_Separator"];
}
