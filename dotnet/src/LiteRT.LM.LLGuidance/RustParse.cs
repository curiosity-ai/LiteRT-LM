// Port note: Rust's str::parse for integers / floats (core::num), with Rust's error messages
// (ParseIntError / ParseFloatError Display).

using System.Globalization;
using System.Numerics;

namespace LiteRT.LM.LLGuidance;

internal static class RustParse
{
    /// <summary>Parse an integer like Rust's <c>FromStr</c>: optional '+' (or '-' for signed), then ASCII digits.</summary>
    public static bool TryParseInt(string s, bool signed, BigInteger min, BigInteger max, out BigInteger value, out string error)
    {
        value = 0;
        error = "";
        if (s.Length == 0)
        {
            error = "cannot parse integer from empty string";
            return false;
        }
        var i = 0;
        var neg = false;
        if (s[0] == '+' || (s[0] == '-' && signed))
        {
            neg = s[0] == '-';
            i = 1;
            if (s.Length == 1)
            {
                error = "invalid digit found in string";
                return false;
            }
        }
        BigInteger v = 0;
        for (; i < s.Length; i++)
        {
            var c = s[i];
            if (c < '0' || c > '9')
            {
                error = "invalid digit found in string";
                return false;
            }
            v = v * 10 + (c - '0');
        }
        if (neg) v = -v;
        if (v > max)
        {
            error = "number too large to fit in target type";
            return false;
        }
        if (v < min)
        {
            error = "number too small to fit in target type";
            return false;
        }
        value = v;
        return true;
    }

    public static bool TryParseU32(string s, out uint v)
    {
        var ok = TryParseInt(s, false, 0, uint.MaxValue, out var b, out _);
        v = ok ? (uint)b : 0;
        return ok;
    }

    public static bool TryParseI32(string s, out int v)
    {
        var ok = TryParseInt(s, true, int.MinValue, int.MaxValue, out var b, out _);
        v = ok ? (int)b : 0;
        return ok;
    }

    public static int ParseI32(string s, string ctx)
    {
        if (!TryParseInt(s, true, int.MinValue, int.MaxValue, out var b, out var err)) throw new LLGuidanceException($"{ctx}{err}");
        return (int)b;
    }

    public static ulong ParseUsize(string s, string ctx)
    {
        if (!TryParseInt(s, false, 0, ulong.MaxValue, out var b, out var err)) throw new LLGuidanceException($"{ctx}{err}");
        return (ulong)b;
    }

    public static ulong ParseU64Hex(string s)
    {
        if (s.Length == 0) throw new LLGuidanceException("cannot parse integer from empty string");
        if (!ulong.TryParse(s, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var v))
        {
            foreach (var c in s)
            {
                if (!Uri.IsHexDigit(c)) throw new LLGuidanceException("invalid digit found in string");
            }
            throw new LLGuidanceException("number too large to fit in target type");
        }
        return v;
    }

    public static float ParseF32(string s)
    {
        if (!float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var f)) throw new LLGuidanceException("invalid float literal");
        return f;
    }
}
