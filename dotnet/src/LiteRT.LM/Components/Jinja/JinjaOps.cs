// Operators of minijinja 3.1.0 (src/value/ops.rs: coerce, add/sub/mul/div/int_div/rem/pow/neg, string_concat, slice,
// contains; src/value/mod.rs: PartialEq / Ord for Value).
using System.Numerics;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

internal static class JinjaOps
{
    private enum Coerced { None, Int, Float, Str }

    /// <summary>The integer range of values (WideInt): i128::MIN..=u128::MAX.</summary>
    public static readonly BigInteger I128Min = -(BigInteger.One << 127);
    public static readonly BigInteger U128Max = (BigInteger.One << 128) - 1;

    public static bool InIntRange(BigInteger v) => v >= I128Min && v <= U128Max;

    /// <summary>`x as f64` of an i128 / u128 (round to nearest, ties to even).</summary>
    public static double ToDouble(BigInteger v) => v >= Int128.MinValue && v <= Int128.MaxValue ? (double)(Int128)v : (double)(UInt128)v;

    private static bool AsF64(JinjaValue v, out double f)
    {
        switch (v.Tag)
        {
            case JinjaTag.Bool: f = v.BoolValue ? 1 : 0; return true;
            case JinjaTag.Int: f = ToDouble(v.IntValue); return true;
            case JinjaTag.Float: f = v.FloatValue; return true;
            default: f = 0; return false;
        }
    }

    private static bool AsInt(JinjaValue v, out BigInteger i)
    {
        switch (v.Tag)
        {
            case JinjaTag.Bool: i = v.BoolValue ? 1 : 0; return true;
            case JinjaTag.Int: i = v.IntValue; return true;
            default: i = 0; return false;
        }
    }

    /// <summary>ops::coerce (lossy: whether float conversion of large integers may lose precision).</summary>
    private static Coerced Coerce(JinjaValue a, JinjaValue b, bool lossy, out BigInteger ia, out BigInteger ib, out double fa, out double fb)
    {
        ia = ib = 0;
        fa = fb = 0;
        if (a.Tag == JinjaTag.String && b.Tag == JinjaTag.String) return Coerced.Str;
        if (a.Tag == JinjaTag.Int && b.Tag == JinjaTag.Int) { ia = a.IntValue; ib = b.IntValue; return Coerced.Int; }
        if (a.Tag == JinjaTag.Float && b.Tag == JinjaTag.Float) { fa = a.FloatValue; fb = b.FloatValue; return Coerced.Float; }
        if (a.Tag == JinjaTag.Float)
        {
            fa = a.FloatValue;
            if (!AsF64Checked(b, lossy, out fb)) return Coerced.None;
            return Coerced.Float;
        }
        if (b.Tag == JinjaTag.Float)
        {
            fb = b.FloatValue;
            if (!AsF64Checked(a, lossy, out fa)) return Coerced.None;
            return Coerced.Float;
        }
        if (AsInt(a, out ia) && AsInt(b, out ib)) return Coerced.Int;
        return Coerced.None;
    }

    private static bool AsF64Checked(JinjaValue v, bool lossy, out double f)
    {
        if (!AsF64(v, out f)) return false;
        if (lossy || v.Tag != JinjaTag.Int) return true;
        return double.IsFinite(f) && new BigInteger(f) == v.IntValue;
    }

    private static JinjaException Impossible(string op, JinjaValue l, JinjaValue r) =>
        JinjaException.InvalidOperation($"tried to use {op} operator on unsupported types {JinjaValue.KindName(l.Kind)} and {JinjaValue.KindName(r.Kind)}");

    private static JinjaException Failed(string op, JinjaValue l, JinjaValue r) =>
        JinjaException.InvalidOperation($"unable to calculate {l.Display()} {op} {r.Display()}");

    /// <summary>An exact integer result; one outside of the value range fails (wide_int_op).</summary>
    private static JinjaValue IntResult(string op, JinjaValue l, JinjaValue r, BigInteger v) =>
        InIntRange(v) ? JinjaValue.FromInt(v) : throw Failed(op, l, r);

    public static JinjaValue Add(JinjaValue l, JinjaValue r)
    {
        if (l.IsTuple || r.IsTuple)
        {
            if (l.IsTuple && r.IsTuple) return JinjaValue.FromTuple([.. l.List!, .. r.List!]);
            throw Impossible("+", l, r);
        }
        if (l.Kind is JinjaKind.Seq or JinjaKind.Iterable && r.Kind is JinjaKind.Seq or JinjaKind.Iterable)
            return JinjaValue.FromIterable([.. l.List!, .. r.List!]);
        switch (Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Int: return IntResult("+", l, r, ia + ib);
            case Coerced.Float: return JinjaValue.FromFloat(fa + fb);
            case Coerced.Str:
                return l.IsSafe && r.IsSafe ? JinjaValue.FromSafeString(l.StringValue + r.StringValue) : JinjaValue.FromString(l.StringValue + r.StringValue);
            default: throw Impossible("+", l, r);
        }
    }

    public static JinjaValue Sub(JinjaValue l, JinjaValue r) => Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb) switch
    {
        Coerced.Int => IntResult("-", l, r, ia - ib),
        Coerced.Float => JinjaValue.FromFloat(fa - fb),
        _ => throw Impossible("-", l, r),
    };

    public static JinjaValue Mul(JinjaValue l, JinjaValue r)
    {
        if (l.AsStr is not null || r.AsStr is not null)
        {
            var (s, n) = l.AsStr is not null ? (l, r) : (r, l);
            if (!AsInt(n, out BigInteger count))
                throw JinjaException.InvalidOperation("strings can only be multiplied with integers");
            int c = count <= 0 ? 0 : count > 100_000_000 ? int.MaxValue : (int)count;
            if ((long)s.StringValue!.Length * c > 100_000_000) throw JinjaException.InvalidOperation("repeated string is too large");
            var sb = new StringBuilder(s.StringValue.Length * c);
            for (int i = 0; i < c; i++) sb.Append(s.StringValue);
            return s.IsSafe ? JinjaValue.FromSafeString(sb.ToString()) : JinjaValue.FromString(sb.ToString());
        }
        if (l.Tag == JinjaTag.List || r.Tag == JinjaTag.List)
        {
            var (seq, n) = l.Tag == JinjaTag.List ? (l, r) : (r, l);
            if (!AsInt(n, out BigInteger count))
                throw JinjaException.InvalidOperation("sequences and iterables can only be multiplied with integers");
            int c = count <= 0 ? 0 : count > 100_000_000 ? int.MaxValue : (int)count;
            var items = new List<JinjaValue>();
            if (seq.List!.Count > 0 && (long)seq.List.Count * c > 100_000_000) throw JinjaException.InvalidOperation("repeated sequence is too large");
            for (int i = 0; i < c; i++) items.AddRange(seq.List);
            if (seq.IsTuple) return JinjaValue.FromTuple(items);
            return seq.List.Count == 0 || c == 0 ? JinjaValue.FromList(items) : JinjaValue.FromIterable(items);
        }
        return Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb) switch
        {
            Coerced.Int => IntResult("*", l, r, ia * ib),
            Coerced.Float => JinjaValue.FromFloat(fa * fb),
            _ => throw Impossible("*", l, r),
        };
    }

    public static JinjaValue Div(JinjaValue l, JinjaValue r)
    {
        if (!AsF64(l, out double a) || !AsF64(r, out double b)) throw Impossible("/", l, r);
        if (b == 0.0) throw Failed("/", l, r);
        return JinjaValue.FromFloat(a / b);
    }

    private static bool IntDivRemFloor(BigInteger a, BigInteger b, out BigInteger q, out BigInteger rem)
    {
        q = rem = 0;
        if (b.IsZero) return false;
        q = a / b;
        rem = a % b;
        if (rem != 0 && (rem < 0) != (b < 0))
        {
            q -= 1;
            rem += b;
        }
        return true;
    }

    private static (double Q, double R) FloatDivRemFloor(double a, double b)
    {
        double remainder = a % b;
        double quotient = (a - remainder) / b;
        if (remainder != 0.0)
        {
            if ((remainder < 0.0) != (b < 0.0))
            {
                remainder += b;
                quotient -= 1.0;
            }
        }
        else remainder = Math.CopySign(0.0, b);
        if (quotient != 0.0)
        {
            double floored = Math.Floor(quotient);
            if (quotient - floored > 0.5) floored += 1.0;
            quotient = floored;
        }
        else quotient = Math.CopySign(0.0, a / b);
        return (quotient, remainder);
    }

    public static JinjaValue Rem(JinjaValue l, JinjaValue r)
    {
        switch (Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Int:
                if (!IntDivRemFloor(ia, ib, out _, out var rem)) throw Failed("%", l, r);
                return IntResult("%", l, r, rem);
            case Coerced.Float:
                if (fb == 0.0) throw Failed("%", l, r);
                return JinjaValue.FromFloat(FloatDivRemFloor(fa, fb).R);
            default: throw Impossible("%", l, r);
        }
    }

    public static JinjaValue IntDiv(JinjaValue l, JinjaValue r)
    {
        switch (Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Int:
                if (!IntDivRemFloor(ia, ib, out var q, out _)) throw Failed("//", l, r);
                return IntResult("//", l, r, q);
            case Coerced.Float:
                if (fb == 0.0) throw Failed("//", l, r);
                return JinjaValue.FromFloat(FloatDivRemFloor(fa, fb).Q);
            default: throw Impossible("//", l, r);
        }
    }

    public static JinjaValue Pow(JinjaValue l, JinjaValue r)
    {
        switch (Coerce(l, r, true, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Int when ib < 0:
                if (ia == 0) throw Failed("**", l, r);
                return JinjaValue.FromFloat(Math.Pow(ToDouble(ia), ToDouble(ib)));
            case Coerced.Int:
            {
                // checked_pow: the exponent must fit an u32 and the result the value range.
                if (ib > uint.MaxValue) throw Failed("**", l, r);
                if (BigInteger.Abs(ia) > 1 && ib > 128) throw Failed("**", l, r);
                return IntResult("**", l, r, BigInteger.Pow(ia, (int)ib));
            }
            case Coerced.Float:
                if (fa == 0.0 && fb < 0.0) throw Failed("**", l, r);
                return JinjaValue.FromFloat(Math.Pow(fa, fb));
            default: throw Impossible("**", l, r);
        }
    }

    public static JinjaValue Neg(JinjaValue v)
    {
        if (v.Tag == JinjaTag.Float) return JinjaValue.FromFloat(-v.FloatValue);
        if (v.Tag == JinjaTag.Int)
        {
            // The integers range from -2**127 to 2**128 - 1: negating works both ways for 2**127 but fails above it.
            if (!InIntRange(-v.IntValue)) throw JinjaException.InvalidOperation($"unable to calculate -{v.Display()}");
            return JinjaValue.FromInt(-v.IntValue);
        }
        throw new JinjaException("invalid operation", "");
    }

    public static JinjaValue StringConcat(JinjaValue left, JinjaValue right)
    {
        if (left.AsStr is string l && right.AsStr is string r)
            return left.IsSafe && right.IsSafe ? JinjaValue.FromSafeString(l + r) : JinjaValue.FromString(l + r);
        return JinjaValue.FromString(left.Display() + right.Display());
    }

    /// <summary>ops::contains.</summary>
    public static bool Contains(JinjaValue container, JinjaValue value)
    {
        if (container.IsUndefined) return false;
        if (container.AsStr is string s) return s.Contains(value.AsStr ?? value.Display(), StringComparison.Ordinal);
        switch (container.Tag)
        {
            case JinjaTag.Map:
            case JinjaTag.Kwargs:
                return container.Map!.TryGet(value, out _);
            case JinjaTag.Namespace:
            case JinjaTag.Loop:
                return container.GetItemOpt(value) is not null;
            case JinjaTag.List:
                foreach (var item in container.List!) if (Eq(item, value)) return true;
                return false;
            case JinjaTag.Callable:
                return false;
            default:
                throw JinjaException.InvalidOperation("cannot perform a containment check on this value");
        }
    }

    // ---------------------------------------------------------------------------------------------- slicing

    private static (int Start, int Len) OffsetAndLen(long? start, long? stop, int end)
    {
        long st = start ?? 0;
        if (st < 0 || stop is null || stop < 0)
        {
            long s2 = st < 0 ? Math.Max(0, end + st) : st;
            long e2 = stop switch
            {
                null => end,
                < 0 => Math.Max(0, end + stop.Value),
                _ => stop.Value,
            };
            return ((int)Math.Min(s2, int.MaxValue), (int)Math.Max(0, Math.Min(e2 - s2, int.MaxValue)));
        }
        return ((int)Math.Min(st, int.MaxValue), (int)Math.Max(0, Math.Min(stop.Value - st, int.MaxValue)));
    }

    private static IEnumerable<int> RangeStepBackwards(long? start, long? stop, long step, int end)
    {
        long clamp(long idx) => idx < 0 ? Math.Max(end + idx, -1) : Math.Min(idx, end - 1);
        long s = start is long a ? clamp(a) : end - 1;
        long e = stop is long b ? clamp(b) : -1;
        long length = s > e ? (s - e - 1) / step + 1 : 0;
        for (long i = 0; i < length; i++) yield return (int)(s - i * step);
    }

    private static long? SliceArg(JinjaValue v)
    {
        if (v.IsNone || v.IsUndefined) return null;
        if (v.Tag == JinjaTag.Bool) return v.BoolValue ? 1 : 0;
        if (v.AsI64 is long l) return l;
        if (v.Tag == JinjaTag.Float && Math.Floor(v.FloatValue) == v.FloatValue) return (long)v.FloatValue;
        throw JinjaException.InvalidOperation($"cannot convert value to i64");
    }

    private static List<T> Pick<T>(List<T> items, long? start, long? stop, long step)
    {
        var rv = new List<T>();
        if (step > 0)
        {
            var (s, len) = OffsetAndLen(start, stop, items.Count);
            for (long i = s, taken = 0; i < items.Count && taken < len; i += step, taken += step) rv.Add(items[(int)i]);
        }
        else
        {
            foreach (int i in RangeStepBackwards(start, stop, -step, items.Count)) rv.Add(items[i]);
        }
        return rv;
    }

    /// <summary>ops::slice.</summary>
    public static JinjaValue Slice(JinjaValue value, JinjaValue start, JinjaValue stop, JinjaValue step)
    {
        long? st = SliceArg(start);
        long? sp = SliceArg(stop);
        long stp = step.IsNone || step.IsUndefined ? 1 : SliceArg(step) ?? 1;
        if (stp == 0) throw JinjaException.InvalidOperation("cannot slice by step size of 0");
        switch (value.Tag)
        {
            case JinjaTag.String:
                return JinjaValue.FromString(string.Concat(Pick(JinjaValue.Chars(value.StringValue!), st, sp, stp)));
            case JinjaTag.Undefined:
            case JinjaTag.None:
                return JinjaValue.FromList([]);
            case JinjaTag.List:
            {
                var items = Pick(value.List!, st, sp, stp);
                return value.IsTuple ? JinjaValue.FromTuple(items) : JinjaValue.FromIterable(items);
            }
            default:
                throw JinjaException.InvalidOperation($"value of type {JinjaValue.KindName(value.Kind)} cannot be sliced");
        }
    }

    // ---------------------------------------------------------------------------------------------- equality / order

    /// <summary>PartialEq for Value.</summary>
    public static bool Eq(JinjaValue a, JinjaValue b)
    {
        if (a.IsNone && b.IsNone) return true;
        if (a.IsUndefined && b.IsUndefined) return true;
        switch (Coerce(a, b, false, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Float: return fa == fb;
            case Coerced.Int: return ia == ib;
            case Coerced.Str: return string.Equals(a.StringValue, b.StringValue, StringComparison.Ordinal);
        }
        if (!a.IsObject || !b.IsObject) return false;
        if (a.IsTuple != b.IsTuple) return false;
        if (ReferenceEquals(a, b)) return true;
        bool aMap = a.Kind == JinjaKind.Map, bMap = b.Kind == JinjaKind.Map;
        bool aSeq = a.Kind is JinjaKind.Seq or JinjaKind.Iterable, bSeq = b.Kind is JinjaKind.Seq or JinjaKind.Iterable;
        if (aMap && bMap)
        {
            var ak = a.Iterate();
            if (ak.Count != b.Iterate().Count) return false;
            foreach (var k in ak)
            {
                var bv = b.GetItemOpt(k);
                if (bv is null || !Eq(bv, a.GetItemOpt(k)!)) return false;
            }
            return true;
        }
        if (aSeq && bSeq)
        {
            var x = a.List!;
            var y = b.List!;
            if (x.Count != y.Count) return false;
            for (int i = 0; i < x.Count; i++) if (!Eq(x[i], y[i])) return false;
            return true;
        }
        if (a.Kind == JinjaKind.Plain && b.Kind == JinjaKind.Plain) return a.Display() == b.Display();
        return false;
    }

    private static int CmpF64(double l, double r)
    {
        if (l == r) return 0;
        long lb = BitConverter.DoubleToInt64Bits(l);
        long rb = BitConverter.DoubleToInt64Bits(r);
        lb ^= (long)((ulong)(lb >> 63) >> 1);
        rb ^= (long)((ulong)(rb >> 63) >> 1);
        return lb.CompareTo(rb);
    }

    /// <summary>Ord for Value.</summary>
    public static int Cmp(JinjaValue a, JinjaValue b)
    {
        if (a.Tag == JinjaTag.Bool && b.IsNumber) return Cmp(JinjaValue.FromInt(a.BoolValue ? 1 : 0), b);
        if (b.Tag == JinjaTag.Bool && a.IsNumber) return Cmp(a, JinjaValue.FromInt(b.BoolValue ? 1 : 0));
        int kind = ((int)a.Kind).CompareTo((int)b.Kind);
        if (kind != 0) return kind;
        if (a.IsNone && b.IsNone) return 0;
        if (a.IsUndefined && b.IsUndefined) return 0;
        switch (Coerce(a, b, false, out var ia, out var ib, out var fa, out var fb))
        {
            case Coerced.Float: return CmpF64(fa, fb);
            case Coerced.Int: return ia.CompareTo(ib);
            case Coerced.Str: return string.CompareOrdinal(Utf8Key(a.StringValue!), Utf8Key(b.StringValue!)) switch { < 0 => -1, > 0 => 1, _ => 0 };
        }
        if (a.IsNumber && b.IsNumber)
        {
            // Integers that do not convert exactly to f64 against floats (cmp_uncoercible_numbers).
            if (a.Tag == JinjaTag.Float) return CmpFloatInt(a.FloatValue, b.IntValue);
            return -CmpFloatInt(b.FloatValue, a.IntValue);
        }
        if (a.Tag == JinjaTag.Bool && b.Tag == JinjaTag.Bool) return a.BoolValue.CompareTo(b.BoolValue);
        int t = a.IsTuple.CompareTo(b.IsTuple);
        if (t != 0) return t;
        if (ReferenceEquals(a, b)) return 0;
        if (a.Kind == JinjaKind.Map)
        {
            var ak = a.Iterate();
            var bk = b.Iterate();
            for (int i = 0; ; i++)
            {
                if (i == ak.Count) return i == bk.Count ? 0 : -1;
                if (i == bk.Count) return 1;
                int c = Cmp(ak[i], bk[i]);
                if (c != 0) return c;
                c = Cmp(a.GetItemOpt(ak[i])!, b.GetItemOpt(bk[i])!);
                if (c != 0) return c;
            }
        }
        if (a.Kind is JinjaKind.Seq or JinjaKind.Iterable)
        {
            var x = a.List!;
            var y = b.List!;
            for (int i = 0; ; i++)
            {
                if (i == x.Count) return i == y.Count ? 0 : -1;
                if (i == y.Count) return 1;
                int c = Cmp(x[i], y[i]);
                if (c != 0) return c;
            }
        }
        return string.CompareOrdinal(a.Display(), b.Display());
    }

    private static int CmpFloatInt(double l, BigInteger r)
    {
        int c = CmpF64(l, ToDouble(r));
        if (c == 0 && double.IsFinite(l))
        {
            double trunc = Math.Truncate(l);
            int c2 = new BigInteger(trunc).CompareTo(r);
            return c2 != 0 ? c2 : l.CompareTo(trunc);
        }
        return c;
    }

    /// <summary>Rust str ordering is by UTF-8 bytes, which equals code point order; UTF-16 ordinal order differs only
    /// for supplementary characters against U+E000..U+FFFF. Map those so ordinal comparison follows code points.</summary>
    private static string Utf8Key(string s)
    {
        bool needs = false;
        foreach (char c in s) if (c >= '\uD800') { needs = true; break; }
        if (!needs) return s;
        var sb = new StringBuilder(s.Length);
        foreach (char c in s)
        {
            // Surrogates (U+D800..U+DFFF) sort after U+E000..U+FFFF in code point order: shift them above.
            if (c >= '\uE000') sb.Append((char)(c - 0x800));
            else if (c >= '\uD800') sb.Append((char)(c + 0x2000));
            else sb.Append(c);
        }
        return sb.ToString();
    }
}
