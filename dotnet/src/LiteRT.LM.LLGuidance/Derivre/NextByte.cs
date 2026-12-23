// Port of derivre-0.3.13/src/nextbyte.rs (NextByteCache, next_byte_simple).

using System.Numerics;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>Cache for <see cref="NextByte"/> analysis results.</summary>
public sealed class NextByteCache
{
    private Dictionary<ExprRef, NextByte> _nextByteCache = [];

    public NextByteCache Clone()
    {
        var r = (NextByteCache)MemberwiseClone();
        r._nextByteCache = new Dictionary<ExprRef, NextByte>(_nextByteCache);
        return r;
    }

    public int NumBytes => _nextByteCache.Count * 4 * IntPtr.Size;

    internal static NextByte NextByteSimple(ExprSet exprs, ExprRef r)
    {
        var fuzzy = false;
        NextByte res;
        while (true)
        {
            var e = exprs.Get(r);
            switch (e.Tag)
            {
                case ExprTag.EmptyString:
                    res = NextByte.ForcedEOI;
                    goto done;
                case ExprTag.NoMatch:
                    res = NextByte.Dead;
                    goto done;
                case ExprTag.ByteSet:
                {
                    var lst = e.ByteSet;
                    byte? b0 = null;
                    for (var idx = 0; idx < lst.Length; idx++)
                    {
                        var w = lst[idx];
                        if (w > 0)
                        {
                            var b = (byte)(idx * 32 + BitOperations.TrailingZeroCount(w));
                            if (b0 is { } b1)
                            {
                                res = NextByte.SomeBytes2(b1, b);
                                goto done;
                            }
                            b0 = b;
                            w &= ~(1u << (b % 32));
                            if (w > 0)
                            {
                                var b2 = (byte)(idx * 32 + BitOperations.TrailingZeroCount(w));
                                res = NextByte.SomeBytes2(b, b2);
                                goto done;
                            }
                        }
                    }
                    throw new InvalidOperationException("ByteSet should have at least two bytes set");
                }
                case ExprTag.Byte:
                    res = NextByte.ForcedByte(e.Byte);
                    goto done;
                case ExprTag.ByteConcat:
                    res = NextByte.ForcedByte(e.Bytes[0]);
                    goto done;
                case ExprTag.Or:
                case ExprTag.And:
                    fuzzy = true;
                    r = e.Args[0];
                    break;
                case ExprTag.Not:
                    res = NextByte.SomeBytes0;
                    goto done;
                case ExprTag.RemainderIs:
                    res = NextByte.SomeBytes2(exprs.Digits[0], exprs.Digits[1]);
                    goto done;
                case ExprTag.Lookahead:
                    r = e.Arg;
                    break;
                case ExprTag.Repeat:
                    if (e.RepeatMin == 0) fuzzy = true;
                    r = e.Arg;
                    break;
                case ExprTag.Concat:
                    if (exprs.IsNullable(e.Args[0])) fuzzy = true;
                    r = e.Args[0];
                    break;
                default:
                    throw new InvalidOperationException("unknown expression tag");
            }
        }
    done:
        return fuzzy ? res.MakeFuzzy() : res;
    }

    public NextByte GetNextByte(ExprSet exprs, ExprRef r)
    {
        if (_nextByteCache.TryGetValue(r, out var found)) return found;
        NextByte next;
        var e = exprs.Get(r);
        if (e.Tag == ExprTag.Or)
        {
            var args = e.Args;
            next = NextByteSimple(exprs, args[0]);
            for (var i = 1; i < args.Length; i++)
            {
                if (next.IsSomeBytes) break;
                next |= NextByteSimple(exprs, args[i]);
            }
        }
        else
        {
            next = NextByteSimple(exprs, r);
        }
        _nextByteCache[r] = next;
        return next;
    }
}
