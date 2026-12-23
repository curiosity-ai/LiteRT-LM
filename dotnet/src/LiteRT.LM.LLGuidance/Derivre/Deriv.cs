// Port of derivre-0.3.13/src/deriv.rs (DerivCache) including the ExprSet::map traversal it uses
// (derivre-0.3.13/src/ast.rs, with concat_nullable_check = true).
//
// Port note: Rust passes closures to the generic ExprSet::map; the C# port inlines that traversal here with
// reusable scratch lists so that computing a derivative does not allocate per call.

using System.Runtime.CompilerServices;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>Memoization cache for derivatives, keyed by (expression, byte).</summary>
public sealed class DerivCache
{
    public int NumDeriv;
    private Dictionary<ulong, ExprRef> _stateTable = [];

    // scratch (Rust: locals of map() and derivative())
    private List<ExprRef> _todo = new(128);
    private List<ExprRef> _mapped = new(128);
    private List<ExprRef> _orBranches = new(4);

    public DerivCache Clone()
    {
        var r = (DerivCache)MemberwiseClone();
        r._stateTable = new Dictionary<ulong, ExprRef>(_stateTable);
        r._todo = new List<ExprRef>(128);
        r._mapped = new List<ExprRef>(128);
        r._orBranches = new List<ExprRef>(4);
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong Key(ExprRef r, byte b) => ((ulong)r.AsU32 << 8) | b;

    public ExprRef Derivative(ExprSet exprs, ExprRef r, byte b)
    {
        // This kicks in for lexers with lots of keywords, that is regexps that are just concats of single bytes.
        // Most of these do not match, so this provides very significant speedup.
        var top = exprs.Get(r);
        if (top.Tag == ExprTag.Concat)
        {
            if (exprs.Get(top.Args[0]).SurelyNoMatch(b)) return ExprRef.NO_MATCH;
        }
        else if (top.SurelyNoMatch(b))
        {
            return ExprRef.NO_MATCH;
        }

        var cache = _stateTable;
        if (cache.TryGetValue(Key(r, b), out var d0)) return d0;

        var todo = _todo;
        var mapped = _mapped;
        todo.Clear();
        todo.Add(r);
        while (todo.Count > 0)
        {
            var cur = todo[^1];
            var idx = Key(cur, b);
            if (cache.ContainsKey(idx))
            {
                todo.RemoveAt(todo.Count - 1);
                continue;
            }
            var e = exprs.Get(cur);
            var isConcat = e.Tag == ExprTag.Concat;
            var isByteConcat = e.Tag == ExprTag.ByteConcat;
            var todoLen = todo.Count;
            mapped.Clear();
            if (!isByteConcat)
            {
                foreach (var a in e.ArgsAll)
                {
                    var brk = isConcat && !exprs.IsNullable(a);
                    if (cache.TryGetValue(Key(a, b), out var v)) mapped.Add(v);
                    else todo.Add(a);
                    if (brk) break;
                }
            }
            if (todo.Count != todoLen) continue; // retry children first
            todo.RemoveAt(todo.Count - 1);
            var d = Process(exprs, mapped, cur, b);
            cache[idx] = d;
        }
        return cache[Key(r, b)];
    }

    private ExprRef Process(ExprSet exprs, List<ExprRef> deriv, ExprRef r, byte b)
    {
        var e = exprs.Get(r);
        NumDeriv++;
        switch (e.Tag)
        {
            case ExprTag.EmptyString:
            case ExprTag.NoMatch:
            case ExprTag.ByteSet:
            case ExprTag.Byte:
                return e.MatchesByte(b) ? ExprRef.EMPTY_STRING : ExprRef.NO_MATCH;
            case ExprTag.ByteConcat:
            {
                var bytes = e.Bytes;
                if (bytes[0] != b) return ExprRef.NO_MATCH;
                Span<byte> copy = stackalloc byte[bytes.Length - 1];
                bytes[1..].CopyTo(copy);
                return exprs.MkByteConcat(copy, e.Arg);
            }
            case ExprTag.RemainderIs:
            {
                var divisor = e.Divisor;
                var remainder = e.Remainder;
                var scale = e.Scale;
                var fractionalPart = e.FractionalPart;
                var digitIdx = Array.IndexOf(exprs.Digits, b);
                if (digitIdx >= 0)
                {
                    if (!fractionalPart)
                    {
                        remainder = unchecked(remainder * 10);
                    }
                    else
                    {
                        if (scale == 0)
                            // Dead code? (upstream)
                            return ExprRef.NO_MATCH;
                        scale -= 1;
                    }
                    return exprs.MkRemainderIs(divisor,
                        unchecked(remainder + (uint)digitIdx * ExprSet.Pow10(scale)) % divisor, scale, fractionalPart);
                }
                if (b == exprs.DigitDot && !fractionalPart && scale > 0)
                    return exprs.MkRemainderIs(divisor, remainder, scale, true);
                return ExprRef.NO_MATCH;
            }
            case ExprTag.And:
                return exprs.MkAnd(deriv);
            case ExprTag.Or:
                return exprs.MkOr(deriv);
            case ExprTag.Not:
                return exprs.MkNot(deriv[0]);
            case ExprTag.Repeat:
            {
                if (deriv[0] == ExprRef.NO_MATCH) return ExprRef.NO_MATCH;
                var min = e.RepeatMin;
                var max = e.RepeatMax;
                var arg = e.Arg;
                max = max == uint.MaxValue ? uint.MaxValue : max == 0 ? 0 : max - 1;
                var tail = exprs.MkRepeat(arg, min == 0 ? 0 : min - 1, max);
                return exprs.MkConcat(deriv[0], tail);
            }
            case ExprTag.Concat:
            {
                var a = e.Args[0];
                var bb = e.Args[1];
                var dd0 = exprs.MkConcat(deriv[0], bb);
                if (exprs.IsNullable(a))
                {
                    var orBranches = _orBranches;
                    orBranches.Clear();
                    orBranches.Add(dd0);
                    orBranches.Add(deriv[1]);
                    return exprs.MkOr(orBranches);
                }
                return dd0;
            }
            case ExprTag.Lookahead:
                return e.Arg == ExprRef.EMPTY_STRING
                    ? ExprRef.NO_MATCH
                    : exprs.MkLookahead(deriv[0], e.LookaheadOffset + 1);
            default:
                throw new InvalidOperationException("unknown expression tag");
        }
    }

    /// <summary>Estimate the size of the regex tables in bytes.</summary>
    public int NumBytes => _stateTable.Count * 8 * IntPtr.Size;
}
