// Port of derivre-0.3.13/src/simplify.rs (the mk_* smart constructors of ExprSet, the Or-to-trie optimization,
// ConcatElement / OwnedConcatElement / ByteConcatElement, ConcatIter, ConcatByteIter, ConcatBytePointer).

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.LLGuidance.Derivre;

public sealed partial class ExprSet
{
    internal void Pay(int cost) => CostValue += (ulong)cost;

    public uint[] ByteSetFromByte(byte b)
    {
        var r = new uint[AlphabetWords];
        BytesetSet(r, b);
        return r;
    }

    public ExprRef MkByte(byte b)
    {
        Pay(1);
        return MkByteRaw(b);
    }

    public ExprRef MkByteSet(ReadOnlySpan<uint> s)
    {
        if (s.Length != AlphabetWords) throw new ArgumentException("byteset length mismatch");
        Pay(AlphabetWords);
        var numSet = 0;
        foreach (var x in s) numSet += System.Numerics.BitOperations.PopCount(x);
        if (numSet == 0) return ExprRef.NO_MATCH;
        if (numSet == 1)
        {
            for (var i = 0; i < AlphabetSize; i++)
                if (BytesetContains(s, i)) return MkByte((byte)i);
            throw new InvalidOperationException("unreachable");
        }
        return MkByteSetRaw(s);
    }

    public ExprRef MkRepeat(ExprRef e, uint min, uint max)
    {
        Pay(2);
        if (e == ExprRef.NO_MATCH) return min == 0 ? ExprRef.EMPTY_STRING : ExprRef.NO_MATCH;
        if (e == ExprRef.EMPTY_STRING) return ExprRef.EMPTY_STRING;
        if (min > max) throw new InvalidOperationException("mk_repeat: min > max");
        if (max == 0) return ExprRef.EMPTY_STRING;
        if (min == 1 && max == 1) return e;
        var eFlags = GetFlags(e);
        if (eFlags.IsNullable) min = 0;
        var flags = ExprFlags.FromNullablePositive(min == 0, eFlags.IsPositive);
        return MkRepeatRaw(flags, e, min, max);
    }

    private void FlattenTag(ExprTag expTag, List<ExprRef> args)
    {
        for (var i = 0; i < args.Count; i++)
        {
            if (GetTag(args[i]) != expTag) continue;
            // ok, we found tag, we can no longer work only with the original vector
            var theRest = args.GetRange(i, args.Count - i);
            args.RemoveRange(i, args.Count - i);
            foreach (var a in theRest)
            {
                if (GetTag(a) != expTag) args.Add(a);
                else
                    foreach (var x in GetArgs(a)) args.Add(x);
            }
            return;
        }
    }

    // Complexity of mk_X(args) is O(n log n) where n = |flatten(X, args)|

    /// <summary>Union of <paramref name="args"/> (the list is used as scratch and modified).</summary>
    public ExprRef MkOr(List<ExprRef> args)
    {
        FlattenTag(ExprTag.Or, args);
        Pay(2 * args.Count);
        args.Sort();
        var dp = 0;
        var prev = ExprRef.NO_MATCH;
        var nullable = false;
        var numBytes = 0;
        var numLookahead = 0;
        var positive = false;
        var span = CollectionsMarshal.AsSpan(args);
        for (var idx = 0; idx < span.Length; idx++)
        {
            var arg = span[idx];
            if (arg == prev || arg == ExprRef.NO_MATCH) continue;
            if (arg == ExprRef.ANY_BYTE_STRING) return ExprRef.ANY_BYTE_STRING;
            var tag = GetTag(arg);
            if (tag is ExprTag.Byte or ExprTag.ByteSet) numBytes++;
            else if (tag == ExprTag.Lookahead) numLookahead++;
            var f = GetFlags(arg);
            if (!nullable && f.IsNullable) nullable = true;
            if (!positive && f.IsPositive) positive = true;
            span[dp] = arg;
            dp++;
            prev = arg;
        }
        args.RemoveRange(dp, args.Count - dp);

        // TODO (upstream): we should probably do sth similar in And
        if (numBytes > 1)
        {
            Span<uint> byteset = stackalloc uint[AlphabetWords];
            byteset.Clear();
            Pay(args.Count);
            var w = 0;
            for (var i = 0; i < args.Count; i++)
            {
                var e = args[i];
                var n = Get(e);
                if (n.Tag == ExprTag.Byte) BytesetSet(byteset, n.Byte);
                else if (n.Tag == ExprTag.ByteSet) BytesetUnion(byteset, n.ByteSet);
                else args[w++] = e;
            }
            args.RemoveRange(w, args.Count - w);
            var node = MkByteSet(byteset);
            AddToSorted(args, node);
        }

        if (numLookahead > 1)
        {
            var lookahead = new List<(ExprRef E, ExprRef Inner, uint N)>();
            Pay(args.Count);
            var w = 0;
            for (var i = 0; i < args.Count; i++)
            {
                var e = args[i];
                var n = Get(e);
                if (n.Tag == ExprTag.Lookahead) lookahead.Add((e, n.Arg, n.LookaheadOffset));
                else args[w++] = e;
            }
            args.RemoveRange(w, args.Count - w);
            // stable sort by (inner, n), like Rust's sort_by_key
            var sorted = lookahead.Select((x, i) => (x, i)).OrderBy(t => t.x.Inner.AsU32).ThenBy(t => t.x.N)
                .ThenBy(t => t.i).Select(t => t.x).ToList();
            var prevInner = ExprRef.INVALID;
            foreach (var (l, inner, _) in sorted)
            {
                if (inner == prevInner) continue;
                prevInner = inner;
                args.Add(l);
            }
            args.Sort();
        }

        if (args.Count == 0) return ExprRef.NO_MATCH;
        if (args.Count == 1) return args[0];
        var flags = ExprFlags.FromNullablePositive(nullable, positive);
        return Optimize ? OrOptimized(flags, args) : MkNaryRaw(ExprTag.Or, flags, CollectionsMarshal.AsSpan(args));
    }

    private ExprRef OrOptimized(ExprFlags flags, List<ExprRef> args)
    {
        var args0 = args.ToArray();
        args.Sort((a, b) => CompareConcatBytes(a, b));

        ByteConcatElement? prev = null;
        var hasDouble = false;
        foreach (var c in args)
        {
            var c0 = IterConcatBytes(c).Next(this);
            if (Nullable.Equals(c0, prev))
            {
                hasDouble = true;
                break;
            }
            prev = c0;
        }
        if (!hasDouble) return MkNaryRaw(ExprTag.Or, flags, args0);
        Optimize = false;
        var ptrs = new ConcatBytePointer[args.Count];
        for (var i = 0; i < args.Count; i++) ptrs[i] = ConcatBytePointer.New(args[i]);
        var r = TrieRec(ptrs, 0);
        Optimize = true;
        return r;
    }

    // Lexicographic comparison of the ConcatByteIter sequences (Rust Iterator::cmp).
    private int CompareConcatBytes(ExprRef a, ExprRef b)
    {
        var pa = ConcatBytePointer.New(a);
        var pb = ConcatBytePointer.New(b);
        while (true)
        {
            var x = pa.Next(this);
            var y = pb.Next(this);
            if (x is null) return y is null ? 0 : -1;
            if (y is null) return 1;
            var c = x.Value.CompareTo(y.Value);
            if (c != 0) return c;
        }
    }

    public ExprRef MkPrefixTree(List<(byte[] Prefix, ExprRef Expr)> branches)
    {
        // stable by prefix (Rust sort_unstable_by on the prefix; ties keep an arbitrary order)
        branches = [.. branches.Select((x, i) => (x, i)).OrderBy(t => t.x.Prefix, ByteArrayComparer.Instance)
            .ThenBy(t => t.i).Select(t => t.x)];

        var hasDouble = false;
        int? prev = null;
        foreach (var c in branches)
        {
            // Rust compares Option<&u8>: an empty first prefix equals the initial `prev = None`.
            int? c0 = c.Prefix.Length > 0 ? c.Prefix[0] : null;
            if (c0 == prev)
            {
                hasDouble = true;
                break;
            }
            prev = c0;
        }

        var prevOpt = Optimize;
        Optimize = false;
        ExprRef r;
        if (!hasDouble)
        {
            var refs = new List<ExprRef>(branches.Count);
            foreach (var (p, e) in branches) refs.Add(MkByteConcat(p, e));
            r = MkOr(refs);
        }
        else
        {
            var ptrs = new ConcatBytePointer[branches.Count];
            for (var i = 0; i < branches.Count; i++)
                ptrs[i] = new ConcatBytePointer(branches[i].Prefix, 0, branches[i].Expr);
            r = TrieRec(ptrs, 0);
        }
        Optimize = prevOpt;
        return r;
    }

    // The idea is to optimize regexps like identifier1|identifier2|...|identifier50000 into a "trie" with shared
    // prefixes; for example: (foo|far|bar|baz) => (ba[rz]|f(oo|ar))
    private ExprRef TrieRec(Span<ConcatBytePointer> args, int depth)
    {
        if (args.Length == 1) return args[0].Snapshot(this);

        // limit recursion depth
        if (depth > 100)
        {
            var snaps = new List<ExprRef>(args.Length);
            foreach (var a in args) snaps.Add(a.Snapshot(this));
            return MkOr(snaps);
        }

        var common = new List<OwnedConcatElement>();
        var lastIdx = args.Length - 1;
        while (true)
        {
            var a0 = args[0];
            var aEnd = args[lastIdx];
            var a = args[0].Next(this);
            var b = args[lastIdx].Next(this);
            if (!Nullable.Equals(a, b))
            {
                args[0] = a0;
                args[lastIdx] = aEnd;
                break;
            }
            if (a is null) throw new InvalidOperationException("trie_rec: duplicate alternatives");
            a.Value.PushOwnedTo(common);
            for (var i = 1; i < lastIdx; i++)
            {
                var x = args[i].Next(this);
                if (!Nullable.Equals(x, b)) throw new InvalidOperationException("trie_rec: unsorted alternatives");
            }
        }
        if (!(depth == 0 || common.Count != 0)) throw new InvalidOperationException("trie_rec: no common prefix");

        var idx = 0;
        var alternatives = new List<ExprRef>();
        while (idx < args.Length)
        {
            var cur = args[idx].Peek(this);
            var next = idx + 1;
            while (next < args.Length && Nullable.Equals(args[next].Peek(this), cur)) next++;
            alternatives.Add(cur is not null ? TrieRec(args[idx..next], depth + 1) : ExprRef.EMPTY_STRING);
            idx = next;
        }

        var alts = MkOr(alternatives);
        common.Add(OwnedConcatElement.FromExpr(alts));
        return MkConcatVecOwned(common);
    }

    public ExprRef MkByteSetNot(ExprRef x)
    {
        var e = Get(x);
        Span<uint> r = stackalloc uint[AlphabetWords];
        switch (e.Tag)
        {
            case ExprTag.Byte:
                r.Fill(~0u);
                BytesetClear(r, e.Byte);
                return MkByteSet(r);
            case ExprTag.ByteSet:
            {
                var bs = e.ByteSet;
                for (var i = 0; i < r.Length; i++) r[i] = ~bs[i];
                return MkByteSet(r);
            }
            default:
                throw new InvalidOperationException("mk_byte_set_not: not a byte set");
        }
    }

    public ExprRef MkByteSetOr(ReadOnlySpan<ExprRef> args) => MkByteSetOrCore(args, false);

    public ExprRef MkByteSetNegOr(ReadOnlySpan<ExprRef> args) => MkByteSetOrCore(args, true);

    private ExprRef MkByteSetOrCore(ReadOnlySpan<ExprRef> args, bool neg)
    {
        Span<uint> byteset = stackalloc uint[AlphabetWords];
        byteset.Clear();
        foreach (var e in args)
        {
            var n = Get(e);
            if (n.Tag == ExprTag.Byte) BytesetSet(byteset, n.Byte);
            else if (n.Tag == ExprTag.ByteSet) BytesetUnion(byteset, n.ByteSet);
            else throw new InvalidOperationException("mk_byte_set_or: not a byte set");
        }
        if (neg)
        {
            for (var i = 0; i < byteset.Length; i++) byteset[i] = ~byteset[i];
            for (var idx = AlphabetSize; idx < AlphabetWords * 32; idx++) BytesetClear(byteset, idx);
        }
        return MkByteSet(byteset);
    }

    public ExprRef MkByteSetAnd(ExprRef aa, ExprRef bb)
    {
        if (aa == bb) return aa;
        var a = Get(aa);
        var b = Get(bb);
        switch (a.Tag, b.Tag)
        {
            case (ExprTag.Byte, ExprTag.Byte):
                return ExprRef.NO_MATCH;
            case (ExprTag.Byte, ExprTag.ByteSet):
                return BytesetContains(b.ByteSet, a.Byte) ? aa : ExprRef.NO_MATCH;
            case (ExprTag.ByteSet, ExprTag.Byte):
                return BytesetContains(a.ByteSet, b.Byte) ? bb : ExprRef.NO_MATCH;
            case (ExprTag.ByteSet, ExprTag.ByteSet):
            {
                Span<uint> s = stackalloc uint[AlphabetWords];
                a.ByteSet.CopyTo(s);
                BytesetIntersection(s, b.ByteSet);
                return MkByteSet(s);
            }
            default:
                throw new InvalidOperationException("mk_byte_set_and: not byte sets");
        }
    }

    public ExprRef MkByteSetSub(ExprRef aa, ExprRef bb)
    {
        var a = Get(aa);
        var b = Get(bb);
        switch (a.Tag, b.Tag)
        {
            case (ExprTag.Byte, ExprTag.Byte):
                return a.Byte == b.Byte ? ExprRef.NO_MATCH : aa;
            case (ExprTag.Byte, ExprTag.ByteSet):
                return BytesetContains(b.ByteSet, a.Byte) ? ExprRef.NO_MATCH : aa;
            case (ExprTag.ByteSet, ExprTag.Byte):
            {
                if (!BytesetContains(a.ByteSet, b.Byte)) return aa;
                Span<uint> s = stackalloc uint[AlphabetWords];
                a.ByteSet.CopyTo(s);
                BytesetClear(s, b.Byte);
                return MkByteSet(s);
            }
            case (ExprTag.ByteSet, ExprTag.ByteSet):
            {
                Span<uint> s = stackalloc uint[AlphabetWords];
                var bs = b.ByteSet;
                var asSet = a.ByteSet;
                for (var i = 0; i < s.Length; i++) s[i] = asSet[i] & ~bs[i];
                return MkByteSet(s);
            }
            default:
                throw new InvalidOperationException("mk_byte_set_sub: not byte sets");
        }
    }

    internal static uint Pow10(uint scale)
    {
        // Port note: u32::pow wraps on overflow in Rust release builds; unchecked uint math does the same.
        uint r = 1;
        for (uint i = 0; i < scale; i++) r = unchecked(r * 10);
        return r;
    }

    public ExprRef MkRemainderIs(uint divisor, uint remainder, uint scale, bool fractionalPart)
    {
        if (divisor == 0) throw new InvalidOperationException("mk_remainder_is: divisor > 0 required");
        if (remainder > divisor) throw new InvalidOperationException("mk_remainder_is: remainder <= divisor required");
        Pay(1);
        if (!fractionalPart) return MkRemainderIsRaw(divisor, remainder, scale, fractionalPart);
        if (scale == 0 && remainder == 0)
            // We're done
            return ExprRef.EMPTY_STRING;
        var scaleMultiplier = Pow10(scale);
        var remainderToGo = (divisor - remainder) % divisor;
        if (remainderToGo < scaleMultiplier)
        {
            if (scaleMultiplier <= divisor)
            {
                // If our scale has shrunken smaller than our divisor, we can force the rest of the digits
                var forcedDigits = remainderToGo.ToString().PadLeft((int)scale, '0');
                var mapped = new byte[forcedDigits.Length];
                for (var i = 0; i < mapped.Length; i++) mapped[i] = Digits[forcedDigits[i] - '0'];
                return MkByteLiteral(mapped);
            }
            return MkRemainderIsRaw(divisor, remainder, scale, fractionalPart);
        }
        return ExprRef.NO_MATCH;
    }

    // this avoids allocation when hitting the hash-cons
    internal ExprRef MkAnd2(ExprRef a, ExprRef b)
    {
        Pay(2);
        if (!(a < b)) (a, b) = (b, a);
        var nullable = IsNullable(a) && IsNullable(b);
        var flags = ExprFlags.FromNullablePositive(nullable, nullable);
        return MkNaryRaw(ExprTag.And, flags, [a, b]);
    }

    /// <summary>Intersection of <paramref name="args"/> (the list is used as scratch and modified).</summary>
    public ExprRef MkAnd(List<ExprRef> args)
    {
        FlattenTag(ExprTag.And, args);
        Pay(2 * args.Count);
        args.Sort();
        var dp = 0;
        var prev = ExprRef.ANY_BYTE_STRING;
        var hadEmpty = false;
        var nullable = true;
        var span = CollectionsMarshal.AsSpan(args);
        for (var idx = 0; idx < span.Length; idx++)
        {
            var arg = span[idx];
            if (arg == prev || arg == ExprRef.ANY_BYTE_STRING) continue;
            if (arg == ExprRef.NO_MATCH) return ExprRef.NO_MATCH;
            if (arg == ExprRef.EMPTY_STRING) hadEmpty = true;
            if (nullable && !IsNullable(arg)) nullable = false;
            span[dp] = arg;
            dp++;
            prev = arg;
        }
        args.RemoveRange(dp, args.Count - dp);

        if (args.Count == 0) return ExprRef.ANY_BYTE_STRING;
        if (args.Count == 1) return args[0];
        if (hadEmpty) return nullable ? ExprRef.EMPTY_STRING : ExprRef.NO_MATCH;
        var positive = nullable; // if all branches are nullable, then it's also positive
        var flags = ExprFlags.FromNullablePositive(nullable, positive);
        return MkNaryRaw(ExprTag.And, flags, CollectionsMarshal.AsSpan(args));
    }

    public ConcatIter IterConcat(ExprRef root) => new(this, root);

    public ConcatBytePointer IterConcatBytes(ExprRef root) => ConcatBytePointer.New(root);

    private bool IsConcat(ExprRef e)
    {
        var tag = GetTag(e);
        return tag is ExprTag.Concat or ExprTag.ByteConcat;
    }

    public ExprRef MkConcatVec(ReadOnlySpan<ExprRef> args)
    {
        var expandedArgs = new List<OwnedConcatElement>(args.Length);
        for (var idx = 0; idx < args.Length; idx++)
        {
            var arg = args[idx];
            if (idx == args.Length - 1)
            {
                if (arg == ExprRef.NO_MATCH) return ExprRef.NO_MATCH;
                if (arg != ExprRef.EMPTY_STRING) expandedArgs.Add(OwnedConcatElement.FromExpr(arg));
            }
            else
            {
                // flatten everything except for the last element
                var it = IterConcat(arg);
                while (it.MoveNext())
                    if (!it.Current.PushOwnedTo(expandedArgs)) return ExprRef.NO_MATCH;
            }
        }
        return MkConcatVecOwned(expandedArgs);
    }

    /// <summary>Port of <c>_mk_concat_vec</c>.</summary>
    internal ExprRef MkConcatVecOwned(List<OwnedConcatElement> args)
    {
        var len = args.Count;
        if (len == 0) return ExprRef.EMPTY_STRING;
        var last = args[len - 1];
        var r = last.IsBytes ? MkByteLiteral(CollectionsMarshal.AsSpan(last.Bytes)) : last.Expr;
        for (var i = len - 2; i >= 0; i--)
        {
            var arg = args[i];
            r = arg.IsBytes ? MkByteConcat(CollectionsMarshal.AsSpan(arg.Bytes), r) : MkConcat(arg.Expr, r);
        }
        return r;
    }

    public ExprRef MkConcat(ExprRef a, ExprRef b)
    {
        Pay(2);
        if (a == ExprRef.EMPTY_STRING) return b;
        if (b == ExprRef.EMPTY_STRING) return a;
        if (a == ExprRef.NO_MATCH || b == ExprRef.NO_MATCH) return ExprRef.NO_MATCH;

        if (IsConcat(a))
        {
            var expandedArgs = new List<OwnedConcatElement>();
            var it = IterConcat(a);
            while (it.MoveNext())
                if (!it.Current.PushOwnedTo(expandedArgs)) return ExprRef.NO_MATCH;
            expandedArgs.Add(OwnedConcatElement.FromExpr(b));
            return MkConcatVecOwned(expandedArgs);
        }

        var fa = GetFlags(a);
        var fb = GetFlags(b);
        var nullable = fa.IsNullable && fb.IsNullable;
        var positive = fa.IsPositive && fb.IsPositive;
        var flags = ExprFlags.FromNullablePositive(nullable, positive);
        return MkConcatRaw(flags, a, b);
    }

    public ExprRef MkByteConcat(ReadOnlySpan<byte> s, ExprRef tail)
    {
        if (s.Length == 0) return tail;
        if (s.Length == 1 && tail == ExprRef.EMPTY_STRING) return MkByte(s[0]);
        Pay(2 + s.Length / ExprRef.MAX_BYTE_CONCAT);
        var flags = ExprFlags.FromNullablePositive(false, IsPositive(tail));
        while (true)
        {
            if (s.Length <= ExprRef.MAX_BYTE_CONCAT) return MkByteConcatRaw(flags, s, tail);
            var idx = s.Length - ExprRef.MAX_BYTE_CONCAT;
            tail = MkByteConcatRaw(flags, s[idx..], tail);
            s = s[..idx];
        }
    }

    public ExprRef MkByteLiteral(ReadOnlySpan<byte> s) => MkByteConcat(s, ExprRef.EMPTY_STRING);

    public ExprRef MkLiteral(string s) => MkByteLiteral(System.Text.Encoding.UTF8.GetBytes(s));

    public ExprRef MkNot(ExprRef e)
    {
        Pay(2);
        if (e == ExprRef.EMPTY_STRING) return ExprRef.NON_EMPTY_BYTE_STRING;
        if (e == ExprRef.NON_EMPTY_BYTE_STRING) return ExprRef.EMPTY_STRING;
        if (e == ExprRef.ANY_BYTE_STRING) return ExprRef.NO_MATCH;
        if (e == ExprRef.NO_MATCH) return ExprRef.ANY_BYTE_STRING;
        var n = Get(e);
        if (n.Tag == ExprTag.Not) return n.Arg;
        var nullablePositive = !n.Nullable;
        var flags = ExprFlags.FromNullablePositive(nullablePositive, nullablePositive);
        return MkNotRaw(flags, e);
    }

    public ExprRef MkLookahead(ExprRef e, uint offset)
    {
        Pay(2);
        if (e == ExprRef.NO_MATCH) return ExprRef.NO_MATCH;
        var flags = GetFlags(e);
        if (flags.IsNullable) e = ExprRef.EMPTY_STRING;
        return MkLookaheadRaw(flags, e, offset);
    }

    private static void AddToSorted(List<ExprRef> args, ExprRef e)
    {
        var idx = args.BinarySearch(e);
        if (idx >= 0) throw new InvalidOperationException("add_to_sorted: element already present");
        args.Insert(~idx, e);
    }
}

/// <summary>An element of a concatenation: an expression or a run of literal bytes (Rust <c>ConcatElement</c>).</summary>
public readonly ref struct ConcatElement
{
    public bool IsBytes { get; }
    public ExprRef Expr { get; }
    public ReadOnlySpan<byte> Bytes { get; }

    private ConcatElement(bool isBytes, ExprRef expr, ReadOnlySpan<byte> bytes)
    {
        IsBytes = isBytes;
        Expr = expr;
        Bytes = bytes;
    }

    public static ConcatElement FromExpr(ExprRef e) => new(false, e, default);

    public static ConcatElement FromBytes(ReadOnlySpan<byte> b) => new(true, default, b);

    public bool PushOwnedTo(List<OwnedConcatElement> outp)
    {
        if (IsBytes)
        {
            if (outp.Count > 0 && outp[^1].IsBytes) outp[^1].Bytes!.AddRange(Bytes);
            else outp.Add(OwnedConcatElement.FromBytes(Bytes));
            return true;
        }
        if (Expr == ExprRef.NO_MATCH) return false;
        if (Expr != ExprRef.EMPTY_STRING) outp.Add(OwnedConcatElement.FromExpr(Expr));
        return true;
    }
}

/// <summary>Rust <c>OwnedConcatElement</c>: Expr(ExprRef) or Bytes(Vec&lt;u8&gt;).</summary>
public sealed class OwnedConcatElement
{
    public ExprRef Expr { get; private init; }
    public List<byte>? Bytes { get; private init; }
    public bool IsBytes => Bytes is not null;

    public static OwnedConcatElement FromExpr(ExprRef e) => new() { Expr = e };

    public static OwnedConcatElement FromBytes(ReadOnlySpan<byte> b)
    {
        var l = new List<byte>(b.Length);
        l.AddRange(b);
        return new OwnedConcatElement { Bytes = l };
    }
}

/// <summary>Rust <c>ByteConcatElement</c>: Byte(u8) or Expr(ExprRef); Byte orders before Expr.</summary>
public readonly struct ByteConcatElement : IEquatable<ByteConcatElement>, IComparable<ByteConcatElement>
{
    public bool IsExpr { get; }
    private readonly uint _value;

    private ByteConcatElement(bool isExpr, uint value)
    {
        IsExpr = isExpr;
        _value = value;
    }

    public static ByteConcatElement FromByte(byte b) => new(false, b);

    public static ByteConcatElement FromExpr(ExprRef e) => new(true, e.AsU32);

    public byte Byte => (byte)_value;
    public ExprRef Expr => new(_value);

    public void PushOwnedTo(List<OwnedConcatElement> outp)
    {
        if (!IsExpr)
        {
            if (outp.Count > 0 && outp[^1].IsBytes) outp[^1].Bytes!.Add(Byte);
            else outp.Add(OwnedConcatElement.FromBytes([Byte]));
            return;
        }
        if (Expr == ExprRef.NO_MATCH) throw new InvalidOperationException("ByteConcatElement: NO_MATCH");
        if (Expr != ExprRef.EMPTY_STRING) outp.Add(OwnedConcatElement.FromExpr(Expr));
    }

    public bool Equals(ByteConcatElement other) => IsExpr == other.IsExpr && _value == other._value;
    public override bool Equals(object? obj) => obj is ByteConcatElement o && Equals(o);
    public override int GetHashCode() => HashCode.Combine(IsExpr, _value);

    public int CompareTo(ByteConcatElement other)
    {
        if (IsExpr != other.IsExpr) return IsExpr ? 1 : -1;
        return _value.CompareTo(other._value);
    }
}

/// <summary>Iterates the elements of a (byte) concatenation chain (Rust <c>ConcatIter</c>).</summary>
public ref struct ConcatIter
{
    private readonly ExprSet _exprs;
    internal ExprRef? CurrentRef;
    private ConcatElement _current;

    internal ConcatIter(ExprSet exprs, ExprRef root)
    {
        _exprs = exprs;
        CurrentRef = root;
        _current = default;
    }

    public readonly ConcatElement Current => _current;

    public bool MoveNext()
    {
        if (CurrentRef is not { } curr) return false;
        var expr = _exprs.Get(curr);
        switch (expr.Tag)
        {
            case ExprTag.Concat:
            {
                var l = expr.Args[0];
                CurrentRef = expr.Args[1];
                _current = _exprs.TryGetBytes(l, out var bytes) ? ConcatElement.FromBytes(bytes) : ConcatElement.FromExpr(l);
                return true;
            }
            case ExprTag.ByteConcat:
                CurrentRef = expr.Arg;
                _current = ConcatElement.FromBytes(expr.Bytes);
                return true;
            default:
            {
                CurrentRef = null;
                _current = _exprs.TryGetBytes(curr, out var bytes)
                    ? ConcatElement.FromBytes(bytes)
                    : ConcatElement.FromExpr(curr);
                return true;
            }
        }
    }
}

/// <summary>
/// A cursor over a concatenation that yields single bytes of literal runs (Rust <c>ConcatBytePointer</c>; also
/// serves as <c>ConcatByteIter</c> via <see cref="Next"/>).
/// </summary>
public struct ConcatBytePointer
{
    private int _pendingPtr;
    private byte[] _pending;
    private ExprRef? _current;

    internal ConcatBytePointer(byte[] pending, int pendingPtr, ExprRef? current)
    {
        _pending = pending;
        _pendingPtr = pendingPtr;
        _current = current;
    }

    public static ConcatBytePointer New(ExprRef curr) => new([], 0, curr);

    public readonly ByteConcatElement? Peek(ExprSet exprset)
    {
        var copy = this;
        return copy.Next(exprset);
    }

    public ByteConcatElement? Next(ExprSet exprset)
    {
        if (_pendingPtr < _pending.Length)
        {
            var b = _pending[_pendingPtr];
            _pendingPtr++;
            return ByteConcatElement.FromByte(b);
        }

        if (_current is not { } curr) return null;
        var it = exprset.IterConcat(curr);
        var has = it.MoveNext();
        _current = it.CurrentRef;
        if (!has) return null;
        var tmp = it.Current;
        if (tmp.IsBytes)
        {
            var b0 = tmp.Bytes[0];
            _pending = tmp.Bytes[1..].ToArray();
            _pendingPtr = 0;
            return ByteConcatElement.FromByte(b0);
        }
        return ByteConcatElement.FromExpr(tmp.Expr);
    }

    public readonly ExprRef Snapshot(ExprSet exprset)
    {
        var tail = _current ?? ExprRef.EMPTY_STRING;
        if (_pendingPtr >= _pending.Length) return tail;
        return exprset.MkByteConcat(_pending.AsSpan(_pendingPtr), tail);
    }
}

internal sealed class ByteArrayComparer : IComparer<byte[]>
{
    public static readonly ByteArrayComparer Instance = new();

    public int Compare(byte[]? x, byte[]? y) => x.AsSpan().SequenceCompareTo(y);
}
