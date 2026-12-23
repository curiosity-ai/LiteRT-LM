// Port of derivre-0.3.13/src/ast.rs (ExprRef, Expr, ExprFlags, ExprTag, byteset helpers, ExprSet core, NextByte).
//
// Port note: Rust's `Expr<'a>` is an enum borrowing slices of the hash-consed storage. The C# port exposes it as a
// `ref struct Expr` view over the stored u32 slice (tag + flags in word 0) with per-variant accessors; matching
// on `Expr::X(..)` becomes `switch (e.Tag)`. Spans stay valid after later insertions (storage only grows).

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>An opaque handle to an expression node inside an <see cref="ExprSet"/>.</summary>
[StructLayout(LayoutKind.Sequential)]
public readonly struct ExprRef : IEquatable<ExprRef>, IComparable<ExprRef>
{
    private readonly uint _id;

    public ExprRef(uint id) => _id = id;

    public static readonly ExprRef INVALID = new(0);
    public static readonly ExprRef EMPTY_STRING = new(1);
    public static readonly ExprRef NO_MATCH = new(2);
    // the ones below can match invalid UTF8
    public static readonly ExprRef ANY_BYTE = new(3);
    public static readonly ExprRef ANY_BYTE_STRING = new(4);
    public static readonly ExprRef NON_EMPTY_BYTE_STRING = new(5);

    public const int MAX_BYTE_CONCAT = 32 - 1;

    public static ExprRef New(uint id) => new(id);

    public bool IsValid => _id != 0;
    public int AsUsize => (int)_id;
    public uint AsU32 => _id;

    public bool Equals(ExprRef other) => _id == other._id;
    public override bool Equals(object? obj) => obj is ExprRef o && o._id == _id;
    public override int GetHashCode() => (int)_id;
    public int CompareTo(ExprRef other) => _id.CompareTo(other._id);
    public static bool operator ==(ExprRef a, ExprRef b) => a._id == b._id;
    public static bool operator !=(ExprRef a, ExprRef b) => a._id != b._id;
    public static bool operator <(ExprRef a, ExprRef b) => a._id < b._id;
    public static bool operator >(ExprRef a, ExprRef b) => a._id > b._id;
    public override string ToString() => $"ExprRef({_id})";
}

public readonly struct ExprFlags
{
    internal readonly uint Bits;

    internal ExprFlags(uint bits) => Bits = bits;

    public static readonly ExprFlags NULLABLE = new(1 << 8);
    public static readonly ExprFlags POSITIVE = new(1 << 9);
    public static readonly ExprFlags ZERO = new(0);
    public static readonly ExprFlags POSITIVE_NULLABLE = new((1 << 9) | (1 << 8));

    public bool IsNullable => (Bits & NULLABLE.Bits) != 0;
    public bool IsPositive => (Bits & POSITIVE.Bits) != 0;

    public static ExprFlags FromNullablePositive(bool nullable, bool positive) =>
        // anything nullable is also positive
        nullable ? POSITIVE_NULLABLE : positive ? POSITIVE : ZERO;

    internal uint Encode(ExprTag tag) => Bits | (uint)tag;
}

public enum ExprTag : byte
{
    EmptyString = 1,
    NoMatch,
    Byte,
    ByteSet,
    ByteConcat,
    RemainderIs,
    Lookahead,
    Not,
    Repeat,
    Concat,
    Or,
    And,
}

/// <summary>
/// A view of one expression node (Rust <c>Expr&lt;'a&gt;</c>). Use <see cref="Tag"/> and the accessors of the
/// corresponding variant.
/// </summary>
public readonly ref struct Expr
{
    private readonly ReadOnlySpan<uint> _s;

    internal Expr(ReadOnlySpan<uint> s) => _s = s;

    public ExprTag Tag
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (ExprTag)(_s[0] & 0xff);
    }

    public ExprFlags Flags => new(_s[0] & ~0xffu);

    /// <summary>Byte(b)</summary>
    public byte Byte => (byte)_s[1];

    /// <summary>ByteSet(words)</summary>
    public ReadOnlySpan<uint> ByteSet => _s[1..];

    /// <summary>The single argument of Lookahead / Not / Repeat, or the tail of ByteConcat.</summary>
    public ExprRef Arg => new(_s[1]);

    /// <summary>Lookahead(_, e, offset)</summary>
    public uint LookaheadOffset => _s[2];

    /// <summary>Repeat(_, e, min, max)</summary>
    public uint RepeatMin => _s[2];

    public uint RepeatMax => _s[3];

    /// <summary>The arguments of Concat ([a, b]), Or and And.</summary>
    public ReadOnlySpan<ExprRef> Args => MemoryMarshal.Cast<uint, ExprRef>(_s[1..]);

    /// <summary>ByteConcat(_, bytes, tail): the bytes.</summary>
    public ReadOnlySpan<byte> Bytes
    {
        get
        {
            var bytes0 = MemoryMarshal.AsBytes(_s[2..]);
            return bytes0.Slice(1, bytes0[0]);
        }
    }

    /// <summary>RemainderIs { divisor, remainder, scale, fractional_part }</summary>
    public uint Divisor => _s[1];

    public uint Remainder => _s[2];
    public uint Scale => _s[3];
    public bool FractionalPart => _s[4] != 0;

    public bool SurelyNoMatch(byte b) => Tag switch
    {
        ExprTag.EmptyString => true,
        ExprTag.NoMatch => true,
        ExprTag.Byte => b != Byte,
        ExprTag.ByteSet => !ExprSet.BytesetContains(ByteSet, b),
        ExprTag.ByteConcat => Bytes[0] != b,
        _ => false,
    };

    public bool MatchesByte(byte b) => Tag switch
    {
        ExprTag.EmptyString => false,
        ExprTag.NoMatch => false,
        ExprTag.Byte => b == Byte,
        ExprTag.ByteSet => ExprSet.BytesetContains(ByteSet, b),
        ExprTag.ByteConcat => Bytes[0] == b,
        _ => throw new InvalidOperationException("not a simple expression"),
    };

    /// <summary>The sub-expressions (Rust <c>Expr::args()</c>).</summary>
    public ReadOnlySpan<ExprRef> ArgsAll => Tag switch
    {
        ExprTag.Concat or ExprTag.Or or ExprTag.And => Args,
        ExprTag.Lookahead or ExprTag.Not or ExprTag.Repeat or ExprTag.ByteConcat => MemoryMarshal.Cast<uint, ExprRef>(_s.Slice(1, 1)),
        _ => [],
    };

    public bool Nullable => Flags.IsNullable;
}

/// <summary>
/// Describes the "next byte" information for an expression or DFA state (Rust <c>NextByte</c>).
/// </summary>
public readonly struct NextByte : IEquatable<NextByte>
{
    public enum KindT : byte
    {
        /// <summary>Transition via any other byte, or EOI leads to a dead state.</summary>
        ForcedByte,
        /// <summary>Transition via any byte leads to a dead state but EOI is possible.</summary>
        ForcedEOI,
        /// <summary>Transition via some bytes *may be* possible; the bytes are possible examples.</summary>
        SomeBytes0,
        SomeBytes1,
        SomeBytes2,
        /// <summary>The current state is dead (should be only true for NO_MATCH).</summary>
        Dead,
    }

    public KindT Kind { get; }
    public byte B0 { get; }
    public byte B1 { get; }

    private NextByte(KindT kind, byte b0 = 0, byte b1 = 0)
    {
        Kind = kind;
        B0 = b0;
        B1 = b1;
    }

    public static NextByte ForcedByte(byte b) => new(KindT.ForcedByte, b);
    public static readonly NextByte ForcedEOI = new(KindT.ForcedEOI);
    public static readonly NextByte SomeBytes0 = new(KindT.SomeBytes0);
    public static NextByte SomeBytes1(byte b) => new(KindT.SomeBytes1, b);
    public static NextByte SomeBytes2(byte a, byte b) => new(KindT.SomeBytes2, a, b);
    public static readonly NextByte Dead = new(KindT.Dead);

    public int SomeBytesLen => Kind switch
    {
        KindT.ForcedByte or KindT.SomeBytes1 => 1,
        KindT.SomeBytes2 => 2,
        _ => 0,
    };

    /// <summary>The example bytes (Rust <c>some_bytes()</c>).</summary>
    public byte[] SomeBytes() => Kind switch
    {
        KindT.ForcedByte or KindT.SomeBytes1 => [B0],
        KindT.SomeBytes2 => [B0, B1],
        _ => [],
    };

    public bool IsSomeBytes => Kind is KindT.SomeBytes0 or KindT.SomeBytes1 or KindT.SomeBytes2;

    public static NextByte SomeBytesFromSlice(ReadOnlySpan<byte> s) => s.Length switch
    {
        0 => SomeBytes0,
        1 => SomeBytes1(s[0]),
        _ => SomeBytes2(s[0], s[1]),
    };

    public NextByte MakeFuzzy() => Kind switch
    {
        KindT.ForcedByte => SomeBytes1(B0),
        KindT.ForcedEOI => SomeBytes0,
        _ => this,
    };

    public static NextByte operator |(NextByte self, NextByte other)
    {
        if (self.Kind == KindT.Dead) return other;
        if (other.Kind == KindT.Dead) return self;
        if (self.Kind == KindT.ForcedByte && other.Kind == KindT.ForcedByte)
            return self.B0 == other.B0 ? self : SomeBytes2(self.B0, other.B0);
        if (self.Kind == KindT.ForcedEOI && other.Kind == KindT.ForcedEOI) return self;
        var a = self.SomeBytes();
        var b = other.SomeBytes();
        if (a.Length == 0 || b.Length > 1) return SomeBytesFromSlice(b);
        if (b.Length == 0 || a.Length > 1) return SomeBytesFromSlice(a);
        return a[0] == b[0] ? SomeBytes1(a[0]) : SomeBytes2(a[0], b[0]);
    }

    public bool Equals(NextByte other) => Kind == other.Kind && B0 == other.B0 && B1 == other.B1;
    public override bool Equals(object? obj) => obj is NextByte n && Equals(n);
    public override int GetHashCode() => HashCode.Combine(Kind, B0, B1);
    public static bool operator ==(NextByte a, NextByte b) => a.Equals(b);
    public static bool operator !=(NextByte a, NextByte b) => !a.Equals(b);

    private static string C(byte b) => RustFmt.DebugChar(b);

    public override string ToString() => Kind switch
    {
        KindT.ForcedByte => $"ForcedByte({C(B0)})",
        KindT.ForcedEOI => "ForcedEOI",
        KindT.SomeBytes0 => "SomeBytes0",
        KindT.SomeBytes1 => $"SomeBytes1({C(B0)})",
        KindT.SomeBytes2 => $"SomeBytes2({C(B0)}, {C(B1)})",
        _ => "Dead",
    };
}

/// <summary>
/// The core expression storage: a hash-consed AST arena (Rust <c>ExprSet</c>). Structurally identical
/// sub-expressions share the same <see cref="ExprRef"/>.
/// </summary>
public sealed partial class ExprSet
{
    private VecHashCons _exprs;
    private List<(uint Weight, uint Flags)> _exprWeight;
    internal int AlphabetSize;
    internal int AlphabetWords;
    internal byte[] Digits;
    internal byte DigitDot;
    internal ulong CostValue;
    private PrettyPrinter _pp;
    internal bool Optimize;
    internal Dictionary<string, ExprRef> UnicodeCache;
    internal ExprRef AnyUnicodeStar;
    internal ExprRef AnyUnicode;
    internal ExprRef AnyUnicodeNonNl;

    private const uint ATTR_HAS_REPEAT = 1;

    public ExprSet(int alphabetSize)
    {
        _exprs = new VecHashCons();
        _exprWeight = [];
        AlphabetSize = alphabetSize;
        AlphabetWords = (alphabetSize + 31) / 32;
        Digits = "0123456789"u8.ToArray();
        DigitDot = (byte)'.';
        CostValue = 0;
        _pp = PrettyPrinter.NewSimple(alphabetSize);
        Optimize = true;
        UnicodeCache = [];
        AnyUnicode = ExprRef.INVALID;
        AnyUnicodeNonNl = ExprRef.INVALID;
        AnyUnicodeStar = ExprRef.INVALID;

        var id = _exprs.Insert([]);
        if (id != 0) throw new InvalidOperationException("ExprSet: id 0");
        Check(MkEmptyStringRaw(), ExprRef.EMPTY_STRING);
        Check(MkNoMatchRaw(), ExprRef.NO_MATCH);
        var all = new uint[AlphabetWords];
        Array.Fill(all, 0xffffffffu);
        Check(MkByteSetRaw(all), ExprRef.ANY_BYTE);
        Check(MkRepeat(ExprRef.ANY_BYTE, 0, uint.MaxValue), ExprRef.ANY_BYTE_STRING);
        Check(MkRepeat(ExprRef.ANY_BYTE, 1, uint.MaxValue), ExprRef.NON_EMPTY_BYTE_STRING);

        static void Check(ExprRef x, ExprRef y)
        {
            if (x != y) throw new InvalidOperationException($"id: {x}, expected: {y}");
        }
    }

    public ExprSet Clone()
    {
        var r = (ExprSet)MemberwiseClone();
        r._exprs = _exprs.Clone();
        r._exprWeight = [.. _exprWeight];
        r.Digits = (byte[])Digits.Clone();
        r.UnicodeCache = new Dictionary<string, ExprRef>(UnicodeCache);
        return r;
    }

    /// <summary>
    /// If this returns true, the regex will match only strings starting with <paramref name="bytes"/>. If false,
    /// it's possible (but not sure) it will match something else.
    /// </summary>
    public bool HasSimplyForcedBytes(ExprRef e, ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length == 0) return true;
        var tmp = new List<OwnedConcatElement>();
        var it = IterConcat(e);
        while (it.MoveNext())
        {
            it.Current.PushOwnedTo(tmp);
            if (tmp.Count > 1) break;
        }
        return tmp.Count > 0 && tmp[0].IsBytes && CollectionsMarshal.AsSpan(tmp[0].Bytes).StartsWith(bytes);
    }

    public void SetPp(PrettyPrinter pp) => _pp = pp;

    public PrettyPrinter Pp => _pp;

    public ulong Cost => CostValue;

    internal void DisableOptimizations() => Optimize = false;

    public string ExprToStringMaxLen(ExprRef id, int maxLen) => _pp.ExprToString(this, id, maxLen);

    public string ExprToString(ExprRef id) => ExprToStringMaxLen(id, 1024);

    public string ExprToStringWithInfo(ExprRef id) => ExprToString(id) + _pp.AlphabetInfo();

    public int Len => _exprs.Len;

    public bool IsEmpty => _exprs.IsEmpty;

    public int NumBytes => _exprs.NumBytes;

    private void ComputeWeight(ExprRef e0)
    {
        var todo = new List<ExprRef> { e0 };
        var mapped = new List<(uint, uint)>(32);
        while (todo.Count > 0)
        {
            var e = todo[^1];
            todo.RemoveAt(todo.Count - 1);
            if (GetCachedAttrs(e).Weight != 0) continue;
            mapped.Clear();
            var needsMoreWork = false;
            uint flags = 0;
            foreach (var c in GetArgs(e))
            {
                var w = GetCachedAttrs(c);
                flags |= w.Flags;
                if (w.Weight == 0)
                {
                    if (!needsMoreWork)
                    {
                        todo.Add(e);
                        needsMoreWork = true;
                    }
                    todo.Add(c);
                }
                else
                {
                    mapped.Add(w);
                }
            }
            if (needsMoreWork) continue;

            var ex = Get(e);
            uint wt;
            switch (ex.Tag)
            {
                case ExprTag.EmptyString:
                case ExprTag.NoMatch:
                case ExprTag.Byte:
                    wt = 1;
                    break;
                case ExprTag.ByteSet:
                    wt = 2;
                    break;
                case ExprTag.RemainderIs:
                    wt = 100;
                    break;
                case ExprTag.Lookahead:
                    wt = mapped[0].Item1 + 1;
                    break;
                case ExprTag.Not:
                    wt = mapped[0].Item1 + 50;
                    break;
                case ExprTag.Repeat:
                {
                    var min = ex.RepeatMin;
                    var max = ex.RepeatMax;
                    if (max >= 2) flags |= ATTR_HAS_REPEAT;
                    wt = mapped[0].Item1 + Math.Min(min, 10) + Math.Min(max, 10);
                    break;
                }
                case ExprTag.Concat:
                    wt = mapped[0].Item1 + mapped[1].Item1 + 1;
                    break;
                case ExprTag.Or:
                    wt = 0;
                    foreach (var m in mapped) wt += m.Item1;
                    break;
                case ExprTag.And:
                    wt = 20;
                    foreach (var m in mapped) wt += m.Item1;
                    break;
                default: // ByteConcat
                    wt = (uint)ex.Bytes.Length + mapped[0].Item1;
                    break;
            }

            // if we hit a very large size (likely due to DAG-like structure of the regex),
            // switch to a mode where we compute depth of the regex tree, not size
            const uint off = 1_000_000;
            if (wt >= off)
            {
                uint alt = wt;
                switch (ex.Tag)
                {
                    case ExprTag.Concat:
                        alt = Math.Max(mapped[0].Item1, mapped[1].Item1) + 1;
                        break;
                    case ExprTag.Or:
                        alt = 0;
                        foreach (var m in mapped) alt = Math.Max(alt, m.Item1);
                        alt += 5;
                        break;
                    case ExprTag.And:
                        alt = 0;
                        foreach (var m in mapped) alt = Math.Max(alt, m.Item1);
                        alt += 20;
                        break;
                }
                wt = Math.Max(off, alt);
            }

            var idx = e.AsUsize;
            while (idx >= _exprWeight.Count)
                for (var k = 0; k < 100; k++) _exprWeight.Add((0, 0));
            _exprWeight[idx] = (wt, flags);
        }
    }

    // When called outside ctor, one should also call Pay()
    private ExprRef FinishMk() => new(_exprs.FinishInsert());

    internal ExprRef MkEmptyStringRaw()
    {
        _exprs.StartInsert();
        _exprs.PushU32(ExprFlags.POSITIVE_NULLABLE.Encode(ExprTag.EmptyString));
        return FinishMk();
    }

    internal ExprRef MkNoMatchRaw()
    {
        _exprs.StartInsert();
        _exprs.PushU32(ExprFlags.ZERO.Encode(ExprTag.NoMatch));
        return FinishMk();
    }

    internal ExprRef MkByteRaw(byte b)
    {
        _exprs.StartInsert();
        // stored as LE so get_bytes() can read it as a byte
        _exprs.PushSlice([ExprFlags.POSITIVE.Encode(ExprTag.Byte), b]);
        return FinishMk();
    }

    internal ExprRef MkByteSetRaw(ReadOnlySpan<uint> s)
    {
        _exprs.StartInsert();
        _exprs.PushU32(ExprFlags.POSITIVE.Encode(ExprTag.ByteSet));
        _exprs.PushSlice(s);
        return FinishMk();
    }

    internal ExprRef MkRemainderIsRaw(uint divisor, uint remainder, uint scale, bool fractionalPart)
    {
        var flags = remainder == 0 ? ExprFlags.POSITIVE_NULLABLE : ExprFlags.POSITIVE;
        _exprs.StartInsert();
        _exprs.PushSlice([flags.Encode(ExprTag.RemainderIs), divisor, remainder, scale, fractionalPart ? 1u : 0u]);
        return FinishMk();
    }

    internal ExprRef MkLookaheadRaw(ExprFlags flags, ExprRef e, uint n)
    {
        _exprs.StartInsert();
        _exprs.PushSlice([flags.Encode(ExprTag.Lookahead), e.AsU32, n]);
        return FinishMk();
    }

    internal ExprRef MkNotRaw(ExprFlags flags, ExprRef e)
    {
        _exprs.StartInsert();
        _exprs.PushSlice([flags.Encode(ExprTag.Not), e.AsU32]);
        return FinishMk();
    }

    internal ExprRef MkRepeatRaw(ExprFlags flags, ExprRef e, uint a, uint b)
    {
        _exprs.StartInsert();
        _exprs.PushSlice([flags.Encode(ExprTag.Repeat), e.AsU32, a, b]);
        return FinishMk();
    }

    internal ExprRef MkConcatRaw(ExprFlags flags, ExprRef a, ExprRef b)
    {
        _exprs.StartInsert();
        _exprs.PushSlice([flags.Encode(ExprTag.Concat), a.AsU32, b.AsU32]);
        return FinishMk();
    }

    internal ExprRef MkNaryRaw(ExprTag tag, ExprFlags flags, ReadOnlySpan<ExprRef> es)
    {
        _exprs.StartInsert();
        _exprs.PushU32(flags.Encode(tag));
        _exprs.PushSlice(MemoryMarshal.Cast<ExprRef, uint>(es));
        return FinishMk();
    }

    internal ExprRef MkByteConcatRaw(ExprFlags flags, ReadOnlySpan<byte> bytes, ExprRef tail)
    {
        if (bytes.Length > ExprRef.MAX_BYTE_CONCAT) throw new InvalidOperationException("ByteConcat too long");
        Span<uint> buf32 = stackalloc uint[2 + (ExprRef.MAX_BYTE_CONCAT + 1 + 3) / 4];
        buf32.Clear();
        buf32[0] = flags.Encode(ExprTag.ByteConcat);
        buf32[1] = tail.AsU32;
        var buf = MemoryMarshal.AsBytes(buf32[2..]);
        buf[0] = (byte)bytes.Length;
        bytes.CopyTo(buf[1..]);
        var finalLen = 3 + bytes.Length / 4;
        _exprs.StartInsert();
        _exprs.PushSlice(buf32[..finalLen]);
        return FinishMk();
    }

    private (uint Weight, uint Flags) GetCachedAttrs(ExprRef id)
    {
        var i = id.AsUsize;
        return i < _exprWeight.Count ? _exprWeight[i] : (0, 0);
    }

    private (uint Weight, uint Flags) GetAttrs(ExprRef id)
    {
        var r = GetCachedAttrs(id);
        if (r.Weight == 0)
        {
            ComputeWeight(id);
            r = GetCachedAttrs(id);
        }
        return r;
    }

    public uint GetWeight(ExprRef id) => GetAttrs(id).Weight;

    private uint GetAttrFlags(ExprRef id) => GetAttrs(id).Flags;

    public bool AttrHasRepeat(ExprRef id) => (GetAttrFlags(id) & ATTR_HAS_REPEAT) != 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Expr Get(ExprRef id) => new(_exprs.Get(id.AsU32));

    public void Reserve(int size) => _exprs.Reserve(size);

    /// <summary>The literal bytes of a Byte or ByteConcat expression, else empty with false.</summary>
    internal bool TryGetBytes(ExprRef id, out ReadOnlySpan<byte> bytes)
    {
        var slice = _exprs.Get(id.AsU32);
        switch ((ExprTag)(slice[0] & 0xff))
        {
            case ExprTag.Byte:
                bytes = MemoryMarshal.AsBytes(slice.Slice(1, 1))[..1];
                return true;
            case ExprTag.ByteConcat:
                bytes = new Expr(slice).Bytes;
                return true;
            default:
                bytes = default;
                return false;
        }
    }

    public bool IsValid(ExprRef id) => id.IsValid && _exprs.IsValid(id.AsU32);

    private int? LookaheadLenInner(ExprRef e)
    {
        var x = Get(e);
        if (x.Tag == ExprTag.Lookahead && x.Arg == ExprRef.EMPTY_STRING) return (int)x.LookaheadOffset;
        return null;
    }

    public int? LookaheadLen(ExprRef e)
    {
        var x = Get(e);
        if (x.Tag == ExprTag.Or)
        {
            int? min = null;
            foreach (var arg in x.Args)
                if (LookaheadLenInner(arg) is { } l && (min is null || l < min)) min = l;
            return min;
        }
        return LookaheadLenInner(e);
    }

    private int PossibleLookaheadLenInner(ExprRef e)
    {
        var x = Get(e);
        return x.Tag == ExprTag.Lookahead ? (int)x.LookaheadOffset : 0;
    }

    public int PossibleLookaheadLen(ExprRef e)
    {
        var x = Get(e);
        if (x.Tag == ExprTag.Or)
        {
            var max = 0;
            foreach (var arg in x.Args) max = Math.Max(max, PossibleLookaheadLenInner(arg));
            return max;
        }
        return PossibleLookaheadLenInner(e);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ExprFlags GetFlags(ExprRef id)
    {
        if (!id.IsValid) throw new InvalidOperationException("invalid ExprRef");
        return new ExprFlags(_exprs.Get(id.AsU32)[0] & ~0xffu);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ExprTag GetTag(ExprRef id)
    {
        if (!id.IsValid) throw new InvalidOperationException("invalid ExprRef");
        return (ExprTag)(_exprs.Get(id.AsU32)[0] & 0xff);
    }

    /// <summary>The sub-expressions of a node.</summary>
    public ReadOnlySpan<ExprRef> GetArgs(ExprRef id)
    {
        var s = _exprs.Get(id.AsU32);
        switch ((ExprTag)(s[0] & 0xff))
        {
            case ExprTag.Concat:
            case ExprTag.Or:
            case ExprTag.And:
                return MemoryMarshal.Cast<uint, ExprRef>(s[1..]);
            case ExprTag.Not:
            case ExprTag.Repeat:
            case ExprTag.Lookahead:
            case ExprTag.ByteConcat:
                return MemoryMarshal.Cast<uint, ExprRef>(s.Slice(1, 1));
            default:
                return [];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsNullable(ExprRef id) => GetFlags(id).IsNullable;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsPositive(ExprRef id) => GetFlags(id).IsPositive;

    // ---- byteset helpers (ast.rs free functions) ----

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool BytesetContains(ReadOnlySpan<uint> s, int b) => (s[b / 32] & (1u << (b % 32))) != 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void BytesetSet(Span<uint> s, int b) => s[b / 32] |= 1u << (b % 32);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void BytesetClear(Span<uint> s, int b) => s[b / 32] &= ~(1u << (b % 32));

    public static void BytesetSetRange(Span<uint> s, byte start, byte end)
    {
        for (int elt = start; elt <= end; elt++) BytesetSet(s, elt);
    }

    public static void BytesetUnion(Span<uint> s, ReadOnlySpan<uint> other)
    {
        for (var i = 0; i < s.Length; i++) s[i] |= other[i];
    }

    public static void BytesetIntersection(Span<uint> s, ReadOnlySpan<uint> other)
    {
        for (var i = 0; i < s.Length; i++) s[i] &= other[i];
    }

    public static uint[] Byteset256() => new uint[256 / 32];

    public static uint[] BytesetFromRange(byte start, byte end)
    {
        var s = Byteset256();
        BytesetSetRange(s, start, end);
        return s;
    }

    internal static string Hex(ReadOnlySpan<byte> b)
    {
        var sb = new StringBuilder();
        foreach (var x in b) sb.Append(x.ToString("x2"));
        return sb.ToString();
    }
}
