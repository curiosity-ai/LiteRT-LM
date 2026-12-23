// Port of regex-syntax-0.8.9/src/hir/mod.rs (Hir, HirKind, Class, ClassUnicode, ClassBytes, Look, Repetition,
// Capture, Dot, Properties and the smart constructors that simplify while building).
//
// Port note: Properties only keeps the fields derivre's front end needs (minimum_len, maximum_len, utf8); the
// look-set and capture-count properties of upstream are not ported (no consumer).

using System.Text;

namespace LiteRT.LM.LLGuidance.RegexSyntax;

/// <summary>A range of Unicode scalar values (Rust <c>ClassUnicodeRange</c>).</summary>
public readonly struct ClassUnicodeRange(uint start, uint end) : IInterval<ClassUnicodeRange>
{
    public uint Start { get; } = start;
    public uint End { get; } = end;
    public uint Lower => Start;
    public uint Upper => End;

    public static ClassUnicodeRange New(uint start, uint end) => Interval.Create<ClassUnicodeRange>(start, end);

    public static ClassUnicodeRange CreateRaw(uint lower, uint upper) => new(lower, upper);
    public static uint MinBound => 0;
    public static uint MaxBound => 0x10FFFF;
    public static uint Increment(uint b) => b == 0xD7FF ? 0xE000 : checked(b + 1);
    public static uint Decrement(uint b) => b == 0xE000 ? 0xD7FF : checked(b - 1);

    public void CaseFoldSimple(List<ClassUnicodeRange> ranges)
    {
        var folder = new Unicode.SimpleCaseFolder();
        if (!folder.Overlaps(Start, End)) return;
        for (var cp = Start; cp <= End; cp++)
        {
            if (cp >= 0xD800 && cp <= 0xDFFF) continue;
            foreach (var f in folder.Mapping(cp)) ranges.Add(new ClassUnicodeRange(f, f));
        }
    }

    public int Len => (int)(1 + End - Start);

    public bool Equals(ClassUnicodeRange other) => Start == other.Start && End == other.End;
    public override bool Equals(object? obj) => obj is ClassUnicodeRange o && Equals(o);
    public override int GetHashCode() => HashCode.Combine(Start, End);
    public int CompareTo(ClassUnicodeRange other) => Start != other.Start ? Start.CompareTo(other.Start) : End.CompareTo(other.End);
    public override string ToString() => $"{Start:X}-{End:X}";
}

/// <summary>A range of bytes (Rust <c>ClassBytesRange</c>).</summary>
public readonly struct ClassBytesRange(byte start, byte end) : IInterval<ClassBytesRange>
{
    public byte Start { get; } = start;
    public byte End { get; } = end;
    public uint Lower => Start;
    public uint Upper => End;

    public static ClassBytesRange New(byte start, byte end) => Interval.Create<ClassBytesRange>(start, end);

    public static ClassBytesRange CreateRaw(uint lower, uint upper) => new((byte)lower, (byte)upper);
    public static uint MinBound => 0;
    public static uint MaxBound => 0xFF;
    public static uint Increment(uint b) => b < 0xFF ? b + 1 : throw new OverflowException();
    public static uint Decrement(uint b) => b > 0 ? b - 1 : throw new OverflowException();

    public void CaseFoldSimple(List<ClassBytesRange> ranges)
    {
        if (!Interval.IsIntersectionEmpty(new ClassBytesRange((byte)'a', (byte)'z'), this))
        {
            var lower = Math.Max(Start, (byte)'a');
            var upper = Math.Min(End, (byte)'z');
            ranges.Add(New((byte)(lower - 32), (byte)(upper - 32)));
        }
        if (!Interval.IsIntersectionEmpty(new ClassBytesRange((byte)'A', (byte)'Z'), this))
        {
            var lower = Math.Max(Start, (byte)'A');
            var upper = Math.Min(End, (byte)'Z');
            ranges.Add(New((byte)(lower + 32), (byte)(upper + 32)));
        }
    }

    public int Len => 1 + End - Start;

    public bool Equals(ClassBytesRange other) => Start == other.Start && End == other.End;
    public override bool Equals(object? obj) => obj is ClassBytesRange o && Equals(o);
    public override int GetHashCode() => HashCode.Combine(Start, End);
    public int CompareTo(ClassBytesRange other) => Start != other.Start ? Start.CompareTo(other.Start) : End.CompareTo(other.End);
    public override string ToString() => $"{Start:X2}-{End:X2}";
}

/// <summary>A set of Unicode scalar values (Rust <c>ClassUnicode</c>).</summary>
public sealed class ClassUnicode : IEquatable<ClassUnicode>
{
    private readonly IntervalSet<ClassUnicodeRange> _set;

    public ClassUnicode(IEnumerable<ClassUnicodeRange> ranges) => _set = new IntervalSet<ClassUnicodeRange>(ranges);

    private ClassUnicode(IntervalSet<ClassUnicodeRange> set) => _set = set;

    public static ClassUnicode Empty() => new([]);

    public ClassUnicode Clone() => new(_set.Clone());

    public void Push(ClassUnicodeRange range) => _set.Push(range);

    public IReadOnlyList<ClassUnicodeRange> Ranges => _set.Intervals;

    public void CaseFoldSimple() => _set.CaseFoldSimple();

    public void TryCaseFoldSimple() => _set.CaseFoldSimple();

    public void Negate() => _set.Negate();

    public void Union(ClassUnicode other) => _set.Union(other._set);

    public void Intersect(ClassUnicode other) => _set.Intersect(other._set);

    public void Difference(ClassUnicode other) => _set.Difference(other._set);

    public void SymmetricDifference(ClassUnicode other) => _set.SymmetricDifference(other._set);

    public bool IsAscii() => Ranges.Count == 0 || Ranges[^1].End <= 0x7F;

    public int? MinimumLen() => Ranges.Count == 0 ? null : Utf8Util.LenUtf8(Ranges[0].Start);

    public int? MaximumLen() => Ranges.Count == 0 ? null : Utf8Util.LenUtf8(Ranges[^1].End);

    public byte[]? Literal()
    {
        var rs = Ranges;
        if (rs.Count == 1 && rs[0].Start == rs[0].End) return Utf8Util.Encode(rs[0].Start);
        return null;
    }

    public ClassBytes? ToByteClass()
    {
        if (!IsAscii()) return null;
        return new ClassBytes(Ranges.Select(r => new ClassBytesRange((byte)r.Start, (byte)r.End)));
    }

    public bool Equals(ClassUnicode? other) => other is not null && _set.Equals(other._set);
    public override bool Equals(object? obj) => obj is ClassUnicode o && Equals(o);
    public override int GetHashCode() => _set.GetHashCode();
}

/// <summary>A set of bytes (Rust <c>ClassBytes</c>).</summary>
public sealed class ClassBytes : IEquatable<ClassBytes>
{
    private readonly IntervalSet<ClassBytesRange> _set;

    public ClassBytes(IEnumerable<ClassBytesRange> ranges) => _set = new IntervalSet<ClassBytesRange>(ranges);

    private ClassBytes(IntervalSet<ClassBytesRange> set) => _set = set;

    public static ClassBytes Empty() => new([]);

    public ClassBytes Clone() => new(_set.Clone());

    public void Push(ClassBytesRange range) => _set.Push(range);

    public IReadOnlyList<ClassBytesRange> Ranges => _set.Intervals;

    public void CaseFoldSimple() => _set.CaseFoldSimple();

    public void Negate() => _set.Negate();

    public void Union(ClassBytes other) => _set.Union(other._set);

    public void Intersect(ClassBytes other) => _set.Intersect(other._set);

    public void Difference(ClassBytes other) => _set.Difference(other._set);

    public void SymmetricDifference(ClassBytes other) => _set.SymmetricDifference(other._set);

    public bool IsAscii() => Ranges.Count == 0 || Ranges[^1].End <= 0x7F;

    public int? MinimumLen() => Ranges.Count == 0 ? null : 1;

    public int? MaximumLen() => Ranges.Count == 0 ? null : 1;

    public byte[]? Literal()
    {
        var rs = Ranges;
        if (rs.Count == 1 && rs[0].Start == rs[0].End) return [rs[0].Start];
        return null;
    }

    public ClassUnicode? ToUnicodeClass()
    {
        if (!IsAscii()) return null;
        return new ClassUnicode(Ranges.Select(r => new ClassUnicodeRange(r.Start, r.End)));
    }

    public bool Equals(ClassBytes? other) => other is not null && _set.Equals(other._set);
    public override bool Equals(object? obj) => obj is ClassBytes o && Equals(o);
    public override int GetHashCode() => _set.GetHashCode();
}

/// <summary>Rust <c>hir::Class</c>: either a Unicode or a byte class (exactly one is non-null).</summary>
public sealed class Class : IEquatable<Class>
{
    public ClassUnicode? Unicode { get; }
    public ClassBytes? Bytes { get; }

    private Class(ClassUnicode? u, ClassBytes? b)
    {
        Unicode = u;
        Bytes = b;
    }

    public static Class FromUnicode(ClassUnicode u) => new(u, null);

    public static Class FromBytes(ClassBytes b) => new(null, b);

    public bool IsUtf8() => Unicode is not null || Bytes!.IsAscii();

    public int? MinimumLen() => Unicode?.MinimumLen() ?? Bytes!.MinimumLen();

    public int? MaximumLen() => Unicode is not null ? Unicode.MaximumLen() : Bytes!.MaximumLen();

    public bool IsEmpty() => Unicode is not null ? Unicode.Ranges.Count == 0 : Bytes!.Ranges.Count == 0;

    public byte[]? Literal() => Unicode is not null ? Unicode.Literal() : Bytes!.Literal();

    public bool Equals(Class? other) =>
        other is not null && (Unicode is not null ? Unicode.Equals(other.Unicode) : Bytes!.Equals(other.Bytes));

    public override bool Equals(object? obj) => obj is Class o && Equals(o);
    public override int GetHashCode() => Unicode?.GetHashCode() ?? Bytes!.GetHashCode();
}

/// <summary>Rust <c>hir::Look</c> (look-around assertions).</summary>
public enum Look : uint
{
    Start = 1 << 0,
    End = 1 << 1,
    StartLF = 1 << 2,
    EndLF = 1 << 3,
    StartCRLF = 1 << 4,
    EndCRLF = 1 << 5,
    WordAscii = 1 << 6,
    WordAsciiNegate = 1 << 7,
    WordUnicode = 1 << 8,
    WordUnicodeNegate = 1 << 9,
    WordStartAscii = 1 << 10,
    WordEndAscii = 1 << 11,
    WordStartUnicode = 1 << 12,
    WordEndUnicode = 1 << 13,
    WordStartHalfAscii = 1 << 14,
    WordEndHalfAscii = 1 << 15,
    WordStartHalfUnicode = 1 << 16,
    WordEndHalfUnicode = 1 << 17,
}

/// <summary>Rust <c>hir::Dot</c>.</summary>
public enum DotKind
{
    AnyChar,
    AnyByte,
    AnyCharExcept,
    AnyCharExceptLF,
    AnyCharExceptCRLF,
    AnyByteExcept,
    AnyByteExceptLF,
    AnyByteExceptCRLF,
}

public enum HirKind
{
    Empty,
    Literal,
    Class,
    Look,
    Repetition,
    Capture,
    Concat,
    Alternation,
}

/// <summary>
/// The high-level intermediate representation of a regex (Rust <c>Hir</c>). Build it with the smart constructors
/// (<see cref="Literal(byte[])"/>, <see cref="Concat"/>, ...), which simplify exactly like upstream.
/// </summary>
public sealed class Hir : IEquatable<Hir>
{
    public HirKind Kind { get; }

    /// <summary>Literal bytes (Kind == Literal).</summary>
    public byte[] LiteralBytes { get; } = [];

    public Class? ClassValue { get; }

    public Look LookValue { get; }

    /// <summary>Repetition bounds (Kind == Repetition); RepMax null = unbounded.</summary>
    public uint RepMin { get; }

    public uint? RepMax { get; }

    public bool RepGreedy { get; }

    /// <summary>Capture index / name (Kind == Capture).</summary>
    public uint CaptureIndex { get; }

    public string? CaptureName { get; }

    /// <summary>The sub-expressions (one for Repetition/Capture, several for Concat/Alternation).</summary>
    public IReadOnlyList<Hir> Subs { get; } = [];

    public int? MinimumLen { get; }
    public int? MaximumLen { get; }
    public bool IsUtf8 { get; }

    private Hir(HirKind kind, int? minLen, int? maxLen, bool utf8, byte[]? lit = null, Class? cls = null,
        Look look = 0, uint repMin = 0, uint? repMax = null, bool greedy = false, uint capIndex = 0,
        string? capName = null, IReadOnlyList<Hir>? subs = null)
    {
        Kind = kind;
        MinimumLen = minLen;
        MaximumLen = maxLen;
        IsUtf8 = utf8;
        if (lit is not null) LiteralBytes = lit;
        ClassValue = cls;
        LookValue = look;
        RepMin = repMin;
        RepMax = repMax;
        RepGreedy = greedy;
        CaptureIndex = capIndex;
        CaptureName = capName;
        if (subs is not null) Subs = subs;
    }

    /// <summary>The single sub-expression of a Repetition or Capture.</summary>
    public Hir Sub => Subs[0];

    public static Hir Empty() => new(HirKind.Empty, 0, 0, true);

    public static Hir Fail()
    {
        var cls = Class.FromBytes(ClassBytes.Empty());
        return new Hir(HirKind.Class, cls.MinimumLen(), cls.MaximumLen(), cls.IsUtf8(), cls: cls);
    }

    public static Hir Literal(byte[] bytes)
    {
        if (bytes.Length == 0) return Empty();
        return new Hir(HirKind.Literal, bytes.Length, bytes.Length, System.Text.Unicode.Utf8.IsValid(bytes), lit: bytes);
    }

    public static Hir FromClass(Class cls)
    {
        if (cls.IsEmpty()) return Fail();
        if (cls.Literal() is { } bytes) return Literal(bytes);
        return new Hir(HirKind.Class, cls.MinimumLen(), cls.MaximumLen(), cls.IsUtf8(), cls: cls);
    }

    public static Hir FromLook(Look look) => new(HirKind.Look, 0, 0, true, look: look);

    public static Hir Repetition(uint min, uint? max, bool greedy, Hir sub)
    {
        // If the sub-expression can only match the empty string, force the maximum to be at most 1.
        if (sub.MaximumLen == 0)
        {
            min = Math.Min(min, 1);
            max = max is { } n ? Math.Min(n, 1) : 1;
        }
        if (min == 0 && max == 0) return Empty();
        if (min == 1 && max == 1) return sub;
        int? minLen = sub.MinimumLen is { } cmin ? SatMul(cmin, min) : null;
        int? maxLen = null;
        if (max is { } rmax && sub.MaximumLen is { } cmax) maxLen = CheckedMul(cmax, rmax);
        return new Hir(HirKind.Repetition, minLen, maxLen, sub.IsUtf8, repMin: min, repMax: max, greedy: greedy,
            subs: [sub]);
    }

    public static Hir Capture(uint index, string? name, Hir sub) =>
        new(HirKind.Capture, sub.MinimumLen, sub.MaximumLen, sub.IsUtf8, capIndex: index, capName: name, subs: [sub]);

    public static Hir Concat(List<Hir> subs)
    {
        var newSubs = new List<Hir>();
        List<byte>? priorLit = null;

        void FlushLit()
        {
            if (priorLit is not null)
            {
                newSubs.Add(Literal([.. priorLit]));
                priorLit = null;
            }
        }

        foreach (var sub in subs)
        {
            switch (sub.Kind)
            {
                case HirKind.Literal:
                    (priorLit ??= []).AddRange(sub.LiteralBytes);
                    break;
                case HirKind.Concat:
                    // Flatten concats that are direct children (one level is enough: concats are built inductively).
                    foreach (var sub2 in sub.Subs)
                    {
                        if (sub2.Kind == HirKind.Literal)
                        {
                            (priorLit ??= []).AddRange(sub2.LiteralBytes);
                        }
                        else
                        {
                            FlushLit();
                            newSubs.Add(sub2);
                        }
                    }
                    break;
                case HirKind.Empty:
                    break;
                default:
                    FlushLit();
                    newSubs.Add(sub);
                    break;
            }
        }
        FlushLit();
        if (newSubs.Count == 0) return Empty();
        if (newSubs.Count == 1) return newSubs[0];

        int? minLen = 0, maxLen = 0;
        var utf8 = true;
        foreach (var x in newSubs)
        {
            utf8 = utf8 && x.IsUtf8;
            if (minLen is { } mn) minLen = x.MinimumLen is { } l ? SatAdd(mn, l) : null;
            if (maxLen is { } mx) maxLen = x.MaximumLen is { } l ? CheckedAdd(mx, l) : null;
        }
        return new Hir(HirKind.Concat, minLen, maxLen, utf8, subs: newSubs);
    }

    public static Hir Alternation(List<Hir> subs)
    {
        var newSubs = new List<Hir>(subs.Count);
        foreach (var sub in subs)
        {
            if (sub.Kind == HirKind.Alternation) newSubs.AddRange(sub.Subs);
            else newSubs.Add(sub);
        }
        if (newSubs.Count == 0) return Fail();
        if (newSubs.Count == 1) return newSubs[0];
        // 'char1|char2|...|charN' and 'byte1|...' collapse into a class.
        if (SingletonChars(newSubs) is { } chars)
            return FromClass(Class.FromUnicode(new ClassUnicode(chars.Select(c => new ClassUnicodeRange(c, c)))));
        if (SingletonBytes(newSubs) is { } bytes)
            return FromClass(Class.FromBytes(new ClassBytes(bytes.Select(b => new ClassBytesRange(b, b)))));
        // Alternations of classes can be smushed into a single class.
        if (ClassChars(newSubs) is { } cls1) return FromClass(cls1);
        if (ClassBytesOf(newSubs) is { } cls2) return FromClass(cls2);
        // Factor out a common prefix if we can.
        if (LiftCommonPrefix(newSubs) is { } lifted) return lifted;

        int? minLen = null, maxLen = null;
        bool minPoisoned = false, maxPoisoned = false;
        var utf8 = true;
        foreach (var p in newSubs)
        {
            utf8 = utf8 && p.IsUtf8;
            if (!minPoisoned)
            {
                if (p.MinimumLen is { } xmin)
                {
                    if (minLen is null || xmin < minLen) minLen = xmin;
                }
                else
                {
                    minLen = null;
                    minPoisoned = true;
                }
            }
            if (!maxPoisoned)
            {
                if (p.MaximumLen is { } xmax)
                {
                    if (maxLen is null || xmax > maxLen) maxLen = xmax;
                }
                else
                {
                    maxLen = null;
                    maxPoisoned = true;
                }
            }
        }
        return new Hir(HirKind.Alternation, minLen, maxLen, utf8, subs: newSubs);
    }

    public static Hir Dot(DotKind dot, uint except = 0)
    {
        switch (dot)
        {
            case DotKind.AnyChar:
                return FromClass(Class.FromUnicode(new ClassUnicode([new ClassUnicodeRange(0, 0x10FFFF)])));
            case DotKind.AnyByte:
                return FromClass(Class.FromBytes(new ClassBytes([new ClassBytesRange(0, 0xFF)])));
            case DotKind.AnyCharExcept:
            {
                var cls = new ClassUnicode([new ClassUnicodeRange(except, except)]);
                cls.Negate();
                return FromClass(Class.FromUnicode(cls));
            }
            case DotKind.AnyCharExceptLF:
                return FromClass(Class.FromUnicode(new ClassUnicode([
                    new ClassUnicodeRange(0, 0x09), new ClassUnicodeRange(0x0B, 0x10FFFF)])));
            case DotKind.AnyCharExceptCRLF:
                return FromClass(Class.FromUnicode(new ClassUnicode([
                    new ClassUnicodeRange(0, 0x09), new ClassUnicodeRange(0x0B, 0x0C),
                    new ClassUnicodeRange(0x0E, 0x10FFFF)])));
            case DotKind.AnyByteExcept:
            {
                var cls = new ClassBytes([new ClassBytesRange((byte)except, (byte)except)]);
                cls.Negate();
                return FromClass(Class.FromBytes(cls));
            }
            case DotKind.AnyByteExceptLF:
                return FromClass(Class.FromBytes(new ClassBytes([
                    new ClassBytesRange(0, 0x09), new ClassBytesRange(0x0B, 0xFF)])));
            default:
                return FromClass(Class.FromBytes(new ClassBytes([
                    new ClassBytesRange(0, 0x09), new ClassBytesRange(0x0B, 0x0C), new ClassBytesRange(0x0E, 0xFF)])));
        }
    }

    private static Class? ClassChars(List<Hir> hirs)
    {
        var cls = ClassUnicode.Empty();
        foreach (var hir in hirs)
        {
            if (hir.Kind != HirKind.Class) return null;
            var c = hir.ClassValue!;
            if (c.Unicode is not null) cls.Union(c.Unicode);
            else if (c.Bytes!.ToUnicodeClass() is { } u) cls.Union(u);
            else return null;
        }
        return Class.FromUnicode(cls);
    }

    private static Class? ClassBytesOf(List<Hir> hirs)
    {
        var cls = ClassBytes.Empty();
        foreach (var hir in hirs)
        {
            if (hir.Kind != HirKind.Class) return null;
            var c = hir.ClassValue!;
            if (c.Bytes is not null) cls.Union(c.Bytes);
            else if (c.Unicode!.ToByteClass() is { } b) cls.Union(b);
            else return null;
        }
        return Class.FromBytes(cls);
    }

    private static List<uint>? SingletonChars(List<Hir> hirs)
    {
        var singletons = new List<uint>();
        foreach (var hir in hirs)
        {
            if (hir.Kind != HirKind.Literal) return null;
            var lit = hir.LiteralBytes;
            var (ch, len) = Utf8Util.DecodeFirst(lit);
            if (len <= 0) return null;
            if (lit.Length != len) return null;
            singletons.Add(ch);
        }
        return singletons;
    }

    private static List<byte>? SingletonBytes(List<Hir> hirs)
    {
        var singletons = new List<byte>();
        foreach (var hir in hirs)
        {
            if (hir.Kind != HirKind.Literal) return null;
            if (hir.LiteralBytes.Length != 1) return null;
            singletons.Add(hir.LiteralBytes[0]);
        }
        return singletons;
    }

    private static Hir? LiftCommonPrefix(List<Hir> hirs)
    {
        if (hirs.Count <= 1) return null;
        if (hirs[0].Kind != HirKind.Concat) return null;
        var prefix = hirs[0].Subs;
        var prefixLen = prefix.Count;
        if (prefixLen == 0) return null;
        for (var i = 1; i < hirs.Count; i++)
        {
            var h = hirs[i];
            if (h.Kind != HirKind.Concat) return null;
            var concat = h.Subs;
            var commonLen = 0;
            while (commonLen < prefixLen && commonLen < concat.Count)
            {
                // Port note: regex-syntax 0.8.9 (pinned by upstream's Cargo.lock) lifts any equal prefix element;
                // later releases (e.g. 0.8.12) only lift Literal/Class/Look.
                if (!prefix[commonLen].Equals(concat[commonLen])) break;
                commonLen++;
            }
            prefixLen = commonLen;
            if (prefixLen == 0) return null;
        }
        var len = prefixLen;
        List<Hir>? prefixConcat = null;
        var suffixAlts = new List<Hir>();
        foreach (var h in hirs)
        {
            var concat = h.Subs;
            suffixAlts.Add(Concat([.. concat.Skip(len)]));
            prefixConcat ??= [.. concat.Take(len)];
        }
        prefixConcat!.Add(Alternation(suffixAlts));
        return Concat(prefixConcat);
    }

    private static int SatAdd(int a, int b) => a > int.MaxValue - b ? int.MaxValue : a + b;

    private static int? CheckedAdd(int a, int b) => a > int.MaxValue - b ? null : a + b;

    private static int SatMul(int a, uint b)
    {
        var r = (long)a * b;
        return r > int.MaxValue ? int.MaxValue : (int)r;
    }

    private static int? CheckedMul(int a, uint b)
    {
        var r = (long)a * b;
        return r > int.MaxValue ? null : (int)r;
    }

    public bool Equals(Hir? other)
    {
        if (other is null) return false;
        if (ReferenceEquals(this, other)) return true;
        if (Kind != other.Kind) return false;
        switch (Kind)
        {
            case HirKind.Empty:
                return true;
            case HirKind.Literal:
                return LiteralBytes.AsSpan().SequenceEqual(other.LiteralBytes);
            case HirKind.Class:
                return ClassValue!.Equals(other.ClassValue);
            case HirKind.Look:
                return LookValue == other.LookValue;
            case HirKind.Repetition:
                return RepMin == other.RepMin && RepMax == other.RepMax && RepGreedy == other.RepGreedy &&
                       Sub.Equals(other.Sub);
            case HirKind.Capture:
                return CaptureIndex == other.CaptureIndex && CaptureName == other.CaptureName && Sub.Equals(other.Sub);
            default:
                if (Subs.Count != other.Subs.Count) return false;
                for (var i = 0; i < Subs.Count; i++)
                    if (!Subs[i].Equals(other.Subs[i])) return false;
                return true;
        }
    }

    public override bool Equals(object? obj) => obj is Hir h && Equals(h);

    public override int GetHashCode() => HashCode.Combine(Kind, Subs.Count, LiteralBytes.Length);

    public override string ToString()
    {
        var sb = new StringBuilder();
        Print(sb);
        return sb.ToString();
    }

    private void Print(StringBuilder sb)
    {
        switch (Kind)
        {
            case HirKind.Empty:
                sb.Append("(?:)");
                break;
            case HirKind.Literal:
                foreach (var b in LiteralBytes) sb.Append(b is >= 0x20 and < 0x7f ? ((char)b).ToString() : $"\\x{b:X2}");
                break;
            case HirKind.Class:
                sb.Append('[');
                if (ClassValue!.Unicode is { } u)
                    foreach (var r in u.Ranges) sb.Append($"\\u{{{r.Start:X}}}-\\u{{{r.End:X}}}");
                else
                    foreach (var r in ClassValue.Bytes!.Ranges) sb.Append($"\\x{r.Start:X2}-\\x{r.End:X2}");
                sb.Append(']');
                break;
            case HirKind.Look:
                sb.Append($"(?look:{LookValue})");
                break;
            case HirKind.Repetition:
                sb.Append("(?:");
                Sub.Print(sb);
                sb.Append($"){{{RepMin},{RepMax?.ToString() ?? ""}}}");
                break;
            case HirKind.Capture:
                sb.Append('(');
                Sub.Print(sb);
                sb.Append(')');
                break;
            case HirKind.Concat:
                sb.Append("(?:");
                foreach (var s in Subs) s.Print(sb);
                sb.Append(')');
                break;
            case HirKind.Alternation:
                sb.Append("(?:");
                for (var i = 0; i < Subs.Count; i++)
                {
                    if (i > 0) sb.Append('|');
                    Subs[i].Print(sb);
                }
                sb.Append(')');
                break;
        }
    }
}

internal static class Utf8Util
{
    public static int LenUtf8(uint c) => c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;

    public static byte[] Encode(uint c)
    {
        Span<byte> buf = stackalloc byte[4];
        var n = Encode(c, buf);
        return buf[..n].ToArray();
    }

    public static int Encode(uint c, Span<byte> buf)
    {
        if (c < 0x80)
        {
            buf[0] = (byte)c;
            return 1;
        }
        if (c < 0x800)
        {
            buf[0] = (byte)(0xC0 | (c >> 6));
            buf[1] = (byte)(0x80 | (c & 0x3F));
            return 2;
        }
        if (c < 0x10000)
        {
            buf[0] = (byte)(0xE0 | (c >> 12));
            buf[1] = (byte)(0x80 | ((c >> 6) & 0x3F));
            buf[2] = (byte)(0x80 | (c & 0x3F));
            return 3;
        }
        buf[0] = (byte)(0xF0 | (c >> 18));
        buf[1] = (byte)(0x80 | ((c >> 12) & 0x3F));
        buf[2] = (byte)(0x80 | ((c >> 6) & 0x3F));
        buf[3] = (byte)(0x80 | (c & 0x3F));
        return 4;
    }

    /// <summary>Decodes the first scalar value (Rust debug::utf8_decode): (ch, len), len &lt;= 0 if invalid/empty.</summary>
    public static (uint Ch, int Len) DecodeFirst(ReadOnlySpan<byte> b)
    {
        if (b.Length == 0) return (0, 0);
        var status = System.Text.Rune.DecodeFromUtf8(b, out var rune, out var consumed);
        if (status != System.Buffers.OperationStatus.Done) return (0, -1);
        return ((uint)rune.Value, consumed);
    }

    /// <summary>Encodes a .NET string (UTF-16) into Unicode scalar values.</summary>
    public static List<uint> ToScalars(string s)
    {
        var r = new List<uint>(s.Length);
        foreach (var rune in s.EnumerateRunes()) r.Add((uint)rune.Value);
        return r;
    }
}
