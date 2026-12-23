// Port of regex-syntax-0.8.9/src/utf8.rs (Utf8Sequences, Utf8Sequence, Utf8Range): converts a range of Unicode
// scalar values into sequences of UTF-8 byte ranges (never matching surrogates or overlong encodings).

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public readonly record struct Utf8Range(byte Start, byte End)
{
    public bool Matches(byte b) => Start <= b && b <= End;

    public override string ToString() => Start == End ? $"[{Start:X}]" : $"[{Start:X}-{End:X}]";
}

/// <summary>A sequence of 1 to 4 byte ranges matching a contiguous range of scalar values.</summary>
public readonly struct Utf8Sequence
{
    private readonly Utf8Range _r0, _r1, _r2, _r3;

    public int Len { get; }

    internal Utf8Sequence(ReadOnlySpan<Utf8Range> rs)
    {
        Len = rs.Length;
        _r0 = rs[0];
        if (rs.Length > 1) _r1 = rs[1];
        if (rs.Length > 2) _r2 = rs[2];
        if (rs.Length > 3) _r3 = rs[3];
    }

    public Utf8Range this[int i] => i switch
    {
        0 => _r0,
        1 => _r1,
        2 => _r2,
        3 => _r3,
        _ => throw new IndexOutOfRangeException(),
    };

    public bool Matches(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < Len) return false;
        for (var i = 0; i < Len; i++)
            if (!this[i].Matches(bytes[i])) return false;
        return true;
    }

    public override string ToString()
    {
        var s = "";
        for (var i = 0; i < Len; i++) s += this[i].ToString();
        return s;
    }
}

/// <summary>An iterator over the UTF-8 byte-range sequences of a scalar value range (Rust <c>Utf8Sequences</c>).</summary>
public sealed class Utf8Sequences
{
    private const int MAX_UTF8_BYTES = 4;
    private readonly List<(uint Start, uint End)> _rangeStack = [];

    public Utf8Sequences(uint start, uint end) => _rangeStack.Add((start, end));

    public void Reset(uint start, uint end)
    {
        _rangeStack.Clear();
        _rangeStack.Add((start, end));
    }

    public List<Utf8Sequence> ToList()
    {
        var r = new List<Utf8Sequence>();
        while (Next() is { } s) r.Add(s);
        return r;
    }

    private static uint MaxScalarValue(int nbytes) => nbytes switch
    {
        1 => 0x007F,
        2 => 0x07FF,
        3 => 0xFFFF,
        4 => 0x0010_FFFF,
        _ => throw new InvalidOperationException("invalid UTF-8 byte sequence size"),
    };

    public Utf8Sequence? Next()
    {
        while (_rangeStack.Count > 0)
        {
            var r = _rangeStack[^1];
            _rangeStack.RemoveAt(_rangeStack.Count - 1);
            while (true)
            {
                // split out the surrogate range
                if (r.Start < 0xE000 && r.End > 0xD7FF)
                {
                    _rangeStack.Add((0xE000, r.End));
                    r = (r.Start, 0xD7FF);
                    continue;
                }
                if (r.Start > r.End) goto top;
                var cont = false;
                for (var i = 1; i < MAX_UTF8_BYTES; i++)
                {
                    var max = MaxScalarValue(i);
                    if (r.Start <= max && max < r.End)
                    {
                        _rangeStack.Add((max + 1, r.End));
                        r = (r.Start, max);
                        cont = true;
                        break;
                    }
                }
                if (cont) continue;
                if (r.End <= 0x7f) return new Utf8Sequence([new Utf8Range((byte)r.Start, (byte)r.End)]);
                for (var i = 1; i < MAX_UTF8_BYTES; i++)
                {
                    var m = (1u << (6 * i)) - 1;
                    if ((r.Start & ~m) != (r.End & ~m))
                    {
                        if ((r.Start & m) != 0)
                        {
                            _rangeStack.Add(((r.Start | m) + 1, r.End));
                            r = (r.Start, r.Start | m);
                            cont = true;
                            break;
                        }
                        if ((r.End & m) != m)
                        {
                            _rangeStack.Add((r.End & ~m, r.End));
                            r = (r.Start, (r.End & ~m) - 1);
                            cont = true;
                            break;
                        }
                    }
                }
                if (cont) continue;
                Span<byte> s = stackalloc byte[4];
                Span<byte> e = stackalloc byte[4];
                var n = Utf8Util.Encode(r.Start, s);
                var n2 = Utf8Util.Encode(r.End, e);
                if (n != n2) throw new InvalidOperationException("utf8 sequence length mismatch");
                Span<Utf8Range> rs = stackalloc Utf8Range[4];
                for (var i = 0; i < n; i++) rs[i] = new Utf8Range(s[i], e[i]);
                return new Utf8Sequence(rs[..n]);
            }
        top:;
        }
        return null;
    }
}
