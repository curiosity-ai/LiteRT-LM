// Port of toktrie-1.9.1/src/svob.rs (SimpleVob, SimpleVobIter).

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.LLGuidance.TokTrie;

/// <summary>
/// A compact bit vector representing a set of allowed token ids (bit <c>i</c> set = token <c>i</c> permitted).
/// </summary>
public sealed class SimpleVob : IEquatable<SimpleVob>
{
    private const int BITS = 32;

    private uint[] _data;
    private int _wordCount;
    private int _size;

    public SimpleVob()
    {
        _data = [];
        _wordCount = 0;
        _size = 0;
    }

    private SimpleVob(uint[] data, int wordCount, int size)
    {
        _data = data;
        _wordCount = wordCount;
        _size = size;
    }

    public static SimpleVob FromSlice(ReadOnlySpan<bool> bits)
    {
        var r = Alloc(bits.Length);
        for (var idx = 0; idx < bits.Length; idx++) r.Set(idx, bits[idx]);
        return r;
    }

    public static SimpleVob Alloc(int size)
    {
        var r = new SimpleVob();
        r.Resize(size);
        return r;
    }

    public static SimpleVob AllocOnes(int size)
    {
        var r = Alloc(size);
        r.SetAll(true);
        return r;
    }

    public static SimpleVob AllocWithCapacity(int size, int capacity)
    {
        var r = new SimpleVob();
        if (size > capacity) throw new ArgumentException("size must be <= capacity");
        r.Resize(capacity);
        r._size = size;
        return r;
    }

    public SimpleVob Clone() => new((uint[])_data.Clone(), _wordCount, _size);

    public int Len => _size;

    public bool IsEmpty => _size == 0;

    /// <summary>Backing words (little-endian bit order inside each word).</summary>
    public ReadOnlySpan<uint> AsSlice() => _data.AsSpan(0, _wordCount);

    /// <summary>Mutable access to the backing words (for kernels that fill masks directly).</summary>
    public Span<uint> AsMutableSlice() => _data.AsSpan(0, _wordCount);

    /// <summary>Consumes the vector into its words (Rust: <c>From&lt;SimpleVob&gt; for Vec&lt;u32&gt;</c>).</summary>
    public uint[] ToWords() => _data.AsSpan(0, _wordCount).ToArray();

    public int NumSet()
    {
        var n = 0;
        foreach (var x in AsSlice()) n += BitOperations.PopCount(x);
        return n;
    }

    private void ClearExcessiveBits()
    {
        for (var i = _size; i < _wordCount * 32; i++)
            // disallow tokens that are out of range
            DisallowToken((uint)i);
    }

    public string ToBinString()
    {
        var s = new char[_size];
        for (var i = 0; i < _size; i++) s[i] = IsAllowed((uint)i) ? '1' : '0';
        return new string(s);
    }

    public SimpleVob Negated()
    {
        var data = new uint[_wordCount];
        for (var i = 0; i < _wordCount; i++) data[i] = ~_data[i];
        var r = new SimpleVob(data, _wordCount, _size);
        r.ClearExcessiveBits();
        return r;
    }

    public void IterSetEntries(Action<int> f)
    {
        var numelts = _size;
        var maxLen = numelts / 32;
        var data = _data;
        for (var idx = 0; idx < maxLen; idx++)
        {
            var d = data[idx];
            // optimize for the two common cases
            if (d == 0) continue;
            if (d == uint.MaxValue)
            {
                for (var bit = 0; bit < 32; bit++) f(idx * 32 + bit);
            }
            else
            {
                for (var bit = 0; bit < 32; bit++)
                    if ((d & (1u << bit)) != 0) f(idx * 32 + bit);
            }
        }
        // final few elts
        for (var idx = maxLen * 32; idx < numelts; idx++)
            if (IsAllowed((uint)idx)) f(idx);
    }

    public void IterUnsetEntries(Action<int> f)
    {
        var numelts = _size;
        var maxLen = numelts / 32;
        var data = _data;
        for (var idx = 0; idx < maxLen; idx++)
        {
            var d = data[idx];
            if (d == 0)
            {
                for (var bit = 0; bit < 32; bit++) f(idx * 32 + bit);
            }
            else if (d == uint.MaxValue)
            {
                continue;
            }
            else
            {
                for (var bit = 0; bit < 32; bit++)
                    if ((d & (1u << bit)) == 0) f(idx * 32 + bit);
            }
        }
        for (var idx = maxLen * 32; idx < numelts; idx++)
            if (!IsAllowed((uint)idx)) f(idx);
    }

    public void IterEntries(Action<bool, int> f)
    {
        var numelts = _size;
        var maxLen = numelts / 32;
        var data = _data;
        for (var idx = 0; idx < maxLen; idx++)
        {
            var d = data[idx];
            if (d == 0)
            {
                for (var bit = 0; bit < 32; bit++) f(false, idx * 32 + bit);
            }
            else if (d == uint.MaxValue)
            {
                for (var bit = 0; bit < 32; bit++) f(true, idx * 32 + bit);
            }
            else
            {
                for (var bit = 0; bit < 32; bit++) f((d & (1u << bit)) != 0, idx * 32 + bit);
            }
        }
        for (var idx = maxLen * 32; idx < numelts; idx++) f(IsAllowed((uint)idx), idx);
    }

    public void WriteTo(Span<byte> buf)
    {
        if (buf.Length > _wordCount * (BITS / 8)) throw new ArgumentException("buffer too long");
        Bytes.WriteU32sAsLeBytes(AsSlice(), buf);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AllowToken(uint tok) => Set((int)tok, true);

    /// <summary>
    /// Sets bit <paramref name="tok"/> without bounds checks. <paramref name="tok"/> must be at most vocab_size
    /// (equality is the stand-in for NO_TOKEN; <see cref="TokTrie.AllocTokenSet"/> reserves that bit).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AllowTokenUnchecked(uint tok)
    {
        // tok >> 5 is which 32-bit word contains the bit, tok & 31 the bit inside it
        Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_data), (nint)(tok >> 5)) |= 1u << (int)(tok & 31);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void DisallowToken(uint tok) => Set((int)tok, false);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Set(int idx, bool val)
    {
        var byteIdx = idx / BITS;
        var bitIdx = idx % BITS;
        CheckWord(byteIdx);
        if (val) _data[byteIdx] |= 1u << bitIdx;
        else _data[byteIdx] &= ~(1u << bitIdx);
    }

    /// <summary>Port of <c>allow_range(start..=end)</c>.</summary>
    public void AllowRange(uint start, uint end)
    {
        if (end >= (uint)_size) throw new ArgumentOutOfRangeException(nameof(end));
        if (start > end) return;
        var startWord = (int)(start / BITS);
        var endWord = (int)(end / BITS);
        var startMask = ~0u << (int)(start % BITS);
        var endBit = (int)(end % BITS);
        var endMask = ~0u >> (BITS - 1 - endBit);
        if (startWord == endWord)
        {
            _data[startWord] |= startMask & endMask;
        }
        else
        {
            _data[startWord] |= startMask;
            for (var w = startWord + 1; w < endWord; w++) _data[w] = ~0u;
            _data[endWord] |= endMask;
        }
    }

    public void Resize(int size)
    {
        var newSize = (size + BITS - 1) / BITS;
        if (newSize < _wordCount) throw new ArgumentException("SimpleVob cannot shrink");
        if (newSize > _data.Length) Array.Resize(ref _data, newSize);
        _wordCount = newSize;
        _size = size;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Get(int idx)
    {
        var byteIdx = idx / 32;
        var bitIdx = idx % 32;
        CheckWord(byteIdx);
        return (_data[byteIdx] & (1u << bitIdx)) != 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsAllowed(uint tok) => Get((int)tok);

    public bool this[int index] => IsAllowed((uint)index);

    public void SetAll(bool val)
    {
        AsMutableSlice().Fill(val ? ~0u : 0u);
        if (val) ClearExcessiveBits();
    }

    public void ApplyTo(Span<float> logits)
    {
        for (var idx = 0; idx < _wordCount; idx++)
        {
            var v = _data[idx];
            if (v == 0) continue;
            var off = idx * BITS;
            for (var bitIdx = 0; bitIdx < BITS; bitIdx++)
                if ((v & (1u << bitIdx)) != 0) logits[off + bitIdx] = 0.0f;
        }
    }

    public Enumerator Iter() => new(this);

    public Enumerator GetEnumerator() => new(this);

    public void SetFrom(SimpleVob other)
    {
        AssertSameSize(other);
        other.AsSlice().CopyTo(AsMutableSlice());
    }

    public void Or(SimpleVob other)
    {
        if (_size < other._size) throw new ArgumentException("self.size >= other.size required");
        var a = AsMutableSlice();
        var b = other.AsSlice();
        var n = Math.Min(a.Length, b.Length);
        for (var i = 0; i < n; i++) a[i] |= b[i];
    }

    public void TrimTrailingZeros()
    {
        var idx = _wordCount;
        while (idx > 0 && _data[idx - 1] == 0) idx--;
        if (_wordCount != idx)
        {
            _wordCount = idx;
            _size = _wordCount * BITS;
        }
    }

    /// <summary>self |= other &amp; !minus</summary>
    public void OrMinus(SimpleVob other, SimpleVob minus)
    {
        AssertSameSize(other);
        AssertSameSize(minus);
        var a = AsMutableSlice();
        var b = other.AsSlice();
        var m = minus.AsSlice();
        for (var i = 0; i < a.Length; i++) a[i] |= b[i] & ~m[i];
    }

    public void And(SimpleVob other)
    {
        AssertSameSize(other);
        var a = AsMutableSlice();
        var b = other.AsSlice();
        for (var i = 0; i < a.Length; i++) a[i] &= b[i];
    }

    public bool IsZero()
    {
        foreach (var x in AsSlice())
            if (x != 0) return false;
        return true;
    }

    public bool AndIsZero(SimpleVob other)
    {
        AssertSameSize(other);
        var a = AsSlice();
        var b = other.AsSlice();
        for (var i = 0; i < a.Length; i++)
            if ((a[i] & b[i]) != 0) return false;
        return true;
    }

    public void Sub(SimpleVob other)
    {
        AssertSameSize(other);
        var a = AsMutableSlice();
        var b = other.AsSlice();
        for (var i = 0; i < a.Length; i++) a[i] &= ~b[i];
    }

    public int? FirstBitSetHereAndIn(SimpleVob other)
    {
        AssertSameSize(other);
        var a = AsSlice();
        var b = other.AsSlice();
        for (var idx = 0; idx < a.Length; idx++)
        {
            var v = a[idx] & b[idx];
            if (v != 0) return idx * BITS + BitOperations.TrailingZeroCount(v);
        }
        return null;
    }

    public int? FirstBitSet()
    {
        var a = AsSlice();
        for (var idx = 0; idx < a.Length; idx++)
            if (a[idx] != 0) return idx * BITS + BitOperations.TrailingZeroCount(a[idx]);
        return null;
    }

    public List<uint> ToList()
    {
        var r = new List<uint>();
        foreach (var x in this) r.Add(x);
        return r;
    }

    private void AssertSameSize(SimpleVob other)
    {
        if (_size != other._size)
            throw new ArgumentException($"SimpleVob size mismatch: {_size} != {other._size}");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void CheckWord(int word)
    {
        // Port note: Rust indexes the Vec (len == word count); the C# backing array may be longer after resizes.
        if ((uint)word >= (uint)_wordCount) ThrowIndex(word);
    }

    private static void ThrowIndex(int word) => throw new IndexOutOfRangeException($"SimpleVob word index {word} out of range");

    public bool Equals(SimpleVob? other) =>
        other is not null && _size == other._size && AsSlice().SequenceEqual(other.AsSlice());

    public override bool Equals(object? obj) => obj is SimpleVob v && Equals(v);

    public override int GetHashCode()
    {
        var h = new HashCode();
        h.Add(_size);
        h.AddBytes(MemoryMarshal.AsBytes(AsSlice()));
        return h.ToHashCode();
    }

    public override string ToString() => $"SimpleVob {{ len: {Len} }}";

    /// <summary>Port of <c>SimpleVobIter</c>: iterates the set bits in increasing order.</summary>
    public struct Enumerator
    {
        private readonly SimpleVob _vob;
        private int _idx;
        private uint _current;

        internal Enumerator(SimpleVob vob)
        {
            _vob = vob;
            _idx = 0;
            _current = 0;
        }

        public readonly uint Current => _current;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool MoveNext()
        {
            var bitoff = _idx % BITS;
            var dataoff = _idx / BITS;
            var data = _vob._data;
            var n = _vob._wordCount;
            while (dataoff < n)
            {
                var d = data[dataoff] >> bitoff;
                if (d != 0)
                {
                    var idx = dataoff * BITS + BitOperations.TrailingZeroCount(d) + bitoff;
                    _idx = idx + 1;
                    _current = (uint)idx;
                    return true;
                }
                bitoff = 0;
                dataoff++;
            }
            _idx = n * BITS;
            return false;
        }

        public readonly Enumerator GetEnumerator() => this;
    }
}
