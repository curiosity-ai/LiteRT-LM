// The prefix searches SentencePiece runs on Darts-clone double arrays (third_party/darts_clone/darts.h):
// `commonPrefixSearch`, `traverse` and the array reader for precompiled normalization maps.
using System.Buffers.Binary;

namespace LiteRT.LM.Tokenizer.SentencePiece;

/// <summary>
/// A byte trie built from (key, value) pairs, answering the same queries as a Darts-clone double array built from
/// those keys (PrefixMatcher's user-defined symbols, the unigram vocabulary). Port note: SentencePiece builds a
/// double array; a child-array trie gives identical results (prefix matches in increasing length order, one value
/// per key) without porting the builder.
/// </summary>
internal sealed class ByteTrie
{
    private readonly List<Dictionary<byte, int>?> _children = [null];
    private readonly List<int> _values = [-1];

    public void Add(ReadOnlySpan<byte> key, int value)
    {
        int node = 0;
        foreach (byte b in key)
        {
            var ch = _children[node] ??= new Dictionary<byte, int>();
            if (!ch.TryGetValue(b, out int next))
            {
                next = _values.Count;
                ch[b] = next;
                _children.Add(null);
                _values.Add(-1);
            }
            node = next;
        }
        _values[node] = value;
    }

    /// <summary>Port of <c>commonPrefixSearch</c>: (value, length) of every key that is a prefix of
    /// <paramref name="key"/>, shortest first; at most <c>results.Length</c> are stored, the count is the total.</summary>
    public int CommonPrefixSearch(ReadOnlySpan<byte> key, Span<(int Value, int Length)> results)
    {
        int n = 0, node = 0;
        for (int i = 0; i < key.Length; i++)
        {
            var ch = _children[node];
            if (ch == null || !ch.TryGetValue(key[i], out node)) return n;
            if (_values[node] >= 0)
            {
                if (n < results.Length) results[n] = (_values[node], i + 1);
                n++;
            }
        }
        return n;
    }

    /// <summary>
    /// Port of <c>traverse</c> for one byte at <paramref name="keyPos"/>: -2 if there is no transition (state
    /// unchanged), otherwise advances and returns the value of the reached key, or -1 if it is not a key.
    /// </summary>
    public int Traverse(ReadOnlySpan<byte> key, ref int node, ref int keyPos)
    {
        var ch = _children[node];
        if (ch == null || !ch.TryGetValue(key[keyPos], out int next)) return -2;
        node = next;
        keyPos++;
        return _values[node];
    }
}

/// <summary>A read-only Darts-clone double array (the trie blob of a precompiled_charsmap).</summary>
internal sealed class DartsDoubleArray
{
    private readonly uint[] _units;

    public DartsDoubleArray(ReadOnlySpan<byte> blob)
    {
        _units = new uint[blob.Length / 4];
        for (int i = 0; i < _units.Length; i++) _units[i] = BinaryPrimitives.ReadUInt32LittleEndian(blob[(4 * i)..]);
    }

    private static bool HasLeaf(uint u) => ((u >> 8) & 1) == 1;
    private static int Value(uint u) => (int)(u & ((1U << 31) - 1));
    private static uint Label(uint u) => u & ((1U << 31) | 0xFF);
    private static uint Offset(uint u) => (u >> 10) << (int)((u & (1U << 9)) >> 6);

    /// <summary>Port of <c>DoubleArrayImpl::validate</c>.</summary>
    public bool Validate(int maxValueLimit)
    {
        uint size = (uint)_units.Length;
        if (size == 0) return false;
        uint a0 = _units[0];
        if (Label(a0) != 0 || HasLeaf(a0) || Offset(a0) == 0 || ((0 ^ Offset(a0)) | 0xFF) >= size) return false;
        for (uint i = 1; i < size; i++)
        {
            uint u = _units[i];
            if (Label(u) <= 0xFF)
            {
                if (((i ^ Offset(u)) | 0xFF) >= size) return false;
                if (HasLeaf(u) && Label(_units[i ^ Offset(u)]) <= 0xFF) return false;
            }
            else if (maxValueLimit >= 0 && Value(u) >= maxValueLimit) return false;
        }
        return true;
    }

    /// <summary>Port of <c>commonPrefixSearch(key, results, max, length)</c>.</summary>
    public int CommonPrefixSearch(ReadOnlySpan<byte> key, Span<(int Value, int Length)> results)
    {
        int n = 0;
        uint nodePos = 0;
        uint unit = _units[nodePos];
        nodePos ^= Offset(unit);
        for (int i = 0; i < key.Length; i++)
        {
            nodePos ^= key[i];
            unit = _units[nodePos];
            if (Label(unit) != key[i]) return n;
            nodePos ^= Offset(unit);
            if (HasLeaf(unit))
            {
                if (n < results.Length) results[n] = (Value(_units[nodePos]), i + 1);
                n++;
            }
        }
        return n;
    }
}
