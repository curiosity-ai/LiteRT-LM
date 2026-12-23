// Port of derivre-0.3.13/src/hashcons.rs (VecHashCons).
//
// Port note: Rust hashes slices with a randomly seeded ahash/std hasher and stores ids in a hashbrown HashTable.
// The C# port uses an open-addressing table with a fixed 64-bit mixing hash. Ids are consecutive in insertion order
// in both, so they do not depend on the hash function.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>
/// A hash-consing store for vectors of u32: each distinct vector is stored once and gets a unique, consecutive id
/// (starting at 0).
/// </summary>
public sealed class VecHashCons
{
    private uint[] _backing;
    private int _backingLen;

    // element i occupies _backing[_starts[i] .. _ends[i]]
    private uint[] _starts;
    private uint[] _ends;
    private int _count;

    // open addressing: slot -> id + 1 (0 = empty); parallel hash for quick rejection
    private int[] _table;
    private uint[] _tableHash;
    private int _tableMask;

    private uint _currStart;
    private uint _currEnd;

    public VecHashCons()
    {
        _backing = new uint[256];
        _backingLen = 0;
        _starts = new uint[64];
        _ends = new uint[64];
        _count = 0;
        _table = new int[128];
        _tableHash = new uint[128];
        _tableMask = 127;
        // we start at 4, so there is no implied initial start_insert() but data is still aligned if needed
        _currStart = 4;
        _currEnd = 0;
    }

    public VecHashCons Clone()
    {
        var r = (VecHashCons)MemberwiseClone();
        r._backing = (uint[])_backing.Clone();
        r._starts = (uint[])_starts.Clone();
        r._ends = (uint[])_ends.Clone();
        r._table = (int[])_table.Clone();
        r._tableHash = (uint[])_tableHash.Clone();
        return r;
    }

    /// <summary>Insert a given vector and return its unique id.</summary>
    public uint Insert(ReadOnlySpan<uint> data)
    {
        StartInsert();
        PushSlice(data);
        return FinishInsert();
    }

    /// <summary>Get the vector with the given unique id.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<uint> Get(uint id)
    {
        if (id >= (uint)_count) ThrowId(id);
        var s = _starts[id];
        return new ReadOnlySpan<uint>(_backing, (int)s, (int)(_ends[id] - s));
    }

    private static void ThrowId(uint id) => throw new IndexOutOfRangeException($"VecHashCons: invalid id {id}");

    public bool IsValid(uint id) => id < (uint)_count;

    /// <summary>Number of elements (also largest unique id + 1).</summary>
    public int Len => _count;

    public bool IsEmpty => _count == 0;

    /// <summary>Estimate number of bytes used by the hashcons.</summary>
    public int NumBytes => _backingLen * sizeof(uint) + _count * (5 + 8);

    // Incremental, zero-copy insertion:

    /// <summary>Start insertion of a vector (must be followed by <see cref="FinishInsert"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void StartInsert()
    {
        if (_currEnd != 0) throw new InvalidOperationException("start_insert() called twice");
        _currEnd = _currStart;
    }

    private void EnsureSize()
    {
        var size = (int)_currEnd;
        if (_backingLen < size)
        {
            var newLen = size + 128;
            if (newLen > _backing.Length) Array.Resize(ref _backing, Math.Max(newLen, _backing.Length * 2));
            _backingLen = newLen;
        }
    }

    /// <summary>Add an element to the vector being inserted.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void PushU32(uint head)
    {
        _currEnd++;
        EnsureSize();
        _backing[_currEnd - 1] = head;
    }

    /// <summary>Add a slice to the vector being inserted.</summary>
    public void PushSlice(ReadOnlySpan<uint> elts)
    {
        var sliceStart = (int)_currEnd;
        _currEnd += (uint)elts.Length;
        EnsureSize();
        elts.CopyTo(_backing.AsSpan(sliceStart));
    }

    public void Reserve(int size)
    {
        if (_backing.Length < _backingLen + size * 4) Array.Resize(ref _backing, _backingLen + size * 4);
        GrowElements(_count + size);
        while ((_count + size) * 2 > _table.Length) Rehash(_table.Length * 2);
    }

    private static uint Hash(ReadOnlySpan<uint> x)
    {
        ulong h = 0x9E3779B97F4A7C15UL ^ (ulong)x.Length;
        foreach (var w in x)
        {
            h ^= w;
            h *= 0xBF58476D1CE4E5B9UL;
            h ^= h >> 31;
        }
        h ^= h >> 29;
        h *= 0x94D049BB133111EBUL;
        h ^= h >> 32;
        return (uint)h;
    }

    /// <summary>Finish insertion; returns the unique id of the vector.</summary>
    public uint FinishInsert()
    {
        var cur = new ReadOnlySpan<uint>(_backing, (int)_currStart, (int)(_currEnd - _currStart));
        var hash = Hash(cur);
        var slot = (int)hash & _tableMask;
        while (true)
        {
            var e = _table[slot];
            if (e == 0) break;
            if (_tableHash[slot] == hash)
            {
                var id = (uint)(e - 1);
                if (Get(id).SequenceEqual(cur))
                {
                    _currEnd = 0;
                    return id;
                }
            }
            slot = (slot + 1) & _tableMask;
        }
        var newId = (uint)_count;
        GrowElements(_count + 1);
        _starts[_count] = _currStart;
        _ends[_count] = _currEnd;
        _count++;
        _table[slot] = (int)newId + 1;
        _tableHash[slot] = hash;
        _currStart = _currEnd;
        _currEnd = 0;
        if (_count * 2 > _table.Length) Rehash(_table.Length * 2);
        return newId;
    }

    private void GrowElements(int n)
    {
        if (n <= _starts.Length) return;
        var cap = Math.Max(n, _starts.Length * 2);
        Array.Resize(ref _starts, cap);
        Array.Resize(ref _ends, cap);
    }

    private void Rehash(int newSize)
    {
        var table = new int[newSize];
        var tableHash = new uint[newSize];
        var mask = newSize - 1;
        for (var i = 0; i < _table.Length; i++)
        {
            var e = _table[i];
            if (e == 0) continue;
            var h = _tableHash[i];
            var slot = (int)h & mask;
            while (table[slot] != 0) slot = (slot + 1) & mask;
            table[slot] = e;
            tableHash[slot] = h;
        }
        _table = table;
        _tableHash = tableHash;
        _tableMask = mask;
    }
}
