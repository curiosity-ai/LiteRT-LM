// Port of llguidance-1.9.1/src/hashcons.rs (HashCons, HashId).

namespace LiteRT.LM.LLGuidance;

/// <summary>An id of a hash-consed value (Rust <c>HashId&lt;T&gt;</c>, a NonZeroU32); ordered by insertion.</summary>
internal readonly record struct HashId(uint Id) : IComparable<HashId>
{
    public int CompareTo(HashId other) => Id.CompareTo(other.Id);
}

/// <summary>Hash-consing table: equal values get the same id.</summary>
internal sealed class HashCons<T> where T : notnull
{
    private readonly Dictionary<T, uint> _byT;
    private readonly List<T> _allT = [];

    public HashCons(IEqualityComparer<T>? comparer = null) => _byT = new Dictionary<T, uint>(comparer);

    public HashId Insert(T t)
    {
        if (_byT.TryGetValue(t, out var id)) return new HashId(id);
        id = (uint)(_allT.Count + 1);
        _byT[t] = id;
        _allT.Add(t);
        return new HashId(id);
    }

    public T Get(HashId id) => _allT[(int)id.Id - 1];
}

/// <summary>Structural equality for arrays (Rust <c>Vec&lt;T&gt;: Eq + Hash</c>).</summary>
internal sealed class ArrayComparer<T> : IEqualityComparer<T[]> where T : IEquatable<T>
{
    public static readonly ArrayComparer<T> Instance = new();

    public bool Equals(T[]? x, T[]? y) => ReferenceEquals(x, y) || (x is not null && y is not null && x.AsSpan().SequenceEqual(y));

    public int GetHashCode(T[] obj)
    {
        var h = new HashCode();
        foreach (var e in obj) h.Add(e);
        return h.ToHashCode();
    }
}
