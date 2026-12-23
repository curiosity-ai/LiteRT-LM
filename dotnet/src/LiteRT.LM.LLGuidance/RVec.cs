// Port note: a minimal growable array (Rust Vec<T>) with by-reference element access, used for the parser's hot
// data (Earley items, lexer stack, rows) where List<T> would copy structs on every access.

using System.Runtime.CompilerServices;

namespace LiteRT.LM.LLGuidance;

internal sealed class RVec<T>
{
    private T[] _a;
    private int _n;

    public RVec(int capacity = 4) => _a = capacity == 0 ? [] : new T[capacity];

    public int Count
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => _n;
    }

    public ref T this[int i]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            if ((uint)i >= (uint)_n) ThrowIndex(i);
            return ref _a[i];
        }
    }

    private void ThrowIndex(int i) => throw new IndexOutOfRangeException($"index out of bounds: the len is {_n} but the index is {i}");

    public ref T Last => ref this[_n - 1];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Push(T v)
    {
        if (_n == _a.Length) Grow(_n + 1);
        _a[_n++] = v;
    }

    public T Pop()
    {
        if (_n == 0) throw new InvalidOperationException("pop from empty vector");
        return _a[--_n];
    }

    public void Truncate(int n)
    {
        if (n < _n)
        {
            if (RuntimeHelpers.IsReferenceOrContainsReferences<T>()) Array.Clear(_a, n, _n - n);
            _n = n;
        }
    }

    public void Clear() => Truncate(0);

    public void Reserve(int additional)
    {
        if (_n + additional > _a.Length) Grow(_n + additional);
    }

    public void Resize(int n, T fill)
    {
        if (n <= _n)
        {
            Truncate(n);
            return;
        }
        Reserve(n - _n);
        Array.Fill(_a, fill, _n, n - _n);
        _n = n;
    }

    public void RemoveAt(int idx)
    {
        if ((uint)idx >= (uint)_n) ThrowIndex(idx);
        Array.Copy(_a, idx + 1, _a, idx, _n - idx - 1);
        _n--;
        if (RuntimeHelpers.IsReferenceOrContainsReferences<T>()) _a[_n] = default!;
    }

    public void AddRange(ReadOnlySpan<T> items)
    {
        Reserve(items.Length);
        items.CopyTo(_a.AsSpan(_n));
        _n += items.Length;
    }

    private void Grow(int min)
    {
        var nc = Math.Max(Math.Max(4, _a.Length * 2), min);
        Array.Resize(ref _a, nc);
    }

    public Span<T> AsSpan() => _a.AsSpan(0, _n);

    public Span<T> AsSpan(int start, int len) => _a.AsSpan(0, _n).Slice(start, len);

    public RVec<T> Clone()
    {
        var r = new RVec<T>(0) { _a = new T[Math.Max(_n, 4)], _n = _n };
        Array.Copy(_a, r._a, _n);
        return r;
    }

    public T[] ToArray() => AsSpan().ToArray();
}
