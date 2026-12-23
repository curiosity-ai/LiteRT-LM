// Port of regex-syntax-0.8.9/src/hir/interval.rs (IntervalSet, Interval, Bound).
//
// Port note: both bound types (char and u8) are represented as uint; the interval type supplies the bound's
// min/max/increment/decrement through static abstract members (char skips the surrogate gap D800-DFFF).

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public interface IInterval<TSelf> : IEquatable<TSelf>, IComparable<TSelf> where TSelf : struct, IInterval<TSelf>
{
    uint Lower { get; }
    uint Upper { get; }

    static abstract TSelf CreateRaw(uint lower, uint upper);
    static abstract uint MinBound { get; }
    static abstract uint MaxBound { get; }
    static abstract uint Increment(uint b);
    static abstract uint Decrement(uint b);

    /// <summary>Append the simple case folding of this range to <paramref name="ranges"/>.</summary>
    void CaseFoldSimple(List<TSelf> ranges);
}

internal static class Interval
{
    public static TI Create<TI>(uint lower, uint upper) where TI : struct, IInterval<TI> =>
        lower <= upper ? TI.CreateRaw(lower, upper) : TI.CreateRaw(upper, lower);

    public static TI? Union<TI>(TI a, TI b) where TI : struct, IInterval<TI>
    {
        if (!IsContiguous(a, b)) return null;
        return Create<TI>(Math.Min(a.Lower, b.Lower), Math.Max(a.Upper, b.Upper));
    }

    public static TI? Intersect<TI>(TI a, TI b) where TI : struct, IInterval<TI>
    {
        var lower = Math.Max(a.Lower, b.Lower);
        var upper = Math.Min(a.Upper, b.Upper);
        return lower <= upper ? Create<TI>(lower, upper) : null;
    }

    public static (TI?, TI?) Difference<TI>(TI a, TI other) where TI : struct, IInterval<TI>
    {
        if (IsSubset(a, other)) return (null, null);
        if (IsIntersectionEmpty(a, other)) return (a, null);
        var addLower = other.Lower > a.Lower;
        var addUpper = other.Upper < a.Upper;
        if (!(addLower || addUpper)) throw new InvalidOperationException("interval difference");
        TI? r0 = null, r1 = null;
        if (addLower) r0 = Create<TI>(a.Lower, TI.Decrement(other.Lower));
        if (addUpper)
        {
            var range = Create<TI>(TI.Increment(other.Upper), a.Upper);
            if (r0 is null) r0 = range;
            else r1 = range;
        }
        return (r0, r1);
    }

    public static bool IsContiguous<TI>(TI a, TI b) where TI : struct, IInterval<TI>
    {
        var upper = Math.Min(a.Upper, b.Upper);
        var sat = upper == uint.MaxValue ? upper : upper + 1;
        return Math.Max(a.Lower, b.Lower) <= sat;
    }

    public static bool IsIntersectionEmpty<TI>(TI a, TI b) where TI : struct, IInterval<TI> =>
        Math.Max(a.Lower, b.Lower) > Math.Min(a.Upper, b.Upper);

    public static bool IsSubset<TI>(TI a, TI b) where TI : struct, IInterval<TI> =>
        b.Lower <= a.Lower && a.Lower <= b.Upper && b.Lower <= a.Upper && a.Upper <= b.Upper;
}

/// <summary>A canonical (sorted, non-overlapping, non-adjacent) set of intervals.</summary>
public sealed class IntervalSet<TI> : IEquatable<IntervalSet<TI>> where TI : struct, IInterval<TI>
{
    private readonly List<TI> _ranges;

    // Whether this set is known to be closed under simple case folding (avoids re-folding).
    private bool _folded;

    public IntervalSet(IEnumerable<TI> intervals)
    {
        _ranges = [.. intervals];
        _folded = _ranges.Count == 0;
        Canonicalize();
    }

    private IntervalSet(List<TI> ranges, bool folded)
    {
        _ranges = ranges;
        _folded = folded;
    }

    public IntervalSet<TI> Clone() => new([.. _ranges], _folded);

    public void Push(TI interval)
    {
        // regex-syntax 0.8.9: append and re-canonicalize.
        _ranges.Add(interval);
        Canonicalize();
        // We don't know whether the new interval is case folded, so conservatively assume the set no longer is.
        _folded = false;
    }

    public IReadOnlyList<TI> Intervals => _ranges;

    public void CaseFoldSimple()
    {
        if (_folded) return;
        var len = _ranges.Count;
        for (var i = 0; i < len; i++) _ranges[i].CaseFoldSimple(_ranges);
        Canonicalize();
        _folded = true;
    }

    public void Union(IntervalSet<TI> other)
    {
        if (other._ranges.Count == 0 || RangesEqual(other)) return;
        _ranges.AddRange(other._ranges);
        Canonicalize();
        _folded = _folded && other._folded;
    }

    public void Intersect(IntervalSet<TI> other)
    {
        if (_ranges.Count == 0) return;
        if (other._ranges.Count == 0)
        {
            _ranges.Clear();
            _folded = true;
            return;
        }
        var drainEnd = _ranges.Count;
        var a = 0;
        var b = 0;
        while (true)
        {
            if (Interval.Intersect(_ranges[a], other._ranges[b]) is { } ab) _ranges.Add(ab);
            if (_ranges[a].Upper < other._ranges[b].Upper)
            {
                if (++a >= drainEnd) break;
            }
            else
            {
                if (++b >= other._ranges.Count) break;
            }
        }
        _ranges.RemoveRange(0, drainEnd);
        _folded = _folded && other._folded;
    }

    public void Difference(IntervalSet<TI> other)
    {
        if (_ranges.Count == 0 || other._ranges.Count == 0) return;
        var drainEnd = _ranges.Count;
        int a = 0, b = 0;
        while (a < drainEnd && b < other._ranges.Count)
        {
            if (other._ranges[b].Upper < _ranges[a].Lower)
            {
                b++;
                continue;
            }
            if (_ranges[a].Upper < other._ranges[b].Lower)
            {
                _ranges.Add(_ranges[a]);
                a++;
                continue;
            }
            var range = _ranges[a];
            var skip = false;
            while (b < other._ranges.Count && !Interval.IsIntersectionEmpty(range, other._ranges[b]))
            {
                var oldRange = range;
                var (r1, r2) = Interval.Difference(range, other._ranges[b]);
                if (r1 is null && r2 is null)
                {
                    a++;
                    skip = true;
                    break;
                }
                if (r1 is not null && r2 is not null)
                {
                    _ranges.Add(r1.Value);
                    range = r2.Value;
                }
                else
                {
                    range = (r1 ?? r2)!.Value;
                }
                if (other._ranges[b].Upper > oldRange.Upper) break;
                b++;
            }
            if (skip) continue;
            _ranges.Add(range);
            a++;
        }
        while (a < drainEnd)
        {
            _ranges.Add(_ranges[a]);
            a++;
        }
        _ranges.RemoveRange(0, drainEnd);
        _folded = _folded && other._folded;
    }

    public void SymmetricDifference(IntervalSet<TI> other)
    {
        var intersection = Clone();
        intersection.Intersect(other);
        Union(other);
        Difference(intersection);
    }

    public void Negate()
    {
        if (_ranges.Count == 0)
        {
            _ranges.Add(Interval.Create<TI>(TI.MinBound, TI.MaxBound));
            _folded = true;
            return;
        }
        var drainEnd = _ranges.Count;
        if (_ranges[0].Lower > TI.MinBound) _ranges.Add(Interval.Create<TI>(TI.MinBound, TI.Decrement(_ranges[0].Lower)));
        for (var i = 1; i < drainEnd; i++)
        {
            var lower = TI.Increment(_ranges[i - 1].Upper);
            var upper = TI.Decrement(_ranges[i].Lower);
            _ranges.Add(Interval.Create<TI>(lower, upper));
        }
        if (_ranges[drainEnd - 1].Upper < TI.MaxBound)
            _ranges.Add(Interval.Create<TI>(TI.Increment(_ranges[drainEnd - 1].Upper), TI.MaxBound));
        _ranges.RemoveRange(0, drainEnd);
        // Port note: Rust leaves `folded` unchanged here.
    }

    private void Canonicalize()
    {
        if (IsCanonical()) return;
        _ranges.Sort();
        var canonicalIndex = 0;
        for (var nextIndex = 1; nextIndex < _ranges.Count; nextIndex++)
        {
            var u = Interval.Union(_ranges[canonicalIndex], _ranges[nextIndex]);
            if (u is { } union)
            {
                _ranges[canonicalIndex] = union;
            }
            else
            {
                canonicalIndex++;
                if (canonicalIndex != nextIndex) _ranges[canonicalIndex] = _ranges[nextIndex];
            }
        }
        _ranges.RemoveRange(canonicalIndex + 1, _ranges.Count - canonicalIndex - 1);
    }

    private bool IsCanonical()
    {
        for (var i = 0; i + 1 < _ranges.Count; i++)
        {
            if (_ranges[i].CompareTo(_ranges[i + 1]) >= 0) return false;
            if (Interval.IsContiguous(_ranges[i], _ranges[i + 1])) return false;
        }
        return true;
    }

    private bool RangesEqual(IntervalSet<TI> other)
    {
        if (_ranges.Count != other._ranges.Count) return false;
        for (var i = 0; i < _ranges.Count; i++)
            if (!_ranges[i].Equals(other._ranges[i])) return false;
        return true;
    }

    public bool Equals(IntervalSet<TI>? other) => other is not null && RangesEqual(other);

    public override bool Equals(object? obj) => obj is IntervalSet<TI> o && Equals(o);

    public override int GetHashCode()
    {
        var h = new HashCode();
        foreach (var r in _ranges) h.Add(r);
        return h.ToHashCode();
    }
}
