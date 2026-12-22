// libstdc++'s std::sort (introsort) and heap algorithms (make_heap / push_heap / pop_heap / __adjust_heap).
// Port note: the samplers use the libc++ ports (LibcxxAlgorithms.cs), as LiteRT-LM's releases are libc++ builds; these
// are kept, with their g++ goldens, for libstdc++ builds of upstream.
// Port note: upstream's samplers order elements that compare equal however these algorithms leave them; they are
// reproduced so that ties resolve identically (std::sort is not stable).
namespace LiteRT.LM.Internal;

/// <summary>The comparator of a libstdc++ algorithm: <c>Less(a, b)</c> is <c>comp(a, b)</c>.</summary>
internal interface IStdLess<T>
{
    bool Less(in T a, in T b);
}

internal static class StdAlgorithms
{
    private const int SThreshold = 16;

    public static void Sort<T, TLess>(Span<T> s, TLess comp) where TLess : struct, IStdLess<T>
    {
        if (s.Length <= 1) return;
        IntrosortLoop(s, 2 * Lg(s.Length), comp);
        FinalInsertionSort(s, comp);
    }

    private static int Lg(int n) => 31 - int.LeadingZeroCount(n);

    private static void IntrosortLoop<T, TLess>(Span<T> s, int depthLimit, TLess comp) where TLess : struct, IStdLess<T>
    {
        int first = 0, last = s.Length;
        while (last - first > SThreshold)
        {
            if (depthLimit == 0)
            {
                var part = s[first..last];
                MakeHeap(part, comp);
                SortHeap(part, comp);
                return;
            }
            depthLimit--;
            int cut = first + UnguardedPartitionPivot(s[first..last], comp);
            IntrosortLoop(s[cut..last], depthLimit, comp);
            last = cut;
        }
    }

    private static int UnguardedPartitionPivot<T, TLess>(Span<T> s, TLess comp) where TLess : struct, IStdLess<T>
    {
        int mid = s.Length / 2;
        MoveMedianToFirst(s, 0, 1, mid, s.Length - 1, comp);
        // __unguarded_partition(first + 1, last, pivot = first).
        int f = 1, l = s.Length;
        while (true)
        {
            while (comp.Less(s[f], s[0])) f++;
            l--;
            while (comp.Less(s[0], s[l])) l--;
            if (!(f < l)) return f;
            (s[f], s[l]) = (s[l], s[f]);
            f++;
        }
    }

    private static void MoveMedianToFirst<T, TLess>(Span<T> s, int result, int a, int b, int c, TLess comp) where TLess : struct, IStdLess<T>
    {
        int pick;
        if (comp.Less(s[a], s[b]))
        {
            if (comp.Less(s[b], s[c])) pick = b;
            else if (comp.Less(s[a], s[c])) pick = c;
            else pick = a;
        }
        else if (comp.Less(s[a], s[c])) pick = a;
        else if (comp.Less(s[b], s[c])) pick = c;
        else pick = b;
        (s[result], s[pick]) = (s[pick], s[result]);
    }

    private static void FinalInsertionSort<T, TLess>(Span<T> s, TLess comp) where TLess : struct, IStdLess<T>
    {
        if (s.Length > SThreshold)
        {
            InsertionSort(s[..SThreshold], comp);
            for (int i = SThreshold; i < s.Length; i++) UnguardedLinearInsert(s, i, comp);
        }
        else InsertionSort(s, comp);
    }

    private static void InsertionSort<T, TLess>(Span<T> s, TLess comp) where TLess : struct, IStdLess<T>
    {
        for (int i = 1; i < s.Length; i++)
        {
            if (comp.Less(s[i], s[0]))
            {
                T val = s[i];
                s[..i].CopyTo(s[1..(i + 1)]);
                s[0] = val;
            }
            else UnguardedLinearInsert(s, i, comp);
        }
    }

    private static void UnguardedLinearInsert<T, TLess>(Span<T> s, int last, TLess comp) where TLess : struct, IStdLess<T>
    {
        T val = s[last];
        int next = last - 1;
        while (comp.Less(val, s[next]))
        {
            s[last] = s[next];
            last = next;
            next--;
        }
        s[last] = val;
    }

    /// <summary><c>std::nth_element(first, first + nth, last, comp)</c> (libstdc++ introselect).</summary>
    public static void NthElement<T, TLess>(Span<T> s, int nth, TLess comp) where TLess : struct, IStdLess<T>
    {
        if (s.Length == 0 || nth == s.Length) return;
        int first = 0, last = s.Length, depthLimit = 2 * Lg(s.Length);
        while (last - first > 3)
        {
            if (depthLimit == 0)
            {
                // __heap_select(first, nth + 1, last) then iter_swap(first, nth).
                var part = s[first..last];
                int middle = nth + 1 - first;
                MakeHeap(part[..middle], comp);
                for (int i = middle; i < part.Length; i++)
                    if (comp.Less(part[i], part[0]))
                    {
                        T value = part[i];
                        part[i] = part[0];
                        AdjustHeap(part[..middle], 0, middle, value, comp);
                    }
                (s[first], s[nth]) = (s[nth], s[first]);
                return;
            }
            depthLimit--;
            int cut = first + UnguardedPartitionPivot(s[first..last], comp);
            if (cut <= nth) first = cut;
            else last = cut;
        }
        InsertionSort(s[first..last], comp);
    }

    public static void PushHeapHole<T, TLess>(Span<T> h, int hole, int top, T value, TLess comp) where TLess : struct, IStdLess<T>
    {
        int parent = (hole - 1) / 2;
        while (hole > top && comp.Less(h[parent], value))
        {
            h[hole] = h[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        h[hole] = value;
    }

    public static void AdjustHeap<T, TLess>(Span<T> h, int hole, int len, T value, TLess comp) where TLess : struct, IStdLess<T>
    {
        int top = hole, second = hole;
        while (second < (len - 1) / 2)
        {
            second = 2 * (second + 1);
            if (comp.Less(h[second], h[second - 1])) second--;
            h[hole] = h[second];
            hole = second;
        }
        if ((len & 1) == 0 && second == (len - 2) / 2)
        {
            second = 2 * (second + 1);
            h[hole] = h[second - 1];
            hole = second - 1;
        }
        PushHeapHole(h, hole, top, value, comp);
    }

    public static void MakeHeap<T, TLess>(Span<T> h, TLess comp) where TLess : struct, IStdLess<T>
    {
        int len = h.Length;
        if (len < 2) return;
        for (int parent = (len - 2) / 2; ; parent--)
        {
            AdjustHeap(h, parent, len, h[parent], comp);
            if (parent == 0) return;
        }
    }

    /// <summary><c>std::push_heap(first, last)</c>: the new element is <c>h[^1]</c>.</summary>
    public static void PushHeap<T, TLess>(Span<T> h, TLess comp) where TLess : struct, IStdLess<T> =>
        PushHeapHole(h, h.Length - 1, 0, h[^1], comp);

    /// <summary><c>std::pop_heap(first, last)</c>: moves the top to <c>h[^1]</c>.</summary>
    public static void PopHeap<T, TLess>(Span<T> h, TLess comp) where TLess : struct, IStdLess<T>
    {
        if (h.Length > 1)
        {
            T value = h[^1];
            h[^1] = h[0];
            AdjustHeap(h[..^1], 0, h.Length - 1, value, comp);
        }
    }

    private static void SortHeap<T, TLess>(Span<T> h, TLess comp) where TLess : struct, IStdLess<T>
    {
        for (int last = h.Length; last > 1; last--) PopHeap(h[..last], comp);
    }
}
