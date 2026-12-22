// libc++'s std::sort, std::nth_element and heap algorithms (make_heap / push_heap / pop_heap / sort_heap), ported
// from LLVM 18's libc++ headers (__algorithm/sort.h, nth_element.h, make_heap.h, push_heap.h, pop_heap.h,
// sift_down.h, sort_heap.h, partial_sort.h).
// Port note: LiteRT-LM's released binaries are built with clang and libc++, so equal elements end up where these
// algorithms leave them (std::sort is not stable). Upstream calls them with lambda comparators, for which libc++ takes
// the generic paths ported here (not the branchless sorting networks or the bitset partition, which it uses only for
// arithmetic types with std::less / std::greater).
namespace LiteRT.LM.Internal;

internal static class LibcxxAlgorithms
{
    private const int InsertionSortLimit = 24;   // __introsort's __limit
    private const int NintherThreshold = 128;    // __introsort's __ninther_threshold

    /// <summary><c>std::sort(first, last, comp)</c>.</summary>
    public static void Sort<T, TLess>(Span<T> s, TLess comp) where TLess : struct, IStdLess<T>
    {
        // __sort_dispatch: depth limit 2·⌊log2 n⌋ (0 for an empty range).
        int depth = s.Length == 0 ? 0 : 2 * (31 - int.LeadingZeroCount(s.Length));
        Introsort(s, 0, s.Length, comp, depth, leftmost: true);
    }

    private static void Swap<T>(Span<T> s, int a, int b) => (s[a], s[b]) = (s[b], s[a]);

    /// <summary><c>__sort3</c>: returns the number of swaps.</summary>
    private static int Sort3<T, TLess>(Span<T> s, int x, int y, int z, TLess c) where TLess : struct, IStdLess<T>
    {
        if (!c.Less(s[y], s[x]))
        {
            if (!c.Less(s[z], s[y])) return 0;
            Swap(s, y, z);
            if (c.Less(s[y], s[x]))
            {
                Swap(s, x, y);
                return 2;
            }
            return 1;
        }
        if (c.Less(s[z], s[y]))
        {
            Swap(s, x, z);
            return 1;
        }
        Swap(s, x, y);
        if (c.Less(s[z], s[y]))
        {
            Swap(s, y, z);
            return 2;
        }
        return 1;
    }

    private static void Sort4<T, TLess>(Span<T> s, int x1, int x2, int x3, int x4, TLess c) where TLess : struct, IStdLess<T>
    {
        Sort3(s, x1, x2, x3, c);
        if (c.Less(s[x4], s[x3]))
        {
            Swap(s, x3, x4);
            if (c.Less(s[x3], s[x2]))
            {
                Swap(s, x2, x3);
                if (c.Less(s[x2], s[x1])) Swap(s, x1, x2);
            }
        }
    }

    private static void Sort5<T, TLess>(Span<T> s, int x1, int x2, int x3, int x4, int x5, TLess c) where TLess : struct, IStdLess<T>
    {
        Sort4(s, x1, x2, x3, x4, c);
        if (c.Less(s[x5], s[x4]))
        {
            Swap(s, x4, x5);
            if (c.Less(s[x4], s[x3]))
            {
                Swap(s, x3, x4);
                if (c.Less(s[x3], s[x2]))
                {
                    Swap(s, x2, x3);
                    if (c.Less(s[x2], s[x1])) Swap(s, x1, x2);
                }
            }
        }
    }

    private static void InsertionSort<T, TLess>(Span<T> s, int first, int last, TLess c) where TLess : struct, IStdLess<T>
    {
        if (first == last) return;
        for (int i = first + 1; i != last; i++)
        {
            int j = i - 1;
            if (c.Less(s[i], s[j]))
            {
                T t = s[i];
                int k = j;
                j = i;
                do
                {
                    s[j] = s[k];
                    j = k;
                } while (j != first && c.Less(t, s[--k]));
                s[j] = t;
            }
        }
    }

    /// <summary><c>__insertion_sort_unguarded</c>: an element at <c>first − 1</c> bounds the downward scan.</summary>
    private static void InsertionSortUnguarded<T, TLess>(Span<T> s, int first, int last, TLess c) where TLess : struct, IStdLess<T>
    {
        if (first == last) return;
        for (int i = first + 1; i != last; i++)
        {
            int j = i - 1;
            if (c.Less(s[i], s[j]))
            {
                T t = s[i];
                int k = j;
                j = i;
                do
                {
                    s[j] = s[k];
                    j = k;
                } while (c.Less(t, s[--k]));
                s[j] = t;
            }
        }
    }

    /// <summary><c>__insertion_sort_incomplete</c>: true if the range ended up sorted (gives up after 8 moves).</summary>
    private static bool InsertionSortIncomplete<T, TLess>(Span<T> s, int first, int last, TLess c) where TLess : struct, IStdLess<T>
    {
        switch (last - first)
        {
            case 0:
            case 1:
                return true;
            case 2:
                if (c.Less(s[last - 1], s[first])) Swap(s, first, last - 1);
                return true;
            case 3:
                Sort3(s, first, first + 1, last - 1, c);
                return true;
            case 4:
                Sort4(s, first, first + 1, first + 2, last - 1, c);
                return true;
            case 5:
                Sort5(s, first, first + 1, first + 2, first + 3, last - 1, c);
                return true;
        }
        int jj = first + 2;
        Sort3(s, first, first + 1, jj, c);
        const int limit = 8;
        int count = 0;
        for (int i = jj + 1; i != last; i++)
        {
            if (c.Less(s[i], s[jj]))
            {
                T t = s[i];
                int k = jj;
                int j = i;
                do
                {
                    s[j] = s[k];
                    j = k;
                } while (j != first && c.Less(t, s[--k]));
                s[j] = t;
                if (++count == limit) return ++i == last;
            }
            jj = i;
        }
        return true;
    }

    /// <summary><c>__partition_with_equals_on_right</c>: returns the pivot position and whether nothing was swapped.</summary>
    private static (int Pivot, bool AlreadyPartitioned) PartitionWithEqualsOnRight<T, TLess>(Span<T> s, int first, int last, TLess c)
        where TLess : struct, IStdLess<T>
    {
        int begin = first;
        T pivot = s[first];
        do
        {
            ++first;
        } while (c.Less(s[first], pivot));
        if (begin == first - 1)
        {
            while (first < last && !c.Less(s[--last], pivot)) { }
        }
        else
        {
            do
            {
                --last;
            } while (!c.Less(s[last], pivot));
        }
        bool alreadyPartitioned = first >= last;
        while (first < last)
        {
            Swap(s, first, last);
            do
            {
                ++first;
            } while (c.Less(s[first], pivot));
            do
            {
                --last;
            } while (!c.Less(s[last], pivot));
        }
        int pivotPos = first - 1;
        if (begin != pivotPos) s[begin] = s[pivotPos];
        s[pivotPos] = pivot;
        return (pivotPos, alreadyPartitioned);
    }

    /// <summary><c>__partition_with_equals_on_left</c>: returns the start of the part greater than the pivot.</summary>
    private static int PartitionWithEqualsOnLeft<T, TLess>(Span<T> s, int first, int last, TLess c) where TLess : struct, IStdLess<T>
    {
        int begin = first;
        T pivot = s[first];
        if (c.Less(pivot, s[last - 1]))
        {
            do
            {
                ++first;
            } while (!c.Less(pivot, s[first]));
        }
        else
        {
            while (++first < last && !c.Less(pivot, s[first])) { }
        }
        if (first < last)
        {
            do
            {
                --last;
            } while (c.Less(pivot, s[last]));
        }
        while (first < last)
        {
            Swap(s, first, last);
            do
            {
                ++first;
            } while (!c.Less(pivot, s[first]));
            do
            {
                --last;
            } while (c.Less(pivot, s[last]));
        }
        int pivotPos = first - 1;
        if (begin != pivotPos) s[begin] = s[pivotPos];
        s[pivotPos] = pivot;
        return first;
    }

    private static void Introsort<T, TLess>(Span<T> s, int first, int last, TLess c, int depth, bool leftmost) where TLess : struct, IStdLess<T>
    {
        while (true)
        {
            int len = last - first;
            switch (len)
            {
                case 0:
                case 1:
                    return;
                case 2:
                    if (c.Less(s[last - 1], s[first])) Swap(s, first, last - 1);
                    return;
                case 3:
                    Sort3(s, first, first + 1, last - 1, c);
                    return;
                case 4:
                    Sort4(s, first, first + 1, first + 2, last - 1, c);
                    return;
                case 5:
                    Sort5(s, first, first + 1, first + 2, first + 3, last - 1, c);
                    return;
            }
            if (len < InsertionSortLimit)
            {
                if (leftmost) InsertionSort(s, first, last, c);
                else InsertionSortUnguarded(s, first, last, c);
                return;
            }
            if (depth == 0)
            {
                // __partial_sort(first, last, last): heap sort.
                var part = s[first..last];
                MakeHeap(part, c);
                SortHeap(part, c);
                return;
            }
            --depth;
            int half = len / 2;
            if (len > NintherThreshold)
            {
                Sort3(s, first, first + half, last - 1, c);
                Sort3(s, first + 1, first + (half - 1), last - 2, c);
                Sort3(s, first + 2, first + (half + 1), last - 3, c);
                Sort3(s, first + (half - 1), first + half, first + (half + 1), c);
                Swap(s, first, first + half);
            }
            else
            {
                Sort3(s, first + half, first, last - 1, c);
            }
            if (!leftmost && !c.Less(s[first - 1], s[first]))
            {
                first = PartitionWithEqualsOnLeft(s, first, last, c);
                continue;
            }
            var (i, alreadyPartitioned) = PartitionWithEqualsOnRight(s, first, last, c);
            if (alreadyPartitioned)
            {
                bool fs = InsertionSortIncomplete(s, first, i, c);
                if (InsertionSortIncomplete(s, i + 1, last, c))
                {
                    if (fs) return;
                    last = i;
                    continue;
                }
                if (fs)
                {
                    first = i + 1;
                    continue;
                }
            }
            Introsort(s, first, i, c, depth, leftmost);
            leftmost = false;
            first = i + 1;
        }
    }

    // ---- heaps -----------------------------------------------------------------------------------------------------

    /// <summary><c>__sift_down(first, comp, len, first + start)</c>.</summary>
    private static void SiftDown<T, TLess>(Span<T> h, TLess c, int len, int start) where TLess : struct, IStdLess<T>
    {
        int child = start;
        if (len < 2 || (len - 2) / 2 < child) return;
        child = 2 * child + 1;
        if (child + 1 < len && c.Less(h[child], h[child + 1])) child++;
        if (c.Less(h[child], h[start])) return;
        T top = h[start];
        do
        {
            h[start] = h[child];
            start = child;
            if ((len - 2) / 2 < child) break;
            child = 2 * child + 1;
            if (child + 1 < len && c.Less(h[child], h[child + 1])) child++;
        } while (!c.Less(h[child], top));
        h[start] = top;
    }

    /// <summary><c>__floyd_sift_down</c>: moves the larger child up until a leaf; returns the hole.</summary>
    private static int FloydSiftDown<T, TLess>(Span<T> h, TLess c, int len) where TLess : struct, IStdLess<T>
    {
        int hole = 0, child = 0;
        while (true)
        {
            int childI = hole + child + 1; // __child_i += __child + 1 (child_i equals hole here)
            child = 2 * child + 1;
            if (child + 1 < len && c.Less(h[childI], h[childI + 1]))
            {
                childI++;
                child++;
            }
            h[hole] = h[childI];
            hole = childI;
            if (child > (len - 2) / 2) return hole;
        }
    }

    /// <summary><c>__sift_up(first, last, comp, len)</c>: sifts up the element at <c>len − 1</c>.</summary>
    private static void SiftUp<T, TLess>(Span<T> h, int len, TLess c) where TLess : struct, IStdLess<T>
    {
        if (len <= 1) return;
        int last = len - 1;
        int l = (len - 2) / 2;
        if (c.Less(h[l], h[last]))
        {
            T t = h[last];
            do
            {
                h[last] = h[l];
                last = l;
                if (l == 0) break;
                l = (l - 1) / 2;
            } while (c.Less(h[l], t));
            h[last] = t;
        }
    }

    /// <summary><c>std::make_heap(first, last, comp)</c>.</summary>
    public static void MakeHeap<T, TLess>(Span<T> h, TLess c) where TLess : struct, IStdLess<T>
    {
        int n = h.Length;
        if (n > 1)
            for (int start = (n - 2) / 2; start >= 0; --start) SiftDown(h, c, n, start);
    }

    /// <summary><c>std::push_heap(first, last, comp)</c>: the new element is <c>h[^1]</c>.</summary>
    public static void PushHeap<T, TLess>(Span<T> h, TLess c) where TLess : struct, IStdLess<T> => SiftUp(h, h.Length, c);

    /// <summary><c>std::pop_heap(first, last, comp)</c>: moves the top to <c>h[^1]</c>.</summary>
    public static void PopHeap<T, TLess>(Span<T> h, TLess c) where TLess : struct, IStdLess<T>
    {
        int len = h.Length;
        if (len <= 1) return;
        T top = h[0];
        int hole = FloydSiftDown(h, c, len);
        int last = len - 1;
        if (hole == last)
        {
            h[hole] = top;
        }
        else
        {
            h[hole] = h[last];
            hole++;
            h[last] = top;
            SiftUp(h, hole, c);
        }
    }

    /// <summary><c>std::sort_heap(first, last, comp)</c>.</summary>
    public static void SortHeap<T, TLess>(Span<T> h, TLess c) where TLess : struct, IStdLess<T>
    {
        for (int n = h.Length; n > 1; n--) PopHeap(h[..n], c);
    }

    // ---- nth_element -----------------------------------------------------------------------------------------------

    /// <summary><c>std::nth_element(first, first + nth, last, comp)</c>.</summary>
    public static void NthElement<T, TLess>(Span<T> s, int nth, TLess c) where TLess : struct, IStdLess<T>
    {
        if (nth == s.Length) return;
        int first = 0, last = s.Length;
        const int limit = 7;
        while (true)
        {
            if (nth == last) return;
            int len = last - first;
            switch (len)
            {
                case 0:
                case 1:
                    return;
                case 2:
                    if (c.Less(s[last - 1], s[first])) Swap(s, first, last - 1);
                    return;
                case 3:
                    Sort3(s, first, first + 1, last - 1, c);
                    return;
            }
            if (len <= limit)
            {
                SelectionSort(s, first, last, c);
                return;
            }
            int m = first + len / 2;
            int lm1 = last - 1;
            int nSwaps = Sort3(s, first, m, lm1, c);
            int i = first, j = lm1;
            bool restart = false;
            if (!c.Less(s[i], s[m]))
            {
                if (FindGuard(s, i, ref j, m, c))
                {
                    Swap(s, i, j);
                    ++nSwaps;
                }
                else
                {
                    ++i;
                    j = last;
                    if (!c.Less(s[first], s[--j]))
                    {
                        while (true)
                        {
                            if (i == j) return;
                            if (c.Less(s[first], s[i]))
                            {
                                Swap(s, i, j);
                                ++nSwaps;
                                ++i;
                                break;
                            }
                            ++i;
                        }
                    }
                    if (i == j) return;
                    while (true)
                    {
                        while (!c.Less(s[first], s[i])) ++i;
                        do
                        {
                            --j;
                        } while (c.Less(s[first], s[j]));
                        if (i >= j) break;
                        Swap(s, i, j);
                        ++nSwaps;
                        ++i;
                    }
                    if (nth < i) return;
                    first = i;
                    restart = true;
                }
            }
            if (restart) continue;
            ++i;
            if (i < j)
            {
                while (true)
                {
                    while (c.Less(s[i], s[m])) ++i;
                    do
                    {
                        --j;
                    } while (!c.Less(s[j], s[m]));
                    if (i >= j) break;
                    Swap(s, i, j);
                    ++nSwaps;
                    if (m == i) m = j;
                    ++i;
                }
            }
            if (i != m && c.Less(s[m], s[i]))
            {
                Swap(s, i, m);
                ++nSwaps;
            }
            if (nth == i) return;
            if (nSwaps == 0)
            {
                if (nth < i)
                {
                    j = m = first;
                    bool sorted = false;
                    while (true)
                    {
                        if (++j == i) { sorted = true; break; }
                        if (c.Less(s[j], s[m])) break;
                        m = j;
                    }
                    if (sorted) return;
                }
                else
                {
                    j = m = i;
                    bool sorted = false;
                    while (true)
                    {
                        if (++j == last) { sorted = true; break; }
                        if (c.Less(s[j], s[m])) break;
                        m = j;
                    }
                    if (sorted) return;
                }
            }
            if (nth < i) last = i;
            else first = i + 1;
        }
    }

    /// <summary><c>__nth_element_find_guard</c>.</summary>
    private static bool FindGuard<T, TLess>(Span<T> s, int i, ref int j, int m, TLess c) where TLess : struct, IStdLess<T>
    {
        while (true)
        {
            if (i == --j) return false;
            if (c.Less(s[j], s[m])) return true;
        }
    }

    /// <summary><c>__selection_sort</c> (with <c>__min_element</c>: the first smallest).</summary>
    private static void SelectionSort<T, TLess>(Span<T> s, int first, int last, TLess c) where TLess : struct, IStdLess<T>
    {
        for (int lm1 = last - 1; first != lm1; ++first)
        {
            int min = first;
            for (int k = first + 1; k < last; k++)
                if (c.Less(s[k], s[min])) min = k;
            if (min != first) Swap(s, first, min);
        }
    }
}
