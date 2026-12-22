// Checks the libc++ algorithm ports (Internal/LibcxxAlgorithms.cs) against results recorded from libc++ 18
// (tools/golden/libcxx_algorithms_golden.cc): equal elements must end up in the same order.
using System.Text.Json;
using LiteRT.LM.Internal;
using Xunit;

namespace LiteRT.LM.Tests;

public class LibcxxAlgorithmsTests
{
    private readonly struct Desc(int[] values) : IStdLess<int>
    {
        public bool Less(in int a, in int b) => values[a] > values[b];
    }

    private static uint _state;

    private static uint Next()
    {
        _state = unchecked(_state * 1664525u + 1013904223u);
        return _state >> 8;
    }

    [Fact]
    public void MatchLibcxx()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "std", "libcxx_algorithms.json")));
        int[] Ints(JsonElement c, string name) => [.. c.GetProperty(name).EnumerateArray().Select(e => e.GetInt32())];
        _state = 2024;
        int cases = 0;
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            int n = c.GetProperty("n").GetInt32(), range = c.GetProperty("range").GetInt32();
            var values = new int[n];
            for (int i = 0; i < n; i++) values[i] = (int)(Next() % (uint)range);
            int k = (int)(Next() % (uint)(n + 1));
            Assert.Equal(c.GetProperty("k").GetInt32(), k);
            var desc = new Desc(values);
            string where = $"n={n} range={range} k={k}";

            var sorted = Enumerable.Range(0, n).ToArray();
            LibcxxAlgorithms.Sort(sorted.AsSpan(), desc);
            Assert.True(Ints(c, "sorted").SequenceEqual(sorted), $"sort, {where}");

            var nth = Enumerable.Range(0, n).ToArray();
            LibcxxAlgorithms.NthElement(nth.AsSpan(), k, desc);
            Assert.True(Ints(c, "nth").SequenceEqual(nth), $"nth_element, {where}");

            var heap = new List<int>();
            int hk = Math.Max(1, k);
            for (int i = 0; i < n; i++)
            {
                if (heap.Count < hk)
                {
                    heap.Add(i);
                    if (heap.Count == hk) LibcxxAlgorithms.MakeHeap(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(heap), desc);
                }
                else if (values[i] > values[heap[0]])
                {
                    var h = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(heap);
                    LibcxxAlgorithms.PopHeap(h, desc);
                    h[^1] = i;
                    LibcxxAlgorithms.PushHeap(h, desc);
                }
            }
            if (heap.Count < hk) LibcxxAlgorithms.MakeHeap(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(heap), desc);
            Assert.True(Ints(c, "heap").SequenceEqual(heap), $"heap, {where}");
            LibcxxAlgorithms.SortHeap(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(heap), desc);
            Assert.True(Ints(c, "sort_heap").SequenceEqual(heap), $"sort_heap, {where}");
            cases++;
        }
        Assert.Equal(88, cases);
    }
}
