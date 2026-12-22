// Checks the libstdc++ algorithm ports (Internal/StdAlgorithms.cs) against results recorded from g++ 13
// (tools/golden/std_algorithms_golden.cc): equal elements must end up in the same order.
using System.Text.Json;
using LiteRT.LM.Internal;
using Xunit;

namespace LiteRT.LM.Tests;

public class StdAlgorithmsTests
{
    private readonly struct Desc(int[] values) : IStdLess<int>
    {
        public bool Less(in int a, in int b) => values[a] > values[b];
    }

    [Fact]
    public void SortAndNthElementMatchLibstdcxx()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "std", "std_algorithms.json")));
        int n = 0;
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            var values = c.GetProperty("values").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int k = c.GetProperty("k").GetInt32();
            var sorted = Enumerable.Range(0, values.Length).ToArray();
            StdAlgorithms.Sort(sorted.AsSpan(), new Desc(values));
            Assert.Equal(c.GetProperty("sorted").EnumerateArray().Select(e => e.GetInt32()), sorted);
            var nth = Enumerable.Range(0, values.Length).ToArray();
            StdAlgorithms.NthElement(nth.AsSpan(), k, new Desc(values));
            Assert.Equal(c.GetProperty("nth").EnumerateArray().Select(e => e.GetInt32()), nth);
            n++;
        }
        Assert.True(n > 100);
    }
}
