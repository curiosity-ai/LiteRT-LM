// Port of llguidance-1.9.1/src/earley/perf.rs (PerfTimer, ParserPerfCounters, num_with_commas).

using System.Diagnostics;
using System.Text;

namespace LiteRT.LM.LLGuidance.Earley;

public sealed class PerfTimer(string name)
{
    private long _maxTimeUs;
    private long _timeUs;
    private long _numCalls;

    public string Name { get; } = name;

    public (long MaxTimeUs, long TimeUs, long NumCalls) Get() =>
        (Interlocked.Read(ref _maxTimeUs), Interlocked.Read(ref _timeUs), Interlocked.Read(ref _numCalls));

    /// <summary>Record a duration measured from <see cref="Stopwatch.GetTimestamp"/>.</summary>
    public void RecordSince(long t0) => Record(Stopwatch.GetElapsedTime(t0));

    public void Record(TimeSpan d)
    {
        var us = (long)(d.Ticks / 10);
        long cur;
        while (us > (cur = Interlocked.Read(ref _maxTimeUs)) && Interlocked.CompareExchange(ref _maxTimeUs, us, cur) != cur) { }
        Interlocked.Add(ref _timeUs, us);
        Interlocked.Increment(ref _numCalls);
    }

    public override string ToString()
    {
        var (maxTimeUs, timeUs, numCalls) = Get();
        var avg = timeUs / Math.Max(1, numCalls);
        return $"{Name}: avg:{Perf.NumWithCommas(avg)}μs calls:{Perf.NumWithCommas(numCalls)} max:{Perf.NumWithCommas(maxTimeUs)}μs total:{Perf.NumWithCommas(timeUs / 1000)}ms";
    }
}

public sealed class ParserPerfCounters
{
    public readonly PerfTimer ForceBytes = new("force_bytes");
    public readonly PerfTimer ForceBytesEmpty = new("force_bytes_empty");
    public readonly PerfTimer TmpCounter = new("tmp_counter");
    public readonly PerfTimer TokenizeFf = new("tokenize_ff");
    public readonly PerfTimer ComputeBias = new("compute_bias");
    public readonly PerfTimer ComputeMask = new("compute_mask");
    public readonly PerfTimer Precompute = new("precompute");

    public List<PerfTimer> Counters() => [ForceBytes, ForceBytesEmpty, TokenizeFf, ComputeBias, ComputeMask, TmpCounter, Precompute];

    public override string ToString()
    {
        var sb = new StringBuilder();
        foreach (var c in Counters()) sb.Append(c).Append('\n');
        return sb.ToString();
    }
}

public static class Perf
{
    public static string NumWithCommas(long x)
    {
        var s = x.ToString(System.Globalization.CultureInfo.InvariantCulture);
        var offset = s.Length % 3;
        var result = new StringBuilder();
        for (var i = 0; i < s.Length; i++)
        {
            if (i != 0 && i >= offset && (i - offset) % 3 == 0) result.Append(',');
            result.Append(s[i]);
        }
        return result.ToString();
    }
}
