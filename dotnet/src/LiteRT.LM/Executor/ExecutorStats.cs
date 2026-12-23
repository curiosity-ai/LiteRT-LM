// Port of runtime/executor/executor_stats.{h,cc}: an executor's (or submodule's) latencies and metrics by name, in the
// order they were first recorded, with its submodule stats; the plain / logits step, MTP round and draft verification
// accumulators, the stream operator (ToString), SubtractExecutorStats, AccumulateStat and ScopedLatency.
using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>MetricValue</c> (<c>std::variant&lt;int64_t, double&gt;</c>): an int64 or a double metric.</summary>
public readonly struct MetricValue : IEquatable<MetricValue>
{
    private readonly long _int64;
    private readonly double _double;

    public MetricValue(long value)
    {
        _int64 = value;
        Index = 0;
    }

    public MetricValue(double value)
    {
        _double = value;
        Index = 1;
    }

    /// <summary>The variant's <c>index()</c>: 0 for int64, 1 for double.</summary>
    public int Index { get; }

    public bool IsInt64 => Index == 0;
    public bool IsDouble => Index == 1;

    /// <summary><c>std::get&lt;int64_t&gt;</c>.</summary>
    public long Int64Value => IsInt64 ? _int64 : throw new InvalidOperationException("The metric holds a double (bad_variant_access).");

    /// <summary><c>std::get&lt;double&gt;</c>.</summary>
    public double DoubleValue => IsDouble ? _double : throw new InvalidOperationException("The metric holds an int64 (bad_variant_access).");

    public static implicit operator MetricValue(long value) => new(value);
    public static implicit operator MetricValue(double value) => new(value);

    /// <summary>The variant's <c>operator==</c>: same alternative and equal values (so a NaN double differs from
    /// itself, like in C++).</summary>
    public bool Equals(MetricValue other) => Index == other.Index && (IsInt64 ? _int64 == other._int64 : _double == other._double);

    public override bool Equals(object? obj) => obj is MetricValue other && Equals(other);
    public override int GetHashCode() => IsInt64 ? HashCode.Combine(0, _int64) : HashCode.Combine(1, _double);
    public static bool operator ==(MetricValue a, MetricValue b) => a.Equals(b);
    public static bool operator !=(MetricValue a, MetricValue b) => !a.Equals(b);

    /// <summary>The value as <c>std::ostream</c> writes it: the integer, or the double in the default (<c>%g</c>)
    /// format.</summary>
    public override string ToString() => IsInt64 ? _int64.ToString(CultureInfo.InvariantCulture) : ExecutorStats.FormatOstreamDouble(_double);
}

/// <summary>Port of <c>ExecutorStats</c>: latency and metrics statistics for an executor or submodule.</summary>
public sealed class ExecutorStats
{
    /// <summary>kTotalLatency: the latency name of the total execution latency.</summary>
    public const string TotalLatencyName = "Total";
    /// <summary>kLlmModuleName.</summary>
    public const string LlmModuleName = "LLM";
    public const string PlainStepsMetric = "plain_steps";
    public const string LogitsStepsMetric = "logits_steps";
    public const string MtpRoundsMetric = "mtp_rounds";
    public const string MtpNumDraftTokensMetric = "mtp_num_draft_tokens";
    public const string MtpNumAcceptedTokensMetric = "mtp_num_accepted_tokens";
    public const string MtpEmittedTokensMetric = "mtp_emitted_tokens";
    public const string MtpModeSwitchesMetric = "mtp_mode_switches";
    public const string MtpLenientAcceptedTokensMetric = "mtp_lenient_accepted_tokens";
    public const string MtpDraftingTimeLatency = "mtp_drafting_time";
    public const string MtpVerifyTimeLatency = "mtp_verify_time";
    public const string MtpRoundTimeLatency = "mtp_round_time";
    public const string PlainStepTimeLatency = "plain_step_time";
    public const string LogitsStepTimeLatency = "logits_step_time";
    public const string DraftVerificationsMetric = "draft_verifications";
    public const string DraftVerifyPassesMetric = "draft_verify_passes";
    public const string DraftVerifyDraftTokensMetric = "draft_verify_draft_tokens";
    public const string DraftVerifyAcceptedTokensMetric = "draft_verify_accepted_tokens";
    public const string DraftVerifyEmittedTokensMetric = "draft_verify_emitted_tokens";
    public const string DraftVerifyLenientAcceptedTokensMetric = "draft_verify_lenient_accepted_tokens";
    public const string DraftVerifyTimeLatency = "draft_verify_time";

    /// <summary>module_name (empty by default, like upstream).</summary>
    public string ModuleName { get; set; } = "";

    /// <summary>Latency records by stage / operation, in the order they were first recorded. The total execution
    /// latency is stored under <see cref="TotalLatencyName"/>.</summary>
    public List<KeyValuePair<string, TimeSpan>> Latencies { get; } = [];

    /// <summary>Key-value metrics (counts, tokens, throughputs, etc.), in the order they were first recorded.</summary>
    public List<KeyValuePair<string, MetricValue>> Metrics { get; } = [];

    /// <summary>Submodule stats (e.g. Vision / Audio stats within Embedding).</summary>
    public List<ExecutorStats> Substats { get; } = [];

    /// <summary>Port of <c>empty()</c>: whether no latency, metric or substat is recorded.</summary>
    public bool IsEmpty => Latencies.Count == 0 && Metrics.Count == 0 && Substats.Count == 0;

    /// <summary>Port of <c>Accumulate(name, duration)</c>.</summary>
    public void Accumulate(string name, TimeSpan duration)
    {
        for (int i = 0; i < Latencies.Count; i++)
            if (Latencies[i].Key == name)
            {
                Latencies[i] = new(name, Latencies[i].Value + duration);
                return;
            }
        Latencies.Add(new(name, duration));
    }

    /// <summary>Port of <c>Accumulate(name, value)</c>: a value of the other type than the recorded one is skipped
    /// (upstream logs a warning).</summary>
    public void Accumulate(string name, MetricValue value)
    {
        for (int i = 0; i < Metrics.Count; i++)
        {
            if (Metrics[i].Key != name) continue;
            var existing = Metrics[i].Value;
            if (existing.Index != value.Index)
            {
                // Port note: ABSL_LOG(WARNING) is a trace warning here (the port has no logging library).
                Trace.TraceWarning($"Metric '{name}' recorded with mismatched type (existing index {existing.Index}, new index " +
                                   $"{value.Index}); skipping update.");
            }
            else
            {
                Metrics[i] = new(name, existing.IsInt64 ? new MetricValue(existing.Int64Value + value.Int64Value)
                    : new MetricValue(existing.DoubleValue + value.DoubleValue));
            }
            return;
        }
        Metrics.Add(new(name, value));
    }

    /// <summary>Port of <c>GetLatency</c>: the latency <paramref name="name"/>, or null.</summary>
    public TimeSpan? GetLatency(string name)
    {
        foreach (var (k, v) in Latencies) if (k == name) return v;
        return null;
    }

    /// <summary>Port of <c>GetMetric</c>: the metric <paramref name="name"/>, or null.</summary>
    public MetricValue? GetMetric(string name)
    {
        foreach (var (k, v) in Metrics) if (k == name) return v;
        return null;
    }

    /// <summary>Port of <c>GetMetricAsInt64</c>: <paramref name="defaultValue"/> when absent or a double.</summary>
    public long GetMetricAsInt64(string name, long defaultValue = 0) =>
        GetMetric(name) is { IsInt64: true } metric ? metric.Int64Value : defaultValue;

    /// <summary>Port of <c>GetMetricAsDouble</c>: an int64 metric is converted; <paramref name="defaultValue"/> when
    /// absent.</summary>
    public double GetMetricAsDouble(string name, double defaultValue = 0.0) => GetMetric(name) switch
    {
        { IsDouble: true } metric => metric.DoubleValue,
        { IsInt64: true } metric => metric.Int64Value,
        _ => defaultValue,
    };

    /// <summary>Port of <c>GetLatencyOrZero</c>.</summary>
    public TimeSpan GetLatencyOrZero(string name) => GetLatency(name) ?? TimeSpan.Zero;

    /// <summary>Port of <c>GetTotalLatency</c>.</summary>
    public TimeSpan TotalLatency => GetLatencyOrZero(TotalLatencyName);

    public long MtpRounds => GetMetricAsInt64(MtpRoundsMetric);
    public long MtpNumDraftTokens => GetMetricAsInt64(MtpNumDraftTokensMetric);
    public long MtpNumAcceptedTokens => GetMetricAsInt64(MtpNumAcceptedTokensMetric);
    public long MtpEmittedTokens => GetMetricAsInt64(MtpEmittedTokensMetric);
    public long PlainSteps => GetMetricAsInt64(PlainStepsMetric);
    public long LogitsSteps => GetMetricAsInt64(LogitsStepsMetric);
    public long MtpModeSwitches => GetMetricAsInt64(MtpModeSwitchesMetric);
    public TimeSpan MtpDraftingTime => GetLatencyOrZero(MtpDraftingTimeLatency);
    public TimeSpan MtpVerifyTime => GetLatencyOrZero(MtpVerifyTimeLatency);
    public TimeSpan MtpRoundTime => GetLatencyOrZero(MtpRoundTimeLatency);
    public TimeSpan PlainStepTime => GetLatencyOrZero(PlainStepTimeLatency);
    public TimeSpan LogitsStepTime => GetLatencyOrZero(LogitsStepTimeLatency);
    public long MtpLenientAcceptedTokens => GetMetricAsInt64(MtpLenientAcceptedTokensMetric);
    public long DraftVerifications => GetMetricAsInt64(DraftVerificationsMetric);
    public long DraftVerifyPasses => GetMetricAsInt64(DraftVerifyPassesMetric);
    public long DraftVerifyDraftTokens => GetMetricAsInt64(DraftVerifyDraftTokensMetric);
    public long DraftVerifyAcceptedTokens => GetMetricAsInt64(DraftVerifyAcceptedTokensMetric);
    public long DraftVerifyEmittedTokens => GetMetricAsInt64(DraftVerifyEmittedTokensMetric);
    public long DraftVerifyLenientAcceptedTokens => GetMetricAsInt64(DraftVerifyLenientAcceptedTokensMetric);
    public TimeSpan DraftVerifyTime => GetLatencyOrZero(DraftVerifyTimeLatency);

    /// <summary>Port of <c>AccumulateMtpRound</c>.</summary>
    public void AccumulateMtpRound(long draftedTokens, long acceptedTokens, long emittedTokens, TimeSpan draftingTime, TimeSpan verifyTime,
        TimeSpan roundTime)
    {
        Accumulate(MtpRoundsMetric, 1L);
        Accumulate(MtpNumDraftTokensMetric, draftedTokens);
        Accumulate(MtpNumAcceptedTokensMetric, acceptedTokens);
        Accumulate(MtpEmittedTokensMetric, emittedTokens);
        Accumulate(MtpDraftingTimeLatency, draftingTime);
        Accumulate(MtpVerifyTimeLatency, verifyTime);
        Accumulate(MtpRoundTimeLatency, roundTime);
    }

    /// <summary>Port of <c>AccumulatePlainStep</c>.</summary>
    public void AccumulatePlainStep(TimeSpan stepTime)
    {
        Accumulate(PlainStepsMetric, 1L);
        Accumulate(PlainStepTimeLatency, stepTime);
    }

    /// <summary>Port of <c>AccumulateLogitsStep</c>.</summary>
    public void AccumulateLogitsStep(TimeSpan stepTime)
    {
        Accumulate(LogitsStepsMetric, 1L);
        Accumulate(LogitsStepTimeLatency, stepTime);
    }

    /// <summary>Port of <c>AccumulateMtpLenientAccepted</c>: no-op if <paramref name="lenientAcceptedTokens"/> &lt;= 0.</summary>
    public void AccumulateMtpLenientAccepted(long lenientAcceptedTokens)
    {
        if (lenientAcceptedTokens <= 0) return;
        Accumulate(MtpLenientAcceptedTokensMetric, lenientAcceptedTokens);
    }

    /// <summary>Port of <c>AccumulateDraftVerification</c>.</summary>
    public void AccumulateDraftVerification(long passes, long draftTokens, long acceptedTokens, long emittedTokens, TimeSpan verifyTime)
    {
        Accumulate(DraftVerificationsMetric, 1L);
        Accumulate(DraftVerifyPassesMetric, passes);
        Accumulate(DraftVerifyDraftTokensMetric, draftTokens);
        Accumulate(DraftVerifyAcceptedTokensMetric, acceptedTokens);
        Accumulate(DraftVerifyEmittedTokensMetric, emittedTokens);
        Accumulate(DraftVerifyTimeLatency, verifyTime);
    }

    /// <summary>Port of <c>AccumulateDraftVerifyLenientAccepted</c>: no-op if <paramref name="lenientAcceptedTokens"/>
    /// &lt;= 0.</summary>
    public void AccumulateDraftVerifyLenientAccepted(long lenientAcceptedTokens)
    {
        if (lenientAcceptedTokens <= 0) return;
        Accumulate(DraftVerifyLenientAcceptedTokensMetric, lenientAcceptedTokens);
    }

    /// <summary>A deep copy (upstream copies the struct by value).</summary>
    public ExecutorStats Snapshot()
    {
        var s = new ExecutorStats { ModuleName = ModuleName };
        s.Latencies.AddRange(Latencies);
        s.Metrics.AddRange(Metrics);
        foreach (var sub in Substats) s.Substats.Add(sub.Snapshot());
        return s;
    }

    /// <summary>Port of <c>SubtractExecutorStats</c>: the stats accumulated between two snapshots of the same stats:
    /// each latency, metric and substat of <paramref name="after"/> minus its value in <paramref name="before"/>.
    /// Entries that didn't change are left out, so the result reads like stats that started empty at
    /// <paramref name="before"/>; substats are matched by module name. All values must be sums, as
    /// <see cref="Accumulate(string, MetricValue)"/> records them.</summary>
    public static ExecutorStats Subtract(ExecutorStats after, ExecutorStats before)
    {
        var difference = new ExecutorStats { ModuleName = after.ModuleName };
        foreach (var (name, duration) in after.Latencies)
        {
            var beforeDuration = before.GetLatency(name);
            if (beforeDuration is null) difference.Latencies.Add(new(name, duration));
            else if (duration != beforeDuration.Value) difference.Latencies.Add(new(name, duration - beforeDuration.Value));
        }
        foreach (var (name, value) in after.Metrics)
        {
            var beforeValue = before.GetMetric(name);
            if (beforeValue is null) difference.Metrics.Add(new(name, value));
            else if (value != beforeValue.Value) difference.Metrics.Add(new(name, SubtractMetric(value, beforeValue.Value)));
        }
        foreach (var afterSub in after.Substats)
        {
            var beforeSub = before.Substats.Find(sub => sub.ModuleName == afterSub.ModuleName);
            if (beforeSub is null)
            {
                if (!afterSub.IsEmpty) difference.Substats.Add(afterSub.Snapshot());
                continue;
            }
            var subDifference = Subtract(afterSub, beforeSub);
            if (!subDifference.IsEmpty) difference.Substats.Add(subDifference);
        }
        return difference;
    }

    /// <summary>Returns <c>after - before</c>, or <paramref name="after"/> if <paramref name="before"/> holds the other
    /// type.</summary>
    private static MetricValue SubtractMetric(MetricValue after, MetricValue before)
    {
        if (after.Index != before.Index) return after;
        return after.IsInt64 ? new MetricValue(after.Int64Value - before.Int64Value) : new MetricValue(after.DoubleValue - before.DoubleValue);
    }

    /// <summary>Port of <c>AccumulateStat(optional&lt;ExecutorStats&gt;&amp;, name, duration)</c>: accumulates into
    /// <paramref name="stats"/> if profiling is active (non-null).</summary>
    public static void AccumulateStat(ExecutorStats? stats, string name, TimeSpan duration) => stats?.Accumulate(name, duration);

    /// <summary>Port of <c>AccumulateStat(optional&lt;ExecutorStats&gt;&amp;, name, value)</c>.</summary>
    public static void AccumulateStat(ExecutorStats? stats, string name, MetricValue value) => stats?.Accumulate(name, value);

    /// <summary>Port of <c>operator&lt;&lt;(std::ostream&amp;, const ExecutorStats&amp;)</c>.</summary>
    public override string ToString()
    {
        var os = new StringBuilder();
        Write(os, this);
        return os.ToString();
    }

    private static void Write(StringBuilder os, ExecutorStats stats)
    {
        if (stats.IsEmpty) return;
        os.Append("\n====== ").Append(stats.ModuleName.ToUpperInvariant()).Append(" STATS ======");
        var totalLat = stats.TotalLatency;
        if (totalLat > TimeSpan.Zero)
            os.Append("\nTotal ").Append(stats.ModuleName).Append(" latency [us]: ").Append(ToInt64Microseconds(totalLat).ToString(CultureInfo.InvariantCulture));
        foreach (var (label, val) in stats.Metrics) os.Append('\n').Append(label).Append(": ").Append(val.ToString());
        bool hasBreakdown = stats.Latencies.Exists(l => l.Key != TotalLatencyName);
        if (hasBreakdown)
        {
            os.Append("\n------ ").Append(stats.ModuleName).Append(" breakdown ------");
            foreach (var (label, duration) in stats.Latencies)
            {
                if (label == TotalLatencyName) continue;
                os.Append('\n').Append(label).Append(" latency [us]: ").Append(ToInt64Microseconds(duration).ToString(CultureInfo.InvariantCulture));
                if (totalLat > TimeSpan.Zero) os.Append(" (").Append(FormatOstreamDouble(SafePercentage(duration, totalLat))).Append("%)");
            }
        }
        foreach (var sub in stats.Substats) Write(os, sub);
    }

    private static double SafePercentage(TimeSpan part, TimeSpan total) =>
        total <= TimeSpan.Zero ? 0.0 : (double)part.Ticks / total.Ticks * 100.0;

    /// <summary><c>absl::ToInt64Microseconds</c>: whole microseconds, truncated toward zero.</summary>
    internal static long ToInt64Microseconds(TimeSpan duration) => duration.Ticks / TimeSpan.TicksPerMicrosecond;

    /// <summary>A double as <c>std::ostream</c> writes it by default (<c>%g</c>, 6 significant digits).</summary>
    internal static string FormatOstreamDouble(double value)
    {
        if (double.IsNaN(value)) return double.IsNegative(value) ? "-nan" : "nan";
        if (double.IsInfinity(value)) return value < 0 ? "-inf" : "inf";
        return value.ToString("G6", CultureInfo.InvariantCulture).Replace('E', 'e');
    }
}

/// <summary>Port of <c>ScopedLatency</c>: accumulates the time until <see cref="Dispose"/> into the stats under its
/// name; with null stats (profiling inactive) timing is skipped.</summary>
/// <remarks>Port note: the RAII destructor is <see cref="Dispose"/> (<c>using var scoped = new ScopedLatency(...)</c>).</remarks>
public struct ScopedLatency : IDisposable
{
    private ExecutorStats? _stats;
    private readonly string _name;
    private readonly long _startTimestamp;

    public ScopedLatency(ExecutorStats? stats, string name = ExecutorStats.TotalLatencyName)
    {
        _stats = stats;
        _name = name;
        _startTimestamp = stats is not null ? Stopwatch.GetTimestamp() : 0;
    }

    public void Dispose()
    {
        if (_stats is null) return;
        _stats.Accumulate(_name, Stopwatch.GetElapsedTime(_startTimestamp));
        _stats = null;
    }
}
