// Port of runtime/executor/executor_stats.{h,cc}: the executor's metrics (counters) and latencies by name, in the order
// they were first recorded, with the plain / logits step, MTP round and draft verification accumulators and
// SubtractExecutorStats.
//
// Port note: upstream's MetricValue is a variant of int64 and double; the accumulators here only record int64 counters.
namespace LiteRT.LM.Executor;

/// <summary>Port of <c>ExecutorStats</c>.</summary>
public sealed class ExecutorStats
{
    /// <summary>The latency name of the total execution latency (kTotalLatency).</summary>
    public const string TotalLatencyName = "Total";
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

    public string ModuleName { get; init; } = "LLM";

    /// <summary>The counters by name, in the order they were first recorded.</summary>
    public List<KeyValuePair<string, long>> Metrics { get; } = [];

    /// <summary>The latencies by name, in the order they were first recorded.</summary>
    public List<KeyValuePair<string, TimeSpan>> Latencies { get; } = [];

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

    /// <summary>Port of <c>Accumulate(name, value)</c>.</summary>
    public void Accumulate(string name, long value)
    {
        for (int i = 0; i < Metrics.Count; i++)
            if (Metrics[i].Key == name)
            {
                Metrics[i] = new(name, Metrics[i].Value + value);
                return;
            }
        Metrics.Add(new(name, value));
    }

    /// <summary>The counter <paramref name="name"/>, or 0 if it was never recorded (GetMetricAsInt64).</summary>
    public long GetMetric(string name)
    {
        foreach (var (k, v) in Metrics) if (k == name) return v;
        return 0;
    }

    /// <summary>The latency <paramref name="name"/>, or zero (GetLatencyOrZero).</summary>
    public TimeSpan GetLatency(string name)
    {
        foreach (var (k, v) in Latencies) if (k == name) return v;
        return TimeSpan.Zero;
    }

    /// <summary>Whether the counter <paramref name="name"/> was recorded (GetMetric(name).has_value()).</summary>
    public bool HasMetric(string name)
    {
        foreach (var (k, _) in Metrics) if (k == name) return true;
        return false;
    }

    /// <summary>Whether no metric or latency was recorded (empty).</summary>
    public bool IsEmpty => Metrics.Count == 0 && Latencies.Count == 0;

    /// <summary>Port of <c>GetTotalLatency</c>.</summary>
    public TimeSpan TotalLatency => GetLatency(TotalLatencyName);

    public long PlainSteps => GetMetric(PlainStepsMetric);
    public TimeSpan PlainStepTime => GetLatency(PlainStepTimeLatency);
    public long LogitsSteps => GetMetric(LogitsStepsMetric);
    public TimeSpan LogitsStepTime => GetLatency(LogitsStepTimeLatency);
    public long MtpRounds => GetMetric(MtpRoundsMetric);
    public long MtpNumDraftTokens => GetMetric(MtpNumDraftTokensMetric);
    public long MtpNumAcceptedTokens => GetMetric(MtpNumAcceptedTokensMetric);
    public long MtpEmittedTokens => GetMetric(MtpEmittedTokensMetric);
    public long MtpModeSwitches => GetMetric(MtpModeSwitchesMetric);
    public long MtpLenientAcceptedTokens => GetMetric(MtpLenientAcceptedTokensMetric);
    public long DraftVerifications => GetMetric(DraftVerificationsMetric);
    public long DraftVerifyPasses => GetMetric(DraftVerifyPassesMetric);
    public long DraftVerifyDraftTokens => GetMetric(DraftVerifyDraftTokensMetric);
    public long DraftVerifyAcceptedTokens => GetMetric(DraftVerifyAcceptedTokensMetric);
    public long DraftVerifyEmittedTokens => GetMetric(DraftVerifyEmittedTokensMetric);
    public long DraftVerifyLenientAcceptedTokens => GetMetric(DraftVerifyLenientAcceptedTokensMetric);

    public void AccumulatePlainStep(TimeSpan t)
    {
        Accumulate(PlainStepsMetric, 1);
        Accumulate(PlainStepTimeLatency, t);
    }

    public void AccumulateLogitsStep(TimeSpan t)
    {
        Accumulate(LogitsStepsMetric, 1);
        Accumulate(LogitsStepTimeLatency, t);
    }

    /// <summary>Port of <c>AccumulateMtpRound</c>.</summary>
    public void AccumulateMtpRound(long draftedTokens, long acceptedTokens, long emittedTokens, TimeSpan draftingTime, TimeSpan verifyTime,
        TimeSpan roundTime)
    {
        Accumulate(MtpRoundsMetric, 1);
        Accumulate(MtpNumDraftTokensMetric, draftedTokens);
        Accumulate(MtpNumAcceptedTokensMetric, acceptedTokens);
        Accumulate(MtpEmittedTokensMetric, emittedTokens);
        Accumulate(MtpDraftingTimeLatency, draftingTime);
        Accumulate(MtpVerifyTimeLatency, verifyTime);
        Accumulate(MtpRoundTimeLatency, roundTime);
    }

    /// <summary>Port of <c>AccumulateMtpLenientAccepted</c>.</summary>
    public void AccumulateMtpLenientAccepted(long lenientAcceptedTokens)
    {
        if (lenientAcceptedTokens <= 0) return;
        Accumulate(MtpLenientAcceptedTokensMetric, lenientAcceptedTokens);
    }

    /// <summary>Port of <c>AccumulateDraftVerification</c>.</summary>
    public void AccumulateDraftVerification(long passes, long draftTokens, long acceptedTokens, long emittedTokens, TimeSpan verifyTime)
    {
        Accumulate(DraftVerificationsMetric, 1);
        Accumulate(DraftVerifyPassesMetric, passes);
        Accumulate(DraftVerifyDraftTokensMetric, draftTokens);
        Accumulate(DraftVerifyAcceptedTokensMetric, acceptedTokens);
        Accumulate(DraftVerifyEmittedTokensMetric, emittedTokens);
        Accumulate(DraftVerifyTimeLatency, verifyTime);
    }

    /// <summary>Port of <c>AccumulateDraftVerifyLenientAccepted</c>.</summary>
    public void AccumulateDraftVerifyLenientAccepted(long lenientAcceptedTokens)
    {
        if (lenientAcceptedTokens <= 0) return;
        Accumulate(DraftVerifyLenientAcceptedTokensMetric, lenientAcceptedTokens);
    }

    /// <summary>A copy of the current values.</summary>
    public ExecutorStats Snapshot()
    {
        var s = new ExecutorStats { ModuleName = ModuleName };
        s.Metrics.AddRange(Metrics);
        s.Latencies.AddRange(Latencies);
        return s;
    }

    /// <summary>Port of <c>SubtractExecutorStats</c>: what accumulated between <paramref name="before"/> and
    /// <paramref name="after"/>: the entries <paramref name="before"/> does not have, and the changed ones.</summary>
    public static ExecutorStats Subtract(ExecutorStats after, ExecutorStats before)
    {
        var d = new ExecutorStats { ModuleName = after.ModuleName };
        foreach (var (k, v) in after.Latencies)
        {
            int i = before.Latencies.FindIndex(e => e.Key == k);
            if (i < 0) d.Latencies.Add(new(k, v));
            else if (v != before.Latencies[i].Value) d.Latencies.Add(new(k, v - before.Latencies[i].Value));
        }
        foreach (var (k, v) in after.Metrics)
        {
            int i = before.Metrics.FindIndex(e => e.Key == k);
            if (i < 0) d.Metrics.Add(new(k, v));
            else if (v != before.Metrics[i].Value) d.Metrics.Add(new(k, v - before.Metrics[i].Value));
        }
        return d;
    }
}
