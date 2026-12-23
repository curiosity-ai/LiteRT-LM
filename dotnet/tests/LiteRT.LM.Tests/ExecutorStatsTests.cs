// Port of runtime/executor/executor_stats_test.cc.
//
// Port note: upstream's std::optional<ExecutorStats> (inactive profiling) is a null ExecutorStats here, and the
// ScopedLatency destructor is Dispose.
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class ExecutorStatsTests
{
    private static TimeSpan Ms(int ms) => TimeSpan.FromMilliseconds(ms);

    [Fact]
    public void AccumulateAndGetLatency()
    {
        var stats = new ExecutorStats();
        Assert.Equal(TimeSpan.Zero, stats.TotalLatency);
        Assert.Null(stats.GetLatency("Stage1"));

        stats.Accumulate("Stage1", Ms(10));
        stats.Accumulate("Stage2", Ms(20));

        Assert.Equal(Ms(10), stats.GetLatency("Stage1"));
        Assert.Equal(Ms(20), stats.GetLatency("Stage2"));
        Assert.Null(stats.GetLatency("NonExistent"));

        // Accumulation on duplicate key
        stats.Accumulate("Stage1", Ms(15));
        Assert.Equal(Ms(25), stats.GetLatency("Stage1"));
        Assert.Equal(2, stats.Latencies.Count);
    }

    [Fact]
    public void AccumulateAndGetMetric()
    {
        var stats = new ExecutorStats();
        Assert.Null(stats.GetMetric("num_tokens"));

        // int64_t metric
        stats.Accumulate("num_tokens", 5L);
        stats.Accumulate("num_tokens", 3L);
        var metric = stats.GetMetric("num_tokens");
        Assert.NotNull(metric);
        Assert.Equal(8, metric.Value.Int64Value);

        // double metric
        stats.Accumulate("throughput", 12.5);
        stats.Accumulate("throughput", 7.5);
        var doubleMetric = stats.GetMetric("throughput");
        Assert.NotNull(doubleMetric);
        Assert.Equal(20.0, doubleMetric.Value.DoubleValue);

        // Type mismatch skips update
        stats.Accumulate("num_tokens", 3.14);
        metric = stats.GetMetric("num_tokens");
        Assert.NotNull(metric);
        Assert.Equal(8, metric.Value.Int64Value);
    }

    [Fact]
    public void AccumulateStatHelpersWithOptional()
    {
        ExecutorStats? inactiveStats = null;
        ExecutorStats.AccumulateStat(inactiveStats, "Stage", Ms(10));
        ExecutorStats.AccumulateStat(inactiveStats, "Metric", 1L);
        Assert.Null(inactiveStats);

        ExecutorStats? activeStats = new ExecutorStats();
        ExecutorStats.AccumulateStat(activeStats, "Stage", Ms(10));
        ExecutorStats.AccumulateStat(activeStats, "Metric", 1L);
        Assert.Equal(Ms(10), activeStats.GetLatency("Stage"));
        Assert.Equal(1, activeStats.GetMetric("Metric")!.Value.Int64Value);
    }

    [Fact]
    public void ScopedLatencyWithOptional()
    {
        ExecutorStats? inactiveStats = null;
        using (new ScopedLatency(inactiveStats, "Stage"))
        {
            Thread.Sleep(2);
        }
        Assert.Null(inactiveStats);

        ExecutorStats? activeStats = new ExecutorStats();
        using (new ScopedLatency(activeStats, "Stage"))
        {
            Thread.Sleep(2);
        }
        Assert.NotNull(activeStats.GetLatency("Stage"));
        Assert.True(activeStats.GetLatency("Stage") >= Ms(1));
    }

    [Fact]
    public void StreamOperatorFormatting()
    {
        var emptyStats = new ExecutorStats();
        Assert.Empty(emptyStats.ToString());

        var stats = new ExecutorStats { ModuleName = "Embedding" };
        stats.Accumulate(ExecutorStats.TotalLatencyName, Ms(100));
        stats.Accumulate("Embedder lookup", Ms(20));
        stats.Accumulate("Text encoder inference", Ms(80));
        stats.Accumulate("(e2e) Embedding num tokens", 10L);

        var visionSubstats = new ExecutorStats { ModuleName = "Vision" };
        visionSubstats.Accumulate(ExecutorStats.TotalLatencyName, Ms(30));
        visionSubstats.Accumulate("Vision num images", 1L);
        stats.Substats.Add(visionSubstats);

        string output = stats.ToString();

        Assert.Contains("====== EMBEDDING STATS ======", output);
        Assert.Contains("Total Embedding latency [us]: 100000", output);
        Assert.Contains("(e2e) Embedding num tokens: 10", output);
        Assert.Contains("------ Embedding breakdown ------", output);
        Assert.Contains("Embedder lookup latency [us]: 20000 (20%)", output);
        Assert.Contains("Text encoder inference latency [us]: 80000 (80%)", output);
        Assert.Contains("====== VISION STATS ======", output);
        Assert.Contains("Total Vision latency [us]: 30000", output);
        Assert.Contains("Vision num images: 1", output);
    }

    [Fact]
    public void AccumulateLogitsStepIsSeparateFromPlainStep()
    {
        var stats = new ExecutorStats();
        Assert.Equal(0, stats.LogitsSteps);
        Assert.Equal(TimeSpan.Zero, stats.LogitsStepTime);

        stats.AccumulateLogitsStep(Ms(8));
        stats.AccumulateLogitsStep(Ms(9));

        Assert.Equal(2, stats.LogitsSteps);
        Assert.Equal(Ms(17), stats.LogitsStepTime);
        Assert.Equal(0, stats.PlainSteps);
        Assert.Equal(TimeSpan.Zero, stats.PlainStepTime);
    }

    [Fact]
    public void AccumulateMtpRoundAndPlainStep()
    {
        var stats = new ExecutorStats();
        Assert.Equal(0, stats.MtpRounds);
        Assert.Equal(0, stats.MtpNumDraftTokens);
        Assert.Equal(0, stats.MtpNumAcceptedTokens);
        Assert.Equal(0, stats.MtpEmittedTokens);
        Assert.Equal(0, stats.PlainSteps);
        Assert.Equal(TimeSpan.Zero, stats.MtpDraftingTime);
        Assert.Equal(TimeSpan.Zero, stats.MtpVerifyTime);
        Assert.Equal(TimeSpan.Zero, stats.MtpRoundTime);
        Assert.Equal(TimeSpan.Zero, stats.PlainStepTime);

        stats.AccumulateMtpRound(draftedTokens: 3, acceptedTokens: 2, emittedTokens: 3, draftingTime: Ms(11), verifyTime: Ms(10), roundTime: Ms(21));
        stats.AccumulateMtpRound(draftedTokens: 3, acceptedTokens: 3, emittedTokens: 5, draftingTime: Ms(12), verifyTime: Ms(10), roundTime: Ms(32));
        stats.AccumulatePlainStep(Ms(10));
        stats.AccumulatePlainStep(Ms(11));

        Assert.Equal(2, stats.MtpRounds);
        Assert.Equal(6, stats.MtpNumDraftTokens);
        Assert.Equal(5, stats.MtpNumAcceptedTokens);
        Assert.Equal(8, stats.MtpEmittedTokens);
        Assert.Equal(2, stats.PlainSteps);
        Assert.Equal(Ms(23), stats.MtpDraftingTime);
        Assert.Equal(Ms(20), stats.MtpVerifyTime);
        Assert.Equal(Ms(53), stats.MtpRoundTime);
        Assert.Equal(Ms(21), stats.PlainStepTime);

        Assert.Equal(-1, stats.GetMetricAsInt64("missing", -1));
        Assert.Equal(2.0, stats.GetMetricAsDouble(ExecutorStats.MtpRoundsMetric));
        Assert.Equal(-2.5, stats.GetMetricAsDouble("missing", -2.5));
    }

    [Fact]
    public void AccumulateMtpLenientAccepted()
    {
        var stats = new ExecutorStats();
        stats.AccumulateMtpLenientAccepted(0);
        // Zero is not recorded, so the metric only appears once a draft token was leniently accepted.
        Assert.Null(stats.GetMetric(ExecutorStats.MtpLenientAcceptedTokensMetric));
        stats.AccumulateMtpLenientAccepted(2);
        stats.AccumulateMtpLenientAccepted(0);
        stats.AccumulateMtpLenientAccepted(3);
        Assert.Equal(5, stats.MtpLenientAcceptedTokens);
    }

    [Fact]
    public void AccumulateDraftVerification()
    {
        var stats = new ExecutorStats();
        Assert.Equal(0, stats.DraftVerifications);
        Assert.Equal(0, stats.DraftVerifyPasses);
        Assert.Equal(0, stats.DraftVerifyDraftTokens);
        Assert.Equal(0, stats.DraftVerifyAcceptedTokens);
        Assert.Equal(0, stats.DraftVerifyEmittedTokens);
        Assert.Equal(TimeSpan.Zero, stats.DraftVerifyTime);

        stats.AccumulateDraftVerification(passes: 2, draftTokens: 20, acceptedTokens: 12, emittedTokens: 13, verifyTime: Ms(30));
        stats.AccumulateDraftVerification(passes: 1, draftTokens: 4, acceptedTokens: 4, emittedTokens: 4, verifyTime: Ms(12));

        Assert.Equal(2, stats.DraftVerifications);
        Assert.Equal(3, stats.DraftVerifyPasses);
        Assert.Equal(24, stats.DraftVerifyDraftTokens);
        Assert.Equal(16, stats.DraftVerifyAcceptedTokens);
        Assert.Equal(17, stats.DraftVerifyEmittedTokens);
        Assert.Equal(Ms(42), stats.DraftVerifyTime);
        // Draft verification is separate from decode steps.
        Assert.Equal(0, stats.PlainSteps);
        Assert.Equal(0, stats.MtpRounds);
    }

    [Fact]
    public void AccumulateDraftVerifyLenientAccepted()
    {
        var stats = new ExecutorStats();
        stats.AccumulateDraftVerifyLenientAccepted(0);
        // The metric is only recorded once a draft token has been leniently accepted.
        Assert.Null(stats.GetMetric(ExecutorStats.DraftVerifyLenientAcceptedTokensMetric));
        stats.AccumulateDraftVerifyLenientAccepted(2);
        stats.AccumulateDraftVerifyLenientAccepted(0);
        stats.AccumulateDraftVerifyLenientAccepted(3);
        Assert.Equal(5, stats.DraftVerifyLenientAcceptedTokens);
        // MTP rounds count their lenient accepts separately.
        Assert.Equal(0, stats.MtpLenientAcceptedTokens);
    }

    // ---- SubtractExecutorStatsTest ----

    [Fact]
    public void SubtractReturnsWhatWasAccumulatedBetweenSnapshots()
    {
        var stats = new ExecutorStats { ModuleName = ExecutorStats.LlmModuleName };
        stats.AccumulatePlainStep(Ms(10));
        stats.AccumulateMtpRound(draftedTokens: 3, acceptedTokens: 1, emittedTokens: 2, Ms(1), Ms(2), Ms(3));
        stats.AccumulateMtpLenientAccepted(1);
        stats.Accumulate("ratio", 0.25);
        var before = stats.Snapshot();

        stats.AccumulatePlainStep(Ms(5));
        stats.AccumulatePlainStep(Ms(6));
        stats.AccumulateDraftVerification(passes: 1, draftTokens: 4, acceptedTokens: 3, emittedTokens: 4, Ms(7));
        stats.Accumulate("ratio", 0.5);
        stats.Accumulate("new_zero", 0L);

        var difference = ExecutorStats.Subtract(stats, before);
        Assert.Equal(ExecutorStats.LlmModuleName, difference.ModuleName);
        Assert.Equal(2, difference.PlainSteps);
        Assert.Equal(Ms(11), difference.PlainStepTime);
        Assert.Equal(1, difference.DraftVerifications);
        Assert.Equal(3, difference.DraftVerifyAcceptedTokens);
        Assert.Equal(Ms(7), difference.DraftVerifyTime);
        Assert.Equal(0.5, difference.GetMetricAsDouble("ratio"));
        // New entries are kept as recorded, even zero ones.
        Assert.Equal(new MetricValue(0L), difference.GetMetric("new_zero"));
        // The MTP round and lenient accept happened before `before`.
        Assert.Null(difference.GetMetric(ExecutorStats.MtpRoundsMetric));
        Assert.Null(difference.GetLatency(ExecutorStats.MtpRoundTimeLatency));
        Assert.Null(difference.GetMetric(ExecutorStats.MtpLenientAcceptedTokensMetric));
    }

    [Fact]
    public void SubtractReturnsEmptyStatsForEqualSnapshots()
    {
        var stats = new ExecutorStats { ModuleName = "Embedding" };
        stats.AccumulatePlainStep(Ms(10));
        stats.Substats.Add(new ExecutorStats { ModuleName = "Vision" });
        stats.Substats[^1].Accumulate(ExecutorStats.TotalLatencyName, Ms(4));

        var difference = ExecutorStats.Subtract(stats, stats);
        Assert.Equal("Embedding", difference.ModuleName);
        Assert.Empty(difference.Latencies);
        Assert.Empty(difference.Metrics);
        Assert.Empty(difference.Substats);
    }

    [Fact]
    public void SubtractSubtractsSubstatsByModuleName()
    {
        var before = new ExecutorStats { ModuleName = "Embedding" };
        before.Substats.Add(new ExecutorStats { ModuleName = "Vision" });
        before.Substats[^1].Accumulate(ExecutorStats.TotalLatencyName, Ms(4));
        before.Substats.Add(new ExecutorStats { ModuleName = "Audio" });
        before.Substats[^1].Accumulate(ExecutorStats.TotalLatencyName, Ms(2));

        var after = before.Snapshot();
        // The substats of `after` are in another order, and one is new.
        (after.Substats[0], after.Substats[1]) = (after.Substats[1], after.Substats[0]);
        after.Substats[1].Accumulate(ExecutorStats.TotalLatencyName, Ms(3));
        after.Substats.Add(new ExecutorStats { ModuleName = "Text" });
        after.Substats[^1].Accumulate("tokens", 5L);

        var difference = ExecutorStats.Subtract(after, before);
        Assert.Equal(2, difference.Substats.Count);
        Assert.Equal("Vision", difference.Substats[0].ModuleName);
        Assert.Equal(Ms(3), difference.Substats[0].TotalLatency);
        Assert.Equal("Text", difference.Substats[1].ModuleName);
        Assert.Equal(5, difference.Substats[1].GetMetricAsInt64("tokens"));
    }

    [Fact]
    public void SubtractLeavesOutNewEmptySubstats()
    {
        var before = new ExecutorStats { ModuleName = "Embedding" };
        var after = before.Snapshot();
        after.Substats.Add(new ExecutorStats { ModuleName = "Vision" });

        var difference = ExecutorStats.Subtract(after, before);
        Assert.True(difference.IsEmpty);
    }

    // ---- Port additions ----

    [Fact]
    public void SubtractKeepsTheAfterValueOfAMetricWhoseTypeChanged()
    {
        // SubtractMetric: `after` if `before` holds the other type.
        var before = new ExecutorStats();
        before.Accumulate("m", 2L);
        var after = new ExecutorStats();
        after.Accumulate("m", 1.5);
        Assert.Equal(new MetricValue(1.5), ExecutorStats.Subtract(after, before).GetMetric("m"));
    }

    [Fact]
    public void SnapshotIsADeepCopy()
    {
        var stats = new ExecutorStats { ModuleName = "Embedding" };
        stats.Substats.Add(new ExecutorStats { ModuleName = "Vision" });
        var copy = stats.Snapshot();
        stats.Substats[0].Accumulate("n", 1L);
        Assert.True(copy.Substats[0].IsEmpty);
    }

    [Fact]
    public void StreamOperatorWritesDoublesLikeOstream()
    {
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.Accumulate("rate", 0.5);
        stats.Accumulate("whole", 20.0);
        stats.Accumulate("third", 1.0 / 3);
        stats.Accumulate("big", 1.5e10);
        Assert.Equal("\n====== LLM STATS ======\nrate: 0.5\nwhole: 20\nthird: 0.333333\nbig: 1.5e+10", stats.ToString());
    }
}
