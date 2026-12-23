// Ports of the BenchmarkInfo tests of runtime/engine/io_types_test.cc, and of the benchmark tests of
// runtime/core/engine_advanced_impl_test.cc (CreateEngine_WithBenchmark), runtime/core/tasks_test.cc (Prefill / Decode
// with benchmark, run here through a session of the real executor instead of the fake executors),
// runtime/framework/resource_management/execution_manager_test.cc (GetMutableBenchmarkInfo) and
// runtime/conversation/conversation_test.cc (GetBenchmarkInfo, FilterChannelContentFromKvCacheInBenchmark, ...).
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class BenchmarkInfoTests
{
    private static BenchmarkParams GetBenchmarkParams() => new() { NumPrefillTokens = 100, NumDecodeTokens = 100 };

    private static string Name(BenchmarkInfo.InitPhase phase) => BenchmarkInfo.InitPhaseToString(phase);

    private static void AssertInternal(Action action) => Assert.Equal(StatusCode.Internal, Assert.Throws<LiteRtLmException>(action).Code);

    // --- Init phases ---

    [Fact]
    public void AddAndGetInitPhases()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets);
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
        Thread.Sleep(50);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
        Thread.Sleep(50);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.ModelAssets);

        var phases = info.GetInitPhases();
        Assert.Equal(2, phases.Count);
        Assert.True(phases[Name(BenchmarkInfo.InitPhase.Tokenizer)] > TimeSpan.FromMilliseconds(50));
        Assert.True(phases[Name(BenchmarkInfo.InitPhase.ModelAssets)] > TimeSpan.FromMilliseconds(100));
    }

    [Fact]
    public void AddInitPhaseTwice()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets);
        // Starting the same phase twice should fail.
        AssertInternal(() => info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets));
        // Ending a phase that has not started should fail.
        AssertInternal(() => info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer));
    }

    [Fact]
    public void CanDoInitPhaseRecord()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.ModelAssets, TimeSpan.FromMilliseconds(50));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Tokenizer, TimeSpan.FromMilliseconds(100));
        Assert.Equal(TimeSpan.FromMilliseconds(50), info.GetInitPhases()[Name(BenchmarkInfo.InitPhase.ModelAssets)]);
        Assert.Equal(TimeSpan.FromMilliseconds(100), info.GetInitPhases()[Name(BenchmarkInfo.InitPhase.Tokenizer)]);
    }

    [Fact]
    public void AddInitPhaseError()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        // Recording the same phase twice should fail.
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.ModelAssets, TimeSpan.FromMilliseconds(50));
        var e = Assert.Throws<LiteRtLmException>(() => info.InitPhaseRecord(BenchmarkInfo.InitPhase.ModelAssets, TimeSpan.FromMilliseconds(50)));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Phase Init Model assets already recorded with duration 50ms.", e.Message);
    }

    // --- Turns ---

    [Fact]
    public void AddPrefillTurn()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimePrefillTurnStart();
        info.TimePrefillTurnEnd(100);
        info.TimePrefillTurnStart();
        info.TimePrefillTurnEnd(200);
        Assert.Equal(2, info.GetTotalPrefillTurns());
    }

    [Fact]
    public void AddPrefillTurnError()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimePrefillTurnStart();
        // Starting the prefill turn twice should fail.
        AssertInternal(info.TimePrefillTurnStart);
        info.TimePrefillTurnEnd(100);
        // Ending a prefill turn that has not started should fail.
        AssertInternal(() => info.TimePrefillTurnEnd(200));
    }

    [Fact]
    public void AddDecodeTurn()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeDecodeTurnStart();
        info.TimeDecodeTurnEnd(100);
        info.TimeDecodeTurnStart();
        info.TimeDecodeTurnEnd(200);
        Assert.Equal(2, info.GetTotalDecodeTurns());
    }

    [Fact]
    public void AddDecodeTurnError()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeDecodeTurnStart();
        AssertInternal(info.TimeDecodeTurnStart);
        info.TimeDecodeTurnEnd(100);
        AssertInternal(() => info.TimeDecodeTurnEnd(200));
    }

    [Fact]
    public void AddTextToTokenIdsTurn()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeTextToTokenIdsStart();
        info.TimeTextToTokenIdsEnd(10);
        info.TimeTextToTokenIdsStart();
        info.TimeTextToTokenIdsEnd(20);
        Assert.Equal(2, info.GetTotalTextToTokenIdsTurns());
    }

    [Fact]
    public void AddTextToTokenIdsTurnError()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeTextToTokenIdsStart();
        AssertInternal(info.TimeTextToTokenIdsStart);
        info.TimeTextToTokenIdsEnd(10);
        AssertInternal(() => info.TimeTextToTokenIdsEnd(20));
    }

    [Fact]
    public void GetTurnOutOfRange()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        var e = Assert.Throws<LiteRtLmException>(() => info.GetPrefillTurn(0));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Equal("Prefill turn index 0 is out of bounds. Total prefill turns: 0", e.Message);
        Assert.Equal(StatusCode.OutOfRange, Assert.Throws<LiteRtLmException>(() => info.GetDecodeTurn(-1)).Code);
        Assert.Equal(StatusCode.OutOfRange, Assert.Throws<LiteRtLmException>(() => info.GetTextToTokenIdsTurn(0)).Code);
        Assert.Equal(0.0, info.GetPrefillTokensPerSec(0));
        Assert.Equal(0.0, info.GetDecodeTokensPerSec(3));
    }

    // --- Marks ---

    [Fact]
    public void AddMarks()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeMarkDelta("sampling");
        Thread.Sleep(200);
        long beforeSecondMark = System.Diagnostics.Stopwatch.GetTimestamp();
        info.TimeMarkDelta("sampling");
        Thread.Sleep(200);
        info.TimeMarkDelta("sampling");
        var sinceSecondMark = System.Diagnostics.Stopwatch.GetElapsedTime(beforeSecondMark);
        Assert.Single(info.GetMarkDurations());
        // The duration between the 2nd and 3rd calls, not since the 1st call.
        Assert.True(info.GetMarkDurations()["sampling"] > TimeSpan.FromMilliseconds(200) - TimeSpan.FromMilliseconds(1));
        Assert.True(info.GetMarkDurations()["sampling"] <= sinceSecondMark + TimeSpan.FromMilliseconds(50));
    }

    [Fact]
    public void AddTwoMarks()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeMarkDelta("tokenize");
        info.TimeMarkDelta("sampling");
        Thread.Sleep(50);
        info.TimeMarkDelta("sampling");
        Thread.Sleep(50);
        info.TimeMarkDelta("tokenize");
        Assert.Equal(2, info.GetMarkDurations().Count);
        Assert.True(info.GetMarkDurations()["sampling"] > TimeSpan.FromMilliseconds(50));
        Assert.True(info.GetMarkDurations()["tokenize"] > TimeSpan.FromMilliseconds(100));
    }

    // --- Time to first token / init time ---

    [Fact]
    public void GetTimeToFirstTokenInvalid()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimePrefillTurnStart();
        info.TimePrefillTurnEnd(100);
        Assert.Equal(0.0, info.GetTimeToFirstToken());
    }

    [Fact]
    public void GetTimeToFirstTokenValid()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        // Simulating prefilling 100 tokens takes > 100ms.
        info.TimePrefillTurnStart();
        Thread.Sleep(100);
        info.TimePrefillTurnEnd(100);
        // Simulating decoding 50 tokens takes > 200ms.
        info.TimeDecodeTurnStart();
        Thread.Sleep(200);
        info.TimeDecodeTurnEnd(50);
        // The time to first token should be (larger than) 100ms + 200ms / 50 = 104ms.
        Assert.True(info.GetTimeToFirstToken() > 0.104);
    }

    [Fact]
    public void GetInitToFirstTokenTimeNotRecorded()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        Assert.Equal(TimeSpan.Zero, info.GetInitToFirstTokenTime());
        // No-op when InitPhase::kTotal was never started.
        info.TimeInitToFirstTokenEnd();
        Assert.Equal(TimeSpan.Zero, info.GetInitToFirstTokenTime());
    }

    [Fact]
    public void GetInitToFirstTokenTimeSingleStopwatch()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        Thread.Sleep(50);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);
        // Simulate gap / async work between init and first decode completion.
        Thread.Sleep(50);
        info.TimeInitToFirstTokenEnd();
        var firstRecorded = info.GetInitToFirstTokenTime();
        Assert.True(firstRecorded >= TimeSpan.FromMilliseconds(100) - TimeSpan.FromMilliseconds(1));
        // Subsequent calls (e.g. later turns) must not overwrite the first value.
        Thread.Sleep(50);
        info.TimeInitToFirstTokenEnd();
        Assert.Equal(firstRecorded, info.GetInitToFirstTokenTime());
    }

    [Fact]
    public void GetTotalInitTimeIsInitTotal()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Total, TimeSpan.FromMilliseconds(800));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.ModelAssets, TimeSpan.FromMilliseconds(2));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Executor, TimeSpan.FromMilliseconds(790));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Tokenizer, TimeSpan.FromMilliseconds(100));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Session, TimeSpan.FromMilliseconds(10));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Conversation, TimeSpan.FromMilliseconds(15));
        // The engine creation phases are inside "Init Total", and session and conversation creation are left out.
        Assert.Equal(TimeSpan.FromMilliseconds(800), info.GetTotalInitTime());
    }

    [Fact]
    public void GetTotalInitTimeWithoutInitTotalIsZero()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Executor, TimeSpan.FromMilliseconds(790));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Tokenizer, TimeSpan.FromMilliseconds(100));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Session, TimeSpan.FromMilliseconds(10));
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Conversation, TimeSpan.FromMilliseconds(15));
        Assert.Equal(TimeSpan.Zero, info.GetTotalInitTime());
    }

    // --- operator<< ---

    [Fact]
    public void OperatorOutputWithData()
    {
        var info = new BenchmarkInfo(GetBenchmarkParams());
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets);
        info.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.ModelAssets);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
        info.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);

        info.TimePrefillTurnStart();
        info.TimePrefillTurnEnd(100);
        info.TimePrefillTurnStart();
        info.TimePrefillTurnEnd(200);

        info.TimeDecodeTurnStart();
        info.TimeInitToFirstTokenEnd();
        info.TimeDecodeTurnEnd(100);

        info.TimeTextToTokenIdsStart();
        info.TimeTextToTokenIdsEnd(50);

        const string expected = """
            BenchmarkInfo:
              Init Phases \(3\):
                - Init Model assets: .* ms
                - Init Tokenizer: .* ms
                - Init Total: .* ms
            --------------------------------------------------
              Time to first token: .* s
              Init to first token: .* s
            --------------------------------------------------
              Prefill Turns \(Total 2 turns\):
                Prefill Turn 1: Processed 100 tokens in .* duration.
                  Prefill Speed: .* tokens/sec.
                Prefill Turn 2: Processed 200 tokens in .* duration.
                  Prefill Speed: .* tokens/sec.
            --------------------------------------------------
              Decode Turns \(Total 1 turns\):
                Decode Turn 1: Processed 100 tokens in .* duration.
                  Decode Speed: .* tokens/sec.
            --------------------------------------------------
              TextToTokenIds Turns \(Total 1 turns\):
                Turn 1: .*, 50 tokens
            --------------------------------------------------

            """;
        Assert.Matches(new Regex(expected.Replace("\r\n", "\n")), info.ToString());
    }

    [Fact]
    public void OperatorOutputWithoutData()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        const string separator = "--------------------------------------------------\n";
        Assert.Equal("BenchmarkInfo:\n  Init Phases (0):\n    No init phases recorded.\n" + separator +
                     "  Time to first token: 0.00 s\n" + separator +
                     "  Prefill Turns (Total 0 turns):\n    No prefill turns recorded.\n" + separator +
                     "  Decode Turns (Total 0 turns):\n    No decode turns recorded.\n" + separator +
                     "  TextToTokenIds Turns (Total 0 turns):\n    No text to token ids turns recorded.\n" + separator, info.ToString());
    }

    [Fact]
    public void OperatorOutputSkipsSessionPhaseWithConversationPhase()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Session, TimeSpan.FromMilliseconds(10));
        Assert.Contains("    - Init Session: 10.00 ms\n", info.ToString());
        info.InitPhaseRecord(BenchmarkInfo.InitPhase.Conversation, TimeSpan.FromMilliseconds(15.5));
        string s = info.ToString();
        Assert.Contains("  Init Phases (2):\n    - Init Conversation: 15.50 ms\n----", s);
        Assert.DoesNotContain("Init Session", s);
    }

    [Theory]
    [InlineData(0L, "0")]
    [InlineData(5L, "500ns")]
    [InlineData(15L, "1.5us")]
    [InlineData(123_456_7L, "123.4567ms")]
    [InlineData(500_000_0L, "500ms")]
    [InlineData(25_000_000L, "2.5s")]
    [InlineData(37_235_000_000L, "1h2m3.5s")]
    [InlineData(-15L, "-1.5us")]
    public void DurationsPrintLikeAbsl(long ticks, string expected) =>
        Assert.Equal(expected, LiteRT.LM.Internal.AbslTime.FormatDuration(TimeSpan.FromTicks(ticks)));

    // --- Max number of tokens / executor stats ---

    [Fact]
    public void SetAndGetMaxNumTokens()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        Assert.Equal(0, info.GetMaxNumTokens());
        info.SetMaxNumTokens(2048);
        Assert.Equal(2048, info.GetMaxNumTokens());
    }

    [Fact]
    public void SetAndGetExecutorStats()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        Assert.Null(info.GetExecutorStats());
        var stats = new ExecutorStats { ModuleName = "Embedding" };
        stats.Accumulate(ExecutorStats.TotalLatencyName, TimeSpan.FromMilliseconds(15));
        stats.Accumulate("hardware_execution_time_us", 15000);
        info.SetExecutorStats(stats);
        Assert.NotNull(info.GetExecutorStats());
        Assert.Equal("Embedding", info.GetExecutorStats()!.ModuleName);
        Assert.Equal(TimeSpan.FromMilliseconds(15), info.GetExecutorStats()!.TotalLatency);
        // The raw stats are available through the getter but are not printed.
        string s = info.ToString();
        Assert.DoesNotContain("Executor Stats", s);
        Assert.DoesNotContain("hardware_execution_time_us", s);
    }

    private static ExecutorStats LlmStats() => new() { ModuleName = "LLM" };

    [Fact]
    public void SpeculativeDecodingBlockPrintedWhenMtpRoundsExist()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        for (int i = 0; i < 2; i++)
            stats.AccumulateMtpRound(3, 2, 3, TimeSpan.FromMicroseconds(11800), TimeSpan.FromMicroseconds(10200), TimeSpan.FromMicroseconds(22000));
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.Contains("  Speculative Decoding (MTP):\n" +
                        "    Rounds:            2 (100.0% of decode steps)\n" +
                        "    Acceptance rate:   66.7% (4 of 6 drafted tokens)\n" +
                        "    Tokens per round:  3.00 (6 emitted)\n" +
                        "    Time per round:    22.00 ms (draft 11.80 ms, verify 10.20 ms)\n" +
                        "    Plain decodes:     0\n", s);
        Assert.DoesNotContain("Mode switches", s);
    }

    [Fact]
    public void SpeculativeDecodingBlockPrintsModeSwitches()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateMtpRound(3, 2, 3, TimeSpan.FromMilliseconds(6), TimeSpan.FromMilliseconds(14), TimeSpan.FromMilliseconds(20));
        stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        stats.Accumulate(ExecutorStats.MtpModeSwitchesMetric, 2L);
        stats.Accumulate(ExecutorStats.MtpModeSwitchesMetric, 1L);
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.Contains("    Rounds:            1 (50.0% of decode steps)\n", s);
        Assert.Contains("    Plain decodes:     1 (incl. re-priming), 10.00 ms/step\n" +
                        "    Mode switches:     3\n", s);
    }

    [Fact]
    public void SpeculativeDecodingBlockPrintsLenientAccepted()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateMtpRound(3, 2, 3, TimeSpan.FromMilliseconds(6), TimeSpan.FromMilliseconds(14), TimeSpan.FromMilliseconds(20));
        stats.AccumulateMtpLenientAccepted(1);
        info.SetExecutorStats(stats);
        Assert.Contains("    Lenient accepts:   1 (50.0% of accepted)\n", info.ToString());
    }

    [Fact]
    public void SpeculativeDecodingBlockOmittedWhenNoMtpRounds()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.DoesNotContain("Speculative Decoding", s);
        Assert.DoesNotContain("Logits-only Decode Steps", s);
        // Plain-only decoding prints no summary; the raw stats are not printed either.
        Assert.DoesNotContain("Plain Decode Steps", s);
        Assert.DoesNotContain("plain_steps", s);
        // Each section prints its own leading separator, so none is doubled.
        const string separator = "--------------------------------------------------\n";
        Assert.DoesNotContain(separator + separator, s);
    }

    [Fact]
    public void LogitsOnlyDecodeStepsPrintedSeparately()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateLogitsStep(TimeSpan.FromMilliseconds(8));
        stats.AccumulateLogitsStep(TimeSpan.FromMilliseconds(9));
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.DoesNotContain("Speculative Decoding", s);
        Assert.DoesNotContain("Plain Decode Steps", s);
        Assert.Contains("  Logits-only Decode Steps: 2 (8.50 ms/step, excl. sampling)\n", s);
        Assert.DoesNotContain("logits_steps", s);
    }

    [Fact]
    public void DraftVerificationBlockPrintedWhenDraftsWereVerified()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateDraftVerification(2, 20, 12, 13, TimeSpan.FromMilliseconds(30));
        stats.AccumulateDraftVerification(1, 4, 4, 4, TimeSpan.FromMilliseconds(12));
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.Contains("  Draft Verification:\n" +
                        "    Verifications:     2 (3 passes)\n" +
                        "    Acceptance rate:   66.7% (16 of 24 draft tokens)\n" +
                        "    Tokens per pass:   5.67 (17 emitted)\n" +
                        "    Time per pass:     14.00 ms (21.00 ms per verification)\n", s);
        Assert.DoesNotContain("Speculative Decoding", s);
        Assert.DoesNotContain("draft_verify", s);
        Assert.DoesNotContain("Lenient accepts", s);
    }

    [Fact]
    public void DraftVerificationBlockPrintsLenientAccepted()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateDraftVerification(1, 4, 4, 4, TimeSpan.FromMilliseconds(12));
        stats.AccumulateDraftVerifyLenientAccepted(1);
        info.SetExecutorStats(stats);
        Assert.Contains("    Time per pass:     12.00 ms (12.00 ms per verification)\n" +
                        "    Lenient accepts:   1 (25.0% of accepted)\n", info.ToString());
    }

    [Fact]
    public void DraftVerificationBlockOmittedWithoutVerifications()
    {
        var info = new BenchmarkInfo(new BenchmarkParams());
        var stats = LlmStats();
        stats.AccumulateMtpRound(3, 2, 3, TimeSpan.FromMilliseconds(6), TimeSpan.FromMilliseconds(14), TimeSpan.FromMilliseconds(20));
        info.SetExecutorStats(stats);
        string s = info.ToString();
        Assert.Contains("Speculative Decoding", s);
        Assert.DoesNotContain("Draft Verification", s);
    }

    [Fact]
    public void CloneIsIndependent()
    {
        var info = new BenchmarkInfo(new BenchmarkParams { NumDecodeTokens = 3 });
        info.TimePrefillTurnStart();
        var clone = info.Clone();
        info.TimePrefillTurnEnd(7);
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(0, clone.GetTotalPrefillTurns());
        // The clone keeps the started turn.
        clone.TimePrefillTurnEnd(5);
        Assert.Equal(5, clone.GetPrefillTurn(0).NumTokens);
        Assert.Equal(3, clone.GetBenchmarkParams().NumDecodeTokens);
    }
}

/// <summary>The benchmark info recorded by the engine, sessions and conversations.</summary>
public sealed class BenchmarkRecordingTests
{
    private static Engine.Engine CreateEngine(BenchmarkParams? benchmarkParams, int maxNumTokens = 128) =>
        Engine.Engine.Create(new EngineSettings
        {
            ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = maxNumTokens, BenchmarkParams = benchmarkParams,
        });

    private static JsonObject User(string text) => new() { ["role"] = "user", ["content"] = text };

    [Fact]
    public void EngineSettingsBenchmarkParams()
    {
        var settings = new EngineSettings();
        Assert.False(settings.IsBenchmarkEnabled);
        Assert.Null(settings.BenchmarkParams);
        settings.GetMutableBenchmarkParams().NumDecodeTokens = 16;
        Assert.True(settings.IsBenchmarkEnabled);
        Assert.Equal(16, settings.BenchmarkParams!.NumDecodeTokens);
        // The engine keeps its own copy.
        var clone = settings.Clone();
        clone.GetMutableBenchmarkParams().NumDecodeTokens = 4;
        Assert.Equal(16, settings.BenchmarkParams.NumDecodeTokens);
    }

    [Fact]
    public void CreateEngineWithBenchmark()
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        var phases = session.GetMutableBenchmarkInfo().GetInitPhases();
        foreach (var phase in new[] { BenchmarkInfo.InitPhase.ModelAssets, BenchmarkInfo.InitPhase.LlmMetadata, BenchmarkInfo.InitPhase.Tokenizer,
                     BenchmarkInfo.InitPhase.Executor, BenchmarkInfo.InitPhase.Total, BenchmarkInfo.InitPhase.Session })
            Assert.True(phases.ContainsKey(BenchmarkInfo.InitPhaseToString(phase)), BenchmarkInfo.InitPhaseToString(phase));
    }

    [Fact]
    public void BenchmarkInfoWithoutBenchmarkFails()
    {
        using var engine = CreateEngine(null);
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        var e = Assert.Throws<LiteRtLmException>(session.GetBenchmarkInfo);
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Benchmark is not enabled. Please make sure the BenchmarkParams is set in the EngineSettings.", e.Message);
        // ExecutionManagerTest.GetMutableBenchmarkInfoFailsIfNoBenchmarkInfo.
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(session.GetMutableBenchmarkInfo).Code);
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine);
        Assert.Equal(StatusCode.Internal, Assert.Throws<LiteRtLmException>(conversation.GetBenchmarkInfo).Code);
    }

    [Fact]
    public void SessionsHaveTheirOwnBenchmarkInfo()
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var s0 = engine.CreateSession(SessionConfig.CreateDefault());
        var s1 = engine.CreateSession(SessionConfig.CreateDefault());
        s0.RunPrefill("Hello");
        Assert.Equal(1, s0.GetBenchmarkInfo().GetTotalPrefillTurns());
        Assert.Equal(0, s1.GetBenchmarkInfo().GetTotalPrefillTurns());
        // GetBenchmarkInfo returns a copy; the clone starts with a copy of the session's.
        var clone = s0.Clone();
        s0.RunDecode(4);
        Assert.Equal(1, s0.GetBenchmarkInfo().GetTotalDecodeTurns());
        Assert.Equal(1, clone.GetBenchmarkInfo().GetTotalPrefillTurns());
        Assert.Equal(0, clone.GetBenchmarkInfo().GetTotalDecodeTurns());
    }

    [Fact]
    public void PrefillWithBenchmarkReportsMaxNumTokens()
    {
        using var engine = CreateEngine(new BenchmarkParams(), maxNumTokens: 96);
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        Assert.Equal(0, session.GetBenchmarkInfo().GetMaxNumTokens());
        session.RunPrefill("Hello world!");
        var info = session.GetBenchmarkInfo();
        Assert.Equal(96, info.GetMaxNumTokens());
        // Only the last text chunk (the prompt, not the BOS chunk) is timed by TextToTokenIds; the prefill turn counts
        // all the tokens.
        Assert.Equal(1, info.GetTotalTextToTokenIdsTurns());
        Assert.True(info.GetTextToTokenIdsTurn(0).NumTokens < info.GetPrefillTurn(0).NumTokens);
        Assert.Equal(session.CurrentStep, info.GetPrefillTurn(0).NumTokens);
    }

    [Fact]
    public void DecodeWithBenchmarkResetsAndReportsExecutorStats()
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        // Stale stats from before the first decode turn are discarded.
        engine.Executor.Stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        session.RunPrefill("Hello world!");
        int before = session.CurrentStep;
        var r = session.RunDecode(5);
        var info = session.GetBenchmarkInfo();
        Assert.Equal(1, info.GetTotalDecodeTurns());
        Assert.Equal(session.CurrentStep - before, info.GetDecodeTurn(0).NumTokens);
        Assert.NotNull(info.GetExecutorStats());
        Assert.Equal("LLM", info.GetExecutorStats()!.ModuleName);
        Assert.Equal(info.GetDecodeTurn(0).NumTokens, info.GetExecutorStats()!.PlainSteps);
        long firstTurnSteps = info.GetExecutorStats()!.PlainSteps;

        // Later turns keep accumulating: no reset, and the latest stats are copied.
        engine.Executor.Stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        session.RunPrefill("More.");
        before = session.CurrentStep;
        session.RunDecode(3);
        info = session.GetBenchmarkInfo();
        Assert.Equal(2, info.GetTotalDecodeTurns());
        Assert.Equal(firstTurnSteps + 1 + info.GetDecodeTurn(1).NumTokens, info.GetExecutorStats()!.PlainSteps);
        Assert.Equal(TaskState.Done, r.TaskState is TaskState.MaxNumTokensReached ? TaskState.Done : r.TaskState);
    }

    [Fact]
    public void DecodeWithBenchmarkRecordsInitToFirstTokenOnce()
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        session.RunPrefill("Hello world!");
        session.RunDecode(2);
        var first = session.GetBenchmarkInfo().GetInitToFirstTokenTime();
        Assert.True(first > TimeSpan.Zero);
        Assert.True(first >= session.GetBenchmarkInfo().GetTotalInitTime());
        // Subsequent decode turns must preserve the first-turn measurement.
        session.RunPrefill("More.");
        session.RunDecode(2);
        Assert.Equal(first, session.GetBenchmarkInfo().GetInitToFirstTokenTime());
    }

    [Fact]
    public void DecodeCancelledWithBenchmarkEndsTheTurn()
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        session.RunPrefill("Hello world!");
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Equal(StatusCode.Cancelled, Assert.Throws<LiteRtLmException>(() => session.RunDecode(8, null, cts.Token)).Code);
        var info = session.GetBenchmarkInfo();
        Assert.Equal(1, info.GetTotalDecodeTurns());
        Assert.Equal(0, info.GetDecodeTurn(0).NumTokens);
    }

    [Fact]
    public void DecodeWithoutBenchmarkDoesNotResetExecutorStats()
    {
        using var engine = CreateEngine(null);
        engine.Executor.Stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(10));
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        session.RunPrefill("Hello world!");
        session.RunDecode(2);
        Assert.True(engine.Executor.GetExecutorStats()!.PlainSteps >= 2);
        Assert.Equal(engine.Executor.Stats.PlainSteps, engine.Executor.GetExecutorStats()!.PlainSteps);
    }

    [Fact]
    public void BenchmarkNumDecodeTokensDecodesPastStopTokens()
    {
        // A fixed number of decode steps: the turn ignores stop tokens and the output budget does not cut it short.
        using var engine = CreateEngine(new BenchmarkParams { NumDecodeTokens = 6 });
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        session.RunPrefill("Hello world!");
        session.RunDecode();
        Assert.Equal(6, session.GetBenchmarkInfo().GetDecodeTurn(0).NumTokens);
    }

    [Fact]
    public void BenchmarkNumPrefillTokensResizesThePrompt()
    {
        using var engine = CreateEngine(new BenchmarkParams { NumPrefillTokens = 8 });
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        // The session doesn't apply prompt templates (forced off) nor add the BOS token.
        Assert.False(session.Config.ApplyPromptTemplateInSession);
        session.RunPrefill("Hello world! This is a much longer prompt than eight tokens.");
        session.RunPrefill("Hi");
        var info = session.GetBenchmarkInfo();
        Assert.Equal(2, info.GetTotalPrefillTurns());
        Assert.Equal(8, info.GetPrefillTurn(0).NumTokens);
        Assert.Equal(8, info.GetPrefillTurn(1).NumTokens);
        Assert.Equal(8, info.GetTextToTokenIdsTurn(1).NumTokens);
        Assert.Equal(16, session.CurrentStep);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ConversationGetBenchmarkInfo(bool prefillPrefaceOnInit)
    {
        using var engine = CreateEngine(new BenchmarkParams());
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
        {
            Preface = new JsonPreface { Messages = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = "You are a helpful assistant." }) },
            PrefillPrefaceOnInit = prefillPrefaceOnInit,
        });
        Assert.True(conversation.GetBenchmarkInfo().GetInitPhases().ContainsKey(BenchmarkInfo.InitPhaseToString(BenchmarkInfo.InitPhase.Conversation)));
        conversation.SendMessage(User("Hello world!"), new OptionalArgs { MaxOutputTokens = 8 });
        Assert.Equal(prefillPrefaceOnInit ? 2 : 1, conversation.GetBenchmarkInfo().GetTotalPrefillTurns());
        conversation.SendMessage(User("Hello world!"), new OptionalArgs { MaxOutputTokens = 8 });
        var info = conversation.GetBenchmarkInfo();
        Assert.Equal(prefillPrefaceOnInit ? 3 : 2, info.GetTotalPrefillTurns());
        Assert.Equal(2, info.GetTotalDecodeTurns());
        // The session creation is part of the conversation creation, so the summary leaves it out.
        Assert.DoesNotContain("Init Session", info.ToString());
        Assert.Contains("Init Conversation", info.ToString());
    }

    [Fact]
    public void ConversationGetBenchmarkInfoWithChannelContent()
    {
        // The prompt ends with an open channel, so that the whole reply is channel content.
        const string promptTemplateWithOpenChannel = """
            {%- for message in messages -%}
              {{- '<start_of_turn>' + message.role + '\n' -}}
              {%- if message.content is string -%}
                {{- message.content -}}
              {%- else -%}
                {%- for item in message.content -%}
                  {{- item.text -}}
                {%- endfor -%}
              {%- endif -%}
              {{- '<end_of_turn>\n' -}}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
              {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
            {%- endif -%}
            """;
        using var engine = CreateEngine(new BenchmarkParams { NumPrefillTokens = 8, NumDecodeTokens = 4 }, maxNumTokens: 32);
        var config = new ConversationConfig
        {
            OverwritePromptTemplate = new PromptTemplate(promptTemplateWithOpenChannel),
            FilterChannelContentFromKvCache = true,
            Channels = [new LiteRT.LM.Conversation.Channel("thought", "<|channel>thought\n", "<channel|>")],
        };
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        // FilterChannelContentFromKvCacheInBenchmark: off when every prefill is resized.
        Assert.False(config.ResolvedFilterChannelContentFromKvCache);
        var message = conversation.SendMessage(User("Hello world!"));
        Assert.True(message.ContainsKey("channels"));
        // The prompt is the only prefill turn: the reply isn't prefilled again without its channel content.
        var info = conversation.GetBenchmarkInfo();
        Assert.Equal(1, info.GetTotalPrefillTurns());
        Assert.Equal(8, info.GetPrefillTurn(0).NumTokens);
        Assert.Equal(1, info.GetTotalDecodeTurns());
        Assert.Equal(4, info.GetDecodeTurn(0).NumTokens);
    }

    [Fact]
    public void FilterChannelContentFromKvCacheInBenchmarkWithoutPrefillTokens()
    {
        using var engine = CreateEngine(new BenchmarkParams { NumPrefillTokens = 0 }, maxNumTokens: 10);
        var config = new ConversationConfig { FilterChannelContentFromKvCache = true }.Build(engine);
        Assert.True(config.ResolvedFilterChannelContentFromKvCache);
    }

    [Fact]
    public void GetBenchmarkInfoDoesNotResizeClosingPrefillOfAppendedTurn()
    {
        using var engine = CreateEngine(new BenchmarkParams { NumPrefillTokens = 8, NumDecodeTokens = 4 });
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
        {
            // Port note: upstream selects the Gemma 3 data processor with the session config's model type.
            OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = new PromptTemplate(File.ReadAllText(
                Path.Combine(TestData.Root, "runtime", "components", "testdata", "google-gemma-3n-e2b-it-tools-multi-prefill.jinja"))),
        });
        // Append two chunks, then close the turn with an empty message to decode.
        var first = conversation.SendMessage(User("Hello world!"), new OptionalArgs { HasPendingMessage = true });
        Assert.True(EndOfTurn.IsEndOfTurnMessage(first));
        var second = conversation.SendMessage(User(" This is a long message."), new OptionalArgs { HasPendingMessage = true });
        Assert.True(EndOfTurn.IsEndOfTurnMessage(second));
        var closing = conversation.SendMessage(User(""), new OptionalArgs { HasPendingMessage = false });
        Assert.Equal("assistant", (string?)closing["role"]);

        // Each appended chunk is resized to 8 tokens, while the closing prefill only holds the closing prompt template
        // tokens.
        int closingTokens = engine.Tokenizer.TextToTokenIds("<end_of_turn>\n<start_of_turn>model\n").Length;
        var info = conversation.GetBenchmarkInfo();
        Assert.Equal(3, info.GetTotalPrefillTurns());
        for (int turn = 0; turn < 2; turn++) Assert.Equal(8, info.GetPrefillTurn(turn).NumTokens);
        Assert.Equal(closingTokens, info.GetPrefillTurn(2).NumTokens);
        Assert.Equal(1, info.GetTotalDecodeTurns());
        Assert.Equal(4, info.GetDecodeTurn(0).NumTokens);
    }
}
