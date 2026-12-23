// Port of BenchmarkTurnData and BenchmarkInfo of runtime/engine/io_types.{h,cc}: the init phases, the prefill / decode /
// TextToTokenIds turns, the time marks, the executor statistics, the profile summary and the max number of tokens of a
// benchmarked session, and their text summary (operator<<, here ToString).
//
// Port notes:
// - The methods that return absl::Status throw a LiteRtLmException with upstream's status code and message instead.
// - Durations are TimeSpans measured with Stopwatch timestamps (upstream: std::chrono::steady_clock); they print like
//   absl::Duration (absl::FormatDuration).
// - Upstream copies BenchmarkInfo by value (the engine's into each session, a session's into its clone): Clone() is
//   that copy.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Litert.Lm.Proto;
using LiteRT.LM.Executor;
using LiteRT.LM.Internal;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>BenchmarkTurnData</c>: the data of one benchmark turn (one RunPrefill or RunDecode call).</summary>
public readonly record struct BenchmarkTurnData(long NumTokens, TimeSpan Duration)
{
    /// <summary><c>operator&lt;&lt;(std::ostream&amp;, const BenchmarkTurnData&amp;)</c>.</summary>
    public override string ToString() => $"Processed {NumTokens} tokens in {AbslTime.FormatDuration(Duration)} duration.\n";
}

/// <summary>Port of <c>BenchmarkInfo</c>: comprehensive performance benchmark information of an LLM session.</summary>
public sealed class BenchmarkInfo
{
    public enum InitPhase { ModelAssets, LlmMetadata, Executor, Tokenizer, Session, Conversation, Total }

    /// <summary>Port of <c>InitPhaseToString</c>.</summary>
    public static string InitPhaseToString(InitPhase phase) => phase switch
    {
        InitPhase.ModelAssets => "Init Model assets",
        InitPhase.LlmMetadata => "Init LLM metadata",
        InitPhase.Executor => "Init Executor",
        InitPhase.Tokenizer => "Init Tokenizer",
        InitPhase.Session => "Init Session",
        InitPhase.Conversation => "Init Conversation",
        InitPhase.Total => "Init Total",
        _ => throw new ArgumentOutOfRangeException(nameof(phase)),
    };

    private readonly BenchmarkParams _benchmarkParams;
    // std::map: ordered by name.
    private readonly SortedDictionary<string, long> _startTimeMap = new(StringComparer.Ordinal);
    private readonly SortedDictionary<string, long> _markTimeMap = new(StringComparer.Ordinal);
    private int _prefillTurnIndex;
    private int _decodeTurnIndex;
    private int _textToTokenIdsTurnIndex;
    private readonly SortedDictionary<string, TimeSpan> _initPhases = new(StringComparer.Ordinal);
    private readonly SortedDictionary<string, TimeSpan> _markDurations = new(StringComparer.Ordinal);
    private readonly List<BenchmarkTurnData> _prefillTurns = [];
    private readonly List<BenchmarkTurnData> _decodeTurns = [];
    private readonly List<BenchmarkTurnData> _textToTokenIdsTurns = [];
    private TimeSpan? _initToFirstTokenDuration;
    private string _profileSummary = "";
    private ExecutorStats? _executorStats;
    private int _maxNumTokens;

    public BenchmarkInfo(BenchmarkParams benchmarkParams)
    {
        _benchmarkParams = benchmarkParams.Clone();
    }

    /// <summary>A copy (upstream copies BenchmarkInfo by value).</summary>
    public BenchmarkInfo Clone()
    {
        var c = new BenchmarkInfo(_benchmarkParams)
        {
            _prefillTurnIndex = _prefillTurnIndex,
            _decodeTurnIndex = _decodeTurnIndex,
            _textToTokenIdsTurnIndex = _textToTokenIdsTurnIndex,
            _initToFirstTokenDuration = _initToFirstTokenDuration,
            _profileSummary = _profileSummary,
            _executorStats = _executorStats?.Snapshot(),
            _maxNumTokens = _maxNumTokens,
        };
        foreach (var (k, v) in _startTimeMap) c._startTimeMap[k] = v;
        foreach (var (k, v) in _markTimeMap) c._markTimeMap[k] = v;
        foreach (var (k, v) in _initPhases) c._initPhases[k] = v;
        foreach (var (k, v) in _markDurations) c._markDurations[k] = v;
        c._prefillTurns.AddRange(_prefillTurns);
        c._decodeTurns.AddRange(_decodeTurns);
        c._textToTokenIdsTurns.AddRange(_textToTokenIdsTurns);
        return c;
    }

    public BenchmarkParams GetBenchmarkParams() => _benchmarkParams;

    // --- Methods to record data ---

    /// <summary>Times the start of an init phase; each phase can only be started once.</summary>
    public void TimeInitPhaseStart(InitPhase phase)
    {
        string phaseName = InitPhaseToString(phase);
        if (_startTimeMap.ContainsKey(phaseName)) throw LiteRtLmException.Internal($"Phase {phaseName} already started.");
        _startTimeMap[phaseName] = Stopwatch.GetTimestamp();
    }

    /// <summary>Times the end of an init phase that was started.</summary>
    public void TimeInitPhaseEnd(InitPhase phase)
    {
        string phaseName = InitPhaseToString(phase);
        if (!_startTimeMap.TryGetValue(phaseName, out long start)) throw LiteRtLmException.Internal($"Phase {phaseName} not started.");
        _initPhases[phaseName] = Stopwatch.GetElapsedTime(start);
    }

    /// <summary>Records the duration of an init phase directly; each phase can only be recorded once.</summary>
    public void InitPhaseRecord(InitPhase phase, TimeSpan duration)
    {
        string phaseName = InitPhaseToString(phase);
        if (_initPhases.TryGetValue(phaseName, out var recorded))
            throw LiteRtLmException.Internal($"Phase {phaseName} already recorded with duration {AbslTime.FormatDuration(recorded)}.");
        _initPhases[phaseName] = duration;
    }

    /// <summary>Records the duration between this and the previous call with the same <paramref name="markName"/>.</summary>
    public void TimeMarkDelta(string markName)
    {
        long now = Stopwatch.GetTimestamp();
        if (_markTimeMap.TryGetValue(markName, out long previous)) _markDurations[markName] = Stopwatch.GetElapsedTime(previous, now);
        _markTimeMap[markName] = now;
    }

    public void TimePrefillTurnStart()
    {
        string phaseName = $"prefill:{_prefillTurnIndex}";
        if (_startTimeMap.ContainsKey(phaseName)) throw LiteRtLmException.Internal($"Prefill turn {phaseName} already started.");
        _startTimeMap[phaseName] = Stopwatch.GetTimestamp();
    }

    public void TimePrefillTurnEnd(long numPrefillTokens)
    {
        string phaseName = $"prefill:{_prefillTurnIndex}";
        if (!_startTimeMap.TryGetValue(phaseName, out long start)) throw LiteRtLmException.Internal($"Prefill turn {phaseName} not started.");
        _prefillTurns.Add(new BenchmarkTurnData(numPrefillTokens, Stopwatch.GetElapsedTime(start)));
        _prefillTurnIndex++;
    }

    public void TimeDecodeTurnStart()
    {
        string phaseName = $"decode:{_decodeTurnIndex}";
        if (_startTimeMap.ContainsKey(phaseName)) throw LiteRtLmException.Internal($"Decode turn {phaseName} already started.");
        _startTimeMap[phaseName] = Stopwatch.GetTimestamp();
    }

    public void TimeDecodeTurnEnd(long numDecodeTokens)
    {
        string phaseName = $"decode:{_decodeTurnIndex}";
        if (!_startTimeMap.TryGetValue(phaseName, out long start)) throw LiteRtLmException.Internal($"Decode turn {phaseName} not started.");
        _decodeTurns.Add(new BenchmarkTurnData(numDecodeTokens, Stopwatch.GetElapsedTime(start)));
        _decodeTurnIndex++;
    }

    /// <summary>Records the time from the start of "Init Total" to the end of the first decode step. No-op if "Init
    /// Total" was not started or if already recorded.</summary>
    public void TimeInitToFirstTokenEnd()
    {
        if (_initToFirstTokenDuration.HasValue) return;
        if (!_startTimeMap.TryGetValue(InitPhaseToString(InitPhase.Total), out long start)) return;
        _initToFirstTokenDuration = Stopwatch.GetElapsedTime(start);
    }

    public void TimeTextToTokenIdsStart()
    {
        string phaseName = $"text_to_token_ids:{_textToTokenIdsTurnIndex}";
        if (_startTimeMap.ContainsKey(phaseName)) throw LiteRtLmException.Internal($"TextToTokenIds turn {phaseName} already started.");
        _startTimeMap[phaseName] = Stopwatch.GetTimestamp();
    }

    public void TimeTextToTokenIdsEnd(long numTokens)
    {
        string phaseName = $"text_to_token_ids:{_textToTokenIdsTurnIndex}";
        if (!_startTimeMap.TryGetValue(phaseName, out long start)) throw LiteRtLmException.Internal($"TextToTokenIds turn {phaseName} not started.");
        _textToTokenIdsTurns.Add(new BenchmarkTurnData(numTokens, Stopwatch.GetElapsedTime(start)));
        _textToTokenIdsTurnIndex++;
    }

    // --- Getters for raw data ---

    /// <summary>The init phase durations by name, ordered by name.</summary>
    public IReadOnlyDictionary<string, TimeSpan> GetInitPhases() => _initPhases;

    /// <summary>The mark durations by name, ordered by name.</summary>
    public IReadOnlyDictionary<string, TimeSpan> GetMarkDurations() => _markDurations;

    // --- Prefill ---

    public long GetTotalPrefillTurns() => _prefillTurns.Count;

    public BenchmarkTurnData GetPrefillTurn(int turnIndex)
    {
        if (turnIndex < 0 || turnIndex >= _prefillTurns.Count)
            throw LiteRtLmException.OutOfRange($"Prefill turn index {turnIndex} is out of bounds. Total prefill turns: {_prefillTurns.Count}");
        return _prefillTurns[turnIndex];
    }

    public double GetPrefillTokensPerSec(int turnIndex) =>
        turnIndex < 0 || turnIndex >= _prefillTurns.Count ? 0.0 : TokensPerSec(_prefillTurns[turnIndex]);

    // --- Decode ---

    public long GetTotalDecodeTurns() => _decodeTurns.Count;

    public BenchmarkTurnData GetDecodeTurn(int turnIndex)
    {
        if (turnIndex < 0 || turnIndex >= _decodeTurns.Count)
            throw LiteRtLmException.OutOfRange($"Decode turn index {turnIndex} is out of bounds. Total decode turns: {_decodeTurns.Count}");
        return _decodeTurns[turnIndex];
    }

    /// <summary>The generated tokens per second of the decode turn.</summary>
    public double GetDecodeTokensPerSec(int turnIndex) =>
        turnIndex < 0 || turnIndex >= _decodeTurns.Count ? 0.0 : TokensPerSec(_decodeTurns[turnIndex]);

    private static double TokensPerSec(BenchmarkTurnData turn)
    {
        if (turn.Duration <= TimeSpan.Zero) return 0.0; // Avoid division by zero or negative duration.
        double turnSeconds = turn.Duration.TotalSeconds;
        if (turnSeconds <= 0.0) return 0.0;
        return turn.NumTokens / turnSeconds;
    }

    // --- TextToTokenIds ---

    public long GetTotalTextToTokenIdsTurns() => _textToTokenIdsTurns.Count;

    public BenchmarkTurnData GetTextToTokenIdsTurn(int turnIndex)
    {
        if (turnIndex < 0 || turnIndex >= _textToTokenIdsTurns.Count)
            throw LiteRtLmException.OutOfRange(
                $"TextToTokenIds turn index {turnIndex} is out of bounds. Total text_to_token_ids turns: {_textToTokenIdsTurns.Count}");
        return _textToTokenIdsTurns[turnIndex];
    }

    /// <summary>The time to create the engine ("Init Total", which covers the other engine creation phases; session and
    /// conversation creation are not included). Zero if "Init Total" was not recorded.</summary>
    public TimeSpan GetTotalInitTime() => _initPhases.TryGetValue(InitPhaseToString(InitPhase.Total), out var total) ? total : TimeSpan.Zero;

    /// <summary>The prefill time of the first turn plus the time to decode the first token, in seconds (without
    /// initialization).</summary>
    public double GetTimeToFirstToken()
    {
        if (_prefillTurns.Count == 0 || _decodeTurns.Count == 0 || _prefillTurns[0].NumTokens == 0 || _decodeTurns[0].NumTokens == 0)
            return 0.0; // No valid data to calculate time to first token.
        // absl::Duration / int64 truncates to the duration's resolution.
        double firstDecodeTokenSeconds = TimeSpan.FromTicks(_decodeTurns[0].Duration.Ticks / _decodeTurns[0].NumTokens).TotalSeconds;
        double firstPrefillTokenSeconds = _prefillTurns[0].Duration.TotalSeconds;
        return firstDecodeTokenSeconds + firstPrefillTokenSeconds;
    }

    /// <summary>The time from the start of "Init Total" to the end of the first decode step; zero if not recorded.</summary>
    public TimeSpan GetInitToFirstTokenTime() => _initToFirstTokenDuration ?? TimeSpan.Zero;

    // --- Profile summary ---

    public string GetProfileSummary() => _profileSummary;

    public void SetProfileSummary(string profileSummary) => _profileSummary = profileSummary;

    // --- Executor stats ---

    public ExecutorStats? GetExecutorStats() => _executorStats;

    public void SetExecutorStats(ExecutorStats executorStats) => _executorStats = executorStats;

    // --- Max number of tokens ---

    /// <summary>The max number of tokens (the KV cache size) the executor resolved; 0 if it didn't report it.</summary>
    public int GetMaxNumTokens() => _maxNumTokens;

    public void SetMaxNumTokens(int maxNumTokens) => _maxNumTokens = maxNumTokens;

    private const string Separator = "--------------------------------------------------\n";

    private static string F2(double v) => v.ToString("F2", CultureInfo.InvariantCulture);

    private static string F1(double v) => v.ToString("F1", CultureInfo.InvariantCulture);

    /// <summary>Prints one "    &lt;label&gt;: &lt;value&gt;" line of a summary section, padding the label so that the
    /// values of a section line up (PrintSummaryLine).</summary>
    private static void PrintSummaryLine(StringBuilder os, string label, string value) =>
        os.Append("    ").Append((label + ":").PadRight(19)).Append(value).Append('\n');

    /// <summary><c>operator&lt;&lt;(std::ostream&amp;, const BenchmarkInfo&amp;)</c>.</summary>
    public override string ToString()
    {
        var os = new StringBuilder();
        os.Append("BenchmarkInfo:\n");
        os.Append($"  Init Phases ({_initPhases.Count}):\n");
        if (_initPhases.Count == 0) os.Append("    No init phases recorded.\n");
        else
        {
            string conversationPhase = InitPhaseToString(InitPhase.Conversation), sessionPhase = InitPhaseToString(InitPhase.Session);
            bool hasConversationCreation = _initPhases.ContainsKey(conversationPhase);
            foreach (var (name, duration) in _initPhases)
            {
                // Session creation time is included in conversation creation time, so skip it.
                if (hasConversationCreation && name == sessionPhase) continue;
                os.Append($"    - {name}: {F2(duration.TotalMilliseconds)} ms\n");
            }
        }

        os.Append(Separator);
        os.Append($"  Time to first token: {F2(GetTimeToFirstToken())} s\n");
        if (GetInitToFirstTokenTime() is var initToFirstToken && initToFirstToken > TimeSpan.Zero)
            os.Append($"  Init to first token: {F2(initToFirstToken.TotalSeconds)} s\n");

        os.Append(Separator);
        os.Append($"  Prefill Turns (Total {GetTotalPrefillTurns()} turns):\n");
        if (_prefillTurns.Count == 0) os.Append("    No prefill turns recorded.\n");
        else
            for (int i = 0; i < _prefillTurns.Count; i++)
            {
                os.Append($"    Prefill Turn {i + 1}: {_prefillTurns[i]}");
                os.Append($"      Prefill Speed: {F2(GetPrefillTokensPerSec(i))} tokens/sec.\n");
            }

        os.Append(Separator);
        os.Append($"  Decode Turns (Total {GetTotalDecodeTurns()} turns):\n");
        if (_decodeTurns.Count == 0) os.Append("    No decode turns recorded.\n");
        else
            for (int i = 0; i < _decodeTurns.Count; i++)
            {
                os.Append($"    Decode Turn {i + 1}: {_decodeTurns[i]}");
                os.Append($"      Decode Speed: {F2(GetDecodeTokensPerSec(i))} tokens/sec.\n");
            }
        os.Append(Separator);
        os.Append($"  TextToTokenIds Turns (Total {GetTotalTextToTokenIdsTurns()} turns):\n");
        if (_textToTokenIdsTurns.Count == 0) os.Append("    No text to token ids turns recorded.\n");
        else
            for (int i = 0; i < _textToTokenIdsTurns.Count; i++)
                os.Append($"    Turn {i + 1}: {AbslTime.FormatDuration(_textToTokenIdsTurns[i].Duration)}, {_textToTokenIdsTurns[i].NumTokens} tokens\n");

        if (_markDurations.Count > 0)
        {
            os.Append(Separator);
            os.Append($"  Mark Durations ({_markDurations.Count}):\n");
            foreach (var (name, duration) in _markDurations) os.Append($"    - {name}: {AbslTime.FormatDuration(duration)}\n");
        }
        if (_profileSummary.Length > 0)
        {
            os.Append(Separator);
            os.Append("  Profile Summary:\n");
            os.Append(_profileSummary).Append('\n');
        }
        if (_executorStats is { } stats) AppendExecutorStats(os, stats);
        os.Append(Separator);
        return os.ToString();
    }

    private static void AppendExecutorStats(StringBuilder os, ExecutorStats stats)
    {
        long mtpRounds = stats.MtpRounds;
        long plainSteps = stats.PlainSteps;
        if (mtpRounds > 0)
        {
            long drafted = stats.MtpNumDraftTokens;
            long accepted = stats.MtpNumAcceptedTokens;
            long emitted = stats.MtpEmittedTokens;
            double acceptance = drafted > 0 ? (double)accepted / drafted : 0.0;
            double tokensPerRound = (double)emitted / mtpRounds;
            double msPerRound = stats.GetLatency(ExecutorStats.MtpRoundTimeLatency).TotalMilliseconds / mtpRounds;
            double draftMs = stats.GetLatency(ExecutorStats.MtpDraftingTimeLatency).TotalMilliseconds / mtpRounds;
            double verifyMs = stats.GetLatency(ExecutorStats.MtpVerifyTimeLatency).TotalMilliseconds / mtpRounds;
            // Re-priming decodes count as plain decodes, so the round share is below 100% even when every Decode() call
            // speculates.
            double roundPct = 100.0 * mtpRounds / (double)(mtpRounds + plainSteps);
            os.Append(Separator);
            os.Append("  Speculative Decoding (MTP):\n");
            PrintSummaryLine(os, "Rounds", $"{mtpRounds} ({F1(roundPct)}% of decode steps)");
            PrintSummaryLine(os, "Acceptance rate", $"{F1(100.0 * acceptance)}% ({accepted} of {drafted} drafted tokens)");
            PrintSummaryLine(os, "Tokens per round", $"{F2(tokensPerRound)} ({emitted} emitted)");
            PrintSummaryLine(os, "Time per round", $"{F2(msPerRound)} ms (draft {F2(draftMs)} ms, verify {F2(verifyMs)} ms)");
            PrintSummaryLine(os, "Plain decodes",
                plainSteps > 0 ? $"{plainSteps} (incl. re-priming), {F2(stats.PlainStepTime.TotalMilliseconds / plainSteps)} ms/step" : "0");
            if (stats.HasMetric(ExecutorStats.MtpModeSwitchesMetric))
                PrintSummaryLine(os, "Mode switches", stats.MtpModeSwitches.ToString(CultureInfo.InvariantCulture));
            if (stats.HasMetric(ExecutorStats.MtpLenientAcceptedTokensMetric))
            {
                long lenient = stats.MtpLenientAcceptedTokens;
                PrintSummaryLine(os, "Lenient accepts", $"{lenient} ({F1(accepted > 0 ? 100.0 * lenient / accepted : 0.0)}% of accepted)");
            }
        }
        // Logits-only decodes (external sampling, scoring) exclude sampling, so they are reported separately from plain
        // steps.
        if (stats.LogitsSteps is var logitsSteps && logitsSteps > 0)
        {
            double logitsMs = stats.LogitsStepTime.TotalMilliseconds / logitsSteps;
            os.Append(Separator);
            os.Append($"  Logits-only Decode Steps: {logitsSteps} ({F2(logitsMs)} ms/step, excl. sampling)\n");
        }
        if (stats.DraftVerifications is var verifications && verifications > 0)
        {
            long passes = stats.DraftVerifyPasses;
            long drafted = stats.DraftVerifyDraftTokens;
            long accepted = stats.DraftVerifyAcceptedTokens;
            long emitted = stats.DraftVerifyEmittedTokens;
            double verifyMs = stats.GetLatency(ExecutorStats.DraftVerifyTimeLatency).TotalMilliseconds;
            os.Append(Separator);
            os.Append("  Draft Verification:\n");
            PrintSummaryLine(os, "Verifications", $"{verifications} ({passes} passes)");
            PrintSummaryLine(os, "Acceptance rate", $"{F1(drafted > 0 ? 100.0 * accepted / drafted : 0.0)}% ({accepted} of {drafted} draft tokens)");
            PrintSummaryLine(os, "Tokens per pass", $"{F2(passes > 0 ? (double)emitted / passes : 0.0)} ({emitted} emitted)");
            PrintSummaryLine(os, "Time per pass", $"{F2(passes > 0 ? verifyMs / passes : 0.0)} ms ({F2(verifyMs / verifications)} ms per verification)");
            if (stats.HasMetric(ExecutorStats.DraftVerifyLenientAcceptedTokensMetric))
            {
                long lenient = stats.DraftVerifyLenientAcceptedTokens;
                PrintSummaryLine(os, "Lenient accepts", $"{lenient} ({F1(accepted > 0 ? 100.0 * lenient / accepted : 0.0)}% of accepted)");
            }
        }
    }
}
