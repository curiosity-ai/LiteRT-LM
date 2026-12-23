// Port of runtime/conversation/end_of_turn.{h,cc}: the message that ends a turn of SendMessageAsync,
//
//   {"role": "assistant", "finish_reason": "stop", "executor_stats": {...}}
//
// `finish_reason` says why the turn ended; content chunks never have it, and a null `finish_reason` counts as missing.
// `executor_stats` holds the executor stats of the turn, or null if it has none (e.g. an appended message, which isn't
// decoded).
//
// Port note: a Message is a System.Text.Json JsonNode (upstream: nlohmann::ordered_json), and absl::StatusOr errors are
// LiteRtLmException (InvalidArgument). nlohmann keeps integers and floats apart (a float is written with a decimal point
// or exponent, e.g. 20.0); System.Text.Json writes the double 20.0 as 20, so ExecutorStatsToJson stores double metrics
// as JSON number elements written like nlohmann's, and ExecutorStatsFromJson tells integers from floats by their
// literal (or the CLR type of an in-memory JsonValue).
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Conversation;

/// <summary>Why a turn ended (FinishReason). More reasons may be added, so consumers must treat any finish_reason they
/// don't know as the end of the turn.</summary>
public enum FinishReason
{
    /// <summary>The model finished its response, or the response reached max_output_tokens.</summary>
    Stop,
    /// <summary>The conversation filled the engine's context window (max_num_tokens), which cut the response off.</summary>
    MaxTokens,
    /// <summary>The message was appended to the conversation without a response.</summary>
    Appended,
    /// <summary>The turn was cancelled. Reserved: cancelled turns end with a Cancelled error today.</summary>
    Cancelled,
}

/// <summary>Port of end_of_turn.{h,cc}.</summary>
public static class EndOfTurn
{
    /// <summary>kFinishReasonKey.</summary>
    public const string FinishReasonKey = "finish_reason";
    /// <summary>kExecutorStatsKey.</summary>
    public const string ExecutorStatsKey = "executor_stats";

    private const string ModuleNameKey = "module_name";
    private const string MetricsKey = "metrics";
    private const string LatenciesUsKey = "latencies_us";
    private const string SubstatsKey = "substats";

    /// <summary>Port of <c>FinishReasonToString</c>: the finish_reason string of <paramref name="reason"/>, e.g.
    /// "stop".</summary>
    public static string FinishReasonToString(FinishReason reason) => reason switch
    {
        FinishReason.Stop => "stop",
        FinishReason.MaxTokens => "max_tokens",
        FinishReason.Appended => "appended",
        FinishReason.Cancelled => "cancelled",
        _ => "unknown",
    };

    /// <summary>Returns <c>json[key]</c>, or null if <paramref name="json"/> has no <paramref name="key"/> or it is
    /// null (FindField).</summary>
    private static JsonNode? FindField(JsonObject json, string key) => json.TryGetPropertyValue(key, out var node) ? node : null;

    private static LiteRtLmException WrongTypeError(string field, string type) =>
        LiteRtLmException.InvalidArgument($"Executor stats field \"{field}\" must be {type}.");

    /// <summary>Port of <c>IsEndOfTurnMessage</c>: whether <paramref name="message"/> ends a turn, i.e. has a non-null
    /// finish_reason. A null message also ends a turn, as the end-of-turn marker used to be a null Message().</summary>
    public static bool IsEndOfTurnMessage(JsonNode? message) =>
        message is null || (message is JsonObject o && FindField(o, FinishReasonKey) is not null);

    /// <summary>Port of <c>CreateEndOfTurnMessage</c>: the message that ends a turn for <paramref name="reason"/>, with
    /// <paramref name="executorStats"/> (null if null).</summary>
    public static JsonObject CreateEndOfTurnMessage(FinishReason reason, ExecutorStats? executorStats) => new()
    {
        ["role"] = "assistant",
        [FinishReasonKey] = FinishReasonToString(reason),
        [ExecutorStatsKey] = executorStats is not null ? ExecutorStatsToJson(executorStats) : null,
    };

    /// <summary>Port of <c>ExecutorStatsToJson</c>:
    /// <c>{"module_name": "LLM", "metrics": {"plain_steps": 1, ...}, "latencies_us": {"plain_step_time": 51234, ...},
    /// "substats": [...]}</c>. Integer metrics become JSON integers and double metrics JSON floats; NaN or infinite
    /// double metrics are left out. Latencies are whole microseconds.</summary>
    public static JsonObject ExecutorStatsToJson(ExecutorStats stats)
    {
        var metrics = new JsonObject();
        foreach (var (name, value) in stats.Metrics)
        {
            if (value.IsInt64)
            {
                metrics[name] = value.Int64Value;
                continue;
            }
            // JSON has no NaN or infinity: dump() would write null, which ExecutorStatsFromJson rejects.
            if (!double.IsFinite(value.DoubleValue)) continue;
            metrics[name] = JsonFloat(value.DoubleValue);
        }
        var latenciesUs = new JsonObject();
        foreach (var (name, duration) in stats.Latencies) latenciesUs[name] = ExecutorStats.ToInt64Microseconds(duration);
        var substats = new JsonArray();
        foreach (var substat in stats.Substats) substats.Add(ExecutorStatsToJson(substat));
        return new JsonObject
        {
            [ModuleNameKey] = stats.ModuleName,
            [MetricsKey] = metrics,
            [LatenciesUsKey] = latenciesUs,
            [SubstatsKey] = substats,
        };
    }

    /// <summary>A JSON float written like nlohmann's dump(): the shortest round-trip digits, with ".0" when they would
    /// read as an integer.</summary>
    private static JsonValue JsonFloat(double value)
    {
        string text = value.ToString("R", CultureInfo.InvariantCulture).Replace('E', 'e');
        if (text.AsSpan().IndexOfAny('.', 'e') < 0) text += ".0";
        using var document = JsonDocument.Parse(text);
        return JsonValue.Create(document.RootElement.Clone())!;
    }

    /// <summary>nlohmann's <c>is_number_integer()</c> + <c>get&lt;int64_t&gt;()</c>.</summary>
    private static bool TryGetInteger(JsonNode? node, out long result)
    {
        result = 0;
        if (node is not JsonValue value) return false;
        if (value.TryGetValue<JsonElement>(out var element))
        {
            if (element.ValueKind != JsonValueKind.Number || element.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') >= 0) return false;
            if (element.TryGetInt64(out result)) return true;
            if (element.TryGetUInt64(out ulong unsignedValue))
            {
                // number_unsigned: get<int64_t>() converts it.
                result = unchecked((long)unsignedValue);
                return true;
            }
            // nlohmann reads an integer literal past uint64 as a float.
            return false;
        }
        if (value.TryGetValue(out long l)) result = l;
        else if (value.TryGetValue(out int i)) result = i;
        else if (value.TryGetValue(out short s)) result = s;
        else if (value.TryGetValue(out sbyte sb)) result = sb;
        else if (value.TryGetValue(out byte b)) result = b;
        else if (value.TryGetValue(out ushort us)) result = us;
        else if (value.TryGetValue(out uint ui)) result = ui;
        else if (value.TryGetValue(out ulong ul)) result = unchecked((long)ul);
        else return false;
        return true;
    }

    /// <summary>nlohmann's <c>is_number_float()</c> + <c>get&lt;double&gt;()</c>.</summary>
    private static bool TryGetFloat(JsonNode? node, out double result)
    {
        result = 0;
        if (node is not JsonValue value) return false;
        if (value.TryGetValue<JsonElement>(out var element))
        {
            if (element.ValueKind != JsonValueKind.Number || TryGetInteger(node, out _)) return false;
            result = element.GetDouble();
            return true;
        }
        if (value.TryGetValue(out double d)) result = d;
        else if (value.TryGetValue(out float f)) result = f;
        else if (value.TryGetValue(out decimal m)) result = (double)m;
        else return false;
        return true;
    }

    /// <summary>Port of <c>ExecutorStatsFromJson</c>: converts JSON written by <see cref="ExecutorStatsToJson"/> back to
    /// <see cref="ExecutorStats"/>. Missing fields are left empty. Throws InvalidArgument if a field has the wrong
    /// type.</summary>
    public static ExecutorStats ExecutorStatsFromJson(JsonNode? json)
    {
        if (json is not JsonObject obj) throw LiteRtLmException.InvalidArgument("Executor stats must be a JSON object.");
        var stats = new ExecutorStats();

        if (FindField(obj, ModuleNameKey) is { } moduleName)
        {
            if (moduleName is not JsonValue v || v.GetValueKind() != JsonValueKind.String) throw WrongTypeError(ModuleNameKey, "a string");
            stats.ModuleName = v.GetValue<string>();
        }

        if (FindField(obj, MetricsKey) is { } metricsNode)
        {
            if (metricsNode is not JsonObject metrics) throw WrongTypeError(MetricsKey, "an object");
            foreach (var (name, value) in metrics)
            {
                if (TryGetInteger(value, out long l)) stats.Metrics.Add(new(name, l));
                else if (TryGetFloat(value, out double d)) stats.Metrics.Add(new(name, d));
                else throw WrongTypeError($"{MetricsKey}.{name}", "a number");
            }
        }

        if (FindField(obj, LatenciesUsKey) is { } latenciesNode)
        {
            if (latenciesNode is not JsonObject latenciesUs) throw WrongTypeError(LatenciesUsKey, "an object");
            foreach (var (name, value) in latenciesUs)
            {
                if (!TryGetInteger(value, out long us)) throw WrongTypeError($"{LatenciesUsKey}.{name}", "an integer");
                stats.Latencies.Add(new(name, FromMicroseconds(us)));
            }
        }

        if (FindField(obj, SubstatsKey) is { } substatsNode)
        {
            if (substatsNode is not JsonArray substats) throw WrongTypeError(SubstatsKey, "an array");
            foreach (var substatJson in substats) stats.Substats.Add(ExecutorStatsFromJson(substatJson));
        }
        return stats;
    }

    /// <summary><c>absl::Microseconds</c>. Port note: TimeSpan's range is smaller than absl::Duration's, so latencies
    /// beyond it saturate.</summary>
    private static TimeSpan FromMicroseconds(long us) =>
        us > TimeSpan.MaxValue.Ticks / TimeSpan.TicksPerMicrosecond ? TimeSpan.MaxValue
        : us < TimeSpan.MinValue.Ticks / TimeSpan.TicksPerMicrosecond ? TimeSpan.MinValue
        : TimeSpan.FromTicks(us * TimeSpan.TicksPerMicrosecond);

    /// <summary>Port of <c>GetExecutorStats</c>: the executor stats of the end-of-turn message
    /// <paramref name="message"/>, or null if it has none. Throws InvalidArgument if they are malformed.</summary>
    public static ExecutorStats? GetExecutorStats(JsonNode? message)
    {
        if (message is not JsonObject obj) return null;
        var executorStats = FindField(obj, ExecutorStatsKey);
        return executorStats is null ? null : ExecutorStatsFromJson(executorStats);
    }
}
