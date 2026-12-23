// Port of runtime/conversation/end_of_turn_test.cc.
//
// Port note: messages are JsonNodes, compared with JsonNode.DeepEquals; StatusOr errors are LiteRtLmException.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class EndOfTurnTests
{
    private static ExecutorStats MtpStats()
    {
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.AccumulatePlainStep(TimeSpan.FromMicroseconds(51234));
        stats.AccumulateMtpRound(draftedTokens: 3, acceptedTokens: 2, emittedTokens: 3, TimeSpan.FromMicroseconds(100),
            TimeSpan.FromMicroseconds(200), TimeSpan.FromMicroseconds(300));
        stats.Accumulate("acceptance_rate", 0.5);
        stats.Substats.Add(new ExecutorStats { ModuleName = "Drafter" });
        stats.Substats[^1].Accumulate("drafter_steps", 3L);
        return stats;
    }

    private static void AssertJsonEqual(string expected, JsonNode? actual) =>
        Assert.True(JsonNode.DeepEquals(JsonNode.Parse(expected), actual), actual?.ToJsonString() ?? "null");

    private static JsonObject Parse(string json) => (JsonObject)JsonNode.Parse(json)!;

    [Fact]
    public void FinishReasonToString()
    {
        Assert.Equal("stop", EndOfTurn.FinishReasonToString(FinishReason.Stop));
        Assert.Equal("max_tokens", EndOfTurn.FinishReasonToString(FinishReason.MaxTokens));
        Assert.Equal("appended", EndOfTurn.FinishReasonToString(FinishReason.Appended));
        Assert.Equal("cancelled", EndOfTurn.FinishReasonToString(FinishReason.Cancelled));
    }

    [Fact]
    public void CreateEndOfTurnMessageWithStats()
    {
        var message = EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, new ExecutorStats { ModuleName = "LLM" });

        AssertJsonEqual("""
            {
              "role": "assistant",
              "finish_reason": "stop",
              "executor_stats": {
                "module_name": "LLM", "metrics": {}, "latencies_us": {}, "substats": []
              }
            }
            """, message);
    }

    [Fact]
    public void CreateEndOfTurnMessageWithoutStats()
    {
        var message = EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, null);

        AssertJsonEqual("""{"role": "assistant", "finish_reason": "appended", "executor_stats": null}""", message);
    }

    [Fact]
    public void IsEndOfTurnMessage()
    {
        Assert.True(EndOfTurn.IsEndOfTurnMessage(EndOfTurn.CreateEndOfTurnMessage(FinishReason.MaxTokens, MtpStats())));
        Assert.True(EndOfTurn.IsEndOfTurnMessage(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, null)));
        // Reasons added later still end the turn.
        Assert.True(EndOfTurn.IsEndOfTurnMessage(Parse("""{"role": "assistant", "finish_reason": "tool_calls"}""")));
        // The old end-of-turn marker.
        Assert.True(EndOfTurn.IsEndOfTurnMessage(null));
    }

    [Fact]
    public void IsEndOfTurnMessageIsFalseForChunks()
    {
        Assert.False(EndOfTurn.IsEndOfTurnMessage(Parse("""
            {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}
            """)));
        Assert.False(EndOfTurn.IsEndOfTurnMessage(Parse("""{"role": "assistant", "channels": {"thought": "Hmm"}}""")));
        // A null `finish_reason` counts as missing, like a null `executor_stats`.
        Assert.False(EndOfTurn.IsEndOfTurnMessage(Parse("""{"role": "assistant", "finish_reason": null}""")));
        Assert.False(EndOfTurn.IsEndOfTurnMessage(new JsonObject()));
        Assert.False(EndOfTurn.IsEndOfTurnMessage(new JsonArray()));
    }

    [Fact]
    public void ExecutorStatsToJson()
    {
        AssertJsonEqual("""
            {
              "module_name": "LLM",
              "metrics": {
                "plain_steps": 1,
                "mtp_rounds": 1,
                "mtp_num_draft_tokens": 3,
                "mtp_num_accepted_tokens": 2,
                "mtp_emitted_tokens": 3,
                "acceptance_rate": 0.5
              },
              "latencies_us": {
                "plain_step_time": 51234,
                "mtp_drafting_time": 100,
                "mtp_verify_time": 200,
                "mtp_round_time": 300
              },
              "substats": [{
                "module_name": "Drafter",
                "metrics": {"drafter_steps": 3},
                "latencies_us": {},
                "substats": []
              }]
            }
            """, EndOfTurn.ExecutorStatsToJson(MtpStats()));
    }

    [Fact]
    public void ExecutorStatsRoundTrip()
    {
        var stats = MtpStats();

        // Go through the serialized string, as the bindings do.
        var roundTrip = EndOfTurn.ExecutorStatsFromJson(JsonNode.Parse(EndOfTurn.ExecutorStatsToJson(stats).ToJsonString()));

        Assert.Equal(stats.ModuleName, roundTrip.ModuleName);
        Assert.Equal(stats.Metrics, roundTrip.Metrics);
        Assert.Equal(stats.Latencies, roundTrip.Latencies);
        Assert.Single(roundTrip.Substats);
        Assert.Equal("Drafter", roundTrip.Substats[0].ModuleName);
        Assert.Equal(stats.Substats[0].Metrics, roundTrip.Substats[0].Metrics);
        // Integer and double metrics keep their types.
        Assert.True(roundTrip.GetMetric("plain_steps")!.Value.IsInt64);
        Assert.True(roundTrip.GetMetric("acceptance_rate")!.Value.IsDouble);
    }

    [Fact]
    public void ExecutorStatsToJsonLeavesOutNonFiniteMetrics()
    {
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.Accumulate("nan", double.NaN);
        stats.Accumulate("inf", double.PositiveInfinity);
        stats.Accumulate("rate", 0.5);

        var json = EndOfTurn.ExecutorStatsToJson(stats);

        AssertJsonEqual("""{"rate": 0.5}""", json["metrics"]);
        EndOfTurn.ExecutorStatsFromJson(JsonNode.Parse(json.ToJsonString()));
    }

    [Fact]
    public void ExecutorStatsFromJsonLeavesMissingFieldsEmpty()
    {
        var stats = EndOfTurn.ExecutorStatsFromJson(Parse("""{"metrics": {"a": 1}}"""));

        Assert.Equal("", stats.ModuleName);
        Assert.Equal([new KeyValuePair<string, MetricValue>("a", new MetricValue(1L))], stats.Metrics);
        Assert.Empty(stats.Latencies);
        Assert.Empty(stats.Substats);
    }

    [Theory]
    [InlineData("""[]""", "Executor stats must be a JSON object.")]
    [InlineData("""{"module_name": 1}""", "Executor stats field \"module_name\" must be a string.")]
    [InlineData("""{"metrics": []}""", "Executor stats field \"metrics\" must be an object.")]
    [InlineData("""{"metrics": {"a": "1"}}""", "Executor stats field \"metrics.a\" must be a number.")]
    [InlineData("""{"latencies_us": {"a": 1.5}}""", "Executor stats field \"latencies_us.a\" must be an integer.")]
    [InlineData("""{"substats": {}}""", "Executor stats field \"substats\" must be an array.")]
    [InlineData("""{"substats": [{"metrics": {"a": true}}]}""", "Executor stats field \"metrics.a\" must be a number.")]
    public void ExecutorStatsFromJsonRejectsWrongTypes(string json, string message)
    {
        // Port note: upstream checks the status code only; the messages are end_of_turn.cc's.
        var error = Assert.Throws<LiteRtLmException>(() => EndOfTurn.ExecutorStatsFromJson(JsonNode.Parse(json)));
        Assert.Equal(StatusCode.InvalidArgument, error.Code);
        Assert.Equal(message, error.Message);
    }

    [Fact]
    public void GetExecutorStats()
    {
        var stats = EndOfTurn.GetExecutorStats(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, MtpStats()));

        Assert.NotNull(stats);
        Assert.Equal(1, stats.PlainSteps);
        Assert.Equal(TimeSpan.FromMicroseconds(300), stats.MtpRoundTime);
    }

    [Fact]
    public void GetExecutorStatsReturnsNulloptWithoutStats()
    {
        Assert.Null(EndOfTurn.GetExecutorStats(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, null)));
        Assert.Null(EndOfTurn.GetExecutorStats(null));
        Assert.Null(EndOfTurn.GetExecutorStats(Parse("""{"finish_reason": "stop"}""")));
    }

    [Fact]
    public void GetExecutorStatsReturnsErrorForInvalidStats()
    {
        var error = Assert.Throws<LiteRtLmException>(() =>
            EndOfTurn.GetExecutorStats(Parse("""{"finish_reason": "stop", "executor_stats": []}""")));
        Assert.Equal(StatusCode.InvalidArgument, error.Code);
    }

    // The tests of the language bindings parse `runtime/testdata/end_of_turn.json`, so it has to stay what the writer
    // emits.
    [Fact]
    public void BindingTestdataMatchesTheWriter()
    {
        var message = Parse(File.ReadAllText(Path.Combine(TestData.Root, "runtime", "testdata", "end_of_turn.json")));

        Assert.True(EndOfTurn.IsEndOfTurnMessage(message));
        Assert.Equal(EndOfTurn.FinishReasonToString(FinishReason.MaxTokens), (string?)message["finish_reason"]);
        var stats = EndOfTurn.GetExecutorStats(message);
        Assert.NotNull(stats);
        Assert.True(JsonNode.DeepEquals(message["executor_stats"], EndOfTurn.ExecutorStatsToJson(stats)));
    }

    // ---- Port additions ----

    [Fact]
    public void ExecutorStatsToJsonWritesWholeDoublesAsFloats()
    {
        // nlohmann writes the double 20.0 as 20.0, so it reads back as a double.
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.Accumulate("whole", 20.0);
        stats.Accumulate("negative_zero", -0.0);
        stats.Accumulate("big", 1e20);
        stats.Accumulate("count", 20L);
        string text = EndOfTurn.ExecutorStatsToJson(stats).ToJsonString();
        Assert.Contains("\"whole\":20.0", text);
        Assert.Contains("\"negative_zero\":-0.0", text);
        Assert.Contains("\"big\":1e+20", text);
        Assert.Contains("\"count\":20}", text);
        var roundTrip = EndOfTurn.ExecutorStatsFromJson(JsonNode.Parse(text));
        Assert.Equal(stats.Metrics, roundTrip.Metrics);
    }

    [Fact]
    public void ExecutorStatsFromJsonReadsInMemoryValuesByType()
    {
        var stats = EndOfTurn.ExecutorStatsFromJson(new JsonObject
        {
            ["metrics"] = new JsonObject { ["i"] = 3, ["d"] = 0.25, ["f"] = 1.5f },
            ["latencies_us"] = new JsonObject { ["t"] = 7 },
        });
        Assert.Equal(new MetricValue(3L), stats.GetMetric("i"));
        Assert.Equal(new MetricValue(0.25), stats.GetMetric("d"));
        Assert.Equal(new MetricValue(1.5), stats.GetMetric("f"));
        Assert.Equal(TimeSpan.FromMicroseconds(7), stats.GetLatency("t"));
    }

    [Fact]
    public void ExecutorStatsToJsonTruncatesLatenciesToWholeMicroseconds()
    {
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.Accumulate("t", TimeSpan.FromTicks(19));
        stats.Accumulate("neg", TimeSpan.FromTicks(-19));
        AssertJsonEqual("""{"t": 1, "neg": -1}""", EndOfTurn.ExecutorStatsToJson(stats)["latencies_us"]);
    }
}
