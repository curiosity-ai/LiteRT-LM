// Port of the end-of-turn cases of runtime/conversation/internal_callback_util_test.cc (OnDone,
// OnDoneWithExecutorStats).
//
// Port note: the user callback receives messages; the internal callback reports errors by throwing out of OnResponses
// (see InternalCallback.cs), so the fixture's status is the exception, if any.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class InternalCallbackTests
{
    private readonly List<JsonObject> _output = [];
    private bool _done;
    private JsonObject? _endOfTurn;
    private readonly Gemma3DataProcessor _modelDataProcessor;
    private readonly DataProcessorArguments _processorArgs = new();
    private readonly List<Channel> _channels = [];

    public InternalCallbackTests()
    {
        // Need a tool in the preface to trigger tool call parsing. The actual tool definition is unimportant.
        var preface = new JsonPreface
        {
            Tools = JsonNode.Parse("""
                [{
                  "name": "tool_name",
                  "parameters": { "properties": { "x": { "type": "integer" } } }
                }]
                """),
        };
        _modelDataProcessor = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), preface);
    }

    /// <summary>CreateUserMessageCallback: appends content chunks to the output, and on the end of the turn sets done
    /// and the end-of-turn message.</summary>
    private void UserCallback(JsonObject message)
    {
        if (EndOfTurn.IsEndOfTurnMessage(message))
        {
            _done = true;
            _endOfTurn = message;
        }
        else
        {
            _output.Add(message);
        }
    }

    private InternalCallback CreateInternalCallback() =>
        new(_modelDataProcessor, _processorArgs, _channels, UserCallback, cancelCallback: null, completeMessageCallback: null,
            openChannelName: null, returnErrorOnMaxTokensReached: false, streamToolCalls: false, toolCallChannelName: "tool_call");

    [Fact]
    public void OnDone()
    {
        var callback = CreateInternalCallback();

        callback.OnResponses(new Responses(TaskState.Done));

        Assert.Empty(_output);
        Assert.True(_done);
        Assert.True(JsonNode.DeepEquals(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, null), _endOfTurn));
    }

    [Fact]
    public void OnDoneWithExecutorStats()
    {
        var callback = CreateInternalCallback();
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.AccumulatePlainStep(TimeSpan.FromMicroseconds(10));
        var done = new Responses(TaskState.Done) { ExecutorStats = stats };

        callback.OnResponses(new Responses(TaskState.Processing) { Texts = ["Hello"] });
        callback.OnResponses(done);

        Assert.Single(_output);
        Assert.True(JsonNode.DeepEquals(DataUtils.TextMessage("Hello"), _output[0]));
        Assert.True(JsonNode.DeepEquals(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, stats), _endOfTurn));
    }

    [Fact]
    public void OnMaxNumTokensReachedWithExecutorStats()
    {
        // Port addition: a turn cut off by the context window ends with max_tokens and the decode's stats.
        var callback = CreateInternalCallback();
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.AccumulatePlainStep(TimeSpan.FromMicroseconds(10));

        callback.OnResponses(new Responses(TaskState.Processing) { Texts = ["Hello"] });
        callback.OnResponses(new Responses(TaskState.MaxNumTokensReached) { ExecutorStats = stats });

        Assert.True(JsonNode.DeepEquals(EndOfTurn.CreateEndOfTurnMessage(FinishReason.MaxTokens, stats), _endOfTurn));
    }
}
