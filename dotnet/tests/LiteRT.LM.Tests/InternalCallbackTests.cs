// Port of runtime/conversation/internal_callback_util_test.cc.
//
// Port notes:
// - The user callback receives messages; the internal callback reports errors by throwing out of OnResponses (see
//   InternalCallback.cs). The fixture's Call feeds a response like upstream's `callback(...)` and records a thrown
//   error as the status the user callback would have received (and as one user callback call).
// - Not ported: OnError (an error status fed into the callback). The port's sessions throw their errors to the
//   conversation, which removes a cancelled turn itself; the internal callback only sees responses.
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using Channel = LiteRT.LM.Conversation.Channel;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class InternalCallbackTests
{
    private readonly List<JsonObject> _output = [];
    private bool _done;
    private Exception? _status;
    private int _numCalls;
    private JsonObject? _endOfTurn;
    private readonly ModelDataProcessor _modelDataProcessor;
    private readonly DataProcessorArguments _processorArgs = new();
    private List<Channel> _channels = [];

    /// <summary>Need a tool in the preface to trigger tool call parsing. The actual tool definition is unimportant.</summary>
    private static JsonPreface ToolPreface() => new()
    {
        Tools = JsonNode.Parse("""
            [{
              "name": "tool_name",
              "parameters": { "properties": { "x": { "type": "integer" } } }
            }]
            """),
    };

    public InternalCallbackTests()
    {
        _modelDataProcessor = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), ToolPreface());
    }

    /// <summary>The InternalCallbackChannelTest fixture: the Gemma 3 processor and a thought channel.</summary>
    private void UseChannelFixture() => _channels = [new Channel("thought", "<|channel>thought\n", "<channel|>")];

    private static JsonObject TextMessage(string text) => DataUtils.TextMessage(text);

    private static JsonObject ChannelMessage(string text, string channelName)
    {
        var message = new JsonObject { ["role"] = "assistant", ["channels"] = new JsonObject { [channelName] = text } };
        if (channelName == "thought") message["reasoning_content"] = text;
        return message;
    }

    private static JsonObject Parse(string json) => (JsonObject)JsonNode.Parse(json)!;

    private const string ToolNameX1 = """
        {
          "role": "assistant",
          "tool_calls": [{ "type": "function", "function": { "name": "tool_name", "arguments": { "x": 1 } } }]
        }
        """;

    /// <summary>CreateUserMessageCallback: appends content chunks to the output, and on the end of the turn sets done
    /// and the end-of-turn message.</summary>
    private void UserCallback(JsonObject message)
    {
        _numCalls++;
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

    private InternalCallback CreateInternalCallback(Action? cancelCallback = null, Action<JsonObject>? completeMessageCallback = null,
        string? openChannelName = null, bool returnErrorOnMaxTokensReached = false, bool streamToolCalls = false,
        IReadOnlyList<Channel>? channels = null, ModelDataProcessor? processor = null) =>
        new(processor ?? _modelDataProcessor, _processorArgs, channels ?? _channels, UserCallback, cancelCallback, completeMessageCallback,
            openChannelName, returnErrorOnMaxTokensReached, streamToolCalls, toolCallChannelName: "tool_call");

    /// <summary>Feeds <paramref name="responses"/>; an error ends the turn for the user like upstream's error status.</summary>
    private void Call(InternalCallback callback, Responses responses)
    {
        try
        {
            callback.OnResponses(responses);
        }
        catch (LiteRtLmException e)
        {
            _numCalls++;
            _done = true;
            _status ??= e;
        }
    }

    private void Call(InternalCallback callback, string text) => Call(callback, new Responses(TaskState.Processing) { Texts = [text] });

    private void CallAll(InternalCallback callback, params string[] texts)
    {
        foreach (var t in texts) Call(callback, t);
    }

    private void Done(InternalCallback callback) => Call(callback, new Responses(TaskState.Done));

    private void AssertOutput(params JsonObject[] expected)
    {
        Assert.True(expected.Length == _output.Count && expected.Zip(_output).All(p => JsonNode.DeepEquals(p.First, p.Second)),
            $"Expected: {string.Join(" | ", expected.Select(m => m.ToJsonString()))}\nActual:   {string.Join(" | ", _output.Select(m => m.ToJsonString()))}");
    }

    private static void AssertJson(JsonNode? expected, JsonNode? actual) =>
        Assert.True(JsonNode.DeepEquals(expected, actual), $"Expected: {expected?.ToJsonString()}\nActual:   {actual?.ToJsonString()}");

    private void AssertStatus(StatusCode code)
    {
        var e = Assert.IsAssignableFrom<LiteRtLmException>(_status);
        Assert.Equal(code, e.Code);
    }

    [Fact]
    public void OnDone()
    {
        var callback = CreateInternalCallback();

        Done(callback);

        Assert.Empty(_output);
        Assert.True(_done);
        Assert.Null(_status);
        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, null), _endOfTurn);
    }

    [Fact]
    public void OnDoneWithExecutorStats()
    {
        var callback = CreateInternalCallback();
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.AccumulatePlainStep(TimeSpan.FromMicroseconds(10));
        var done = new Responses(TaskState.Done) { ExecutorStats = stats };

        Call(callback, "Hello");
        Call(callback, done);

        AssertOutput(TextMessage("Hello"));
        Assert.Null(_status);
        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Stop, stats), _endOfTurn);
    }

    [Fact]
    public void OnMaxNumTokensReachedWithExecutorStats()
    {
        // Port addition: a turn cut off by the context window ends with max_tokens and the decode's stats.
        var callback = CreateInternalCallback();
        var stats = new ExecutorStats { ModuleName = "LLM" };
        stats.AccumulatePlainStep(TimeSpan.FromMicroseconds(10));

        Call(callback, "Hello");
        Call(callback, new Responses(TaskState.MaxNumTokensReached) { ExecutorStats = stats });

        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.MaxTokens, stats), _endOfTurn);
    }

    [Fact]
    public void Text()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "this ", "is ", "some ", "text");
        AssertOutput(TextMessage("this "), TextMessage("is "), TextMessage("some "), TextMessage("text"));
    }

    [Fact]
    public void ToolCall()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name", "(x=1)", "\n```");
        AssertOutput(Parse(ToolNameX1));
    }

    [Fact]
    public void ToolCallStreaming()
    {
        var callback = CreateInternalCallback(streamToolCalls: true);
        CallAll(callback, "```tool_code\n", "tool_name", "(x=1)", "\n```");
        AssertOutput(ChannelMessage("tool_name", "tool_call"), ChannelMessage("(x=1)", "tool_call"), Parse(ToolNameX1));
    }

    [Fact]
    public void TextAndToolCall()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "this ", "is ", "some ", "text\n", "```tool_code\n", "tool_name", "(x=1)", "\n```");
        AssertOutput(TextMessage("this "), TextMessage("is "), TextMessage("some "), TextMessage("text\n"), Parse(ToolNameX1));
    }

    [Fact]
    public void SplitCodeFenceStart()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_", "code\n", "tool_name", "(x=1)", "\n```");
        AssertOutput(Parse(ToolNameX1));
    }

    [Fact]
    public void TextBeforeSplitCodeFenceStart()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "text```tool_", "code\n", "tool_name", "(x=1)", "\n```");
        AssertOutput(TextMessage("text"), Parse(ToolNameX1));
    }

    [Fact]
    public void ToolCallAfterSplitCodeFenceStart()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```", "tool_code\ntool_name", "(x=1)", "\n```");
        AssertOutput(Parse(ToolNameX1));
    }

    [Fact]
    public void TextOnBothSidesOfCodeFenceStart()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "text```tool_code\ntool_name", "(x=1)", "\n```");
        AssertOutput(TextMessage("text"), Parse(ToolNameX1));
    }

    [Fact]
    public void SplitCodeFenceEnd()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=1)", "\n`", "``");
        AssertOutput(Parse(ToolNameX1));
    }

    [Fact]
    public void TextBeforeSplitCodeFenceEnd()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=", "1)\n``", "`");
        AssertOutput(Parse(ToolNameX1));
    }

    [Fact]
    public void TextAfterSplitCodeFenceEnd()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=1)", "\n`", "``text");
        AssertOutput(Parse(ToolNameX1), TextMessage("text"));
    }

    [Fact]
    public void OnNextTextOnBothSidesOfSplitCodeFenceEnd()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=", "1)\n`", "``text");
        AssertOutput(Parse(ToolNameX1), TextMessage("text"));
    }

    [Fact]
    public void ParallelToolCalls()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_a(x=1)\n", "tool_b(y='z')", "\n```");
        AssertOutput(Parse("""
            {
              "role": "assistant",
              "tool_calls": [
                { "type": "function", "function": { "name": "tool_a", "arguments": { "x": 1 } } },
                { "type": "function", "function": { "name": "tool_b", "arguments": { "y": "z" } } }
              ]
            }
            """));
    }

    [Fact]
    public void TwoConsecutiveToolCodeBlocks()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_a(x=1)\n", "``````tool_code\n", "tool_b(y='z')\n", "```");
        AssertOutput(
            Parse("""{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "tool_a", "arguments": {"x": 1}}}]}"""),
            Parse("""{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "tool_b", "arguments": {"y": "z"}}}]}"""));
    }

    [Fact]
    public void IncompleteToolCodeBlock()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=1)");
        Done(callback);
        // The incomplete tool code block is sent to the callback as a text message.
        AssertOutput(TextMessage("```tool_code\ntool_name(x=1)"));
    }

    [Fact]
    public void WrongCodeFenceStart()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool\n", "tool_name(x=1)", "\n```");
        Done(callback);
        AssertOutput(TextMessage("```tool\n"), TextMessage("tool_name(x=1)"), TextMessage("\n"), TextMessage("```"));
    }

    [Fact]
    public void WrongCodeFenceEnd()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "tool_name(x=1)", "\n``x");
        Done(callback);
        AssertOutput(TextMessage("```tool_code\ntool_name(x=1)\n``x"));
    }

    [Fact]
    public void InvalidFunctionCall()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "not a function call", "\n```");
        Assert.True(_done);
        AssertStatus(StatusCode.InvalidArgument);
    }

    [Fact]
    public void NothingIsSentAfterAnError()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "not a function call", "\n```", "more text");
        Done(callback);
        Assert.Equal(1, _numCalls);
        AssertStatus(StatusCode.InvalidArgument);
    }

    [Fact]
    public void ToolCallWithCompleteMessageCallback()
    {
        // When the system flushes the complete message (e.g. to record the history), tool call blocks aren't stripped
        // out as raw channels before the message formatter can parse them into structured tool calls.
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m);
        CallAll(callback, "```tool_code\n", "tool_name", "(x=1)", "\n```", "some text");
        Done(callback);
        Assert.NotNull(finalMessage);
        AssertJson(Parse("""
            {
              "role": "assistant",
              "content": [{"type": "text", "text": "some text"}],
              "tool_calls": [{ "type": "function", "function": { "name": "tool_name", "arguments": { "x": 1 } } }]
            }
            """), finalMessage);
    }

    // ---- InternalCallbackChannelTest ----

    [Fact]
    public void ChannelStream()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback();
        CallAll(callback, "<|channel>thought\n", "I ", "am ", "thinking", "<channel|>");
        AssertOutput(ChannelMessage("I ", "thought"), ChannelMessage("am ", "thought"), ChannelMessage("thinking", "thought"));
    }

    [Fact]
    public void SplitChannelEnd()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback();
        CallAll(callback, "<|channel>thought\n", "partial ", "<chan", "nel|>");
        AssertOutput(ChannelMessage("partial ", "thought"));
    }

    [Fact]
    public void ChannelAndText()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback();
        CallAll(callback, "some ", "text\n", "<|chan", "nel>thought\n", "I ", "am ", "thinking", "<channel|>", " more text");
        AssertOutput(TextMessage("some "), TextMessage("text\n"), ChannelMessage("I ", "thought"), ChannelMessage("am ", "thought"),
            ChannelMessage("thinking", "thought"), TextMessage(" more text"));
    }

    [Fact]
    public void IncompleteChannel()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback();
        CallAll(callback, "<|channel>thought\n", "this is ");
        Done(callback);
        AssertOutput(ChannelMessage("this is ", "thought"));
    }

    [Fact]
    public void ChannelStreamWithCompleteMessageCallback()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m);
        CallAll(callback, "Hello", "<|channel>thought\n", "I am thinking", "<channel|>", " World!");
        Done(callback);
        AssertJson(Parse("""
            {
              "role": "assistant",
              "content": [{"type": "text", "text": "Hello World!"}],
              "channels": { "thought": "I am thinking" },
              "reasoning_content": "I am thinking"
            }
            """), finalMessage);
    }

    [Fact]
    public void ChannelStreamUnclosedWithCompleteMessageCallback()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m);
        CallAll(callback, "<|channel>thought\n", "I am thinking");
        Done(callback);
        Assert.NotNull(finalMessage);
        Assert.Equal("I am thinking", (string?)finalMessage["channels"]?["thought"]);
        Assert.Equal("I am thinking", (string?)finalMessage["reasoning_content"]);
    }

    [Fact]
    public void OpenChannelAtStartNoEndTag()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback(openChannelName: "thought");
        Call(callback, "I am thinking");
        Done(callback);
        AssertOutput(ChannelMessage("I am thinking", "thought"));
    }

    [Fact]
    public void OpenChannelAtStartWithEndTag()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback(openChannelName: "thought");
        CallAll(callback, "hmm<channel|>", " world");
        Done(callback);
        AssertOutput(ChannelMessage("hmm", "thought"), TextMessage(" world"));
    }

    private static readonly List<Channel> QwenChannels = [new("thought", "<think>\n", "\n</think>")];

    [Fact]
    public void EmptyChannelSharedNewlineStreamingSplitChunks()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: QwenChannels);
        CallAll(callback, "<think>\n", "</", "think>", "\n\nTokyo");
        Done(callback);
        AssertOutput(TextMessage("\n\nTokyo"));
        Assert.NotNull(finalMessage);
        Assert.Equal("\n\nTokyo", (string?)finalMessage["content"]?[0]?["text"]);
        Assert.Equal("", (string?)finalMessage["channels"]?["thought"]);
    }

    [Fact]
    public void EmptyChannelSharedNewlineOpenAtStart()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, openChannelName: "thought", channels: QwenChannels);
        CallAll(callback, "</", "think>\n\nTokyo");
        Done(callback);
        AssertOutput(TextMessage("\n\nTokyo"));
        Assert.NotNull(finalMessage);
        Assert.Equal("\n\nTokyo", (string?)finalMessage["content"]?[0]?["text"]);
        Assert.Equal("", (string?)finalMessage["channels"]?["thought"]);
    }

    [Fact]
    public void SharedNewlinePartialPrefixThenThoughtContent()
    {
        UseChannelFixture();
        var callback = CreateInternalCallback(channels: QwenChannels);
        CallAll(callback, "<think>\n", "</", "not_end\n</think>\n\nHi");
        Done(callback);
        AssertOutput(ChannelMessage("</not_end", "thought"), TextMessage("\n\nHi"));
    }

    [Fact]
    public void SharedNewlinePartialPrefixThenDone()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: QwenChannels);
        CallAll(callback, "<think>\n", "</");
        Done(callback);
        AssertOutput(ChannelMessage("</", "thought"));
        Assert.NotNull(finalMessage);
        Assert.Equal("</", (string?)finalMessage["channels"]?["thought"]);
        Assert.Equal("</", (string?)finalMessage["reasoning_content"]);
    }

    [Fact]
    public void CustomReasoningChannelName()
    {
        UseChannelFixture();
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m,
            channels: [new Channel("reasoning", "<|channel>reasoning\n", "<channel|>", IsReasoningChannel: true)]);
        CallAll(callback, "<|channel>reasoning\n", "I am thinking");
        Done(callback);
        Assert.NotNull(finalMessage);
        Assert.Equal("I am thinking", (string?)finalMessage["channels"]?["reasoning"]);
        Assert.Equal("I am thinking", (string?)finalMessage["reasoning_content"]);
    }

    [Fact]
    public void NoCompleteMessageAfterAnError()
    {
        // A tool call that fails to parse while streaming ends the turn with an error. Removing the thought channel from
        // the complete text leaves an unclosed code fence that parses as plain text, so the complete message must not be
        // recorded, and nothing more reaches the user callback.
        UseChannelFixture();
        bool completeCalled = false;
        var callback = CreateInternalCallback(completeMessageCallback: _ => completeCalled = true);
        CallAll(callback, "```tool_code\n", "not a function call", "<|channel>thought\nfoo", "\n```");
        Done(callback);
        Assert.Equal(1, _numCalls);
        AssertStatus(StatusCode.InvalidArgument);
        Assert.False(completeCalled);
    }

    [Fact]
    public void NoCompleteMessageAfterAnErrorInFinalFlush()
    {
        // The first parse error can also come from the final flush in SendCompleteMessage: the check after the flush must
        // see it and skip the complete message. To get there, the code fence end is a regex that the streaming scan, which
        // looks for the literal text, never finds. The tool call stays buffered until the turn is done, and the flush is
        // the first place it is parsed.
        UseChannelFixture();
        var processor = new Gemma3DataProcessor(new Gemma3DataProcessorConfig { EscapeFenceStrings = false, CodeFenceEnd = "\n`{3}" }, ToolPreface());
        bool completeCalled = false;
        var callback = CreateInternalCallback(completeMessageCallback: _ => completeCalled = true, processor: processor);
        CallAll(callback, "```tool_code\n", "not a function call", "<|channel>thought\nfoo", "\n```");
        // Nothing was sent to the user callback while streaming.
        Assert.Equal(0, _numCalls);
        Done(callback);
        Assert.Equal(1, _numCalls);
        AssertStatus(StatusCode.InvalidArgument);
        Assert.False(completeCalled);
    }

    [Fact]
    public void MaxNumTokensReachedReturnsError()
    {
        bool cancelCalled = false;
        bool completeCalled = false;
        var callback = CreateInternalCallback(() => cancelCalled = true, _ => completeCalled = true, returnErrorOnMaxTokensReached: true);
        Call(callback, "Hello");
        Call(callback, new Responses(TaskState.MaxNumTokensReached));
        Assert.True(cancelCalled);
        Assert.False(completeCalled);
        Assert.True(_done);
        AssertStatus(StatusCode.ResourceExhausted);
        Assert.True(ExecutorUtils.IsContextLimitReachedError(_status));
    }

    [Fact]
    public void DependentTaskFailedCarriesPayloadUnlikeFailed()
    {
        {
            var callback = CreateInternalCallback(completeMessageCallback: _ => { });
            Call(callback, new Responses(TaskState.DependentTaskFailed));
            Assert.True(_done);
            AssertStatus(StatusCode.Internal);
            Assert.True(LiteRtLmException.IsDependentTaskFailedError(_status));
            Assert.False(ExecutorUtils.IsContextLimitReachedError(_status));
        }
        _done = false;
        _status = null;
        {
            var callback = CreateInternalCallback(completeMessageCallback: _ => { });
            Call(callback, new Responses(TaskState.Failed));
            Assert.True(_done);
            AssertStatus(StatusCode.Internal);
            Assert.False(LiteRtLmException.IsDependentTaskFailedError(_status));
        }
    }

    [Fact]
    public void MaxNumTokensReachedTreatedAsDoneWhenFlagIsFalse()
    {
        bool cancelCalled = false;
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(() => cancelCalled = true, m => finalMessage = m, returnErrorOnMaxTokensReached: false);
        Call(callback, "Hello");
        Call(callback, new Responses(TaskState.MaxNumTokensReached));
        Assert.False(cancelCalled);
        Assert.True(_done);
        Assert.Null(_status);
        AssertJson(Parse("""{"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}"""), finalMessage);
        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.MaxTokens, null), _endOfTurn);
    }

    [Fact]
    public void EmptyToolCallFenceDoesNotEmitEmptyMessage()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, "```tool_code\n", "\n```", "Hello");
        Done(callback);
        AssertOutput(TextMessage("Hello"));
        Assert.True(_done);
        Assert.Null(_status);
    }

    [Fact]
    public void WhitespaceOnlyTextChunkIsPreserved()
    {
        var callback = CreateInternalCallback();
        CallAll(callback, " ", "\n", "Hello");
        Done(callback);
        AssertOutput(TextMessage(" "), TextMessage("\n"), TextMessage("Hello"));
        Assert.True(_done);
        Assert.Null(_status);
    }

    /// <summary>The generic processor with a JSON tool call syntax and a text content config that share the
    /// <c>&lt;|message_model|&gt;</c> prefix.</summary>
    private static GenericDataProcessor CreateMessageModelProcessor(JsonPreface preface) =>
        GenericDataProcessor.Create(new GenericDataProcessorConfig
        {
            ToolCallConfig = new ToolCallConfig
            {
                FenceStart = "<|message_model|>",
                FenceEnd = "<|end_message|>",
                JsonSyntax = new ToolCallConfig.Types.JsonSyntax { PayloadMarker = "<|content_invoke_tool_json|>" },
            },
            TextContentConfig = new TextContentConfig { Start = "<|message_model|><|content_text|>", End = "<|end_message|>" },
        }, preface);

    private static readonly List<Channel> MessageModelChannels =
        [new("thought", "<|message_model|><|content_thinking|>", "<|end_message|>", IsReasoningChannel: true)];

    [Fact]
    public void GenericTextContentConfigStreamsThoughtTextAndToolCallsCleanly()
    {
        var processor = CreateMessageModelProcessor(new JsonPreface
        {
            Tools = JsonNode.Parse("""
                [{
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "description": "Get weather.",
                    "parameters": { "type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"] }
                  }
                }]
                """),
        });
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: MessageModelChannels, processor: processor);
        // Stream a thinking segment, then a text segment with split delimiters, then two parallel tool calls.
        CallAll(callback,
            "<|message_model|>", "<|content_thinking|>", "Need ", "weather.", "<|end_message|>",
            "<|message_model|>", "<|content_", "text|>", "Checking ", "now.<|end_", "message|>",
            "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>", """{"name":"get_weather","args":{"location":"London"}}""",
            "<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>", """{"name":"get_weather","args":{"location":"Paris"}}<|end_message|>""");
        Done(callback);
        Assert.True(_done);
        Assert.Null(_status);
        Assert.NotNull(finalMessage);
        AssertOutput(
            ChannelMessage("Need ", "thought"),
            ChannelMessage("weather.", "thought"),
            TextMessage("Checking "),
            TextMessage("now."),
            Parse("""{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"location": "London"}}}]}"""),
            Parse("""{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"location": "Paris"}}}]}"""));
        AssertJson(Parse("""
            {
              "role": "assistant",
              "content": [{"type": "text", "text": "Checking now."}],
              "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": {"location": "London"}}},
                {"type": "function", "function": {"name": "get_weather", "arguments": {"location": "Paris"}}}
              ],
              "channels": {"thought": "Need weather."},
              "reasoning_content": "Need weather."
            }
            """), finalMessage);
    }

    [Fact]
    public void GenericTextContentConfigHandlesTruncatedTextSegmentOnDone()
    {
        var processor = GenericDataProcessor.Create(new GenericDataProcessorConfig
        {
            TextContentConfig = new TextContentConfig { Start = "<|message_model|><|content_text|>", End = "<|end_message|>" },
        }, null);
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: [], processor: processor);
        CallAll(callback, "<|message_model|><|content_text|>", "Partial answer");
        Done(callback);
        Assert.True(_done);
        Assert.Null(_status);
        AssertOutput(TextMessage("Partial answer"));
        AssertJson(Parse("""{"role": "assistant", "content": [{"type": "text", "text": "Partial answer"}]}"""), finalMessage);
    }

    /// <summary>The generic processor with <c>&lt;text&gt;</c> text segments and JSON tool calls in
    /// <c>&lt;tool_call&gt;</c>, and an echo tool.</summary>
    private static GenericDataProcessor CreateTextTagProcessor() =>
        GenericDataProcessor.Create(new GenericDataProcessorConfig
        {
            TextContentConfig = new TextContentConfig { Start = "<text>", End = "</text>" },
            ToolCallConfig = new ToolCallConfig { FenceStart = "<tool_call>", FenceEnd = "</tool_call>", JsonSyntax = new ToolCallConfig.Types.JsonSyntax() },
        }, new JsonPreface { Tools = JsonNode.Parse("""[{"type": "function", "function": {"name": "echo"}}]""") });

    [Fact]
    public void GenericTextContentConfigPreservesNestedDelimitersVerbatim()
    {
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: [], processor: CreateTextTagProcessor());
        // Inside <text>...</text>, nested <text> and <tool_call>{bad}</tool_call> must stream verbatim without stripping
        // <text> or triggering tool-call JSON parse errors, matching the final message.
        CallAll(callback, "<text>Keep <text> and ", "<tool_call>{not json}</tool_call></text>");
        Done(callback);
        Assert.True(_done);
        Assert.Null(_status);
        AssertOutput(TextMessage("Keep <text> and "), TextMessage("<tool_call>{not json}</tool_call>"));
        AssertJson(Parse("""{"role": "assistant", "content": [{"type": "text", "text": "Keep <text> and <tool_call>{not json}</tool_call>"}]}"""),
            finalMessage);
    }

    [Fact]
    public void GenericTextContentConfigTruncatedTailPreservesNestedDelimiters()
    {
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: [], processor: CreateTextTagProcessor());
        // Hold back the tail with a partial </text> overlap (</te), then end the stream so that SendCompleteMessage flushes
        // the remaining unclosed text verbatim.
        Call(callback, "<text>Tail <tool_call>{bad}</tool_call></te");
        Done(callback);
        Assert.True(_done);
        Assert.Null(_status);
        AssertOutput(TextMessage("Tail <tool_call>{bad}</tool_call>"), TextMessage("</te"));
        AssertJson(Parse("""{"role": "assistant", "content": [{"type": "text", "text": "Tail <tool_call>{bad}</tool_call></te"}]}"""), finalMessage);
    }

    [Fact]
    public void GenericTextContentConfigHandlesCrossChannelNestingWithSharedPrefix()
    {
        var processor = CreateMessageModelProcessor(new JsonPreface
        {
            Tools = JsonNode.Parse("""
                [{
                  "type": "function",
                  "function": { "name": "echo", "parameters": { "type": "object", "properties": {"msg": {"type": "string"}} } }
                }]
                """),
        });
        JsonObject? finalMessage = null;
        var callback = CreateInternalCallback(completeMessageCallback: m => finalMessage = m, channels: MessageModelChannels, processor: processor);
        // 1. A thought channel containing nested text and tool-call openers stays inside `thought`.
        // 2. A text segment containing nested text and tool-call openers stays verbatim in `content`.
        // 3. A tool call whose JSON string argument contains a nested text opener parses cleanly without splitting the
        //    tool block.
        CallAll(callback,
            "<|message_model|><|content_thinking|>",
            "Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>",
            "<|end_message|>",
            "<|message_model|><|content_text|>",
            "Literal <|message_model|><|content_text|> and <|message_model|>echo<|content_invoke_tool_json|>{bad}",
            "<|end_message|>",
            "<|message_model|>echo<|content_invoke_tool_json|>",
            """{"name":"echo","args":{"msg":"nested <|message_model|><|content_text|> ok"}}""",
            "<|end_message|>");
        Done(callback);
        Assert.True(_done);
        Assert.Null(_status);
        AssertOutput(
            ChannelMessage("Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>", "thought"),
            TextMessage("Literal <|message_model|><|content_text|> and <|message_model|>echo<|content_invoke_tool_json|>{bad}"),
            Parse("""
                {
                  "role": "assistant",
                  "tool_calls": [{"type": "function", "function": {"name": "echo", "arguments": {"msg": "nested <|message_model|><|content_text|> ok"}}}]
                }
                """));
        AssertJson(Parse("""
            {
              "role": "assistant",
              "content": [{
                "type": "text",
                "text": "Literal <|message_model|><|content_text|> and <|message_model|>echo<|content_invoke_tool_json|>{bad}"
              }],
              "tool_calls": [{"type": "function", "function": {"name": "echo", "arguments": {"msg": "nested <|message_model|><|content_text|> ok"}}}],
              "channels": { "thought": "Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>" },
              "reasoning_content": "Plan: mention <|message_model|><|content_text|> and <|content_invoke_tool_json|>"
            }
            """), finalMessage);
    }
}
