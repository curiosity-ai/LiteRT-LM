// Port of runtime/conversation/internal_callback_util.{h,cc}: turns streamed decode responses into message chunks
// (plain text, channel text, tool calls) and, at the end of the turn, into the complete message and the end-of-turn
// message.
//
// Port note: upstream reports failures through StatusOr callbacks and stops delivering after the first error; the port
// throws LiteRtLmException out of OnResponses, which stops the turn the same way, and ignores the responses that come
// after it (upstream's `failed` flag).
using System.Text.Json.Nodes;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

internal sealed class InternalCallback
{
    private enum StreamChannelKind { ToolCall, TextContent, CustomChannel }

    private readonly record struct StreamChannel(StreamChannelKind Kind, Channel Channel);

    private readonly ModelDataProcessor _processor;
    private readonly DataProcessorArguments _args;
    private readonly IReadOnlyList<Channel> _channels;
    private readonly Action<JsonObject> _userCallback;
    private readonly Action? _cancelCallback;
    private readonly Action<JsonObject>? _completeMessageCallback;
    private readonly string? _openChannelName;
    private readonly bool _returnErrorOnMaxTokensReached;
    private readonly bool _streamToolCalls;
    private readonly string _toolCallChannelName;
    private readonly List<StreamChannel> _streamChannels;

    private string _accumulated = "";
    private int _cursor;
    private bool _insideChannel;
    private StreamChannelKind _activeKind = StreamChannelKind.CustomChannel;
    private string _activeEnd = "";
    private string _activeEmptyBodyEnd = "";
    private int _activeStartPos;
    private int _activeStartSize;
    private string _activeName = "";
    private int _toolCallStreamCursor;
    /// <summary>Set once an error ended the turn for the user: nothing is sent after it.</summary>
    private bool _failed;

    public InternalCallback(ModelDataProcessor processor, DataProcessorArguments args, IReadOnlyList<Channel> customChannels,
        Action<JsonObject> userCallback, Action? cancelCallback, Action<JsonObject>? completeMessageCallback, string? openChannelName,
        bool returnErrorOnMaxTokensReached, bool streamToolCalls, string toolCallChannelName)
    {
        _processor = processor;
        _args = args;
        _channels = customChannels;
        _userCallback = userCallback;
        _cancelCallback = cancelCallback;
        _completeMessageCallback = completeMessageCallback;
        _openChannelName = openChannelName;
        _returnErrorOnMaxTokensReached = returnErrorOnMaxTokensReached;
        _streamToolCalls = streamToolCalls;
        _toolCallChannelName = toolCallChannelName;
        _streamChannels = GetStreamChannels(processor, customChannels);
        if (openChannelName is not null)
        {
            foreach (var c in customChannels)
            {
                if (c.ChannelName != openChannelName) continue;
                _insideChannel = true;
                _activeEnd = c.End;
                _activeEmptyBodyEnd = ChannelUtil.GetEmptyBodyChannelEnd(c);
                _activeName = c.ChannelName;
                break;
            }
        }
    }

    private static int SuffixPrefixOverlap(ReadOnlySpan<char> a, string b)
    {
        if (a.Length == 0 || b.Length == 0) return 0;
        for (int len = Math.Min(a.Length, b.Length); len > 0; len--)
            if (a[^len..].SequenceEqual(b.AsSpan(0, len))) return len;
        return 0;
    }

    private static bool HasStreamingPayload(JsonObject message) =>
        message["tool_calls"] is JsonArray { Count: > 0 } || message["content"] is JsonArray { Count: > 0 };

    private void SendMessage(string text)
    {
        if (text.Length == 0) return;
        var message = _processor.ToMessage(new Responses(TaskState.Processing) { Texts = [text] }, _args);
        if (!HasStreamingPayload(message)) return;
        _userCallback(message);
    }

    private void SendMessageToChannel(string text, string channelName)
    {
        if (text.Length == 0) return;
        var message = new JsonObject { ["role"] = "assistant", ["channels"] = new JsonObject { [channelName] = text } };
        if (ChannelUtil.IsReasoningChannel(channelName, _channels)) message[ChannelUtil.ReasoningContentKey] = text;
        _userCallback(message);
    }

    private void SendPlainTextMessage(string text)
    {
        if (text.Length == 0) return;
        _userCallback(DataUtils.TextMessage(text));
    }

    private void SendCompleteMessage(string activeChannelName, bool flushAsPlainText, FinishReason finishReason, LiteRT.LM.Executor.ExecutorStats? executorStats)
    {
        if (_cursor < _accumulated.Length)
        {
            string rest = _accumulated[_cursor..];
            if (activeChannelName.Length > 0) SendMessageToChannel(rest, activeChannelName);
            else if (flushAsPlainText) SendPlainTextMessage(rest);
            else SendMessage(rest);
        }
        var responses = new Responses(TaskState.Processing) { Texts = [_accumulated] };
        var custom = _channels.Where(c => c.ChannelName.Length > 0).ToList();
        var extracted = ChannelUtil.ExtractChannelContent(custom, responses, _openChannelName);
        var complete = _processor.ToMessage(responses, _args);
        ChannelUtil.InsertChannelContentIntoMessage(extracted, complete, custom);
        _completeMessageCallback?.Invoke(complete);
        _userCallback(EndOfTurn.CreateEndOfTurnMessage(finishReason, executorStats));
    }

    private static List<StreamChannel> GetStreamChannels(ModelDataProcessor processor, IReadOnlyList<Channel> customChannels)
    {
        var channels = new List<StreamChannel>();
        if (processor.CodeFenceStart.Length > 0)
            channels.Add(new(StreamChannelKind.ToolCall, new Channel("", processor.CodeFenceStart, processor.CodeFenceEnd)));
        if (processor.TextContentStart.Length > 0 && processor.TextContentEnd.Length > 0)
            channels.Add(new(StreamChannelKind.TextContent, new Channel("", processor.TextContentStart, processor.TextContentEnd)));
        foreach (var c in customChannels)
            if (c.Start.Length > 0) channels.Add(new(StreamChannelKind.CustomChannel, c));
        return channels;
    }

    private StreamChannel? FindNextChannelStart(int cursor, out int bestStart)
    {
        bestStart = -1;
        StreamChannel? best = null;
        foreach (var sc in _streamChannels)
        {
            int start = _accumulated.IndexOf(sc.Channel.Start, cursor, StringComparison.Ordinal);
            if (start < 0) continue;
            if (best is null || start < bestStart || (start == bestStart && sc.Channel.Start.Length > best.Value.Channel.Start.Length))
            {
                bestStart = start;
                best = sc;
            }
        }
        return best;
    }

    private bool CouldMatchLongerChannelStart(int startPos, int matchedLen)
    {
        var tail = _accumulated.AsSpan(startPos);
        foreach (var sc in _streamChannels)
            if (sc.Channel.Start.Length > matchedLen && tail.Length < sc.Channel.Start.Length && sc.Channel.Start.AsSpan().StartsWith(tail)) return true;
        return false;
    }

    private int FindMaxOverlap(ReadOnlySpan<char> text)
    {
        int max = 0;
        foreach (var sc in _streamChannels) max = Math.Max(max, SuffixPrefixOverlap(text, sc.Channel.Start));
        return max;
    }

    private void StreamActiveChannel(int searchStart)
    {
        int overlap = SuffixPrefixOverlap(_accumulated.AsSpan(searchStart), _activeEnd);
        int safeEnd = _accumulated.Length - overlap;
        if (safeEnd > _cursor)
        {
            SendMessageToChannel(_accumulated[_cursor..safeEnd], _activeName);
            _cursor = safeEnd;
        }
    }

    /// <summary>Handles one decode response (the callback CreateInternalCallback returns).</summary>
    public void OnResponses(Responses responses)
    {
        // An error ends the stream for the user. Decoding goes on after a tool call fails to parse, and parsing the
        // complete text at the end fails again, so nothing is sent after the first error.
        if (_failed) return;
        try
        {
            HandleResponses(responses);
        }
        catch (LiteRtLmException)
        {
            _failed = true;
            throw;
        }
    }

    private void HandleResponses(Responses responses)
    {
        switch (responses.TaskState)
        {
            case TaskState.Cancelled:
            case TaskState.DependentTaskCancelled:
                _cancelCallback?.Invoke();
                throw new LiteRtLmException(StatusCode.Cancelled, "Task cancelled");
            case TaskState.DependentTaskFailed:
                throw LiteRtLmException.DependentTaskFailedError($"Task failed with state: {(int)responses.TaskState}");
            case TaskState.Failed:
                throw LiteRtLmException.Internal($"Task failed with state: {(int)responses.TaskState}");
            case TaskState.MaxNumTokensReached when _returnErrorOnMaxTokensReached:
                _cancelCallback?.Invoke();
                throw LiteRT.LM.Executor.ExecutorUtils.ContextLimitReachedError("Max number of tokens reached, context window out of bounds");
        }
        if (responses.TaskState is TaskState.Done or TaskState.MaxNumTokensReached)
        {
            SendCompleteMessage(
                _insideChannel && _activeKind == StreamChannelKind.CustomChannel ? _activeName : "",
                _insideChannel && _activeKind == StreamChannelKind.TextContent,
                responses.TaskState == TaskState.Done ? FinishReason.Stop : FinishReason.MaxTokens,
                responses.ExecutorStats);
            _cursor = _accumulated.Length;
            return;
        }
        if (responses.TaskState != TaskState.Processing || responses.Texts.Count == 0) return;
        _accumulated += responses.Texts[0];
        while (_cursor < _accumulated.Length)
        {
            if (!_insideChannel)
            {
                var next = FindNextChannelStart(_cursor, out int startPos);
                if (next is StreamChannel nc)
                {
                    if (CouldMatchLongerChannelStart(startPos, nc.Channel.Start.Length))
                    {
                        SendMessage(_accumulated[_cursor..startPos]);
                        _cursor = startPos;
                        break;
                    }
                    SendMessage(_accumulated[_cursor..startPos]);
                    _cursor = startPos;
                    _insideChannel = true;
                    _activeKind = nc.Kind;
                    _activeEnd = nc.Channel.End;
                    _activeEmptyBodyEnd = _activeKind == StreamChannelKind.CustomChannel ? ChannelUtil.GetEmptyBodyChannelEnd(nc.Channel) : "";
                    _activeStartPos = startPos;
                    _activeStartSize = nc.Channel.Start.Length;
                    _activeName = nc.Channel.ChannelName;
                    if (_activeKind == StreamChannelKind.ToolCall) _toolCallStreamCursor = startPos + nc.Channel.Start.Length;
                    else _cursor += _activeStartSize;
                }
                else
                {
                    int maxOverlap = FindMaxOverlap(_accumulated.AsSpan(_cursor));
                    if (maxOverlap > 0)
                    {
                        int possibleStart = _accumulated.Length - maxOverlap;
                        SendMessage(_accumulated[_cursor..possibleStart]);
                        _cursor = possibleStart;
                        break;
                    }
                    SendMessage(_accumulated[_cursor..]);
                    _cursor = _accumulated.Length;
                }
            }
            if (_insideChannel)
            {
                int bodyStart = _activeStartPos + _activeStartSize;
                if (_activeKind == StreamChannelKind.CustomChannel && _cursor == bodyStart && _activeEmptyBodyEnd.Length > 0)
                {
                    var body = _accumulated.AsSpan(bodyStart);
                    if (body.StartsWith(_activeEmptyBodyEnd, StringComparison.Ordinal))
                    {
                        _cursor = bodyStart + _activeEmptyBodyEnd.Length;
                        _insideChannel = false;
                        continue;
                    }
                    if (body.Length < _activeEmptyBodyEnd.Length && _activeEmptyBodyEnd.AsSpan().StartsWith(body)) break;
                }
                int searchStart = Math.Max(_cursor, bodyStart);
                int endPos = _accumulated.IndexOf(_activeEnd, searchStart, StringComparison.Ordinal);
                if (endPos >= 0)
                {
                    if (_activeKind == StreamChannelKind.CustomChannel) SendMessageToChannel(_accumulated[_cursor..endPos], _activeName);
                    else if (_activeKind == StreamChannelKind.TextContent) SendPlainTextMessage(_accumulated[_cursor..endPos]);
                    else
                    {
                        if (_streamToolCalls && endPos > _toolCallStreamCursor)
                            SendMessageToChannel(_accumulated[_toolCallStreamCursor..endPos], _toolCallChannelName);
                        SendMessage(_accumulated[_cursor..(endPos + _activeEnd.Length)]);
                    }
                    _cursor = endPos + _activeEnd.Length;
                    _insideChannel = false;
                }
                else
                {
                    if (_activeKind == StreamChannelKind.CustomChannel) StreamActiveChannel(searchStart);
                    else if (_activeKind == StreamChannelKind.TextContent)
                    {
                        int overlap = SuffixPrefixOverlap(_accumulated.AsSpan(searchStart), _activeEnd);
                        int safeEnd = _accumulated.Length - overlap;
                        if (safeEnd > _cursor)
                        {
                            SendPlainTextMessage(_accumulated[_cursor..safeEnd]);
                            _cursor = safeEnd;
                        }
                    }
                    else if (_streamToolCalls)
                    {
                        int overlap = SuffixPrefixOverlap(_accumulated.AsSpan(searchStart), _activeEnd);
                        int safeEnd = _accumulated.Length - overlap;
                        if (safeEnd > _toolCallStreamCursor)
                        {
                            SendMessageToChannel(_accumulated[_toolCallStreamCursor..safeEnd], _toolCallChannelName);
                            _toolCallStreamCursor = safeEnd;
                        }
                    }
                    break;
                }
            }
        }
    }
}
