// Port of runtime/conversation/io_types.h, thinking_config.h, end_of_turn.{h,cc} and channel_util.{h,cc}.
//
// Port note: a Message is a System.Text.Json JsonObject (upstream: nlohmann::ordered_json).
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Engine;

namespace LiteRT.LM.Conversation;

/// <summary>JsonPreface: the initial messages, tools and extra template context of a conversation.</summary>
public sealed class JsonPreface
{
    public JsonNode? Messages { get; set; }
    public JsonNode? Tools { get; set; }
    public JsonNode? ExtraContext { get; set; }

    public JsonPreface Clone() => new() { Messages = Messages?.DeepClone(), Tools = Tools?.DeepClone(), ExtraContext = ExtraContext?.DeepClone() };
}

/// <summary>A channel of the model's output, e.g. thinking between "&lt;think&gt;" and "&lt;/think&gt;".</summary>
public sealed record Channel(string ChannelName, string Start, string End, bool IsReasoningChannel = false);

/// <summary>Configuration of thinking / reasoning generation (ThinkingConfig).</summary>
public sealed record ThinkingConfig(bool EnableThinking = true, int ThinkingTokenBudget = -1);

/// <summary>Why a turn ended (FinishReason).</summary>
public enum FinishReason { Stop, MaxTokens, Appended, Cancelled }

/// <summary>Port of end_of_turn.cc.</summary>
public static class EndOfTurn
{
    public const string FinishReasonKey = "finish_reason";
    public const string ExecutorStatsKey = "executor_stats";

    public static string FinishReasonToString(FinishReason reason) => reason switch
    {
        FinishReason.Stop => "stop",
        FinishReason.MaxTokens => "max_tokens",
        FinishReason.Appended => "appended",
        FinishReason.Cancelled => "cancelled",
        _ => "unknown",
    };

    /// <summary>Whether <paramref name="message"/> ends a turn (has a non-null finish_reason; a null message also does).</summary>
    public static bool IsEndOfTurnMessage(JsonObject? message) => message is null || message[FinishReasonKey] is not null;

    /// <summary>CreateEndOfTurnMessage. Port note: the executor stats are not collected yet, so they are always null.</summary>
    public static JsonObject CreateEndOfTurnMessage(FinishReason reason) => new()
    {
        ["role"] = "assistant",
        [FinishReasonKey] = FinishReasonToString(reason),
        [ExecutorStatsKey] = null,
    };
}

/// <summary>Port of channel_util.cc.</summary>
public static class ChannelUtil
{
    public const string ThoughtChannelName = "thought";
    public const string ReasoningContentKey = "reasoning_content";
    public const string ChannelsKey = "channels";

    /// <summary>ExtractChannelContent: removes channel content from the (single) response text and returns it per channel.</summary>
    /// <remarks>Port note: upstream returns an absl::flat_hash_map; the port keeps the channels' configuration order.</remarks>
    public static List<(string Name, string Content)> ExtractChannelContent(IReadOnlyList<Channel> channels, Responses responses, string? openChannelName = null)
    {
        var extracted = new List<(string Name, string Content)>();
        if (responses.Texts.Count == 0) return extracted;
        if (responses.Texts.Count > 1)
            throw LiteRtLmException.InvalidArgument("When extracting channel text, responses must not have more than one text element.");
        string content = responses.Texts[0];
        foreach (var channel in channels)
        {
            string escapedStart = Regex.Escape(channel.Start);
            string escapedEnd = Regex.Escape(channel.End);
            string emptyBodyEnd = GetEmptyBodyChannelEnd(channel);
            // RE2's `$` without multi-line mode is the end of the text: \z.
            string bodyPattern = emptyBodyEnd.Length == 0
                ? "(.*?)(" + escapedEnd + @"|\z)"
                : "(?:" + Regex.Escape(emptyBodyEnd) + "|(.*?)(" + escapedEnd + @"|\z))";
            var re = new Regex(@"\G(?s)(.*?)" + escapedStart + bodyPattern, RegexOptions.CultureInvariant);
            var channelContent = new StringBuilder();
            var newContent = new StringBuilder();
            int pos = 0;
            bool matched = false;
            if (openChannelName is not null && openChannelName == channel.ChannelName)
            {
                var first = new Regex(@"\G(?s)" + bodyPattern, RegexOptions.CultureInvariant).Match(content, 0);
                if (first.Success)
                {
                    channelContent.Append(first.Groups[1].Value);
                    pos = first.Index + first.Length;
                    matched = true;
                }
            }
            while (true)
            {
                var m = re.Match(content, pos);
                // RE2::Consume stops when the pattern does not match or matches nothing.
                if (!m.Success || (m.Length == 0 && pos >= content.Length)) break;
                newContent.Append(m.Groups[1].Value);
                channelContent.Append(m.Groups[2].Value);
                matched = true;
                pos = m.Index + m.Length;
                if (m.Length == 0) break;
            }
            newContent.Append(content, pos, content.Length - pos);
            if (matched)
            {
                content = newContent.ToString();
                int idx = extracted.FindIndex(e => e.Name == channel.ChannelName);
                if (idx >= 0) extracted[idx] = (channel.ChannelName, extracted[idx].Content + channelContent);
                else extracted.Add((channel.ChannelName, channelContent.ToString()));
            }
        }
        responses.Texts[0] = content;
        return extracted;
    }

    public static bool IsReasoningChannel(Channel channel) => channel.IsReasoningChannel || channel.ChannelName == ThoughtChannelName;

    public static bool IsReasoningChannel(string channelName, IReadOnlyList<Channel>? channels = null)
    {
        if (channelName == ThoughtChannelName) return true;
        foreach (var c in channels ?? []) if (c.ChannelName == channelName) return c.IsReasoningChannel;
        return false;
    }

    /// <summary>InsertChannelContentIntoMessage.</summary>
    public static void InsertChannelContentIntoMessage(List<(string Name, string Content)> channelContent, JsonObject assistantMessage, IReadOnlyList<Channel> channels)
    {
        foreach (var (name, value) in channelContent)
        {
            if (assistantMessage[ChannelsKey] is not JsonObject obj)
            {
                obj = new JsonObject();
                assistantMessage[ChannelsKey] = obj;
            }
            obj[name] = value;
        }
        var reasoning = new List<string>();
        foreach (var channel in channels)
        {
            if (!IsReasoningChannel(channel)) continue;
            int idx = channelContent.FindIndex(e => e.Name == channel.ChannelName);
            if (idx >= 0) reasoning.Add(channelContent[idx].Content);
        }
        if (reasoning.Count > 0) assistantMessage[ReasoningContentKey] = string.Join("\n", reasoning);
    }

    /// <summary>GetOpenChannelName: the channel whose start tag is open at the end of <paramref name="text"/>.</summary>
    public static string? GetOpenChannelName(string text, IReadOnlyList<Channel> channels)
    {
        string? open = null;
        int maxStart = -1;
        foreach (var channel in channels)
        {
            if (channel.Start.Length == 0) continue;
            int lastStart = text.LastIndexOf(channel.Start, StringComparison.Ordinal);
            if (lastStart < 0) continue;
            int lastEnd = channel.End.Length == 0 ? -1 : text.LastIndexOf(channel.End, StringComparison.Ordinal);
            bool isOpen = lastEnd < 0 || lastStart > lastEnd;
            if (isOpen && (maxStart < 0 || lastStart > maxStart))
            {
                maxStart = lastStart;
                open = channel.ChannelName;
            }
        }
        return open;
    }

    /// <summary>GetEmptyBodyChannelEnd: "&lt;/think&gt;" for start "&lt;think&gt;\n" and end "\n&lt;/think&gt;", else "".</summary>
    public static string GetEmptyBodyChannelEnd(Channel channel) =>
        channel.Start.Length > 0 && channel.Start[^1] == '\n' && channel.End.Length > 1 && channel.End[0] == '\n' ? channel.End[1..] : "";
}
