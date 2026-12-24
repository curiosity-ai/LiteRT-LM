// Tests of the asynchronous conversation API (SendMessageAsync / SendMessageStreamAsync / CancelProcess): results
// match the synchronous API, work on one engine is serialized like upstream's execution manager, and a cancelled
// turn fails with Cancelled and leaves the history as it was. A turn cancelled through the port's CancellationToken is
// dropped from the session's task dependencies (the conversation can be used again); one cancelled through
// CancelProcess / CancelGroup leaves the next turn depending on it, like upstream.
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ConversationAsyncTests
{
    private static Engine.Engine CreateEngine() =>
        Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 128 });

    private static LiteRT.LM.Conversation.Conversation Create(Engine.Engine engine) =>
        LiteRT.LM.Conversation.Conversation.Create(engine, new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
            },
        });

    private static JsonObject User(string text) => new() { ["role"] = "user", ["content"] = text };

    private static OptionalArgs Args(int n = 8) => new() { MaxOutputTokens = n, ExtraContext = [] };

    private static string Text(JsonObject reply) => string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

    [Fact]
    public async Task SendMessageAsyncMatchesSendMessage()
    {
        using var e1 = CreateEngine();
        var sync = Create(e1);
        string a = Text(sync.SendMessage(User("Hello"), Args()));
        string b = Text(sync.SendMessage(User("Tell me more."), Args()));
        using var e2 = CreateEngine();
        var async = Create(e2);
        Assert.Equal(a, Text(await async.SendMessageAsync(User("Hello"), Args())));
        Assert.Equal(b, Text(await async.SendMessageAsync(User("Tell me more."), Args())));
        Assert.Equal(sync.GetTokenCount(), async.GetTokenCount());
    }

    [Fact]
    public async Task ConcurrentConversationsAreSerialized()
    {
        using var e1 = CreateEngine();
        var s0 = Create(e1);
        var s1 = Create(e1);
        string a0 = Text(s0.SendMessage(User("Hello"), Args()));
        string a1 = Text(s1.SendMessage(User("What is 2+2?"), Args()));
        using var e2 = CreateEngine();
        var c0 = Create(e2);
        var c1 = Create(e2);
        var t0 = c0.SendMessageAsync(User("Hello"), Args());
        var t1 = c1.SendMessageAsync(User("What is 2+2?"), Args());
        await Task.WhenAll(t0, t1);
        Assert.Equal(a0, Text(await t0));
        Assert.Equal(a1, Text(await t1));
    }

    [Fact]
    public async Task StreamYieldsChunksThenEndOfTurn()
    {
        using var e1 = CreateEngine();
        string expected = Text(Create(e1).SendMessage(User("Hello"), Args(12)));
        using var e2 = CreateEngine();
        var c = Create(e2);
        var chunks = new List<JsonObject>();
        await foreach (var m in c.SendMessageStreamAsync(User("Hello"), Args(12))) chunks.Add(m);
        Assert.True(EndOfTurn.IsEndOfTurnMessage(chunks[^1]));
        Assert.Equal(expected, string.Concat(chunks.SkipLast(1).Select(Text)));
        Assert.Equal(2, c.History.Count);
    }

    [Fact]
    public async Task CancellingAStreamFailsTheTurnAndKeepsTheHistory()
    {
        using var engine = CreateEngine();
        var c = Create(engine);
        await c.SendMessageAsync(User("Hello"), Args());
        int tokens = c.GetTokenCount();
        using var cts = new CancellationTokenSource();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(async () =>
        {
            await foreach (var _ in c.SendMessageStreamAsync(User("Tell me a long story."), Args(40), cts.Token)) cts.Cancel();
        });
        Assert.Equal(StatusCode.Cancelled, e.Code);
        // The internal callback's error for a cancelled decode.
        Assert.Equal("Task cancelled", e.Message);
        Assert.Equal(2, c.History.Count);
        Assert.True(c.GetTokenCount() > tokens);
    }

    [Fact]
    public async Task AbandoningAStreamCancelsTheTurnAndFreesTheEngine()
    {
        using var engine = CreateEngine();
        var c = Create(engine);
        await foreach (var _ in c.SendMessageStreamAsync(User("Tell me a long story."), Args(40))) break;
        Assert.Empty(c.History);
        var reply = await c.SendMessageAsync(User("Hello"), Args()).WaitAsync(TimeSpan.FromMinutes(2));
        Assert.NotNull(reply);
        Assert.Equal(2, c.History.Count);
    }

    [Fact]
    public async Task StoppingAStreamAtTheEndOfTurnKeepsTheTurn()
    {
        using var engine = CreateEngine();
        var c = Create(engine);
        await foreach (var m in c.SendMessageStreamAsync(User("Hello"), Args()))
            if (EndOfTurn.IsEndOfTurnMessage(m)) break;
        Assert.Equal(2, c.History.Count);
    }

    [Fact]
    public async Task CancellingQueuedWorkFailsItBeforeItStarts()
    {
        using var engine = CreateEngine();
        var c0 = Create(engine);
        var c1 = Create(engine);
        using var cts = new CancellationTokenSource();
        var first = c0.SendMessageAsync(User("Tell me a long story."), Args(32));
        var queued = c1.SendMessageAsync(User("Hello"), Args(), cts.Token);
        cts.Cancel();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => queued);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        await first;
        Assert.Empty(c1.History);
        // CancelProcess cancels the conversation's work in flight.
        var running = c0.SendMessageAsync(User("And then?"), Args(40));
        c0.CancelProcess();
        var e2 = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => running);
        Assert.Equal(StatusCode.Cancelled, e2.Code);
        Assert.Equal(2, c0.History.Count);
    }

    [Fact]
    public async Task CancelGroupCancelsOnlyThatGroup()
    {
        using var engine = CreateEngine();
        var c0 = Create(engine);
        var c1 = Create(engine);
        var a = c0.SendMessageAsync(User("Tell me a long story."), new OptionalArgs { MaxOutputTokens = 32, ExtraContext = [], TaskGroupId = "a" });
        var b = c1.SendMessageAsync(User("Hello"), new OptionalArgs { MaxOutputTokens = 8, ExtraContext = [], TaskGroupId = "b" });
        c1.CancelGroup("b");
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => b);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        await a;
        Assert.Equal(2, c0.History.Count);
        Assert.Empty(c1.History);
        // A cancelled group's id can be used again, but, like upstream, c1's next turn depends on the cancelled prefill
        // and is cancelled too (DependentTaskCancelled).
        var again = c1.SendMessageAsync(User("Hello"), new OptionalArgs { MaxOutputTokens = 8, ExtraContext = [], TaskGroupId = "b" });
        Assert.Equal(StatusCode.Cancelled, (await Assert.ThrowsAnyAsync<LiteRtLmException>(() => again)).Code);
        Assert.Empty(c1.History);
        // A turn of group "b" on c0 is not affected.
        await c0.SendMessageAsync(User("Hello"), new OptionalArgs { MaxOutputTokens = 8, ExtraContext = [], TaskGroupId = "b" });
        Assert.Equal(4, c0.History.Count);
    }
}
