// Port of runtime/executor/llm_executor_processed_tokens_test.cc.
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class ProcessedTokensTests
{
    private static ProcessedTokens With123()
    {
        var p = new ProcessedTokens();
        p.AddProcessedTokens([1, 2, 3]);
        return p;
    }

    [Fact]
    public void TokenEmpty()
    {
        var p = new ProcessedTokens();
        Assert.Equal(0, p.TokenCount);
        var st = p.GetNextUnprocessedToken();
        Assert.Equal(0, st.Step);
        Assert.Empty(st.Token);
        Assert.Empty(p.GetTokenAtStep(0));
    }

    [Fact]
    public void AddProcessedAndPendingTokens()
    {
        var p = With123();
        Assert.Equal(3, p.TokenCount);
        Assert.Equal([2], p.GetTokenAtStep(1));
        Assert.Empty(p.GetTokenAtStep(3));
        p.AddPendingInputToken([new TokenData(4)]);
        Assert.Equal(4, p.TokenCount);
        var st = p.GetNextUnprocessedToken();
        Assert.Equal(3, st.Step);
        Assert.Equal(4, Assert.Single(st.Token).Id);
        Assert.Equal([4], p.GetTokenAtStep(3));
        Assert.Equal(StatusCode.AlreadyExists, Assert.Throws<LiteRtLmException>(() => p.AddPendingInputToken([new TokenData(5)])).Code);
        Assert.Equal(4, p.TokenCount);
        var q = With123();
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => q.AddPendingInputToken([new TokenData(4), new TokenData(5)])).Code);
        Assert.Equal(3, q.TokenCount);
    }

    [Fact]
    public void RollBackToStep()
    {
        var p = With123();
        p.RollBackToStep(1);
        Assert.Equal(1, p.TokenCount);
        Assert.Equal([1], p.GetTokenAtStep(0));
        Assert.Empty(p.GetTokenAtStep(1));
        var q = With123();
        q.AddPendingInputToken([new TokenData(4)]);
        q.RollBackToStep(1);
        Assert.Equal(1, q.TokenCount);
        Assert.Empty(q.GetNextUnprocessedToken().Token);
    }

    [Fact]
    public void MarkPendingInputTokenAsProcessed()
    {
        var p = With123();
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(p.MarkPendingInputTokenAsProcessed).Code);
        p.AddPendingInputToken([new TokenData(4)]);
        p.MarkPendingInputTokenAsProcessed();
        Assert.Equal(4, p.TokenCount);
        var st = p.GetNextUnprocessedToken();
        Assert.Equal(4, st.Step);
        Assert.Empty(st.Token);
        Assert.Equal([4], p.GetTokenAtStep(3));
    }

    [Fact]
    public void CopyAndInvalidate()
    {
        var p = With123();
        Assert.Equal([1, 2, 3], Assert.Single(p.GetCopyOfTokens()));
        p.AddPendingInputToken([new TokenData(4)]);
        Assert.Equal([1, 2, 3, 4], Assert.Single(p.GetCopyOfTokens()));
        p.InvalidatePendingInputToken();
        Assert.Equal(3, p.TokenCount);
        Assert.Empty(p.GetNextUnprocessedToken().Token);
    }

    [Fact]
    public void BroadcastAndReduceTokenCandidates()
    {
        var p = With123();
        p.AddPendingInputToken([new TokenData(4)]);
        p.BroadcastTokenCandidates(3);
        Assert.Equal(4, p.TokenCount);
        Assert.Equal(3, p.GetNextUnprocessedToken().Token.Count);
        Assert.Equal([1, 1, 1], p.GetTokenAtStep(0));
        Assert.Equal([4, 4, 4], p.GetTokenAtStep(3));
        Assert.Equal(StatusCode.FailedPrecondition, Assert.Throws<LiteRtLmException>(() => p.BroadcastTokenCandidates(2)).Code);
        p.MarkPendingInputTokenAsProcessed();
        p.AddProcessedTokens([5, 6]);
        Assert.Equal(6, p.TokenCount);
        Assert.Equal([6, 6, 6], p.GetTokenAtStep(5));
        p.ReduceTokenCandidates(2);
        Assert.Equal([6], p.GetTokenAtStep(5));
        Assert.Equal(StatusCode.OutOfRange, Assert.Throws<LiteRtLmException>(() => p.ReduceTokenCandidates(1)).Code);
    }
}
