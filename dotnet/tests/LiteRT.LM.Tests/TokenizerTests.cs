// Port of support/tokenizer/tokenizer_test.cc.
using LiteRT.LM.Tokenizer;
using Xunit;

namespace LiteRT.LM.Tests;

public class TokenizerTests
{
    /// <summary>
    /// Stand-in for upstream's gmock <c>MockTokenizer</c>: each method runs the delegate the test sets (the
    /// <c>EXPECT_CALL(...).WillOnce/WillRepeatedly</c> actions), and counts its calls so the tests can check them.
    /// </summary>
    private sealed class MockTokenizer : Tokenizer.Tokenizer
    {
        public Func<string, int[]>? OnTextToTokenIds;
        public Func<string, int>? OnTokenToId;
        public Func<int[], bool, string>? OnTokenIdsToText;
        public Func<IReadOnlyList<string>>? OnGetTokens;
        public Func<int>? OnGetVocabSize;
        public int TextToTokenIdsCalls, TokenToIdCalls, TokenIdsToTextCalls;

        private static Exception Unexpected(string method) => new InvalidOperationException($"Unexpected call to {method}.");

        public override TokenizerType TokenizerType => TokenizerType.Unspecified;

        public override int[] TextToTokenIds(string text)
        {
            TextToTokenIdsCalls++;
            return (OnTextToTokenIds ?? throw Unexpected(nameof(TextToTokenIds)))(text);
        }

        public override int TokenToId(string token)
        {
            TokenToIdCalls++;
            return (OnTokenToId ?? throw Unexpected(nameof(TokenToId)))(token);
        }

        public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
        {
            TokenIdsToTextCalls++;
            return (OnTokenIdsToText ?? throw Unexpected(nameof(TokenIdsToText)))(tokenIds.ToArray(), skipSpecialTokens);
        }

        public override IReadOnlyList<string> GetTokens() => (OnGetTokens ?? throw Unexpected(nameof(GetTokens)))();

        public override int VocabSize => (OnGetVocabSize ?? throw Unexpected(nameof(VocabSize)))();
    }

    /// <summary>A gmock <c>WillOnce(...).WillOnce(...)</c> chain: each call takes the next action, extra calls fail.</summary>
    private static Func<TArg1, TArg2, TResult> Sequence<TArg1, TArg2, TResult>(params Func<TResult>[] actions)
    {
        int next = 0;
        return (_, _) => next < actions.Length ? actions[next++]() : throw new InvalidOperationException("Called more times than expected.");
    }

    [Fact]
    public void TextToTensorBuffer()
    {
        var tokenizer = new MockTokenizer
        {
            OnTextToTokenIds = text =>
            {
                Assert.Equal("Hello World!", text);
                return [90, 547, 58, 735, 210, 466, 2294];
            },
        };

        var ids = tokenizer.TextToTokenIds("Hello World!");
        Assert.Equal(1, tokenizer.TextToTokenIdsCalls);

        using var tensor = Tokenizer.Tokenizer.TokenIdsToTensorBuffer(ids);
        Assert.Equal([1, 7], tensor.TensorType.Layout.Dimensions);

        var copied = Tokenizer.Tokenizer.TensorBufferToTokenIds(tensor);
        Assert.Equal([90, 547, 58, 735, 210, 466, 2294], copied[0]);
    }

    [Fact]
    public void TensorBufferToTokenIds()
    {
        int[] ids = [90, 547, 58, 735, 210, 466, 2294, 224, 24, 8, 66, 246, 18, 2295];
        using var tensorBuffer = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([2, 7])));
        tensorBuffer.Write<int>(ids);
        Assert.Equal([2, 7], tensorBuffer.TensorType.Layout.Dimensions);

        var tokenIds = Tokenizer.Tokenizer.TensorBufferToTokenIds(tensorBuffer);
        Assert.Equal(2, tokenIds.Count);
        Assert.Equal([90, 547, 58, 735, 210, 466, 2294], tokenIds[0]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], tokenIds[1]);
    }

    [Fact]
    public void TokenIdsToTexts()
    {
        var tokenizer = new MockTokenizer
        {
            OnTokenIdsToText = Sequence<int[], bool, string>(() => "▁Hello▁World!", () => "▁How's▁it▁going?"),
        };
        List<int[]> ids = [[90, 547, 58, 735, 210, 466, 2294], [224, 24, 8, 66, 246, 18, 2295]];

        var texts = tokenizer.TokenIdsToTexts(batchSize: 2, ids);
        Assert.Equal(2, texts.Count);
        Assert.Null(texts[0].Error);
        Assert.Equal("▁Hello▁World!", texts[0].Text);
        Assert.Null(texts[1].Error);
        Assert.Equal("▁How's▁it▁going?", texts[1].Text);
        Assert.Equal(2, tokenizer.TokenIdsToTextCalls);
    }

    [Fact]
    public void TokenIdsToTextsWithIncompleteBPESequence()
    {
        var tokenizer = new MockTokenizer
        {
            OnTokenIdsToText = Sequence<int[], bool, string>(
                () => throw new LiteRtLmException(StatusCode.DataLoss, "Incomplete BPE sequence"), () => "▁How's▁it▁going?"),
        };
        List<int[]> ids = [[90, 547, 58, 735, 210, 466, 2294], [224, 24, 8, 66, 246, 18, 2295]];

        var texts = tokenizer.TokenIdsToTexts(batchSize: 2, ids);
        Assert.Equal(2, texts.Count);
        Assert.Equal(StatusCode.DataLoss, texts[0].Error!.Code);
        Assert.Null(texts[1].Error);
        Assert.Equal("▁How's▁it▁going?", texts[1].Text);
    }

    [Fact]
    public void TokenToId()
    {
        var tokenizer = new MockTokenizer
        {
            OnTokenToId = token =>
            {
                Assert.Equal("X", token);
                return 123;
            },
        };
        Assert.Equal(123, tokenizer.TokenToId("X"));
        Assert.Equal(1, tokenizer.TokenToIdCalls);
    }

    [Fact]
    public void MergeTokenIds()
    {
        List<int[]> previousIds = [[90, 547, 58, 735], [224, 24]];
        List<int[]> currentIds = [[210, 466, 2294], [8, 66, 246, 18, 2295]];
        var merged = Tokenizer.Tokenizer.MergeTokenIds(previousIds, currentIds);
        Assert.Equal(2, merged.Count);
        Assert.Equal([90, 547, 58, 735, 210, 466, 2294], merged[0]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], merged[1]);
    }

    [Fact]
    public void GetTokens()
    {
        var tokenizer = new MockTokenizer { OnGetTokens = () => ["Hello", "World!"] };
        Assert.Equal(2, tokenizer.GetTokens().Count);
        Assert.Equal("Hello", tokenizer.GetTokens()[0]);
        Assert.Equal("World!", tokenizer.GetTokens()[1]);
    }

    [Fact]
    public void GetVocabSize()
    {
        var tokenizer = new MockTokenizer { OnGetVocabSize = () => 100 };
        Assert.Equal(100, tokenizer.VocabSize);
    }
}
