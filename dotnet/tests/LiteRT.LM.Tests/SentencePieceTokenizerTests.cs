// Port of support/tokenizer/sentencepiece_tokenizer_test.cc.
using LiteRT.LM.Tokenizer;
using Google.Protobuf;
using Xunit;

namespace LiteRT.LM.Tests;

public class SentencePieceTokenizerTests
{
    private static string SentencePieceModelPath => Path.Combine(TestData.Root, "support", "tokenizer", "testdata", "sentencepiece.model");
    private static string Gemma3TokenizerModelPath => Path.Combine(TestData.Root, "support", "tokenizer", "testdata", "gemma3_sentencepiece.model");

    private static readonly Lazy<SentencePieceTokenizer> Gemma3 = new(() => SentencePieceTokenizer.CreateFromFile(Gemma3TokenizerModelPath));

    private static readonly Lazy<SentencePieceTokenizer> Small = new(() => SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath));

    [Fact]
    public void CreateFromFile() => Assert.NotNull(SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath));

    [Fact]
    public void CreateFromBuffer() => Assert.NotNull(SentencePieceTokenizer.CreateFromBuffer(File.ReadAllBytes(SentencePieceModelPath)));

    [Fact]
    public void Create() => Assert.NotNull(SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath));

    [Fact]
    public void GetTokenizerType() => Assert.Equal(TokenizerType.SentencePiece, Small.Value.TokenizerType);

    [Fact]
    public void TextToTokenIds() => Assert.Equal([224, 24, 8, 66, 246, 18, 2295], Small.Value.TextToTokenIds("How's it going?"));

    [Fact]
    public void TextToTokenIdsOnConstTokenizer()
    {
        // Tokenizers are shared through the base class (e.g. by Engine.GetTokenizer()), so encoding must work there.
        Tokenizer.Tokenizer baseTokenizer = Small.Value;
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], baseTokenizer.TextToTokenIds("How's it going?"));
    }

    [Fact]
    public void TokenToId() => Assert.Equal(882, Small.Value.TokenToId("X"));

    [Fact]
    public void TokenToIdUnknownTokenReturnsError() =>
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => Small.Value.TokenToId("unknown_token")).Code);

    [Fact]
    public void TokenIdsToText() => Assert.Equal("Hello World!", Small.Value.TokenIdsToText([90, 547, 58, 735, 210, 466, 2294]));

    [Fact]
    public void TokenIdsToTextSkipSpecialTokens()
    {
        // 1 is <s>, 2 is </s>, 0 is <unk>
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.Throws<LiteRtLmException>(() => Small.Value.TokenIdsToText([1, 90, 547, 58, 735, 210, 466, 2294, 2], skipSpecialTokens: true)).Code);
    }

    [Fact]
    public void TokenIdsToTextConsecutiveByteTokens()
    {
        var tokens = Gemma3.Value.GetTokens();
        Assert.Equal(262144, tokens.Count);
        // <0xC2><0xB0> --> °
        Assert.Equal("<0xC2>", tokens[432]);
        Assert.Equal("<0xB0>", tokens[414]);
        Assert.Equal("°", Gemma3.Value.TokenIdsToText([432, 414]));
    }

    [Fact]
    public void TokenIdsToTextMixedConsecutiveByteTokens()
    {
        var tokens = Gemma3.Value.GetTokens();
        Assert.Equal(262144, tokens.Count);
        // <0x6B><0x6D><0xC2><0xB2> --> km²
        Assert.Equal("<0x6B>", tokens[345]);
        Assert.Equal("<0x6D>", tokens[347]);
        Assert.Equal("<0xC2>", tokens[432]);
        Assert.Equal("<0xB2>", tokens[416]);
        Assert.Equal("km²", Gemma3.Value.TokenIdsToText([345, 347, 432, 416]));
    }

    [Fact]
    public void TokenIdsToTextMixedTokens() => Assert.Equal("km² were", Gemma3.Value.TokenIdsToText([345, 347, 432, 416, 964]));

    // <0xC2> (432) is a start byte, invalid on its own.
    [Fact]
    public void TokenIdsToTextStartByteReturnsReplacementCharacter() => Assert.Equal("\uFFFD", Gemma3.Value.TokenIdsToText([432]));

    // Misses byte token 416.
    [Fact]
    public void TokenIdsToTextMixedTokensReturnsReplacementCharacter() =>
        Assert.Equal(" werekm\uFFFD", Gemma3.Value.TokenIdsToText([964, 345, 347, 432]));

    [Fact]
    public void GetTokens()
    {
        var tokens = Small.Value.GetTokens();
        Assert.Equal(4000, tokens.Count);
        Assert.Equal("<unk>", tokens[0]);
        Assert.Equal("<s>", tokens[1]);
        Assert.Equal("</s>", tokens[2]);
        Assert.Equal("▁How", tokens[224]);
        Assert.Equal("?", tokens[2295]);
    }

    [Fact]
    public void TokensTokenIdsToTextOutOfRange() =>
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => Small.Value.TokenIdsToText([10000])).Code);

    private static Sentencepiece.ModelProto BpeWithoutByteFallback()
    {
        var proto = Sentencepiece.ModelProto.Parser.ParseFrom(File.ReadAllBytes(SentencePieceModelPath));
        // Upstream clears self_test_data; SentencePiece 0.2.3 reserves that field, so there is nothing to clear.
        proto.TrainerSpec.ModelType = Sentencepiece.TrainerSpec.Types.ModelType.Bpe;
        proto.TrainerSpec.ByteFallback = false;
        return proto;
    }

    private static int AddPiece(Sentencepiece.ModelProto proto, string piece, float score)
    {
        proto.Pieces.Add(new Sentencepiece.ModelProto.Types.SentencePiece
        {
            Piece = piece, Score = score, Type = Sentencepiece.ModelProto.Types.SentencePiece.Types.Type.Normal,
        });
        return proto.Pieces.Count - 1;
    }

    [Fact]
    public void CreateFromBufferBpeWithSingleNullPiece()
    {
        var proto = BpeWithoutByteFallback();
        int nullPieceId = AddPiece(proto, "\0", -100.0f);
        Assert.Equal(nullPieceId, SentencePieceTokenizer.CreateFromBuffer(proto.ToByteArray()).TokenToId("\0"));
    }

    [Fact]
    public void CreateFromBufferBpeWithDoubleNullPiece()
    {
        var proto = BpeWithoutByteFallback();
        int singleNullId = AddPiece(proto, "\0", -188.0f);
        int doubleNullId = AddPiece(proto, "\0\0", -156344.0f);
        var t = SentencePieceTokenizer.CreateFromBuffer(proto.ToByteArray());
        Assert.Equal(singleNullId, t.TokenToId("\0"));
        Assert.Equal(doubleNullId, t.TokenToId("\0\0"));
    }
}
