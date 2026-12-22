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

    [Fact]
    public void CreateFromFileAndBuffer()
    {
        Assert.Equal(TokenizerType.SentencePiece, SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath).TokenizerType);
        SentencePieceTokenizer.CreateFromBuffer(File.ReadAllBytes(SentencePieceModelPath));
    }

    [Fact]
    public void TextToTokenIds()
    {
        Tokenizer.Tokenizer t = SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], t.TextToTokenIds("How's it going?"));
    }

    [Fact]
    public void TokenToId()
    {
        var t = SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath);
        Assert.Equal(882, t.TokenToId("X"));
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => t.TokenToId("unknown_token")).Code);
    }

    [Fact]
    public void TokenIdsToText()
    {
        var t = SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath);
        Assert.Equal("Hello World!", t.TokenIdsToText([90, 547, 58, 735, 210, 466, 2294]));
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.Throws<LiteRtLmException>(() => t.TokenIdsToText([1, 90, 547, 58, 735, 210, 466, 2294, 2], skipSpecialTokens: true)).Code);
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => t.TokenIdsToText([10000])).Code);
    }

    [Fact]
    public void TokenIdsToTextByteTokens()
    {
        var t = Gemma3.Value;
        var tokens = t.GetTokens();
        Assert.Equal(262144, tokens.Count);
        Assert.Equal("<0xC2>", tokens[432]);
        Assert.Equal("<0xB0>", tokens[414]);
        Assert.Equal("°", t.TokenIdsToText([432, 414]));
        Assert.Equal("<0x6B>", tokens[345]);
        Assert.Equal("<0x6D>", tokens[347]);
        Assert.Equal("<0xB2>", tokens[416]);
        Assert.Equal("km²", t.TokenIdsToText([345, 347, 432, 416]));
        Assert.Equal("km² were", t.TokenIdsToText([345, 347, 432, 416, 964]));
        // A lone start byte, and a sequence missing its last byte, decode to U+FFFD.
        Assert.Equal("\uFFFD", t.TokenIdsToText([432]));
        Assert.Equal(" werekm\uFFFD", t.TokenIdsToText([964, 345, 347, 432]));
    }

    [Fact]
    public void GetTokens()
    {
        var tokens = SentencePieceTokenizer.CreateFromFile(SentencePieceModelPath).GetTokens();
        Assert.Equal(4000, tokens.Count);
        Assert.Equal("<unk>", tokens[0]);
        Assert.Equal("<s>", tokens[1]);
        Assert.Equal("</s>", tokens[2]);
        Assert.Equal("▁How", tokens[224]);
        Assert.Equal("?", tokens[2295]);
    }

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
    public void CreateFromBufferBpeWithNullPieces()
    {
        var single = BpeWithoutByteFallback();
        int nullId = AddPiece(single, "\0", -100.0f);
        Assert.Equal(nullId, SentencePieceTokenizer.CreateFromBuffer(single.ToByteArray()).TokenToId("\0"));

        var dbl = BpeWithoutByteFallback();
        int singleId = AddPiece(dbl, "\0", -188.0f);
        int doubleId = AddPiece(dbl, "\0\0", -156344.0f);
        var t = SentencePieceTokenizer.CreateFromBuffer(dbl.ToByteArray());
        Assert.Equal(singleId, t.TokenToId("\0"));
        Assert.Equal(doubleId, t.TokenToId("\0\0"));
    }
}
