// Port of support/tokenizer/sentencepiece_tokenizer.{h,cc}.
using LiteRT.LM.Tokenizer.SentencePiece;

namespace LiteRT.LM.Tokenizer;

/// <summary>Port of <c>SentencePieceTokenizer</c>.</summary>
public sealed class SentencePieceTokenizer : Tokenizer
{
    private readonly SentencePieceProcessor _processor;
    private readonly int _vocabSize;
    private string[]? _tokens;

    private SentencePieceTokenizer(SentencePieceProcessor processor)
    {
        _processor = processor;
        _vocabSize = processor.GetPieceSize();
    }

    public static SentencePieceTokenizer CreateFromFile(string modelPath) => Create(() => SentencePieceProcessor.Load(modelPath));

    public static SentencePieceTokenizer CreateFromBuffer(ReadOnlySpan<byte> modelBuffer)
    {
        var copy = modelBuffer.ToArray();
        return Create(() => SentencePieceProcessor.LoadFromSerializedProto(copy));
    }

    public static SentencePieceTokenizer CreateFromProto(Sentencepiece.ModelProto modelProto) => Create(() => SentencePieceProcessor.Load(modelProto));

    private static SentencePieceTokenizer Create(Func<SentencePieceProcessor> load)
    {
        try { return new SentencePieceTokenizer(load()); }
        catch (SentencePieceException e) { throw new LiteRtLmException(StatusCode.Internal, e.Message, e); }
        catch (IOException e) { throw new LiteRtLmException(StatusCode.NotFound, e.Message, e); }
    }

    public SentencePieceProcessor Processor => _processor;
    public override TokenizerType TokenizerType => TokenizerType.SentencePiece;
    public override int VocabSize => _vocabSize;

    public override int[] TextToTokenIds(string text) => [.. _processor.Encode(text)];

    public override int TokenToId(string token)
    {
        int id = _processor.PieceToId(token);
        if (id == _processor.UnkId) throw LiteRtLmException.NotFound($"Unknown token: {token}");
        return id;
    }

    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
    {
        if (skipSpecialTokens)
            throw LiteRtLmException.InvalidArgument("SentencePieceTokenizer does not support skipping special tokens. " +
                "Special tokens are handled by the SentencePiece buildenormalizer.");
        foreach (int id in tokenIds)
            if (id >= _vocabSize || id < 0)
                throw LiteRtLmException.NotFound($"Token id {id} is out of range. Vocab size is {_vocabSize}");
        // A single control token is returned as its piece (the decoder would drop it).
        if (tokenIds.Length == 1 && _processor.IsControl(tokenIds[0])) return _processor.IdToPiece(tokenIds[0]);
        try { return _processor.Decode(tokenIds); }
        catch (SentencePieceException e) { throw new LiteRtLmException(StatusCode.Internal, e.Message, e); }
    }

    public override IReadOnlyList<string> GetTokens() =>
        _tokens ??= [.. _processor.ModelProto.Pieces.Select(p => p.Piece)];
}
