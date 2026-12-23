// Port of support/tokenizer/tokenizer.h (and the CopyToTensorBuffer / CopyFromTensorBuffer2D helpers of
// support/util/convert_tensor_buffer.h it uses).
namespace LiteRT.LM.Tokenizer;

/// <summary>Upstream <c>TokenizerType</c>.</summary>
public enum TokenizerType { Unspecified, SentencePiece, HuggingFace }

/// <summary>Port of <c>litert::support::Tokenizer</c>: text to token ids and back.</summary>
public abstract class Tokenizer
{
    public abstract TokenizerType TokenizerType { get; }

    /// <summary>Encodes UTF-8 text into token ids.</summary>
    public abstract int[] TextToTokenIds(string text);

    /// <summary>The id of a token (piece); <see cref="StatusCode.NotFound"/> if it is not in the vocabulary.</summary>
    public abstract int TokenToId(string token);

    /// <summary>Decodes token ids into text.</summary>
    public abstract string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens);

    public string TokenIdsToText(ReadOnlySpan<int> tokenIds) => TokenIdsToText(tokenIds, skipSpecialTokens: false);

    /// <summary>The vocabulary, indexed by id.</summary>
    public abstract IReadOnlyList<string> GetTokens();

    public abstract int VocabSize { get; }

    /// <summary>
    /// Port of <c>TokenIdsToTensorBuffer</c>: the ids as an int32 <see cref="TensorBuffer"/> of shape
    /// [batch_size(==1), num_tokens].
    /// </summary>
    public static TensorBuffer TokenIdsToTensorBuffer(ReadOnlySpan<int> tokenIds)
    {
        var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([1, tokenIds.Length])));
        tensor.Write(tokenIds);
        return tensor;
    }

    /// <summary>
    /// Port of <c>TensorBufferToTokenIds</c>: the rows of a 2D [batch_size, decode_steps] token id tensor.
    /// </summary>
    public static List<int[]> TensorBufferToTokenIds(TensorBuffer tokenIdsTensor)
    {
        if (tokenIdsTensor.TensorType.ElementType != ElementType.Int32)
            throw LiteRtLmException.InvalidArgument("Element type is not compatible to the target type.");
        var dims = tokenIdsTensor.TensorType.Layout.Dimensions;
        if (dims.Length != 2) throw LiteRtLmException.InvalidArgument("The input tensor must have 2 dimensions.");
        int rows = dims[0], cols = dims[1];
        var data = tokenIdsTensor.ToArray<int>();
        var result = new List<int[]>(rows);
        for (int r = 0; r < rows; r++) result.Add(data.AsSpan(r * cols, cols).ToArray());
        return result;
    }

    /// <summary>Port of <c>MergeTokenIds</c>: appends each row of <paramref name="next"/> to the row of <paramref name="previous"/>.</summary>
    public static List<int[]> MergeTokenIds(IReadOnlyList<int[]> previous, IReadOnlyList<int[]> next)
    {
        if (previous.Count != next.Count)
            throw LiteRtLmException.InvalidArgument("The previous and next token ids must have the same size.");
        var merged = new List<int[]>(next.Count);
        for (int i = 0; i < previous.Count; i++) merged.Add([.. previous[i], .. next[i]]);
        return merged;
    }

    /// <summary>Port of <c>TokenIdsToTexts</c>: one result per row; a row that fails to decode holds its exception.</summary>
    public List<(string? Text, LiteRtLmException? Error)> TokenIdsToTexts(int batchSize, IReadOnlyList<int[]> tokenIds)
    {
        if (tokenIds.Count != batchSize)
            throw LiteRtLmException.InvalidArgument("The token ID vector must have the same number of rows as the batch size.");
        var result = new List<(string?, LiteRtLmException?)>(batchSize);
        foreach (var row in tokenIds)
        {
            try { result.Add((TokenIdsToText(row), null)); }
            catch (LiteRtLmException e) { result.Add((null, e)); }
        }
        return result;
    }
}
