// Port of support/tokenizer/tokenizer.h.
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
