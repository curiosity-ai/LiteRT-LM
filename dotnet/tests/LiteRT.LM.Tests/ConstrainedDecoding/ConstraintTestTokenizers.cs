// Test tokenizers of the constrained decoding tests: the MockTokenizer of llg_constraint_test.cc /
// llg_constraint_provider_test.cc (a vocabulary and an encode function) and the SimpleTokenizer of
// llguidance_schema_utils_test.cc / llg_python_tool_calls_test.cc (bytes as tokens, longest match).
using System.Text;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Tokenizer;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

/// <summary>MockTokenizer: GetTokens returns <paramref name="tokens"/> (raw bytes, like upstream's std::strings), and
/// TextToTokenIds calls <paramref name="encode"/> (which throws for an error status).</summary>
internal sealed class FakeTokenizer(IReadOnlyList<byte[]> tokens, Func<string, int[]> encode, Func<string, int>? tokenToId = null)
    : Tokenizer.Tokenizer, ITokenBytesVocabulary
{
    public FakeTokenizer(IReadOnlyList<string> tokens, Func<string, int[]> encode, Func<string, int>? tokenToId = null)
        : this([.. tokens.Select(Encoding.UTF8.GetBytes)], encode, tokenToId)
    {
    }

    public int GetTokensCalls { get; private set; }
    public int TokenToIdCalls { get; private set; }
    public Func<string, int[]> Encode { get; set; } = encode;

    public override TokenizerType TokenizerType => TokenizerType.SentencePiece;
    public override int[] TextToTokenIds(string text) => Encode(text);

    public override int TokenToId(string token)
    {
        TokenToIdCalls++;
        return tokenToId is null ? throw LiteRtLmException.NotFound($"No {token} token.") : tokenToId(token);
    }

    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
    {
        var bytes = new List<byte>();
        foreach (int id in tokenIds) bytes.AddRange(tokens[id]);
        return Encoding.UTF8.GetString([.. bytes]);
    }

    public override IReadOnlyList<string> GetTokens()
    {
        GetTokensCalls++;
        return [.. tokens.Select(t => Encoding.UTF8.GetString(t))];
    }

    public IReadOnlyList<byte[]> GetTokenBytes()
    {
        GetTokensCalls++;
        return tokens;
    }

    public override int VocabSize => tokens.Count;
}

/// <summary>SimpleTokenizer: every byte but '&lt;' and '&gt;' is a token (id = byte), plus the given pieces; text is
/// tokenized by the longest matching piece. GetTokens names unused ids "[UNUSED_i]" and prefixes control pieces with
/// 0xFF.</summary>
internal sealed class SimpleByteTokenizer : Tokenizer.Tokenizer, ITokenBytesVocabulary
{
    public const int PadId = 0;
    public const int EosId = 1;

    private readonly int _vocabSize;
    private readonly Dictionary<string, int> _vocab = new(StringComparer.Ordinal);
    private readonly Dictionary<int, byte[]> _idToPiece = [];
    private readonly HashSet<int> _control = [];
    private readonly int _maxPieceLength;

    public SimpleByteTokenizer(int vocabSize, IEnumerable<(string Text, int Id, bool IsControl)> tokenDefs)
    {
        _vocabSize = vocabSize;
        for (int i = 0; i < 256; i++)
        {
            if (i == '<' || i == '>') continue;
            _vocab[Latin1([(byte)i])] = i;
            _idToPiece[i] = [(byte)i];
        }
        foreach (var (text, id, isControl) in tokenDefs)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            _vocab[Latin1(bytes)] = id;
            _idToPiece[id] = bytes;
            if (isControl) _control.Add(id);
        }
        _maxPieceLength = _vocab.Keys.Max(k => k.Length);
    }

    private static string Latin1(byte[] bytes) => Encoding.Latin1.GetString(bytes);

    public override TokenizerType TokenizerType => TokenizerType.SentencePiece;

    public override int[] TextToTokenIds(string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        var ids = new List<int>();
        int pos = 0;
        while (pos < bytes.Length)
        {
            int tokenId = -1;
            int matchLen = 0;
            for (int len = Math.Min(_maxPieceLength, bytes.Length - pos); len >= 1; len--)
            {
                if (_vocab.TryGetValue(Latin1(bytes[pos..(pos + len)]), out int id))
                {
                    tokenId = id;
                    matchLen = len;
                    break;
                }
            }
            if (tokenId < 0) throw LiteRtLmException.Internal($"Failed to tokenize at: {Encoding.UTF8.GetString(bytes, pos, bytes.Length - pos)}");
            ids.Add(tokenId);
            pos += matchLen;
        }
        return [.. ids];
    }

    public override int TokenToId(string token) =>
        _vocab.TryGetValue(Latin1(Encoding.UTF8.GetBytes(token)), out int id) ? id : throw LiteRtLmException.NotFound($"Token not found: {token}");

    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
    {
        var bytes = new List<byte>();
        foreach (int id in tokenIds)
        {
            if (!_idToPiece.TryGetValue(id, out var piece)) throw LiteRtLmException.Internal($"Unknown token ID: {id}");
            bytes.AddRange(piece);
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }

    public IReadOnlyList<byte[]> GetTokenBytes()
    {
        var tokens = new byte[_vocabSize][];
        for (int i = 0; i < _vocabSize; i++) tokens[i] = Encoding.UTF8.GetBytes($"[UNUSED_{i}]");
        foreach (var (id, piece) in _idToPiece)
        {
            if (id < 0 || id >= _vocabSize) continue;
            tokens[id] = _control.Contains(id) ? [0xFF, .. piece] : piece;
        }
        return tokens;
    }

    public override IReadOnlyList<string> GetTokens() => [.. GetTokenBytes().Select(t => Encoding.UTF8.GetString(t))];

    public override int VocabSize => _vocabSize;
}

/// <summary>Helpers shared by the constraint tests.</summary>
internal static class ConstraintTestUtil
{
    /// <summary>Whether a mask (an LLGuidance mask, always a bitmap) allows the token.</summary>
    public static bool IsAllowed(LogitMask? mask, int tokenId)
    {
        var bitmap = Xunit.Assert.IsType<BitmapLogitMask>(mask);
        return bitmap.IsAllowed(tokenId);
    }

    public static IBitmap ComputeBitmap(IConstraint constraint, object state) => ((LlgConstraint)constraint).ComputeBitmap(state)!;

    /// <summary>Feeds the text's tokens one at a time: each must be allowed by the mask before it; returns whether
    /// <paramref name="eosId"/> is allowed at the end (null if a token was rejected).</summary>
    public static bool? Accepts(IConstraint constraint, IReadOnlyList<int> ids, int eosId, out IBitmap? finalBitmap)
    {
        var state = constraint.Start();
        finalBitmap = null;
        foreach (int id in ids)
        {
            var bitmap = ComputeBitmap(constraint, state);
            if (!bitmap.Get(id)) return null;
            state = constraint.ComputeNext(state, id);
        }
        finalBitmap = ComputeBitmap(constraint, state);
        return finalBitmap.Get(eosId);
    }
}
