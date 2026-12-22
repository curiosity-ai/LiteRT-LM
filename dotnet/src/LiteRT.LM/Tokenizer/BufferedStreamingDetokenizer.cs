// Port of support/tokenizer/buffered_streaming_detokenizer.{h,cc}.
using System.Text;

namespace LiteRT.LM.Tokenizer;

/// <summary>Port of <c>DetokenizedStep</c>: newly released text and the tokens that produced it.</summary>
public readonly record struct DetokenizedStep(string Text, int[] TokenIds);

/// <summary>
/// Port of <c>BufferedStreamingDetokenizer</c>: releases text only once it is stable, so that multi-token
/// characters (byte pieces) and merges never stream out as U+FFFD or change after release.
/// Port note: works on the UTF-8 bytes of the decoded text, like upstream's std::string.
/// </summary>
public sealed class BufferedStreamingDetokenizer
{
    private static readonly byte[] Replacement = [0xEF, 0xBF, 0xBD];
    private readonly Tokenizer _tokenizer;
    private readonly int _outputHeads;
    private readonly int _lookbackTokens;
    private List<int>[] _accumulated = [];
    private int[] _releasedLengths = [];
    private byte[][] _lastDecoded = [];
    private int[] _releasedTokenIndices = [];

    public BufferedStreamingDetokenizer(Tokenizer tokenizer, int outputHeads, int lookbackTokens = 8)
    {
        _tokenizer = tokenizer;
        _outputHeads = outputHeads;
        _lookbackTokens = lookbackTokens;
        Reset();
    }

    private byte[] Decode(List<int> ids) => Encoding.UTF8.GetBytes(_tokenizer.TokenIdsToText(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ids)));

    private static ReadOnlySpan<byte> TrimTrailingReplacement(ReadOnlySpan<byte> text)
    {
        while (text.EndsWith(Replacement)) text = text[..^Replacement.Length];
        return text;
    }

    /// <summary>The common prefix of a and b, shortened to end on a whole UTF-8 character of a.</summary>
    private static int GetLongestCommonPrefixLength(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        int prefix = a.CommonPrefixLength(b);
        if (prefix > 0 && (a[prefix - 1] & 0x80) != 0)
        {
            int charStart = prefix - 1, continuation = 0;
            while (charStart > 0 && continuation < 3 && (a[charStart] & 0xC0) == 0x80)
            {
                charStart--;
                continuation++;
            }
            byte lead = a[charStart];
            int expected = (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 0;
            if (expected > prefix - charStart) prefix = charStart;
        }
        return prefix;
    }

    /// <summary>Port of <c>ProcessStep</c>: <paramref name="tokenIds"/>[i] holds the new tokens of head i.</summary>
    public DetokenizedStep[] ProcessStep(IReadOnlyList<IReadOnlyList<int>> tokenIds)
    {
        if (tokenIds.Count != _outputHeads) throw LiteRtLmException.InvalidArgument("Input batch size does not match.");
        var released = new DetokenizedStep[_outputHeads];
        for (int i = 0; i < _outputHeads; i++)
        {
            int prevTokenCount = _accumulated[i].Count;
            _accumulated[i].AddRange(tokenIds[i]);
            byte[] decoded = tokenIds[i].Count == 0 ? _lastDecoded[i] : Decode(_accumulated[i]);
            var prevTrimmed = TrimTrailingReplacement(_lastDecoded[i]);
            var decodedTrimmed = TrimTrailingReplacement(decoded);
            byte[] releasedText = [];
            if (!prevTrimmed.IsEmpty)
            {
                int stable = GetLongestCommonPrefixLength(prevTrimmed, decodedTrimmed);
                int releasedLen = _releasedLengths[i];
                if (stable < releasedLen) throw LiteRtLmException.Internal("Stable text shrunk compared to released.");
                releasedText = decodedTrimmed[releasedLen..stable].ToArray();
                _releasedLengths[i] = stable;
            }
            _lastDecoded[i] = decoded;
            int[] ids = [];
            if (releasedText.Length > 0 && prevTokenCount > _releasedTokenIndices[i])
            {
                ids = _accumulated[i].GetRange(_releasedTokenIndices[i], prevTokenCount - _releasedTokenIndices[i]).ToArray();
                _releasedTokenIndices[i] = prevTokenCount;
            }
            released[i] = new DetokenizedStep(Encoding.UTF8.GetString(releasedText), ids);
            if (_releasedTokenIndices[i] > _lookbackTokens)
            {
                // Keeps only `lookback_tokens` released tokens as context for the next decodes.
                int prune = _releasedTokenIndices[i] - _lookbackTokens;
                _accumulated[i].RemoveRange(0, prune);
                _releasedTokenIndices[i] -= prune;
                var newDecoded = Decode(_accumulated[i]);
                int newTrimmedLen = TrimTrailingReplacement(newDecoded).Length;
                int unreleased = decodedTrimmed.Length - _releasedLengths[i];
                _lastDecoded[i] = newDecoded;
                _releasedLengths[i] = newTrimmedLen > unreleased ? newTrimmedLen - unreleased : 0;
            }
        }
        return released;
    }

    /// <summary>Port of <c>Flush</c>: releases everything not yet released, then resets.</summary>
    public DetokenizedStep[] Flush()
    {
        var released = new DetokenizedStep[_outputHeads];
        for (int i = 0; i < _outputHeads; i++)
        {
            if (_accumulated[i].Count == 0)
            {
                released[i] = new DetokenizedStep("", []);
                continue;
            }
            var decoded = _lastDecoded[i];
            int releasedLen = _releasedLengths[i];
            if (decoded.Length < releasedLen) throw LiteRtLmException.Internal("Decoded text shrunk compared to released during flush.");
            int[] ids = _accumulated[i].Count > _releasedTokenIndices[i]
                ? _accumulated[i].GetRange(_releasedTokenIndices[i], _accumulated[i].Count - _releasedTokenIndices[i]).ToArray()
                : [];
            released[i] = new DetokenizedStep(Encoding.UTF8.GetString(decoded, releasedLen, decoded.Length - releasedLen), ids);
            _releasedLengths[i] = decoded.Length;
        }
        Reset();
        return released;
    }

    public void Reset()
    {
        _accumulated = [.. Enumerable.Range(0, _outputHeads).Select(_ => new List<int>())];
        _releasedLengths = new int[_outputHeads];
        _lastDecoded = [.. Enumerable.Range(0, _outputHeads).Select(_ => Array.Empty<byte>())];
        _releasedTokenIndices = new int[_outputHeads];
    }
}
