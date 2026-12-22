// Port of SentencePiece src/normalizer.{h,cc}: Normalizer (precompiled charsmap, whitespace handling).
using System.Buffers.Binary;
using Sentencepiece;

namespace LiteRT.LM.Tokenizer.SentencePiece;

internal sealed class Normalizer
{
    private const int MaxTrieResultsSize = 32;
    private static readonly byte[] ReplacementChar = [0xEF, 0xBF, 0xBD];

    private readonly NormalizerSpec _spec;
    private readonly bool _treatWhitespaceAsSuffix;
    private readonly DartsDoubleArray? _trie;
    private readonly byte[] _normalized = [];
    private PrefixMatcher? _matcher;

    public string? Status { get; }

    public Normalizer(NormalizerSpec spec, TrainerSpec? trainerSpec = null)
    {
        _spec = spec;
        _treatWhitespaceAsSuffix = trainerSpec?.TreatWhitespaceAsSuffix ?? false;
        var index = spec.PrecompiledCharsmap.Span;
        if (index.IsEmpty) return;
        Status = DecodePrecompiledCharsMap(index, out var trieBlob, out var normalized);
        if (Status != null) return;
        _normalized = normalized.ToArray();
        var trie = new DartsDoubleArray(trieBlob);
        if (!trie.Validate(_normalized.Length))
        {
            Status = "precompiled_charsmap is invalid.";
            return;
        }
        _trie = trie;
    }

    public void SetPrefixMatcher(PrefixMatcher? matcher) => _matcher = matcher;

    /// <summary>Port of <c>DecodePrecompiledCharsMap</c> (little-endian blob: uint32 trie size, trie, normalized strings).</summary>
    public static string? DecodePrecompiledCharsMap(ReadOnlySpan<byte> blob, out ReadOnlySpan<byte> trieBlob, out ReadOnlySpan<byte> normalized)
    {
        trieBlob = default;
        normalized = default;
        if (blob.Length <= 4) return "Blob for normalization rule is broken.";
        uint trieSize = BinaryPrimitives.ReadUInt32LittleEndian(blob);
        if (trieSize >= (uint)(blob.Length - 4)) return "Trie data size exceeds the input blob size.";
        if (trieSize < 1024 || (trieSize & 0x3FF) != 0) return "Trie data size is not divisible by 1024.";
        blob = blob[4..];
        trieBlob = blob[..(int)trieSize];
        normalized = blob[(int)trieSize..];
        if (normalized.IsEmpty || normalized[^1] != 0) return "normalized block must be null terminated.";
        return null;
    }

    /// <summary>Port of <c>NormalizePrefix</c>: the normalized form of the longest match at the start of the input,
    /// and how many input bytes it consumes.</summary>
    private (byte[]? Owned, int Offset, int Length, int Consumed) NormalizePrefix(ReadOnlySpan<byte> input)
    {
        if (input.IsEmpty) return (null, 0, 0, 0);
        if (_matcher != null)
        {
            int mblen = _matcher.PrefixMatch(input, out bool found);
            if (found) return (null, 0, mblen, mblen); // the input itself
        }
        int longestLength = 0, longestValue = 0;
        if (_trie != null)
        {
            Span<(int Value, int Length)> results = stackalloc (int, int)[MaxTrieResultsSize];
            int n = Math.Min(_trie.CommonPrefixSearch(input, results), MaxTrieResultsSize);
            for (int k = 0; k < n; k++)
            {
                if (longestLength == 0 || results[k].Length > longestLength)
                {
                    longestLength = results[k].Length;
                    longestValue = results[k].Value;
                }
            }
        }
        if (longestLength == 0 || longestLength > input.Length || longestValue >= _normalized.Length)
        {
            if (!Utf8Util.IsValidDecodeUTF8(input, out int length)) return (ReplacementChar, 0, 3, 1);
            return (null, 0, length, length);
        }
        // The replacement is a NUL-terminated string in the normalized block.
        int end = Array.IndexOf(_normalized, (byte)0, longestValue);
        return (_normalized, longestValue, end - longestValue, longestLength);
    }

    /// <summary>Port of <c>Normalize(input, normalized, norm_to_orig = nullptr)</c>.</summary>
    public byte[] Normalize(ReadOnlySpan<byte> input)
    {
        if (input.IsEmpty) return [];
        if (Status != null) throw new InvalidOperationException(Status);
        bool removeExtra = _spec.RemoveExtraWhitespaces;
        // Ignores heading space.
        if (removeExtra)
        {
            while (!input.IsEmpty)
            {
                var p = NormalizePrefix(input);
                var sp = Piece(p, input);
                if (!(sp.Length == 1 && sp[0] == (byte)' ')) break;
                input = input[p.Consumed..];
            }
        }
        if (input.IsEmpty) return [];
        var output = new List<byte>((int)(input.Length * 1.5));
        ReadOnlySpan<byte> space = _spec.EscapeWhitespaces ? "\u2581"u8 : " "u8;
        if (!_treatWhitespaceAsSuffix && _spec.AddDummyPrefix) Append(output, space);
        bool isPrevSpace = removeExtra;
        while (!input.IsEmpty)
        {
            var p = NormalizePrefix(input);
            var sp = Piece(p, input);
            // Removes heading spaces of the piece when the previous character was a space.
            while (isPrevSpace && !sp.IsEmpty && sp[0] == (byte)' ') sp = sp[1..];
            if (!sp.IsEmpty)
            {
                foreach (byte b in sp)
                {
                    if (b == (byte)' ') Append(output, space);
                    else output.Add(b);
                }
                isPrevSpace = sp[^1] == (byte)' ';
            }
            input = input[p.Consumed..];
            if (!removeExtra) isPrevSpace = false;
        }
        // Ignores trailing space.
        if (removeExtra)
        {
            while (output.Count >= space.Length && EndsWith(output, space)) output.RemoveRange(output.Count - space.Length, space.Length);
        }
        if (_treatWhitespaceAsSuffix && _spec.AddDummyPrefix) Append(output, space);
        return output.ToArray();
    }

    private static ReadOnlySpan<byte> Piece((byte[]? Owned, int Offset, int Length, int Consumed) p, ReadOnlySpan<byte> input) =>
        p.Owned != null ? p.Owned.AsSpan(p.Offset, p.Length) : input[..p.Length];

    private static void Append(List<byte> output, ReadOnlySpan<byte> s)
    {
        foreach (byte b in s) output.Add(b);
    }

    private static bool EndsWith(List<byte> output, ReadOnlySpan<byte> s)
    {
        for (int i = 0; i < s.Length; i++)
            if (output[output.Count - s.Length + i] != s[i]) return false;
        return true;
    }
}
