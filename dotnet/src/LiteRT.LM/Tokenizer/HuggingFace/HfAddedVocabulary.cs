// Port of the HuggingFace tokenizers crate 0.21.0's tokenizer/added_vocabulary.rs.
using System.Text.Json;

namespace LiteRT.LM.Tokenizer.HuggingFace;

/// <summary>Port of <c>AddedToken</c> (equality compares every field, like the derived <c>PartialEq</c>).</summary>
internal sealed record HfAddedToken(string Content, bool SingleWord, bool Lstrip, bool Rstrip, bool Normalized, bool Special)
{
    public static HfAddedToken Parse(JsonElement e) => new(e.GetProperty("content").GetString()!, HfJson.Bool(e, "single_word", false),
        HfJson.Bool(e, "lstrip", false), HfJson.Bool(e, "rstrip", false), HfJson.Bool(e, "normalized", true), HfJson.Bool(e, "special", false));
}

/// <summary>Port of <c>AddedVocabulary</c>.</summary>
internal sealed class HfAddedVocabulary
{
    private readonly Dictionary<string, int> _map = new(StringComparer.Ordinal);
    private readonly Dictionary<int, HfAddedToken> _mapR = [];
    private readonly List<HfAddedToken> _addedTokens = [];
    private readonly List<HfAddedToken> _specialTokens = [];
    private readonly HashSet<string> _specialSet = new(StringComparer.Ordinal);
    private MatchingSet _splitTrie = new([], []);
    private MatchingSet _splitNormalizedTrie = new([], []);

    public IReadOnlyDictionary<string, int> Map => _map;
    public bool IsSpecialToken(string token) => _specialSet.Contains(token);
    public string? SimpleIdToToken(int id) => _mapR.TryGetValue(id, out var t) ? t.Content : null;
    public int? TokenToId(string token, IHfModel model) => _map.TryGetValue(token, out int id) ? id : model.TokenToId(token);

    /// <summary><c>add_tokens</c>: ids come from the vocabularies, else follow the largest id so far.</summary>
    public void AddTokens(IReadOnlyList<HfAddedToken> tokens, IHfModel model, IHfNormalizer? normalizer)
    {
        foreach (var t in tokens)
            if (t.Special && t.Content.Length > 0 && _specialSet.Add(t.Content)) _specialTokens.Add(t);
        foreach (var t in tokens)
        {
            if (t.Content.Length == 0 || _mapR.Values.Any(v => v == t)) continue;
            int newId;
            if (TokenToId(t.Content, model) is int existing) newId = existing;
            else if (_map.Count == 0) newId = model.VocabSize;
            else
            {
                int max = _map.Values.Max();
                newId = max >= model.VocabSize || model.VocabSize == 0 ? max + 1 : model.VocabSize;
            }
            _map[t.Content] = newId;
            _mapR[newId] = t;
            if (!_specialSet.Contains(t.Content)) _addedTokens.Add(t);
        }
        Refresh(model, normalizer);
    }

    private void Refresh(IHfModel model, IHfNormalizer? normalizer)
    {
        var plain = new List<(string, int)>();
        var normalized = new List<(string, int)>();
        foreach (var t in _specialTokens.Concat(_addedTokens))
        {
            int id = TokenToId(t.Content, model) ?? throw LiteRtLmException.Internal("Missing additional token");
            if (t.Normalized) normalized.Add((normalizer?.Normalize(t.Content) ?? t.Content, id));
            else plain.Add((t.Content, id));
        }
        _splitTrie = new MatchingSet([.. plain.Select(p => p.Item1)], [.. plain.Select(p => p.Item2)]);
        _splitNormalizedTrie = new MatchingSet([.. normalized.Select(p => p.Item1)], [.. normalized.Select(p => p.Item2)]);
    }

    /// <summary><c>extract_and_normalize</c>: added tokens are extracted from the raw text, the rest is normalized, then
    /// normalized added tokens are extracted from it.</summary>
    public List<Piece> ExtractAndNormalize(IHfNormalizer? normalizer, string sequence)
    {
        var pieces = new List<Piece> { new(sequence, true) };
        HfPieces.Split(pieces, p => SplitWithIndices(p, _splitTrie));
        HfPieces.Split(pieces, p =>
        {
            if (normalizer != null) p.Text = normalizer.Normalize(p.Text);
            return SplitWithIndices(p, _splitNormalizedTrie);
        });
        return pieces;
    }

    private IEnumerable<Piece> SplitWithIndices(Piece p, MatchingSet set)
    {
        foreach (var (id, start, end) in FindMatches(p.Text, set))
            yield return new Piece(p.Text[start..end], p.AtOriginalStart && start == 0, id is int i ? [i] : null);
    }

    /// <summary><c>find_matches</c> with the leftmost-longest Aho-Corasick automaton of the patterns.</summary>
    private List<(int? Id, int Start, int End)> FindMatches(string sentence, MatchingSet set)
    {
        var splits = new List<(int?, int, int)>();
        if (sentence.Length == 0)
        {
            splits.Add((null, 0, 0));
            return splits;
        }
        int startOffset = 0;
        foreach (var (pattern, mStart, mEnd) in set.FindIter(sentence))
        {
            int start = mStart, stop = mEnd;
            int id = set.Ids[pattern];
            var token = _mapR[id];
            if (token.SingleWord)
            {
                bool startSpace = start == 0 || !EndsWithWord(sentence, start);
                bool stopSpace = stop == sentence.Length || !StartsWithWord(sentence, stop);
                if (!stopSpace || !startSpace) continue;
            }
            if (token.Lstrip) start = Math.Max(SpaceLeftmostAtEnd(sentence, start), startOffset);
            if (token.Rstrip) stop = SpaceRightmostAtStart(sentence, stop);
            if (startOffset < start) splits.Add((null, startOffset, start));
            splits.Add((id, start, stop));
            startOffset = stop;
        }
        if (startOffset != sentence.Length) splits.Add((null, startOffset, sentence.Length));
        return splits;
    }

    private static bool EndsWithWord(string s, int end)
    {
        int i = end - 1;
        if (i > 0 && char.IsLowSurrogate(s[i]) && char.IsHighSurrogate(s[i - 1])) i--;
        return HfChars.IsWordChar(HfChars.RuneAt(s, i, out _));
    }

    private static bool StartsWithWord(string s, int start) => HfChars.IsWordChar(HfChars.RuneAt(s, start, out _));

    /// <summary><c>\s*$</c> on <c>s[..end]</c>: where the trailing whitespace starts.</summary>
    private static int SpaceLeftmostAtEnd(string s, int end)
    {
        int i = end;
        while (i > 0)
        {
            int j = i - 1;
            if (j > 0 && char.IsLowSurrogate(s[j]) && char.IsHighSurrogate(s[j - 1])) j--;
            if (!HfChars.IsWhitespace(HfChars.RuneAt(s, j, out _))) break;
            i = j;
        }
        return i;
    }

    /// <summary><c>^\s*</c> on <c>s[start..]</c>: where the leading whitespace ends.</summary>
    private static int SpaceRightmostAtStart(string s, int start)
    {
        int i = start;
        while (i < s.Length && HfChars.IsWhitespace(HfChars.RuneAt(s, i, out int len))) i += len;
        return i;
    }

    /// <summary>The patterns of one automaton and their token ids (<c>MatchingSet</c>).</summary>
    private sealed class MatchingSet
    {
        private sealed class Node
        {
            public readonly Dictionary<char, Node> Next = [];
            public int Pattern = -1;
        }

        private readonly Node _root = new();
        public readonly int[] Ids;

        public MatchingSet(string[] patterns, int[] ids)
        {
            Ids = ids;
            for (int p = 0; p < patterns.Length; p++)
            {
                if (patterns[p].Length == 0) continue;
                var n = _root;
                foreach (char c in patterns[p])
                {
                    if (!n.Next.TryGetValue(c, out var child)) n.Next[c] = child = new Node();
                    n = child;
                }
                if (n.Pattern < 0) n.Pattern = p; // the first of equal patterns
            }
        }

        /// <summary>
        /// Leftmost-longest, non-overlapping matches (<c>MatchKind::LeftmostLongest</c>): the match starting first, the
        /// longest of those, then the search resumes after it.
        /// Port note: matching UTF-16 code units equals the crate's byte matching for valid strings.
        /// </summary>
        public IEnumerable<(int Pattern, int Start, int End)> FindIter(string s)
        {
            int i = 0;
            while (i < s.Length)
            {
                var n = _root;
                int bestEnd = -1, bestPattern = -1;
                for (int k = i; k < s.Length && n.Next.TryGetValue(s[k], out var child); k++)
                {
                    n = child;
                    if (n.Pattern >= 0)
                    {
                        bestEnd = k + 1;
                        bestPattern = n.Pattern;
                    }
                }
                if (bestEnd < 0)
                {
                    i++;
                    continue;
                }
                yield return (bestPattern, i, bestEnd);
                i = bestEnd;
            }
        }
    }
}
