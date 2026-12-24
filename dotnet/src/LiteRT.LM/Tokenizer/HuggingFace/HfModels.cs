// Models of the HuggingFace tokenizers crate 0.21.0: BPE (models/bpe/model.rs, word.rs, serialization.rs), WordPiece
// (models/wordpiece/mod.rs), WordLevel (models/wordlevel/mod.rs) and Unigram (models/unigram/model.rs, trie.rs).
using System.Text;
using System.Text.Json;

namespace LiteRT.LM.Tokenizer.HuggingFace;

internal interface IHfModel
{
    /// <summary>Appends the ids of <paramref name="sequence"/> (one pre-tokenized split) to <paramref name="ids"/>.</summary>
    void Tokenize(string sequence, List<int> ids);
    int? TokenToId(string token);
    string? IdToToken(int id);
    int VocabSize { get; }
    IEnumerable<string> VocabTokens { get; }
}

internal static class HfModels
{
    public static IHfModel Parse(JsonElement e)
    {
        string? type = HfJson.String(e, "type");
        if (type == null)
        {
            // Untagged (legacy) models, tried in the order of ModelWrapper's variants.
            if (e.TryGetProperty("merges", out _)) type = "BPE";
            else if (e.TryGetProperty("continuing_subword_prefix", out _) || e.TryGetProperty("max_input_chars_per_word", out _)) type = "WordPiece";
            else if (e.TryGetProperty("vocab", out var v) && v.ValueKind == JsonValueKind.Array) type = "Unigram";
            else type = "WordLevel";
        }
        return type switch
        {
            "BPE" => Bpe.Parse(e),
            "WordPiece" => new WordPiece(ObjectVocab(e), HfJson.String(e, "unk_token") ?? "[UNK]",
                HfJson.String(e, "continuing_subword_prefix") ?? "##",
                e.TryGetProperty("max_input_chars_per_word", out var m) ? m.GetInt32() : 100),
            "WordLevel" => new WordLevel(ObjectVocab(e), HfJson.String(e, "unk_token") ?? "<unk>"),
            "Unigram" => Unigram.Parse(e),
            _ => throw LiteRtLmException.Unimplemented($"The HuggingFace model '{type}' is not supported by the C# port."),
        };
    }

    private static Dictionary<string, int> ObjectVocab(JsonElement e)
    {
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var p in e.GetProperty("vocab").EnumerateObject()) vocab[p.Name] = p.Value.GetInt32();
        return vocab;
    }

    private static Dictionary<int, string> Reverse(Dictionary<string, int> vocab)
    {
        var r = new Dictionary<int, string>(vocab.Count);
        foreach (var (k, v) in vocab) r[v] = k;
        return r;
    }

    /// <summary>Port of <c>BPE</c>.</summary>
    internal sealed class Bpe : IHfModel
    {
        private readonly Dictionary<string, int> _vocab;
        private readonly Dictionary<int, string> _vocabR;
        private readonly Dictionary<(int, int), (int Rank, int NewId)> _merges;
        private readonly string? _unkToken, _prefix, _suffix;
        private readonly bool _fuseUnk, _byteFallback, _ignoreMerges;
        private readonly float? _dropout;
        private readonly Dictionary<string, int[]> _cache = new(StringComparer.Ordinal);
        private readonly Lock _cacheLock = new();
        private const int CacheCapacity = 10_000, MaxCachedLength = 256;

        private Bpe(Dictionary<string, int> vocab, List<(string, string)> merges, string? unk, string? prefix, string? suffix,
            bool fuseUnk, bool byteFallback, bool ignoreMerges, float? dropout = null)
        {
            // BpeBuilder::build validates the dropout.
            if (dropout is float p && !(p >= 0f && p <= 1f)) throw LiteRtLmException.InvalidArgument("Dropout should be between 0 and 1, inclusive");
            _dropout = dropout;
            _vocab = vocab;
            _vocabR = Reverse(vocab);
            _unkToken = unk;
            _prefix = prefix;
            _suffix = suffix;
            _fuseUnk = fuseUnk;
            _byteFallback = byteFallback;
            _ignoreMerges = ignoreMerges;
            int prefixLen = prefix?.Length ?? 0;
            _merges = new Dictionary<(int, int), (int, int)>(merges.Count);
            for (int i = 0; i < merges.Count; i++)
            {
                var (a, b) = merges[i];
                if (!vocab.TryGetValue(a, out int aId)) throw LiteRtLmException.InvalidArgument($"Merge token '{a}' is out of the vocabulary.");
                if (!vocab.TryGetValue(b, out int bId)) throw LiteRtLmException.InvalidArgument($"Merge token '{b}' is out of the vocabulary.");
                // Port note: the crate slices b by bytes; the prefix is ASCII in practice ("##").
                string newToken = a + b[Math.Min(prefixLen, b.Length)..];
                if (!vocab.TryGetValue(newToken, out int newId))
                    throw LiteRtLmException.InvalidArgument($"Merge token '{newToken}' is out of the vocabulary.");
                _merges[(aId, bId)] = (i, newId); // a later duplicate replaces an earlier one, as in the crate's HashMap
            }
        }

        public static Bpe Parse(JsonElement e)
        {
            float? dropout = e.TryGetProperty("dropout", out var d) && d.ValueKind == JsonValueKind.Number ? d.GetSingle() : null;
            var vocab = ObjectVocab(e);
            var merges = new List<(string, string)>();
            foreach (var m in e.GetProperty("merges").EnumerateArray())
            {
                if (m.ValueKind == JsonValueKind.Array) merges.Add((m[0].GetString()!, m[1].GetString()!));
                else
                {
                    string line = m.GetString()!;
                    if (line.StartsWith("#version", StringComparison.Ordinal)) continue;
                    var parts = line.Split(' ');
                    if (parts.Length != 2) throw LiteRtLmException.InvalidArgument($"Bad merges at line {merges.Count + 1}.");
                    merges.Add((parts[0], parts[1]));
                }
            }
            return new Bpe(vocab, merges, HfJson.String(e, "unk_token"), HfJson.String(e, "continuing_subword_prefix"),
                HfJson.String(e, "end_of_word_suffix"), HfJson.Bool(e, "fuse_unk", false), HfJson.Bool(e, "byte_fallback", false),
                HfJson.Bool(e, "ignore_merges", false), dropout);
        }

        /// <summary>A BPE model from a vocabulary and merges (<c>BPE::builder()</c>), for tests.</summary>
        internal static Bpe Create(Dictionary<string, int> vocab, List<(string, string)> merges, float? dropout = null) =>
            new(vocab, merges, null, null, null, false, false, false, dropout);

        public int VocabSize => _vocab.Count;
        public IEnumerable<string> VocabTokens => _vocab.Keys;
        public int? TokenToId(string token) => _vocab.TryGetValue(token, out int id) ? id : null;
        public string? IdToToken(int id) => _vocabR.TryGetValue(id, out var t) ? t : null;

        public void Tokenize(string sequence, List<int> ids)
        {
            if (sequence.Length == 0) return;
            if (_dropout is float p && p != 0f)
            {
                // BPE::tokenize with dropout: merge_word every time, without the cache (nor ignore_merges).
                ids.AddRange(MergeWord(sequence, p));
                return;
            }
            if (_ignoreMerges && _vocab.TryGetValue(sequence, out int whole))
            {
                ids.Add(whole);
                return;
            }
            int[]? hit;
            lock (_cacheLock) _cache.TryGetValue(sequence, out hit);
            if (hit == null)
            {
                hit = MergeWord(sequence);
                if (sequence.Length < MaxCachedLength)
                    lock (_cacheLock)
                        if (_cache.Count < CacheCapacity) _cache[sequence] = hit;
            }
            ids.AddRange(hit);
        }

        private int UnkId()
        {
            if (_vocab.TryGetValue(_unkToken!, out int id)) return id;
            throw LiteRtLmException.InvalidArgument($"Unk token '{_unkToken}' is out of the vocabulary.");
        }

        /// <summary><c>BPE::merge_word</c>: one symbol per character (or byte-fallback / unk symbols), then <c>merge_all</c>.</summary>
        private int[] MergeWord(string w, float? dropout = null)
        {
            var symbols = new List<int>(w.Length);
            int? unk = null;
            for (int i = 0; i < w.Length;)
            {
                HfChars.RuneAt(w, i, out int len);
                bool isFirst = i == 0, isLast = i + len == w.Length;
                string s = w.Substring(i, len);
                i += len;
                if (!isFirst && _prefix != null) s = _prefix + s;
                if (isLast && _suffix != null) s += _suffix;
                if (_vocab.TryGetValue(s, out int id))
                {
                    if (unk is int u)
                    {
                        symbols.Add(u);
                        unk = null;
                    }
                    symbols.Add(id);
                    continue;
                }
                if (_byteFallback)
                {
                    var bytes = Encoding.UTF8.GetBytes(s);
                    var byteIds = new int[bytes.Length];
                    bool all = true;
                    for (int b = 0; b < bytes.Length && all; b++)
                        all = _vocab.TryGetValue($"<0x{bytes[b]:X2}>", out byteIds[b]);
                    if (all)
                    {
                        symbols.AddRange(byteIds);
                        continue;
                    }
                }
                if (_unkToken != null)
                {
                    if (unk is int u && !_fuseUnk) symbols.Add(u);
                    if (unk == null || !_fuseUnk) unk = UnkId();
                }
            }
            if (unk is int last) symbols.Add(last);
            return MergeAll(symbols, dropout);
        }

        /// <summary>
        /// <c>Word::merge_all</c>: always the lowest-ranked available merge, leftmost first. With dropout, each merge
        /// popped is skipped with probability <paramref name="dropout"/> (skipped merges go back on the queue once one
        /// is applied).
        /// </summary>
        /// <remarks>Port note: the random numbers come from <see cref="Random.Shared"/>, not Rust's <c>thread_rng</c>,
        /// so a dropout tokenization matches the crate's distribution but not its exact draws.</remarks>
        private int[] MergeAll(List<int> chars, float? dropout = null)
        {
            int n = chars.Count;
            var c = chars.ToArray();
            var prev = new int[n];
            var next = new int[n];
            var alive = new bool[n];
            for (int i = 0; i < n; i++)
            {
                prev[i] = i - 1;
                next[i] = i + 1 < n ? i + 1 : -1;
                alive[i] = true;
            }
            var queue = new PriorityQueue<(int Pos, int NewId), (int Rank, int Pos)>();
            for (int i = 0; i + 1 < n; i++)
                if (_merges.TryGetValue((c[i], c[i + 1]), out var m)) queue.Enqueue((i, m.NewId), (m.Rank, i));
            var skip = new List<((int Pos, int NewId) Merge, (int Rank, int Pos) Priority)>();
            while (queue.TryDequeue(out var top, out var topPriority))
            {
                if (dropout is float d && Random.Shared.NextSingle() < d)
                {
                    skip.Add((top, topPriority));
                    continue;
                }
                // Re-insert the skipped elements.
                foreach (var (m0, p0) in skip) queue.Enqueue(m0, p0);
                skip.Clear();
                int pos = top.Pos;
                if (!alive[pos] || next[pos] == -1) continue;
                int right = next[pos];
                if (!_merges.TryGetValue((c[pos], c[right]), out var target) || target.NewId != top.NewId) continue;
                c[pos] = top.NewId;
                next[pos] = next[right];
                alive[right] = false;
                if (next[right] > -1 && next[right] < n) prev[next[right]] = pos;
                if (prev[pos] >= 0 && _merges.TryGetValue((c[prev[pos]], c[pos]), out var pm))
                    queue.Enqueue((prev[pos], pm.NewId), (pm.Rank, prev[pos]));
                if (next[pos] != -1 && next[pos] < n && _merges.TryGetValue((c[pos], c[next[pos]]), out var nm))
                    queue.Enqueue((pos, nm.NewId), (nm.Rank, pos));
            }
            var result = new List<int>(n);
            for (int i = 0; i < n; i++)
                if (alive[i]) result.Add(c[i]);
            return [.. result];
        }
    }

    /// <summary>Port of <c>WordPiece::tokenize</c>: greedy longest-match-first, unk for the whole word on failure.</summary>
    private sealed class WordPiece(Dictionary<string, int> vocab, string unkToken, string prefix, int maxInputCharsPerWord) : IHfModel
    {
        private readonly Dictionary<int, string> _vocabR = Reverse(vocab);
        public int VocabSize => vocab.Count;
        public IEnumerable<string> VocabTokens => vocab.Keys;
        public int? TokenToId(string token) => vocab.TryGetValue(token, out int id) ? id : null;
        public string? IdToToken(int id) => _vocabR.TryGetValue(id, out var t) ? t : null;

        private int Unk() => vocab.TryGetValue(unkToken, out int id) ? id : throw LiteRtLmException.InvalidArgument("WordPiece error: Missing [UNK] token from the vocabulary");

        public void Tokenize(string sequence, List<int> ids)
        {
            int charLen = 0;
            foreach (var _ in sequence.EnumerateRunes()) charLen++;
            if (charLen > maxInputCharsPerWord)
            {
                ids.Add(Unk());
                return;
            }
            var sub = new List<int>();
            int start = 0;
            while (start < sequence.Length)
            {
                int end = sequence.Length;
                int? cur = null;
                while (start < end)
                {
                    string substr = sequence[start..end];
                    if (start > 0) substr = prefix + substr;
                    if (vocab.TryGetValue(substr, out int id))
                    {
                        cur = id;
                        break;
                    }
                    end -= end - 1 > start && char.IsLowSurrogate(sequence[end - 1]) && char.IsHighSurrogate(sequence[end - 2]) ? 2 : 1;
                }
                if (cur == null)
                {
                    ids.Add(Unk());
                    return;
                }
                sub.Add(cur.Value);
                start = end;
            }
            ids.AddRange(sub);
        }
    }

    private sealed class WordLevel(Dictionary<string, int> vocab, string unkToken) : IHfModel
    {
        private readonly Dictionary<int, string> _vocabR = Reverse(vocab);
        public int VocabSize => vocab.Count;
        public IEnumerable<string> VocabTokens => vocab.Keys;
        public int? TokenToId(string token) => vocab.TryGetValue(token, out int id) ? id : null;
        public string? IdToToken(int id) => _vocabR.TryGetValue(id, out var t) ? t : null;

        public void Tokenize(string sequence, List<int> ids)
        {
            if (vocab.TryGetValue(sequence, out int id)) ids.Add(id);
            else if (vocab.TryGetValue(unkToken, out int unk)) ids.Add(unk);
            else throw LiteRtLmException.InvalidArgument("WordLevel error: Missing [UNK] token from the vocabulary");
        }
    }

    /// <summary>Port of <c>Unigram</c> (<c>encode_optimized</c>, fuse_unk, byte_fallback).</summary>
    private sealed class Unigram : IHfModel
    {
        private const double UnkPenalty = 10.0;
        private readonly (string Piece, double Score)[] _vocab;
        private readonly Dictionary<string, int> _tokenToIds = new(StringComparer.Ordinal);
        private readonly TrieNode _root = new();
        private readonly double _minScore = double.PositiveInfinity;
        private readonly int? _unkId;
        private readonly bool _byteFallback;

        private sealed class TrieNode
        {
            public readonly Dictionary<byte, TrieNode> Children = [];
            public bool Leaf;
        }

        private Unigram((string, double)[] vocab, int? unkId, bool byteFallback)
        {
            if (unkId is int u && (vocab.Length == 0 || u >= vocab.Length))
                throw LiteRtLmException.InvalidArgument(vocab.Length == 0 ? "The vocabulary is empty but at least <unk> is needed" : "The `unk_id` is larger than vocabulary size");
            _vocab = vocab;
            _unkId = unkId;
            _byteFallback = byteFallback;
            for (int id = 0; id < vocab.Length; id++)
            {
                _tokenToIds[vocab[id].Item1] = id;
                var node = _root;
                foreach (byte b in Encoding.UTF8.GetBytes(vocab[id].Item1))
                {
                    if (!node.Children.TryGetValue(b, out var child)) node.Children[b] = child = new TrieNode();
                    node = child;
                }
                node.Leaf = true;
                if (vocab[id].Item2 < _minScore) _minScore = vocab[id].Item2;
            }
        }

        public static Unigram Parse(JsonElement e)
        {
            var vocab = e.GetProperty("vocab").EnumerateArray().Select(v => (v[0].GetString()!, v[1].GetDouble())).ToArray();
            int? unk = e.TryGetProperty("unk_id", out var u) && u.ValueKind == JsonValueKind.Number ? u.GetInt32() : null;
            return new Unigram(vocab, unk, HfJson.Bool(e, "byte_fallback", false));
        }

        public int VocabSize => _vocab.Length;
        public IEnumerable<string> VocabTokens => _vocab.Select(v => v.Piece);
        public int? TokenToId(string token) => _tokenToIds.TryGetValue(token, out int id) ? id : null;
        public string? IdToToken(int id) => id >= 0 && id < _vocab.Length ? _vocab[id].Piece : null;

        private int UnkId => _unkId ?? throw LiteRtLmException.InvalidArgument("Encountered an unknown token but `unk_id` is missing");

        public void Tokenize(string sequence, List<int> ids)
        {
            foreach (var piece in Encode(sequence))
            {
                if (_tokenToIds.TryGetValue(piece, out int id))
                {
                    ids.Add(id);
                    continue;
                }
                if (_byteFallback)
                {
                    var bytes = Encoding.UTF8.GetBytes(piece);
                    var byteIds = new int[bytes.Length];
                    bool all = true;
                    for (int b = 0; b < bytes.Length && all; b++) all = _tokenToIds.TryGetValue($"<0x{bytes[b]:X2}>", out byteIds[b]);
                    if (all)
                    {
                        ids.AddRange(byteIds);
                        continue;
                    }
                }
                ids.Add(UnkId);
            }
        }

        /// <summary><c>encode_optimized</c>: Viterbi over UTF-8 byte positions; unknown characters are fused.</summary>
        private List<string> Encode(string sentence)
        {
            var results = new List<string>();
            if (sentence.Length == 0) return results;
            var bytes = Encoding.UTF8.GetBytes(sentence);
            int size = bytes.Length;
            double unkScore = _minScore - UnkPenalty;
            var bestId = new int[size + 1];
            var bestScore = new double[size + 1];
            var startsAt = new int[size + 1];
            Array.Fill(startsAt, -1);
            int pos = 0;
            while (pos < size)
            {
                double scoreTillHere = bestScore[pos];
                bool hasSingleNode = false;
                int mblen = Utf8Len(bytes[pos]);
                var node = _root;
                for (int k = pos; k < size; k++)
                {
                    if (!node.Children.TryGetValue(bytes[k], out var child)) break;
                    node = child;
                    if (!node.Leaf) continue;
                    int keyPos = k + 1;
                    int id = _tokenToIds[Encoding.UTF8.GetString(bytes, pos, keyPos - pos)];
                    double candidate = _vocab[id].Score + scoreTillHere;
                    if (startsAt[keyPos] == -1 || candidate > bestScore[keyPos])
                    {
                        bestScore[keyPos] = candidate;
                        startsAt[keyPos] = pos;
                        bestId[keyPos] = id;
                    }
                    if (!hasSingleNode && keyPos - pos == mblen) hasSingleNode = true;
                }
                if (!hasSingleNode)
                {
                    int target = pos + mblen;
                    double candidate = unkScore + scoreTillHere;
                    if (startsAt[target] == -1 || candidate > bestScore[target])
                    {
                        bestScore[target] = candidate;
                        startsAt[target] = pos;
                        bestId[target] = UnkId;
                    }
                }
                pos += mblen;
            }
            var fused = new List<string>();
            for (int end = size; end > 0;)
            {
                int start = startsAt[end];
                string piece = Encoding.UTF8.GetString(bytes, start, end - start);
                if (_unkId is int u && bestId[end] == u) fused.Add(piece);
                else
                {
                    if (fused.Count > 0)
                    {
                        fused.Reverse();
                        results.Add(string.Concat(fused));
                        fused.Clear();
                    }
                    results.Add(piece);
                }
                end = start;
            }
            if (fused.Count > 0)
            {
                fused.Reverse();
                results.Add(string.Concat(fused));
            }
            results.Reverse();
            return results;
        }

        private static int Utf8Len(byte lead) => lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    }
}
