// Port of toktrie-1.9.1/src/toktree.rs (TokTrie, TrieNode, TokRxInfo, BinTokRxInfo, TrieBuilder, NodeChildren).
//
// Port note: Rust hands out &TrieNode references into the node array and recovers offsets by pointer arithmetic
// (node_offset). The C# port uses node indices (int) as node handles instead: Root is index 0, child lookups return
// -1 for "None", and Node(idx) returns the node by reference.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace LiteRT.LM.LLGuidance.TokTrie;

[StructLayout(LayoutKind.Sequential)]
public struct BinTokRxInfo
{
    public uint VocabSize;
    public uint TokEos;
}

/// <summary>Port of <c>TokRxInfo</c>.</summary>
public record struct TokRxInfo(uint VocabSize, uint TokEos)
{
    public uint? TokBos { get; set; }
    public uint? TokPad { get; set; }
    public uint? TokUnk { get; set; }
    public uint? TokEndOfTurn { get; set; }

    public static TokRxInfo New(uint vocabSize, uint tokEos) => new(vocabSize, tokEos);

    public static TokRxInfo FromBin(BinTokRxInfo info) => new(info.VocabSize, info.TokEos);

    public readonly BinTokRxInfo ToBin() => new() { VocabSize = VocabSize, TokEos = TokEos };
}

/// <summary>A trie node in the compact 8-byte encoding (Rust <c>TrieNode</c>).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct TrieNode
{
    // byte:token
    internal uint Bits;
    internal uint Bits2;

    internal const uint NO_TOKEN = 0xffffff;

    // PARENT_BITS=10 allows for up to 1024 parents, which is likely enough for tokens up to 2k bytes;
    // this leaves 32-10 = 22 bits for subtree size (~2M tokens / 4M trie nodes).
    internal const int PARENT_BITS = 10;
    internal const uint PARENT_MASK = (1u << PARENT_BITS) - 1;

    internal static TrieNode New(byte b, uint tokenId, int numParents)
    {
        if (numParents <= 0 || numParents > 1 << PARENT_BITS)
            throw new InvalidOperationException($"TrieNode: invalid number of parents {numParents}");
        return new TrieNode { Bits = (tokenId << 8) | b, Bits2 = (uint)(numParents - 1) };
    }

    public readonly byte Byte
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (byte)(Bits & 0xff);
    }

    public readonly int SubtreeSize
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (int)(Bits2 >> PARENT_BITS);
    }

    internal void SetSubtreeSize(int size)
    {
        if (size >= 1 << (32 - PARENT_BITS)) throw new InvalidOperationException("TrieNode: subtree too large");
        Bits2 = (Bits2 & PARENT_MASK) | ((uint)size << PARENT_BITS);
    }

    public readonly int NumParents
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (int)((Bits2 & PARENT_MASK) + 1);
    }

    /// <summary>The token id ending at this node, or null.</summary>
    public readonly uint? TokenId
    {
        get
        {
            var r = Bits >> 8;
            return r == NO_TOKEN ? null : r;
        }
    }

    /// <summary>The raw token field (<see cref="NO_TOKEN"/> when no token ends here).</summary>
    internal readonly uint RawTokenId
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Bits >> 8;
    }
}

/// <summary>
/// A prefix tree of every token in a tokenizer's vocabulary (Rust <c>TokTrie</c>). <see cref="AddBias{TRec}"/>
/// walks it with a <see cref="IRecognizer"/> and sets the tokens whose bytes are accepted.
/// </summary>
public sealed class TokTrie
{
    // see https://github.com/microsoft/llguidance/blob/main/docs/special_tokens.md
    public const byte SPECIAL_TOKEN_MARKER = 0xff;

    public const uint INVALID_TOKEN = 0xffff_ffff;

    public const int MAX_DBG_TOKENS = 200;

    internal const int TRIE_CANCELLATION_CHUNK = 1024;

    private TokRxInfo _info;
    private readonly TokDesc[] _tokenOffsets;
    private readonly byte[] _tokenData;
    private readonly TrieNode[] _nodes;
    private readonly int _maxTokenLen;
    private uint[] _eosTokens;
    private readonly uint[] _sortedVocab;

    private struct TokDesc
    {
        public uint Len;
        public uint Off;
    }

    private TokTrie(TokRxInfo info, TokDesc[] tokenOffsets, byte[] tokenData, TrieNode[] nodes, int maxTokenLen,
        uint[] eosTokens, uint[] sortedVocab)
    {
        _info = info;
        _tokenOffsets = tokenOffsets;
        _tokenData = tokenData;
        _nodes = nodes;
        _maxTokenLen = maxTokenLen;
        _eosTokens = eosTokens;
        _sortedVocab = sortedVocab;
    }

    private TokTrie Clone() =>
        new(_info, _tokenOffsets, _tokenData, _nodes, _maxTokenLen, (uint[])_eosTokens.Clone(), _sortedVocab);

    public static TokTrie From(TokRxInfo info, IReadOnlyList<byte[]> words)
    {
        var trie = new TrieBuilder(0xff, info.VocabSize);
        if (info.VocabSize != (uint)words.Count)
            throw new ArgumentException($"vocab_size {info.VocabSize} != number of words {words.Count}");
        var tokenOffsets = new TokDesc[words.Count];
        long totalLen = 0;
        foreach (var w in words) totalLen += w.Length;
        var tokenData = new byte[totalLen];
        var maxTokenLen = 0;

        // Sorting the indices alphabetically before inserting them into the TrieBuilder guarantees that the nodes
        // are naturally grouped (siblings sorted). Port note: Rust's sort_by is stable; ties keep id order here too.
        var indices = new int[words.Count];
        for (var i = 0; i < indices.Length; i++) indices[i] = i;
        Array.Sort(indices, (a, b) =>
        {
            var c = words[a].AsSpan().SequenceCompareTo(words[b]);
            return c != 0 ? c : a.CompareTo(b);
        });

        foreach (var idx in indices)
        {
            var word = words[idx];
            if (word.Length != 0) trie.Insert(word, (uint)idx);
        }

        var off = 0;
        for (var i = 0; i < words.Count; i++)
        {
            var word = words[i];
            if (word.Length != 0) maxTokenLen = Math.Max(maxTokenLen, word.Length);
            tokenOffsets[i] = new TokDesc { Len = (uint)word.Length, Off = (uint)off };
            word.CopyTo(tokenData, off);
            off += word.Length;
        }
        var nodes = new List<TrieNode>();
        trie.Serialize(nodes, 0);

        // Cache the sorted order of the vocabulary ids, used by Filter() to rebuild without sorting again.
        var sortedVocab = new uint[indices.Length];
        for (var i = 0; i < indices.Length; i++) sortedVocab[i] = (uint)indices[i];

        var r = new TokTrie(info, tokenOffsets, tokenData, [.. nodes], maxTokenLen, [info.TokEos], sortedVocab);
        r.Validate();
        return r;
    }

    public TokTrie Filter(SimpleVob filter)
    {
        var trie = new TrieBuilder(0xff, _info.VocabSize);
        var tokenOffsets = new TokDesc[VocabSize];
        var tokenData = new List<byte>(_tokenData.Length);
        var maxTokenLen = 0;

        foreach (var n in _sortedVocab)
        {
            if (filter.IsAllowed(n))
            {
                var b = Token(n);
                if (b.Length != 0) trie.Insert(b, n);
            }
        }

        for (uint n = 0; n < (uint)VocabSize; n++)
        {
            var b = filter.IsAllowed(n) ? Token(n) : [];
            if (b.Length != 0) maxTokenLen = Math.Max(maxTokenLen, b.Length);
            tokenOffsets[n] = new TokDesc { Len = (uint)b.Length, Off = (uint)tokenData.Count };
            foreach (var x in b) tokenData.Add(x);
        }

        var nodes = new List<TrieNode>();
        trie.Serialize(nodes, 0);

        var r = new TokTrie(_info, tokenOffsets, [.. tokenData], [.. nodes], maxTokenLen, (uint[])_eosTokens.Clone(),
            _sortedVocab);
        r.Validate();
        return r;
    }

    public TokTrie WithEosToken(uint eosToken) => WithEosTokens([eosToken]);

    public TokTrie WithEosTokens(ReadOnlySpan<uint> eosTokens)
    {
        if (eosTokens.Length == 0) throw new ArgumentException("eos_tokens must not be empty");
        var vocab = (uint)VocabSize;
        foreach (var tok in eosTokens)
            if (tok >= vocab)
                throw new ArgumentException($"EOS token ID {tok} is out of range (vocab_size={vocab})");
        var r = Clone();
        r._info.TokEos = eosTokens[0];
        r._eosTokens = eosTokens.ToArray();
        return r;
    }

    public TokTrie WithInfo(TokRxInfo info)
    {
        var r = Clone();
        r._info = info;
        r._eosTokens = [info.TokEos];
        return r;
    }

    public TokTrie BuildChatModeTrie() => WithEosToken(_info.TokEndOfTurn ?? _info.TokEos);

    private int NextNode(int n) => n + _nodes[n].SubtreeSize;

    public TokRxInfo Info => _info;

    public uint EosToken => _info.TokEos;

    public ReadOnlySpan<uint> EosTokens => _eosTokens;

    public int VocabSize => (int)_info.VocabSize;

    public SimpleVob AllocTokenSet() => SimpleVob.AllocWithCapacity(VocabSize, VocabSize + 1);

    public SimpleVob SingletonTokenSet(uint tok)
    {
        var r = AllocTokenSet();
        r.AllowToken(tok);
        return r;
    }

    /// <summary>Returns a token set containing all EOS tokens.</summary>
    public SimpleVob EosTokenSet()
    {
        var r = AllocTokenSet();
        var vocab = (uint)VocabSize;
        foreach (var eos in _eosTokens)
            if (eos != INVALID_TOKEN && eos < vocab) r.AllowToken(eos);
        return r;
    }

    public string TokenSetDbg(SimpleVob ts)
    {
        const int maxExamples = 50;
        var tsNeg = ts.Negated();
        var useNeg = tsNeg.NumSet() * 10 < ts.NumSet();
        var ts1 = useNeg ? tsNeg : ts;
        var numSet = ts1.NumSet();
        var maxTok = Math.Min(maxExamples, numSet);
        var tokenNames = new List<string>();
        // make sure we include EOS first if it's allowed
        if (_info.TokEos != INVALID_TOKEN && ts1.IsAllowed(_info.TokEos)) tokenNames.Add("EOS");
        for (var idx = 0; idx < VocabSize; idx++)
        {
            if ((uint)idx != _info.TokEos && ts1.IsAllowed((uint)idx))
            {
                tokenNames.Add(TokenDbg((uint)idx));
                if (tokenNames.Count >= maxTok) break;
            }
        }
        if (tokenNames.Count < numSet) tokenNames.Add("...");
        return $"TokenSet: {ts.NumSet()}/{VocabSize}; {(useNeg ? "ALL EXCEPT " : "")}{string.Join(" ", tokenNames)}";
    }

    public float[] AllocLogits() => new float[VocabSize + 1];

    public string TestTraceTokens(ReadOnlySpan<uint> toks) => TokensDbgExt(toks, false);

    public string TokensDbg(ReadOnlySpan<uint> toks) => TokensDbgExt(toks, true);

    private string TokensDbgExt(ReadOnlySpan<uint> toks, bool quote)
    {
        // if the token list is too long, we are typically interested in the most recent ones
        var limited = "";
        if (toks.Length > MAX_DBG_TOKENS)
        {
            limited = "…";
            toks = toks[(toks.Length - MAX_DBG_TOKENS)..];
        }
        var sb = new StringBuilder();
        for (var i = 0; i < toks.Length; i++)
        {
            if (i > 0) sb.Append('‧');
            sb.Append(TokenDbgExt(toks[i], false));
        }
        var joined = sb.ToString();
        if (quote) return $"⟦{limited}{joined}⟧";
        return limited.Length == 0 ? joined : limited + joined;
    }

    public string TokenDbg(uint idx) => TokenDbgExt(idx, true);

    private string TokenDbgExt(uint idx, bool quote)
    {
        if (idx == _info.TokEos) return "≺EOS≻";
        if (idx >= (uint)VocabSize) return $"≺OOB[{idx}]≻";
        var bytes = Token(idx);
        if (bytes.Length > 1 && bytes[0] == SPECIAL_TOKEN_MARKER) return Bytes.Utf8Lossy(bytes[1..]);
        var s = Bytes.Utf8Lossy(bytes);
        if (s.Length == 0) return $"≺EMPTY[{idx}]≻";
        if (!s.Contains('\ufffd'))
        {
            var esc = RustFmt.DebugStr(s).Replace("\\\"", "\"");
            esc = esc[1..^1];
            return quote ? $"⟨{esc}⟩" : esc;
        }
        return $"≺HEX[{Bytes.ToHexString(bytes)}]≻";
    }

    public string TokenStr(uint idx) => Bytes.Utf8Lossy(Token(idx));

    public int TokenLen(uint idx)
    {
        var t = Token(idx);
        if (t.Length == 0 || t[0] == SPECIAL_TOKEN_MARKER)
        {
            var len = 1;
            while (idx >= 10)
            {
                idx /= 10;
                len++;
            }
            // token 1234 -> \xff [ 1234 ]
            return len + 3;
        }
        return t.Length;
    }

    public ReadOnlySpan<byte> Token(uint idx)
    {
        if (idx >= (uint)_tokenOffsets.Length) return [];
        var desc = _tokenOffsets[idx];
        return _tokenData.AsSpan((int)desc.Off, (int)desc.Len);
    }

    public byte[] Decode(ReadOnlySpan<uint> tokens) => DecodeExt(tokens, true);

    public byte[] DecodeExt(ReadOnlySpan<uint> tokens, bool includeSpecial)
    {
        var res = new List<byte>(tokens.Length * 6 + 32);
        foreach (var tok in tokens)
        {
            var t = Token(tok);
            if (t.Length == 0)
            {
                if (includeSpecial) res.AddRange(Encoding.UTF8.GetBytes($"<[{tok}]>"));
            }
            else if (t[0] == SPECIAL_TOKEN_MARKER)
            {
                if (includeSpecial) res.AddRange(t[1..]);
            }
            else
            {
                res.AddRange(t);
            }
        }
        return [.. res];
    }

    public byte[] DecodeAsSpecial(uint tok)
    {
        var res = new List<byte>(9) { SPECIAL_TOKEN_MARKER };
        res.AddRange(Encoding.UTF8.GetBytes($"[{tok}]"));
        return [.. res];
    }

    public byte[] DecodeRaw(ReadOnlySpan<uint> tokens)
    {
        var res = new List<byte>(tokens.Length * 6 + 32);
        foreach (var tok in tokens)
        {
            var t = Token(tok);
            if (t.Length == 0 || t[0] == SPECIAL_TOKEN_MARKER)
            {
                res.Add(SPECIAL_TOKEN_MARKER);
                res.AddRange(Encoding.UTF8.GetBytes($"[{tok}]"));
            }
            else
            {
                res.AddRange(t);
            }
        }
        return [.. res];
    }

    public string DecodeStr(ReadOnlySpan<uint> tokens) => Bytes.Utf8Lossy(Decode(tokens));

    public byte[] DecodeRawToDecode(ReadOnlySpan<byte> bytes)
    {
        var res = new List<byte>();
        var idx = 0;
        while (idx < bytes.Length)
        {
            if (bytes[idx] == SPECIAL_TOKEN_MARKER)
            {
                var p = TokEnv.ParseNumericToken(bytes[(idx + 1)..]);
                if (p is { } pt)
                {
                    res.AddRange(Decode([pt.TokenId]));
                    idx += pt.NumBytes + 1;
                }
                else
                {
                    res.Add(bytes[idx]);
                    idx++;
                }
            }
            else
            {
                res.Add(bytes[idx]);
                idx++;
            }
        }
        return [.. res];
    }

    public bool IsSpecialToken(uint tok)
    {
        var bytes = Token(tok);
        return bytes.Length != 0 && bytes[0] == SPECIAL_TOKEN_MARKER;
    }

    public uint? GetSpecialToken(string name)
    {
        var n = ChildAtByte(Root, SPECIAL_TOKEN_MARKER);
        if (n < 0) return null;
        n = ChildAtBytes(n, Encoding.UTF8.GetBytes(name));
        return n < 0 ? null : _nodes[n].TokenId;
    }

    public List<uint> GetSpecialTokens()
    {
        var res = new List<uint>();
        var prefNode = ChildAtByte(Root, SPECIAL_TOKEN_MARKER);
        if (prefNode < 0) throw new InvalidOperationException("missing special token prefix");
        var stack = new List<int> { prefNode };
        while (stack.Count > 0)
        {
            var n = stack[^1];
            stack.RemoveAt(stack.Count - 1);
            foreach (var c in NodeChildren(n))
            {
                if (_nodes[c].TokenId is { } tok)
                {
                    res.Add(tok);
                    if (res.Count > MAX_DBG_TOKENS + 1) break;
                }
                stack.Add(c);
            }
        }
        res.RemoveAt(0);
        return res;
    }

    public List<uint> GreedyTokenize(ReadOnlySpan<byte> bytes)
    {
        var tokens = new List<uint>();
        var i = 0;
        while (i < bytes.Length)
        {
            var node = Root;
            uint? lastTok = null;
            var lastIdx = i;
            for (var j = i; j < bytes.Length; j++)
            {
                var child = ChildAtByte(node, bytes[j]);
                if (child < 0) break;
                node = child;
                if (_nodes[node].TokenId is { } tok)
                {
                    lastTok = tok;
                    lastIdx = j;
                }
            }
            if (lastTok is { } t) tokens.Add(t);
            // else: a byte is missing from the tokenizer; just carry on
            // (https://github.com/guidance-ai/llguidance/issues/138)
            i = lastIdx + 1;
        }
        return tokens;
    }

    /// <summary>Tokenize a string, interpreting <c>&lt;name&gt;</c> as special tokens.</summary>
    public List<uint> TokenizeWithSpecial(string s, Func<string, IEnumerable<uint>> strTokenize)
    {
        // Port note: Rust indexes the UTF-8 bytes of s; '<' and '>' are ASCII so UTF-16 indices give the same split.
        const int maxLen = 100;
        var outp = new List<uint>();
        var last = 0;
        var i = 0;
        while (i < s.Length)
        {
            if (s[i] != '<')
            {
                i++;
                continue;
            }
            var valid = true;
            var j = i + 1;
            var lenInside = 0;
            // scan up to max_len bytes or until we hit `>` or `<`
            while (j < s.Length && lenInside < maxLen)
            {
                var c = s[j];
                if (c == '<')
                {
                    valid = false;
                    break;
                }
                if (c == '>') break;
                lenInside += Utf8Len(s, j);
                j++;
                if (lenInside > maxLen)
                {
                    // Rust stops scanning in the middle of this character: the `<` is a literal.
                    valid = false;
                    break;
                }
            }
            if (!valid || j >= s.Length || s[j] != '>' || lenInside == 0)
            {
                // treat this `<` as literal
                i++;
                continue;
            }
            var name = s[i..(j + 1)];
            if (GetSpecialToken(name) is { } specialTok)
            {
                if (last < i) outp.AddRange(strTokenize(s[last..i]));
                outp.Add(specialTok);
            }
            else
            {
                // fallback: tokenize `<name>` literally
                outp.AddRange(strTokenize(s[last..(j + 1)]));
            }
            i = j + 1;
            last = i;
        }
        if (last < s.Length) outp.AddRange(strTokenize(s[last..]));
        return outp;
    }

    private static int Utf8Len(string s, int j)
    {
        var c = s[j];
        if (c < 0x80) return 1;
        if (c < 0x800) return 2;
        if (char.IsHighSurrogate(c)) return 2; // + 2 for the low surrogate = 4 bytes per pair
        if (char.IsLowSurrogate(c)) return 2;
        return 3;
    }

    public List<uint> TokenizeWithGreedyFallback(ReadOnlySpan<byte> bytes, Func<string, IEnumerable<uint>> strTokenize)
    {
        if (Bytes.IsValidUtf8(bytes)) return [.. strTokenize(Encoding.UTF8.GetString(bytes))];
        var res = new List<uint>();
        var idx = 0;
        while (idx < bytes.Length)
        {
            // utf8_chunks(): a maximal valid prefix followed by an invalid sequence
            var rest = bytes[idx..];
            var validLen = Utf8ValidPrefix(rest);
            if (validLen > 0) res.AddRange(strTokenize(Encoding.UTF8.GetString(rest[..validLen])));
            var invalidLen = Utf8InvalidSequenceLength(rest[validLen..]);
            if (invalidLen > 0) res.AddRange(GreedyTokenize(rest.Slice(validLen, invalidLen)));
            idx += validLen + invalidLen;
        }
        return res;
    }

    internal static int Utf8ValidPrefix(ReadOnlySpan<byte> b)
    {
        var i = 0;
        while (i < b.Length)
        {
            var n = Utf8SeqLen(b[i..]);
            if (n <= 0) break;
            i += n;
        }
        return i;
    }

    // Length of a valid UTF-8 sequence starting at b[0], or -(length of the maximal invalid subpart).
    private static int Utf8SeqLen(ReadOnlySpan<byte> b)
    {
        var b0 = b[0];
        if (b0 < 0x80) return 1;
        int need;
        byte lo = 0x80, hi = 0xBF;
        if (b0 >= 0xC2 && b0 <= 0xDF) need = 1;
        else if (b0 == 0xE0) { need = 2; lo = 0xA0; }
        else if (b0 >= 0xE1 && b0 <= 0xEC) need = 2;
        else if (b0 == 0xED) { need = 2; hi = 0x9F; }
        else if (b0 >= 0xEE && b0 <= 0xEF) need = 2;
        else if (b0 == 0xF0) { need = 3; lo = 0x90; }
        else if (b0 >= 0xF1 && b0 <= 0xF3) need = 3;
        else if (b0 == 0xF4) { need = 3; hi = 0x8F; }
        else return -1;
        for (var k = 1; k <= need; k++)
        {
            if (k >= b.Length) return -k;
            var c = b[k];
            if (k == 1 ? (c < lo || c > hi) : (c < 0x80 || c > 0xBF)) return -k;
        }
        return need + 1;
    }

    private static int Utf8InvalidSequenceLength(ReadOnlySpan<byte> b)
    {
        if (b.Length == 0) return 0;
        var n = Utf8SeqLen(b);
        return n < 0 ? -n : 0;
    }

    public bool HasExtensions(ReadOnlySpan<byte> bytes)
    {
        var n = ChildAtBytes(Root, bytes);
        return n >= 0 && _nodes[n].SubtreeSize > 1;
    }

    public uint? TokenId(ReadOnlySpan<byte> bytes)
    {
        var (tok, len) = PrefixTokenId(bytes);
        return len == bytes.Length ? tok : null;
    }

    public (uint TokenId, int Length) PrefixTokenId(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length == 0) throw new ArgumentException("bytes must not be empty");
        (uint, int) last = (0, 0);
        var n = Root;
        for (var idx = 0; idx < bytes.Length; idx++)
        {
            n = ChildAtByte(n, bytes[idx]);
            if (n < 0) break;
            if (_nodes[n].TokenId is { } tok) last = (tok, idx + 1);
        }
        return last;
    }

    public int MaxTokenLen => _maxTokenLen;

    private void ValidateNode(int n, int ep, bool[] used)
    {
        if (_nodes[n].TokenId is { } tok)
        {
            if (tok >= _info.VocabSize) throw new InvalidOperationException("TokTrie: token id out of range");
            if (used[tok]) throw new InvalidOperationException("TokTrie: duplicate token node");
            used[tok] = true;
        }
        var endp = NextNode(n);
        if (endp > ep) throw new InvalidOperationException("TokTrie: invalid subtree size");
        foreach (var child in NodeChildren(n)) ValidateNode(child, endp, used);
    }

    private void Validate()
    {
        ValidateNode(Root, NextNode(Root), new bool[_info.VocabSize]);
        for (uint idx = 0; idx < _info.VocabSize; idx++) _ = Token(idx);
    }

    /// <summary>Index of the root node (Rust <c>root()</c>).</summary>
    public int Root => 0;

    /// <summary>The node at index <paramref name="idx"/>.</summary>
    public ref readonly TrieNode Node(int idx) => ref _nodes[idx];

    /// <summary>Total number of trie nodes.</summary>
    public int NumNodes => _nodes.Length;

    public void CheckAgainst(IReadOnlyList<byte[]> tokens)
    {
        for (var idx = 0; idx < tokens.Count; idx++)
        {
            var bytes = tokens[idx];
            var tid = (uint)idx;
            if (!Token(tid).SequenceEqual(bytes)) throw new InvalidOperationException("TokTrie.CheckAgainst: token bytes");
            if (bytes.Length != 0)
            {
                var tid2 = _nodes[ChildAtBytes(Root, bytes)].TokenId!.Value;
                if (tid != tid2)
                {
                    var par = ChildAtBytes(Root, bytes.AsSpan(0, bytes.Length - 1));
                    var hasIt = false;
                    foreach (var c in NodeChildren(par))
                    {
                        var cn = _nodes[c];
                        if (cn.SubtreeSize == 1 && cn.Byte == bytes[^1] && cn.TokenId == tid) hasIt = true;
                    }
                    if (!hasIt) throw new InvalidOperationException("TokTrie.CheckAgainst: duplicate token missing");
                }
            }
        }
    }

    /// <summary>Child of node <paramref name="n"/> via byte <paramref name="b"/>, or -1.</summary>
    public int ChildAtByte(int n, byte b)
    {
        var p = n + 1;
        var end = n + _nodes[n].SubtreeSize;
        var nodes = _nodes;
        while (p < end)
        {
            ref readonly var c = ref nodes[p];
            if (c.Byte == b) return p;
            p += c.SubtreeSize;
        }
        return -1;
    }

    public List<uint> AllSubtokens(ReadOnlySpan<byte> bytes)
    {
        var r = new List<uint>();
        for (var i = 0; i < bytes.Length; i++)
        {
            var n = Root;
            foreach (var b in bytes[i..])
            {
                n = ChildAtByte(n, b);
                if (n < 0) break;
                if (_nodes[n].TokenId is { } tok) r.Add(tok);
            }
        }
        return r;
    }

    public NodeChildrenEnumerator NodeChildren(int n) => new(_nodes, n + 1, n + _nodes[n].SubtreeSize);

    /// <summary>Walks <paramref name="bytes"/> from node <paramref name="n"/>; -1 if the path does not exist.</summary>
    public int ChildAtBytes(int n, ReadOnlySpan<byte> bytes)
    {
        foreach (var b in bytes)
        {
            n = ChildAtByte(n, b);
            if (n < 0) return -1;
        }
        return n;
    }

    public uint? TokenIdAtBytes(ReadOnlySpan<byte> bytes)
    {
        var n = ChildAtBytes(Root, bytes);
        return n < 0 ? null : _nodes[n].TokenId;
    }

    /// <summary>
    /// Return how many tokens and bytes need to be chopped off tokens, so that we do not limit all possible
    /// future tokenizations matching the recognizer.
    /// </summary>
    public (int Tokens, int Bytes) ChopTokens<TRec>(ref TRec r, ReadOnlySpan<uint> tokens) where TRec : IRecognizer
    {
        const int maxTokenLookback = 4;
        var suffBytesAll = DecodeRaw(tokens[Math.Max(0, tokens.Length - maxTokenLookback)..]);
        ReadOnlySpan<byte> suffBytes = suffBytesAll.AsSpan(Math.Max(0, suffBytesAll.Length - MaxTokenLen));

        var cancellable = r.CancellationEnabled();
        for (var idx = 0; idx < suffBytes.Length; idx++)
        {
            if (cancellable && r.CancellationRequested()) break;
            var suff = suffBytes[idx..];
            if (HasValidExtensions(ref r, suff))
            {
                var chopBytes = suff.Length;
                var currLen = 0;
                for (var chopIdx = 1; chopIdx <= tokens.Length; chopIdx++)
                {
                    currLen += TokenLen(tokens[^chopIdx]);
                    if (currLen >= chopBytes) return (chopIdx, currLen);
                }
                throw new InvalidOperationException("unreachable");
            }
        }
        return (0, 0);
    }

    /// <summary>Check if AddBias() would have returned any tokens.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public bool HasValidExtensions<TRec>(ref TRec r, ReadOnlySpan<byte> start) where TRec : IRecognizer
    {
        var n = ChildAtBytes(Root, start);
        if (n < 0) return false;
        return r.CancellationEnabled()
            ? HasValidExtensionsInner<TRec, True>(ref r, n)
            : HasValidExtensionsInner<TRec, False>(ref r, n);
    }

    private bool HasValidExtensionsInner<TRec, TCancel>(ref TRec r, int n)
        where TRec : IRecognizer where TCancel : struct, IBoolConst
    {
        r.TrieStarted("has_valid_extensions");
        var off = n;
        var p = off + 1;
        var endp = off + _nodes[n].SubtreeSize;
        var ok = false;
        var nextPop = 0;
        if (TCancel.Value && r.CancellationRequested())
        {
            r.TrieFinished();
            return false;
        }
        var chunkEnd = TCancel.Value ? Math.Min(SatAdd(p, TRIE_CANCELLATION_CHUNK), endp) : endp;
        var nodes = _nodes;
        while (p < endp)
        {
            while (p < chunkEnd)
            {
                r.PopBytes(nextPop);
                ref readonly var nd = ref nodes[p];
                var b = nd.Byte;
                if (r.TryPushByte(b))
                {
                    if (nd.RawTokenId != TrieNode.NO_TOKEN)
                    {
                        ok = true;
                        break;
                    }
                    nextPop = nd.SubtreeSize == 1 ? nd.NumParents : 0;
                    p++;
                }
                else
                {
                    p += nd.SubtreeSize;
                    nextPop = nd.NumParents - 1;
                }
            }
            if (ok || !TCancel.Value || p >= endp || r.CancellationRequested()) break;
            chunkEnd = Math.Min(SatAdd(p, TRIE_CANCELLATION_CHUNK), endp);
        }
        if (TCancel.Value && r.CancellationRequested()) ok = false;
        r.TrieFinished();
        return ok;
    }

    private static int SatAdd(int a, int b) => a > int.MaxValue - b ? int.MaxValue : a + b;

    public List<uint> AllPrefixes(ReadOnlySpan<byte> bytes)
    {
        var r = new List<uint>();
        var n = Root;
        foreach (var b in bytes)
        {
            var c = ChildAtByte(n, b);
            if (c < 0) break;
            n = c;
            if (_nodes[n].TokenId is { } tok) r.Add(tok);
        }
        return r;
    }

    /// <summary>
    /// Sets in <paramref name="toks"/> every token whose bytes (after <paramref name="start"/>) the recognizer
    /// accepts; all prefixes of <paramref name="start"/> are allowed too. <paramref name="toks"/> must come from
    /// <see cref="AllocTokenSet"/> (it reserves bit vocab_size for the branch-free walk).
    /// </summary>
    public void AddBias<TRec>(ref TRec r, SimpleVob toks, ReadOnlySpan<byte> start) where TRec : IRecognizer
    {
        // all prefixes of 'start' are also allowed
        if (start.Length != 0)
        {
            var fixedRec = new FixedRecognizer(start);
            AddBias(ref fixedRec, toks, []);
        }

        var n = ChildAtBytes(Root, start);
        if (n < 0) return;
        r.TrieStarted("add_bias");
        var (nextPop, nodesWalked) = r.CancellationEnabled()
            ? AddBiasInner<TRec, True>(ref r, toks, n)
            : AddBiasInner<TRec, False>(ref r, toks, n);
        if (start.Length == 0)
            // if start was non-empty, trie_finished() is supposed to clean this up
            r.PopBytes(nextPop);
        r.TrieFinished();
        r.SaveStats(nodesWalked);
        // Clean up the fake token set by AddBiasInner for nodes without token_id.
        var deflTok = (uint)VocabSize;
        toks.DisallowToken(deflTok);
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private (int NextPop, int NodesWalked) AddBiasInner<TRec, TCancel>(ref TRec r, SimpleVob toks, int n)
        where TRec : IRecognizer where TCancel : struct, IBoolConst
    {
        // Use a fake token at vocab_size to avoid branching in the hot loop (AllocTokenSet() reserves it).
        var deflTok = (uint)VocabSize;
        var off = n;
        var totalNodes = _nodes[n].SubtreeSize;
        var p = off + 1;
        var endp = off + totalNodes;
        var nodes = _nodes;
        if ((uint)endp > (uint)nodes.Length) throw new InvalidOperationException("TokTrie: corrupt subtree");
        ref var node0 = ref MemoryMarshal.GetArrayDataReference(nodes);
        var nextPop = 0;
        var numSkip = 0;
        if (TCancel.Value && r.CancellationRequested()) return (nextPop, 0);
        var chunkEnd = TCancel.Value ? Math.Min(SatAdd(p, TRIE_CANCELLATION_CHUNK), endp) : endp;
        while (p < endp)
        {
            while (p < chunkEnd)
            {
                r.PopBytes(nextPop);
                ref readonly var nd = ref Unsafe.Add(ref node0, p);
                var bits = nd.Bits;
                var bits2 = nd.Bits2;
                if (r.TryPushByte((byte)bits))
                {
                    // Avoid branching: always set a token (either real or fake at defl_tok)
                    var tok = bits >> 8;
                    if (tok == TrieNode.NO_TOKEN) tok = deflTok;
                    toks.AllowTokenUnchecked(tok);
                    nextPop = (bits2 >> TrieNode.PARENT_BITS) == 1 ? (int)((bits2 & TrieNode.PARENT_MASK) + 1) : 0;
                    p++;
                }
                else
                {
                    var subtreeSize = (int)(bits2 >> TrieNode.PARENT_BITS);
                    p += subtreeSize;
                    // it's slightly faster to count skipped nodes, than walked nodes
                    numSkip += subtreeSize - 1;
                    nextPop = (int)(bits2 & TrieNode.PARENT_MASK);
                }
            }
            if (!TCancel.Value || p >= endp || r.CancellationRequested()) break;
            chunkEnd = Math.Min(SatAdd(p, TRIE_CANCELLATION_CHUNK), endp);
        }
        return (nextPop, p - off - numSkip);
    }

    public List<byte[]> AllTokens()
    {
        var r = new List<byte[]>(VocabSize);
        for (uint idx = 0; idx < (uint)VocabSize; idx++) r.Add(Token(idx).ToArray());
        return r;
    }

    public List<(uint TokenId, byte[] Bytes)> SortedTokens()
    {
        var res = new List<(uint, byte[])>();
        var n = Root;
        var off = n;
        var p = off + 1;
        var endp = off + _nodes[n].SubtreeSize;
        var nextPop = 0;
        var bytes = new List<byte>();
        while (p < endp)
        {
            bytes.RemoveRange(bytes.Count - nextPop, nextPop);
            var nd = _nodes[p];
            bytes.Add(nd.Byte);
            if (nd.TokenId is { } t) res.Add((t, [.. bytes]));
            nextPop = nd.SubtreeSize == 1 ? nd.NumParents : 0;
            p++;
        }
        return res;
    }

    public string TrieStats()
    {
        var tokenNodes = 0;
        var n = Root;
        var p = n + 1;
        var endp = n + _nodes[n].SubtreeSize;
        while (p < endp)
        {
            if (_nodes[p].TokenId.HasValue) tokenNodes++;
            p++;
        }
        return $"{_nodes.Length} nodes, {tokenNodes} token nodes, {_tokenData.Length} token bytes, {_maxTokenLen} max len";
    }

    /// <summary>Iterates the children (node indices) of a node (Rust <c>NodeChildren</c>).</summary>
    public struct NodeChildrenEnumerator
    {
        private readonly TrieNode[] _nodes;
        private int _currentOffset;
        private readonly int _endOffset;
        private int _current;

        internal NodeChildrenEnumerator(TrieNode[] nodes, int current, int end)
        {
            _nodes = nodes;
            _currentOffset = current;
            _endOffset = end;
            _current = -1;
        }

        public readonly int Current => _current;

        public bool MoveNext()
        {
            if (_currentOffset < _endOffset)
            {
                _current = _currentOffset;
                _currentOffset += _nodes[_currentOffset].SubtreeSize;
                return true;
            }
            return false;
        }

        public readonly NodeChildrenEnumerator GetEnumerator() => this;

        public int Count()
        {
            var c = 0;
            var e = this;
            while (e.MoveNext()) c++;
            return c;
        }
    }

    /// <summary>
    /// An arena-allocated builder for the trie (Rust <c>TrieBuilder</c>); children are a linked list in a flat array.
    /// </summary>
    private sealed class TrieBuilder
    {
        private const uint NO_NODE = 0xffff_ffff;

        private struct BuilderNode
        {
            public uint TokenId;
            public byte Byte;
            public uint FirstChild;
            public uint NextSibling;
            public uint LastChild;
        }

        private BuilderNode[] _nodes;
        private int _count;
        private readonly uint[] _rootChildren = new uint[256];

        public TrieBuilder(byte rootByte, uint vocabSize)
        {
            var estimatedNodes = (int)Math.Max(1024, Math.Min((long)vocabSize * 3, int.MaxValue / 2));
            _nodes = new BuilderNode[estimatedNodes];
            Array.Fill(_rootChildren, NO_NODE);
            Push(new BuilderNode
            {
                TokenId = TrieNode.NO_TOKEN, Byte = rootByte, FirstChild = NO_NODE, NextSibling = NO_NODE,
                LastChild = NO_NODE,
            });
        }

        private void Push(BuilderNode n)
        {
            if (_count == _nodes.Length) Array.Resize(ref _nodes, _nodes.Length * 2);
            _nodes[_count++] = n;
        }

        /// <summary>Inserts a word; duplicates (same bytes, different ids) become separate sibling nodes.</summary>
        public void Insert(ReadOnlySpan<byte> word, uint tokenId)
        {
            if (word.Length == 0)
            {
                if (_nodes[0].TokenId != TrieNode.NO_TOKEN) throw new InvalidOperationException("duplicate empty token");
                _nodes[0].TokenId = tokenId;
                return;
            }

            var currNodeIdx = 0;
            for (var i = 0; i < word.Length; i++)
            {
                var b = word[i];
                var isLastByte = i == word.Length - 1;
                var foundExistingPath = false;

                // Step 1: find if this byte already exists among the current node's children.
                if (currNodeIdx == 0)
                {
                    var rootChildIdx = _rootChildren[b];
                    if (rootChildIdx != NO_NODE)
                    {
                        // If we reach the end of a word and that node already has a token id, create a duplicate
                        // sibling node at the end of the linked list instead of overwriting it.
                        if (!(isLastByte && _nodes[rootChildIdx].TokenId != TrieNode.NO_TOKEN))
                        {
                            currNodeIdx = (int)rootChildIdx;
                            foundExistingPath = true;
                        }
                    }
                }
                else
                {
                    var childIdx = _nodes[currNodeIdx].FirstChild;
                    while (childIdx != NO_NODE)
                    {
                        ref var childNode = ref _nodes[childIdx];
                        if (childNode.Byte == b)
                        {
                            if (!(isLastByte && childNode.TokenId != TrieNode.NO_TOKEN))
                            {
                                currNodeIdx = (int)childIdx;
                                foundExistingPath = true;
                                break;
                            }
                        }
                        childIdx = childNode.NextSibling;
                    }
                }

                // Step 2: if the byte doesn't exist (or is a duplicate), create a new node.
                if (!foundExistingPath)
                {
                    var newNodeIdx = (uint)_count;
                    Push(new BuilderNode
                    {
                        TokenId = TrieNode.NO_TOKEN, Byte = b, FirstChild = NO_NODE, NextSibling = NO_NODE,
                        LastChild = NO_NODE,
                    });
                    if (currNodeIdx == 0 && _rootChildren[b] == NO_NODE) _rootChildren[b] = newNodeIdx;
                    var lastChildIdx = _nodes[currNodeIdx].LastChild;
                    if (lastChildIdx == NO_NODE) _nodes[currNodeIdx].FirstChild = newNodeIdx;
                    else _nodes[lastChildIdx].NextSibling = newNodeIdx;
                    _nodes[currNodeIdx].LastChild = newNodeIdx;
                    currNodeIdx = (int)newNodeIdx;
                }
            }

            // Assign the token id to the final leaf node.
            _nodes[currNodeIdx].TokenId = tokenId;
        }

        private void SerializeNode(int nodeIdx, List<TrieNode> data, int numParents)
        {
            var node = _nodes[nodeIdx];
            var idx = data.Count;

            var numCh = 0;
            var child = node.FirstChild;
            while (child != NO_NODE)
            {
                numCh++;
                child = _nodes[child].NextSibling;
            }

            data.Add(TrieNode.New(node.Byte, node.TokenId, numParents == 0 ? 1 : numParents));

            child = node.FirstChild;
            while (child != NO_NODE)
            {
                numCh--;
                SerializeNode((int)child, data, numCh == 0 ? numParents + 1 : 1);
                child = _nodes[child].NextSibling;
            }

            var subtreeSize = data.Count - idx;
            var span = CollectionsMarshal.AsSpan(data);
            span[idx].SetSubtreeSize(subtreeSize);
        }

        public void Serialize(List<TrieNode> data, int numParents) => SerializeNode(0, data, numParents);
    }
}

/// <summary>Compile-time boolean for specializing generic walks (Rust <c>const CANCELLABLE: bool</c>).</summary>
public interface IBoolConst
{
    static abstract bool Value { get; }
}

public struct True : IBoolConst
{
    public static bool Value => true;
}

public struct False : IBoolConst
{
    public static bool Value => false;
}
