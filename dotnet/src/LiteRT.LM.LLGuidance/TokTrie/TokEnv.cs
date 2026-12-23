// Port of toktrie-1.9.1/src/tokenv.rs (TokenizerEnv, TokEnvWithTrie, ApproximateTokEnv, parse_numeric_token).

using System.Text;

namespace LiteRT.LM.LLGuidance.TokTrie;

/// <summary>
/// Abstraction over tokenizer implementations (Rust trait <c>TokenizerEnv</c>; <c>TokEnv</c> =
/// <c>Arc&lt;dyn TokenizerEnv&gt;</c> is simply a reference to an implementation).
/// </summary>
public interface ITokenizerEnv
{
    /// <summary>Associated trie.</summary>
    TokTrie TokTrie { get; }

    /// <summary>Tokenize a byte sequence; may or may not interpret &lt;|special_tokens|&gt; as special.</summary>
    List<uint> TokenizeBytes(ReadOnlySpan<byte> s);

    /// <summary>Tokenize a byte slice, interpreting &lt;|special_tokens|&gt; as special. (Rust default: tokenize_bytes.)</summary>
    List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s);

    /// <summary>End of sentence token. (Rust default: tok_trie().eos_token().)</summary>
    uint EosToken { get; }

    /// <summary>True if this tokenizer always returns canonical tokenizations. (Rust default: true.)</summary>
    bool TokenizeIsCanonical { get; }
}

/// <summary>The provided (non-overridable) methods of <c>TokenizerEnv</c>.</summary>
public static class TokenizerEnvExt
{
    /// <summary>
    /// Tokenize a byte sequence, interpreting text starting with SPECIAL_TOKEN_MARKER as special tokens. Returns the
    /// tokens and the number of tokens that should never be re-tokenized (they were given with the marker).
    /// </summary>
    public static (List<uint> Tokens, int NumFixedTokens) TokenizeBytesMarker(this ITokenizerEnv env, ReadOnlySpan<byte> s)
    {
        var idx = 0;
        const byte ff = TokTrie.SPECIAL_TOKEN_MARKER;
        var result = new List<uint>();
        var trie = env.TokTrie;
        var numFixedTokens = 0;
        while (idx < s.Length)
        {
            var pos = s[idx..].IndexOf(ff);
            var normalLen = pos < 0 ? s.Length - idx : pos;
            if (normalLen != 0)
            {
                var newTokens = env.TokenizeBytes(s.Slice(idx, normalLen));
                for (var i = 0; i < newTokens.Count; i++)
                    if (trie.IsSpecialToken(newTokens[i])) numFixedTokens = result.Count + i + 1;
                result.AddRange(newTokens);
                idx += normalLen;
            }
            idx++; // skip ff
            if (idx + 2 < s.Length && s[idx] == (byte)'<')
            {
                // tokenize \xff<foobar> as special token <foobar>
                var specLen = s[idx..Math.Min(s.Length, idx + 100)].IndexOf((byte)'>');
                if (specLen >= 0)
                {
                    specLen++;
                    var specToken = s.Slice(idx - 1, specLen + 1);
                    if (trie.TokenIdAtBytes(specToken) is { } id)
                    {
                        result.Add(id);
                        numFixedTokens = result.Count;
                        idx += specLen;
                    }
                }
            }
            else if (idx < s.Length)
            {
                // tokenize \xff[1234] as token 1234
                if (TokEnv.ParseNumericToken(s[idx..]) is { } p && p.TokenId < (uint)trie.VocabSize)
                {
                    result.Add(p.TokenId);
                    numFixedTokens = result.Count;
                    idx += p.NumBytes;
                }
            }
        }
        return (result, numFixedTokens);
    }

    /// <summary>Tokenize a string coming from the user.</summary>
    public static List<uint> Tokenize(this ITokenizerEnv env, string s) => env.TokenizeBytes(Encoding.UTF8.GetBytes(s));

    /// <summary>Tokenize a string, interpreting &lt;|special_tokens|&gt; as special.</summary>
    public static List<uint> TokenizeSpecial(this ITokenizerEnv env, string s) =>
        env.TokenizeBytesSpecial(Encoding.UTF8.GetBytes(s));
}

public static class TokEnv
{
    /// <summary>
    /// Parse a special token of the form \xFF [ 1 2 3 4 ] (the initial \xFF is not included in the input).
    /// Returns the number of bytes consumed and the token id.
    /// </summary>
    public static (int NumBytes, uint TokenId)? ParseNumericToken(ReadOnlySpan<byte> s)
    {
        var specLen = s[..Math.Min(s.Length, 20)].IndexOf((byte)']');
        if (specLen >= 0)
        {
            if (s[0] != (byte)'[') return null;
            var inner = s[1..specLen];
            if (Bytes.IsValidUtf8(inner) && TryParseRustU32(inner, out var id)) return (specLen + 1, id);
        }
        return null;
    }

    // Rust `str::parse::<u32>`: optional leading '+', then one or more ASCII digits, no overflow.
    private static bool TryParseRustU32(ReadOnlySpan<byte> s, out uint value)
    {
        value = 0;
        if (s.Length > 0 && s[0] == (byte)'+') s = s[1..];
        if (s.Length == 0) return false;
        ulong v = 0;
        foreach (var c in s)
        {
            if (c < (byte)'0' || c > (byte)'9') return false;
            v = v * 10 + (ulong)(c - '0');
            if (v > uint.MaxValue) return false;
        }
        value = (uint)v;
        return true;
    }
}

/// <summary>Port of <c>TokEnvWithTrie</c>: a base tokenizer with a replaced trie.</summary>
public sealed class TokEnvWithTrie(ITokenizerEnv baseEnv, TokTrie tokTrie) : ITokenizerEnv
{
    public TokTrie TokTrie { get; } = tokTrie;
    public List<uint> TokenizeBytes(ReadOnlySpan<byte> s) => baseEnv.TokenizeBytes(s);
    public List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s) => TokenizeBytes(s);
    public uint EosToken => TokTrie.EosToken;
    public bool TokenizeIsCanonical => true;
}

/// <summary>Port of <c>ApproximateTokEnv</c>: greedy tokenization over the trie.</summary>
public sealed class ApproximateTokEnv : ITokenizerEnv
{
    private bool _canonical;

    public ApproximateTokEnv(TokTrie trie)
    {
        TokTrie = trie;
        _canonical = false;
    }

    public TokTrie TokTrie { get; }

    /// <summary>A byte-level tokenizer (tokens 0..255) plus a few special tokens; mostly used for testing.</summary>
    public static ApproximateTokEnv SingleByte()
    {
        var words = new List<byte[]>();
        for (var x = 0; x <= 255; x++) words.Add([(byte)x]);
        // add some special tokens to play with
        foreach (var name in new[] { "<|tool|>", "<|/tool|>", "<|user|>", "<|system|>", "<|assistant|>", "<|end|>" })
            words.Add([0xFF, .. Encoding.UTF8.GetBytes(name)]);
        var info = new TokRxInfo((uint)words.Count, (uint)words.Count - 1);
        return new ApproximateTokEnv(TokTrie.From(info, words)) { _canonical = true };
    }

    public static ITokenizerEnv SingleByteEnv() => SingleByte();

    public List<uint> TokenizeBytes(ReadOnlySpan<byte> s) => TokTrie.GreedyTokenize(s);

    public List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s) => TokenizeBytes(s);

    public uint EosToken => TokTrie.EosToken;

    public bool TokenizeIsCanonical => _canonical;
}
