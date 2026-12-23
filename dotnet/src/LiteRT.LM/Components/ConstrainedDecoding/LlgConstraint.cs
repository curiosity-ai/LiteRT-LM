// Port of runtime/components/constrained_decoding/llg_constraint.{h,cc} and llg_constraint_provider.{h,cc}
// (LlgConstraintProvider::Create, CreateConstraint and CreateLlgToolCallConstraintProvider), over the pure C# port of
// llguidance 1.9.1 (LiteRT.LM.LLGuidance) instead of the Rust library's C API.
//
// Port notes:
// - LlgConstraintOwner's deep copies are LiteRT.LM.LLGuidance.LlgConstraint.Clone(); nothing needs freeing.
// - The mask is copied from llguidance's u32 words into a 64-bit-word buffer owned by the state, reused by every
//   ComputeMask of that state (a mask stays valid until the next ComputeMask of the same state).
// - Tokenizer::GetTokens() returns std::strings, which can hold any bytes; the port's tokenizers return .NET strings, so
//   the provider takes the vocabulary's bytes from ITokenBytesVocabulary when the tokenizer implements it (tests with
//   invalid UTF-8 pieces), else the UTF-8 encoding of GetTokens().
using System.Text;
using LiteRT.LM.LLGuidance;
using LlgHandle = LiteRT.LM.LLGuidance.LlgConstraint;

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>A vocabulary given as raw bytes (upstream's Tokenizer::GetTokens() strings may hold invalid UTF-8).</summary>
public interface ITokenBytesVocabulary
{
    /// <summary>The bytes of each vocabulary entry, as Tokenizer::GetTokens() returns them.</summary>
    IReadOnlyList<byte[]> GetTokenBytes();
}

/// <summary>LlgBitmap: a bitmap over a copy of the allowed tokens.</summary>
public sealed class LlgBitmap(bool[] mask) : IBitmap
{
    public bool Get(int index) => mask[index];
}

/// <summary>LlgConstraint: a decoding constraint based on LLGuidance. Once the constraint has ended, only the EOS tokens
/// are allowed.</summary>
public sealed class LlgConstraint : IConstraint
{
    /// <summary>LlgState: owns a deep clone of the llguidance constraint.</summary>
    public sealed class LlgState
    {
        internal LlgState(LlgHandle llgConstraint) => Llg = llgConstraint;

        internal LlgHandle Llg { get; }

        /// <summary>Whether llg_compute_mask() has run since the last commit. llguidance requires compute_mask() before
        /// commit_token(), and the C API does not expose this, so it is mirrored here.</summary>
        internal bool MaskComputed { get; set; }

        /// <summary>The mask buffer (64-bit words) reused by this state's masks.</summary>
        internal ulong[]? MaskWords;

        /// <summary>The copy constructor: a deep clone of the llguidance constraint (LlgConstraintOwner's copy).</summary>
        internal LlgState Copy() => new(Llg.Clone());
    }

    private readonly LlgHandle _llgConstraint;
    private readonly int _vocabSize;
    private readonly int[] _eosTokenIds;
    private readonly BitmapLogitMask _stoppedMask;
    private readonly BitmapLogitMask _allAllowedMask;

    /// <summary>LlgConstraint takes ownership of <paramref name="llgConstraint"/>.</summary>
    public LlgConstraint(LlgHandle llgConstraint, int vocabSize, IReadOnlyList<int> eosTokenIds)
    {
        _llgConstraint = llgConstraint;
        _vocabSize = vocabSize;
        _eosTokenIds = [.. eosTokenIds];
        // StoppedMask / CreateAllAllowed are immutable, so one instance each serves every state.
        _stoppedMask = BitmapLogitMask.CreateFromAllowedTokens(vocabSize, _eosTokenIds);
        _allAllowedMask = BitmapLogitMask.CreateAllAllowed(vocabSize);
    }

    public int VocabularySize => _vocabSize;

    /// <summary>The EOS tokens, the only tokens a stopped constraint allows.</summary>
    public IReadOnlyList<int> EosTokenIds => _eosTokenIds;

    public object Start() => new LlgState(_llgConstraint.Clone());

    public bool IsEnded(object state) => ((LlgState)state).Llg.IsStopped;

    /// <summary>CheckNoError: llguidance reports a constraint in an error state as stopped, so this must be checked
    /// before IsStopped to avoid treating errors as a normal end.</summary>
    private static void CheckNoError(LlgHandle llg)
    {
        if (llg.Error is { } error) throw LiteRtLmException.Internal($"Constraint is in an error state: {error}");
    }

    /// <summary>CommitToken: commits <paramref name="token"/> to <paramref name="state"/>, computing the mask first if
    /// needed.</summary>
    private static void CommitToken(LlgState state, int token)
    {
        var llg = state.Llg;
        if (!state.MaskComputed && !llg.IsStopped)
        {
            if (!llg.ComputeMask(out _)) throw LiteRtLmException.Internal($"Failed to compute mask: {llg.Error}");
        }
        if (!llg.CommitToken(unchecked((uint)token), out _)) throw LiteRtLmException.Internal($"Failed to commit token: {llg.Error}");
        state.MaskComputed = false;
    }

    public object ComputeNext(object state, int token)
    {
        var nextState = ((LlgState)state).Copy();
        CommitToken(nextState, token);
        return nextState;
    }

    public LogitMask? ComputeMask(object state)
    {
        var llgState = (LlgState)state;
        var llg = llgState.Llg;
        CheckNoError(llg);
        if (llg.IsStopped)
        {
            llgState.MaskComputed = true;
            return _stoppedMask;
        }
        if (!llg.ComputeMask(out var maskRes)) throw LiteRtLmException.Internal($"Failed to compute mask: {llg.Error}");
        llgState.MaskComputed = true;
        if (maskRes.SampleMask is not { } sampleMask) return maskRes.IsStop ? _stoppedMask : _allAllowedMask;
        int numWords = (_vocabSize + 63) / 64;
        var words = llgState.MaskWords ??= new ulong[numWords];
        CopyMaskWords(sampleMask.AsSlice(), words, _vocabSize);
        return new BitmapLogitMask(_vocabSize, words);
    }

    /// <summary>Packs llguidance's u32 mask words (bit i of word i / 32 = token i) into 64-bit words; tokens past the
    /// sample mask are disallowed.</summary>
    private static void CopyMaskWords(ReadOnlySpan<uint> src, Span<ulong> dst, int vocabSize)
    {
        int numU32 = (vocabSize + 31) / 32;
        if (src.Length > numU32) src = src[..numU32];
        int pairs = src.Length / 2;
        for (int w = 0; w < pairs; w++) dst[w] = src[2 * w] | ((ulong)src[2 * w + 1] << 32);
        int next = pairs;
        if ((src.Length & 1) != 0) dst[next++] = src[^1];
        dst[next..].Clear();
    }

    /// <summary>ComputeBitmap (deprecated upstream): the allowed tokens as a bitmap.</summary>
    public IBitmap? ComputeBitmap(object state)
    {
        var llgState = (LlgState)state;
        var llg = llgState.Llg;
        CheckNoError(llg);
        if (llg.IsStopped)
        {
            llgState.MaskComputed = true;
            return new LlgBitmap(SampleMaskToVector(null, _vocabSize, true, _eosTokenIds));
        }
        if (!llg.ComputeMask(out var maskRes)) throw LiteRtLmException.Internal($"Failed to compute mask: {llg.Error}");
        llgState.MaskComputed = true;
        return new LlgBitmap(SampleMaskToVector(maskRes.SampleMask?.AsSlice().ToArray(), _vocabSize, maskRes.IsStop, _eosTokenIds));
    }

    /// <summary>SampleMaskToVector.</summary>
    private static bool[] SampleMaskToVector(uint[]? sampleMask, int vocabSize, bool isStop, int[] eosTokenIds)
    {
        var maskVector = new bool[vocabSize];
        if (sampleMask is null)
        {
            if (isStop)
            {
                // If stopped, only allow EOS.
                foreach (int eos in eosTokenIds)
                    if (eos >= 0 && eos < vocabSize) maskVector[eos] = true;
            }
            else
            {
                // If not stopped but mask is null, no constraints are active (unconstrained): all tokens are allowed.
                Array.Fill(maskVector, true);
            }
            return maskVector;
        }
        for (int i = 0; i < vocabSize; i++) maskVector[i] = (sampleMask[i / 32] & (1u << (i % 32))) != 0;
        return maskVector;
    }
}

/// <summary>LlgConstraintProvider: creates LLGuidance constraints over a tokenizer's vocabulary.</summary>
public sealed class LlgConstraintProvider : IConstraintProvider
{
    /// <summary>SentencePiece stores a space as U+2581 ("▁").</summary>
    private const string SentencePieceSpace = "\u2581";

    private readonly int _vocabSize;
    private readonly LlgTokenizer _llgTokenizer;
    private readonly LlGuidanceConfig _llgConfig;

    private LlgConstraintProvider(int vocabSize, LlgTokenizer llgTokenizer, LlGuidanceConfig llgConfig)
    {
        _vocabSize = vocabSize;
        _llgTokenizer = llgTokenizer;
        _llgConfig = llgConfig;
    }

    /// <summary>Test hook (per async flow): treat every vocabulary as SentencePiece-style, like the litert-lm-api 0.21.0
    /// wheel the engine goldens come from, which predates the GPT-2 byte-level BPE decoding (issue #3510) of this
    /// source.</summary>
    internal static readonly AsyncLocal<bool> EmulateWithoutByteLevelBpe = new();

    /// <summary>The llguidance tokenizer the constraints use.</summary>
    public LlgTokenizer LlgTokenizer => _llgTokenizer;

    /// <summary>ByteLevelCodepointToByte: the raw byte of a GPT-2 byte-level BPE code point, or -1 outside the
    /// 256-character GPT-2 byte alphabet (OpenAI's bytes_to_unicode, HuggingFace's ByteLevel decoder).</summary>
    private static int ByteLevelCodepointToByte(uint codepoint)
    {
        if ((codepoint >= 0x21 && codepoint <= 0x7E) || (codepoint >= 0xA1 && codepoint <= 0xAC) || (codepoint >= 0xAE && codepoint <= 0xFF))
            return (int)codepoint;
        if (codepoint >= 0x0100 && codepoint <= 0x0120) return (int)(codepoint - 0x0100);
        if (codepoint >= 0x0121 && codepoint <= 0x0142) return (int)(codepoint - 0x0121 + 0x7F);
        if (codepoint == 0x0143) return 0xAD;
        return -1;
    }

    /// <summary>DecodeByteLevelToken: the raw bytes of a GPT-2 byte-level BPE vocabulary entry. Like HuggingFace's
    /// ByteLevel::decode_chain, a token with a code point outside the GPT-2 byte alphabet (or invalid UTF-8) is returned
    /// unchanged.</summary>
    internal static byte[] DecodeByteLevelToken(byte[] token)
    {
        var decoded = new byte[token.Length];
        int n = 0;
        int i = 0;
        while (i < token.Length)
        {
            byte first = token[i];
            uint codepoint;
            if (first < 0x80)
            {
                codepoint = first;
                i++;
            }
            else if (first >= 0xC2 && first <= 0xC5 && i + 1 < token.Length)
            {
                // Every non-ASCII code point in the GPT-2 byte alphabet lies in [U+00A1, U+0143], which is always a
                // 2-byte UTF-8 sequence starting with 0xC2..0xC5.
                byte second = token[i + 1];
                if ((second & 0xC0) != 0x80) return token;
                codepoint = ((uint)(first & 0x1F) << 6) | (uint)(second & 0x3F);
                i += 2;
            }
            else return token;
            int b = ByteLevelCodepointToByte(codepoint);
            if (b < 0) return token;
            decoded[n++] = (byte)b;
        }
        return decoded.AsSpan(0, n).ToArray();
    }

    /// <summary>DecodeSentencePieceToken: a byte-fallback piece "&lt;0xXX&gt;" is the byte 0xXX, and "▁" is a space (like
    /// LLGuidance's own tokenizer.json loader). Not for special tokens, which keep their name.</summary>
    internal static byte[] DecodeSentencePieceToken(byte[] token)
    {
        if (token.Length == 6 && token[0] == '<' && token[1] == '0' && token[2] == 'x' && token[5] == '>' && IsHex(token[3]) && IsHex(token[4]))
            return [(byte)(HexValue(token[3]) * 16 + HexValue(token[4]))];
        ReadOnlySpan<byte> space = "\u2581"u8;
        if (token.AsSpan().IndexOf(space) < 0) return token;
        var result = new List<byte>(token.Length);
        int i = 0;
        while (i < token.Length)
        {
            if (token.AsSpan(i).StartsWith(space))
            {
                result.Add((byte)' ');
                i += space.Length;
            }
            else result.Add(token[i++]);
        }
        return [.. result];

        static bool IsHex(byte c) => c is >= (byte)'0' and <= (byte)'9' or >= (byte)'a' and <= (byte)'f' or >= (byte)'A' and <= (byte)'F';
        static int HexValue(byte c) => c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10;
    }

    private readonly record struct TokenizationProbe(string Text, int[] TokenIds);

    private static int[]? TryTextToTokenIds(Tokenizer.Tokenizer tokenizer, string text)
    {
        try
        {
            return tokenizer.TextToTokenIds(text);
        }
        catch (Exception e) when (e is LiteRtLmException or ArgumentException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>RunTokenizationProbes: encodes representative ASCII probes once, to detect GPT-2 byte-level BPE
    /// vocabularies and to verify that the tokenizer round-trips text verbatim. Probes the tokenizer can't encode are
    /// omitted.</summary>
    private static List<TokenizationProbe> RunTokenizationProbes(Tokenizer.Tokenizer tokenizer)
    {
        var results = new List<TokenizationProbe>();
        foreach (string probe in (ReadOnlySpan<string>)["a", "1", "a b", "x y", "a  b", " a", "\n"])
        {
            var ids = TryTextToTokenIds(tokenizer, probe);
            if (ids is null || ids.Length == 0) continue;
            results.Add(new TokenizationProbe(probe, ids));
        }
        return results;
    }

    /// <summary>IsByteLevelBpe: whether the probed tokenizations use GPT-2 byte-level BPE encoding (spaces as "Ġ"
    /// U+0120, newlines as "Ċ" U+010A).</summary>
    private static bool IsByteLevelBpe(List<TokenizationProbe> probes, IReadOnlyList<byte[]> rawTokens)
    {
        foreach (var probe in probes)
        {
            var raw = new List<byte>();
            var byteLevel = new List<byte>();
            bool inRange = true;
            foreach (int id in probe.TokenIds)
            {
                if (id < 0 || id >= rawTokens.Count)
                {
                    inRange = false;
                    break;
                }
                raw.AddRange(rawTokens[id]);
                byteLevel.AddRange(DecodeByteLevelToken(rawTokens[id]));
            }
            if (!inRange || raw.SequenceEqual(byteLevel)) continue;
            byte[] text = Encoding.UTF8.GetBytes(probe.Text);
            if (byteLevel.SequenceEqual(text) || (!probe.Text.StartsWith(' ') && byteLevel.SequenceEqual(Encoding.UTF8.GetBytes(" " + probe.Text))))
                return true;
        }
        return false;
    }

    /// <summary>TokenizesVerbatim: whether the probed tokenizations decode to their exact input text, which LLGuidance
    /// assumes when it forces tokens (SentencePiece's add_dummy_prefix, ByteLevel's add_prefix_space,
    /// remove_extra_whitespaces or NFKC normalization break it). <paramref name="tokenBytes"/> are the tokens' bytes as
    /// LLGuidance stores them (special tokens start with 0xFF).</summary>
    private static bool TokenizesVerbatim(List<TokenizationProbe> probes, IReadOnlyList<byte[]> tokenBytes)
    {
        foreach (var probe in probes)
        {
            var decoded = new List<byte>();
            foreach (int id in probe.TokenIds)
            {
                if (id < 0 || id >= tokenBytes.Count) return false;
                decoded.AddRange(tokenBytes[id]);
            }
            if (!decoded.SequenceEqual(Encoding.UTF8.GetBytes(probe.Text))) return false;
        }
        return true;
    }

    private static IReadOnlyList<byte[]> GetTokenBytes(Tokenizer.Tokenizer tokenizer) =>
        tokenizer is ITokenBytesVocabulary bytes ? bytes.GetTokenBytes() : [.. tokenizer.GetTokens().Select(Encoding.UTF8.GetBytes)];

    /// <summary>LlgConstraintProvider::Create: a provider that uses <paramref name="llgConfig"/> as it is. For the tool
    /// call constraints of a model data processor, use <see cref="CreateLlgToolCallConstraintProvider"/>.</summary>
    public static LlgConstraintProvider Create(Tokenizer.Tokenizer tokenizer, LlGuidanceConfig llgConfig)
    {
        if (llgConfig.EosIds.Count == 0) throw LiteRtLmException.InvalidArgument("LlGuidanceConfig::eos_ids must not be empty.");
        var rawTokens = GetTokenBytes(tokenizer);
        var specialBytes = new HashSet<byte[]>(llgConfig.SpecialTokens.Select(Encoding.UTF8.GetBytes), ByteArrayComparer.Instance);
        var isSpecial = new bool[rawTokens.Count];
        for (int i = 0; i < rawTokens.Count; i++) isSpecial[i] = specialBytes.Contains(rawTokens[i]);
        // EOS tokens are special too, so that the constraint can't match them as text. Otherwise text could contain an
        // EOS token, which ends generation before the constraint allows the output to end.
        foreach (uint eosId in llgConfig.EosIds)
        {
            if (eosId >= rawTokens.Count)
                throw LiteRtLmException.InvalidArgument($"EOS token ID {eosId} is out of range for a {rawTokens.Count}-token vocabulary.");
            isSpecial[eosId] = true;
        }

        var probes = RunTokenizationProbes(tokenizer);
        bool isByteLevelBpe = !EmulateWithoutByteLevelBpe.Value && IsByteLevelBpe(probes, rawTokens);

        // The bytes LLGuidance stores for each token.
        var tokens = new byte[rawTokens.Count][];
        for (int i = 0; i < rawTokens.Count; i++)
        {
            if (isSpecial[i])
            {
                // Special tokens need to be prefixed with 0xFF (llguidance's special_tokens.md).
                var t = new byte[rawTokens[i].Length + 1];
                t[0] = 0xFF;
                rawTokens[i].CopyTo(t, 1);
                tokens[i] = t;
            }
            else tokens[i] = isByteLevelBpe ? DecodeByteLevelToken(rawTokens[i]) : DecodeSentencePieceToken(rawTokens[i]);
        }

        // Tokenizer::TextToTokenIds() expects UTF-8 (SentencePiece replaces invalid bytes with U+FFFD), so LLGuidance
        // tokenizes invalid UTF-8 itself, using the byte tokens.
        LlgTokenizeFn? tokenizeFn = bytes =>
        {
            var ids = TryTextToTokenIds(tokenizer, Encoding.UTF8.GetString(bytes));
            return ids is null ? [] : Array.ConvertAll(ids, id => unchecked((uint)id));
        };
        bool tokenizeAssumesString = true;
        bool useApproximateGreedyTokenizeFn = false;
        // Without a tokenize_fn, LLGuidance doesn't force tokens. The masks still allow exactly the tokens that match
        // the constraint.
        if (!TokenizesVerbatim(probes, tokens))
        {
            Console.Error.WriteLine("WARNING: The tokenizer changes the text it encodes (e.g. adds a leading space), so constrained decoding " +
                "won't force canonical tokens.");
            tokenizeFn = null;
            tokenizeAssumesString = false;
            useApproximateGreedyTokenizeFn = true;
        }

        LlgTokenizer llgTokenizer;
        try
        {
            llgTokenizer = LLGuidance.LlgTokenizer.Create(new LlgTokenizerInit
            {
                VocabSize = (uint)tokens.Length,
                TokEos = llgConfig.EosIds[0],
                TokenBytes = tokens,
                TokenizeAssumesString = tokenizeAssumesString,
                TokenizeFn = tokenizeFn,
                UseApproximateGreedyTokenizeFn = useApproximateGreedyTokenizeFn,
                // llguidance takes the first EOS token separately from the others.
                TokEosExtra = llgConfig.EosIds.Count > 1 ? llgConfig.EosIds.Skip(1).ToArray() : null,
            });
        }
        catch (LLGuidanceException e)
        {
            // Port note: upstream reports llg_new_tokenizer_v2's error through a 128-byte buffer (truncated).
            throw LiteRtLmException.Internal(e.Message);
        }
        return new LlgConstraintProvider(tokens.Length, llgTokenizer, llgConfig.Clone());
    }

    /// <summary>CreateLlgConstraint.</summary>
    private static LlgHandle CreateLlgConstraint(LlgConstraintInit init, string constraintString, LlgConstraintType constraintType) =>
        constraintType switch
        {
            LlgConstraintType.Regex => LlgHandle.NewRegex(init, constraintString),
            LlgConstraintType.JsonSchema => LlgHandle.NewJson(init, constraintString),
            LlgConstraintType.Lark => LlgHandle.NewLark(init, constraintString),
            _ => LlgHandle.New(init, constraintString),
        };

    public IConstraint CreateConstraint(ConstraintArg constraintArg)
    {
        if (constraintArg is not LlGuidanceConstraintArg llgArg)
            throw LiteRtLmException.InvalidArgument("LlgConstraintProvider only supports LlGuidanceConstraintArg.");
        // llg_constraint_init_set_defaults.
        var init = new LlgConstraintInit(_llgTokenizer);
        var llgConstraint = CreateLlgConstraint(init, llgArg.ConstraintString, llgArg.ConstraintType);
        if (llgConstraint.Error is { } error) throw LiteRtLmException.Internal($"Failed to create LLGuidance constraint: {error}");
        return new LlgConstraint(llgConstraint, _vocabSize, [.. _llgConfig.EosIds.Select(id => (int)id)]);
    }

    /// <summary>CreateLlgToolCallConstraintProvider: the provider for the tool call constraints of a model. The response
    /// ends with one of the model's EOS tokens: the single-token sequences in <paramref name="stopTokenIds"/>, or
    /// <paramref name="fallbackEosToken"/> if there are none. <paramref name="specialTokens"/> are the control tokens
    /// that the tool call grammars contain (e.g. the code fences around a call), which the constraints match as single
    /// tokens. Throws if <paramref name="tokenizer"/> is null or the provider can't be created, so that a model never
    /// decodes without the constraints it was asked to use.</summary>
    public static LlgConstraintProvider CreateLlgToolCallConstraintProvider(Tokenizer.Tokenizer? tokenizer, IEnumerable<IReadOnlyList<int>> stopTokenIds,
        string fallbackEosToken, IEnumerable<string> specialTokens)
    {
        if (tokenizer is null) throw LiteRtLmException.InvalidArgument("Tokenizer must not be null when constrained decoding is enabled.");
        var llgConfig = new LlGuidanceConfig();
        llgConfig.AddStopTokensAsEosIds(stopTokenIds);
        if (llgConfig.EosIds.Count == 0)
        {
            int eosId;
            try
            {
                eosId = tokenizer.TokenToId(fallbackEosToken);
            }
            catch (LiteRtLmException)
            {
                eosId = -1;
            }
            if (eosId >= 0) llgConfig.EosIds.Add((uint)eosId);
        }
        llgConfig.SpecialTokens = [.. specialTokens];
        try
        {
            return Create(tokenizer, llgConfig);
        }
        catch (LiteRtLmException e)
        {
            throw new LiteRtLmException(e.Code, $"Failed to create the LLGuidance tool call constraint provider: {e.Message}");
        }
    }

    private sealed class ByteArrayComparer : IEqualityComparer<byte[]>
    {
        public static readonly ByteArrayComparer Instance = new();

        public bool Equals(byte[]? x, byte[]? y) => x.AsSpan().SequenceEqual(y);

        public int GetHashCode(byte[] obj)
        {
            var h = new HashCode();
            h.AddBytes(obj);
            return h.ToHashCode();
        }
    }
}
