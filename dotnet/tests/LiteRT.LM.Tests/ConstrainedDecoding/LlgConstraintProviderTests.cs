// Port of runtime/components/constrained_decoding/llg_constraint_provider_test.cc.
using System.Text;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;
using static LiteRT.LM.Tests.ConstrainedDecoding.ConstraintTestUtil;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class LlgConstraintProviderTests
{
    private static FakeTokenizer Tokenizer(params string[] tokens) => new(tokens, _ => []);

    [Fact]
    public void CreateSuccess() => LlgConstraintProvider.Create(Tokenizer("<pad>", "<eos>", "a", "b"), new LlGuidanceConfig { EosIds = [1] });

    [Fact]
    public void CreateFailsWithoutEosId()
    {
        var e = Assert.Throws<LiteRtLmException>(() => LlgConstraintProvider.Create(Tokenizer(), new LlGuidanceConfig()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void CreateConstraintSuccess()
    {
        var provider = LlgConstraintProvider.Create(Tokenizer("<pad>", "<eos>", "a", "b"), new LlGuidanceConfig { EosIds = [1] });
        provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "a+"));
    }

    [Fact]
    public void CreateFailsWithOutOfRangeEosId()
    {
        var e = Assert.Throws<LiteRtLmException>(() =>
            LlgConstraintProvider.Create(Tokenizer("<pad>", "<eos>", "a", "b"), new LlGuidanceConfig { EosIds = [1, 4] }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void CreateToolCallProviderUsesStopTokensAsEos()
    {
        var tokenizer = new FakeTokenizer(["<pad>", "</s>", "a", "b"], _ => [], _ => 1);
        LlgConstraintProvider.CreateLlgToolCallConstraintProvider(tokenizer, [[1]], "</s>", []);
        Assert.Equal(0, tokenizer.TokenToIdCalls);
    }

    [Fact]
    public void CreateToolCallProviderFallsBackToEosToken()
    {
        // Only single-token stop sequences can be EOS tokens.
        var tokenizer = new FakeTokenizer(["<pad>", "</s>", "a", "b"], _ => [], t => t == "</s>" ? 1 : throw LiteRtLmException.NotFound(t));
        LlgConstraintProvider.CreateLlgToolCallConstraintProvider(tokenizer, [[2, 3]], "</s>", []);
        Assert.Equal(1, tokenizer.TokenToIdCalls);
    }

    [Fact]
    public void CreateToolCallProviderFailsWithoutEosToken()
    {
        var tokenizer = new FakeTokenizer(Array.Empty<string>(), _ => []);
        var e = Assert.Throws<LiteRtLmException>(() => LlgConstraintProvider.CreateLlgToolCallConstraintProvider(tokenizer, [], "</s>", []));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("tool call constraint provider", e.Message);
    }

    [Fact]
    public void CreateToolCallProviderFailsWithOutOfRangeStopToken()
    {
        var e = Assert.Throws<LiteRtLmException>(() =>
            LlgConstraintProvider.CreateLlgToolCallConstraintProvider(Tokenizer("<pad>", "</s>", "a", "b"), [[4]], "</s>", []));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("out of range", e.Message);
    }

    [Fact]
    public void CreateToolCallProviderFailsWithoutTokenizer()
    {
        var e = Assert.Throws<LiteRtLmException>(() => LlgConstraintProvider.CreateLlgToolCallConstraintProvider(null, [[1]], "</s>", []));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void AddStopTokensAsEosIdsTest_AddsSingleTokenStopSequencesOnce()
    {
        var config = new LlGuidanceConfig();
        config.AddStopTokensAsEosIds([[106], [1, 2], [50], [106], [-1], [1]]);
        Assert.Equal([106u, 50u, 1u], config.EosIds);
    }

    [Fact]
    public void AddStopTokensAsEosIdsTest_KeepsConfiguredEosIdsFirst()
    {
        var config = new LlGuidanceConfig { EosIds = [1] };
        config.AddStopTokensAsEosIds([[1], [106], [50]]);
        Assert.Equal([1u, 106u, 50u], config.EosIds);
    }

    /// <summary>ExpectConstraintAccepts: each token must be allowed by the mask before it, and eos_id at the end.</summary>
    internal static void ExpectConstraintAccepts(IConstraint constraint, IReadOnlyList<int> tokens, int eosId)
    {
        var state = constraint.Start();
        for (int i = 0; i < tokens.Count; i++)
        {
            Assert.True(IsAllowed(constraint.ComputeMask(state), tokens[i]), $"token {tokens[i]} at step {i}");
            state = constraint.ComputeNext(state, tokens[i]);
        }
        Assert.True(IsAllowed(constraint.ComputeMask(state), eosId));
    }

    // A SentencePiece vocabulary stores a space as "▁" (U+2581) and a byte without a piece of its own as "<0xXX>".
    private const string SentencePieceSpace = "\u2581";
    private const int kPad = 0, kEos = 1, kA = 2, kB = 3, kSpace = 4, kSpaceB = 5, kNewlineByte = 6, kSpaceByte = 7, kMalformedHex = 8;

    private static string[] SentencePieceVocab() =>
        ["<pad>", "<eos>", "a", "b", SentencePieceSpace, SentencePieceSpace + "b", "<0x0A>", "<0x20>", "<0xZZ>"];

    /// <summary>Tokenizes like SentencePiece: spaces become "▁", the longest matching text piece wins, and '\n' (which
    /// has no text piece) becomes its byte piece.</summary>
    private static int[] SentencePieceEncode(string text)
    {
        var vocab = SentencePieceVocab();
        string rest = text.Replace(" ", SentencePieceSpace, StringComparison.Ordinal);
        var ids = new List<int>();
        while (rest.Length > 0)
        {
            int bestId = -1;
            foreach (int id in new[] { kA, kB, kSpace, kSpaceB, kMalformedHex })
                if (rest.StartsWith(vocab[id], StringComparison.Ordinal) && (bestId < 0 || vocab[id].Length > vocab[bestId].Length)) bestId = id;
            if (bestId >= 0)
            {
                ids.Add(bestId);
                rest = rest[vocab[bestId].Length..];
            }
            else if (rest[0] == '\n')
            {
                ids.Add(kNewlineByte);
                rest = rest[1..];
            }
            else throw LiteRtLmException.InvalidArgument($"Can't encode: {rest}");
        }
        return [.. ids];
    }

    private static FakeTokenizer SentencePieceTokenizer() => new(SentencePieceVocab(), SentencePieceEncode);

    private static IConstraint CreateRegexConstraint(Tokenizer.Tokenizer tokenizer, string regex, int eos) =>
        LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [(uint)eos] })
            .CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, regex));

    /// <summary>LLGuidance forces "a b\n" and tokenizes it into "a", "▁b", "&lt;0x0A&gt;". If those pieces are passed as
    /// raw strings, their lengths don't match the bytes they cover, and LLGuidance panics.</summary>
    [Fact]
    public void SentencePiece_ForcedTextWithSpaceAndByteFallbackPieces() =>
        ExpectConstraintAccepts(CreateRegexConstraint(SentencePieceTokenizer(), "a b\n", kEos), [kA, kSpaceB, kNewlineByte], kEos);

    [Fact]
    public void SentencePiece_SpacePiecesMatchSpaces()
    {
        var constraint = CreateRegexConstraint(SentencePieceTokenizer(), "a( b)?", kEos);
        var state = constraint.Start();
        constraint.ComputeMask(state);
        state = constraint.ComputeNext(state, kA);
        var mask = constraint.ComputeMask(state);
        Assert.True(IsAllowed(mask, kSpace));
        Assert.True(IsAllowed(mask, kSpaceB));
        Assert.True(IsAllowed(mask, kSpaceByte));
        Assert.True(IsAllowed(mask, kEos));
        Assert.False(IsAllowed(mask, kB));
        Assert.False(IsAllowed(mask, kNewlineByte));
    }

    /// <summary>A tokenizer that adds a leading "▁" to every text (add_dummy_prefix) returns "▁", "a", "▁b" for "a b";
    /// LLGuidance must not force those tokens.</summary>
    [Fact]
    public void SentencePiece_DummyPrefixTokenizerDoesNotForceTokens()
    {
        var tokenizer = new FakeTokenizer(SentencePieceVocab(), text => SentencePieceEncode(" " + text));
        ExpectConstraintAccepts(CreateRegexConstraint(tokenizer, "a b", kEos), [kA, kSpaceB], kEos);
    }

    [Fact]
    public void SentencePiece_ByteFallbackPieceIsItsByte()
    {
        var constraint = CreateRegexConstraint(SentencePieceTokenizer(), "a\n?", kEos);
        var state = constraint.Start();
        constraint.ComputeMask(state);
        state = constraint.ComputeNext(state, kA);
        var mask = constraint.ComputeMask(state);
        Assert.True(IsAllowed(mask, kNewlineByte));
        Assert.False(IsAllowed(mask, kSpaceByte));
    }

    [Fact]
    public void SentencePiece_MalformedByteFallbackPieceIsText() =>
        ExpectConstraintAccepts(CreateRegexConstraint(SentencePieceTokenizer(), "<0xZZ>", kEos), [kMalformedHex], kEos);

    private static void ExpectNewlineDisallowedAfterA(IConstraintProvider provider, int newlineId)
    {
        var constraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "a\n?"));
        var state = constraint.Start();
        constraint.ComputeMask(state);
        state = constraint.ComputeNext(state, 2);
        Assert.False(IsAllowed(constraint.ComputeMask(state), newlineId));
    }

    /// <summary>A special token keeps its name as its bytes, so it never matches as text.</summary>
    [Fact]
    public void SentencePiece_SpecialTokensAreNotDecoded() =>
        ExpectNewlineDisallowedAfterA(
            LlgConstraintProvider.Create(SentencePieceTokenizer(), new LlGuidanceConfig { EosIds = [kEos], SpecialTokens = ["<0x0A>"] }), kNewlineByte);

    /// <summary>CreateLlgToolCallConstraintProvider passes the special tokens on to the provider.</summary>
    [Fact]
    public void SentencePiece_ToolCallProviderPassesSpecialTokens() =>
        ExpectNewlineDisallowedAfterA(
            LlgConstraintProvider.CreateLlgToolCallConstraintProvider(SentencePieceTokenizer(), [[kEos]], "</s>", ["<0x0A>"]), kNewlineByte);

    /// <summary>The same with the real Gemma 3 vocabulary and tokenizer: spaces, a newline, digits, and "￦" (U+FFE6),
    /// which has no piece and uses 3 byte-fallback pieces.</summary>
    [Fact]
    public void LlgConstraintProviderGemma3Test_FollowsRegexWithSpacesAndBytePieces()
    {
        var tokenizer = LiteRT.LM.Tokenizer.SentencePieceTokenizer.CreateFromFile(
            Path.Combine(TestData.Root, "runtime", "components", "testdata", "gemma3_sentencepiece.model"));
        int[] tokens = tokenizer.TextToTokenIds("Price: \uFFE62000 won\n");
        Assert.Contains(tokenizer.TokenToId("<0xEF>"), tokens);
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [1] });
        var constraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "Price: \uFFE6[0-9]+ won\n"));
        ExpectConstraintAccepts(constraint, tokens, 1);
    }

    /// <summary>The same with a real SentencePiece model that has add_dummy_prefix, remove_extra_whitespaces and NFKC
    /// normalization.</summary>
    [Fact]
    public void LlgConstraintProviderDummyPrefixTest_FollowsRegex()
    {
        var tokenizer = LiteRT.LM.Tokenizer.SentencePieceTokenizer.CreateFromFile(
            Path.Combine(TestData.Root, "runtime", "components", "testdata", "sentencepiece.model"));
        // Encode("a b") is "▁a", "▁b", so "a" and "▁b" are the tokens for "a b".
        int aId = tokenizer.TokenToId("a");
        int spaceBId = tokenizer.TokenToId(SentencePieceSpace + "b");
        int eos = tokenizer.TokenToId("</s>");
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [(uint)eos] });
        var constraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "a b"));
        ExpectConstraintAccepts(constraint, [aId, spaceBId], eos);
    }

    // GPT-2 byte-level BPE maps spaces to "Ġ" (U+0120), newlines to "Ċ" (U+010A), tabs to "ĉ" (U+0109), and all 256
    // raw bytes bijectively to code points in [U+0021, U+0143].
    private const string ByteLevelSpace = "\u0120";
    private const string ByteLevelNewline = "\u010A";
    private const string ByteLevelTab = "\u0109";
    private const int kBlPad = 0, kBlEos = 1, kBlA = 2, kBlB = 3, kBlSpace = 4, kBlSpaceB = 5, kBlNewline = 6, kBlTab = 7, kBlByte00 = 8,
        kBlByte7F = 9, kBlByteA0 = 10, kBlByteAd = 11, kBlByteEf = 12, kBlByteBf = 13, kBlByteA6 = 14, kBlByteC2 = 15, kBlLiteralHexNewline = 16,
        kBlSentencePieceSpace = 17, kBlMixedInvalid = 18, kBlAboveAlphabet = 19, kBlRawNbsp = 20, kBlRawShy = 21, kBlTruncatedUtf8 = 22,
        kBlInvalidCont = 23;

    private static byte[] U(string s) => Encoding.UTF8.GetBytes(s);

    private static byte[][] ByteLevelVocab() =>
    [
        U("<pad>"), U("<eos>"), U("a"), U("b"), U(ByteLevelSpace), U(ByteLevelSpace + "b"), U(ByteLevelNewline), U(ByteLevelTab),
        [0xc4, 0x80], [0xc4, 0xa1], [0xc5, 0x82], [0xc5, 0x83], [0xc3, 0xaf], [0xc2, 0xbf], [0xc2, 0xa6], [0xc3, 0x82], U("<0x0A>"),
        U(SentencePieceSpace), U(ByteLevelSpace + " "), [0xc5, 0x84], [0xc2, 0xa0], [0xc2, 0xad], [0xc4], [0xc4, (byte)'x'],
    ];

    /// <summary>Tokenizes like a GPT-2 byte-level BPE tokenizer over ByteLevelVocab().</summary>
    private static int[] ByteLevelEncode(string text)
    {
        var vocab = ByteLevelVocab();
        string escaped = text.Replace(" ", ByteLevelSpace, StringComparison.Ordinal).Replace("\n", ByteLevelNewline, StringComparison.Ordinal)
            .Replace("\t", ByteLevelTab, StringComparison.Ordinal);
        ReadOnlySpan<byte> rest = U(escaped);
        var ids = new List<int>();
        var singles = new Dictionary<byte, int>
        {
            [0x00] = kBlByte00, [0x7F] = kBlByte7F, [0xC2] = kBlByteC2, [0xA0] = kBlByteA0, [0xAD] = kBlByteAd, [0xEF] = kBlByteEf,
            [0xBF] = kBlByteBf, [0xA6] = kBlByteA6,
        };
        while (!rest.IsEmpty)
        {
            int bestId = -1;
            foreach (int id in new[] { kBlA, kBlB, kBlSpace, kBlSpaceB, kBlNewline, kBlTab, kBlLiteralHexNewline, kBlSentencePieceSpace,
                         kBlAboveAlphabet, kBlRawNbsp, kBlRawShy })
                if (rest.StartsWith(vocab[id]) && (bestId < 0 || vocab[id].Length > vocab[bestId].Length)) bestId = id;
            if (bestId >= 0)
            {
                ids.Add(bestId);
                rest = rest[vocab[bestId].Length..];
            }
            else if (singles.TryGetValue(rest[0], out int single))
            {
                ids.Add(single);
                rest = rest[1..];
            }
            else throw LiteRtLmException.InvalidArgument("Can't encode");
        }
        return [.. ids];
    }

    private static FakeTokenizer ByteLevelTokenizer() => new(ByteLevelVocab(), ByteLevelEncode);

    [Fact]
    public void ByteLevelBpe_ForcedTextWithSpaceNewlineAndTab()
    {
        var constraint = CreateRegexConstraint(ByteLevelTokenizer(), "a b\n\t", kBlEos);
        // Canonical token forcing is active (TokenizesVerbatim succeeded): after "a", only "Ġb" is allowed, not "Ġ".
        var state = constraint.Start();
        constraint.ComputeMask(state);
        state = constraint.ComputeNext(state, kBlA);
        var mask = constraint.ComputeMask(state);
        Assert.True(IsAllowed(mask, kBlSpaceB));
        Assert.False(IsAllowed(mask, kBlSpace));
        ExpectConstraintAccepts(constraint, [kBlA, kBlSpaceB, kBlNewline, kBlTab], kBlEos);
    }

    [Fact]
    public void ByteLevelBpe_SpaceTokensMatchSpacesAndNotSentencePieceMarkers()
    {
        var constraint = CreateRegexConstraint(ByteLevelTokenizer(), "a( b)?", kBlEos);
        var state = constraint.Start();
        constraint.ComputeMask(state);
        state = constraint.ComputeNext(state, kBlA);
        var mask = constraint.ComputeMask(state);
        Assert.True(IsAllowed(mask, kBlSpace));
        Assert.True(IsAllowed(mask, kBlSpaceB));
        Assert.True(IsAllowed(mask, kBlEos));
        Assert.False(IsAllowed(mask, kBlB));
        Assert.False(IsAllowed(mask, kBlNewline));
        Assert.False(IsAllowed(mask, kBlSentencePieceSpace));
        Assert.False(IsAllowed(mask, kBlMixedInvalid));
    }

    [Fact]
    public void ByteLevelBpe_LiteralHexAndSentencePieceSpaceStayLiteral()
    {
        var newlineConstraint = CreateRegexConstraint(ByteLevelTokenizer(), "a\n?", kBlEos);
        var state = newlineConstraint.Start();
        newlineConstraint.ComputeMask(state);
        state = newlineConstraint.ComputeNext(state, kBlA);
        var mask = newlineConstraint.ComputeMask(state);
        Assert.True(IsAllowed(mask, kBlNewline));
        Assert.False(IsAllowed(mask, kBlLiteralHexNewline));
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "<0x0A>", kBlEos), [kBlLiteralHexNewline], kBlEos);
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), SentencePieceSpace, kBlEos), [kBlSentencePieceSpace], kBlEos);
    }

    [Fact]
    public void ByteLevelBpe_MultiByteUtf8AndBoundaryByteTokensDecodeToRawBytes()
    {
        // "￦" (U+FFE6) is UTF-8 0xEF 0xBF 0xA6 -> GPT-2 tokens "ï", "¿", "¦".
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "a\uFFE6b", kBlEos), [kBlA, kBlByteEf, kBlByteBf, kBlByteA6, kBlB],
            kBlEos);
        // Boundary code points in [U+0100, U+0143]: 0x00, 0x7F, 0xA0, 0xAD. U+00A0 matches both the verbatim
        // non-alphabet token and the byte-level pair "Â" + "ł"; similarly for U+00AD.
        var nbsp = CreateRegexConstraint(ByteLevelTokenizer(), "(\u00a0|a)", kBlEos);
        ExpectConstraintAccepts(nbsp, [kBlRawNbsp], kBlEos);
        ExpectConstraintAccepts(nbsp, [kBlByteC2, kBlByteA0], kBlEos);
        var shy = CreateRegexConstraint(ByteLevelTokenizer(), "(\u00ad|a)", kBlEos);
        ExpectConstraintAccepts(shy, [kBlRawShy], kBlEos);
        ExpectConstraintAccepts(shy, [kBlByteC2, kBlByteAd], kBlEos);
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "(\u0144|a)", kBlEos), [kBlAboveAlphabet], kBlEos);
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "(" + ByteLevelSpace + " |a)", kBlEos), [kBlMixedInvalid], kBlEos);
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "a\u007fb", kBlEos), [kBlA, kBlByte7F, kBlB], kBlEos);
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "a\\x00b", kBlEos), [kBlA, kBlByte00, kBlB], kBlEos);
    }

    [Fact]
    public void ByteLevelBpe_InvalidUtf8TokensStayVerbatimAndAreNotMisdecoded()
    {
        // Invalid UTF-8 tokens must not be truncated or mis-decoded into ASCII / NUL.
        var ascii = CreateRegexConstraint(ByteLevelTokenizer(), "(a|x|\\x00)", kBlEos);
        var mask = ascii.ComputeMask(ascii.Start());
        Assert.True(IsAllowed(mask, kBlA));
        Assert.True(IsAllowed(mask, kBlByte00));
        Assert.False(IsAllowed(mask, kBlTruncatedUtf8));
        Assert.False(IsAllowed(mask, kBlInvalidCont));
        // kBlTruncatedUtf8 keeps its verbatim byte 0xC4, which combines with kBlByteA0 (0xA0) to spell U+0120.
        ExpectConstraintAccepts(CreateRegexConstraint(ByteLevelTokenizer(), "(" + ByteLevelSpace + "|a)", kBlEos), [kBlTruncatedUtf8, kBlByteA0],
            kBlEos);
    }

    [Fact]
    public void ByteLevelBpe_PrefixSpaceTokenizerDoesNotForceTokens()
    {
        var tokenizer = new FakeTokenizer(ByteLevelVocab(), text => ByteLevelEncode(text.StartsWith(' ') ? text : " " + text));
        ExpectConstraintAccepts(CreateRegexConstraint(tokenizer, "a b", kBlEos), [kBlA, kBlSpaceB], kBlEos);
    }

    [Fact]
    public void ByteLevelBpe_SpecialTokensAreNotDecoded() =>
        ExpectNewlineDisallowedAfterA(
            LlgConstraintProvider.Create(ByteLevelTokenizer(), new LlGuidanceConfig { EosIds = [kBlEos], SpecialTokens = [ByteLevelNewline] }),
            kBlNewline);

    [Fact]
    public void ByteLevelBpe_OutOfRangeProbeTokenIdsFallBackSafely()
    {
        var tokenizer = new FakeTokenizer(ByteLevelVocab(), text => text == "a" ? [999] : ByteLevelEncode(text));
        ExpectConstraintAccepts(CreateRegexConstraint(tokenizer, "a b", kBlEos), [kBlA, kBlSpaceB], kBlEos);
    }

    private static Tokenizer.Tokenizer HfTokenizer() =>
        LiteRT.LM.Tokenizer.HuggingFaceTokenizer.CreateFromFile(Path.Combine(TestData.Root, "runtime", "components", "testdata", "tokenizer.json"));

    [Fact]
    public void LlgConstraintProviderHuggingFaceTest_FollowsRegexWithSpacesNewlinesAndMultiByteUtf8()
    {
        var tokenizer = HfTokenizer();
        int[] tokens = tokenizer.TextToTokenIds("Price: \uFFE62000 won\n");
        // "￦" splits across a 2-byte partial-UTF-8 token "ï¿" and a 1-byte token "¦".
        Assert.Contains(tokenizer.TokenToId("\u00ef\u00bf"), tokens);
        Assert.Contains(tokenizer.TokenToId("\u00a6"), tokens);
        int eos = tokenizer.TokenToId("<|im_end|>");
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [(uint)eos] });
        var constraint = provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "Price: \uFFE6[0-9]+ won\n"));
        ExpectConstraintAccepts(constraint, tokens, eos);
    }

    [Fact]
    public void LlgConstraintProviderHuggingFaceTest_RegexAndJsonSchemaAllowByteLevelSpaces()
    {
        var tokenizer = HfTokenizer();
        int eos = tokenizer.TokenToId("<|im_end|>");
        var provider = LlgConstraintProvider.Create(tokenizer, new LlGuidanceConfig { EosIds = [(uint)eos] });
        // Space-separated regex (issue #3510).
        ExpectConstraintAccepts(provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "[a-z]+ [a-z]+")),
            tokenizer.TextToTokenIds("cat dog"), eos);
        // JSON schema with standard ": " and ", " spacing (issue #3510).
        const string schema = """
            {
              "type": "object",
              "properties": {
                "meows": {"type": "string"},
                "barks": {"type": "string"}
              },
              "required": ["meows", "barks"],
              "additionalProperties": false
            }
            """;
        ExpectConstraintAccepts(provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.JsonSchema, schema)),
            tokenizer.TextToTokenIds("""{"meows": "cat", "barks": "dog"}"""), eos);
    }
}
