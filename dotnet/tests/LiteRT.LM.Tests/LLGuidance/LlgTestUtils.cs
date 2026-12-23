// Ports of the test helpers that llguidance 1.9.1's integration tests (parser/tests/*.rs) use:
// - llg_test_utils (lib.rs: the shared parser factory over the Phi-3.5-mini-instruct tokenizer; acceptance.rs:
//   make_parser, consume, lark_ok, lark_err_test, json_err_test, lark_str_test, json_schema_check, json_test_many);
// - toktrie_hf_tokenizers (ByteTokenizer::from_tokenizer, ByteTokenizerEnv): the token env built from a HuggingFace
//   tokenizer.json, tokenizing with the HF tokenizer (here LiteRT.LM's HuggingFaceTokenizer port).
//
// Port note: upstream downloads microsoft/Phi-3.5-mini-instruct's tokenizer.json from the HuggingFace Hub; the port
// reads the same file from tests/golden/llguidance/phi35_tokenizer.json.gz (MIT license, recorded by
// tools/golden/make_llguidance_crate_test_data.py, which also checks the env against the llguidance 1.9.1 wheel).
// Panics become xUnit assertion failures.

using System.IO.Compression;
using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.Json;
using LiteRT.LM.LLGuidance.TokTrie;
using LiteRT.LM.Tokenizer;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

/// <summary>Port of toktrie_hf_tokenizers' <c>ByteTokenizer</c> + <c>ByteTokenizerEnv</c>.</summary>
internal sealed class HfByteTokenizerEnv : ITokenizerEnv
{
    private readonly HuggingFaceTokenizer _hf;

    private HfByteTokenizerEnv(HuggingFaceTokenizer hf, TokTrie trie)
    {
        _hf = hf;
        TokTrie = trie;
    }

    public TokTrie TokTrie { get; }

    public uint EosToken => TokTrie.EosToken;

    public bool TokenizeIsCanonical => true;

    /// <summary>ByteTokenizer::from_tokenizer + into_tok_env(n_vocab).</summary>
    public static HfByteTokenizerEnv FromJson(string tokenizerJson, int? nVocab)
    {
        var root = JsonNode.Parse(tokenizerJson)!.AsObject();

        // remove the "Prepend space" normalizer if present
        static JsonNode? RemovePrepend(JsonNode? n)
        {
            if (n is not JsonObject o) return n;
            var type = (string?)o["type"];
            if (type == "Prepend") return null;
            if (type != "Sequence") return n;
            var filtered = new JsonArray();
            foreach (var c in o["normalizers"]!.AsArray())
                if (RemovePrepend(c?.DeepClone()) is { } k) filtered.Add(k);
            if (filtered.Count == 0) return null;
            return new JsonObject { ["type"] = "Sequence", ["normalizers"] = filtered };
        }

        // fix pre-tokenizers that prepend spaces (Metaspace with prepend_scheme first / always)
        static void FixMetaspace(JsonNode? n)
        {
            if (n is not JsonObject o) return;
            var type = (string?)o["type"];
            if (type == "Metaspace") o["prepend_scheme"] = "never";
            else if (type == "Sequence")
                foreach (var c in o["pretokenizers"]!.AsArray()) FixMetaspace(c);
        }

        if (root["normalizer"] is JsonObject) root["normalizer"] = RemovePrepend(root["normalizer"]!.DeepClone());
        FixMetaspace(root["pre_tokenizer"]);

        var isByteLevel = false;
        var isByteFallback = false;
        var spaceCh = " ";
        void CheckDecoder(JsonNode? d)
        {
            if (d is not JsonObject o) return;
            switch ((string?)o["type"])
            {
                case "ByteFallback": isByteFallback = true; break;
                case "ByteLevel": isByteLevel = true; break;
                case "Replace" when (string?)o["content"] == " ":
                    if (o["pattern"]?["String"] is JsonValue v && v.TryGetValue<string>(out var s) && s.EnumerateRunes().Count() == 1)
                        spaceCh = s;
                    break;
                case "Sequence":
                    foreach (var c in o["decoders"]!.AsArray()) CheckDecoder(c);
                    break;
            }
        }
        CheckDecoder(root["decoder"]);
        if (!isByteFallback && !isByteLevel) throw new InvalidOperationException("can't determine decoder type");

        var hf = HuggingFaceTokenizer.CreateFromJson(root.ToJsonString());
        var vocabSize = (uint)hf.VocabSize;
        var info = new TokRxInfo(vocabSize, 0);
        var tokenBytes = Enumerable.Range(0, (int)vocabSize).Select(_ => Array.Empty<byte>()).ToList();
        var specials = new HashSet<int>();
        var added = root["added_tokens"]?.AsArray().Select(a => (Id: (int)a!["id"]!, Content: (string)a["content"]!, Special: (bool)a["special"]!))
            .OrderBy(a => a.Id).ToList() ?? [];
        foreach (var (id, content, special) in added)
        {
            // we treat all added tokens of the form <...> as special tokens
            if (special || (content.StartsWith('<') && content.EndsWith('>')))
            {
                switch (content)
                {
                    case "</s>" or "<|endoftext|>" or "<|end_of_text|>" or "<｜end▁of▁sentence｜>" or "<eos>": info.TokEos = (uint)id; break;
                    case "<|end|>" or "<|eot_id|>" or "<|im_end|>": info.TokEndOfTurn = (uint)id; break;
                    case "<unk>" or "<|unk|>": info.TokUnk = (uint)id; break;
                    case "<pad>" or "<|pad|>": info.TokPad = (uint)id; break;
                }
                specials.Add(id);
            }
            else
            {
                tokenBytes[id] = Encoding.UTF8.GetBytes(content);
            }
        }

        var charMap = BuildCharMap();
        var names = hf.GetTokens();
        for (var tokId = 0; tokId < vocabSize; tokId++)
        {
            var tokName = names[tokId];
            if (tokName.Length == 0) continue; // missing token
            byte[] bytes;
            if (specials.Contains(tokId))
            {
                bytes = [TokTrie.SPECIAL_TOKEN_MARKER, .. Encoding.UTF8.GetBytes(tokName)];
            }
            else if (isByteFallback)
            {
                if (tokName.Length == 6 && tokName.StartsWith("<0x", StringComparison.Ordinal) && tokName.EndsWith('>'))
                {
                    bytes = [Convert.ToByte(tokName[3..5], 16)];
                }
                else
                {
                    Assert.False(tokName.StartsWith("<0x", StringComparison.Ordinal));
                    bytes = Encoding.UTF8.GetBytes(tokName.Replace(spaceCh, " "));
                }
            }
            else
            {
                var b = new List<byte>();
                var ok = true;
                foreach (var r in tokName.EnumerateRunes())
                {
                    if (charMap.TryGetValue(r.Value, out var x)) b.Add(x);
                    else
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue; // log::warn!("error: missing char")
                bytes = [.. b];
            }
            tokenBytes[tokId] = bytes;
        }

        // ByteTokenizerEnv::new
        if (nVocab is { } n)
        {
            if (n < tokenBytes.Count) throw new InvalidOperationException($"vocab size too small; {n} vs {tokenBytes.Count}");
            while (n > tokenBytes.Count)
            {
                var name = Encoding.UTF8.GetBytes($".<[{tokenBytes.Count}]>");
                name[0] = TokTrie.SPECIAL_TOKEN_MARKER;
                tokenBytes.Add(name);
            }
            info.VocabSize = (uint)n;
        }
        return new HfByteTokenizerEnv(hf, TokTrie.From(info, tokenBytes));
    }

    private static Dictionary<int, byte> BuildCharMap()
    {
        static bool IsSelfMapped(int c) => c is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;
        var res = new Dictionary<int, byte>();
        var k = 0x100;
        for (var b = 0; b <= 255; b++)
        {
            if (IsSelfMapped(b)) res[b] = (byte)b;
            else res[k++] = (byte)b;
        }
        return res;
    }

    private IEnumerable<uint> HfEncode(string s) => _hf.TextToTokenIds(s).Select(i => (uint)i);

    /// <summary>Tokenizes raw bytes using trie-based greedy fallback to HuggingFace encoding.</summary>
    public List<uint> TokenizeBytes(ReadOnlySpan<byte> s) => TokTrie.TokenizeWithGreedyFallback(s, HfEncode);

    /// <summary>Like TokenizeBytes, but also recognizes special tokens registered in the trie.</summary>
    public List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s) =>
        TokTrie.TokenizeWithGreedyFallback(s, str => TokTrie.TokenizeWithSpecial(str, HfEncode));

    public List<uint> Tokenize(string s) => TokenizeBytes(Encoding.UTF8.GetBytes(s));

    public List<uint> TokenizeSpecial(string s) => TokenizeBytesSpecial(Encoding.UTF8.GetBytes(s));
}

/// <summary>NumericBounds (acceptance.rs).</summary>
public enum NumericBounds
{
    Inclusive,
    Exclusive,
}

/// <summary>Port of llg_test_utils.</summary>
internal static class LlgTestUtils
{
    /// <summary>json!(x) of a Rust value, as JSON text: a string (serde_json's escaping), an integer, an f64 (ryu,
    /// as serde_json prints it) or a bool.</summary>
    public static string JV(string s) => JsonUtil.QuoteString(s);

    public static string JV(long i) => i.ToString(System.Globalization.CultureInfo.InvariantCulture);

    public static string JV(double f) => JsonUtil.FormatF64(f);

    public static string JV(bool b) => b ? "true" : "false";

    internal static string GoldenPath(string name) => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "llguidance", name);

    internal static string ReadGzText(string name)
    {
        using var f = File.OpenRead(GoldenPath(name));
        using var gz = new GZipStream(f, CompressionMode.Decompress);
        using var r = new StreamReader(gz, Encoding.UTF8);
        return r.ReadToEnd();
    }

    private static readonly Lazy<HfByteTokenizerEnv> PhiEnv = new(() =>
        HfByteTokenizerEnv.FromJson(ReadGzText("phi35_tokenizer.json.gz"), 35000));

    /// <summary>PARSER_FACTORY: the Phi-3.5-mini-instruct tokenizer with ff_tokens and backtrack enabled.</summary>
    private static readonly Lazy<ParserFactory> Factory = new(() =>
    {
        var fact = new ParserFactory(PhiEnv.Value, new InferenceCapabilities { FfTokens = true, Backtrack = true },
            SlicedBiasComputer.GeneralSlices());
        // Port note: upstream logs to stderr at level 2; the tests only need the buffer level 0 behaviour.
        fact.SetStderrLogLevel(0);
        fact.SetBufferLogLevel(0);
        return fact;
    });

    public static HfByteTokenizerEnv GetTokEnv() => PhiEnv.Value;

    public static ParserFactory GetParserFactory() => Factory.Value;

    public static TokenParser MakeParser(string lark, bool quiet = true)
    {
        var grm = TopLevelGrammar.FromLark(lark);
        var parser = GetParserFactory().CreateParserFromInit(GrammarInit.FromSerialized(grm), 0, 0);
        parser.StartWithoutPrompt();
        return parser;
    }

    public static void Consume(TokenParser parser, uint tok)
    {
        var n = parser.ConsumeToken(tok);
        Assert.Equal(0, n);
    }

    public static void LarkOk(string lark)
    {
        try
        {
            MakeParser(lark);
        }
        catch (LLGuidanceException e)
        {
            Assert.Fail($"unexpected error: {e.Message}, grm:\n{lark}");
        }
    }

    public static void LarkErrTest(string lark, string err)
    {
        try
        {
            MakeParser(lark);
        }
        catch (LLGuidanceException e)
        {
            Assert.True(e.Message.Contains(err, StringComparison.Ordinal), $"unexpected error: {e.Message}, expecting {err}; grm:\n{lark}");
            return;
        }
        Assert.Fail($"expected error: {err}; grm:\n{lark}");
    }

    /// <summary>serde_json::to_string of a JSON value written as JSON text (parsed with serde_json's rules).</summary>
    public static string ToJson(string json) => JsonUtil.ToJsonString(JsonUtil.Parse(json));

    public static void JsonErrTest(string schema, string err) => LarkErrTest($"start: %json {ToJson(schema)}", err);

    public static void LarkStrTest(string lark, bool shouldAccept, string input, bool quiet) => LarkStrTest(lark, shouldAccept, input);

    public static void LarkStrTest(string lark, bool shouldAccept, string input)
    {
        var env = GetTokEnv();
        var trie = env.TokTrie;
        var finalReject = false;
        if (input.StartsWith("FINAL_REJECT:", StringComparison.Ordinal))
        {
            finalReject = true;
            input = input["FINAL_REJECT:".Length..];
        }
        var tokens = env.Tokenize(input);
        var info = $"\ninput: {input}, grm: {lark}";
        var p = MakeParser(lark);
        foreach (var tok in tokens)
        {
            var m = p.ComputeMask();
            if (m.IsAllowed(tok))
            {
                Consume(p, tok);
            }
            else
            {
                Assert.False(shouldAccept, $"unexpected token: {trie.TokenDbg(tok)}{info}");
                Assert.False(finalReject, $"unexpected token: {trie.TokenDbg(tok)}; expecting reject only at the end{info}");
                return;
            }
        }
        Assert.False(!finalReject && !shouldAccept, $"expected rejection (in the middle; final accept={p.IsAccepting()}){info}");
        if (p.IsAccepting() == finalReject) Assert.Fail(p.IsAccepting() ? $"unexpected accept{info}" : $"unexpected reject{info}");
    }

    public static void LarkStrTestMany(string lark, string[] passing, string[] failing)
    {
        foreach (var s in passing) LarkStrTest(lark, true, s);
        foreach (var s in failing) LarkStrTest(lark, false, s);
    }

    /// <summary>json_schema_check: <paramref name="jsonObj"/> is accepted or rejected by the JSON schema grammar.</summary>
    public static void JsonSchemaCheck(string schema, string jsonObj, bool expectValid) =>
        JsonSchemaCheckSerialized(ToJson(schema), ToJson(jsonObj), expectValid);

    /// <summary>json_schema_check with the schema and the value already serialized by serde_json.</summary>
    public static void JsonSchemaCheckSerialized(string schemaJson, string jsonString, bool expectValid)
    {
        var larkGrammar = $"start: %json {schemaJson}";
        var env = GetTokEnv();
        var tokens = env.Tokenize(jsonString);
        var p = MakeParser(larkGrammar);
        for (var i = 0; i < tokens.Count; i++)
        {
            var tok = tokens[i];
            var m = p.ComputeMask();
            if (m.IsAllowed(tok))
            {
                Consume(p, tok);
            }
            else
            {
                Assert.False(expectValid, $"Unexpected token: {env.TokTrie.TokenDbg(tok)} at token index {i}; schema {schemaJson}, value {jsonString}");
                return;
            }
        }
        Assert.True(p.IsAccepting() == expectValid, $"Final state mismatch; schema {schemaJson}, value {jsonString}");
    }

    public static void JsonTestMany(string schema, string[] passing, string[] failing)
    {
        foreach (var s in passing) JsonSchemaCheck(schema, s, true);
        foreach (var s in failing) JsonSchemaCheck(schema, s, false);
    }
}
