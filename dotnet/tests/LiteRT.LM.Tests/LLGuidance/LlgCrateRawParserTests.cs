// Port of llguidance-1.9.1/tests/test_raw_parser.rs.
//
// Port note: upstream's PARSER_FACTORY uses unsloth/Meta-Llama-3.1-8B-Instruct's tokenizer (downloaded from the
// HuggingFace Hub); its 17 MB tokenizer.json is not checked in, so those tests run over llg_test_utils' Phi-3.5 token
// env instead (the one PARSER_FACTORY_PHI uses). None of their assertions depend on Llama's token ids: they tokenize
// their inputs with the factory's own env, and the single-token checks of test_lexer_inv_crash hold for Phi-3.5 too.

using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateRawParserTests
{
    private static ParserFactory NewFactory(ITokenizerEnv env) =>
        new ParserFactory(env, new InferenceCapabilities(), SlicedBiasComputer.GeneralSlices()).SetStderrLogLevel(0).SetBufferLogLevel(0);

    private static readonly Lazy<ParserFactory> ParserFactoryPhi = new(() => NewFactory(LlgTestUtils.GetTokEnv()));

    // Port note: Llama 3.1 in upstream (see the header).
    private static readonly Lazy<ParserFactory> Factory = new(() => NewFactory(LlgTestUtils.GetTokEnv()));

    private static TokenParser MakeParser(string lark)
    {
        var parser = Factory.Value.CreateParser(TopLevelGrammar.FromLark(lark));
        parser.StartWithoutPrompt();
        return parser;
    }

    private static void Consume(TokenParser parser, uint tok) => Assert.Equal(0, parser.ConsumeToken(tok));

    private static HfByteTokenizerEnv GetTokEnv() => (HfByteTokenizerEnv)Factory.Value.TokEnv;

    [Fact]
    public void test_ff_tokens()
    {
        const string lark = """

        start: <[1111]> <[311]> ( <[366]> | "s" ) <[311]> <[1111]>

""";
        var parser = ParserFactoryPhi.Value.CreateParser(TopLevelGrammar.FromLark(lark));
        parser.StartWithoutPrompt();

        var t = parser.ComputeFfTokens();
        Assert.Equal([1111u, 311u], t);
        Assert.Equal(2, parser.ValidateTokensRaw([.. t]));
        Consume(parser, 1111);
        Consume(parser, 311);

        Assert.Equal(3, parser.ValidateTokensRaw([366, 311, 1111]));
        Assert.Equal(3, parser.ValidateTokensRaw([29879, 311, 1111]));

        Consume(parser, 29879);

        t = parser.ComputeFfTokens();
        Assert.Equal([311u, 1111u], t);
        Assert.Equal(2, parser.ValidateTokensRaw([.. t]));
    }

    private static void JsonFwdTest(string schema, string obj)
    {
        var p = MakeParser($"start: %json {LlgTestUtils.ToJson(schema)}");
        var tokens = GetTokEnv().Tokenize(LlgTestUtils.ToJson(obj));
        foreach (var tok in tokens)
        {
            var m = p.ComputeMask();
            Assert.True(m.IsAllowed(tok), GetTokEnv().TokTrie.TokenDbg(tok));
            Consume(p, tok);
        }
    }

    [Fact]
    public void test_ff_json1() => JsonFwdTest("""
        {
            "type": "object",
            "properties": {
                "someLongPropertyName": {
                    "type": "string"
                }
            },
            "additionalProperties": false
        }
        """, """
        {
            "someLongPropertyName": "123"
        }
        """);

    [Fact]
    public void test_ff_json2() => JsonFwdTest("""
        {
            "additionalProperties": false,
            "properties": {
              "path": {
                "pattern": "^/contributions",
                "type": "string"
              }
            },
            "required": ["path"],
            "type": "object"
        }
        """, """{"path": "/contributions/foo"}""");

    [Fact]
    public void test_ff_json3() => JsonFwdTest("""
        {
            "additionalProperties": false,
            "properties": {
              "location": { "type": "string" },
              "retries": { "type": "number" },
              "retrieveDate": { "type": "string" },
              "retryInterval": { "type": "number" }
            },
            "required": [ "location", "retrieveDate" ],
            "type": "object"
        }
        """, """
        {
            "location": "https://example.com/firmware.bin",
            "retrieveDate": "2022-01-01T12:00:00Z",
            "retryInterval": 300
        }
        """);

    [Fact]
    public void test_ff_json4()
    {
        const string schema = """
            {
                "anyOf":[{
                    "type": "object",
                    "properties": {
                        "foo": { "type": "number" }
                    },
                    "additionalProperties": { "type": "string" }
                }, {
                    "type": "object",
                    "properties": {
                        "bar": { "type": "number" }
                    },
                    "additionalProperties": false
                }]
            }
            """;
        JsonFwdTest(schema, """{ "foo": 123, "baz": "hello" }""");
        JsonFwdTest(schema, """{ "bar": 123 }""");
    }

    [Fact]
    public void test_ff_early()
    {
        var parser = MakeParser("""

        start: lst
        lst: "," lst | ""

""");
        foreach (var tok in GetTokEnv().Tokenize(",,,,,,,")) parser.ConsumeToken(tok);
    }

    [Fact]
    public void test_err_state()
    {
        var tokens = GetTokEnv().Tokenize("fobarbazqu123");
        var t2 = new List<uint>();
        for (var i = 0; i < 100; i++)
        {
            t2.Add(tokens[0]);
            t2.Add(tokens[1]);
            t2.Add(tokens[2]);
        }
        t2.AddRange(tokens);
        var matcher = new Matcher(MakeParser("start: /[a-z]*/"));
        foreach (var tok in t2)
        {
            try
            {
                matcher.ConsumeToken(tok);
            }
            catch (LLGuidanceException e)
            {
                Assert.Contains("<state>", e.Message);
                Assert.Contains("Tokens:", e.Message);
                return;
            }
        }
        Assert.Fail("unreachable");
    }

    [Fact]
    public void test_trigger_lexer_error()
    {
        var tokens = GetTokEnv().Tokenize("fobarbazqu");
        var matcher = new Matcher(MakeParser("start: /[a-z]*/"));
        foreach (var tok in tokens) matcher.ConsumeToken(tok);

        var e = Assert.Throws<LLGuidanceException>(matcher.TestTriggerLexerError);
        Assert.Contains("<state>", e.Message);
        Assert.Contains("synthetic error", e.Message);

        // now all calls should return the same error
        e = Assert.Throws<LLGuidanceException>(() => matcher.ConsumeToken(123));
        Assert.Contains("<state>", e.Message);
        Assert.Contains("synthetic error", e.Message);
    }

    [Fact]
    public void test_lexer_inv_crash()
    {
        var tokenv = GetTokEnv();
        var t1 = tokenv.Tokenize("#");
        var t2 = tokenv.Tokenize("?");
        var tokens = tokenv.Tokenize("a#");
        Assert.Single(t1);
        Assert.Single(t2);
        var matcher = new Matcher(MakeParser($"start: /[a-z]+/ ( <[{t1[0]}]> | <[{t2[0]}]> )"));
        foreach (var t in tokens) matcher.ConsumeToken(t);
    }

    [Fact]
    public void test_stop_when_try_consume_fails()
    {
        var parser = MakeParser("""

        start: "blah"* "stop"

""");
        var tokens = GetTokEnv().Tokenize("blahblahblahblahstopblah");
        var matcher = new Matcher(parser);

        // When try_consume_tokens only consumes part of the tokens before hitting the end of the grammar, the parser
        // should end up in a stopped state.
        var consumed = matcher.TryConsumeTokens([.. tokens]);
        Assert.True(consumed < tokens.Count);
        Assert.True(matcher.IsStopped);

        // Likewise, if we consume exactly the right number of tokens, the parser should also end up stopped.
        matcher.Reset();
        Assert.False(matcher.IsStopped);
        matcher.TryConsumeTokens([.. tokens[..consumed]]);
        Assert.True(matcher.IsStopped);
    }

    [Fact]
    public void test_try_consume_after_stop()
    {
        var matcher = new Matcher(MakeParser("""

        start: "blah"* "stop"

"""));
        foreach (var tok in GetTokEnv().Tokenize("blahblahblahblahstopblah"))
        {
            var isStopped = matcher.IsStopped;
            matcher.TryConsumeTokens([tok]);
            if (isStopped)
            {
                Assert.False(matcher.IsError);
                return;
            }
        }
        Assert.Fail("unreachable");
    }

    /// <summary>try_consume_tokens accepts a consistent number of tokens whether the EOS token is included in the
    /// input or consumed separately afterwards.</summary>
    [Fact]
    public void test_try_consume_eos_consistency()
    {
        var tokens = GetTokEnv().Tokenize("a");
        var eos = GetTokEnv().EosToken;
        uint[] tokensWithEos = [.. tokens, eos];

        var matcher = new Matcher(MakeParser("""start: "a" """));
        var nConsumedAll = matcher.TryConsumeTokens(tokensWithEos);
        matcher.Reset();
        var nConsumedNoEos = matcher.TryConsumeTokens([.. tokens]);
        Assert.True(nConsumedNoEos <= nConsumedAll);
        var eosConsumed = matcher.TryConsumeTokens([eos]);
        Assert.True(eosConsumed <= 1);
        Assert.Equal(nConsumedAll, nConsumedNoEos + eosConsumed);
    }

    private static (ParserFactory Factory, uint PrimaryEos, uint ExtraEos) MultiEosFactory()
    {
        // A byte-level tokenizer with two EOS tokens.
        var baseTrie = ApproximateTokEnv.SingleByte().TokTrie;
        var primaryEos = baseTrie.EosToken;
        // Pick a special token as the second EOS.
        var extraEos = primaryEos - 1;
        var multiTrie = baseTrie.WithEosTokens([primaryEos, extraEos]);
        var factory = new ParserFactory(new ApproximateTokEnv(multiTrie), new InferenceCapabilities(), SlicedBiasComputer.GeneralSlices());
        return (factory, primaryEos, extraEos);
    }

    [Fact]
    public void test_multi_eos_mask_when_stopped()
    {
        var (factory, primaryEos, extraEos) = MultiEosFactory();
        var parser = factory.CreateParser(TopLevelGrammar.FromLark("""start: "a" """));
        parser.StartWithoutPrompt();
        var matcher = new Matcher(parser);

        // Consume "a"; the grammar accepts.
        Assert.True(matcher.ComputeMask().IsAllowed('a'));
        matcher.ConsumeToken('a');

        // The parser stops after accepting the full input; compute_mask_or_eos includes both EOS tokens.
        var mask = matcher.ComputeMaskOrEos();
        Assert.True(mask.IsAllowed(primaryEos), "primary EOS should be in stopped mask");
        Assert.True(mask.IsAllowed(extraEos), "extra EOS should be in stopped mask");
        Assert.True(matcher.IsStopped);
    }

    [Fact]
    public void test_multi_eos_validate_tokens()
    {
        var (factory, primaryEos, extraEos) = MultiEosFactory();
        var parser = factory.CreateParser(TopLevelGrammar.FromLark("start: /[a-z]*/"));
        parser.StartWithoutPrompt();
        var matcher = new Matcher(parser);

        matcher.ConsumeToken('a');
        Assert.False(matcher.IsStopped, "parser should still be running while lexeme bytes are pending");
        Assert.Equal(1, matcher.ValidateTokens([primaryEos]));
        Assert.Equal(1, matcher.ValidateTokens([extraEos]));
    }
}
