// Ports of the constrained decoding tests of runtime/conversation/model_data_processor/: gemma3_data_processor_test.cc
// (CreateConstraint, CreateConstraintAlternativeToolFormat, CreateConstraintWithNonSentencePieceTokenizer),
// lfm2_data_processor_test.cc (CreateWithConstrainedDecodingEnabledSucceeds) and model_data_processor_factory_test.cc
// (the processors created with enable_constrained_decoding), plus port tests of the Gemma 4 and FunctionGemma tool
// call constraints.
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Conversation;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class DataProcessorConstraintTests
{
    private static Tokenizer.Tokenizer Sp(string name) =>
        Tokenizer.SentencePieceTokenizer.CreateFromFile(Path.Combine(TestData.Root, "runtime", "components", "testdata", name));

    private const string Tools = """
        [
          {"name": "get_weather", "description": "Gets weather information.",
           "parameters": {"properties": {"location": {"type": "STRING", "description": "Weather location."}}, "required": ["location"]}},
          {"name": "get_stock_price", "description": "Gets stock price.",
           "parameters": {"properties": {"symbol": {"type": "STRING", "description": "Stock symbol."}}, "required": ["symbol"]}}
        ]
        """;

    [Fact]
    public void Gemma3DataProcessorTest_CreateConstraint()
    {
        var processor = Gemma3DataProcessor.Create(new Gemma3DataProcessorConfig(), null, Sp("gemma3_sentencepiece.model"), [], true);
        Assert.NotNull(processor.CreateConstraint(JsonNode.Parse(Tools)));
    }

    [Fact]
    public void Gemma3DataProcessorTest_CreateConstraintAlternativeToolFormat()
    {
        var processor = Gemma3DataProcessor.Create(new Gemma3DataProcessorConfig(), null, Sp("gemma3_sentencepiece.model"), [], true);
        var tools = new JsonArray([.. ((JsonArray)JsonNode.Parse(Tools)!).Select(t => (JsonNode)new JsonObject { ["function"] = t!.DeepClone() })]);
        Assert.NotNull(processor.CreateConstraint(tools));
    }

    /// <summary>LLGuidance can't create the constraints from a tokenizer without tokens: creating the processor fails
    /// instead of decoding without them.</summary>
    [Fact]
    public void Gemma3DataProcessorTest_CreateConstraintWithNonSentencePieceTokenizer()
    {
        var fake = new FakeTokenizer(Array.Empty<string>(), _ => []);
        var e = Assert.Throws<LiteRtLmException>(() => Gemma3DataProcessor.Create(new Gemma3DataProcessorConfig(), null, fake, [], true));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void Gemma3DataProcessorTest_WithoutConstrainedDecodingHasNoConstraint() =>
        Assert.Null(Gemma3DataProcessor.Create(new Gemma3DataProcessorConfig(), null, null, [], false).CreateConstraint(JsonNode.Parse(Tools)));

    [Fact]
    public void Lfm2DataProcessorTest_CreateWithConstrainedDecodingEnabledSucceeds()
    {
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(new Lfm2DataProcessorConfig(), null, null, [], true);
        Assert.Equal(StatusCode.Unimplemented, Assert.Throws<LiteRtLmException>(() => processor.CreateConstraint(new JsonArray())).Code);
    }

    [Fact]
    public void ModelDataProcessorFactoryTest_CreateGemma3DataProcessorWithConstrainedDecoding()
    {
        var config = ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(new LlmModelType { Gemma3N = new Gemma3N() }, null, [], null);
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null, Sp("gemma3_sentencepiece.model"), [], true);
        Assert.NotEmpty(processor.ToInputDataVector("test prompt", [], new DataProcessorArguments()));
    }

    [Fact]
    public void ModelDataProcessorFactoryTest_CreateFunctionGemmaDataProcessor()
    {
        var modelType = new LlmModelType { FunctionGemma = new FunctionGemma { OpenQuote = "<<", CloseQuote = ">>", FunctionResponseStart = "<resp>" } };
        var config = Assert.IsType<FunctionGemmaDataProcessorConfig>(
            ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(modelType, null, [], null));
        Assert.Equal("<<", config.OpenQuote);
        Assert.Equal(">>", config.CloseQuote);
        Assert.Equal("<resp>", config.FunctionResponseStart);
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null, Sp("function_gemma_sentencepiece.model"), [], true);
        Assert.NotEmpty(processor.ToInputDataVector("test prompt", [], new DataProcessorArguments()));
    }

    /// <summary>Processors that do not support constrained decoding must inherit the base Unimplemented behavior (not
    /// FailedPrecondition) so that Conversation can fall back to unconstrained decoding.</summary>
    [Fact]
    public void ModelDataProcessorFactoryTest_ConstraintsOfAllProcessors()
    {
        var tokenizer = Sp("gemma3_sentencepiece.model");
        var sampleTools = JsonNode.Parse("""
            [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}]
            """);
        DataProcessorConfig[] configs =
        [
            new GenericDataProcessorConfig(), new Gemma3DataProcessorConfig(), new Gemma4DataProcessorConfig(), new FunctionGemmaDataProcessorConfig(),
            new Qwen3DataProcessorConfig(), new Qwen4DataProcessorConfig(), new Lfm2DataProcessorConfig(), new MiniCpm5DataProcessorConfig(),
            new MiniCpmVDataProcessorConfig(), new FastVlmDataProcessorConfig(),
        ];
        foreach (var config in configs)
        {
            var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null, tokenizer, [], true);
            try
            {
                processor.CreateConstraint(sampleTools);
            }
            catch (LiteRtLmException e)
            {
                Assert.True(e.Code != StatusCode.FailedPrecondition, $"{config.GetType().Name}: {e.Message}");
            }
        }
    }

    private static readonly Tokenizer.SentencePieceTokenizer Gemma4Tok = LlgFcToolCallsTests.Tok;

    /// <summary>Gemma 4: the first tokens of the thought channel's start and end become special tokens, so the FC
    /// grammar accepts channels before the tool calls; a channel start whose first token isn't a named special token is
    /// skipped (the constraints then don't accept channels).</summary>
    [Fact]
    public void Gemma4DataProcessor_ChannelTokensAndToolCalls()
    {
        var config = new Gemma4DataProcessorConfig { ChannelStart = "<|channel>thought\n", ChannelEnd = "<channel|>" };
        var processor = Gemma4DataProcessor.Create(config, null, Gemma4Tok, [[1], [106]], true);
        var tools = JsonNode.Parse("[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", " +
            "\"properties\": {\"location\": {\"type\": \"string\"}}, \"required\": [\"location\"]}}}]");
        var constraint = processor.CreateConstraint(tools)!;
        bool? Accepts(string text) => ConstraintTestUtil.Accepts(constraint, Gemma4Tok.TextToTokenIds(text), 1, out _);
        Assert.True(Accepts("<|channel>thought\nLet me check.<channel|><|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|><|tool_response>")
            is not null);
        Assert.True(Accepts("It is sunny."));
        // FunctionCallOnly without a provider fails unless the tool choice is "auto".
        var noProvider = new Gemma4DataProcessor(new Gemma4DataProcessorConfig { ConstraintMode = Gemma4DataProcessorConfig.ConstraintModeType.FunctionCallOnly },
            null);
        Assert.Equal(StatusCode.FailedPrecondition, Assert.Throws<LiteRtLmException>(() => noProvider.CreateConstraint(tools)).Code);
        Assert.Null(noProvider.CreateConstraint(tools, new ToolChoice.Auto()));
        Assert.Equal("<|channel>", Gemma4DataProcessor.GetFirstSpecialToken(Gemma4Tok, "<|channel>thought\n"));
        Assert.Throws<LiteRtLmException>(() => Gemma4DataProcessor.GetFirstSpecialToken(Gemma4Tok, "\nthought"));
    }

    /// <summary>FunctionGemma: the FC grammar with its own fences and quotes; "required" forces a call.</summary>
    [Fact]
    public void FunctionGemmaDataProcessor_CreateConstraint()
    {
        var tokenizer = Sp("function_gemma_sentencepiece.model");
        var processor = FunctionGemmaDataProcessor.Create(new FunctionGemmaDataProcessorConfig(), null, tokenizer, [[1]], true);
        var tools = JsonNode.Parse("[{\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": " +
            "{\"location\": {\"type\": \"string\"}}, \"required\": [\"location\"]}}]");
        var required = processor.CreateConstraint(tools, new ToolChoice.Required())!;
        int eos = 1;
        Assert.True(ConstraintTestUtil.Accepts(required, tokenizer.TextToTokenIds(
            "<start_function_call>call:get_weather{location:<escape>Paris<escape>}<end_function_call><start_function_response>"), eos, out _));
        Assert.NotEqual(true, ConstraintTestUtil.Accepts(required, tokenizer.TextToTokenIds("It is sunny."), eos, out _));
    }
}
