// Ported from runtime/conversation/model_data_processor/{function_gemma,qwen3,qwen4,lfm2,minicpm5}_data_processor_test.cc
// (the text-prompt and tool tests; template rendering is covered by PromptTemplateGoldenTests).
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class OtherDataProcessorTests
{
    private static JsonNode J(string json) => JsonNode.Parse(json)!;

    private static JsonObject ToMessage(ModelDataProcessor p, string text) =>
        p.ToMessage(new Responses(TaskState.Processing) { Texts = [text] }, new DataProcessorArguments());

    private static void AssertJson(string expected, JsonNode? actual) => Assert.Equal(J(expected).ToJsonString(), actual?.ToJsonString());

    private static JsonPreface Tools(string tools) => new() { Tools = J(tools) };

    // ---- FunctionGemma ----

    private static FunctionGemmaDataProcessor FunctionGemma(JsonPreface? preface = null, bool useTemplate = false) =>
        new(new FunctionGemmaDataProcessorConfig { UseTemplateForFcFormat = useTemplate }, preface);

    [Fact]
    public void FunctionGemmaToMessage()
    {
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""", ToMessage(FunctionGemma(), "test response"));
        var p = FunctionGemma(Tools("""[{"name":"tool_name","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":1}}},
                           {"type":"function","function":{"name":"tool_name","arguments":{"x":2}}}]}
            """, ToMessage(p, "This is some text.\n<start_function_call>call:tool_name{x:1}<end_function_call><start_function_call>call:tool_name{x:2}<end_function_call>"));
    }

    [Fact]
    public void FunctionGemmaPromptTemplateToInputDataVectorTextOnly()
    {
        var template = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, "runtime", "components", "testdata", "google-function-gemma.jinja")));
        var messages = (JsonArray)J("""
            [{"role":"system","content":"Hello world!"},{"role":"user","content":"How are you?"},
             {"role":"assistant","content":"I am doing well, thanks for asking."},{"role":"user","content":"What is the capital of France?"}]
            """);
        string rendered = template.Apply(new PromptTemplateInput { Messages = messages, AddGenerationPrompt = true });
        Assert.Equal(["<start_of_turn>developer\nHello world!<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n" +
            "<start_of_turn>model\nI am doing well, thanks for asking.<end_of_turn>\n<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n" +
            "<start_of_turn>model\n"], FunctionGemma().ToInputDataVector(rendered, messages, new DataProcessorArguments()));
    }

    [Fact]
    public void FunctionGemmaFormatTools()
    {
        const string tools = """
            [{"name":"get_weather","description":"Gets weather information.",
              "parameters":{"properties":{"location":{"type":"string","description":"Weather location."}},"required":["location"]}},
             {"name":"get_stock_price","description":"Gets stock price.",
              "parameters":{"properties":{"symbol":{"type":"string","description":"Stock symbol."}},"required":["symbol"]}}]
            """;
        var expected = new JsonArray(
            "declaration:get_weather{description:<escape>Gets weather information.<escape>,parameters:{properties:{location:{type:<escape>STRING<escape>,description:<escape>Weather location.<escape>}},required:[<escape>location<escape>]}}",
            "declaration:get_stock_price{description:<escape>Gets stock price.<escape>,parameters:{properties:{symbol:{type:<escape>STRING<escape>,description:<escape>Stock symbol.<escape>}},required:[<escape>symbol<escape>]}}");
        Assert.Equal(expected.ToJsonString(), FunctionGemma().FormatTools(J(tools))?.ToJsonString());
        // With use_template_for_fc_format the template formats the tools.
        AssertJson(tools, FunctionGemma(useTemplate: true).FormatTools(J(tools)));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => FunctionGemma().FormatTools(J("""{"name":"get_weather"}""")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void FunctionGemmaMessageToTemplateInput()
    {
        foreach (bool useTemplate in new[] { false, true })
        {
            var p = FunctionGemma(useTemplate: useTemplate);
            AssertJson("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""", p.MessageToTemplateInput((JsonObject)J("""{"role":"user","content":"test prompt"}""")));
            AssertJson("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""",
                p.MessageToTemplateInput((JsonObject)J("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""")));
            AssertJson("""{"role":"user"}""", p.MessageToTemplateInput((JsonObject)J("""{"role":"user"}""")));
        }
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text."}],
             "tool_calls":[{"type":"function","function":{"name":"tool1","arguments":{"x":"1"}}},
                           {"type":"function","function":{"name":"tool2","arguments":{"y":"<escape>foo<escape>"}}}]}
            """, FunctionGemma().MessageToTemplateInput((JsonObject)J("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text."}],
             "tool_calls":[{"type":"function","function":{"name":"tool1","arguments":{"x":1}}},
                           {"type":"function","function":{"name":"tool2","arguments":{"y":"foo"}}}]}
            """)));
    }

    [Theory]
    [InlineData("""[{"type":"tool_response","tool_response":{"name":"tool_1","value":{"key1":"value1","key2":"value2"}}},{"type":"tool_response","tool_response":{"name":"tool_2","value":{"key3":"value3","key4":"value4"}}}]""",
        "tool_1{key1:<escape>value1<escape>,key2:<escape>value2<escape>}", "tool_2{key3:<escape>value3<escape>,key4:<escape>value4<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"tool_name":"tool_1","value":{"key1":"value1"}}}]""", "tool_1{key1:<escape>value1<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"name":"tool_1","key1":"value1"}}]""", "tool_1{key1:<escape>value1<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"tool_name":"tool_1","key1":"value1"}}]""", "tool_1{key1:<escape>value1<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"name":"tool_1","value":"foo"}}]""", "tool_1{value:<escape>foo<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"name":"tool_1","response":"foo"}}]""", "tool_1{response:<escape>foo<escape>}")]
    [InlineData("""[{"type":"tool_response","tool_response":{"key1":"value1"}}]""", "{key1:<escape>value1<escape>}")]
    [InlineData("""{"name":"get_weather","temperature":72,"units":"Fahrenheit"}""", "get_weather{temperature:72,units:<escape>Fahrenheit<escape>}")]
    [InlineData("""{"name":"tool_1","response":{"key1":"value1"}}""", "tool_1{key1:<escape>value1<escape>}")]
    [InlineData("""[{"name":"tool_1","response":{"key1":"value1"}}]""", "tool_1{key1:<escape>value1<escape>}")]
    [InlineData("\"get_weather{temperature:72,units:<escape>Fahrenheit<escape>}\"", "get_weather{temperature:72,units:<escape>Fahrenheit<escape>}")]
    public void FunctionGemmaMessageToTemplateInputWithToolResponses(string content, params string[] texts)
    {
        var input = FunctionGemma().MessageToTemplateInput(new JsonObject { ["role"] = "tool", ["content"] = J(content) });
        var expected = new JsonObject
        {
            ["role"] = "tool",
            ["content"] = new JsonArray(texts.Select(t => (JsonNode)new JsonObject { ["type"] = "text", ["text"] = t }).ToArray()),
        };
        Assert.Equal(expected.ToJsonString(), input.ToJsonString());
    }

    // ---- Qwen 3 ----

    [Fact]
    public void Qwen3()
    {
        var plain = new Qwen3DataProcessor(new Qwen3DataProcessorConfig(), null);
        Assert.Equal("<tool_call>", plain.CodeFenceStart);
        Assert.Equal("</tool_call>", plain.CodeFenceEnd);
        Assert.Equal(["test prompt"], plain.ToInputDataVector("test prompt", [], new DataProcessorArguments()));
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""", ToMessage(plain, "test response"));
        AssertJson("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""", plain.MessageToTemplateInput((JsonObject)J("""{"role":"user","content":"test prompt"}""")));
        var p = new Qwen3DataProcessor(new Qwen3DataProcessorConfig(), Tools("""[{"type":"function","function":{"name":"func1"}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"this is text and tool call "}],
             "tool_calls":[{"type":"function","function":{"name":"func1","arguments":{"arg1":1}}}]}
            """, ToMessage(p, "this is text and tool call <tool_call>{\"name\":\"func1\",\"arguments\":{\"arg1\":1}}</tool_call>"));
    }

    // ---- LFM2 ----

    [Fact]
    public void Lfm2()
    {
        var plain = new Lfm2DataProcessor(new Lfm2DataProcessorConfig(), null);
        Assert.Equal("<|tool_call_start|>", plain.CodeFenceStart);
        Assert.Equal("<|tool_call_end|>", plain.CodeFenceEnd);
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""", ToMessage(plain, "test response"));
        var p = new Lfm2DataProcessor(new Lfm2DataProcessorConfig(), Tools("""[{"type":"function","function":{"name":"get_candidate_status"}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Checking candidate status."}],
             "tool_calls":[{"type":"function","function":{"name":"get_candidate_status","arguments":{"candidate_id":"12345"}}}]}
            """, ToMessage(p, "<|tool_call_start|>[get_candidate_status(candidate_id=\"12345\")]<|tool_call_end|>Checking candidate status."));
        AssertJson("""
            {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_candidate_status","arguments":{"candidate_id":"12345"}}}]}
            """, ToMessage(p, "<|tool_call_start|>[get_candidate_status(candidate_id=\"12345\")]<|tool_call_end|>"));
        var w = new Lfm2DataProcessor(new Lfm2DataProcessorConfig(), Tools("""[{"type":"function","function":{"name":"get_weather"}}]"""));
        AssertJson("""
            {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"London"}}},
                                              {"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris"}}}]}
            """, ToMessage(w, "<|tool_call_start|>[get_weather(location=\"London\"), get_weather(location=\"Paris\")]<|tool_call_end|>"));
    }

    [Fact]
    public void Lfm2ToInputDataVector()
    {
        var p = new Lfm2DataProcessor(new Lfm2DataProcessorConfig());
        const string prompt = "<|im_start|>user\ntest prompt<|im_end|>\n<|im_start|>assistant\ntest response<|im_end|>\n";
        var messages = (JsonArray)J("""[{"role":"user","content":"test prompt"},{"role":"assistant","content":"test response"}]""");
        var input = p.ToInputDataVector(prompt, messages, new DataProcessorArguments());
        Assert.Equal(prompt, Assert.IsType<InputText>(Assert.Single(input)).GetRawTextString());
    }

    /// <summary>An image prompt (not in upstream's test): the begin-of-image token, the image resized to the configured
    /// size, normalized and patchified without positions, then the end-of-image token.</summary>
    [Fact]
    public void Lfm2ImagePrompt()
    {
        var config = new Lfm2DataProcessorConfig
        {
            ImageHeight = 32, ImageWidth = 48, MaxNumPatches = 6, NormalizationMean = [0.5f, 0.4f, 0.3f], NormalizationStd = [0.25f, 0.5f, 0.75f],
            NormalizationRescaleFactor = 1.0f / 256,
        };
        var p = new Lfm2DataProcessor(config);
        string apple = Path.Combine(TestData.Root, "support", "preprocessor", "testdata", "apple.png");
        var messages = (JsonArray)J($$"""[{"role":"user","content":[{"type":"image","path":{{System.Text.Json.JsonSerializer.Serialize(apple)}}},{"type":"text","text":"What?"}]}]""");
        var input = p.ToInputDataVector("<|im_start|>user\n<image>What?<|im_end|>\n", messages, new DataProcessorArguments());
        Assert.Equal("<|im_start|>user\n<|image_start|> | InputImage | <|image_end|> | What?<|im_end|>\n",
            string.Join(" | ", input.Select(i => i is InputText t ? t.GetRawTextString() : i.GetType().Name)));
        var image = Assert.IsType<LiteRT.LM.Components.Preprocessor.InputImage>(input[1]);
        Assert.True(image.IsTensorBufferMap);
        Assert.Equal(["images"], image.TensorMap!.Keys);
        var images = image.TensorMap["images"];
        Assert.Equal([1, 6, 16 * 16 * 3], images.TensorType.Layout.Dimensions.ToArray());
        // (pixel / 256 - mean) / std lies in [-mean / std, (255 / 256 - mean) / std] per channel.
        var values = images.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            int ch = i % 3;
            Assert.InRange(values[i], -config.NormalizationMean[ch] / config.NormalizationStd[ch] - 1e-5f,
                (255f / 256 - config.NormalizationMean[ch]) / config.NormalizationStd[ch] + 1e-5f);
        }
        // Too many patches for max_num_patches.
        var small = new Lfm2DataProcessor(new Lfm2DataProcessorConfig { ImageHeight = 32, ImageWidth = 48, MaxNumPatches = 5 });
        var e = Assert.Throws<LiteRtLmException>(() => small.ToInputDataVector("<image>", messages, new DataProcessorArguments()));
        Assert.Equal("Number of patches (6) exceeds max_num_patches (5).", e.Message);
    }

    // ---- MiniCPM 5 ----

    [Fact]
    public void MiniCpm5()
    {
        var plain = new MiniCpm5DataProcessor(new MiniCpm5DataProcessorConfig(), null);
        Assert.Equal("<function name=", plain.CodeFenceStart);
        Assert.Equal("</function>", plain.CodeFenceEnd);
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""", ToMessage(plain, "test response"));
        var p = new MiniCpm5DataProcessor(new MiniCpm5DataProcessorConfig(), Tools("""[{"name":"get_current_weather"}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"I will call weather tool.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"get_current_weather","arguments":{"location":"Tokyo, Japan"}}}]}
            """, ToMessage(p, "I will call weather tool.\n<function name='get_current_weather'><param name=\"location\"><![CDATA[Tokyo, Japan]]></param></function>"));
        AssertJson("""
            {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_current_weather","arguments":{"location":"Tokyo"}}}]}
            """, ToMessage(p, "<function  name = \"get_current_weather\" ><param   name  =  'location' >Tokyo</param></function>"));
    }

    // ---- Qwen 4 ----

    private static ToolCallConfig CanonicalQwen4ToolCallConfig() => new()
    {
        FenceStart = "<tool_call>",
        FenceEnd = "</tool_call>",
        RegexSyntax = new ToolCallConfig.Types.RegexSyntax
        {
            ToolCallRegex = "(?s)<function=([^>\\n]+)>(.*?)</function>",
            ArgumentRegex = "(?s)<parameter=([^>\\n]+)>\\n?(.*?)\\n?</parameter>",
        },
    };

    [Fact]
    public void Qwen4DefaultsWithoutToolCallConfig()
    {
        var p = Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig(), null);
        Assert.Equal("", p.CodeFenceStart);
        Assert.Equal("", p.CodeFenceEnd);
        const string prompt = "<|im_start|>user\nHello Qwen4!<|im_end|>\n<|im_start|>assistant\n<think>\n";
        Assert.Equal([prompt], p.ToInputDataVector(prompt, (JsonArray)J("""[{"role":"user","content":"Hello Qwen4!"}]"""), new DataProcessorArguments()));
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"Hello back!"}]}""", ToMessage(p, "Hello back!"));
    }

    [Fact]
    public void Qwen4XmlToolCalls()
    {
        var crop = Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig { ToolCallConfig = CanonicalQwen4ToolCallConfig() },
            Tools("""[{"type":"function","function":{"name":"crop_region","parameters":{"type":"object","properties":{"label":{"type":"string"},"box":{"type":"array"}}}}}]"""));
        Assert.Equal("<tool_call>", crop.CodeFenceStart);
        Assert.Equal("</tool_call>", crop.CodeFenceEnd);
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Let me crop that.\n\n"}],
             "tool_calls":[{"type":"function","function":{"name":"crop_region","arguments":{"label":"  12345","box":[10,20,50,60]}}}]}
            """, ToMessage(crop, "Let me crop that.\n\n<tool_call>\n<function=crop_region>\n<parameter=label>\n  12345\n</parameter>\n<parameter=box>\n[10, 20, 50, 60]\n</parameter>\n</function>\n</tool_call>"));
        var weather = Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig { ToolCallConfig = CanonicalQwen4ToolCallConfig() },
            Tools("""[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}}}}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"\n"}],
             "tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"Tokyo","days":3}}},
                           {"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris","days":5}}}]}
            """, ToMessage(weather, "<tool_call>\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n" +
                "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>"));
    }

    [Fact]
    public void Qwen4CustomToolCallConfigAndValidation()
    {
        var custom = new ToolCallConfig
        {
            FenceStart = "<function",
            FenceEnd = "</function>",
            RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = """(?s)\s+name="([^"]+)">(.*)""", ArgumentRegex = """(?s)<param\s+name="([^"]+)">(.*?)</param>""" },
        };
        var p = Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig { ToolCallConfig = custom }, Tools("""[{"type":"function","function":{"name":"search"}}]"""));
        Assert.Equal("<function", p.CodeFenceStart);
        AssertJson("""{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"search","arguments":{"q":"qwen4"}}}]}""",
            ToMessage(p, """<function name="search"><param name="q">qwen4</param></function>"""));
        var bad = new ToolCallConfig { FenceStart = "<tool_call>", FenceEnd = "</tool_call>", RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = "(" } };
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig { ToolCallConfig = bad }, null)).Code);
        var fc = new ToolCallConfig { FenceStart = "<tool_call>", FenceEnd = "</tool_call>", FcSyntax = new ToolCallConfig.Types.FcSyntax { EscapeTag = "<escape>" } };
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => Qwen4DataProcessor.Create(new Qwen4DataProcessorConfig { ToolCallConfig = fc }, null)).Code);
    }

    /// <summary>MultiTurnRenderingIsPrefixStable: the canonical Qwen 4 template renders history as a prefix of history
    /// plus new messages, for every preserve_thinking setting.</summary>
    [Fact]
    public void Qwen4MultiTurnRenderingIsPrefixStable()
    {
        var template = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, "models", "qwen4", "chat_template.jinja")));
        const string user1 = """{"role":"user","content":[{"type":"text","text":"What is 6 * 7?"}]}""";
        const string assistant1 = """{"role":"assistant","reasoning_content":"6 * 7 = 42.","content":[{"type":"text","text":"42."}]}""";
        const string user2 = """{"role":"user","content":[{"type":"text","text":"And plus 8?"}]}""";
        const string toolCallTurn = """{"role":"assistant","reasoning_content":"I should call the tool.","content":[],"tool_calls":[{"type":"function","function":{"name":"add","arguments":{"a":42,"b":8}}}]}""";
        const string toolResult = """{"role":"tool","content":[{"type":"tool_response","name":"add","response":50}]}""";
        (string History, string New)[] cases = [($"[{user1},{assistant1}]", $"[{user2}]"), ($"[{user1},{assistant1},{user2},{toolCallTurn}]", $"[{toolResult}]")];
        foreach (string extra in new[] { "{}", """{"preserve_thinking":true}""", """{"preserve_thinking":false}""" })
            foreach (var (history, added) in cases)
            {
                string old = template.Apply(new PromptTemplateInput { Messages = J(history), AddGenerationPrompt = false, ExtraContext = J(extra) });
                var all = (JsonArray)J(history);
                foreach (var m in (JsonArray)J(added)) all.Add(m!.DeepClone());
                string full = template.Apply(new PromptTemplateInput { Messages = all, AddGenerationPrompt = true, ExtraContext = J(extra) });
                Assert.StartsWith(old, full, StringComparison.Ordinal);
            }
    }
}
