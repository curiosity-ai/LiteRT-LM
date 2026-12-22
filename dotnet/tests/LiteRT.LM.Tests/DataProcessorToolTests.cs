// Tool-call tests of the message processors, ported from runtime/conversation/model_data_processor/
// gemma3_data_processor_test.cc, gemma4_data_processor_test.cc and generic_data_processor_test.cc. Upstream's template
// rendering tests with tools are covered by PromptTemplateGoldenTests (every repo template under tool scenarios).
using System.Text.Json.Nodes;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class DataProcessorToolTests
{
    private static JsonNode J(string json) => JsonNode.Parse(json)!;

    private static JsonObject ToMessage(ModelDataProcessor p, string text) =>
        p.ToMessage(new Responses(TaskState.Processing) { Texts = [text] }, new DataProcessorArguments());

    private static void AssertJson(string expected, JsonNode? actual) =>
        Assert.Equal(J(expected).ToJsonString(), actual?.ToJsonString());

    private static JsonPreface ToolPreface(string tools) => new() { Tools = J(tools) };

    // ---- Gemma 3 ----

    [Fact]
    public void Gemma3ToMessage() =>
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"test response"}]}""",
            ToMessage(new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null), "test response"));

    private const string Gemma3Tools = """[{"name":"tool_name","parameters":{"properties":{"x":{"type":"integer"}}}}]""";

    [Fact]
    public void Gemma3ToMessageWithToolCall()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), ToolPreface(Gemma3Tools));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":1}}}]}
            """, ToMessage(p, "This is some text.\n```tool_code\ntool_name(x=1)\n```"));
    }

    [Fact]
    public void Gemma3ToMessageWithToolCallUsingToolCodeRegex()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), ToolPreface(Gemma3Tools));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":1}}}]}
            """, ToMessage(p, "This is some text.\n```tool_code\nprint(tool_name(x=1))\n```"));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Another response.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":2,"y":"hello"}}}]}
            """, ToMessage(p, "Another response.\n```tool_code\nprint(default_api.tool_name(x=2, y=\"hello\"))\n```"));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Multiple tools.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":3,"y":"world","z":true}}},
                           {"type":"function","function":{"name":"another_tool","arguments":{}}}]}
            """, ToMessage(p, "Multiple tools.\n```tool_code\nprint(tool_name(x=3, y=\"world\", z=True))\nprint(default_api.another_tool())\n```"));
    }

    [Fact]
    public void Gemma3FormatTools()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        var formatted = p.FormatTools(J("""
            [{"type":"function","function":{"name":"get_weather","description":"Gets weather information.",
              "parameters":{"properties":{"location":{"type":"string","description":"Weather location."}},"required":["location"]}}},
             {"type":"function","function":{"name":"get_stock_price","description":"Gets stock price.",
              "parameters":{"properties":{"symbol":{"type":"string","description":"Stock symbol."}},"required":["symbol"]}}}]
            """));
        var expected = new JsonArray(
            "def get_weather(\n    location: str,\n) -> dict:\n  \"\"\"Gets weather information.\n\n  Args:\n    location: Weather location.\n  \"\"\"\n",
            "def get_stock_price(\n    symbol: str,\n) -> dict:\n  \"\"\"Gets stock price.\n\n  Args:\n    symbol: Stock symbol.\n  \"\"\"\n");
        Assert.Equal(expected.ToJsonString(), formatted?.ToJsonString());
    }

    [Fact]
    public void Gemma3FormatToolsWithInvalidInput()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        var e = Assert.ThrowsAny<LiteRtLmException>(() => p.FormatTools(J("""{"name":"get_weather"}""")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void Gemma3MessageToTemplateInput()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        AssertJson("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""",
            p.MessageToTemplateInput((JsonObject)J("""{"role":"user","content":"test prompt"}""")));
        AssertJson("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""",
            p.MessageToTemplateInput((JsonObject)J("""{"role":"user","content":[{"type":"text","text":"test prompt"}]}""")));
        AssertJson("""{"role":"user"}""", p.MessageToTemplateInput((JsonObject)J("""{"role":"user"}""")));
    }

    [Fact]
    public void Gemma3MessageToTemplateInputWithToolCalls()
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text."}],
             "tool_calls":[{"type":"function","function":{"name":"tool1","arguments":{"x":"1"}}},
                           {"type":"function","function":{"name":"tool2","arguments":{"y":"\"foo\""}}}]}
            """, p.MessageToTemplateInput((JsonObject)J("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text."}],
             "tool_calls":[{"type":"function","function":{"name":"tool1","arguments":{"x":1}}},
                           {"type":"function","function":{"name":"tool2","arguments":{"y":"foo"}}}]}
            """)));
    }

    [Theory]
    [InlineData("""{"role":"tool","content":[{"type":"tool_response","tool_response":{"key1":"value1","key2":"value2"}}]}""",
        """[{"type":"text","text":"{\"key1\": \"value1\", \"key2\": \"value2\"}"}]""")]
    [InlineData("""{"role":"tool","content":[{"type":"response","response":{"key1":"value1","key2":"value2"}}]}""",
        """[{"type":"text","text":"{\"key1\": \"value1\", \"key2\": \"value2\"}"}]""")]
    [InlineData("""{"role":"tool","content":[{"key1":"value1","key2":"value2"}]}""",
        """[{"type":"text","text":"{\"key1\": \"value1\", \"key2\": \"value2\"}"}]""")]
    [InlineData("""{"role":"tool","content":[{"type":"tool_response","tool_response":{"key1":"value1","key2":"value2"}},{"type":"response","response":{"key3":"value3","key4":"value4"}},{"key5":"value5","key6":"value6"}]}""",
        """[{"type":"text","text":"{\"key1\": \"value1\", \"key2\": \"value2\"}"},{"type":"text","text":"{\"key3\": \"value3\", \"key4\": \"value4\"}"},{"type":"text","text":"{\"key5\": \"value5\", \"key6\": \"value6\"}"}]""")]
    [InlineData("""{"role":"tool","content":{"type":"tool_response","tool_response":{"key1":"value1","key2":"value2"}}}""",
        """[{"type":"text","text":"{\"key1\": \"value1\", \"key2\": \"value2\"}"}]""")]
    [InlineData("""{"role":"tool","content":{"tool_response":{"key1":"value1"}}}""", """[{"type":"text","text":"{\"key1\": \"value1\"}"}]""")]
    [InlineData("""{"role":"tool","content":{"response":{"key2":"value2"}}}""", """[{"type":"text","text":"{\"key2\": \"value2\"}"}]""")]
    [InlineData("""{"role":"tool","content":{"key3":"value3"}}""", """[{"type":"text","text":"{\"key3\": \"value3\"}"}]""")]
    public void Gemma3MessageToTemplateInputWithToolResponse(string message, string expectedContent)
    {
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        AssertJson($$"""{"role":"tool","content":{{expectedContent}}}""", p.MessageToTemplateInput((JsonObject)J(message)));
    }

    [Fact]
    public void Gemma3RenderTemplateWithToolCalls()
    {
        var template = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, "runtime", "components", "testdata", "google-gemma-3n-e2b-it-tools.jinja")));
        var messages = (JsonArray)J("""
            [{"role":"user","content":[{"type":"text","text":"How is the weather in Paris and London?"}]},
             {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris"}}},
                                               {"type":"function","function":{"name":"get_weather","arguments":{"location":"London"}}}]},
             {"role":"tool","content":[{"type":"tool_response","tool_response":{"location":"Paris","temperature":20,"unit":"C","weather":"Sunny"}},
                                       {"type":"tool_response","tool_response":{"location":"London","temperature":15,"unit":"C","weather":"Cloudy"}}]}]
            """);
        var p = new Gemma3DataProcessor(new Gemma3DataProcessorConfig(), null);
        var inputs = new JsonArray();
        foreach (var m in messages) inputs.Add(p.MessageToTemplateInput((JsonObject)m!));
        string rendered = template.Apply(new PromptTemplateInput { Messages = inputs, AddGenerationPrompt = true });
        Assert.Equal("""
            <start_of_turn>user
            How is the weather in Paris and London?<end_of_turn>
            <start_of_turn>model
            ```tool_code
            get_weather(location="Paris")
            get_weather(location="London")
            ```<end_of_turn>
            <start_of_turn>user
            ```tool_outputs
            {"location": "Paris", "temperature": 20, "unit": "C", "weather": "Sunny"}
            {"location": "London", "temperature": 15, "unit": "C", "weather": "Cloudy"}
            ```<end_of_turn>
            <start_of_turn>model

            """.Replace("\r\n", "\n"), rendered);
    }

    // ---- Gemma 4 ----

    [Fact]
    public void Gemma4ToMessageWithToolCalls()
    {
        var p = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(),
            ToolPreface("""[{"name":"tool_name","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"This is some text.\n"}],
             "tool_calls":[{"type":"function","function":{"name":"tool_name","arguments":{"x":1}}},
                           {"type":"function","function":{"name":"tool_name","arguments":{"x":2}}}]}
            """, ToMessage(p, "This is some text.\n<|tool_call>call:tool_name{x:1}<tool_call|><|tool_call>call:tool_name{x:2}<tool_call|>"));
    }

    [Fact]
    public void Gemma4PassesToolsAndToolMessagesThrough()
    {
        var p = new Gemma4DataProcessor(new Gemma4DataProcessorConfig(), null);
        const string tools = """[{"name":"get_weather","description":"Gets weather information.","parameters":{"properties":{"location":{"type":"string","description":"Weather location."}},"required":["location"]}}]""";
        AssertJson(tools, p.FormatTools(J(tools)));
        const string calls = """{"role":"assistant","content":[{"type":"text","text":"This is some text."}],"tool_calls":[{"type":"function","function":{"name":"tool1","arguments":{"x":1}}}]}""";
        AssertJson(calls, p.MessageToTemplateInput((JsonObject)J(calls)));
        const string responses = """{"role":"tool","content":[{"type":"tool_response","tool_response":{"name":"tool_1","value":{"key1":"value1"}}}]}""";
        AssertJson(responses, p.MessageToTemplateInput((JsonObject)J(responses)));
    }

    // ---- Generic ----

    private static ToolCallConfig Fence(string start, string end) => new() { FenceStart = start, FenceEnd = end };

    [Fact]
    public void GenericToMessageWithRegexToolCall()
    {
        var tcc = Fence("<tool_call>", "</tool_call>");
        tcc.RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = "(?s)<function=([^>]+)>(.*?)</function>", ArgumentRegex = @"(?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>" };
        var p = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc }, ToolPreface("""
            [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
              "location":{"type":"string"},"zip_code":{"type":"string"},"days":{"type":"integer"}}}}}]
            """));
        Assert.Equal("<tool_call>", p.CodeFenceStart);
        Assert.Equal("</tool_call>", p.CodeFenceEnd);
        AssertJson("""
            {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"get_weather",
              "arguments":{"location":"Paris","zip_code":"12345","days":3}}}]}
            """, ToMessage(p, "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=zip_code>\n12345\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"));
    }

    [Fact]
    public void GenericToMessageWithMiniCpm5RegexToolCall()
    {
        var tcc = Fence("<function", "</function>");
        tcc.RegexSyntax = new ToolCallConfig.Types.RegexSyntax
        {
            ToolCallRegex = """(?s)\s*name\s*=\s*["']([^"']+)["']\s*>(.*)""",
            ArgumentRegex = """(?s)<param\s+name\s*=\s*["']([^"']+)["']\s*>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</param>""",
        };
        var p = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc }, ToolPreface("""
            [{"type":"function","function":{"name":"execute_code","parameters":{"type":"object","properties":{"code":{"type":"string"},"timeout":{"type":"integer"}}}}}]
            """));
        AssertJson("""
            {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"execute_code","arguments":{"code":"x < 1 && y > 2","timeout":10}}}]}
            """, ToMessage(p, """<function name="execute_code"><param name="code"><![CDATA[x < 1 && y > 2]]></param><param name="timeout">10</param></function>"""));
    }

    [Fact]
    public void GenericInvalidToolCallConfigReturnsError()
    {
        var noFence = new ToolCallConfig { RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = "(?s)<function=([^>]+)>(.*?)</function>" } };
        var noSyntax = Fence("<tool_call>", "</tool_call>");
        var oneGroup = Fence("<tool_call>", "</tool_call>");
        oneGroup.RegexSyntax = new ToolCallConfig.Types.RegexSyntax { ToolCallRegex = "<function=([^>]+)>" };
        var emptyEscape = Fence("<tool_call>", "</tool_call>");
        emptyEscape.FcSyntax = new ToolCallConfig.Types.FcSyntax();
        foreach (var c in new[] { noFence, noSyntax, oneGroup, emptyEscape })
            Assert.ThrowsAny<LiteRtLmException>(() => GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = c }, null));
    }

    [Fact]
    public void GenericToMessageWithFcToolCall()
    {
        var tcc = Fence("<|tool_call>", "<tool_call|>");
        tcc.FcSyntax = new ToolCallConfig.Types.FcSyntax { EscapeTag = "<|\"|>" };
        var p = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc },
            ToolPreface("""[{"type":"function","function":{"name":"get_weather"}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Sure."}],
             "tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"location":"Paris","days":3}}}]}
            """, ToMessage(p, "Sure.<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>,days:3}<tool_call|>"));
    }

    [Fact]
    public void GenericToMessageWithJsonToolCall()
    {
        var tcc = Fence("<tool_call>", "</tool_call>");
        tcc.JsonSyntax = new ToolCallConfig.Types.JsonSyntax();
        var p = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc },
            ToolPreface("""[{"type":"function","function":{"name":"get_weather"}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Sure."}],
             "tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]}
            """, ToMessage(p, """Sure.<tool_call>{"name":"get_weather","args":{"city":"Paris"}}</tool_call>"""));
    }

    [Fact]
    public void GenericToMessageWithTextContentConfigAndJsonPayloadMarker()
    {
        var tcc = Fence("<|message_model|>", "<|end_message|>");
        tcc.JsonSyntax = new ToolCallConfig.Types.JsonSyntax { PayloadMarker = "<|content_invoke_tool_json|>" };
        var tc = new TextContentConfig { Start = "<|message_model|><|content_text|>", End = "<|end_message|>" };
        var p = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc, TextContentConfig = tc },
            ToolPreface("""[{"type":"function","function":{"name":"get_weather"}}]"""));
        AssertJson("""
            {"role":"assistant","content":[{"type":"text","text":"Use <|content_invoke_tool_json|> carefully."}],
             "tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Tokyo"}}},
                           {"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]}
            """, ToMessage(p, "<|message_model|><|content_text|>Use <|content_invoke_tool_json|> carefully.<|end_message|>"
                + "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>"
                + "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"));
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"Partial"}]}""", ToMessage(p, "<|message_model|><|content_text|>Partial"));
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":""}]}""", ToMessage(p, ""));
        var noTools = GenericDataProcessor.Create(new GenericDataProcessorConfig { ToolCallConfig = tcc, TextContentConfig = tc }, null);
        AssertJson("""{"role":"assistant","content":[{"type":"text","text":"Hi!"}]}""",
            ToMessage(noTools, "<|message_model|><|content_text|>Hi!<|end_message|>"));
    }
}
