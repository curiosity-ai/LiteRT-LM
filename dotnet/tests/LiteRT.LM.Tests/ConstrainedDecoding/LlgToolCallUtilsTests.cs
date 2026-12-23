// Ports of runtime/components/constrained_decoding/llg_tool_call_utils_test.cc and llguidance_schema_utils_test.cc.
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;
using static LiteRT.LM.Components.ConstrainedDecoding.LlgToolCallUtils;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class LlgToolCallUtilsTests
{
    private static ToolFormatConfig Config(string ruleSuffix, string startWrap, string endWrap, ToolFormatConfig.GenerateValueRuleFn gen,
        Func<string, string>? formatKey = null) =>
        new() { PairSeparator = ":", RuleSuffix = ruleSuffix, StartWrap = startWrap, EndWrap = endWrap, GenerateValueRule = gen, FormatKey = formatKey };

    private static readonly ToolFormatConfig.GenerateValueRuleFn ReqOpt = (_, isReq, _, _) => isReq ? "req_val" : "opt_val";

    [Fact]
    public void ExtractToolProperties_NoParameters()
    {
        var tool = JsonNode.Parse("""{"name": "get_time"}""");
        List<string> blocks = [], req = [], opt = [];
        ExtractToolProperties(tool, "get_time", Config("_args", "", "", (_, _, _, _) => "value"), blocks, req, opt);
        Assert.Empty(blocks);
        Assert.Empty(req);
        Assert.Empty(opt);
    }

    [Fact]
    public void ExtractToolProperties_WithProperties()
    {
        var tool = JsonNode.Parse("""
            {
              "name": "get_weather",
              "parameters": {
                "type": "object",
                "properties": {
                  "location": { "type": "string" },
                  "unit": { "type": "string" }
                },
                "required": ["location"]
              }
            }
            """);
        List<string> blocks = [], req = [], opt = [];
        ExtractToolProperties(tool, "get_weather", Config("-args", "{", "}", ReqOpt), blocks, req, opt);
        Assert.Equal(["get_weather-req-location: \"location\" \":\" req_val", "get_weather-opt-unit: \"unit\" \":\" opt_val"], blocks);
        Assert.Equal(["location"], req);
        Assert.Equal(["unit"], opt);
    }

    [Fact]
    public void ExtractToolProperties_IgnoresMissingAndDuplicateRequired()
    {
        var config = Config("-args", "{", "}", ReqOpt);
        {
            var tool = JsonNode.Parse("""{"name": "no_props", "parameters": {"type": "object", "required": ["missing"]}}""");
            List<string> blocks = [], req = [], opt = [];
            ExtractToolProperties(tool, "no_props", config, blocks, req, opt);
            Assert.Empty(blocks);
            Assert.Empty(req);
            Assert.Empty(opt);
        }
        {
            var tool = JsonNode.Parse("""
                {"name": "dup_req", "parameters": {"type": "object",
                  "properties": {"a": { "type": "string" }, "b": { "type": "integer" }}, "required": ["a", "missing", "a"]}}
                """);
            List<string> blocks = [], req = [], opt = [];
            ExtractToolProperties(tool, "dup_req", config, blocks, req, opt);
            Assert.Equal(["dup_req-req-a: \"a\" \":\" req_val", "dup_req-opt-b: \"b\" \":\" opt_val"], blocks);
            Assert.Equal(["a"], req);
            Assert.Equal(["b"], opt);
        }
    }

    [Fact]
    public void AppendRequiredPropertiesTest()
    {
        List<string> sequence = [];
        AppendRequiredProperties(["a", "b"], "test", sequence);
        Assert.Equal(["test-req-a", "\",\"", "test-req-b"], sequence);
    }

    [Fact]
    public void AppendOptionalPropertiesTest()
    {
        List<string> blocks = [], sequence = [];
        AppendOptionalProperties(["c", "d"], "test", blocks, sequence);
        Assert.Equal(["test-optional"], sequence);
        Assert.Equal(["test-optional: \"\" | (test-opt-c | test-opt-d) (\",\" (test-opt-c | test-opt-d))*"], blocks);
        // When required properties already populate the sequence, optional properties are prefixed with a comma.
        List<string> blocksAfterReq = [], sequenceWithReq = ["test-req-a"];
        AppendOptionalProperties(["c", "d"], "test", blocksAfterReq, sequenceWithReq);
        Assert.Equal(["test-req-a", "test-optional"], sequenceWithReq);
        Assert.Equal(["test-optional: \",\" test-opt-c test-optional | \",\" test-opt-d test-optional | \"\""], blocksAfterReq);
    }

    [Fact]
    public void IsNamedLarkSpecialTokenTest()
    {
        Assert.True(IsNamedLarkSpecialToken("<|channel>"));
        Assert.True(IsNamedLarkSpecialToken("<channel|>"));
        Assert.False(IsNamedLarkSpecialToken(""));
        Assert.False(IsNamedLarkSpecialToken("<>"));
        Assert.False(IsNamedLarkSpecialToken("channel"));
        Assert.False(IsNamedLarkSpecialToken("<|channel> | /(.|\\n)*/"));
        Assert.False(IsNamedLarkSpecialToken("<|channel\n>"));
        Assert.False(IsNamedLarkSpecialToken("<|a<b>|>"));
        // LLGuidance's <[...]> syntax compiles to wildcard / token ranges rather than a named special token.
        Assert.False(IsNamedLarkSpecialToken("<[*]>"));
        Assert.False(IsNamedLarkSpecialToken("<[0-256000]>"));
    }

    [Fact]
    public void GetTextOnlyBlockTest()
    {
        var options = new LlgConstraintsOptions { CodeFenceStart = "<|tool_call>" };
        string block = GetTextOnlyBlock(options);
        Assert.Contains(@"SAFE_TEXT : /\s{0,2}\S(.|\n)*/", block);
        // The fence is escaped, so it matches literally.
        Assert.Contains(@"/(.|\n)*<\|tool_call>(.|\n)*/", block);
        options.ChannelStart = "<|channel>";
        options.ChannelEnd = "<[*]>";
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => GetTextOnlyBlock(options)).Code);
    }

    [Fact]
    public void GetStartRuleTest()
    {
        var options = new LlgConstraintsOptions();
        Assert.Equal("start: SAFE_TEXT\n", GetStartRule(options, "SAFE_TEXT"));
        // Both channel tokens are needed.
        options.ChannelStart = "<|channel>";
        Assert.Equal("start: SAFE_TEXT\n", GetStartRule(options, "SAFE_TEXT"));
        options.ChannelEnd = "<channel|>";
        string rule = GetStartRule(options, "SAFE_TEXT");
        Assert.Contains("start: channel_block* SAFE_TEXT\n", rule);
        Assert.Contains("channel_block: <|channel> CHANNEL_TEXT? <channel|>", rule);
        // Rejects Lark injection and LLGuidance wildcard / range syntax.
        options.ChannelEnd = "<channel|> | /(.|\\n)*/";
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => GetStartRule(options, "SAFE_TEXT")).Code);
        options.ChannelStart = "<[*]>";
        options.ChannelEnd = "<channel|>";
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => GetStartRule(options, "SAFE_TEXT")).Code);
    }

    [Fact]
    public void SanitizeLarkRuleNameTest()
    {
        Assert.Equal("get_weather", SanitizeLarkRuleName("get_weather"));
        Assert.Equal("get_-uweather", SanitizeLarkRuleName("get_Weather"));
        Assert.NotEqual(SanitizeLarkRuleName("get_weather"), SanitizeLarkRuleName("get_Weather"));
        Assert.Equal("f0_-uget_weather", SanitizeLarkRuleName("f0_Get_weather"));
        Assert.Equal("get-uweather", SanitizeLarkRuleName("getWeather"));
        Assert.Equal("r---uget-uweather", SanitizeLarkRuleName("GetWeather"));
        Assert.Equal("r--_0_get_time", SanitizeLarkRuleName("_0_get_time"));
        Assert.Equal("r--0_get_time", SanitizeLarkRuleName("0_get_time"));
        Assert.Equal("get-x2dweather", SanitizeLarkRuleName("get-weather"));
        Assert.Equal("a-x2eb", SanitizeLarkRuleName("a.b"));
        Assert.Equal("r--", SanitizeLarkRuleName(""));
        Assert.NotEqual(SanitizeLarkRuleName("a_req") + "-req-" + SanitizeLarkRuleName("b"),
            SanitizeLarkRuleName("a") + "-req-" + SanitizeLarkRuleName("req_b"));
    }

    /// <summary>Property names are the caller's data, so they are escaped by default.</summary>
    [Fact]
    public void ExtractToolProperties_EscapesPropertyNames()
    {
        var tool = new JsonObject
        {
            ["name"] = "f",
            ["parameters"] = new JsonObject { ["properties"] = new JsonObject { ["a\" | \"b\\"] = new JsonObject { ["type"] = "string" } } },
        };
        List<string> blocks = [], req = [], opt = [];
        ExtractToolProperties(tool, "f", Config("-args", "{", "}", (_, _, _, _) => "value"), blocks, req, opt);
        Assert.Equal(["f-opt-a-x22-x20-x7c-x20-x22b-x5c: \"a\\\" | \\\"b\\\\\" \":\" value"], blocks);
    }

    [Fact]
    public void ExtractToolProperties_UsesFormatKey()
    {
        var tool = new JsonObject
        {
            ["name"] = "f",
            ["parameters"] = new JsonObject { ["properties"] = new JsonObject { ["k"] = new JsonObject { ["type"] = "string" } } },
        };
        List<string> blocks = [], req = [], opt = [];
        ExtractToolProperties(tool, "f", Config("-args", "{", "}", (_, _, _, _) => "value", key => $"\"'{key}'\""), blocks, req, opt);
        Assert.Equal(["f-opt-k: \"'k'\" \":\" value"], blocks);
        var e = Assert.Throws<LiteRtLmException>(() => ExtractToolProperties(tool, "f",
            Config("-args", "{", "}", (_, _, _, _) => "value", _ => throw LiteRtLmException.InvalidArgument("unsafe key")), blocks, req, opt));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void LarkStringLiteralTest()
    {
        Assert.Equal("\"get_weather\"", LarkStringLiteral("get_weather"));
        Assert.Equal("\"\"", LarkStringLiteral(""));
        // None of these needs an escape in a string literal.
        Assert.Equal("\"a/b | c* <d> 'e'\"", LarkStringLiteral("a/b | c* <d> 'e'"));
        Assert.Equal("\"caf\u00e9\"", LarkStringLiteral("caf\u00e9"));
        Assert.Equal(@"""a\""b""", LarkStringLiteral("a\"b"));
        Assert.Equal(@"""a\\b""", LarkStringLiteral(@"a\b"));
        Assert.Equal(@"""a\\\""b""", LarkStringLiteral(@"a\""b"));
        Assert.Equal(@"""a\\""", LarkStringLiteral(@"a\"));
        Assert.Equal(@"""a\nb\rc\td""", LarkStringLiteral("a\nb\rc\td"));
        // The other control characters, a NUL among them, and DEL.
        Assert.Equal(@"""a\u0000b""", LarkStringLiteral("a\0b"));
        Assert.Equal(@"""\u0001\u0008\u000c\u001f\u007f""", LarkStringLiteral("\x01\x08\x0c\x1f\x7f"));
    }

    [Fact]
    public void EscapeForLarkRegexTest()
    {
        Assert.Equal("```tool_code\\n", EscapeForLarkRegex("```tool_code\n"));
        Assert.Equal("<\\|tool_call>", EscapeForLarkRegex("<|tool_call>"));
        Assert.Equal("\\r\\t", EscapeForLarkRegex("\r\t"));
        Assert.Equal(@"\\\/\.\^\$\|\?\*\+\(\)\[\]\{\}\#\&\-\~", EscapeForLarkRegex(@"\/.^$|?*+()[]{}#&-~"));
    }
}

public sealed class LlguidanceSchemaUtilsTests
{
    /// <summary>The SimpleTokenizer of llguidance_schema_utils_test.cc.</summary>
    private static readonly SimpleByteTokenizer Tok = new(600, [
        ("<pad>", 0, true), ("<eos>", 1, true), ("<start_function_call>", 501, true), ("<end_function_call>", 502, true),
        ("<escape>", 503, true), ("<start_function_response>", 504, true), ("<div>", 505, false), ("</div>", 506, false),
    ]);

    private static readonly LlgConstraintProvider Provider = LlgConstraintProvider.Create(Tok, new LlGuidanceConfig { EosIds = [1] });

    private static LlgConstraintsOptions FcOptions(LlgConstraintMode mode) => new()
    {
        FuncallFormat = FuncallFormat.Fc,
        ConstraintMode = mode,
        CodeFenceStart = "<start_function_call>",
        CodeFenceEnd = "<end_function_call>",
        FunctionResponseStart = "<start_function_response>",
        OpenQuote = "<escape>",
        CloseQuote = "<escape>",
    };

    private static LlgConstraintsOptions PythonOptions(LlgConstraintMode mode) => new()
    {
        FuncallFormat = FuncallFormat.Python,
        CodeFenceStart = "```tool_code\n",
        CodeFenceEnd = "\n```",
        OpenQuote = "\"",
        CloseQuote = "\"",
        ConstraintMode = mode,
    };

    private static IConstraint Create(JsonNode? tools, LlgConstraintsOptions options) =>
        Provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Lark, LlguidanceSchemaUtils.CreateLarkGrammarForTools(tools, options)));

    private static bool Accepts(IConstraint constraint, string text) =>
        ConstraintTestUtil.Accepts(constraint, Tok.TextToTokenIds(text), 1, out _) == true;

    [Fact]
    public void TextOnly()
    {
        var tools = new JsonArray(JsonNode.Parse("""
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}
            """));
        var constraint = Create(tools, FcOptions(LlgConstraintMode.TextOnly));
        Assert.True(Accepts(constraint, "A normal text"));
        Assert.False(Accepts(constraint,
            "<start_function_call>call:get_weather{location:<escape>Mountain View<escape>}<end_function_call><start_function_response>"));
    }

    [Fact]
    public void PythonTextAndFunctionCalls()
    {
        var tools = new JsonArray(JsonNode.Parse("""
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": { "type": "string" }}, "required": ["location"]}}
            """));
        var constraint = Create(tools, PythonOptions(LlgConstraintMode.TextAndOrFunctionCalls));
        // Accepts text then function call.
        Assert.True(Accepts(constraint, "I will get the weather for Mountain View.\n```tool_code\nget_weather(location=\"Mountain View\")\n```"));
        // Accepts only text.
        Assert.True(Accepts(constraint, "Just some text."));
        // Accepts only function call.
        Assert.True(Accepts(constraint, "```tool_code\nget_weather(location=\"Mountain View\")\n```"));
    }

    [Fact]
    public void WrappedToolsObject()
    {
        var tools = JsonNode.Parse("""
            {"tools": [{"name": "get_weather", "parameters": {"type": "object", "properties": {"location": { "type": "string" }},
              "required": ["location"]}}]}
            """);
        var constraint = Create(tools, PythonOptions(LlgConstraintMode.FunctionCallsOnly));
        Assert.True(Accepts(constraint, "```tool_code\nget_weather(location=\"Mountain View\")\n```"));
    }

    private static LlgConstraintsOptions Apply(ToolChoice choice, LlgConstraintMode initial)
    {
        var options = new LlgConstraintsOptions { ConstraintMode = initial };
        LlguidanceSchemaUtils.ApplyToolChoiceToOptions(choice, options);
        return options;
    }

    [Fact]
    public void ApplyToolChoiceAuto()
    {
        var o = Apply(new ToolChoice.Auto(), LlgConstraintMode.FunctionCallsOnly);
        Assert.Equal(LlgConstraintMode.TextAndOrFunctionCalls, o.ConstraintMode);
        Assert.Empty(o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceNone()
    {
        var o = Apply(new ToolChoice.None(), LlgConstraintMode.TextAndOrFunctionCalls);
        Assert.Equal(LlgConstraintMode.TextOnly, o.ConstraintMode);
        Assert.Empty(o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceRequired()
    {
        var o = Apply(new ToolChoice.Required(), LlgConstraintMode.TextAndOrFunctionCalls);
        Assert.Equal(LlgConstraintMode.FunctionCallsRequired, o.ConstraintMode);
        Assert.Empty(o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceForcedFunction()
    {
        var o = Apply(new ToolChoice.ForcedFunction("get_weather"), LlgConstraintMode.TextAndOrFunctionCalls);
        Assert.Equal(LlgConstraintMode.FunctionCallsRequired, o.ConstraintMode);
        Assert.Equal(["get_weather"], o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceForcedFunctionWithoutName() =>
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.Throws<LiteRtLmException>(() => Apply(new ToolChoice.ForcedFunction(""), LlgConstraintMode.TextAndOrFunctionCalls)).Code);

    [Fact]
    public void ApplyToolChoiceAllowedTools()
    {
        var o = Apply(new ToolChoice.AllowedTools(["get_weather", "get_stock"]), LlgConstraintMode.FunctionCallsOnly);
        Assert.Equal(LlgConstraintMode.TextAndOrFunctionCalls, o.ConstraintMode);
        Assert.Equal(["get_weather", "get_stock"], o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceAllowedToolsRequired()
    {
        var o = Apply(new ToolChoice.AllowedTools(["get_weather"], required: true), LlgConstraintMode.TextAndOrFunctionCalls);
        Assert.Equal(LlgConstraintMode.FunctionCallsRequired, o.ConstraintMode);
        Assert.Equal(["get_weather"], o.AllowedFunctionNames);
    }

    [Fact]
    public void ApplyToolChoiceAllowedToolsWithoutNames() =>
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.Throws<LiteRtLmException>(() => Apply(new ToolChoice.AllowedTools([]), LlgConstraintMode.TextAndOrFunctionCalls)).Code);
}
