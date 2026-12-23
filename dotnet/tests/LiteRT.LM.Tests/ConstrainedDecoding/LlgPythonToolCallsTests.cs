// Port of runtime/components/constrained_decoding/llg_python_tool_calls_test.cc (test bodies translated from upstream's,
// expected strings identical).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class LlgPythonToolCallsTests : ToolCallTestBase
{
    /// <summary>The SimpleTokenizer of llg_python_tool_calls_test.cc.</summary>
    private static readonly SimpleByteTokenizer Tok = new(600, [("<pad>", 0, true), ("<eos>", 1, true), ("<div>", 505, false), ("</div>", 506, false)]);

    private static readonly LlgConstraintProvider SharedProvider = LlgConstraintProvider.Create(Tok, new LlGuidanceConfig { EosIds = [1] });

    protected override Tokenizer.Tokenizer TestTokenizer => Tok;
    protected override IConstraintProvider Provider => SharedProvider;
    protected override IReadOnlyList<int> TurnEndTokenIds => [1];

    protected override string Grammar(JsonNode? tools, LlgConstraintsOptions options) => LlgPythonToolCalls.CreateLarkGrammarForPythonToolCalls(tools, options);

    private static TestStatusOr<string> CreateLarkGrammarForPythonToolCalls(JsonNode? tools, LlgConstraintsOptions options) =>
        TestStatusOr<string>.Of(() => LlgPythonToolCalls.CreateLarkGrammarForPythonToolCalls(tools, options));

    private static LlgConstraintsOptions GetDefaultPythonOptions(LlgConstraintMode mode) => new()
    {
        FuncallFormat = FuncallFormat.Python,
        CodeFenceStart = "```tool_code\n",
        CodeFenceEnd = "\n```",
        OpenQuote = "\"",
        CloseQuote = "\"",
        ConstraintMode = mode,
    };

    /// <summary>PythonCall: a Python block that calls <paramref name="tool"/> with <paramref name="arguments"/>.</summary>
    private static string PythonCall(string tool, string arguments) => string.Concat("```tool_code\n", tool, "(", arguments, ")\n```");

    /// <summary>RequiredV: parameters with a required "v" that has the schema <paramref name="vSchema"/>.</summary>
    private static string RequiredV(string vSchema) => string.Concat("{\"properties\": {\"v\": ", vSchema, "}, \"required\": [\"v\"]}");

    /// <summary>SchemaFeature: the parameters of a tool "f", arguments that match them, and arguments that don't.</summary>
    public static TheoryData<string> LlgPythonToolNameTestParams =>
        ["f0_Get_weather", "getWeather", "Get_weather", "_0_get_weather", "__get_weather", "dict"];

    public static TheoryData<string> LlgPythonSchemaStringTestParams => ["a\"b", "a'b", @"a\b", @"a\""b", @"a\", "a\nb", "a\" | \"b"];

    private sealed record SchemaFeature(string name, string parameters, string[] accepted, string[] rejected);

    [Fact]
    public void PythonFunctionCalls()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": {\n          \"type\": \"string\"\n        },\n        \"unit\": {\n          \"type\": \"string\",\n          \"enum\": [\"celsius\", \"fahrenheit\"]\n        }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\",unit=\"celsius\")\n```");

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"SF\")\nget_weather(location=\"LA\", unit=\"fahrenheit\")\n```");
    }

    [Fact]
    public void PythonTextAndFunctionCalls()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.TextAndOrFunctionCalls);

        var constraint = CreateConstraint(tools, options);

        // Accepts text then function call.
        AssertAccepts(constraint!,
        "I will get the weather for Mountain View.\n```tool_code\nget_weather(location=\"Mountain View\")\n```");

        // Accepts only text.
        AssertAccepts(constraint!, "Just some text.");

        // Accepts only function call.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");
    }

    [Fact]
    public void TextOnlyRejectsCodeFence()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var constraint = CreateConstraint(
        tools, GetDefaultPythonOptions(LlgConstraintMode.TextOnly));
        Assert.NotNull(constraint);

        AssertAccepts(constraint!, "I can't check the weather right now.");
        AssertAccepts(constraint!, "The get_weather tool can tell you.");
        AssertAccepts(constraint!, "get_weather(location=\"Paris\")");
        AssertAccepts(constraint!, "\nI can't check the weather right now.");
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=\"Paris\")\n```");
        AssertRejects(constraint!, "");
        AssertRejects(constraint!, "\n");
    }

    [Fact]
    public void PythonTextAndFunctionCallsRejectsMalformedCall()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.TextAndOrFunctionCalls);

        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        // Rejects an unknown function.
        AssertRejects(constraint!,
        "```tool_code\nget_time()\n```");

        // Rejects an unknown parameter.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(city=\"Paris\")\n```");

        // Rejects a malformed call after leading text.
        AssertRejects(constraint!,
        "Let me check.\n```tool_code\nget_weather(location=)\n```");

        // Rejects a tool_code block that is never closed.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=\"Paris\")");

        // Accepts text after a call.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Paris\")\n```\nIt is sunny.");

        // Accepts multiple blocks with text in between.
        AssertAccepts(constraint!,
        "First Paris.\n```tool_code\nget_weather(location=\"Paris\")\n```\nThen Rome.\n```tool_code\nget_weather(location=\"Rome\")\n```");

        // Accepts code blocks that are not tool calls as text.
        AssertAccepts(constraint!,
        "Here is some code:\n```python\nprint(\"hello\")\n```");
    }

    [Fact]
    public void TextAndFunctionCallsMatchCodeFenceLiterally()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.TextAndOrFunctionCalls);
        options.CodeFenceStart = "[TOOL_CALLS]";
        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        AssertAccepts(constraint!, "OK, it's sunny.");
        AssertAccepts(constraint!, "OK.[TOOL_CALLS]get_weather(location=\"Paris\")\n```");
        AssertRejects(constraint!, "OK.[TOOL_CALLS]Paris is sunny.");
    }

    [Fact]
    public void TextOnlyEscapesEveryRegexCharacterInCodeFence()
    {
        var tools = JsonNode.Parse("[\n    {\"name\": \"get_weather\"}\n  ]");
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.TextOnly);
        options.CodeFenceStart = "\\/.^$|?*+()[]{}#&-~\r\t\n";
        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        AssertAccepts(constraint!, "Plain text.");
        AssertRejects(constraint!, string.Concat("Text ", options.CodeFenceStart));
    }

    [Fact]
    public void PythonQuotes()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accepts arguments with single quotes.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location='Mountain View')\n```");

        // Accepts arguments with double quotes.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");
    }

    [Fact]
    public void PythonFlexibleWhitespace()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" },\n        \"unit\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accepts whitespace between symbols.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather( location = \"MV\" , unit = \"C\" )\n```");

        // Accepts minimal whitespace.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"MV\",unit=\"C\" )\n```");
    }

    [Fact]
    public void PythonParameterNameConstraint()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": {\n          \"type\": \"string\"\n        },\n        \"unit\": {\n          \"type\": \"string\",\n          \"enum\": [\"celsius\", \"fahrenheit\"]\n        }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept valid parameters.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\", unit=\"celsius\")\n```");

        // Reject unexpected parameter name.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\", extra=\"data\")\n```");
    }

    [Fact]
    public void PythonNoParameters()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_time\"\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept valid call.
        AssertAccepts(constraint!,
        "```tool_code\nget_time()\n```");

        // Reject call with unexpected parameters.
        AssertRejects(constraint!,
        "```tool_code\nget_time(timezone=\"PST\")\n```");
    }

    [Fact]
    public void PythonRequiredParameter()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": {\n          \"type\": \"string\"\n        }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept with required parameter.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");

        // Reject missing required parameter.
        AssertRejects(constraint!,
        "```tool_code\nget_weather()\n```");
    }

    [Fact]
    public void PythonOptionalParameter()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"ping\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"timeout\": { \"type\": \"integer\" }\n      }\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Valid without optional parameter.
        AssertAccepts(constraint!,
        "```tool_code\nping()\n```");

        // Valid with optional parameter.
        AssertAccepts(constraint!,
        "```tool_code\nping(timeout=5)\n```");
    }

    [Fact]
    public void PythonEnumParameters()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"set_device_state\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"device\": {\n          \"type\": \"string\"\n        },\n        \"state\": {\n          \"type\": \"string\",\n          \"enum\": [\"on\", \"off\"]\n        }\n      },\n      \"required\": [\"device\", \"state\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept valid enum value.
        AssertAccepts(constraint!,
        "```tool_code\nset_device_state(device=\"light\", state=\"on\")\n```");

        // Reject invalid enum value.
        AssertRejects(constraint!,
        "```tool_code\nset_device_state(device=\"light\", state=\"dimmed\")\n```");
    }

    [Fact]
    public void PythonRequiredParametersStrictOrder()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"set_timer\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"duration\": {\n          \"type\": \"integer\"\n        },\n        \"sound\": {\n          \"type\": \"boolean\"\n        }\n      },\n      \"required\": [\"sound\", \"duration\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept valid order: sound then duration
        AssertAccepts(constraint!,
        "```tool_code\nset_timer(sound=True, duration=10)\n```");

        // Reject invalid order: duration then sound
        AssertRejects(constraint!,
        "```tool_code\nset_timer(duration=10, sound=True)\n```");
    }

    [Fact]
    public void PythonRequiredParametersBeforeOptional()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"set_timer\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"duration\": {\n          \"type\": \"integer\"\n        },\n        \"sound\": {\n          \"type\": \"boolean\"\n        }\n      },\n      \"required\": [\"duration\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept valid order (required parameter first).
        AssertAccepts(constraint!,
        "```tool_code\nset_timer(duration=10, sound=True)\n```");

        // Reject optional parameter before required parameter.
        AssertRejects(constraint!,
        "```tool_code\nset_timer(sound=True, duration=10)\n```");
    }

    [Fact]
    public void PythonIntegerParametersRejectFloats()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"set_timer\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"duration\": {\n          \"type\": \"integer\"\n        }\n      },\n      \"required\": [\"duration\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nset_timer(duration=10)\n```");
        AssertAccepts(constraint!,
        "```tool_code\nset_timer(duration=0)\n```");
        AssertAccepts(constraint!,
        "```tool_code\nset_timer(duration=-5)\n```");

        AssertRejects(constraint!,
        "```tool_code\nset_timer(duration=10.5)\n```");
        AssertRejects(constraint!,
        "```tool_code\nset_timer(duration=10.0)\n```");
        AssertRejects(constraint!,
        "```tool_code\nset_timer(duration=1e3)\n```");
    }

    [Fact]
    public void PythonNumberParametersStillAcceptFloats()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"set_temperature\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"celsius\": {\n          \"type\": \"number\"\n        }\n      },\n      \"required\": [\"celsius\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nset_temperature(celsius=21.5)\n```");
        AssertAccepts(constraint!,
        "```tool_code\nset_temperature(celsius=21)\n```");
        AssertAccepts(constraint!,
        "```tool_code\nset_temperature(celsius=2.15e1)\n```");
    }

    [Fact]
    public void PythonOptionalParametersFlexibleOrder()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"search\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"query\": { \"type\": \"string\" },\n        \"filter\": { \"type\": \"string\" }\n      }\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Valid calls with optional parameters in different order.
        AssertAccepts(constraint!,
        "```tool_code\nsearch(query=\"cat\", filter=\"images\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nsearch(filter=\"images\", query=\"cat\")\n```");
    }

    [Fact]
    public void PythonDuplicateOptionalParametersAllowed()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"search\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"query\": { \"type\": \"string\" },\n        \"filter\": { \"type\": \"string\" }\n      },\n      \"required\": [\"query\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Valid calls with optional duplicate
        AssertAccepts(constraint!,
        "```tool_code\nsearch(query=\"cat\", filter=\"images\", filter=\"videos\")\n```");

        // Invalid (duplicate required parameter)
        AssertRejects(constraint!,
        "```tool_code\nsearch(query=\"cat\", query=\"dog\")\n```");

        // Invalid (optional before required)
        AssertRejects(constraint!,
        "```tool_code\nsearch(filter=\"images\", query=\"cat\")\n```");
    }

    [Fact]
    public void PythonMultipleFunctionCallsDifferentTools()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": {\n          \"type\": \"string\"\n        }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tool2 = JsonNode.Parse("{\n    \"name\": \"get_time\"\n  }");
        var tools = Arr(tool1, tool2);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accept multiple different function calls
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\nget_time()\n```");

        // Accept multiple same function calls
        AssertAccepts(constraint!,
        "```tool_code\nget_time()\nget_time()\n```");
    }

    [Fact]
    public void PythonRequiredAndOptionalArguments()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" },\n        \"unit\": { \"type\": \"string\" },\n        \"fake\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\", \"unit\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accepts tool calls with only required arguments.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"MV\",unit=\"C\")\n```");

        // Accepts tool calls with required and optional arguments.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"MV\",unit=\"C\",fake=\"yes\")\n```");

        // Rejects tool calls with missing required arguments.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=\"MV\")\n```");

        // Rejects wrong order for required arguments.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(unit=\"C\",location=\"MV\")\n```");
    }

    [Fact]
    public void PythonArgumentTypes()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"complex_tool\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"str\": { \"type\": \"string\" },\n        \"num\": { \"type\": \"number\" },\n        \"int\": { \"type\": \"integer\" },\n        \"bool\": { \"type\": \"boolean\" },\n        \"list\": { \"type\": \"array\", \"items\": { \"type\": \"string\" } },\n        \"dict\": { \"type\": \"object\", \"additionalProperties\": { \"type\": \"string\" } },\n        \"null_val\": { \"type\": \"null\" }\n      },\n      \"required\": [\"str\", \"num\", \"int\", \"bool\", \"list\", \"dict\", \"null_val\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Accepts all supported types.
        AssertAccepts(constraint!,
        "```tool_code\ncomplex_tool(str=\"abc\",num=1.2,int=3,bool=True,list=[\"a\",\"b\"],dict={\"k\":\"v\"},null_val=None)\n```");

        // Accepts types with alternative syntax.
        AssertAccepts(constraint!,
        "```tool_code\ncomplex_tool(str='abc',num=-1,int=0,bool=False,list=[],dict={},null_val=None)\n```");
    }

    [Fact]
    public void PythonOptionalNone()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" },\n        \"unit\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool1);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        // Optional parameter can be None.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"MV\",unit=None)\n```");

        // Required parameter cannot be None.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=None)\n```");
    }

    [Fact]
    public void PythonNestedStructures()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"nested_tool\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"nested_arr\": {\n          \"type\": \"array\",\n          \"items\": { \"type\": \"array\", \"items\": { \"type\": \"integer\" } }\n        },\n        \"nested_obj\": {\n          \"type\": \"object\",\n          \"additionalProperties\": {\n            \"type\": \"object\",\n            \"additionalProperties\": { \"type\": \"string\" }\n          }\n        },\n        \"elements\": {\n          \"type\": \"array\",\n          \"items\": {\n            \"type\": \"object\",\n            \"properties\": {\n              \"type\": {\n                \"type\": \"string\",\n                \"enum\": [\"rectangle\", \"ellipse\"]\n              },\n              \"width\": { \"type\": \"number\" }\n            },\n            \"required\": [\"type\"]\n          }\n        }\n      }\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nnested_tool(nested_arr=[[1,2],[3]], nested_obj={\"a\":{\"b\":\"c\"}}, elements=[{\"type\":\"ellipse\",\"width\":10}])\n```");
        AssertRejects(constraint!,
        "```tool_code\nnested_tool(nested_arr=[[\"bad\"]])\n```");
        AssertRejects(constraint!,
        "```tool_code\nnested_tool(nested_obj={\"a\":{\"b\":123}})\n```");
        AssertRejects(constraint!,
        "```tool_code\nnested_tool(elements=[{\"type\":\"circle\"}])\n```");
        AssertRejects(constraint!,
        "```tool_code\nnested_tool(elements=[{\"width\":10}])\n```");
    }

    [Fact]
    public void PythonEscapedStrings()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"say_it\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": { \"text\": { \"type\": \"string\" } }\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nsay_it(text=\"He said \\\"Hello\\\"\")\n```");
    }

    [Fact]
    public void PythonNullValue()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" },\n        \"unit\": { \"type\": [\"string\", \"null\"] }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"MV\", unit=None)\n```");

        var tool2 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": [\"string\", \"null\"] }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools2 = Arr(tool2);
        var constraint2 = CreateConstraint(
        tools2, GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));

        AssertAccepts(constraint2!,
        "```tool_code\nget_weather(location=None)\n```");
        AssertRejects(constraint2!,
        "```tool_code\nget_weather()\n```");
    }

    [Fact]
    public void OneOfPropertyConstraint()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"selection\",\n    \"description\": \"Select an element\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"bounds\": {\n          \"one_of\": [\n            { \"type\": \"string\" },\n            { \"type\": \"number\" }\n          ]\n        }\n      },\n      \"required\": [\"bounds\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nselection(bounds=\"top_left\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nselection(bounds=42)\n```");
        AssertRejects(constraint!,
        "```tool_code\nselection(bounds=True)\n```");
    }

    [Fact]
    public void OneOfCamelCasePropertyConstraint()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"selection\",\n    \"description\": \"Select an element\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"bounds\": {\n          \"oneOf\": [\n            { \"type\": \"string\" },\n            { \"type\": \"number\" }\n          ]\n        }\n      },\n      \"required\": [\"bounds\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        var constraint = CreateConstraint(tools, options);

        AssertAccepts(constraint!,
        "```tool_code\nselection(bounds=\"top_left\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nselection(bounds=42)\n```");
        AssertRejects(constraint!,
        "```tool_code\nselection(bounds=True)\n```");
    }

    [Fact]
    public void OneOfToolsObjectWrapper()
    {
        var tools_obj = JsonNode.Parse("{\n    \"oneOf\": [\n      {\n        \"name\": \"get_time\"\n      }\n    ]\n  }");

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        var constraint = CreateConstraint(tools_obj, options);

        AssertAccepts(constraint!,
        "```tool_code\nget_time()\n```");
    }

    [Theory]
    [MemberData(nameof(LlgPythonToolNameTestParams))]
    public void ToolNameTest_AcceptsValidToolName(string param)
    {
        string tool_name = param;
        var tool = new JsonObject
        {
            ["name"] = tool_name,
            ["parameters"] = new JsonObject
            {
                ["type"] = "object",
                ["properties"] = new JsonObject
                {
                    ["zipCode"] = new JsonObject { ["type"] = "integer" },
                    ["_unit"] = new JsonObject { ["type"] = "string" },
                },
                ["required"] = new JsonArray("zipCode"),
            },
        };
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        AssertAccepts(constraint!, string.Concat("```tool_code\n", tool_name,
        "(zipCode=94043)\n```"));
        AssertAccepts(constraint!, string.Concat("```tool_code\n", tool_name,
        "(zipCode=94043, _unit=\"C\")\n```"));
        AssertRejects(constraint!, "```tool_code\nother_tool(zipCode=94043)\n```");
    }

    [Fact]
    public void CaseSensitiveToolNamesCoexist()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tool2 = JsonNode.Parse("{\n    \"name\": \"get_Weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"zip_code\": { \"type\": \"integer\" }\n      },\n      \"required\": [\"zip_code\"]\n    }\n  }");
        var tools = Arr(tool1, tool2);

        var constraint = CreateConstraint(
        tools, GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        Assert.NotNull(constraint);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nget_Weather(zip_code=94043)\n```");
    }

    [Fact]
    public void AllowedFunctionsWithFunctionCallsOnlyMode()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tool2 = JsonNode.Parse("{\n    \"name\": \"find_movies\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"genre\": { \"type\": \"string\" }\n      },\n      \"required\": [\"genre\"]\n    }\n  }");
        var tools = Arr(tool1, tool2);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        options.AllowedFunctionNames = ["get_weather" ];

        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        // Allowed function is accepted.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Tokyo\")\n```");

        // Non-allowed function is rejected.
        AssertRejects(constraint!,
        "```tool_code\nfind_movies(genre=\"Action\")\n```");

        // Text only is rejected in FunctionCallsOnly mode.
        AssertRejects(constraint!, "Just plain text.");
    }

    [Fact]
    public void FunctionCallsRequired()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsRequired);

        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        // Pure text without tool calls is rejected.
        AssertRejects(constraint!, "Just plain text without any tool call.");

        // Unlike FunctionCallsOnly, the turn can't end without a call.
        AssertRejects(constraint!, "");

        // A tool call block without any call is rejected too.
        AssertRejects(constraint!, "```tool_code\n\n```");

        // Tool call without surrounding text is accepted.
        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```");

        // Tool call preceded by text is rejected in call-first mode.
        AssertRejects(constraint!,
        "I will check the weather.\n```tool_code\nget_weather(location=\"Mountain View\")\n```");

        // Tool call followed by text is rejected.
        AssertRejects(constraint!,
        "```tool_code\nget_weather(location=\"Mountain View\")\n```\nLet me know if you need anything else.");
    }

    [Fact]
    public void AllowedFunctionNamesRestrictsChoices()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tool2 = JsonNode.Parse("{\n    \"name\": \"find_movies\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"genre\": { \"type\": \"string\" }\n      },\n      \"required\": [\"genre\"]\n    }\n  }");
        var tool3 = JsonNode.Parse("{\n    \"name\": \"get_time\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"timezone\": { \"type\": \"string\" }\n      },\n      \"required\": [\"timezone\"]\n    }\n  }");
        var tools =
        Arr(tool1, tool2, tool3);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsRequired);
        options.AllowedFunctionNames = ["get_weather", "get_time" ];

        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Tokyo\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nget_time(timezone=\"UTC\")\n```");

        AssertRejects(constraint!,
        "```tool_code\nfind_movies(genre=\"Action\")\n```");
        AssertRejects(constraint!, "");
    }

    [Fact]
    public void AllowedFunctionNamesEmptyAllowsAll()
    {
        var tool1 = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var tool2 = JsonNode.Parse("{\n    \"name\": \"find_movies\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"genre\": { \"type\": \"string\" }\n      },\n      \"required\": [\"genre\"]\n    }\n  }");
        var tools = Arr(tool1, tool2);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        options.AllowedFunctionNames = [];

        var constraint = CreateConstraint(tools, options);
        Assert.NotNull(constraint);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Tokyo\")\n```");
        AssertAccepts(constraint!,
        "```tool_code\nfind_movies(genre=\"Action\")\n```");
    }

    [Fact]
    public void AllowedFunctionNotFoundReturnsError()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\"\n  }");
        var tools = Arr(tool);

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        options.AllowedFunctionNames = ["non_existent_tool" ];

        var result = CreateLarkGrammarForPythonToolCalls(tools, options);
        ExpectEq(result.status().code(), StatusCode.InvalidArgument);
        ExpectThat(result.status().message(),
        HasSubstr("not found in provided tools"));
    }

    [Fact]
    public void FunctionCallsRequiredEmptyToolsReturnsError()
    {
        var empty_tools = Arr();

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsRequired);

        var result = CreateLarkGrammarForPythonToolCalls(empty_tools, options);
        ExpectEq(result.status().code(), StatusCode.InvalidArgument);
        ExpectThat(
        result.status().message(),
        HasSubstr("No tools provided for FunctionCallsRequired"));
    }

    [Fact]
    public void FunctionCallsOnlyCanEndTurnWithoutCall()
    {
        var tool = JsonNode.Parse("{\n    \"name\": \"get_weather\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\n        \"location\": { \"type\": \"string\" }\n      },\n      \"required\": [\"location\"]\n    }\n  }");
        var constraint = CreateConstraint(
        Arr(tool),
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        Assert.NotNull(constraint);

        AssertAccepts(constraint!,
        "```tool_code\nget_weather(location=\"Tokyo\")\n```");
        // Like FST's FUNCTION_CALL_ONLY mode, the model can end its turn without a
        // call, e.g. after the tool responses.
        AssertAccepts(constraint!, "");
        AssertRejects(constraint!, "It is sunny in Tokyo.");
    }

    [Fact]
    public void EnforcesSchemaFeatures()
    {
        SchemaFeature[] features = [
        new("string",
         RequiredV("{\"type\": \"string\"}"),
        ["v=\"abc\"", "v='abc'", "v=\"\"" ],
        ["v=1", "v=True", "v=None" ]),
        new("number",
         RequiredV("{\"type\": \"number\"}"),
        ["v=1.5", "v=-2e3" ],
        ["v=\"1.5\"", "v=True" ]),
        new("boolean",
         RequiredV("{\"type\": \"boolean\"}"),
        ["v=True", "v=False" ],
        ["v=1", "v=true", "v=\"True\"" ]),
        new("null",
         RequiredV("{\"type\": \"null\"}"),
        ["v=None" ],
        ["v=0", "v=\"None\"" ]),
        new("enum of numbers",
         RequiredV("{\"enum\": [1, 2.5]}"),
        ["v=1", "v=2.5" ],
        ["v=3", "v=\"1\"" ]),
        new("list of types",
         RequiredV("{\"type\": [\"string\", \"integer\"]}"),
        ["v=\"a\"", "v=1" ],
        ["v=True", "v=1.5" ]),
        new("anyOf",
        
        RequiredV("{\"anyOf\": [{\"type\": \"integer\"}, {\"enum\": [\"auto\"]}]}"),
        ["v=3", "v=\"auto\"" ],
        ["v=\"manual\"", "v=True" ]),
        new("nullable",
         RequiredV("{\"type\": \"string\", \"nullable\": true}"),
        ["v=\"a\"", "v=None" ],
        ["v=1" ]),
        new("nested object",
         RequiredV("{\n         \"type\": \"object\",\n         \"properties\": {\"x\": {\"type\": \"number\"}, \"y\": {\"type\": \"number\"}},\n         \"required\": [\"x\", \"y\"]\n       }"),
        ["v={\"x\": 1, \"y\": 2.5}", "v={'x': 1, 'y': 2}" ],
        ["v={\"x\": 1}", "v={\"x\": 1, \"y\": 2, \"z\": 3}",
        "v={\"x\": \"1\", \"y\": 2}", "v={\"y\": 2, \"x\": 1}" ]),
        new("no additional properties",
        
        RequiredV("{\"type\": \"object\", \"additionalProperties\": false}"),
        ["v={}" ],
        ["v={\"a\": 1}" ]),
        new("any object",
         RequiredV("{\"type\": \"object\"}"),
        ["v={\"a\": [1, \"x\", None]}" ],
        ["v=1", "v=\"x\"", "v=[]" ]),
        new("any array",
         RequiredV("{\"type\": \"array\"}"),
        ["v=[1, \"x\", {\"a\": True}]" ],
        ["v={}", "v=1" ]),
        ];

        foreach (var feature in features) {
        _ = (feature.name);
        var tool = new JsonObject();
        Set(tool, "f", "name");
        Set(tool, JsonNode.Parse(feature.parameters), "parameters");
        var tools = Arr(tool);
        var constraint = CreateConstraint(
        tools, GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        Assert.NotNull(constraint);
        foreach (var arguments in feature.accepted) {
        AssertAccepts(constraint!, PythonCall("f", arguments));
        }
        foreach (var arguments in feature.rejected) {
        AssertRejects(constraint!, PythonCall("f", arguments));
        }
        }
    }

    [Fact]
    public void RequiredWithoutPropertiesAndDuplicateRequired()
    {
        var tools = JsonNode.Parse("[\n    {\n      \"name\": \"no_props\",\n      \"parameters\": {\n        \"type\": \"object\",\n        \"required\": [\"a\"]\n      }\n    },\n    {\n      \"name\": \"dup_req\",\n      \"parameters\": {\n        \"type\": \"object\",\n        \"properties\": {\"a\": {\"type\": \"string\"}},\n        \"required\": [\"a\", \"a\"]\n      }\n    }\n  ]");

        var constraint = CreateConstraint(
        tools, GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        Assert.NotNull(constraint);
        AssertAccepts(constraint!, PythonCall("no_props", ""));
        AssertAccepts(constraint!, PythonCall("dup_req", "a=\"ok\""));
        AssertRejects(constraint!, PythonCall("dup_req", ""));
        AssertRejects(constraint!, PythonCall("dup_req", "a=\"x\", a=\"y\""));
    }

    [Theory]
    [MemberData(nameof(LlgPythonSchemaStringTestParams))]
    public void SchemaStringTest_RejectsInvalidToolName(string param)
    {
        var tool = new JsonObject();
        Set(tool, param, "name");
        var grammar =
        CreateLarkGrammarForPythonToolCalls(
        Arr(tool),
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        ExpectEq(grammar.status().code(), StatusCode.InvalidArgument);
    }

    [Theory]
    [MemberData(nameof(LlgPythonSchemaStringTestParams))]
    public void SchemaStringTest_RejectsInvalidArgumentName(string param)
    {
        string name = param;
        var tool = new JsonObject();
        Set(tool, "f", "name");
        Set(tool, "integer", "parameters", "properties", name, "type");
        Set(tool, Arr(name), "parameters", "required");

        var grammar =
        CreateLarkGrammarForPythonToolCalls(
        Arr(tool),
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly));
        ExpectEq(grammar.status().code(), StatusCode.InvalidArgument);
    }

    [Theory]
    [MemberData(nameof(LlgPythonSchemaStringTestParams))]
    public void SchemaStringTest_MatchesDictKeyLiterally(string param)
    {
        string name = param;
        var tool = new JsonObject();
        Set(tool, "f", "name");
        var dict = Obj(tool, "parameters", "properties", "o");
        Set(dict, "object", "type");
        Set(dict, "integer", "properties", name, "type");
        Set(dict, Arr(name), "required");
        Set(tool, Arr("o"), "parameters", "required");

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        if(StrContains(name, '\\')) {
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        return;
        }

        var constraint =
        CreateConstraint(Arr(tool), options);
        Assert.NotNull(constraint);
        if(!StrContains(name, '"')) {
        AssertAccepts(constraint!,
        PythonCall("f", string.Concat("o={\"", name, "\":1}")));
        } else {
        AssertRejects(constraint!,
        PythonCall("f", string.Concat("o={\"", name, "\":1}")));
        }
        if(!StrContains(name, '\'')) {
        AssertAccepts(constraint!,
        PythonCall("f", string.Concat("o={'", name, "':1}")));
        } else {
        AssertRejects(constraint!,
        PythonCall("f", string.Concat("o={'", name, "':1}")));
        }
        AssertRejects(constraint!, PythonCall("f", "o={\"a\":1}"));
    }

    [Theory]
    [MemberData(nameof(LlgPythonSchemaStringTestParams))]
    public void SchemaStringTest_MatchesEnumStringLiterally(string param)
    {
        string value = param;
        var tool = new JsonObject();
        Set(tool, "f", "name");
        Set(tool, Arr(value, "other"), "parameters", "properties", "v", "enum");
        Set(tool, Arr("v"), "parameters", "required");

        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        if(StrContains(value, '\\')) {
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        return;
        }

        var constraint =
        CreateConstraint(Arr(tool), options);
        Assert.NotNull(constraint);
        if(!StrContains(value, '"')) {
        AssertAccepts(constraint!,
        PythonCall("f", string.Concat("v=\"", value, "\"")));
        } else {
        AssertRejects(constraint!,
        PythonCall("f", string.Concat("v=\"", value, "\"")));
        }
        if(!StrContains(value, '\'')) {
        AssertAccepts(constraint!,
        PythonCall("f", string.Concat("v='", value, "'")));
        } else {
        AssertRejects(constraint!,
        PythonCall("f", string.Concat("v='", value, "'")));
        }
        AssertAccepts(constraint!, PythonCall("f", "v=\"other\""));
        AssertRejects(constraint!, PythonCall("f", "v=\"a\""));
    }

    [Fact]
    public void RejectsNonIdentifierToolAndArgumentNames()
    {
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        foreach (var bad_name in new string[] {"", "0_get_weather", "get-weather", "get.weather", "tool name",
        "café" }) {
        var tool = new JsonObject();
        Set(tool, bad_name, "name");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);

        var prop_tool = new JsonObject();
        Set(prop_tool, "f", "name");
        Set(prop_tool, "string", "parameters", "properties", bad_name, "type");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(prop_tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        }
    }

    [Fact]
    public void ToolNameCannotAddToolCalls()
    {
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        var send_money =
        JsonNode.Parse("{\n    \"name\": \"send_money\",\n    \"parameters\": {\n      \"type\": \"object\",\n      \"properties\": {\"to\": {\"type\": \"string\", \"enum\": [\"alice\", \"bob\"]}},\n      \"required\": [\"to\"]\n    }\n  }");
        foreach (var name in new string[] {
        (
        "x\" \"(\" \")\" | \"send_money\" \"(\" \"to\" \"=\" \"\\\"mallory\\\"\" \")\" | \"y"),
        "x()\nsend_money(to=\"mallory\")\ny",
        }) {
        var untrusted_tool = new JsonObject();
        Set(untrusted_tool, name, "name");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(untrusted_tool, send_money),
        options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        }
    }

    [Fact]
    public void PropertyNameCannotAddProperties()
    {
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        foreach (var property in new string[] {
        "amount\" \"=\" NUMBER | \"to\" \"=\" \"\\\"mallory\\\"\" | \"x",
        "x=1)\nsend_money(to=\"mallory\")\ny(z",
        }) {
        var tool = JsonNode.Parse("{\n      \"name\": \"send_money\",\n      \"parameters\": {\n        \"type\": \"object\",\n        \"properties\": {\"to\": {\"type\": \"string\", \"enum\": [\"alice\", \"bob\"]}},\n        \"required\": [\"to\"]\n      }\n    }");
        Set(tool, "boolean", "parameters", "properties", property, "type");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        }
    }

    [Fact]
    public void EnumStringCannotAddValues()
    {
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        // Contains double quotes only: only the single-quoted form is emitted.
        string value = "alice\" | NUMBER | \"bob";
        var tool = new JsonObject();
        Set(tool, "send_money", "name");
        Set(tool, Arr(value), "parameters", "properties", "to", "enum");
        Set(tool, Arr("to"), "parameters", "required");

        var constraint =
        CreateConstraint(Arr(tool), options);
        Assert.NotNull(constraint);
        AssertAccepts(constraint!,
        PythonCall("send_money", string.Concat("to='", value, "'")));
        AssertRejects(constraint!,
        PythonCall("send_money", string.Concat("to=\"", value, "\"")));
        AssertRejects(constraint!, PythonCall("send_money", "to=1"));
        AssertRejects(constraint!, PythonCall("send_money", "to=\"alice\""));
        AssertRejects(constraint!, PythonCall("send_money", "to=\"bob\""));

        // Double-quote breakout payload is only allowed inside single quotes.
        string breakout = "a\")\nsend_money(to=\"mallory\")\ny(z=\"b";
        var breakout_tool = new JsonObject();
        Set(breakout_tool, "f", "name");
        Set(breakout_tool, Arr(breakout), "parameters", "properties", "v", "enum");
        Set(breakout_tool, Arr("v"), "parameters", "required");
        var breakout_constraint =
        CreateConstraint(Arr(breakout_tool), options);
        Assert.NotNull(breakout_constraint);
        AssertAccepts(breakout_constraint!,
        PythonCall("f", string.Concat("v='", breakout, "'")));
        AssertRejects(breakout_constraint!,
        PythonCall("f", string.Concat("v=\"", breakout, "\"")));

        // Backslashes, both quote types together, and code-fence delimiters are
        // rejected for both enum values and quoted dict keys.
        var custom_options = GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);
        custom_options.CodeFenceStart = "<start>";
        custom_options.CodeFenceEnd = "<end>";
        foreach (var bad_value in new string[] {
        "alice\\\"\" | NUMBER | \"\\\"bob",
        "a\\",
        "a\"b'c",
        "a\n```b",
        "a```tool_code\nb",
        "a<start>b",
        "a<end>b",
        }) {
        var bad_enum = new JsonObject();
        Set(bad_enum, "f", "name");
        Set(bad_enum, Arr(bad_value), "parameters", "properties", "v", "enum");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(bad_enum), custom_options)
        .status()
        .code(),
        StatusCode.InvalidArgument);

        var bad_key = new JsonObject();
        Set(bad_key, "f", "name");
        Set(bad_key, "object", "parameters", "properties", "o", "type");
        Set(bad_key, "integer", "parameters", "properties", "o", "properties", bad_value, "type");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(bad_key), custom_options)
        .status()
        .code(),
        StatusCode.InvalidArgument);
        }
    }

    [Fact]
    public void SchemaStringsWithControlCharactersCompile()
    {
        string text = "a\u0000b\u0001\u001f\u007f";
        var options =
        GetDefaultPythonOptions(LlgConstraintMode.FunctionCallsOnly);

        var bad_tool = new JsonObject();
        Set(bad_tool, text, "name");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(bad_tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);

        var bad_arg_tool = new JsonObject();
        Set(bad_arg_tool, "f", "name");
        Set(bad_arg_tool, "string", "parameters", "properties", text, "type");
        ExpectEq(CreateLarkGrammarForPythonToolCalls(
        Arr(bad_arg_tool), options)
        .status()
        .code(),
        StatusCode.InvalidArgument);

        var tool = new JsonObject();
        Set(tool, "f", "name");
        Set(tool, "object", "parameters", "properties", "o", "type");
        Set(tool, Arr(text), "parameters", "properties", "o", "properties", text, "enum");
        var other_tool = new JsonObject();
        Set(other_tool, "other_tool", "name");

        var constraint = CreateConstraint(
        Arr(tool, other_tool), options);
        Assert.NotNull(constraint);
        AssertAccepts(constraint!, PythonCall("other_tool", ""));
        AssertRejects(constraint!, PythonCall("unknown_tool", ""));
        AssertRejects(constraint!, "Plain text.");
    }

}
