// Port-only conversation tests of constrained decoding: outputs are grammar-valid, byte-level BPE vocabularies get
// spaces and newlines through the constraints (issue #3510, which the engine goldens' wheel predates), the default tool
// call constraint parses into tool calls, and unconstrained decoding is unchanged by the constraint machinery.
using System.Text.Json;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class ConstrainedConversationTests
{
    private static Engine.Engine CreateEngine(string relPath) =>
        Engine.Engine.Create(new EngineSettings { ModelPath = Path.Combine(TestData.Root, relPath), MaxNumTokens = 512 });

    private static ConversationConfig Config(bool constrained, ConstraintProviderConfig? provider, JsonNode? tools = null) => new()
    {
        SessionConfig = new SessionConfig
        {
            SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
        },
        EnableConstrainedDecoding = constrained,
        ConstraintProviderConfig = provider,
        Preface = tools is null ? null : new JsonPreface { Tools = tools },
    };

    private static string Text(JsonObject reply) => string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

    [Fact]
    public void ByteLevelBpeVocabularyGetsSpacesAndNewlines()
    {
        using var engine = CreateEngine("runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm");
        foreach (var (regex, max) in new[] { ("a b", 8), ("x\ny", 8), ("[a-z]{2,6} [a-z]{2,6}\n[0-9]{2}", 24) })
        {
            var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, Config(true, new LlGuidanceConfig()));
            var reply = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Hello" },
                new OptionalArgs { MaxOutputTokens = max, DecodingConstraint = new LlGuidanceConstraintArg(LlgConstraintType.Regex, regex) });
            Assert.Matches("^(" + regex + ")$", Text(reply));
        }
    }

    [Fact]
    public void JsonSchemaRepliesParseAndFollowTheSchema()
    {
        using var engine = CreateEngine("runtime/testdata/fake_gemma4.litertlm");
        const string schema = """
            {"type": "object", "properties": {"name": {"type": "string", "maxLength": 6}, "tags": {"type": "array",
             "items": {"type": "string", "enum": ["a", "b"]}, "maxItems": 2}, "ok": {"type": "boolean"}},
             "required": ["name", "tags", "ok"], "additionalProperties": false, "x-guidance": {"whitespace_flexible": false}}
            """;
        foreach (string prompt in new[] { "Hello", "Name?", "Tell me a story." })
        {
            var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, Config(true, new LlGuidanceConfig()));
            var reply = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = prompt },
                new OptionalArgs { MaxOutputTokens = 64, DecodingConstraint = new LlGuidanceConstraintArg(LlgConstraintType.JsonSchema, schema) });
            var obj = Assert.IsType<JsonObject>(JsonNode.Parse(Text(reply)));
            Assert.Equal(["name", "tags", "ok"], obj.Select(kv => kv.Key).ToArray());
            Assert.True(((string)obj["name"]!).Length <= 6);
            Assert.All((JsonArray)obj["tags"]!, t => Assert.Contains((string)t!, new[] { "a", "b" }));
            Assert.Contains(obj["ok"]!.GetValueKind(), new[] { JsonValueKind.True, JsonValueKind.False });
        }
    }

    private static readonly JsonNode WeatherTools = JsonNode.Parse("""
        [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
          "properties": {"location": {"type": "string", "enum": ["Paris", "Rome"]}, "days": {"type": "integer"}}, "required": ["location"]}}}]
        """)!;

    /// <summary>With "required", the Gemma 4-style model's reply is an FC tool call that the processor parses.</summary>
    [Fact]
    public void RequiredToolChoiceYieldsAParsedToolCall()
    {
        using var engine = CreateEngine("dotnet/tests/golden/constrained_decoding/gemma4_tools_test.litertlm");
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, Config(true, null, WeatherTools.DeepClone()));
        var reply = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Weather?" },
            new OptionalArgs { MaxOutputTokens = 64, ToolChoice = new ToolChoice.Required() });
        // The grammar allows one or more calls.
        var calls = (JsonArray)reply["tool_calls"]!;
        Assert.NotEmpty(calls);
        foreach (var call in calls)
        {
            Assert.Equal("get_weather", (string)call!["function"]!["name"]!);
            Assert.Contains((string)call["function"]!["arguments"]!["location"]!, new[] { "Paris", "Rome" });
        }
    }

    /// <summary>Enabling constrained decoding on a processor without tool call constraints (generic) or without tools
    /// leaves decoding unchanged.</summary>
    [Fact]
    public void UnconstrainedDecodingIsUnchanged()
    {
        foreach (string model in new[] { "runtime/testdata/test_lm.litertlm", "runtime/testdata/fake_gemma4.litertlm" })
        {
            using var engine = CreateEngine(model);
            string Reply(ConversationConfig config) => Text(LiteRT.LM.Conversation.Conversation.Create(engine, config)
                .SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Hello" }, new OptionalArgs { MaxOutputTokens = 12 }));
            string plain = Reply(Config(false, null));
            Assert.Equal(plain, Reply(Config(true, new LlGuidanceConfig())));
            Assert.Equal(plain, Reply(Config(true, null)));
        }
    }

    [Fact]
    public void ToolChoiceParse()
    {
        Assert.IsType<ToolChoice.Auto>(ToolChoice.Parse(JsonValue.Create("auto")));
        Assert.IsType<ToolChoice.None>(ToolChoice.Parse(JsonValue.Create("none")));
        Assert.IsType<ToolChoice.Required>(ToolChoice.Parse(JsonValue.Create("required")));
        Assert.Equal("f", Assert.IsType<ToolChoice.ForcedFunction>(ToolChoice.Parse(JsonNode.Parse("""{"type": "function", "function": {"name": "f"}}"""))).Name);
        var allowed = Assert.IsType<ToolChoice.AllowedTools>(ToolChoice.Parse(JsonNode.Parse(
            """{"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "g"}}]}}""")));
        Assert.True(allowed.IsRequired);
        Assert.Equal(["g"], allowed.Names);
        var e = Assert.Throws<LiteRtLmException>(() => ToolChoice.Parse(JsonValue.Create("sometimes")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.StartsWith("Unsupported tool_choice: \"sometimes\". Expected", e.Message);
    }
}
