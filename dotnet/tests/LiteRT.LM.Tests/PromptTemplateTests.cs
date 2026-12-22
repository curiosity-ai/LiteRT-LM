// Port of runtime/components/prompt_template_test.cc.
using System.Text.Json.Nodes;
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class PromptTemplateTests
{
    private static string ComponentsTestdata(string name) => Path.Combine(TestData.Root, "runtime", "components", "testdata", name);

    private static JsonObject MessageSystem() => new() { ["role"] = "system", ["content"] = "I am The System!" };
    private static JsonObject MessageUserTextTurn1() => new() { ["role"] = "user", ["content"] = "I need help" };
    private static JsonObject MessageAssistantText() => new() { ["role"] = "assistant", ["content"] = "Hi, what can I do for you?" };
    private static JsonObject MessageUserTextTurn2() => new() { ["role"] = "user", ["content"] = "Write a poem about a cat" };

    private static JsonNode Tools() => JsonNode.Parse("""
        {
          "type": "function",
          "function": {
            "name": "GetWeather",
            "description": "Get the weather of the location.",
            "parameters": {
              "type": "object",
              "properties": {
                "location": {
                  "type": "string",
                  "description": "The location to get the weather for."
                }
              },
              "required": ["location"]
            }
          }
        }
        """)!;

    [Theory]
    [InlineData("google-gemma-3n-e2b-it")]
    [InlineData("HuggingFaceTB-SmolLM3-3B")]
    [InlineData("microsoft-Phi-4-mini-instruct")]
    [InlineData("bos-token-test")]
    public void CreateTest(string model)
    {
        var template = new PromptTemplate(File.ReadAllText(ComponentsTestdata(model + ".jinja")));
        var input = new PromptTemplateInput
        {
            Messages = new JsonArray(MessageSystem(), MessageUserTextTurn1(), MessageAssistantText(), MessageUserTextTurn2()),
            Tools = new JsonArray(Tools()),
            AddGenerationPrompt = true,
            ExtraContext = new JsonObject { ["enable_thinking"] = false },
            Now = new DateTimeOffset(2025, 7, 29, 12, 0, 0, TimeSpan.Zero),
        };
        string rendered = template.Apply(input);
        Assert.Equal(File.ReadAllText(ComponentsTestdata(model + "-jinja-golden.txt")), rendered);
    }

    [Theory]
    [InlineData("{{ '  hello  '.strip() }}", "hello")]
    [InlineData("{{ '  hello  '.lstrip() }}", "hello  ")]
    [InlineData("{{ '  hello  '.rstrip() }}", "  hello")]
    [InlineData("{{ 'ohelloo'.strip('o') }}", "hell")]
    [InlineData("{{ 'ohelloo'.lstrip('o') }}", "helloo")]
    [InlineData("{{ 'ohelloo'.rstrip('o') }}", "ohell")]
    public void StripReplacementTest(string source, string expected) =>
        Assert.Equal(expected, new PromptTemplate(source).Apply(new PromptTemplateInput()));

    [Fact]
    public void Qwen3MultiTurnTemplateRenderingTest()
    {
        var template = new PromptTemplate(File.ReadAllText(Path.Combine(TestData.Root, "models", "qwen3", "chat_template.jinja")));
        static JsonObject Msg(string role, string text) =>
            new() { ["role"] = role, ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text }) };
        foreach (bool enableThinking in new[] { true, false })
        {
            var oldInput = new PromptTemplateInput
            {
                Messages = new JsonArray(Msg("system", "I am The System!"), Msg("user", "I need help"), Msg("assistant", "Hi, what can I do for you?")),
                Tools = new JsonArray(Tools()),
                AddGenerationPrompt = false,
                ExtraContext = new JsonObject { ["enable_thinking"] = enableThinking },
            };
            string oldString = template.Apply(oldInput);
            var newInput = new PromptTemplateInput
            {
                Messages = new JsonArray(Msg("system", "I am The System!"), Msg("user", "I need help"), Msg("assistant", "Hi, what can I do for you?"),
                    Msg("user", "Write a poem about a cat")),
                Tools = new JsonArray(Tools()),
                AddGenerationPrompt = true,
                ExtraContext = new JsonObject { ["enable_thinking"] = enableThinking },
            };
            string newString = template.Apply(newInput);
            Assert.StartsWith(oldString, newString, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void CapabilitiesTest()
    {
        Assert.False(new PromptTemplate("{{ messages[0].content }}").Capabilities.SupportsSingleTurn);
        Assert.True(new PromptTemplate("{% if is_appending_to_prefill %}{{ message.content }}{% endif %}").Capabilities.SupportsSingleTurn);
    }

    [Fact]
    public void GenerationTagReplacementTest()
    {
        var template = new PromptTemplate("{% generation %}{{ 'hello' }}{% endgeneration %}{%- generation -%}{{ ' world' }}{%- endgeneration -%}");
        Assert.Equal("hello world", template.Apply(new PromptTemplateInput()));
    }

    [Fact]
    public void EmptyMessagesAllTestdataTemplates()
    {
        var files = Directory.GetFiles(Path.Combine(TestData.Root, "runtime", "components", "testdata"), "*.jinja").Order(StringComparer.Ordinal).ToList();
        Assert.NotEmpty(files);
        foreach (string path in files)
        {
            string content = File.ReadAllText(path);
            var template = new PromptTemplate(content);
            JsonNode syntheticTools = content.Contains("tool | trim", StringComparison.Ordinal)
                ? new JsonArray("declaration of dummy_tool")
                : JsonNode.Parse("""
                    [{"type": "function", "function": {"name": "dummy_function", "description": "A dummy function description",
                      "parameters": {"type": "object", "properties": {"param1": {"type": "string", "description": "dummy string parameter"}},
                      "required": ["param1"]}}}]
                    """)!;
            foreach (var tools in new JsonNode?[] { null, new JsonArray(), syntheticTools })
            {
                foreach (bool enableThinking in new[] { false, true })
                {
                    foreach (bool addGenerationPrompt in new[] { false, true })
                    {
                        var input = new PromptTemplateInput
                        {
                            Messages = new JsonArray(),
                            Tools = tools?.DeepClone(),
                            AddGenerationPrompt = addGenerationPrompt,
                            ExtraContext = new JsonObject { ["enable_thinking"] = enableThinking },
                        };
                        var ex = Record.Exception(() => template.Apply(input));
                        Assert.True(ex is null, $"{Path.GetFileName(path)} tools={tools?.ToJsonString() ?? "nullopt"} enable_thinking={enableThinking} add_generation_prompt={addGenerationPrompt}: {ex?.Message}");
                    }
                }
            }
        }
    }

    [Fact]
    public void NoneTestIsTrueForNull()
    {
        var template = new PromptTemplate("{% if val is none %}none{% else %}not_none{% endif %},{% if val is not none %}not_none{% else %}none{% endif %}");
        var input = new PromptTemplateInput { Messages = new JsonArray(), ExtraContext = new JsonObject { ["val"] = null } };
        Assert.Equal("none,none", template.Apply(input));
    }

    [Fact]
    public void FunctionGemmaToolCallWithNullContent()
    {
        var template = new PromptTemplate(File.ReadAllText(ComponentsTestdata("google-function-gemma-hf.jinja")));
        var input = new PromptTemplateInput
        {
            Messages = JsonNode.Parse("""
                [{"role": "user", "content": "What is the weather in Paris?"},
                 {"role": "assistant", "content": null,
                  "tool_calls": [{"type": "function", "function": {"name": "GetWeather", "arguments": {"location": "Paris"}}}]}]
                """),
            Tools = new JsonArray(Tools()),
            AddGenerationPrompt = false,
        };
        Assert.Contains("<start_function_call>call:GetWeather{location:<escape>Paris<escape>}<end_function_call>", template.Apply(input));
    }

    [Fact]
    public void GetUndeclaredVariables()
    {
        var template = new PromptTemplate(
            "{% set ns = namespace(x=None, flag=True) %}"
            + "{% for m in messages %}{{ m.content }}{% endfor %}"
            + "{% if enable_thinking | default(False) %}{{ reasoning_effort }}{% endif %}"
            + "{{ strftime_now('%Y') }}"
            + "{% if false %}{{ raise_exception('err') }}{{ custom_var }}{% endif %}");
        Assert.Equal(["custom_var", "enable_thinking", "messages", "reasoning_effort"], template.GetUndeclaredVariables());
    }

    [Fact]
    public void GetUndeclaredVariablesErrors()
    {
        var e = Assert.Throws<LiteRtLmException>(() => new PromptTemplate("{% if messages %}").GetUndeclaredVariables());
        Assert.Equal(StatusCode.Internal, e.Code);
        // Port note: upstream's moved-from check (FailedPrecondition) has no C# equivalent; templates are not movable.
    }

    [Fact]
    public void MapGetMethodSupportsMissingDefaultNullAndNested()
    {
        var template = new PromptTemplate(
            "{%- if not enable_thinking | default(true) -%}[no_think]{%- endif -%}"
            + "{%- for message in messages -%}"
            + "{{ message.get('role', '') }}:"
            + "{{ message.get('content', '') }}:"
            + "{% if message.get('nullable', 'fallback') is none %}null{% else %}val{% endif %}:"
            + "{{ message.get('missing_key') is none }}:"
            + "{%- for tool in message.get('tools', []) -%}"
            + "{{ tool.get('function', tool).get('name', 'unnamed') }},"
            + "{%- endfor -%}"
            + "{%- endfor -%}");
        var input = new PromptTemplateInput
        {
            Messages = JsonNode.Parse("""
                [{"role": "assistant", "content": "hello", "nullable": null,
                  "tools": [{"type": "function", "function": {"name": "GetWeather"}}, {}]}]
                """),
            AddGenerationPrompt = false,
            ExtraContext = new JsonObject { ["enable_thinking"] = false },
        };
        Assert.Equal("[no_think]assistant:hello:null:True:GetWeather,unnamed,", template.Apply(input));
    }

    [Fact]
    public void MapGetMethodErrorsAndUndeclaredVariables()
    {
        var withGet = new PromptTemplate("{% for m in messages %}{{ m.get('content', fallback_text) }}{% endfor %}");
        Assert.Equal(["fallback_text", "messages"], withGet.GetUndeclaredVariables());

        var input = new PromptTemplateInput
        {
            Messages = JsonNode.Parse("""[{"role": "user"}]"""),
            ExtraContext = new JsonObject { ["items"] = new JsonArray(1, 2) },
        };
        foreach (string source in new[]
                 {
                     "{{ messages[0].get() }}", "{{ messages[0].get('a', 'b', 'c') }}", "{{ messages[0].get('a', default='b') }}",
                     "{{ items.get('a') }}",
                 })
        {
            var e = Assert.Throws<LiteRtLmException>(() => new PromptTemplate(source).Apply(input));
            Assert.Equal(StatusCode.Internal, e.Code);
        }
    }
}
