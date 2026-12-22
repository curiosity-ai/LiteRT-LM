// Golden tests of PromptTemplate (runtime/components/prompt_template.cc + rust/minijinja_template.rs) against
// upstream's minijinja 3.1.0 environment, recorded by tools/golden/make_jinja_golden.py: every chat template in the
// repository under several conversations, plus feature snippets.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class PromptTemplateGoldenTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "jinja", "prompt_templates.json")))!;

    public static IEnumerable<object[]> Cases() =>
        ((JsonArray)Golden["cases"]!).Select(c => new object[] { (string)c!["name"]! });

    private static JsonObject Case(string name) =>
        (JsonObject)((JsonArray)Golden["cases"]!).First(c => (string)c!["name"]! == name)!;

    internal static PromptTemplateInput Input(JsonObject scenario)
    {
        var input = new PromptTemplateInput
        {
            Messages = scenario["messages"]?.DeepClone(),
            Tools = scenario["tools"]?.DeepClone(),
            AddGenerationPrompt = (bool)scenario["add_generation_prompt"]!,
            ExtraContext = scenario["extra_context"]?.DeepClone(),
            Now = DateTimeOffset.FromUnixTimeSeconds((long)scenario["now"]!),
            BosToken = scenario["bos_token"]?.DeepClone(),
            EosToken = scenario["eos_token"]?.DeepClone(),
        };
        return input;
    }

    /// <summary>Upstream's error text without minijinja's location suffix.</summary>
    private static string StripLocation(string error) => Regex.Replace(error, @" \(in [^)]*:\d+\)$", "");

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name)
    {
        var c = Case(name);
        string source = c["template"] is JsonNode t
            ? File.ReadAllText(Path.Combine(TestData.Root, (string)t!))
            : (string)c["source"]!;
        var template = new PromptTemplate(source);
        string? edited = (string?)c["edited_source"];
        Assert.Equal(edited ?? source, template.TemplateSource);
        Assert.Equal((bool)c["single_turn"]!, template.Capabilities.SupportsSingleTurn);
        if (c["undeclared"] is JsonArray undeclared)
            Assert.Equal(undeclared.Select(x => (string)x!).ToList(), template.GetUndeclaredVariables());
        else
            Assert.Throws<LiteRtLmException>(() => template.GetUndeclaredVariables());

        var scenario = (JsonObject)Golden["scenarios"]![(string)c["scenario"]!]!;
        var input = Input(scenario);
        if ((bool)c["ok"]!)
        {
            string output = template.Apply(input);
            Assert.Equal((string)c["content"]!, output);
        }
        else
        {
            var e = Assert.Throws<LiteRtLmException>(() => template.Apply(input));
            Assert.Equal("Failed to apply template: " + StripLocation((string)c["error"]!), e.Message);
        }
    }
}
