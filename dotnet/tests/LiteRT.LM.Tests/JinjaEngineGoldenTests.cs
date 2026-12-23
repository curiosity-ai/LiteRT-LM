// Golden tests of the C# minijinja (Components/Jinja) on minijinja 3.1.0's own template tests: the inputs of its
// test_vm snapshot test (minijinja/tests/inputs/*, with the refs/ templates they load), rendered by upstream's
// environment (runtime/components/rust/minijinja_template.rs) and recorded by tools/golden/make_jinja_golden.py.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components;
using LiteRT.LM.Components.Jinja;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class JinjaEngineGoldenTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "jinja", "minijinja_engine.json")))!;

    public static IEnumerable<object[]> Cases() =>
        ((JsonArray)Golden["cases"]!).Select(c => new object[] { (string)c!["name"]! });

    private static string StripLocation(string error) => Regex.Replace(error, @" \(in [^)]*:\d+\)$", "");

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name)
    {
        var c = (JsonObject)((JsonArray)Golden["cases"]!).First(x => (string)x!["name"]! == name)!;
        string output;
        try
        {
            // Like the recording tool: the referenced templates first, then the template under its file name.
            var env = new JinjaEnvironment();
            foreach (var (refName, refSource) in (JsonObject)c["templates"]!) env.AddTemplate(refName, (string)refSource!);
            env.AddTemplate(name, (string)c["source"]!);
            output = JinjaInterpreter.Render(env, name, PromptTemplate.FromJson(c["inputs"]));
        }
        catch (JinjaException e)
        {
            Assert.False((bool)c["ok"]!, $"unexpected error: {e.Message}");
            Assert.Equal(StripLocation((string)c["error"]!), e.Message);
            return;
        }
        Assert.True((bool)c["ok"]!, $"expected error: {c["error"]}");
        Assert.Equal((string)c["content"]!, output);
    }
}
