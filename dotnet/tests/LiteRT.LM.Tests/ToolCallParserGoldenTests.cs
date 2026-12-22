// Golden tests of the tool-call parsers (Components/ToolUse) against upstream's Rust fc / python / json parsers,
// recorded by tools/golden/make_tool_call_golden.py.
using System.Text.Json;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ToolUse;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ToolCallParserGoldenTests
{
    private static readonly JsonArray Golden = (JsonArray)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "tool_use", "parsers.json")))!;

    public static IEnumerable<object[]> Cases() => Enumerable.Range(0, Golden.Count).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(int index)
    {
        var c = (JsonObject)Golden[index]!;
        string syntax = (string)c["syntax"]!, text = (string)c["text"]!;
        Func<string, JsonArray> parse = syntax switch
        {
            "fc" => FcParser.Parse,
            "python" => PythonParser.Parse,
            _ => JsonToolCallParser.Parse,
        };
        if (!(bool)c["ok"]!)
        {
            Assert.Throws<FormatException>(() => parse(text));
            return;
        }
        var actual = parse(text);
        AssertJsonEqual(c["tool_calls"], actual, $"{syntax}: {text}");
    }

    /// <summary>Compares JSON values like nlohmann would see them: same kinds, key order, strings, and numbers with the
    /// same value and integer-ness.</summary>
    internal static void AssertJsonEqual(JsonNode? expected, JsonNode? actual, string context)
    {
        switch (expected)
        {
            case null:
                Assert.True(actual is null, $"{context}: expected null, got {actual?.ToJsonString()}");
                break;
            case JsonObject eo:
            {
                var ao = Assert.IsType<JsonObject>(actual);
                Assert.Equal(eo.Select(p => p.Key).ToList(), ao.Select(p => p.Key).ToList());
                foreach (var (k, v) in eo) AssertJsonEqual(v, ao[k], context + "." + k);
                break;
            }
            case JsonArray ea:
            {
                var aa = Assert.IsType<JsonArray>(actual);
                Assert.Equal(ea.Count, aa.Count);
                for (int i = 0; i < ea.Count; i++) AssertJsonEqual(ea[i], aa[i], context + $"[{i}]");
                break;
            }
            case JsonValue ev:
            {
                var av = Assert.IsAssignableFrom<JsonValue>(actual);
                var ek = ev.GetValueKind();
                Assert.Equal(ek, av.GetValueKind());
                if (ek == JsonValueKind.Number)
                {
                    string raw = ev.ToJsonString();
                    bool eInt = !raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E');
                    bool aInt = av.TryGetValue(out long _) || av.TryGetValue(out int _);
                    Assert.True(eInt == aInt, $"{context}: integer-ness of {raw} vs {av.ToJsonString()}");
                    Assert.Equal(double.Parse(raw, System.Globalization.CultureInfo.InvariantCulture),
                        double.Parse(av.ToJsonString(), System.Globalization.CultureInfo.InvariantCulture));
                }
                else Assert.Equal(ev.ToJsonString(), av.ToJsonString());
                break;
            }
        }
    }
}
