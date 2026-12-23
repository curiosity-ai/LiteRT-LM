// Port of llguidance-1.9.1/tests/test_json_x_guidance.rs (rstest cases as xUnit InlineData), over llg_test_utils'
// Phi-3.5 token env. serde_json_fmt's JsonFormat (whitespace_flexible_many_formats) is reproduced for the one object
// the test formats.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonXGuidanceTests
{

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", false)]
    [InlineData("{\"a\":1 ,  \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":  2}", false)]
    [InlineData("{\"a\":1,   \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":    2}", false)]
    public void test_simple_separators(string input, bool should_succeed)
    {
        var options = """{"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": false}""";
        var lark = "\n        start: %json {\n            \"x-guidance\": " + ToJson(options) + "\n        }\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", false)]
    [InlineData("{\"a\":1 ,  \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":  2}", false)]
    [InlineData("{\"a\":1,   \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":    2}", false)]
    public void test_simple_separators_with_object_schema(string input, bool should_succeed)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": false}}""";
        var lark = "\n        start: %json " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", false)]
    [InlineData("{\"a\"_ 1-\"b\"_ 2}", true)]
    [InlineData("{\"a\"_ 1-\"b\"_2}", false)]
    public void test_alternate_separators(string input, bool should_succeed)
    {
        var options = """{"item_separator": "-", "key_separator": "_ ", "whitespace_flexible": false}""";
        var lark = "\n        start: %json {\n            \"x-guidance\": " + ToJson(options) + "\n        }\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", false)]
    [InlineData("{\"a\"_ 1-\"b\"_ 2}", true)]
    [InlineData("{\"a\"_ 1-\"b\"_2}", false)]
    public void test_alternate_separators_with_object_schema(string input, bool should_succeed)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"item_separator": "-", "key_separator": "_ ", "whitespace_flexible": true}}""";
        var lark = "\n        start: %json " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", true)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", true)]
    [InlineData("{\"a\":1,   \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":    2}", false)]
    public void test_pattern_separators(string input, bool should_succeed)
    {
        var options = """{"item_separator": "\\s{0,2},\\s{0,2}", "key_separator": "\\s{0,2}:\\s{0,2}", "whitespace_flexible": false}""";
        var lark = "\n        start: %json {\n            \"x-guidance\": " + ToJson(options) + "\n        }\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", true)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", true)]
    [InlineData("{\"a\":1,   \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":    2}", true)]
    [InlineData("{\n\"a\"\n:\n1,\n\"b\"\n:\n2\n}", true)]
    [InlineData("{\n  \"a\": 1,\n  \"b\": 2\n}", true)]
    [InlineData("{\n  \"a\" : 1 , \n  \"b\" : 2\n}", true)]
    public void test_flexible_separators(string input, bool should_succeed)
    {
        var options = """{"item_separator": ",", "key_separator": ":", "whitespace_flexible": true}""";
        var lark = "\n        start: %json {\n            \"x-guidance\": " + ToJson(options) + "\n        }\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", true)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", true)]
    [InlineData("{\"a\":1,   \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":    2}", true)]
    [InlineData("{\n\"a\"\n:\n1,\n\"b\"\n:\n2\n}", true)]
    [InlineData("{\n  \"a\": 1,\n  \"b\": 2\n}", true)]
    [InlineData("{\n  \"a\" : 1 , \n  \"b\" : 2\n}", true)]
    public void test_flexible_separators_with_object_schema(string input, bool should_succeed)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"item_separator": ",", "key_separator": ":", "whitespace_flexible": true}}""";
        var lark = "\n        start: %json \n            " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\"  :  2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", false)]
    [InlineData("{\"a\": 1 , \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", false)]
    [InlineData("{\"a\":1,   \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":    2}", false)]
    [InlineData("{\n\"a\"\n:\n1,\n\"b\"\n:\n2\n}", false)]
    [InlineData("{\n\"a\"\n: \n1, \n\"b\"\n: \n2\n}", true)]
    [InlineData("{\n  \"a\":\n 1,\n  \"b\":\n 2\n}", false)]
    [InlineData("{\n  \"a\": 1,\n  \"b\": 2\n}", false)]
    [InlineData("{\n  \"a\": 1, \n  \"b\": 2\n}", true)]
    [InlineData("{\n  \"a\" : 1 , \n  \"b\" : 2\n}", true)]
    public void test_flexible_separators_with_spaces(string input, bool should_succeed)
    {
        var options = """{"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": true}""";
        var lark = "\n        start: %json {\n            \"x-guidance\": " + ToJson(options) + "\n        }\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", false)]
    [InlineData("{\"a\"  :  1 , \"b\"  :  2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", false)]
    [InlineData("{\"a\": 1 , \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", false)]
    [InlineData("{\"a\":1,   \"b\":2}", false)]
    [InlineData("{\"a\":1,\"b\":    2}", false)]
    public void test_flexible_separators_with_spaces_with_object_schema(string input, bool should_succeed)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": true}}""";
        var lark = "\n        start: %json " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    [Theory]
    [InlineData("{\"a\": 1, \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":2}", true)]
    [InlineData("{\"a\"  :  1 , \"b\":2}", true)]
    [InlineData("{\"a\"  :  1 , \"b\"  :  2}", true)]
    [InlineData("{\"a\":1 ,  \"b\":2}", true)]
    [InlineData("{\"a\": 1 , \"b\": 2}", true)]
    [InlineData("{\"a\":1,\"b\":  2}", true)]
    [InlineData("{\"a\":1,   \"b\":2}", true)]
    [InlineData("{\"a\":1,\"b\":    2}", true)]
    [InlineData("{\n\"a\"\n:\n1,\n\"b\"\n:\n2\n}", true)]
    [InlineData("{\n\"a\"\n: \n1, \n\"b\"\n: \n2\n}", true)]
    [InlineData("{\n  \"a\":\n 1,\n  \"b\":\n 2\n}", true)]
    [InlineData("{\n  \"a\": 1,\n  \"b\": 2\n}", true)]
    [InlineData("{\n  \"a\": 1, \n  \"b\": 2\n}", true)]
    [InlineData("{\n  \"a\" : 1 , \n  \"b\" : 2\n}", true)]
    [InlineData("{\n    \"a\" :  1 ,  \n    \"b\" :  2\n}", true)]
    public void flexible_whitespace_unspecified_separators(string input, bool should_succeed)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"whitespace_flexible": true}}""";
        var lark = "\n        start: %json " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, should_succeed, input, true);
    }

    public static TheoryData<int?, string?, string?> ManyFormats()
    {
        var data = new TheoryData<int?, string?, string?>();
        foreach (var desired_indent in new int?[] { null, 2, 4 })
            foreach (var comma in new[] { null, ",", ", ", " ,", " , ", " ,\n", "\n,\n" })
                foreach (var colon in new[] { null, ":", ": ", " :", " : ", " :\n", "\n:\n" })
                    data.Add(desired_indent, comma, colon);
        return data;
    }

    /// <summary>serde_json_fmt's JsonFormat::new().indent_width(desired_indent).comma(comma).colon(colon) applied to
    /// {"a": 1, "b": 2}.</summary>
    private static string FormatTarget(int? indentWidth, string? comma, string? colon)
    {
        comma ??= ",";
        colon ??= ":";
        string Indent(int level) => indentWidth is { } w ? "\n" + new string(' ', w * level) : "";
        return "{" + Indent(1) + "\"a\"" + colon + "1" + comma + Indent(1) + "\"b\"" + colon + "2" + Indent(0) + "}";
    }

    [Theory]
    [MemberData(nameof(ManyFormats))]
    public void whitespace_flexible_many_formats(int? desired_indent, string? comma, string? colon)
    {
        var object_schema = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false, "x-guidance": {"whitespace_flexible": true}}""";
        var target_str = FormatTarget(desired_indent, comma, colon);
        var lark = "\n        start: %json " + ToJson(object_schema) + "\n    ";
        LarkStrTest(lark, true, target_str, true);
    }

    [Theory]
    [InlineData("{\"a\":1}", true)]
    [InlineData("{  \"a\"  :  1  }", true)]
    [InlineData("{   \"a\":1}", false)]
    [InlineData("{\"a\":1   }", false)]
    public void whitespace_pattern_bounds_entire_gap(string input, bool should_succeed)
    {
        var schema = """{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false, "x-guidance": {"whitespace_pattern": "\\s{1,2}"}}""";
        var lark = "start: %json " + ToJson(schema);
        LarkStrTest(lark, should_succeed, input, true);
    }

}
