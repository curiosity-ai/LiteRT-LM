// Port of llguidance-1.9.1/tests/test_json_schema_combinations.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonSchemaCombinationsTests
{
    private const string SIMPLE_ANYOF = """{"anyOf": [{"type": "integer"}, {"type": "boolean"}]}""";
    private const string SIMPLE_ALLOF = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"properties": {"foo": {"type": "string"}}, "required": ["foo"]}, {"properties": {"bar": {"type": "integer"}}, "required": ["bar"]}]}""";
    private const string ALLOF_WITH_BASE = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "properties": {"bar": {"type": "integer"}}, "required": ["bar"], "allOf": [{"properties": {"foo": {"type": "string"}}, "required": ["foo"]}, {"properties": {"baz": {"type": "null"}}, "required": ["baz"]}]}""";

    [Theory]
    [InlineData("""42""")]
    [InlineData("""true""")]
    public void simple_anyof(string sample)
    {
        JsonSchemaCheck(SIMPLE_ANYOF, sample, true);
    }

    [Theory]
    [InlineData("""
"string"
""")]
    [InlineData("""1.2""")]
    [InlineData("""[1, 2]""")]
    public void simple_anyof_failures(string sample)
    {
        JsonSchemaCheck(SIMPLE_ANYOF, sample, false);
    }

    [Theory]
    [InlineData("""true""", true)]
    [InlineData("""42""", true)]
    [InlineData("""
"string"
""", false)]
    [InlineData("""[1, 2]""", false)]
    public void type_as_list(string sample, bool expected_pass)
    {
        // Turns out that "type" can be a list, which acts like anyOf
        var schema = """{"type": ["boolean", "integer"]}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

    [Theory]
    [InlineData("""{"foo": "hello", "bar": 42}""")]
    public void simple_allof(string sample)
    {
        JsonSchemaCheck(SIMPLE_ALLOF, sample, true);
    }

    [Theory]
    [InlineData("""{"foo": "hello"}""")]
    [InlineData("""{"bar": 42}""")]
    [InlineData("""{"foo": "hello", "bar": "not a number"}""")]
    public void simple_allof_failures(string sample)
    {
        JsonSchemaCheck(SIMPLE_ALLOF, sample, false);
    }

    [Theory]
    [InlineData("""{"bar": 2, "foo": "quux", "baz": null}""", true)]
    [InlineData("""{"foo": "quux", "baz": null}""", false)]
    [InlineData("""{"bar": 2, "baz": null}""", false)]
    [InlineData("""{"bar": 2, "foo": "quux"}""", false)]
    [InlineData("""{"bar": 2}""", false)]
    public void allof_with_base(string sample, bool expected_pass)
    {
        JsonSchemaCheck(ALLOF_WITH_BASE, sample, expected_pass);
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -35, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -35, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -35, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -35, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 0, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 0, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 0, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 0, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 29, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 29, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 29, false)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 29, false)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 35, true)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 35, true)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 35, true)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 35, true)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 381925, true)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 381925, true)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 381925, true)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 381925, true)]
    public void allof_simple_minimum(NumericBounds bound_type_1, NumericBounds bound_type_2, int value, bool expected_pass)
    {
        var b1_str = bound_type_1 == NumericBounds.Inclusive ? "minimum" : "exclusiveMinimum";
        var b2_str = bound_type_2 == NumericBounds.Inclusive ? "minimum" : "exclusiveMinimum";
        var schema = $$$"""{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{{{{JV(b1_str)}}}: 30}, {{{{JV(b2_str)}}}: 20}]}""";
        JsonSchemaCheck(schema, JV(value), expected_pass);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void allof_additionalproperties(bool additional_properties)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "properties": {"bar": {"type": "integer"}}, "additionalProperties": """ + JV(additional_properties) + "}";
        var minimal_obj = """{"bar": 2}""";
        JsonSchemaCheck(schema, minimal_obj, true);
        var extra_obj = """{"bar": 2, "foo": "quux"}""";
        JsonSchemaCheck(schema, extra_obj, additional_properties == true);
    }

    [Theory]
    [InlineData(3, false)]
    [InlineData(5, false)]
    [InlineData(9, false)]
    [InlineData(15, true)]
    [InlineData(20, false)]
    [InlineData(45, true)]
    public void allof_multipleof(int value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"multipleOf": 3}, {"multipleOf": 5}]}""";
        JsonSchemaCheck(schema, JV(value), expected_pass);
    }

    [Theory]
    [InlineData("a", true)]
    [InlineData("b", true)]
    [InlineData("", false)]
    [InlineData(" ", false)]
    public void allof_string_patterns(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"type": "string", "pattern": "\\w+"}, {"type": "string", "pattern": "\\w?"}]}""";
        JsonSchemaCheck(schema, JV(value), expected_pass);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void allof_unsatisfiable_false_schema(bool other_schema)
    {
        var schema = $$"""{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{{JV(other_schema)}}, false]}""";
        JsonErrTest(schema, "Unsatisfiable schema: schema is false");
    }

    [Fact]
    public void allof_unsatisfiable()
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"type": "integer", "minimum": 10}, {"type": "integer", "maximum": 5}]}""";
        JsonErrTest(schema, "Unsatisfiable schema: minimum (10) is greater than maximum (5)");
    }

    [Theory]
    [InlineData("""
"a"
""", false)]
    [InlineData("""
"ab"
""", true)]
    [InlineData("""1""", false)]
    [InlineData("""2""", true)]
    public void anyof_allof_nested(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "anyOf": [{"allOf": [{"type": "string"}, {"minLength": 2}]}, {"allOf": [{"type": "integer"}, {"minimum": 2}]}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""
"a"
""", false)]
    [InlineData("""
"ab"
""", true)]
    [InlineData("""1""", false)]
    [InlineData("""2""", true)]
    public void allof_anyof_nested(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"anyOf": [{"type": "string"}, {"minimum": 2}]}, {"anyOf": [{"type": "integer"}, {"minLength": 2}]}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""
"a"
""", true)]
    [InlineData("""
"b"
""", true)]
    [InlineData("""1""", false)]
    public void anyof_one_unsatisfiable(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "anyOf": [{"allOf": [{"type": "integer", "minimum": 10}, {"type": "integer", "maximum": 5}]}, {"type": "string"}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""
"a"
""", true)]
    [InlineData("""
"b"
""", true)]
    [InlineData("""1""", true)]
    [InlineData("""2.0""", false)]
    public void oneof_smoke(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "oneOf": [{"type": "string"}, {"type": "integer"}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""
"a"
""", true)]
    [InlineData("""
"b"
""", true)]
    [InlineData("""1""", false)]
    [InlineData("""3""", true)]
    public void oneof_anyof_1(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "oneOf": [{"type": "string"}, {"anyOf": [{"enum": [3, 6, 15, 30]}]}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""
"a"
""", true)]
    [InlineData("""
"b"
""", true)]
    [InlineData("""1""", false)]
    [InlineData("""3""", true)]
    public void oneof_anyof_2(string value, bool expected_pass)
    {
        // Reverses the order of the schema
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "oneOf": [{"anyOf": [{"enum": [3, 6, 15, 30]}]}, {"type": "string"}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""{"a": "hello"}""", true)]
    [InlineData("""{"a": "hello", "b": 42}""", true)]
    [InlineData("""{"a": "hello", "c": 817.2}""", true)]
    [InlineData("""{"a": "hello", "b": 42, "c": 41.3}""", false)]
    public void anyof_object_schema(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "anyOf": [{"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["a"], "additionalProperties": false}, {"type": "object", "properties": {"a": {"type": "string"}, "c": {"type": "number"}}, "required": ["a"], "additionalProperties": false}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Theory]
    [InlineData("""{"a": "hello"}""", true)]
    [InlineData("""{"a": "hello", "b": 42}""", true)]
    [InlineData("""{"a": "hello", "b": 42, "another": {}}""", true)]
    [InlineData("""{"a": "hello", "c": 817.2}""", true)]
    [InlineData("""{"a": "hello", "b": 42, "c": 41.3}""", false)]
    [InlineData("""{"a": "hello", "b": 42, "c": 41.3, "another": []}""", false)]
    public void anyof_object_schema_with_additional_properties(string value, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "anyOf": [{"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["a"], "additionalProperties": {"type": "object"}}, {"type": "object", "properties": {"a": {"type": "string"}, "c": {"type": "number"}}, "required": ["a"], "additionalProperties": {"type": "array"}}]}""";
        JsonSchemaCheck(schema, value, expected_pass);
    }

    [Fact]
    public void allof_anyof_oneof_combined()
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "allOf": [{"enum": [2, 6, 10, 30]}], "anyOf": [{"enum": [3, 6, 15, 30]}], "oneOf": [{"enum": [5, 10, 15, 30]}]}""";
        for (var i = -35; i <= 35; i++)
        {
            var value = JV(i);
            var expected_pass = i == 30;
            JsonSchemaCheck(schema, value, expected_pass);
        }
    }

}
