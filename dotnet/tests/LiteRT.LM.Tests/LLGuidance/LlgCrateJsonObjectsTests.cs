// Port of llguidance-1.9.1/tests/test_json_objects.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonObjectsTests
{
    private const string SINGLE_PROPERTY_SCHEMA = """{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}""";
    private const string MULTIPLE_PROPERTY_SCHEMA = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "required": ["a", "b"]}""";
    private const string NESTED_SCHEMA = """{"type": "object", "properties": {"name": {"type": "string"}, "info": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}, "required": ["name", "info"]}""";
    private const string OBJECT_WITH_ARRAY = """{"type": "object", "properties": {"name": {"type": "string"}, "values": {"type": "array", "items": {"type": "integer"}}}, "required": ["name", "values"]}""";
    private const string FALSE_PROPERTY = """{"type": "object", "properties": {"a": {"type": "integer"}, "b": false}, "additionalProperties": false}""";
    private const string LINKED_LIST = """{"$defs": {"A": {"properties": {"my_str": {"default": "me", "title": "My Str", "type": "string"}, "next": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "null"}]}}, "required": ["my_str", "next"], "type": "object"}}, "type": "object", "properties": {"my_list": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "null"}]}}, "required": ["my_list"]}""";

    [Theory]
    [InlineData("""{"a": 123}""")]
    [InlineData("""{"a": 0}""")]
    public void single_property(string obj)
    {
        JsonSchemaCheck(SINGLE_PROPERTY_SCHEMA, obj, true);
    }

    [Theory]
    [InlineData("""{"a": "Hello"}""")]
    [InlineData("""{"b": 0}""")]
    public void single_property_failures(string obj)
    {
        JsonSchemaCheck(SINGLE_PROPERTY_SCHEMA, obj, false);
    }

    [Theory]
    [InlineData("""{"a": 123, "b": "Hello"}""")]
    [InlineData("""{"a": 0, "b": "World"}""")]
    public void multiple_properties(string obj)
    {
        JsonSchemaCheck(MULTIPLE_PROPERTY_SCHEMA, obj, true);
    }

    [Theory]
    [InlineData("""{"a": 123}""")]
    [InlineData("""{"b": "Hello"}""")]
    [InlineData("""{"c": 1}""")]
    public void multiple_properties_failures(string obj)
    {
        JsonSchemaCheck(MULTIPLE_PROPERTY_SCHEMA, obj, false);
    }

    [Theory]
    [InlineData("""{"name": "Test", "info": {"a": 123, "b": 456}}""")]
    public void nested(string obj)
    {
        JsonSchemaCheck(NESTED_SCHEMA, obj, true);
    }

    [Theory]
    [InlineData("""{"name": "Test", "info": {"a": 123}}""")]
    [InlineData("""{"name": "Test", "info": {"a": "123", "b": 20}}""")]
    [InlineData("""{"name": "Test", "info": {"a": 123, "b": "456"}}""")]
    [InlineData("""{"name": "Test", "info": {"b": 456}}""")]
    [InlineData("""{"name": "Test", "info": {"c": 1}}""")]
    public void nested_failures(string obj)
    {
        JsonSchemaCheck(NESTED_SCHEMA, obj, false);
    }

    [Theory]
    [InlineData("""{"name": "Test", "values": [1, 2, 3]}""")]
    public void object_with_array(string obj)
    {
        JsonSchemaCheck(OBJECT_WITH_ARRAY, obj, true);
    }

    [Theory]
    [InlineData("""{"name": "Test", "values": [1, 2, "Hello"]}""")]
    [InlineData("""{"name": "Test", "values": [1.0, 2.0]}""")]
    [InlineData("""{"name": "Test"}""")]
    [InlineData("""{"values": [1, 2, 3]}""")]
    public void object_with_array_failures(string obj)
    {
        JsonSchemaCheck(OBJECT_WITH_ARRAY, obj, false);
    }

    [Theory]
    [InlineData("""{"a": 42}""")]
    public void object_false_property(string obj)
    {
        JsonSchemaCheck(FALSE_PROPERTY, obj, true);
    }

    [Theory]
    [InlineData("""{"a": 42, "b": 43}""")]
    public void object_false_property_failures(string obj)
    {
        JsonSchemaCheck(FALSE_PROPERTY, obj, false);
    }

    [Theory]
    [InlineData("""{"type": "object", "properties": {"a": {"type": "integer"}, "b": false}, "required": ["b"], "additionalProperties": false}""")]
    [InlineData("""{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": false}""")]
    public void object_unsatisfiable_schema(string schema)
    {
        JsonErrTest(schema, "Unsatisfiable schema");
    }

    [Theory]
    [InlineData("""{"my_list": null}""")]
    [InlineData("""{"my_list": {"my_str": "first", "next": null}}""")]
    [InlineData("""{"my_list": {"my_str": "first", "next": {"my_str": "second", "next": null}}}""")]
    [InlineData("""{"my_list": {"my_str": "first", "next": {"my_str": "second", "next": {"my_str": "third", "next": null}}}}""")]
    public void linked_list(string obj)
    {
        JsonSchemaCheck(LINKED_LIST, obj, true);
    }

    [Theory]
    [InlineData("""{"my_list": {"my_str": 1}}""")]
    [InlineData("""{"my_list": {"my_str": "first", "next": "second"}}""")]
    public void linked_list_failures(string obj)
    {
        JsonSchemaCheck(LINKED_LIST, obj, false);
    }

}
