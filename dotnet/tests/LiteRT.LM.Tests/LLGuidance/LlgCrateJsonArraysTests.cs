// Port of llguidance-1.9.1/tests/test_json_arrays.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonArraysTests
{
    private const string INTEGER_ARRAY = """{"type": "array", "items": {"type": "integer"}}""";
    private const string BOOLEAN_ARRAY = """{"type": "array", "items": {"type": "boolean"}}""";
    private const string LENGTH_CONSTRAINED_ARRAY = """{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4}""";
    private const string NESTED_ARRAY = """{"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}""";
    private const string ARRAY_OF_OBJECTS = """{"type": "array", "items": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}""";
    private const string SIMPLE_PREFIXED_ARRAY = """{"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}], "items": {"type": "boolean"}}""";
    private const string SIMPLE_PREFIXED_ARRAY_FIXED = """{"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}], "items": false}""";
    private const string SIMPLE_PREFIXED_ARRAY_LENGTH_CONSTRAINED = """{"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}], "items": {"type": "boolean"}, "minItems": 2, "maxItems": 4}""";

    [Theory]
    [InlineData("""[]""")]
    [InlineData("""[1]""")]
    [InlineData("""[1, 2, 3]""")]
    public void array_integer(string sample_array)
    {
        JsonSchemaCheck(INTEGER_ARRAY, sample_array, true);
    }

    [Theory]
    [InlineData("""[1, "Hello"]""")]
    [InlineData("""[true, false]""")]
    [InlineData("""[1.0, 3.0]""")]
    public void array_integer_failures(string sample_array)
    {
        JsonSchemaCheck(INTEGER_ARRAY, sample_array, false);
    }

    [Theory]
    [InlineData("""[]""")]
    [InlineData("""[true]""")]
    [InlineData("""[false]""")]
    [InlineData("""[false, true]""")]
    public void array_boolean(string sample_array)
    {
        JsonSchemaCheck(BOOLEAN_ARRAY, sample_array, true);
    }

    [Theory]
    [InlineData("""[true, 0]""")]
    [InlineData("""[false, 1]""")]
    [InlineData("""[1.0, 0.0]""")]
    public void array_boolean_failures(string sample_array)
    {
        JsonSchemaCheck(BOOLEAN_ARRAY, sample_array, false);
    }

    [Theory]
    [InlineData("""[1, 2]""")]
    [InlineData("""[1, 2, 3]""")]
    [InlineData("""[1, 2, 3, 4]""")]
    public void array_length_constraints(string sample_array)
    {
        JsonSchemaCheck(LENGTH_CONSTRAINED_ARRAY, sample_array, true);
    }

    [Theory]
    [InlineData("""[]""")]
    [InlineData("""[1]""")]
    [InlineData("""[1, 2, 3, 4, 5]""")]
    public void array_length_failures(string sample_array)
    {
        JsonSchemaCheck(LENGTH_CONSTRAINED_ARRAY, sample_array, false);
    }

    [Fact]
    public void array_length_bad_constraints()
    {
        JsonErrTest("""{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 1}""", "Unsatisfiable schema: minItems (2) is greater than maxItems (1)");
    }

    [Theory]
    [InlineData("""[]""")]
    [InlineData("""[[1]]""")]
    [InlineData("""[[1], []]""")]
    [InlineData("""[[], [1]]""")]
    [InlineData("""[[1, 2], [3, 4]]""")]
    [InlineData("""[[0], [1, 2, 3]]""")]
    [InlineData("""[[0], [1, 2, 3], [4, 5]]""")]
    public void nested_array(string sample_array)
    {
        JsonSchemaCheck(NESTED_ARRAY, sample_array, true);
    }

    [Theory]
    [InlineData("""[[1, "Hello"]]""")]
    [InlineData("""[[true, false]]""")]
    [InlineData("""[[1.0, 2.0]]""")]
    [InlineData("""[[1], [2.0]]""")]
    public void nested_array_failures(string sample_array)
    {
        JsonSchemaCheck(NESTED_ARRAY, sample_array, false);
    }

    [Theory]
    [InlineData("""[]""")]
    [InlineData("""[{"a": 1}]""")]
    [InlineData("""[{"a": 1}, {"a": 2}]""")]
    public void array_of_objects(string sample_array)
    {
        JsonSchemaCheck(ARRAY_OF_OBJECTS, sample_array, true);
    }

    [Theory]
    [InlineData("""[{"b": 1}]""")]
    [InlineData("""[{"a": "Hello"}]""")]
    [InlineData("""[{"a": 1}, {"b": 2}]""")]
    public void array_of_objects_failures(string sample_array)
    {
        JsonSchemaCheck(ARRAY_OF_OBJECTS, sample_array, false);
    }

    [Theory]
    [InlineData("""["Hello", 42]""")]
    [InlineData("""["Cruel", 817.2, true]""")]
    [InlineData("""["World", 41.3, false, true, false]""")]
    public void array_with_prefix_items(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY, sample_array, true);
    }

    [Theory]
    [InlineData("""[41.3]""")]
    [InlineData("""["Hello", 42, 41.3]""")]
    [InlineData("""["Hello", 42, true, "Not a boolean"]""")]
    public void array_with_prefix_items_failures(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY, sample_array, false);
    }

    [Theory]
    [InlineData("""["A"]""")]
    [InlineData("""["B", 42]""")]
    public void array_with_prefix_items_fixed(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY_FIXED, sample_array, true);
    }

    [Theory]
    [InlineData("""["Hello", 42, true]""")]
    [InlineData("""[41.3]""")]
    public void array_with_prefix_items_fixed_failures(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY_FIXED, sample_array, false);
    }

    [Theory]
    [InlineData("""["Hello", 3.13]""")]
    [InlineData("""["World", 817.2, false]""")]
    [InlineData("""["Test", 1.0, true, false]""")]
    public void array_with_prefix_items_length_constrained(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY_LENGTH_CONSTRAINED, sample_array, true);
    }

    [Theory]
    [InlineData("""["Hello"]""")]
    [InlineData("""["Hello", 41.3, false, true, true]""")]
    [InlineData("""[817.2, false]""")]
    public void array_with_prefix_items_length_constrained_failures(string sample_array)
    {
        JsonSchemaCheck(SIMPLE_PREFIXED_ARRAY_LENGTH_CONSTRAINED, sample_array, false);
    }

}
