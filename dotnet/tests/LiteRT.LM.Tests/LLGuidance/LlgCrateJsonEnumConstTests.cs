// Port of llguidance-1.9.1/tests/test_json_enum_const.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonEnumConstTests
{

    [Fact]
    public void const_null()
    {
        // This may fall into the 'Excessive Pedantry' bin
        var schema = """{"type": "null", "const": null}""";
        JsonSchemaCheck(schema, """null""", true);
    }

    [Theory]
    [InlineData("""true""", false)]
    [InlineData("""false""", true)]
    public void const_boolean(string sample, bool expected_pass)
    {
        // Some lovely ambiguity here. The point is that this is a boolean
        // which must always be 'false'.
        var schema = """{"type": "boolean", "const": false}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

    [Theory]
    [InlineData("""{"name": "John", "age": 42}""", true)]
    [InlineData("""{"name": "Jane", "age": 42}""", false)]
    [InlineData("""{"name": "John", "age": 52}""", false)]
    [InlineData("""{"name": "John", "age": 42, "location": "USA"}""", false)]
    public void const_object(string sample, bool expected_pass)
    {
        var schema = """{"$schema": "https://json-schema.org/draft/2020-12/schema", "const": {"name": "John", "age": 42}}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

    [Theory]
    [InlineData("""{"country": "US"}""", true)]
    [InlineData("""{"country": "CA"}""", false)]
    public void const_property(string sample, bool expected_pass)
    {
        var schema = """{"properties": {"country": {"const": "US"}}}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

    [Theory]
    [InlineData("""[10]""", false)]
    [InlineData("""[10, 20]""", true)]
    [InlineData("""[10, 20, 30]""", false)]
    [InlineData("""[10, "a"]""", false)]
    public void const_array(string sample, bool expected_pass)
    {
        var schema = """{"type": "array", "const": [10, 20]}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

    [Theory]
    [InlineData("""[2, 1]""", false)]
    [InlineData("""[2, 3]""", true)]
    [InlineData("""[2, 3, true, false]""", true)]
    [InlineData("""[2, 3, 1]""", false)]
    public void array_with_const_prefix(string sample_array, bool expected_pass)
    {
        var schema = """{"type": "array", "prefixItems": [{"const": 2}, {"const": 3}], "items": {"type": "boolean"}}""";
        JsonSchemaCheck(schema, sample_array, expected_pass);
    }

    [Theory]
    [InlineData("""6""", true)]
    [InlineData("""9""", true)]
    [InlineData("""13""", true)]
    [InlineData("""42""", false)]
    public void enum_check(string sample, bool expected_pass)
    {
        var schema = """{"enum": [6, 9, 13]}""";
        JsonSchemaCheck(schema, sample, expected_pass);
    }

}
