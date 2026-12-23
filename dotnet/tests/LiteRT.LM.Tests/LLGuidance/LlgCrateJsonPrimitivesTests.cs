// Port of llguidance-1.9.1/tests/test_json_primitives.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonPrimitivesTests
{

    [Fact]
    public void null_schema()
    {
        var schema = """{"type": "null"}""";
        JsonSchemaCheck(schema, """null""", true);
    }

    [Theory]
    [InlineData("""true""")]
    [InlineData("""1""")]
    [InlineData("""
"Hello"
""")]
    public void null_schema_failures(string sample_value)
    {
        var schema = """{"type": "null"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""false""")]
    [InlineData("""true""")]
    public void boolean(string sample_value)
    {
        var schema = """{"type": "boolean"}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""0""")]
    [InlineData("""1""")]
    [InlineData("""
"false"
""")]
    [InlineData("""
"true"
""")]
    public void boolean_failures(string sample_value)
    {
        var schema = """{"type": "boolean"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""1""")]
    [InlineData("""-1""")]
    [InlineData("""0""")]
    [InlineData("""10001""")]
    [InlineData("""-20002""")]
    public void integer(string sample_value)
    {
        var schema = """{"type": "integer"}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""1.0""")]
    [InlineData("""
"1"
""")]
    [InlineData("""-1.0""")]
    [InlineData("""
"0"
""")]
    public void integer_failures(string sample_value)
    {
        var schema = """{"type": "integer"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, -11)]
    [InlineData(NumericBounds.Inclusive, -2)]
    [InlineData(NumericBounds.Inclusive, -1)]
    [InlineData(NumericBounds.Inclusive, 0)]
    [InlineData(NumericBounds.Inclusive, 1)]
    [InlineData(NumericBounds.Inclusive, 2)]
    [InlineData(NumericBounds.Inclusive, 11)]
    [InlineData(NumericBounds.Exclusive, -11)]
    [InlineData(NumericBounds.Exclusive, -2)]
    [InlineData(NumericBounds.Exclusive, -1)]
    [InlineData(NumericBounds.Exclusive, 0)]
    [InlineData(NumericBounds.Exclusive, 1)]
    [InlineData(NumericBounds.Exclusive, 2)]
    [InlineData(NumericBounds.Exclusive, 11)]
    public void integer_lower_bound(NumericBounds bound_type, int lower_bound)
    {
        Assert.True(Math.Abs(lower_bound) < 20);
        var iterate_range = 200;
        var schema = bound_type == NumericBounds.Inclusive
            ? $$"""{"type": "integer", "minimum": {{JV(lower_bound)}}}"""
            : $$"""{"type": "integer", "exclusiveMinimum": {{JV(lower_bound)}}}""";
        for (var i = -iterate_range; i <= iterate_range; i++)
        {
            var should_pass = bound_type == NumericBounds.Inclusive ? i >= lower_bound : i > lower_bound;
            JsonSchemaCheck(schema, JV(i), should_pass);
        }
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, -11)]
    [InlineData(NumericBounds.Inclusive, -2)]
    [InlineData(NumericBounds.Inclusive, -1)]
    [InlineData(NumericBounds.Inclusive, 0)]
    [InlineData(NumericBounds.Inclusive, 1)]
    [InlineData(NumericBounds.Inclusive, 2)]
    [InlineData(NumericBounds.Inclusive, 11)]
    [InlineData(NumericBounds.Exclusive, -11)]
    [InlineData(NumericBounds.Exclusive, -2)]
    [InlineData(NumericBounds.Exclusive, -1)]
    [InlineData(NumericBounds.Exclusive, 0)]
    [InlineData(NumericBounds.Exclusive, 1)]
    [InlineData(NumericBounds.Exclusive, 2)]
    [InlineData(NumericBounds.Exclusive, 11)]
    public void integer_upper_bound(NumericBounds bound_type, int upper_bound)
    {
        Assert.True(Math.Abs(upper_bound) < 20);
        var iterate_range = 101;
        var schema = bound_type == NumericBounds.Inclusive
            ? $$"""{"type": "integer", "maximum": {{JV(upper_bound)}}}"""
            : $$"""{"type": "integer", "exclusiveMaximum": {{JV(upper_bound)}}}""";
        for (var i = -iterate_range; i <= iterate_range; i++)
        {
            var should_pass = bound_type == NumericBounds.Inclusive ? i <= upper_bound : i < upper_bound;
            JsonSchemaCheck(schema, JV(i), should_pass);
        }
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -10, -2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -10, -2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -10, -2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -10, -2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -10, -1)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -10, -1)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -10, -1)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -10, -1)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -10, 0)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -10, 0)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -10, 0)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -10, 0)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -10, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -10, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -10, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -10, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -3, -1)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -3, -1)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -3, -1)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -3, -1)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -3, 0)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -3, 0)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -3, 0)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -3, 0)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, -3, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, -3, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, -3, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, -3, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 0, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 0, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 0, 2)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 0, 2)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 0, 10)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 0, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 0, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 0, 10)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 1, 3)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 1, 3)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 1, 3)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 1, 3)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 1, 10)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 1, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 1, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 1, 10)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Inclusive, 2, 10)]
    [InlineData(NumericBounds.Inclusive, NumericBounds.Exclusive, 2, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Inclusive, 2, 10)]
    [InlineData(NumericBounds.Exclusive, NumericBounds.Exclusive, 2, 10)]
    public void integer_both_bounds(NumericBounds lower_bound_type, NumericBounds upper_bound_type, int lower_bound, int upper_bound)
    {
        Assert.True(Math.Abs(lower_bound) < 20);
        Assert.True(Math.Abs(upper_bound) < 20);
        var lb_str = lower_bound_type == NumericBounds.Inclusive ? "minimum" : "exclusiveMinimum";
        var ub_str = upper_bound_type == NumericBounds.Inclusive ? "maximum" : "exclusiveMaximum";
        var schema = $$"""{"type": "integer", {{JV(lb_str)}}: {{JV(lower_bound)}}, {{JV(ub_str)}}: {{JV(upper_bound)}}}""";
        var iterate_range = 101;
        for (var i = -iterate_range; i <= iterate_range; i++)
        {
            var should_pass = (lower_bound_type == NumericBounds.Inclusive ? i >= lower_bound : i > lower_bound) &&
                (upper_bound_type == NumericBounds.Inclusive ? i <= upper_bound : i < upper_bound);
            JsonSchemaCheck(schema, JV(i), should_pass);
        }
    }

    [Theory]
    [InlineData("minimum", "maximum")]
    [InlineData("minimum", "exclusiveMaximum")]
    [InlineData("exclusiveMinimum", "maximum")]
    [InlineData("exclusiveMinimum", "exclusiveMaximum")]
    public void integer_limits_incompatible(string min_type, string max_type)
    {
        var schema = $$"""{"type": "integer", {{JV(min_type)}}: 1, {{JV(max_type)}}: -1}""";
        var expected = $"Unsatisfiable schema: {min_type} (1) is greater than {max_type} (-1)";
        JsonErrTest(schema, expected);
    }

    [Theory]
    [InlineData("""{"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 1}""", "Unsatisfiable schema: integer interval (0, 1) contains no integer values")]
    [InlineData("""{"type": "integer", "minimum": 0.1, "maximum": 0.9}""", "Unsatisfiable schema: integer interval [0.1, 0.9] contains no integer values")]
    [InlineData("""{"type": "integer", "minimum": 0.1, "maximum": 0.9, "multipleOf": 1}""", "Unsatisfiable schema: integer interval [0.1, 0.9] contains no integer values")]
    public void integer_limits_empty(string schema, string expected)
    {
        JsonErrTest(schema, expected);
    }

    [Theory]
    [InlineData("""{"type": "integer", "exclusiveMinimum": 0, "maximum": 1}""", """1""", true)]
    [InlineData("""{"type": "integer", "exclusiveMinimum": 0, "maximum": 1}""", """0""", false)]
    [InlineData("""{"type": "integer", "minimum": 0, "exclusiveMaximum": 1}""", """0""", true)]
    [InlineData("""{"type": "integer", "minimum": 0, "exclusiveMaximum": 1}""", """1""", false)]
    public void integer_limits_singleton(string schema, string sample, bool should_pass)
    {
        JsonSchemaCheck(schema, sample, should_pass);
    }

    [Theory]
    [InlineData(-1819)]
    [InlineData(-1818)]
    [InlineData(-12)]
    [InlineData(-3)]
    [InlineData(-2)]
    [InlineData(-1)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(12)]
    [InlineData(1818)]
    [InlineData(1819)]
    public void integer_multipleof(int test_value)
    {
        const int MULTIPLE_OF = 3;
        var schema = $$"""{"type": "integer", "multipleOf": {{JV(MULTIPLE_OF)}}}""";
        JsonSchemaCheck(schema, JV(test_value), test_value % MULTIPLE_OF == 0);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void integer_both_minima(int test_value)
    {
        var schema = """{"type": "integer", "minimum": 2, "exclusiveMinimum": 1}""";
        JsonSchemaCheck(schema, JV(test_value), true);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(0)]
    [InlineData(1)]
    public void integer_both_maxima(int test_value)
    {
        var schema = """{"type": "integer", "maximum": 4, "exclusiveMaximum": 2}""";
        JsonSchemaCheck(schema, JV(test_value), true);
    }

    [Theory]
    [InlineData("""0""")]
    [InlineData("""0.0""")]
    [InlineData("""1""")]
    [InlineData("""1.0""")]
    [InlineData("""-1""")]
    [InlineData("""-1.0""")]
    [InlineData("""10001.1""")]
    [InlineData("""-20002.231""")]
    [InlineData("""8.231e2""")]
    [InlineData("""8.231e-2""")]
    [InlineData("""-1.61e28""")]
    [InlineData("""-8.4e-8""")]
    public void number(string sample_value)
    {
        var schema = """{"type": "number"}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""
"1.0"
""")]
    [InlineData("""
"1"
""")]
    [InlineData("""false""")]
    [InlineData("""
"Hello"
""")]
    public void number_failures(string sample_value)
    {
        var schema = """{"type": "number"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -100.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -11.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -5.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -1.000001)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -1.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, -2e-3)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 0.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 1e-4)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 0.99999)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 1.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 1.000001)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 10.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 12.0)]
    [InlineData(NumericBounds.Inclusive, -4.2e9, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, -11.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, -11.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, -11.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, -11.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -11.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, -11.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, -11.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -11.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, -11.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, -11.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, -11.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, -2.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, -2.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, -2.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, -2.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -2.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, -2.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, -2.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -2.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, -2.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, -2.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, -2.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, -1.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, -1.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, -1.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, -1.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -1.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, -1.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, -1.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -1.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, -1.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, -1.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, -1.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -100.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -11.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -5.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -1.000001)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -1.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, -2e-3)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 0.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 1e-4)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 0.99999)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 1.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 1.000001)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 10.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 12.0)]
    [InlineData(NumericBounds.Inclusive, -3.4e-8, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 0.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 0.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 0.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 0.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 0.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 0.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 0.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 0.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 0.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 0.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -100.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -11.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -5.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -1.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 0.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 1.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 10.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 12.0)]
    [InlineData(NumericBounds.Inclusive, 2.3e-7, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 1.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 1.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 1.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 1.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 1.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 1.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 1.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 1.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 1.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 1.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 2.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 2.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 2.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 2.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 2.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 2.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 2.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 2.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 2.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 2.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, 2.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 11.0, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 11.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, -11.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, -5.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 11.0, -1.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 11.0, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 11.0, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 11.0, 0.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 11.0, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 11.0, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 11.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 11.0, 10.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, 12.0)]
    [InlineData(NumericBounds.Inclusive, 11.0, 4.5e14)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -2.0e23)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -100.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -11.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -5.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -1.000001)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -1.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -0.9999999)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, -2e-3)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 0.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 1e-4)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 9.2e-2)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 0.99999)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 1.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 1.000001)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 10.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 12.0)]
    [InlineData(NumericBounds.Inclusive, 3.4e8, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -100.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -11.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -5.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -1.000001)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -1.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, -2e-3)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 0.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 1e-4)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 0.99999)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 1.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 1.000001)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 10.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 12.0)]
    [InlineData(NumericBounds.Exclusive, -4.2e9, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, -11.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, -11.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, -11.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, -11.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -11.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, -11.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, -11.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -11.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, -11.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, -11.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, -11.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, -2.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, -2.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, -2.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, -2.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -2.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, -2.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, -2.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -2.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, -2.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, -2.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, -2.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, -1.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, -1.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, -1.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, -1.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -1.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, -1.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, -1.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -1.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, -1.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, -1.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, -1.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -100.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -11.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -5.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -1.000001)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -1.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, -2e-3)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 0.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 1e-4)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 0.99999)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 1.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 1.000001)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 10.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 12.0)]
    [InlineData(NumericBounds.Exclusive, -3.4e-8, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 0.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 0.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 0.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 0.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 0.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 0.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 0.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 0.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 0.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 0.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -100.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -11.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -5.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -1.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 0.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 1.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 10.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 12.0)]
    [InlineData(NumericBounds.Exclusive, 2.3e-7, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 1.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 1.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 1.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 1.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 1.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 1.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 1.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 1.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 1.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 1.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 2.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 2.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 2.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 2.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 2.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 2.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 2.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 2.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 2.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 2.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, 2.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 11.0, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 11.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, -11.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, -5.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 11.0, -1.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 11.0, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 11.0, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 11.0, 0.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 11.0, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 11.0, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 11.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 11.0, 10.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, 12.0)]
    [InlineData(NumericBounds.Exclusive, 11.0, 4.5e14)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -2.0e23)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -100.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -11.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -5.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -1.000001)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -1.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -0.9999999)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, -2e-3)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 0.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 1e-4)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 9.2e-2)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 0.99999)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 1.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 1.000001)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 10.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 12.0)]
    [InlineData(NumericBounds.Exclusive, 3.4e8, 4.5e14)]
    public void number_lower_bound(NumericBounds bound_type, double lower_bound, double test_value)
    {
        var schema = bound_type == NumericBounds.Inclusive
            ? $$"""{"type": "number", "minimum": {{JV(lower_bound)}}}"""
            : $$"""{"type": "number", "exclusiveMinimum": {{JV(lower_bound)}}}""";
        var expected_pass = bound_type == NumericBounds.Inclusive ? test_value >= lower_bound : test_value > lower_bound;
        var test_json = JV(test_value);
        JsonSchemaCheck(schema, test_json, expected_pass);
    }

    [Theory]
    [InlineData(NumericBounds.Inclusive, -100.0, -100.0001)]
    [InlineData(NumericBounds.Inclusive, -100.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, -100.0, -99.999)]
    [InlineData(NumericBounds.Inclusive, -100.0, 0.9999)]
    [InlineData(NumericBounds.Inclusive, -100.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, -100.0, 1.00001)]
    [InlineData(NumericBounds.Inclusive, -100.0, 99.999)]
    [InlineData(NumericBounds.Inclusive, -100.0, 100.0)]
    [InlineData(NumericBounds.Inclusive, -100.0, 100.00001)]
    [InlineData(NumericBounds.Inclusive, 0.0, -100.0001)]
    [InlineData(NumericBounds.Inclusive, 0.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, -99.999)]
    [InlineData(NumericBounds.Inclusive, 0.0, 0.9999)]
    [InlineData(NumericBounds.Inclusive, 0.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 1.00001)]
    [InlineData(NumericBounds.Inclusive, 0.0, 99.999)]
    [InlineData(NumericBounds.Inclusive, 0.0, 100.0)]
    [InlineData(NumericBounds.Inclusive, 0.0, 100.00001)]
    [InlineData(NumericBounds.Inclusive, 1.0, -100.0001)]
    [InlineData(NumericBounds.Inclusive, 1.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, -99.999)]
    [InlineData(NumericBounds.Inclusive, 1.0, 0.9999)]
    [InlineData(NumericBounds.Inclusive, 1.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 1.00001)]
    [InlineData(NumericBounds.Inclusive, 1.0, 99.999)]
    [InlineData(NumericBounds.Inclusive, 1.0, 100.0)]
    [InlineData(NumericBounds.Inclusive, 1.0, 100.00001)]
    [InlineData(NumericBounds.Inclusive, 100.0, -100.0001)]
    [InlineData(NumericBounds.Inclusive, 100.0, -100.0)]
    [InlineData(NumericBounds.Inclusive, 100.0, -99.999)]
    [InlineData(NumericBounds.Inclusive, 100.0, 0.9999)]
    [InlineData(NumericBounds.Inclusive, 100.0, 1.0)]
    [InlineData(NumericBounds.Inclusive, 100.0, 1.00001)]
    [InlineData(NumericBounds.Inclusive, 100.0, 99.999)]
    [InlineData(NumericBounds.Inclusive, 100.0, 100.0)]
    [InlineData(NumericBounds.Inclusive, 100.0, 100.00001)]
    [InlineData(NumericBounds.Exclusive, -100.0, -100.0001)]
    [InlineData(NumericBounds.Exclusive, -100.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, -100.0, -99.999)]
    [InlineData(NumericBounds.Exclusive, -100.0, 0.9999)]
    [InlineData(NumericBounds.Exclusive, -100.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, -100.0, 1.00001)]
    [InlineData(NumericBounds.Exclusive, -100.0, 99.999)]
    [InlineData(NumericBounds.Exclusive, -100.0, 100.0)]
    [InlineData(NumericBounds.Exclusive, -100.0, 100.00001)]
    [InlineData(NumericBounds.Exclusive, 0.0, -100.0001)]
    [InlineData(NumericBounds.Exclusive, 0.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, -99.999)]
    [InlineData(NumericBounds.Exclusive, 0.0, 0.9999)]
    [InlineData(NumericBounds.Exclusive, 0.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 1.00001)]
    [InlineData(NumericBounds.Exclusive, 0.0, 99.999)]
    [InlineData(NumericBounds.Exclusive, 0.0, 100.0)]
    [InlineData(NumericBounds.Exclusive, 0.0, 100.00001)]
    [InlineData(NumericBounds.Exclusive, 1.0, -100.0001)]
    [InlineData(NumericBounds.Exclusive, 1.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, -99.999)]
    [InlineData(NumericBounds.Exclusive, 1.0, 0.9999)]
    [InlineData(NumericBounds.Exclusive, 1.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 1.00001)]
    [InlineData(NumericBounds.Exclusive, 1.0, 99.999)]
    [InlineData(NumericBounds.Exclusive, 1.0, 100.0)]
    [InlineData(NumericBounds.Exclusive, 1.0, 100.00001)]
    [InlineData(NumericBounds.Exclusive, 100.0, -100.0001)]
    [InlineData(NumericBounds.Exclusive, 100.0, -100.0)]
    [InlineData(NumericBounds.Exclusive, 100.0, -99.999)]
    [InlineData(NumericBounds.Exclusive, 100.0, 0.9999)]
    [InlineData(NumericBounds.Exclusive, 100.0, 1.0)]
    [InlineData(NumericBounds.Exclusive, 100.0, 1.00001)]
    [InlineData(NumericBounds.Exclusive, 100.0, 99.999)]
    [InlineData(NumericBounds.Exclusive, 100.0, 100.0)]
    [InlineData(NumericBounds.Exclusive, 100.0, 100.00001)]
    public void number_upper_bound(NumericBounds bound_type, double upper_bound, double test_value)
    {
        var schema = bound_type == NumericBounds.Inclusive
            ? $$"""{"type": "number", "maximum": {{JV(upper_bound)}}}"""
            : $$"""{"type": "number", "exclusiveMaximum": {{JV(upper_bound)}}}""";
        var expected_pass = bound_type == NumericBounds.Inclusive ? test_value <= upper_bound : test_value < upper_bound;
        var test_json = JV(test_value);
        JsonSchemaCheck(schema, test_json, expected_pass);
    }

    [Theory]
    [InlineData("""0""")]
    [InlineData("""-100""")]
    [InlineData("""100""")]
    public void number_limits_inc_inc(string sample_value)
    {
        var schema = """{"type": "number", "minimum": -100, "maximum": 100}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""-100.0000001""")]
    [InlineData("""100.000001""")]
    [InlineData("""2.0e2""")]
    public void number_limits_inc_inc_failures(string sample_value)
    {
        var schema = """{"type": "number", "minimum": -100, "maximum": 100}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""0""")]
    [InlineData("""-0.999999""")]
    [InlineData("""-1e-2""")]
    [InlineData("""100""")]
    public void number_limits_excl_inc(string sample_value)
    {
        var schema = """{"type": "number", "exclusiveMinimum": -1, "maximum": 100}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""-1""")]
    [InlineData("""-1.0""")]
    [InlineData("""100.000001""")]
    [InlineData("""2.0e2""")]
    public void number_limits_exclu_inc_failures(string sample_value)
    {
        var schema = """{"type": "number", "exclusiveMinimum": -1, "maximum": 100}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""-2""")]
    [InlineData("""-100""")]
    [InlineData("""-1.00001""")]
    [InlineData("""-1.00001e0""")]
    public void number_limits_inc_excl(string sample_value)
    {
        var schema = """{"type": "number", "minimum": -100, "exclusiveMaximum": -1}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""-100.0000001""")]
    [InlineData("""-1""")]
    [InlineData("""-1.0""")]
    [InlineData("""-2.12e6""")]
    [InlineData("""-4.6e-6""")]
    public void number_limits_inc_excl_failures(string sample_value)
    {
        var schema = """{"type": "number", "minimum": -100, "exclusiveMaximum": -1}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("minimum", "maximum")]
    [InlineData("minimum", "exclusiveMaximum")]
    [InlineData("exclusiveMinimum", "maximum")]
    [InlineData("exclusiveMinimum", "exclusiveMaximum")]
    public void number_limits_incompatible(string min_type, string max_type)
    {
        var schema = $$"""{"type": "number", {{JV(min_type)}}: -0.1, {{JV(max_type)}}: -1.0}""";
        var expected = $"Unsatisfiable schema: {min_type} (-0.1) is greater than {max_type} (-1)";
        JsonErrTest(schema, expected);
    }

    [Theory]
    [InlineData(3.5, false)]
    public void number_multipleof(double test_value, bool expected_pass)
    {
        // See also issue 222
        const double MULTIPLE_OF = 3.0;
        var schema = $$"""{"type": "number", "multipleOf": {{JV(MULTIPLE_OF)}}}""";
        JsonSchemaCheck(schema, JV(test_value), expected_pass);
    }

    [Theory]
    [InlineData(-35.0, true)]
    [InlineData(-30.0, false)]
    [InlineData(-7.0, true)]
    [InlineData(0.0, true)]
    [InlineData(3.5, true)]
    [InlineData(4.0, false)]
    [InlineData(325.5, true)]
    [InlineData(326.5, false)]
    public void number_multipleof_noninteger(double test_value, bool expected_pass)
    {
        // See also issue 222
        const double MULTIPLE_OF = 3.5;
        var schema = $$"""{"type": "number", "multipleOf": {{JV(MULTIPLE_OF)}}}""";
        JsonSchemaCheck(schema, JV(test_value), expected_pass);
    }

    [Theory]
    [InlineData("""
""
""")]
    [InlineData("""
"Hello"
""")]
    [InlineData("""
"123"
""")]
    [InlineData("""
"!@#$%^&*{}()_+"
""")]
    [InlineData("""
"'"
""")]
    [InlineData("""
"\""
""")]
    [InlineData("""
"}"
""")]
    [InlineData("""
"Hello\\nWorld\n            \n            With some extra line breaks etc.\n            "
""")]
    public void @string(string sample_value)
    {
        var schema = """{"type": "string"}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""1""")]
    [InlineData("""true""")]
    [InlineData("""null""")]
    public void string_failures(string sample_value)
    {
        var schema = """{"type": "string"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""
"aB"
""")]
    [InlineData("""
"aC"
""")]
    [InlineData("""
"aZ"
""")]
    public void string_regex(string sample_value)
    {
        var schema = """{"type": "string", "pattern": "a[A-Z]"}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""
"aa"
""")]
    [InlineData("""
"a1"
""")]
    [InlineData("""
"Hello World!"
""")]
    public void string_regex_failures(string sample_value)
    {
        var schema = """{"type": "string", "pattern": "a[A-Z]"}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""
"abc"
""")]
    [InlineData("""
"abcd"
""")]
    [InlineData("""
"abcde"
""")]
    public void string_length_many(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 3, "maxLength": 5}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""
""
""")]
    [InlineData("""
"ab"
""")]
    [InlineData("""
"abcdef"
""")]
    public void string_length_many_failures(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 3, "maxLength": 5}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""
"abc"
""")]
    [InlineData("""
"def"
""")]
    public void string_length_single(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 3, "maxLength": 3}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""
""
""")]
    [InlineData("""
"ab"
""")]
    [InlineData("""
"abcd"
""")]
    public void string_length_single_failures(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 3, "maxLength": 3}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Theory]
    [InlineData("""
""
""")]
    public void string_length_empty(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 0, "maxLength": 0}""";
        JsonSchemaCheck(schema, sample_value, true);
    }

    [Theory]
    [InlineData("""
"a"
""")]
    [InlineData("""
"abc"
""")]
    public void string_length_empy_failures(string sample_value)
    {
        var schema = """{"type": "string", "minLength": 0, "maxLength": 0}""";
        JsonSchemaCheck(schema, sample_value, false);
    }

    [Fact]
    public void string_length_unsatisfiable()
    {
        JsonErrTest("""{"type": "string", "minLength": 2, "maxLength": 1}""", "Unsatisfiable schema: minLength (2) is greater than maxLength (1)");
    }

}
