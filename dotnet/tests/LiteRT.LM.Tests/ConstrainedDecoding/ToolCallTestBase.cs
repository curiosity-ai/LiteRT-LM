// Helpers shared by the ports of llg_fc_tool_calls_test.cc and llg_python_tool_calls_test.cc: gtest-like
// assertions over StatusOr results, so the ported test bodies stay close to upstream's.
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

/// <summary>absl::Status of a call: the code and message of its LiteRtLmException, or OK.</summary>
public sealed class TestStatus(StatusCode statusCode, string statusMessage)
{
    public StatusCode code() => statusCode;
    public string message() => statusMessage;
    public bool ok() => statusCode == StatusCode.Ok;
    public override string ToString() => $"{statusCode}: {statusMessage}";
}

/// <summary>absl::StatusOr of a call.</summary>
public sealed class TestStatusOr<T>
{
    private readonly T? _value;
    private readonly TestStatus _status;

    private TestStatusOr(T? value, TestStatus status)
    {
        _value = value;
        _status = status;
    }

    public static TestStatusOr<T> Of(Func<T> f)
    {
        try
        {
            return new TestStatusOr<T>(f(), new TestStatus(StatusCode.Ok, ""));
        }
        catch (LiteRtLmException e)
        {
            return new TestStatusOr<T>(default, new TestStatus(e.Code, e.Message));
        }
    }

    public bool ok() => _status.ok();
    public TestStatus status() => _status;
    public T value() => _status.ok() ? _value! : throw new Xunit.Sdk.XunitException($"Not OK: {_status}");
}

public abstract class ToolCallTestBase
{
    protected abstract Tokenizer.Tokenizer TestTokenizer { get; }
    protected abstract IConstraintProvider Provider { get; }
    protected abstract IReadOnlyList<int> TurnEndTokenIds { get; }

    protected static JsonArray Arr(params JsonNode?[] items) => new([.. items.Select(i => i?.DeepClone())]);

    protected abstract string Grammar(JsonNode? tools, LlgConstraintsOptions options);

    /// <summary>AcceptsInternal: each token of the text must be allowed by the bitmap before it; the result is whether
    /// the turn-ending tokens are allowed at the end (they must agree).</summary>
    protected TestStatusOr<bool> AcceptsInternal(IConstraint constraint, string text) => TestStatusOr<bool>.Of(() =>
    {
        int[] ids = TestTokenizer.TextToTokenIds(text);
        var state = constraint.Start();
        foreach (int id in ids)
        {
            var bitmap = constraint.ComputeBitmap(state)!;
            if (!bitmap.Get(id)) return false;
            state = constraint.ComputeNext(state, id);
        }
        var finalBitmap = constraint.ComputeBitmap(state)!;
        bool accepts = finalBitmap.Get(TurnEndTokenIds[0]);
        // llguidance allows every EOS token exactly when the grammar accepts, so the turn-ending tokens must agree.
        foreach (int id in TurnEndTokenIds)
            Assert.True(finalBitmap.Get(id) == accepts, $"stop token {id} disagrees with {TurnEndTokenIds[0]} after \"{text}\"");
        return accepts;
    });

    protected void AssertAccepts(IConstraint constraint, string text)
    {
        var accepts = AcceptsInternal(constraint, text);
        Assert.True(accepts.ok(), $"AcceptsInternal failed for text: \"{text}\"\nStatus: {accepts.status()}");
        Assert.True(accepts.value(), $"Constraint failed to ACCEPT text: \"{text}\"");
    }

    protected void AssertRejects(IConstraint constraint, string text)
    {
        var accepts = AcceptsInternal(constraint, text);
        if (!accepts.ok() || !accepts.value()) return;
        Assert.Fail($"Constraint failed to REJECT text: \"{text}\"");
    }

    protected IConstraint? CreateConstraint(JsonNode? tools, LlgConstraintsOptions options)
    {
        string grammar;
        try
        {
            grammar = Grammar(tools, options);
        }
        catch (LiteRtLmException e)
        {
            Assert.Fail($"Failed to create grammar: {e.Code}: {e.Message}");
            return null;
        }
        try
        {
            return Provider.CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Lark, grammar));
        }
        catch (LiteRtLmException e)
        {
            Assert.Fail($"Failed to create constraint: {e.Code}: {e.Message}");
            return null;
        }
    }

    /// <summary>nlohmann's auto-vivifying operator[] assignment: j[k0][k1]... = value.</summary>
    protected static void Set(JsonNode? root, object? value, params string[] keys)
    {
        var o = keys.Length > 1 ? Obj(root, keys[..^1]) : (JsonObject)root!;
        o[keys[^1]] = value switch
        {
            null => null,
            JsonNode n => n.Parent is null ? n : n.DeepClone(),
            string str => JsonValue.Create(str),
            bool b => JsonValue.Create(b),
            int i => JsonValue.Create(i),
            double d => JsonValue.Create(d),
            _ => throw new ArgumentException(value.GetType().Name),
        };
    }

    /// <summary>nlohmann's auto-vivifying operator[]: the object at j[k0][k1]..., created if missing.</summary>
    protected static JsonObject Obj(JsonNode? root, params string[] keys)
    {
        var o = (JsonObject)root!;
        foreach (string k in keys)
        {
            if (o[k] is not JsonObject next) o[k] = next = new JsonObject();
            o = next;
        }
        return o;
    }

    protected static bool StrContains(string s, char c) => s.Contains(c);
    protected static bool StrContains(string s, string t) => s.Contains(t, StringComparison.Ordinal);
    protected static string StrReplaceAll(string s, params (string From, string To)[] replacements)
    {
        foreach (var (from, to) in replacements) s = s.Replace(from, to, StringComparison.Ordinal);
        return s;
    }

    // gtest-like matchers.
    protected static Func<string, bool> HasSubstr(string s) => x => x.Contains(s, StringComparison.Ordinal);
    protected static Func<string, bool> Not(Func<string, bool> m) => x => !m(x);
    protected static Func<TestStatus, bool> StatusIs(StatusCode code) => s => s.code() == code;
    protected static Func<TestStatus, bool> StatusIs(StatusCode code, Func<string, bool> message) => s => s.code() == code && message(s.message());
    protected static Func<TestStatus, bool> StatusIs(StatusCode code, string message) => s => s.code() == code && s.message() == message;

    protected static void ExpectThat(string value, Func<string, bool> matcher) => Assert.True(matcher(value), value);
    protected static void ExpectThat<T>(TestStatusOr<T> value, Func<TestStatus, bool> matcher) =>
        Assert.True(matcher(value.status()), value.status().ToString());
    protected static void ExpectThat(TestStatus value, Func<TestStatus, bool> matcher) => Assert.True(matcher(value), value.ToString());
    protected static void ExpectEq<T>(T actual, T expected) => Assert.Equal(expected, actual);
    protected static void AssertOkAndAssign<T>(out T value, TestStatusOr<T> result) => value = result.value();
    protected static void AssertOkAndAssign(out int[] value, int[] result) => value = result;
    protected static void AssertOkAndAssign(out string value, string result) => value = result;
}
