// Port of the cases of minijinja 3.1.0's tests/test_filters.rs that cover indent, groupby, format, the safety of
// string filters and auto escaping in filters (test_indent, test_indent_preserves_safe_input,
// test_string_filters_preserve_safety, test_composing_filters_escape_unsafe_fragments,
// test_safe_format_escapes_without_autoescape, test_abs_overflow, test_min_max_ties_return_first,
// test_groupby_ties_use_first_key).
//
// Port note: test_join_streams_when_safety_is_known checks that join consumes a lazy iterator item by item (objects
// dropped before the next item is produced); the port's iterables are materialized lists, so it cannot be expressed.
// `env.set_auto_escape_callback(|_| AutoEscape::Html)` is expressed with a template named `*.html` (the port's
// environment always uses default_auto_escape_callback).
using LiteRT.LM.Components.Jinja;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class JinjaFilterTests
{
    private static readonly JinjaValue NoKwargs = JinjaValue.FromKwargs(new JinjaMap());

    private static JinjaState EmptyState(JinjaEnvironment env, JinjaAutoEscape autoEscape = JinjaAutoEscape.None) =>
        new(env, [new JinjaFrame()]) { Name = "<unknown>", AutoEscape = autoEscape };

    private static JinjaValue ApplyFilter(JinjaState state, string filter, params JinjaValue[] args) =>
        JinjaInterpreter.CallFilter(state, filter, [.. args]);

    private static JinjaValue Capture(JinjaEnvironment env, string expr)
    {
        JinjaValue? rv = null;
        env.Globals["capture"] = JinjaValue.FromCallable(new JinjaCallable("capture", (_, a) => rv = a[0], false));
        env.AddTemplate("capture", "{% do capture(" + expr + ") %}");
        JinjaInterpreter.Render(env, "capture", JinjaValue.FromMap(new JinjaMap()));
        return rv!;
    }

    private static string Render(string name, string source, JinjaMap ctx)
    {
        var env = new JinjaEnvironment();
        env.AddTemplate(name, source);
        return JinjaInterpreter.Render(env, name, JinjaValue.FromMap(ctx));
    }

    [Fact]
    public void TestIndent()
    {
        var env = new JinjaEnvironment();
        var state = EmptyState(env);
        foreach (var (input, first, blank, expected) in new (string, bool?, bool?, string)[]
        {
            ("\n", null, null, ""),
            ("test\n", null, null, "test"),
            ("test\ntest1\n\ntest2\n", null, null, "test\n  test1\n\n  test2"),
            ("test\ntest1\n\ntest2\n", true, null, "  test\n  test1\n\n  test2"),
            ("test\ntest1\n\ntest2\n", null, true, "test\n  test1\n  \n  test2"),
            ("test\ntest1\n\ntest2\n", true, true, "  test\n  test1\n  \n  test2"),
        })
        {
            var result = ApplyFilter(state, "indent", JinjaValue.FromString(input), JinjaValue.FromInt(2),
                first is bool f ? JinjaValue.FromBool(f) : JinjaValue.None, blank is bool b ? JinjaValue.FromBool(b) : JinjaValue.None, NoKwargs);
            Assert.Equal(expected, result.AsStr);
        }
    }

    [Fact]
    public void TestIndentPreservesSafeInput()
    {
        var env = new JinjaEnvironment();
        var state = EmptyState(env);
        var safe = ApplyFilter(state, "indent", JinjaValue.FromSafeString("<p>one</p>"), JinjaValue.FromInt(2));
        Assert.True(safe.IsSafe);
        var unsafeValue = ApplyFilter(state, "indent", JinjaValue.FromString("<p>one</p>"), JinjaValue.FromInt(2));
        Assert.False(unsafeValue.IsSafe);
        Assert.Equal("<p>one</p>\n  <p>two</p>",
            Render("t.html", "{% filter indent(2) %}<p>one</p>\n<p>two</p>{% endfilter %}", new JinjaMap()));
    }

    [Fact]
    public void TestStringFiltersPreserveSafety()
    {
        var env = new JinjaEnvironment();
        var state = EmptyState(env);
        var safe = JinjaValue.FromSafeString(" Hello\nWorld ");
        var plain = JinjaValue.FromString(" Hello\nWorld ");
        foreach (var filter in new[] { "upper", "lower", "capitalize", "reverse", "trim", "last" })
        {
            Assert.True(ApplyFilter(state, filter, safe).IsSafe, filter);
            Assert.False(ApplyFilter(state, filter, plain).IsSafe, filter);
        }
        foreach (var filter in new[] { "split", "lines" })
        {
            Assert.All(ApplyFilter(state, filter, safe).Iterate(), item => Assert.True(item.IsSafe));
            Assert.All(ApplyFilter(state, filter, plain).Iterate(), item => Assert.False(item.IsSafe));
        }
    }

    [Fact]
    public void TestComposingFiltersEscapeUnsafeFragments()
    {
        var ctx = new JinjaMap();
        ctx.Set("source", JinjaValue.FromSafeString("<b>x</b>"));
        ctx.Set("replacement", "<i>y</i>");
        ctx.Set("values", JinjaValue.FromList([JinjaValue.FromSafeString("<b>a</b>"), "<i>b</i>"]));
        ctx.Set("delimiter", "<hr>");
        ctx.Set("format_string", JinjaValue.FromSafeString("<b>%s</b>"));
        ctx.Set("user", "<i>x</i>");
        string output = Render("t.html",
            "{{ source|replace('x', replacement) }}|{{ values|join(delimiter) }}|{{ format_string|format(user) }}", ctx);
        Assert.Equal("<b>&lt;i&gt;y&lt;&#x2f;i&gt;</b>|<b>a</b>&lt;hr&gt;&lt;i&gt;b&lt;&#x2f;i&gt;|<b>&lt;i&gt;x&lt;&#x2f;i&gt;</b>", output);

        // template.new_state(): the template's initial auto escaping (HTML).
        var state = EmptyState(new JinjaEnvironment(), JinjaAutoEscape.Html);
        var result = ApplyFilter(state, "replace", "<b>TEXT</b>", "TEXT", JinjaValue.FromSafeString("<i>y</i>"));
        Assert.True(result.IsSafe);
        Assert.Equal("&lt;b&gt;<i>y</i>&lt;&#x2f;b&gt;", result.AsStr);

        result = ApplyFilter(state, "join", JinjaValue.FromList(["<b>a</b>", "<i>b</i>"]), JinjaValue.FromSafeString("<hr>"));
        Assert.True(result.IsSafe);
        Assert.Equal("&lt;b&gt;a&lt;&#x2f;b&gt;<hr>&lt;i&gt;b&lt;&#x2f;i&gt;", result.AsStr);

        Assert.False(ApplyFilter(state, "replace", "<b>x</b>", "x", "y").IsSafe);
        Assert.False(ApplyFilter(state, "join", JinjaValue.FromList(["<b>a</b>"]), ",").IsSafe);
        Assert.False(ApplyFilter(state, "format", "<b>%s</b>", JinjaValue.FromSafeString("<i>x</i>")).IsSafe);
    }

    [Fact]
    public void TestSafeFormatEscapesWithoutAutoescape()
    {
        var state = EmptyState(new JinjaEnvironment());
        var user = new JinjaMap();
        user.Set("user", "<i>x</i>");
        var result = ApplyFilter(state, "format", JinjaValue.FromSafeString("<b>%(user)s</b>"), JinjaValue.FromMap(user));
        Assert.True(result.IsSafe);
        Assert.Equal("<b>&lt;i&gt;x&lt;&#x2f;i&gt;</b>", result.AsStr);

        result = ApplyFilter(state, "format", JinjaValue.FromSafeString("%d"), JinjaValue.FromInt(42));
        Assert.True(result.IsSafe);
        Assert.Equal("42", result.AsStr);

        result = ApplyFilter(state, "format", JinjaValue.FromSafeString("%.5s"), "<é");
        Assert.True(result.IsSafe);
        Assert.Equal("&lt;é", result.AsStr);

        var error = Assert.Throws<JinjaException>(() => ApplyFilter(state, "format", JinjaValue.FromSafeString("%c"), JinjaValue.FromInt(60)));
        Assert.Contains("character formatting is not supported for safe format strings", error.Message);
    }

    [Fact]
    public void TestAbsOverflow()
    {
        var state = EmptyState(new JinjaEnvironment());
        var ok = ApplyFilter(state, "abs", JinjaValue.FromInt(long.MinValue));
        Assert.Equal(-(System.Numerics.BigInteger)long.MinValue, ok.IntValue);
        var err = Assert.Throws<JinjaException>(() => ApplyFilter(state, "abs", JinjaValue.FromInt(Int128.MinValue)));
        Assert.Equal("invalid operation: overflow on abs", err.Message);
    }

    [Fact]
    public void TestMinMaxTiesReturnFirst()
    {
        foreach (var (expr, expected) in new (string, JinjaValue)[]
        {
            ("[true, 1]|max", JinjaValue.True),
            ("[true, 1]|min", JinjaValue.True),
            ("[1, 1.0]|max", JinjaValue.FromInt(1)),
            ("[1.0, 1]|min", JinjaValue.FromFloat(1.0)),
            ("['a', 'A']|max", "a"),
            ("['A', 'a']|min", "A"),
            ("[{'k': 1, 'n': 'x'}, {'k': 1, 'n': 'y'}]|max(attribute='k')", "x"),
            ("[{'k': 'a', 'n': 'x'}, {'k': 'A', 'n': 'y'}]|min(attribute='k')", "x"),
        })
        {
            var rv = Capture(new JinjaEnvironment(), expr);
            if (rv.Kind == JinjaKind.Map) rv = rv.GetAttr("n");
            Assert.Equal(expected.Kind, rv.Kind);
            Assert.Equal(expected.Display(), rv.Display());
        }
    }

    [Fact]
    public void TestGroupbyTiesUseFirstKey()
    {
        foreach (var (expr, expected) in new (string, JinjaValue)[]
        {
            ("[{'a': true}, {'a': 1}]|groupby('a')", JinjaValue.True),
            ("[{'a': 1}, {'a': 1.0}]|groupby('a')", JinjaValue.FromInt(1)),
            ("[{'a': 1.0}, {'a': 1}]|groupby('a')", JinjaValue.FromFloat(1.0)),
            ("[{'a': 'x'}, {'a': 'X'}]|groupby('a')", "x"),
            ("[{'a': 'X'}, {'a': 'x'}]|groupby('a')", "X"),
        })
        {
            var rv = Capture(new JinjaEnvironment(), expr);
            Assert.Equal(1, rv.Length());
            var grouper = rv.GetItem(JinjaValue.FromInt(0)).GetItem(JinjaValue.FromInt(0));
            Assert.Equal(expected.Kind, grouper.Kind);
            Assert.Equal(expected.Display(), grouper.Display());
        }
    }
}
