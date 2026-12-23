// Builtin filters, tests and globals of minijinja 3.1.0 (src/defaults.rs, filters.rs, tests.rs, functions.rs) and the
// additions LiteRT-LM's environment registers (runtime/components/rust/minijinja_template.rs: strftime_now,
// raise_exception, tojson with ", " / ": " separators, lstrip, rstrip, the `none` test and map.get).
//
// Upstream builds minijinja without the urlencode feature, so there is no urlencode filter (an unknown filter). Case
// conversions use .NET's invariant mappings with the expansions and final sigma of Rust's full mappings added
// (JinjaCase).
using System.Globalization;
using System.Numerics;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

/// <summary>Argument access for builtins (positional values plus the trailing Kwargs value, like minijinja's from_args).</summary>
internal sealed class JinjaArgs
{
    public readonly List<JinjaValue> Pos;
    private readonly JinjaMap? _kw;
    private readonly HashSet<string> _used = new(StringComparer.Ordinal);

    public JinjaArgs(List<JinjaValue> args)
    {
        if (args.Count > 0 && args[^1].IsKwargs)
        {
            _kw = args[^1].Map;
            Pos = args.GetRange(0, args.Count - 1);
        }
        else Pos = args;
    }

    public int Count => Pos.Count;

    public JinjaValue Required(int i) => i < Pos.Count ? Pos[i] : throw new JinjaException("missing argument", "");

    public JinjaValue? Opt(int i) => i < Pos.Count ? Pos[i] : null;

    /// <summary>An optional argument: positional slot <paramref name="i"/> or keyword <paramref name="name"/>; none counts as missing.</summary>
    public JinjaValue? OptOrKw(int i, string name)
    {
        var v = Opt(i);
        if (v is not null) return v.IsNone ? null : v;
        var k = Kw(name);
        return k is null || k.IsNone ? null : k;
    }

    public JinjaValue? Kw(string name)
    {
        if (_kw is null) return null;
        if (!_kw.TryGet(name, out var v)) return null;
        _used.Add(name);
        return v;
    }

    public bool HasKw(string name) => _kw is not null && _kw.TryGet(name, out _);

    public IEnumerable<(JinjaValue Key, JinjaValue Value)> AllKw()
    {
        if (_kw is null) yield break;
        for (int i = 0; i < _kw.Count; i++) yield return (_kw.Keys[i], _kw.Values[i]);
    }

    public void Done(int maxPositional)
    {
        if (Pos.Count > maxPositional) throw new JinjaException("too many arguments", "");
        if (_kw is null) return;
        foreach (var k in _kw.Keys)
        {
            if (!_used.Contains(k.AsStr ?? ""))
                throw new JinjaException("too many arguments", $"unknown keyword argument '{k.AsStr}'");
        }
    }
}

internal static class JinjaBuiltins
{
    public static void Register(JinjaEnvironment env)
    {
        var f = env.Filters;
        f["safe"] = (_, a) => Unary(a, v => JinjaValue.FromSafeString(ToStr(v)));
        f["escape"] = f["e"] = (st, a) => Unary(a, v => Escape(st, v));
        f["lower"] = (_, a) => Unary(a, v => PreserveSafety(v, JinjaCase.ToLower(ToStr(v))));
        f["upper"] = (_, a) => Unary(a, v => PreserveSafety(v, JinjaCase.ToUpper(ToStr(v))));
        f["title"] = (_, a) => Unary(a, v => JinjaValue.FromString(Title(ToStr(v))));
        f["capitalize"] = (_, a) => Unary(a, Capitalize);
        f["replace"] = (st, a) => Replace(st, new JinjaArgs(a));
        f["length"] = f["count"] = (_, a) => Unary(a, Length);
        f["dictsort"] = (_, a) => DictSort(new JinjaArgs(a));
        f["items"] = (_, a) => Unary(a, Items);
        f["reverse"] = (_, a) => Unary(a, Reverse);
        f["trim"] = (_, a) => Trim(new JinjaArgs(a), 0);
        f["join"] = (st, a) => Join(st, new JinjaArgs(a));
        f["split"] = (_, a) => Split(new JinjaArgs(a));
        f["lines"] = (_, a) => Unary(a, Lines);
        f["default"] = f["d"] = (_, a) => Default(a);
        f["round"] = (_, a) => Round(new JinjaArgs(a));
        f["abs"] = (_, a) => Unary(a, Abs);
        f["int"] = (_, a) => Int(new JinjaArgs(a));
        f["float"] = (_, a) => Float(new JinjaArgs(a));
        f["attr"] = (_, a) => { var x = new JinjaArgs(a); x.Done(2); return x.Required(0).GetItem(x.Required(1)); };
        f["first"] = (_, a) => Unary(a, First);
        f["last"] = (_, a) => Unary(a, Last);
        f["min"] = (_, a) => MinMax(new JinjaArgs(a), -1);
        f["max"] = (_, a) => MinMax(new JinjaArgs(a), 1);
        f["sort"] = (_, a) => Sort(new JinjaArgs(a));
        f["list"] = (_, a) => Unary(a, v => JinjaValue.FromList([.. v.Iterate()]));
        f["string"] = (_, a) => Unary(a, v => v.Kind == JinjaKind.String ? v : JinjaValue.FromString(v.Display()));
        f["bool"] = (_, a) => Unary(a, v => JinjaValue.FromBool(v.IsTrue));
        f["batch"] = (_, a) => Batch(new JinjaArgs(a));
        f["slice"] = (_, a) => SliceFilter(new JinjaArgs(a));
        f["sum"] = (_, a) => Sum(new JinjaArgs(a));
        f["select"] = (s, a) => SelectOrReject(s, a, false, false);
        f["reject"] = (s, a) => SelectOrReject(s, a, true, false);
        f["selectattr"] = (s, a) => SelectOrReject(s, a, false, true);
        f["rejectattr"] = (s, a) => SelectOrReject(s, a, true, true);
        f["map"] = Map;
        f["unique"] = (_, a) => Unique(new JinjaArgs(a));
        f["chain"] = (_, a) => Chain(a);
        f["zip"] = (_, a) => Zip(a);
        f["indent"] = (_, a) => Indent(new JinjaArgs(a));
        f["groupby"] = (_, a) => GroupBy(new JinjaArgs(a));
        f["pprint"] = (_, a) => Unary(a, v => JinjaValue.FromString(Pretty(v)));
        f["format"] = FormatFilter;
        // minijinja_template.rs overrides.
        f["tojson"] = (_, a) => Unary(a, v => JinjaValue.FromString(ToJson(v)));
        f["lstrip"] = (_, a) => Strip(new JinjaArgs(a), 1);
        f["rstrip"] = (_, a) => Strip(new JinjaArgs(a), 2);

        var t = env.Tests;
        t["undefined"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsUndefined);
        t["defined"] = (_, a) => JinjaValue.FromBool(!Arg(a, 0).IsUndefined);
        // minijinja_template.rs: `none` is true for undefined values too.
        t["none"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsUndefined || Arg(a, 0).IsNone);
        t["safe"] = t["escaped"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsSafe);
        t["boolean"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Tag == JinjaTag.Bool);
        t["odd"] = (_, a) => JinjaValue.FromBool(IntIsOdd(Arg(a, 0)) == true);
        t["even"] = (_, a) => JinjaValue.FromBool(IntIsOdd(Arg(a, 0)) == false);
        t["divisibleby"] = (_, a) => JinjaValue.FromBool(DivisibleBy(Arg(a, 0), Arg(a, 1)));
        t["number"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Kind is JinjaKind.Number or JinjaKind.Bool);
        t["integer"] = t["int"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsInteger);
        t["float"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Tag == JinjaTag.Float);
        t["string"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Kind == JinjaKind.String);
        t["sequence"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsUndefined || Arg(a, 0).Kind == JinjaKind.Seq);
        t["iterable"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).IsIterableValue);
        t["mapping"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Kind == JinjaKind.Map);
        t["startingwith"] = (_, a) => JinjaValue.FromBool(ToStr(Arg(a, 0)).StartsWith(ToStr(Arg(a, 1)), StringComparison.Ordinal));
        t["endingwith"] = (_, a) => JinjaValue.FromBool(ToStr(Arg(a, 0)).EndsWith(ToStr(Arg(a, 1)), StringComparison.Ordinal));
        t["lower"] = (_, a) => JinjaValue.FromBool(IsCase(Arg(a, 0), false));
        t["upper"] = (_, a) => JinjaValue.FromBool(IsCase(Arg(a, 0), true));
        t["sameas"] = (_, a) => JinjaValue.FromBool(SameAs(Arg(a, 0), Arg(a, 1)));
        t["eq"] = t["equalto"] = t["=="] = (_, a) => JinjaValue.FromBool(JinjaOps.Eq(Arg(a, 0), Arg(a, 1)));
        t["ne"] = t["!="] = (_, a) => JinjaValue.FromBool(!JinjaOps.Eq(Arg(a, 0), Arg(a, 1)));
        t["lt"] = t["lessthan"] = t["<"] = (_, a) => JinjaValue.FromBool(JinjaOps.Cmp(Arg(a, 0), Arg(a, 1)) < 0);
        t["le"] = t["<="] = (_, a) => JinjaValue.FromBool(JinjaOps.Cmp(Arg(a, 0), Arg(a, 1)) <= 0);
        t["gt"] = t["greaterthan"] = t[">"] = (_, a) => JinjaValue.FromBool(JinjaOps.Cmp(Arg(a, 0), Arg(a, 1)) > 0);
        t["ge"] = t[">="] = (_, a) => JinjaValue.FromBool(JinjaOps.Cmp(Arg(a, 0), Arg(a, 1)) >= 0);
        t["in"] = (_, a) =>
        {
            try { return JinjaValue.FromBool(JinjaOps.Contains(Arg(a, 1), Arg(a, 0))); }
            catch (JinjaException) { return JinjaValue.False; }
        };
        t["true"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Tag == JinjaTag.Bool && Arg(a, 0).BoolValue);
        t["false"] = (_, a) => JinjaValue.FromBool(Arg(a, 0).Tag == JinjaTag.Bool && !Arg(a, 0).BoolValue);
        t["filter"] = (s, a) => JinjaValue.FromBool(s.Env.Filters.ContainsKey(ToStr(Arg(a, 0))));
        t["test"] = (s, a) => JinjaValue.FromBool(s.Env.Tests.ContainsKey(ToStr(Arg(a, 0))));
        // The tests take a fixed number of arguments (from_args): more fail with TooManyArguments.
        foreach (var name in t.Keys.ToList())
        {
            var test = t[name];
            int arity = name is "divisibleby" or "startingwith" or "endingwith" or "sameas" or "eq" or "equalto" or "==" or "ne"
                or "!=" or "lt" or "lessthan" or "<" or "le" or "<=" or "gt" or "greaterthan" or ">" or "ge" or ">=" or "in" ? 2 : 1;
            t[name] = (st, a) => a.Count > arity ? throw new JinjaException("too many arguments", "") : test(st, a);
        }

        var g = env.Globals;
        g["range"] = Fn("range", "minijinja::functions::builtins::range", (_, a) => Range(new JinjaArgs(a)));
        g["dict"] = Fn("dict", "minijinja::functions::builtins::dict", (_, a) => Dict(new JinjaArgs(a)));
        g["debug"] = Fn("debug", "minijinja::functions::builtins::debug", Debug);
        g["namespace"] = Fn("namespace", "minijinja::functions::builtins::namespace", (_, a) => Namespace(a));
        // The names upstream's functions print as (std::any::type_name in crate minijinja_template).
        g["strftime_now"] = Fn("strftime_now", "minijinja_template::strftime_now", StrftimeNow);
        g["raise_exception"] = Fn("raise_exception", "minijinja_template::raise_exception", (_, a) => throw JinjaException.InvalidOperation(ToStr(Arg(a, 0))));
        env.UnknownMethodCallback = MapGet;
    }

    private static JinjaValue Fn(string name, string typeName, JinjaFunction fn) =>
        JinjaValue.FromCallable(new JinjaCallable(name, fn, false, typeName));

    private static JinjaValue Arg(List<JinjaValue> args, int i)
    {
        if (i >= args.Count) throw new JinjaException("missing argument", "");
        var v = args[i];
        if (v.IsKwargs) throw JinjaException.InvalidOperation("unexpected keyword arguments");
        return v;
    }

    private static JinjaValue Unary(List<JinjaValue> args, Func<JinjaValue, JinjaValue> fn)
    {
        var a = new JinjaArgs(args);
        a.Done(1);
        return fn(a.Required(0));
    }

    /// <summary>value_to_string_cow / StringInput conversion.</summary>
    public static string ToStr(JinjaValue v)
    {
        if (v.IsKwargs) throw JinjaException.InvalidOperation("cannot convert kwargs to string");
        return v.Display();
    }

    private static JinjaValue PreserveSafety(JinjaValue input, string output) =>
        input.IsSafe ? JinjaValue.FromSafeString(output) : JinjaValue.FromString(output);

    // ---------------------------------------------------------------------------------------------- string filters

    /// <summary>filters::escape: escapes for the current auto escape mode, the template's initial one, or else HTML.</summary>
    public static JinjaValue Escape(JinjaState state, JinjaValue v)
    {
        if (v.IsSafe) return v;
        var mode = state.AutoEscape;
        if (mode == JinjaAutoEscape.None)
        {
            mode = JinjaEnvironment.InitialAutoEscape(state.Name);
            if (mode == JinjaAutoEscape.None) mode = JinjaAutoEscape.Html;
        }
        return JinjaValue.FromSafeString(JinjaInterpreter.FormatEscaped(mode, v));
    }

    /// <summary>HtmlEscape: &lt; &gt; &amp; " ' and / as entities.</summary>
    public static string HtmlEscape(string s)
    {
        if (s.AsSpan().IndexOfAny("<>&\"'/") < 0) return s;
        var sb = new StringBuilder(s.Length + 8);
        foreach (char c in s)
        {
            switch (c)
            {
                case '<': sb.Append("&lt;"); break;
                case '>': sb.Append("&gt;"); break;
                case '&': sb.Append("&amp;"); break;
                case '"': sb.Append("&quot;"); break;
                case '\'': sb.Append("&#x27;"); break;
                case '/': sb.Append("&#x2f;"); break;
                default: sb.Append(c); break;
            }
        }
        return sb.ToString();
    }

    /// <summary>filters::title.</summary>
    private static string Title(string v)
    {
        static bool Sep(Rune c) => c.Value is '-' or '(' or '{' or '[' or '<' || Rune.IsWhiteSpace(c);
        var rv = new StringBuilder(v.Length);
        bool capitalize = true;
        int i = 0;
        while (i < v.Length)
        {
            var c = Rune.GetRuneAt(v, i);
            int next = i + c.Utf16SequenceLength;
            if (Sep(c))
            {
                rv.Append(c.ToString());
                capitalize = true;
            }
            else if (capitalize)
            {
                rv.Append(c.IsAscii ? c.ToString().ToUpperInvariant() : JinjaCase.UpperRune(c));
                capitalize = false;
            }
            else if (c.IsAscii) rv.Append(c.ToString().ToLowerInvariant());
            else if (c.Value == 0x3a3)
            {
                // Whether a capital sigma lowercases to a final sigma depends on the rest of the word, so the rest of the
                // word is lowercased at once.
                int wordStart = 0;
                for (int j = 0; j < i;)
                {
                    var r = Rune.GetRuneAt(v, j);
                    j += r.Utf16SequenceLength;
                    if (Sep(r)) wordStart = j;
                }
                int wordEnd = v.Length;
                for (int j = i; j < v.Length;)
                {
                    var r = Rune.GetRuneAt(v, j);
                    if (Sep(r))
                    {
                        wordEnd = j;
                        break;
                    }
                    j += r.Utf16SequenceLength;
                }
                JinjaCase.PushLowercaseTail(rv, v[wordStart..wordEnd], i - wordStart);
                next = wordEnd;
            }
            else rv.Append(JinjaCase.LowerRune(c));
            i = next;
        }
        return rv.ToString();
    }

    /// <summary>filters::capitalize: the first character titlecased, the rest lowercased.</summary>
    private static JinjaValue Capitalize(JinjaValue v)
    {
        string s = ToStr(v);
        var output = new StringBuilder(s.Length);
        if (s.Length > 0)
        {
            var first = Rune.GetRuneAt(s, 0);
            output.Append(JinjaCase.TitleRune(first));
            JinjaCase.PushLowercaseTail(output, s, first.Utf16SequenceLength);
        }
        return PreserveSafety(v, output.ToString());
    }

    private static string ReplaceN(string s, string from, string to, long count)
    {
        if (count == 0) return s;
        var sb = new StringBuilder();
        if (from.Length == 0)
        {
            // str::replacen with an empty pattern matches at every char boundary.
            long n = 0;
            var chars = JinjaValue.Chars(s);
            for (int i = 0; i <= chars.Count; i++)
            {
                if (n < count) { sb.Append(to); n++; }
                if (i < chars.Count) sb.Append(chars[i]);
            }
            return sb.ToString();
        }
        int pos = 0;
        long done = 0;
        while (done < count)
        {
            int idx = s.IndexOf(from, pos, StringComparison.Ordinal);
            if (idx < 0) break;
            sb.Append(s, pos, idx - pos).Append(to);
            pos = idx + from.Length;
            done++;
        }
        sb.Append(s, pos, s.Length - pos);
        return sb.ToString();
    }

    private static JinjaValue Replace(JinjaState state, JinjaArgs a)
    {
        var value = a.Required(0);
        var fromV = a.Required(1);
        var toV = a.Required(2);
        string from = ToStr(fromV);
        string to = ToStr(toV);
        var countV = a.OptOrKw(3, "count");
        a.Done(4);
        long count = countV is null ? long.MaxValue : countV.AsI64 is long c && c >= 0 ? c : long.MaxValue;
        // replace_impl: with auto escaping on and a safe operand, the value and the replacement are escaped first and
        // the result is safe.
        if (state.AutoEscape != JinjaAutoEscape.None && (value.IsSafe || fromV.IsSafe || toV.IsSafe))
            return JinjaValue.FromSafeString(ReplaceN(FormatInput(state, value), from, FormatInput(state, toV), count));
        return JinjaValue.FromString(ReplaceN(ToStr(value), from, to, count));
    }

    /// <summary>StringInput::format: a safe string as is, any other string input escaped.</summary>
    private static string FormatInput(JinjaState state, JinjaValue v) =>
        v.IsSafe ? v.StringValue! : Escape(state, JinjaValue.FromString(ToStr(v))).StringValue!;

    private static readonly char[] NoChars = [];

    private static JinjaValue Trim(JinjaArgs a, int mode)
    {
        var value = a.Required(0);
        var chars = a.Opt(1);
        a.Done(2);
        string s = ToStr(value);
        string r;
        if (chars is not null && !chars.IsNone)
        {
            var set = ToStr(chars).EnumerateRunes().ToHashSet();
            r = TrimRunes(s, set, mode);
        }
        else r = mode switch { 1 => s.TrimStart(), 2 => s.TrimEnd(), _ => s.Trim() };
        return mode == 0 ? PreserveSafety(value, r) : JinjaValue.FromString(r);
    }

    private static string TrimRunes(string s, HashSet<Rune> set, int mode)
    {
        int start = 0, end = s.Length;
        if (mode != 2)
        {
            while (start < end && Rune.DecodeFromUtf16(s.AsSpan(start), out var r, out int n) == System.Buffers.OperationStatus.Done && set.Contains(r)) start += n;
        }
        if (mode != 1)
        {
            while (end > start && Rune.DecodeLastFromUtf16(s.AsSpan(start, end - start), out var r, out int n) == System.Buffers.OperationStatus.Done && set.Contains(r)) end -= n;
        }
        return s[start..end];
    }

    /// <summary>lstrip / rstrip of minijinja_template.rs (always plain strings).</summary>
    private static JinjaValue Strip(JinjaArgs a, int mode) => Trim(a, mode);

    private static JinjaValue Split(JinjaArgs a)
    {
        var value = a.Required(0);
        var sep = a.Opt(1);
        var max = a.Opt(2);
        a.Done(3);
        if (value.Tag != JinjaTag.String) throw JinjaException.InvalidOperation("value is not a string");
        string s = value.StringValue!;
        long? maxsplits = max is null || max.IsNone ? null : max.AsI64 is long m && m >= 0 ? m + 1 : null;
        bool preserve = value.IsSafe;
        JinjaValue Wrap(string x) => preserve ? JinjaValue.FromSafeString(x) : JinjaValue.FromString(x);
        var rv = new List<JinjaValue>();
        if (sep is null || sep.IsNone)
        {
            // split_whitespace / splitn_whitespace
            var words = new List<string>();
            int i = 0;
            while (i < s.Length)
            {
                while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
                if (i >= s.Length) break;
                int startW = i;
                if (maxsplits is long n && words.Count + 1 >= n)
                {
                    words.Add(s[startW..]);
                    break;
                }
                while (i < s.Length && !char.IsWhiteSpace(s[i])) i++;
                words.Add(s[startW..i]);
            }
            foreach (var w in words) rv.Add(Wrap(w));
        }
        else
        {
            string sp = ToStr(sep);
            if (sp.Length == 0)
            {
                // str::split("") yields "", each char, "".
                var parts = new List<string> { "" };
                parts.AddRange(JinjaValue.Chars(s));
                parts.Add("");
                if (maxsplits is long n && parts.Count > n)
                {
                    var head = parts.Take((int)n - 1).ToList();
                    head.Add(string.Concat(parts.Skip((int)n - 1)));
                    parts = head;
                }
                foreach (var p in parts) rv.Add(Wrap(p));
            }
            else
            {
                string[] parts = maxsplits is long n ? s.Split(sp, (int)Math.Min(n, int.MaxValue)) : s.Split(sp);
                foreach (var p in parts) rv.Add(Wrap(p));
            }
        }
        return JinjaValue.FromIterable(rv);
    }

    private static JinjaValue Lines(JinjaValue value)
    {
        if (value.Tag != JinjaTag.String) throw JinjaException.InvalidOperation("value is not a string");
        var rv = new List<JinjaValue>();
        string s = value.StringValue!;
        int pos = 0;
        while (pos < s.Length)
        {
            int nl = s.IndexOf('\n', pos);
            string line = nl < 0 ? s[pos..] : s[pos..nl];
            if (line.EndsWith('\r')) line = line[..^1];
            rv.Add(value.IsSafe ? JinjaValue.FromSafeString(line) : JinjaValue.FromString(line));
            if (nl < 0) break;
            pos = nl + 1;
        }
        return JinjaValue.FromIterable(rv);
    }

    private static JinjaValue Join(JinjaState state, JinjaArgs a)
    {
        var value = a.Required(0);
        var joiner = a.Opt(1) ?? a.Kw("d");
        var attribute = a.Opt(2) ?? a.Kw("attribute");
        a.Done(3);
        if (joiner is not null && joiner.IsNone) joiner = null;
        string j = joiner is null ? "" : ToStr(joiner);
        string? attr = attribute is null || attribute.IsNone ? null : ToStr(attribute);
        List<JinjaValue> items;
        try { items = value.Iterate(); }
        catch (JinjaException) { throw JinjaException.InvalidOperation($"cannot join value of type {JinjaValue.KindName(value.Kind)}"); }
        if (attr is not null) items = items.ConvertAll(item => item.GetPathOrDefault(attr, JinjaValue.Undefined));
        if (state.AutoEscape == JinjaAutoEscape.None) return JinjaValue.FromString(JoinPlain(items, j));
        // With auto escaping a safe joiner, or a safe item, makes the result safe: the other parts are escaped.
        if (joiner is not null && joiner.IsSafe) return JinjaValue.FromSafeString(JoinSafe(state, items, j));
        if (items.Any(i => i.IsSafe)) return JinjaValue.FromSafeString(JoinSafe(state, items, joiner is null ? "" : FormatInput(state, joiner)));
        return JinjaValue.FromString(JoinPlain(items, j));
    }

    private static string JoinPlain(List<JinjaValue> items, string joiner)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < items.Count; i++)
        {
            if (i > 0) sb.Append(joiner);
            sb.Append(items[i].Display());
        }
        return sb.ToString();
    }

    private static string JoinSafe(JinjaState state, List<JinjaValue> items, string joiner)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < items.Count; i++)
        {
            if (i > 0) sb.Append(joiner);
            sb.Append(items[i].IsSafe ? items[i].StringValue! : state.Format(items[i]));
        }
        return sb.ToString();
    }

    // ---------------------------------------------------------------------------------------------- containers

    private static JinjaValue Length(JinjaValue v)
    {
        if (v.IsUndefined) return JinjaValue.FromInt(0);
        return v.Length() is int n ? JinjaValue.FromInt(n)
            : throw JinjaException.InvalidOperation($"cannot calculate length of value of type {JinjaValue.KindName(v.Kind)}");
    }

    private static JinjaValue Items(JinjaValue v)
    {
        if (v.IsUndefined) return JinjaValue.FromIterable([]);
        if (v.Kind != JinjaKind.Map) throw JinjaException.InvalidOperation("cannot convert value into pairs");
        return JinjaValue.FromIterable(v.Iterate().Select(k => JinjaValue.FromTuple([k, v.GetItemOpt(k) ?? JinjaValue.Undefined])).ToList());
    }

    private static JinjaValue Reverse(JinjaValue v)
    {
        if (v.IsNone) throw JinjaException.InvalidOperation("cannot reverse values of type none");
        if (v.IsUndefined) return v;
        if (v.Kind == JinjaKind.String)
        {
            var chars = JinjaValue.Chars(v.StringValue!);
            chars.Reverse();
            return PreserveSafety(v, string.Concat(chars));
        }
        if (v.Tag == JinjaTag.Callable) throw JinjaException.InvalidOperation($"cannot reverse value of type {JinjaValue.KindName(v.Kind)}");
        var items = new List<JinjaValue>(v.Iterate());
        items.Reverse();
        return JinjaValue.FromIterable(items);
    }

    private static JinjaValue First(JinjaValue v)
    {
        if (v.IsUndefined) return v;
        if (v.AsStr is string s) return s.Length == 0 ? JinjaValue.Undefined : JinjaValue.FromString(JinjaValue.Chars(s)[0]);
        if (v.IsObject && v.Tag != JinjaTag.Callable)
        {
            var items = v.Iterate();
            return items.Count == 0 ? JinjaValue.Undefined : items[0];
        }
        throw JinjaException.InvalidOperation("cannot get first item from value");
    }

    private static JinjaValue Last(JinjaValue v)
    {
        if (v.IsUndefined) return v;
        if (v.AsStr is string s)
        {
            if (s.Length == 0) return JinjaValue.Undefined;
            var chars = JinjaValue.Chars(s);
            return PreserveSafety(v, chars[^1]);
        }
        if (v.Kind is JinjaKind.Seq or JinjaKind.Iterable or JinjaKind.Map)
        {
            var items = v.Iterate();
            return items.Count == 0 ? JinjaValue.Undefined : items[^1];
        }
        throw JinjaException.InvalidOperation("cannot get last item from value");
    }

    private static int CmpHelper(JinjaValue a, JinjaValue b, bool caseSensitive, bool reverse)
    {
        int o;
        if (!caseSensitive && a.AsStr is string x && b.AsStr is string y)
            o = Math.Sign(string.CompareOrdinal(AsciiLower(x), AsciiLower(y)));
        else o = JinjaOps.Cmp(a, b);
        return reverse ? -o : o;
    }

    private static string AsciiLower(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (char c in s) sb.Append(c is >= 'A' and <= 'Z' ? (char)(c + 32) : c);
        return sb.ToString();
    }

    private static void StableSort<T>(List<T> items, Comparison<T> cmp)
    {
        var indexed = items.Select((v, i) => (v, i)).ToList();
        indexed.Sort((p, q) =>
        {
            int c = cmp(p.v, q.v);
            return c != 0 ? c : p.i.CompareTo(q.i);
        });
        for (int i = 0; i < items.Count; i++) items[i] = indexed[i].v;
    }

    private static bool BoolKw(JinjaArgs a, string name)
    {
        var v = a.Kw(name);
        if (v is null || v.IsNone) return false;
        if (v.Tag != JinjaTag.Bool) throw JinjaException.InvalidOperation($"invalid value for {name}");
        return v.BoolValue;
    }

    private static JinjaValue DictSort(JinjaArgs a)
    {
        var v = a.Required(0);
        if (v.Kind != JinjaKind.Map) throw JinjaException.InvalidOperation("cannot convert value into pair list");
        var by = a.Kw("by");
        bool byValue = by?.AsStr == "value";
        bool cs = BoolKw(a, "case_sensitive");
        bool rev = BoolKw(a, "reverse");
        var pairs = v.Iterate().Select(k => (K: k, V: v.GetItemOpt(k) ?? JinjaValue.Undefined)).ToList();
        StableSort(pairs, (p, q) => byValue ? CmpHelper(p.V, q.V, cs, rev) : CmpHelper(p.K, q.K, cs, rev));
        a.Done(1);
        return JinjaValue.FromList(pairs.Select(p => JinjaValue.FromTuple([p.K, p.V])).ToList());
    }

    private static JinjaValue Sort(JinjaArgs a)
    {
        var value = a.Required(0);
        List<JinjaValue> items;
        try { items = [.. value.Iterate()]; }
        catch (JinjaException) { throw JinjaException.InvalidOperation("cannot convert value to list"); }
        bool cs = BoolKw(a, "case_sensitive");
        bool rev = BoolKw(a, "reverse");
        var attrV = a.Kw("attribute");
        if (attrV is not null && !attrV.IsNone)
        {
            string attr = ToStr(attrV);
            var keys = attr.Split(',').Select(k => k.Trim()).Where(k => k.Length > 0).ToList();
            List<(JinjaValue? Key, JinjaValue Item)> keyed;
            if (keys.Count > 1)
            {
                keyed = items.Select(item => ((JinjaValue?)JinjaValue.FromList(keys.Select(k =>
                {
                    var part = item.GetPathOrDefault(k, JinjaValue.Undefined);
                    return part.AsStr is string s && !cs ? JinjaValue.FromString(s.ToLowerInvariant()) : part;
                }).ToList()), item)).ToList();
            }
            else
            {
                string key = keys.Count > 0 ? keys[0] : attr;
                keyed = items.Select(item =>
                {
                    JinjaValue? k;
                    try { k = item.GetPath(key); }
                    catch (JinjaException) { k = null; }
                    return (k, item);
                }).ToList();
            }
            StableSort(keyed, (p, q) => p.Key is not null && q.Key is not null ? CmpHelper(p.Key, q.Key, cs, rev) : 0);
            a.Done(1);
            return JinjaValue.FromIterable(keyed.Select(p => p.Item).ToList());
        }
        StableSort(items, (p, q) => CmpHelper(p, q, cs, rev));
        a.Done(1);
        return JinjaValue.FromList(items);
    }

    private static JinjaValue MinMax(JinjaArgs a, int want)
    {
        var value = a.Required(0);
        bool cs = BoolKw(a, "case_sensitive");
        var attrV = a.Kw("attribute");
        a.Done(1);
        string? attr = attrV is null || attrV.IsNone ? null : ToStr(attrV);
        List<JinjaValue> items;
        try { items = value.Iterate(); }
        catch (JinjaException) { throw JinjaException.InvalidOperation($"cannot convert value to list"); }
        JinjaValue? best = null, bestKey = null;
        foreach (var item in items)
        {
            var key = attr is null ? item : item.GetPathOrDefault(attr, JinjaValue.Undefined);
            if (best is null || Math.Sign(CmpHelper(key, bestKey!, cs, false)) == want)
            {
                best = item;
                bestKey = key;
            }
        }
        return best ?? JinjaValue.Undefined;
    }

    private static JinjaValue Default(List<JinjaValue> args)
    {
        var value = Arg(args, 0);
        if (args.Count > 3) throw new JinjaException("too many arguments", "");
        var other = args.Count > 1 ? args[1] : JinjaValue.EmptyString;
        bool lax = args.Count > 2 && args[2].IsTrue;
        return value.IsUndefined || (lax && !value.IsTrue) ? other : value;
    }

    private static JinjaValue Abs(JinjaValue v) => v.Tag switch
    {
        // i128::checked_abs: only i128::MIN overflows (u128 values are non-negative).
        JinjaTag.Int => v.IntValue == JinjaOps.I128Min ? throw JinjaException.InvalidOperation("overflow on abs") : JinjaValue.FromInt(BigInteger.Abs(v.IntValue)),
        JinjaTag.Float => JinjaValue.FromFloat(Math.Abs(v.FloatValue)),
        _ => throw JinjaException.InvalidOperation("cannot get absolute value"),
    };

    /// <summary>Option&lt;i32&gt; from an argument.</summary>
    private static int? OptI32(JinjaValue? v)
    {
        if (v is null || v.IsNone || v.IsUndefined) return null;
        BigInteger? r = v.Tag switch
        {
            JinjaTag.Bool => v.BoolValue ? 1 : 0,
            JinjaTag.Int => v.IntValue,
            JinjaTag.Float when (double)(long)v.FloatValue == v.FloatValue => (long)v.FloatValue,
            _ => null,
        };
        if (r is BigInteger x && x >= int.MinValue && x <= int.MaxValue) return (int)x;
        throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(v.Kind)} to i32");
    }

    private static JinjaException RoundTooLarge() => JinjaException.InvalidOperation("rounded value is too large to represent");

    /// <summary>filters::round: `common` rounds half to even (the exact value), `ceil` / `floor` scale by 10^precision
    /// like Jinja2; integers round to multiples of 10^-precision.</summary>
    private static JinjaValue Round(JinjaArgs a)
    {
        var value = a.Required(0);
        int? precisionPos = OptI32(a.Opt(1));
        var methodPos = a.Opt(2);
        if (a.Count > 3) throw new JinjaException("too many arguments", "");
        int precision = precisionPos ?? OptI32(a.Kw("precision")) ?? 0;
        var methodV = methodPos is not null && !methodPos.IsNone && !methodPos.IsUndefined ? methodPos : a.Kw("method");
        string method = methodV is null || methodV.IsNone || methodV.IsUndefined ? "common" : AsStrArg(methodV);
        a.Done(3);
        if (method is not ("common" or "ceil" or "floor")) throw JinjaException.InvalidOperation("method must be common, ceil or floor");
        if (value.Tag == JinjaTag.Int)
        {
            if (precision >= 0) return value;
            if (value.IntValue > Int128.MaxValue) throw JinjaException.InvalidOperation("cannot convert number to i128");
            return JinjaValue.FromInt(RoundInt(value.IntValue, precision, method));
        }
        if (value.Tag == JinjaTag.Float)
        {
            double v = value.FloatValue;
            if (method != "common") return JinjaValue.FromFloat(RoundDirected(v, precision, method == "ceil"));
            if (precision >= 0)
            {
                if (precision > 1074 || !double.IsFinite(v)) return value;
                // format!("{val:.precision$}") rounds the exact value half to even.
                string text = (double.IsNegative(v) ? "-" : "") + JinjaFormat.FixedExact(Math.Abs(v), precision);
                return JinjaValue.FromFloat(double.Parse(text, CultureInfo.InvariantCulture));
            }
            return JinjaValue.FromFloat(RoundWithNegativePrecision(v, precision));
        }
        throw JinjaException.InvalidOperation($"cannot round value ({JinjaValue.KindName(value.Kind)})");
    }

    /// <summary>round_int: to a multiple of 10^-precision (i128 math).</summary>
    private static BigInteger RoundInt(BigInteger value, int precision, string method)
    {
        int e = -precision;
        if (e > 38)
        {
            // the factor is larger than any integer, so only zero is in reach
            return method switch
            {
                "ceil" when value > 0 => throw RoundTooLarge(),
                "floor" when value < 0 => throw RoundTooLarge(),
                _ => BigInteger.Zero,
            };
        }
        var factor = BigInteger.Pow(10, e);
        // div_euclid / rem_euclid
        var quotient = BigInteger.DivRem(value, factor, out var remainder);
        if (remainder < 0)
        {
            remainder += factor;
            quotient -= 1;
        }
        bool roundUp = method switch
        {
            "ceil" => remainder > 0,
            "floor" => false,
            _ => remainder > factor - remainder || (remainder == factor - remainder && !quotient.IsEven),
        };
        var rv = (quotient + (roundUp ? 1 : 0)) * factor;
        if (rv < Int128.MinValue || rv > Int128.MaxValue) throw RoundTooLarge();
        return rv;
    }

    /// <summary>round_directed.</summary>
    private static double RoundDirected(double value, int precision, bool ceil)
    {
        if (!double.IsFinite(value)) return value;
        double factor = double.Parse("1e" + precision.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        double scaled = value * factor;
        if (double.IsInfinity(scaled)) return value;
        double rounded = ceil ? Math.Ceiling(scaled) : Math.Floor(scaled);
        // adding 0.0 turns -0.0 into 0.0 like Python's integer result does
        double rv = (rounded + 0.0) / factor;
        if (!double.IsFinite(rv)) throw RoundTooLarge();
        return rv;
    }

    /// <summary>round_with_negative_precision: the exact value rounded half to even to a multiple of 10^-precision.</summary>
    private static double RoundWithNegativePrecision(double value, int precision)
    {
        if (!double.IsFinite(value)) return value;
        long decimalPlace = -(long)precision;
        if (decimalPlace >= 309) return Math.CopySign(0.0, value);
        var coefficient = JinjaFormat.RoundToPowerOfTen(Math.Abs(value), (int)decimalPlace);
        if (coefficient.IsZero) return Math.CopySign(0.0, value);
        double rounded = double.Parse((double.IsNegative(value) ? "-" : "") + coefficient.ToString(CultureInfo.InvariantCulture) + "e"
            + decimalPlace.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        if (double.IsInfinity(rounded)) throw RoundTooLarge();
        return rounded;
    }

    /// <summary>Rust's `str::parse::&lt;f64&gt;`: an optional sign, then inf / infinity / nan (any case) or decimal digits
    /// with an optional fraction and exponent; no whitespace.</summary>
    public static bool TryParseRustF64(string s, out double value)
    {
        value = 0;
        if (!System.Text.RegularExpressions.Regex.IsMatch(s, @"\A[+-]?(?:(?i:inf|infinity|nan)|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\z"))
            return false;
        string t = s.TrimStart('+', '-');
        bool neg = s.StartsWith('-');
        if (t.Equals("nan", StringComparison.OrdinalIgnoreCase)) value = double.NaN;
        else if (t.Equals("inf", StringComparison.OrdinalIgnoreCase) || t.Equals("infinity", StringComparison.OrdinalIgnoreCase))
            value = neg ? double.NegativeInfinity : double.PositiveInfinity;
        else value = double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture);
        return true;
    }

    /// <summary>filters::int.</summary>
    private static JinjaValue Int(JinjaArgs a)
    {
        var value = a.Required(0);
        var defPos = a.Opt(1);
        var basePos = a.Opt(2);
        if (a.Count > 3) throw new JinjaException("too many arguments", "");
        var def = defPos is not null && !defPos.IsNone && !defPos.IsUndefined ? defPos : a.Kw("default") is { IsNone: false, IsUndefined: false } k ? k : null;
        long b = OptU32(basePos) ?? OptU32(a.Kw("base")) ?? 10;
        a.Done(3);
        switch (value.Tag)
        {
            case JinjaTag.Undefined:
            case JinjaTag.None: return def ?? JinjaValue.FromInt(0);
            case JinjaTag.Bool: return JinjaValue.FromInt(value.BoolValue ? 1 : 0);
            case JinjaTag.Int: return value;
            case JinjaTag.Float: return JinjaValue.FromInt(FloatToInt128(value.FloatValue));
            case JinjaTag.String:
            {
                string s = value.StringValue!;
                if (ParseInt(s, b) is Int128 i) return JinjaValue.FromInt(i);
                if (TryParseRustF64(s, out double f)) return JinjaValue.FromInt(FloatToInt128(f));
                return def ?? throw JinjaException.InvalidOperation(s.Length == 0 ? "cannot parse float from empty string" : "invalid float literal");
            }
            default:
                return def ?? throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(value.Kind)} to integer");
        }
    }

    /// <summary>Option&lt;u32&gt; from an argument.</summary>
    private static long? OptU32(JinjaValue? v)
    {
        var r = OptUsize(v is not null && v.Tag == JinjaTag.Int && v.IntValue < 0 ? throw JinjaException.InvalidOperation("cannot convert number to u32") : v);
        if (r is long x && x > uint.MaxValue) throw JinjaException.InvalidOperation("cannot convert number to u32");
        return r;
    }

    /// <summary>`f as i128`: saturating, NaN is 0.</summary>
    private static Int128 FloatToInt128(double f)
    {
        if (double.IsNaN(f)) return 0;
        if (f >= (double)Int128.MaxValue) return Int128.MaxValue;
        if (f <= (double)Int128.MinValue) return Int128.MinValue;
        return (Int128)Math.Truncate(f);
    }

    /// <summary>parse_int: like Python's int(s, base) without underscores or surrounding whitespace (i128).</summary>
    private static Int128? ParseInt(string s, long radix)
    {
        string prefix;
        switch (radix)
        {
            case 2: prefix = "0b"; break;
            case 8: prefix = "0o"; break;
            case 16: prefix = "0x"; break;
            case >= 3 and <= 36: prefix = ""; break;
            default: return null;
        }
        bool negative = false;
        string digits = s;
        if (digits.StartsWith('-'))
        {
            negative = true;
            digits = digits[1..];
        }
        else if (digits.StartsWith('+')) digits = digits[1..];
        if (prefix.Length > 0 && digits.Length >= prefix.Length && digits[..prefix.Length].Equals(prefix, StringComparison.OrdinalIgnoreCase))
            digits = digits[prefix.Length..];
        if (digits.Length == 0 || digits[0] is '+' or '-') return null;
        BigInteger v = 0;
        foreach (char c in digits)
        {
            int d = char.IsAsciiDigit(c) ? c - '0' : char.IsAsciiLetter(c) ? char.ToLowerInvariant(c) - 'a' + 10 : 99;
            if (d >= radix) return null;
            v = v * radix + d;
            if (v > Int128.MaxValue) return null;
        }
        return negative ? -(Int128)v : (Int128)v;
    }

    private static JinjaValue Float(JinjaArgs a)
    {
        var value = a.Required(0);
        var def = a.OptOrKw(1, "default");
        a.Done(2);
        switch (value.Tag)
        {
            case JinjaTag.Undefined:
            case JinjaTag.None: return def ?? JinjaValue.FromFloat(0.0);
            case JinjaTag.Bool: return JinjaValue.FromFloat(value.BoolValue ? 1 : 0);
            case JinjaTag.String:
                if (TryParseRustF64(value.StringValue!, out double f)) return JinjaValue.FromFloat(f);
                return def ?? throw JinjaException.InvalidOperation("invalid float literal");
            case JinjaTag.Int: return JinjaValue.FromFloat(JinjaOps.ToDouble(value.IntValue));
            case JinjaTag.Float: return value;
            default:
                return def ?? throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(value.Kind)} to float");
        }
    }

    private static JinjaValue Batch(JinjaArgs a)
    {
        var value = a.Required(0);
        long count = a.Required(1).AsI64 ?? throw JinjaException.InvalidOperation("count must be an integer");
        var fill = a.Opt(2);
        a.Done(3);
        if (count <= 0) throw JinjaException.InvalidOperation("count cannot be 0");
        var rv = new List<JinjaValue>();
        var tmp = new List<JinjaValue>();
        foreach (var item in value.Iterate())
        {
            if (tmp.Count == count)
            {
                rv.Add(JinjaValue.FromList(tmp));
                tmp = [];
            }
            tmp.Add(item);
        }
        if (tmp.Count > 0)
        {
            if (fill is not null) while (tmp.Count < count) tmp.Add(fill);
            rv.Add(JinjaValue.FromList(tmp));
        }
        return JinjaValue.FromList(rv);
    }

    private static JinjaValue SliceFilter(JinjaArgs a)
    {
        var value = a.Required(0);
        long count = a.Required(1).AsI64 ?? throw JinjaException.InvalidOperation("count must be an integer");
        var fill = a.Opt(2);
        a.Done(3);
        if (count <= 0) throw JinjaException.InvalidOperation("count cannot be 0");
        var items = value.Iterate();
        int len = items.Count;
        int per = (int)(len / count);
        int withExtra = (int)(len % count);
        int offset = 0;
        var rv = new List<JinjaValue>();
        for (int slice = 0; slice < count; slice++)
        {
            int start = offset + slice * per;
            if (slice < withExtra) offset++;
            int end = offset + (slice + 1) * per;
            var tmp = items.GetRange(start, end - start);
            if (fill is not null && slice >= withExtra) tmp.Add(fill);
            rv.Add(JinjaValue.FromList(tmp));
        }
        return JinjaValue.FromList(rv);
    }

    private static JinjaValue Sum(JinjaArgs a)
    {
        var values = a.Required(0);
        var attrV = a.OptOrKw(1, "attribute");
        var start = a.OptOrKw(2, "start") ?? JinjaValue.FromInt(0);
        a.Done(3);
        string? attr = attrV is null ? null : ToStr(attrV);
        var rv = start;
        foreach (var item in values.Iterate())
        {
            var v = attr is null ? item : item.GetPathOrDefault(attr, JinjaValue.Undefined);
            if (v.IsUndefined) continue;
            if (rv.IsNumber && !v.IsNumber && v.Tag != JinjaTag.Bool)
                throw JinjaException.InvalidOperation($"can only sum numbers, got {JinjaValue.KindName(v.Kind)}");
            rv = JinjaOps.Add(rv, v);
        }
        return rv;
    }

    private static JinjaValue SelectOrReject(JinjaState state, List<JinjaValue> args, bool invert, bool withAttr)
    {
        var value = Arg(args, 0);
        int next = 1;
        string? attr = null;
        if (withAttr) attr = ToStr(Arg(args, next++));
        string? testName = next < args.Count && !args[next].IsKwargs ? ToStr(args[next++]) : null;
        var testArgs = args.Skip(next).ToList();
        if (testName is not null && !state.Env.Tests.ContainsKey(testName)) throw new JinjaException("unknown test", "");
        var rv = new List<JinjaValue>();
        foreach (var item in value.Iterate())
        {
            var tv = attr is not null ? item.GetPath(attr) : item;
            bool passed = testName is not null
                ? JinjaInterpreter.CallTest(state, testName, [tv, .. testArgs])
                : tv.IsTrue;
            if (passed != invert) rv.Add(item);
        }
        return JinjaValue.FromList(rv);
    }

    private static JinjaValue Map(JinjaState state, List<JinjaValue> args)
    {
        var value = Arg(args, 0);
        var a = new JinjaArgs(args.Skip(1).ToList());
        var attr = a.Kw("attribute");
        var rv = new List<JinjaValue>();
        if (attr is not null)
        {
            if (a.Count > 0) throw new JinjaException("too many arguments", "");
            bool hasDefault = a.HasKw("default");
            var def = hasDefault ? a.Kw("default")! : JinjaValue.Undefined;
            foreach (var item in value.Iterate())
            {
                JinjaValue sub;
                try
                {
                    sub = attr.AsStr is string path ? item.GetPath(path) : item.GetItem(attr);
                }
                catch (JinjaException) when (!def.IsUndefined)
                {
                    rv.Add(def);
                    continue;
                }
                rv.Add(sub.IsUndefined ? def : sub);
            }
            a.Done(0);
            return JinjaValue.FromList(rv);
        }
        if (a.Count == 0) throw JinjaException.InvalidOperation("filter name is required");
        string name = a.Pos[0].AsStr ?? throw JinjaException.InvalidOperation("filter name must be a string");
        if (!state.Env.Filters.ContainsKey(name)) throw new JinjaException("unknown filter", "");
        var rest = args.Skip(2).ToList();
        foreach (var item in value.Iterate()) rv.Add(JinjaInterpreter.CallFilter(state, name, [item, .. rest]));
        return JinjaValue.FromList(rv);
    }

    private static JinjaValue Unique(JinjaArgs a)
    {
        var values = a.Required(0);
        var attrV = a.Kw("attribute");
        bool cs = BoolKw(a, "case_sensitive");
        a.Done(1);
        string? attr = attrV is null || attrV.IsNone ? null : ToStr(attrV);
        var seen = new List<JinjaValue>();
        var rv = new List<JinjaValue>();
        foreach (var item in values.Iterate())
        {
            var cmp = attr is null ? item : item.GetPathOrDefault(attr, JinjaValue.Undefined);
            var mem = !cs && cmp.AsStr is string s ? JinjaValue.FromString(s.ToLowerInvariant()) : cmp;
            if (!seen.Any(x => JinjaOps.Cmp(x, mem) == 0))
            {
                rv.Add(item);
                seen.Add(mem);
            }
        }
        return JinjaValue.FromList(rv);
    }

    private static JinjaValue Chain(List<JinjaValue> args)
    {
        if (args.Any(x => x.IsKwargs)) throw JinjaException.InvalidOperation("unexpected keyword arguments");
        if (args.All(v => v.Kind == JinjaKind.Map))
        {
            // MergeDict: later maps do not override earlier keys on lookup; iteration yields unique keys in order.
            var map = new JinjaMap();
            for (int i = args.Count - 1; i >= 0; i--)
            {
                foreach (var k in args[i].Iterate()) map.Set(k, args[i].GetItemOpt(k) ?? JinjaValue.Undefined);
            }
            var ordered = new JinjaMap();
            foreach (var v in args)
                foreach (var k in v.Iterate())
                    if (!ordered.TryGet(k, out _)) ordered.Set(k, args.First(x => x.GetItemOpt(k) is not null).GetItemOpt(k)!);
            return JinjaValue.FromMap(ordered);
        }
        var items = new List<JinjaValue>();
        foreach (var v in args) items.AddRange(v.Iterate());
        return args.All(v => v.Kind == JinjaKind.Seq) ? JinjaValue.FromList(items) : JinjaValue.FromIterable(items);
    }

    private static JinjaValue Zip(List<JinjaValue> args)
    {
        var lists = new List<List<JinjaValue>>();
        foreach (var v in args)
        {
            if (!v.IsIterableValue || v.IsKwargs) throw JinjaException.InvalidOperation($"zip filter argument must be iterable, got {JinjaValue.KindName(v.Kind)}");
            lists.Add(v.Iterate());
        }
        int n = lists.Min(l => l.Count);
        var rv = new List<JinjaValue>();
        for (int i = 0; i < n; i++) rv.Add(JinjaValue.FromTuple(lists.Select(l => l[i]).ToList()));
        return JinjaValue.FromIterable(rv);
    }

    // ---------------------------------------------------------------------------------------------- tests

    private static bool? IntIsOdd(JinjaValue v) => v.Tag switch
    {
        JinjaTag.Int => v.IntValue % 2 != 0,
        JinjaTag.Float when Math.Floor(v.FloatValue) == v.FloatValue && double.IsFinite(v.FloatValue) => Math.Abs(v.FloatValue % 2) == 1,
        _ => null,
    };

    /// <summary>tests::is_divisibleby_checked: dividing a number by zero fails like `%`.</summary>
    private static bool DivisibleBy(JinjaValue v, JinjaValue other)
    {
        static bool Numeric(JinjaValue x) => x.Kind is JinjaKind.Number or JinjaKind.Bool;
        static BigInteger? AsInt(JinjaValue x) => x.Tag switch { JinjaTag.Int => x.IntValue, JinjaTag.Bool => x.BoolValue ? 1 : 0, _ => null };
        if (Numeric(v) && Numeric(other) && !other.IsTrue)
        {
            JinjaOps.Rem(v, other);
            return false;
        }
        if (AsInt(v) is BigInteger a && AsInt(other) is BigInteger b) return !b.IsZero && (a % b).IsZero;
        if (v.Tag == JinjaTag.Float || other.Tag == JinjaTag.Float)
        {
            // coerce without loss: an integer must convert to a float exactly.
            static double? AsF64(JinjaValue x) => x.Tag switch
            {
                JinjaTag.Float => x.FloatValue,
                JinjaTag.Bool => x.BoolValue ? 1 : 0,
                JinjaTag.Int when double.IsFinite(JinjaOps.ToDouble(x.IntValue)) && new BigInteger(JinjaOps.ToDouble(x.IntValue)) == x.IntValue => JinjaOps.ToDouble(x.IntValue),
                _ => null,
            };
            if (AsF64(v) is double fa && AsF64(other) is double fb) return fa % fb == 0.0;
        }
        return false;
    }

    private static bool IsCase(JinjaValue v, bool upper)
    {
        if (v.AsStr is not string s) return false;
        bool hasCased = false;
        foreach (var r in s.EnumerateRunes())
        {
            bool isU = Rune.IsUpper(r), isL = Rune.IsLower(r);
            if (upper ? isL : isU) return false;
            if (!(upper ? isU : isL) && (Rune.ToLowerInvariant(r) != r || Rune.ToUpperInvariant(r) != r)) return false;
            hasCased |= upper ? isU : isL;
        }
        return hasCased;
    }

    private static bool SameAs(JinjaValue a, JinjaValue b)
    {
        if (a.IsObject || b.IsObject) return ReferenceEquals(a, b) || (a.IsObject && b.IsObject && ReferenceEquals(a.List ?? (object?)a.Map, b.List ?? (object?)b.Map) && (a.List ?? (object?)a.Map) is not null);
        if (a.Kind != b.Kind || a.IsInteger != b.IsInteger) return false;
        return JinjaOps.Eq(a, b);
    }

    // ---------------------------------------------------------------------------------------------- globals

    private static JinjaValue Range(JinjaArgs a)
    {
        long lower = a.Required(0).AsI64 ?? throw JinjaException.InvalidOperation("range requires integers");
        long? upper = a.Opt(1) is JinjaValue u && !u.IsNone ? u.AsI64 ?? throw JinjaException.InvalidOperation("range requires integers") : null;
        long? step = a.Opt(2) is JinjaValue s && !s.IsNone ? s.AsI64 ?? throw JinjaException.InvalidOperation("range requires integers") : null;
        a.Done(3);
        long start = upper is null ? 0 : lower, stop = upper ?? lower;
        long st = step ?? 1;
        if (st == 0) throw JinjaException.InvalidOperation("cannot create range with step of 0");
        var rv = new List<JinjaValue>();
        if (st > 0) for (long i = start; i < stop; i += st) { rv.Add(JinjaValue.FromInt(i)); if (rv.Count > 100000) break; }
        else for (long i = start; i > stop; i += st) { rv.Add(JinjaValue.FromInt(i)); if (rv.Count > 100000) break; }
        if (rv.Count > 100000) throw JinjaException.InvalidOperation("range has too many elements");
        return JinjaValue.FromIterable(rv);
    }

    private static JinjaValue Dict(JinjaArgs a)
    {
        var value = a.Opt(0);
        var map = new JinjaMap();
        if (value is not null && !value.IsUndefined)
        {
            if (value.Kind != JinjaKind.Map) throw new JinjaException("invalid operation", "");
            foreach (var k in value.Iterate()) map.Set(k, value.GetItemOpt(k) ?? JinjaValue.Undefined);
        }
        if (a.Count > 1) throw new JinjaException("too many arguments", "");
        foreach (var (k, v) in a.AllKw()) map.Set(k, v);
        return JinjaValue.FromMap(map);
    }

    private static JinjaValue Namespace(List<JinjaValue> args)
    {
        var ns = JinjaValue.NewNamespace();
        if (args.Count > 1) throw new JinjaException("too many arguments", "");
        if (args.Count == 1)
        {
            var defaults = args[0];
            if (defaults.Kind != JinjaKind.Map)
                throw JinjaException.InvalidOperation($"expected object or keyword arguments, got {JinjaValue.KindName(defaults.Kind)}");
            foreach (var k in defaults.Iterate())
                if (k.AsStr is string key) ns.Namespace![key] = defaults.GetItemOpt(k) ?? JinjaValue.Undefined;
        }
        return ns;
    }

    /// <summary>map.get(key[, default]) (unknown_method in minijinja_template.rs).</summary>
    private static JinjaValue MapGet(JinjaState state, JinjaValue value, string method, List<JinjaValue> args)
    {
        if (value.Kind != JinjaKind.Map || method != "get") throw new JinjaException("unknown method", "");
        if (args.Any(x => x.IsKwargs)) throw JinjaException.InvalidOperation("map.get does not accept keyword arguments");
        if (args.Count == 0) throw new JinjaException("missing argument", "");
        if (args.Count > 2) throw new JinjaException("too many arguments", "");
        var item = value.GetItem(args[0]);
        if (!item.IsUndefined) return item;
        return args.Count == 2 ? args[1] : JinjaValue.None;
    }

    /// <summary>strftime_now of minijinja_template.rs: chrono's format of the UTC time `now` (or the current time).</summary>
    private static JinjaValue StrftimeNow(JinjaState state, List<JinjaValue> args)
    {
        string format = ToStr(Arg(args, 0));
        if (args.Count > 1) throw new JinjaException("too many arguments", "");
        var now = state.Lookup("now");
        long ts;
        if (now is null || now.IsUndefined) ts = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        else ts = now.AsI64 ?? throw JinjaException.InvalidOperation("now must be an integer");
        DateTime dt;
        try { dt = DateTimeOffset.FromUnixTimeSeconds(ts).UtcDateTime; }
        catch (ArgumentOutOfRangeException) { throw JinjaException.InvalidOperation("invalid timestamp"); }
        return JinjaValue.FromString(ChronoFormat(dt, format));
    }

    private static readonly string[] Months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    private static readonly string[] Days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

    /// <summary>chrono::format::strftime for a UTC DateTime (the specifiers chat templates use).</summary>
    internal static string ChronoFormat(DateTime dt, string format)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < format.Length; i++)
        {
            char c = format[i];
            if (c != '%')
            {
                sb.Append(c);
                continue;
            }
            if (++i >= format.Length) throw JinjaException.InvalidOperation("invalid strftime format");
            char pad = '\0';
            if (format[i] is '-' or '_' or '0')
            {
                pad = format[i];
                if (++i >= format.Length) throw JinjaException.InvalidOperation("invalid strftime format");
            }
            string Num(long v, int width, char defPad)
            {
                char p = pad == '\0' ? defPad : pad;
                string s = v.ToString(CultureInfo.InvariantCulture);
                if (p == '-') return s;
                return s.PadLeft(width, p == '_' ? ' ' : '0');
            }
            int hour12 = dt.Hour % 12 == 0 ? 12 : dt.Hour % 12;
            switch (format[i])
            {
                case 'Y': sb.Append(dt.Year >= 0 && dt.Year <= 9999 ? Num(dt.Year, 4, '0') : "+" + dt.Year); break;
                case 'C': sb.Append(Num(dt.Year / 100, 2, '0')); break;
                case 'y': sb.Append(Num(dt.Year % 100, 2, '0')); break;
                case 'm': sb.Append(Num(dt.Month, 2, '0')); break;
                case 'b': case 'h': sb.Append(Months[dt.Month - 1][..3]); break;
                case 'B': sb.Append(Months[dt.Month - 1]); break;
                case 'd': sb.Append(Num(dt.Day, 2, '0')); break;
                case 'e': sb.Append(Num(dt.Day, 2, ' ')); break;
                case 'a': sb.Append(Days[(int)dt.DayOfWeek][..3]); break;
                case 'A': sb.Append(Days[(int)dt.DayOfWeek]); break;
                case 'w': sb.Append((int)dt.DayOfWeek); break;
                case 'u': sb.Append(dt.DayOfWeek == DayOfWeek.Sunday ? 7 : (int)dt.DayOfWeek); break;
                case 'j': sb.Append(Num(dt.DayOfYear, 3, '0')); break;
                case 'H': sb.Append(Num(dt.Hour, 2, '0')); break;
                case 'k': sb.Append(Num(dt.Hour, 2, ' ')); break;
                case 'I': sb.Append(Num(hour12, 2, '0')); break;
                case 'l': sb.Append(Num(hour12, 2, ' ')); break;
                case 'P': sb.Append(dt.Hour < 12 ? "am" : "pm"); break;
                case 'p': sb.Append(dt.Hour < 12 ? "AM" : "PM"); break;
                case 'M': sb.Append(Num(dt.Minute, 2, '0')); break;
                case 'S': sb.Append(Num(dt.Second, 2, '0')); break;
                case 'Z': sb.Append("UTC"); break;
                case 'z': sb.Append("+0000"); break;
                case 's': sb.Append(new DateTimeOffset(dt, TimeSpan.Zero).ToUnixTimeSeconds()); break;
                case 'F': sb.Append(ChronoFormat(dt, "%Y-%m-%d")); break;
                case 'D': case 'x': sb.Append(ChronoFormat(dt, "%m/%d/%y")); break;
                case 'T': case 'X': sb.Append(ChronoFormat(dt, "%H:%M:%S")); break;
                case 'R': sb.Append(ChronoFormat(dt, "%H:%M")); break;
                case 'r': sb.Append(ChronoFormat(dt, "%I:%M:%S %p")); break;
                case 'c': sb.Append(ChronoFormat(dt, "%a %b %e %T %Y")); break;
                case 'n': sb.Append('\n'); break;
                case 't': sb.Append('\t'); break;
                case '%': sb.Append('%'); break;
                default: throw JinjaException.InvalidOperation("invalid strftime format");
            }
        }
        return sb.ToString();
    }

    // ---------------------------------------------------------------------------------------------- tojson

    /// <summary>tojson of minijinja_template.rs: serde_json with ", " and ": " separators.</summary>
    public static string ToJson(JinjaValue v)
    {
        var sb = new StringBuilder();
        WriteJson(sb, v);
        return sb.ToString();
    }

    private static void WriteJson(StringBuilder sb, JinjaValue v)
    {
        switch (v.Tag)
        {
            case JinjaTag.Undefined:
            case JinjaTag.None:
                sb.Append("null");
                break;
            case JinjaTag.Bool:
                sb.Append(v.BoolValue ? "true" : "false");
                break;
            case JinjaTag.Int:
                sb.Append(v.IntValue.ToString(CultureInfo.InvariantCulture));
                break;
            case JinjaTag.Float:
                sb.Append(double.IsFinite(v.FloatValue) ? FloatFormat.Ryu(v.FloatValue) : "null");
                break;
            case JinjaTag.String:
                WriteJsonString(sb, v.StringValue!);
                break;
            case JinjaTag.List:
                sb.Append('[');
                for (int i = 0; i < v.List!.Count; i++)
                {
                    if (i > 0) sb.Append(", ");
                    WriteJson(sb, v.List[i]);
                }
                sb.Append(']');
                break;
            case JinjaTag.Callable:
                throw JinjaException.InvalidOperation("cannot serialize a callable");
            default:
            {
                sb.Append('{');
                bool first = true;
                foreach (var k in v.Iterate())
                {
                    if (!first) sb.Append(", ");
                    first = false;
                    string key = k.Tag switch
                    {
                        JinjaTag.String => k.StringValue!,
                        JinjaTag.Int => k.IntValue.ToString(CultureInfo.InvariantCulture),
                        JinjaTag.Bool => k.BoolValue ? "true" : "false",
                        _ => throw JinjaException.InvalidOperation("key must be a string"),
                    };
                    WriteJsonString(sb, key);
                    sb.Append(": ");
                    WriteJson(sb, v.GetItemOpt(k) ?? JinjaValue.Undefined);
                }
                sb.Append('}');
                break;
            }
        }
    }

    private static void WriteJsonString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else sb.Append(c);
                    break;
            }
        }
        sb.Append('"');
    }

    // ---------------------------------------------------------------------------------------------- indent, groupby,
    // pprint, format, debug

    /// <summary>Option&lt;usize&gt; from an argument (none / undefined / missing are None).</summary>
    private static long? OptUsize(JinjaValue? v)
    {
        if (v is null || v.IsNone || v.IsUndefined) return null;
        long? r = v.Tag switch
        {
            JinjaTag.Bool => v.BoolValue ? 1 : 0,
            JinjaTag.Int => v.IntValue >= 0 && v.IntValue <= long.MaxValue ? (long)v.IntValue : null,
            JinjaTag.Float when (double)(long)v.FloatValue == v.FloatValue && v.FloatValue >= 0 => (long)v.FloatValue,
            _ => null,
        };
        return r ?? throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(v.Kind)} to usize");
    }

    /// <summary>Option&lt;bool&gt; from an argument.</summary>
    private static bool? OptBool(JinjaValue? v)
    {
        if (v is null || v.IsNone || v.IsUndefined) return null;
        return v.Tag == JinjaTag.Bool ? v.BoolValue : throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(v.Kind)} to bool");
    }

    /// <summary>filters::indent: indents every line but the first (or all with `first`), blank lines only with `blank`.</summary>
    private static JinjaValue Indent(JinjaArgs a)
    {
        var value = a.Required(0);
        string input = ToStr(value);
        long? widthPos = OptUsize(a.Opt(1));
        bool? firstPos = OptBool(a.Opt(2));
        bool? blankPos = OptBool(a.Opt(3));
        if (a.Count > 4) throw new JinjaException("too many arguments", "");
        long width = widthPos ?? OptUsize(a.Kw("width")) ?? 4;
        bool indentFirst = firstPos ?? OptBool(a.Kw("first")) ?? false;
        bool indentBlank = blankPos ?? OptBool(a.Kw("blank")) ?? false;
        a.Done(4);

        static string StripTrailingNewline(string s)
        {
            if (s.EndsWith('\n')) s = s[..^1];
            if (s.EndsWith('\r')) s = s[..^1];
            return s;
        }
        input = StripTrailingNewline(input);
        string indentWith = new(' ', (int)Math.Min(width, int.MaxValue));
        var output = new StringBuilder();
        var lines = input.Split('\n');
        int start = 0;
        if (!indentFirst)
        {
            output.Append(lines[0]).Append('\n');
            start = 1;
        }
        for (int i = start; i < lines.Length; i++)
        {
            string line = lines[i];
            // A blank line in CRLF text is a lone "\r" after splitting on '\n'.
            if (line.Length == 0 || line == "\r")
            {
                if (indentBlank) output.Append(indentWith);
                output.Append(line);
            }
            else output.Append(indentWith).Append(line);
            output.Append('\n');
        }
        return PreserveSafety(value, StripTrailingNewline(output.ToString()));
    }

    /// <summary>filters::groupby: sorts by the attribute (case-insensitively unless case_sensitive) and groups equal
    /// keys into (grouper, list) tuples labelled with the first item's key.</summary>
    private static JinjaValue GroupBy(JinjaArgs a)
    {
        var value = a.Required(0);
        var attrPos = a.Opt(1);
        var def = a.Kw("default") ?? JinjaValue.Undefined;
        bool cs = OptBool(a.Kw("case_sensitive")) ?? false;
        string attr;
        if (attrPos is not null && !attrPos.IsNone && !attrPos.IsUndefined) attr = AsStrArg(attrPos);
        else
        {
            var kw = a.Kw("attribute");
            if (kw is null) throw new JinjaException("missing argument", "missing keyword argument 'attribute'");
            attr = AsStrArg(kw);
        }
        var items = value.Iterate();
        var keyed = items.Select(item => (Key: item.GetPathOrDefault(attr, def), Item: item)).ToList();
        StableSort(keyed, (p, q) => CmpHelper(p.Key, q.Key, cs, false));
        a.Done(2);
        var rv = new List<JinjaValue>();
        JinjaValue? grouper = null;
        var list = new List<JinjaValue>();
        foreach (var (key, item) in keyed)
        {
            if (grouper is null || CmpHelper(grouper, key, cs, false) != 0)
            {
                if (grouper is not null)
                {
                    rv.Add(JinjaValue.FromGroupTuple(grouper, list));
                    list = [];
                }
                grouper = key;
            }
            list.Add(item);
        }
        if (list.Count > 0) rv.Add(JinjaValue.FromGroupTuple(grouper!, list));
        return JinjaValue.FromList(rv);
    }

    /// <summary>The &amp;str argument conversion.</summary>
    private static string AsStrArg(JinjaValue v) =>
        v.AsStr ?? throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(v.Kind)} to string");

    /// <summary>`{:#?}` of a value (filters::pprint).</summary>
    public static string Pretty(JinjaValue v)
    {
        var sb = new StringBuilder();
        v.DebugPretty(sb);
        return sb.ToString();
    }

    /// <summary>filters::format: printf-style formatting; a safe format string escapes the (unsafe, non-numeric)
    /// arguments for the current auto escaping and returns a safe string.</summary>
    private static JinjaValue FormatFilter(JinjaState state, List<JinjaValue> args)
    {
        if (args.Count == 0) throw new JinjaException("missing argument", "");
        var formatStr = args[0];
        string str = formatStr.AsStr ?? throw JinjaException.InvalidOperation("value is not a string");
        var rest = args.GetRange(1, args.Count - 1);
        if (formatStr.IsSafe)
        {
            string output = JinjaFormat.FormatWith(str, rest, (value, conversion) =>
            {
                if (conversion == JinjaFormat.Conversion.Character)
                    throw JinjaException.InvalidOperation("character formatting is not supported for safe format strings");
                // Strings are escaped before width and precision apply (like MarkupSafe); numbers stay typed.
                if (value.IsSafe || value.Kind is JinjaKind.Bool or JinjaKind.Number) return null;
                return JinjaValue.FromString(Escape(state, value).StringValue!);
            });
            return JinjaValue.FromSafeString(output);
        }
        return JinjaValue.FromString(JinjaFormat.FormatWith(str, rest, (_, _) => null));
    }

    /// <summary>functions::debug: the render state (no arguments), the argument, or the list of arguments, as `{:#?}`.</summary>
    private static JinjaValue Debug(JinjaState state, List<JinjaValue> args)
    {
        if (args.Any(x => x.IsKwargs)) throw new JinjaException("too many arguments", "unexpected keyword arguments");
        if (args.Count == 0) return JinjaValue.FromString(DebugState(state));
        if (args.Count == 1) return JinjaValue.FromString(Pretty(args[0]));
        return JinjaValue.FromString(Pretty(JinjaValue.FromList(args)));
    }

    /// <summary>`{:#?}` of State: name, current block, auto escaping, the context's known variables and the
    /// environment (globals, test and filter names, template names).</summary>
    /// <remarks>Port note: the environment's templates are listed in name order (minijinja keeps them in a HashMap;
    /// PromptTemplate's environment holds only "template").</remarks>
    private static string DebugState(JinjaState state)
    {
        var fields = new List<(string Name, Action<StringBuilder> Value)>
        {
            ("name", b => b.Append(JinjaValue.RustStrDebug(state.Name))),
            ("current_block", b =>
            {
                if (state.CurrentBlock is null) b.Append("None");
                else JinjaValue.PrettyContainer(b, "Some(", ")", [x => x.Append(JinjaValue.RustStrDebug(state.CurrentBlock))]);
            }),
            ("auto_escape", b => b.Append(state.AutoEscape.ToString())),
            ("ctx", b => JinjaValue.PrettyContainer(b, "{", "}", state.KnownVariables().Select<string, Action<StringBuilder>>(k => x =>
            {
                x.Append(JinjaValue.RustStrDebug(k)).Append(": ");
                (state.Lookup(k) ?? JinjaValue.Undefined).DebugPretty(x);
            }))),
            ("env", b => PrettyStruct(b, "Environment", [
                ("globals", x => JinjaValue.PrettyContainer(x, "{", "}", state.Env.Globals.Keys.Order(StringComparer.Ordinal)
                    .Select<string, Action<StringBuilder>>(k => y =>
                    {
                        y.Append(JinjaValue.RustStrDebug(k)).Append(": ");
                        state.Env.Globals[k].DebugPretty(y);
                    }))),
                ("tests", x => PrettyNames(x, state.Env.Tests.Keys)),
                ("filters", x => PrettyNames(x, state.Env.Filters.Keys)),
                ("templates", x => PrettyNames(x, state.Env.Templates.Keys)),
            ])),
        };
        var sb = new StringBuilder();
        PrettyStruct(sb, "State", fields);
        return sb.ToString();
    }

    private static void PrettyNames(StringBuilder sb, IEnumerable<string> names) =>
        JinjaValue.PrettyContainer(sb, "[", "]", names.Order(StringComparer.Ordinal).Select<string, Action<StringBuilder>>(n => b => b.Append(JinjaValue.RustStrDebug(n))));

    /// <summary>DebugStruct with the alternate flag: `Name {`, one `field: value,` per line, `}`.</summary>
    private static void PrettyStruct(StringBuilder sb, string name, List<(string Name, Action<StringBuilder> Value)> fields) =>
        JinjaValue.PrettyContainer(sb, name + " {", "}", fields.Select<(string Name, Action<StringBuilder> Value), Action<StringBuilder>>(f => b =>
        {
            b.Append(f.Name).Append(": ");
            f.Value(b);
        }));
}
