// Builtin filters, tests and globals of minijinja 3.1.0 (src/defaults.rs, filters.rs, tests.rs, functions.rs) and the
// additions LiteRT-LM's environment registers (runtime/components/rust/minijinja_template.rs: strftime_now,
// raise_exception, tojson with ", " / ": " separators, lstrip, rstrip, the `none` test and map.get).
//
// Port note: groupby, indent, format, pprint, urlencode and debug are not ported (no chat template in the repository
// uses them); calling them fails like an unknown filter or function. Case conversions use .NET's invariant mappings
// with the expansions and final sigma of Rust's full mappings added (JinjaCase).
using System.Globalization;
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
        f["escape"] = f["e"] = (_, a) => Unary(a, Escape);
        f["lower"] = (_, a) => Unary(a, v => PreserveSafety(v, JinjaCase.ToLower(ToStr(v))));
        f["upper"] = (_, a) => Unary(a, v => PreserveSafety(v, JinjaCase.ToUpper(ToStr(v))));
        f["title"] = (_, a) => Unary(a, v => JinjaValue.FromString(Title(ToStr(v))));
        f["capitalize"] = (_, a) => Unary(a, Capitalize);
        f["replace"] = (_, a) => Replace(new JinjaArgs(a));
        f["length"] = f["count"] = (_, a) => Unary(a, Length);
        f["dictsort"] = (_, a) => DictSort(new JinjaArgs(a));
        f["items"] = (_, a) => Unary(a, Items);
        f["reverse"] = (_, a) => Unary(a, Reverse);
        f["trim"] = (_, a) => Trim(new JinjaArgs(a), 0);
        f["join"] = (_, a) => Join(new JinjaArgs(a));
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

        var g = env.Globals;
        g["range"] = Fn("range", (_, a) => Range(new JinjaArgs(a)));
        g["dict"] = Fn("dict", (_, a) => Dict(new JinjaArgs(a)));
        g["namespace"] = Fn("namespace", (_, a) => Namespace(a));
        g["strftime_now"] = Fn("strftime_now", StrftimeNow);
        g["raise_exception"] = Fn("raise_exception", (_, a) => throw JinjaException.InvalidOperation(ToStr(Arg(a, 0))));
        env.UnknownMethodCallback = MapGet;
    }

    private static JinjaValue Fn(string name, JinjaFunction fn) => JinjaValue.FromCallable(new JinjaCallable(name, fn, false));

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

    private static JinjaValue Escape(JinjaValue v)
    {
        if (v.IsSafe) return v;
        string s = v.Display();
        var sb = new StringBuilder(s.Length);
        foreach (char c in s)
        {
            sb.Append(c switch
            {
                '<' => "&lt;",
                '>' => "&gt;",
                '&' => "&amp;",
                '"' => "&quot;",
                '\'' => "&#x27;",
                '/' => "&#x2f;",
                _ => c.ToString(),
            });
        }
        return JinjaValue.FromSafeString(sb.ToString());
    }

    private static string Title(string v)
    {
        static bool Sep(char c) => c is '-' or '(' or '{' or '[' or '<' || char.IsWhiteSpace(c);
        var sb = new StringBuilder(v.Length);
        bool cap = true;
        foreach (var r in v.EnumerateRunes())
        {
            string ch = r.ToString();
            if (r.IsBmp && Sep((char)r.Value))
            {
                sb.Append(ch);
                cap = true;
            }
            else if (cap)
            {
                sb.Append(r.IsAscii ? ch.ToUpperInvariant() : JinjaCase.UpperRune(r));
                cap = false;
            }
            else sb.Append(r.IsAscii ? ch.ToLowerInvariant() : JinjaCase.LowerRune(r));
        }
        return sb.ToString();
    }

    private static JinjaValue Capitalize(JinjaValue v)
    {
        string s = ToStr(v);
        if (s.Length == 0) return PreserveSafety(v, "");
        var first = Rune.GetRuneAt(s, 0);
        string head = first.ToString();
        return PreserveSafety(v, JinjaCase.UpperRune(first) + JinjaCase.ToLower(s[head.Length..]));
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

    private static JinjaValue Replace(JinjaArgs a)
    {
        var value = a.Required(0);
        string from = ToStr(a.Required(1));
        string to = ToStr(a.Required(2));
        var countV = a.OptOrKw(3, "count");
        a.Done(4);
        long count = countV is null ? long.MaxValue : countV.AsI64 is long c && c >= 0 ? c : long.MaxValue;
        return JinjaValue.FromString(ReplaceN(ToStr(value), from, to, count));
    }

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

    private static JinjaValue Join(JinjaArgs a)
    {
        var value = a.Required(0);
        var joiner = a.Opt(1) ?? a.Kw("d");
        var attribute = a.Opt(2) ?? a.Kw("attribute");
        a.Done(3);
        string j = joiner is null || joiner.IsNone ? "" : ToStr(joiner);
        string? attr = attribute is null || attribute.IsNone ? null : ToStr(attribute);
        List<JinjaValue> items;
        try { items = value.Iterate(); }
        catch (JinjaException) { throw JinjaException.InvalidOperation($"cannot join value of type {JinjaValue.KindName(value.Kind)}"); }
        var sb = new StringBuilder();
        for (int i = 0; i < items.Count; i++)
        {
            if (i > 0) sb.Append(j);
            var item = attr is null ? items[i] : items[i].GetPathOrDefault(attr, JinjaValue.Undefined);
            sb.Append(item.Display());
        }
        return JinjaValue.FromString(sb.ToString());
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
        JinjaTag.Int => v.IntValue == Int128.MinValue ? throw JinjaException.InvalidOperation("overflow on abs") : JinjaValue.FromInt(Int128.Abs(v.IntValue)),
        JinjaTag.Float => JinjaValue.FromFloat(Math.Abs(v.FloatValue)),
        _ => throw JinjaException.InvalidOperation("cannot get absolute value"),
    };

    private static JinjaValue Round(JinjaArgs a)
    {
        var value = a.Required(0);
        int precision = (int)(a.OptOrKw(1, "precision")?.AsI64 ?? 0);
        string method = a.OptOrKw(2, "method")?.AsStr ?? "common";
        a.Done(3);
        if (method is not ("common" or "ceil" or "floor")) throw JinjaException.InvalidOperation("method must be common, ceil or floor");
        if (value.Tag == JinjaTag.Int)
        {
            if (precision >= 0) return value;
            Int128 p = Int128.CreateChecked(Math.Pow(10, -precision));
            Int128 v = value.IntValue;
            Int128 q = v / p, r = v % p;
            Int128 rounded = method switch
            {
                "ceil" => (r > 0 ? q + 1 : q) * p,
                "floor" => (r < 0 ? q - 1 : q) * p,
                _ => (Int128.Abs(r) * 2 >= p ? q + Int128.Sign(v) : q) * p,
            };
            return JinjaValue.FromInt(rounded);
        }
        if (value.Tag == JinjaTag.Float)
        {
            double v = value.FloatValue;
            double m = Math.Pow(10, precision);
            if (method == "ceil") return JinjaValue.FromFloat(Math.Ceiling(v * m) / m);
            if (method == "floor") return JinjaValue.FromFloat(Math.Floor(v * m) / m);
            if (precision >= 0)
            {
                // format!("{val:.precision$}") rounds the exact binary value half to even; "F" formatting in .NET
                // rounds the exact value too.
                if (precision > 1074) return value;
                return JinjaValue.FromFloat(double.Parse(v.ToString("F" + precision.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture), CultureInfo.InvariantCulture));
            }
            return JinjaValue.FromFloat(Math.Round(v / Math.Pow(10, -precision), MidpointRounding.AwayFromZero) * Math.Pow(10, -precision));
        }
        throw JinjaException.InvalidOperation($"cannot round value ({JinjaValue.KindName(value.Kind)})");
    }

    private static JinjaValue Int(JinjaArgs a)
    {
        var value = a.Required(0);
        var def = a.OptOrKw(1, "default");
        uint b = (uint)(a.OptOrKw(2, "base")?.AsI64 ?? 10);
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
                if (double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double f) && !s.Contains(','))
                    return JinjaValue.FromInt(FloatToInt128(f));
                return def ?? throw JinjaException.InvalidOperation("invalid float literal");
            }
            default:
                return def ?? throw JinjaException.InvalidOperation($"cannot convert {JinjaValue.KindName(value.Kind)} to integer");
        }
    }

    private static Int128 FloatToInt128(double f)
    {
        if (double.IsNaN(f)) return 0;
        if (f >= (double)Int128.MaxValue) return Int128.MaxValue;
        if (f <= (double)Int128.MinValue) return Int128.MinValue;
        return (Int128)Math.Truncate(f);
    }

    private static Int128? ParseInt(string s, uint radix)
    {
        string t = s.Trim().Replace("_", "");
        bool neg = false;
        if (t.StartsWith('-')) { neg = true; t = t[1..]; }
        else if (t.StartsWith('+')) t = t[1..];
        if (radix == 16 && (t.StartsWith("0x") || t.StartsWith("0X"))) t = t[2..];
        else if (radix == 8 && (t.StartsWith("0o") || t.StartsWith("0O"))) t = t[2..];
        else if (radix == 2 && (t.StartsWith("0b") || t.StartsWith("0B"))) t = t[2..];
        if (t.Length == 0) return null;
        Int128 v = 0;
        foreach (char c in t)
        {
            int d = char.IsAsciiDigit(c) ? c - '0' : char.IsAsciiLetter(c) ? char.ToLowerInvariant(c) - 'a' + 10 : 99;
            if (d >= radix) return null;
            try { v = checked(v * (int)radix + d); }
            catch (OverflowException) { return null; }
        }
        return neg ? -v : v;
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
                if (double.TryParse(value.StringValue, NumberStyles.Float, CultureInfo.InvariantCulture, out double f)) return JinjaValue.FromFloat(f);
                return def ?? throw JinjaException.InvalidOperation("invalid float literal");
            case JinjaTag.Int: return JinjaValue.FromFloat((double)value.IntValue);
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

    private static bool DivisibleBy(JinjaValue v, JinjaValue other)
    {
        try
        {
            if (v.Tag == JinjaTag.Int && other.Tag == JinjaTag.Int) return other.IntValue != 0 && v.IntValue % other.IntValue == 0;
            var r = JinjaOps.Rem(v, other);
            return r.Tag == JinjaTag.Int ? r.IntValue == 0 : r.Tag == JinjaTag.Float && r.FloatValue == 0;
        }
        catch (JinjaException)
        {
            return false;
        }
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
}
