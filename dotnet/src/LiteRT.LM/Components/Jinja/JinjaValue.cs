// Value model of minijinja 3.1.0 (src/value/mod.rs, value/ops.rs, value/object.rs, value/namespace_object.rs,
// vm/loop_object.rs): kinds, truthiness, Display / Debug rendering, equality and total ordering, arithmetic,
// slicing, containment and item lookup. Used by PromptTemplate (runtime/components/rust/minijinja_template.rs).
//
// Port note: minijinja keeps integers as u64 / i64 / u128 / i128 and does exact math in i128::MIN..=u128::MAX
// (WideInt); the port keeps every integer as a BigInteger and checks results against that range. Strings are .NET strings; every length, index and slice counts
// Unicode scalar values like Rust's chars(). Lazy iterables (range, items, reverse, slices, list concatenation) are
// materialized lists that keep the Iterable kind, so kind tests, rendering and loop lengths behave the same.
using System.Globalization;
using System.Numerics;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

/// <summary>Kinds in minijinja's ValueKind order (ordering between kinds compares by this order).</summary>
internal enum JinjaKind { Undefined, None, Bool, Number, String, Bytes, Seq, Map, Iterable, Plain }

internal enum JinjaTag { Undefined, None, Bool, Int, Float, String, List, Map, Namespace, Loop, Callable, Kwargs }

/// <summary>Error raised while compiling or rendering a template (minijinja's Error with its ErrorKind).</summary>
internal sealed class JinjaException(string kind, string detail) : Exception(detail.Length == 0 ? kind : $"{kind}: {detail}")
{
    public string Kind { get; } = kind;
    public string Detail { get; } = detail;
    public static JinjaException InvalidOperation(string detail) => new("invalid operation", detail);
    public static JinjaException Syntax(string detail) => new("syntax error", detail);
    public static JinjaException UndefinedError() => new("undefined value", "");
}

/// <summary>An insertion-ordered map (minijinja ValueMap with the preserve_order feature: IndexMap).</summary>
internal sealed class JinjaMap
{
    private readonly Dictionary<JinjaValue, int> _index = new(JinjaValueEqualityComparer.Instance);
    public readonly List<JinjaValue> Keys = [];
    public readonly List<JinjaValue> Values = [];

    public int Count => Keys.Count;

    public void Set(JinjaValue key, JinjaValue value)
    {
        if (_index.TryGetValue(key, out int i)) { Values[i] = value; return; }
        _index[key] = Keys.Count;
        Keys.Add(key);
        Values.Add(value);
    }

    public bool TryGet(JinjaValue key, out JinjaValue value)
    {
        if (_index.TryGetValue(key, out int i)) { value = Values[i]; return true; }
        value = JinjaValue.Undefined;
        return false;
    }
}

internal delegate JinjaValue JinjaFunction(JinjaState state, List<JinjaValue> args);

/// <summary>A callable value: a builtin function, a filter / test used as a value, or a macro.</summary>
internal sealed class JinjaCallable(string name, JinjaFunction fn, bool isMacro, string? typeName = null)
{
    public string Name { get; } = name;
    public JinjaFunction Fn { get; } = fn;
    public bool IsMacro { get; } = isMacro;

    /// <summary>What BoxedFunction's Debug prints with the debug feature: the Rust function's std::any::type_name.</summary>
    public string TypeName { get; } = typeName ?? "function";

    /// <summary>A macro's argument names (its `arguments` attribute).</summary>
    public List<string> ArgNames { get; init; } = [];

    /// <summary>Whether a macro references `caller` (its `caller` attribute; only then it accepts a caller).</summary>
    public bool CallerReference { get; init; }
}

/// <summary>The loop object (vm/loop_object.rs) with the adjacent_loop_items feature.</summary>
internal sealed class JinjaLoop
{
    public long Index = -1; // !0 before the first iteration
    public int? Length;
    public int Depth;
    public List<JinjaValue> Items = [];
    public List<JinjaValue>? LastChanged;
    public Func<JinjaValue, JinjaValue>? Recurse;

    public JinjaValue Get(string key)
    {
        if (Index < 0) return JinjaValue.Undefined;
        long idx = Index;
        if (key == "index") return JinjaValue.FromInt(idx + 1);
        return key switch
        {
            "index0" => JinjaValue.FromInt(idx),
            "length" => Length is int l ? JinjaValue.FromInt(l) : JinjaValue.Undefined,
            "revindex" => Length is int l2 ? JinjaValue.FromInt(Math.Max(0, l2 - idx)) : JinjaValue.Undefined,
            "revindex0" => Length is int l3 ? JinjaValue.FromInt(Math.Max(0, Math.Max(0, l3 - idx) - 1)) : JinjaValue.Undefined,
            "first" => JinjaValue.FromBool(idx == 0),
            "last" => JinjaValue.FromBool(Length is int l4 && (l4 == 0 || idx == l4 - 1)),
            "depth" => JinjaValue.FromInt(Depth + 1),
            "depth0" => JinjaValue.FromInt(Depth),
            "previtem" => idx >= 1 ? Items[(int)idx - 1] : JinjaValue.Undefined,
            "nextitem" => idx + 1 < Items.Count ? Items[(int)idx + 1] : JinjaValue.Undefined,
            _ => JinjaValue.Undefined,
        };
    }
}

internal sealed class JinjaValue
{
    public JinjaTag Tag { get; private init; }
    public bool BoolValue { get; private init; }
    public BigInteger IntValue { get; private init; }
    public double FloatValue { get; private init; }
    public string? StringValue { get; private init; }
    public bool IsSafe { get; private init; }
    public List<JinjaValue>? List { get; private init; }
    public bool IsTuple { get; private init; }
    public bool IsIterable { get; private init; }
    /// <summary>groupby's GroupTuple: a two item sequence with `grouper` / `list` attributes.</summary>
    public bool IsGroupTuple { get; private init; }
    public JinjaMap? Map { get; private init; }
    /// <summary>An imported module (vm/module_object.rs): the exported locals (Map) and the rendered output.</summary>
    public JinjaValue? ModuleOutput { get; private init; }
    public SortedDictionary<string, JinjaValue>? Namespace { get; private init; }
    public JinjaLoop? Loop { get; private init; }
    public JinjaCallable? Callable { get; private init; }

    public static readonly JinjaValue Undefined = new() { Tag = JinjaTag.Undefined };
    public static readonly JinjaValue None = new() { Tag = JinjaTag.None };
    public static readonly JinjaValue True = new() { Tag = JinjaTag.Bool, BoolValue = true };
    public static readonly JinjaValue False = new() { Tag = JinjaTag.Bool, BoolValue = false };
    public static readonly JinjaValue EmptyString = new() { Tag = JinjaTag.String, StringValue = "" };

    public static JinjaValue FromBool(bool b) => b ? True : False;
    public static JinjaValue FromInt(BigInteger i) => new() { Tag = JinjaTag.Int, IntValue = i };
    public static JinjaValue FromFloat(double f) => new() { Tag = JinjaTag.Float, FloatValue = f };
    public static JinjaValue FromString(string s) => new() { Tag = JinjaTag.String, StringValue = s };
    public static JinjaValue FromSafeString(string s) => new() { Tag = JinjaTag.String, StringValue = s, IsSafe = true };
    public static JinjaValue FromList(List<JinjaValue> items) => new() { Tag = JinjaTag.List, List = items };
    public static JinjaValue FromTuple(List<JinjaValue> items) => new() { Tag = JinjaTag.List, List = items, IsTuple = true };
    public static JinjaValue FromIterable(List<JinjaValue> items) => new() { Tag = JinjaTag.List, List = items, IsIterable = true };
    public static JinjaValue FromMap(JinjaMap map) => new() { Tag = JinjaTag.Map, Map = map };
    public static JinjaValue FromModule(JinjaMap values, JinjaValue output) => new() { Tag = JinjaTag.Map, Map = values, ModuleOutput = output };
    public static JinjaValue FromGroupTuple(JinjaValue grouper, List<JinjaValue> list) =>
        new() { Tag = JinjaTag.List, List = [grouper, FromIterable(list)], IsGroupTuple = true };
    public static JinjaValue FromKwargs(JinjaMap map) => new() { Tag = JinjaTag.Kwargs, Map = map };
    public static JinjaValue NewNamespace() => new() { Tag = JinjaTag.Namespace, Namespace = new(StringComparer.Ordinal) };
    public static JinjaValue FromLoop(JinjaLoop loop) => new() { Tag = JinjaTag.Loop, Loop = loop };
    public static JinjaValue FromCallable(JinjaCallable c) => new() { Tag = JinjaTag.Callable, Callable = c };

    public bool IsUndefined => Tag == JinjaTag.Undefined;
    public bool IsNone => Tag == JinjaTag.None;
    public bool IsString => Tag == JinjaTag.String;
    public bool IsNumber => Tag is JinjaTag.Int or JinjaTag.Float;
    public bool IsInteger => Tag == JinjaTag.Int;
    public bool IsKwargs => Tag == JinjaTag.Kwargs;
    public bool IsObject => Tag is JinjaTag.List or JinjaTag.Map or JinjaTag.Namespace or JinjaTag.Loop or JinjaTag.Callable or JinjaTag.Kwargs;

    public JinjaKind Kind => Tag switch
    {
        JinjaTag.Undefined => JinjaKind.Undefined,
        JinjaTag.None => JinjaKind.None,
        JinjaTag.Bool => JinjaKind.Bool,
        JinjaTag.Int or JinjaTag.Float => JinjaKind.Number,
        JinjaTag.String => JinjaKind.String,
        JinjaTag.List => IsIterable ? JinjaKind.Iterable : JinjaKind.Seq,
        JinjaTag.Map or JinjaTag.Kwargs or JinjaTag.Namespace => JinjaKind.Map,
        JinjaTag.Loop => JinjaKind.Map,
        _ => JinjaKind.Plain,
    };

    public static string KindName(JinjaKind k) => k switch
    {
        JinjaKind.Undefined => "undefined",
        JinjaKind.None => "none",
        JinjaKind.Bool => "bool",
        JinjaKind.Number => "number",
        JinjaKind.String => "string",
        JinjaKind.Bytes => "bytes",
        JinjaKind.Seq => "sequence",
        JinjaKind.Map => "map",
        JinjaKind.Iterable => "iterator",
        _ => "plain object",
    };

    /// <summary>Value::is_true.</summary>
    public bool IsTrue => Tag switch
    {
        JinjaTag.Bool => BoolValue,
        JinjaTag.Int => IntValue != 0,
        JinjaTag.Float => FloatValue != 0.0,
        JinjaTag.String => StringValue!.Length != 0,
        JinjaTag.Undefined or JinjaTag.None => false,
        _ => Length() != 0,
    };

    /// <summary>Value::len: chars of a string, items of a sequence or map, null otherwise.</summary>
    public int? Length() => Tag switch
    {
        JinjaTag.String => CharCount(StringValue!),
        JinjaTag.List => List!.Count,
        JinjaTag.Map or JinjaTag.Kwargs => Map!.Count,
        JinjaTag.Namespace => Namespace!.Count,
        JinjaTag.Loop => 11,
        _ => null,
    };

    public static int CharCount(string s)
    {
        int n = 0;
        for (int i = 0; i < s.Length; i++) { if (!char.IsLowSurrogate(s[i])) n++; }
        return n;
    }

    /// <summary>Splits a string into Unicode scalar values.</summary>
    public static List<string> Chars(string s)
    {
        var rv = new List<string>(s.Length);
        for (int i = 0; i < s.Length; i++)
        {
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) { rv.Add(s.Substring(i, 2)); i++; }
            else rv.Add(s[i].ToString());
        }
        return rv;
    }

    /// <summary>The as_str() view: strings only.</summary>
    public string? AsStr => Tag == JinjaTag.String ? StringValue : null;

    /// <summary>Value::as_i64 (integers that fit in i64).</summary>
    public long? AsI64 => Tag == JinjaTag.Int && IntValue >= long.MinValue && IntValue <= long.MaxValue ? (long)IntValue : null;

    // ---------------------------------------------------------------------------------------------- rendering

    public override string ToString() => Display();

    /// <summary>fmt::Display for Value.</summary>
    public string Display()
    {
        switch (Tag)
        {
            case JinjaTag.Undefined: return "";
            case JinjaTag.Bool: return BoolValue ? "True" : "False";
            case JinjaTag.Int: return IntValue.ToString(CultureInfo.InvariantCulture);
            case JinjaTag.Float:
            {
                double v = FloatValue;
                if (double.IsNaN(v)) return "NaN";
                if (double.IsInfinity(v)) return v < 0 ? "-inf" : "inf";
                string num = FloatFormat.RustDisplay(v);
                return num.Contains('.') ? num : num + ".0";
            }
            case JinjaTag.None: return "None";
            case JinjaTag.String: return StringValue!;
            default:
            {
                var sb = new StringBuilder();
                RenderObject(sb);
                return sb.ToString();
            }
        }
    }

    /// <summary>fmt::Debug for Value.</summary>
    public void Debug(StringBuilder sb)
    {
        switch (Tag)
        {
            case JinjaTag.Undefined: sb.Append("undefined"); break;
            case JinjaTag.Bool: sb.Append(BoolValue ? "True" : "False"); break;
            case JinjaTag.Int: sb.Append(IntValue.ToString(CultureInfo.InvariantCulture)); break;
            case JinjaTag.Float: sb.Append(FloatFormat.RustDebug(FloatValue)); break;
            case JinjaTag.None: sb.Append("None"); break;
            case JinjaTag.String: PythonStringDebug(sb, StringValue!); break;
            default: RenderObject(sb); break;
        }
    }

    private void RenderObject(StringBuilder sb)
    {
        switch (Tag)
        {
            case JinjaTag.List:
            {
                var items = List!;
                // GroupTuple renders with debug_tuple(""), like a tuple (two items: no trailing comma).
                bool paren = IsTuple || IsGroupTuple;
                sb.Append(paren ? '(' : '[');
                for (int i = 0; i < items.Count; i++)
                {
                    if (i > 0) sb.Append(", ");
                    items[i].Debug(sb);
                }
                if (IsTuple && items.Count == 1) sb.Append(',');
                sb.Append(paren ? ')' : ']');
                break;
            }
            case JinjaTag.Map when ModuleOutput is not null:
                sb.Append(ModuleOutput.Display());
                break;
            case JinjaTag.Map:
            case JinjaTag.Kwargs:
            {
                var map = Map!;
                sb.Append('{');
                for (int i = 0; i < map.Count; i++)
                {
                    if (i > 0) sb.Append(", ");
                    map.Keys[i].Debug(sb);
                    sb.Append(": ");
                    map.Values[i].Debug(sb);
                }
                sb.Append('}');
                break;
            }
            case JinjaTag.Namespace:
            {
                sb.Append('{');
                bool first = true;
                foreach (var (k, v) in Namespace!)
                {
                    if (!first) sb.Append(", ");
                    first = false;
                    PythonStringDebug(sb, k);
                    sb.Append(": ");
                    v.Debug(sb);
                }
                sb.Append('}');
                break;
            }
            case JinjaTag.Loop:
                sb.Append("<loop ").Append(Loop!.Index < 0 ? ulong.MaxValue.ToString(CultureInfo.InvariantCulture) : Loop.Index.ToString(CultureInfo.InvariantCulture))
                  .Append('/').Append(Loop.Length?.ToString(CultureInfo.InvariantCulture) ?? "?").Append('>');
                break;
            case JinjaTag.Callable:
                // Macros render as <macro name>; functions (ObjectRepr::Plain) print their Debug form.
                sb.Append(Callable!.IsMacro ? $"<macro {Callable.Name}>" : Callable.TypeName);
                break;
        }
    }

    /// <summary>fmt::Debug for Value with the alternate flag (`{:#?}`, pprint and debug()): containers one item per line,
    /// indented by four spaces with trailing commas (Rust's DebugList / DebugMap / DebugTuple through PadAdapter).
    /// Tuples render their items with `{:?}` and so stay on one line.</summary>
    public void DebugPretty(StringBuilder sb)
    {
        switch (Tag)
        {
            case JinjaTag.List when IsGroupTuple:
                PrettyContainer(sb, "(", ")", List!.Select<JinjaValue, Action<StringBuilder>>(v => v.DebugPretty));
                break;
            case JinjaTag.List when !IsTuple:
                PrettyContainer(sb, "[", "]", List!.Select<JinjaValue, Action<StringBuilder>>(v => v.DebugPretty));
                break;
            case JinjaTag.Map when ModuleOutput is null:
            case JinjaTag.Kwargs:
            {
                var map = Map!;
                PrettyContainer(sb, "{", "}", Enumerable.Range(0, map.Count).Select<int, Action<StringBuilder>>(i => b =>
                {
                    map.Keys[i].DebugPretty(b);
                    b.Append(": ");
                    map.Values[i].DebugPretty(b);
                }));
                break;
            }
            case JinjaTag.Namespace:
                PrettyContainer(sb, "{", "}", Namespace!.Select<KeyValuePair<string, JinjaValue>, Action<StringBuilder>>(kv => b =>
                {
                    PythonStringDebug(b, kv.Key);
                    b.Append(": ");
                    kv.Value.DebugPretty(b);
                }));
                break;
            default:
                Debug(sb);
                break;
        }
    }

    /// <summary>A pretty-printed container: `open`, then each entry on its own line (PadAdapter indentation), `close`;
    /// empty containers print as `open` + `close`.</summary>
    public static void PrettyContainer(StringBuilder sb, string open, string close, IEnumerable<Action<StringBuilder>> entries)
    {
        sb.Append(open);
        bool any = false;
        foreach (var entry in entries)
        {
            if (!any) sb.Append('\n');
            any = true;
            var item = new StringBuilder();
            entry(item);
            item.Append(",\n");
            PadAdapter(sb, item.ToString());
        }
        sb.Append(close);
    }

    /// <summary>core::fmt's PadAdapter: four spaces at the start of every line.</summary>
    public static void PadAdapter(StringBuilder sb, string text)
    {
        bool onNewline = true;
        int start = 0;
        while (start < text.Length)
        {
            int nl = text.IndexOf('\n', start);
            int end = nl < 0 ? text.Length : nl + 1;
            if (onNewline) sb.Append("    ");
            sb.Append(text, start, end - start);
            onNewline = nl >= 0;
            start = end;
        }
    }

    /// <summary>Rust's `{:?}` for str: double quotes, the escape_debug escapes.</summary>
    public static string RustStrDebug(string value)
    {
        var sb = new StringBuilder(value.Length + 2);
        sb.Append('"');
        foreach (var r in value.EnumerateRunes())
        {
            switch (r.Value)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                case 0: sb.Append("\\0"); break;
                default:
                    if (Rune.IsControl(r)) sb.Append("\\u{").Append(r.Value.ToString("x", CultureInfo.InvariantCulture)).Append('}');
                    else sb.Append(r.ToString());
                    break;
            }
        }
        sb.Append('"');
        return sb.ToString();
    }

    /// <summary>python_string_debug_fmt.</summary>
    public static void PythonStringDebug(StringBuilder sb, string value)
    {
        char quote = value.Contains('\'') && !value.Contains('"') ? '"' : '\'';
        sb.Append(quote);
        for (int i = 0; i < value.Length; i++)
        {
            char ch = value[i];
            if (ch == '\'' && quote == '\'') sb.Append("\\'");
            else if (ch == '"' && quote == '"') sb.Append("\\\"");
            else if (ch == '\\') sb.Append("\\\\");
            else if (ch == '\n') sb.Append("\\n");
            else if (ch == '\r') sb.Append("\\r");
            else if (ch == '\t') sb.Append("\\t");
            else if (char.IsControl(ch))
            {
                // Rust char::is_control = general category Cc, all of which are <= 0xff.
                sb.Append("\\x").Append(((int)ch).ToString("x2", CultureInfo.InvariantCulture));
            }
            else sb.Append(ch);
        }
        sb.Append(quote);
    }

    // ---------------------------------------------------------------------------------------------- lookups

    /// <summary>Object::get_value_by_str (attribute access).</summary>
    public JinjaValue? GetAttrFast(string name)
    {
        switch (Tag)
        {
            case JinjaTag.Map:
            case JinjaTag.Kwargs:
                return Map!.TryGet(FromString(name), out var v) ? v : null;
            case JinjaTag.Namespace:
                return Namespace!.TryGetValue(name, out var nv) ? nv : null;
            case JinjaTag.Loop:
            {
                var r = Loop!.Get(name);
                return r.IsUndefined && Loop.Index >= 0 ? null : r;
            }
            case JinjaTag.List when IsGroupTuple:
                return name switch { "grouper" => List![0], "list" => List![1], _ => null };
            case JinjaTag.Callable when Callable!.IsMacro:
                return name switch
                {
                    "name" => FromString(Callable.Name),
                    "arguments" => FromList(Callable.ArgNames.ConvertAll(FromString)),
                    "caller" => FromBool(Callable.CallerReference),
                    _ => null,
                };
            default:
                return null;
        }
    }

    /// <summary>Value::get_attr.</summary>
    public JinjaValue GetAttr(string name)
    {
        if (IsUndefined) throw JinjaException.UndefinedError();
        return GetAttrFast(name) ?? Undefined;
    }

    private static int? Index(JinjaValue key, int len)
    {
        long? i = key.AsI64;
        if (i is not long v) return null;
        if (v < 0)
        {
            long r = len - (-v);
            return r < 0 ? null : (int)r;
        }
        return v > int.MaxValue ? int.MaxValue : (int)v;
    }

    /// <summary>Value::get_item_opt.</summary>
    public JinjaValue? GetItemOpt(JinjaValue key)
    {
        switch (Tag)
        {
            case JinjaTag.Map:
            case JinjaTag.Kwargs:
                return Map!.TryGet(key, out var v) ? v : null;
            case JinjaTag.Namespace:
                return key.AsStr is string s && Namespace!.TryGetValue(s, out var nv) ? nv : null;
            case JinjaTag.Loop:
                return key.AsStr is string ls ? GetAttrFast(ls) : null;
            case JinjaTag.List when IsGroupTuple && key.AsStr is string gs:
                return GetAttrFast(gs);
            case JinjaTag.Callable when Callable!.IsMacro && key.AsStr is string ms:
                return GetAttrFast(ms);
            case JinjaTag.List:
            {
                // Integer-valued floats index sequences too (Value::from(idx) keys compare equal to 1.0).
                JinjaValue k = key;
                if (key.Tag == JinjaTag.Float && Math.Floor(key.FloatValue) == key.FloatValue && Math.Abs(key.FloatValue) < 1e18)
                    k = FromInt(new BigInteger(key.FloatValue));
                if (key.Tag == JinjaTag.Bool) k = FromInt(key.BoolValue ? 1 : 0);
                int? idx = Index(k, List!.Count);
                return idx is int i && i < List.Count ? List[i] : null;
            }
            case JinjaTag.String:
            {
                var chars = Chars(StringValue!);
                int? idx = Index(key, chars.Count);
                return idx is int i && i < chars.Count ? FromString(chars[i]) : null;
            }
            default:
                return null;
        }
    }

    /// <summary>Value::get_item.</summary>
    public JinjaValue GetItem(JinjaValue key)
    {
        if (IsUndefined) throw JinjaException.UndefinedError();
        return GetItemOpt(key) ?? Undefined;
    }

    /// <summary>Value::get_path ("a.b.0").</summary>
    public JinjaValue GetPath(string path)
    {
        JinjaValue rv = this;
        foreach (string part in path.Split('.'))
        {
            if (ulong.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture, out ulong num))
                rv = rv.GetItem(FromInt(num));
            else
                rv = rv.GetAttr(part);
        }
        return rv;
    }

    public JinjaValue GetPathOrDefault(string path, JinjaValue def)
    {
        try
        {
            var v = GetPath(path);
            return v.IsUndefined ? def : v;
        }
        catch (JinjaException)
        {
            return def;
        }
    }

    /// <summary>Value::try_iter: items of sequences, keys of maps, chars of strings; none / undefined iterate empty.</summary>
    public List<JinjaValue> Iterate()
    {
        switch (Tag)
        {
            case JinjaTag.None:
            case JinjaTag.Undefined:
                return [];
            case JinjaTag.String:
                return Chars(StringValue!).ConvertAll(FromString);
            case JinjaTag.List:
                return List!;
            case JinjaTag.Map:
            case JinjaTag.Kwargs:
                return Map!.Keys;
            case JinjaTag.Namespace:
                return Namespace!.Keys.Select(FromString).ToList();
            case JinjaTag.Loop:
                return ["index0", "index", "length", "revindex", "revindex0", "first", "last", "depth", "depth0", "previtem", "nextitem"];
            default:
                throw JinjaException.InvalidOperation($"{KindName(Kind)} is not iterable");
        }
    }

    public bool IsIterableValue => Tag is JinjaTag.None or JinjaTag.Undefined or JinjaTag.String or JinjaTag.List or JinjaTag.Map
        or JinjaTag.Kwargs or JinjaTag.Namespace or JinjaTag.Loop;

    public static implicit operator JinjaValue(string s) => FromString(s);

    // ---------------------------------------------------------------------------------------------- equality / order

    public override bool Equals(object? obj) => obj is JinjaValue v && JinjaOps.Eq(this, v);
    public override int GetHashCode() => JinjaValueEqualityComparer.Instance.GetHashCode(this);
}

internal sealed class JinjaValueEqualityComparer : IEqualityComparer<JinjaValue>
{
    public static readonly JinjaValueEqualityComparer Instance = new();

    public bool Equals(JinjaValue? x, JinjaValue? y) => x is not null && y is not null && JinjaOps.Eq(x, y);

    public int GetHashCode(JinjaValue v)
    {
        switch (v.Tag)
        {
            case JinjaTag.Bool: return (v.BoolValue ? BigInteger.One : BigInteger.Zero).GetHashCode();
            case JinjaTag.Int: return v.IntValue.GetHashCode();
            case JinjaTag.Float:
                if (Math.Floor(v.FloatValue) == v.FloatValue && Math.Abs(v.FloatValue) < 1e30) return new BigInteger(v.FloatValue).GetHashCode();
                return v.FloatValue.GetHashCode();
            case JinjaTag.String: return StringComparer.Ordinal.GetHashCode(v.StringValue!);
            case JinjaTag.List:
            {
                var h = new HashCode();
                foreach (var item in v.List!) h.Add(GetHashCode(item));
                return h.ToHashCode();
            }
            default: return (int)v.Kind;
        }
    }
}

/// <summary>Number formatting of Rust's f64 Display / Debug and serde_json (ryu).</summary>
internal static class FloatFormat
{
    /// <summary>Shortest round-trip digits and the decimal exponent: value = 0.d1d2... x 10^point.</summary>
    private static (string Digits, int Point, bool Negative) Shortest(double v)
    {
        bool neg = v < 0 || (v == 0 && double.IsNegative(v));
        double a = Math.Abs(v);
        if (a == 0) return ("0", 1, neg);
        // The shortest representation that round-trips ("R" is shortest on .NET Core 3.0+).
        string s = a.ToString("R", CultureInfo.InvariantCulture);
        int exp = 0;
        int e = s.IndexOfAny(['E', 'e']);
        string mant = s;
        if (e >= 0)
        {
            exp = int.Parse(s.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
            mant = s[..e];
        }
        int dot = mant.IndexOf('.');
        string intPart = dot >= 0 ? mant[..dot] : mant;
        string frac = dot >= 0 ? mant[(dot + 1)..] : "";
        string digits = intPart + frac;
        int point = intPart.Length + exp;
        int lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0') { lead++; point--; }
        digits = digits[lead..].TrimEnd('0');
        if (digits.Length == 0) digits = "0";
        return (digits, point, neg);
    }

    private static string Fixed(string digits, int point)
    {
        if (point <= 0) return "0." + new string('0', -point) + digits;
        if (point >= digits.Length) return digits + new string('0', point - digits.Length);
        return digits[..point] + "." + digits[point..];
    }

    private static string Exp(string digits, int point, bool plusSign)
    {
        int e = point - 1;
        string m = digits.Length == 1 ? digits : digits[0] + "." + digits[1..];
        return m + "e" + (e >= 0 && plusSign ? "+" : "") + e.ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>Rust `{}` for f64: never exponential.</summary>
    public static string RustDisplay(double v)
    {
        var (d, p, neg) = Shortest(v);
        return (neg ? "-" : "") + Fixed(d, p);
    }

    /// <summary>Rust `{:?}` for f64: exponential when |v| &lt; 1e-4 or |v| &gt;= 1e16, else decimal with at least one fraction digit.</summary>
    public static string RustDebug(double v)
    {
        if (double.IsNaN(v)) return "NaN";
        if (double.IsInfinity(v)) return v < 0 ? "-inf" : "inf";
        var (d, p, neg) = Shortest(v);
        double a = Math.Abs(v);
        string body;
        if (a != 0 && (a < 1e-4 || a >= 1e16)) body = Exp(d, p, false);
        else
        {
            body = Fixed(d, p);
            if (!body.Contains('.')) body += ".0";
        }
        return (neg ? "-" : "") + body;
    }

    /// <summary>ryu::Buffer::format_finite as used by serde_json.</summary>
    public static string Ryu(double v)
    {
        var (d, p, neg) = Shortest(v);
        string body;
        if (d == "0") body = "0.0";
        else if (p > 0 && p <= 16)
        {
            body = Fixed(d, p);
            if (!body.Contains('.')) body += ".0";
        }
        else if (p > -5 && p <= 0) body = Fixed(d, p);
        else body = Exp(d, p, true);
        return (neg ? "-" : "") + body;
    }
}
