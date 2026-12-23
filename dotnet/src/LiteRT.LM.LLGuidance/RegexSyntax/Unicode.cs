// Port of regex-syntax-0.8.9/src/unicode.rs (SimpleCaseFolder, ClassQuery, class lookup, perl classes, name
// normalization) plus the Rust `char` predicates the AST parser uses (is_whitespace, is_alphabetic,
// is_alphanumeric), answered from the same Unicode 16.0 tables.

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public static class Unicode
{
    public enum Error
    {
        PropertyNotFound,
        PropertyValueNotFound,
        PerlClassNotFound,
    }

    /// <summary>Thrown by <see cref="Class"/> (Rust returns <c>Result&lt;ClassUnicode, unicode::Error&gt;</c>).</summary>
    public sealed class UnicodeException(Error error) : Exception(error.ToString())
    {
        public Error Error { get; } = error;
    }

    /// <summary>
    /// A simple case folder over CASE_FOLDING_SIMPLE. <see cref="Mapping"/> must be called with increasing code
    /// points (it remembers its position like upstream).
    /// </summary>
    public struct SimpleCaseFolder
    {
        private readonly uint[] _table;
        private uint? _last;
        private int _next;

        public SimpleCaseFolder()
        {
            _table = UnicodeTables.CaseFoldingKeys;
            _last = null;
            _next = 0;
        }

        public ReadOnlySpan<uint> Mapping(uint c)
        {
            if (_last is { } last && !(last < c))
                throw new InvalidOperationException($"got codepoint U+{c:X} which occurs before last codepoint U+{last:X}");
            _last = c;
            if (_next >= _table.Length) return [];
            if (_table[_next] == c)
            {
                _next++;
                return UnicodeTables.CaseFoldingValues(_next - 1);
            }
            var i = Array.BinarySearch(_table, c);
            if (i < 0)
            {
                _next = ~i;
                return [];
            }
            if (!(i > _next)) throw new InvalidOperationException("case folder out of order");
            _next = i + 1;
            return UnicodeTables.CaseFoldingValues(i);
        }

        public readonly bool Overlaps(uint start, uint end)
        {
            if (start > end) throw new ArgumentException("start <= end required");
            int lo = 0, hi = _table.Length - 1;
            while (lo <= hi)
            {
                var mid = (lo + hi) >>> 1;
                var c = _table[mid];
                if (start <= c && c <= end) return true;
                if (c > end) hi = mid - 1;
                else lo = mid + 1;
            }
            return false;
        }
    }

    /// <summary>A Unicode class query (Rust <c>ClassQuery</c>).</summary>
    public abstract record ClassQuery
    {
        public sealed record OneLetter(uint Letter) : ClassQuery;

        public sealed record Binary(string Name) : ClassQuery;

        public sealed record ByValue(string PropertyName, string PropertyValue) : ClassQuery;
    }

    private abstract record CanonicalClassQuery
    {
        public sealed record BinaryQ(string Name) : CanonicalClassQuery;

        public sealed record GeneralCategory(string Name) : CanonicalClassQuery;

        public sealed record ScriptQ(string Name) : CanonicalClassQuery;

        public sealed record ByValueQ(string PropertyName, string PropertyValue) : CanonicalClassQuery;
    }

    private static CanonicalClassQuery Canonicalize(ClassQuery q)
    {
        switch (q)
        {
            case ClassQuery.OneLetter one:
                return CanonicalBinary(char.ConvertFromUtf32((int)one.Letter));
            case ClassQuery.Binary b:
                return CanonicalBinary(b.Name);
            case ClassQuery.ByValue bv:
            {
                var propertyName = SymbolicNameNormalize(bv.PropertyName);
                var propertyValue = SymbolicNameNormalize(bv.PropertyValue);
                var canonName = CanonicalProp(propertyName) ?? throw new UnicodeException(Error.PropertyNotFound);
                switch (canonName)
                {
                    case "General_Category":
                        return new CanonicalClassQuery.GeneralCategory(
                            CanonicalGencat(propertyValue) ?? throw new UnicodeException(Error.PropertyValueNotFound));
                    case "Script":
                        return new CanonicalClassQuery.ScriptQ(
                            CanonicalScript(propertyValue) ?? throw new UnicodeException(Error.PropertyValueNotFound));
                    default:
                    {
                        var vals = PropertyValues(canonName) ?? throw new UnicodeException(Error.PropertyValueNotFound);
                        var canonVal = CanonicalValue(vals, propertyValue) ??
                                       throw new UnicodeException(Error.PropertyValueNotFound);
                        return new CanonicalClassQuery.ByValueQ(canonName, canonVal);
                    }
                }
            }
            default:
                throw new ArgumentException("unknown class query");
        }
    }

    private static CanonicalClassQuery CanonicalBinary(string name)
    {
        var norm = SymbolicNameNormalize(name);
        // "cf" (Format), "sc" (Currency_Symbol) and "lc" (Cased_Letter) are general categories, not properties.
        if (norm != "cf" && norm != "sc" && norm != "lc")
            if (CanonicalProp(norm) is { } canon)
                return new CanonicalClassQuery.BinaryQ(canon);
        if (CanonicalGencat(norm) is { } gc) return new CanonicalClassQuery.GeneralCategory(gc);
        if (CanonicalScript(norm) is { } sc) return new CanonicalClassQuery.ScriptQ(sc);
        throw new UnicodeException(Error.PropertyNotFound);
    }

    /// <summary>Looks up a Unicode class. Throws <see cref="UnicodeException"/> when the query is unknown.</summary>
    public static ClassUnicode Class(ClassQuery query)
    {
        switch (Canonicalize(query))
        {
            case CanonicalClassQuery.BinaryQ b:
                return BoolProperty(b.Name);
            case CanonicalClassQuery.GeneralCategory g:
                return Gencat(g.Name);
            case CanonicalClassQuery.ScriptQ s:
                return Script(s.Name);
            case CanonicalClassQuery.ByValueQ { PropertyName: "Age" } a:
            {
                var cls = ClassUnicode.Empty();
                foreach (var set in Ages(a.PropertyValue)) cls.Union(set);
                return cls;
            }
            case CanonicalClassQuery.ByValueQ { PropertyName: "Script_Extensions" } x:
                return Table("ScriptExtension", x.PropertyValue, Error.PropertyValueNotFound);
            case CanonicalClassQuery.ByValueQ { PropertyName: "Grapheme_Cluster_Break" } x:
                return Table("GraphemeClusterBreak", x.PropertyValue, Error.PropertyValueNotFound);
            case CanonicalClassQuery.ByValueQ { PropertyName: "Sentence_Break" } x:
                return Table("SentenceBreak", x.PropertyValue, Error.PropertyValueNotFound);
            case CanonicalClassQuery.ByValueQ { PropertyName: "Word_Break" } x:
                return Table("WordBreak", x.PropertyValue, Error.PropertyValueNotFound);
            default:
                throw new UnicodeException(Error.PropertyNotFound);
        }
    }

    public static ClassUnicode PerlWord() => HirClass(UnicodeTables.Get("Perl", "PERL_WORD")!);

    public static ClassUnicode PerlSpace() => HirClass(UnicodeTables.Get("Perl", "WHITE_SPACE")!);

    public static ClassUnicode PerlDigit() => HirClass(UnicodeTables.Get("Perl", "DECIMAL_NUMBER")!);

    public static ClassUnicode HirClass((uint Start, uint End)[] ranges) =>
        new(ranges.Select(r => ClassUnicodeRange.New(r.Start, r.End)));

    /// <summary>Port of <c>is_word_character</c> (Unicode \w).</summary>
    public static bool IsWordCharacter(uint c)
    {
        if (c <= 0x7F && IsWordByte((byte)c)) return true;
        return InTable(UnicodeTables.Get("Perl", "PERL_WORD")!, c);
    }

    public static bool IsWordByte(byte c) => c == '_' || c is >= (byte)'0' and <= (byte)'9' or >= (byte)'a' and <= (byte)'z' or >= (byte)'A' and <= (byte)'Z';

    // Rust char::is_whitespace (White_Space property).
    internal static bool IsWhitespace(uint c)
    {
        if (c is ' ' or >= 0x09 and <= 0x0D) return true;
        return c > 0x7F && InTable(UnicodeTables.Get("Perl", "WHITE_SPACE")!, c);
    }

    // Rust char::is_alphabetic (Alphabetic property).
    internal static bool IsAlphabetic(uint c)
    {
        if (c is >= 'a' and <= 'z' or >= 'A' and <= 'Z') return true;
        return c > 0x7F && InTable(UnicodeTables.Get("PropertyBool", "Alphabetic")!, c);
    }

    // Rust char::is_alphanumeric (Alphabetic or general category N*).
    internal static bool IsAlphanumeric(uint c) =>
        IsAlphabetic(c) || (c is >= '0' and <= '9') || (c > 0x7F && InTable(UnicodeTables.Get("GeneralCategory", "Number")!, c));

    internal static bool InTable((uint Start, uint End)[] t, uint c)
    {
        int lo = 0, hi = t.Length - 1;
        while (lo <= hi)
        {
            var mid = (lo + hi) >>> 1;
            if (c < t[mid].Start) hi = mid - 1;
            else if (c > t[mid].End) lo = mid + 1;
            else return true;
        }
        return false;
    }

    private static string? CanonicalGencat(string normalizedValue) =>
        normalizedValue switch
        {
            "any" => "Any",
            "assigned" => "Assigned",
            "ascii" => "ASCII",
            _ => CanonicalValue(PropertyValues("General_Category")!, normalizedValue),
        };

    private static string? CanonicalScript(string normalizedValue) =>
        CanonicalValue(PropertyValues("Script")!, normalizedValue);

    private static string? CanonicalProp(string normalizedName)
    {
        var names = UnicodeTables.PropertyNames;
        var i = BinarySearchByKey(names, normalizedName, x => x.Alias);
        return i >= 0 ? names[i].Name : null;
    }

    private static string? CanonicalValue((string Alias, string Value)[] vals, string normalizedValue)
    {
        var i = BinarySearchByKey(vals, normalizedValue, x => x.Alias);
        return i >= 0 ? vals[i].Value : null;
    }

    private static (string Alias, string Value)[]? PropertyValues(string canonicalPropertyName)
    {
        foreach (var (p, v) in UnicodeTables.PropertyValues)
            if (p == canonicalPropertyName) return v;
        return null;
    }

    // Rust binary_search_by_key on &str compares bytewise (ordinal).
    private static int BinarySearchByKey<T>(T[] arr, string key, Func<T, string> f)
    {
        int lo = 0, hi = arr.Length - 1;
        while (lo <= hi)
        {
            var mid = (lo + hi) >>> 1;
            var c = string.CompareOrdinal(f(arr[mid]), key);
            if (c == 0) return mid;
            if (c < 0) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }

    private static readonly string[] AgeNames =
    [
        "V1_1", "V2_0", "V2_1", "V3_0", "V3_1", "V3_2", "V4_0", "V4_1", "V5_0", "V5_1", "V5_2", "V6_0", "V6_1",
        "V6_2", "V6_3", "V7_0", "V8_0", "V9_0", "V10_0", "V11_0", "V12_0", "V12_1", "V13_0", "V14_0", "V15_0",
        "V15_1", "V16_0",
    ];

    private static IEnumerable<ClassUnicode> Ages(string canonicalAge)
    {
        var pos = Array.IndexOf(AgeNames, canonicalAge);
        if (pos < 0) throw new UnicodeException(Error.PropertyValueNotFound);
        var res = new List<ClassUnicode>();
        for (var i = 0; i <= pos; i++) res.Add(HirClass(UnicodeTables.Get("Age", AgeNames[i])!));
        return res;
    }

    private static ClassUnicode Gencat(string canonicalName)
    {
        switch (canonicalName)
        {
            case "Decimal_Number":
                return PerlDigit();
            case "ASCII":
                return HirClass([(0, 0x7F)]);
            case "Any":
                return HirClass([(0, 0x10FFFF)]);
            case "Assigned":
            {
                var cls = Gencat("Unassigned");
                cls.Negate();
                return cls;
            }
            default:
                return Table("GeneralCategory", canonicalName, Error.PropertyValueNotFound);
        }
    }

    private static ClassUnicode Script(string canonicalName) =>
        Table("Script", canonicalName, Error.PropertyValueNotFound);

    private static ClassUnicode BoolProperty(string canonicalName) =>
        canonicalName switch
        {
            "Decimal_Number" => PerlDigit(),
            "White_Space" => PerlSpace(),
            _ => Table("PropertyBool", canonicalName, Error.PropertyNotFound),
        };

    private static ClassUnicode Table(string module, string name, Error err) =>
        UnicodeTables.Get(module, name) is { } t ? HirClass(t) : throw new UnicodeException(err);

    /// <summary>Port of <c>symbolic_name_normalize</c> (UAX44-LM3: drop ' ', '_', '-', ASCII-lowercase, "is" prefix).</summary>
    public static string SymbolicNameNormalize(string x)
    {
        var slice = System.Text.Encoding.UTF8.GetBytes(x);
        var start = 0;
        var startsWithIs = false;
        if (slice.Length >= 2)
        {
            startsWithIs = (slice[0] == 'i' || slice[0] == 'I') && (slice[1] == 's' || slice[1] == 'S');
            if (startsWithIs) start = 2;
        }
        var nextWrite = 0;
        for (var i = start; i < slice.Length; i++)
        {
            var b = slice[i];
            if (b == ' ' || b == '_' || b == '-') continue;
            if (b >= 'A' && b <= 'Z') slice[nextWrite++] = (byte)(b + ('a' - 'A'));
            else if (b <= 0x7F) slice[nextWrite++] = b;
        }
        // Special case: 'isc' is ambiguous ("is" + "c" vs "isc"); upstream keeps "isc".
        if (startsWithIs && nextWrite == 1 && slice[0] == 'c')
        {
            slice[0] = (byte)'i';
            slice[1] = (byte)'s';
            slice[2] = (byte)'c';
            nextWrite = 3;
        }
        return System.Text.Encoding.UTF8.GetString(slice, 0, nextWrite);
    }
}
