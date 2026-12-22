// Normalizers of the HuggingFace tokenizers crate 0.21.0 (src/normalizers: unicode.rs, strip.rs, replace.rs, prepend.rs,
// bert.rs, byte_level.rs, mod.rs) and the NormalizedString operations they use (tokenizer/normalizer.rs).
// Port note: alignments between original and normalized text are not tracked (the port returns ids, not offsets).
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LiteRT.LM.Tokenizer.HuggingFace;

internal interface IHfNormalizer
{
    string Normalize(string s);
}

internal static class HfNormalizers
{
    public static IHfNormalizer? Parse(JsonElement e)
    {
        if (e.ValueKind == JsonValueKind.Null) return null;
        string type = e.GetProperty("type").GetString()!;
        return type switch
        {
            "Sequence" => new Sequence([.. e.GetProperty("normalizers").EnumerateArray().Select(n => Parse(n)!)]),
            "NFC" => new Unicode(NormalizationForm.FormC),
            "NFD" => new Unicode(NormalizationForm.FormD),
            "NFKC" => new Unicode(NormalizationForm.FormKC),
            "NFKD" => new Unicode(NormalizationForm.FormKD),
            "Lowercase" => new Lowercase(),
            "Strip" => new Strip(HfJson.Bool(e, "strip_left", false), HfJson.Bool(e, "strip_right", false)),
            "StripAccents" => new StripAccents(),
            "Nmt" => new Nmt(),
            "Replace" => new Replace(HfJson.Pattern(e.GetProperty("pattern")), e.GetProperty("content").GetString()!),
            "Prepend" => new Prepend(e.GetProperty("prepend").GetString()!),
            "ByteLevel" => new ByteLevel(),
            "BertNormalizer" => new Bert(HfJson.Bool(e, "clean_text", true), HfJson.Bool(e, "handle_chinese_chars", true),
                e.TryGetProperty("strip_accents", out var sa) && sa.ValueKind != JsonValueKind.Null ? sa.GetBoolean() : null,
                HfJson.Bool(e, "lowercase", true)),
            _ => throw LiteRtLmException.Unimplemented($"The HuggingFace normalizer '{type}' is not supported by the C# port yet."),
        };
    }

    private sealed class Sequence(IHfNormalizer[] normalizers) : IHfNormalizer
    {
        public string Normalize(string s)
        {
            foreach (var n in normalizers) s = n.Normalize(s);
            return s;
        }
    }

    private sealed class Unicode(NormalizationForm form) : IHfNormalizer
    {
        public string Normalize(string s) => s.Normalize(form);
    }

    /// <summary><c>NormalizedString::lowercase</c>: Rust's full lowercase mapping (U+0130 becomes "i̇").</summary>
    internal sealed class Lowercase : IHfNormalizer
    {
        public string Normalize(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (var r in s.EnumerateRunes())
            {
                if (r.Value == 0x130) sb.Append("i\u0307");
                else sb.Append(Rune.ToLowerInvariant(r).ToString());
            }
            return sb.ToString();
        }
    }

    private sealed class Strip(bool left, bool right) : IHfNormalizer
    {
        public string Normalize(string s)
        {
            int start = 0, end = s.Length;
            if (left)
                while (start < end && HfChars.IsWhitespace(HfChars.RuneAt(s, start, out int l))) start += l;
            if (right)
                while (end > start)
                {
                    int i = end - 1;
                    if (char.IsLowSurrogate(s[i]) && i > start && char.IsHighSurrogate(s[i - 1])) i--;
                    if (!HfChars.IsWhitespace(HfChars.RuneAt(s, i, out _))) break;
                    end = i;
                }
            return s[start..end];
        }
    }

    /// <summary>Removes combining marks (General_Category M*).</summary>
    private sealed class StripAccents : IHfNormalizer
    {
        public string Normalize(string s) => Filter(s, r => !HfChars.IsMark(r));
    }

    private sealed class Nmt : IHfNormalizer
    {
        public string Normalize(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (var r in s.EnumerateRunes())
            {
                int c = r.Value;
                if (c is (>= 0x1 and <= 0x8) or 0xB or (>= 0xE and <= 0x1F) or 0x7F or 0x8F or 0x9F) continue;
                if (c is 0x9 or 0xA or 0xC or 0xD or 0x1680 or (>= 0x200B and <= 0x200F) or 0x2028 or 0x2029 or 0x2581 or 0xFEFF or 0xFFFD)
                    sb.Append(' ');
                else sb.Append(r.ToString());
            }
            return sb.ToString();
        }
    }

    /// <summary><c>NormalizedString::replace</c> with an Oniguruma pattern.</summary>
    internal sealed class Replace(HfRegex regex, string content) : IHfNormalizer
    {
        public string Normalize(string s) => Apply(regex, content, s);

        public static string Apply(HfRegex regex, string content, string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (var (start, end, isMatch) in HfPattern.FindMatches(regex, s))
                if (isMatch) sb.Append(content);
                else sb.Append(s, start, end - start);
            return sb.ToString();
        }
    }

    private sealed class Prepend(string prefix) : IHfNormalizer
    {
        public string Normalize(string s) => s.Length == 0 ? s : prefix + s;
    }

    /// <summary>Every UTF-8 byte becomes its GPT-2 byte-level character.</summary>
    private sealed class ByteLevel : IHfNormalizer
    {
        public string Normalize(string s) => s.Length == 0 ? s : HfByteLevel.ToByteChars(s);
    }

    private sealed class Bert(bool cleanText, bool handleChineseChars, bool? stripAccents, bool lowercase) : IHfNormalizer
    {
        public string Normalize(string s)
        {
            if (cleanText)
            {
                var sb = new StringBuilder(s.Length);
                foreach (var r in s.EnumerateRunes())
                {
                    if (r.Value == 0 || r.Value == 0xFFFD || IsControl(r)) continue;
                    sb.Append(IsBertWhitespace(r) ? " " : r.ToString());
                }
                s = sb.ToString();
            }
            if (handleChineseChars)
            {
                var sb = new StringBuilder(s.Length);
                foreach (var r in s.EnumerateRunes())
                    if (IsChineseChar(r.Value)) sb.Append(' ').Append(r.ToString()).Append(' ');
                    else sb.Append(r.ToString());
                s = sb.ToString();
            }
            if (stripAccents ?? lowercase)
                s = Filter(s.Normalize(NormalizationForm.FormD), r => Rune.GetUnicodeCategory(r) != UnicodeCategory.NonSpacingMark);
            if (lowercase) s = new Lowercase().Normalize(s);
            return s;
        }

        private static bool IsBertWhitespace(Rune r) => r.Value is '\t' or '\n' or '\r' || HfChars.IsWhitespace(r);

        /// <summary>General_Category C*, except tab, newline and carriage return.</summary>
        private static bool IsControl(Rune r)
        {
            if (r.Value is '\t' or '\n' or '\r') return false;
            return Rune.GetUnicodeCategory(r) is UnicodeCategory.Control or UnicodeCategory.Format or UnicodeCategory.Surrogate
                or UnicodeCategory.PrivateUse or UnicodeCategory.OtherNotAssigned;
        }

        private static bool IsChineseChar(int c) => c is (>= 0x4E00 and <= 0x9FFF) or (>= 0x3400 and <= 0x4DBF) or (>= 0x20000 and <= 0x2A6DF)
            or (>= 0x2A700 and <= 0x2B73F) or (>= 0x2B740 and <= 0x2B81F) or (>= 0x2B920 and <= 0x2CEAF) or (>= 0xF900 and <= 0xFAFF)
            or (>= 0x2F800 and <= 0x2FA1F);
    }

    internal static string Filter(string s, Func<Rune, bool> keep)
    {
        var sb = new StringBuilder(s.Length);
        foreach (var r in s.EnumerateRunes())
            if (keep(r)) sb.Append(r.ToString());
        return sb.ToString();
    }
}

/// <summary>GPT-2's byte-to-character table (<c>bytes_char</c> in pre_tokenizers/byte_level.rs).</summary>
internal static class HfByteLevel
{
    public static readonly char[] ByteToChar = BuildTable();
    public static readonly Dictionary<char, byte> CharToByte = BuildReverse();

    private static char[] BuildTable()
    {
        var bs = new List<int>();
        for (int b = '!'; b <= '~'; b++) bs.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        var table = new char[256];
        for (int i = 0; i < bs.Count; i++) table[bs[i]] = (char)cs[i];
        return table;
    }

    private static Dictionary<char, byte> BuildReverse()
    {
        var d = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++) d[ByteToChar[b]] = (byte)b;
        return d;
    }

    public static string ToByteChars(string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        var chars = new char[bytes.Length];
        for (int i = 0; i < bytes.Length; i++) chars[i] = ByteToChar[bytes[i]];
        return new string(chars);
    }
}

/// <summary>Small helpers for tokenizer.json fields.</summary>
internal static class HfJson
{
    public static bool Bool(JsonElement e, string name, bool dflt) =>
        e.TryGetProperty(name, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : dflt;

    public static string? String(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    /// <summary>A <c>SplitPattern</c> / <c>ReplacePattern</c>: <c>{"String": ...}</c> (literal) or <c>{"Regex": ...}</c>.</summary>
    public static HfRegex Pattern(JsonElement e)
    {
        if (e.TryGetProperty("String", out var s)) return new HfRegex(s.GetString()!, literal: true);
        if (e.TryGetProperty("Regex", out var r)) return new HfRegex(r.GetString()!, literal: false);
        throw LiteRtLmException.InvalidArgument("A pattern must be {\"String\": ...} or {\"Regex\": ...}.");
    }

    /// <summary>A Rust <c>char</c> field (one code point).</summary>
    public static Rune Char(JsonElement e, string name, Rune dflt)
    {
        string? s = String(e, name);
        if (s == null) return dflt;
        var runes = s.EnumerateRunes().ToArray();
        if (runes.Length != 1) throw LiteRtLmException.InvalidArgument($"'{name}' must be a single character.");
        return runes[0];
    }
}
