// Normalizers of the HuggingFace tokenizers crate 0.21.0 (src/normalizers: unicode.rs, strip.rs, replace.rs, prepend.rs,
// bert.rs, byte_level.rs, precompiled.rs, mod.rs), the NormalizedString operations they use (tokenizer/normalizer.rs)
// and spm_precompiled 0.1.4 (src/lib.rs: Precompiled, DoubleArray) for the Precompiled normalizer.
// Port note: alignments between original and normalized text are not tracked (the port returns ids, not offsets).
using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Unicode;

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
            "Precompiled" => Precompiled.Parse(e),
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

    /// <summary>
    /// <c>Precompiled</c>: SentencePiece's normalization rules compiled into a <c>precompiled_charsmap</c> (a
    /// Darts double-array trie over UTF-8 and the replacement strings), applied per grapheme cluster as the crate does:
    /// a whole grapheme shorter than 6 UTF-8 bytes when the trie has it, else each of its characters.
    /// </summary>
    /// <remarks>Port note: grapheme clusters come from .NET's <see cref="StringInfo"/> (UAX #29 extended clusters),
    /// not the unicode-segmentation crate; their Unicode versions may differ. Where the crate would panic on a corrupt
    /// trie (an index out of range) the port treats the key as unmatched.</remarks>
    internal sealed class Precompiled : IHfNormalizer
    {
        private readonly uint[] _trie;
        private readonly byte[] _normalized;

        private Precompiled(uint[] trie, byte[] normalized)
        {
            _trie = trie;
            _normalized = normalized;
        }

        public static Precompiled Parse(JsonElement e)
        {
            byte[] charsmap;
            try
            {
                charsmap = Convert.FromBase64String(e.GetProperty("precompiled_charsmap").GetString()!);
            }
            catch (FormatException ex)
            {
                throw LiteRtLmException.InvalidArgument($"Invalid precompiled_charsmap: {ex.Message}");
            }
            return From(charsmap);
        }

        /// <summary><c>Precompiled::from</c>: [u32 trie size in bytes][trie: u32 units][normalized strings, '\0'-ended].</summary>
        public static Precompiled From(ReadOnlySpan<byte> charsmap)
        {
            if (charsmap.Length < 4) throw LiteRtLmException.InvalidArgument("Cannot parse precompiled_charsmap");
            uint trieSize = BinaryPrimitives.ReadUInt32LittleEndian(charsmap);
            long units = trieSize / 4;
            if (4 + units * 4 > charsmap.Length) throw LiteRtLmException.InvalidArgument("Cannot parse precompiled_charsmap");
            var trie = new uint[units];
            for (int i = 0; i < units; i++) trie[i] = BinaryPrimitives.ReadUInt32LittleEndian(charsmap[(4 + 4 * i)..]);
            var normalized = charsmap[(int)(4 + units * 4)..].ToArray();
            if (!Utf8.IsValid(normalized)) throw LiteRtLmException.InvalidArgument("Cannot parse precompiled_charsmap");
            return new Precompiled(trie, normalized);
        }

        private static bool HasLeaf(uint unit) => ((unit >> 8) & 1) == 1;

        private static int Value(uint unit) => (int)(unit & ((1u << 31) - 1));

        private static uint Label(uint unit) => unit & ((1u << 31) | 0xFF);

        private static uint Offset(uint unit) => (unit >> 10) << (int)((unit & (1u << 9)) >> 6);

        /// <summary><c>DoubleArray::common_prefix_search</c>: the first (shortest) matching prefix's value, or -1.</summary>
        private int FirstPrefixValue(ReadOnlySpan<byte> key)
        {
            if (_trie.Length == 0) return -1;
            uint nodePos = 0;
            uint unit = _trie[nodePos];
            nodePos ^= Offset(unit);
            foreach (byte c in key)
            {
                if (c == 0) break;
                nodePos ^= c;
                if (nodePos >= _trie.Length) return -1;
                unit = _trie[nodePos];
                if (Label(unit) != c) return -1;
                nodePos ^= Offset(unit);
                if (nodePos >= _trie.Length) return -1;
                if (HasLeaf(unit)) return Value(_trie[nodePos]);
            }
            return -1;
        }

        /// <summary><c>Precompiled::transform</c>: the replacement of <paramref name="chunk"/>, or null.</summary>
        internal string? Transform(ReadOnlySpan<byte> chunk)
        {
            int index = FirstPrefixValue(chunk);
            if (index < 0 || index > _normalized.Length) return null;
            int end = index;
            while (end < _normalized.Length && _normalized[end] != 0) end++;
            return Encoding.UTF8.GetString(_normalized, index, end - index);
        }

        public string Normalize(string s)
        {
            var sb = new StringBuilder(s.Length);
            Span<byte> buffer = stackalloc byte[64];
            int i = 0;
            while (i < s.Length)
            {
                int len = StringInfo.GetNextTextElementLength(s.AsSpan(i));
                var grapheme = s.AsSpan(i, len);
                i += len;
                int byteCount = Encoding.UTF8.GetByteCount(grapheme);
                if (byteCount < 6)
                {
                    Encoding.UTF8.GetBytes(grapheme, buffer);
                    if (Transform(buffer[..byteCount]) is string norm)
                    {
                        sb.Append(norm);
                        continue;
                    }
                }
                for (int j = 0; j < grapheme.Length;)
                {
                    int cl = char.IsHighSurrogate(grapheme[j]) && j + 1 < grapheme.Length && char.IsLowSurrogate(grapheme[j + 1]) ? 2 : 1;
                    var part = grapheme.Slice(j, cl);
                    j += cl;
                    int n = Encoding.UTF8.GetBytes(part, buffer);
                    if (Transform(buffer[..n]) is string norm) sb.Append(norm);
                    else sb.Append(part);
                }
            }
            return sb.ToString();
        }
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
