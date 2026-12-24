// Pre-tokenizers of the HuggingFace tokenizers crate 0.21.0 (src/pre_tokenizers: byte_level.rs, digits.rs, split.rs,
// metaspace.rs, whitespace.rs, punctuation.rs, bert.rs, delimiter.rs, sequence.rs, unicode_scripts/pre_tokenizer.rs) on
// PreTokenizedString
// (tokenizer/pre_tokenizer.rs).
using System.Text;
using System.Text.Json;

namespace LiteRT.LM.Tokenizer.HuggingFace;

/// <summary>
/// A split of <c>PreTokenizedString</c>: its normalized text, and its token ids once tokenized (added tokens get theirs
/// when they are extracted). <see cref="AtOriginalStart"/> stands for <c>offsets_original().0 == 0</c>.
/// </summary>
internal sealed class Piece(string text, bool atOriginalStart, int[]? tokens = null)
{
    public string Text = text;
    public bool AtOriginalStart = atOriginalStart;
    public int[]? Tokens = tokens;
}

internal static class HfPieces
{
    /// <summary>
    /// <c>PreTokenizedString::split</c>: replaces every split without tokens by the pieces <paramref name="split"/>
    /// returns, dropping empty ones.
    /// </summary>
    public static void Split(List<Piece> pieces, Func<Piece, IEnumerable<Piece>> split)
    {
        var result = new List<Piece>(pieces.Count);
        foreach (var p in pieces)
        {
            if (p.Tokens != null)
            {
                result.Add(p);
                continue;
            }
            foreach (var q in split(p))
                if (q.Text.Length > 0) result.Add(q);
        }
        pieces.Clear();
        pieces.AddRange(result);
    }

    /// <summary><c>NormalizedString::split(pattern, behavior)</c> on a piece.</summary>
    public static IEnumerable<Piece> SplitBy(Piece p, List<(int Start, int End, bool IsMatch)> matches, SplitDelimiterBehavior behavior)
    {
        foreach (var (s, e) in HfPattern.Split(matches, behavior))
            yield return new Piece(p.Text[s..e], p.AtOriginalStart && s == 0);
    }

    public static void Normalize(List<Piece> pieces, Func<string, string> normalize)
    {
        foreach (var p in pieces)
            if (p.Tokens == null) p.Text = normalize(p.Text);
    }
}

internal interface IHfPreTokenizer
{
    void PreTokenize(List<Piece> pieces);
}

internal static class HfPreTokenizers
{
    /// <summary>GPT-2's pattern, as the ByteLevel pre-tokenizer compiles it.</summary>
    private static readonly HfRegex Gpt2 = new(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", literal: false);

    public static IHfPreTokenizer? Parse(JsonElement e)
    {
        if (e.ValueKind == JsonValueKind.Null) return null;
        string type = e.GetProperty("type").GetString()!;
        return type switch
        {
            "Sequence" => new Sequence([.. e.GetProperty("pretokenizers").EnumerateArray().Select(p => Parse(p)!)]),
            "ByteLevel" => new ByteLevel(HfJson.Bool(e, "add_prefix_space", true), HfJson.Bool(e, "use_regex", true)),
            "Digits" => new Digits(HfJson.Bool(e, "individual_digits", false)),
            "Split" => new Split(HfJson.Pattern(e.GetProperty("pattern")), HfPattern.ParseBehavior(e.GetProperty("behavior").GetString()!),
                HfJson.Bool(e, "invert", false)),
            "Metaspace" => Metaspace.Parse(e),
            "Whitespace" => new Whitespace(),
            "WhitespaceSplit" => new CharSplit(HfChars.IsWhitespace, SplitDelimiterBehavior.Removed),
            "Punctuation" => new CharSplit(HfChars.IsPunctuation,
                HfJson.String(e, "behavior") is string b ? HfPattern.ParseBehavior(b) : SplitDelimiterBehavior.Isolated),
            "BertPreTokenizer" => new Sequence([new CharSplit(HfChars.IsWhitespace, SplitDelimiterBehavior.Removed),
                new CharSplit(HfChars.IsPunctuation, SplitDelimiterBehavior.Isolated)]),
            "CharDelimiterSplit" => DelimiterSplit(HfJson.Char(e, "delimiter", new Rune(' '))),
            "UnicodeScripts" => new UnicodeScripts(),
            _ => throw LiteRtLmException.Unimplemented($"The HuggingFace pre-tokenizer '{type}' is not supported by the C# port yet."),
        };
    }

    private static CharSplit DelimiterSplit(Rune delimiter) => new(r => r == delimiter, SplitDelimiterBehavior.Removed);

    private sealed class Sequence(IHfPreTokenizer[] pretokenizers) : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces)
        {
            foreach (var p in pretokenizers) p.PreTokenize(pieces);
        }
    }

    private sealed class ByteLevel(bool addPrefixSpace, bool useRegex) : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces)
        {
            HfPieces.Split(pieces, p =>
            {
                // NormalizedString::prepend does nothing on an empty string.
                if (addPrefixSpace && p.Text.Length > 0 && p.Text[0] != ' ') p.Text = " " + p.Text;
                return useRegex ? HfPieces.SplitBy(p, HfPattern.FindMatches(Gpt2, p.Text), SplitDelimiterBehavior.Isolated) : [p];
            });
            HfPieces.Normalize(pieces, HfByteLevel.ToByteChars);
        }
    }

    private sealed class Digits(bool individual) : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces) => HfPieces.Split(pieces, p => HfPieces.SplitBy(p,
            HfPattern.FindMatches(HfChars.IsNumeric, p.Text), individual ? SplitDelimiterBehavior.Isolated : SplitDelimiterBehavior.Contiguous));
    }

    private sealed class Split(HfRegex regex, SplitDelimiterBehavior behavior, bool invert) : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces) => HfPieces.Split(pieces, p =>
        {
            var m = HfPattern.FindMatches(regex, p.Text);
            return HfPieces.SplitBy(p, invert ? HfPattern.Invert(m) : m, behavior);
        });
    }

    private sealed class CharSplit(Func<Rune, bool> predicate, SplitDelimiterBehavior behavior) : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces) =>
            HfPieces.Split(pieces, p => HfPieces.SplitBy(p, HfPattern.FindMatches(predicate, p.Text), behavior));
    }

    /// <summary>
    /// <c>\w+|[^\w\s]+</c> (the <c>regex</c> crate's Unicode classes), inverted and removed: the pieces are the runs of
    /// word characters and the runs of other non-space characters.
    /// </summary>
    private sealed class Whitespace : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces) => HfPieces.Split(pieces, p =>
        {
            var m = new List<(int, int, bool)>();
            string s = p.Text;
            if (s.Length == 0) return [];
            int i = 0, prev = 0;
            while (i < s.Length)
            {
                var r = HfChars.RuneAt(s, i, out int len);
                int kind = HfChars.IsWordChar(r) ? 1 : HfChars.IsWhitespace(r) ? 0 : 2;
                if (kind == 0)
                {
                    i += len;
                    continue;
                }
                int start = i;
                i += len;
                while (i < s.Length)
                {
                    var q = HfChars.RuneAt(s, i, out int l2);
                    int k2 = HfChars.IsWordChar(q) ? 1 : HfChars.IsWhitespace(q) ? 0 : 2;
                    if (k2 != kind) break;
                    i += l2;
                }
                if (prev != start) m.Add((prev, start, false));
                m.Add((start, i, true));
                prev = i;
            }
            if (prev != s.Length) m.Add((prev, s.Length, false));
            return HfPieces.SplitBy(p, HfPattern.Invert(m), SplitDelimiterBehavior.Removed);
        });
    }

    /// <summary>
    /// <c>UnicodeScripts</c>: splits where the script changes (Hiragana, Katakana and U+30FC count as Han; spaces
    /// belong to every script, and so do characters the table does not list).
    /// </summary>
    internal sealed class UnicodeScripts : IHfPreTokenizer
    {
        public void PreTokenize(List<Piece> pieces) => HfPieces.Split(pieces, p =>
        {
            string s = p.Text;
            var ranges = new List<int>();
            HfScript? lastScript = null;
            for (int i = 0; i < s.Length;)
            {
                var r = HfChars.RuneAt(s, i, out int len);
                var script = HfUnicodeScripts.FixedScript(r);
                if (script != HfScript.Any && lastScript != HfScript.Any && lastScript != script) ranges.Add(i);
                if (script != HfScript.Any) lastScript = script;
                i += len;
            }
            ranges.Add(s.Length);
            var result = new List<Piece>(ranges.Count);
            for (int k = 0; k + 1 < ranges.Count; k++)
                result.Add(new Piece(s[ranges[k]..ranges[k + 1]], p.AtOriginalStart && ranges[k] == 0));
            return result;
        });
    }

    internal enum PrependScheme { First, Never, Always }

    internal sealed class Metaspace(Rune replacement, PrependScheme scheme, bool split) : IHfPreTokenizer
    {
        public Rune Replacement => replacement;
        public PrependScheme Scheme => scheme;

        public static Metaspace Parse(JsonElement e)
        {
            var scheme = (HfJson.String(e, "prepend_scheme") ?? "always") switch
            {
                "first" => PrependScheme.First,
                "never" => PrependScheme.Never,
                "always" => PrependScheme.Always,
                var s => throw LiteRtLmException.InvalidArgument($"Unknown prepend_scheme '{s}'."),
            };
            if (e.TryGetProperty("add_prefix_space", out var aps) && aps.ValueKind == JsonValueKind.False)
            {
                if (scheme != PrependScheme.Never) throw LiteRtLmException.InvalidArgument("add_prefix_space does not match declared prepend_scheme");
                scheme = PrependScheme.Never;
            }
            return new Metaspace(HfJson.Char(e, "replacement", new Rune('▁')), scheme, HfJson.Bool(e, "split", true));
        }

        public void PreTokenize(List<Piece> pieces)
        {
            string rep = replacement.ToString();
            HfPieces.Split(pieces, p =>
            {
                p.Text = p.Text.Replace(" ", rep);
                bool startsWith = p.Text.StartsWith(rep, StringComparison.Ordinal);
                if (p.Text.Length > 0 && !startsWith && (scheme == PrependScheme.Always || (scheme == PrependScheme.First && p.AtOriginalStart)))
                    p.Text = rep + p.Text;
                return split ? HfPieces.SplitBy(p, HfPattern.FindMatches(r => r == replacement, p.Text), SplitDelimiterBehavior.MergedWithNext) : [p];
            });
        }
    }
}
