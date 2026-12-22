// Regular expressions of the HuggingFace tokenizers crate (0.21.0, the version upstream pins): utils/onig.rs (SysRegex,
// Oniguruma) and tokenizer/pattern.rs (Pattern::find_matches for regexes, chars and predicates).
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace LiteRT.LM.Tokenizer.HuggingFace;

/// <summary>
/// A pattern compiled like the crate's <c>SysRegex</c> (Oniguruma, Ruby syntax: <c>^</c> / <c>$</c> match at line
/// boundaries).
/// Port note: .NET's engine works on UTF-16 code units, so a supplementary-plane character would not match
/// <c>\p{L}</c> and the like. Before matching, each such character is replaced by a BMP stand-in of the same Unicode
/// category and match offsets are mapped back; patterns that contain supplementary characters themselves are matched
/// as they are. Unicode tables (.NET's vs Oniguruma's) may differ for recently assigned characters.
/// </summary>
internal sealed class HfRegex
{
    private readonly Regex _regex;
    private readonly bool _mapAstral;

    public HfRegex(string pattern, bool literal)
    {
        string p = literal ? Regex.Escape(pattern) : pattern;
        _regex = new Regex(p, RegexOptions.CultureInvariant | RegexOptions.Multiline);
        _mapAstral = !HasSupplementary(pattern);
    }

    private static bool HasSupplementary(string s)
    {
        foreach (char c in s) if (char.IsSurrogate(c)) return true;
        return false;
    }

    /// <summary>The non-overlapping matches, as [start, end) UTF-16 offsets into <paramref name="s"/>.</summary>
    public void FindIter(string s, List<(int Start, int End)> matches)
    {
        matches.Clear();
        if (!_mapAstral || !HasSupplementary(s))
        {
            for (var m = _regex.Match(s); m.Success; m = m.NextMatch()) matches.Add((m.Index, m.Index + m.Length));
            return;
        }
        var mapped = new StringBuilder(s.Length);
        var toOriginal = new List<int>(s.Length + 1);
        for (int i = 0; i < s.Length;)
        {
            toOriginal.Add(i);
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))
            {
                mapped.Append(StandIn(Rune.GetUnicodeCategory(new Rune(s[i], s[i + 1]))));
                i += 2;
            }
            else mapped.Append(s[i++]);
        }
        toOriginal.Add(s.Length);
        for (var m = _regex.Match(mapped.ToString()); m.Success; m = m.NextMatch())
            matches.Add((toOriginal[m.Index], toOriginal[m.Index + m.Length]));
    }

    /// <summary>A BMP character of <paramref name="c"/> from a block that tokenizer patterns do not name.</summary>
    private static char StandIn(UnicodeCategory c) => c switch
    {
        UnicodeCategory.UppercaseLetter => '\uA7BA',
        UnicodeCategory.LowercaseLetter => '\uA7BB',
        UnicodeCategory.TitlecaseLetter => '\u1F88',
        UnicodeCategory.ModifierLetter => '\u02B0',
        UnicodeCategory.OtherLetter => '\uA000',
        UnicodeCategory.NonSpacingMark => '\u1DC0',
        UnicodeCategory.SpacingCombiningMark => '\u0903',
        UnicodeCategory.EnclosingMark => '\u20DD',
        UnicodeCategory.DecimalDigitNumber => '\u0660',
        UnicodeCategory.LetterNumber => '\u2160',
        UnicodeCategory.OtherNumber => '\u2460',
        UnicodeCategory.ConnectorPunctuation => '\u203F',
        UnicodeCategory.DashPunctuation => '\u2010',
        UnicodeCategory.OpenPunctuation => '\u2045',
        UnicodeCategory.ClosePunctuation => '\u2046',
        UnicodeCategory.InitialQuotePunctuation => '\u2E02',
        UnicodeCategory.FinalQuotePunctuation => '\u2E03',
        UnicodeCategory.OtherPunctuation => '\u2E2E',
        UnicodeCategory.MathSymbol => '\u2A00',
        UnicodeCategory.CurrencySymbol => '\u20BD',
        UnicodeCategory.ModifierSymbol => '\u02C2',
        UnicodeCategory.OtherSymbol => '\u2B50',
        UnicodeCategory.Format => '\u2060',
        UnicodeCategory.PrivateUse => '\uE000',
        _ => '\u0378', // unassigned
    };
}

/// <summary>What <c>NormalizedString::split</c> does with the matched delimiters.</summary>
internal enum SplitDelimiterBehavior { Removed, Isolated, MergedWithPrevious, MergedWithNext, Contiguous }

/// <summary>Port of the crate's <c>Pattern</c> implementations and <c>NormalizedString::split</c>.</summary>
internal static class HfPattern
{
    /// <summary>Pattern for <c>&amp;SysRegex</c>: matched and unmatched ranges covering the input.</summary>
    public static List<(int Start, int End, bool IsMatch)> FindMatches(HfRegex regex, string s)
    {
        var result = new List<(int, int, bool)>();
        if (s.Length == 0)
        {
            result.Add((0, 0, false));
            return result;
        }
        var matches = new List<(int Start, int End)>();
        regex.FindIter(s, matches);
        int prev = 0;
        foreach (var (start, end) in matches)
        {
            if (prev != start) result.Add((prev, start, false));
            result.Add((start, end, true));
            prev = end;
        }
        if (prev != s.Length) result.Add((prev, s.Length, false));
        return result;
    }

    /// <summary>Pattern for <c>Fn(char) -&gt; bool</c>: every matching character is its own match.</summary>
    public static List<(int Start, int End, bool IsMatch)> FindMatches(Func<Rune, bool> predicate, string s)
    {
        var result = new List<(int, int, bool)>();
        if (s.Length == 0)
        {
            result.Add((0, 0, false));
            return result;
        }
        int lastOffset = 0, lastSeen = 0;
        for (int i = 0; i < s.Length;)
        {
            var r = HfChars.RuneAt(s, i, out int len);
            lastSeen = i + len;
            if (predicate(r))
            {
                if (lastOffset < i) result.Add((lastOffset, i, false));
                result.Add((i, i + len, true));
                lastOffset = i + len;
            }
            i += len;
        }
        if (lastSeen > lastOffset) result.Add((lastOffset, lastSeen, false));
        return result;
    }

    public static List<(int Start, int End, bool IsMatch)> Invert(List<(int Start, int End, bool IsMatch)> m)
    {
        for (int i = 0; i < m.Count; i++) m[i] = (m[i].Start, m[i].End, !m[i].IsMatch);
        return m;
    }

    /// <summary><c>NormalizedString::split</c>: the [start, end) ranges to keep, by <paramref name="behavior"/>.</summary>
    public static List<(int Start, int End)> Split(List<(int Start, int End, bool IsMatch)> matches, SplitDelimiterBehavior behavior)
    {
        var splits = new List<(int Start, int End, bool Remove)>();
        bool previousMatch = false;
        switch (behavior)
        {
            case SplitDelimiterBehavior.Isolated:
                foreach (var (s, e, _) in matches) splits.Add((s, e, false));
                break;
            case SplitDelimiterBehavior.Removed:
                foreach (var (s, e, m) in matches) splits.Add((s, e, m));
                break;
            case SplitDelimiterBehavior.Contiguous:
                foreach (var (s, e, m) in matches)
                {
                    if (m == previousMatch && splits.Count > 0) splits[^1] = (splits[^1].Start, e, false);
                    else splits.Add((s, e, false));
                    previousMatch = m;
                }
                break;
            case SplitDelimiterBehavior.MergedWithPrevious:
                foreach (var (s, e, m) in matches)
                {
                    if (m && !previousMatch && splits.Count > 0) splits[^1] = (splits[^1].Start, e, false);
                    else splits.Add((s, e, false));
                    previousMatch = m;
                }
                break;
            case SplitDelimiterBehavior.MergedWithNext:
                for (int i = matches.Count - 1; i >= 0; i--)
                {
                    var (s, e, m) = matches[i];
                    if (m && !previousMatch && splits.Count > 0) splits[^1] = (s, splits[^1].End, false);
                    else splits.Add((s, e, false));
                    previousMatch = m;
                }
                splits.Reverse();
                break;
        }
        var kept = new List<(int, int)>(splits.Count);
        foreach (var (s, e, remove) in splits)
            if (!remove) kept.Add((s, e));
        return kept;
    }

    public static SplitDelimiterBehavior ParseBehavior(string s) => s switch
    {
        "Removed" => SplitDelimiterBehavior.Removed,
        "Isolated" => SplitDelimiterBehavior.Isolated,
        "MergedWithPrevious" => SplitDelimiterBehavior.MergedWithPrevious,
        "MergedWithNext" => SplitDelimiterBehavior.MergedWithNext,
        "Contiguous" => SplitDelimiterBehavior.Contiguous,
        _ => throw LiteRtLmException.InvalidArgument($"Unknown split delimiter behavior '{s}'."),
    };
}

/// <summary>Rust <c>char</c> classification used by the crate (code points, Unicode properties).</summary>
internal static class HfChars
{
    public static Rune RuneAt(string s, int i, out int length)
    {
        if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))
        {
            length = 2;
            return new Rune(s[i], s[i + 1]);
        }
        length = 1;
        return char.IsSurrogate(s[i]) ? Rune.ReplacementChar : new Rune(s[i]);
    }

    /// <summary>Rust strings cannot hold unpaired surrogates: they become U+FFFD, as UTF-8 encoding would make them.</summary>
    public static string Sanitize(string s)
    {
        for (int i = 0; i < s.Length; i++)
        {
            if (!char.IsSurrogate(s[i])) continue;
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) { i++; continue; }
            return Encoding.UTF8.GetString(Encoding.UTF8.GetBytes(s));
        }
        return s;
    }

    /// <summary><c>char::is_whitespace</c> (White_Space; the same set as .NET's).</summary>
    public static bool IsWhitespace(Rune r) => Rune.IsWhiteSpace(r);

    /// <summary><c>char::is_numeric</c>: General_Category N*.</summary>
    public static bool IsNumeric(Rune r) => Rune.IsNumber(r);

    /// <summary><c>is_ascii_punctuation() || is_punctuation()</c> (General_Category P*).</summary>
    public static bool IsPunctuation(Rune r) =>
        (r.Value < 128 && char.IsAsciiLetterOrDigit((char)r.Value) == false && r.Value > 32 && r.Value < 127) || Rune.IsPunctuation(r);

    /// <summary>
    /// The <c>regex</c> crate's Unicode <c>\w</c>: Alphabetic, marks, decimal digits, connector punctuation and the join
    /// controls.
    /// Port note: .NET has no Alphabetic property; it is approximated as letters, letter numbers and the circled /
    /// squared Latin letters (Other_Alphabetic outside the marks).
    /// </summary>
    public static bool IsWordChar(Rune r)
    {
        var c = Rune.GetUnicodeCategory(r);
        switch (c)
        {
            case UnicodeCategory.UppercaseLetter:
            case UnicodeCategory.LowercaseLetter:
            case UnicodeCategory.TitlecaseLetter:
            case UnicodeCategory.ModifierLetter:
            case UnicodeCategory.OtherLetter:
            case UnicodeCategory.LetterNumber:
            case UnicodeCategory.NonSpacingMark:
            case UnicodeCategory.SpacingCombiningMark:
            case UnicodeCategory.EnclosingMark:
            case UnicodeCategory.DecimalDigitNumber:
            case UnicodeCategory.ConnectorPunctuation:
                return true;
        }
        int v = r.Value;
        return v is 0x200C or 0x200D or (>= 0x24B6 and <= 0x24E9) or (>= 0x1F130 and <= 0x1F149) or (>= 0x1F150 and <= 0x1F169)
            or (>= 0x1F170 and <= 0x1F189);
    }

    public static bool IsMark(Rune r) => Rune.GetUnicodeCategory(r) is UnicodeCategory.NonSpacingMark
        or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark;
}
