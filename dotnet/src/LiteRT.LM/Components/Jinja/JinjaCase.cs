// Full Unicode case conversion as Rust's str::to_uppercase / to_lowercase do it (used by minijinja's upper, lower,
// title and capitalize filters): the unconditional multi-character mappings of SpecialCasing.txt, which .NET's
// invariant single-character mappings lack (e.g. "ß" -> "SS"), and the final-sigma rule of to_lowercase.
// The table was generated from Python's str.upper (Unicode 15.1).
using System.Text;

namespace LiteRT.LM.Components.Jinja;

internal static class JinjaCase
{
    private static readonly Dictionary<int, string> UpperExpansions = new()
    {
        [0x00DF] = "\u0053\u0053",
        [0x0149] = "\u02bc\u004e",
        [0x01F0] = "\u004a\u030c",
        [0x0390] = "\u0399\u0308\u0301",
        [0x03B0] = "\u03a5\u0308\u0301",
        [0x0587] = "\u0535\u0552",
        [0x1E96] = "\u0048\u0331",
        [0x1E97] = "\u0054\u0308",
        [0x1E98] = "\u0057\u030a",
        [0x1E99] = "\u0059\u030a",
        [0x1E9A] = "\u0041\u02be",
        [0x1F50] = "\u03a5\u0313",
        [0x1F52] = "\u03a5\u0313\u0300",
        [0x1F54] = "\u03a5\u0313\u0301",
        [0x1F56] = "\u03a5\u0313\u0342",
        [0x1F80] = "\u1f08\u0399",
        [0x1F81] = "\u1f09\u0399",
        [0x1F82] = "\u1f0a\u0399",
        [0x1F83] = "\u1f0b\u0399",
        [0x1F84] = "\u1f0c\u0399",
        [0x1F85] = "\u1f0d\u0399",
        [0x1F86] = "\u1f0e\u0399",
        [0x1F87] = "\u1f0f\u0399",
        [0x1F88] = "\u1f08\u0399",
        [0x1F89] = "\u1f09\u0399",
        [0x1F8A] = "\u1f0a\u0399",
        [0x1F8B] = "\u1f0b\u0399",
        [0x1F8C] = "\u1f0c\u0399",
        [0x1F8D] = "\u1f0d\u0399",
        [0x1F8E] = "\u1f0e\u0399",
        [0x1F8F] = "\u1f0f\u0399",
        [0x1F90] = "\u1f28\u0399",
        [0x1F91] = "\u1f29\u0399",
        [0x1F92] = "\u1f2a\u0399",
        [0x1F93] = "\u1f2b\u0399",
        [0x1F94] = "\u1f2c\u0399",
        [0x1F95] = "\u1f2d\u0399",
        [0x1F96] = "\u1f2e\u0399",
        [0x1F97] = "\u1f2f\u0399",
        [0x1F98] = "\u1f28\u0399",
        [0x1F99] = "\u1f29\u0399",
        [0x1F9A] = "\u1f2a\u0399",
        [0x1F9B] = "\u1f2b\u0399",
        [0x1F9C] = "\u1f2c\u0399",
        [0x1F9D] = "\u1f2d\u0399",
        [0x1F9E] = "\u1f2e\u0399",
        [0x1F9F] = "\u1f2f\u0399",
        [0x1FA0] = "\u1f68\u0399",
        [0x1FA1] = "\u1f69\u0399",
        [0x1FA2] = "\u1f6a\u0399",
        [0x1FA3] = "\u1f6b\u0399",
        [0x1FA4] = "\u1f6c\u0399",
        [0x1FA5] = "\u1f6d\u0399",
        [0x1FA6] = "\u1f6e\u0399",
        [0x1FA7] = "\u1f6f\u0399",
        [0x1FA8] = "\u1f68\u0399",
        [0x1FA9] = "\u1f69\u0399",
        [0x1FAA] = "\u1f6a\u0399",
        [0x1FAB] = "\u1f6b\u0399",
        [0x1FAC] = "\u1f6c\u0399",
        [0x1FAD] = "\u1f6d\u0399",
        [0x1FAE] = "\u1f6e\u0399",
        [0x1FAF] = "\u1f6f\u0399",
        [0x1FB2] = "\u1fba\u0399",
        [0x1FB3] = "\u0391\u0399",
        [0x1FB4] = "\u0386\u0399",
        [0x1FB6] = "\u0391\u0342",
        [0x1FB7] = "\u0391\u0342\u0399",
        [0x1FBC] = "\u0391\u0399",
        [0x1FC2] = "\u1fca\u0399",
        [0x1FC3] = "\u0397\u0399",
        [0x1FC4] = "\u0389\u0399",
        [0x1FC6] = "\u0397\u0342",
        [0x1FC7] = "\u0397\u0342\u0399",
        [0x1FCC] = "\u0397\u0399",
        [0x1FD2] = "\u0399\u0308\u0300",
        [0x1FD3] = "\u0399\u0308\u0301",
        [0x1FD6] = "\u0399\u0342",
        [0x1FD7] = "\u0399\u0308\u0342",
        [0x1FE2] = "\u03a5\u0308\u0300",
        [0x1FE3] = "\u03a5\u0308\u0301",
        [0x1FE4] = "\u03a1\u0313",
        [0x1FE6] = "\u03a5\u0342",
        [0x1FE7] = "\u03a5\u0308\u0342",
        [0x1FF2] = "\u1ffa\u0399",
        [0x1FF3] = "\u03a9\u0399",
        [0x1FF4] = "\u038f\u0399",
        [0x1FF6] = "\u03a9\u0342",
        [0x1FF7] = "\u03a9\u0342\u0399",
        [0x1FFC] = "\u03a9\u0399",
        [0xFB00] = "\u0046\u0046",
        [0xFB01] = "\u0046\u0049",
        [0xFB02] = "\u0046\u004c",
        [0xFB03] = "\u0046\u0046\u0049",
        [0xFB04] = "\u0046\u0046\u004c",
        [0xFB05] = "\u0053\u0054",
        [0xFB06] = "\u0053\u0054",
        [0xFB13] = "\u0544\u0546",
        [0xFB14] = "\u0544\u0535",
        [0xFB15] = "\u0544\u053b",
        [0xFB16] = "\u054e\u0546",
        [0xFB17] = "\u0544\u053d",
    };

    /// <summary>Rust char::to_uppercase for one scalar value.</summary>
    public static string UpperRune(Rune r) =>
        UpperExpansions.TryGetValue(r.Value, out var s) ? s : Rune.ToUpperInvariant(r).ToString();

    /// <summary>Rust str::to_uppercase.</summary>
    public static string ToUpper(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (var r in s.EnumerateRunes()) sb.Append(UpperRune(r));
        return sb.ToString();
    }

    /// <summary>Rust char::to_lowercase for one scalar value.</summary>
    public static string LowerRune(Rune r) => r.Value == 0x130 ? "i\u0307" : Rune.ToLowerInvariant(r).ToString();

    private static bool IsCaseIgnorable(Rune r)
    {
        var cat = Rune.GetUnicodeCategory(r);
        return cat is System.Globalization.UnicodeCategory.NonSpacingMark or System.Globalization.UnicodeCategory.EnclosingMark
            or System.Globalization.UnicodeCategory.Format or System.Globalization.UnicodeCategory.ModifierLetter
            or System.Globalization.UnicodeCategory.ModifierSymbol
            || r.Value is '\'' or '.' or ':' or '^' or '`' or 0xB7 or 0x2019;
    }

    private static bool IsCased(Rune r) => Rune.IsUpper(r) || Rune.IsLower(r) || Rune.GetUnicodeCategory(r) == System.Globalization.UnicodeCategory.TitlecaseLetter;

    /// <summary>Rust str::to_lowercase (with the final sigma rule).</summary>
    public static string ToLower(string s)
    {
        var runes = s.EnumerateRunes().ToArray();
        var sb = new StringBuilder(s.Length);
        for (int i = 0; i < runes.Length; i++)
        {
            var r = runes[i];
            if (r.Value == 0x3A3)
            {
                int j = i - 1;
                while (j >= 0 && IsCaseIgnorable(runes[j])) j--;
                bool before = j >= 0 && IsCased(runes[j]);
                int k = i + 1;
                while (k < runes.Length && IsCaseIgnorable(runes[k])) k++;
                bool after = k < runes.Length && IsCased(runes[k]);
                sb.Append(before && !after ? '\u03C2' : '\u03C3');
                continue;
            }
            sb.Append(LowerRune(r));
        }
        return sb.ToString();
    }
}
