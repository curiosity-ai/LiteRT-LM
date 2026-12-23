// Helpers reproducing Rust's `{:?}` formatting of str/char/u8 (core::fmt Debug impls, char::escape_debug_ext),
// used where llguidance/derivre/toktrie embed Debug output in strings.
//
// Port note: Rust decides "printable" with its own internal tables; this port treats general categories
// Cc/Cf/Cs/Co/Cn/Zl/Zp and Zs other than U+0020 as non-printable, which is what those tables encode.

using System.Text;
using LiteRT.LM.LLGuidance.RegexSyntax;

namespace LiteRT.LM.LLGuidance;

public static class RustFmt
{
    /// <summary><c>format!("{:?}", s)</c> for a str.</summary>
    public static string DebugStr(string s)
    {
        var sb = new StringBuilder(s.Length + 2);
        sb.Append('"');
        foreach (var r in s.EnumerateRunes()) AppendEscaped(sb, (uint)r.Value, escapeSingleQuote: false, escapeDoubleQuote: true);
        sb.Append('"');
        return sb.ToString();
    }

    /// <summary><c>format!("{:?}", c)</c> for a char.</summary>
    public static string DebugChar(uint c)
    {
        var sb = new StringBuilder();
        sb.Append('\'');
        AppendEscaped(sb, c, escapeSingleQuote: true, escapeDoubleQuote: false);
        sb.Append('\'');
        return sb.ToString();
    }

    private static void AppendEscaped(StringBuilder sb, uint c, bool escapeSingleQuote, bool escapeDoubleQuote)
    {
        switch (c)
        {
            case 0: sb.Append("\\0"); return;
            case '\t': sb.Append("\\t"); return;
            case '\r': sb.Append("\\r"); return;
            case '\n': sb.Append("\\n"); return;
            case '\\': sb.Append("\\\\"); return;
            case '"' when escapeDoubleQuote: sb.Append("\\\""); return;
            case '\'' when escapeSingleQuote: sb.Append("\\'"); return;
        }
        if (IsGraphemeExtended(c) || !IsPrintable(c))
        {
            sb.Append("\\u{").Append(c.ToString("x")).Append('}');
            return;
        }
        sb.Append(char.ConvertFromUtf32((int)c));
    }

    private static bool IsGraphemeExtended(uint c) =>
        c >= 0x300 && Unicode.InTable(UnicodeTables.Get("PropertyBool", "Grapheme_Extend")!, c);

    private static bool IsPrintable(uint c)
    {
        if (c is >= 0x20 and < 0x7F) return true;
        if (c < 0x20 || c == 0x7F) return false;
        foreach (var cat in NonPrintable)
            if (Unicode.InTable(UnicodeTables.Get("GeneralCategory", cat)!, c)) return false;
        return true;
    }

    private static readonly string[] NonPrintable =
        ["Control", "Format", "Private_Use", "Unassigned", "Line_Separator", "Paragraph_Separator", "Space_Separator"];
}
