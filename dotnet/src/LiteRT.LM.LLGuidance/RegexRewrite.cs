// Port of llguidance-1.9.1/src/regex_rewrite.rs (regex_to_lark).

using System.Text;

namespace LiteRT.LM.LLGuidance;

public static class RegexRewrite
{
    private static string? ClassFor(char c) => c switch
    {
        'd' => "0-9",
        'w' => "0-9a-zA-Z_",
        's' => " \\t\\n\\r\\f\\v",
        _ => null,
    };

    /// <summary>
    /// Make sure given regex can be used inside /.../ in Lark syntax. Also if <c>use_ascii.contains('d')</c> replace
    /// <c>\d</c> with <c>[0-9]</c> and <c>\D</c> with <c>[^0-9]</c>. Similarly for <c>\w</c>/<c>\W</c>
    /// (<c>[0-9a-zA-Z_]</c>) and <c>\s</c>/<c>\S</c> (<c>[ \t\n\r\f\v]</c>). For standard Unicode Python3 or Rust regex
    /// crate semantics <c>use_ascii = ""</c>; for JavaScript or JSON Schema semantics <c>"dw"</c>; for Python2 or byte
    /// patterns in Python3 semantics <c>"dws"</c>.
    /// </summary>
    public static string RegexToLark(string rx, string useAscii)
    {
        var isQ = false;
        var res = new StringBuilder();
        foreach (var r in rx.EnumerateRunes())
        {
            var prevQ = isQ;
            isQ = false;
            var c = r.Value;
            switch (c)
            {
                // make sure we don't terminate on /
                case '/': res.Append("\\/"); break;
                // these are optional, but nice
                case '\n': res.Append("\\n"); break;
                case '\r': res.Append("\\r"); break;
                case '\t': res.Append("\\t"); break;
                case '\\' when !prevQ: isQ = true; break;
                case 'd' or 'w' or 's' or 'D' or 'W' or 'S' when prevQ:
                {
                    var c2 = char.ToLowerInvariant((char)c);
                    if (useAscii.Contains(c2))
                    {
                        res.Append('[');
                        if (c != c2) res.Append('^');
                        res.Append(ClassFor(c2));
                        res.Append(']');
                    }
                    else
                    {
                        res.Append('\\').Append((char)c);
                    }
                    break;
                }
                default:
                    if (prevQ) res.Append('\\');
                    res.Append(r.ToString());
                    break;
            }
        }
        return res.ToString();
    }
}
