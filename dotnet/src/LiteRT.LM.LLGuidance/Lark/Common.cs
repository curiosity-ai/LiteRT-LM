// Port of llguidance-1.9.1/src/lark/common.rs (lark's common.lark terminals), based on
// https://github.com/lark-parser/lark/blob/24f19a35f376b9320d53f4d987793fb8b1765f37/lark/grammars/common.lark

namespace LiteRT.LM.LLGuidance.Lark;

internal static class Common
{
    private static readonly (string Name, string Rx)[] CommonRegex =
    [
        ("common.DIGIT", @"[0-9]"),
        ("common.HEXDIGIT", @"[a-fA-F0-9]"),
        ("common.INT", @"[0-9]+"),
        ("common.SIGNED_INT", @"(\+|-)?[0-9]+"),
        ("common.DECIMAL", @"([0-9]+\.[0-9]*)|(\.[0-9]+)"),
        ("common._EXP", @"[eE](\+|-)?[0-9]+"),
        ("common.FLOAT", @"([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+"),
        ("common.SIGNED_FLOAT", @"(\+|-)?(([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+)"),
        ("common.NUMBER", @"([0-9]+)|([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+"),
        ("common.SIGNED_NUMBER", @"(\+|-)?(([0-9]+)|([0-9]+\.[0-9]*|\.[0-9]+)([eE](\+|-)?[0-9]+)?|[0-9]+[eE](\+|-)?[0-9]+)"),
        ("common.ESCAPED_STRING", @"\""([^\""\\]|\\.)*\"""),
        ("common.LCASE_LETTER", @"[a-z]"),
        ("common.UCASE_LETTER", @"[A-Z]"),
        ("common.LETTER", @"[A-Za-z]"),
        ("common.WORD", @"[A-Za-z]+"),
        ("common.CNAME", @"[_A-Za-z][_A-Za-z0-9]*"),
        ("common.WS_INLINE", @"[ \t]+"),
        ("common.WS", @"[ \t\f\r\n]+"),
        ("common.CR", @"\r"),
        ("common.LF", @"\n"),
        ("common.NEWLINE", @"(\r?\n)+"),
        ("common.SH_COMMENT", @"#[^\n]*"),
        ("common.CPP_COMMENT", @"//[^\n]*"),
        ("common.C_COMMENT", @"\/\*[^*]*\*+(?:[^/*][^*]*\*+)*\/"),
        ("common.SQL_COMMENT", @"--[^\n]*"),
    ];

    public static string LookupCommonRegex(string name)
    {
        foreach (var (n, r) in CommonRegex)
        {
            if (n == name) return r;
        }
        throw new LLGuidanceException(
            $"Unknown common regex: {name}; following are available: {string.Join(", ", CommonRegex.Select(c => c.Name))}");
    }
}
