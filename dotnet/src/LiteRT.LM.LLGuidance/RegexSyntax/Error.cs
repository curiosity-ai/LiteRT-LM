// Port of regex-syntax-0.8.9/src/error.rs (Error, Formatter, Spans) and the Display impls of ast::ErrorKind /
// hir::ErrorKind (src/ast/mod.rs, src/hir/mod.rs).

using System.Text;

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public enum HirErrorKind
{
    UnicodeNotAllowed,
    InvalidUtf8,
    InvalidLineTerminator,
    UnicodePropertyNotFound,
    UnicodePropertyValueNotFound,
    UnicodePerlClassNotFound,
    UnicodeCaseUnavailable,
}

/// <summary>
/// A regex parse (ast) or translation (hir) error (Rust <c>regex_syntax::Error</c>); <see cref="Exception.Message"/>
/// is the upstream Display text ("regex parse error: ... error: ...").
/// </summary>
public sealed class RegexSyntaxException : LLGuidanceException
{
    public string Pattern { get; }
    public Span Span { get; }
    public Span? AuxiliarySpan { get; }

    /// <summary>Set for parse (AST) errors.</summary>
    public AstErrorKind? AstKind { get; }

    /// <summary>Set for translation (HIR) errors.</summary>
    public HirErrorKind? HirKind { get; }

    public uint NestLimit { get; }

    private RegexSyntaxException(string message, string pattern, Span span, Span? aux, AstErrorKind? ak,
        HirErrorKind? hk, uint nestLimit) : base(message)
    {
        Pattern = pattern;
        Span = span;
        AuxiliarySpan = aux;
        AstKind = ak;
        HirKind = hk;
        NestLimit = nestLimit;
    }

    public static RegexSyntaxException Ast(AstErrorKind kind, string pattern, Span span, Span? aux = null,
        uint nestLimit = 0) =>
        new(Format(pattern, span, aux, AstKindMessage(kind, nestLimit)), pattern, span, aux, kind, null, nestLimit);

    public static RegexSyntaxException Hir(HirErrorKind kind, string pattern, Span span) =>
        new(Format(pattern, span, null, HirKindMessage(kind)), pattern, span, null, null, kind, 0);

    /// <summary>The error kind's own message (Display of ErrorKind).</summary>
    public string KindMessage => AstKind is { } a ? AstKindMessage(a, NestLimit) : HirKindMessage(HirKind!.Value);

    public static string AstKindMessage(AstErrorKind kind, uint nestLimit) => kind switch
    {
        AstErrorKind.CaptureLimitExceeded => $"exceeded the maximum number of capturing groups ({uint.MaxValue})",
        AstErrorKind.ClassEscapeInvalid => "invalid escape sequence found in character class",
        AstErrorKind.ClassRangeInvalid => "invalid character class range, the start must be <= the end",
        AstErrorKind.ClassRangeLiteral => "invalid range boundary, must be a literal",
        AstErrorKind.ClassUnclosed => "unclosed character class",
        AstErrorKind.DecimalEmpty => "decimal literal empty",
        AstErrorKind.DecimalInvalid => "decimal literal invalid",
        AstErrorKind.EscapeHexEmpty => "hexadecimal literal empty",
        AstErrorKind.EscapeHexInvalid => "hexadecimal literal is not a Unicode scalar value",
        AstErrorKind.EscapeHexInvalidDigit => "invalid hexadecimal digit",
        AstErrorKind.EscapeUnexpectedEof => "incomplete escape sequence, reached end of pattern prematurely",
        AstErrorKind.EscapeUnrecognized => "unrecognized escape sequence",
        AstErrorKind.FlagDanglingNegation => "dangling flag negation operator",
        AstErrorKind.FlagDuplicate => "duplicate flag",
        AstErrorKind.FlagRepeatedNegation => "flag negation operator repeated",
        AstErrorKind.FlagUnexpectedEof => "expected flag but got end of regex",
        AstErrorKind.FlagUnrecognized => "unrecognized flag",
        AstErrorKind.GroupNameDuplicate => "duplicate capture group name",
        AstErrorKind.GroupNameEmpty => "empty capture group name",
        AstErrorKind.GroupNameInvalid => "invalid capture group character",
        AstErrorKind.GroupNameUnexpectedEof => "unclosed capture group name",
        AstErrorKind.GroupUnclosed => "unclosed group",
        AstErrorKind.GroupUnopened => "unopened group",
        AstErrorKind.NestLimitExceeded => $"exceed the maximum number of nested parentheses/brackets ({nestLimit})",
        AstErrorKind.RepetitionCountInvalid => "invalid repetition count range, the start must be <= the end",
        AstErrorKind.RepetitionCountDecimalEmpty => "repetition quantifier expects a valid decimal",
        AstErrorKind.RepetitionCountUnclosed => "unclosed counted repetition",
        AstErrorKind.RepetitionMissing => "repetition operator missing expression",
        AstErrorKind.SpecialWordBoundaryUnclosed =>
            "special word boundary assertion is either unclosed or contains an invalid character",
        AstErrorKind.SpecialWordBoundaryUnrecognized =>
            "unrecognized special word boundary assertion, valid choices are: start, end, start-half or end-half",
        AstErrorKind.SpecialWordOrRepetitionUnexpectedEof =>
            "found either the beginning of a special word boundary or a bounded repetition on a \\b with an " +
            "opening brace, but no closing brace",
        AstErrorKind.UnicodeClassInvalid => "invalid Unicode character class",
        AstErrorKind.UnsupportedBackreference => "backreferences are not supported",
        AstErrorKind.UnsupportedLookAround =>
            "look-around, including look-ahead and look-behind, is not supported",
        _ => kind.ToString(),
    };

    public static string HirKindMessage(HirErrorKind kind) => kind switch
    {
        HirErrorKind.UnicodeNotAllowed => "Unicode not allowed here",
        HirErrorKind.InvalidUtf8 => "pattern can match invalid UTF-8",
        HirErrorKind.InvalidLineTerminator => "invalid line terminator, must be ASCII",
        HirErrorKind.UnicodePropertyNotFound => "Unicode property not found",
        HirErrorKind.UnicodePropertyValueNotFound => "Unicode property value not found",
        HirErrorKind.UnicodePerlClassNotFound =>
            "Unicode-aware Perl class not found (make sure the unicode-perl feature is enabled)",
        HirErrorKind.UnicodeCaseUnavailable =>
            "Unicode-aware case insensitivity matching is not available (make sure the unicode-case feature is enabled)",
        _ => kind.ToString(),
    };

    // Port of error::Formatter's Display.
    private static string Format(string pattern, Span span, Span? aux, string err)
    {
        var lines = RustLines(pattern);
        var lineCount = lines.Count;
        if (pattern.EndsWith('\n')) lineCount++;
        var lineNumberWidth = lineCount <= 1 ? 0 : lineCount.ToString().Length;
        var byLine = new List<Span>[lineCount];
        for (var i = 0; i < lineCount; i++) byLine[i] = [];
        var multiLine = new List<Span>();

        void Add(Span s)
        {
            if (s.IsOneLine)
            {
                var i = s.Start.Line - 1;
                byLine[i].Add(s);
                byLine[i].Sort();
            }
            else
            {
                multiLine.Add(s);
                multiLine.Sort();
            }
        }

        Add(span);
        if (aux is { } a) Add(a);

        string Notate()
        {
            var notated = new StringBuilder();
            for (var i = 0; i < lines.Count; i++)
            {
                if (lineNumberWidth > 0)
                {
                    notated.Append((i + 1).ToString().PadLeft(lineNumberWidth));
                    notated.Append(": ");
                }
                else
                {
                    notated.Append("    ");
                }
                notated.Append(lines[i]);
                notated.Append('\n');
                var spans = byLine[i];
                if (spans.Count != 0)
                {
                    var notes = new StringBuilder();
                    var padding = lineNumberWidth == 0 ? 4 : 2 + lineNumberWidth;
                    notes.Append(' ', padding);
                    var pos = 0;
                    foreach (var s in spans)
                    {
                        for (; pos < s.Start.Column - 1; pos++) notes.Append(' ');
                        var noteLen = Math.Max(0, s.End.Column - s.Start.Column);
                        for (var k = 0; k < Math.Max(1, noteLen); k++)
                        {
                            notes.Append('^');
                            pos++;
                        }
                    }
                    notated.Append(notes);
                    notated.Append('\n');
                }
            }
            return notated.ToString();
        }

        var f = new StringBuilder();
        if (pattern.Contains('\n'))
        {
            var divider = new string('~', 79);
            f.Append("regex parse error:\n");
            f.Append(divider).Append('\n');
            f.Append(Notate());
            f.Append(divider).Append('\n');
            if (multiLine.Count != 0)
            {
                var notes = multiLine.Select(s =>
                    $"on line {s.Start.Line} (column {s.Start.Column}) through line {s.End.Line} (column {s.End.Column - 1})");
                f.Append(string.Join("\n", notes)).Append('\n');
            }
            f.Append("error: ").Append(err);
        }
        else
        {
            f.Append("regex parse error:\n");
            f.Append(Notate());
            f.Append("error: ").Append(err);
        }
        return f.ToString();
    }

    // Rust str::lines(): split on '\n', strip a trailing '\r', no final empty line.
    private static List<string> RustLines(string s)
    {
        var res = new List<string>();
        var start = 0;
        while (start < s.Length)
        {
            var nl = s.IndexOf('\n', start);
            var end = nl < 0 ? s.Length : nl;
            var line = s[start..end];
            if (line.EndsWith('\r')) line = line[..^1];
            res.Add(line);
            if (nl < 0) break;
            start = nl + 1;
        }
        return res;
    }
}
