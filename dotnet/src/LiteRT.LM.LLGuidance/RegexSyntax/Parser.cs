// Port of regex-syntax-0.8.9/src/parser.rs (ParserBuilder, Parser) and src/lib.rs (escape, escape_into,
// is_meta_character, is_escapeable_character, is_word_character, is_word_byte).

using System.Text;

namespace LiteRT.LM.LLGuidance.RegexSyntax;

/// <summary>A builder for a regex parser (AST parser + HIR translator), Rust <c>regex_syntax::ParserBuilder</c>.</summary>
public sealed class ParserBuilder
{
    private AstParserBuilder _ast = new();
    private TranslatorBuilder _hir = new();

    public Parser Build() => new(_ast.Build(), _hir.Build());

    public ParserBuilder Clone() => new() { _ast = _ast.Clone(), _hir = _hir.Clone() };

    public ParserBuilder NestLimit(uint limit)
    {
        _ast.NestLimit(limit);
        return this;
    }

    public ParserBuilder Octal(bool yes)
    {
        _ast.Octal(yes);
        return this;
    }

    public ParserBuilder Utf8(bool yes)
    {
        _hir.Utf8(yes);
        return this;
    }

    public ParserBuilder IgnoreWhitespace(bool yes)
    {
        _ast.IgnoreWhitespace(yes);
        return this;
    }

    public ParserBuilder CaseInsensitive(bool yes)
    {
        _hir.CaseInsensitive(yes);
        return this;
    }

    public ParserBuilder MultiLine(bool yes)
    {
        _hir.MultiLine(yes);
        return this;
    }

    public ParserBuilder DotMatchesNewLine(bool yes)
    {
        _hir.DotMatchesNewLine(yes);
        return this;
    }

    public ParserBuilder Crlf(bool yes)
    {
        _hir.Crlf(yes);
        return this;
    }

    public ParserBuilder LineTerminator(byte b)
    {
        _hir.LineTerminator(b);
        return this;
    }

    public ParserBuilder SwapGreed(bool yes)
    {
        _hir.SwapGreed(yes);
        return this;
    }

    public ParserBuilder Unicode(bool yes)
    {
        _hir.Unicode(yes);
        return this;
    }
}

/// <summary>A regex parser: pattern -> AST -> HIR (Rust <c>regex_syntax::Parser</c>).</summary>
public sealed class Parser
{
    private readonly AstParser _ast;
    private readonly Translator _hir;

    internal Parser(AstParser ast, Translator hir)
    {
        _ast = ast;
        _hir = hir;
    }

    public Parser() : this(new AstParser(), new Translator()) { }

    /// <summary>Parse the pattern into HIR; throws <see cref="RegexSyntaxException"/> on errors.</summary>
    public Hir Parse(string pattern)
    {
        var ast = _ast.Parse(pattern);
        return _hir.Translate(pattern, ast);
    }

    /// <summary>Parse with the default configuration (Rust <c>regex_syntax::parse</c>).</summary>
    public static Hir ParseDefault(string pattern) => new Parser().Parse(pattern);

    /// <summary>Escapes all regular expression meta characters in <paramref name="text"/>.</summary>
    public static string Escape(string text)
    {
        var sb = new StringBuilder(text.Length);
        EscapeInto(text, sb);
        return sb.ToString();
    }

    public static void EscapeInto(string text, StringBuilder buf)
    {
        foreach (var r in text.EnumerateRunes())
        {
            if (IsMetaCharacter((uint)r.Value)) buf.Append('\\');
            buf.Append(r.ToString());
        }
    }

    /// <summary>Returns true if the given character has significance in a regex (and must be escaped).</summary>
    public static bool IsMetaCharacter(uint c) => c is '\\' or '.' or '+' or '*' or '?' or '(' or ')' or '|' or '['
        or ']' or '{' or '}' or '^' or '$' or '#' or '&' or '-' or '~';

    /// <summary>Returns true if the given character can be escaped in a regex.</summary>
    public static bool IsEscapeableCharacter(uint c)
    {
        if (IsMetaCharacter(c)) return true;
        if (c > 0x7F) return false;
        // Letters and digits are reserved; \< and \> are word boundary assertions.
        return !(c is >= '0' and <= '9' or >= 'A' and <= 'Z' or >= 'a' and <= 'z' or '<' or '>');
    }

    public static bool IsWordCharacter(uint c) => RegexSyntax.Unicode.IsWordCharacter(c);

    public static bool IsWordByte(byte c) => RegexSyntax.Unicode.IsWordByte(c);
}
