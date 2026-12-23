// Port of regex-syntax-0.8.9/src/ast/mod.rs (the abstract syntax produced by the parser, with spans).
//
// Port note: comments (WithComments), the AST printer and the arbitrary/Drop impls are not ported (no consumer).

namespace LiteRT.LM.LLGuidance.RegexSyntax;

/// <summary>A position in the pattern: UTF-8 byte offset, 1-based line and column (in characters).</summary>
public readonly record struct Position(int Offset, int Line, int Column)
{
    // regex-syntax 0.8.9 orders positions by offset only.
    public int CompareTo(Position o) => Offset.CompareTo(o.Offset);
}

public readonly record struct Span(Position Start, Position End) : IComparable<Span>
{
    public static Span Splat(Position pos) => new(pos, pos);
    public Span WithStart(Position pos) => this with { Start = pos };
    public Span WithEnd(Position pos) => this with { End = pos };
    public bool IsOneLine => Start.Line == End.Line;
    public bool IsEmpty => Start.Offset == End.Offset;

    public int CompareTo(Span other)
    {
        var c = Start.CompareTo(other.Start);
        return c != 0 ? c : End.CompareTo(other.End);
    }
}

public enum AstErrorKind
{
    CaptureLimitExceeded,
    ClassEscapeInvalid,
    ClassRangeInvalid,
    ClassRangeLiteral,
    ClassUnclosed,
    DecimalEmpty,
    DecimalInvalid,
    EscapeHexEmpty,
    EscapeHexInvalid,
    EscapeHexInvalidDigit,
    EscapeUnexpectedEof,
    EscapeUnrecognized,
    FlagDanglingNegation,
    FlagDuplicate,
    FlagRepeatedNegation,
    FlagUnexpectedEof,
    FlagUnrecognized,
    GroupNameDuplicate,
    GroupNameEmpty,
    GroupNameInvalid,
    GroupNameUnexpectedEof,
    GroupUnclosed,
    GroupUnopened,
    NestLimitExceeded,
    RepetitionCountInvalid,
    RepetitionCountDecimalEmpty,
    RepetitionCountUnclosed,
    RepetitionMissing,
    SpecialWordBoundaryUnclosed,
    SpecialWordBoundaryUnrecognized,
    SpecialWordOrRepetitionUnexpectedEof,
    UnicodeClassInvalid,
    UnsupportedBackreference,
    UnsupportedLookAround,
}

public enum LiteralKind
{
    Verbatim,
    Meta,
    Superfluous,
    Octal,
    HexFixedX,
    HexFixedUnicodeShort,
    HexFixedUnicodeLong,
    HexBraceX,
    HexBraceUnicodeShort,
    HexBraceUnicodeLong,
    Special,
}

public enum HexLiteralKind
{
    X,
    UnicodeShort,
    UnicodeLong,
}

public sealed class AstLiteral(Span span, LiteralKind kind, uint c)
{
    public Span Span { get; set; } = span;
    public LiteralKind Kind { get; } = kind;
    public uint C { get; } = c;

    /// <summary>The byte value of a \xNN literal (HexFixed(X)) that fits in a byte, else null.</summary>
    public byte? Byte() => Kind == LiteralKind.HexFixedX && C <= 0xFF ? (byte)C : null;

    public AstLiteral WithSpan(Span s) => new(s, Kind, C);
}

public enum ClassPerlKind
{
    Digit,
    Space,
    Word,
}

public enum ClassAsciiKind
{
    Alnum,
    Alpha,
    Ascii,
    Blank,
    Cntrl,
    Digit,
    Graph,
    Lower,
    Print,
    Punct,
    Space,
    Upper,
    Word,
    Xdigit,
}

public enum ClassUnicodeOpKind
{
    Equal,
    Colon,
    NotEqual,
}

public enum ClassSetBinaryOpKind
{
    Intersection,
    Difference,
    SymmetricDifference,
}

public enum AssertionKind
{
    StartLine,
    EndLine,
    StartText,
    EndText,
    WordBoundary,
    NotWordBoundary,
    WordBoundaryStart,
    WordBoundaryEnd,
    WordBoundaryStartAngle,
    WordBoundaryEndAngle,
    WordBoundaryStartHalf,
    WordBoundaryEndHalf,
}

public enum RepetitionKind
{
    ZeroOrOne,
    ZeroOrMore,
    OneOrMore,
    RangeExactly,
    RangeAtLeast,
    RangeBounded,
}

public enum Flag
{
    CaseInsensitive,
    MultiLine,
    DotMatchesNewLine,
    SwapGreed,
    Unicode,
    CRLF,
    IgnoreWhitespace,
}

public sealed record FlagsItem(Span Span, bool IsNegation, Flag Flag);

public sealed class AstFlags
{
    public Span Span { get; set; }
    public List<FlagsItem> Items { get; } = [];

    public int? AddItem(FlagsItem item)
    {
        for (var i = 0; i < Items.Count; i++)
            if (Items[i].IsNegation == item.IsNegation && (item.IsNegation || Items[i].Flag == item.Flag)) return i;
        Items.Add(item);
        return null;
    }

    public bool? FlagState(Flag flag)
    {
        var negated = false;
        foreach (var x in Items)
        {
            if (x.IsNegation) negated = true;
            else if (x.Flag == flag) return !negated;
        }
        return null;
    }
}

public sealed class CaptureNameAst(Span span, string name, uint index)
{
    public Span Span { get; } = span;
    public string Name { get; } = name;
    public uint Index { get; } = index;
}

/// <summary>Rust <c>ast::Ast</c>.</summary>
public abstract class Ast
{
    public abstract Span Span { get; }

    public sealed class Empty(Span span) : Ast
    {
        public override Span Span { get; } = span;
    }

    public sealed class Flags(Span span, AstFlags flags) : Ast
    {
        public override Span Span { get; } = span;
        public AstFlags Value { get; } = flags;
    }

    public sealed class Literal(AstLiteral lit) : Ast
    {
        public override Span Span => Value.Span;
        public AstLiteral Value { get; } = lit;
    }

    public sealed class Dot(Span span) : Ast
    {
        public override Span Span { get; } = span;
    }

    public sealed class Assertion(Span span, AssertionKind kind) : Ast
    {
        public override Span Span { get; } = span;
        public AssertionKind Kind { get; } = kind;
    }

    public sealed class ClassUnicodeAst(AstClassUnicode cls) : Ast
    {
        public override Span Span => Value.Span;
        public AstClassUnicode Value { get; } = cls;
    }

    public sealed class ClassPerl(AstClassPerl cls) : Ast
    {
        public override Span Span => Value.Span;
        public AstClassPerl Value { get; } = cls;
    }

    public sealed class ClassBracketedAst(ClassBracketed cls) : Ast
    {
        public override Span Span => Value.Span;
        public ClassBracketed Value { get; } = cls;
    }

    public sealed class Repetition(Span span, Span opSpan, RepetitionKind kind, uint m, uint n, bool greedy, Ast ast) : Ast
    {
        public override Span Span { get; } = span;
        public Span OpSpan { get; } = opSpan;
        public RepetitionKind Kind { get; } = kind;
        /// <summary>Range bounds: Exactly(M), AtLeast(M), Bounded(M, N).</summary>
        public uint M { get; } = m;
        public uint N { get; } = n;
        public bool Greedy { get; } = greedy;
        public Ast Inner { get; } = ast;
    }

    public sealed class Group(Span span, GroupKind kind) : Ast
    {
        public override Span Span => SpanValue;
        public Span SpanValue { get; set; } = span;
        public GroupKind Kind { get; } = kind;
        public Ast Inner { get; set; } = new Empty(span);

        public AstFlags? FlagsValue => Kind.NonCapturing;
    }

    public sealed class Alternation(Span span, List<Ast> asts) : Ast
    {
        public override Span Span => SpanValue;
        public Span SpanValue { get; set; } = span;
        public List<Ast> Asts { get; } = asts;

        public Ast IntoAst() => Asts.Count switch
        {
            0 => new Empty(SpanValue),
            1 => Asts[0],
            _ => this,
        };
    }

    public sealed class Concat(Span span, List<Ast> asts) : Ast
    {
        public override Span Span => SpanValue;
        public Span SpanValue { get; set; } = span;
        public List<Ast> Asts { get; } = asts;

        public Ast IntoAst() => Asts.Count switch
        {
            0 => new Empty(SpanValue),
            1 => Asts[0],
            _ => this,
        };
    }
}

/// <summary>Rust <c>ast::GroupKind</c>: CaptureIndex / CaptureName / NonCapturing(flags).</summary>
public sealed class GroupKind
{
    public uint? CaptureIndex { get; init; }
    public CaptureNameAst? CaptureName { get; init; }
    public bool StartsWithP { get; init; }
    public AstFlags? NonCapturing { get; init; }
}

public sealed class AstClassPerl(Span span, ClassPerlKind kind, bool negated)
{
    public Span Span { get; set; } = span;
    public ClassPerlKind Kind { get; } = kind;
    public bool Negated { get; } = negated;
}

public sealed class AstClassAscii(Span span, ClassAsciiKind kind, bool negated)
{
    public Span Span { get; } = span;
    public ClassAsciiKind Kind { get; } = kind;
    public bool Negated { get; } = negated;
}

/// <summary>Rust <c>ast::ClassUnicode</c> (\pN, \p{Name}, \p{name=value}).</summary>
public sealed class AstClassUnicode(Span span, bool negated, uint? oneLetter, string? name, ClassUnicodeOpKind op, string? value)
{
    public Span Span { get; set; } = span;
    public bool Negated { get; } = negated;
    public uint? OneLetter { get; } = oneLetter;
    /// <summary>Named(name) when <see cref="Value"/> is null, else NamedValue { op, name, value }.</summary>
    public string? Name { get; } = name;
    public ClassUnicodeOpKind Op { get; } = op;
    public string? Value { get; } = value;

    public bool IsNegated() => Value is not null && Op == ClassUnicodeOpKind.NotEqual ? !Negated : Negated;
}

public sealed class ClassBracketed(Span span, bool negated, ClassSet kind)
{
    public Span Span { get; set; } = span;
    public bool Negated { get; } = negated;
    public ClassSet Kind { get; set; } = kind;
}

/// <summary>Rust <c>ast::ClassSet</c>: an item or a binary operation.</summary>
public abstract class ClassSet
{
    public abstract Span Span { get; }

    public sealed class Item(ClassSetItem item) : ClassSet
    {
        public ClassSetItem Value { get; } = item;
        public override Span Span => Value.Span;
    }

    public sealed class BinaryOp(Span span, ClassSetBinaryOpKind kind, ClassSet lhs, ClassSet rhs) : ClassSet
    {
        public override Span Span { get; } = span;
        public ClassSetBinaryOpKind Kind { get; } = kind;
        public ClassSet Lhs { get; } = lhs;
        public ClassSet Rhs { get; } = rhs;
    }
}

/// <summary>Rust <c>ast::ClassSetItem</c>.</summary>
public abstract class ClassSetItem
{
    public abstract Span Span { get; }

    public sealed class Empty(Span span) : ClassSetItem
    {
        public override Span Span { get; } = span;
    }

    public sealed class Literal(AstLiteral lit) : ClassSetItem
    {
        public AstLiteral Value { get; } = lit;
        public override Span Span => Value.Span;
    }

    public sealed class Range(Span span, AstLiteral start, AstLiteral end) : ClassSetItem
    {
        public override Span Span { get; } = span;
        public AstLiteral Start { get; } = start;
        public AstLiteral End { get; } = end;
        public bool IsValid() => Start.C <= End.C;
    }

    public sealed class Ascii(AstClassAscii cls) : ClassSetItem
    {
        public AstClassAscii Value { get; } = cls;
        public override Span Span => Value.Span;
    }

    public sealed class UnicodeItem(AstClassUnicode cls) : ClassSetItem
    {
        public AstClassUnicode Value { get; } = cls;
        public override Span Span => Value.Span;
    }

    public sealed class Perl(AstClassPerl cls) : ClassSetItem
    {
        public AstClassPerl Value { get; } = cls;
        public override Span Span => Value.Span;
    }

    public sealed class Bracketed(ClassBracketed cls) : ClassSetItem
    {
        public ClassBracketed Value { get; } = cls;
        public override Span Span => Value.Span;
    }

    public sealed class Union(Span span) : ClassSetItem
    {
        public Span SpanValue { get; set; } = span;
        public override Span Span => SpanValue;
        public List<ClassSetItem> Items { get; } = [];

        public void Push(ClassSetItem item)
        {
            if (Items.Count == 0) SpanValue = SpanValue with { Start = item.Span.Start };
            SpanValue = SpanValue with { End = item.Span.End };
            Items.Add(item);
        }

        public ClassSetItem IntoItem() => Items.Count switch
        {
            0 => new Empty(SpanValue),
            1 => Items[0],
            _ => this,
        };
    }
}
