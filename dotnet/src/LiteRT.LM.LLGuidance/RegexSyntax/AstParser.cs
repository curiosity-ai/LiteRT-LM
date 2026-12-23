// Port of regex-syntax-0.8.9/src/ast/parse.rs (ParserBuilder, Parser, ParserI, NestLimiter).
//
// Port note: the pattern is decoded to Unicode scalar values once; positions keep Rust's UTF-8 byte offsets and
// 1-based line/column (in characters) so error spans and messages match upstream. Comments are not collected.

using System.Text;

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public sealed class AstParserBuilder
{
    public bool IgnoreWhitespaceValue { get; private set; }
    public uint NestLimitValue { get; private set; } = 250;
    public bool OctalValue { get; private set; }
    public bool EmptyMinRangeValue { get; private set; }

    public AstParser Build() => new(this);

    public AstParserBuilder NestLimit(uint limit)
    {
        NestLimitValue = limit;
        return this;
    }

    public AstParserBuilder Octal(bool yes)
    {
        OctalValue = yes;
        return this;
    }

    public AstParserBuilder IgnoreWhitespace(bool yes)
    {
        IgnoreWhitespaceValue = yes;
        return this;
    }

    public AstParserBuilder EmptyMinRange(bool yes)
    {
        EmptyMinRangeValue = yes;
        return this;
    }

    public AstParserBuilder Clone() => (AstParserBuilder)MemberwiseClone();
}

/// <summary>A regex parser producing an <see cref="Ast"/> (Rust <c>ast::parse::Parser</c>).</summary>
public sealed class AstParser
{
    private readonly uint _nestLimit;
    private readonly bool _octal;
    private readonly bool _emptyMinRange;
    private readonly bool _initialIgnoreWhitespace;

    // per-parse state
    private string _pattern = "";
    private uint[] _chars = [];
    private int[] _offsets = [0];
    private PState _pos;
    private uint _captureIndex;
    private bool _ignoreWhitespace;
    private readonly List<GroupState> _stackGroup = [];
    private readonly List<ClassState> _stackClass = [];
    private readonly List<CaptureNameAst> _captureNames = [];

    private record struct PState(int Ci, int Line, int Column);

    private abstract record GroupState
    {
        public sealed record Group(Ast.Concat Concat, Ast.Group GroupAst, bool IgnoreWhitespace) : GroupState;

        public sealed record Alternation(Ast.Alternation Alt) : GroupState;
    }

    private abstract record ClassState
    {
        public sealed record Open(ClassSetItem.Union Union, ClassBracketed Set) : ClassState;

        public sealed record Op(ClassSetBinaryOpKind Kind, ClassSet Lhs) : ClassState;
    }

    internal AstParser(AstParserBuilder b)
    {
        _nestLimit = b.NestLimitValue;
        _octal = b.OctalValue;
        _emptyMinRange = b.EmptyMinRangeValue;
        _initialIgnoreWhitespace = b.IgnoreWhitespaceValue;
        _ignoreWhitespace = _initialIgnoreWhitespace;
    }

    public AstParser() : this(new AstParserBuilder()) { }

    private void Reset(string pattern)
    {
        _pattern = pattern;
        var chars = new List<uint>(pattern.Length);
        var offs = new List<int>(pattern.Length + 1);
        var off = 0;
        foreach (var r in pattern.EnumerateRunes())
        {
            chars.Add((uint)r.Value);
            offs.Add(off);
            off += r.Utf8SequenceLength;
        }
        offs.Add(off);
        _chars = [.. chars];
        _offsets = [.. offs];
        _pos = new PState(0, 1, 1);
        _captureIndex = 0;
        _ignoreWhitespace = _initialIgnoreWhitespace;
        _stackGroup.Clear();
        _stackClass.Clear();
        _captureNames.Clear();
    }

    /// <summary>Parse the regular expression into an abstract syntax tree.</summary>
    public Ast Parse(string pattern)
    {
        Reset(pattern);
        var concat = new Ast.Concat(Span(), []);
        while (true)
        {
            BumpSpace();
            if (IsEof()) break;
            switch (Char())
            {
                case '(':
                    concat = PushGroup(concat);
                    break;
                case ')':
                    concat = PopGroup(concat);
                    break;
                case '|':
                    concat = PushAlternate(concat);
                    break;
                case '[':
                    concat.Asts.Add(new Ast.ClassBracketedAst(ParseSetClass()));
                    break;
                case '?':
                    concat = ParseUncountedRepetition(concat, RepetitionKind.ZeroOrOne);
                    break;
                case '*':
                    concat = ParseUncountedRepetition(concat, RepetitionKind.ZeroOrMore);
                    break;
                case '+':
                    concat = ParseUncountedRepetition(concat, RepetitionKind.OneOrMore);
                    break;
                case '{':
                    concat = ParseCountedRepetition(concat);
                    break;
                default:
                    concat.Asts.Add(ParsePrimitive().IntoAst());
                    break;
            }
        }
        var ast = PopGroupEnd(concat);
        new NestLimiter(this).Check(ast);
        return ast;
    }

    // ---- low-level cursor ----

    private RegexSyntaxException Error(Span span, AstErrorKind kind, Span? aux = null) =>
        RegexSyntaxException.Ast(kind, _pattern, span, aux, kind == AstErrorKind.NestLimitExceeded ? _nestLimit : 0);

    private Position ToPosition(PState p) => new(_offsets[p.Ci], p.Line, p.Column);

    private Position Pos() => ToPosition(_pos);

    private int Offset() => _offsets[_pos.Ci];

    private uint Char() => CharAt(_pos.Ci);

    private uint CharAt(int ci) =>
        ci < _chars.Length ? _chars[ci] : throw new InvalidOperationException($"expected char at offset {_offsets[ci]}");

    private bool Bump()
    {
        if (IsEof()) return false;
        var (ci, line, column) = _pos;
        if (Char() == '\n')
        {
            line++;
            column = 1;
        }
        else
        {
            column++;
        }
        ci++;
        _pos = new PState(ci, line, column);
        return ci < _chars.Length;
    }

    private bool BumpIf(string prefix)
    {
        var p = prefix.EnumerateRunes().Select(r => (uint)r.Value).ToArray();
        if (_pos.Ci + p.Length > _chars.Length) return false;
        for (var i = 0; i < p.Length; i++)
            if (_chars[_pos.Ci + i] != p[i]) return false;
        for (var i = 0; i < p.Length; i++) Bump();
        return true;
    }

    private bool IsLookaroundPrefix() => BumpIf("?=") || BumpIf("?!") || BumpIf("?<=") || BumpIf("?<!");

    private bool BumpAndBumpSpace()
    {
        if (!Bump()) return false;
        BumpSpace();
        return !IsEof();
    }

    private void BumpSpace()
    {
        if (!_ignoreWhitespace) return;
        while (!IsEof())
        {
            if (Unicode.IsWhitespace(Char()))
            {
                Bump();
            }
            else if (Char() == '#')
            {
                Bump();
                while (!IsEof())
                {
                    var c = Char();
                    Bump();
                    if (c == '\n') break;
                }
            }
            else
            {
                break;
            }
        }
    }

    private uint? Peek()
    {
        if (IsEof()) return null;
        var ci = _pos.Ci + 1;
        return ci < _chars.Length ? _chars[ci] : null;
    }

    private uint? PeekSpace()
    {
        if (!_ignoreWhitespace) return Peek();
        if (IsEof()) return null;
        var start = _pos.Ci + 1;
        var inComment = false;
        for (var i = start; i < _chars.Length; i++)
        {
            var c = _chars[i];
            if (Unicode.IsWhitespace(c)) continue;
            if (!inComment && c == '#') inComment = true;
            else if (inComment && c == '\n') inComment = false;
            else
            {
                start = i;
                return _chars[start];
            }
        }
        // Port note: when no non-space char follows, Rust's `start` stays at the char after the current one.
        return start < _chars.Length ? _chars[start] : null;
    }

    private bool IsEof() => _pos.Ci == _chars.Length;

    private Span Span() => RegexSyntax.Span.Splat(Pos());

    private Span SpanChar()
    {
        var next = new Position(_offsets[_pos.Ci + 1], _pos.Line, _pos.Column + 1);
        if (Char() == '\n') next = next with { Line = next.Line + 1, Column = 1 };
        return new Span(Pos(), next);
    }

    private uint NextCaptureIndex(Span span)
    {
        if (_captureIndex == uint.MaxValue) throw Error(span, AstErrorKind.CaptureLimitExceeded);
        _captureIndex++;
        return _captureIndex;
    }

    private void AddCaptureName(CaptureNameAst cap)
    {
        // binary search by name (ordinal, like Rust str ordering)
        int lo = 0, hi = _captureNames.Count - 1;
        while (lo <= hi)
        {
            var mid = (lo + hi) >>> 1;
            var c = string.CompareOrdinal(_captureNames[mid].Name, cap.Name);
            if (c == 0) throw Error(cap.Span, AstErrorKind.GroupNameDuplicate, _captureNames[mid].Span);
            if (c < 0) lo = mid + 1;
            else hi = mid - 1;
        }
        _captureNames.Insert(lo, cap);
    }

    // ---- group / alternation stack ----

    private Ast.Concat PushAlternate(Ast.Concat concat)
    {
        concat.SpanValue = concat.SpanValue with { End = Pos() };
        PushOrAddAlternation(concat);
        Bump();
        return new Ast.Concat(Span(), []);
    }

    private void PushOrAddAlternation(Ast.Concat concat)
    {
        if (_stackGroup.Count > 0 && _stackGroup[^1] is GroupState.Alternation alts)
        {
            alts.Alt.Asts.Add(concat.IntoAst());
            return;
        }
        _stackGroup.Add(new GroupState.Alternation(
            new Ast.Alternation(new Span(concat.SpanValue.Start, Pos()), [concat.IntoAst()])));
    }

    private Ast.Concat PushGroup(Ast.Concat concat)
    {
        var (setFlags, group) = ParseGroup();
        if (setFlags is not null)
        {
            var ignore = setFlags.Value.FlagState(Flag.IgnoreWhitespace);
            if (ignore is { } v) _ignoreWhitespace = v;
            concat.Asts.Add(setFlags);
            return concat;
        }
        var oldIgnoreWhitespace = _ignoreWhitespace;
        var newIgnoreWhitespace = group!.FlagsValue?.FlagState(Flag.IgnoreWhitespace) ?? oldIgnoreWhitespace;
        _stackGroup.Add(new GroupState.Group(concat, group, oldIgnoreWhitespace));
        _ignoreWhitespace = newIgnoreWhitespace;
        return new Ast.Concat(Span(), []);
    }

    private Ast.Concat PopGroup(Ast.Concat groupConcat)
    {
        Ast.Concat priorConcat;
        Ast.Group group;
        bool ignoreWhitespace;
        Ast.Alternation? alt = null;
        var top = Pop(_stackGroup);
        switch (top)
        {
            case GroupState.Group g:
                (priorConcat, group, ignoreWhitespace) = (g.Concat, g.GroupAst, g.IgnoreWhitespace);
                break;
            case GroupState.Alternation a:
                if (Pop(_stackGroup) is GroupState.Group g2)
                {
                    (priorConcat, group, ignoreWhitespace) = (g2.Concat, g2.GroupAst, g2.IgnoreWhitespace);
                    alt = a.Alt;
                }
                else
                {
                    throw Error(SpanChar(), AstErrorKind.GroupUnopened);
                }
                break;
            default:
                throw Error(SpanChar(), AstErrorKind.GroupUnopened);
        }
        _ignoreWhitespace = ignoreWhitespace;
        groupConcat.SpanValue = groupConcat.SpanValue with { End = Pos() };
        Bump();
        group.SpanValue = group.SpanValue with { End = Pos() };
        if (alt is not null)
        {
            alt.SpanValue = alt.SpanValue with { End = groupConcat.SpanValue.End };
            alt.Asts.Add(groupConcat.IntoAst());
            group.Inner = alt.IntoAst();
        }
        else
        {
            group.Inner = groupConcat.IntoAst();
        }
        priorConcat.Asts.Add(group);
        return priorConcat;
    }

    private Ast PopGroupEnd(Ast.Concat concat)
    {
        concat.SpanValue = concat.SpanValue with { End = Pos() };
        Ast ast;
        switch (Pop(_stackGroup))
        {
            case null:
                ast = concat.IntoAst();
                break;
            case GroupState.Alternation a:
                a.Alt.SpanValue = a.Alt.SpanValue with { End = Pos() };
                a.Alt.Asts.Add(concat.IntoAst());
                ast = a.Alt;
                break;
            case GroupState.Group g:
                throw Error(g.GroupAst.SpanValue, AstErrorKind.GroupUnclosed);
            default:
                throw new InvalidOperationException("unreachable");
        }
        switch (Pop(_stackGroup))
        {
            case null:
                return ast;
            case GroupState.Group g:
                throw Error(g.GroupAst.SpanValue, AstErrorKind.GroupUnclosed);
            default:
                throw new InvalidOperationException("unreachable");
        }
    }

    private static T? Pop<T>(List<T> stack) where T : class
    {
        if (stack.Count == 0) return null;
        var x = stack[^1];
        stack.RemoveAt(stack.Count - 1);
        return x;
    }

    // ---- character class stack ----

    private ClassSetItem.Union PushClassOpen(ClassSetItem.Union parentUnion)
    {
        var (nestedSet, nestedUnion) = ParseSetClassOpen();
        _stackClass.Add(new ClassState.Open(parentUnion, nestedSet));
        return nestedUnion;
    }

    private (ClassSetItem.Union? Union, ClassBracketed? Set) PopClass(ClassSetItem.Union nestedUnion)
    {
        var item = new ClassSet.Item(nestedUnion.IntoItem());
        var prevset = PopClassOp(item);
        switch (Pop(_stackClass))
        {
            case null:
                throw new InvalidOperationException("unexpected empty character class stack");
            case ClassState.Op:
                throw new InvalidOperationException("unexpected ClassState::Op");
            case ClassState.Open open:
                Bump();
                open.Set.Span = open.Set.Span with { End = Pos() };
                open.Set.Kind = prevset;
                if (_stackClass.Count == 0) return (null, open.Set);
                open.Union.Push(new ClassSetItem.Bracketed(open.Set));
                return (open.Union, null);
            default:
                throw new InvalidOperationException("unreachable");
        }
    }

    private RegexSyntaxException UnclosedClassError()
    {
        for (var i = _stackClass.Count - 1; i >= 0; i--)
            if (_stackClass[i] is ClassState.Open open)
                return Error(open.Set.Span, AstErrorKind.ClassUnclosed);
        throw new InvalidOperationException("no open character class found");
    }

    private ClassSetItem.Union PushClassOp(ClassSetBinaryOpKind nextKind, ClassSetItem.Union nextUnion)
    {
        var item = new ClassSet.Item(nextUnion.IntoItem());
        var newLhs = PopClassOp(item);
        _stackClass.Add(new ClassState.Op(nextKind, newLhs));
        return new ClassSetItem.Union(Span());
    }

    private ClassSet PopClassOp(ClassSet rhs)
    {
        var top = Pop(_stackClass);
        switch (top)
        {
            case ClassState.Op op:
                return new ClassSet.BinaryOp(new Span(op.Lhs.Span.Start, rhs.Span.End), op.Kind, op.Lhs, rhs);
            case ClassState.Open:
                _stackClass.Add(top);
                return rhs;
            default:
                throw new InvalidOperationException("unreachable");
        }
    }

    // ---- repetitions ----

    private Ast.Concat ParseUncountedRepetition(Ast.Concat concat, RepetitionKind kind)
    {
        var opStart = Pos();
        if (concat.Asts.Count == 0) throw Error(Span(), AstErrorKind.RepetitionMissing);
        var ast = concat.Asts[^1];
        concat.Asts.RemoveAt(concat.Asts.Count - 1);
        if (ast is Ast.Empty or Ast.Flags) throw Error(Span(), AstErrorKind.RepetitionMissing);
        var greedy = true;
        if (Bump() && Char() == '?')
        {
            greedy = false;
            Bump();
        }
        concat.Asts.Add(new Ast.Repetition(ast.Span.WithEnd(Pos()), new Span(opStart, Pos()), kind, 0, 0, greedy, ast));
        return concat;
    }

    private Ast.Concat ParseCountedRepetition(Ast.Concat concat)
    {
        var start = Pos();
        if (concat.Asts.Count == 0) throw Error(Span(), AstErrorKind.RepetitionMissing);
        var ast = concat.Asts[^1];
        concat.Asts.RemoveAt(concat.Asts.Count - 1);
        if (ast is Ast.Empty or Ast.Flags) throw Error(Span(), AstErrorKind.RepetitionMissing);
        if (!BumpAndBumpSpace()) throw Error(new Span(start, Pos()), AstErrorKind.RepetitionCountUnclosed);
        RegexSyntaxException? countStartErr = null;
        uint countStart = 0;
        try
        {
            countStart = ParseDecimal();
        }
        catch (RegexSyntaxException e)
        {
            countStartErr = Specialize(e, AstErrorKind.DecimalEmpty, AstErrorKind.RepetitionCountDecimalEmpty);
        }
        if (IsEof()) throw Error(new Span(start, Pos()), AstErrorKind.RepetitionCountUnclosed);
        RepetitionKind kind;
        uint m, n = 0;
        if (Char() == ',')
        {
            if (!BumpAndBumpSpace()) throw Error(new Span(start, Pos()), AstErrorKind.RepetitionCountUnclosed);
            if (Char() != '}')
            {
                if (countStartErr is not null)
                {
                    if (countStartErr.AstKind == AstErrorKind.RepetitionCountDecimalEmpty && _emptyMinRange)
                        countStart = 0;
                    else
                        throw countStartErr;
                }
                uint countEnd;
                try
                {
                    countEnd = ParseDecimal();
                }
                catch (RegexSyntaxException e)
                {
                    throw Specialize(e, AstErrorKind.DecimalEmpty, AstErrorKind.RepetitionCountDecimalEmpty);
                }
                kind = RepetitionKind.RangeBounded;
                m = countStart;
                n = countEnd;
            }
            else
            {
                if (countStartErr is not null) throw countStartErr;
                kind = RepetitionKind.RangeAtLeast;
                m = countStart;
            }
        }
        else
        {
            if (countStartErr is not null) throw countStartErr;
            kind = RepetitionKind.RangeExactly;
            m = countStart;
        }
        if (IsEof() || Char() != '}') throw Error(new Span(start, Pos()), AstErrorKind.RepetitionCountUnclosed);
        var greedy = true;
        if (BumpAndBumpSpace() && Char() == '?')
        {
            greedy = false;
            Bump();
        }
        var opSpan = new Span(start, Pos());
        if (kind == RepetitionKind.RangeBounded && m > n) throw Error(opSpan, AstErrorKind.RepetitionCountInvalid);
        concat.Asts.Add(new Ast.Repetition(ast.Span.WithEnd(Pos()), opSpan, kind, m, n, greedy, ast));
        return concat;
    }

    private RegexSyntaxException Specialize(RegexSyntaxException e, AstErrorKind from, AstErrorKind to) =>
        e.AstKind == from ? Error(e.Span, to) : e;

    // ---- groups and flags ----

    private (Ast.Flags? SetFlags, Ast.Group? Group) ParseGroup()
    {
        var openSpan = SpanChar();
        Bump();
        BumpSpace();
        if (IsLookaroundPrefix())
            throw Error(new Span(openSpan.Start, Span().End), AstErrorKind.UnsupportedLookAround);
        var innerSpan = Span();
        var startsWithP = true;
        var isNamed = BumpIf("?P<");
        if (!isNamed)
        {
            startsWithP = false;
            isNamed = BumpIf("?<");
        }
        if (isNamed)
        {
            var captureIndex = NextCaptureIndex(openSpan);
            var name = ParseCaptureName(captureIndex);
            return (null, new Ast.Group(openSpan, new GroupKind { CaptureName = name, StartsWithP = startsWithP }));
        }
        if (BumpIf("?"))
        {
            if (IsEof()) throw Error(openSpan, AstErrorKind.GroupUnclosed);
            var flags = ParseFlags();
            var charEnd = Char();
            Bump();
            if (charEnd == ')')
            {
                // We don't allow empty flags, e.g., `(?)`: that is a repetition operator missing its argument.
                if (flags.Items.Count == 0) throw Error(innerSpan, AstErrorKind.RepetitionMissing);
                return (new Ast.Flags(openSpan with { End = Pos() }, flags), null);
            }
            if (charEnd != ':') throw new InvalidOperationException("expected ':'");
            return (null, new Ast.Group(openSpan, new GroupKind { NonCapturing = flags }));
        }
        var idx = NextCaptureIndex(openSpan);
        return (null, new Ast.Group(openSpan, new GroupKind { CaptureIndex = idx }));
    }

    private CaptureNameAst ParseCaptureName(uint captureIndex)
    {
        if (IsEof()) throw Error(Span(), AstErrorKind.GroupNameUnexpectedEof);
        var start = _pos;
        while (true)
        {
            if (Char() == '>') break;
            if (!IsCaptureChar(Char(), _pos.Ci == start.Ci)) throw Error(SpanChar(), AstErrorKind.GroupNameInvalid);
            if (!Bump()) break;
        }
        var end = _pos;
        if (IsEof()) throw Error(Span(), AstErrorKind.GroupNameUnexpectedEof);
        Bump();
        var name = Substring(start.Ci, end.Ci);
        var startPos = ToPosition(start);
        if (name.Length == 0) throw Error(new Span(startPos, startPos), AstErrorKind.GroupNameEmpty);
        var capname = new CaptureNameAst(new Span(startPos, ToPosition(end)), name, captureIndex);
        AddCaptureName(capname);
        return capname;
    }

    private string Substring(int ciStart, int ciEnd)
    {
        var sb = new StringBuilder();
        for (var i = ciStart; i < ciEnd; i++) sb.Append(char.ConvertFromUtf32((int)_chars[i]));
        return sb.ToString();
    }

    private static bool IsCaptureChar(uint c, bool first) =>
        first
            ? c == '_' || Unicode.IsAlphabetic(c)
            : c == '_' || c == '.' || c == '[' || c == ']' || Unicode.IsAlphanumeric(c);

    private AstFlags ParseFlags()
    {
        var flags = new AstFlags { Span = Span() };
        Span? lastWasNegation = null;
        while (Char() != ':' && Char() != ')')
        {
            if (Char() == '-')
            {
                lastWasNegation = SpanChar();
                var item = new FlagsItem(SpanChar(), true, default);
                if (flags.AddItem(item) is { } i)
                    throw Error(SpanChar(), AstErrorKind.FlagRepeatedNegation, flags.Items[i].Span);
            }
            else
            {
                lastWasNegation = null;
                var item = new FlagsItem(SpanChar(), false, ParseFlag());
                if (flags.AddItem(item) is { } i)
                    throw Error(SpanChar(), AstErrorKind.FlagDuplicate, flags.Items[i].Span);
            }
            if (!Bump()) throw Error(Span(), AstErrorKind.FlagUnexpectedEof);
        }
        if (lastWasNegation is { } span) throw Error(span, AstErrorKind.FlagDanglingNegation);
        flags.Span = flags.Span with { End = Pos() };
        return flags;
    }

    private Flag ParseFlag() => Char() switch
    {
        'i' => Flag.CaseInsensitive,
        'm' => Flag.MultiLine,
        's' => Flag.DotMatchesNewLine,
        'U' => Flag.SwapGreed,
        'u' => Flag.Unicode,
        'R' => Flag.CRLF,
        'x' => Flag.IgnoreWhitespace,
        _ => throw Error(SpanChar(), AstErrorKind.FlagUnrecognized),
    };

    // ---- primitives and escapes ----

    private abstract record Primitive
    {
        public abstract Span Span { get; }

        public sealed record Lit(AstLiteral Value) : Primitive
        {
            public override Span Span => Value.Span;
        }

        public sealed record Assert(Span S, AssertionKind Kind) : Primitive
        {
            public override Span Span => S;
        }

        public sealed record DotP(Span S) : Primitive
        {
            public override Span Span => S;
        }

        public sealed record Perl(AstClassPerl Value) : Primitive
        {
            public override Span Span => Value.Span;
        }

        public sealed record Uni(AstClassUnicode Value) : Primitive
        {
            public override Span Span => Value.Span;
        }

        public Ast IntoAst() => this switch
        {
            Lit l => new Ast.Literal(l.Value),
            Assert a => new Ast.Assertion(a.S, a.Kind),
            DotP d => new Ast.Dot(d.S),
            Perl p => new Ast.ClassPerl(p.Value),
            Uni u => new Ast.ClassUnicodeAst(u.Value),
            _ => throw new InvalidOperationException(),
        };
    }

    private ClassSetItem IntoClassSetItem(Primitive p) => p switch
    {
        Primitive.Lit l => new ClassSetItem.Literal(l.Value),
        Primitive.Perl c => new ClassSetItem.Perl(c.Value),
        Primitive.Uni u => new ClassSetItem.UnicodeItem(u.Value),
        _ => throw Error(p.Span, AstErrorKind.ClassEscapeInvalid),
    };

    private AstLiteral IntoClassLiteral(Primitive p) =>
        p is Primitive.Lit l ? l.Value : throw Error(p.Span, AstErrorKind.ClassRangeLiteral);

    private Primitive ParsePrimitive()
    {
        switch (Char())
        {
            case '\\':
                return ParseEscape();
            case '.':
            {
                var ast = new Primitive.DotP(SpanChar());
                Bump();
                return ast;
            }
            case '^':
            {
                var ast = new Primitive.Assert(SpanChar(), AssertionKind.StartLine);
                Bump();
                return ast;
            }
            case '$':
            {
                var ast = new Primitive.Assert(SpanChar(), AssertionKind.EndLine);
                Bump();
                return ast;
            }
            default:
            {
                var ast = new Primitive.Lit(new AstLiteral(SpanChar(), LiteralKind.Verbatim, Char()));
                Bump();
                return ast;
            }
        }
    }

    private Primitive ParseEscape()
    {
        var start = Pos();
        if (!Bump()) throw Error(new Span(start, Pos()), AstErrorKind.EscapeUnexpectedEof);
        var c = Char();
        switch (c)
        {
            case >= '0' and <= '7':
            {
                if (!_octal) throw Error(new Span(start, SpanChar().End), AstErrorKind.UnsupportedBackreference);
                var lit = ParseOctal();
                return new Primitive.Lit(lit.WithSpan(lit.Span with { Start = start }));
            }
            case >= '8' and <= '9' when !_octal:
                throw Error(new Span(start, SpanChar().End), AstErrorKind.UnsupportedBackreference);
            case 'x' or 'u' or 'U':
            {
                var lit = ParseHex();
                return new Primitive.Lit(lit.WithSpan(lit.Span with { Start = start }));
            }
            case 'p' or 'P':
            {
                var cls = ParseUnicodeClass();
                cls.Span = cls.Span with { Start = start };
                return new Primitive.Uni(cls);
            }
            case 'd' or 's' or 'w' or 'D' or 'S' or 'W':
            {
                var cls = ParsePerlClass();
                cls.Span = cls.Span with { Start = start };
                return new Primitive.Perl(cls);
            }
        }

        // Handle all of the one letter sequences inline.
        Bump();
        var span = new Span(start, Pos());
        if (Parser.IsMetaCharacter(c)) return new Primitive.Lit(new AstLiteral(span, LiteralKind.Meta, c));
        if (Parser.IsEscapeableCharacter(c)) return new Primitive.Lit(new AstLiteral(span, LiteralKind.Superfluous, c));
        Primitive Special(uint ch) => new Primitive.Lit(new AstLiteral(span, LiteralKind.Special, ch));
        switch (c)
        {
            case 'a': return Special(0x07);
            case 'f': return Special(0x0C);
            case 't': return Special('\t');
            case 'n': return Special('\n');
            case 'r': return Special('\r');
            case 'v': return Special(0x0B);
            case 'A': return new Primitive.Assert(span, AssertionKind.StartText);
            case 'z': return new Primitive.Assert(span, AssertionKind.EndText);
            case 'b':
            {
                var kind = AssertionKind.WordBoundary;
                var wbSpan = span;
                // After a \b, we "try" to parse things like \b{start} for special word boundary assertions.
                if (!IsEof() && Char() == '{')
                {
                    if (MaybeParseSpecialWordBoundary(start) is { } k)
                    {
                        kind = k;
                        wbSpan = wbSpan with { End = Pos() };
                    }
                }
                return new Primitive.Assert(wbSpan, kind);
            }
            case 'B': return new Primitive.Assert(span, AssertionKind.NotWordBoundary);
            case '<': return new Primitive.Assert(span, AssertionKind.WordBoundaryStartAngle);
            case '>': return new Primitive.Assert(span, AssertionKind.WordBoundaryEndAngle);
            default: throw Error(span, AstErrorKind.EscapeUnrecognized);
        }
    }

    private AssertionKind? MaybeParseSpecialWordBoundary(Position wbStart)
    {
        static bool IsValidChar(uint c) => c is >= 'A' and <= 'Z' or >= 'a' and <= 'z' or '-';
        var start = _pos;
        if (!BumpAndBumpSpace())
            throw Error(new Span(wbStart, Pos()), AstErrorKind.SpecialWordOrRepetitionUnexpectedEof);
        var startContents = Pos();
        // If the first non-whitespace character isn't in [-A-Za-z], let the counted repetition parser deal with it.
        if (!IsValidChar(Char()))
        {
            _pos = start;
            return null;
        }
        var scratch = new StringBuilder();
        while (!IsEof() && IsValidChar(Char()))
        {
            scratch.Append((char)Char());
            BumpAndBumpSpace();
        }
        if (IsEof() || Char() != '}')
            throw Error(new Span(ToPosition(start), Pos()), AstErrorKind.SpecialWordBoundaryUnclosed);
        var end = Pos();
        Bump();
        return scratch.ToString() switch
        {
            "start" => AssertionKind.WordBoundaryStart,
            "end" => AssertionKind.WordBoundaryEnd,
            "start-half" => AssertionKind.WordBoundaryStartHalf,
            "end-half" => AssertionKind.WordBoundaryEndHalf,
            _ => throw Error(new Span(startContents, end), AstErrorKind.SpecialWordBoundaryUnrecognized),
        };
    }

    private AstLiteral ParseOctal()
    {
        var start = _pos;
        // Parse up to two more digits.
        while (Bump() && Char() >= '0' && Char() <= '7' && Offset() - _offsets[start.Ci] <= 2) { }
        var end = _pos;
        var octal = Substring(start.Ci, end.Ci);
        var codepoint = Convert.ToUInt32(octal, 8);
        return new AstLiteral(new Span(ToPosition(start), ToPosition(end)), LiteralKind.Octal, codepoint);
    }

    private AstLiteral ParseHex()
    {
        var hexKind = Char() switch
        {
            'x' => HexLiteralKind.X,
            'u' => HexLiteralKind.UnicodeShort,
            _ => HexLiteralKind.UnicodeLong,
        };
        if (!BumpAndBumpSpace()) throw Error(Span(), AstErrorKind.EscapeUnexpectedEof);
        return Char() == '{' ? ParseHexBrace(hexKind) : ParseHexDigits(hexKind);
    }

    private static bool IsHex(uint c) => c is >= '0' and <= '9' or >= 'a' and <= 'f' or >= 'A' and <= 'F';

    private static int Digits(HexLiteralKind k) => k switch
    {
        HexLiteralKind.X => 2,
        HexLiteralKind.UnicodeShort => 4,
        _ => 8,
    };

    private static uint? ToScalar(string hex)
    {
        if (!uint.TryParse(hex, System.Globalization.NumberStyles.AllowHexSpecifier, null, out var v)) return null;
        if (v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return null;
        return v;
    }

    private AstLiteral ParseHexDigits(HexLiteralKind kind)
    {
        var scratch = new StringBuilder();
        var start = Pos();
        for (var i = 0; i < Digits(kind); i++)
        {
            if (i > 0 && !BumpAndBumpSpace()) throw Error(Span(), AstErrorKind.EscapeUnexpectedEof);
            if (!IsHex(Char())) throw Error(SpanChar(), AstErrorKind.EscapeHexInvalidDigit);
            scratch.Append((char)Char());
        }
        // The final bump just moves the parser past the literal, which may be EOF.
        BumpAndBumpSpace();
        var end = Pos();
        var c = ToScalar(scratch.ToString()) ?? throw Error(new Span(start, end), AstErrorKind.EscapeHexInvalid);
        var lk = kind switch
        {
            HexLiteralKind.X => LiteralKind.HexFixedX,
            HexLiteralKind.UnicodeShort => LiteralKind.HexFixedUnicodeShort,
            _ => LiteralKind.HexFixedUnicodeLong,
        };
        return new AstLiteral(new Span(start, end), lk, c);
    }

    private AstLiteral ParseHexBrace(HexLiteralKind kind)
    {
        var scratch = new StringBuilder();
        var bracePos = Pos();
        var start = SpanChar().End;
        while (BumpAndBumpSpace() && Char() != '}')
        {
            if (!IsHex(Char())) throw Error(SpanChar(), AstErrorKind.EscapeHexInvalidDigit);
            scratch.Append((char)Char());
        }
        if (IsEof()) throw Error(new Span(bracePos, Pos()), AstErrorKind.EscapeUnexpectedEof);
        var end = Pos();
        var hex = scratch.ToString();
        BumpAndBumpSpace();
        if (hex.Length == 0) throw Error(new Span(bracePos, Pos()), AstErrorKind.EscapeHexEmpty);
        var c = ToScalar(hex) ?? throw Error(new Span(start, end), AstErrorKind.EscapeHexInvalid);
        var lk = kind switch
        {
            HexLiteralKind.X => LiteralKind.HexBraceX,
            HexLiteralKind.UnicodeShort => LiteralKind.HexBraceUnicodeShort,
            _ => LiteralKind.HexBraceUnicodeLong,
        };
        return new AstLiteral(new Span(start, Pos()), lk, c);
    }

    private uint ParseDecimal()
    {
        var scratch = new StringBuilder();
        while (!IsEof() && Unicode.IsWhitespace(Char())) Bump();
        var start = Pos();
        while (!IsEof() && Char() >= '0' && Char() <= '9')
        {
            scratch.Append((char)Char());
            BumpAndBumpSpace();
        }
        var span = new Span(start, Pos());
        while (!IsEof() && Unicode.IsWhitespace(Char())) BumpAndBumpSpace();
        var digits = scratch.ToString();
        if (digits.Length == 0) throw Error(span, AstErrorKind.DecimalEmpty);
        if (uint.TryParse(digits, System.Globalization.NumberStyles.None, null, out var n)) return n;
        throw Error(span, AstErrorKind.DecimalInvalid);
    }

    // ---- bracketed classes ----

    private ClassBracketed ParseSetClass()
    {
        var union = new ClassSetItem.Union(Span());
        while (true)
        {
            BumpSpace();
            if (IsEof()) throw UnclosedClassError();
            switch (Char())
            {
                case '[':
                    // If we've already parsed the opening bracket, attempt to treat this as the beginning of an
                    // ASCII class. If ASCII class parsing fails, the parser backs up to `[`.
                    if (_stackClass.Count != 0)
                    {
                        if (MaybeParseAsciiClass() is { } cls)
                        {
                            union.Push(new ClassSetItem.Ascii(cls));
                            continue;
                        }
                    }
                    union = PushClassOpen(union);
                    break;
                case ']':
                {
                    var (nested, set) = PopClass(union);
                    if (set is not null) return set;
                    union = nested!;
                    break;
                }
                case '&' when Peek() == '&':
                    BumpIf("&&");
                    union = PushClassOp(ClassSetBinaryOpKind.Intersection, union);
                    break;
                case '-' when Peek() == '-':
                    BumpIf("--");
                    union = PushClassOp(ClassSetBinaryOpKind.Difference, union);
                    break;
                case '~' when Peek() == '~':
                    BumpIf("~~");
                    union = PushClassOp(ClassSetBinaryOpKind.SymmetricDifference, union);
                    break;
                default:
                    union.Push(ParseSetClassRange());
                    break;
            }
        }
    }

    private ClassSetItem ParseSetClassRange()
    {
        var prim1 = ParseSetClassItem();
        BumpSpace();
        if (IsEof()) throw UnclosedClassError();
        // A `-` followed by `]` is a literal `-`; `--` is a difference operation.
        if (Char() != '-' || PeekSpace() == ']' || PeekSpace() == '-') return IntoClassSetItem(prim1);
        if (!BumpAndBumpSpace()) throw UnclosedClassError();
        var prim2 = ParseSetClassItem();
        var range = new ClassSetItem.Range(new Span(prim1.Span.Start, prim2.Span.End), IntoClassLiteral(prim1),
            IntoClassLiteral(prim2));
        if (!range.IsValid()) throw Error(range.Span, AstErrorKind.ClassRangeInvalid);
        return range;
    }

    private Primitive ParseSetClassItem()
    {
        if (Char() == '\\') return ParseEscape();
        var x = new Primitive.Lit(new AstLiteral(SpanChar(), LiteralKind.Verbatim, Char()));
        Bump();
        return x;
    }

    private (ClassBracketed Set, ClassSetItem.Union Union) ParseSetClassOpen()
    {
        var start = Pos();
        if (!BumpAndBumpSpace()) throw Error(new Span(start, Pos()), AstErrorKind.ClassUnclosed);
        bool negated;
        if (Char() != '^')
        {
            negated = false;
        }
        else
        {
            if (!BumpAndBumpSpace()) throw Error(new Span(start, Pos()), AstErrorKind.ClassUnclosed);
            negated = true;
        }
        // Accept any number of `-` as literal `-`.
        var union = new ClassSetItem.Union(Span());
        while (Char() == '-')
        {
            union.Push(new ClassSetItem.Literal(new AstLiteral(SpanChar(), LiteralKind.Verbatim, '-')));
            if (!BumpAndBumpSpace()) throw Error(new Span(start, start), AstErrorKind.ClassUnclosed);
        }
        // If `]` is the *first* char in a set, then interpret it as a literal `]`.
        if (union.Items.Count == 0 && Char() == ']')
        {
            union.Push(new ClassSetItem.Literal(new AstLiteral(SpanChar(), LiteralKind.Verbatim, ']')));
            if (!BumpAndBumpSpace()) throw Error(new Span(start, Pos()), AstErrorKind.ClassUnclosed);
        }
        var set = new ClassBracketed(new Span(start, Pos()), negated,
            new ClassSet.Item(new ClassSetItem.Union(new Span(union.SpanValue.Start, union.SpanValue.Start))));
        return (set, union);
    }

    private AstClassAscii? MaybeParseAsciiClass()
    {
        var start = _pos;
        var negated = false;
        if (!Bump() || Char() != ':')
        {
            _pos = start;
            return null;
        }
        if (!Bump())
        {
            _pos = start;
            return null;
        }
        if (Char() == '^')
        {
            negated = true;
            if (!Bump())
            {
                _pos = start;
                return null;
            }
        }
        var nameStart = _pos.Ci;
        while (Char() != ':' && Bump()) { }
        if (IsEof())
        {
            _pos = start;
            return null;
        }
        var name = Substring(nameStart, _pos.Ci);
        if (!BumpIf(":]"))
        {
            _pos = start;
            return null;
        }
        ClassAsciiKind? kind = name switch
        {
            "alnum" => ClassAsciiKind.Alnum,
            "alpha" => ClassAsciiKind.Alpha,
            "ascii" => ClassAsciiKind.Ascii,
            "blank" => ClassAsciiKind.Blank,
            "cntrl" => ClassAsciiKind.Cntrl,
            "digit" => ClassAsciiKind.Digit,
            "graph" => ClassAsciiKind.Graph,
            "lower" => ClassAsciiKind.Lower,
            "print" => ClassAsciiKind.Print,
            "punct" => ClassAsciiKind.Punct,
            "space" => ClassAsciiKind.Space,
            "upper" => ClassAsciiKind.Upper,
            "word" => ClassAsciiKind.Word,
            "xdigit" => ClassAsciiKind.Xdigit,
            _ => null,
        };
        if (kind is null)
        {
            _pos = start;
            return null;
        }
        return new AstClassAscii(new Span(ToPosition(start), Pos()), kind.Value, negated);
    }

    private AstClassUnicode ParseUnicodeClass()
    {
        var negated = Char() == 'P';
        if (!BumpAndBumpSpace()) throw Error(Span(), AstErrorKind.EscapeUnexpectedEof);
        Position start;
        if (Char() == '{')
        {
            start = SpanChar().End;
            var scratch = new StringBuilder();
            while (BumpAndBumpSpace() && Char() != '}') scratch.Append(char.ConvertFromUtf32((int)Char()));
            if (IsEof()) throw Error(Span(), AstErrorKind.EscapeUnexpectedEof);
            Bump();
            var name = scratch.ToString();
            int i;
            if ((i = name.IndexOf("!=", StringComparison.Ordinal)) >= 0)
                return new AstClassUnicode(new Span(start, Pos()), negated, null, name[..i], ClassUnicodeOpKind.NotEqual,
                    name[(i + 2)..]);
            if ((i = name.IndexOf(':')) >= 0)
                return new AstClassUnicode(new Span(start, Pos()), negated, null, name[..i], ClassUnicodeOpKind.Colon,
                    name[(i + 1)..]);
            if ((i = name.IndexOf('=')) >= 0)
                return new AstClassUnicode(new Span(start, Pos()), negated, null, name[..i], ClassUnicodeOpKind.Equal,
                    name[(i + 1)..]);
            return new AstClassUnicode(new Span(start, Pos()), negated, null, name, ClassUnicodeOpKind.Equal, null);
        }
        start = Pos();
        var c = Char();
        if (c == '\\') throw Error(SpanChar(), AstErrorKind.UnicodeClassInvalid);
        BumpAndBumpSpace();
        return new AstClassUnicode(new Span(start, Pos()), negated, c, null, ClassUnicodeOpKind.Equal, null);
    }

    private AstClassPerl ParsePerlClass()
    {
        var c = Char();
        var span = SpanChar();
        Bump();
        var (negated, kind) = c switch
        {
            'd' => (false, ClassPerlKind.Digit),
            'D' => (true, ClassPerlKind.Digit),
            's' => (false, ClassPerlKind.Space),
            'S' => (true, ClassPerlKind.Space),
            'w' => (false, ClassPerlKind.Word),
            'W' => (true, ClassPerlKind.Word),
            _ => throw new InvalidOperationException($"expected valid Perl class but got '{c}'"),
        };
        return new AstClassPerl(span, kind, negated);
    }

    /// <summary>Port of <c>NestLimiter</c>: checks the AST nesting depth (a visitor in upstream).</summary>
    private readonly struct NestLimiter(AstParser p)
    {
        public void Check(Ast ast) => Visit(ast, 0);

        private uint Increment(uint depth, Span span)
        {
            if (depth == uint.MaxValue) throw p.Error(span, AstErrorKind.NestLimitExceeded);
            var n = depth + 1;
            if (n > p._nestLimit) throw p.Error(span, AstErrorKind.NestLimitExceeded);
            return n;
        }

        private void Visit(Ast ast, uint depth)
        {
            switch (ast)
            {
                case Ast.ClassBracketedAst cb:
                {
                    var d = Increment(depth, cb.Span);
                    VisitClassSet(cb.Value.Kind, d);
                    break;
                }
                case Ast.Repetition r:
                    Visit(r.Inner, Increment(depth, r.Span));
                    break;
                case Ast.Group g:
                    Visit(g.Inner, Increment(depth, g.Span));
                    break;
                case Ast.Alternation a:
                {
                    var d = Increment(depth, a.Span);
                    foreach (var x in a.Asts) Visit(x, d);
                    break;
                }
                case Ast.Concat c:
                {
                    var d = Increment(depth, c.Span);
                    foreach (var x in c.Asts) Visit(x, d);
                    break;
                }
            }
        }

        private void VisitClassSet(ClassSet set, uint depth)
        {
            switch (set)
            {
                case ClassSet.Item item:
                    VisitClassSetItem(item.Value, depth);
                    break;
                case ClassSet.BinaryOp op:
                {
                    var d = Increment(depth, op.Span);
                    VisitClassSet(op.Lhs, d);
                    VisitClassSet(op.Rhs, d);
                    break;
                }
            }
        }

        private void VisitClassSetItem(ClassSetItem item, uint depth)
        {
            switch (item)
            {
                case ClassSetItem.Bracketed b:
                    VisitClassSet(b.Value.Kind, Increment(depth, b.Span));
                    break;
                case ClassSetItem.Union u:
                {
                    var d = Increment(depth, u.Span);
                    foreach (var x in u.Items) VisitClassSetItem(x, d);
                    break;
                }
            }
        }
    }
}
