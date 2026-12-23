// Port of regex-syntax-0.8.9/src/hir/translate.rs (TranslatorBuilder, Translator, Flags, ascii classes).
//
// Port note: upstream walks the AST with a heap-based visitor and an explicit HirFrame stack. The C# port
// translates recursively (the parser's nest limit bounds the depth) and keeps the same observable semantics:
// flags set by `(?flags)` persist until the end of the enclosing group (also across later alternation branches),
// adjacent literals are merged by Hir.Concat, and case folding / negation / UTF-8 checks happen at the same points.

namespace LiteRT.LM.LLGuidance.RegexSyntax;

public sealed class TranslatorBuilder
{
    internal bool Utf8Value = true;
    internal byte LineTerminatorValue = (byte)'\n';
    internal TranslatorFlags FlagsValue;

    public Translator Build() => new(this);

    public TranslatorBuilder Utf8(bool yes)
    {
        Utf8Value = yes;
        return this;
    }

    public TranslatorBuilder LineTerminator(byte b)
    {
        LineTerminatorValue = b;
        return this;
    }

    public TranslatorBuilder CaseInsensitive(bool yes)
    {
        FlagsValue.CaseInsensitive = yes ? true : null;
        return this;
    }

    public TranslatorBuilder MultiLine(bool yes)
    {
        FlagsValue.MultiLine = yes ? true : null;
        return this;
    }

    public TranslatorBuilder DotMatchesNewLine(bool yes)
    {
        FlagsValue.DotMatchesNewLine = yes ? true : null;
        return this;
    }

    public TranslatorBuilder Crlf(bool yes)
    {
        FlagsValue.Crlf = yes ? true : null;
        return this;
    }

    public TranslatorBuilder SwapGreed(bool yes)
    {
        FlagsValue.SwapGreed = yes ? true : null;
        return this;
    }

    public TranslatorBuilder Unicode(bool yes)
    {
        FlagsValue.Unicode = yes ? null : false;
        return this;
    }

    public TranslatorBuilder Clone() => (TranslatorBuilder)MemberwiseClone();
}

internal struct TranslatorFlags
{
    public bool? CaseInsensitive;
    public bool? MultiLine;
    public bool? DotMatchesNewLine;
    public bool? SwapGreed;
    public bool? Unicode;
    public bool? Crlf;

    public static TranslatorFlags FromAst(AstFlags ast)
    {
        var flags = new TranslatorFlags();
        var enable = true;
        foreach (var item in ast.Items)
        {
            if (item.IsNegation)
            {
                enable = false;
                continue;
            }
            switch (item.Flag)
            {
                case Flag.CaseInsensitive: flags.CaseInsensitive = enable; break;
                case Flag.MultiLine: flags.MultiLine = enable; break;
                case Flag.DotMatchesNewLine: flags.DotMatchesNewLine = enable; break;
                case Flag.SwapGreed: flags.SwapGreed = enable; break;
                case Flag.Unicode: flags.Unicode = enable; break;
                case Flag.CRLF: flags.Crlf = enable; break;
                case Flag.IgnoreWhitespace: break;
            }
        }
        return flags;
    }

    public void Merge(TranslatorFlags previous)
    {
        CaseInsensitive ??= previous.CaseInsensitive;
        MultiLine ??= previous.MultiLine;
        DotMatchesNewLine ??= previous.DotMatchesNewLine;
        SwapGreed ??= previous.SwapGreed;
        Unicode ??= previous.Unicode;
        Crlf ??= previous.Crlf;
    }

    public readonly bool IsCaseInsensitive => CaseInsensitive ?? false;
    public readonly bool IsMultiLine => MultiLine ?? false;
    public readonly bool IsDotMatchesNewLine => DotMatchesNewLine ?? false;
    public readonly bool IsSwapGreed => SwapGreed ?? false;
    public readonly bool IsUnicode => Unicode ?? true;
    public readonly bool IsCrlf => Crlf ?? false;
}

/// <summary>Translates an <see cref="Ast"/> into an <see cref="Hir"/> (Rust <c>hir::translate::Translator</c>).</summary>
public sealed class Translator
{
    private readonly TranslatorFlags _initialFlags;
    private readonly bool _utf8;
    private readonly byte _lineTerminator;
    private TranslatorFlags _flags;
    private string _pattern = "";

    internal Translator(TranslatorBuilder b)
    {
        _initialFlags = b.FlagsValue;
        _utf8 = b.Utf8Value;
        _lineTerminator = b.LineTerminatorValue;
    }

    public Translator() : this(new TranslatorBuilder()) { }

    public Hir Translate(string pattern, Ast ast)
    {
        _pattern = pattern;
        // Port note: upstream keeps the flags Cell across translations; they are restored at each group end and the
        // top level has no group, so a top-level `(?i)` would leak into the next translate() call. The C# port
        // resets to the builder flags for each translation (the Parser builds a fresh translator anyway).
        _flags = _initialFlags;
        return Visit(ast);
    }

    private RegexSyntaxException Error(Span span, HirErrorKind kind) => RegexSyntaxException.Hir(kind, _pattern, span);

    private TranslatorFlags SetFlags(AstFlags astFlags)
    {
        var oldFlags = _flags;
        var newFlags = TranslatorFlags.FromAst(astFlags);
        newFlags.Merge(oldFlags);
        _flags = newFlags;
        return oldFlags;
    }

    private Hir Visit(Ast ast)
    {
        switch (ast)
        {
            case Ast.Empty:
                return Hir.Empty();
            case Ast.Flags f:
                SetFlags(f.Value);
                return Hir.Empty();
            case Ast.Literal lit:
            {
                var (ch, b) = AstLiteralToScalar(lit.Value);
                if (b is { } bt) return Hir.Literal([bt]);
                if (CaseFoldChar(lit.Value.Span, ch) is { } folded) return folded;
                return Hir.Literal(Utf8Util.Encode(ch));
            }
            case Ast.Dot d:
                return HirDot(d.Span);
            case Ast.Assertion a:
                return HirAssertion(a);
            case Ast.ClassPerl p:
                return _flags.IsUnicode
                    ? Hir.FromClass(Class.FromUnicode(HirPerlUnicodeClass(p.Value)))
                    : Hir.FromClass(Class.FromBytes(HirPerlByteClass(p.Value)));
            case Ast.ClassUnicodeAst u:
                return Hir.FromClass(Class.FromUnicode(HirUnicodeClass(u.Value)));
            case Ast.ClassBracketedAst cb:
            {
                if (_flags.IsUnicode)
                {
                    var cls = ClassUnicode.Empty();
                    VisitClassSetUnicode(cb.Value.Kind, cls);
                    UnicodeFoldAndNegate(cb.Value.Span, cb.Value.Negated, cls);
                    return Hir.FromClass(Class.FromUnicode(cls));
                }
                else
                {
                    var cls = ClassBytes.Empty();
                    VisitClassSetBytes(cb.Value.Kind, cls);
                    BytesFoldAndNegate(cb.Value.Span, cb.Value.Negated, cls);
                    return Hir.FromClass(Class.FromBytes(cls));
                }
            }
            case Ast.Repetition r:
            {
                var expr = Visit(r.Inner);
                return HirRepetition(r, expr);
            }
            case Ast.Group g:
            {
                var oldFlags = g.FlagsValue is { } fl ? SetFlags(fl) : _flags;
                var expr = Visit(g.Inner);
                _flags = oldFlags;
                return HirCapture(g, expr);
            }
            case Ast.Concat c:
            {
                var exprs = new List<Hir>(c.Asts.Count);
                foreach (var x in c.Asts)
                {
                    var e = Visit(x);
                    if (e.Kind != HirKind.Empty) exprs.Add(e);
                }
                return Hir.Concat(exprs);
            }
            case Ast.Alternation alt:
            {
                var exprs = new List<Hir>(alt.Asts.Count);
                foreach (var x in alt.Asts) exprs.Add(Visit(x));
                return Hir.Alternation(exprs);
            }
            default:
                throw new InvalidOperationException("unknown AST node");
        }
    }

    // Visit a class set, unioning its items into `cls` (visit_class_set_item_* / visit_class_set_binary_op_*).
    private void VisitClassSetUnicode(ClassSet set, ClassUnicode cls)
    {
        switch (set)
        {
            case ClassSet.Item item:
                VisitClassSetItemUnicode(item.Value, cls);
                break;
            case ClassSet.BinaryOp op:
            {
                var lhs = ClassUnicode.Empty();
                VisitClassSetUnicode(op.Lhs, lhs);
                var rhs = ClassUnicode.Empty();
                VisitClassSetUnicode(op.Rhs, rhs);
                if (_flags.IsCaseInsensitive)
                {
                    rhs.TryCaseFoldSimple();
                    lhs.TryCaseFoldSimple();
                }
                switch (op.Kind)
                {
                    case ClassSetBinaryOpKind.Intersection: lhs.Intersect(rhs); break;
                    case ClassSetBinaryOpKind.Difference: lhs.Difference(rhs); break;
                    default: lhs.SymmetricDifference(rhs); break;
                }
                cls.Union(lhs);
                break;
            }
        }
    }

    private void VisitClassSetItemUnicode(ClassSetItem item, ClassUnicode cls)
    {
        switch (item)
        {
            case ClassSetItem.Empty:
                break;
            case ClassSetItem.Literal x:
                cls.Push(ClassUnicodeRange.New(x.Value.C, x.Value.C));
                break;
            case ClassSetItem.Range x:
                cls.Push(ClassUnicodeRange.New(x.Start.C, x.End.C));
                break;
            case ClassSetItem.Ascii x:
                cls.Union(HirAsciiUnicodeClass(x.Value));
                break;
            case ClassSetItem.UnicodeItem x:
                cls.Union(HirUnicodeClass(x.Value));
                break;
            case ClassSetItem.Perl x:
                cls.Union(HirPerlUnicodeClass(x.Value));
                break;
            case ClassSetItem.Bracketed x:
            {
                var cls1 = ClassUnicode.Empty();
                VisitClassSetUnicode(x.Value.Kind, cls1);
                UnicodeFoldAndNegate(x.Value.Span, x.Value.Negated, cls1);
                cls.Union(cls1);
                break;
            }
            case ClassSetItem.Union u:
                foreach (var i in u.Items) VisitClassSetItemUnicode(i, cls);
                break;
        }
    }

    private void VisitClassSetBytes(ClassSet set, ClassBytes cls)
    {
        switch (set)
        {
            case ClassSet.Item item:
                VisitClassSetItemBytes(item.Value, cls);
                break;
            case ClassSet.BinaryOp op:
            {
                var lhs = ClassBytes.Empty();
                VisitClassSetBytes(op.Lhs, lhs);
                var rhs = ClassBytes.Empty();
                VisitClassSetBytes(op.Rhs, rhs);
                if (_flags.IsCaseInsensitive)
                {
                    rhs.CaseFoldSimple();
                    lhs.CaseFoldSimple();
                }
                switch (op.Kind)
                {
                    case ClassSetBinaryOpKind.Intersection: lhs.Intersect(rhs); break;
                    case ClassSetBinaryOpKind.Difference: lhs.Difference(rhs); break;
                    default: lhs.SymmetricDifference(rhs); break;
                }
                cls.Union(lhs);
                break;
            }
        }
    }

    private void VisitClassSetItemBytes(ClassSetItem item, ClassBytes cls)
    {
        switch (item)
        {
            case ClassSetItem.Empty:
                break;
            case ClassSetItem.Literal x:
            {
                var b = ClassLiteralByte(x.Value);
                cls.Push(new ClassBytesRange(b, b));
                break;
            }
            case ClassSetItem.Range x:
            {
                var s = ClassLiteralByte(x.Start);
                var e = ClassLiteralByte(x.End);
                cls.Push(ClassBytesRange.New(s, e));
                break;
            }
            case ClassSetItem.Ascii x:
                cls.Union(HirAsciiByteClass(x.Value));
                break;
            case ClassSetItem.UnicodeItem x:
                // Upstream: hir_unicode_class errors with UnicodeNotAllowed when Unicode mode is off.
                HirUnicodeClass(x.Value);
                break;
            case ClassSetItem.Perl x:
                cls.Union(HirPerlByteClass(x.Value));
                break;
            case ClassSetItem.Bracketed x:
            {
                var cls1 = ClassBytes.Empty();
                VisitClassSetBytes(x.Value.Kind, cls1);
                BytesFoldAndNegate(x.Value.Span, x.Value.Negated, cls1);
                cls.Union(cls1);
                break;
            }
            case ClassSetItem.Union u:
                foreach (var i in u.Items) VisitClassSetItemBytes(i, cls);
                break;
        }
    }

    // Returns (char, null) or (_, byte) like upstream's Either<char, u8>.
    private (uint Ch, byte? Byte) AstLiteralToScalar(AstLiteral lit)
    {
        if (_flags.IsUnicode) return (lit.C, null);
        if (lit.Byte() is not { } b) return (lit.C, null);
        if (b <= 0x7F) return (b, null);
        if (_utf8) throw Error(lit.Span, HirErrorKind.InvalidUtf8);
        return (0, b);
    }

    private Hir? CaseFoldChar(Span span, uint c)
    {
        if (!_flags.IsCaseInsensitive) return null;
        if (_flags.IsUnicode)
        {
            // If case folding won't do anything, then don't bother trying.
            if (!new Unicode.SimpleCaseFolder().Overlaps(c, c)) return null;
            var cls = new ClassUnicode([ClassUnicodeRange.New(c, c)]);
            cls.TryCaseFoldSimple();
            return Hir.FromClass(Class.FromUnicode(cls));
        }
        if (c > 0x7F) return null;
        if (!(c is >= 'A' and <= 'Z' or >= 'a' and <= 'z')) return null;
        var bcls = new ClassBytes([new ClassBytesRange((byte)c, (byte)c)]);
        bcls.CaseFoldSimple();
        return Hir.FromClass(Class.FromBytes(bcls));
    }

    private Hir HirDot(Span span)
    {
        var flags = _flags;
        var lineterm = _lineTerminator;
        if (_utf8 && (!flags.IsUnicode || lineterm > 0x7F)) throw Error(span, HirErrorKind.InvalidUtf8);
        if (flags.IsDotMatchesNewLine) return Hir.Dot(flags.IsUnicode ? DotKind.AnyChar : DotKind.AnyByte);
        if (flags.IsUnicode)
        {
            if (flags.IsCrlf) return Hir.Dot(DotKind.AnyCharExceptCRLF);
            if (lineterm > 0x7F) throw Error(span, HirErrorKind.InvalidLineTerminator);
            return Hir.Dot(DotKind.AnyCharExcept, lineterm);
        }
        return flags.IsCrlf ? Hir.Dot(DotKind.AnyByteExceptCRLF) : Hir.Dot(DotKind.AnyByteExcept, lineterm);
    }

    private Hir HirAssertion(Ast.Assertion asst)
    {
        var unicode = _flags.IsUnicode;
        var multiLine = _flags.IsMultiLine;
        var crlf = _flags.IsCrlf;
        var look = asst.Kind switch
        {
            AssertionKind.StartLine => multiLine ? (crlf ? Look.StartCRLF : Look.StartLF) : Look.Start,
            AssertionKind.EndLine => multiLine ? (crlf ? Look.EndCRLF : Look.EndLF) : Look.End,
            AssertionKind.StartText => Look.Start,
            AssertionKind.EndText => Look.End,
            AssertionKind.WordBoundary => unicode ? Look.WordUnicode : Look.WordAscii,
            AssertionKind.NotWordBoundary => unicode ? Look.WordUnicodeNegate : Look.WordAsciiNegate,
            AssertionKind.WordBoundaryStart or AssertionKind.WordBoundaryStartAngle =>
                unicode ? Look.WordStartUnicode : Look.WordStartAscii,
            AssertionKind.WordBoundaryEnd or AssertionKind.WordBoundaryEndAngle =>
                unicode ? Look.WordEndUnicode : Look.WordEndAscii,
            AssertionKind.WordBoundaryStartHalf => unicode ? Look.WordStartHalfUnicode : Look.WordStartHalfAscii,
            _ => unicode ? Look.WordEndHalfUnicode : Look.WordEndHalfAscii,
        };
        return Hir.FromLook(look);
    }

    private static Hir HirCapture(Ast.Group group, Hir expr)
    {
        if (group.Kind.CaptureIndex is { } index) return Hir.Capture(index, null, expr);
        if (group.Kind.CaptureName is { } name) return Hir.Capture(name.Index, name.Name, expr);
        return expr;
    }

    private Hir HirRepetition(Ast.Repetition rep, Hir expr)
    {
        var (min, max) = rep.Kind switch
        {
            RepetitionKind.ZeroOrOne => (0u, (uint?)1),
            RepetitionKind.ZeroOrMore => (0u, null),
            RepetitionKind.OneOrMore => (1u, null),
            RepetitionKind.RangeExactly => (rep.M, rep.M),
            RepetitionKind.RangeAtLeast => (rep.M, null),
            _ => (rep.M, (uint?)rep.N),
        };
        var greedy = _flags.IsSwapGreed ? !rep.Greedy : rep.Greedy;
        return Hir.Repetition(min, max, greedy, expr);
    }

    private ClassUnicode HirUnicodeClass(AstClassUnicode astClass)
    {
        if (!_flags.IsUnicode) throw Error(astClass.Span, HirErrorKind.UnicodeNotAllowed);
        Unicode.ClassQuery query = astClass.OneLetter is { } one
            ? new Unicode.ClassQuery.OneLetter(one)
            : astClass.Value is null
                ? new Unicode.ClassQuery.Binary(astClass.Name!)
                : new Unicode.ClassQuery.ByValue(astClass.Name!, astClass.Value);
        var cls = ConvertUnicodeClassError(astClass.Span, () => Unicode.Class(query));
        // Port note: regex-syntax 0.8.9 negates by `ast_class.negated` only, so \p{name!=value} is NOT negated
        // (later releases, e.g. 0.8.12, negate via ClassUnicode::is_negated). Upstream pins 0.8.9; the llguidance wheel agrees.
        UnicodeFoldAndNegate(astClass.Span, astClass.Negated, cls);
        return cls;
    }

    private ClassUnicode HirAsciiUnicodeClass(AstClassAscii ast)
    {
        var cls = new ClassUnicode(AsciiClass(ast.Kind).Select(r => ClassUnicodeRange.New(r.Item1, r.Item2)));
        UnicodeFoldAndNegate(ast.Span, ast.Negated, cls);
        return cls;
    }

    private ClassBytes HirAsciiByteClass(AstClassAscii ast)
    {
        var cls = new ClassBytes(AsciiClass(ast.Kind).Select(r => ClassBytesRange.New(r.Item1, r.Item2)));
        BytesFoldAndNegate(ast.Span, ast.Negated, cls);
        return cls;
    }

    private ClassUnicode HirPerlUnicodeClass(AstClassPerl astClass)
    {
        var cls = ConvertUnicodeClassError(astClass.Span, () => astClass.Kind switch
        {
            ClassPerlKind.Digit => Unicode.PerlDigit(),
            ClassPerlKind.Space => Unicode.PerlSpace(),
            _ => Unicode.PerlWord(),
        });
        if (astClass.Negated) cls.Negate();
        return cls;
    }

    private ClassBytes HirPerlByteClass(AstClassPerl astClass)
    {
        var cls = HirAsciiClassBytes(astClass.Kind switch
        {
            ClassPerlKind.Digit => ClassAsciiKind.Digit,
            ClassPerlKind.Space => ClassAsciiKind.Space,
            _ => ClassAsciiKind.Word,
        });
        if (astClass.Negated) cls.Negate();
        if (_utf8 && !cls.IsAscii()) throw Error(astClass.Span, HirErrorKind.InvalidUtf8);
        return cls;
    }

    private ClassUnicode ConvertUnicodeClassError(Span span, Func<ClassUnicode> f)
    {
        try
        {
            return f();
        }
        catch (Unicode.UnicodeException e)
        {
            throw Error(span, e.Error switch
            {
                Unicode.Error.PropertyNotFound => HirErrorKind.UnicodePropertyNotFound,
                Unicode.Error.PropertyValueNotFound => HirErrorKind.UnicodePropertyValueNotFound,
                _ => HirErrorKind.UnicodePerlClassNotFound,
            });
        }
    }

    private void UnicodeFoldAndNegate(Span span, bool negated, ClassUnicode cls)
    {
        if (_flags.IsCaseInsensitive) cls.TryCaseFoldSimple();
        if (negated) cls.Negate();
    }

    private void BytesFoldAndNegate(Span span, bool negated, ClassBytes cls)
    {
        if (_flags.IsCaseInsensitive) cls.CaseFoldSimple();
        if (negated) cls.Negate();
        if (_utf8 && !cls.IsAscii()) throw Error(span, HirErrorKind.InvalidUtf8);
    }

    private byte ClassLiteralByte(AstLiteral ast)
    {
        var (ch, b) = AstLiteralToScalar(ast);
        if (b is { } bt) return bt;
        if (ch <= 0x7F) return (byte)ch;
        throw Error(ast.Span, HirErrorKind.UnicodeNotAllowed);
    }

    private static ClassBytes HirAsciiClassBytes(ClassAsciiKind kind) =>
        new(AsciiClass(kind).Select(r => ClassBytesRange.New(r.Item1, r.Item2)));

    internal static (byte, byte)[] AsciiClass(ClassAsciiKind kind) => kind switch
    {
        ClassAsciiKind.Alnum => [((byte)'0', (byte)'9'), ((byte)'A', (byte)'Z'), ((byte)'a', (byte)'z')],
        ClassAsciiKind.Alpha => [((byte)'A', (byte)'Z'), ((byte)'a', (byte)'z')],
        ClassAsciiKind.Ascii => [(0x00, 0x7F)],
        ClassAsciiKind.Blank => [((byte)'\t', (byte)'\t'), ((byte)' ', (byte)' ')],
        ClassAsciiKind.Cntrl => [(0x00, 0x1F), (0x7F, 0x7F)],
        ClassAsciiKind.Digit => [((byte)'0', (byte)'9')],
        ClassAsciiKind.Graph => [((byte)'!', (byte)'~')],
        ClassAsciiKind.Lower => [((byte)'a', (byte)'z')],
        ClassAsciiKind.Print => [((byte)' ', (byte)'~')],
        ClassAsciiKind.Punct => [((byte)'!', (byte)'/'), ((byte)':', (byte)'@'), ((byte)'[', (byte)'`'), ((byte)'{', (byte)'~')],
        ClassAsciiKind.Space => [((byte)'\t', (byte)'\t'), ((byte)'\n', (byte)'\n'), (0x0B, 0x0B), (0x0C, 0x0C), ((byte)'\r', (byte)'\r'), ((byte)' ', (byte)' ')],
        ClassAsciiKind.Upper => [((byte)'A', (byte)'Z')],
        ClassAsciiKind.Word => [((byte)'0', (byte)'9'), ((byte)'A', (byte)'Z'), ((byte)'_', (byte)'_'), ((byte)'a', (byte)'z')],
        _ => [((byte)'0', (byte)'9'), ((byte)'A', (byte)'F'), ((byte)'a', (byte)'f')],
    };
}
