// Port of derivre-0.3.13/src/syntax.rs (regex-syntax HIR -> ExprSet: handle_unicode_ranges, mk_from_ast,
// parse_expr).
//
// Port note: upstream walks the HIR with an explicit stack (children pushed in order, so they are processed last
// to first). The C# port recurses, visiting children in the same reverse order so expressions are created (and
// hash-consed ids assigned) in the same order.

using System.Text;
using LiteRT.LM.LLGuidance.RegexSyntax;

namespace LiteRT.LM.LLGuidance.Derivre;

public sealed partial class ExprSet
{
    private sealed class UTrieNode(bool isByte, byte b, uint[]? byteSet)
    {
        public readonly bool IsByte = isByte;
        public readonly byte B = b;
        public readonly uint[]? Set = byteSet;
        public bool IsMatch;
        public readonly List<UTrieNode> Children = [];

        public UTrieNode ChildAt(bool isByte, byte b, uint[]? set)
        {
            foreach (var child in Children)
            {
                if (child.IsByte != isByte) continue;
                if (isByte ? child.B == b : child.Set.AsSpan().SequenceEqual(set)) return child;
            }
            var n = new UTrieNode(isByte, b, set);
            Children.Add(n);
            return n;
        }

        public ExprRef BuildTail(ExprSet set)
        {
            var children = new List<ExprRef>();
            foreach (var child in Children) children.Add(child.Build(set));
            if (IsMatch) children.Add(ExprRef.EMPTY_STRING);
            return children.Count == 1 ? children[0] : set.MkOr(children);
        }

        public ExprRef Build(ExprSet set)
        {
            var tail = BuildTail(set);
            var head = IsByte ? set.MkByte(B) : set.MkByteSet(Set!);
            return set.MkConcat(head, tail);
        }
    }

    private ExprRef HandleUnicodeRanges(ClassUnicode u)
    {
        var root = new UTrieNode(true, 0, null);
        var ranges = u.Ranges;
        var keySb = new StringBuilder();
        foreach (var r in ranges) keySb.Append(r.Start).Append('-').Append(r.End).Append(',');
        var key = keySb.ToString();
        if (UnicodeCache.TryGetValue(key, out var cached)) return cached;

        foreach (var range in ranges)
        {
            var seqs = new Utf8Sequences(range.Start, range.End);
            while (seqs.Next() is { } seq)
            {
                var nodePtr = root;
                for (var i = 0; i < seq.Len; i++)
                {
                    var s = seq[i];
                    nodePtr = s.Start == s.End
                        ? nodePtr.ChildAt(true, s.Start, null)
                        : nodePtr.ChildAt(false, 0, BytesetFromRange(s.Start, s.End));
                }
                nodePtr.IsMatch = true;
            }
        }

        var opt = Optimize;
        Optimize = false;
        var res = root.BuildTail(this);
        Optimize = opt;

        if (!AnyUnicode.IsValid && ranges.Count == 1 && ranges[0].Start == 0 && ranges[0].End == 0x10FFFF)
            AnyUnicode = res;

        if (!AnyUnicodeNonNl.IsValid && ranges.Count == 2 && ranges[0].Start == 0 && ranges[0].End == '\n' - 1 &&
            ranges[1].Start == '\n' + 1 && ranges[1].End == 0x10FFFF)
            AnyUnicodeNonNl = res;

        UnicodeCache[key] = res;
        return res;
    }

    private ExprRef MkAnyUnicodeStar()
    {
        if (AnyUnicodeStar.IsValid) return AnyUnicodeStar;
        var all = ClassUnicode.Empty();
        all.Negate();
        var anyUnicode = HandleUnicodeRanges(all);
        if (anyUnicode != AnyUnicode) throw new InvalidOperationException("any_unicode mismatch");
        AnyUnicodeStar = MkRepeat(anyUnicode, 0, uint.MaxValue);
        return AnyUnicodeStar;
    }

    private (ExprRef R, bool AnchoredStart, bool AnchoredEnd) MkFromAstNode(Hir ast, bool atStartIn, bool atEndIn,
        bool startAnchoredIn, bool endAnchoredIn, bool forSearch)
    {
        var subs = ast.Subs;
        var n = subs.Count;
        var args = new ExprRef[n];
        var anchored = new (bool, bool)[n];
        if (n > 0)
        {
            var isConcat = ast.Kind == HirKind.Concat;
            var derivesStart = ast.Kind is HirKind.Alternation or HirKind.Capture;
            var atStart = (derivesStart || isConcat) && atStartIn;
            var atEnd = (derivesStart || isConcat) && atEndIn;
            var startAnchored = startAnchoredIn;
            var endAnchored = endAnchoredIn;
            int? firstNonStart = null;
            for (var i = 0; i < n; i++)
                if (!(subs[i].Kind == HirKind.Look && subs[i].LookValue == Look.Start))
                {
                    firstNonStart = i;
                    break;
                }
            int? lastNonEnd = null;
            for (var i = n - 1; i >= 0; i--)
                if (!(subs[i].Kind == HirKind.Look && subs[i].LookValue == Look.End))
                {
                    lastNonEnd = i;
                    break;
                }
            // children are popped from the stack last-first
            for (var idx = n - 1; idx >= 0; idx--)
            {
                var cAtStart = (!isConcat || firstNonStart is not { } f1 || idx <= f1) && atStart;
                var cAtEnd = (!isConcat || lastNonEnd is not { } l1 || idx >= l1) && atEnd;
                var cStartAnchored = atStart && (startAnchored ||
                                                 (isConcat && idx > 0 && (firstNonStart is not { } f2 || idx <= f2)));
                var cEndAnchored = atEnd && (endAnchored ||
                                             (isConcat && idx + 1 < n && (lastNonEnd is not { } l2 || idx >= l2)));
                var (r, a1, a2) = MkFromAstNode(subs[idx], cAtStart, cAtEnd, cStartAnchored, cEndAnchored, forSearch);
                args[idx] = r;
                if (forSearch) anchored[idx] = (a1, a2);
            }
        }

        var anchoredStart = startAnchoredIn;
        var anchoredEnd = endAnchoredIn;
        ExprRef res;
        switch (ast.Kind)
        {
            case HirKind.Empty:
                res = ExprRef.EMPTY_STRING;
                break;
            case HirKind.Literal:
                res = MkByteLiteral(ast.LiteralBytes);
                break;
            case HirKind.Class when ast.ClassValue!.Bytes is { } bytes:
            {
                var bs = Byteset256();
                foreach (var r in bytes.Ranges)
                    for (int idx = r.Start; idx <= r.End; idx++) BytesetSet(bs, idx);
                res = MkByteSet(bs);
                break;
            }
            case HirKind.Class:
                res = HandleUnicodeRanges(ast.ClassValue!.Unicode!);
                break;
            // ignore ^ and $ anchors:
            case HirKind.Look when ast.LookValue == Look.Start && atStartIn:
                anchoredStart = true;
                res = ExprRef.EMPTY_STRING;
                break;
            case HirKind.Look when ast.LookValue == Look.End && atEndIn:
                anchoredEnd = true;
                res = ExprRef.EMPTY_STRING;
                break;
            case HirKind.Look:
                throw new LLGuidanceException($"lookarounds not supported yet; {ast.LookValue}");
            case HirKind.Repetition:
                // ignoring greedy flag
                res = MkRepeat(args[0], ast.RepMin, ast.RepMax ?? uint.MaxValue);
                break;
            case HirKind.Capture:
                if (forSearch) (anchoredStart, anchoredEnd) = anchored[0];
                // use (?P<stop>R) as syntax for lookahead
                res = ast.CaptureName == "stop" ? MkLookahead(args[0], 0) : args[0];
                break;
            case HirKind.Concat:
                if (forSearch)
                {
                    anchoredStart = anchored[0].Item1;
                    anchoredEnd = anchored[n - 1].Item2;
                }
                res = MkConcatVec(args);
                break;
            default: // Alternation
            {
                if (forSearch && (atStartIn || atEndIn))
                {
                    var allStart = true;
                    var allEnd = true;
                    var someStart = false;
                    var someEnd = false;
                    foreach (var (st, en) in anchored)
                    {
                        allStart &= st;
                        allEnd &= en;
                        someStart |= st;
                        someEnd |= en;
                    }
                    if (someStart || someEnd)
                    {
                        anchoredStart = someStart;
                        anchoredEnd = someEnd;
                        if (!allStart || !allEnd)
                        {
                            var dotStar = MkAnyUnicodeStar();
                            for (var i = 0; i < n; i++)
                            {
                                var (st, en) = anchored[i];
                                var needsSt = !st && anchoredStart;
                                var needsEn = !en && anchoredEnd;
                                if (needsEn) args[i] = MkConcat(args[i], dotStar);
                                if (needsSt) args[i] = MkConcat(dotStar, args[i]);
                            }
                        }
                    }
                }
                res = MkOr([.. args]);
                break;
            }
        }
        return (res, anchoredStart, anchoredEnd);
    }

    private ExprRef MkFromAst(Hir ast, bool forSearch)
    {
        var (r, anchoredStart, anchoredEnd) = MkFromAstNode(ast, true, true, false, false, forSearch);
        if (forSearch)
        {
            var dotStar = MkAnyUnicodeStar();
            if (!anchoredEnd) r = MkConcat(r, dotStar);
            if (!anchoredStart) r = MkConcat(dotStar, r);
        }
        return r;
    }

    /// <summary>Parses <paramref name="rx"/> with <paramref name="parser"/> and builds the expression.</summary>
    public ExprRef ParseExpr(RegexSyntax.Parser parser, string rx, bool forSearch)
    {
        var hir = parser.Parse(rx);
        try
        {
            return MkFromAst(hir, forSearch);
        }
        catch (LLGuidanceException e) when (e is not RegexSyntaxException)
        {
            var err = new StringBuilder();
            err.Append(e.Message).Append(" in regex ");
            RegexBuilder.WriteRegex(err, rx);
            throw new LLGuidanceException(err.ToString(), e);
        }
    }
}
