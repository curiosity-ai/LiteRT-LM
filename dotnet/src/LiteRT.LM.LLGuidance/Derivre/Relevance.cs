// Port of derivre-0.3.13/src/relevance.rs (RelevanceCache: symbolic derivatives, language non-emptiness and
// prefix-containment checks) including the ExprSet::map traversal it uses (concat_nullable_check = true).

namespace LiteRT.LM.LLGuidance.Derivre;

/// <summary>
/// Cache for relevance (language non-emptiness) and containment checks. A symbolic derivative is a list of
/// (byteset condition, derivative) pairs: deriv(byte, R) = Ca | Cb ... when byte is in Sa and Sb.
/// </summary>
public sealed class RelevanceCache
{
    private Dictionary<ExprRef, bool> _relevanceCache = [];
    private Dictionary<(ExprRef, ExprRef), bool> _containmentCache = [];
    private Dictionary<ExprRef, (ExprRef, ExprRef)[]> _symDeriv = [];
    private ulong _maxFuel = ulong.MaxValue;
    private ulong _costLimit = ulong.MaxValue;

    public RelevanceCache Clone()
    {
        var r = (RelevanceCache)MemberwiseClone();
        r._relevanceCache = new Dictionary<ExprRef, bool>(_relevanceCache);
        r._containmentCache = new Dictionary<(ExprRef, ExprRef), bool>(_containmentCache);
        r._symDeriv = new Dictionary<ExprRef, (ExprRef, ExprRef)[]>(_symDeriv);
        return r;
    }

    public int NumBytes => _relevanceCache.Count * 3 * IntPtr.Size;

    private static List<(ExprRef, ExprRef)> SwapEach(List<(ExprRef, ExprRef)> v)
    {
        for (var i = 0; i < v.Count; i++) v[i] = (v[i].Item2, v[i].Item1);
        return v;
    }

    private static List<(ExprRef, ExprRef)> GroupByFirst(List<(ExprRef, ExprRef)> s, Func<List<ExprRef>, ExprRef> f)
    {
        var firstIdx = new Dictionary<ExprRef, int>();
        var dupl = false;
        foreach (var (a, _) in s)
        {
            if (firstIdx.ContainsKey(a)) dupl = true;
            else firstIdx[a] = firstIdx.Count;
        }
        if (!dupl) return s;

        firstIdx.Clear();
        var bySet = new List<(ExprRef A, List<ExprRef> Bs)>();
        foreach (var (a, b) in s)
        {
            if (firstIdx.TryGetValue(a, out var idx)) bySet[idx].Bs.Add(b);
            else
            {
                firstIdx[a] = bySet.Count;
                bySet.Add((a, [b]));
            }
        }
        var res = new List<(ExprRef, ExprRef)>(bySet.Count);
        foreach (var (a, bs) in bySet) res.Add(bs.Count == 1 ? (a, bs[0]) : (a, f(bs)));
        return res;
    }

    private static (ExprRef, ExprRef)[] Simplify(ExprSet exprs, List<(ExprRef, ExprRef)> s)
    {
        if (s.Count <= 1) return [.. s];
        if (s.Count == 2 && s[0].Item1 != s[1].Item1) return [.. s];
        exprs.Pay(s.Count);
        s = GroupByFirst(s, exprs.MkOr);
        SwapEach(s);
        s = GroupByFirst(s, args => exprs.MkByteSetOr(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(args)));
        SwapEach(s);
        return [.. s];
    }

    private static List<(ExprRef, ExprRef)> MakeDisjoint(ExprSet exprs, (ExprRef, ExprRef)[] inp)
    {
        // invariant: bytesets in res are all disjoint
        var res = new List<(ExprRef, ExprRef)>();
        foreach (var (a0, av) in inp)
        {
            var a = a0;
            var done = false;
            // only iterate over items from previous step; intersect each with the current item
            var len0 = res.Count;
            for (var idx = 0; idx < len0; idx++)
            {
                var (b, bv) = res[idx];
                // we've got lucky - direct match
                if (a == b)
                {
                    res[idx] = (a, exprs.MkOr([av, bv]));
                    done = true;
                    break;
                }
                var aAndB = exprs.MkByteSetAnd(a, b);
                if (aAndB == ExprRef.NO_MATCH) continue; // this item doesn't intersect with the current one
                // replace previous b with a&b -> av|ab
                res[idx] = (aAndB, exprs.MkOr([av, bv]));
                var bSubA = exprs.MkByteSetSub(b, a);
                // also add b-a -> bv (if non-empty)
                if (bSubA != ExprRef.NO_MATCH) res.Add((bSubA, bv));
                // a&b was already handled - remove from a
                a = exprs.MkByteSetSub(a, aAndB);
                if (a == ExprRef.NO_MATCH)
                {
                    done = true;
                    break;
                }
            }
            if (done) continue;
            if (a == ExprRef.NO_MATCH) throw new InvalidOperationException("make_disjoint");
            // store the left-overs
            res.Add((a, av));
        }
        return res;
    }

    private (ExprRef, ExprRef)[] Deriv(ExprSet exprs, ExprRef e0)
    {
        var cache = _symDeriv;
        if (cache.TryGetValue(e0, out var d0)) return d0;
        var todo = new List<ExprRef> { e0 };
        var mapped = new List<(ExprRef, ExprRef)[]>();
        while (todo.Count > 0)
        {
            var r = todo[^1];
            if (cache.ContainsKey(r))
            {
                todo.RemoveAt(todo.Count - 1);
                continue;
            }
            var e = exprs.Get(r);
            var isConcat = e.Tag == ExprTag.Concat;
            var isByteConcat = e.Tag == ExprTag.ByteConcat;
            var todoLen = todo.Count;
            mapped.Clear();
            if (!isByteConcat)
            {
                foreach (var a in e.ArgsAll)
                {
                    var brk = isConcat && !exprs.IsNullable(a);
                    if (cache.TryGetValue(a, out var v)) mapped.Add(v);
                    else todo.Add(a);
                    if (brk) break;
                }
            }
            if (todo.Count != todoLen) continue;
            todo.RemoveAt(todo.Count - 1);
            var res = Process(exprs, mapped, r);
            exprs.Pay(res.Length);
            cache[r] = res;
        }
        return cache[e0];
    }

    private static (ExprRef, ExprRef)[] Process(ExprSet exprs, List<(ExprRef, ExprRef)[]> deriv, ExprRef e)
    {
        var x = exprs.Get(e);
        switch (x.Tag)
        {
            case ExprTag.EmptyString:
            case ExprTag.NoMatch:
                return [];
            case ExprTag.Byte:
            case ExprTag.ByteSet:
                return [(e, ExprRef.EMPTY_STRING)];
            case ExprTag.ByteConcat:
            {
                var bytes = x.Bytes;
                var bb = bytes[1..].ToArray();
                var tail = x.Arg;
                var sel = exprs.MkByte(bytes[0]);
                var d = exprs.MkByteConcat(bb, tail);
                return [(sel, d)];
            }
            // just unwrap lookaheads
            case ExprTag.Lookahead:
                return Pop(deriv);
            case ExprTag.RemainderIs:
            {
                var divisor = x.Divisor;
                var remainder0 = x.Remainder;
                var scale0 = x.Scale;
                var fractionalPart = x.FractionalPart;
                var result = new List<(ExprRef, ExprRef)>();
                for (var i = 0; i < 10; i++)
                {
                    var b = exprs.MkByte(exprs.Digits[i]);
                    uint remainder, scale;
                    if (!fractionalPart)
                    {
                        remainder = unchecked(remainder0 * 10);
                        scale = scale0;
                    }
                    else
                    {
                        if (scale0 == 0)
                        {
                            // Dead code? (upstream)
                            result.Add((b, ExprRef.NO_MATCH));
                            continue;
                        }
                        remainder = remainder0;
                        scale = scale0 - 1;
                    }
                    var rr = exprs.MkRemainderIs(divisor,
                        unchecked(remainder + (uint)i * ExprSet.Pow10(scale)) % divisor, scale, fractionalPart);
                    result.Add((b, rr));
                }
                if (!fractionalPart && scale0 > 0)
                {
                    var b = exprs.MkByte(exprs.DigitDot);
                    var rr = exprs.MkRemainderIs(divisor, remainder0, scale0, true);
                    result.Add((b, rr));
                }
                return [.. result];
            }
            case ExprTag.And:
            {
                var acc = new List<(ExprRef, ExprRef)>(Pop(deriv));
                while (deriv.Count > 0)
                {
                    var other = Pop(deriv);
                    var newAcc = new List<(ExprRef, ExprRef)>();
                    foreach (var (b0, r0) in acc)
                    {
                        foreach (var (b1, r1) in other)
                        {
                            var b = exprs.MkByteSetAnd(b0, b1);
                            if (b != ExprRef.NO_MATCH)
                            {
                                var rr = exprs.MkAnd([r0, r1]);
                                if (rr != ExprRef.NO_MATCH) newAcc.Add((b, rr));
                            }
                        }
                    }
                    acc = newAcc;
                }
                return Simplify(exprs, acc);
            }
            case ExprTag.Or:
            {
                var all = new List<(ExprRef, ExprRef)>();
                foreach (var d in deriv) all.AddRange(d);
                deriv.Clear();
                return Simplify(exprs, all);
            }
            case ExprTag.Not:
            {
                var innerDeriv = MakeDisjoint(exprs, deriv[0]);
                var negatedDeriv = new List<(ExprRef, ExprRef)>(innerDeriv.Count + 1);
                foreach (var (b, r) in innerDeriv) negatedDeriv.Add((b, exprs.MkNot(r)));
                var conds = new ExprRef[deriv[0].Length];
                for (var i = 0; i < conds.Length; i++) conds[i] = deriv[0][i].Item1;
                var leftOver = exprs.MkByteSetNegOr(conds);
                if (leftOver != ExprRef.NO_MATCH) negatedDeriv.Add((leftOver, ExprRef.ANY_BYTE_STRING));
                return Simplify(exprs, negatedDeriv);
            }
            case ExprTag.Repeat:
            {
                var inner = x.Arg;
                var min = x.RepeatMin;
                var max = x.RepeatMax;
                max = max == uint.MaxValue ? uint.MaxValue : max == 0 ? 0 : max - 1;
                var tail = exprs.MkRepeat(inner, min == 0 ? 0 : min - 1, max);
                var tmp = new List<(ExprRef, ExprRef)>(deriv[0].Length);
                foreach (var (b, r) in deriv[0]) tmp.Add((b, exprs.MkConcat(r, tail)));
                return Simplify(exprs, tmp);
            }
            case ExprTag.Concat:
            {
                var aa = x.Args[0];
                var bb = x.Args[1];
                var orBranches = new List<(ExprRef, ExprRef)>();
                foreach (var (b, r) in deriv[0]) orBranches.Add((b, exprs.MkConcat(r, bb)));
                if (exprs.IsNullable(aa)) orBranches.AddRange(deriv[1]);
                return Simplify(exprs, orBranches);
            }
            default:
                throw new InvalidOperationException("unknown expression tag");
        }
    }

    private static (ExprRef, ExprRef)[] Pop(List<(ExprRef, ExprRef)[]> l)
    {
        var x = l[^1];
        l.RemoveAt(l.Count - 1);
        return x;
    }

    public bool IsNonEmpty(ExprSet exprs, ExprRef topExpr) => IsNonEmptyLimited(exprs, topExpr, ulong.MaxValue);

    private bool CheckContains(ExprSet exprs, ExprRef small, ExprRef big)
    {
        if (small == big) return true;
        var notBig = exprs.MkNot(big);
        var cont = exprs.MkAnd2(small, notBig);
        return !IsNonEmptyInner(exprs, cont);
    }

    private bool IsContainedInPrefixesRepeats(ExprSet exprs, ExprRef small, ExprRef main, ExprRef except)
    {
        var s = exprs.Get(small);
        var m = exprs.Get(main);
        if (s.Tag == ExprTag.Repeat && m.Tag == ExprTag.Repeat)
        {
            var smallCh = s.Arg;
            var smallHigh = s.RepeatMax;
            var mainCh = m.Arg;
            var mainHigh = m.RepeatMax;
            if (smallHigh <= mainHigh && 2 <= mainHigh)
            {
                foreach (var c in OrBranches(exprs, except))
                    if (!((SimpleMaxLength(exprs, c) ?? long.MaxValue) < mainHigh))
                        return false; // len, nonempty
                return CheckContains(exprs, smallCh, mainCh);
            }
        }
        return false; // no repeat
    }

    private bool IsContainedInPrefixesInner(ExprSet exprs, DerivCache deriv, ExprRef small, ExprRef big)
    {
        // rewind through any initial forced bytes
        for (var i = 0; i < 10; i++)
        {
            var nb = NextByteCache.NextByteSimple(exprs, small);
            if (nb.Kind != NextByte.KindT.ForcedByte) break;
            small = deriv.Derivative(exprs, small, nb.B0);
            big = deriv.Derivative(exprs, big, nb.B0);
        }

        // split big into main & ~except
        var (main, except) = AAndNotB(exprs, big) ?? (big, ExprRef.NO_MATCH);

        // if main is of the form X? Y transform it to Y
        {
            var me = exprs.Get(main);
            if (me.Tag == ExprTag.Concat)
            {
                var a = exprs.Get(me.Args[0]);
                if (a.Tag == ExprTag.Repeat && a.RepeatMin == 0 && a.RepeatMax == 1) main = me.Args[1];
            }
        }

        var se = exprs.Get(small);
        // small = [1-9][0-9]*
        if (se.Tag == ExprTag.Concat && exprs.GetTag(se.Args[1]) == ExprTag.Repeat)
        {
            var hd = se.Args[0];
            var small2 = se.Args[1];
            var leftOvers = new List<(ExprRef, uint)>();
            var stack = new List<ExprRef> { main };
            while (stack.Count > 0)
            {
                var mainX = stack[^1];
                stack.RemoveAt(stack.Count - 1);
                foreach (var mainB in OrBranches(exprs, mainX))
                {
                    var mb = exprs.Get(mainB);
                    // if we're in [0-9]* phase of number regex
                    if (mb.Tag == ExprTag.Repeat && mb.RepeatMax > 1)
                    {
                        // process it later
                        leftOvers.Add((mb.Arg, mb.RepeatMax));
                    }
                    else if (mb.Tag == ExprTag.Concat)
                    {
                        var hd2 = mb.Args[0];
                        var main2 = mb.Args[1];
                        if (hd == hd2)
                            // if we're in [1-9][0-9]* phase, skip the [1-9] and do check on the rest; note that
                            // 'except' matching is only done length-wise so this is conservative
                            return IsContainedInPrefixesRepeats(exprs, small2, main2, except);
                        stack.Add(hd2);
                    }
                }
            }

            foreach (var (mainCh, maxRep) in leftOvers)
            {
                if (CheckContains(exprs, hd, mainCh))
                {
                    var newRep = maxRep == uint.MaxValue ? maxRep : maxRep - 1;
                    var main2 = exprs.MkRepeat(mainCh, 0, newRep);
                    if (IsContainedInPrefixesRepeats(exprs, small2, main2, except)) return true;
                }
            }
            return false;
        }

        // if main is an alternative, pick the one which is repeat
        {
            var me = exprs.Get(main);
            if (me.Tag == ExprTag.Or)
            {
                foreach (var a in me.Args)
                    if (exprs.GetTag(a) == ExprTag.Repeat)
                    {
                        main = a;
                        break;
                    }
            }
        }

        // if (main, except) are of the form (main suffix, except suffix), then strip the suffix
        (main, except) = StripCommonSuffix(exprs, main, except);

        return IsContainedInPrefixesRepeats(exprs, small, main, except);
    }

    /// <summary>
    /// Check if <paramref name="small"/> is contained in the prefixes of <paramref name="big"/> with a limit on the
    /// number of steps. With <paramref name="cacheFailures"/>, a fuel error is cached as false.
    /// </summary>
    public bool IsContainedInPrefixes(ExprSet exprs, DerivCache deriv, ExprRef small, ExprRef big, ulong maxFuel,
        bool cacheFailures)
    {
        if (_containmentCache.TryGetValue((small, big), out var r)) return r;
        _maxFuel = maxFuel;
        _costLimit = SatAdd(exprs.Cost, maxFuel);
        try
        {
            r = IsContainedInPrefixesInner(exprs, deriv, small, big);
            _containmentCache[(small, big)] = r;
            return r;
        }
        catch (LLGuidanceException)
        {
            if (cacheFailures) _containmentCache[(small, big)] = false;
            throw;
        }
    }

    private static ulong SatAdd(ulong a, ulong b) => a > ulong.MaxValue - b ? ulong.MaxValue : a + b;

    public bool IsNonEmptyLimited(ExprSet exprs, ExprRef topExpr, ulong maxFuel)
    {
        _maxFuel = maxFuel;
        _costLimit = SatAdd(exprs.Cost, maxFuel);
        return IsNonEmptyInner(exprs, topExpr);
    }

    private sealed class StackFrame(ExprRef expr, List<ExprRef> children)
    {
        public readonly ExprRef Expr = expr;
        public int CurrIdx;
        public readonly List<ExprRef> Children = children;
    }

    private bool IsNonEmptyInner(ExprSet exprs, ExprRef topExpr)
    {
        if (exprs.IsPositive(topExpr)) return true;
        if (_relevanceCache.TryGetValue(topExpr, out var cached)) return cached;

        var top = exprs.Get(topExpr);
        switch (top.Tag)
        {
            case ExprTag.Concat:
            case ExprTag.ByteConcat:
            {
                var tmp = new List<OwnedConcatElement>();
                var numFilter = 0;
                var it = exprs.IterConcat(topExpr);
                while (it.MoveNext())
                {
                    var a = it.Current;
                    if (a.IsBytes) numFilter++;
                    else if (exprs.IsPositive(a.Expr)) numFilter++;
                    else tmp.Add(OwnedConcatElement.FromExpr(a.Expr));
                }
                if (numFilter > 0)
                {
                    var inner = exprs.MkConcatVecOwned(tmp);
                    return IsNonEmptyInner(exprs, inner);
                }
                break;
            }
            case ExprTag.And when top.Args.Length == 2:
            {
                var e0 = exprs.Get(top.Args[0]);
                var e1 = exprs.Get(top.Args[1]);
                if (e0.Tag == ExprTag.Repeat && e1.Tag == ExprTag.Repeat)
                {
                    var min2 = Math.Max(e0.RepeatMin, e1.RepeatMin);
                    var max2 = Math.Min(e0.RepeatMax, e1.RepeatMax);
                    if (min2 <= max2)
                    {
                        // ranges intersect
                        var e2 = exprs.MkAnd([e0.Arg, e1.Arg]);
                        bool ok;
                        try
                        {
                            ok = IsNonEmptyInner(exprs, e2);
                        }
                        catch (LLGuidanceException)
                        {
                            ok = false;
                        }
                        if (ok)
                        {
                            _relevanceCache[topExpr] = true;
                            return true;
                        }
                    }
                }
                break;
            }
        }

        // DFS:
        //   is_relevant(e): if positive(e) or C[e]: return it; for (_, c) in sym_deriv(e): if is_relevant(c): ...
        var visited = new HashSet<ExprRef>();
        var stack = new List<StackFrame> { new(topExpr, [topExpr]) }; // expr is not true actually, but doesn't matter
        while (stack.Count > 0)
        {
            var s = stack[^1];
            if (s.CurrIdx >= s.Children.Count)
            {
                stack.RemoveAt(stack.Count - 1);
                continue;
            }
            var currNode = s.Children[s.CurrIdx];
            s.CurrIdx++;
            if (visited.Contains(currNode)) continue;
            var hasStatus = _relevanceCache.TryGetValue(currNode, out var status);
            if (hasStatus && !status) continue;

            if ((hasStatus && status) || exprs.IsPositive(currNode))
            {
                for (var i = stack.Count - 1; i >= 0; i--) _relevanceCache[stack[i].Expr] = true;
                stack.Clear();
                return true;
            }

            var dr = Deriv(exprs, currNode);
            exprs.Pay(dr.Length);

            visited.Add(currNode);
            var children = new List<ExprRef>(dr.Length);
            foreach (var (_, c) in dr)
                if (!visited.Contains(c)) children.Add(c);
            var keys = new (uint W, uint Id)[children.Count];
            for (var i = 0; i < children.Count; i++) keys[i] = (exprs.GetWeight(children[i]), children[i].AsU32);
            var order = new int[children.Count];
            for (var i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(keys, order);
            var sortedChildren = new List<ExprRef>(children.Count);
            foreach (var i in order) sortedChildren.Add(children[i]);

            if (sortedChildren.Count != 0) stack.Add(new StackFrame(currNode, sortedChildren));

            if (exprs.Cost > _costLimit)
                throw new LLGuidanceException($"maximum relevance check fuel {_maxFuel} exceeded");
        }

        // we didn't find anything relevant, everything visited is not relevant
        foreach (var e in visited) _relevanceCache[e] = false;
        return false;
    }

    private static (ExprRef, ExprRef)? AAndNotB(ExprSet exprs, ExprRef e)
    {
        var x = exprs.Get(e);
        if (x.Tag != ExprTag.And || x.Args.Length != 2) return null;
        var a1 = x.Args[0];
        var a2 = x.Args[1];
        var e1 = exprs.Get(a1);
        if (e1.Tag == ExprTag.Not) return (a2, e1.Arg);
        var e2 = exprs.Get(a2);
        if (e2.Tag == ExprTag.Not) return (a1, e2.Arg);
        return null;
    }

    private static ExprRef[] OrBranches(ExprSet exprs, ExprRef e)
    {
        var x = exprs.Get(e);
        return x.Tag switch
        {
            ExprTag.Or => x.Args.ToArray(),
            ExprTag.NoMatch => [],
            _ => [e],
        };
    }

    private static long? SimpleMaxLength(ExprSet exprs, ExprRef e)
    {
        var x = exprs.Get(e);
        switch (x.Tag)
        {
            case ExprTag.ByteSet:
            case ExprTag.Byte:
                return 1;
            case ExprTag.EmptyString:
                return 0;
            case ExprTag.Or:
            {
                long mx = 0;
                foreach (var a in x.Args)
                {
                    var l = SimpleMaxLength(exprs, a);
                    if (l is null) return null;
                    mx = Math.Max(mx, l.Value);
                }
                return mx;
            }
            case ExprTag.Concat:
            case ExprTag.ByteConcat:
            {
                long sum = 0;
                var it = exprs.IterConcat(e);
                while (it.MoveNext())
                {
                    var a = it.Current;
                    if (a.IsBytes) sum += a.Bytes.Length;
                    else
                    {
                        var l = SimpleMaxLength(exprs, a.Expr);
                        if (l is null) return null;
                        sum += l.Value;
                    }
                }
                return sum;
            }
            default:
                return null;
        }
    }

    private static (ExprRef, ExprRef) StripCommonSuffix(ExprSet exprs, ExprRef a, ExprRef b)
    {
        var ea = exprs.Get(a);
        var eb = exprs.Get(b);
        if (ea.Tag == ExprTag.Concat && eb.Tag == ExprTag.Concat && ea.Args[1] == eb.Args[1]) return (ea.Args[0], eb.Args[0]);
        if (ea.Tag == ExprTag.Concat) return (ea.Args[0], b);
        return (a, b);
    }
}
