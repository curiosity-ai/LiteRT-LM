// Port of llguidance-1.9.1/src/lark/compiler.rs (Lark AST -> GrammarBuilder).

using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.Json;

namespace LiteRT.LM.LLGuidance.Lark;

public static class LarkCompiler
{
    /// <summary>Compile a Lark grammar into the builder (Rust <c>lark_to_llguidance</c>).</summary>
    public static GrammarResult LarkToLLGuidance(GrammarBuilder builder, string lark)
    {
        var parsed = LarkParser.ParseLark(lark);
        var n = Math.Min(System.Text.Encoding.UTF8.GetByteCount(lark) / 8, 1_000_000);
        builder.Regex.Spec.RegexBuilder.Reserve(n);
        return CompileLark(builder, parsed);
    }

    internal static GrammarResult CompileLark(GrammarBuilder builder, ParsedLark parsed) => new Compiler(builder, parsed).Execute();

    /// <summary>Options accepted by Lark's %llguidance directive (ignore_once is Lark-specific).</summary>
    private sealed class LarkLLGuidanceOptions
    {
        public LLGuidanceOptions General = new();
        public bool IgnoreOnce;

        public static LarkLLGuidanceOptions FromJson(JsonNode? node)
        {
            if (node is not JsonObject o) throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(node)}, expected struct LarkLLGuidanceOptions");
            var r = new LarkLLGuidanceOptions();
            foreach (var (k, v) in o)
            {
                switch (k)
                {
                    case "no_forcing": r.General.NoForcing = Bool(v); break;
                    case "allow_invalid_utf8": r.General.AllowInvalidUtf8 = Bool(v); break;
                    case "allow_initial_skip": r.General.AllowInitialSkip = Bool(v); break;
                    case "ignore_once": r.IgnoreOnce = Bool(v); break;
                }
            }
            return r;
        }

        private static bool Bool(JsonNode? v) =>
            JsonUtil.AsBool(v) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(v)}, expected a boolean");
    }

    private sealed class LGrammar
    {
        public Dictionary<string, Rule> Rules = [];
        public Dictionary<string, TokenDef> Tokens = [];
        public List<Expansions> Ignore = [];
        public JsonNode? LlguidanceOptions = new JsonObject();

        private void AddTokenDef(Location loc, string localName, string regex)
        {
            if (Tokens.ContainsKey(localName)) throw new LLGuidanceException($"duplicate token (in import): {RustFmt.DebugStr(localName)}");
            var t = new TokenDef
            {
                Name = localName,
                Expansions = new Expansions(loc,
                [
                    new Alias
                    {
                        Conjuncts = [new Expansion([new Expr { Atom = new Atom.ValueAtom(new Value.LiteralRegex(regex, "")) }])],
                        ParamCond = ParamCond.True,
                    },
                ]),
            };
            Tokens[t.Name] = t;
        }

        private void DoStatement(Location loc, Statement statement)
        {
            switch (statement)
            {
                case Statement.Ignore ig:
                    Ignore.Add(ig.Expansions);
                    break;
                case Statement.Import imp:
                {
                    var regex = Common.LookupCommonRegex(imp.Path);
                    var localName = imp.Alias ?? imp.Path.Split('.')[^1];
                    AddTokenDef(loc, localName, regex);
                    break;
                }
                case Statement.MultiImport mi:
                    foreach (var n in mi.Names)
                    {
                        var qname = $"{mi.Path}.{n}";
                        var regex = Common.LookupCommonRegex(qname);
                        AddTokenDef(loc, n, regex);
                    }
                    break;
                case Statement.LLGuidance lg:
                    // merge-in at the JSON level
                    LlguidanceOptions = JsonMerge.Merge(LlguidanceOptions, lg.Value);
                    // but also check if it's valid format and all the right types
                    try
                    {
                        LarkLLGuidanceOptions.FromJson(lg.Value);
                    }
                    catch (LLGuidanceException e)
                    {
                        throw new LLGuidanceException($"failed to parse %llguidance declaration: {e.Message}");
                    }
                    break;
                case Statement.OverrideRule:
                    throw new LLGuidanceException("override statement not supported yet");
                case Statement.Declare:
                    throw new LLGuidanceException("declare statement not supported yet");
            }
        }

        public void ProcessItem(Item item)
        {
            switch (item)
            {
                case Item.RuleItem ri:
                {
                    var rule = ri.Rule;
                    if (rule.Params != null) throw new LLGuidanceException("params not supported yet");
                    if (rule.Priority != null) throw new LLGuidanceException("priority not supported yet");
                    if (Rules.ContainsKey(rule.Name)) throw new LLGuidanceException($"duplicate rule: {RustFmt.DebugStr(rule.Name)}");
                    Rules[rule.Name] = rule;
                    break;
                }
                case Item.TokenItem ti:
                {
                    var tokenDef = ti.Token;
                    if (tokenDef.Params != null) throw new LLGuidanceException("params not supported yet");
                    if (tokenDef.Priority != null) throw new LLGuidanceException("priority not supported yet");
                    if (Tokens.ContainsKey(tokenDef.Name)) throw new LLGuidanceException($"duplicate token: {RustFmt.DebugStr(tokenDef.Name)}");
                    Tokens[tokenDef.Name] = tokenDef;
                    break;
                }
                case Item.StatementItem si:
                    DoStatement(si.Location, si.Statement);
                    break;
            }
        }
    }

    private sealed class Compiler(GrammarBuilder builder, ParsedLark parsed)
    {
        private GrammarBuilder _builder = builder;
        private readonly ParsedLark _parsed = parsed;
        private LGrammar _grammar = new();
        private readonly Dictionary<string, NodeRef> _nodeIds = [];
        private readonly Dictionary<string, ExprRef> _regexIds = [];
        private readonly Dictionary<string, bool> _inProgress = [];
        private readonly List<(NodeRef, Location, object)> _pendingGrammars = [];

        private ExprRef DoToken(string name)
        {
            if (_regexIds.TryGetValue(name, out var id0)) return id0;
            if (_inProgress.ContainsKey(name)) throw new LLGuidanceException($"circular reference in token {RustFmt.DebugStr(name)} definition");
            _inProgress[name] = false;
            if (!_grammar.Tokens.Remove(name, out var token)) throw new LLGuidanceException($"unknown name: {RustFmt.DebugStr(name)}");
            var id = DoTokenExpansions(token.Expansions);
            _regexIds[name] = id;
            _inProgress.Remove(name);
            return id;
        }

        private ExprRef MkRegex(string info, string rx)
        {
            try
            {
                return _builder.Regex.Regex(rx);
            }
            catch (LLGuidanceException e)
            {
                throw new LLGuidanceException($"invalid regex {RustFmt.DebugStr(rx)} (in {info}): {e.Message}");
            }
        }

        private ExprRef DoTokenAtom(Atom atom)
        {
            _builder.CheckLimits();
            switch (atom)
            {
                case Atom.Group g:
                    return DoTokenExpansions(g.Expansions);
                case Atom.Maybe m:
                    return _builder.Regex.Optional(DoTokenExpansions(m.Expansions));
                case Atom.Not n:
                    return _builder.Regex.Not(DoTokenAtom(n.Inner));
                case Atom.ValueAtom va:
                    switch (va.Value)
                    {
                        case Value.LiteralRange lr:
                        {
                            var ar = lr.A.EnumerateRunes().ToList();
                            var br = lr.B.EnumerateRunes().ToList();
                            if (ar.Count != 1) throw new LLGuidanceException("range start must be a single character");
                            if (br.Count != 1) throw new LLGuidanceException("range end must be a single character");
                            var a = ar[0];
                            var b = br[0];
                            if (a.Value <= b.Value)
                                return MkRegex("range", $"[{RegexSyntax.Parser.Escape(a.ToString())}-{RegexSyntax.Parser.Escape(b.ToString())}]");
                            throw new LLGuidanceException($"invalid range order: {RustFmt.DebugChar((uint)a.Value)}..{RustFmt.DebugChar((uint)b.Value)}");
                        }
                        case Value.Name nm:
                            return DoToken(nm.N);
                        case Value.LiteralString ls:
                            return ls.Flags.Contains('i')
                                ? MkRegex("string with i-flag", $"(?i){RegexSyntax.Parser.Escape(ls.S)}")
                                : _builder.Regex.Literal(ls.S);
                        case Value.LiteralRegex lrx:
                        {
                            if (lrx.Flags.Contains('l')) throw new LLGuidanceException("l-flag is not supported in regexes");
                            var rx = lrx.Flags.Length == 0 ? lrx.Rx : $"(?{lrx.Flags}){lrx.Rx}";
                            return MkRegex("regex", rx);
                        }
                        case Value.RegexExtValue re:
                            return CompileLarkRegex(_builder, re.R);
                        case Value.SpecialToken st:
                            throw new LLGuidanceException($"special tokens (like {RustFmt.DebugStr(st.Token)}) cannot be used in terminals");
                        case Value.Json:
                            throw new LLGuidanceException("%json literals cannot be used in terminals");
                        case Value.GrammarRef gr:
                            throw new LLGuidanceException($"grammar references (like {RustFmt.DebugStr(gr.Ref)}) cannot be used in terminals");
                        case Value.NestedLark:
                            throw new LLGuidanceException("nested %lark { ... } cannot be used in terminals");
                        case Value.NameParam:
                            throw new LLGuidanceException("name::param cannot be used in terminals");
                        default:
                            throw new LLGuidanceException("template usage not supported yet");
                    }
            }
            throw new InvalidOperationException("unreachable");
        }

        private ExprRef DoTokenExpr(Expr expr)
        {
            var atom = DoTokenAtom(expr.Atom);
            if (expr.Range is { } range)
            {
                if (expr.Op != null) throw new LLGuidanceException("ranges not supported with operators");
                if (!(range.Item1 >= 0)) throw new LLGuidanceException($"range start must be >= 0, got ({range.Item1}, {range.Item2})");
                if (!(range.Item2 >= range.Item1)) throw new LLGuidanceException($"range end must be >= start, got ({range.Item1}, {range.Item2})");
                return _builder.Regex.Repeat(atom, (uint)range.Item1, range.Item2 == int.MaxValue ? null : (uint)range.Item2);
            }
            return expr.Op switch
            {
                "*" => _builder.Regex.ZeroOrMore(atom),
                "+" => _builder.Regex.OneOrMore(atom),
                "?" => _builder.Regex.Optional(atom),
                null => atom,
                _ => throw new LLGuidanceException($"unsupported operator: {RustFmt.DebugStr(expr.Op)}"),
            };
        }

        private ExprRef DoTokenExpansions(Expansions expansions)
        {
            _builder.CheckLimits();
            var options = new List<ExprRef>();
            try
            {
                foreach (var alias in expansions.Aliases)
                {
                    if (!alias.ParamCond.IsTrue) throw new LLGuidanceException("'%if' is not supported in terminals");
                    var args = new List<ExprRef>();
                    foreach (var exp in alias.Conjuncts)
                    {
                        var args2 = new List<ExprRef>();
                        foreach (var e in exp.Exprs) args2.Add(DoTokenExpr(e));
                        args.Add(_builder.Regex.Concat(args2));
                    }
                    options.Add(_builder.Regex.And(args));
                }
            }
            catch (LLGuidanceException e)
            {
                throw expansions.Loc.Augment(e.Message);
            }
            return _builder.Regex.Select(options);
        }

        private NodeRef LiftRegex(ExprRef rxId) => _builder.Lexeme(rxId);

        private NodeRef DoNested(Location loc, Value v, float? temperature, NodeProps props)
        {
            object inner = v switch
            {
                Value.NestedLark nl => nl.Items,
                Value.Json j => new JsonBox(j.V),
                _ => throw new LLGuidanceException($"expected %lark or %json, got {v}"),
            };
            var name = $"%nested---{_builder.NumNodes}";
            var gg = _builder.GenGrammar(new GenGrammarOptions(new GrammarId(name), temperature), props);
            _pendingGrammars.Add((gg, loc, inner));
            return gg;
        }

        private sealed class JsonBox(JsonNode? v)
        {
            public JsonNode? V { get; } = v;
        }

        private NodeRef DoAtom(Location loc, Atom expr)
        {
            switch (expr)
            {
                case Atom.Group g:
                    return DoExpansions(g.Expansions);
                case Atom.Maybe m:
                    return _builder.Optional(DoExpansions(m.Expansions));
                case Atom.Not:
                    // treat as token
                    return LiftRegex(DoTokenAtom(expr));
                case Atom.ValueAtom va:
                {
                    var value = va.Value;
                    switch (value)
                    {
                        case Value.Name n:
                            if (IsRule(n.N)) return DoRule(n.N, null);
                            break; // OK -> treat as token
                        case Value.NameParam np:
                            return DoRule(np.N, np.Param);
                        case Value.SpecialToken st:
                            return DoSpecialToken(st.Token);
                        case Value.GrammarRef gr:
                            return GenGrammar(gr.Ref, null, new NodeProps());
                        case Value.NestedLark or Value.Json:
                            return DoNested(loc, value, null, new NodeProps());
                        // special case "" literal, so it doesn't pollute grammar with epsilon regex
                        case Value.LiteralString { S.Length: 0 }:
                            return _builder.Empty();
                        case Value.RegexExtValue or Value.LiteralRange or Value.LiteralString or Value.LiteralRegex:
                            break; // treat as token
                        case Value.TemplateUsage:
                            throw new LLGuidanceException("template usage not supported yet");
                    }
                    return LiftRegex(DoTokenAtom(new Atom.ValueAtom(value)));
                }
            }
            throw new InvalidOperationException("unreachable");
        }

        private NodeRef DoSpecialToken(string s)
        {
            if (s.StartsWith("<[", StringComparison.Ordinal) && s.EndsWith("]>", StringComparison.Ordinal))
            {
                s = s[2..^2];
                var negate = s.StartsWith('^');
                if (negate) s = s[1..];
                if (s == "*")
                {
                    if (negate) throw new LLGuidanceException("negated wildcard token <[^*]> is not supported");
                    return _builder.AnyToken();
                }
                if (s.Contains('*')) throw new LLGuidanceException("wildcard token range '*' must not contain additional tokens");
                var ranges = new List<TokenRange>();
                foreach (var range in s.Split(','))
                {
                    var ends = range.Split('-').Select(RustTrim).ToList();
                    if (!(ends.Count == 1 || ends.Count == 2)) throw new LLGuidanceException($"invalid token range: {RustFmt.DebugStr(range)}");
                    if (ends.Count == 1 && ends[0].Length == 0) continue;
                    var start = ParseU32(ends[0]);
                    var end = ends.Count == 2 ? ParseU32(ends[1]) : start;
                    if (!(start <= end)) throw new LLGuidanceException($"invalid token range: {RustFmt.DebugStr(range)}");
                    ranges.Add(new TokenRange(start, end));
                }
                if (ranges.Count == 0) throw new LLGuidanceException("empty token range");
                return negate ? _builder.NegatedTokenRanges(ranges) : _builder.TokenRanges(ranges);
            }
            return _builder.SpecialToken(s);
        }

        private static string RustTrim(string s)
        {
            var a = 0;
            var runes = s.EnumerateRunes().ToList();
            var b = runes.Count;
            while (a < b && RegexSyntax.Unicode.IsWhitespace((uint)runes[a].Value)) a++;
            while (b > a && RegexSyntax.Unicode.IsWhitespace((uint)runes[b - 1].Value)) b--;
            return string.Concat(runes.Skip(a).Take(b - a).Select(r => r.ToString()));
        }

        private static uint ParseU32(string s)
        {
            if (!RustParse.TryParseInt(s, false, 0, uint.MaxValue, out var v, out var err)) throw new LLGuidanceException(err);
            return (uint)v;
        }

        private NodeRef DoExpr(Location loc, Expr expr)
        {
            var atom = DoAtom(loc, expr.Atom);
            if (expr.Range is { } range)
            {
                var (a, b) = range;
                if (expr.Op != null) throw new LLGuidanceException("ranges not supported with operators");
                if (!(a <= b)) throw new LLGuidanceException($"range end must be >= start, got ({a}, {b})");
                if (!(a >= 0)) throw new LLGuidanceException($"range start must be >= 0, got {a}");
                return _builder.Repeat(atom, a, b == int.MaxValue ? null : b);
            }
            return expr.Op switch
            {
                "*" => _builder.ZeroOrMore(atom),
                "+" => _builder.OneOrMore(atom),
                "?" => _builder.Optional(atom),
                null => atom,
                _ => throw new LLGuidanceException($"unsupported operator: {expr.Op}"),
            };
        }

        private NodeRef DoExpansions(Expansions expansions)
        {
            _builder.CheckLimits();
            var loc = expansions.Loc;
            var conds = new List<ParamCond>();
            var needsCond = expansions.Aliases.Any(alias => !alias.ParamCond.IsTrue);
            var options = new List<NodeRef>();
            try
            {
                foreach (var alias in expansions.Aliases)
                {
                    if (alias.Conjuncts.Count != 1)
                        throw new LLGuidanceException("& is only supported for tokens, not rules; try renaming the rule to UPPERCASE");
                    var conj = alias.Conjuncts[^1];
                    alias.Conjuncts.RemoveAt(alias.Conjuncts.Count - 1);
                    var args = new List<NodeRef>();
                    foreach (var e in conj.Exprs) args.Add(DoExpr(loc, e));
                    if (needsCond) conds.Add(alias.ParamCond);
                    options.Add(_builder.JoinProps(args.ToArray(), new NodeProps()));
                }
            }
            catch (LLGuidanceException e)
            {
                throw loc.Augment(e.Message);
            }
            return _builder.SelectWithCond(options.ToArray(), conds);
        }

        private bool IsRule(string name) => _nodeIds.ContainsKey(name) || _inProgress.ContainsKey(name) || _grammar.Rules.ContainsKey(name);

        private NodeRef DoRule(string name, ParamExpr? param)
        {
            if (_nodeIds.TryGetValue(name, out var id0)) return _builder.Apply(id0, param);
            if (_inProgress.TryGetValue(name, out var isParam))
            {
                var pid = _builder.NewParamNode($"{name}_", isParam);
                _nodeIds[name] = pid;
                return _builder.Apply(pid, param);
            }

            var id = DoRuleCore(name);

            if (_nodeIds.TryGetValue(name, out var placeholder)) _builder.SetPlaceholder(placeholder, id);
            _nodeIds[name] = id;
            _inProgress.Remove(name);
            _builder.Rename(id, name);
            return _builder.Apply(id, param);
        }

        private NodeRef GenGrammar(string name, float? temperature, NodeProps props)
        {
            if (!name.StartsWith('@')) throw new InvalidOperationException("assertion failed: name.starts_with(\"@\")");
            // see if name[1..] is an integer
            if (RustParse.TryParseInt(name[1..], false, 0, ulong.MaxValue, out _, out _))
                throw new LLGuidanceException("numeric grammar references no longer supported");
            var n = name[1..];
            return _builder.GenGrammar(new GenGrammarOptions(new GrammarId(n), temperature), props);
        }

        private NodeRef DoRuleCore(string name)
        {
            if (!_grammar.Rules.Remove(name, out var rule)) throw new LLGuidanceException($"rule {RustFmt.DebugStr(name)} not found");

            _inProgress[name] = rule.IsParametric;

            var props = new NodeProps { MaxTokens = rule.MaxTokens, CaptureName = rule.CaptureName };

            if (rule.Stop != null && rule.Suffix != null) throw new LLGuidanceException("stop= and suffix= cannot be used together");
            if (rule.IsParametric && rule.StopLike() != null) throw new LLGuidanceException("stop-like is not supported for parametric rules");
            if (rule.IsParametric && rule.Temperature != null) throw new LLGuidanceException("temperature= is not supported for parametric rules");
            if (rule.IsParametric && rule.MaxTokens != null) throw new LLGuidanceException("max_tokens= is not supported for parametric rules");

            if (rule.MaxTokens == 0)
            {
                // max_tokens=0 forces zero emitted tokens: the rule can only match the empty string (epsilon).
                // See https://github.com/guidance-ai/llguidance/issues/236
                return _builder.String("");
            }

            if (rule.StopLike() is { } stop)
            {
                var isSuffix = rule.Suffix != null;
                var isEmpty = stop is Value.LiteralString { S.Length: 0 };
                var lazy = rule.IsLazy();
                var stopVal = new Atom.ValueAtom(rule.TakeStopLike()!);
                var rxId = DoTokenExpansions(rule.Expansions);
                var stopId = DoTokenAtom(stopVal);

                return _builder.Gen(new GenOptions
                {
                    BodyRx = new RegexAst.ExprRef(rxId),
                    StopRx = isEmpty ? new RegexAst.EmptyString() : new RegexAst.ExprRef(stopId),
                    StopCaptureName = rule.StopCaptureName,
                    Lazy = lazy,
                    Temperature = rule.Temperature,
                    IsSuffix = isSuffix,
                }, props);
            }

            if (rule.StopCaptureName != null) throw new LLGuidanceException("stop_capture_name requires stop= or suffix=");
            if (rule.Temperature != null || rule.MaxTokens != null)
            {
                switch (rule.Expansions.SingleAtom())
                {
                    case Atom.ValueAtom { Value: Value.GrammarRef g }:
                        return GenGrammar(g.Ref, rule.Temperature, props);
                    case Atom.ValueAtom { Value: Value.Json or Value.NestedLark }:
                    {
                        var x = (Atom.ValueAtom)rule.Expansions.TakeSingleAtom()!;
                        return DoNested(rule.Expansions.Loc, x.Value, rule.Temperature, props);
                    }
                    default:
                    {
                        // try as terminal
                        ExprRef rxId;
                        try
                        {
                            rxId = DoTokenExpansions(rule.Expansions);
                        }
                        catch (LLGuidanceException e)
                        {
                            throw new LLGuidanceException($"{e.Message}; temperature= and max_tokens= only supported on TERMINALS and @subgrammars");
                        }
                        return _builder.LexemeExt(rxId, rule.Temperature, props);
                    }
                }
            }

            var inner = DoExpansions(rule.Expansions);
            var innerNeedsParam = _builder.NeedsParam(inner);

            if (rule.IsParametric && !innerNeedsParam)
                throw new LLGuidanceException($"rule {RustFmt.DebugStr(name)} is parametric, but its body doesn't need parameters");
            if (!rule.IsParametric && innerNeedsParam)
                throw new LLGuidanceException($"rule {RustFmt.DebugStr(name)} is not parametric, but its body requires parameters");

            if (rule.CaptureName != null || (inner.IsParametric && !rule.IsParametric)) return _builder.JoinProps([inner], props);
            return inner;
        }

        public GrammarResult Execute()
        {
            var grm = new LGrammar();
            foreach (var item in _parsed.Items)
            {
                var loc = item.Location;
                try
                {
                    grm.ProcessItem(item);
                }
                catch (LLGuidanceException e)
                {
                    throw loc.Augment(e.Message);
                }
            }
            _parsed.Items.Clear();
            const string startName = "start";
            if (!grm.Rules.ContainsKey(startName)) throw new LLGuidanceException($"no {startName} rule found");
            var ignore = grm.Ignore;
            grm.Ignore = [];
            _grammar = grm;

            LarkLLGuidanceOptions opts;
            try
            {
                opts = LarkLLGuidanceOptions.FromJson(_grammar.LlguidanceOptions);
            }
            catch (LLGuidanceException e)
            {
                throw new LLGuidanceException($"failed to parse %llguidance declaration: {e.Message}");
            }

            var ignoreRx = new List<RegexAst>();
            foreach (var exp in ignore) ignoreRx.Add(new RegexAst.ExprRef(DoTokenExpansions(exp)));
            var skipRegex = new RegexAst.Or(ignoreRx);
            var skip = opts.IgnoreOnce ? SkipSpec.Once(skipRegex) : SkipSpec.Unbounded(skipRegex);
            var id = _builder.AddGrammarWithSkip(opts.General, skip);

            var start = DoRule(startName, null);
            _builder.SetStartNode(start);

            var builder = _builder;
            foreach (var (gg, loc, grm2) in _pendingGrammars)
            {
                GrammarResult res;
                if (grm2 is JsonBox jb)
                {
                    try
                    {
                        res = new JsonCompileOptions().JsonToLlgWithOverrides(builder, jb.V);
                    }
                    catch (LLGuidanceException e)
                    {
                        throw loc.Augment($"failed to compile JSON schema: {e.Message}");
                    }
                }
                else
                {
                    res = CompileLark(builder, new ParsedLark((List<Item>)grm2));
                }
                builder = res.Builder;
                builder.LinkGenGrammar(gg, res.StartNode);
            }
            return builder.Finalize(id);
        }

        private static ExprRef CompileLarkRegex(GrammarBuilder builder, RegexExt l)
        {
            var fieldsSet = new List<string>();
            if (l.SubstringChunks != null) fieldsSet.Add("substring_chunks");
            if (l.SubstringWords != null) fieldsSet.Add("substring_words");
            if (l.SubstringChars != null) fieldsSet.Add("substring_chars");
            if (fieldsSet.Count == 0) throw new LLGuidanceException("no fields set on %regex");
            if (fieldsSet.Count > 1)
                throw new LLGuidanceException($"only one field can be set on %regex; got [{string.Join(", ", fieldsSet.Select(RustFmt.DebugStr))}]");

            var bld = builder.Regex.Spec.RegexBuilder;
            if (l.SubstringWords is { } w) return Substring.Build(bld, Substring.ChunkIntoWords(w));
            if (l.SubstringChars is { } c) return Substring.Build(bld, Substring.ChunkIntoChars(c));
            return Substring.Build(bld, l.SubstringChunks!);
        }
    }
}
