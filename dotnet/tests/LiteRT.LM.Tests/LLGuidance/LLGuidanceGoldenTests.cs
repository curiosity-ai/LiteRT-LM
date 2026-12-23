// Golden tests of the C# toktrie / derivre / regex-syntax port against the llguidance 1.9.1 Python wheel
// (tools/golden/make_llguidance_golden.py), plus the port of derivre-0.3.13/tests/fowler.rs.

using System.Text;
using System.Text.Json;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.RegexSyntax;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;
using Regex = LiteRT.LM.LLGuidance.Derivre.Regex;

namespace LiteRT.LM.Tests.LLGuidance;

/// <summary>A trie-walk recognizer over a derivre DFA (the stack holds the state after each pushed byte).</summary>
internal struct RegexRecognizer : IRecognizer
{
    private readonly Regex _rx;
    private readonly StateID[] _stack;
    private int _ptr;

    public RegexRecognizer(Regex rx, StateID state)
    {
        _rx = rx;
        _stack = new StateID[1024];
        _stack[0] = state;
        _ptr = 0;
    }

    public readonly StateID Top => _stack[_ptr];

    public readonly bool CancellationEnabled() => false;
    public readonly bool CancellationRequested() => false;
    public void PopBytes(int num) => _ptr -= num;

    public void Collapse()
    {
        _stack[0] = _stack[_ptr];
        _ptr = 0;
    }

    public void TrieFinished() => _ptr = 0;
    public readonly void TrieStarted(string dbgLbl) { }

    public bool TryPushByte(byte b)
    {
        var s = _rx.Transition(_stack[_ptr], b);
        if (s.IsDead) return false;
        _stack[++_ptr] = s;
        return true;
    }

    public readonly string? GetError() => null;
    public readonly void SaveStats(int nodesWalked) { }
}

public class LLGuidanceGoldenTests
{
    private static string GoldenPath(string name) =>
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "llguidance", name);

    private static JsonElement Load(string name) => JsonDocument.Parse(File.ReadAllText(GoldenPath(name))).RootElement;

    [Fact]
    public void RegexCasesMatchUpstream()
    {
        var cases = Load("regex_cases.json");
        int nRegex = 0, nErr = 0, nStr = 0, nSteps = 0;
        var failures = new List<string>();
        foreach (var c in cases.EnumerateArray())
        {
            var rxs = c.GetProperty("rx").GetString()!;
            if (c.TryGetProperty("error", out var err))
            {
                nErr++;
                try
                {
                    Regex.New(rxs);
                    failures.Add($"{rxs}: expected error {err.GetString()}");
                }
                catch (LLGuidanceException e)
                {
                    if (e.Message != err.GetString()) failures.Add($"{rxs}: error\n{e.Message}\n!=\n{err.GetString()}");
                }
                continue;
            }
            nRegex++;
            Regex rx;
            try
            {
                rx = Regex.New(rxs);
            }
            catch (Exception e)
            {
                failures.Add($"{rxs}: unexpected error {e.Message}");
                continue;
            }
            var strings = c.GetProperty("strings").EnumerateArray().Select(x => Convert.FromHexString(x.GetString()!)).ToList();
            var matches = c.GetProperty("matches").EnumerateArray().Select(x => x.GetBoolean()).ToList();
            for (var i = 0; i < strings.Count; i++)
            {
                nStr++;
                if (rx.IsMatchBytes(strings[i]) != matches[i])
                    failures.Add($"{rxs}: match({Encoding.UTF8.GetString(strings[i])}) != {matches[i]}");
            }
            foreach (var w in c.GetProperty("walks").EnumerateArray())
            {
                var bytes = w.GetProperty("bytes").EnumerateArray().Select(x => (byte)x.GetInt32()).ToArray();
                var steps = w.GetProperty("steps").EnumerateArray().ToList();
                var state = rx.InitialState();
                for (var k = 0; k < steps.Count; k++)
                {
                    nSteps++;
                    var mask = new byte[32];
                    for (var b = 0; b < 256; b++)
                        if (!rx.Transition(state, (byte)b).IsDead) mask[b / 8] |= (byte)(1 << (b % 8));
                    var expMask = steps[k].GetProperty("mask").GetString()!;
                    var expAcc = steps[k].GetProperty("accepting").GetBoolean();
                    if (Convert.ToHexStringLower(mask) != expMask || rx.IsAccepting(state) != expAcc)
                    {
                        failures.Add($"{rxs}: walk step {k} mask {Convert.ToHexStringLower(mask)} acc {rx.IsAccepting(state)} != {expMask} {expAcc}");
                        break;
                    }
                    if (k < bytes.Length) state = rx.Transition(state, bytes[k]);
                }
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        Assert.True(nRegex > 300 && nErr > 50 && nStr > 1500 && nSteps > 2000, $"{nRegex} {nErr} {nStr} {nSteps}");
    }

    [Fact]
    public void TokenMasksMatchUpstream()
    {
        var root = Load("token_masks.json");
        var vocab = root.GetProperty("vocab").EnumerateArray().Select(x => Convert.FromHexString(x.GetString()!)).ToList();
        var eos = (uint)root.GetProperty("eos").GetInt32();
        Assert.Equal((uint)vocab.Count, eos);
        var words = new List<byte[]>(vocab) { (byte[])[0xFF, .. "<|eos|>"u8] };
        var trie = TokTrie.From(new TokRxInfo((uint)words.Count, eos), words);
        var failures = new List<string>();
        var nSteps = 0;
        var nDiff = 0;
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            var rxs = c.GetProperty("rx").GetString()!;
            var rx = Regex.New(rxs);
            var state = rx.InitialState();
            var steps = c.GetProperty("steps").EnumerateArray().ToList();
            for (var k = 0; k < steps.Count; k += 2)
            {
                nSteps++;
                var set = trie.AllocTokenSet();
                var rec = new RegexRecognizer(rx, state);
                trie.AddBias(ref rec, set, []);
                if (rx.IsAccepting(state)) set.AllowToken(eos);
                var bytes = new byte[(trie.VocabSize + 7) / 8];
                set.WriteTo(bytes);
                var got = Convert.ToHexStringLower(bytes);
                // A step is the LLMatcher mask, or {llg, naive} where llguidance's parser-level forced-byte
                // handling (stage 2) restricts the plain trie walk; toktrie + derivre must give the plain walk.
                string exp;
                if (steps[k].ValueKind == JsonValueKind.String)
                {
                    exp = steps[k].GetString()!;
                }
                else
                {
                    exp = steps[k].GetProperty("naive").GetString()!;
                    var llg = Convert.FromHexString(steps[k].GetProperty("llg").GetString()!);
                    var naive = Convert.FromHexString(exp);
                    for (var i = 0; i < llg.Length; i++) Assert.Equal(llg[i], (byte)(llg[i] & naive[i]));
                    nDiff++;
                }
                if (got != exp)
                {
                    var expSet = SimpleVob.Alloc(trie.VocabSize);
                    var expBytes = Convert.FromHexString(exp);
                    for (var i = 0; i < trie.VocabSize; i++)
                        if ((expBytes[i / 8] >> (i % 8) & 1) != 0) expSet.AllowToken((uint)i);
                    var extra = set.Clone();
                    extra.Sub(expSet);
                    var missing = expSet.Clone();
                    missing.Sub(set);
                    failures.Add($"{rxs}: step {k / 2}: extra {trie.TokenSetDbg(extra)} missing {trie.TokenSetDbg(missing)}");
                    break;
                }
                if (k + 1 < steps.Count)
                {
                    var tok = (uint)steps[k + 1].GetInt32();
                    state = rx.TransitionBytes(state, trie.Token(tok));
                    Assert.False(state.IsDead);
                }
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        Assert.True(nSteps > 500 && nDiff > 0, $"{nSteps} {nDiff}");
    }

    // serde_json::to_string(&str)
    private static string SerdeJsonString(string s)
    {
        var sb = new StringBuilder("\"");
        foreach (var ch in s)
        {
            switch (ch)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (ch < 0x20) sb.Append($"\\u{(int)ch:x4}");
                    else sb.Append(ch);
                    break;
            }
        }
        return sb.Append('"').ToString();
    }

    /// <summary>
    /// derivre internals recorded with the Rust crate (tools/golden/derivre_golden): the C# ExprSet must build the
    /// same expressions in the same order (sizes, root ids, printed forms) and the DFA must do the same work
    /// (Regex::stats()).
    /// </summary>
    [Fact]
    public void DerivreInternalsMatchRust()
    {
        var failures = new List<string>();
        var n = 0;
        foreach (var c in Load("derivre_internals.json").EnumerateArray())
        {
            var rxs = c.GetProperty("rx").GetString()!;
            var b = new RegexBuilder();
            ExprRef e;
            try
            {
                e = b.MkRegex(rxs);
            }
            catch (LLGuidanceException ex)
            {
                if (!c.TryGetProperty("error", out var err)) failures.Add($"{rxs}: unexpected error {ex.Message}");
                else if (err.GetString() != ex.Message) failures.Add($"{rxs}: error {ex.Message} != {err.GetString()}");
                continue;
            }
            if (c.TryGetProperty("error", out var err2))
            {
                failures.Add($"{rxs}: expected error {err2.GetString()}");
                continue;
            }
            n++;
            void Check(string what, object got, object exp)
            {
                if (!Equals(got, exp)) failures.Add($"{rxs}: {what}: {got} != {exp}");
            }
            Check("len", b.Exprset.Len, c.GetProperty("len").GetInt32());
            Check("root", e.AsU32, (uint)c.GetProperty("root").GetInt32());
            Check("expr", b.Exprset.ExprToStringMaxLen(e, 300), c.GetProperty("expr").GetString()!);
            var strings = c.GetProperty("strings").EnumerateArray().Select(y => Convert.FromHexString(y.GetString()!)).ToList();
            var rx = b.ToRegex(e);
            var matches = c.GetProperty("matches").EnumerateArray().Select(x => x.GetBoolean()).ToList();
            var nextBytes = c.GetProperty("next_bytes").EnumerateArray().Select(x => x.GetString()!).ToList();
            Check("nstrings", strings.Count, matches.Count);
            for (var i = 0; i < strings.Count && i < matches.Count; i++)
            {
                Check($"match[{i}]", rx.IsMatchBytes(strings[i]), matches[i]);
                var st = rx.TransitionBytes(rx.InitialState(), strings[i]);
                Check($"next_byte[{i}]", rx.GetNextByte(st).ToString(), nextBytes[i]);
            }
            Check("stats", rx.Stats(), c.GetProperty("stats").GetString()!);
            if (c.TryGetProperty("json_root", out var jr))
            {
                var j = b.JsonQuote(e, JsonQuoteOptions.Regular());
                Check("json_root", j.AsU32, (uint)jr.GetInt32());
                Check("json", b.Exprset.ExprToStringMaxLen(j, 300), c.GetProperty("json").GetString()!);
                var jrx = b.ToRegex(j);
                var jm = c.GetProperty("json_matches").EnumerateArray().ToList();
                for (var i = 0; i < strings.Count && i < jm.Count; i++)
                {
                    if (jm[i].ValueKind == JsonValueKind.Null) continue;
                    var str = Encoding.UTF8.GetString(strings[i]);
                    Check($"json_match[{i}]", jrx.IsMatch(SerdeJsonString(str)), jm[i].GetBoolean());
                }
            }
            if (c.TryGetProperty("search_root", out var sr))
            {
                var srch = b.MkRegexForSerach(rxs);
                Check("search_root", srch.AsU32, (uint)sr.GetInt32());
                Check("search", b.Exprset.ExprToStringMaxLen(srch, 300), c.GetProperty("search").GetString()!);
            }
            else
            {
                Assert.ThrowsAny<LLGuidanceException>(() => b.MkRegexForSerach(rxs));
            }
            Check("final_len", b.Exprset.Len, c.GetProperty("final_len").GetInt32());
        }
        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(40)));
        Assert.True(n >= 150, n.ToString());
    }

    private static List<(uint, uint)> Ranges(JsonElement c) =>
        c.GetProperty("ranges").EnumerateArray().Select(r => ((uint)r[0].GetInt32(), (uint)r[1].GetInt32())).ToList();

    [Fact]
    public void UnicodeClassesMatchUpstream()
    {
        var failures = new List<string>();
        foreach (var c in Load("unicode_classes.json").EnumerateArray())
        {
            var rxs = c.GetProperty("rx").GetString()!;
            var expected = Ranges(c);
            var hir = new LiteRT.LM.LLGuidance.RegexSyntax.Parser().Parse(rxs);
            List<(uint, uint)> got;
            if (hir.Kind == HirKind.Literal)
            {
                var (ch, _) = Utf8DecodeFirst(hir.LiteralBytes);
                got = [(ch, ch)];
            }
            else
            {
                Assert.Equal(HirKind.Class, hir.Kind);
                got = hir.ClassValue!.Unicode!.Ranges.Select(r => (r.Start, r.End)).ToList();
            }
            // upstream masks never contain surrogates; class ranges may span them (Utf8Sequences skips them)
            got = SplitSurrogates(got);
            if (!got.SequenceEqual(expected))
            {
                var diff = Diff(got, expected);
                failures.Add($"{rxs}: {diff}");
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    [Fact]
    public void UnicodeClassesMatchUpstreamThroughDerivre()
    {
        foreach (var c in Load("unicode_classes.json").EnumerateArray())
        {
            var rxs = c.GetProperty("rx").GetString()!;
            if (rxs is not ("\\w" or "(?i)k" or "." or "\\p{Greek}" or "\\d" or "(?i)[^a-z]")) continue;
            var expected = Ranges(c);
            var rx = Regex.New(rxs);
            var buf = new byte[4];
            var ri = 0;
            for (uint cp = 0; cp <= 0x10FFFF; cp++)
            {
                if (cp is >= 0xD800 and <= 0xDFFF) continue;
                while (ri < expected.Count && expected[ri].Item2 < cp) ri++;
                var exp = ri < expected.Count && expected[ri].Item1 <= cp;
                var n = new Rune((int)cp).EncodeToUtf8(buf);
                var got = rx.IsMatchBytes(buf.AsSpan(0, n));
                if (got != exp) Assert.Fail($"{rxs}: U+{cp:X4} {got} != {exp}");
            }
        }
    }

    private static (uint, int) Utf8DecodeFirst(byte[] b)
    {
        Rune.DecodeFromUtf8(b, out var r, out var n);
        return ((uint)r.Value, n);
    }

    private static List<(uint, uint)> SplitSurrogates(List<(uint, uint)> rs)
    {
        var res = new List<(uint, uint)>();
        foreach (var (s, e) in rs)
        {
            if (s < 0xD800 && e > 0xDFFF)
            {
                res.Add((s, 0xD7FF));
                res.Add((0xE000, e));
            }
            else if (s >= 0xD800 && s <= 0xDFFF && e > 0xDFFF) res.Add((0xE000, e));
            else if (e >= 0xD800 && e <= 0xDFFF && s < 0xD800) res.Add((s, 0xD7FF));
            else if (!(s >= 0xD800 && e <= 0xDFFF)) res.Add((s, e));
        }
        // merge D7FF|E000 neighbours like the upstream masks (computed per code point)
        var merged = new List<(uint, uint)>();
        foreach (var r in res)
        {
            if (merged.Count > 0 && merged[^1].Item2 + 1 == r.Item1) merged[^1] = (merged[^1].Item1, r.Item2);
            else merged.Add(r);
        }
        return merged;
    }

    private static string Diff(List<(uint, uint)> got, List<(uint, uint)> exp)
    {
        static HashSet<uint> Set(List<(uint, uint)> rs)
        {
            var h = new HashSet<uint>();
            foreach (var (s, e) in rs)
                for (var c = s; c <= e; c++) h.Add(c);
            return h;
        }
        var g = Set(got);
        var x = Set(exp);
        var extra = g.Except(x).OrderBy(v => v).Take(10).Select(v => $"U+{v:X4}");
        var missing = x.Except(g).OrderBy(v => v).Take(10).Select(v => $"U+{v:X4}");
        return $"extra [{string.Join(",", extra)}] (n={g.Except(x).Count()}) missing [{string.Join(",", missing)}] (n={x.Except(g).Count()})";
    }

    /// <summary>Port of derivre-0.3.13/tests/fowler.rs (leftmost-longest matches over fowler-basic.toml).</summary>
    [Fact]
    public void TestFowler()
    {
        int[] disabledIds = [3, 18, 20, 21, 22, 23, 90, 91, 92, 110, 140, 141];
        var disabled = disabledIds.Select(n => $"fowler-basic/basic{n}").ToHashSet();
        var ran = 0;
        foreach (var t in Load("fowler_basic.json").EnumerateArray())
        {
            var fullName = t.GetProperty("name").GetString()!;
            if (disabled.Contains(fullName)) continue;
            var regex = t.GetProperty("regex").GetString()!;
            var haystack = Convert.FromHexString(t.GetProperty("haystack").GetString()!);
            var limitEl = t.GetProperty("match_limit");
            var matchLimit = limitEl.ValueKind == JsonValueKind.Null ? int.MaxValue : limitEl.GetInt32();
            var parser = new LiteRT.LM.LLGuidance.RegexSyntax.ParserBuilder()
                .CaseInsensitive(t.GetProperty("case_insensitive").GetBoolean()).Build();
            Regex rx;
            try
            {
                rx = Regex.NewWithParser(parser, regex);
            }
            catch (LLGuidanceException e)
            {
                Assert.Fail($"invalid syntax {fullName} {regex}; {e.Message}");
                return;
            }

            var matches = new List<int[]>();
            // find all leftmost-longest matches
            for (var startIdx = 0; startIdx < haystack.Length; startIdx++)
            {
                var state = rx.InitialState();
                var lastMatch = rx.IsAccepting(state) ? startIdx : -1;
                for (var idx = startIdx; idx < haystack.Length; idx++)
                {
                    var newState = rx.Transition(state, haystack[idx]);
                    if (rx.IsAccepting(newState)) lastMatch = idx + 1;
                    if (newState == StateID.DEAD) break;
                    state = newState;
                }
                if (lastMatch >= 0)
                {
                    matches.Add([startIdx, lastMatch]);
                    if (matches.Count >= matchLimit) break;
                }
            }

            var expected = t.GetProperty("matches").EnumerateArray()
                .Select(m => m.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToList();
            var ok = expected.Count == matches.Count && expected.Zip(matches).All(p => p.First.SequenceEqual(p.Second));
            Assert.True(ok,
                $"mismatched matches for: {fullName} {regex}, expected: {Fmt(expected)}, got: {Fmt(matches)}");
            ran++;
        }
        Assert.True(ran > 150, ran.ToString());
    }

    private static string Fmt(List<int[]> m) => "[" + string.Join(", ", m.Select(x => $"[{x[0]}, {x[1]}]")) + "]";
}
