// Randomized / differential tests of the C# toktrie and derivre ports:
//  * TokTrie.AddBias / HasValidExtensions vs a per-token brute force (random vocabularies with duplicates, empty and
//    partial-UTF-8 tokens; derivre recognizers; with and without start prefixes and cancellation checks),
//  * SimpleVob operations vs a bool[] model,
//  * derivre full-match semantics vs System.Text.RegularExpressions on an ASCII regex subset where both agree,
//  * derivre emptiness of intersections vs a brute-force search for a common string.

using System.Text;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;
using Regex = LiteRT.LM.LLGuidance.Derivre.Regex;
using NetRegex = System.Text.RegularExpressions.Regex;

namespace LiteRT.LM.Tests.LLGuidance;

public class LLGuidanceRandomizedTests(Xunit.Abstractions.ITestOutputHelper output)
{
    /// <summary>
    /// Performance sanity check: a mask over a 128k-token vocabulary with a warm derivre DFA must take well under a
    /// millisecond-scale budget (upstream: ~0.1-1 ms); asserted loosely so it does not flake on loaded CI machines.
    /// </summary>
    [Fact]
    public void AddBiasPerformanceSanity()
    {
        var rng = new Random(1);
        var words = new List<byte[]>();
        for (var i = 0; i < 256; i++) words.Add([(byte)i]);
        var pieces = new[] { "the", "ing", " a", "\"", ",", ":", "{", "}", "1", "23", " foo", "bar", "ł", "😀", "\\n" };
        var seen = new HashSet<string>();
        while (words.Count < 128_000)
        {
            var sb = new StringBuilder();
            var n = rng.Next(1, 5);
            for (var k = 0; k < n; k++)
                sb.Append(rng.Next(3) == 0 ? pieces[rng.Next(pieces.Length)] : ((char)('a' + rng.Next(26))).ToString());
            if (seen.Add(sb.ToString())) words.Add(Encoding.UTF8.GetBytes(sb.ToString()));
        }
        var trie = TokTrie.From(new TokRxInfo((uint)words.Count, 0), words);
        var rx = Regex.New("\"(?:[^\"\\\\\\x00-\\x1F]|\\\\[\"\\\\/bfnrt])*\"");
        var set = trie.AllocTokenSet();
        var state = rx.Transition(rx.InitialState(), (byte)'"');
        var rec = new RegexRecognizer(rx, state);
        for (var i = 0; i < 20; i++)
        {
            set.SetAll(false);
            trie.AddBias(ref rec, set, []);
        }
        var sw = System.Diagnostics.Stopwatch.StartNew();
        const int iters = 50;
        for (var i = 0; i < iters; i++)
        {
            set.SetAll(false);
            trie.AddBias(ref rec, set, []);
        }
        var ms = sw.Elapsed.TotalMilliseconds / iters;
        output.WriteLine($"add_bias over {words.Count} tokens: {ms:F3} ms/mask, {set.NumSet()} allowed; {rx.Stats()}");
        Assert.True(set.NumSet() > 1000);
        Assert.True(ms < 50, $"{ms} ms");
    }

    private static readonly string[] Alpha = ["a", "b", "c", "1", " ", "ł", "😀"];

    private static string RandRegex(Random rng, int depth, bool ascii)
    {
        var atoms = ascii ? new[] { "a", "b", "c", "1", " " } : Alpha;
        var r = rng.NextDouble();
        if (depth > 3 || r < 0.3)
        {
            var k = rng.NextDouble();
            if (k < 0.55) return NetRegex.Escape(atoms[rng.Next(atoms.Length)]);
            if (k < 0.7) return ascii ? "[a-c]" : ".";
            if (k < 0.85) return "[" + (rng.Next(3) == 0 ? "^" : "") + string.Concat(Enumerable.Range(0, rng.Next(1, 3)).Select(_ => rng.Next(4) switch { 0 => "a", 1 => "b", 2 => "1", _ => "a-c" })) + "]";
            return ascii ? "\\d" : "\\w";
        }
        if (r < 0.5) return RandRegex(rng, depth + 1, ascii) + RandRegex(rng, depth + 1, ascii);
        if (r < 0.7) return "(" + RandRegex(rng, depth + 1, ascii) + "|" + RandRegex(rng, depth + 1, ascii) + ")";
        var op = new[] { "*", "+", "?", "{2}", "{1,3}", "{0,2}", "{2,}" }[rng.Next(7)];
        return "(?:" + RandRegex(rng, depth + 1, ascii) + ")" + op;
    }

    private static byte[] RandBytes(Random rng, int maxLen, bool utf8)
    {
        var sb = new StringBuilder();
        var n = rng.Next(maxLen + 1);
        for (var i = 0; i < n; i++) sb.Append(Alpha[rng.Next(Alpha.Length)]);
        var b = Encoding.UTF8.GetBytes(sb.ToString());
        if (!utf8 && b.Length > 1 && rng.Next(3) == 0) b = b[..rng.Next(1, b.Length)]; // maybe cut a char
        return b;
    }

    private static List<byte[]> RandVocab(Random rng, int n)
    {
        var words = new List<byte[]>();
        for (var i = 0; i < 64; i++) words.Add([(byte)rng.Next(256)]);
        while (words.Count < n)
        {
            switch (rng.Next(10))
            {
                case 0:
                    words.Add([]); // empty (special/padding) token
                    break;
                case 1:
                    words.Add(words[rng.Next(words.Count)]); // duplicate
                    break;
                default:
                    words.Add(RandBytes(rng, 5, false));
                    break;
            }
        }
        return words;
    }

    private static bool BruteAccepts(Regex rx, StateID s, ReadOnlySpan<byte> bytes)
    {
        foreach (var b in bytes)
        {
            s = rx.Transition(s, b);
            if (s.IsDead) return false;
        }
        return true;
    }

    [Fact]
    public void AddBiasMatchesBruteForce()
    {
        var rng = new Random(42);
        for (var iter = 0; iter < 60; iter++)
        {
            var words = RandVocab(rng, rng.Next(70, 400));
            var trie = TokTrie.From(new TokRxInfo((uint)words.Count, 0), words);
            for (var j = 0; j < 4; j++)
            {
                var rxs = RandRegex(rng, 0, false);
                var rx = Regex.New(rxs);
                // advance the regex by a random prefix of a matching walk
                var state = rx.InitialState();
                for (var k = rng.Next(3); k > 0 && !state.IsDead; k--)
                {
                    var b = (byte)rng.Next(256);
                    var ns = rx.Transition(state, b);
                    if (!ns.IsDead) state = ns;
                }
                var set = trie.AllocTokenSet();
                var rec = new RegexRecognizer(rx, state);
                trie.AddBias(ref rec, set, []);
                var anyAllowed = false;
                for (uint t = 0; t < (uint)words.Count; t++)
                {
                    var tb = words[(int)t];
                    var exp = tb.Length != 0 && BruteAccepts(rx, state, tb);
                    anyAllowed |= exp;
                    Assert.True(exp == set.IsAllowed(t), $"{rxs}: token {t} {Convert.ToHexString(tb)}");
                }
                Assert.False(set.IsAllowed((uint)words.Count)); // the scratch bit was cleaned up
                Assert.Equal(0, rec.Top.AsU32 == state.AsU32 ? 0 : 1); // stack restored to the start state

                // has_valid_extensions(""): some non-empty token is accepted
                var rec2 = new RegexRecognizer(rx, state);
                Assert.Equal(anyAllowed, trie.HasValidExtensions(ref rec2, []));

                // with a start prefix: prefixes of start + extensions of start accepted after the prefix
                var start = words[rng.Next(words.Count)];
                if (start.Length == 0) continue;
                var set2 = trie.AllocTokenSet();
                var rec3 = new RegexRecognizer(rx, state);
                trie.AddBias(ref rec3, set2, start);
                for (uint t = 0; t < (uint)words.Count; t++)
                {
                    var tb = words[(int)t];
                    var isPrefix = tb.Length != 0 && tb.Length <= start.Length && start.AsSpan().StartsWith(tb);
                    var ext = tb.Length > start.Length && tb.AsSpan().StartsWith(start) &&
                              BruteAccepts(rx, state, tb.AsSpan(start.Length));
                    Assert.True((isPrefix || ext) == set2.IsAllowed(t), $"{rxs} start {Convert.ToHexString(start)}: token {t}");
                }
            }
        }
    }

    private sealed class CancellableRegexRecognizer(Regex rx) : IRecognizer
    {
        private readonly StateID[] _stack = new StateID[64];
        private int _ptr;
        public int Visits;

        public void Reset()
        {
            _stack[0] = rx.InitialState();
            _ptr = 0;
        }

        public bool CancellationEnabled() => true;
        public bool CancellationRequested() => false;
        public void PopBytes(int num) => _ptr -= num;
        public void Collapse() { }
        public void TrieFinished() => _ptr = 0;
        public void TrieStarted(string dbgLbl) { }

        public bool TryPushByte(byte b)
        {
            Visits++;
            var s = rx.Transition(_stack[_ptr], b);
            if (s.IsDead) return false;
            _stack[++_ptr] = s;
            return true;
        }

        public string? GetError() => null;
        public void SaveStats(int nodesWalked) { }
    }

    [Fact]
    public void CancellableWalkEqualsPlainWalk()
    {
        var rng = new Random(7);
        var words = RandVocab(rng, 5000);
        var trie = TokTrie.From(new TokRxInfo((uint)words.Count, 0), words);
        for (var j = 0; j < 20; j++)
        {
            var rx = Regex.New(RandRegex(rng, 0, false));
            var a = trie.AllocTokenSet();
            var ra = new RegexRecognizer(rx, rx.InitialState());
            trie.AddBias(ref ra, a, []);
            var b = trie.AllocTokenSet();
            var rb = new CancellableRegexRecognizer(rx);
            rb.Reset();
            trie.AddBias(ref rb, b, []);
            Assert.Equal(a, b);
        }
    }

    [Fact]
    public void TrieStructureInvariants()
    {
        var rng = new Random(3);
        for (var iter = 0; iter < 30; iter++)
        {
            var words = RandVocab(rng, rng.Next(70, 600));
            if (iter % 3 == 0) words = words.Select(w => w).DistinctBy(Convert.ToHexString).ToList();
            var trie = TokTrie.From(new TokRxInfo((uint)words.Count, 0), words);
            trie.CheckAgainst(words);
            // greedy tokenization round-trips (every single byte we used may not be present: compare decode only
            // when all tokens are found)
            var bytes = RandBytes(rng, 8, true);
            var toks = trie.GreedyTokenize(bytes);
            var dec = trie.Decode([.. toks]);
            if (toks.All(t => trie.Token(t).Length > 0) && dec.Length == bytes.Length) Assert.Equal(bytes, dec);
            // sorted tokens list every non-empty token once with its bytes (duplicate tokens are separate sibling
            // nodes after the first one's subtree, as upstream, so the order is only sorted between distinct strings)
            var sorted = trie.SortedTokens();
            Assert.Equal(words.Count(w => w.Length > 0), sorted.Count);
            Assert.Equal(sorted.Count, sorted.Select(x => x.TokenId).Distinct().Count());
            foreach (var (t, tb) in sorted) Assert.Equal(words[(int)t], tb);
            if (words.Where(w => w.Length > 0).Select(Convert.ToHexString).Distinct().Count() == sorted.Count)
                for (var i = 1; i < sorted.Count; i++)
                    Assert.True(sorted[i - 1].Bytes.AsSpan().SequenceCompareTo(sorted[i].Bytes) < 0);
            // a filtered trie only contains the allowed tokens
            var filter = trie.AllocTokenSet();
            for (uint t = 0; t < (uint)words.Count; t++)
                if (rng.Next(2) == 0) filter.AllowToken(t);
            var ft = trie.Filter(filter);
            var all = ft.AllocTokenSet();
            var goes = new AnythingGoes();
            ft.AddBias(ref goes, all, []);
            for (uint t = 0; t < (uint)words.Count; t++)
                Assert.Equal(filter.IsAllowed(t) && words[(int)t].Length > 0, all.IsAllowed(t));
        }
    }

    [Fact]
    public void SimpleVobMatchesBoolModel()
    {
        var rng = new Random(11);
        for (var iter = 0; iter < 200; iter++)
        {
            var n = rng.Next(1, 200);
            var model = new bool[n];
            var v = SimpleVob.Alloc(n);
            for (var op = 0; op < 50; op++)
            {
                var i = rng.Next(n);
                switch (rng.Next(6))
                {
                    case 0:
                        v.AllowToken((uint)i);
                        model[i] = true;
                        break;
                    case 1:
                        v.DisallowToken((uint)i);
                        model[i] = false;
                        break;
                    case 2:
                    {
                        var j = rng.Next(i, n);
                        v.AllowRange((uint)i, (uint)j);
                        for (var k = i; k <= j; k++) model[k] = true;
                        break;
                    }
                    case 3:
                    {
                        var other = SimpleVob.Alloc(n);
                        var om = new bool[n];
                        for (var k = 0; k < n; k++)
                            if (rng.Next(3) == 0)
                            {
                                other.AllowToken((uint)k);
                                om[k] = true;
                            }
                        switch (rng.Next(3))
                        {
                            case 0:
                                v.Or(other);
                                for (var k = 0; k < n; k++) model[k] |= om[k];
                                break;
                            case 1:
                                v.And(other);
                                for (var k = 0; k < n; k++) model[k] &= om[k];
                                break;
                            default:
                                v.Sub(other);
                                for (var k = 0; k < n; k++) model[k] &= !om[k];
                                break;
                        }
                        break;
                    }
                    case 4:
                    {
                        var neg = v.Negated();
                        for (var k = 0; k < n; k++) Assert.Equal(!model[k], neg.IsAllowed((uint)k));
                        Assert.Equal(n - model.Count(x => x), neg.NumSet());
                        break;
                    }
                    default:
                    {
                        var list = new List<uint>();
                        foreach (var x in v) list.Add(x);
                        Assert.Equal(Enumerable.Range(0, n).Where(k => model[k]).Select(k => (uint)k), list);
                        var first = model.ToList().IndexOf(true);
                        Assert.Equal(first < 0 ? null : first, v.FirstBitSet());
                        break;
                    }
                }
                Assert.Equal(model.Count(x => x), v.NumSet());
            }
        }
    }

    [Fact]
    public void DerivreAgreesWithDotNetRegexOnAscii()
    {
        var rng = new Random(2024);
        var checks = 0;
        for (var iter = 0; iter < 400; iter++)
        {
            var rxs = RandRegex(rng, 0, true);
            var rx = Regex.New(rxs);
            var net = new NetRegex("^(?:" + rxs + ")\\z", System.Text.RegularExpressions.RegexOptions.CultureInvariant);
            for (var k = 0; k < 30; k++)
            {
                var sb = new StringBuilder();
                var n = rng.Next(7);
                for (var i = 0; i < n; i++) sb.Append("abc1 x"[rng.Next(6)]);
                var s = sb.ToString();
                Assert.True(net.IsMatch(s) == rx.IsMatch(s), $"{rxs} on '{s}'");
                checks++;
            }
        }
        Assert.Equal(400 * 30, checks);
    }

    [Fact]
    public void IntersectionEmptinessIsConsistentWithBruteForce()
    {
        var rng = new Random(5);
        for (var iter = 0; iter < 150; iter++)
        {
            var a = RandRegex(rng, 1, true);
            var b = RandRegex(rng, 1, true);
            var bld = new RegexBuilder();
            var e = bld.MkRegexAnd([a, b]);
            var rx = bld.ToRegex(e);
            var ra = Regex.New(a);
            var rb = Regex.New(b);
            // search all strings over the alphabet up to length 4 for a common one
            var found = false;
            var alpha = "abc1 ";
            for (var len = 0; len <= 4 && !found; len++)
            {
                var total = (int)Math.Pow(alpha.Length, len);
                for (var code = 0; code < total && !found; code++)
                {
                    var sb = new StringBuilder();
                    var c = code;
                    for (var i = 0; i < len; i++)
                    {
                        sb.Append(alpha[c % alpha.Length]);
                        c /= alpha.Length;
                    }
                    var s = sb.ToString();
                    if (ra.IsMatch(s) && rb.IsMatch(s))
                    {
                        found = true;
                        Assert.True(rx.IsMatch(s), $"({a}) & ({b}) should match '{s}'");
                    }
                }
            }
            if (found) Assert.False(rx.AlwaysEmpty(), $"({a}) & ({b}) is not empty");
        }
    }
}
