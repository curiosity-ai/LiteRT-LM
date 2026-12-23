// Matcher-level tests of the llguidance stage-2 port: the stage-1 token_masks.json {llg, naive} steps reproduced by
// the full Matcher, a real BPE tokenizer (HF tokenizer.json + LiteRT.LM's HuggingFaceTokenizer) against the 1.9.1
// wheel, randomized properties (mask subset of the plain trie walk, masked tokens consumable, rollback, clone), and
// the LlgConstraint facade (the llg_* C API equivalent LiteRT-LM uses).

using System.Diagnostics;
using System.Text;
using System.Text.Json;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;
using LiteRT.LM.Tokenizer;
using Xunit;
using Xunit.Abstractions;

namespace LiteRT.LM.Tests.LLGuidance;

public class LLGuidanceMatcherTests(ITestOutputHelper output)
{
    private static string GoldenPath(string name) => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "llguidance", name);

    private static byte[] Hex(string s) => Convert.FromHexString(s);

    [Fact]
    public void TokenMasksLlgStepsReproducedByMatcher()
    {
        var (env, factory) = LLGuidanceMatcherGoldenTests.SmallVocab;
        var root = JsonDocument.Parse(File.ReadAllText(GoldenPath("token_masks.json"))).RootElement;
        var nBytes = ((int)env.TokTrie.VocabSize + 7) / 8;
        int nSteps = 0, nLlg = 0;
        var failures = new List<string>();
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            var rx = c.GetProperty("rx").GetString()!;
            var m = new PyMatcher(factory, TopLevelGrammar.FromRegex(rx).ToJson().ToJsonString());
            Assert.Null(m.M.GetError());
            var steps = c.GetProperty("steps").EnumerateArray().ToList();
            for (var k = 0; k < steps.Count; k += 2)
            {
                nSteps++;
                string exp;
                if (steps[k].ValueKind == JsonValueKind.String)
                {
                    exp = steps[k].GetString()!;
                }
                else
                {
                    exp = steps[k].GetProperty("llg").GetString()!;
                    nLlg++;
                }
                var got = Convert.ToHexStringLower(m.Bitmask().AsSpan(0, nBytes));
                if (got != exp)
                {
                    failures.Add($"{rx} step {k / 2}");
                    break;
                }
                if (k + 1 < steps.Count) Assert.True(m.ConsumeTokens([(uint)steps[k + 1].GetInt32()]), m.M.GetError());
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
        Assert.True(nSteps > 500 && nLlg >= 20, $"{nSteps} {nLlg}");
    }

    private static readonly Lazy<LlgTokenizer> RealTok = new(() =>
    {
        var path = Path.Combine(TestData.Root, "runtime", "components", "testdata", "tokenizer.json");
        var hf = HuggingFaceTokenizer.CreateFromFile(path);
        return LlgTokenizer.Create(new LlgTokenizerInit
        {
            TokenizerJson = File.ReadAllText(path),
            VocabSize = (uint)hf.VocabSize,
            TokEos = 0,
            TokenizeAssumesString = true,
            TokenizeFn = bytes => hf.TextToTokenIds(Encoding.UTF8.GetString(bytes)).Select(i => (uint)i).ToList(),
        });
    });

    [Fact]
    public void RealTokenizerMatchesUpstream()
    {
        var tok = RealTok.Value;
        var root = LLGuidanceMatcherGoldenTests.LoadGz("matcher_real_tok.json.gz");
        Assert.Equal(root.GetProperty("vocab_size").GetInt32(), (int)tok.TokTrie.VocabSize);
        var factory = tok.Factory.Quiet();
        var failures = new List<string>();
        var nSteps = 0;
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            var g = c.GetProperty("g").GetString()!;
            foreach (var w in c.GetProperty("walks").EnumerateArray())
            {
                var m = new PyMatcher(factory, g);
                Assert.Null(m.M.GetError());
                LLGuidanceMatcherGoldenTests.RunWalk(g[..Math.Min(60, g.Length)], m, w, failures, ref nSteps);
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(20)));
        Assert.True(nSteps > 50, $"{nSteps}");
    }

    private static readonly string[] PropertyGrammars =
    [
        "start: /[a-z]+/ \" \" /[0-9]{1,3}/",
        "start: item+\nitem: \"(\" /[a-c]*/ \")\" | \"x\"",
        "%ignore /[ \\t]+/\nstart: expr\nexpr: term ((\"+\"|\"-\") term)*\nterm: NUMBER | \"(\" expr \")\"\nNUMBER: /[0-9]+/",
        "start: %json { \"type\": \"object\", \"properties\": { \"a\": { \"type\": \"integer\" }, \"b\": { \"type\": \"array\", \"items\": { \"type\": \"string\" } } }, \"required\": [\"a\"] }",
        "start: %json { \"enum\": [\"red\", \"green\", 17, null] }",
        "start: \"hello\" | \"help\" | \"helium\" /[a-z]*/",
    ];

    [Fact]
    public void RandomizedMaskProperties()
    {
        var (env, factory) = LLGuidanceMatcherGoldenTests.SmallVocab;
        var trie = env.TokTrie;
        var rng = new Random(42);
        var nChecked = 0;
        foreach (var g in PropertyGrammars)
        {
            for (var walk = 0; walk < 4; walk++)
            {
                var m = new PyMatcher(factory, g);
                Assert.Null(m.M.GetError());
                var masks = new List<byte[]>();
                var taken = new List<uint>();
                for (var step = 0; step < 15 && !m.M.IsStopped; step++)
                {
                    var mask = m.Bitmask();
                    masks.Add(mask);
                    var allowed = Enumerable.Range(0, (int)trie.VocabSize).Where(i => (mask[i / 8] >> (i % 8) & 1) != 0).Select(i => (uint)i).ToList();
                    Assert.NotEmpty(allowed);
                    // every allowed token (a sample of them) can be consumed; clones agree with the original
                    foreach (var t in allowed.OrderBy(_ => rng.Next()).Take(12))
                    {
                        var c = m.DeepCopy();
                        if (t == trie.EosToken)
                        {
                            Assert.True(c.IsAccepting() || m.M.IsStopped);
                            continue;
                        }
                        Assert.True(c.ConsumeTokens([t]), $"{g}: masked token {t} rejected: {c.M.GetError()}");
                        nChecked++;
                    }
                    var nonEos = allowed.Where(t => t != trie.EosToken).ToList();
                    if (nonEos.Count == 0) break;
                    var tok = nonEos[rng.Next(nonEos.Count)];
                    var shallow = m.ShallowCopy();
                    Assert.True(m.ConsumeTokens([tok]));
                    Assert.True(shallow.ConsumeTokens([tok]));
                    Assert.Equal(m.Bitmask(), shallow.Bitmask());
                    taken.Add(tok);
                }
                // rollback restores the earlier masks exactly
                for (var back = 1; back <= Math.Min(3, taken.Count); back++)
                {
                    Assert.True(m.Rollback(1), m.M.GetError());
                    Assert.Equal(masks[taken.Count - back], m.Bitmask());
                }
            }
        }
        Assert.True(nChecked > 200, $"{nChecked}");
    }

    [Fact]
    public void RandomizedRegexMaskIsSubsetOfTrieWalk()
    {
        var (env, factory) = LLGuidanceMatcherGoldenTests.SmallVocab;
        var trie = env.TokTrie;
        var rng = new Random(7);
        string[] regexes = ["[a-z]{2,5}[0-9]*", "(ab|ac|b)+c?", "\\w+@\\w+\\.com", "[0-9]+(\\.[0-9]+)?", "(foo|bar|baz) [a-z ]{0,8}"];
        var nSteps = 0;
        foreach (var rxs in regexes)
        {
            var rx = Regex.New(rxs);
            for (var walk = 0; walk < 5; walk++)
            {
                var m = new PyMatcher(factory, TopLevelGrammar.FromRegex(rxs).ToJson().ToJsonString());
                var state = rx.InitialState();
                for (var step = 0; step < 10; step++)
                {
                    var set = trie.AllocTokenSet();
                    var rec = new RegexRecognizer(rx, state);
                    trie.AddBias(ref rec, set, []);
                    if (rx.IsAccepting(state)) set.AllowToken(trie.EosToken);
                    var mask = m.Bitmask();
                    var allowed = new List<uint>();
                    for (var i = 0; i < trie.VocabSize; i++)
                    {
                        if ((mask[i / 8] >> (i % 8) & 1) == 0) continue;
                        Assert.True(set.IsAllowed((uint)i), $"{rxs}: token {i} in mask but not in trie walk");
                        if (i != trie.EosToken) allowed.Add((uint)i);
                    }
                    nSteps++;
                    if (allowed.Count == 0) break;
                    var t = allowed[rng.Next(allowed.Count)];
                    Assert.True(m.ConsumeTokens([t]));
                    state = rx.TransitionBytes(state, trie.Token(t));
                }
            }
        }
        Assert.True(nSteps > 50);
    }

    // ---- LlgConstraint facade ----

    private static LlgTokenizer SmallLlgTokenizer()
    {
        var (env, _) = LLGuidanceMatcherGoldenTests.SmallVocab;
        var words = Enumerable.Range(0, (int)env.TokTrie.VocabSize).Select(i => env.TokTrie.Token((uint)i).ToArray()).ToList();
        return LlgTokenizer.Create(new LlgTokenizerInit
        {
            TokenBytes = words,
            TokEos = env.TokTrie.EosToken,
            TokenizeFn = bytes => env.TokenizeBytes(bytes),
        });
    }

    [Fact]
    public void LlgConstraintFollowsMatcher()
    {
        var (env, factory) = LLGuidanceMatcherGoldenTests.SmallVocab;
        var tok = SmallLlgTokenizer();
        const string schema = "{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"],\"additionalProperties\":false}";
        var init = new LlgConstraintInit(tok) { LogStderrLevel = 0 };
        var c = LlgConstraint.NewJson(init, schema);
        Assert.Null(c.Error);
        var reference = new PyMatcher(factory, TopLevelGrammar.FromJsonSchema(LiteRT.LM.LLGuidance.Json.JsonUtil.Parse(schema)).ToJson().ToJsonString());
        var text = env.LongestMatch("{\"n\":42}"u8);
        LlgConstraint? snapshot = null;
        foreach (var t in text)
        {
            Assert.False(c.IsStopped);
            Assert.True(c.ComputeMask(out var mr));
            Assert.False(mr.IsStop);
            Assert.NotNull(mr.SampleMask);
            var exp = reference.Bitmask();
            for (var i = 0; i < env.TokTrie.VocabSize; i++)
                Assert.Equal((exp[i / 8] >> (i % 8) & 1) != 0, mr.SampleMask!.IsAllowed((uint)i));
            Assert.True(mr.SampleMask!.IsAllowed(t));
            snapshot ??= c.Clone();
            Assert.True(c.CommitToken(t, out var cr), c.Error);
            Assert.False(cr.IsStop);
            Assert.Equal([t], cr.Tokens);
            Assert.True(reference.ConsumeTokens([t]));
        }
        // the object is complete: the constraint stops (or only allows EOS, which then stops it)
        Assert.True(c.ComputeMask(out var last));
        if (!last.IsStop)
        {
            Assert.True(last.SampleMask!.IsAllowed(env.TokTrie.EosToken));
            Assert.Equal(1, last.SampleMask.NumSet());
            Assert.True(c.CommitToken(env.TokTrie.EosToken, out _));
            Assert.True(c.ComputeMask(out last));
        }
        Assert.True(last.IsStop);
        Assert.Null(last.SampleMask);
        Assert.True(c.IsStopped);
        Assert.True(reference.M.IsStopped || reference.IsAccepting());

        // the clone taken after the first mask continues independently
        Assert.False(snapshot!.IsStopped);
        Assert.True(snapshot.CommitToken(text[0], out _));
        Assert.True(snapshot.ComputeMask(out var m2));
        Assert.NotNull(m2.SampleMask);
    }

    [Fact]
    public void LlgConstraintErrors()
    {
        var tok = SmallLlgTokenizer();
        var init = new LlgConstraintInit(tok) { LogStderrLevel = 0 };
        var bad = LlgConstraint.NewLark(init, "start: foo");
        Assert.NotNull(bad.Error);
        Assert.True(bad.IsStopped);
        Assert.False(bad.ComputeMask(out _));
        Assert.False(bad.CommitToken(0, out _));
        Assert.Null(bad.Inner);

        var c = LlgConstraint.NewRegex(init, "ab");
        Assert.Null(c.Error);
        Assert.True(c.ComputeMask(out var mr));
        var disallowed = Enumerable.Range(0, (int)tok.TokTrie.VocabSize).Select(i => (uint)i).First(i => !mr.SampleMask!.IsAllowed(i));
        Assert.False(c.CommitToken(disallowed, out _));
        Assert.NotNull(c.Error);
        Assert.True(c.IsStopped);
        Assert.False(c.ComputeMask(out _));
        var clone = c.Clone();
        Assert.Equal(c.Error, clone.Error);

        Assert.Throws<LLGuidanceException>(() => LlgTokenizer.Create(new LlgTokenizerInit { TokenBytes = [[1]], TokEos = 0 }));
        Assert.Equal("EOS token ID 5 is out of range (vocab_size=1)",
            Assert.Throws<LLGuidanceException>(() => LlgTokenizer.Create(new LlgTokenizerInit
            {
                TokenBytes = [[1]], TokEos = 5, UseApproximateGreedyTokenizeFn = true,
            })).Message);
    }

    [Fact]
    public void JsonSchemaMaskPerformance()
    {
        // ~128k-token vocabulary: the real 49k BPE vocabulary plus random multi-byte words.
        var baseTok = RealTok.Value;
        // deterministic LCG so tools/golden/bench_llguidance_wheel.py builds the same vocabulary
        var x = 3UL;
        int Next(int n)
        {
            x = unchecked(x * 6364136223846793005UL + 1442695040888963407UL);
            return (int)((x >> 33) % (ulong)n);
        }
        var words = Enumerable.Range(0, (int)baseTok.TokTrie.VocabSize).Select(i => baseTok.TokTrie.Token((uint)i).ToArray()).ToList();
        const string alpha = "abcdefghijklmnopqrstuvwxyz _\"{}:,0123456789ABCDEFGHIJ";
        while (words.Count < 128_000)
            words.Add(Encoding.UTF8.GetBytes(new string(Enumerable.Range(0, 2 + Next(7)).Select(_ => alpha[Next(alpha.Length)]).ToArray())));
        TokTrie? trie = null;
        var tok = LlgTokenizer.Create(new LlgTokenizerInit
        {
            TokenBytes = words,
            TokEos = 0,
            TokenizeFn = bytes => trie!.GreedyTokenize(bytes),
        });
        trie = tok.TokTrie;
        const string schema = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}," +
                              "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"name\",\"age\",\"tags\"]," +
                              "\"additionalProperties\":false}";
        var init = new LlgConstraintInit(tok) { LogStderrLevel = 0 };
        var text = "{\"name\": \"Bob Smith\", \"age\": 42, \"tags\": [\"alpha\", \"beta gamma\"]}";
        var toks = tok.TokTrie.GreedyTokenize(Encoding.UTF8.GetBytes(text));
        // cold: a new constraint per walk (lexer DFA built lazily during the walk, like the wheel benchmark);
        // warm: clones of one constraint (LiteRT-LM's Start() clones a prototype, sharing the lexer DFA cache)
        var proto = LlgConstraint.NewJson(init, schema);
        Assert.Null(proto.Error);
        double Walk(bool warm, int reps)
        {
            var best = double.MaxValue;
            for (var rep = 0; rep < reps; rep++)
            {
                var c = warm ? proto.Clone() : LlgConstraint.NewJson(init, schema);
                var sw = Stopwatch.StartNew();
                foreach (var t in toks)
                {
                    Assert.True(c.ComputeMask(out var mr), c.Error);
                    Assert.True(mr.SampleMask!.IsAllowed(t));
                    Assert.True(c.CommitToken(t, out _), c.Error);
                }
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds / toks.Count);
            }
            return best;
        }
        Walk(false, 150); // tiered JIT warm-up (CLAUDE.md: the first ~100 invokes are slower)
        var cold = Walk(false, 20);
        var warmMs = Walk(true, 20);
        output.WriteLine($"JSON schema mask over {words.Count} tokens: cold {cold * 1000:F0} us/mask, warm {warmMs * 1000:F0} us/mask ({toks.Count} masks)");
        // the 1.9.1 wheel on the same setup (tools/golden/bench_llguidance_wheel.py) takes ~0.06 ms/mask cold here
        Assert.True(cold < 50 && warmMs < 50, $"{cold} {warmMs} ms/mask");
    }
}
