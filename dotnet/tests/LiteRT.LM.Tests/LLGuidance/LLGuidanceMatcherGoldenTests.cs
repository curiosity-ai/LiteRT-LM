// Golden tests for the llguidance stage-2 port (Earley parser, lark, JSON schema, Matcher) against the llguidance
// 1.9.1 wheel (tools/golden/make_llguidance_matcher_golden.py).

using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

/// <summary>Greedy longest-match tokenizer over a fixed vocabulary (the generator's Python <c>Tok</c>).</summary>
internal sealed class GreedyVocabEnv : ITokenizerEnv
{
    private readonly Dictionary<string, uint> _ids = [];
    private readonly int _max;

    public GreedyVocabEnv(IReadOnlyList<byte[]> words, uint eos)
    {
        TokTrie = TokTrie.From(new TokRxInfo((uint)words.Count, eos), words);
        for (var i = 0; i < words.Count; i++)
        {
            if (i == eos) continue;
            _ids.TryAdd(Convert.ToHexString(words[i]), (uint)i);
        }
        _max = words.Max(w => w.Length);
    }

    public TokTrie TokTrie { get; }

    /// <summary>
    /// Like the Python TokenizerWrapper over the generator's Tok: the valid UTF-8 prefix goes through the greedy
    /// longest match, an invalid tail through TokTrie.GreedyTokenize (Rust tokenize_with_greedy_fallback).
    /// </summary>
    public List<uint> TokenizeBytes(ReadOnlySpan<byte> s) =>
        TokTrie.TokenizeWithGreedyFallback(s, str => LongestMatch(Encoding.UTF8.GetBytes(str)));

    public List<uint> LongestMatch(ReadOnlySpan<byte> s)
    {
        var o = new List<uint>();
        var i = 0;
        while (i < s.Length)
        {
            var found = false;
            for (var n = Math.Min(_max, s.Length - i); n > 0; n--)
            {
                if (_ids.TryGetValue(Convert.ToHexString(s.Slice(i, n)), out var t))
                {
                    o.Add(t);
                    i += n;
                    found = true;
                    break;
                }
            }
            if (!found) throw new InvalidOperationException("untokenizable");
        }
        return o;
    }

    public List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s) => TokenizeBytes(s);

    public uint EosToken => TokTrie.EosToken;

    public bool TokenizeIsCanonical => true;
}

/// <summary>The Python LLMatcher semantics on top of <see cref="Matcher"/>.</summary>
internal sealed class PyMatcher
{
    public Matcher M;
    private readonly ITokenizerEnv _env;

    public PyMatcher(ParserFactory factory, string grammar)
    {
        _env = factory.TokEnv;
        M = Matcher.Create(() =>
            factory.CreateParserFromInit(GrammarInit.FromSerialized(TopLevelGrammar.FromLarkOrGrammarList(grammar)), 0, 0));
    }

    private PyMatcher(Matcher m, ITokenizerEnv env)
    {
        M = m;
        _env = env;
    }

    public PyMatcher DeepCopy() => new(M.DeepClone(), _env);

    public PyMatcher ShallowCopy() => new(M.Clone(), _env);

    public byte[] Bitmask()
    {
        SimpleVob v;
        if (M.IsError)
        {
            v = _env.TokTrie.EosTokenSet();
        }
        else
        {
            try
            {
                v = M.ComputeMaskOrEos();
            }
            catch (LLGuidanceException)
            {
                v = _env.TokTrie.EosTokenSet();
            }
        }
        var words = _env.TokTrie.VocabSize / 32 + 1; // llguidance.numpy allocate_token_bitmask: vocab_size // 32 + 1 words
        var bytes = new byte[words * 4];
        var src = v.AsSlice();
        for (var i = 0; i < words && i < src.Length; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 4), src[i]);
        return bytes;
    }

    public bool IsAccepting()
    {
        try
        {
            return M.IsAccepting();
        }
        catch (LLGuidanceException)
        {
            return false;
        }
    }

    public bool ConsumeTokens(uint[] toks)
    {
        try
        {
            M.ConsumeTokens(toks);
            return true;
        }
        catch (LLGuidanceException)
        {
            return false;
        }
    }

    public bool Rollback(int n)
    {
        try
        {
            M.Rollback(n);
            return true;
        }
        catch (LLGuidanceException)
        {
            return false;
        }
    }

    public static string? ShortErr(string? e)
    {
        if (e == null) return null;
        foreach (var cut in new[] { "\n<backtrace>", "\n<state>" })
        {
            var i = e.IndexOf(cut, StringComparison.Ordinal);
            if (i >= 0) e = e[..i];
        }
        return e;
    }
}

public class LLGuidanceMatcherGoldenTests
{
    private static string GoldenPath(string name) => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "llguidance", name);

    internal static JsonElement LoadGz(string name)
    {
        using var f = File.OpenRead(GoldenPath(name));
        using var gz = new GZipStream(f, CompressionMode.Decompress);
        return JsonDocument.Parse(gz).RootElement;
    }

    private static readonly Lazy<(GreedyVocabEnv Env, ParserFactory Factory)> Small = new(() =>
    {
        var root = JsonDocument.Parse(File.ReadAllText(GoldenPath("token_masks.json"))).RootElement;
        var vocab = root.GetProperty("vocab").EnumerateArray().Select(x => Convert.FromHexString(x.GetString()!)).ToList();
        var eos = (uint)vocab.Count;
        var words = new List<byte[]>(vocab) { (byte[])[0xFF, .. "<|eos|>"u8] };
        var env = new GreedyVocabEnv(words, eos);
        return (env, ParserFactory.NewSimple(env).Quiet());
    });

    internal static (GreedyVocabEnv Env, ParserFactory Factory) SmallVocab => Small.Value;

    private static string Md5(byte[] b) => Convert.ToHexStringLower(MD5.HashData(b))[..16];

    private static void CheckStep(string ctx, PyMatcher m, JsonElement step, List<string> failures, ref bool ok)
    {
        var bm = m.Bitmask();
        var got = Md5(bm);
        var exp = step.GetProperty("m").GetString()!;
        if (got != exp)
        {
            var extra = "";
            if (step.TryGetProperty("h", out var h))
            {
                var expb = Convert.FromHexString(h.GetString()!);
                var add = new List<int>();
                var miss = new List<int>();
                for (var i = 0; i < Math.Min(expb.Length, bm.Length) * 8; i++)
                {
                    var g = (bm[i / 8] >> (i % 8) & 1) != 0;
                    var e = (expb[i / 8] >> (i % 8) & 1) != 0;
                    if (g && !e) add.Add(i);
                    if (!g && e) miss.Add(i);
                }
                extra = $" len {bm.Length}/{expb.Length} extra=[{string.Join(",", add.Take(20))}] missing=[{string.Join(",", miss.Take(20))}]";
            }
            failures.Add($"{ctx}: mask {got} != {exp}{extra}");
            ok = false;
            return;
        }
        var acc = m.IsAccepting() ? 1 : 0;
        if (acc != step.GetProperty("a").GetInt32())
        {
            failures.Add($"{ctx}: accepting {acc} != {step.GetProperty("a").GetInt32()}");
            ok = false;
            return;
        }
        var stopped = m.M.IsStopped ? 1 : 0;
        if (stopped != step.GetProperty("s").GetInt32())
        {
            failures.Add($"{ctx}: stopped {stopped} != {step.GetProperty("s").GetInt32()}");
            ok = false;
            return;
        }
        var ff = m.M.ComputeFfTokens();
        var expFf = step.TryGetProperty("ff", out var f) ? f.EnumerateArray().Select(x => (uint)x.GetInt32()).ToList() : [];
        if (!ff.SequenceEqual(expFf))
        {
            failures.Add($"{ctx}: ff [{string.Join(",", ff)}] != [{string.Join(",", expFf)}]");
            ok = false;
            return;
        }
        if (step.TryGetProperty("e", out var ee) && !step.TryGetProperty("x", out _))
        {
            var err = PyMatcher.ShortErr(m.M.GetError());
            if (err != ee.GetString())
            {
                failures.Add($"{ctx}: error {err} != {ee.GetString()}");
                ok = false;
            }
        }
    }

    internal static void RunWalk(string ctx, PyMatcher m, JsonElement w, List<string> failures, ref int nSteps)
    {
        var steps = w.GetProperty("steps").EnumerateArray().ToList();
        var masks = new List<string>();
        var ok = true;
        for (var k = 0; k < steps.Count && ok; k++)
        {
            nSteps++;
            var step = steps[k];
            CheckStep($"{ctx} step {k}", m, step, failures, ref ok);
            if (!ok) break;
            masks.Add(step.GetProperty("m").GetString()!);
            if (step.TryGetProperty("t", out var t))
            {
                var tok = (uint)t.GetInt32();
                var consumed = m.ConsumeTokens([tok]);
                var expReject = step.TryGetProperty("x", out _);
                if (consumed == expReject)
                {
                    failures.Add($"{ctx} step {k}: consume({tok}) = {consumed}; error {PyMatcher.ShortErr(m.M.GetError())}");
                    return;
                }
                if (expReject)
                {
                    var err = PyMatcher.ShortErr(m.M.GetError());
                    var expErr = step.GetProperty("e").GetString();
                    if (err != expErr) failures.Add($"{ctx} step {k}: error\n{err}\n!=\n{expErr}");
                    return;
                }
            }
        }
        if (ok && w.TryGetProperty("rb", out var rb))
        {
            var n = rb.GetProperty("n").GetInt32();
            var r = m.Rollback(n);
            if ((r ? 1 : 0) != rb.GetProperty("ok").GetInt32())
            {
                failures.Add($"{ctx}: rollback({n}) = {r}, error {PyMatcher.ShortErr(m.M.GetError())}");
                return;
            }
            CheckStep($"{ctx} rollback {n}", m, rb, failures, ref ok);
        }
    }

    [Fact]
    public void MatcherCasesMatchUpstream()
    {
        var (env, factory) = SmallVocab;
        var root = LoadGz("matcher_cases.json.gz");
        var failures = new List<string>();
        int nCases = 0, nSteps = 0, nErr = 0, nWalks = 0;
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            nCases++;
            var g = c.GetProperty("g").GetString()!;
            var ctx = $"[{c.GetProperty("kind").GetString()}] {g.Replace("\n", "\\n")[..Math.Min(80, g.Length)]}";
            PyMatcher m;
            try
            {
                m = new PyMatcher(factory, g);
            }
            catch (Exception e)
            {
                failures.Add($"{ctx}: exception {e}");
                continue;
            }
            if (c.TryGetProperty("err", out var err))
            {
                nErr++;
                var got = PyMatcher.ShortErr(m.M.GetError());
                if (got != err.GetString()) failures.Add($"{ctx}: error\n{got}\n!=\n{err.GetString()}");
                continue;
            }
            if (m.M.GetError() is { } e2)
            {
                failures.Add($"{ctx}: unexpected error {PyMatcher.ShortErr(e2)}");
                continue;
            }
            foreach (var w in c.GetProperty("walks").EnumerateArray())
            {
                nWalks++;
                var wctx = w.TryGetProperty("input", out var inp) ? $"{ctx} input {RustFmt.DebugStr(inp.GetString()!)}" : $"{ctx} random walk";
                if (w.TryGetProperty("input", out var inp2))
                {
                    var toks = env.LongestMatch(Encoding.UTF8.GetBytes(inp2.GetString()!));
                    var expToks = w.GetProperty("tokens").EnumerateArray().Select(x => (uint)x.GetInt32()).ToList();
                    Assert.Equal(expToks, toks);
                }
                var wm = new PyMatcher(factory, g);
                RunWalk(wctx, wm, w, failures, ref nSteps);
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(400)));
        Assert.True(nCases > 300 && nSteps > 5000 && nErr > 50 && nWalks > 1000, $"{nCases} {nSteps} {nErr} {nWalks}");
    }
}
