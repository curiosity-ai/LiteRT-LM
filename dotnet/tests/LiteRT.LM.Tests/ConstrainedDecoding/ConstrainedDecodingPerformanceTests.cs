// Per-token overhead of LLGuidance constrained decoding on the host path (ConstrainedDecoder over LlgConstraint): the
// mask of each step (llguidance's compute_mask, copied into the state's mask buffer), its application to a 128000-float
// logits row, and the state advance (llg_clone_constraint + commit_token), like DecodeOneStep does per token.
using System.Diagnostics;
using System.Text;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.LLGuidance;
using Xunit;
using Xunit.Abstractions;
using LlgHandle = LiteRT.LM.LLGuidance.LlgConstraint;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class ConstrainedDecodingPerformanceTests(ITestOutputHelper output)
{
    /// <summary>The ~128k-token vocabulary of LLGuidanceMatcherTests.JsonSchemaMaskPerformance: the runtime testdata BPE
    /// vocabulary plus deterministic random words.</summary>
    private static LlgTokenizer Vocabulary128k(out int vocabSize)
    {
        var path = Path.Combine(TestData.Root, "runtime", "components", "testdata", "tokenizer.json");
        var hf = Tokenizer.HuggingFaceTokenizer.CreateFromFile(path);
        var baseTok = LlgTokenizer.Create(new LlgTokenizerInit
        {
            TokenizerJson = File.ReadAllText(path),
            VocabSize = (uint)hf.VocabSize,
            TokEos = 0,
            UseApproximateGreedyTokenizeFn = true,
        });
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
        global::LiteRT.LM.LLGuidance.TokTrie.TokTrie? trie = null;
        var tok = LlgTokenizer.Create(new LlgTokenizerInit { TokenBytes = words, TokEos = 0, TokenizeFn = bytes => trie!.GreedyTokenize(bytes) });
        trie = tok.TokTrie;
        vocabSize = words.Count;
        return tok;
    }

    [Fact]
    public void PerTokenOverhead128kVocabulary()
    {
        var tok = Vocabulary128k(out int vocabSize);
        const string schema = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}," +
                              "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"name\",\"age\",\"tags\"]," +
                              "\"additionalProperties\":false}";
        var handle = LlgHandle.NewJson(new LlgConstraintInit(tok) { LogStderrLevel = 0 }, schema);
        Assert.Null(handle.Error);
        var constraint = new Components.ConstrainedDecoding.LlgConstraint(handle, vocabSize, [0]);
        var toks = tok.TokTrie.GreedyTokenize(Encoding.UTF8.GetBytes("{\"name\": \"Bob Smith\", \"age\": 42, \"tags\": [\"alpha\", \"beta gamma\"]}"));
        var logits = new float[vocabSize];

        // One decode: per step the decoder masks the logits, then advances with the sampled (here: the text's) token.
        (double MsPerToken, long BytesPerToken) Decode(int reps)
        {
            double best = double.MaxValue;
            long bytes = 0;
            for (int rep = 0; rep < reps; rep++)
            {
                var decoder = new ConstrainedDecoder(constraint, 1);
                long before = GC.GetAllocatedBytesForCurrentThread();
                var sw = Stopwatch.StartNew();
                foreach (uint t in toks)
                {
                    Array.Fill(logits, 1.0f);
                    decoder.ProcessLogits(logits, 1, vocabSize);
                    Assert.False(float.IsNegativeInfinity(logits[t]));
                    decoder.UpdateState([(int)t]);
                }
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds / toks.Count);
                bytes = (GC.GetAllocatedBytesForCurrentThread() - before) / toks.Count;
            }
            return (best, bytes);
        }

        // The mask application alone (a mask in the middle of the JSON, mostly disallowed tokens).
        double ApplyOnly(int reps)
        {
            var state = constraint.Start();
            for (int i = 0; i < 3; i++)
            {
                constraint.ComputeMask(state);
                state = constraint.ComputeNext(state, (int)toks[i]);
            }
            var mask = constraint.ComputeMask(state)!;
            double best = double.MaxValue;
            for (int rep = 0; rep < reps; rep++)
            {
                Array.Fill(logits, 1.0f);
                var sw = Stopwatch.StartNew();
                mask.Apply(logits);
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
            }
            return best;
        }

        Decode(150); // Tiered JIT warm-up.
        var (ms, bytesPerToken) = Decode(20);
        double applyMs = ApplyOnly(200);
        output.WriteLine($"constrained decoding over {vocabSize} tokens: {ms * 1000:F0} us/token (mask apply {applyMs * 1000:F1} us), " +
            $"{bytesPerToken} bytes allocated/token ({toks.Count} tokens)");
        Assert.True(ms < 50, $"{ms} ms/token");
    }
}
