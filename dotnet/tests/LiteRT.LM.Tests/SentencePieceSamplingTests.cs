// Tests of the SentencePiece port's n-best and sampling encodings and extra options against the sentencepiece 0.2.2
// wheel (the version LiteRT-LM pins), recorded by tools/golden/make_sentencepiece_sampling_golden.py on
// runtime/components/testdata/sentencepiece.model (unigram) and gemma3_sentencepiece.model (BPE).
// Deterministic results are compared exactly (scores and entropies to 1e-4). Sampled results cannot be compared draw
// by draw (upstream's absl::BitGen is salted per process even when seeded, see SentencePieceRandom.cs): the sampled
// distributions are checked against the exact ones, computed from the n-best enumeration of all segmentations, and
// against the wheel's empirical frequencies; the port's seeded sampling is checked to be deterministic.
using System.Text.Json;
using LiteRT.LM.Tokenizer.SentencePiece;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SentencePieceSamplingTests
{
    private static readonly Lazy<JsonDocument> Golden = new(() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(SentencePieceGoldenTests.GoldenDir, "sentencepiece_sampling.json"))));

    private static JsonElement Unigram => Golden.Value.RootElement.GetProperty("unigram");
    private static JsonElement Bpe => Golden.Value.RootElement.GetProperty("bpe");

    private static SentencePieceProcessor LoadUnigram() =>
        SentencePieceProcessor.Load(Path.Combine(TestData.Root, "runtime", "components", "testdata", "sentencepiece.model"));

    private static SentencePieceProcessor LoadBpe() =>
        SentencePieceProcessor.Load(Path.Combine(TestData.Root, "runtime", "components", "testdata", "gemma3_sentencepiece.model"));

    private static int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
    private static string[] Strings(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetString()!)];
    private static string Key(IEnumerable<int> ids) => string.Join(" ", ids);

    private static bool Close(double expected, double actual, double tolerance = 1e-4) =>
        Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected));

    [Fact]
    public void EncodeExtraOptionsMatchUpstream()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("encode").EnumerateArray())
        {
            sp.SetEncodeExtraOptions(c.GetProperty("options").GetString()!);
            string text = c.GetProperty("text").GetString()!;
            Assert.Equal(Ints(c.GetProperty("ids")), sp.Encode(text));
            Assert.Equal(Strings(c.GetProperty("pieces")), sp.EncodeAsPieces(text));
        }
    }

    [Fact]
    public void DecodeExtraOptionsMatchUpstream()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("decode").EnumerateArray())
        {
            sp.SetDecodeExtraOptions(c.GetProperty("options").GetString()!);
            Assert.Equal(c.GetProperty("text_from_ids").GetString(), sp.Decode(Ints(c.GetProperty("ids"))));
            Assert.Equal(c.GetProperty("text_from_pieces").GetString(), sp.DecodePieces(Strings(c.GetProperty("pieces"))));
        }
    }

    [Fact]
    public void InvalidExtraOptionFailsAndKeepsTheOptionsBeforeIt()
    {
        var sp = LoadUnigram();
        var e = Assert.Throws<SentencePieceException>(() => sp.SetEncodeExtraOptions("bos:foo:eos"));
        Assert.Contains("option \"foo\" is not available.", e.Message);
        // Like upstream's ParseExtraOptions, which fills the options as it parses them.
        Assert.Equal([sp.BosId, .. LoadUnigram().Encode("hi")], sp.Encode("hi"));
        sp.SetEncodeExtraOptions("");
        Assert.Equal(LoadUnigram().Encode("hi"), sp.Encode("hi"));
    }

    [Fact]
    public void NBestEncodeMatchesUpstream()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("nbest").EnumerateArray())
        {
            sp.SetEncodeExtraOptions(c.GetProperty("options").GetString()!);
            string text = c.GetProperty("text").GetString()!;
            int nbestSize = c.GetProperty("nbest_size").GetInt32();
            var expectedIds = c.GetProperty("ids").EnumerateArray().Select(Ints).ToList();
            var withScores = sp.NBestEncodeWithScores(text, nbestSize);
            Assert.Equal(expectedIds.Count, withScores.Count);
            for (int i = 0; i < expectedIds.Count; i++) Assert.Equal(expectedIds[i], withScores[i].Ids);
            var scores = c.GetProperty("scores").EnumerateArray().Select(x => x.GetDouble()).ToArray();
            for (int i = 0; i < scores.Length; i++)
                Assert.True(Close(scores[i], withScores[i].Score), $"{text} #{i}: {withScores[i].Score} vs {scores[i]}");
            Assert.Equal(expectedIds.Select(Key), sp.NBestEncode(text, nbestSize).Select(Key));
            var expectedPieces = c.GetProperty("pieces").EnumerateArray().Select(Strings).ToList();
            Assert.Equal(expectedPieces.Select(p => string.Join("|", p)), sp.NBestEncodeAsPieces(text, nbestSize).Select(p => string.Join("|", p)));
        }
    }

    [Fact]
    public void SampleEncodeWithNBestSizeZeroOrOneIsTheBestEncoding()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("sample_best").EnumerateArray())
            Assert.Equal(Ints(c.GetProperty("ids")),
                sp.SampleEncode(c.GetProperty("text").GetString()!, c.GetProperty("nbest_size").GetInt32(), c.GetProperty("alpha").GetSingle()));
    }

    [Fact]
    public void CalculateEntropyMatchesUpstream()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("entropy").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            float alpha = c.GetProperty("alpha").GetSingle();
            double expected = c.GetProperty("entropy").GetDouble();
            float entropy = sp.CalculateEntropy(text, alpha);
            Assert.True(Close(expected, entropy), $"{text} alpha {alpha}: {entropy} vs {expected}");
        }
    }

    [Fact]
    public void ArgumentChecks()
    {
        var sp = LoadUnigram();
        Assert.Contains("nbest_size must be nbest_size <= 512", Assert.Throws<SentencePieceException>(() => sp.NBestEncode("a", 513)).Message);
        Assert.Throws<SentencePieceException>(() => sp.SampleEncode("a", -1, -0.5f));
        Assert.Throws<SentencePieceException>(() => sp.SampleEncode("a", -1, float.NaN));
        Assert.Throws<SentencePieceException>(() => sp.SampleEncodeAndScore("a", -1, 0.5f, false, false));
        // include_best needs sampling without replacement.
        Assert.Contains("SampleEncodeAndScore returns empty result.",
            Assert.Throws<SentencePieceException>(() => sp.SampleEncodeAndScore("a", 2, 0.5f, wor: false, includeBest: true)).Message);
        // BPE has no n-best encodings, no scored samples and no entropy.
        var bpe = LoadBpe();
        Assert.Contains("NBestEncode is not available", Assert.Throws<SentencePieceException>(() => bpe.NBestEncode("a", 2)).Message);
        Assert.Contains("SampleEncodeAndScore is not available",
            Assert.Throws<SentencePieceException>(() => bpe.SampleEncodeAndScore("a", 2, 0.5f, true, true)).Message);
        Assert.Contains("CalculateEntropy is not available", Assert.Throws<SentencePieceException>(() => bpe.CalculateEntropy("a", 0.5f)).Message);
    }

    // The exact distribution of the segmentations of `text` (the n-best enumeration of all of them, scores smoothed by
    // alpha), or of its `nbestSize` best ones: id sequence -> probability.
    private static Dictionary<string, double> ExactDistribution(SentencePieceProcessor sp, string text, float alpha, int nbestSize)
    {
        var all = sp.NBestEncodeWithScores(text, nbestSize < 0 ? 512 : nbestSize);
        Assert.True(nbestSize > 0 || all.Count < 512, "the enumeration must cover every segmentation");
        double max = all.Max(a => (double)alpha * a.Score);
        double z = all.Sum(a => Math.Exp(alpha * a.Score - max));
        return all.ToDictionary(a => Key(a.Ids), a => Math.Exp(alpha * a.Score - max) / z);
    }

    // The frequency of `observed` among `n` draws is within 5 standard deviations (plus 2e-3) of `p`.
    private static void AssertFrequency(double p, double observed, int n, string what)
    {
        double sigma = Math.Sqrt(Math.Max(p * (1 - p), 1e-12) / n);
        Assert.True(Math.Abs(observed - p) <= 5 * sigma + 2e-3, $"{what}: frequency {observed} vs {p} (sigma {sigma})");
    }

    private static Dictionary<string, double> Frequencies(Func<List<int>> draw, int n, out double meanLength)
    {
        var counts = new Dictionary<string, int>();
        long length = 0;
        for (int i = 0; i < n; i++)
        {
            var ids = draw();
            length += ids.Count;
            string k = Key(ids);
            counts[k] = counts.GetValueOrDefault(k) + 1;
        }
        meanLength = (double)length / n;
        return counts.ToDictionary(c => c.Key, c => (double)c.Value / n);
    }

    [Fact]
    public void SampleEncodeDistributionsMatchUpstream()
    {
        var sp = LoadUnigram();
        SentencePieceRandom.SetRandomGeneratorSeed(1234);
        try
        {
            foreach (var c in Unigram.GetProperty("distributions").EnumerateArray())
            {
                string text = c.GetProperty("text").GetString()!;
                float alpha = c.GetProperty("alpha").GetSingle();
                int nbestSize = c.GetProperty("nbest_size").GetInt32();
                int draws = c.GetProperty("draws").GetInt32();
                string what = $"{text} alpha {alpha} nbest {nbestSize}";
                var exact = ExactDistribution(sp, text, alpha, nbestSize);
                var ours = Frequencies(() => sp.SampleEncode(text, nbestSize, alpha), draws, out double meanLength);
                // Every sample is a segmentation of the text, drawn with its exact probability, like the wheel's.
                Assert.All(ours.Keys, k => Assert.True(exact.ContainsKey(k), $"{what}: {k} is not a segmentation"));
                var frequencies = c.GetProperty("frequencies");
                foreach (var e in frequencies.GetProperty("top").EnumerateObject())
                {
                    Assert.True(exact.ContainsKey(e.Name), $"{what}: the wheel's {e.Name} is not a segmentation");
                    AssertFrequency(exact[e.Name], e.Value.GetDouble(), draws, $"{what} (wheel) {e.Name}");
                    AssertFrequency(exact[e.Name], ours.GetValueOrDefault(e.Name), draws, $"{what} (port) {e.Name}");
                }
                double exactMean = exact.Sum(e => e.Value * e.Key.Split(' ').Length);
                double sd = Math.Sqrt(exact.Sum(e => e.Value * Math.Pow(e.Key.Split(' ').Length - exactMean, 2)) / draws);
                Assert.True(Math.Abs(meanLength - exactMean) <= 5 * sd + 1e-3, $"{what}: mean length {meanLength} vs {exactMean}");
                Assert.True(Math.Abs(frequencies.GetProperty("mean_length").GetDouble() - exactMean) <= 5 * sd + 1e-3, what);
            }
        }
        finally
        {
            SentencePieceRandom.SetRandomGeneratorSeed(SentencePieceRandom.DefaultSeed);
        }
    }

    [Fact]
    public void SampleEncodeAndScoreMatchesUpstream()
    {
        var sp = LoadUnigram();
        foreach (var c in Unigram.GetProperty("sample_and_score").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            float alpha = c.GetProperty("alpha").GetSingle();
            var exact = ExactDistribution(sp, text, alpha, -1);
            if (!c.GetProperty("wor").GetBoolean())
            {
                // The score of a sample is its log probability: equal to upstream's for the same segmentation, and to
                // the exact one.
                var upstream = c.GetProperty("scores").EnumerateObject().ToDictionary(e => e.Name, e => e.Value.GetDouble());
                var samples = sp.SampleEncodeAndScore(text, 200, alpha, wor: false, includeBest: false);
                Assert.Equal(200, samples.Count);
                int shared = 0;
                foreach (var (ids, score) in samples)
                {
                    string k = Key(ids);
                    Assert.True(Close(Math.Log(exact[k]), score, 1e-3), $"{text} {k}: {score} vs {Math.Log(exact[k])}");
                    if (upstream.TryGetValue(k, out double u))
                    {
                        Assert.True(Close(u, score), $"{text} {k}: {score} vs upstream {u}");
                        shared++;
                    }
                }
                Assert.True(shared > 0);
                foreach (var (k, u) in upstream) Assert.True(Close(Math.Log(exact[k]), u, 1e-3), $"{text} upstream {k}");
            }
            else
            {
                // Without replacement, with the best: the Viterbi segmentation first with 0, then distinct samples with
                // the logs of their inclusion probabilities.
                var samples = sp.SampleEncodeAndScore(text, 8, alpha, wor: true, includeBest: true);
                Assert.Equal(c.GetProperty("count").GetInt32(), samples.Count);
                Assert.Equal(c.GetProperty("first").GetString(), Key(samples[0].Ids));
                Assert.Equal(0.0f, samples[0].Score);
                Assert.Equal(samples.Count, samples.Select(s => Key(s.Ids)).Distinct().Count());
                foreach (var (ids, score) in samples.Skip(1))
                {
                    Assert.True(exact.ContainsKey(Key(ids)));
                    Assert.True(score <= 0, $"{text}: inclusion log probability {score}");
                }
            }
        }
    }

    [Fact]
    public void BpeDropoutMatchesUpstream()
    {
        var sp = LoadBpe();
        foreach (var c in Bpe.GetProperty("dropout_all").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            // alpha 1 drops every merge (characters, byte fallback); alpha 0 is the deterministic encoding.
            Assert.Equal(Ints(c.GetProperty("ids")), sp.SampleEncode(text, -1, 1.0f));
            Assert.Equal(Ints(c.GetProperty("alpha0")), sp.SampleEncode(text, -1, 0.0f));
            Assert.Equal(sp.Encode(text), sp.SampleEncode(text, -1, 0.0f));
        }
        SentencePieceRandom.SetRandomGeneratorSeed(99);
        try
        {
            foreach (var c in Bpe.GetProperty("distributions").EnumerateArray())
            {
                string text = c.GetProperty("text").GetString()!;
                float alpha = c.GetProperty("alpha").GetSingle();
                int draws = c.GetProperty("draws").GetInt32();
                var ours = Frequencies(() => sp.SampleEncode(text, -1, alpha), draws, out double meanLength);
                var frequencies = c.GetProperty("frequencies");
                foreach (var e in frequencies.GetProperty("top").EnumerateObject())
                {
                    // Two empirical frequencies: the variance of their difference is twice a sample's.
                    double p = e.Value.GetDouble(), observed = ours.GetValueOrDefault(e.Name);
                    double sigma = Math.Sqrt(2 * Math.Max(p * (1 - p), 1e-12) / draws);
                    Assert.True(Math.Abs(observed - p) <= 5 * sigma + 2e-3, $"{text} alpha {alpha} {e.Name}: {observed} vs upstream {p}");
                }
                Assert.True(Math.Abs(meanLength - frequencies.GetProperty("mean_length").GetDouble()) <= 0.05,
                    $"{text} alpha {alpha}: mean length {meanLength} vs {frequencies.GetProperty("mean_length").GetDouble()}");
                // Every sample decodes to the text.
                Assert.All(ours.Keys, k => Assert.Equal(text, sp.Decode(k.Split(' ').Select(int.Parse).ToArray())));
            }
        }
        finally
        {
            SentencePieceRandom.SetRandomGeneratorSeed(SentencePieceRandom.DefaultSeed);
        }
    }

    [Fact]
    public void SeededSamplingIsDeterministic()
    {
        var sp = LoadUnigram();
        var bpe = LoadBpe();
        List<string> Draw() =>
        [
            .. Enumerable.Range(0, 20).Select(_ => Key(sp.SampleEncode("Hello world, this is a test.", -1, 0.1f))),
            .. Enumerable.Range(0, 20).Select(_ => Key(sp.SampleEncode("Hello world, this is a test.", 8, 0.5f))),
            .. sp.SampleEncodeAndScore("Hello world", 6, 0.5f, wor: true, includeBest: false).Select(s => Key(s.Ids) + "/" + s.Score),
            .. Enumerable.Range(0, 20).Select(_ => Key(bpe.SampleEncode("Hello world, this is a test.", -1, 0.3f))),
        ];
        try
        {
            SentencePieceRandom.SetRandomGeneratorSeed(7);
            var first = Draw();
            SentencePieceRandom.SetRandomGeneratorSeed(7);
            Assert.Equal(first, Draw());
            SentencePieceRandom.SetRandomGeneratorSeed(8);
            Assert.NotEqual(first, Draw());
            Assert.Equal(8u, SentencePieceRandom.GetRandomGeneratorSeed());
        }
        finally
        {
            SentencePieceRandom.SetRandomGeneratorSeed(SentencePieceRandom.DefaultSeed);
        }
    }
}
