// The text comparison of the engine / session / conversation goldens on every SIMD tier.
//
// The goldens were recorded from upstream's engine on an AVX-512 machine. XNNPACK picks its micro-kernels by ISA and the
// LiteRT port reproduces each tier's (odml.rms_norm's rsum2 / rsqrt, softmax, ... round differently in the last bit off
// AVX-512; see ExecutorGoldenTests). The dynamically quantized fully connected layers turn such last-bit differences into
// whole quantization steps, so the logits move: on the random-weight test models by up to 0.033 between the AVX-512 tier
// and the AVX2 / AVX / SSE tiers (largest difference among the top-16 logits of any step before the texts diverge), on
// the real model (28 layers) by up to 2.2 (there a one-ulp scaling of the KV cache alone moves the next step's logits by
// 0.3 to 0.9 on AVX-512). Every op of the real model and of the test models was checked bit for bit against the pinned
// XNNPACK micro-kernels of each tier (LiteRT's to-do.md, 2026-12-25), so these moves are XNNPACK's own. That flips
// near-ties between tokens. So:
//
// - On AVX-512 (the recording's tier) texts and replies must equal upstream's, exactly as before.
// - Off AVX-512 the port's sampled tokens (SamplingTrace, from the executor's PostSamplingCallback) are compared with
//   upstream's text token by token. At the first token whose text leaves upstream's, a token that stays on upstream's
//   text must have been a near-tie in the port's own logits at that step: moving each logit by at most the margin must
//   make the sampler pick it (RequiredDelta: half the logit gap for greedy decoding; for seeded top-k / top-p sampling,
//   the port's draw must reach the token's cumulative-probability bracket). Everything after that token legitimately
//   differs, so the callers stop comparing what depends on it (the conversation's later turns, token counts). If no
//   token leaves upstream's text but the port's output is a strict prefix of it (shorter whitespace tokens up to the
//   output limit), upstream's tokens are unknown, so some step must be a near-tie with another token on the text.
//
// Measured (the largest required move at a divergence on the AVX2, AVX and SSE tiers, LITERT_LM_GOLDEN_GAP_LOG): test
// models 0.0071 greedy (logit gap 0.014) and 0.0033 sampled, the real model 0.33 (logit gap 0.66; greedy only; 0.31 /
// 0.19 / 0.13 on the AVX / SSE / AVX2 tiers once the AVX and SSE tiers ran XNNPACK's own kernels there). The
// margins, TestModelMargin = 0.03 and RealModelGoldenTests' 0.5, are 4x and 1.5x that and stay below the measured logit
// differences between the tiers. A wrong context or kernel moves the logits much more: with a decode mask that skips the
// first position, 287 of these tests fail on the AVX2 tier; raising one of the top-5 logits by 1 at the third step
// fails every greedy decode it changes (121 of 121). Seeded sampling is less sensitive by nature (in a flat
// distribution such a change moves the draw relative to the brackets by little, 15 of those 18 sampled divergences were
// near-ties), so the greedy cases are the sharper check. The port's own token must also be what its sampler picks from
// the recorded logits.
using System.Runtime.Intrinsics.X86;
using System.Text.Json.Nodes;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

internal static class GoldenTextCheck
{
    /// <summary>Whether this is the SIMD tier upstream's engine goldens were recorded on (AVX-512).</summary>
    public static bool IsRecordingTier => Avx512F.IsSupported;

    /// <summary>
    /// The near-tie margin of the test models (random weights): how far each logit may be moved to make the port sample
    /// upstream's token (see the file header).
    /// </summary>
    public const double TestModelMargin = 0.03;

    /// <summary>Text-space comparison of a decode (Session.RunDecode's text): true if equal, false if the texts diverge
    /// at a near-tie off the recording tier (then nothing generated after it can be compared); fails otherwise.</summary>
    public static bool TextMatches(string expected, string actual, SamplingTrace trace, Tokenizer.Tokenizer tokenizer, string what,
        double margin = TestModelMargin)
    {
        if (IsRecordingTier || expected == actual)
        {
            Assert.Equal(expected, actual);
            return true;
        }
        var expectedRaw = ExpectedRawText([("", actual)], new() { [""] = expected }, trace, tokenizer);
        AssertDivergenceIsNearTie(expectedRaw, trace, tokenizer, what, $"expected text {Quote(expected)}, got {Quote(actual)}", margin);
        return false;
    }

    /// <summary>The same for a conversation reply (its JSON): the expected model output is the port's raw output with
    /// the first reply string (content text, channel, ...) that differs replaced by upstream's.</summary>
    public static bool ReplyMatches(JsonNode expected, JsonNode actual, SamplingTrace trace, Tokenizer.Tokenizer tokenizer, string what,
        double margin = TestModelMargin)
    {
        string e = expected.ToJsonString(), a = actual.ToJsonString();
        if (IsRecordingTier || e == a)
        {
            Assert.Equal(e, a);
            return true;
        }
        var expectedLeaves = Leaves(expected).GroupBy(l => l.Path).ToDictionary(g => g.Key, g => g.First().Text);
        var expectedRaw = ExpectedRawText(Leaves(actual), expectedLeaves, trace, tokenizer);
        AssertDivergenceIsNearTie(expectedRaw, trace, tokenizer, what, $"expected reply {e}, got {a}", margin);
        return false;
    }

    /// <summary>The port sampled another token than upstream at <paramref name="step"/>: one of
    /// <paramref name="upstreamTokens"/> (the tokens upstream's output allows there) must be a near-tie. Only off the
    /// recording tier.</summary>
    public static void AssertTokenNearTie(SamplingTrace trace, int step, IReadOnlyList<int> upstreamTokens, string what,
        double margin = TestModelMargin)
    {
        Assert.False(IsRecordingTier, $"{what}: the port's token differs from upstream's");
        Assert.True(step < trace.Steps.Count, $"{what}: no sampling recorded at step {step}");
        var s = trace.Steps[step];
        AssertPortTokenIsSampled(s, step, what);
        double delta = RequiredDelta(s, upstreamTokens, out string detail);
        Log(what, step, s, delta);
        Assert.True(delta <= margin, $"{what}: step {step}: the port's token {s.Chosen} is no near-tie of upstream's: {detail}, margin {margin}");
    }

    private static string Quote(string s) => System.Text.Json.JsonSerializer.Serialize(s);

    /// <summary>The non-empty strings of a reply, with their JSON paths (roles, item types and the finish reason are
    /// structure, not model output).</summary>
    private static List<(string Path, string Text)> Leaves(JsonNode? node, string path = "")
    {
        var result = new List<(string, string)>();
        switch (node)
        {
            case JsonObject o:
                foreach (var (k, v) in o)
                    if (k is not ("role" or "type" or "finish_reason")) result.AddRange(Leaves(v, path + "/" + k));
                break;
            case JsonArray arr:
                for (int i = 0; i < arr.Count; i++) result.AddRange(Leaves(arr[i], path + "/" + i));
                break;
            case JsonValue v when v.TryGetValue(out string? s) && s.Length > 0:
                result.Add((path, s));
                break;
        }
        return result;
    }

    private static string? TryDecode(Tokenizer.Tokenizer tokenizer, ReadOnlySpan<int> ids)
    {
        try
        {
            return tokenizer.TokenIdsToText(ids).TrimEnd('\uFFFD');
        }
        catch (LiteRtLmException)
        {
            return null;
        }
    }

    /// <summary>
    /// Upstream's model output as far as the comparison needs it: the port's raw output (its sampled tokens decoded)
    /// with the first differing reply string, in output order, replaced by upstream's, followed by what the port
    /// emitted between that string and the next one (a stop token, a channel marker). Before that string upstream's
    /// output was the port's (the tokens were the same), and the comparison ends at the first divergence. Null when the
    /// reply strings can't be placed in the port's output or the replies differ in structure.
    /// </summary>
    private static string? ExpectedRawText(List<(string Path, string Text)> actualLeaves, Dictionary<string, string> expectedLeaves,
        SamplingTrace trace, Tokenizer.Tokenizer tokenizer)
    {
        var tokens = trace.Steps.Select(s => s.Chosen).ToArray();
        string? raw = TryDecode(tokenizer, tokens);
        if (raw is null) return null;
        // Upstream's strings must be at paths the port's reply has (otherwise the structure differs).
        var actualPaths = actualLeaves.Select(l => l.Path).ToHashSet();
        if (expectedLeaves.Keys.Any(p => !actualPaths.Contains(p))) return null;
        // Place the distinct strings in the port's output, longest first, without overlaps.
        var placed = new List<(int Pos, string Text, List<string> Paths)>();
        foreach (var g in actualLeaves.GroupBy(l => l.Text).OrderByDescending(g => g.Key.Length))
        {
            int from = 0, pos;
            while ((pos = raw.IndexOf(g.Key, from, StringComparison.Ordinal)) >= 0
                   && placed.Any(p => pos < p.Pos + p.Text.Length && p.Pos < pos + g.Key.Length)) from = pos + 1;
            if (pos < 0) return null;
            placed.Add((pos, g.Key, g.Select(l => l.Path).ToList()));
        }
        placed.Sort((x, y) => x.Pos.CompareTo(y.Pos));
        for (int i = 0; i < placed.Count; i++)
        {
            var (pos, text, paths) = placed[i];
            var expectedTexts = paths.Select(p => expectedLeaves.GetValueOrDefault(p, "")).Distinct().ToList();
            if (expectedTexts.Count == 1 && expectedTexts[0] == text) continue;
            if (expectedTexts.Count != 1) return null;
            int end = pos + text.Length, next = i + 1 < placed.Count ? placed[i + 1].Pos : raw.Length;
            return raw[..pos] + expectedTexts[0] + raw[end..next];
        }
        return null;
    }

    /// <summary>The first sampled token whose text leaves <paramref name="expectedRaw"/> must have been a near-tie with a
    /// token that stays on it.</summary>
    private static void AssertDivergenceIsNearTie(string? expectedRaw, SamplingTrace trace, Tokenizer.Tokenizer tokenizer, string what, string texts,
        double margin)
    {
        Assert.True(trace.Steps.Count > 0, $"{what}: no sampling recorded; {texts}");
        Assert.True(expectedRaw is not null, $"{what}: the replies differ in structure (or their strings are not in the port's output); {texts}");
        var tokens = trace.Steps.Select(s => s.Chosen).ToArray();
        bool OnText(ReadOnlySpan<int> ids) => TryDecode(tokenizer, ids) is { } t && expectedRaw!.StartsWith(t, StringComparison.Ordinal);
        int k = 0;
        while (k < tokens.Length && OnText(tokens.AsSpan(0, k + 1))) k++;
        // Upstream's tokens at step j: those that stay on upstream's text and add to it (a token adding nothing, such as
        // an incomplete UTF-8 byte, would fit any text).
        List<int> Candidates(int j)
        {
            int before = (TryDecode(tokenizer, tokens.AsSpan(0, j)) ?? "").Length;
            var candidates = new List<int>();
            var ids = new int[j + 1];
            tokens.AsSpan(0, j).CopyTo(ids);
            foreach (int id in trace.Steps[j].TopIds)
            {
                if (id == trace.Steps[j].Chosen) continue;
                ids[j] = id;
                if (TryDecode(tokenizer, ids) is { } t && t.Length > before && expectedRaw!.StartsWith(t, StringComparison.Ordinal)) candidates.Add(id);
            }
            return candidates;
        }
        if (k == tokens.Length)
        {
            // The port's output is a strict prefix of upstream's (e.g. shorter whitespace tokens up to the output limit):
            // the two tokenizations parted at a step where upstream's token stayed on the text too. Upstream's tokens are
            // not recorded, so one of the steps must be a near-tie with such a token.
            Assert.True((TryDecode(tokenizer, tokens) ?? "").Length < expectedRaw!.Length,
                $"{what}: the port's tokens never leave upstream's text, yet the outputs differ; {texts}");
            double best = double.PositiveInfinity;
            int bestStep = -1;
            string bestDetail = "no step has another token that stays on upstream's text";
            for (int j = 0; j < tokens.Length; j++)
            {
                AssertPortTokenIsSampled(trace.Steps[j], j, what);
                var c = Candidates(j);
                if (c.Count == 0) continue;
                double d = RequiredDelta(trace.Steps[j], c, out string stepDetail);
                if (d < best) (best, bestStep, bestDetail) = (d, j, stepDetail);
            }
            if (bestStep >= 0) Log(what, bestStep, trace.Steps[bestStep], best);
            Assert.True(best <= margin, $"{what}: the port's output is a prefix of upstream's and no step is a near-tie: step {bestStep}: {bestDetail}, margin {margin}; {texts}");
            return;
        }
        var s = trace.Steps[k];
        AssertPortTokenIsSampled(s, k, what);
        double delta = RequiredDelta(s, Candidates(k), out string detail);
        Log(what, k, s, delta);
        string at = TryDecode(tokenizer, tokens.AsSpan(0, k)) ?? "";
        Assert.True(delta <= margin,
            $"{what}: step {k} (after {Quote(at[Math.Max(0, at.Length - 40)..])}): the port's token {s.Chosen} " +
            $"{Quote(TryDecode(tokenizer, [s.Chosen]) ?? "?")} leaves upstream's text and is no near-tie: {detail}, margin {margin}; {texts}");
    }

    /// <summary>
    /// The near-tie distance of <paramref name="tokens"/> at a step: the smallest δ such that moving every logit by at
    /// most δ could make the sampler pick one of them with the port's draw. Greedy: half the logit gap to the best of
    /// them. Sampled (TopKTopPSampling: the top-k by descending probability, the first tokens up to mass p, the draw =
    /// uniform x their mass): moving the logits by δ scales each probability by at most exp(±2δ / T), which bounds the
    /// start of a token's cumulative-probability bracket (the tokens surely / possibly sorted before it) and the draw;
    /// the token is reachable when the bounds overlap. Infinity when none of them is in the port's top logits.
    /// </summary>
    private static double RequiredDelta(SamplingTrace.Step s, IReadOnlyList<int> tokens, out string detail)
    {
        var present = tokens.Where(t => Array.IndexOf(s.TopIds, t) >= 0).ToList();
        if (present.Count == 0)
        {
            detail = $"no token that stays on upstream's output is in the port's top {s.TopIds.Length}";
            return double.PositiveInfinity;
        }
        if (s.IsGreedy)
        {
            float max = s.TopLogits[0], chosen = s.LogitOf(s.Chosen), best = present.Max(t => s.LogitOf(t));
            int bestId = present.First(t => s.LogitOf(t) == best);
            detail = $"greedy: the port's token's logit {chosen:R}, the largest {max:R}, upstream's token {bestId}: {best:R} (gap {max - best:R})";
            return (max - best) / 2.0;
        }
        double bestDelta = double.PositiveInfinity;
        int bestToken = -1;
        foreach (int t in present)
        {
            double lo = 0, hi = 64;
            if (!Reachable(s, t, hi)) continue;
            for (int i = 0; i < 60; i++)
            {
                double mid = (lo + hi) / 2;
                if (Reachable(s, t, mid)) hi = mid;
                else lo = mid;
            }
            if (hi < bestDelta) (bestDelta, bestToken) = (hi, t);
        }
        detail = $"sampled (k {s.K}, p {s.P}, temperature {s.Temperature}, uniform {s.Uniform:R}): token {bestToken} needs logits moved by {bestDelta:R}";
        return bestDelta;
    }

    /// <summary>The port's own token must be what its sampler picks from the recorded logits (else the trace or the
    /// sampling is wrong, and no near-tie argument holds).</summary>
    private static void AssertPortTokenIsSampled(SamplingTrace.Step s, int step, string what)
    {
        bool ok = s.IsGreedy ? s.LogitOf(s.Chosen) == s.TopLogits[0] : Array.IndexOf(s.TopIds, s.Chosen) >= 0 && Reachable(s, s.Chosen, 1e-6);
        Assert.True(ok, $"{what}: step {step}: the port's token {s.Chosen} is not what its sampler picks from its logits");
    }

    private static bool Reachable(SamplingTrace.Step s, int token, double delta)
    {
        int k = Math.Min(s.K, s.TopIds.Length);
        int idx = Array.IndexOf(s.TopIds, token);
        // A token outside the top k must be able to enter it.
        if (idx >= k && s.TopLogits[k - 1] - s.TopLogits[idx] > 2 * delta) return false;
        double temp = Math.Max(s.Temperature, 1.1920929E-07);
        double max = s.TopLogits[0], z = 0;
        for (int i = 0; i < k; i++) z += Math.Exp((s.TopLogits[i] - max) / temp);
        double P(int i) => Math.Exp((s.TopLogits[i] - max) / temp) / z;
        double f = Math.Exp(2 * delta / temp);
        double pu = P(idx);
        // The port's top-p mass (in descending order).
        double mass = 0;
        for (int i = 0; i < k; i++)
        {
            mass += P(i);
            if (mass >= s.P) break;
        }
        double startMin = 0, startMax = 0;
        for (int i = 0; i < k; i++)
        {
            if (i == idx) continue;
            double pi = P(i);
            if (pi / f > pu * f) startMin += pi / f;
            if (pi * f >= pu / f) startMax += pi * f;
        }
        // The token must be in the top-p prefix, and the draw must fall in its bracket.
        if (startMin >= s.P * f) return false;
        double drawMin = s.Uniform * mass / f, drawMax = s.Uniform * Math.Min(1, mass * f);
        return drawMax >= startMin && drawMin <= startMax + pu * f;
    }

    /// <summary>LITERT_LM_GOLDEN_GAP_LOG=file appends every divergence's gap (to measure the margins on each tier).</summary>
    private static void Log(string what, int step, SamplingTrace.Step s, double delta)
    {
        if (System.Environment.GetEnvironmentVariable("LITERT_LM_GOLDEN_GAP_LOG") is not { Length: > 0 } path) return;
        lock (typeof(GoldenTextCheck))
            File.AppendAllText(path, $"{(s.IsGreedy ? "greedy" : "sampled")}\t{delta:R}\tstep {step}\t{what}\n");
    }
}

/// <summary>The CPU samplings of an engine's executor (its PostSamplingCallback): per sampled token, the port's top
/// logits, the draw and the sampler parameters.</summary>
internal sealed class SamplingTrace : IDisposable
{
    public sealed record Step(int Chosen, int[] TopIds, float[] TopLogits, float Uniform, int K, float P, float Temperature)
    {
        public bool IsGreedy => K == 1;

        public float LogitOf(int id)
        {
            int i = Array.IndexOf(TopIds, id);
            return i < 0 ? float.NegativeInfinity : TopLogits[i];
        }
    }

    private readonly LlmLiteRtCompiledModelExecutor _executor;

    public List<Step> Steps { get; } = [];

    public SamplingTrace(LiteRT.LM.Engine.Engine engine)
    {
        _executor = engine.Executor;
        _executor.PostSamplingCallback = Record;
    }

    public void Clear() => Steps.Clear();

    private void Record(ReadOnlySpan<float> logits, ReadOnlySpan<float> uniforms, ReadOnlySpan<int> ids, SamplerParameters samplerParams)
    {
        var p = SamplerParamsUtil.NormalizeSamplerParams(samplerParams);
        // Batch 1: the first output head.
        int vocab = logits.Length / ids.Length;
        var row = logits[..vocab];
        int n = Math.Min(vocab, Math.Max(64, p.K + 16));
        var (top, values) = SamplingCpuUtil.TopKCandidatesOfRow(row, n);
        var order = Enumerable.Range(0, n).OrderByDescending(i => values[i]).ThenBy(i => top[i]).ToArray();
        Steps.Add(new Step(ids[0], [.. order.Select(i => top[i])], [.. order.Select(i => values[i])], uniforms.IsEmpty ? 0 : uniforms[0],
            p.K, p.P, p.Temperature));
    }

    public void Dispose() => _executor.PostSamplingCallback = null;
}
