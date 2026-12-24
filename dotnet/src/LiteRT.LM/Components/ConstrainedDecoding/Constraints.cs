// Port of runtime/components/constrained_decoding/: logit_mask.{h,cc}, constraint.h, composite_constraint.{h,cc},
// constrained_decoder.{h,cc}, repetition_penalty_{config.h,constraint.{h,cc}}, no_repeat_ngram_{config.h,constraint.{h,cc}}
// and suppress_tokens_{config.h,constraint.{h,cc}}. LiteRtLogitMaskRunner is in LiteRtLogitMaskRunner.cs, the
// LLGuidance constraints in LlgConstraint.cs, the thinking budget constraint in ThinkingBudgetConstraint.cs.

using LiteRT;

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>MaskType: the concrete type tag of a <see cref="LogitMask"/>.</summary>
public enum MaskType
{
    Bitmap,
    Sparse,
    Composite,
    Custom,
}

/// <summary>LogitMask: an in-place transformation of one candidate's logits.</summary>
public abstract class LogitMask
{
    /// <summary>GetType: the concrete type tag of this mask.</summary>
    /// <remarks>Port note: a property named <c>Type</c>; <c>GetType()</c> would hide <see cref="object.GetType"/>.</remarks>
    public virtual MaskType Type => MaskType.Custom;

    /// <summary>Applies the mask in place to float logits.</summary>
    public abstract void Apply(Span<float> logits);

    /// <summary>Applies the mask in place to half-precision logits (masked-out logits become
    /// <see cref="Half.MinValue"/>, tflite::half::min()).</summary>
    public abstract void Apply(Span<Half> logits);
}

/// <summary>BitmapLogitMask: allowed tokens as a bitmap; disallowed logits (and those past the vocabulary) become -inf.</summary>
public sealed class BitmapLogitMask : LogitMask
{
    public int VocabSize { get; }
    public ulong[] Words { get; }

    public override MaskType Type => MaskType.Bitmap;

    public BitmapLogitMask(int vocabSize, ulong[] words)
    {
        VocabSize = vocabSize;
        int required = NumWords(vocabSize);
        Words = words.Length >= required ? words : [.. words, .. new ulong[required - words.Length]];
    }

    /// <summary>From 32-bit words (e.g. an LLGuidance mask).</summary>
    public BitmapLogitMask(int vocabSize, ReadOnlySpan<uint> wordsU32)
    {
        VocabSize = vocabSize;
        int required = NumWords(vocabSize);
        Words = new ulong[required];
        for (int i = 0; i < wordsU32.Length; i++)
        {
            int u64 = i / 2;
            if (u64 >= required) break;
            Words[u64] |= i % 2 == 0 ? wordsU32[i] : (ulong)wordsU32[i] << 32;
        }
    }

    /// <summary>From one flag per token (upstream's std::vector&lt;bool&gt; and absl::Span&lt;const bool&gt;
    /// constructors).</summary>
    public BitmapLogitMask(int vocabSize, ReadOnlySpan<bool> allowedMask)
    {
        VocabSize = vocabSize;
        Words = new ulong[NumWords(vocabSize)];
        int limit = Math.Min(vocabSize, allowedMask.Length);
        for (int i = 0; i < limit; i++)
            if (allowedMask[i]) Words[i / 64] |= 1UL << (i % 64);
    }

    private static int NumWords(int vocabSize) => vocabSize > 0 ? (vocabSize + 63) / 64 : 0;

    private static ulong[] AllAllowedWords(int vocabSize)
    {
        var words = new ulong[NumWords(vocabSize)];
        Array.Fill(words, ~0UL);
        if (vocabSize > 0 && vocabSize % 64 != 0) words[^1] = (1UL << (vocabSize % 64)) - 1;
        return words;
    }

    public static BitmapLogitMask CreateAllAllowed(int vocabSize) => new(vocabSize, AllAllowedWords(vocabSize));

    public static BitmapLogitMask CreateAllDisallowed(int vocabSize) => new(vocabSize, new ulong[NumWords(vocabSize)]);

    public static BitmapLogitMask CreateSingleAllowedToken(int vocabSize, int tokenId) => CreateFromAllowedTokens(vocabSize, [tokenId]);

    public static BitmapLogitMask CreateFromAllowedTokens(int vocabSize, IEnumerable<int> allowed)
    {
        var words = new ulong[NumWords(vocabSize)];
        foreach (int t in allowed)
            if (t >= 0 && t < vocabSize) words[t / 64] |= 1UL << (t % 64);
        return new BitmapLogitMask(vocabSize, words);
    }

    public static BitmapLogitMask CreateFromDisallowedTokens(int vocabSize, IEnumerable<int> disallowed)
    {
        var words = AllAllowedWords(vocabSize);
        foreach (int t in disallowed)
            if (t >= 0 && t < vocabSize) words[t / 64] &= ~(1UL << (t % 64));
        return new BitmapLogitMask(vocabSize, words);
    }

    public bool IsAllowed(int tokenId)
    {
        if (tokenId < 0 || tokenId >= VocabSize) return false;
        int w = tokenId / 64;
        return w < Words.Length && (Words[w] & (1UL << (tokenId % 64))) != 0;
    }

    public override void Apply(Span<float> logits) => ApplyWords(Words, VocabSize, logits, float.NegativeInfinity);

    public override void Apply(Span<Half> logits) => ApplyWords(Words, VocabSize, logits, Half.MinValue);

    /// <summary>ApplyBitmapImpl: disallowed logits (and those past the vocabulary) become <paramref name="minVal"/>
    /// (-inf for float, tflite::half::min() for half).</summary>
    /// <remarks>Port note: words without any allowed token are filled at once and only the zero bits of the others
    /// are visited (upstream tests every bit); the result is the same.</remarks>
    internal static void ApplyWords(ReadOnlySpan<ulong> words, int vocabSize, Span<float> logits) =>
        ApplyWords(words, vocabSize, logits, float.NegativeInfinity);

    internal static void ApplyWords<T>(ReadOnlySpan<ulong> words, int vocabSize, Span<T> logits, T minVal)
    {
        // A negative vocabulary size disallows everything (upstream sweeps from max(vocab_size, 0)).
        int limit = Math.Max(0, Math.Min(logits.Length, vocabSize));
        int fullWords = Math.Min(words.Length, limit / 64);
        int w = 0;
        while (w < fullWords)
        {
            ulong word = words[w];
            if (word == ~0UL)
            {
                w++;
                continue;
            }
            if (word == 0)
            {
                // A run of words without any allowed token is filled at once.
                int end = w + 1;
                while (end < fullWords && words[end] == 0) end++;
                logits.Slice(w * 64, (end - w) * 64).Fill(minVal);
                w = end;
                continue;
            }
            ulong disallowed = ~word;
            int baseToken = w * 64;
            while (disallowed != 0)
            {
                logits[baseToken + System.Numerics.BitOperations.TrailingZeroCount(disallowed)] = minVal;
                disallowed &= disallowed - 1;
            }
            w++;
        }
        if (w < words.Length && w * 64 < limit)
        {
            // The last, partial word.
            int baseToken = w * 64;
            int count = limit - baseToken;
            ulong disallowed = ~words[w] & ((1UL << count) - 1);
            while (disallowed != 0)
            {
                logits[baseToken + System.Numerics.BitOperations.TrailingZeroCount(disallowed)] = minVal;
                disallowed &= disallowed - 1;
            }
        }
        // Tokens past the words (a short bitmap) and past the vocabulary are disallowed.
        int covered = Math.Min(limit, words.Length * 64);
        if (covered < logits.Length) logits[covered..].Fill(minVal);
    }
}

/// <summary>SparseLogitMask: per-token affine updates of the logits.</summary>
public class SparseLogitMask(IReadOnlyList<SparseLogitMask.Entry> entries) : LogitMask
{
    /// <summary>logit' = logit * weight + bias, or with <see cref="SignDependentWeight"/> logit / weight + bias for
    /// logits that are not positive.</summary>
    public readonly record struct Entry(int TokenId, float Weight = 1.0f, float Bias = 0.0f, bool SignDependentWeight = false);

    public IReadOnlyList<Entry> Entries { get; } = entries;

    public override MaskType Type => MaskType.Sparse;

    /// <summary>CreateBiases: weight 1, the given bias per token.</summary>
    public static SparseLogitMask CreateBiases(IEnumerable<(int TokenId, float Bias)> tokenBiases) =>
        new([.. tokenBiases.Select(b => new Entry(b.TokenId, 1.0f, b.Bias))]);

    /// <summary>CreateWeights: bias 0, the given weight per token.</summary>
    public static SparseLogitMask CreateWeights(IEnumerable<(int TokenId, float Weight)> tokenWeights) =>
        new([.. tokenWeights.Select(w => new Entry(w.TokenId, w.Weight, 0.0f))]);

    private static float Update(in Entry e, float val)
    {
        if (e.SignDependentWeight)
            return val > 0.0f ? val * e.Weight + e.Bias : (e.Weight != 0.0f ? val / e.Weight : val) + e.Bias;
        return val * e.Weight + e.Bias;
    }

    /// <summary>ApplySparseImpl: masked-out (-inf or lowest) logits stay as they are.</summary>
    public override void Apply(Span<float> logits)
    {
        foreach (var e in Entries)
        {
            if (e.TokenId < 0 || e.TokenId >= logits.Length) continue;
            float val = logits[e.TokenId];
            if (float.IsNegativeInfinity(val) || val <= float.MinValue) continue;
            logits[e.TokenId] = Update(e, val);
        }
    }

    /// <summary>ApplySparseImpl for half logits: the update runs in float; half::min() and -inf stay as they
    /// are.</summary>
    public override void Apply(Span<Half> logits)
    {
        foreach (var e in Entries)
        {
            if (e.TokenId < 0 || e.TokenId >= logits.Length) continue;
            Half h = logits[e.TokenId];
            float val = (float)h;
            if (h == Half.MinValue || float.IsNegativeInfinity(val)) continue;
            logits[e.TokenId] = (Half)Update(e, val);
        }
    }
}

/// <summary>RepetitionPenaltyMask (repetition_penalty_constraint.h): repetition penalties as their sign-dependent sparse
/// entries (positive logits divided by the penalty, negative ones multiplied) plus an additive bias.</summary>
public sealed class RepetitionPenaltyMask(IReadOnlyList<RepetitionPenaltyMask.Entry> entries) : SparseLogitMask(ToSparseEntries(entries))
{
    /// <summary>A multiplicative penalty (>= 1) and an additive bias for one token.</summary>
    public new readonly record struct Entry(int TokenId, float RepetitionPenalty = 1.0f, float Bias = 0.0f);

    /// <summary>ToSparseEntries: only a penalty strictly greater than 1 rescales the logit; 1.0 or below contributes
    /// nothing but its bias.</summary>
    private static List<SparseLogitMask.Entry> ToSparseEntries(IReadOnlyList<Entry> entries)
    {
        var sparse = new List<SparseLogitMask.Entry>(entries.Count);
        foreach (var e in entries)
        {
            bool penalize = e.RepetitionPenalty > 1.0f;
            sparse.Add(new SparseLogitMask.Entry(e.TokenId, penalize ? 1.0f / e.RepetitionPenalty : 1.0f, e.Bias, penalize));
        }
        return sparse;
    }
}

/// <summary>CompositeLogitMask: fuses the bitmaps, then applies the other masks and the sparse masks.</summary>
public sealed class CompositeLogitMask : LogitMask
{
    private readonly List<LogitMask> _masks = [];

    public CompositeLogitMask()
    {
    }

    public CompositeLogitMask(IEnumerable<LogitMask> masks) => _masks.AddRange(masks);

    public override MaskType Type => MaskType.Composite;

    /// <summary>AddMask: null masks are ignored.</summary>
    public void AddMask(LogitMask? mask)
    {
        if (mask is not null) _masks.Add(mask);
    }

    /// <summary>The masks, in the order they were added.</summary>
    public IReadOnlyList<LogitMask> Masks => _masks;

    /// <summary>size().</summary>
    public int Count => _masks.Count;

    /// <summary>empty().</summary>
    public bool IsEmpty => _masks.Count == 0;

    /// <summary>ApplyCompositeImpl: the bitmaps (fused upstream: a token is allowed when every bitmap allows it, up to the
    /// smallest vocabulary), then the other masks, then the sparse masks.</summary>
    /// <remarks>Port note: the bitmaps are applied one after the other instead of fused into a new bitmap (no
    /// allocation per step); the masked-out value is idempotent, so the logits are the same.</remarks>
    public override void Apply(Span<float> logits)
    {
        if (_masks.Count == 0) return;
        foreach (var m in _masks)
            if (m.Type == MaskType.Bitmap) m.Apply(logits);
        foreach (var m in _masks)
            if (m.Type is not MaskType.Bitmap and not MaskType.Sparse) m.Apply(logits);
        foreach (var m in _masks)
            if (m.Type == MaskType.Sparse) m.Apply(logits);
    }

    public override void Apply(Span<Half> logits)
    {
        if (_masks.Count == 0) return;
        foreach (var m in _masks)
            if (m.Type == MaskType.Bitmap) m.Apply(logits);
        foreach (var m in _masks)
            if (m.Type is not MaskType.Bitmap and not MaskType.Sparse) m.Apply(logits);
        foreach (var m in _masks)
            if (m.Type == MaskType.Sparse) m.Apply(logits);
    }
}

/// <summary>Constraint (constraint.{h,cc}): a state machine over generated tokens that masks the next logits. Callers
/// compute the mask of a state before they advance it, so implementations may rely on that (LLGuidance does).</summary>
public interface IConstraint
{
    object Start();
    bool IsEnded(object state);
    int VocabularySize { get; }
    object ComputeNext(object state, int token);

    /// <summary>ComputeMask: by default, wraps the result of <see cref="ComputeBitmap"/> into a BitmapLogitMask.</summary>
    LogitMask? ComputeMask(object state)
    {
        var bitmap = ComputeBitmap(state);
        int vocabSize = VocabularySize;
        if (bitmap is null) return BitmapLogitMask.CreateAllAllowed(vocabSize);
        var allowed = new List<int>();
        for (int i = 0; i < vocabSize; i++)
            if (bitmap.Get(i)) allowed.Add(i);
        return BitmapLogitMask.CreateFromAllowedTokens(vocabSize, allowed);
    }

    /// <summary>ComputeBitmap (deprecated upstream: use ComputeMask): the allowed tokens.</summary>
    IBitmap? ComputeBitmap(object state) => throw LiteRtLmException.Unimplemented("ComputeBitmap is not implemented. Use ComputeMask instead.");
}

/// <summary>Bitmap (bitmap.h, deprecated upstream in favor of BitmapLogitMask): whether each token is allowed.</summary>
public interface IBitmap
{
    bool Get(int index);
}

/// <summary>AllAllowedBitmap.</summary>
public sealed class AllAllowedBitmap : IBitmap
{
    public bool Get(int index) => true;
}

/// <summary>SingleAllowedTokenBitmap.</summary>
public sealed class SingleAllowedTokenBitmap(int allowedTokenId) : IBitmap
{
    public bool Get(int index) => index == allowedTokenId;
}

/// <summary>RepetitionPenaltyConfig.</summary>
public sealed class RepetitionPenaltyConfig(float repetitionPenalty, float presencePenalty, float frequencyPenalty, int windowSize)
{
    public float RepetitionPenalty { get; } = Math.Max(1.0f, repetitionPenalty);
    public float PresencePenalty { get; } = presencePenalty;
    public float FrequencyPenalty { get; } = frequencyPenalty;
    public int WindowSize { get; } = Math.Max(0, windowSize);
    public bool Enabled => RepetitionPenalty > 1.0f || PresencePenalty != 0.0f || FrequencyPenalty != 0.0f;
    public static RepetitionPenaltyConfig Default => new(1.0f, 0.0f, 0.0f, 0);
}

/// <summary>NoRepeatNgramConfig.</summary>
public sealed class NoRepeatNgramConfig
{
    public NoRepeatNgramConfig(int noRepeatNgramSize, int windowSize)
    {
        NoRepeatNgramSize = Math.Max(0, noRepeatNgramSize);
        WindowSize = Math.Max(0, windowSize);
        if (WindowSize != 0 && WindowSize < NoRepeatNgramSize) WindowSize = NoRepeatNgramSize;
    }

    public int NoRepeatNgramSize { get; }
    public int WindowSize { get; }
    public bool Enabled => NoRepeatNgramSize > 0;
    public static NoRepeatNgramConfig Default => new(0, 0);
}

/// <summary>SuppressTokensConfig.</summary>
public sealed class SuppressTokensConfig(IEnumerable<int> suppressTokens)
{
    public IReadOnlySet<int> SuppressTokens { get; } = suppressTokens.ToHashSet();
    public bool Enabled => SuppressTokens.Count > 0;
    public static SuppressTokensConfig Default => new([]);
}

/// <summary>RepetitionPenaltyConstraint: divides positive logits of generated tokens by the penalty (multiplies
/// negative ones) and subtracts presence + count * frequency penalties.</summary>
public sealed class RepetitionPenaltyConstraint(int vocabSize, RepetitionPenaltyConfig config) : IConstraint
{
    private sealed class State
    {
        public Dictionary<int, int> TokenCounts = [];
        public int[] TokenHistory = [];
        public int TokenHistoryIndex;

        public State Clone() => new() { TokenCounts = new(TokenCounts), TokenHistory = (int[])TokenHistory.Clone(), TokenHistoryIndex = TokenHistoryIndex };
    }

    public int VocabularySize => vocabSize;
    public RepetitionPenaltyConfig Config => config;

    public object Start()
    {
        var s = new State();
        if (config.WindowSize > 0)
        {
            s.TokenHistory = new int[config.WindowSize];
            Array.Fill(s.TokenHistory, -1);
        }
        return s;
    }

    public bool IsEnded(object state) => false;

    public object ComputeNext(object state, int token)
    {
        if (token < 0 || token >= vocabSize) throw LiteRtLmException.InvalidArgument("Invalid token id.");
        var next = ((State)state).Clone();
        if (!config.Enabled) return next;
        next.TokenCounts[token] = next.TokenCounts.GetValueOrDefault(token) + 1;
        if (config.WindowSize > 0)
        {
            int expired = next.TokenHistory[next.TokenHistoryIndex];
            next.TokenHistory[next.TokenHistoryIndex] = token;
            if (expired != -1 && next.TokenCounts.TryGetValue(expired, out int c))
            {
                if (c - 1 <= 0) next.TokenCounts.Remove(expired);
                else next.TokenCounts[expired] = c - 1;
            }
            next.TokenHistoryIndex = (next.TokenHistoryIndex + 1) % config.WindowSize;
        }
        return next;
    }

    public LogitMask? ComputeMask(object state)
    {
        var s = (State)state;
        if (!config.Enabled || s.TokenCounts.Count == 0) return new RepetitionPenaltyMask([]);
        var entries = new List<RepetitionPenaltyMask.Entry>(s.TokenCounts.Count);
        float penalty = config.RepetitionPenalty;
        foreach (var (tokenId, count) in s.TokenCounts.OrderBy(kv => kv.Key))
        {
            if (count <= 0 || tokenId < 0 || tokenId >= vocabSize) continue;
            float bias = -(config.PresencePenalty + count * config.FrequencyPenalty);
            entries.Add(new RepetitionPenaltyMask.Entry(tokenId, penalty, bias));
        }
        return new RepetitionPenaltyMask(entries);
    }
}

/// <summary>NoRepeatNgramConstraint: bans the tokens that would repeat an n-gram of the generated tokens.</summary>
/// <remarks>Port note: upstream keys n-gram prefixes by an absl hash and checks candidates with PrefixesMatch; the
/// port keys them by the prefix tokens themselves, which bans the same tokens.</remarks>
public sealed class NoRepeatNgramConstraint(int vocabSize, NoRepeatNgramConfig config) : IConstraint
{
    private readonly int _prefixLength = config.NoRepeatNgramSize - 1;

    private sealed class State
    {
        public List<int> TokenHistory = [];
        public Dictionary<int, int> BannedTokens = [];
        public Dictionary<string, HashSet<int>> PrefixToEndIndices = [];
        public string LatestPrefix = "";
        public string[] PrefixHistory = [];
        public long NumTokensUpdated;
        public int TokenHistoryIndex;

        public State Clone() => new()
        {
            TokenHistory = [.. TokenHistory],
            BannedTokens = new(BannedTokens),
            PrefixToEndIndices = PrefixToEndIndices.ToDictionary(kv => kv.Key, kv => new HashSet<int>(kv.Value)),
            LatestPrefix = LatestPrefix,
            PrefixHistory = (string[])PrefixHistory.Clone(),
            NumTokensUpdated = NumTokensUpdated,
            TokenHistoryIndex = TokenHistoryIndex,
        };
    }

    public int VocabularySize => vocabSize;

    public object Start()
    {
        var s = new State();
        if (config.Enabled && config.WindowSize > 0)
        {
            s.TokenHistory = [.. Enumerable.Repeat(-1, config.WindowSize)];
            if (config.NoRepeatNgramSize > 1) s.PrefixHistory = [.. Enumerable.Repeat("", config.WindowSize)];
        }
        return s;
    }

    public bool IsEnded(object state) => false;

    /// <summary>ComputePrefixHash: the prefix_length tokens ending at the current history index.</summary>
    private string PrefixKey(State s)
    {
        int start = s.TokenHistoryIndex + 1 - _prefixLength;
        if (start < 0) start += config.WindowSize;
        var tokens = new int[_prefixLength];
        if (start + _prefixLength <= s.TokenHistory.Count)
            s.TokenHistory.CopyTo(start, tokens, 0, _prefixLength);
        else
        {
            int k = 0;
            for (int i = start; i < s.TokenHistory.Count; i++) tokens[k++] = s.TokenHistory[i];
            for (int i = 0; i <= s.TokenHistoryIndex; i++) tokens[k++] = s.TokenHistory[i];
        }
        return string.Join(",", tokens);
    }

    public object ComputeNext(object state, int token)
    {
        if (token < 0 || token >= vocabSize) throw LiteRtLmException.InvalidArgument("Invalid token id.");
        var next = ((State)state).Clone();
        if (!config.Enabled) return next;
        int w = config.WindowSize;
        int nextIndex = w > 0 ? (next.TokenHistoryIndex + 1) % w : next.TokenHistoryIndex + 1;
        int expiredPrefixIndex = w > 0 && config.NoRepeatNgramSize > 1 ? (next.TokenHistoryIndex + _prefixLength) % w : 0;
        if (w > 0 && next.NumTokensUpdated >= w)
        {
            if (_prefixLength == 0)
            {
                int expired = next.TokenHistory[next.TokenHistoryIndex];
                if (expired != -1 && next.BannedTokens.TryGetValue(expired, out int c))
                {
                    if (c - 1 <= 0) next.BannedTokens.Remove(expired);
                    else next.BannedTokens[expired] = c - 1;
                }
            }
            else
            {
                string expiredPrefix = next.PrefixHistory[expiredPrefixIndex];
                if (next.PrefixToEndIndices.TryGetValue(expiredPrefix, out var set))
                {
                    set.Remove(expiredPrefixIndex);
                    if (set.Count == 0) next.PrefixToEndIndices.Remove(expiredPrefix);
                }
            }
        }
        if (w == 0) next.TokenHistory.Add(token);
        else next.TokenHistory[next.TokenHistoryIndex] = token;
        if (_prefixLength == 0) next.BannedTokens[token] = next.BannedTokens.GetValueOrDefault(token) + 1;
        else if (next.NumTokensUpdated + 1 >= _prefixLength)
        {
            string prefix = PrefixKey(next);
            if (!next.PrefixToEndIndices.TryGetValue(prefix, out var set)) next.PrefixToEndIndices[prefix] = set = [];
            set.Add(nextIndex);
            if (w == 0) next.LatestPrefix = prefix;
            else next.PrefixHistory[nextIndex] = prefix;
        }
        next.NumTokensUpdated++;
        next.TokenHistoryIndex = nextIndex;
        return next;
    }

    public LogitMask? ComputeMask(object state)
    {
        var s = (State)state;
        if (!config.Enabled || s.NumTokensUpdated < config.NoRepeatNgramSize) return BitmapLogitMask.CreateAllAllowed(vocabSize);
        if (_prefixLength == 0)
            return BitmapLogitMask.CreateFromDisallowedTokens(vocabSize, s.BannedTokens.Where(kv => kv.Value > 0).Select(kv => kv.Key));
        string prefix = config.WindowSize == 0 ? s.LatestPrefix : s.PrefixHistory[s.TokenHistoryIndex];
        if (!s.PrefixToEndIndices.TryGetValue(prefix, out var ends)) return BitmapLogitMask.CreateAllAllowed(vocabSize);
        var disallowed = new List<int>();
        foreach (int end in ends)
        {
            if (end == s.TokenHistoryIndex) continue;
            if (end >= 0 && end < s.TokenHistory.Count) disallowed.Add(s.TokenHistory[end]);
        }
        return BitmapLogitMask.CreateFromDisallowedTokens(vocabSize, disallowed);
    }
}

/// <summary>SuppressTokensConstraint: a fixed bitmap without the suppressed tokens.</summary>
public sealed class SuppressTokensConstraint : IConstraint
{
    private readonly BitmapLogitMask _mask;

    public SuppressTokensConstraint(int vocabSize, SuppressTokensConfig config)
    {
        VocabularySize = vocabSize;
        _mask = config.Enabled
            ? BitmapLogitMask.CreateFromDisallowedTokens(vocabSize, config.SuppressTokens.Where(t => t >= 0 && t < vocabSize))
            : BitmapLogitMask.CreateAllAllowed(vocabSize);
    }

    public int VocabularySize { get; }
    public object Start() => this;
    public bool IsEnded(object state) => false;

    public object ComputeNext(object state, int token) =>
        token < 0 || token >= VocabularySize ? throw LiteRtLmException.InvalidArgument("Invalid token id.") : this;

    public LogitMask? ComputeMask(object state) => _mask;
}

/// <summary>CompositeConstraint: all sub-constraints at once; it ends when any of them ends.</summary>
public sealed class CompositeConstraint : IConstraint
{
    /// <summary>CompositeState: the states of the sub-constraints, in order.</summary>
    public sealed class CompositeState
    {
        public CompositeState()
        {
        }

        public CompositeState(List<object?> subStates) => SubStates = subStates;

        public List<object?> SubStates { get; } = [];
    }

    private readonly List<IConstraint> _constraints = [];

    private CompositeConstraint(int vocabSize) => VocabularySize = vocabSize;

    public int VocabularySize { get; private set; }

    /// <summary>Create(vocab_size): an empty composite; a vocabulary size of 0 is inferred from the first
    /// sub-constraint.</summary>
    public static CompositeConstraint Create(int vocabSize = 0) =>
        vocabSize < 0
            ? throw LiteRtLmException.InvalidArgument($"Vocabulary size cannot be negative: {vocabSize}")
            : new CompositeConstraint(vocabSize);

    /// <summary>Create(constraints): checks that every constraint is non-null and that the vocabulary sizes agree.</summary>
    public static CompositeConstraint Create(IEnumerable<IConstraint?> constraints)
    {
        var composite = new CompositeConstraint(0);
        foreach (var constraint in constraints) composite.AddConstraint(constraint);
        return composite;
    }

    /// <summary>The sub-constraints.</summary>
    public IReadOnlyList<IConstraint> Constraints => _constraints;

    /// <summary>size().</summary>
    public int Count => _constraints.Count;

    /// <summary>empty().</summary>
    public bool IsEmpty => _constraints.Count == 0;

    public void AddConstraint(IConstraint? constraint)
    {
        if (constraint is null) throw LiteRtLmException.InvalidArgument("Constraint cannot be null.");
        if (VocabularySize <= 0) VocabularySize = constraint.VocabularySize;
        else if (constraint.VocabularySize != VocabularySize)
            throw LiteRtLmException.InvalidArgument(
                $"Constraint vocabulary size ({constraint.VocabularySize}) does not match composite vocabulary size ({VocabularySize}).");
        _constraints.Add(constraint);
    }

    /// <summary>AddUnownedConstraint.</summary>
    /// <remarks>Port note: references carry no ownership in .NET, so this is <see cref="AddConstraint"/> (upstream wraps
    /// the pointer in a forwarding UnownedConstraint).</remarks>
    public void AddUnownedConstraint(IConstraint? constraint)
    {
        if (constraint is null) throw LiteRtLmException.InvalidArgument("Constraint cannot be null.");
        AddConstraint(constraint);
    }

    public object Start()
    {
        var subStates = new List<object?>(_constraints.Count);
        foreach (var c in _constraints) subStates.Add(c.Start());
        return new CompositeState(subStates);
    }

    public bool IsEnded(object state)
    {
        var subStates = ((CompositeState)state).SubStates;
        for (int i = 0; i < _constraints.Count; i++)
            if (i < subStates.Count && subStates[i] is { } s && _constraints[i].IsEnded(s)) return true;
        return false;
    }

    private List<object?> CheckedSubStates(object state)
    {
        var subStates = ((CompositeState)state).SubStates;
        if (subStates.Count != _constraints.Count)
            throw LiteRtLmException.InvalidArgument("CompositeState sub-states size does not match constraints count.");
        return subStates;
    }

    public object ComputeNext(object state, int token)
    {
        if (VocabularySize > 0 && (token < 0 || token >= VocabularySize)) throw LiteRtLmException.InvalidArgument("Invalid token id.");
        var subStates = CheckedSubStates(state);
        var next = new List<object?>(_constraints.Count);
        for (int i = 0; i < _constraints.Count; i++)
            next.Add(_constraints[i].ComputeNext(subStates[i] ?? throw LiteRtLmException.InvalidArgument("Encountered null sub-state."), token));
        return new CompositeState(next);
    }

    public LogitMask? ComputeMask(object state)
    {
        var subStates = CheckedSubStates(state);
        var mask = new CompositeLogitMask();
        for (int i = 0; i < _constraints.Count; i++)
            mask.AddMask(_constraints[i].ComputeMask(subStates[i] ?? throw LiteRtLmException.InvalidArgument("Encountered null sub-state.")));
        return mask;
    }

    /// <summary>ComputeBitmap: the AND of the sub-constraints' bitmaps; a sub-constraint without ComputeBitmap
    /// (Unimplemented) contributes its mask, which must be a bitmap (LogitMaskToBitmap).</summary>
    public IBitmap? ComputeBitmap(object state)
    {
        if (_constraints.Count == 0) return new AllAllowedBitmap();
        var subStates = CheckedSubStates(state);
        var bitmaps = new List<IBitmap>(_constraints.Count);
        for (int i = 0; i < _constraints.Count; i++)
        {
            var subState = subStates[i] ?? throw LiteRtLmException.InvalidArgument("Encountered null sub-state.");
            IBitmap? bitmap;
            try
            {
                bitmap = _constraints[i].ComputeBitmap(subState);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
            {
                bitmap = LogitMaskToBitmap(_constraints[i].ComputeMask(subState));
            }
            if (bitmap is not null) bitmaps.Add(bitmap);
        }
        return new CompositeBitmap(bitmaps);
    }

    /// <summary>LogitMaskToBitmap: null is all-allowed, a bitmap mask is wrapped, any other mask is an error.</summary>
    private static IBitmap LogitMaskToBitmap(LogitMask? mask) => mask switch
    {
        null => new AllAllowedBitmap(),
        BitmapLogitMask { Type: MaskType.Bitmap } bitmap => new BitmapLogitMaskWrapper(bitmap),
        _ => throw LiteRtLmException.InvalidArgument("Cannot convert non-bitmap LogitMask to Bitmap."),
    };

    /// <summary>CompositeBitmap: a token is allowed when every bitmap allows it.</summary>
    private sealed class CompositeBitmap(List<IBitmap> bitmaps) : IBitmap
    {
        public bool Get(int index)
        {
            foreach (var b in bitmaps)
                if (!b.Get(index)) return false;
            return true;
        }
    }

    /// <summary>BitmapLogitMaskWrapper.</summary>
    private sealed class BitmapLogitMaskWrapper(BitmapLogitMask mask) : IBitmap
    {
        public bool Get(int index) => mask.IsAllowed(index);
    }
}

/// <summary>ConstrainedDecoder: one constraint state per output candidate, applied to [batch, 1, vocab] logits by a
/// <see cref="LiteRtLogitMaskRunner"/> (on the host, or through its mask graphs on an accelerator).</summary>
/// <remarks>Port note: the constructor stands for CreateForHost; the span overloads of ProcessLogits apply the masks on
/// the host directly (ApplyMasksToSpan).</remarks>
public sealed class ConstrainedDecoder : IDisposable
{
    private readonly IConstraint _constraint;
    private readonly object[] _states;
    private readonly LiteRtLogitMaskRunner _runner;

    public ConstrainedDecoder(IConstraint constraint, int batchSize) : this(constraint, batchSize, LiteRtLogitMaskRunner.CreateForHost())
    {
    }

    private ConstrainedDecoder(IConstraint constraint, int batchSize, LiteRtLogitMaskRunner runner)
    {
        if (constraint is null) throw LiteRtLmException.Internal("Constraint must not be null.");
        if (batchSize <= 0) throw LiteRtLmException.Internal("Batch size must be positive.");
        _constraint = constraint;
        _states = [.. Enumerable.Range(0, batchSize).Select(_ => constraint.Start())];
        _runner = runner;
    }

    /// <summary>Create: a decoder whose masks <see cref="LiteRtLogitMaskRunner"/> applies for
    /// <paramref name="accelerator"/> (None: on the host); <paramref name="forceGraphOnHost"/> is the runner's test-only
    /// switch that sends host-memory logits through the mask graphs.</summary>
    public static ConstrainedDecoder Create(IConstraint constraint, int batchSize, LiteRT.Environment env,
        HardwareAccelerator accelerator = HardwareAccelerator.None, bool forceGraphOnHost = false)
    {
        if (constraint is null) throw LiteRtLmException.Internal("Constraint must not be null.");
        if (batchSize <= 0) throw LiteRtLmException.Internal("Batch size must be positive.");
        return new ConstrainedDecoder(constraint, batchSize, LiteRtLogitMaskRunner.Create(env, accelerator, forceGraphOnHost));
    }

    /// <summary>CreateForHost: a decoder that masks logits on the host.</summary>
    public static ConstrainedDecoder CreateForHost(IConstraint constraint, int batchSize = 1) => new(constraint, batchSize);

    public void Dispose() => _runner.Dispose();

    /// <summary>ProcessLogits(TensorBuffer): masks [batch_size, 1, vocab_size] float32 or float16 logits in place with one
    /// mask per sequence (LiteRtLogitMaskRunner::ApplyBatch).</summary>
    public void ProcessLogits(TensorBuffer logits)
    {
        var dims = logits.TensorType.Layout.Dimensions;
        if (dims.Length != 3) throw LiteRtLmException.Internal("Only support logits with dimensions [batch_size, 1, vocab_size].");
        if (dims[1] != 1) throw LiteRtLmException.Internal("Only support sequence length 1.");
        CheckBatchSize(dims[0]);
        var masks = new LogitMask?[_states.Length];
        for (int b = 0; b < masks.Length; b++) masks[b] = _constraint.ComputeMask(_states[b]);
        _runner.ApplyBatch(logits, masks);
    }

    /// <summary>ProcessLogits (ApplyMasksToSpan on host memory).</summary>
    public void ProcessLogits(Span<float> logits, int batchSize, int vocabSize)
    {
        CheckBatchSize(batchSize);
        CheckSpanSize(logits.Length, vocabSize);
        for (int b = 0; b < batchSize; b++)
            _constraint.ComputeMask(_states[b])?.Apply(logits.Slice(b * vocabSize, vocabSize));
    }

    /// <summary>ProcessLogits (ApplyMasksToSpan on host memory) for half logits.</summary>
    public void ProcessLogits(Span<Half> logits, int batchSize, int vocabSize)
    {
        CheckBatchSize(batchSize);
        CheckSpanSize(logits.Length, vocabSize);
        for (int b = 0; b < batchSize; b++)
            _constraint.ComputeMask(_states[b])?.Apply(logits.Slice(b * vocabSize, vocabSize));
    }

    private void CheckBatchSize(int batchSize)
    {
        if (batchSize != _states.Length)
            throw LiteRtLmException.Internal($"Batch size [{batchSize}] does not match the expected batch size [{_states.Length}].");
    }

    private void CheckSpanSize(int length, int vocabSize)
    {
        if (length < _states.Length * vocabSize)
            throw LiteRtLmException.Internal($"Check failed: span.size() >= masks.size() * vocab_size ({length} vs. {_states.Length * vocabSize})");
    }

    /// <summary>UpdateState(TensorBuffer): the int32 token ids of a [batch_size, 1] buffer.</summary>
    public void UpdateState(TensorBuffer nextTokenIds) => UpdateState(nextTokenIds.AsSpan<int>());

    /// <summary>UpdateState with AdvanceConstraintState: a constraint that ends starts over.</summary>
    public void UpdateState(ReadOnlySpan<int> nextTokenIds)
    {
        CheckBatchSize(nextTokenIds.Length);
        for (int i = 0; i < _states.Length; i++) _states[i] = AdvanceConstraintState(_constraint, _states[i], nextTokenIds[i]);
    }

    /// <summary>The constraint the decoder applies.</summary>
    public IConstraint Constraint => _constraint;

    /// <summary>GetState: the constraint state of sequence <paramref name="index"/>.</summary>
    public object GetState(int index)
    {
        if (index < 0 || index >= _states.Length)
            throw new LiteRtLmException(StatusCode.OutOfRange, $"Sequence index {index} is out of range [0, {_states.Length}).");
        return _states[index];
    }

    /// <summary>SetState: replaces the constraint state of sequence <paramref name="index"/>.</summary>
    public void SetState(int index, object state)
    {
        if (index < 0 || index >= _states.Length)
            throw new LiteRtLmException(StatusCode.OutOfRange, $"Sequence index {index} is out of range [0, {_states.Length}).");
        _states[index] = state ?? throw LiteRtLmException.InvalidArgument("Constraint state must not be null.");
    }

    /// <summary>AdvanceConstraintState: the state after <paramref name="tokenId"/>; a constraint that ends starts over.</summary>
    public static object AdvanceConstraintState(IConstraint constraint, object state, int tokenId)
    {
        var next = constraint.ComputeNext(state, tokenId);
        return constraint.IsEnded(next) ? constraint.Start() : next;
    }
}
