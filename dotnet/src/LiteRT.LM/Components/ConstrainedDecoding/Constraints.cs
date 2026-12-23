// Port of runtime/components/constrained_decoding/: logit_mask.{h,cc}, constraint.h, composite_constraint.{h,cc},
// constrained_decoder.{h,cc} (the host path of LiteRtLogitMaskRunner), repetition_penalty_{config.h,constraint.{h,cc}},
// no_repeat_ngram_{config.h,constraint.{h,cc}} and suppress_tokens_{config.h,constraint.{h,cc}}.
//
// Port note: the accelerator graphs of LiteRtLogitMaskRunner are not ported. On the CPU with host-memory logits upstream
// applies the masks on the host, as here. The LLGuidance constraints are in LlgConstraint.cs, the thinking budget
// constraint in ThinkingBudgetConstraint.cs.

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>LogitMask: an in-place transformation of one candidate's logits.</summary>
public abstract class LogitMask
{
    public abstract void Apply(Span<float> logits);
}

/// <summary>BitmapLogitMask: allowed tokens as a bitmap; disallowed logits (and those past the vocabulary) become -inf.</summary>
public sealed class BitmapLogitMask : LogitMask
{
    public int VocabSize { get; }
    public ulong[] Words { get; }

    public BitmapLogitMask(int vocabSize, ulong[] words)
    {
        VocabSize = vocabSize;
        int required = vocabSize > 0 ? (vocabSize + 63) / 64 : 0;
        Words = words.Length >= required ? words : [.. words, .. new ulong[required - words.Length]];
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

    public override void Apply(Span<float> logits) => ApplyWords(Words, VocabSize, logits);

    /// <summary>ApplyBitmapImpl: disallowed logits (and those past the vocabulary) become -inf.</summary>
    /// <remarks>Port note: words without any allowed token are filled at once and only the zero bits of the others
    /// are visited (upstream tests every bit); the result is the same.</remarks>
    internal static void ApplyWords(ReadOnlySpan<ulong> words, int vocabSize, Span<float> logits)
    {
        int limit = Math.Min(logits.Length, vocabSize);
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
                logits.Slice(w * 64, (end - w) * 64).Fill(float.NegativeInfinity);
                w = end;
                continue;
            }
            ulong disallowed = ~word;
            int baseToken = w * 64;
            while (disallowed != 0)
            {
                logits[baseToken + System.Numerics.BitOperations.TrailingZeroCount(disallowed)] = float.NegativeInfinity;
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
                logits[baseToken + System.Numerics.BitOperations.TrailingZeroCount(disallowed)] = float.NegativeInfinity;
                disallowed &= disallowed - 1;
            }
        }
        // Tokens past the words (a short bitmap) and past the vocabulary are disallowed.
        int covered = Math.Min(limit, words.Length * 64);
        if (covered < logits.Length) logits[covered..].Fill(float.NegativeInfinity);
    }
}

/// <summary>SparseLogitMask: per-token affine updates of the logits.</summary>
public class SparseLogitMask(IReadOnlyList<SparseLogitMask.Entry> entries) : LogitMask
{
    /// <summary>logit' = logit * weight + bias, or with <see cref="SignDependentWeight"/> logit / weight + bias for
    /// logits that are not positive.</summary>
    public readonly record struct Entry(int TokenId, float Weight, float Bias, bool SignDependentWeight = false);

    public IReadOnlyList<Entry> Entries { get; } = entries;

    /// <summary>ApplySparseImpl: masked-out (-inf or lowest) logits stay as they are.</summary>
    public override void Apply(Span<float> logits)
    {
        foreach (var e in Entries)
        {
            if (e.TokenId < 0 || e.TokenId >= logits.Length) continue;
            float val = logits[e.TokenId];
            if (float.IsNegativeInfinity(val) || val <= float.MinValue) continue;
            if (e.SignDependentWeight)
                val = val > 0.0f ? val * e.Weight + e.Bias : (e.Weight != 0.0f ? val / e.Weight : val) + e.Bias;
            else
                val = val * e.Weight + e.Bias;
            logits[e.TokenId] = val;
        }
    }
}

/// <summary>CompositeLogitMask: fuses the bitmaps, then applies the other masks and the sparse masks.</summary>
public sealed class CompositeLogitMask : LogitMask
{
    private readonly List<LogitMask> _masks = [];

    public void AddMask(LogitMask mask) => _masks.Add(mask);

    /// <summary>The masks, in the order they were added.</summary>
    public IReadOnlyList<LogitMask> Masks => _masks;

    /// <summary>ApplyCompositeImpl: the bitmaps (fused upstream: a token is allowed when every bitmap allows it, up to the
    /// smallest vocabulary), then the other masks, then the sparse masks.</summary>
    /// <remarks>Port note: the bitmaps are applied one after the other instead of fused into a new bitmap (no
    /// allocation per step); -inf is idempotent, so the logits are the same.</remarks>
    public override void Apply(Span<float> logits)
    {
        if (_masks.Count == 0) return;
        foreach (var m in _masks)
            if (m is BitmapLogitMask b) b.Apply(logits);
        foreach (var m in _masks)
            if (m is not BitmapLogitMask and not SparseLogitMask) m.Apply(logits);
        foreach (var m in _masks)
            if (m is SparseLogitMask sp) sp.Apply(logits);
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
        if (!config.Enabled || s.TokenCounts.Count == 0) return new SparseLogitMask([]);
        var entries = new List<SparseLogitMask.Entry>(s.TokenCounts.Count);
        float penalty = config.RepetitionPenalty;
        foreach (var (tokenId, count) in s.TokenCounts.OrderBy(kv => kv.Key))
        {
            if (count <= 0 || tokenId < 0 || tokenId >= vocabSize) continue;
            float bias = -(config.PresencePenalty + count * config.FrequencyPenalty);
            // RepetitionPenaltyMask::ToSparseEntries.
            bool penalize = penalty > 1.0f;
            entries.Add(new SparseLogitMask.Entry(tokenId, penalize ? 1.0f / penalty : 1.0f, bias, penalize));
        }
        return new SparseLogitMask(entries);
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
    private readonly List<IConstraint> _constraints = [];

    public int VocabularySize { get; private set; }
    public bool IsEmpty => _constraints.Count == 0;

    public void AddConstraint(IConstraint constraint)
    {
        if (VocabularySize <= 0) VocabularySize = constraint.VocabularySize;
        else if (constraint.VocabularySize != VocabularySize)
            throw LiteRtLmException.InvalidArgument(
                $"Constraint vocabulary size ({constraint.VocabularySize}) does not match composite vocabulary size ({VocabularySize}).");
        _constraints.Add(constraint);
    }

    public object Start() => _constraints.Select(c => c.Start()).ToArray();

    public bool IsEnded(object state)
    {
        var states = (object[])state;
        for (int i = 0; i < _constraints.Count; i++)
            if (_constraints[i].IsEnded(states[i])) return true;
        return false;
    }

    public object ComputeNext(object state, int token)
    {
        if (VocabularySize > 0 && (token < 0 || token >= VocabularySize)) throw LiteRtLmException.InvalidArgument("Invalid token id.");
        var states = (object[])state;
        return _constraints.Select((c, i) => c.ComputeNext(states[i], token)).ToArray();
    }

    public LogitMask? ComputeMask(object state)
    {
        var states = (object[])state;
        var mask = new CompositeLogitMask();
        for (int i = 0; i < _constraints.Count; i++)
            if (_constraints[i].ComputeMask(states[i]) is { } m) mask.AddMask(m);
        return mask;
    }
}

/// <summary>ConstrainedDecoder: one constraint state per output candidate, applied to [batch, 1, vocab] logits.</summary>
public sealed class ConstrainedDecoder
{
    private readonly IConstraint _constraint;
    private readonly object[] _states;

    public ConstrainedDecoder(IConstraint constraint, int batchSize)
    {
        if (batchSize <= 0) throw LiteRtLmException.Internal("Batch size must be positive.");
        _constraint = constraint;
        _states = [.. Enumerable.Range(0, batchSize).Select(_ => constraint.Start())];
    }

    /// <summary>ProcessLogits (ApplyMasksToSpan on host memory).</summary>
    public void ProcessLogits(Span<float> logits, int batchSize, int vocabSize)
    {
        if (batchSize != _states.Length)
            throw LiteRtLmException.Internal($"Batch size [{batchSize}] does not match the expected batch size [{_states.Length}].");
        for (int b = 0; b < batchSize; b++)
            _constraint.ComputeMask(_states[b])?.Apply(logits.Slice(b * vocabSize, vocabSize));
    }

    /// <summary>UpdateState with AdvanceConstraintState: a constraint that ends starts over.</summary>
    public void UpdateState(ReadOnlySpan<int> nextTokenIds)
    {
        if (nextTokenIds.Length != _states.Length)
            throw LiteRtLmException.Internal($"Batch size [{nextTokenIds.Length}] does not match the expected batch size [{_states.Length}].");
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
