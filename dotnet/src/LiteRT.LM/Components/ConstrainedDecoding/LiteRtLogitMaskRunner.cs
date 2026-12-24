// Port of runtime/components/constrained_decoding/litert_logit_mask_runner.{h,cc}: applies LogitMasks to a logits
// buffer, on the host or through small lazily compiled LiteRT graphs (logits · weight + bias, with sign-dependent
// variants) that run on the accelerator the logits live on.
//
// Port notes:
// - Upstream builds the mask graphs with LiteRT's tensor library (tensor::LambdaModelRunner over
//   arithmetic_tflite: Add / Mul / Sub / Div / Relu); the port writes the same graphs as TFLite flatbuffers
//   (MaskGraphWriter: one subgraph, one signature with the inputs logits / weight / weight_neg / bias and the output
//   masked_logits, the ops ADD / MUL / SUB / DIV / RELU) and compiles them with LiteRT's CompiledModel. Run binds the
//   caller's logits buffer as both "logits" and "masked_logits" (in place), like upstream.
// - The GPU options of InitGpuOptions (external tensor patterns, precision) have no counterpart in the LiteRT port's
//   GpuOptions; a GPU accelerator gets the precision of the logits and the copy-back graph, as upstream. The GPU path is
//   not validated here (no GPU).
// - absl::Status errors are LiteRtLmException; UnimplementedError (masks the graphs cannot express) falls back to the
//   host, as upstream.
using System.Runtime.InteropServices;
using Google.FlatBuffers;
using LiteRT;
using LiteRtEnvironment = LiteRT.Environment;

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>
/// LiteRtLogitMaskRunner: applies <see cref="LogitMask"/>s to [batch, seq, vocab] logits. Host-memory logits are
/// masked in place on the CPU (unless the test-only <c>forceGraphOnHost</c> is set); with an accelerator, the masks are
/// unpacked into staging buffers and applied by a compiled graph; masks a graph cannot express (custom masks, nested
/// composites, some sign-dependent compositions) fall back to the host.
/// </summary>
public sealed class LiteRtLogitMaskRunner : IDisposable
{
    private const string LogitsTensorName = "logits";
    private const string MaskedLogitsTensorName = "masked_logits";

    // Mirrors the values ApplyBitmapImpl assigns on the host: -inf in FP32, the most negative finite half in FP16.
    private const float DisallowedBiasF32 = float.NegativeInfinity;
    private const float MaxFiniteF16 = 65504.0f;
    private const float DisallowedBiasF16 = -MaxFiniteF16;

    /// <summary>The graph variant that expresses a staged transform; each declares only the staging inputs it needs.</summary>
    internal enum GraphKind
    {
        /// <summary>masked_logits = logits + bias</summary>
        Bias,
        /// <summary>masked_logits = logits * weight</summary>
        Weight,
        /// <summary>masked_logits = logits * weight + bias</summary>
        WeightBias,
        /// <summary>masked_logits = relu(logits) * weight + min(logits, 0) * weight_neg</summary>
        SignDependent,
        /// <summary>... + bias</summary>
        SignDependentBias,
        /// <summary>masked_logits = relu(logits) * weight + min(logits, 0) / weight</summary>
        SignDependentReciprocal,
        /// <summary>... + bias</summary>
        SignDependentReciprocalBias,
        NumGraphKinds,
    }

    private struct Config
    {
        public int BatchSize, SequenceLength, VocabSize;
        public ElementType ElementType;
        public HardwareAccelerator Accelerator;
    }

    /// <summary>MaskFeatures: summary of the unpacked masks, to pick the cheapest graph.</summary>
    private struct MaskFeatures
    {
        public bool HasBias, HasWeights, HasSignDependent;
        public bool ReciprocalNeg;

        public static MaskFeatures Create() => new() { ReciprocalNeg = true };
    }

    /// <summary>SliceDirty: the token ids modified in one [vocab] staging slice by the last step.</summary>
    private sealed class SliceDirty
    {
        public readonly List<int> Bias = [];
        public readonly List<int> Weight = [];
    }

    /// <summary>A compiled mask graph and its staging input buffers.</summary>
    private sealed class MaskRunner : IDisposable
    {
        public required Model Model;
        public required CompiledModel Compiled;
        public required Dictionary<string, TensorBuffer> Staging;
        public TensorBuffer? Output;

        public void Dispose()
        {
            foreach (var b in Staging.Values) b.Dispose();
            Output?.Dispose();
            Compiled.Dispose();
            Model.Dispose();
        }
    }

    private readonly LiteRtEnvironment? _env;
    private Config _config;
    private Options _options = Options.Create();
    private readonly bool _forceGraphOnHost;
    private bool _initialized;
    private readonly MaskRunner?[] _runners = new MaskRunner?[(int)GraphKind.NumGraphKinds];
    private MaskRunner? _copyRunner;
    private bool _needsCopyBack;

    private float[] _hostBiasF32 = [], _hostWeightF32 = [], _hostWeightNegF32 = [];
    private Half[] _hostBiasF16 = [], _hostWeightF16 = [], _hostWeightNegF16 = [];
    private uint[] _disallowedStamp = [];
    private uint _disallowedGeneration;
    private SliceDirty[] _dirtyTokens = [];

    private LiteRtLogitMaskRunner(LiteRtEnvironment? env, HardwareAccelerator accelerator, bool forceGraphOnHost)
    {
        _env = env;
        _config.Accelerator = accelerator;
        _forceGraphOnHost = forceGraphOnHost;
    }

    /// <summary>Create: a runner whose mask graphs are compiled for <paramref name="accelerator"/> (None: always on the
    /// host). <paramref name="forceGraphOnHost"/> (test-only) sends host-memory buffers down the graph path.</summary>
    public static LiteRtLogitMaskRunner Create(LiteRtEnvironment env, HardwareAccelerator accelerator = HardwareAccelerator.None,
        bool forceGraphOnHost = false) => new(env, accelerator, forceGraphOnHost);

    /// <summary>CreateForHost: a runner that always masks on the host and needs no environment.</summary>
    public static LiteRtLogitMaskRunner CreateForHost() => new(null, HardwareAccelerator.None, false);

    public void Dispose()
    {
        for (int i = 0; i < _runners.Length; i++)
        {
            _runners[i]?.Dispose();
            _runners[i] = null;
        }
        _copyRunner?.Dispose();
        _copyRunner = null;
    }

    /// <summary>Apply: one mask for every row of [batch, 1, vocab] logits.</summary>
    public void Apply(TensorBuffer logits, LogitMask? mask)
    {
        if (mask is null) return;
        var dims = logits.TensorType.Layout.Dimensions;
        if (dims.Length != 3) throw Internal("Expected logits with dimensions [batch_size, sequence_length, vocab_size].");
        var batchMasks = new LogitMask?[dims[0]];
        Array.Fill(batchMasks, mask);
        ApplySlices(logits, batchMasks);
    }

    /// <summary>ApplySequence: one mask per position of [1, seq, vocab] logits.</summary>
    public void ApplySequence(TensorBuffer logits, IReadOnlyList<LogitMask?> masks) => ApplySlices(logits, [.. masks]);

    /// <summary>ApplyBatch: one mask per sequence of [batch, 1, vocab] logits.</summary>
    public void ApplyBatch(TensorBuffer logits, IReadOnlyList<LogitMask?> masks) => ApplySlices(logits, [.. masks]);

    /// <summary>NumCompiledGraphsForTesting: the mask graphs compiled so far.</summary>
    public int NumCompiledGraphsForTesting
    {
        get
        {
            int count = 0;
            foreach (var r in _runners)
                if (r != null) count++;
            return count;
        }
    }

    private static LiteRtLmException Internal(string message) => LiteRtLmException.Internal(message);

    // ------------------------------------------------------------------ graph selection

    internal static GraphKind SelectGraphKind(bool hasBias, bool hasWeights, bool hasSignDependent, bool reciprocalNeg)
    {
        if (hasSignDependent)
        {
            if (reciprocalNeg) return hasBias ? GraphKind.SignDependentReciprocalBias : GraphKind.SignDependentReciprocal;
            return hasBias ? GraphKind.SignDependentBias : GraphKind.SignDependent;
        }
        if (hasWeights) return hasBias ? GraphKind.WeightBias : GraphKind.Weight;
        return GraphKind.Bias;
    }

    private static GraphKind SelectGraphKind(in MaskFeatures f) => SelectGraphKind(f.HasBias, f.HasWeights, f.HasSignDependent, f.ReciprocalNeg);

    internal static bool NeedsBias(GraphKind kind) =>
        kind is GraphKind.Bias or GraphKind.WeightBias or GraphKind.SignDependentBias or GraphKind.SignDependentReciprocalBias;

    internal static bool NeedsWeight(GraphKind kind) => kind != GraphKind.Bias;

    internal static bool NeedsWeightNeg(GraphKind kind) => kind is GraphKind.SignDependent or GraphKind.SignDependentBias;

    // ------------------------------------------------------------------ graphs

    private void EnsureRunner(GraphKind kind)
    {
        if (_runners[(int)kind] != null) return;
        if (_env is null) throw Internal("Environment must not be null.");
        var w = new MaskGraphWriter(_config.ElementType == ElementType.Float32, [_config.BatchSize, _config.SequenceLength, _config.VocabSize]);
        int logits = w.Input(LogitsTensorName);
        int weight = NeedsWeight(kind) ? w.Input("weight") : -1;
        int weightNeg = NeedsWeightNeg(kind) ? w.Input("weight_neg") : -1;
        int bias = NeedsBias(kind) ? w.Input("bias") : -1;
        int masked = logits;
        switch (kind)
        {
            case GraphKind.Bias:
                // The bias Add below is the whole transform.
                break;
            case GraphKind.Weight:
            case GraphKind.WeightBias:
                masked = w.Binary(MaskGraphWriter.Mul, logits, weight);
                break;
            case GraphKind.SignDependent:
            case GraphKind.SignDependentBias:
            case GraphKind.SignDependentReciprocal:
            case GraphKind.SignDependentReciprocalBias:
            {
                // Relu(z) == max(z, 0) and z - Relu(z) == min(z, 0) split the logits into their positive and negative
                // parts, so each part gets its own multiplier without a data-dependent branch.
                int positive = w.Relu(logits);
                int negative = w.Binary(MaskGraphWriter.Sub, logits, positive);
                // The reciprocal variants divide by the weight instead of taking a second multiplier tensor.
                int scaledNegative = NeedsWeightNeg(kind)
                    ? w.Binary(MaskGraphWriter.Mul, negative, weightNeg)
                    : w.Binary(MaskGraphWriter.Div, negative, weight);
                masked = w.Binary(MaskGraphWriter.Add, w.Binary(MaskGraphWriter.Mul, positive, weight), scaledNegative);
                break;
            }
        }
        if (NeedsBias(kind)) masked = w.Binary(MaskGraphWriter.Add, masked, bias);
        // An identity transform cannot happen here (SelectGraphKind always adds an op), so masked is a new tensor.
        _runners[(int)kind] = Compile(w, masked);
    }

    private MaskRunner Compile(MaskGraphWriter w, int output)
    {
        var bytes = w.Finish(output, MaskedLogitsTensorName);
        var model = Model.CreateFromBuffer(bytes);
        CompiledModel compiled;
        try
        {
            compiled = CompiledModel.Create(_env!, model, _options);
        }
        catch
        {
            model.Dispose();
            throw;
        }
        var staging = new Dictionary<string, TensorBuffer>();
        var type = new RankedTensorType(_config.ElementType, new Layout([_config.BatchSize, _config.SequenceLength, _config.VocabSize]));
        foreach (var name in w.InputNames)
            if (name != LogitsTensorName) staging[name] = TensorBuffer.CreateManaged(type);
        return new MaskRunner { Model = model, Compiled = compiled, Staging = staging };
    }

    private void Init()
    {
        _options = Options.Create();
        _options.HardwareAccelerators = _config.Accelerator;
        if ((_config.Accelerator & HardwareAccelerator.Gpu) != 0)
        {
            // InitGpuOptions (see the port note): the precision of the logits.
            _options.Gpu.Precision = _config.ElementType == ElementType.Float32 ? GpuOptions.PrecisionType.Fp32 : GpuOptions.PrecisionType.Fp16;
            _needsCopyBack = true;
        }
        if (_needsCopyBack)
        {
            // Copy-back runner: masked_logits = Add(logits, 0), a separate dispatch for accelerators that cannot alias
            // a graph's input and output.
            if (_env is null) throw Internal("Environment must not be null.");
            _copyRunner?.Dispose();
            var w = new MaskGraphWriter(_config.ElementType == ElementType.Float32, [_config.BatchSize, _config.SequenceLength, _config.VocabSize]);
            int logits = w.Input(LogitsTensorName);
            _copyRunner = Compile(w, w.Binary(MaskGraphWriter.Add, logits, w.ScalarZero()));
        }
        int total = _config.BatchSize * _config.SequenceLength * _config.VocabSize;
        if (_config.ElementType == ElementType.Float32)
        {
            _hostBiasF32 = new float[total];
            _hostWeightF32 = new float[total];
            Array.Fill(_hostWeightF32, 1.0f);
            _hostWeightNegF32 = [];
            _hostBiasF16 = _hostWeightF16 = _hostWeightNegF16 = [];
        }
        else
        {
            _hostBiasF16 = new Half[total];
            _hostWeightF16 = new Half[total];
            Array.Fill(_hostWeightF16, (Half)1.0f);
            _hostWeightNegF16 = [];
            _hostBiasF32 = _hostWeightF32 = _hostWeightNegF32 = [];
        }
        // The staging buffers are back to the identity transform and resized.
        _dirtyTokens = new SliceDirty[_config.BatchSize * _config.SequenceLength];
        for (int i = 0; i < _dirtyTokens.Length; i++) _dirtyTokens[i] = new SliceDirty();
        _disallowedStamp = new uint[_config.VocabSize];
        _disallowedGeneration = 0;
        _initialized = true;
    }

    // ------------------------------------------------------------------ unpacking

    /// <summary>StagingNeeds: which staging buffers a step can need.</summary>
    private struct StagingNeeds
    {
        public bool SignDependent, NonReciprocal;
    }

    private static void ScanStagingNeeds(LogitMask? mask, ElementType elementType, ref StagingNeeds needs)
    {
        if (mask is null) return;
        switch (mask.Type)
        {
            case MaskType.Bitmap:
                // FP16 bans need weight = 0, which has no reciprocal.
                needs.NonReciprocal |= elementType == ElementType.Float16;
                return;
            case MaskType.Sparse:
                foreach (var entry in ((SparseLogitMask)mask).Entries)
                {
                    if (entry.Weight == 1.0f) continue;
                    needs.SignDependent |= entry.SignDependentWeight;
                    needs.NonReciprocal |= !entry.SignDependentWeight || entry.Weight == 0.0f;
                }
                return;
            case MaskType.Composite:
                foreach (var m in ((CompositeLogitMask)mask).Masks) ScanStagingNeeds(m, elementType, ref needs);
                return;
            default:
                // UnpackMask rejects a custom mask, so this only has to be conservative.
                needs.NonReciprocal = true;
                return;
        }
    }

    /// <summary>NegativeWeight: the multiplier of non-positive logits (a zero weight leaves the logit unchanged).</summary>
    private static float NegativeWeight(in SparseLogitMask.Entry entry)
    {
        if (!entry.SignDependentWeight) return entry.Weight;
        return entry.Weight != 0.0f ? 1.0f / entry.Weight : 1.0f;
    }

    private sealed class UnimplementedException(string message) : Exception(message);

    /// <summary>CollectMasks: the bitmap and sparse constituents of a mask, one composite level deep.</summary>
    private static void CollectMasks(LogitMask? mask, List<BitmapLogitMask> bitmaps, List<SparseLogitMask> sparses, bool allowComposite)
    {
        if (mask is null) return;
        switch (mask.Type)
        {
            case MaskType.Bitmap:
                bitmaps.Add((BitmapLogitMask)mask);
                return;
            case MaskType.Sparse:
                sparses.Add((SparseLogitMask)mask);
                return;
            case MaskType.Composite:
                if (!allowComposite)
                    throw new UnimplementedException("LiteRtLogitMaskRunner cannot express a CompositeLogitMask nested inside another " +
                                                     "CompositeLogitMask; mask the logits on the host with LogitMask::Apply instead.");
                foreach (var m in ((CompositeLogitMask)mask).Masks) CollectMasks(m, bitmaps, sparses, allowComposite: false);
                return;
        }
        throw new UnimplementedException(
            "LiteRtLogitMaskRunner cannot express a custom LogitMask; mask the logits on the host with LogitMask::Apply instead.");
    }

    /// <summary>The element-type operations of the staging buffers (StagingTraits).</summary>
    private interface IStaging<T> where T : unmanaged
    {
        static abstract float DisallowedBias { get; }
        static abstract bool IsHalf { get; }
        static abstract T FromFloat(float v);
        static abstract float ToFloat(T v);
    }

    private readonly struct F32 : IStaging<float>
    {
        public static float DisallowedBias => DisallowedBiasF32;
        public static bool IsHalf => false;
        public static float FromFloat(float v) => v;
        public static float ToFloat(float v) => v;
    }

    private readonly struct F16 : IStaging<Half>
    {
        public static float DisallowedBias => DisallowedBiasF16;
        public static bool IsHalf => true;
        // Clamped so an out-of-range accumulated weight or bias saturates instead of becoming an infinity.
        public static Half FromFloat(float v) => (Half)Math.Clamp(v, -MaxFiniteF16, MaxFiniteF16);
        public static float ToFloat(Half v) => (float)v;
    }

    /// <summary>UnpackMask: resets the tokens the previous step modified, then writes the mask into the [vocab] staging
    /// slices (bias, weight, weight_neg) and records the modified tokens. Throws UnimplementedException for masks the
    /// graphs cannot express.</summary>
    private void UnpackMask<T, TS>(LogitMask? mask, Span<T> bias, Span<T> weight, Span<T> weightNeg, SliceDirty dirty,
        ref MaskFeatures features) where T : unmanaged where TS : IStaging<T>
    {
        T identityWeight = TS.FromFloat(1.0f), zero = TS.FromFloat(0.0f), disallowed = TS.FromFloat(TS.DisallowedBias);
        const int FullResetDivisor = 8;
        int fullResetThreshold = _config.VocabSize / FullResetDivisor;
        if (dirty.Bias.Count >= fullResetThreshold) bias.Fill(zero);
        else
            foreach (int t in dirty.Bias) bias[t] = zero;
        if (dirty.Weight.Count >= fullResetThreshold)
        {
            weight.Fill(identityWeight);
            weightNeg.Fill(identityWeight);
        }
        else
        {
            bool hasWeightNeg = !weightNeg.IsEmpty;
            foreach (int t in dirty.Weight)
            {
                weight[t] = identityWeight;
                if (hasWeightNeg) weightNeg[t] = identityWeight;
            }
        }
        dirty.Bias.Clear();
        dirty.Weight.Clear();

        // Bumping the generation invalidates every stamp in one step; the (rare) wrap resets the array.
        if (_disallowedStamp.Length != _config.VocabSize)
        {
            _disallowedStamp = new uint[_config.VocabSize];
            _disallowedGeneration = 0;
        }
        if (++_disallowedGeneration == 0)
        {
            Array.Clear(_disallowedStamp);
            _disallowedGeneration = 1;
        }
        if (mask is null) return;

        var bitmaps = new List<BitmapLogitMask>();
        var sparses = new List<SparseLogitMask>();
        CollectMasks(mask, bitmaps, sparses, allowComposite: true);
        bool needsStamp = sparses.Count > 0;
        uint generation = _disallowedGeneration;
        var stamp = _disallowedStamp;

        // record_dirty: up to the threshold past which the next call resets the whole slice.
        void RecordDirty(List<int> list, int baseToken, int count)
        {
            int room = fullResetThreshold - list.Count;
            for (int i = 0; i < Math.Min(count, room); i++) list.Add(baseToken + i);
        }

        // ban_token: logits[token_id] = disallowed. In FP16 the weight is zeroed too (logit * 0 + -65504).
        bool hasBias = features.HasBias, hasWeights = features.HasWeights, reciprocalNeg = features.ReciprocalNeg;
        void BanToken(Span<T> bias, Span<T> weight, Span<T> weightNeg, int tokenId)
        {
            hasBias = true;
            bias[tokenId] = disallowed;
            RecordDirty(dirty.Bias, tokenId, 1);
            if (TS.IsHalf)
            {
                hasWeights = true;
                // A zero weight has no finite reciprocal.
                reciprocalNeg = false;
                weight[tokenId] = zero;
                if (!weightNeg.IsEmpty) weightNeg[tokenId] = zero;
                RecordDirty(dirty.Weight, tokenId, 1);
            }
            if (needsStamp) stamp[tokenId] = generation;
        }

        // ban_block: the 64 tokens of a bitmap word that disallows all of them.
        void BanBlock(Span<T> bias, Span<T> weight, Span<T> weightNeg, int baseToken)
        {
            hasBias = true;
            bias.Slice(baseToken, 64).Fill(disallowed);
            RecordDirty(dirty.Bias, baseToken, 64);
            if (TS.IsHalf)
            {
                hasWeights = true;
                reciprocalNeg = false;
                weight.Slice(baseToken, 64).Fill(zero);
                if (!weightNeg.IsEmpty) weightNeg.Slice(baseToken, 64).Fill(zero);
                RecordDirty(dirty.Weight, baseToken, 64);
            }
            if (needsStamp) stamp.AsSpan(baseToken, 64).Fill(generation);
        }

        // 1. Hard constraints, fused by intersecting their allowed sets (ApplyCompositeImpl's fused_word &=).
        if (bitmaps.Count > 0)
        {
            int minVocabSize = bitmaps[0].VocabSize;
            foreach (var bm in bitmaps) minVocabSize = Math.Min(minVocabSize, bm.VocabSize);
            int limit = Math.Clamp(minVocabSize, 0, _config.VocabSize);
            int numWords = minVocabSize > 0 ? (minVocabSize + 63) / 64 : 0;
            for (int wordIdx = 0; wordIdx < numWords; wordIdx++)
            {
                int baseToken = wordIdx * 64;
                if (baseToken >= limit) break;
                ulong fusedWord = ~0UL;
                foreach (var bm in bitmaps)
                {
                    fusedWord &= bm.Words[wordIdx];
                    if (fusedWord == 0) break;
                }
                // Every token in this word is allowed by every bitmap.
                if (fusedWord == ~0UL && baseToken + 64 <= limit) continue;
                int count = Math.Min(64, limit - baseToken);
                if (fusedWord == 0 && count == 64)
                {
                    BanBlock(bias, weight, weightNeg, baseToken);
                    continue;
                }
                ulong disallowedBits = ~fusedWord;
                for (int bit = 0; bit < count; bit++)
                    if (((disallowedBits >> bit) & 1) != 0) BanToken(bias, weight, weightNeg, baseToken + bit);
            }
            // Tokens past the narrowest bitmap's vocabulary are padding and always disallowed.
            for (int i = limit; i < _config.VocabSize; i++) BanToken(bias, weight, weightNeg, i);
        }

        // 2. Soft constraints, composed in order: (z * W + B) * w + b = z * (W * w) + (B * w + b).
        bool hasSignDependent = features.HasSignDependent;
        foreach (var sm in sparses)
        {
            foreach (var entry in sm.Entries)
            {
                int tokenId = entry.TokenId;
                if (tokenId < 0 || tokenId >= _config.VocabSize) continue;
                // A token already banned by a hard constraint stays banned.
                if (stamp[tokenId] == generation) continue;
                RecordDirty(dirty.Bias, tokenId, 1);
                float w = entry.Weight;
                float wNeg = NegativeWeight(entry);
                float oldBias = TS.ToFloat(bias[tokenId]);
                float oldWeight = TS.ToFloat(weight[tokenId]);
                // The graph splits on the sign of the original logit and adds one bias at the end: a sign-dependent
                // weight on top of a non-zero bias or a sign-flipping weight cannot be expressed.
                if (entry.SignDependentWeight && w != 1.0f && (oldBias != 0.0f || oldWeight < 0.0f))
                    throw new UnimplementedException(
                        "LiteRtLogitMaskRunner cannot compose a sign-dependent weight on top of an existing non-zero bias or " +
                        "sign-flipping weight; mask the logits on the host with LogitMask::Apply instead.");
                if (w != 1.0f)
                {
                    hasWeights = true;
                    hasSignDependent |= entry.SignDependentWeight;
                    if (!entry.SignDependentWeight || w == 0.0f) reciprocalNeg = false;
                    weight[tokenId] = TS.FromFloat(oldWeight * w);
                    if (!weightNeg.IsEmpty) weightNeg[tokenId] = TS.FromFloat(TS.ToFloat(weightNeg[tokenId]) * wNeg);
                    RecordDirty(dirty.Weight, tokenId, 1);
                }
                float newBias = oldBias * w + entry.Bias;
                if (newBias != 0.0f) hasBias = true;
                bias[tokenId] = TS.FromFloat(newBias);
            }
        }
        features.HasBias = hasBias;
        features.HasWeights = hasWeights;
        features.HasSignDependent = hasSignDependent;
        features.ReciprocalNeg = reciprocalNeg;
    }

    private void EnsureSignDependentStaging()
    {
        int total = _config.BatchSize * _config.SequenceLength * _config.VocabSize;
        if (_config.ElementType == ElementType.Float32)
        {
            if (_hostWeightNegF32.Length != total)
            {
                var grown = new float[total];
                Array.Fill(grown, 1.0f);
                _hostWeightNegF32.AsSpan(0, Math.Min(_hostWeightNegF32.Length, total)).CopyTo(grown);
                _hostWeightNegF32 = grown;
            }
        }
        else if (_hostWeightNegF16.Length != total)
        {
            var grown = new Half[total];
            Array.Fill(grown, (Half)1.0f);
            _hostWeightNegF16.AsSpan(0, Math.Min(_hostWeightNegF16.Length, total)).CopyTo(grown);
            _hostWeightNegF16 = grown;
        }
    }

    private bool HasSignDependentStaging() =>
        _config.ElementType == ElementType.Float32 ? _hostWeightNegF32.Length != 0 : _hostWeightNegF16.Length != 0;

    private void UnpackSlices(LogitMask?[] masks, out MaskFeatures features)
    {
        features = MaskFeatures.Create();
        int v = _config.VocabSize;
        for (int i = 0; i < masks.Length; i++)
        {
            int offset = i * v;
            if (_config.ElementType == ElementType.Float32)
                UnpackMask<float, F32>(masks[i], _hostBiasF32.AsSpan(offset, v), _hostWeightF32.AsSpan(offset, v),
                    _hostWeightNegF32.Length == 0 ? default : _hostWeightNegF32.AsSpan(offset, v), _dirtyTokens[i], ref features);
            else
                UnpackMask<Half, F16>(masks[i], _hostBiasF16.AsSpan(offset, v), _hostWeightF16.AsSpan(offset, v),
                    _hostWeightNegF16.Length == 0 ? default : _hostWeightNegF16.AsSpan(offset, v), _dirtyTokens[i], ref features);
        }
    }

    // ------------------------------------------------------------------ running

    private void RunMaskGraph(TensorBuffer logits, GraphKind kind)
    {
        bool isF32 = _config.ElementType == ElementType.Float32;
        var type = logits.TensorType;
        var dims = type.Layout.Dimensions;
        // The graphs were compiled for exactly this shape.
        if (dims.Length != 3) throw Internal("Expected logits with dimensions [batch_size, sequence_length, vocab_size].");
        if (dims[0] != _config.BatchSize) throw Internal("Logits batch size does not match the compiled graph.");
        if (dims[1] != _config.SequenceLength) throw Internal("Logits sequence length does not match the compiled graph.");
        if (dims[2] != _config.VocabSize) throw Internal("Logits vocab size does not match the compiled graph.");
        if (type.ElementType != _config.ElementType) throw Internal("Logits element type does not match the compiled graph.");
        // CompiledModel rejects output buffers that carry an event: wait for an asynchronously produced buffer first.
        if (logits.HasEvent)
        {
            logits.GetEvent().Wait();
            logits.ClearEvent();
        }
        var runner = _runners[(int)kind] ?? throw Internal("Mask graph was not compiled.");
        if (NeedsBias(kind)) Write(runner.Staging["bias"], isF32, _hostBiasF32, _hostBiasF16);
        if (NeedsWeight(kind)) Write(runner.Staging["weight"], isF32, _hostWeightF32, _hostWeightF16);
        if (NeedsWeightNeg(kind)) Write(runner.Staging["weight_neg"], isF32, _hostWeightNegF32, _hostWeightNegF16);
        var inputs = new Dictionary<string, TensorBuffer>(runner.Staging) { [LogitsTensorName] = logits };
        if (_copyRunner is null)
        {
            // In place: the caller's buffer is both the input and the output.
            runner.Compiled.Run(0, Ordered(runner, inputs), [logits]);
            return;
        }
        // Out of place: the mask graph writes its own output, which the copy-back graph copies over the logits.
        runner.Output ??= TensorBuffer.CreateManaged(type);
        runner.Compiled.Run(0, Ordered(runner, inputs), [runner.Output]);
        _copyRunner.Compiled.Run(0, [runner.Output], [logits]);
    }

    private static TensorBuffer[] Ordered(MaskRunner runner, Dictionary<string, TensorBuffer> buffers)
    {
        var signature = runner.Model.GetSignature(0);
        var result = new TensorBuffer[signature.InputNames.Count];
        for (int i = 0; i < result.Length; i++) result[i] = buffers[signature.InputNames[i]];
        return result;
    }

    private static void Write(TensorBuffer buffer, bool isF32, float[] f32, Half[] f16)
    {
        if (isF32) buffer.Write<float>(f32);
        else buffer.Write<Half>(f16);
    }

    /// <summary>ApplySlices: one mask per [vocab] slice of [batch, seq, vocab] logits.</summary>
    private void ApplySlices(TensorBuffer logits, LogitMask?[] masks)
    {
        bool allNull = true;
        foreach (var m in masks)
            if (m is not null) { allNull = false; break; }
        if (allNull) return;

        var type = logits.TensorType;
        var dims = type.Layout.Dimensions;
        if (dims.Length != 3) throw Internal("Expected logits with dimensions [batch_size, sequence_length, vocab_size].");
        int actualBatch = dims[0], actualSeq = dims[1], vocabSize = dims[2];
        var elementType = type.ElementType;
        if (elementType is not (ElementType.Float32 or ElementType.Float16)) throw Internal("Unsupported logits element type.");
        if (masks.Length != actualBatch * actualSeq) throw Internal("Mask count does not match batch_size * sequence_length.");
        var bufferType = logits.BufferType;

        // 1. Host-memory fast path: mask in place, unless a test asked for the graph path on host buffers.
        if (bufferType == TensorBufferType.HostMemory && !_forceGraphOnHost)
        {
            ApplyOnHost(logits, masks, vocabSize, elementType);
            return;
        }

        // 2. Device / LiteRT graph execution path.
        if (_config.Accelerator != HardwareAccelerator.None)
        {
            if (!_initialized || _config.BatchSize != actualBatch || _config.SequenceLength != actualSeq
                || _config.VocabSize != vocabSize || _config.ElementType != elementType)
            {
                _config.BatchSize = actualBatch;
                _config.SequenceLength = actualSeq;
                _config.VocabSize = vocabSize;
                _config.ElementType = elementType;
                for (int i = 0; i < _runners.Length; i++)
                {
                    _runners[i]?.Dispose();
                    _runners[i] = null;
                }
                Init();
            }
            var needs = new StagingNeeds();
            foreach (var m in masks) ScanStagingNeeds(m, _config.ElementType, ref needs);
            if (needs.SignDependent && needs.NonReciprocal) EnsureSignDependentStaging();
            if (_dirtyTokens.Length != masks.Length)
            {
                _dirtyTokens = new SliceDirty[masks.Length];
                for (int i = 0; i < _dirtyTokens.Length; i++) _dirtyTokens[i] = new SliceDirty();
            }
            try
            {
                UnpackSlices(masks, out var features);
                var kind = SelectGraphKind(features);
                if (NeedsWeightNeg(kind) && !HasSignDependentStaging())
                {
                    // Stage weight_neg and unpack again (idempotent: the dirty lists undo the first pass).
                    EnsureSignDependentStaging();
                    UnpackSlices(masks, out features);
                    kind = SelectGraphKind(features);
                }
                if (!features.HasBias && !features.HasWeights) return;
                EnsureRunner(kind);
                RunMaskGraph(logits, kind);
                return;
            }
            catch (UnimplementedException)
            {
                // A mask the graphs cannot express: the host fallback below.
            }
        }

        // 3. CPU fallback: no accelerator, or a mask the graphs cannot express.
        if (bufferType == TensorBufferType.HostMemory)
        {
            ApplyOnHost(logits, masks, vocabSize, elementType);
            return;
        }
        if (elementType == ElementType.Float32)
        {
            var vec = logits.ToArray<float>();
            ApplyMasksToSpan<float>(vec, masks, vocabSize);
            logits.Write<float>(vec);
        }
        else
        {
            var vec = logits.ToArray<Half>();
            ApplyMasksToSpan<Half>(vec, masks, vocabSize);
            logits.Write<Half>(vec);
        }
    }

    private static void ApplyOnHost(TensorBuffer logits, LogitMask?[] masks, int vocabSize, ElementType elementType)
    {
        if (elementType == ElementType.Float32) ApplyMasksToSpan(logits.AsSpan<float>(), masks, vocabSize);
        else ApplyMasksToSpan(logits.AsSpan<Half>(), masks, vocabSize);
    }

    /// <summary>ApplyMasksToSpan: mask i to slice i of [batch * seq, vocab].</summary>
    private static void ApplyMasksToSpan<T>(Span<T> span, LogitMask?[] masks, int vocabSize) where T : unmanaged
    {
        if (span.Length < masks.Length * vocabSize)
            throw Internal($"Check failed: span.size() >= masks.size() * vocab_size ({span.Length} vs. {masks.Length * vocabSize})");
        for (int i = 0; i < masks.Length; i++)
        {
            var m = masks[i];
            if (m is null) continue;
            var slice = span.Slice(i * vocabSize, vocabSize);
            if (typeof(T) == typeof(float)) m.Apply(MemoryMarshal.Cast<T, float>(slice));
            else m.Apply(MemoryMarshal.Cast<T, Half>(slice));
        }
    }
}

/// <summary>
/// Writes the mask graphs as TFLite flatbuffers: one subgraph of [batch, seq, vocab] tensors of one float type, inputs
/// in the order they are declared, elementwise ADD / MUL / SUB / DIV / RELU ops, one signature "mask".
/// Port note: stands for LiteRT's tensor graph builder (tensor::LambdaModelRunner / arithmetic_tflite).
/// </summary>
internal sealed class MaskGraphWriter(bool float32, int[] shape)
{
    // BuiltinOperator / BuiltinOptions of tflite/converter/schema/schema.fbs.
    public const int Add = 0, Mul = 18, ReluOp = 19, Sub = 41, Div = 42;
    private static int OptionsType(int op) => op switch { Add => 11, Mul => 21, Sub => 28, Div => 29, _ => 0 };

    private readonly List<(string Name, int[] Shape, byte[]? Data)> _tensors = [];
    private readonly List<int> _inputs = [];
    private readonly List<(int Op, int[] Inputs, int Output)> _ops = [];

    public IEnumerable<string> InputNames => _inputs.Select(i => _tensors[i].Name);

    private int Tensor(string name, int[]? dims = null, byte[]? data = null)
    {
        _tensors.Add((name, dims ?? shape, data));
        return _tensors.Count - 1;
    }

    public int Input(string name)
    {
        int t = Tensor(name);
        _inputs.Add(t);
        return t;
    }

    /// <summary>A scalar zero constant of the graph's element type.</summary>
    public int ScalarZero() => Tensor("zero", [], float32 ? new byte[4] : new byte[2]);

    public int Binary(int op, int a, int b)
    {
        int o = Tensor($"t{_tensors.Count}");
        _ops.Add((op, [a, b], o));
        return o;
    }

    public int Relu(int a)
    {
        int o = Tensor($"t{_tensors.Count}");
        _ops.Add((ReluOp, [a], o));
        return o;
    }

    public byte[] Finish(int output, string outputName)
    {
        _tensors[output] = (outputName, _tensors[output].Shape, _tensors[output].Data);
        var b = new FlatBufferBuilder(1024);
        // Buffers: 0 is the empty buffer, then one per constant.
        var bufferOffsets = new List<Offset<Buffer>> { EmptyBuffer(b) };
        var tensorBuffer = new int[_tensors.Count];
        for (int i = 0; i < _tensors.Count; i++)
        {
            if (_tensors[i].Data is not { } data) continue;
            b.StartVector(1, data.Length, 16);
            for (int k = data.Length - 1; k >= 0; k--) b.AddByte(data[k]);
            int dataVec = b.EndVector().Value;
            b.StartTable(1);
            b.AddOffset(0, dataVec, 0);
            bufferOffsets.Add(new Offset<Buffer>(b.EndTable()));
            tensorBuffer[i] = bufferOffsets.Count - 1;
        }
        var tensorOffsets = new int[_tensors.Count];
        for (int i = 0; i < _tensors.Count; i++)
        {
            var name = b.CreateString(_tensors[i].Name);
            var dims = IntVector(b, _tensors[i].Shape);
            b.StartTable(4);
            b.AddOffset(0, dims, 0);              // shape
            b.AddOffset(3, name.Value, 0);        // name
            b.AddUint(2, (uint)tensorBuffer[i], 0); // buffer
            b.AddSbyte(1, (sbyte)(float32 ? 0 : 1), 0); // type: FLOAT32 / FLOAT16
            tensorOffsets[i] = b.EndTable();
        }
        var codes = _ops.Select(o => o.Op).Distinct().ToList();
        var opOffsets = new int[_ops.Count];
        for (int i = 0; i < _ops.Count; i++)
        {
            var (op, inputs, outputIndex) = _ops[i];
            int options = 0;
            if (OptionsType(op) != 0)
            {
                b.StartTable(1); // fused_activation_function = NONE
                options = b.EndTable();
            }
            var ins = IntVector(b, inputs);
            var outs = IntVector(b, [outputIndex]);
            b.StartTable(5);
            b.AddUint(0, (uint)codes.IndexOf(op), 0);
            b.AddOffset(1, ins, 0);
            b.AddOffset(2, outs, 0);
            if (options != 0)
            {
                b.AddByte(3, (byte)OptionsType(op), 0);
                b.AddOffset(4, options, 0);
            }
            opOffsets[i] = b.EndTable();
        }
        var tensorsVec = TableVector(b, tensorOffsets);
        var inputsVec = IntVector(b, [.. _inputs]);
        var outputsVec = IntVector(b, [output]);
        var opsVec = TableVector(b, opOffsets);
        var sgName = b.CreateString("main");
        b.StartTable(5);
        b.AddOffset(0, tensorsVec, 0);
        b.AddOffset(1, inputsVec, 0);
        b.AddOffset(2, outputsVec, 0);
        b.AddOffset(3, opsVec, 0);
        b.AddOffset(4, sgName.Value, 0);
        int subgraph = b.EndTable();

        var codeOffsets = new int[codes.Count];
        for (int i = 0; i < codes.Count; i++)
        {
            b.StartTable(4);
            b.AddSbyte(0, (sbyte)codes[i], 0); // deprecated_builtin_code
            b.AddInt(2, 1, 1);                  // version
            b.AddInt(3, codes[i], 0);           // builtin_code
            codeOffsets[i] = b.EndTable();
        }
        int TensorMap(int tensor)
        {
            var name = b.CreateString(_tensors[tensor].Name);
            b.StartTable(2);
            b.AddOffset(0, name.Value, 0);
            b.AddUint(1, (uint)tensor, 0);
            return b.EndTable();
        }
        var sigIns = TableVector(b, [.. _inputs.Select(TensorMap)]);
        var sigOuts = TableVector(b, [TensorMap(output)]);
        var sigKey = b.CreateString("mask");
        b.StartTable(5);
        b.AddOffset(0, sigIns, 0);
        b.AddOffset(1, sigOuts, 0);
        b.AddOffset(2, sigKey.Value, 0);
        b.AddUint(4, 0, 0);
        int signature = b.EndTable();

        var codesVec = TableVector(b, codeOffsets);
        var subgraphsVec = TableVector(b, [subgraph]);
        var buffersVec = TableVector(b, [.. bufferOffsets.Select(o => o.Value)]);
        var signaturesVec = TableVector(b, [signature]);
        var description = b.CreateString("LiteRtLogitMaskRunner mask graph");
        b.StartTable(8);
        b.AddUint(0, 3, 0);                       // version
        b.AddOffset(1, codesVec, 0);              // operator_codes
        b.AddOffset(2, subgraphsVec, 0);          // subgraphs
        b.AddOffset(3, description.Value, 0);     // description
        b.AddOffset(4, buffersVec, 0);            // buffers
        b.AddOffset(7, signaturesVec, 0);         // signature_defs
        int model = b.EndTable();
        b.Finish(model, "TFL3");
        return b.SizedByteArray();
    }

    private readonly struct Buffer;

    private static Offset<Buffer> EmptyBuffer(FlatBufferBuilder b)
    {
        b.StartTable(1);
        return new Offset<Buffer>(b.EndTable());
    }

    private static int IntVector(FlatBufferBuilder b, int[] values)
    {
        b.StartVector(4, values.Length, 4);
        for (int i = values.Length - 1; i >= 0; i--) b.AddInt(values[i]);
        return b.EndVector().Value;
    }

    private static int TableVector(FlatBufferBuilder b, int[] offsets)
    {
        b.StartVector(4, offsets.Length, 4);
        for (int i = offsets.Length - 1; i >= 0; i--) b.AddOffset(offsets[i]);
        return b.EndVector().Value;
    }
}
