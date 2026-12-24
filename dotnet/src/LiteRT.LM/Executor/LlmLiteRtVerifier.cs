// Port of runtime/executor/llm_litert_verifier.{h,cc}: draft verification with the verify signatures of a base model
// (ValidateDraftTokenIds, SelectVerifyWidth, EvaluateVerifyPass, FindVerifySignatures, DraftConstraintStates,
// LlmLiteRtVerifier, LlmLiteRtDraftVerifier), on the CPU.
//
// Port notes: the verifier's sampler is the CPU TopPSampler (CreateMtpGreedySampler / UpdateOrRecreateSampler on the
// CPU: a sampler for a larger top-k is the same CPU sampler, so it is updated in place). LiteRtLogitMaskRunner on the
// host applies each row's mask to its row of the logits. Statuses become exceptions with upstream's codes and texts; a
// verify signature that can't be used keeps its reason as text. The buffer duplicates of upstream's active buffer maps
// are the same buffers here (a duplicate shares its memory). std::uniform_real_distribution<double>(0, 1) over the
// session's mt19937_64 is libc++'s generate_canonical: one 64-bit draw times 2^-64.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>The outcome of a verify pass.</summary>
public readonly record struct VerifyPassOutcome(int NumAccepted, int? NextToken, int NumLenientAccepted = 0);

/// <summary>A verify signature of a base model: its width W (0 if unusable) and, if draft verification can't use it,
/// why (null if it can).</summary>
public sealed record VerifySignatureInfo(string Key, int Width, string? Error)
{
    public bool IsOk => Error is null;
}

/// <summary>The free functions of llm_litert_verifier.h.</summary>
public static class DraftVerification
{
    public const string VerifySignaturePrefix = "verify";
    private const string LogitsName = "logits";

    /// <summary>Port of <c>ValidateDraftTokenIds</c>.</summary>
    public static void ValidateDraftTokenIds(ReadOnlySpan<int> draftTokenIds, int vocabSize)
    {
        if (draftTokenIds.IsEmpty) throw LiteRtLmException.InvalidArgument("The draft is empty.");
        foreach (int id in draftTokenIds)
            if (id < 0 || id >= vocabSize)
                throw LiteRtLmException.InvalidArgument($"The draft token id {id} is outside of the vocabulary of size {vocabSize}.");
    }

    /// <summary>Port of <c>SelectVerifyWidth</c>: the smallest width that takes all drafts, else the largest, among the
    /// widths whose pass fits into the KV cache.</summary>
    public static int? SelectVerifyWidth(ReadOnlySpan<int> widths, int numDrafts, int position, int kvCacheSize)
    {
        int? smallestComplete = null, largest = null;
        foreach (int width in widths)
        {
            if (position + width > kvCacheSize) continue;
            if (width >= numDrafts + 1 && (smallestComplete is null || width < smallestComplete)) smallestComplete = width;
            if (largest is null || width > largest) largest = width;
        }
        return smallestComplete ?? largest;
    }

    /// <summary>Port of <c>EvaluateVerifyPass</c> (exact).</summary>
    public static VerifyPassOutcome EvaluateVerifyPass(ReadOnlySpan<int> passTokens, ReadOnlySpan<int> drafts, int numDraftInputs) =>
        EvaluateVerifyPass(passTokens, drafts, numDraftInputs, 0.0f, _ => 1.0);

    /// <summary>Port of <c>EvaluateVerifyPass</c> with lenience.</summary>
    public static VerifyPassOutcome EvaluateVerifyPass(ReadOnlySpan<int> passTokens, ReadOnlySpan<int> drafts, int numDraftInputs, float lenience,
        Func<int, double> uniform)
    {
        int numChecked = Math.Min(numDraftInputs + 1, drafts.Length);
        int accepted = 0, lenient = 0;
        while (accepted < numChecked)
        {
            int i = accepted;
            if (passTokens[i] == drafts[i]) ++accepted;
            else if (lenience > 0.0f && uniform(i) < lenience)
            {
                ++accepted;
                ++lenient;
            }
            else break;
        }
        int? next = accepted <= numDraftInputs ? passTokens[accepted] : null;
        return new VerifyPassOutcome(accepted, next, lenient);
    }

    private static int[] Dims(RankedTensorType t) => t.Layout.Dimensions;

    private static bool SameType(RankedTensorType a, RankedTensorType b) =>
        a.ElementType == b.ElementType && a.Layout.Dimensions.AsSpan().SequenceEqual(b.Layout.Dimensions);

    private static bool IsLoRABufferInputName(string name) => name.StartsWith("lora_", StringComparison.Ordinal);

    private static List<string> SortedNames(IEnumerable<string> names, Func<string, bool> keep)
    {
        var r = names.Where(keep).ToList();
        r.Sort(StringComparer.Ordinal);
        return r;
    }

    private sealed record DecodeSignatureFacts(ModelSignatures Signatures, int VocabSize, List<string> StateInputs, List<string> StateOutputs,
        List<string> LoraInputs);

    private static DecodeSignatureFacts GetDecodeSignatureFacts(CompiledModel model, Signature decode, LitertState state)
    {
        var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(decode.InputNames, decode.OutputNames);
        var logitsDims = Dims(model.GetOutputTensorType(decode.Key, signatures.OutputLogits));
        if (logitsDims.Length != 3) throw LiteRtLmException.Internal("Check failed: logits_dims.size() == 3");
        return new DecodeSignatureFacts(signatures, logitsDims[2], SortedNames(decode.InputNames, state.Contains),
            SortedNames(decode.OutputNames, state.Contains), SortedNames(decode.InputNames, IsLoRABufferInputName));
    }

    /// <summary>CheckRowsLikeDecodeInput: the input has decode's [1, 1, ...] shape with W rows, and its element type.</summary>
    private static string? CheckRowsLikeDecodeInput(CompiledModel model, Signature verify, Signature decode, string name, string? decodeName, int width)
    {
        if (decodeName is null) return $"It takes {name}, but decode doesn't.";
        var decodeType = model.GetInputTensorType(decode.Key, decodeName);
        var expected = (int[])Dims(decodeType).Clone();
        if (expected.Length < 3 || expected[0] != 1 || expected[1] != 1) return $"Decode's {decodeName} must have the shape [1, 1, ...].";
        expected[1] = width;
        var type = model.GetInputTensorType(verify.Key, name);
        if (!Dims(type).AsSpan().SequenceEqual(expected) || type.ElementType != decodeType.ElementType)
            return $"Its {name} must have the shape [{string.Join(", ", expected)}] and the element type of decode's {decodeName}.";
        return null;
    }

    /// <summary>CheckVerifySignature: the width of the verify signature, or why draft verification can't use it.</summary>
    private static (int Width, string? Error) CheckVerifySignature(CompiledModel model, Signature verify, Signature decode, DecodeSignatureFacts facts,
        LitertState state, bool hasEmbeddingLookup, bool hasPerLayerEmbeddingLookup)
    {
        var s = ExecutorUtils.GetModelSignaturesFromInputOutputNames(verify.InputNames, verify.OutputNames, strict: false);
        if (s.InputPositions.Length == 0) return (0, "It has no positions input.");
        var posType = model.GetInputTensorType(verify.Key, s.InputPositions);
        var posDims = Dims(posType);
        if (posDims.Length != 1 || posDims[0] < 1) return (0, "Its positions must have the shape [W] with W >= 1.");
        if (posType.ElementType != ElementType.Int32) return (0, "Its positions must be int32.");
        int width = posDims[0];
        if (s.OutputLogits.Length == 0) return (0, "It has no logits output.");
        if (!Dims(model.GetOutputTensorType(verify.Key, s.OutputLogits)).AsSpan().SequenceEqual([1, width, facts.VocabSize]))
            return (0, $"Its logits must have the shape [1, {width}, {facts.VocabSize}] (the vocabulary size of decode).");
        if (s.InputTokens.Length > 0)
        {
            if (s.InputEmbeddings is not null || s.InputPerLayerEmbeddings is not null) return (0, "It takes both tokens and embeddings.");
            var tokensType = model.GetInputTensorType(verify.Key, s.InputTokens);
            if (!Dims(tokensType).AsSpan().SequenceEqual([1, width])) return (0, $"Its tokens must have the shape [1, {width}].");
            if (tokensType.ElementType != ElementType.Int32) return (0, "Its tokens must be int32.");
        }
        else if (s.InputEmbeddings is null) return (0, "It takes neither tokens nor embeddings.");
        else if (!hasEmbeddingLookup) return (0, "It takes embeddings, but the model has no embedding lookup.");
        else if (s.InputPerLayerEmbeddings is not null && !hasPerLayerEmbeddingLookup)
            return (0, "It takes per-layer embeddings, but the model has no per-layer embedding lookup.");
        else
        {
            if (CheckRowsLikeDecodeInput(model, verify, decode, s.InputEmbeddings, facts.Signatures.InputEmbeddings, width) is { } e) return (0, e);
            if (s.InputPerLayerEmbeddings is not null &&
                CheckRowsLikeDecodeInput(model, verify, decode, s.InputPerLayerEmbeddings, facts.Signatures.InputPerLayerEmbeddings, width) is { } e2)
                return (0, e2);
        }
        if (s.InputAttnMaskLocal is not null || facts.Signatures.InputAttnMaskLocal is not null)
            return (0, "Models with a local attention mask (ring-buffer KV caches) are not supported.");
        if (!state.IsRewindable)
            return (0, "Models whose state cannot be rewound by moving the step back (local KV caches, linear attention) are not supported.");
        if ((s.InputInt32Param is not null) != (facts.Signatures.InputInt32Param is not null))
            return (0, "It must have a param tensor if and only if decode has one.");
        var stateInputs = SortedNames(verify.InputNames, state.Contains);
        var stateOutputs = SortedNames(verify.OutputNames, state.Contains);
        bool sameKvCache = stateInputs.SequenceEqual(facts.StateInputs) && stateOutputs.SequenceEqual(facts.StateOutputs);
        foreach (var name in stateInputs)
        {
            if (!sameKvCache) break;
            sameKvCache = SameType(model.GetInputTensorType(verify.Key, name), model.GetInputTensorType(decode.Key, name));
        }
        foreach (var name in stateOutputs)
        {
            if (!sameKvCache) break;
            sameKvCache = SameType(model.GetOutputTensorType(verify.Key, name), model.GetOutputTensorType(decode.Key, name));
        }
        if (!sameKvCache) return (0, "It must have the same KV cache tensors as decode.");
        if (!SortedNames(verify.InputNames, IsLoRABufferInputName).SequenceEqual(facts.LoraInputs)) return (0, "It must have the same LoRA inputs as decode.");
        foreach (var name in verify.InputNames)
        {
            if (state.Contains(name) || IsLoRABufferInputName(name) || name == s.InputPositions || name == s.InputTokens || name == s.InputAttnMask ||
                name == s.InputEmbeddings || name == s.InputPerLayerEmbeddings || name == s.InputInt32Param)
                continue;
            return (0, $"It has an unknown input: {name}.");
        }
        if (width > state.NumEntries) return (0, $"Its width {width} exceeds the KV cache size {state.NumEntries}.");
        return (width, null);
    }

    /// <summary>Port of <c>FindVerifySignatures</c>: the model's signatures whose key starts with "verify", in the model's
    /// order, and whether draft verification can use them with the KV cache of the decode signature.</summary>
    public static List<VerifySignatureInfo> FindVerifySignatures(Model desc, CompiledModel model, string decodeSignatureKey, LitertState state,
        IReadOnlyCollection<string> selectedSignatures, bool hasEmbeddingLookup, bool hasPerLayerEmbeddingLookup)
    {
        var decode = desc.GetSignature(decodeSignatureKey);
        var facts = GetDecodeSignatureFacts(model, decode, state);
        var infos = new List<VerifySignatureInfo>();
        foreach (var sig in desc.Signatures)
        {
            if (!sig.Key.StartsWith(VerifySignaturePrefix, StringComparison.Ordinal)) continue;
            if (selectedSignatures.Count > 0 && !selectedSignatures.Contains(sig.Key))
            {
                infos.Add(new VerifySignatureInfo(sig.Key, 0, "It is not among the selected signatures."));
                continue;
            }
            var (width, error) = CheckVerifySignature(model, sig, decode, facts, state, hasEmbeddingLookup, hasPerLayerEmbeddingLookup);
            infos.Add(new VerifySignatureInfo(sig.Key, width, error));
        }
        return infos;
    }

    /// <summary>MaskAllowsToken: whether <paramref name="mask"/> (null allows everything) leaves the token finite.</summary>
    internal static bool MaskAllowsToken(LogitMask? mask, int token, int vocabSize)
    {
        if (token < 0 || token >= vocabSize) return false;
        switch (mask)
        {
            case null:
                return true;
            case BitmapLogitMask bitmap:
                return bitmap.IsAllowed(token);
            case CompositeLogitMask composite:
                foreach (var part in composite.Masks)
                    if (!MaskAllowsToken(part, token, vocabSize)) return false;
                return true;
            case SparseLogitMask sparse when sparse.GetType() == typeof(SparseLogitMask):
                foreach (var e in sparse.Entries)
                    if (e.TokenId == token && e.Bias == float.NegativeInfinity) return false;
                return true;
        }
        var logits = new float[vocabSize];
        mask.Apply(logits);
        return logits[token] != float.NegativeInfinity;
    }

    internal static string Logits => LogitsName;
}

/// <summary>Port of <c>DraftConstraintStates</c>: the constraint states along a draft and the logit masks they give
/// its tokens: state i follows the first i draft tokens, and its mask applies to draft token i.</summary>
/// <remarks>Port note: upstream's two constructors take the start state by reference (the caller owns it) or by value
/// (the object owns it); <paramref name="ownsStart"/> says which, which only matters to <see cref="TakeState"/>.</remarks>
public sealed class DraftConstraintStates(IConstraint constraint, object start, bool ownsStart = false)
{
    private readonly List<object> _states = [start];
    private readonly List<LogitMask?> _masks = [];
    private readonly List<bool> _maskComputed = [];

    /// <summary>The number of draft tokens appended so far.</summary>
    public int NumTokens => _states.Count - 1;

    /// <summary>The mask of the next draft token (computed once).</summary>
    public LogitMask? NextMask()
    {
        int n = NumTokens;
        while (_masks.Count <= n)
        {
            _masks.Add(null);
            _maskComputed.Add(false);
        }
        if (!_maskComputed[n])
        {
            _masks[n] = constraint.ComputeMask(_states[n]);
            _maskComputed[n] = true;
        }
        return _masks[n];
    }

    /// <summary>Appends <paramref name="token"/> (after computing its mask); throws, leaving the draft as is, if the
    /// constraint disallows it.</summary>
    public void Append(int token)
    {
        NextMask();
        _states.Add(ConstrainedDecoder.AdvanceConstraintState(constraint, _states[NumTokens], token));
    }

    /// <summary>The masks of the rows of a verify pass of width <paramref name="width"/>: the appended tokens' masks, the
    /// next one's if there are fewer than W, then nulls for the padding rows.</summary>
    public IReadOnlyList<LogitMask?> PassMasks(int width)
    {
        if (NumTokens > width) throw LiteRtLmException.Internal("Check failed: num_tokens() <= width");
        if (NumTokens < width) NextMask();
        var masks = new LogitMask?[width];
        for (int i = 0; i < width && i < _masks.Count; i++) masks[i] = _maskComputed[i] ? _masks[i] : null;
        return masks;
    }

    /// <summary>The state that follows the first <paramref name="n"/> draft tokens; null if that is the caller's start
    /// state.</summary>
    public object? TakeState(int n)
    {
        if (n < 0) throw LiteRtLmException.Internal("Check failed: n >= 0");
        if (n > NumTokens) throw LiteRtLmException.Internal("Check failed: n <= num_tokens()");
        return n == 0 && !ownsStart ? null : _states[n];
    }
}

/// <summary>The result of <see cref="LlmLiteRtVerifier.Verify"/>: the outcome, and with constraint states the state that
/// follows the accepted draft inputs.</summary>
public sealed record VerifyPassResult(VerifyPassOutcome Outcome, object? ConstraintState);

/// <summary>Port of <c>LlmLiteRtVerifier</c>: runs the passes of one verify signature of a base model and samples every
/// row of their logits.</summary>
public sealed class LlmLiteRtVerifier
{
    /// <summary>Starts a pass of the signature with the given input and output buffers (KV cache included).</summary>
    public delegate void PassRunner(string signatureKey, Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs);

    /// <summary>Lenient acceptance: a mismatching draft token is accepted if a uniform drawn from <paramref name="Rng"/>
    /// is below <paramref name="Probability"/>.</summary>
    public sealed record Lenience(float Probability, Mt19937_64 Rng);

    private readonly Signature _signature;
    private readonly PassRunner _passRunner;
    private readonly EmbeddingLookupManager? _embeddingLookup;
    private readonly EmbeddingLookupManager? _perLayerEmbeddingLookup;
    private readonly int _padTokenId;
    private readonly ModelSignatures _signatures;
    // The attention mask parameters of the executor metadata (GetAttentionMaskParams).
    private AttentionMaskParams _attnParams = new();
    private readonly Dictionary<string, TensorBuffer> _outputBuffers;
    private readonly Dictionary<string, TensorBuffer> _activeInputs;
    private readonly Dictionary<string, TensorBuffer> _activeOutputs;
    private readonly int[] _ids;
    private TopPSampler _sampler;
    private SamplerParameters _samplerParams = SamplerParamsUtil.GreedySamplerParams();
    private float[] _uniforms = [];
    private int _numPassTokens;

    public int Width { get; }
    public int VocabSize { get; }
    public string SignatureKey => _signature.Key;
    public SamplerParameters SamplerParams => _samplerParams;

    private LlmLiteRtVerifier(Signature signature, PassRunner passRunner, EmbeddingLookupManager? embeddingLookup,
        EmbeddingLookupManager? perLayerEmbeddingLookup, int width, int vocabSize, int padTokenId, ModelSignatures signatures,
        TopPSampler sampler, Dictionary<string, TensorBuffer> inputBuffers, Dictionary<string, TensorBuffer> outputBuffers)
    {
        _signature = signature;
        _passRunner = passRunner;
        _embeddingLookup = embeddingLookup;
        _perLayerEmbeddingLookup = perLayerEmbeddingLookup;
        Width = width;
        VocabSize = vocabSize;
        _padTokenId = padTokenId;
        _signatures = signatures;
        _sampler = sampler;
        _outputBuffers = outputBuffers;
        _activeInputs = new Dictionary<string, TensorBuffer>(inputBuffers);
        _activeOutputs = new Dictionary<string, TensorBuffer>(outputBuffers);
        _ids = new int[width];
    }

    /// <summary>Port of <c>LlmLiteRtVerifier::Create</c>.</summary>
    public static LlmLiteRtVerifier Create(Model desc, CompiledModel baseModel, string signatureKey, LlmExecutorSettings executorSettings,
        EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup, PassRunner? passRunner = null,
        ExecutorMetadata? executorMetadata = null)
    {
        var signature = desc.Signatures.FirstOrDefault(sig => sig.Key == signatureKey)
            ?? throw LiteRtLmException.NotFound($"Signature {signatureKey} not found.");
        // The KV cache buffers come with each pass (see Run()).
        var inputBuffers = new Dictionary<string, TensorBuffer>();
        foreach (var name in signature.InputNames)
            if (!name.Contains("kv", StringComparison.Ordinal)) inputBuffers[name] = baseModel.CreateInputBuffer(signature.Key, name);
        var outputBuffers = new Dictionary<string, TensorBuffer>();
        foreach (var name in signature.OutputNames)
            if (!name.Contains("kv", StringComparison.Ordinal)) outputBuffers[name] = baseModel.CreateOutputBuffer(signature.Key, name);
        var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(signature.InputNames, signature.OutputNames, strict: false);
        if (signatures.InputPositions.Length == 0) throw LiteRtLmException.InvalidArgument($"Signature {signatureKey} has no positions input.");
        string positionsName = signatures.InputPositions;
        var posDims = baseModel.GetInputTensorType(signature.Key, positionsName).Layout.Dimensions;
        if (posDims.Length != 1)
            throw LiteRtLmException.InvalidArgument($"The {positionsName} input of signature {signatureKey} must have rank 1, got rank {posDims.Length}.");
        int width = posDims[0];
        if (width < 1)
            throw LiteRtLmException.InvalidArgument($"The {positionsName} input of signature {signatureKey} must have a static positive width, got {width}.");
        if (!outputBuffers.TryGetValue(DraftVerification.Logits, out var logits))
            throw LiteRtLmException.InvalidArgument($"Signature {signatureKey} has no {DraftVerification.Logits} output.");
        var logitsDims = logits.TensorType.Layout.Dimensions;
        if (logitsDims.Length != 3) throw LiteRtLmException.Internal("Check failed: logits_tensor_type.Layout().Dimensions().size() == 3");
        int vocabSize = logitsDims[2];
        if (logits.TensorType.ElementType is not (ElementType.Float32 or ElementType.Float16))
            throw LiteRtLmException.InvalidArgument("Unsupported verifier logits type");
        var greedy = SamplerParamsUtil.GreedySamplerParams();
        var sampler = TopPSampler.Create(greedy.K, greedy.P, greedy.Temperature, batchSize: 1, sequenceSize: width);
        if (signatures.InputTokens.Length == 0)
        {
            if (signatures.InputEmbeddings is null) throw LiteRtLmException.InvalidArgument($"Signature {signatureKey} takes neither tokens nor embeddings.");
            if (embeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition($"Signature {signatureKey} takes embeddings, but there is no embedding lookup.");
            if (signatures.InputPerLayerEmbeddings is not null && perLayerEmbeddingLookup is null)
                throw LiteRtLmException.FailedPrecondition(
                    $"Signature {signatureKey} takes per-layer embeddings, but there is no per-layer embedding lookup.");
        }
        int padTokenId = Math.Max(executorSettings.PadTokenId, 0);
        passRunner ??= (key, inputs, outputs) => baseModel.Run(key, inputs, outputs);
        var created = new LlmLiteRtVerifier(signature, passRunner, embeddingLookup, perLayerEmbeddingLookup, width, vocabSize, padTokenId, signatures,
            sampler, inputBuffers, outputBuffers);
        created._attnParams = ExecutorUtils.GetAttentionMaskParams(executorMetadata);
        return created;
    }

    /// <summary>Port of <c>Run</c>: starts the pass of 1 to W tokens at [position, position + ids.Length), padded like a
    /// prefill (pad token or zero embeddings, position 0, no attention). The caller commits the state.</summary>
    public void Run(int position, ReadOnlySpan<int> ids, LitertState state)
    {
        int numTokens = ids.Length;
        if (numTokens < 1 || numTokens > Width)
            throw LiteRtLmException.InvalidArgument($"A pass of signature {_signature.Key} takes 1 to {Width} tokens, got {numTokens}.");
        _numPassTokens = 0;
        var pos = _activeInputs[_signatures.InputPositions].AsSpan<int>();
        for (int i = 0; i < Width; i++) pos[i] = i < numTokens ? position + i : 0;
        // Only the rows of the tokens attend to anything.
        if (_signatures.InputAttnMask is { } mask)
            ExecutorUtils.InitializeAndFillAttentionMask(_activeInputs[mask], _attnParams.UseFp16MaskValue, position, numTokens, _attnParams.GlobalType);
        if (_signatures.InputAttnMaskLocal is { } localMask)
            ExecutorUtils.InitializeAndFillAttentionMask(_activeInputs[localMask], _attnParams.UseFp16MaskValue, position, numTokens,
                _attnParams.LocalType, tokenIds: null, _attnParams.SlidingWindowSize, RingBufferAttentionMaskMode.Verify);
        if (_signatures.InputTokens.Length > 0) FillTokens(ids);
        else
        {
            FillEmbeddings(_embeddingLookup!, _signatures.InputEmbeddings!, ids);
            if (_signatures.InputPerLayerEmbeddings is { } ple) FillEmbeddings(_perLayerEmbeddingLookup!, ple, ids);
        }
        if (_signatures.InputInt32Param is not null)
            throw LiteRtLmException.Unimplemented("GPU single-buffer caches are not ported yet.");
        state.AddStateBuffers(_activeInputs, _activeOutputs);
        _passRunner(_signature.Key, _activeInputs, _activeOutputs);
        _numPassTokens = numTokens;
    }

    private void FillTokens(ReadOnlySpan<int> ids)
    {
        var tokens = _activeInputs[_signatures.InputTokens].AsSpan<int>();
        for (int i = 0; i < Width; i++) tokens[i] = i < ids.Length ? ids[i] : _padTokenId;
    }

    private void FillEmbeddings(EmbeddingLookupManager lookup, string name, ReadOnlySpan<int> ids)
    {
        var embeddings = _activeInputs[name];
        lookup.LookupPrefill(ids, embeddings, tokenOffset: 0);
        if (ids.Length == Width) return;
        // The padding rows keep finite values: zeros.
        var bytes = embeddings.AsSpan<byte>()[..(int)embeddings.PackedSize];
        int rowSize = bytes.Length / Width;
        bytes[(ids.Length * rowSize)..].Clear();
    }

    /// <summary>Port of <c>MaskAndSample</c>: applies the rows' masks (none, or W of which null leaves a row as is) to the
    /// logits of the last pass and returns the sampled token of every row of the pass's tokens.</summary>
    public int[] MaskAndSample(IReadOnlyList<LogitMask?> masks, MinstdEngine? rng)
    {
        if (_numPassTokens == 0) throw LiteRtLmException.FailedPrecondition("No pass has been run.");
        if (masks.Count != 0 && masks.Count != Width) throw LiteRtLmException.InvalidArgument($"Expected no masks or {Width} masks, got {masks.Count}.");
        var logits = _activeOutputs[DraftVerification.Logits];
        if (masks.Count != 0)
        {
            if (logits.TensorType.ElementType != ElementType.Float32)
                throw LiteRtLmException.Unimplemented("Constrained verification of non-float32 logits is not ported.");
            var l = logits.AsSpan<float>();
            for (int i = 0; i < Width; i++) masks[i]?.Apply(l.Slice(i * VocabSize, VocabSize));
        }
        if (_uniforms.Length != Width) _uniforms = new float[Width];
        SamplerParamsUtil.DrawSamplingUniforms(_samplerParams, rng, _uniforms);
        ReadOnlySpan<float> values = logits.TensorType.ElementType == ElementType.Float32
            ? logits.AsSpan<float>()[..(Width * VocabSize)]
            : ToFloat32(logits.AsSpan<Half>()[..(Width * VocabSize)]);
        _sampler.SampleToIdAndScore(values, _ids, default, _uniforms);
        return _ids.AsSpan(0, _numPassTokens).ToArray();
    }

    private static float[] ToFloat32(ReadOnlySpan<Half> h)
    {
        var f = new float[h.Length];
        for (int i = 0; i < h.Length; i++) f[i] = (float)h[i];
        return f;
    }

    /// <summary>libc++'s std::uniform_real_distribution&lt;double&gt;(0, 1) on mt19937_64: generate_canonical&lt;double,
    /// 53&gt; takes one 64-bit draw.</summary>
    internal static double UniformUnit(Mt19937_64 rng) => rng.Next() / 18446744073709551616.0;

    /// <summary>Port of <c>Verify</c>: verifies <paramref name="drafts"/> after <paramref name="pendingToken"/> at
    /// <paramref name="position"/> in one pass of the pending token and up to W - 1 draft inputs.</summary>
    public VerifyPassResult Verify(int position, int pendingToken, ReadOnlySpan<int> drafts, LitertState state, DraftConstraintStates? constraintStates,
        MinstdEngine? rng, Lenience? lenience = null)
    {
        if (rng is null && SamplerParamsUtil.SamplingDrawsUniforms(_samplerParams))
            throw LiteRtLmException.FailedPrecondition("Sampling that isn't greedy needs a random number generator.");
        float lenienceProbability = lenience?.Probability ?? 0.0f;
        // 1. The pass over the pending token and up to W - 1 draft inputs.
        int numDraftInputs = Math.Min(Width - 1, drafts.Length);
        var ids = new int[numDraftInputs + 1];
        ids[0] = pendingToken;
        drafts[..numDraftInputs].CopyTo(ids.AsSpan(1));
        Run(position, ids, state);

        // 2. The rows' masks; a draft token whose transition fails ends the draft before it.
        IReadOnlyList<LogitMask?> masks = [];
        int numAllowed = drafts.Length;
        if (constraintStates is not null)
        {
            int numConstrained = lenienceProbability > 0.0f ? Math.Min(Width, drafts.Length) : numDraftInputs;
            if (constraintStates.NumTokens > numConstrained) throw LiteRtLmException.Internal("Check failed: num_tokens() <= num_constrained");
            while (constraintStates.NumTokens < numConstrained)
            {
                constraintStates.NextMask();
                try
                {
                    constraintStates.Append(drafts[constraintStates.NumTokens]);
                }
                catch (LiteRtLmException)
                {
                    numAllowed = constraintStates.NumTokens;
                    break;
                }
            }
            masks = constraintStates.PassMasks(Width);
        }

        // 3. Sample every row under its mask.
        var passTokens = MaskAndSample(masks, rng);

        // 4. A leniently accepted draft token must also satisfy its row's mask.
        if (constraintStates is not null && lenienceProbability > 0.0f)
        {
            int numChecked = Math.Min(numAllowed, numDraftInputs + 1);
            for (int i = 0; i < numChecked; i++)
            {
                if (passTokens[i] == drafts[i]) continue;
                if (!DraftVerification.MaskAllowsToken(masks[i], drafts[i], VocabSize))
                {
                    numAllowed = i;
                    break;
                }
            }
        }

        // 5. Accept a prefix of the allowed draft tokens.
        if (numAllowed < drafts.Length)
        {
            drafts = drafts[..numAllowed];
            numDraftInputs = Math.Min(numDraftInputs, numAllowed);
        }
        var outcome = DraftVerification.EvaluateVerifyPass(passTokens.AsSpan(0, numDraftInputs + 1), drafts, numDraftInputs, lenienceProbability,
            _ => UniformUnit(lenience!.Rng));
        // 6. The constraint state after the accepted inputs.
        object? constraintState = null;
        if (constraintStates is not null) constraintState = constraintStates.TakeState(Math.Min(outcome.NumAccepted, numDraftInputs));
        return new VerifyPassResult(outcome, constraintState);
    }

    /// <summary>Port of <c>UpdateSamplerConfig</c>.</summary>
    public void UpdateSamplerConfig(SamplerParameters samplerParams)
    {
        var normalized = SamplerParamsUtil.NormalizeSamplerParams(samplerParams);
        _sampler.UpdateConfig(normalized, 1);
        _samplerParams = samplerParams;
    }

    /// <summary>Port of <c>GetOutputBuffer</c>: an output of the signature other than the KV cache, e.g. the activations
    /// of the last pass.</summary>
    public TensorBuffer GetOutputBuffer(string name) =>
        _outputBuffers.TryGetValue(name, out var b) ? b : throw LiteRtLmException.NotFound($"Signature {_signature.Key} has no output {name}.");
}

/// <summary>Port of <c>LlmLiteRtDraftVerifier</c>: verifies drafts of any length for the executor, with one
/// <see cref="LlmLiteRtVerifier"/> per usable verify signature (created on first use).</summary>
public sealed class LlmLiteRtDraftVerifier
{
    private readonly Model _desc;
    private readonly CompiledModel _baseModel;
    private readonly LlmExecutorSettings _settings;
    private readonly EmbeddingLookupManager? _embeddingLookup;
    private readonly EmbeddingLookupManager? _perLayerEmbeddingLookup;
    private readonly LlmLiteRtVerifier.PassRunner? _passRunner;
    private readonly List<VerifySignatureInfo> _signatures;
    private readonly int[] _widths;
    private readonly Dictionary<int, LlmLiteRtVerifier> _verifiers = [];
    private SamplerParameters _samplerParams = SamplerParamsUtil.GreedySamplerParams();
    private float _lenience;

    private ExecutorMetadata? _executorMetadata;

    private LlmLiteRtDraftVerifier(Model desc, CompiledModel baseModel, LlmExecutorSettings settings, EmbeddingLookupManager? embeddingLookup,
        EmbeddingLookupManager? perLayerEmbeddingLookup, LlmLiteRtVerifier.PassRunner? passRunner, List<VerifySignatureInfo> signatures)
    {
        _desc = desc;
        _baseModel = baseModel;
        _settings = settings;
        _embeddingLookup = embeddingLookup;
        _perLayerEmbeddingLookup = perLayerEmbeddingLookup;
        _passRunner = passRunner;
        _signatures = signatures;
        _widths = [.. signatures.Where(s => s.IsOk).Select(s => s.Width)];
    }

    /// <summary>Port of <c>LlmLiteRtDraftVerifier::Create</c>.</summary>
    public static LlmLiteRtDraftVerifier Create(Model desc, CompiledModel baseModel, string decodeSignatureKey, LitertState state,
        LlmExecutorSettings settings, EmbeddingLookupManager? embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup,
        LlmLiteRtVerifier.PassRunner? passRunner = null, ExecutorMetadata? executorMetadata = null)
    {
        var signatures = DraftVerification.FindVerifySignatures(desc, baseModel, decodeSignatureKey, state, settings.SelectedSignatures,
            embeddingLookup is not null, perLayerEmbeddingLookup is not null);
        return new LlmLiteRtDraftVerifier(desc, baseModel, settings, embeddingLookup, perLayerEmbeddingLookup, passRunner, signatures)
        {
            _executorMetadata = executorMetadata,
        };
    }

    /// <summary>The model's verify signatures and whether draft verification can use them.</summary>
    public IReadOnlyList<VerifySignatureInfo> Signatures => _signatures;

    /// <summary>Whether at least one verify signature is usable.</summary>
    public bool IsSupported => _widths.Length > 0;

    /// <summary>Port of <c>CheckSupport</c>.</summary>
    public void CheckSupport()
    {
        if (_signatures.Count == 0) throw LiteRtLmException.FailedPrecondition("Draft verification needs a verify signature, but the model has none.");
        if (_widths.Length > 0) return;
        throw LiteRtLmException.FailedPrecondition("None of the model's verify signatures can verify drafts. " +
            string.Join(" ", _signatures.Select(s => $"{s.Key}: {s.Error}")));
    }

    /// <summary>Port of <c>PassFits</c>.</summary>
    public bool PassFits(int position, int kvCacheSize) => DraftVerification.SelectVerifyWidth(_widths, 0, position, kvCacheSize).HasValue;

    /// <summary>Port of <c>SetSamplerConfig</c>.</summary>
    public void SetSamplerConfig(SamplerParameters samplerParams) => _samplerParams = samplerParams;

    /// <summary>Port of <c>SetLenience</c>.</summary>
    public void SetLenience(float lenience)
    {
        if (!(lenience >= 0.0f && lenience <= 1.0f))
            throw LiteRtLmException.InvalidArgument($"Speculative lenience must be in [0, 1], got {lenience.ToString(System.Globalization.CultureInfo.InvariantCulture)}");
        _lenience = lenience;
    }

    /// <summary>Port of <c>VerifyPass</c>: verifies <paramref name="drafts"/> after <paramref name="pendingToken"/> at
    /// <paramref name="position"/> in one pass, with the session's random state (sampling uniforms and the
    /// draft-verifier lenience stream).</summary>
    public VerifyPassOutcome VerifyPass(int position, int pendingToken, ReadOnlySpan<int> drafts, LitertState state, ConstrainedDecoder? constrainedDecoder,
        bool feedPendingToken, RandomState? randomState)
    {
        LlmLiteRtVerifier.Lenience? lenience = null;
        if (_lenience > 0.0f)
        {
            if (randomState is null) throw LiteRtLmException.FailedPrecondition("Lenient draft verification needs the session's random state.");
            lenience = new LlmLiteRtVerifier.Lenience(_lenience, randomState.DraftVerifierLenience);
        }
        if (randomState is null && SamplerParamsUtil.SamplingDrawsUniforms(_samplerParams))
            throw LiteRtLmException.FailedPrecondition("Sampled draft verification needs the session's random state.");
        int kvCacheSize = state.NumEntries;
        if (DraftVerification.SelectVerifyWidth(_widths, drafts.Length, position, kvCacheSize) is not int width)
            throw ExecutorUtils.ContextLimitReachedError($"No verify pass fits into the KV cache of {kvCacheSize} entries at position {position}.");
        var verifier = GetOrCreateVerifier(width);
        verifier.UpdateSamplerConfig(_samplerParams);
        DraftConstraintStates? constraintStates = null;
        if (constrainedDecoder is not null)
        {
            var decoderState = constrainedDecoder.GetState(0);
            constraintStates = feedPendingToken
                ? new DraftConstraintStates(constrainedDecoder.Constraint,
                    ConstrainedDecoder.AdvanceConstraintState(constrainedDecoder.Constraint, decoderState, pendingToken), ownsStart: true)
                : new DraftConstraintStates(constrainedDecoder.Constraint, decoderState);
        }
        var pass = verifier.Verify(position, pendingToken, drafts, state, constraintStates, randomState?.Sampling, lenience);
        state.CommitRun();
        var outcome = pass.Outcome;
        if (outcome.NextToken is < 0)
        {
            if (_settings.AdvancedSettings?.ErrorOnInvalidSampledTokenId == true)
                throw LiteRtLmException.Internal("Invalid draft verification result: the sampled token is negative.");
            outcome = outcome with { NextToken = 0 };
        }
        if (pass.ConstraintState is not null) constrainedDecoder!.SetState(0, pass.ConstraintState);
        return outcome;
    }

    private LlmLiteRtVerifier GetOrCreateVerifier(int width)
    {
        if (_verifiers.TryGetValue(width, out var v)) return v;
        foreach (var info in _signatures)
        {
            if (!info.IsOk || info.Width != width) continue;
            var verifier = LlmLiteRtVerifier.Create(_desc, _baseModel, info.Key, _settings, _embeddingLookup, _perLayerEmbeddingLookup, _passRunner,
                _executorMetadata);
            _verifiers[width] = verifier;
            return verifier;
        }
        throw LiteRtLmException.Internal($"No usable verify signature has width {width}.");
    }
}
