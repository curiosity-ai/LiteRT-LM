// Port of runtime/executor/llm_litert_mtp_drafter.{h,cc} (MtpRoundStats, LlmLiteRtMtpDrafter),
// runtime/executor/mtp_draft_proposer.h (MtpDraftRequest), runtime/executor/sequential_mtp_draft_proposer.{h,cc}
// (SequentialMtpDraftProposer) and runtime/executor/mtp_drafter_signature_runner.{h,cc} (MtpDrafterSignatureRunner), on
// the CPU.
//
// Port notes: the drafter model is compiled with the base model's CPU options (UpdateCompilationOptions adds nothing on
// the CPU); its runs are synchronous (RunAsync on the CPU completes before it returns). The drafter's greedy sampler is
// the CPU TopPSampler with k = 1. Run options factories are not ported.
using System.Diagnostics;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT;
using ExecutorMetadata = Litert.Lm.Proto.ExecutorMetadata;

namespace LiteRT.LM.Executor;

/// <summary>Statistics of the last successful <see cref="LlmLiteRtMtpDrafter.Draft"/> call.</summary>
public readonly record struct MtpRoundStats(int DraftedTokens, int AcceptedTokens, int EmittedTokens, int LenientAcceptedTokens,
    TimeSpan DraftingTime, TimeSpan VerifyTime);

/// <summary>Port of <c>MtpDrafterSignatureRunner</c>: the buffers of one drafter signature; its KV cache inputs are the
/// base model's state buffers, bound before each round.</summary>
public sealed class MtpDrafterSignatureRunner
{
    private const string KvCachePrefix = "kv_cache_";
    private readonly CompiledModel _model;
    private readonly List<string> _kvCacheInputNames;
    private readonly Dictionary<string, TensorBuffer> _inputBuffers;
    private readonly Dictionary<string, TensorBuffer> _outputBuffers;

    public Signature Signature { get; }

    private MtpDrafterSignatureRunner(CompiledModel model, Signature signature, List<string> kvCacheInputNames,
        Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs)
    {
        _model = model;
        Signature = signature;
        _kvCacheInputNames = kvCacheInputNames;
        _inputBuffers = inputs;
        _outputBuffers = outputs;
    }

    public IReadOnlyDictionary<string, TensorBuffer> InputBuffers => _inputBuffers;

    /// <summary>Port of <c>MtpDrafterSignatureRunner::Create</c>.</summary>
    public static MtpDrafterSignatureRunner Create(Model desc, CompiledModel drafterModel, int signatureIndex)
    {
        var signature = desc.GetSignature(signatureIndex);
        var kv = new List<string>();
        var inputs = new Dictionary<string, TensorBuffer>();
        foreach (var name in signature.InputNames)
        {
            if (name.StartsWith(KvCachePrefix, StringComparison.Ordinal))
            {
                kv.Add(name);
                continue;
            }
            inputs[name] = drafterModel.CreateInputBuffer(signature.Key, name);
        }
        var outputs = new Dictionary<string, TensorBuffer>();
        foreach (var name in signature.OutputNames) outputs[name] = drafterModel.CreateOutputBuffer(signature.Key, name);
        return new MtpDrafterSignatureRunner(drafterModel, signature, kv, inputs, outputs);
    }

    private TensorBuffer Find(Dictionary<string, TensorBuffer> buffers, string kind, string name) =>
        buffers.TryGetValue(name, out var b) ? b : throw LiteRtLmException.NotFound($"The MTP drafter signature \"{Signature.Key}\" has no {kind} \"{name}\".");

    public TensorBuffer GetInputBuffer(string name) => Find(_inputBuffers, "input", name);

    public TensorBuffer GetOutputBuffer(string name) => Find(_outputBuffers, "output", name);

    public bool TryGetOutputBuffer(string name, out TensorBuffer buffer) => _outputBuffers.TryGetValue(name, out buffer!);

    /// <summary>Port of <c>BindKvCache</c>: the drafter reads the KV cache as the last run of the base model left it.</summary>
    public void BindKvCache(LitertState state)
    {
        foreach (var name in _kvCacheInputNames) _inputBuffers[name] = state.GetCurrentBuffer(name);
    }

    /// <summary>Port of <c>Run</c>.</summary>
    public void Run() => _model.Run(Signature.Key, _inputBuffers, _outputBuffers);
}

/// <summary>Port of <c>MtpDraftRequest</c>: the pending token and its position, the base model's activation of the row
/// that sampled it, the base model's state and the constraint states along the draft.</summary>
public sealed record MtpDraftRequest(int Position, int PendingToken, TensorBuffer Activations, int ActivationsRow, LitertState State,
    DraftConstraintStates? ConstraintStates);

/// <summary>Port of <c>SequentialMtpDraftProposer</c>: drafts the tokens of a round one drafter run at a time, each run
/// taking the previous token's embedding and the previous run's projected activations.</summary>
public sealed class SequentialMtpDraftProposer
{
    private readonly MtpDrafterSignatureRunner _drafter;
    private readonly EmbeddingLookupManager _embeddingLookup;
    private readonly TopPSampler _sampler;
    private readonly ModelSignatures _signatures;
    private AttentionMaskParams _attnParams = new();
    private readonly int[] _id = new int[1];

    public int NumDrafts { get; }

    private SequentialMtpDraftProposer(MtpDrafterSignatureRunner drafter, EmbeddingLookupManager embeddingLookup, TopPSampler sampler,
        ModelSignatures signatures, int numDrafts)
    {
        _drafter = drafter;
        _embeddingLookup = embeddingLookup;
        _sampler = sampler;
        _signatures = signatures;
        NumDrafts = numDrafts;
    }

    /// <summary>Port of <c>SequentialMtpDraftProposer::Create</c>.</summary>
    public static SequentialMtpDraftProposer Create(Model drafterDesc, CompiledModel drafterModel, EmbeddingLookupManager embeddingLookup,
        int verifyWidth, int vocabSize, ExecutorMetadata? executorMetadata = null)
    {
        if (verifyWidth < 2) throw LiteRtLmException.Internal("Check failed: params.verify_width >= 2: The verify pass has no room for a draft.");
        var drafter = MtpDrafterSignatureRunner.Create(drafterDesc, drafterModel, signatureIndex: 0);
        if (!drafter.TryGetOutputBuffer("logits", out var logits)) throw LiteRtLmException.InvalidArgument("The MTP drafter has no logits.");
        if (logits.TensorType.ElementType is not (ElementType.Float32 or ElementType.Float16))
            throw LiteRtLmException.InvalidArgument("Unsupported drafter logits type");
        var logitsDims = logits.TensorType.Layout.Dimensions;
        if (logitsDims.Length != 3) throw LiteRtLmException.Internal("Check failed: logits_dims.size() == 3");
        int drafterVocab = logitsDims[2];
        if (drafterVocab != vocabSize)
            throw LiteRtLmException.InvalidArgument($"The vocabulary size of the MTP drafter ({drafterVocab}) differs from the base model's ({vocabSize}).");
        int numDrafts = verifyWidth - 1;
        foreach (var name in new[] { "activations", "input_pos" }) drafter.GetInputBuffer(name);
        if (drafter.GetInputBuffer("activations").TensorType.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument("Unsupported drafter activations type: must be float32");
        if (drafter.GetOutputBuffer("projected_activations").TensorType.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument("Unsupported drafter projected activations type: must be float32");
        var greedy = SamplerParamsUtil.GreedySamplerParams();
        var sampler = TopPSampler.Create(greedy.K, greedy.P, greedy.Temperature, batchSize: 1, sequenceSize: 1);
        var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(drafter.Signature.InputNames, drafter.Signature.OutputNames, strict: false);
        // Port note: the fp16-safe mask value is for GPU fp16 with fp32 accumulation only (UsesGpuFp16WithFp32Accum), which
        // the CPU port never uses.
        return new SequentialMtpDraftProposer(drafter, embeddingLookup, sampler, signatures, numDrafts)
        {
            _attnParams = ExecutorUtils.GetAttentionMaskParams(executorMetadata),
        };
    }

    /// <summary>ConcatenateEmbeddingAndActivation: the drafter input is the embedding followed by row
    /// <paramref name="row"/> of the activations.</summary>
    private static void ConcatenateEmbeddingAndActivation(float[] embedding, TensorBuffer activations, int row, TensorBuffer output)
    {
        if (row < 0) throw LiteRtLmException.Internal("Check failed: row >= 0");
        long chunkBytes = (long)embedding.Length * sizeof(float);
        long outputSize = output.PackedSize, activationsSize = activations.PackedSize;
        if (outputSize != 2 * chunkBytes || activationsSize < (row + 1) * chunkBytes)
            throw LiteRtLmException.InvalidArgument($"The MTP drafter input of {outputSize} bytes must hold an embedding and an activation of " +
                $"{chunkBytes} bytes each, with the activation read from row {row} of {activationsSize} bytes of activations.");
        var dst = output.AsSpan<float>();
        embedding.CopyTo(dst);
        activations.AsSpan<float>().Slice(row * embedding.Length, embedding.Length).CopyTo(dst[embedding.Length..]);
    }

    /// <summary>PrepareInputs: the KV cache, and the position / mask of the last token of the base model's context (the
    /// one before the pending token).</summary>
    private void PrepareInputs(int position, LitertState state)
    {
        _drafter.BindKvCache(state);
        int contextEnd = position - 1;
        _drafter.GetInputBuffer("input_pos").AsSpan<int>()[0] = contextEnd;
        if (_signatures.InputAttnMask is { } mask)
            ExecutorUtils.InitializeAndFillAttentionMask(_drafter.GetInputBuffer(mask), _attnParams.UseFp16MaskValue, contextEnd, 1, _attnParams.GlobalType);
        if (_signatures.InputAttnMaskLocal is { } localMask)
            ExecutorUtils.InitializeAndFillAttentionMask(_drafter.GetInputBuffer(localMask), _attnParams.UseFp16MaskValue, contextEnd, 1,
                _attnParams.LocalType, tokenIds: null, _attnParams.SlidingWindowSize, RingBufferAttentionMaskMode.Decode);
        if (_signatures.InputInt32Param is not null) throw LiteRtLmException.Unimplemented("GPU single-buffer caches are not ported yet.");
    }

    /// <summary>Port of <c>Propose</c>: drafts <see cref="NumDrafts"/> tokens after the request's pending token.</summary>
    public List<int> Propose(MtpDraftRequest request)
    {
        PrepareInputs(request.Position, request.State);
        var drafterInput = _drafter.GetInputBuffer("activations");
        var logits = _drafter.GetOutputBuffer("logits");
        var projected = _drafter.GetOutputBuffer("projected_activations");
        var drafted = new List<int>(NumDrafts);
        int previousToken = request.PendingToken;
        var activations = request.Activations;
        int activationsRow = request.ActivationsRow;
        ReadOnlySpan<float> drafterUniforms = [0.0f];
        for (int i = 0; i < NumDrafts; i++)
        {
            var embedding = _embeddingLookup.LookupDecode(previousToken);
            ConcatenateEmbeddingAndActivation(embedding, activations, activationsRow, drafterInput);
            _drafter.Run();
            if (request.ConstraintStates is not null)
            {
                if (logits.TensorType.ElementType != ElementType.Float32)
                    throw LiteRtLmException.Unimplemented("Constrained drafting of non-float32 logits is not ported.");
                request.ConstraintStates.NextMask()?.Apply(logits.AsSpan<float>()[..(int)(logits.PackedSize / sizeof(float))]);
            }
            _sampler.SampleToIdAndScoreBuffer(logits, IdBuffer, null, drafterUniforms);
            int token = IdBuffer.AsSpan<int>()[0];
            drafted.Add(token);
            request.ConstraintStates?.Append(token);
            previousToken = token;
            activations = projected;
            activationsRow = 0;
        }
        return drafted;
    }

    private TensorBuffer? _idBuffer;

    private TensorBuffer IdBuffer => _idBuffer ??= TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([1, 1])));
}

/// <summary>Port of <c>LlmLiteRtMtpDrafter</c>: runs speculative decoding rounds with an MTP drafter model: a round
/// drafts tokens after a pending token, verifies them with a pass of the base model's <c>verify</c> signature and emits
/// the accepted drafts and one more token.</summary>
public sealed class LlmLiteRtMtpDrafter : IDisposable
{
    private const string VerifySignatureRunner = "verify";
    private readonly CompiledModel _drafterModel;
    private readonly SequentialMtpDraftProposer _proposer;
    private readonly LlmLiteRtVerifier _verifier;
    private float _lenience;
    private int _lastVerifiedTokenIdIdx = -1;
    private long _numDraftedTokens, _numVerifiedTokens;

    public MtpRoundStats LastRoundStats { get; private set; }

    /// <summary>The number of tokens drafted per round (γ); a round verifies γ + 1 positions.</summary>
    public int NumDraftSteps => _proposer.NumDrafts;

    public float Lenience => _lenience;

    private LlmLiteRtMtpDrafter(CompiledModel drafterModel, SequentialMtpDraftProposer proposer, LlmLiteRtVerifier verifier)
    {
        _drafterModel = drafterModel;
        _proposer = proposer;
        _verifier = verifier;
    }

    /// <summary>Port of <c>LlmLiteRtMtpDrafter::Create</c>: compiles the drafter model (tf_lite_mtp_drafter) with
    /// <paramref name="options"/> (and the drafter's external weights from <paramref name="resources"/>, when given) and creates the
    /// verifier of the base model's "verify" signature.</summary>
    public static LlmLiteRtMtpDrafter Create(LiteRT.Environment env, Model drafterDesc, Options options, LlmExecutorSettings executorSettings,
        Model baseDesc, CompiledModel baseModel, EmbeddingLookupManager embeddingLookup, EmbeddingLookupManager? perLayerEmbeddingLookup,
        LlmLiteRtVerifier.PassRunner? verifyPassRunner = null, ModelResources? resources = null, ExecutorMetadata? executorMetadata = null)
    {
        var verifier = LlmLiteRtVerifier.Create(baseDesc, baseModel, VerifySignatureRunner, executorSettings, embeddingLookup, perLayerEmbeddingLookup,
            verifyPassRunner, executorMetadata);
        if (verifier.Width < 2)
            throw LiteRtLmException.InvalidArgument($"MTP drafting needs a verify signature of width 2 or more, got {verifier.Width}.");
        if (verifier.GetOutputBuffer("activations").TensorType.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument("Unsupported verifier activations type: must be float32");
        var drafterModel = ExecutorUtils.CompileWithExternalWeights(env, drafterDesc, options, resources, "tf_lite_mtp_drafter");
        try
        {
            var proposer = SequentialMtpDraftProposer.Create(drafterDesc, drafterModel, embeddingLookup, verifier.Width, verifier.VocabSize,
                executorMetadata);
            return new LlmLiteRtMtpDrafter(drafterModel, proposer, verifier);
        }
        catch
        {
            drafterModel.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>UpdateVerifierSamplerConfig</c>.</summary>
    public void UpdateVerifierSamplerConfig(Litert.Lm.Proto.SamplerParameters samplerParams) => _verifier.UpdateSamplerConfig(samplerParams);

    /// <summary>Port of <c>SetLenience</c>.</summary>
    public void SetLenience(float lenience)
    {
        if (!(lenience >= 0.0f && lenience <= 1.0f))
            throw LiteRtLmException.InvalidArgument($"Speculative lenience must be in [0, 1], got {lenience.ToString(System.Globalization.CultureInfo.InvariantCulture)}");
        _lenience = lenience;
    }

    /// <summary>
    /// Port of <c>Draft</c>: drafts tokens after <paramref name="tokenId"/> at <paramref name="position"/>, verifies them
    /// and returns the accepted drafts plus the bonus token ([batch 1, tokens]). <paramref name="activations"/> (the decode
    /// step's) is needed for the first round only; later rounds use the last verify pass's.
    /// </summary>
    public int[][] Draft(int position, int tokenId, TensorBuffer? activations, LitertState state, RandomState? randomState,
        ConstrainedDecoder? constrainedDecoder = null)
    {
        LlmLiteRtVerifier.Lenience? lenience = null;
        if (_lenience > 0.0f)
        {
            if (randomState is null) throw LiteRtLmException.FailedPrecondition("Lenient MTP rounds need the session's random state.");
            lenience = new LlmLiteRtVerifier.Lenience(_lenience, randomState.DrafterLenience);
        }
        if (randomState is null && SamplerParamsUtil.SamplingDrawsUniforms(_verifier.SamplerParams))
            throw LiteRtLmException.FailedPrecondition("Sampled MTP rounds need the session's random state.");

        TensorBuffer pendingActivations;
        int pendingActivationsRow = 0;
        if (activations is not null) pendingActivations = activations;
        else
        {
            if (_lastVerifiedTokenIdIdx < 0) throw LiteRtLmException.FailedPrecondition("The first MTP round needs the activations of a decode step.");
            pendingActivations = _verifier.GetOutputBuffer("activations");
            pendingActivationsRow = _lastVerifiedTokenIdIdx;
        }

        DraftConstraintStates? constraintStates = null;
        if (constrainedDecoder is not null)
        {
            var constraint = constrainedDecoder.Constraint;
            constraintStates = new DraftConstraintStates(constraint,
                ConstrainedDecoder.AdvanceConstraintState(constraint, constrainedDecoder.GetState(0), tokenId), ownsStart: true);
        }

        long draftStart = Stopwatch.GetTimestamp();
        var drafted = _proposer.Propose(new MtpDraftRequest(position, tokenId, pendingActivations, pendingActivationsRow, state, constraintStates));
        var draftingTime = Stopwatch.GetElapsedTime(draftStart);
        int numDrafted = drafted.Count;
        if (numDrafted >= _verifier.Width) throw LiteRtLmException.Internal("Check failed: num_drafted_tokens < verifier_->width()");

        long verifyStart = Stopwatch.GetTimestamp();
        var pass = _verifier.Verify(position, tokenId, drafted.ToArray(), state, constraintStates, randomState?.Sampling, lenience);
        state.CommitRun();
        var verifyTime = Stopwatch.GetElapsedTime(verifyStart);

        if (pass.Outcome.NextToken is not int bonusToken) throw LiteRtLmException.Internal("Check failed: pass.outcome.next_token.has_value()");
        int numCorrect = pass.Outcome.NumAccepted;
        _lastVerifiedTokenIdIdx = numCorrect;
        if (constrainedDecoder is not null && pass.ConstraintState is not null) constrainedDecoder.SetState(0, pass.ConstraintState);

        var output = new int[numCorrect + 1];
        drafted.CopyTo(0, output, 0, numCorrect);
        output[numCorrect] = bonusToken;
        _numDraftedTokens += numDrafted;
        _numVerifiedTokens += numCorrect;
        LastRoundStats = new MtpRoundStats(numDrafted, numCorrect, numCorrect + 1, pass.Outcome.NumLenientAccepted, draftingTime, verifyTime);
        return [output];
    }

    public void Dispose() => _drafterModel.Dispose();
}
