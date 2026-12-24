// Port of runtime/executor/fake_llm_executor.{h,cc}: FakeLlmExecutor and DiffusionLlmFakeLlmExecutor. Upstream's
// target is testonly, so the port lives in the test project.
//
// Port note: absl::Status results become exceptions; the statuses that SetPrefillStatus / SetDecodeStatus set are
// exceptions (null for OK). The LlmContext calls of the base class map to the port's split context API:
// CreateNewProcessedContext / SaveContext give a FakeProcessedContext, and RestoreContext(LlmContext) (the restore of a
// processed context with a runtime config and state) does nothing, like upstream's. GetEnvironment is not ported (the
// port's constrained decoder always runs on the host).
using LiteRT;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Tests;

/// <summary>Fake LLM executor for testing.</summary>
internal class FakeLlmExecutor : LlmExecutor
{
    /// <summary>Port of <c>DecodeLogitsOptions</c>.</summary>
    public sealed record DecodeLogitsOptions
    {
        public float MatchValue { get; init; } = float.MaxValue;
        public float MismatchValue { get; init; } = float.MinValue;
        public int EndTokenId { get; init; } = -1;
        public float MismatchEndTokenValue { get; init; } = float.MinValue;
    }

    /// <summary>Port of <c>FakeProcessedContext</c>.</summary>
    public sealed class FakeProcessedContext : ExecutorProcessedContext
    {
        public uint? LoraId { get; set; }
        public ProcessedTokens ProcessedTokens { get; } = new();
    }

    private readonly int _vocabSize;
    private readonly List<int[]> _prefillTokensSet;
    private readonly List<int[]> _decodeTokensSet;
    private readonly float[]? _projectedAudioEmbeddingSet;
    private readonly int _batchSize;

    // The number of times the Prefill function has been called.
    private int _prefillTimes;
    // The number of times the Decode function has been called.
    private int _decodeTimes;
    private LlmExecutorSettings _executorSettings;
    private int _currentStep;
    // The total number of prefill tokens processed.
    private int _prefillTokensTotal;
    private readonly ProcessedTokens _processedTokens = new();
    private Exception? _prefillStatus;
    private Exception? _decodeStatus;
    private TimeSpan _decodeDelay = TimeSpan.Zero;
    private DecodeLogitsOptions _decodeLogitsOptions = new();

    private enum LastOp { None, Prefill, Decode }

    private LastOp _lastOp = LastOp.None;
    private SpeculativeDecodingConfig _lastDecodeSpeculativeDecodingConfig = new();
    private LlmExecutorProperties? _llmExecutorProperties = new();
    private Exception? _llmExecutorPropertiesStatus;
    private readonly List<int[]> _verifiedDrafts = [];

    /// <summary>Creates a fake LLM executor with the given prefill and decode tokens.
    /// <list type="bullet">
    /// <item><paramref name="vocabSize"/>: the vocabulary size of the LLM, the shape of the output logits.</item>
    /// <item><paramref name="prefillTokensSet"/>: the tokens ([num_calls, num_tokens]) expected at each Prefill call;
    /// Prefill only succeeds if the input tokens match.</item>
    /// <item><paramref name="decodeTokensSet"/>: the tokens ([num_calls, batch_size]) returned by each Decode call.</item>
    /// <item><paramref name="batchSize"/>: the batch size of the LLM, the shape of the output logits.</item>
    /// <item><paramref name="projectedAudioEmbedding"/>: the audio embedding expected at the Prefill calls with audio.</item>
    /// </list></summary>
    public FakeLlmExecutor(int vocabSize, IEnumerable<IEnumerable<int>> prefillTokensSet, IEnumerable<IEnumerable<int>> decodeTokensSet,
        int batchSize = 1, float[]? projectedAudioEmbedding = null)
    {
        _vocabSize = vocabSize;
        _prefillTokensSet = [.. prefillTokensSet.Select(t => t.ToArray())];
        _decodeTokensSet = [.. decodeTokensSet.Select(t => t.ToArray())];
        _projectedAudioEmbeddingSet = projectedAudioEmbedding;
        _batchSize = batchSize;
        // LlmExecutorSettings::CreateDefault(ModelAssets::Create("dummy_model_path"), Backend::CPU). Set default testing
        // max num tokens to 1024.
        _executorSettings = new LlmExecutorSettings { Backend = Backend.Cpu, MaxNumTokens = 1024 };
    }

    // ---- Helpers of fake_llm_executor.cc ----

    /// <summary>Port of <c>DecodeIdsToLogits</c>: the ids as logits of shape [batch_size, vocab_size].</summary>
    private static void DecodeIdsToLogits(int[] ids, int vocabSize, Span<float> logits, DecodeLogitsOptions options)
    {
        for (int i = 0; i < ids.Length; ++i)
        {
            for (int j = 0; j < vocabSize; ++j)
            {
                int index = i * vocabSize + j;
                if (ids[i] == j) logits[index] = options.MatchValue;
                else if (j == options.EndTokenId) logits[index] = options.MismatchEndTokenValue;
                else logits[index] = options.MismatchValue;
            }
        }
    }

    /// <summary>Port of <c>DecodeLogitsToIds</c>: the best token of each batch item; if no logit is above the lowest
    /// float, the last token of the decode tokens set (the EOS token).</summary>
    private static int[][] DecodeLogitsToIds(int batchSize, int vocabSize, ReadOnlySpan<float> logits, List<int[]> decodeTokensSet)
    {
        var output = new int[batchSize][];
        for (int i = 0; i < batchSize; ++i)
        {
            var batch = logits.Slice(i * vocabSize, vocabSize);
            // std::max_element: the first maximum.
            int maxIndex = 0;
            for (int j = 1; j < batch.Length; ++j)
                if (batch[maxIndex] < batch[j]) maxIndex = j;
            int bestTokenId = batch.Length > 0 && batch[maxIndex] > float.MinValue ? maxIndex : decodeTokensSet[^1][^1];
            output[i] = [bestTokenId];
        }
        return output;
    }

    /// <summary>Port of <c>CheckEquivalent</c>.</summary>
    private static void CheckEquivalent<T>(ReadOnlySpan<T> expected, ReadOnlySpan<T> actual) where T : IEquatable<T>
    {
        if (expected.Length != actual.Length)
            throw LiteRtLmException.InvalidArgument($"Expected token size is {expected.Length} but got {actual.Length}");
        for (int i = 0; i < expected.Length; ++i)
            if (!expected[i].Equals(actual[i]))
                throw LiteRtLmException.InvalidArgument($"Expected token at index {i} is {expected[i]} but got {actual[i]}");
    }

    private static TensorBuffer CreateLogits(int batchSize, int vocabSize) =>
        TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([batchSize, 1, vocabSize])));

    // ---- LlmExecutor ----

    public override string ExecutorBackendName => "FakeLlmExecutorBackend";

    public override void Prefill(ExecutorInputs inputs)
    {
        if (_prefillStatus is not null) throw _prefillStatus;
        if (_prefillTimes >= _prefillTokensSet.Count)
            throw LiteRtLmException.InvalidArgument(
                $"Prefill function has been called more times than the number of expected prefill tokens.{_prefillTimes}");
        if (inputs.AudioData is not null)
        {
            if (_projectedAudioEmbeddingSet is null)
                throw LiteRtLmException.InvalidArgument("Projected audio embedding is not set in the fake LLM executor.");
            var projected = inputs.ProjectedAudioEmbeddings ?? throw LiteRtLmException.InvalidArgument("Projected audio embeddings are not set.");
            CheckEquivalent<float>(_projectedAudioEmbeddingSet, projected.AsSpan<float>());
        }
        var tokenIds = inputs.TokenIds;
        CheckEquivalent<int>(_prefillTokensSet[_prefillTimes], tokenIds);
        _lastOp = LastOp.Prefill;
        _processedTokens.AddProcessedTokens(_prefillTokensSet[_prefillTimes]);
        _prefillTimes++;
        _currentStep += tokenIds.Length;
        _prefillTokensTotal += tokenIds.Length;
    }

    public override void Prefill(ExecutorInputs inputs, ExecutorPrefillParams prefillParams)
    {
        if (_prefillStatus is not null) throw _prefillStatus;
        // Sleep some time here to simulate a synchronous prefill. We can time the function time in test to make sure the
        // code calls prefill with a correct wait_for_completion flag.
        if (prefillParams.WaitForCompletion) Thread.Sleep(100);
        Prefill(inputs);
    }

    /// <summary>Port of <c>Decode()</c>.</summary>
    public int[][] Decode() => Decode(new ExecutorDecodeParams());

    public override int[][] Decode(ExecutorDecodeParams decodeParams)
    {
        _lastDecodeSpeculativeDecodingConfig = decodeParams.SpeculativeDecodingConfig;
        TryDecodeDelay();
        if (_decodeStatus is not null) throw _decodeStatus;
        if (_lastOp == LastOp.None) throw LiteRtLmException.FailedPrecondition("Decode called without prior prefill or decode.");
        if (_decodeTimes >= _decodeTokensSet.Count)
            throw LiteRtLmException.InvalidArgument(
                $"Decode function has been called more times than the number of expected decode tokens.{_decodeTimes}");
        int[][] outputTokens;
        if (decodeParams.ConstrainedDecoder is { } constrainedDecoder)
        {
            // Get the last token ids from the last prefill or decode call.
            if (_lastOp == LastOp.Decode)
            {
                if (_decodeTimes == 0) throw LiteRtLmException.Internal("LastOp is Decode but decode_times_ is 0");
                var lastDecodeTokens = _decodeTokensSet[_decodeTimes - 1];
                var lastTokenIds = new int[_batchSize];
                for (int i = 0; i < _batchSize; ++i) lastTokenIds[i] = lastDecodeTokens[i];
                // Update the constraint state with the last token ids.
                constrainedDecoder.UpdateState(lastTokenIds);
            }
            using var outputLogits = CreateLogits(_batchSize, _vocabSize);
            var logits = outputLogits.AsSpan<float>();
            DecodeIdsToLogits(_decodeTokensSet[_decodeTimes], _vocabSize, logits, _decodeLogitsOptions);
            // Apply the constraint to the output logits.
            constrainedDecoder.ProcessLogits(logits, _batchSize, _vocabSize);
            outputTokens = DecodeLogitsToIds(_batchSize, _vocabSize, logits, _decodeTokensSet);
        }
        else
        {
            var tokens = _decodeTokensSet[_decodeTimes];
            outputTokens = new int[tokens.Length][];
            for (int i = 0; i < tokens.Length; ++i) outputTokens[i] = [tokens[i]];
        }
        _lastOp = LastOp.Decode;
        _processedTokens.AddProcessedTokens(_decodeTokensSet[_decodeTimes]);
        _decodeTimes++;
        _currentStep++;
        return outputTokens;
    }

    /// <summary>Port of <c>Decode(inputs, output_logits)</c>.</summary>
    public void Decode(ExecutorInputs inputs, TensorBuffer outputLogits)
    {
        TryDecodeDelay();
        if (_decodeStatus is not null) throw _decodeStatus;
        if (_lastOp == LastOp.None) throw LiteRtLmException.FailedPrecondition("Decode called without prior prefill or decode.");
        if (_decodeTimes >= _decodeTokensSet.Count)
            throw LiteRtLmException.InvalidArgument(
                $"Decode function has been called more times than the number of expected decode tokens.{_decodeTimes}");
        // Check that the input tokens match the decode tokens from the last call.
        if (_decodeTimes > 0) CheckEquivalent<int>(_decodeTokensSet[_decodeTimes - 1], inputs.TokenIds);
        DecodeIdsToLogits(_decodeTokensSet[_decodeTimes], _vocabSize, outputLogits.AsSpan<float>(), _decodeLogitsOptions);
        _lastOp = LastOp.Decode;
        _processedTokens.AddProcessedTokens(_decodeTokensSet[_decodeTimes]);
        _decodeTimes++;
        _currentStep++;
    }

    public override TensorBuffer DecodeLogits(ExecutorInputs inputs)
    {
        var outputLogits = CreateLogits(_batchSize, _vocabSize);
        Decode(inputs, outputLogits);
        return outputLogits;
    }

    /// <summary>Returns the properties set with <see cref="SetLlmExecutorProperties"/>, or default properties (with
    /// draft verification unsupported).</summary>
    public override LlmExecutorProperties GetLlmExecutorProperties() => _llmExecutorPropertiesStatus is { } e ? throw e : _llmExecutorProperties!;

    /// <summary>Verifies the draft against the decode tokens, which stand for the tokens that the model predicts:
    /// accepts the longest prefix of the draft that the next decode steps would return, then returns the decode token
    /// after it. Stops early when the decode tokens run out. Like <see cref="Decode(ExecutorDecodeParams)"/>, advances a
    /// constrained decoder by the processed tokens, but doesn't mask. Supports batch size 1 only.</summary>
    public override DraftVerificationResult VerifyDraft(ReadOnlySpan<int> draftTokenIds, ExecutorDecodeParams decodeParams)
    {
        CheckSupportsDraftVerification(this);
        _verifiedDrafts.Add(draftTokenIds.ToArray());
        TryDecodeDelay();
        if (_decodeStatus is not null) throw _decodeStatus;
        if (_lastOp == LastOp.None) throw LiteRtLmException.FailedPrecondition("VerifyDraft called without prior prefill or decode.");
        if (_batchSize != 1) throw LiteRtLmException.FailedPrecondition("VerifyDraft supports batch size 1 only.");
        if (draftTokenIds.IsEmpty) throw LiteRtLmException.InvalidArgument("The draft is empty.");
        if (_decodeTimes >= _decodeTokensSet.Count) throw LiteRtLmException.InvalidArgument("VerifyDraft called after the last decode token.");
        var constrainedDecoder = decodeParams.ConstrainedDecoder;
        // Advances the constrained decoder by `token`, which became processed.
        void Process(int token) => constrainedDecoder?.UpdateState([token]);
        // As in Decode(), the pending token counts for the constraint only if a decode produced it.
        if (_lastOp == LastOp.Decode) Process(_decodeTokensSet[_decodeTimes - 1][0]);

        var tokens = new List<int>();
        int numAccepted = 0;
        while (_decodeTimes < _decodeTokensSet.Count)
        {
            if (tokens.Count > 0) Process(tokens[^1]);
            int token = _decodeTokensSet[_decodeTimes][0];
            tokens.Add(token);
            _processedTokens.AddProcessedTokens([token]);
            ++_decodeTimes;
            ++_currentStep;
            // A mismatch makes `token` the correction, and `token` after the draft is the token after it.
            if (numAccepted >= draftTokenIds.Length || draftTokenIds[numAccepted] != token) break;
            ++numAccepted;
        }
        _lastOp = LastOp.Decode;
        return new DraftVerificationResult(tokens, numAccepted);
    }

    public override int VocabSize => _vocabSize;

    public override LlmExecutorSettings Settings => _executorSettings;

    /// <summary>Port of <c>GetMutableExecutorSettings</c>.</summary>
    public LlmExecutorSettings GetMutableExecutorSettings() => _executorSettings;

    public override void UpdateExecutorSettings(LlmExecutorSettings executorSettings) => _executorSettings = executorSettings;

    public override int CurrentStep => _currentStep;

    public override ExecutorProcessedContext CreateNewProcessedContext(uint? loraId) => new FakeProcessedContext { LoraId = loraId };

    /// <summary>Port of <c>RestoreContext(LlmContext)</c>: does nothing.</summary>
    public override void RestoreContext(ExecutorProcessedContext? processedContext, RuntimeConfig runtimeConfig, RuntimeState runtimeState) { }

    public override ExecutorProcessedContext SaveContext() => new FakeProcessedContext();

    public override void RestoreContext(ExecutorProcessedContext processedContext)
    {
        if (processedContext is not FakeProcessedContext) throw LiteRtLmException.InvalidArgument("Invalid processed context.");
    }

    public override ProcessedTokens ProcessedTokens => _processedTokens;

    public override void SetCurrentStep(int currentStep)
    {
        _currentStep = currentStep;
        _decodeTimes = currentStep >= _prefillTokensTotal ? currentStep - _prefillTokensTotal : 0;
    }

    public override void UpdateRuntimeConfig(RuntimeConfig runtimeConfig) { }

    /// <summary>Sets the status (null: OK) to be returned by the Prefill function.</summary>
    public void SetPrefillStatus(Exception? status) => _prefillStatus = status;

    /// <summary>Sets the status (null: OK) to be returned by the Decode function.</summary>
    public void SetDecodeStatus(Exception? status) => _decodeStatus = status;

    /// <summary>Sets the delay before decoding. Useful for testing the cancellation logic. The default value is 0,
    /// which means no delay.</summary>
    public void SetDecodeDelay(TimeSpan delay) => _decodeDelay = delay;

    /// <summary>Sets the options for the DecodeIdsToLogits function.</summary>
    public void SetDecodeLogitsOptions(DecodeLogitsOptions options) => _decodeLogitsOptions = options;

    /// <summary>Sets the properties returned by <see cref="GetLlmExecutorProperties"/>.</summary>
    public void SetLlmExecutorProperties(LlmExecutorProperties properties)
    {
        _llmExecutorProperties = properties;
        _llmExecutorPropertiesStatus = null;
    }

    /// <summary>Sets the error status returned by <see cref="GetLlmExecutorProperties"/>.</summary>
    public void SetLlmExecutorPropertiesStatus(Exception status)
    {
        _llmExecutorProperties = null;
        _llmExecutorPropertiesStatus = status;
    }

    /// <summary>Returns the drafts that <see cref="VerifyDraft"/> received.</summary>
    public IReadOnlyList<int[]> VerifiedDrafts => _verifiedDrafts;

    public override void Reset()
    {
        _prefillTimes = 0;
        _decodeTimes = 0;
        _currentStep = 0;
        _prefillTokensTotal = 0;
        _lastOp = LastOp.None;
    }

    /// <summary>Returns the effective speculative decoding config of the last Decode(decode_params) call.</summary>
    public SpeculativeDecodingConfig LastDecodeSpeculativeDecodingConfig => _lastDecodeSpeculativeDecodingConfig;

    /// <summary>Port of <c>TryDecodeDelay</c>: sleeps for the decode delay (if set) once, to simulate a long-running
    /// task.</summary>
    private void TryDecodeDelay()
    {
        if (_decodeDelay > TimeSpan.Zero)
        {
            Thread.Sleep(_decodeDelay);
            _decodeDelay = TimeSpan.Zero;
        }
    }
}

/// <summary>Port of <c>DiffusionLlmFakeLlmExecutor</c>.</summary>
internal sealed class DiffusionLlmFakeLlmExecutor(int vocabSize, IEnumerable<IEnumerable<int>> prefillTokensSet,
    IEnumerable<IEnumerable<int>> decodeTokensSet, int batchSize = 1, float[]? projectedAudioEmbedding = null)
    : FakeLlmExecutor(vocabSize, prefillTokensSet, decodeTokensSet, batchSize, projectedAudioEmbedding)
{
    private TimeSpan _mockDecodeDelay = TimeSpan.Zero;
    private volatile bool _decodeStarted;

    public void SetMockDecodeDelay(TimeSpan delay) => _mockDecodeDelay = delay;

    public bool HasDecodeStarted() => _decodeStarted;

    public void ResetDecodeStarted() => _decodeStarted = false;

    // Port note: upstream fails with "Cancellation token was not propagated!" when the decode params carry no
    // cancellation flag; a CancellationToken is always there (CancellationToken.None when the caller passes none).
    public override int[][] Decode(ExecutorDecodeParams decodeParams)
    {
        // Signal to the test thread that we have entered the Decode method.
        _decodeStarted = true;
        var cancelled = decodeParams.Cancelled;
        // If a mock execution delay was configured, simulate a long-running process.
        if (_mockDecodeDelay > TimeSpan.Zero)
        {
            var start = System.Diagnostics.Stopwatch.GetTimestamp();
            // Instead of sleeping for the entire duration at once, sleep in 10ms intervals so we can periodically poll the
            // cancellation token.
            while (System.Diagnostics.Stopwatch.GetElapsedTime(start) < _mockDecodeDelay)
            {
                // Abort early and return a cancelled error, simulating early stop.
                if (cancelled.IsCancellationRequested)
                    throw new LiteRtLmException(StatusCode.Cancelled, "Fake executor cancelled during delay");
                Thread.Sleep(10);
            }
        }
        // If not cancelled, proceed to call the base class implementation to generate tokens.
        return base.Decode(decodeParams);
    }
}
