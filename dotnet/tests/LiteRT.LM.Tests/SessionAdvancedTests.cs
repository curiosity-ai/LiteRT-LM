// Port of runtime/core/session_advanced_test.cc: SessionAdvanced on the FakeLlmExecutor (an engine over the fake
// executor, Engine.CreateForTesting, stands for the ThreadedExecutionManager without model resources; its
// CreateSessionAdvanced is SessionAdvanced::Create).
//
// The asynchronous cases wait for the engine's tasks with Engine.WaitUntilDone (ExecutionManager::WaitUntilAllDone).
// Upstream's cancellation cases sleep so that the cancellation lands during the first decode step (the executor's decode
// delay); here a gated fake executor holds that step until the test has cancelled, so the cases don't depend on timing.
// Upstream has no CloneAsync cases (TODO b/409401231); the port's are here and in SessionCloneAsyncTests (on a model: the
// fake executor has no runtime config / state to switch between a session and its clone).
//
// The *WithExternalSampler cases set SessionConfig.UseExternalSampler and SamplerBackend (SetUseExternalSampler,
// SetSamplerBackend). Like upstream, only the constrained decoding ones sample with a sampler of the session (their sampler
// parameters are TOP_P); the others have TYPE_UNSPECIFIED parameters, for which no sampler is created and the executor
// samples.
//
// Not ported:
// - PrefillPreprocessedContentsExecutionManagerUnavailable: the port's sessions hold their engine, so its execution
//   manager can't expire (a weak_ptr in upstream).
// - The cases that need a fake Engine (GetEnvironment*, ClonedSessionPreservesEngine).
// - DestroyWhenExecutionManagerExpiredDoesNotCrash: the port's sessions hold their engine (see above).
//
// The cases on upstream's TimeoutExecutionManager (the *TimeoutCancelsAndAvoidsStackUseAfterFree and Destroy* cases) run
// on the engine's ExecutionManager.TimeoutForTesting seam, which gives its waits a set status, holds the queued tasks and
// records the waits, cancellations and releases; ~SessionAdvanced is Session.Dispose. Their "late callback" is the held
// task, run once the seam is removed.
// - The benchmark cases, which BenchmarkInfoTests ports.
using LiteRT;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Tokenizer;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public class SessionAdvancedTests
{
    private const int SpectrogramFrequencySlots = 8;
    private const int SpectrogramSequenceLength = 10;

    // Audio embedding tensor will have shape [1, kEmbeddingSequenceLength, kEmbeddingDimensions].
    private static readonly float[] ExpectedAudioEmbedding =
    [
        0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 0, 1, 2, 4, 4, 4, 1, 2, 3, 5, 5, 5, 0, 1, 2, 4, 4, 4,
    ];

    // Mel spectrogram tensor will have shape [1, kSpectrogramSequenceLength, kSpectrogramFrequencySlots].
    private static readonly float[] MelSpectrogramData =
    [
        0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
        0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1,
    ];

    /// <summary>Port of the test's <c>ExtendedTokenizer</c>: a SentencePiece tokenizer with extra tokens.</summary>
    internal sealed class ExtendedTokenizer(SentencePieceTokenizer tokenizer) : Tokenizer.Tokenizer
    {
        private readonly Dictionary<int, string> _idToExtendedTokens = [];
        private readonly Dictionary<string, int> _extendedTokensToId = [];

        public static ExtendedTokenizer CreateFromFile(string modelPath) => new(SentencePieceTokenizer.CreateFromFile(modelPath));

        public void SetExtendedToken(int tokenId, string tokenStr)
        {
            _extendedTokensToId[tokenStr] = tokenId;
            _idToExtendedTokens[tokenId] = tokenStr;
        }

        public override int[] TextToTokenIds(string text)
        {
            var tokenIds = new List<int>();
            bool isExtendedTokenFound;
            do
            {
                isExtendedTokenFound = false;
                foreach (var (extendedTokenStr, extendedTokenId) in _extendedTokensToId)
                {
                    int extendedTokenPos = text.IndexOf(extendedTokenStr, StringComparison.Ordinal);
                    if (extendedTokenPos < 0) continue;
                    // The text before the extended token.
                    tokenIds.AddRange(tokenizer.TextToTokenIds(text[..extendedTokenPos]));
                    tokenIds.Add(extendedTokenId);
                    text = text[(extendedTokenPos + extendedTokenStr.Length)..];
                    isExtendedTokenFound = true;
                }
            } while (isExtendedTokenFound);
            if (text.Length > 0) tokenIds.AddRange(tokenizer.TextToTokenIds(text));
            return [.. tokenIds];
        }

        public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
        {
            var tokenStrs = new List<string>();
            var currentStandardTokens = new List<int>();
            foreach (int tokenId in tokenIds)
            {
                if (_idToExtendedTokens.TryGetValue(tokenId, out var extended))
                {
                    if (currentStandardTokens.Count > 0)
                    {
                        tokenStrs.Add(tokenizer.TokenIdsToText(currentStandardTokens.ToArray()));
                        currentStandardTokens.Clear();
                    }
                    tokenStrs.Add(extended);
                }
                else currentStandardTokens.Add(tokenId);
            }
            if (currentStandardTokens.Count > 0) tokenStrs.Add(tokenizer.TokenIdsToText(currentStandardTokens.ToArray()));
            return string.Join("", tokenStrs).Replace("▁", " ");
        }

        public override int TokenToId(string token) => _extendedTokensToId.TryGetValue(token, out int id) ? id : tokenizer.TokenToId(token);
        public override TokenizerType TokenizerType => tokenizer.TokenizerType;
        public override IReadOnlyList<string> GetTokens() => tokenizer.GetTokens();
        public override int VocabSize => tokenizer.VocabSize;
    }

    private static readonly Lazy<ExtendedTokenizer> SharedTokenizer = new(() =>
    {
        var tokenizer = ExtendedTokenizer.CreateFromFile(Path.Combine(TasksTests.TestdataDir, "sentencepiece.model"));
        tokenizer.SetExtendedToken(256000, "<start_of_audio>");
        return tokenizer;
    });

    private readonly ExtendedTokenizer _tokenizer = SharedTokenizer.Value;
    private readonly SamplerParameters _samplerParams = new() { Type = SamplerParameters.Types.Type.Unspecified };
    private FakeLlmExecutor? _fakeExecutor;

    private static readonly int[] HelloWorldTokenIds = [2, 90, 547, 58, 735, 210, 466, 2294];

    private static int[][] HowsItGoingDecodeTokens() => [[224], [24], [8], [66], [246], [18], [2295], [2294]];

    private FakeLlmExecutor CreateFakeLlmExecutor(int[][] prefillTokens, int[][] decodeTokens, float[]? audioEmbedding = null)
    {
        int batchSize = decodeTokens.Length == 0 ? 1 : decodeTokens[0].Length;
        return new FakeLlmExecutor(_tokenizer.VocabSize, prefillTokens, decodeTokens, batchSize, audioEmbedding);
    }

    /// <summary>ThreadedExecutionManager::Create over <paramref name="executor"/>, then SessionAdvanced::Create.</summary>
    private Session CreateSession(LlmExecutor executor, SessionConfig sessionConfig, AudioLiteRtCompiledModelExecutor? audioExecutor = null) =>
        Engine.Engine.CreateForTesting(_tokenizer, executor, audioExecutor: audioExecutor).CreateSessionAdvanced(sessionConfig);

    /// <summary>The session config of most cases: stop token 2294 and start token 2.</summary>
    private SessionConfig CreateSessionConfig(params int[][] stopTokenIds)
    {
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.SamplerParams = _samplerParams.Clone();
        sessionConfig.StopTokenIds = stopTokenIds.Length > 0 ? [.. stopTokenIds] : [[2294]];
        sessionConfig.StartTokenId = 2;
        return sessionConfig;
    }

    /// <summary>Creates a session that prefills "Hello World!" and decodes "How's it going?". If
    /// <paramref name="supportsDraftVerification"/> is true, the executor enables draft verification.</summary>
    private Session CreateTestSession(bool supportsDraftVerification = false)
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetLlmExecutorProperties(new LlmExecutorProperties { SupportsDraftVerification = supportsDraftVerification });
        _fakeExecutor = executor;
        return CreateSession(executor, CreateSessionConfig());
    }

    private static List<InputData> Inputs(params string[] texts) => [.. texts.Select(t => (InputData)new InputText(t))];

    private void AssertTextFromIds(Responses responses, int index = 0) =>
        Assert.Equal(responses.Texts[index], _tokenizer.TokenIdsToText(responses.TokenIds[index]));

    private static LiteRtLmException ThrowsStatus(StatusCode code, Action action, string? message = null)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        if (message is not null) Assert.Equal(message, e.Message);
        return e;
    }

    private static FakeLlmExecutor.DecodeLogitsOptions PenaltyLogitsOptions => new()
    {
        MatchValue = 10.0f, MismatchValue = -10.0f, EndTokenId = 2294, MismatchEndTokenValue = 0.0f,
    };

    [Fact]
    public void RunPrefill()
    {
        // The prefill tokens are the token ids of the input prompt "Hello World!". The decode tokens are the token ids
        // of the output response "How's it going?" followed by the stop token id (2294).
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
    }

    [Fact]
    public void EmptyInputTextReturnsError()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        var executor = CreateFakeLlmExecutor([[]], [[]]);
        var session = CreateSession(executor, sessionConfig);
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunPrefill(Inputs("")), "No token IDs found in preprocessed_contents.");
    }

    [Fact]
    public void RunDecodeWithInternalSampler()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode();
        // Expect a single output candidate. The response is " How's it going?" since "!" is the stop token which is not
        // included in the response.
        Assert.Equal("How's it going?", Assert.Single(responses.Texts));
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[0]);
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeWithMaxOutputTokens()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses.Texts));
        Assert.Equal([224, 24], responses.TokenIds[0]);
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeVerifiesTheDraft()
    {
        var session = CreateTestSession(supportsDraftVerification: true);
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode(new DecodeConfig { DraftTokenIds = [224, 24, 8] });
        Assert.Equal(["How's it going?"], responses.Texts);
        Assert.Equal([224, 24, 8], Assert.Single(_fakeExecutor!.VerifiedDrafts));
    }

    [Fact]
    public void RunDecodeVerifiesTheDraftTokensThatFit()
    {
        var session = CreateTestSession(supportsDraftVerification: true);
        session.RunPrefill(Inputs("Hello World!"));
        session.RunDecode(new DecodeConfig { DraftTokenIds = [224, 24, 8], MaxOutputTokens = 3 });
        // The 3 output tokens leave room for 2 draft tokens and the token after them.
        Assert.Equal([224, 24], Assert.Single(_fakeExecutor!.VerifiedDrafts));
    }

    [Fact]
    public void RunDecodeFailsIfTheDraftCantBeVerified()
    {
        var session = CreateTestSession(supportsDraftVerification: false);
        session.RunPrefill(Inputs("Hello World!"));
        var e = ThrowsStatus(StatusCode.FailedPrecondition, () => session.RunDecode(new DecodeConfig { DraftTokenIds = [224, 24] }));
        Assert.Contains("not supported", e.Message);
    }

    [Fact]
    public void RunDecodeWithMultipleOutputCandidatesWithInternalSampler()
    {
        var sessionConfig = CreateSessionConfig();
        sessionConfig.NumOutputCandidates = 3;
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds],
            [[224, 90, 224], [24, 547, 24], [8, 58, 8], [66, 735, 66], [246, 210, 246], [18, 466, 18], [2295, 2294, 2295], [2294, 0, 2294]]);
        var session = CreateSession(executor, sessionConfig);
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode();
        Assert.Equal(3, responses.Texts.Count);
        Assert.Equal("How's it going?", responses.Texts[0]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[0]);
        AssertTextFromIds(responses, 0);
        Assert.Equal("Hello World", responses.Texts[1]);
        Assert.Equal([90, 547, 58, 735, 210, 466], responses.TokenIds[1]);
        AssertTextFromIds(responses, 1);
        Assert.Equal("How's it going?", responses.Texts[2]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[2]);
        AssertTextFromIds(responses, 2);
    }

    /// <summary>The session config of the constrained decoding cases: stop tokens 2294 and 0, a top-p sampler.</summary>
    private SessionConfig ConstrainedDecodingSessionConfig()
    {
        var sessionConfig = CreateSessionConfig([2294], [0]);
        sessionConfig.SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, Temperature = 1.0f, P = 0.5f, Seed = 1 };
        return sessionConfig;
    }

    [Fact]
    public void RunDecodeWithConstrainedDecodingWithInternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        // The first prefill, then (for an external sampler) the last sampled tokens at the stop condition.
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var session = CreateSession(executor, ConstrainedDecodingSessionConfig());
        session.RunPrefill(Inputs("How"));
        var responses = session.RunDecode(new DecodeConfig { Constraint = constraint });
        Assert.Equal("'s it", Assert.Single(responses.Texts));
        Assert.Equal([24, 8, 66], responses.TokenIds[0]);
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeStreamingWithConstrainedDecodingWithInternalSampler()
    {
        // RunDecodeAsyncWithConstrainedDecodingWithInternalSampler with the synchronous streaming decode: the streamed
        // texts of a constrained decode.
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var session = CreateSession(executor, ConstrainedDecodingSessionConfig());
        session.RunPrefill(Inputs("How"));
        var texts = new List<string>();
        var responses = session.RunDecode(new DecodeConfig { Constraint = constraint }, r =>
        {
            Assert.Equal(TaskState.Processing, r.TaskState);
            if (r.Texts.Count > 0) texts.Add(Assert.Single(r.Texts));
        });
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal(["'", "s", " it"], texts);
    }

    [Fact]
    public void RunDecodeWithRepetitionPenaltyConfig()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], [[224], [24], [8], [66], [246], [246], [246], [2294]]);
        executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var config = new RepetitionPenaltyConfig(repetitionPenalty: 2.0f, presencePenalty: 10.0f, frequencyPenalty: 1.0f, windowSize: 5);
        var responses = session.RunDecode(new DecodeConfig { RepetitionPenaltyConfig = config });
        Assert.Equal("How's it go", Assert.Single(responses.Texts));
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeWithNoRepeatNgramConfig()
    {
        // "How's it going going"
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], [[224], [24], [8], [66], [246], [18], [246], [18], [2294]]);
        executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var config = new NoRepeatNgramConfig(noRepeatNgramSize: 2, windowSize: 5);
        var responses = session.RunDecode(new DecodeConfig { NoRepeatNgramConfig = config });
        // Expect the output to be " How's it going go" instead of " How's it going going" because the second "going" is
        // banned.
        Assert.Equal("How's it going go", Assert.Single(responses.Texts));
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeWithSuppressTokensConfig()
    {
        // "How's it go go go"
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], [[224], [24], [8], [66], [246], [246], [246], [2294]]);
        executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
        var session = CreateSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode(new DecodeConfig { SuppressTokensConfig = new SuppressTokensConfig([246]) });
        // Expect the output to be " How's it" instead of " How's it go go go" because the token 246 is suppressed.
        Assert.Equal("How's it", Assert.Single(responses.Texts));
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeWithSuppressTokensConfigFromSessionConfig()
    {
        var sessionConfig = CreateSessionConfig();
        // SetSuppressTokensConfig(SuppressTokensConfig({18})).
        sessionConfig.SuppressTokens = [18];
        // "How's it goinging"
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], [[224], [24], [8], [66], [246], [18], [18], [2294]]);
        executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
        var session = CreateSession(executor, sessionConfig);
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode();
        // Expect the output to be " How's it go" because the token 18 is suppressed.
        Assert.Equal("How's it go", Assert.Single(responses.Texts));
        AssertTextFromIds(responses);
    }

    [Fact]
    public void SaveAndRewindCheckpoint()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        session.SaveCheckpoint("checkpoint-1");

        var responses1 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses1.Texts));
        Assert.Equal([224, 24], responses1.TokenIds[0]);
        AssertTextFromIds(responses1);

        session.SaveCheckpoint("checkpoint-2");
        session.RewindToCheckpoint("checkpoint-1");

        var responses3 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses3.Texts));
        Assert.Equal([224, 24], responses3.TokenIds[0]);
        AssertTextFromIds(responses3);

        ThrowsStatus(StatusCode.NotFound, () => session.RewindToCheckpoint("checkpoint-2"));
        ThrowsStatus(StatusCode.NotFound, () => session.RewindToCheckpoint("non-existent"));
    }

    [Fact]
    public void SaveAndRestoreContext()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        session.SaveCheckpoint("regular-checkpoint");
        session.SaveContext("context-1");

        var responses1 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses1.Texts));
        Assert.Equal([224, 24], responses1.TokenIds[0]);
        AssertTextFromIds(responses1);

        session.SaveContext("context-2");

        // Restoring a regular checkpoint (without saved context) should fail.
        ThrowsStatus(StatusCode.FailedPrecondition, () => session.RestoreContext("regular-checkpoint"));

        session.RestoreContext("context-1");

        var responses3 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses3.Texts));
        Assert.Equal([224, 24], responses3.TokenIds[0]);
        AssertTextFromIds(responses3);

        // Saved contexts are single-use and consumed upon restore.
        ThrowsStatus(StatusCode.NotFound, () => session.RestoreContext("context-1"));
        // Checkpoints created after the target step should be pruned.
        ThrowsStatus(StatusCode.NotFound, () => session.RestoreContext("context-2"));
        ThrowsStatus(StatusCode.NotFound, () => session.RestoreContext("non-existent"));
    }

    [Fact]
    public void GetCurrentStep()
    {
        var session = CreateTestSession();
        // Initially step should be 0.
        Assert.Equal(0, session.CurrentStep);

        session.RunPrefill(Inputs("Hello World!"));
        // After prefill, step should be number of prefill tokens. Fake executor uses 8 tokens for "Hello World!".
        Assert.Equal(8, session.CurrentStep);

        var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal([224, 24], responses.TokenIds[0]);
        AssertTextFromIds(responses);
        // After decode, step should increase by number of decoded tokens.
        Assert.Equal(10, session.CurrentStep);
    }

    [Fact]
    public void RewindToStep()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        // Initially step should be 8.
        Assert.Equal(8, session.CurrentStep);

        var responses1 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses1.Texts));
        Assert.Equal([224, 24], responses1.TokenIds[0]);
        // After decode, step should be 10.
        Assert.Equal(10, session.CurrentStep);

        // Rewind to step 8.
        session.RewindToStep(8);
        Assert.Equal(8, session.CurrentStep);

        // Decoded tokens should be the same as the first decode call.
        var responses2 = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses2.Texts));
        Assert.Equal([224, 24], responses2.TokenIds[0]);

        // Rewind to step 0.
        session.RewindToStep(0);
        Assert.Equal(0, session.CurrentStep);
    }

    [Fact]
    public void RewindToCheckpointRecoversFromFailure()
    {
        var session = CreateTestSession();
        Assert.NotNull(_fakeExecutor);
        session.RunPrefill(Inputs("Hello World!"));
        // Save checkpoint in clean state.
        session.SaveCheckpoint("checkpoint-1");

        // Simulate decode failure.
        _fakeExecutor!.SetDecodeStatus(LiteRtLmException.Internal("Simulated decode failure"));
        // This decode should fail.
        ThrowsStatus(StatusCode.Internal, () => session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 }), "Simulated decode failure");

        // Rewind to checkpoint.
        session.RewindToCheckpoint("checkpoint-1");
        // Restore decode status to OK.
        _fakeExecutor.SetDecodeStatus(null);

        // Run decode again: it succeeds and returns the expected tokens.
        var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses.Texts));
    }

    [Fact]
    public void RewindToStepRecoversFromFailure()
    {
        var session = CreateTestSession();
        Assert.NotNull(_fakeExecutor);
        session.RunPrefill(Inputs("Hello World!"));
        // Get step after prefill (should be 8).
        int stepBeforeDecode = session.CurrentStep;
        Assert.Equal(8, stepBeforeDecode);

        // Simulate decode failure.
        _fakeExecutor!.SetDecodeStatus(LiteRtLmException.Internal("Simulated decode failure"));
        ThrowsStatus(StatusCode.Internal, () => session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 }), "Simulated decode failure");

        // Rewind to step before decode.
        session.RewindToStep(stepBeforeDecode);
        // Restore decode status to OK.
        _fakeExecutor.SetDecodeStatus(null);

        // Run decode again: it succeeds.
        var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal("How'", Assert.Single(responses.Texts));
    }

    [Fact]
    public void RunPrefillAfterPrefillNotFittingInContext()
    {
        // "Hello World!" in the first turn and in a later turn.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds, [90, 547, 58, 735, 210, 466, 2294]], HowsItGoingDecodeTokens());
        executor.GetMutableExecutorSettings().MaxNumTokens = 20;
        var session = CreateSession(executor, CreateSessionConfig());

        session.RunPrefill(Inputs("Hello World!"));
        session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal(10, session.CurrentStep);

        // The input does not fit in the space left in the context window.
        ThrowsStatus(StatusCode.ResourceExhausted, () => session.RunPrefill(Inputs("Hello World! Hello World!")));
        Assert.Equal(10, session.CurrentStep);

        // The rejected prefill must not keep the next prefill and decode from running.
        session.RunPrefill(Inputs("Hello World!"));
        Assert.Equal(17, session.CurrentStep);
        var responses = session.RunDecode(new DecodeConfig { MaxOutputTokens = 2 });
        Assert.Equal([8, 66], Assert.Single(responses.TokenIds));
    }

    [Fact]
    public void RunPrefillEmptyInput()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.SamplerParams = _samplerParams.Clone();
        sessionConfig.StopTokenIds = [[2294]];
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var session = CreateSession(executor, sessionConfig);
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunPrefill(new List<InputData>()), "Input is empty.");
    }

    /// <summary>The session config of the cases with prompt templates: "User:" / "[END]" around the user turn and
    /// "Model:" before the model turn.</summary>
    private SessionConfig PromptTemplatesSessionConfig()
    {
        var sessionConfig = CreateSessionConfig();
        sessionConfig.PromptTemplates = new PromptTemplates
        {
            User = new PromptAffixes { Prefix = "User:", Suffix = "[END]" }, Model = new PromptAffixes { Prefix = "Model:" },
        };
        return sessionConfig;
    }

    [Fact]
    public void RunIncrementalPrefillWithDecode()
    {
        var executor = CreateFakeLlmExecutor(
        [
            [2, 423, 8, 179, 29, 207, 19, 547, 58], // prefill chunk 1.1
            [735, 210, 466, 2294], // prefill chunk 1.2
            [433, 2172, 1920, 432, 197, 979, 3076, 29], // prefill ran before decode with turn change template
            [423, 8, 179, 29, 207, 19, 547, 58, 735, 210, 466, 2294], // prefill chunk 2.1
            [433, 2172, 1920, 432, 197, 979, 3076, 29], // prefill ran before decode with turn change template
        ], [[1], [2], [3], [2294], [1], [2], [3], [2294]]);
        var session = CreateSession(executor, PromptTemplatesSessionConfig());
        session.RunPrefill(Inputs("Hello "));
        session.RunPrefill(Inputs("World!"));
        session.RunDecode();
        session.RunPrefill(Inputs("Hello World!"));
        session.RunDecode();
    }

    private static AudioLiteRtCompiledModelExecutor CreateAudioExecutor() =>
        AudioLiteRtCompiledModelExecutor.Create(new AudioExecutorSettings { Backend = Backend.Cpu, AdapterBackend = Backend.Cpu },
            LiteRT.Environment.Create(), TestData.Runtime("dummy_audio_only.litertlm"));

    private static InputAudio MelSpectrogram()
    {
        var melSpectrogram = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32,
            new Layout([1, SpectrogramSequenceLength, SpectrogramFrequencySlots])));
        melSpectrogram.Write<float>(MelSpectrogramData);
        return new InputAudio(melSpectrogram);
    }

    [Fact]
    public void ProcessAndCombineContentsTextAndAudioSuccess()
    {
        var sessionConfig = PromptTemplatesSessionConfig();
        sessionConfig.AudioModalityEnabled = true;
        // "User:Hello World!<start_of_audio>[END]Model:"
        var executor = CreateFakeLlmExecutor(
        [
            [2, 423, 8, 179, 29, 207, 19, 547, 58, 735, 210, 466, 2294, 256000, -2, -2, -2, -2, -2, -4],
            [433, 2172, 1920, 432, 197, 979, 3076, 29],
        ], HowsItGoingDecodeTokens(), ExpectedAudioEmbedding);
        var session = CreateSession(executor, sessionConfig, CreateAudioExecutor());
        session.RunPrefill([new InputText("Hello World!<start_of_audio>"), MelSpectrogram(), new InputAudioEnd()]);
    }

    [Fact]
    public void ProcessAndCombineContentsTextAudioTextSuccess()
    {
        var sessionConfig = PromptTemplatesSessionConfig();
        sessionConfig.AudioModalityEnabled = true;
        // "User:Hello World!<start_of_audio>What does the audio say?[END]Model:"
        var executor = CreateFakeLlmExecutor(
        [
            [
                2, 423, 8, 179, 29, 207, 19, 547, 58, 735, 210, 466, 2294, 256000, -2, -2, -2, -2, -2, -4, 583, 378, 844, 166, 3, 14, 1252, 54,
                58, 626, 2295,
            ],
            [3995, 2172, 1920, 432, 197, 979, 3076, 29],
        ], HowsItGoingDecodeTokens(), ExpectedAudioEmbedding);
        var session = CreateSession(executor, sessionConfig, CreateAudioExecutor());
        session.RunPrefill([new InputText("Hello World!<start_of_audio>"), MelSpectrogram(), new InputAudioEnd(), new InputText("What does the audio say?")]);
    }

    [Fact]
    public void RunTextScoringEmptyTargetTextFailure()
    {
        var session = CreateTestSession();
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoring([], storeTokenLengths: false), "Target text must not be empty.");
    }

    [Fact]
    public void RunTextScoringMultipleTargetTextFailure()
    {
        var session = CreateTestSession();
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoring(["How's it going?", "How are you?"], storeTokenLengths: false),
            "Target text size should be 1 unless every target text is a single token.");
    }

    [Fact]
    public void RunTextScoringMixedTokenLengthTargetsFailure()
    {
        var session = CreateTestSession();
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoring(["How", "How are you?"], storeTokenLengths: false),
            "Target text size should be 1 unless every target text is a single token.");
    }

    [Fact]
    public void RunTextScoringSeveralTargetsWithMultipleOutputCandidatesFailure()
    {
        var sessionConfig = CreateSessionConfig();
        sessionConfig.NumOutputCandidates = 2;
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], [[224, 224]]);
        var session = CreateSession(executor, sessionConfig);
        // All targets are single tokens, but a two-candidate session decodes two rows per step, so the targets cannot
        // share one decode step. The call is rejected before any work is queued.
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoring(["How", "it", "How"], storeTokenLengths: true),
            "Scoring several target texts requires num_output_candidates == 1.");
    }

    [Fact]
    public void RunTextScoringSingleTokenTargetsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        // The first decode step puts all of the probability on "How", and the fake executor checks that the targets don't
        // take more decode steps.
        var responses = session.RunTextScoring(["How", "it"], storeTokenLengths: true);
        Assert.Equal([0.0f, float.NegativeInfinity], responses.Scores);
        Assert.Equal([1, 1], responses.TokenLengths);
    }

    [Fact]
    public void RunTextScoringWithoutTokenLengthsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunTextScoring(["How's it going?"], storeTokenLengths: false);
        // Expect a single output candidate with score 0.0f.
        Assert.Equal(0.0f, Assert.Single(responses.Scores));
        Assert.Empty(responses.TokenLengths);
    }

    [Fact]
    public void RunTextScoringWithTokenLengthsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunTextScoring(["How's it going?"], storeTokenLengths: true);
        // Expect a single output candidate with score 0.0f and token length 7.
        Assert.Equal(0.0f, Assert.Single(responses.Scores));
        Assert.Equal(7, Assert.Single(responses.TokenLengths));
    }

    // ---- The asynchronous API ----

    /// <summary>ThreadedExecutionManager::Create over <paramref name="executor"/>, then SessionAdvanced::Create; the engine
    /// stands for the execution manager.</summary>
    private (Engine.Engine Engine, Session Session) CreateEngineAndSession(LlmExecutor executor, SessionConfig sessionConfig,
        BenchmarkInfo? benchmarkInfo = null)
    {
        var engine = Engine.Engine.CreateForTesting(_tokenizer, executor);
        return (engine, engine.CreateSessionAdvanced(sessionConfig, benchmarkInfo));
    }

    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(100);

    /// <summary>The test's <c>CreateTestCallback(done)</c> (its definition is not in upstream's sources): marks the task
    /// done when the callback receives its last call (an end state or an error).</summary>
    private sealed class DoneCallback
    {
        private volatile bool _done;
        public bool Done => _done;
        public Action<StatusOr<Responses>> Callback => responses =>
        {
            if (!responses.Ok || TaskStates.IsTaskEndState(responses.Value.TaskState)) _done = true;
        };
    }

    /// <summary>Port of <c>CreateStreamingTestCallback</c>: keeps the error, the last task state and the streamed texts
    /// (one candidate).</summary>
    private sealed class StreamingCallback
    {
        public Exception? Status;
        public TaskState TaskState = TaskState.Unknown;
        public readonly List<string> Texts = [];
        public bool DelayOnNext;

        public Action<StatusOr<Responses>> Callback => responses =>
        {
            if (!responses.Ok)
            {
                Status = responses.Error;
                return;
            }
            TaskState = responses.Value.TaskState;
            if (TaskStates.IsTaskEndState(TaskState)) return;
            if (DelayOnNext) Thread.Sleep(50);
            if (responses.Value.Texts.Count > 0) Texts.Add(Assert.Single(responses.Value.Texts));
        };
    }

    /// <summary>A fake executor whose first decode step signals <see cref="Started"/> and then waits for
    /// <see cref="Release"/>: the test cancels while the step runs (upstream's decode delay and sleep).</summary>
    private sealed class GatedDecodeFakeLlmExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeTokens) : FakeLlmExecutor(vocabSize, prefillTokens, decodeTokens)
    {
        private int _decodeCalls;
        public readonly ManualResetEventSlim Started = new();
        public readonly ManualResetEventSlim Release = new();

        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            if (Interlocked.Increment(ref _decodeCalls) == 1)
            {
                Started.Set();
                Assert.True(Release.Wait(Timeout));
            }
            return base.Decode(decodeParams);
        }
    }

    private static void AssertStatus(Exception? status, StatusCode code, string message)
    {
        var e = Assert.IsAssignableFrom<LiteRtLmException>(status);
        Assert.Equal(code, e.Code);
        Assert.Equal(message, e.Message);
    }

    [Fact]
    public void RunPrefillAsync()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var done = new DoneCallback();
        session.RunPrefillAsync(Inputs("Hello World!"), done.Callback);
        // Wait for the async call to finish.
        engine.WaitUntilDone(Timeout);
        Assert.True(done.Done);
    }

    [Fact]
    public void PrefillPreprocessedContentsSuccess()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var sessionConfig = CreateSessionConfig();
        var (engine, session) = CreateEngineAndSession(executor, sessionConfig);
        // PreprocessContents(inputs, session_config, tokenizer, benchmark_info): the text's token ids.
        List<InputData> preprocessedContents = [new InputText(_tokenizer.TextToTokenIds("Hello World!"))];
        var done = new DoneCallback();
        session.PrefillPreprocessedContents(preprocessedContents, done.Callback);
        // Wait for the async call to finish.
        engine.WaitUntilDone(Timeout);
        Assert.True(done.Done);
    }

    [Fact]
    public void PrefillPreprocessedContentsPrefillsTheTokensAsIs()
    {
        // Port addition: no BOS or prompt template is added to preprocessed contents.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var callback = new StreamingCallback();
        session.PrefillPreprocessedContents([new InputText(HelloWorldTokenIds)], callback.Callback);
        engine.WaitUntilDone(Timeout);
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(8, session.CurrentStep);
        Assert.Equal("How's it going?", Assert.Single(session.RunDecode().Texts));
    }

    [Fact]
    public void RunDecodeAsyncWithInternalSampler()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var donePrefill = new DoneCallback();
        session.RunPrefillAsync(Inputs("Hello World!"), donePrefill.Callback);
        var doneDecode = new DoneCallback();
        session.RunDecodeAsync(doneDecode.Callback);
        engine.WaitUntilDone(Timeout);
        Assert.True(donePrefill.Done);
        Assert.True(doneDecode.Done);
    }

    [Fact]
    public void RunDecodeAsyncWithConstrainedDecodingWithInternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var (engine, session) = CreateEngineAndSession(executor, ConstrainedDecodingSessionConfig());
        var donePrefill = new DoneCallback();
        session.RunPrefillAsync(Inputs("How"), donePrefill.Callback);
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback, new DecodeConfig { Constraint = constraint });
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["'", "s", " it"], callback.Texts);
        engine.WaitUntilDone(Timeout);
        Assert.True(donePrefill.Done);
    }

    [Fact]
    public void RunPrefillAndDecodeAsyncWithInternalSampler()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback);
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["How", "'", "s", " it", " go", "ing", "?"], callback.Texts);
    }

    [Fact]
    public void GenerateContentStream()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var callback = new StreamingCallback();
        session.GenerateContentStream(Inputs("Hello World!"), callback.Callback);
        session.WaitUntilDone();
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["How", "'", "s", " it", " go", "ing", "?"], callback.Texts);
    }

    [Fact]
    public void GenerateContentStreamPassesThePrefillErrorToTheCallback()
    {
        // Port addition: a prefill that fails ends the stream with its error, and no decode runs.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetPrefillStatus(LiteRtLmException.Internal("Prefill failed"));
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var callback = new StreamingCallback();
        session.GenerateContentStream(Inputs("Hello World!"), callback.Callback);
        session.WaitUntilDone();
        AssertStatus(callback.Status, StatusCode.Internal, "Prefill failed");
        Assert.Empty(callback.Texts);
    }

    [Fact]
    public void GenerateContent()
    {
        // Port addition: GenerateContent is RunPrefill then RunDecode.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var responses = session.GenerateContent(Inputs("Hello World!"));
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal("How's it going?", Assert.Single(responses.Texts));
    }

    [Fact]
    public void RunPrefillAsyncFailed()
    {
        // Configure the executor to fail at prefill.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetPrefillStatus(LiteRtLmException.Internal("Prefill failed"));
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var callback = new StreamingCallback();
        session.RunPrefillAsync(Inputs("Hello World!"), callback.Callback);
        engine.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.NotNull(callback.Status);
        Assert.Equal(TaskState.Processing, callback.TaskState);
        AssertStatus(callback.Status, StatusCode.Internal, "Prefill failed");
    }

    [Fact]
    public void RunDecodeAsyncFailed()
    {
        // Configure the executor to fail at decode.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetDecodeStatus(LiteRtLmException.Internal("Decode failed"));
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback);
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.NotNull(callback.Status);
        Assert.Equal(TaskState.Processing, callback.TaskState);
        AssertStatus(callback.Status, StatusCode.Internal, "Decode failed");
    }

    /// <summary>A conversation over a session whose prefills fail (upstream's conversation_test mocks the session's
    /// RunPrefillAsync to report kDependentTaskFailed; here the first message's failed prefill makes the next message's
    /// prefill a dependent of a failed task).</summary>
    private LiteRT.LM.Conversation.Conversation CreateConversationWithFailingPrefill()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetPrefillStatus(LiteRtLmException.Internal("Prefill failed"));
        var engine = Engine.Engine.CreateForTesting(_tokenizer, executor);
        var sessionConfig = CreateSessionConfig();
        sessionConfig.ApplyPromptTemplateInSession = false;
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, new LiteRT.LM.Conversation.ConversationConfig
        {
            SessionConfig = sessionConfig,
            // Upstream's template and data processor (a Gemma 3 model type); the template renders single turns, which
            // appending needs.
            OverwriteProcessorConfig = new LiteRT.LM.Conversation.Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = new LiteRT.LM.Components.PromptTemplate(File.ReadAllText(
                Path.Combine(TestData.Root, "runtime", "components", "testdata", "google-gemma-3n-e2b-it-tools-multi-prefill.jinja"))),
            Preface = new LiteRT.LM.Conversation.JsonPreface
            {
                Messages = new System.Text.Json.Nodes.JsonArray(new System.Text.Json.Nodes.JsonObject
                    { ["role"] = "system", ["content"] = "You are a helpful assistant." }),
            },
        });
        // An unexpected prefill error leaves the message in the history, like upstream.
        var error = Assert.Throws<LiteRtLmException>(() => conversation.SendMessage(UserMessage("Message 1")));
        AssertStatus(error, StatusCode.Internal, "Prefill failed");
        Assert.False(LiteRtLmException.IsDependentTaskFailedError(error));
        Assert.Single(conversation.History);
        return conversation;
    }

    private static System.Text.Json.Nodes.JsonObject UserMessage(string content) => new() { ["role"] = "user", ["content"] = content };

    [Fact]
    public void ConversationPrefillDependentTaskFailedRemovesTurnFromHistory()
    {
        // conversation_test's ConversationTest.PrefillDependentTaskFailedRemovesTurnFromHistory: an earlier task of the
        // session failed, so the prefill of this turn was skipped and the decode doesn't run.
        var conversation = CreateConversationWithFailingPrefill();
        var error = Assert.Throws<DependentTaskFailedException>(() => conversation.SendMessage(UserMessage("Message 2")));
        Assert.Equal(StatusCode.Internal, error.Code);
        Assert.True(LiteRtLmException.IsDependentTaskFailedError(error));
        Assert.Equal("Task failed with state: 7", error.Message);
        // The message was not prefilled, so it is not part of the conversation.
        Assert.Single(conversation.History);
        Assert.Equal("Message 1", (string?)conversation.History[0]["content"]);
    }

    [Fact]
    public void ConversationAppendMessageDependentTaskFailedRemovesTurnFromHistory()
    {
        // conversation_test's AppendMessageTest.DependentTaskFailedRemovesTurnFromHistory.
        var conversation = CreateConversationWithFailingPrefill();
        var error = Assert.Throws<DependentTaskFailedException>(() =>
            conversation.SendMessage(UserMessage("Message 2"), new LiteRT.LM.Conversation.OptionalArgs { HasPendingMessage = true }));
        Assert.True(LiteRtLmException.IsDependentTaskFailedError(error));
        Assert.Equal("Prefill failed with task state: DependentTaskFailed", error.Message);
        Assert.Single(conversation.History);
    }

    [Fact]
    public void AsyncCallbacksSeeEveryStateOnce()
    {
        // Port addition: the order and count of the callback calls of a prefill and a decode queued behind it.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var prefillStates = new List<TaskState>();
        var decodeStates = new List<TaskState>();
        var decodeTexts = new List<string>();
        session.RunPrefillAsync(Inputs("Hello World!"), r => prefillStates.Add(r.Value.TaskState));
        session.RunDecodeAsync(r =>
        {
            decodeStates.Add(r.Value.TaskState);
            if (r.Value.Texts.Count > 0) decodeTexts.Add(r.Value.Texts[0]);
        });
        engine.WaitUntilDone(Timeout);
        Assert.Equal([TaskState.Created, TaskState.Queued, TaskState.Processing, TaskState.Done], prefillStates);
        // The decode is created behind the prefill, queued when the prefill is done, then streams 7 texts.
        Assert.Equal([TaskState.Created, TaskState.Queued, TaskState.Processing, .. Enumerable.Repeat(TaskState.Processing, 7), TaskState.Done],
            decodeStates);
        Assert.Equal("How's it going?", string.Concat(decodeTexts));
    }

    [Fact]
    public void RunDecodeAsyncWithCancellationWithInternalSampler()
    {
        // The executor holds the first decode step until the test has cancelled the process.
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Wait until the decoding has started.
        Assert.True(executor.Started.Wait(Timeout));
        // Cancel the process.
        session.CancelProcess();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);
    }

    [Fact]
    public void RunDecodeAsyncWithTaskCancellationWithInternalSampler()
    {
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Wait until the decoding has started.
        Assert.True(executor.Started.Wait(Timeout));
        // Cancel the task.
        taskController.Cancel();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);
    }

    /// <summary>Port of <c>SessionAdvancedCancellationTest.RunDecodeAsyncCancelThenGenerateWithBenchmarkWithInternalSamplerFailed</c>
    /// (parameterized on the benchmark info).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RunDecodeAsyncCancelThenGenerateWithBenchmarkWithInternalSamplerFailed(bool useBenchmarkInfo)
    {
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize,
            // The second prefill doesn't have the bos token.
            [HelloWorldTokenIds, [90, 547, 58, 735, 210, 466, 2294]], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig(), useBenchmarkInfo ? new BenchmarkInfo(new BenchmarkParams()) : null);
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Cancel the process (before or during the first decode step, which the executor holds until then).
        session.CancelProcess();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);

        // Generate again after the cancellation: the new tasks depend on the cancelled one.
        callback = new StreamingCallback { DelayOnNext = true };
        session.RunPrefill(Inputs("Hello World!"));
        taskController = session.RunDecodeAsync(callback.Callback);
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.DependentTaskCancelled, callback.TaskState);
    }

    [Fact]
    public void RunPrefillAsyncOnCancelledSession()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.CancelProcess();
        var callback = new StreamingCallback();
        // The session has no task to cancel, so the prefill runs.
        session.RunPrefillAsync(Inputs("Hello World!"), callback.Callback);
        // Wait for the callback to be done.
        engine.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
    }

    [Fact]
    public void CancelProcessCancelsTheQueuedTasks()
    {
        // Port addition: a cancelled task that has not started ends as Cancelled, and the task waiting for it as
        // DependentTaskCancelled, without running.
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var first = new StreamingCallback();
        session.RunDecodeAsync(first.Callback, new DecodeConfig { MaxOutputTokens = 1 });
        Assert.True(executor.Started.Wait(Timeout));
        // A scoring and a prefill wait for the running decode.
        var states = new List<TaskState>();
        session.RunTextScoringAsync(["How"], r => states.Add(r.Value.TaskState));
        var prefill = new StreamingCallback();
        session.RunPrefillAsync(Inputs("Hello"), prefill.Callback);
        session.CancelProcess();
        executor.Release.Set();
        engine.WaitUntilDone(Timeout);
        Assert.Equal(TaskState.Cancelled, first.TaskState);
        // The waiting tasks end with the decode, without running.
        Assert.Equal([TaskState.Created, TaskState.DependentTaskCancelled], states);
        Assert.Equal(TaskState.DependentTaskCancelled, prefill.TaskState);
        Assert.Null(prefill.Status);
    }

    [Fact]
    public void RunTextScoringAsyncEmptyTargetTextFailure()
    {
        var session = CreateTestSession();
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoringAsync([], _ => { }, storeTokenLengths: false),
            "Target text must not be empty.");
    }

    [Fact]
    public void RunTextScoringAsyncMultipleTargetTextFailure()
    {
        var session = CreateTestSession();
        ThrowsStatus(StatusCode.InvalidArgument, () => session.RunTextScoringAsync(["How's it going?", "How are you?"], _ => { }, storeTokenLengths: false),
            "Target text size should be 1 unless every target text is a single token.");
    }

    /// <summary>The scoring callback of the RunTextScoringAsync cases: keeps the error and the end-state responses.</summary>
    private sealed class ScoringCallback
    {
        public Exception? Status;
        public Responses? Responses;

        public Action<StatusOr<Responses>> Callback => r =>
        {
            if (!r.Ok)
            {
                Status = r.Error;
                return;
            }
            if (TaskStates.IsTaskEndState(r.Value.TaskState)) Responses = r.Value;
        };
    }

    [Fact]
    public void RunTextScoringAsyncWithoutTokenLengthsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new ScoringCallback();
        var controller = session.RunTextScoringAsync(["How's it going?"], callback.Callback, storeTokenLengths: false);
        controller.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.NotNull(callback.Responses);
        // Expect a single output candidate with score 0.0f.
        Assert.Equal(0.0f, Assert.Single(callback.Responses.Scores));
        Assert.Empty(callback.Responses.TokenLengths);
    }

    [Fact]
    public void RunTextScoringAsyncWithTokenLengthsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new ScoringCallback();
        var controller = session.RunTextScoringAsync(["How's it going?"], callback.Callback, storeTokenLengths: true);
        controller.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.NotNull(callback.Responses);
        // Expect a single output candidate with score 0.0f and token length 7.
        Assert.Equal(0.0f, Assert.Single(callback.Responses.Scores));
        Assert.Equal(7, Assert.Single(callback.Responses.TokenLengths));
    }

    [Fact]
    public void RunTextScoringAsyncSingleTokenTargetsSuccess()
    {
        var session = CreateTestSession();
        session.RunPrefill(Inputs("Hello World!"));
        // The first decode step puts all of the probability on "How", and the fake executor checks that the targets don't
        // take more decode steps.
        var callback = new ScoringCallback();
        var controller = session.RunTextScoringAsync(["How", "it"], callback.Callback, storeTokenLengths: true);
        controller.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.NotNull(callback.Responses);
        Assert.Equal([0.0f, float.NegativeInfinity], callback.Responses.Scores);
        Assert.Equal([1, 1], callback.Responses.TokenLengths);
    }

    [Fact]
    public void PrefillAndDecodeWithConstrainedDecodingWithInternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var (_, session) = CreateEngineAndSession(executor, ConstrainedDecodingSessionConfig());
        session.RunPrefill(Inputs("How"));
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback, new DecodeConfig { Constraint = constraint });
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["'", "s", " it"], callback.Texts);
    }

    /// <summary>Port of the test's <c>StatsFakeLlmExecutor</c>: each decode step adds a 4 ms plain step to the cumulative
    /// executor stats.</summary>
    private sealed class StatsFakeLlmExecutor(int vocabSize, int[][] prefillTokensSet, int[][] decodeTokensSet)
        : FakeLlmExecutor(vocabSize, prefillTokensSet, decodeTokensSet)
    {
        private readonly ExecutorStats _cumulativeStats = new() { ModuleName = "LLM" };

        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            var tokens = base.Decode(decodeParams);
            _cumulativeStats.AccumulatePlainStep(TimeSpan.FromMilliseconds(4));
            return tokens;
        }

        public override ExecutorStats? GetCumulativeExecutorStats() => _cumulativeStats.Snapshot();
    }

    [Fact]
    public void RunDecodeReportsTheExecutorStatsOfEachTurn()
    {
        int[] turn2ExpectedTokens = _tokenizer.TextToTokenIds("Hello");
        var executor = new StatsFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds, turn2ExpectedTokens], [[224], [24], [2294], [66], [2294]]);
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());

        // Turn 1: RunDecode collects the streamed responses.
        session.RunPrefill(Inputs("Hello World!"));
        var syncResponses = session.RunDecode();
        Assert.NotNull(syncResponses.ExecutorStats);
        Assert.Equal(3, syncResponses.ExecutorStats.PlainSteps);
        Assert.Equal(TimeSpan.FromMilliseconds(12), syncResponses.ExecutorStats.PlainStepTime);

        // Turn 2: only the terminal response of RunDecodeAsync has stats.
        session.RunPrefill(Inputs("Hello"));
        ExecutorStats? asyncTerminalStats = null;
        var errors = new List<Exception>();
        bool nonTerminalStats = false;
        var controller = session.RunDecodeAsync(responses =>
        {
            if (!responses.Ok)
            {
                errors.Add(responses.Error!);
                return;
            }
            if (TaskStates.IsTaskEndState(responses.Value.TaskState)) asyncTerminalStats = responses.Value.ExecutorStats;
            else nonTerminalStats |= responses.Value.ExecutorStats is not null;
        });
        controller.WaitUntilDone(TimeSpan.FromSeconds(5));
        Assert.Empty(errors);
        Assert.False(nonTerminalStats);
        Assert.NotNull(asyncTerminalStats);
        Assert.Equal(2, asyncTerminalStats.PlainSteps);
        Assert.Equal(TimeSpan.FromMilliseconds(8), asyncTerminalStats.PlainStepTime);
    }

    // ---- conversation_test's end-of-turn cases (the session's decode stands for the mocked RunDecodeAsync) ----

    /// <summary>conversation_test's kTestJinjaPromptTemplate.</summary>
    private const string TestJinjaPromptTemplate = """

        {%- for message in messages -%}
          {{- '<start_of_turn>' + message.role + '\n' -}}
          {%- if message.content is string -%}
            {{- message.content + '<end_of_turn>\n' -}}
          {%- else -%}
            {{- message.content[0].text + '<end_of_turn>\n' -}}
          {%- endif -%}
        {%- endfor -%}
        """;

    /// <summary>The prefill tokens of the user turn "How are you?" in <see cref="TestJinjaPromptTemplate"/> (with the
    /// start token).</summary>
    private int[] HowAreYouPrefillTokens() => [2, .. _tokenizer.TextToTokenIds("<start_of_turn>user\nHow are you?<end_of_turn>\n")];

    /// <summary>A conversation with <see cref="TestJinjaPromptTemplate"/> over <paramref name="executor"/>.</summary>
    private LiteRT.LM.Conversation.Conversation CreateTestTemplateConversation(LlmExecutor executor)
    {
        var engine = Engine.Engine.CreateForTesting(_tokenizer, executor);
        var sessionConfig = CreateSessionConfig();
        sessionConfig.ApplyPromptTemplateInSession = false;
        return LiteRT.LM.Conversation.Conversation.Create(engine, new LiteRT.LM.Conversation.ConversationConfig
        {
            SessionConfig = sessionConfig,
            OverwriteProcessorConfig = new LiteRT.LM.Conversation.Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = new LiteRT.LM.Components.PromptTemplate(TestJinjaPromptTemplate),
        });
    }

    /// <summary>The executor stats of <paramref name="numSteps"/> steps of <see cref="StatsFakeLlmExecutor"/>.</summary>
    private static ExecutorStats PlainSteps(int numSteps)
    {
        var stats = new ExecutorStats { ModuleName = "LLM" };
        for (int i = 0; i < numSteps; i++) stats.AccumulatePlainStep(TimeSpan.FromMilliseconds(4));
        return stats;
    }

    private static System.Text.Json.Nodes.JsonObject WithoutEndOfTurnFields(System.Text.Json.Nodes.JsonObject message)
    {
        var copy = (System.Text.Json.Nodes.JsonObject)message.DeepClone();
        copy.Remove(LiteRT.LM.Conversation.EndOfTurn.FinishReasonKey);
        copy.Remove(LiteRT.LM.Conversation.EndOfTurn.ExecutorStatsKey);
        return copy;
    }

    [Fact]
    public void ConversationSendMessageWithoutExecutorStats()
    {
        // conversation_test's SendMessage (its end-of-turn part): the decode reported no executor stats (the fake
        // executor has none), so the turn ends with null stats.
        var executor = CreateFakeLlmExecutor([HowAreYouPrefillTokens()], HowsItGoingDecodeTokens());
        var conversation = CreateTestTemplateConversation(executor);
        var userMessage = UserMessage("How are you?");

        var response = conversation.SendMessage(userMessage);

        var assistantMessage = System.Text.Json.Nodes.JsonNode.Parse("""
            {"role": "assistant", "content": [{"type": "text", "text": "How's it going?"}]}
            """);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(assistantMessage, WithoutEndOfTurnFields(response)), response.ToJsonString());
        Assert.Equal(2, conversation.History.Count);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(assistantMessage, conversation.History[1]));
        Assert.Equal("stop", (string?)response[LiteRT.LM.Conversation.EndOfTurn.FinishReasonKey]);
        Assert.True(response.ContainsKey(LiteRT.LM.Conversation.EndOfTurn.ExecutorStatsKey));
        Assert.Null(response[LiteRT.LM.Conversation.EndOfTurn.ExecutorStatsKey]);
    }

    [Fact]
    public void ConversationSendMessageReturnsTheEndOfTurnFields()
    {
        // conversation_test's SendMessageReturnsTheEndOfTurnFields: the decode's 8 steps (7 texts and the stop token).
        var executor = new StatsFakeLlmExecutor(_tokenizer.VocabSize, [HowAreYouPrefillTokens()], HowsItGoingDecodeTokens());
        var conversation = CreateTestTemplateConversation(executor);
        var userMessage = UserMessage("How are you?");

        var response = conversation.SendMessage(userMessage);

        Assert.Equal("stop", (string?)response[LiteRT.LM.Conversation.EndOfTurn.FinishReasonKey]);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(LiteRT.LM.Conversation.EndOfTurn.ExecutorStatsToJson(PlainSteps(8)),
            response[LiteRT.LM.Conversation.EndOfTurn.ExecutorStatsKey]), response.ToJsonString());
        // The history keeps the complete message without the end-of-turn fields.
        Assert.Equal(2, conversation.History.Count);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(userMessage, conversation.History[0]));
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(WithoutEndOfTurnFields(response), conversation.History[1]));
        Assert.False(conversation.History[^1].ContainsKey(LiteRT.LM.Conversation.EndOfTurn.FinishReasonKey));
    }

    [Fact]
    public void ConversationSendMessageAsyncEndsTheTurnWithTheEndOfTurnMessage()
    {
        // conversation_test's SendMessageAsyncEndsTheTurnWithTheEndOfTurnMessage: the decode fills the context window
        // after 2 steps (upstream's mock reports kMaxNumTokensReached with MTP stats).
        int[] prefillTokens = HowAreYouPrefillTokens();
        var executor = new StatsFakeLlmExecutor(_tokenizer.VocabSize, [prefillTokens], HowsItGoingDecodeTokens());
        executor.GetMutableExecutorSettings().MaxNumTokens = prefillTokens.Length + 2;
        var conversation = CreateTestTemplateConversation(executor);
        var messages = new List<System.Text.Json.Nodes.JsonObject>();

        conversation.SendMessageStream(UserMessage("How are you?"), messages.Add);

        // The 2 decoded texts, then the end of the turn.
        Assert.Equal(3, messages.Count);
        Assert.DoesNotContain(messages[..^1], LiteRT.LM.Conversation.EndOfTurn.IsEndOfTurnMessage);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(
            LiteRT.LM.Conversation.EndOfTurn.CreateEndOfTurnMessage(LiteRT.LM.Conversation.FinishReason.MaxTokens, PlainSteps(2)), messages[^1]),
            string.Join(" | ", messages.Select(m => m.ToJsonString())));
    }

    [Fact]
    public void ConversationAppendedTurnEndsWithoutExecutorStats()
    {
        // Port addition: an appended message isn't decoded, so its end-of-turn message has null stats (upstream passes
        // std::nullopt), even when the executor reports stats. Appending needs a template that renders single turns.
        LiteRT.LM.Conversation.Conversation Create(LlmExecutor executor) =>
            LiteRT.LM.Conversation.Conversation.Create(Engine.Engine.CreateForTesting(_tokenizer, executor), new LiteRT.LM.Conversation.ConversationConfig
            {
                SessionConfig = CreateSessionConfig(),
                OverwriteProcessorConfig = new LiteRT.LM.Conversation.Gemma3DataProcessorConfig(),
                OverwritePromptTemplate = new LiteRT.LM.Components.PromptTemplate(File.ReadAllText(
                    Path.Combine(TestData.Root, "runtime", "components", "testdata", "google-gemma-3n-e2b-it-tools-multi-prefill.jinja"))),
            });
        var userMessage = UserMessage("How are you?");
        var args = new LiteRT.LM.Conversation.OptionalArgs { HasPendingMessage = true };
        string text = Create(CreateFakeLlmExecutor([], [])).RenderMessageIntoString(userMessage, args);
        var conversation = Create(new StatsFakeLlmExecutor(_tokenizer.VocabSize, [[2, .. _tokenizer.TextToTokenIds(text)]], HowsItGoingDecodeTokens()));
        var messages = new List<System.Text.Json.Nodes.JsonObject>();

        conversation.SendMessageStream(userMessage, messages.Add, args);

        var endOfTurn = Assert.Single(messages);
        Assert.True(System.Text.Json.Nodes.JsonNode.DeepEquals(
            LiteRT.LM.Conversation.EndOfTurn.CreateEndOfTurnMessage(LiteRT.LM.Conversation.FinishReason.Appended, null), endOfTurn));
    }

    // ---- CloneAsync (port additions: upstream has no CloneAsync cases; SessionCloneAsyncTests runs it on a model) ----

    [Fact]
    public void CloneAsyncOfAFailedSessionFailsTheClonesTasks()
    {
        // The clone task depends on the session's failed prefill: it ends as DependentTaskFailed, and so do the clone's
        // tasks.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        executor.SetPrefillStatus(LiteRtLmException.Internal("Prefill failed"));
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var prefill = new StreamingCallback();
        session.RunPrefillAsync(Inputs("Hello World!"), prefill.Callback);
        var cloneTask = new StreamingCallback();
        var clone = session.CloneAsync(cloneTask.Callback);
        var decode = new StreamingCallback();
        clone.RunDecodeAsync(decode.Callback);
        engine.WaitUntilDone(Timeout);
        AssertStatus(prefill.Status, StatusCode.Internal, "Prefill failed");
        Assert.Null(cloneTask.Status);
        Assert.Equal(TaskState.DependentTaskFailed, cloneTask.TaskState);
        Assert.Equal(TaskState.DependentTaskFailed, decode.TaskState);
    }

    [Fact]
    public void WaitUntilDoneInAFinalCallbackRunsTheQueuedTasks()
    {
        // Port addition: a final callback that waits for a later task (upstream's callback thread yields to the execution
        // thread).
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        string? decoded = null;
        session.RunPrefillAsync(Inputs("Hello World!"), r =>
        {
            if (r.Ok && r.Value.TaskState == TaskState.Done) decoded = session.RunDecode().Texts[0];
        });
        engine.WaitUntilDone(Timeout);
        Assert.Equal("How's it going?", decoded);
    }

    [Fact]
    public void ACallbackExceptionIsRethrownByTheWait()
    {
        // Port addition: an exception thrown by a callback is not lost.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        var controller = session.RunPrefillAsync(Inputs("Hello World!"), r =>
        {
            if (r.Ok && r.Value.TaskState == TaskState.Done) throw new InvalidOperationException("callback failed");
        });
        var e = Assert.Throws<InvalidOperationException>(() => controller.WaitUntilDone(Timeout));
        Assert.Equal("callback failed", e.Message);
        // The prefill itself is done.
        Assert.Equal(8, session.CurrentStep);
    }

    [Fact]
    public void AStreamingCallbackExceptionDoesNotFailTheDecode()
    {
        // Port addition: the decode goes on (upstream's callbacks cannot fail a task); the wait rethrows the exception.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var states = new List<TaskState>();
        var controller = session.RunDecodeAsync(r =>
        {
            states.Add(r.Value.TaskState);
            if (r.Value.Texts.Count > 0) throw new InvalidOperationException("callback failed");
        });
        Assert.Equal("callback failed", Assert.Throws<InvalidOperationException>(() => controller.WaitUntilDone(Timeout)).Message);
        Assert.Equal(TaskState.Done, states[^1]);
        // The whole reply (and the stop token) was decoded.
        Assert.Equal(16, session.CurrentStep);
    }

    [Fact]
    public void AStepCallbackExceptionEndsTheSynchronousDecodeAndKeepsTheSessionUsable()
    {
        // Port addition: RunDecode's step callback fails the call with its exception, and the session's next tasks run.
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds, [90, 547, 58, 735, 210, 466, 2294]], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, CreateSessionConfig());
        session.RunPrefill(Inputs("Hello World!"));
        var e = Assert.Throws<InvalidOperationException>(() => session.RunDecode(new DecodeConfig(), _ => throw new InvalidOperationException("step failed")));
        Assert.Equal("step failed", e.Message);
        // The decode stopped after the step that streamed "How" (the second: the detokenizer releases "How" with "'").
        Assert.Equal(10, session.CurrentStep);
        session.RunPrefill(Inputs("Hello World!"));
        Assert.Equal("s it going?", Assert.Single(session.RunDecode().Texts));
    }

    // ---- The TimeoutExecutionManager cases ----

    /// <summary>A session on an engine whose execution manager has the timeout seam (upstream's TimeoutExecutionManager,
    /// whose waits fail with "Session stalled" until the case says otherwise).</summary>
    private (Engine.Engine Engine, Session Session, ExecutionManager.TimeoutForTesting Em) CreateTimeoutSession()
    {
        var engine = Engine.Engine.CreateForTesting(_tokenizer, CreateFakeLlmExecutor([], []));
        var em = new ExecutionManager.TimeoutForTesting { WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Session stalled") };
        engine.ExecutionManager.Timeout = em;
        return (engine, engine.CreateSessionAdvanced(SessionConfig.CreateDefault()), em);
    }

    /// <summary>The "late callback": the held tasks run (as cancelled tasks) once the seam is removed.</summary>
    private static void RunHeldTasks(Engine.Engine engine)
    {
        engine.ExecutionManager.Timeout = null;
        engine.WaitUntilDone(Timeout);
    }

    [Fact]
    public void RunPrefillTimeoutCancelsAndAvoidsStackUseAfterFree()
    {
        var (engine, session, em) = CreateTimeoutSession();
        ThrowsStatus(StatusCode.DeadlineExceeded, () => session.RunPrefill(Inputs("Hello")));
        Assert.Equal([session.SessionId], em.CancelledSessions);
        // The late callback after RunPrefill has returned.
        RunHeldTasks(engine);
        // ~SessionAdvanced: the wait timed out, so the session is cancelled and released without waiting again.
        em.WaitStatus = null;
        em.WaitedSessions.Clear();
        em.Events.Clear();
        engine.ExecutionManager.Timeout = em;
        session.Dispose();
        Assert.Empty(em.WaitedSessions);
        Assert.Equal(["cancel", "release"], em.Events);
    }

    [Fact]
    public void RunDecodeTimeoutCancelsAndAvoidsStackUseAfterFree()
    {
        var (engine, session, em) = CreateTimeoutSession();
        // Transition the session to Prefilled before invoking RunDecode.
        em.WaitStatus = null;
        session.RunPrefill(Inputs("Hello"));
        em.WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Session stalled");
        ThrowsStatus(StatusCode.DeadlineExceeded, () => session.RunDecode());
        Assert.Equal([session.SessionId], em.CancelledSessions);
        // The streaming and terminal callbacks after RunDecode has returned (the held tasks were cancelled).
        RunHeldTasks(engine);
        Assert.False(session.IsClosed);
    }

    [Fact]
    public void RunTextScoringTimeoutCancelsAndAvoidsStackUseAfterFree()
    {
        var (engine, session, em) = CreateTimeoutSession();
        ThrowsStatus(StatusCode.DeadlineExceeded, () => session.RunTextScoring(["world"], storeTokenLengths: false));
        Assert.Equal([session.SessionId], em.CancelledSessions);
        RunHeldTasks(engine);
    }

    [Fact]
    public void CloneTimeoutCancelsAndAvoidsStackUseAfterFree()
    {
        var (engine, session, em) = CreateTimeoutSession();
        ThrowsStatus(StatusCode.DeadlineExceeded, () => session.Clone());
        // The cloned session was cancelled on timeout and closed (~SessionAdvanced) without waiting a second
        // Engine.DefaultTimeout.
        int clonedSessionId = session.SessionId + 1;
        Assert.Equal([clonedSessionId], em.WaitedSessions);
        Assert.Contains(clonedSessionId, em.CancelledSessions);
        Assert.Equal([clonedSessionId], em.ReleasedSessions);
        RunHeldTasks(engine);
    }

    [Fact]
    public void DestroyWithActiveTasksWaitsAndCancelsOnWaitTimeout()
    {
        var (engine, session, em) = CreateTimeoutSession();
        em.HasActiveTasks = true;
        // Case 1: the wait succeeds -> released without cancelling.
        em.WaitStatus = null;
        session.Dispose();
        Assert.Empty(em.CancelledSessions);
        Assert.Equal([session.SessionId], em.ReleasedSessions);

        // Case 2: the wait times out -> cancelled before releasing.
        em.Events.Clear();
        em.CancelledSessions.Clear();
        em.ReleasedSessions.Clear();
        em.WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Session stalled");
        var session2 = engine.CreateSessionAdvanced(SessionConfig.CreateDefault());
        session2.Dispose();
        Assert.Equal(["cancel", "release"], em.Events);
        Assert.Equal([session2.SessionId], em.CancelledSessions);
        Assert.Equal([session2.SessionId], em.ReleasedSessions);
    }

    [Fact]
    public void DestroyAfterWaitTimeoutCancelsAndReleasesWithoutWaitingAgain()
    {
        var (engine, session, em) = CreateTimeoutSession();
        // Case 1: WaitUntilDone times out -> Dispose cancels and releases without waiting a second
        // Engine.DefaultTimeout.
        ThrowsStatus(StatusCode.DeadlineExceeded, session.WaitUntilDone);
        session.Dispose();
        Assert.Equal([session.SessionId], em.WaitedSessions);
        Assert.Equal(["cancel", "release"], em.Events);

        // Case 2: a later successful WaitUntilDone clears the timeout state, so Dispose waits normally.
        em.WaitedSessions.Clear();
        em.Events.Clear();
        var session2 = engine.CreateSessionAdvanced(SessionConfig.CreateDefault());
        ThrowsStatus(StatusCode.DeadlineExceeded, session2.WaitUntilDone);
        em.WaitStatus = null;
        session2.WaitUntilDone();
        session2.Dispose();
        Assert.Equal([session2.SessionId, session2.SessionId, session2.SessionId], em.WaitedSessions);
        Assert.Equal(["release"], em.Events);
    }

    [Fact]
    public void DestroyAfterTaskControllerDefaultTimeoutSkipsSecondWait()
    {
        // Case 1: a short poll timeout (< Engine.DefaultTimeout) does not suppress the wait of Dispose.
        {
            var (_, session, em) = CreateTimeoutSession();
            var controller = session.RunPrefillAsync(Inputs("Hello"), _ => { });
            em.WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Short poll");
            ThrowsStatus(StatusCode.DeadlineExceeded, () => controller.WaitUntilDone(TimeSpan.FromSeconds(1)));
            em.WaitStatus = null;
            session.Dispose();
            Assert.Equal([session.SessionId], em.WaitedSessions);
            Assert.Equal(["release"], em.Events);
        }

        // Case 2: a full Engine.DefaultTimeout through the task controller marks the session timed out, so Dispose
        // cancels and releases without waiting again.
        {
            var (_, session, em) = CreateTimeoutSession();
            var controller = session.RunPrefillAsync(Inputs("Hello"), _ => { });
            em.WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Prefill stalled");
            ThrowsStatus(StatusCode.DeadlineExceeded, () => controller.WaitUntilDone(Engine.Engine.DefaultTimeout));
            // Completing another task controller wait must not clear the session-wide timeout flag (only
            // Session.WaitUntilDone confirms the whole session is idle).
            em.WaitStatus = null;
            controller.WaitUntilDone(TimeSpan.FromSeconds(1));
            session.Dispose();
            Assert.Empty(em.WaitedSessions);
            Assert.Equal(["cancel", "release"], em.Events);
        }
    }

    // ---- The external sampler cases ----

    /// <summary>SetUseExternalSampler(true) and SetSamplerBackend(Backend::CPU) on <paramref name="sessionConfig"/>.</summary>
    private static SessionConfig WithExternalSampler(SessionConfig sessionConfig)
    {
        sessionConfig.UseExternalSampler = true;
        sessionConfig.SamplerBackend = Backend.Cpu;
        return sessionConfig;
    }

    [Fact]
    public void RunDecodeWithExternalSampler()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var session = CreateSession(executor, WithExternalSampler(CreateSessionConfig()));
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode();
        // Expect a single output candidate. The response is " How's it going?" since "!" is the stop token which is not
        // included in the response.
        Assert.Equal("How's it going?", Assert.Single(responses.Texts));
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[0]);
        AssertTextFromIds(responses);
    }

    [Fact]
    public void RunDecodeWithMultipleOutputCandidatesWithExternalSampler()
    {
        var sessionConfig = WithExternalSampler(CreateSessionConfig());
        sessionConfig.NumOutputCandidates = 3;
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds],
            [[224, 90, 224], [24, 547, 24], [8, 58, 8], [66, 735, 66], [246, 210, 246], [18, 466, 18], [2295, 2294, 2295], [2294, 0, 2294]]);
        var session = CreateSession(executor, sessionConfig);
        session.RunPrefill(Inputs("Hello World!"));
        var responses = session.RunDecode();
        Assert.Equal(3, responses.Texts.Count);
        Assert.Equal("How's it going?", responses.Texts[0]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[0]);
        AssertTextFromIds(responses, 0);
        Assert.Equal("Hello World", responses.Texts[1]);
        Assert.Equal([90, 547, 58, 735, 210, 466], responses.TokenIds[1]);
        AssertTextFromIds(responses, 1);
        Assert.Equal("How's it going?", responses.Texts[2]);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[2]);
        AssertTextFromIds(responses, 2);
    }

    /// <summary>A fake executor that counts its decode calls with and without logits.</summary>
    private sealed class CountingFakeLlmExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeTokens)
        : FakeLlmExecutor(vocabSize, prefillTokens, decodeTokens)
    {
        public int DecodeCalls { get; private set; }
        public int DecodeLogitsCalls { get; private set; }
        public List<int[]> Prefills { get; } = [];

        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            DecodeCalls++;
            return base.Decode(decodeParams);
        }

        public override TensorBuffer DecodeLogits(ExecutorInputs inputs)
        {
            DecodeLogitsCalls++;
            return base.DecodeLogits(inputs);
        }

        public override void Prefill(ExecutorInputs inputs)
        {
            Prefills.Add(inputs.TokenIds);
            base.Prefill(inputs);
        }
    }

    [Fact]
    public void RunDecodeWithConstrainedDecodingWithExternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        // The first prefill, then the last sampled tokens at the stop condition.
        var executor = new CountingFakeLlmExecutor(_tokenizer.VocabSize, [[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var session = CreateSession(executor, WithExternalSampler(ConstrainedDecodingSessionConfig()));
        session.RunPrefill(Inputs("How"));
        var responses = session.RunDecode(new DecodeConfig { Constraint = constraint });
        Assert.Equal("'s it", Assert.Single(responses.Texts));
        Assert.Equal([24, 8, 66], responses.TokenIds[0]);
        AssertTextFromIds(responses);
        // Port addition: the session's sampler sampled the logits of the executor, and the stop token was prefilled again.
        Assert.Equal(0, executor.DecodeCalls);
        Assert.Equal(4, executor.DecodeLogitsCalls);
        Assert.Equal([[2, 224], [0]], executor.Prefills);
    }

    [Fact]
    public void RunDecodeAsyncWithExternalSampler()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (engine, session) = CreateEngineAndSession(executor, WithExternalSampler(CreateSessionConfig()));
        var donePrefill = new DoneCallback();
        session.RunPrefillAsync(Inputs("Hello World!"), donePrefill.Callback);
        var doneDecode = new DoneCallback();
        session.RunDecodeAsync(doneDecode.Callback);
        engine.WaitUntilDone(Timeout);
        Assert.True(donePrefill.Done);
        Assert.True(doneDecode.Done);
    }

    [Fact]
    public void RunDecodeAsyncWithConstrainedDecodingWithExternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var (engine, session) = CreateEngineAndSession(executor, WithExternalSampler(ConstrainedDecodingSessionConfig()));
        var donePrefill = new DoneCallback();
        session.RunPrefillAsync(Inputs("How"), donePrefill.Callback);
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback, new DecodeConfig { Constraint = constraint });
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["'", "s", " it"], callback.Texts);
        engine.WaitUntilDone(Timeout);
        Assert.True(donePrefill.Done);
    }

    [Fact]
    public void RunPrefillAndDecodeAsyncWithExternalSampler()
    {
        var sessionConfig = CreateSessionConfig();
        // CPU backend will use internal sampler.
        sessionConfig.SamplerBackend = Backend.Cpu;
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, sessionConfig);
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback);
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["How", "'", "s", " it", " go", "ing", "?"], callback.Texts);
    }

    [Fact]
    public void RunDecodeAsyncWithCancellationWithExternalSampler()
    {
        // The executor holds the first decode step until the test has cancelled the process.
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, WithExternalSampler(CreateSessionConfig()));
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Wait until the decoding has started.
        Assert.True(executor.Started.Wait(Timeout));
        // Cancel the process.
        session.CancelProcess();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);
    }

    [Fact]
    public void RunDecodeAsyncWithTaskCancellationWithExternalSampler()
    {
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, WithExternalSampler(CreateSessionConfig()));
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Wait until the decoding has started.
        Assert.True(executor.Started.Wait(Timeout));
        // Cancel the task.
        taskController.Cancel();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);
    }

    /// <summary>Port of <c>SessionAdvancedCancellationTest.RunDecodeAsyncCancelThenGenerateWithBenchmarkWithExternalSamplerFailed</c>
    /// (parameterized on the benchmark info).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RunDecodeAsyncCancelThenGenerateWithBenchmarkWithExternalSamplerFailed(bool useBenchmarkInfo)
    {
        var executor = new GatedDecodeFakeLlmExecutor(_tokenizer.VocabSize,
            // The second prefill doesn't have the bos token.
            [HelloWorldTokenIds, [90, 547, 58, 735, 210, 466, 2294]], HowsItGoingDecodeTokens());
        var (_, session) = CreateEngineAndSession(executor, WithExternalSampler(CreateSessionConfig()),
            useBenchmarkInfo ? new BenchmarkInfo(new BenchmarkParams()) : null);
        session.RunPrefill(Inputs("Hello World!"));
        var callback = new StreamingCallback { DelayOnNext = true };
        var taskController = session.RunDecodeAsync(callback.Callback);
        // Cancel the process (before or during the first decode step, which the executor holds until then).
        session.CancelProcess();
        executor.Release.Set();
        // Wait for the callback to be done.
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Cancelled, callback.TaskState);

        // Generate again after the cancellation: the new tasks depend on the cancelled one.
        callback = new StreamingCallback { DelayOnNext = true };
        session.RunPrefill(Inputs("Hello World!"));
        taskController = session.RunDecodeAsync(callback.Callback);
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.DependentTaskCancelled, callback.TaskState);
    }

    [Fact]
    public void PrefillAndDecodeWithConstrainedDecodingWithExternalSampler()
    {
        // Fake constraint that expects "'s it".
        var constraint = new FakeConstraint([24, 8, 66, 0], _tokenizer.VocabSize);
        var executor = CreateFakeLlmExecutor([[2, 224], [0]], [[24], [8], [66], [246], [18], [2295], [2294]]);
        var (_, session) = CreateEngineAndSession(executor, WithExternalSampler(ConstrainedDecodingSessionConfig()));
        session.RunPrefill(Inputs("How"));
        var callback = new StreamingCallback();
        var taskController = session.RunDecodeAsync(callback.Callback, new DecodeConfig { Constraint = constraint });
        taskController.WaitUntilDone(TimeSpan.FromSeconds(10));
        Assert.Null(callback.Status);
        Assert.Equal(TaskState.Done, callback.TaskState);
        Assert.Equal(["'", "s", " it"], callback.Texts);
    }

    [Fact]
    public void ExternalSamplerOnlySupportsTheCpuBackend()
    {
        // Port addition: RegisterNewSession's check of the sampler backend.
        var sessionConfig = WithExternalSampler(ConstrainedDecodingSessionConfig());
        sessionConfig.SamplerBackend = Backend.Gpu;
        var executor = CreateFakeLlmExecutor([[2, 224]], [[24]]);
        ThrowsStatus(StatusCode.InvalidArgument, () => CreateSession(executor, sessionConfig), "External sampler currently only supports CPU backend.");
    }
}
