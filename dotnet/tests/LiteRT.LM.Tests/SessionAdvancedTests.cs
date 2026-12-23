// Port of runtime/core/session_advanced_test.cc: SessionAdvanced on the FakeLlmExecutor (an engine over the fake
// executor, Engine.CreateForTesting, stands for the ThreadedExecutionManager without model resources; its
// CreateSessionAdvanced is SessionAdvanced::Create).
//
// Not ported:
// - The asynchronous API of SessionAdvanced, which the port's Session doesn't have (RunPrefillAsync, RunDecodeAsync,
//   PrefillPreprocessedContents, GenerateContentStream, RunTextScoringAsync, CancelProcess, TaskController::Cancel,
//   CloneAsync): RunPrefillAsync*, PrefillPreprocessedContents*, RunDecodeAsync*, RunPrefillAndDecodeAsync*,
//   GenerateContentStream, RunPrefillAsyncOnCancelledSession, RunTextScoringAsync*, SessionAdvancedCancellationTest,
//   RunDecodeReportsTheExecutorStatsOfEachTurn (its second turn is asynchronous, and the port's Responses carry no
//   executor stats).
// - The cases with an external sampler (RunDecodeWith*ExternalSampler, SetUseExternalSampler): the port's tasks have none.
// - The cases that need a fake ExecutionManager or Engine (the *TimeoutCancelsAndAvoidsStackUseAfterFree cases, the
//   destructor waits, GetEnvironment*, ClonedSessionPreservesEngine).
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
    private sealed class ExtendedTokenizer(SentencePieceTokenizer tokenizer) : Tokenizer.Tokenizer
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
}
