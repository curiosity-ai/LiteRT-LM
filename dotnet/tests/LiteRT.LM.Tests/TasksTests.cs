// Port of runtime/core/tasks_test.cc (Tasks::Prefill / Decode / Score on the FakeLlmExecutor).
//
// TasksCustomSamplingTest's external sampler cases pass a TopPSampler and the decoded ids (upstream's [batch, 1] int
// tensor, here an int[] updated in place) to Tasks.Decode. DecodeCustomSamplingStreamingWithCancellation cancels from the
// executor's DecodeLogits instead of sleeping (upstream cancels during a 1 s decode delay), and its error goes to the test
// instead of the callback (upstream's test callback receives the StatusOr).
// The benchmark cases that BenchmarkInfoTests ports through a session (PrefillWithBenchmarkReportsMaxNumTokens,
// DecodeWithBenchmarkResetsAndReportsExecutorStats, DecodeWithBenchmarkRecordsInitToFirstTokenOnce,
// DecodeCancelledWithBenchmarkReportsExecutorStats, DecodeWithoutBenchmarkDoesNotResetExecutorStats) are not repeated
// here; the multi-token benchmark cases are.
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Tokenizer;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public class TasksTests
{
    internal static readonly string TestdataDir = Path.Combine(TestData.Root, "runtime", "components", "testdata");

    private static readonly Lazy<SentencePieceTokenizer> SharedTokenizer =
        new(() => SentencePieceTokenizer.CreateFromFile(Path.Combine(TestdataDir, "sentencepiece.model")));

    private static readonly Lazy<SentencePieceTokenizer> SharedGemma3Tokenizer =
        new(() => SentencePieceTokenizer.CreateFromFile(Path.Combine(TestdataDir, "gemma3_sentencepiece.model")));

    private readonly Tokenizer.Tokenizer _tokenizer = SharedTokenizer.Value;
    private readonly Tokenizer.Tokenizer _gemma3Tokenizer = SharedGemma3Tokenizer.Value;
    private FakeLlmExecutor _executor;
    // The session's random state, which the tasks draw from.
    private readonly RandomState _randomState = new();

    // The token ids of "Hello World!", with the bos token id (2) first.
    private static readonly int[] HelloWorldTokenIds = [2, 90, 547, 58, 735, 210, 466, 2294];

    // The decode tokens of "How's it going?", then the stop token id (2294).
    private static int[][] HowsItGoingDecodeTokens() => [[224], [24], [8], [66], [246], [18], [2295], [2294]];

    public TasksTests()
    {
        // The prefill tokens are the expected tokens that will be passed in at each time the Tasks::Prefill function is
        // called. The values are the token ids of the input prompt "Hello World!" prepended with the bos token id (2).
        // The decode tokens are the expected tokens that will be returned by the Decode function. The values are the
        // token ids of the output response "How's it going?" followed by the stop token id (2294).
        _executor = new FakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
    }

    private static StopTokenDetector Detector(int numOutputCandidates, params int[][] stopSequences)
    {
        var detector = new StopTokenDetector(numOutputCandidates);
        foreach (var s in stopSequences) detector.AddStopTokenSequence(s);
        return detector;
    }

    private Responses Prefill(LlmExecutor executor, int[] tokenIds, BenchmarkInfo? benchmarkInfo = null, bool waitForCompletion = true) =>
        Tasks.Prefill(executor, new ExecutorInputs(tokenIds), benchmarkInfo, waitForCompletion, _randomState);

    private Responses Decode(LlmExecutor executor, StopTokenDetector detector, int numOutputCandidates = 1, Action<Responses>? callback = null,
        CancellationToken cancelled = default, int maxOutputTokens = int.MaxValue, DecodeConfig? decodeConfig = null,
        SpeculativeDecodingConfig? speculativeDecodingConfig = null, BenchmarkInfo? benchmarkInfo = null, Tokenizer.Tokenizer? tokenizer = null) =>
        Tasks.Decode(executor, tokenizer ?? _tokenizer, detector, numOutputCandidates, _randomState, maxOutputTokens, callback, cancelled,
            decodeConfig, speculativeDecodingConfig, benchmarkInfo);

    private static T Throws<T>(StatusCode code, Func<object> action) where T : LiteRtLmException
    {
        var e = Assert.ThrowsAny<T>(() => action());
        Assert.Equal(code, e.Code);
        return e;
    }

    /// <summary>Port of <c>CreateTestCallback</c>: accumulates the texts; a done (or max-num-tokens) response marks the
    /// end, once.</summary>
    private static Action<Responses> CreateTestCallback(string[] responsesRef, Action<string> setStatus, Action setDone, Func<bool> isDone)
    {
        return responses =>
        {
            if (responses.TaskState is TaskState.Done or TaskState.MaxNumTokensReached)
            {
                if (responses.TaskState == TaskState.MaxNumTokensReached)
                    setStatus("Maximum kv-cache size reached. Please exit and re-start.");
                Assert.False(isDone());
                setDone();
                return;
            }
            for (int i = 0; i < responses.Texts.Count; ++i) responsesRef[i] += responses.Texts[i];
        };
    }

    private sealed class StreamingResult(int numOutputCandidates)
    {
        public readonly string[] Responses = [.. Enumerable.Repeat("", numOutputCandidates)];
        public string? Status;
        public bool Done;
        public Action<Responses> Callback => CreateTestCallback(Responses, s => Status = s, () => Done = true, () => Done);
    }

    // ---- TasksTest ----

    [Fact]
    public void PrefillTooLong()
    {
        // Set the max number of tokens to 3.
        _executor.GetMutableExecutorSettings().MaxNumTokens = 3;
        // Prepend the bos token id.
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted, () => Prefill(_executor, tokenIds));
    }

    [Fact]
    public void PrefillExceedsRemainingContext()
    {
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        // The input alone fits, but not together with the tokens already in the context (e.g. from previous turns).
        var executorSettings = _executor.Settings;
        executorSettings.MaxNumTokens = tokenIds.Length + 4;
        _executor.UpdateExecutorSettings(executorSettings);
        _executor.SetCurrentStep(5);
        Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted, () => Prefill(_executor, tokenIds));
        // The prefill must not have reached the executor.
        Assert.Equal(5, _executor.CurrentStep);
    }

    [Fact]
    public void PrefillFillingRemainingContextFails()
    {
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        // The input exactly fills the space left in the context, so no room would be left for the decode that follows.
        var executorSettings = _executor.Settings;
        executorSettings.MaxNumTokens = 5 + tokenIds.Length;
        _executor.UpdateExecutorSettings(executorSettings);
        _executor.SetCurrentStep(5);
        Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted, () => Prefill(_executor, tokenIds));
        // The prefill must not have reached the executor.
        Assert.Equal(5, _executor.CurrentStep);
    }

    [Fact]
    public void PrefillLeavingOneTokenForDecodeSucceeds()
    {
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        // After the input, one token is left in the context for the decode.
        var executorSettings = _executor.Settings;
        executorSettings.MaxNumTokens = 5 + tokenIds.Length + 1;
        _executor.UpdateExecutorSettings(executorSettings);
        _executor.SetCurrentStep(5);
        var taskResponse = Prefill(_executor, tokenIds);
        Assert.Equal(TaskState.Done, taskResponse.TaskState);
        Assert.Equal(5 + tokenIds.Length, _executor.CurrentStep);
    }

    [Fact]
    public void PrefillSucceed()
    {
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        Assert.Equal(TaskState.Done, Prefill(_executor, tokenIds).TaskState);
    }

    [Fact]
    public void DecodeSucceed()
    {
        // Run prefill first.
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]));
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // The response is " How's it going?" since "!" is the stop token which is not included in the response.
        Assert.Equal("How's it going?", Assert.Single(taskResponses.Texts));
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], Assert.Single(taskResponses.TokenIds));
    }

    /// <summary>A fake executor that records the bound on the tokens the loop takes that each decode step receives.</summary>
    private sealed class BoundFakeLlmExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeTokens)
        : FakeLlmExecutor(vocabSize, prefillTokens, decodeTokens)
    {
        public readonly List<int> Bounds = [];

        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            Bounds.Add(decodeParams.MaxNumTokensToEmit ?? -1);
            return base.Decode(decodeParams);
        }
    }

    [Fact]
    public void DecodeTellsEachStepTheTokensLeft()
    {
        // The output limit (4), then the context's (11 holds 8 prefilled and 3 decoded): the tokens left before each step.
        foreach (var (maxNumTokens, maxOutputTokens, bounds) in new (int, int, int[])[] { (512, 4, [4, 3, 2, 1]), (11, 100, [3, 2, 1]) })
        {
            var executor = new BoundFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
            executor.GetMutableExecutorSettings().MaxNumTokens = maxNumTokens;
            Prefill(executor, HelloWorldTokenIds);
            Decode(executor, Detector(1, [2294]), maxOutputTokens: maxOutputTokens);
            Assert.Equal(bounds, executor.Bounds);
        }
    }

    [Fact]
    public void DecodeForwardsSpeculativeDecodingMode()
    {
        Prefill(_executor, HelloWorldTokenIds);
        Decode(_executor, Detector(1, [2294]), speculativeDecodingConfig: new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.Adaptive });
        Assert.Equal(SpeculativeDecodingMode.Adaptive, _executor.LastDecodeSpeculativeDecodingConfig.Mode);
        // Lenience defaults to unset (exact acceptance).
        Assert.Null(_executor.LastDecodeSpeculativeDecodingConfig.Lenience);
    }

    [Fact]
    public void DecodeForwardsSpeculativeLenience()
    {
        Prefill(_executor, HelloWorldTokenIds);
        Decode(_executor, Detector(1, [2294]),
            speculativeDecodingConfig: new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.On, Lenience = 0.25f });
        Assert.Equal(0.25f, _executor.LastDecodeSpeculativeDecodingConfig.Lenience);
    }

    [Fact]
    public void DecodeWithCancellation()
    {
        var executor = new DiffusionLlmFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], HowsItGoingDecodeTokens());
        // Run prefill first.
        Prefill(executor, HelloWorldTokenIds);
        // Set the delay on the cancelable executor.
        executor.SetMockDecodeDelay(TimeSpan.FromMilliseconds(1000));
        var stopTokenDetector = Detector(1, [2294]);
        using var cancelled = new CancellationTokenSource();
        var task = Task.Run(() => Decode(executor, stopTokenDetector, cancelled: cancelled.Token));

        // Wait until the executor actually enters the Decode method.
        while (!executor.HasDecodeStarted()) Thread.Sleep(1);
        // Cancel the decoding process.
        cancelled.Cancel();

        Assert.True(((IAsyncResult)task).AsyncWaitHandle.WaitOne(TimeSpan.FromSeconds(5)));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => task.GetAwaiter().GetResult());
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Contains("Fake executor cancelled during delay", e.Message);
    }

    [Fact]
    public void DecodeWithTwoStopTokens()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var responses = Decode(_executor, Detector(1, [2295, 2294]));
        // The response is " How's it going" since "?!" is the stop token which is not included in the response.
        Assert.Equal("How's it going", Assert.Single(responses.Texts));
    }

    /// <summary>A fake executor whose Decode() emits several tokens per call, as a speculative decoding round does.
    /// decode_steps[i] holds the tokens of the i-th call, and the current step advances by their number.</summary>
    private sealed class MultiTokenFakeLlmExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeSteps)
        : FakeLlmExecutor(vocabSize, prefillTokens, [[0]])
    {
        public int NumDecodeCalls { get; private set; }
        public int NumSetCurrentStepCalls { get; private set; }

        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            if (NumDecodeCalls >= decodeSteps.Length) throw LiteRtLmException.InvalidArgument("Unexpected decode call.");
            var tokens = decodeSteps[NumDecodeCalls++];
            base.SetCurrentStep(CurrentStep + tokens.Length);
            return [tokens];
        }

        public override void SetCurrentStep(int currentStep)
        {
            ++NumSetCurrentStepCalls;
            base.SetCurrentStep(currentStep);
        }
    }

    /// <summary>Prefills <paramref name="prefillTokenIds"/>, then decodes one candidate until
    /// <paramref name="stopTokenDetector"/> stops.</summary>
    private static Responses PrefillAndDecode(LlmExecutor executor, Tokenizer.Tokenizer tokenizer, int[] prefillTokenIds,
        StopTokenDetector stopTokenDetector)
    {
        var randomState = new RandomState();
        Tasks.Prefill(executor, new ExecutorInputs(prefillTokenIds), null, waitForCompletion: false, randomState);
        return Tasks.Decode(executor, tokenizer, stopTokenDetector, 1, randomState, int.MaxValue);
    }

    public static TheoryData<string, int[], int[][], int[], int> MultiTokenStopCases() => new()
    {
        { "StopInMiddleOfStep", [2294], [[224, 24, 8], [66, 2294, 246, 18]], [224, 24, 8, 66], 5 },
        { "StopAtStartOfStep", [2294], [[224], [2294, 24, 8]], [224], 2 },
        { "StopAtEndOfStep", [2294], [[224, 24], [8, 2294]], [224, 24, 8], 4 },
        { "StopSequenceAcrossSteps", [2295, 2294], [[224, 2295], [2294, 18, 246]], [224], 3 },
    };

    [Theory]
    [MemberData(nameof(MultiTokenStopCases))]
    public void DecodeMultiTokenStepsLeaveStopTokenPending(string name, int[] stopSequence, int[][] decodeSteps, int[] expectedTokenIds,
        int expectedNumDecodedTokens)
    {
        _ = name;
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], decodeSteps);
        var responses = PrefillAndDecode(executor, _tokenizer, HelloWorldTokenIds, Detector(1, stopSequence));
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal(expectedTokenIds, Assert.Single(responses.TokenIds));
        // Decoded tokens left in the context, up to and including the stop sequence: the same as if every token was
        // decoded in its own step.
        Assert.Equal(HelloWorldTokenIds.Length + expectedNumDecodedTokens, executor.CurrentStep);
    }

    [Fact]
    public void DecodeMultiTokenStepEndsLikeSingleTokenSteps()
    {
        var stopTokenDetector = Detector(1, [2294]);
        var multiTokenExecutor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 24, 8], [66, 2294, 246, 18]]);
        var singleTokenExecutor = new FakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224], [24], [8], [66], [2294]]);
        var multiTokenResponses = PrefillAndDecode(multiTokenExecutor, _tokenizer, HelloWorldTokenIds, stopTokenDetector);
        var singleTokenResponses = PrefillAndDecode(singleTokenExecutor, _tokenizer, HelloWorldTokenIds, stopTokenDetector);
        Assert.Equal(singleTokenResponses.TokenIds, multiTokenResponses.TokenIds);
        Assert.Equal(singleTokenResponses.Texts, multiTokenResponses.Texts);
        Assert.Equal(singleTokenExecutor.CurrentStep, multiTokenExecutor.CurrentStep);
    }

    // ---- TasksMultiTokenDecodeTest ----

    // The prompt "Hello World!" prepended with the bos token id (2).
    private const int NumPrefillTokens = 8;

    private Responses PrefillAndDecode(MultiTokenFakeLlmExecutor executor, int maxOutputTokens, Action<Responses>? callback,
        BenchmarkInfo? benchmarkInfo = null)
    {
        Prefill(executor, HelloWorldTokenIds, benchmarkInfo);
        return Decode(executor, Detector(1, [2294]), callback: callback, maxOutputTokens: maxOutputTokens, benchmarkInfo: benchmarkInfo);
    }

    [Fact]
    public void MaxOutputTokensCapsTokensNotSteps()
    {
        // The second step would take the turn past the budget of 4 tokens.
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 24, 8], [66, 246, 18], [2295]]);
        var responses = PrefillAndDecode(executor, maxOutputTokens: 4, callback: null);
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal(2, executor.NumDecodeCalls);
        Assert.Equal([224, 24, 8, 66], Assert.Single(responses.TokenIds));
        // The dropped tokens are rolled back: the last emitted token is the executor's last (pending) token.
        Assert.Equal(NumPrefillTokens + 4, executor.CurrentStep);
    }

    [Fact]
    public void MaxOutputTokensOnStepBoundaryDropsNothing()
    {
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 24, 8], [66, 246, 18], [2295]]);
        var responses = PrefillAndDecode(executor, maxOutputTokens: 6, callback: null);
        Assert.Equal(2, executor.NumDecodeCalls);
        Assert.Equal([224, 24, 8, 66, 246, 18], Assert.Single(responses.TokenIds));
        Assert.Equal(NumPrefillTokens + 6, executor.CurrentStep);
    }

    [Fact]
    public void MaxNumTokensCapsTokensNotSteps()
    {
        // The second step would take the context past its 12 tokens.
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 24, 8], [66, 246, 18], [2295]]);
        const int maxNumTokens = NumPrefillTokens + 4;
        executor.GetMutableExecutorSettings().MaxNumTokens = maxNumTokens;
        var responses = PrefillAndDecode(executor, maxOutputTokens: int.MaxValue, callback: null);
        Assert.Equal(TaskState.MaxNumTokensReached, responses.TaskState);
        Assert.Equal(2, executor.NumDecodeCalls);
        Assert.Equal([224, 24, 8, 66], Assert.Single(responses.TokenIds));
        Assert.Equal(maxNumTokens, executor.CurrentStep);
    }

    [Fact]
    public void StreamingChunksCarrySeveralTokens()
    {
        // With multi-token steps, a streaming chunk holds all the tokens that a step emits, so callers must count tokens
        // (GetTokenIds()), not chunks. The tokens beyond max_output_tokens are never streamed.
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 24, 8], [66, 246, 18], [2295]]);
        int numChunks = 0;
        var streamedTokenIds = new List<int>();
        PrefillAndDecode(executor, maxOutputTokens: 4, callback: responses =>
        {
            if (responses.TaskState != TaskState.Processing) return;
            ++numChunks;
            streamedTokenIds.AddRange(responses.TokenIds[0]);
        });
        Assert.Equal([224, 24, 8, 66], streamedTokenIds);
        Assert.True(numChunks < streamedTokenIds.Count);
    }

    [Fact]
    public void BenchmarkWithDecodeTokenCountDoesNotRollBackOnStopToken()
    {
        // Multi-token rounds emit a stop token (2294) early and continue emitting multi-token rounds to reach
        // num_decode_tokens = 6.
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 2294, 8], [66, 246, 18]]);
        var benchmarkInfo = new BenchmarkInfo(new BenchmarkParams { NumDecodeTokens = 6 });
        var responses = PrefillAndDecode(executor, maxOutputTokens: int.MaxValue, callback: null, benchmarkInfo);
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal(2, executor.NumDecodeCalls);
        Assert.Equal(0, executor.NumSetCurrentStepCalls);
        Assert.Equal([224], Assert.Single(responses.TokenIds));
        Assert.Equal(NumPrefillTokens + 6, executor.CurrentStep);
        Assert.Equal(6, benchmarkInfo.GetDecodeTurn(0).NumTokens);
    }

    [Fact]
    public void BenchmarkWithZeroDecodeTokenCountStillStopsAndRollsBackOnStopToken()
    {
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 2294, 8], [66, 246, 18]]);
        var benchmarkInfo = new BenchmarkInfo(new BenchmarkParams { NumDecodeTokens = 0 });
        var responses = PrefillAndDecode(executor, maxOutputTokens: int.MaxValue, callback: null, benchmarkInfo);
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal(1, executor.NumDecodeCalls);
        Assert.Equal(1, executor.NumSetCurrentStepCalls);
        Assert.Equal([224], Assert.Single(responses.TokenIds));
        Assert.Equal(NumPrefillTokens + 2, executor.CurrentStep);
    }

    [Fact]
    public void BenchmarkWithDecodeTokenCountStillRespectsMaxNumTokensAfterStopToken()
    {
        var executor = new MultiTokenFakeLlmExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224, 2294, 8], [66, 246, 18]]);
        const int maxNumTokens = NumPrefillTokens + 4;
        executor.GetMutableExecutorSettings().MaxNumTokens = maxNumTokens;
        var benchmarkInfo = new BenchmarkInfo(new BenchmarkParams { NumDecodeTokens = 10 });
        var responses = PrefillAndDecode(executor, maxOutputTokens: int.MaxValue, callback: null, benchmarkInfo);
        Assert.Equal(TaskState.MaxNumTokensReached, responses.TaskState);
        Assert.Equal(2, executor.NumDecodeCalls);
        Assert.Equal(maxNumTokens, executor.CurrentStep);
    }

    // ---- Draft verification ----

    /// <summary>A fake executor that can verify drafts and whose model predicts <paramref name="decodeTokens"/>, after a
    /// prefill of "Hello World!".</summary>
    private static FakeLlmExecutor CreatePrefilledDraftExecutor(int[][] decodeTokens, bool supportsDraftVerification = true, int maxNumTokens = 1024)
    {
        // The vocabulary covers the token ids of the tests.
        var executor = new FakeLlmExecutor(2560, [HelloWorldTokenIds], decodeTokens);
        executor.SetLlmExecutorProperties(new LlmExecutorProperties { SupportsDraftVerification = supportsDraftVerification });
        executor.GetMutableExecutorSettings().MaxNumTokens = maxNumTokens;
        Tasks.Prefill(executor, new ExecutorInputs(HelloWorldTokenIds), null, waitForCompletion: false, new RandomState());
        return executor;
    }

    /// <summary>Decodes one candidate until the stop token id 2294, starting with the verification of
    /// <paramref name="draftTokenIds"/>.</summary>
    private static Responses DecodeWithDraft(LlmExecutor executor, Tokenizer.Tokenizer tokenizer, int[] draftTokenIds, int maxOutputTokens = int.MaxValue,
        IConstraint? constraint = null, SpeculativeDecodingConfig? speculativeDecodingConfig = null) =>
        Tasks.Decode(executor, tokenizer, Detector(1, [2294]), 1, new RandomState(), maxOutputTokens,
            decodeConfig: new DecodeConfig { DraftTokenIds = draftTokenIds, Constraint = constraint },
            speculativeDecodingConfig: speculativeDecodingConfig ?? new SpeculativeDecodingConfig());

    public static TheoryData<int[]> Drafts() => new()
    {
        // Accepted, then the token after it.
        new[] { 224, 24, 8 },
        // Rejected at the first or a later token, then the correction.
        new[] { 7 },
        new[] { 224, 24, 9, 66 },
        // The whole response, without and with the stop token.
        new[] { 224, 24, 8, 66, 246, 18, 2295 },
        new[] { 224, 24, 8, 66, 246, 18, 2295, 2294 },
    };

    [Theory]
    [MemberData(nameof(Drafts))]
    public void DecodeVerifiesTheDraftFirst(int[] draft)
    {
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens());
        var responses = DecodeWithDraft(executor, _tokenizer, draft);
        Assert.Equal(draft, Assert.Single(executor.VerifiedDrafts));
        // The same response and context as without a draft.
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal("How's it going?", Assert.Single(responses.Texts));
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], Assert.Single(responses.TokenIds));
        Assert.Equal(8 + 8, executor.CurrentStep);
    }

    [Fact]
    public void DecodeKeepsTheStopTokenOfAVerifiedDraftPending()
    {
        // The model continues after the stop token.
        var executor = CreatePrefilledDraftExecutor([[224], [24], [2294], [8], [66]]);
        var responses = DecodeWithDraft(executor, _tokenizer, [224, 24, 2294, 8]);
        Assert.Equal([224, 24], Assert.Single(responses.TokenIds));
        // As after single-token steps, the stop token is the pending token.
        Assert.Equal(8 + 3, executor.CurrentStep);
    }

    [Fact]
    public void DecodeStreamsTheVerifiedTokensAsOneStep()
    {
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens());
        var streamedTokenIds = new List<int[]>();
        Decode(executor, Detector(1, [2294]), callback: responses =>
        {
            Assert.Single(responses.TokenIds);
            streamedTokenIds.Add(responses.TokenIds[0]);
        }, decodeConfig: new DecodeConfig { DraftTokenIds = [224, 24, 8] });
        // The verified tokens arrive in one response, except the last one: the detokenizer releases every token one
        // token later.
        Assert.Equal([[224, 24, 8], [66], [246], [18], [2295]], streamedTokenIds);
    }

    public static TheoryData<string, bool, bool, int, int[], int, StatusCode> DraftFailureCases() => new()
    {
        { "Unsupported", false, false, 1, [224, 24, 8], int.MaxValue, StatusCode.FailedPrecondition },
        // A budget of 1 token cuts the whole draft, and 3 tokens its last token.
        { "UnsupportedWithoutRoomForTheDraft", false, false, 1, [224, 24, 8], 1, StatusCode.FailedPrecondition },
        { "ExternalSampling", true, true, 1, [224, 24, 8], int.MaxValue, StatusCode.FailedPrecondition },
        { "MultipleOutputCandidates", true, false, 2, [224, 24, 8], int.MaxValue, StatusCode.FailedPrecondition },
        { "NegativeTokenId", true, false, 1, [224, -1], int.MaxValue, StatusCode.InvalidArgument },
        { "TokenIdOutsideOfTheVocabulary", true, false, 1, [224, 2560], int.MaxValue, StatusCode.InvalidArgument },
        { "InvalidTokenIdWithoutRoomForIt", true, false, 1, [224, 24, -1], 3, StatusCode.InvalidArgument },
    };

    [Theory]
    [MemberData(nameof(DraftFailureCases))]
    public void DecodeFailsIfTheDraftCantBeVerified(string name, bool supportsDraftVerification, bool externalSampling, int numOutputCandidates,
        int[] draft, int maxOutputTokens, StatusCode expectedCode)
    {
        _ = name;
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens(), supportsDraftVerification);
        // The check doesn't use the sampler.
        var unusedSampler = TopPSampler.Create(k: 1, p: 0.0f, temperature: 1.0f, numOutputCandidates, sequenceSize: 1);
        var sampler = externalSampling ? unusedSampler : null;
        var e = Assert.ThrowsAny<LiteRtLmException>(() => Tasks.Decode(executor, _tokenizer, Detector(numOutputCandidates, [2294]),
            numOutputCandidates, _randomState, maxOutputTokens, decodeConfig: new DecodeConfig { DraftTokenIds = draft }, sampler: sampler));
        Assert.Equal(expectedCode, e.Code);
        Assert.Empty(executor.VerifiedDrafts);
        Assert.Equal(8, executor.CurrentStep);
    }

    public static TheoryData<string, int, int, int[], int[], TaskState> DraftBudgetCases() => new()
    {
        // A draft of 3 tokens that the model accepts emits 4 tokens.
        { "AllOutputTokens", 4, 1024, [224, 24, 8], [224, 24, 8, 66], TaskState.Done },
        { "FewerOutputTokens", 3, 1024, [224, 24], [224, 24, 8], TaskState.Done },
        { "AllContext", int.MaxValue, 8 + 4, [224, 24, 8], [224, 24, 8, 66], TaskState.MaxNumTokensReached },
        { "LessContext", int.MaxValue, 8 + 3, [224, 24], [224, 24, 8], TaskState.MaxNumTokensReached },
    };

    [Theory]
    [MemberData(nameof(DraftBudgetCases))]
    public void DecodeVerifiesTheDraftTokensThatFitIntoTheBudgets(string name, int maxOutputTokens, int maxNumTokens, int[] expectedVerifiedDraft,
        int[] expectedTokenIds, TaskState expectedState)
    {
        _ = name;
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens(), supportsDraftVerification: true, maxNumTokens);
        var responses = DecodeWithDraft(executor, _tokenizer, [224, 24, 8], maxOutputTokens);
        Assert.Equal(expectedVerifiedDraft, Assert.Single(executor.VerifiedDrafts));
        Assert.Equal(expectedState, responses.TaskState);
        Assert.Equal(expectedTokenIds, Assert.Single(responses.TokenIds));
    }

    [Fact]
    public void DecodeDecodesIfNoDraftTokenFitsIntoTheBudget()
    {
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens());
        var responses = DecodeWithDraft(executor, _tokenizer, [224, 24, 8], maxOutputTokens: 1);
        Assert.Empty(executor.VerifiedDrafts);
        Assert.Equal([224], Assert.Single(responses.TokenIds));
    }

    [Theory]
    [InlineData("DraftAndConstraint", true, true)]
    [InlineData("DraftOnly", true, false)]
    [InlineData("ConstraintOnly", false, true)]
    public void DecodeKeepsMtpOnAfterAVerifiedDraftUnderAConstraint(string name, bool withDraft, bool withConstraint)
    {
        _ = name;
        // The constraint forces the response, so its state must follow the verified tokens. The executor's decoder
        // carries it into the MTP rounds that follow.
        var constraint = new FakeConstraint([224, 24, 8, 66, 246, 18, 2295, 2294], vocabularySize: 2560);
        var executor = CreatePrefilledDraftExecutor(HowsItGoingDecodeTokens());
        var responses = DecodeWithDraft(executor, _tokenizer, withDraft ? [224, 24, 8] : [], int.MaxValue, withConstraint ? constraint : null,
            new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.On });
        Assert.Equal("How's it going?", Assert.Single(responses.Texts));
        Assert.Equal(SpeculativeDecodingMode.On, executor.LastDecodeSpeculativeDecodingConfig.Mode);
    }

    // ---- Limits ----

    [Fact]
    public void DecodeReachMaxNumTokens()
    {
        // Set the max number of tokens to 11.
        _executor.GetMutableExecutorSettings().MaxNumTokens = 11;
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]));
        Assert.Equal(TaskState.MaxNumTokensReached, taskResponses.TaskState);
        // The response is truncated at the max number of tokens.
        Assert.Equal("How's", Assert.Single(taskResponses.Texts));
    }

    [Fact]
    public void DecodeWithMaxOutputTokens()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]), maxOutputTokens: 3);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // The response is truncated at max_output_tokens.
        Assert.Equal("How's", Assert.Single(taskResponses.Texts));
    }

    private static int[][] MultipleCandidatesDecodeTokens() =>
    [
        // "How's it going?", "Hello World", "How's it going?"
        [224, 90, 224], [24, 547, 24], [8, 58, 8], [66, 735, 66], [246, 210, 246], [18, 466, 18], [2295, 2294, 2295], [2294, 0, 2294],
    ];

    [Fact]
    public void DecodeWithMultipleOutputCandidates()
    {
        const int numOutputCandidates = 3;
        // Rebuild the executor with multiple output candidates with the same prefill and decode tokens.
        _executor = new FakeLlmExecutor(2560, [HelloWorldTokenIds], MultipleCandidatesDecodeTokens(), numOutputCandidates);
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(numOutputCandidates, [2294]), numOutputCandidates);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["How's it going?", "Hello World", "How's it going?"], taskResponses.Texts);
    }

    [Fact]
    public void DecodeWithoutPrefillFailed()
    {
        Throws<LiteRtLmException>(StatusCode.FailedPrecondition, () => Decode(_executor, Detector(1, [2294])));
    }

    // ---- Decoding constraints ----

    private static FakeLlmExecutor.DecodeLogitsOptions PenaltyLogitsOptions => new()
    {
        MatchValue = 10.0f, MismatchValue = -10.0f, EndTokenId = 2294, MismatchEndTokenValue = 0.0f,
    };

    [Fact]
    public void DecodeWithRepetitionPenaltyConfig()
    {
        // Simply pass the BOS token as the prefill tokens. The decode tokens are set up with repeating tokens " go" (246).
        int[][] prefillTokens = [[2]];
        int[][] decodeTokens = [[224], [24], [8], [66], [246], [246], [246], [2294]];
        var stopTokenDetector = Detector(1, [2294]);

        // 1. Original decoding without repetition penalty config. The output should contain the repeating tokens.
        {
            var executor = new FakeLlmExecutor(_tokenizer.VocabSize, prefillTokens, decodeTokens);
            executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
            Prefill(executor, [2]);
            var responses = Decode(executor, stopTokenDetector, decodeConfig: new DecodeConfig { RepetitionPenaltyConfig = RepetitionPenaltyConfig.Default });
            Assert.Equal("How's it go go go", Assert.Single(responses.Texts));
        }

        // 2. Decoding with repetition penalty config. The repeating tokens should be penalized and not appear in the
        // output.
        {
            var executor = new FakeLlmExecutor(_tokenizer.VocabSize, prefillTokens, decodeTokens);
            executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
            Prefill(executor, [2]);
            // Create a config with penalties strong enough to suppress the repetition.
            var config = new RepetitionPenaltyConfig(repetitionPenalty: 2.0f, presencePenalty: 5.0f, frequencyPenalty: 1.0f, windowSize: 5);
            var responses = Decode(executor, stopTokenDetector, decodeConfig: new DecodeConfig { RepetitionPenaltyConfig = config });
            Assert.Equal("How's it go", Assert.Single(responses.Texts));
        }
    }

    [Fact]
    public void DecodeWithNoRepeatNgramConfig()
    {
        // Simply pass the BOS token as the prefill tokens. The decode tokens are set up with repeating sequences: " go"
        // (246), " go" (246), " go" (246).
        int[][] prefillTokens = [[2]];
        int[][] decodeTokens = [[224], [24], [8], [66], [246], [246], [246], [2294]];
        var stopTokenDetector = Detector(1, [2294]);

        // 1. Original decoding without no repeat ngram config. The output should contain the repeating tokens.
        {
            var executor = new FakeLlmExecutor(_tokenizer.VocabSize, prefillTokens, decodeTokens);
            executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
            Prefill(executor, [2]);
            var responses = Decode(executor, stopTokenDetector);
            Assert.Equal("How's it go go go", Assert.Single(responses.Texts));
        }

        // 2. Decoding with no repeat ngram config (ngram size = 2, i.e. the third "go" should be banned).
        {
            var executor = new FakeLlmExecutor(_tokenizer.VocabSize, prefillTokens, decodeTokens);
            executor.SetDecodeLogitsOptions(PenaltyLogitsOptions);
            Prefill(executor, [2]);
            // Create a config that bans the repetition of bigrams.
            var config = new NoRepeatNgramConfig(noRepeatNgramSize: 2, windowSize: 5);
            var responses = Decode(executor, stopTokenDetector, decodeConfig: new DecodeConfig { NoRepeatNgramConfig = config });
            Assert.Equal("How's it go go", Assert.Single(responses.Texts));
        }
    }

    [Fact]
    public void DecodeWithSuppressTokensConfig()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]), decodeConfig: new DecodeConfig { SuppressTokensConfig = new SuppressTokensConfig([18, 2295]) });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // The response is " How's it go" since "going?" is suppressed.
        Assert.Equal("How's it go", Assert.Single(taskResponses.Texts));
        Assert.Equal([224, 24, 8, 66, 246], Assert.Single(taskResponses.TokenIds));
    }

    /// <summary>The executor of the constrained decoding cases: after a prefill of BOS, it decodes " How's it
    /// going?!".</summary>
    private FakeLlmExecutor PrefilledConstrainedExecutor()
    {
        // Vocab size needs to at least be larger than the largest token id 2295.
        var executor = new FakeLlmExecutor(2560, [[2]], [[224], [24], [8], [66], [246], [18], [2295], [2294], [0]]);
        // Run prefill with <bos> token.
        Prefill(executor, [2]);
        return executor;
    }

    [Fact]
    public void DecodeWithConstrainedDecoding()
    {
        // Fake constraint that expects " How's it".
        var constraint = new FakeConstraint([224, 24, 8, 66, 0], vocabularySize: 2560);
        var executor = PrefilledConstrainedExecutor();
        var taskResponses = Decode(executor, Detector(1, [0]), decodeConfig: new DecodeConfig { Constraint = constraint });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal("How's it", Assert.Single(taskResponses.Texts));
    }

    // ---- Streaming ----

    [Fact]
    public void DecodeStreaming()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskStatus = Decode(_executor, Detector(1, [2294]), callback: callback);
        callback(taskStatus);
        Assert.Equal(TaskState.Done, taskStatus.TaskState);
        // The response is " How's it going?" since "!" is the stop token which is not included in the response.
        Assert.Equal("How's it going?", result.Responses[0]);
        Assert.True(result.Done);
        Assert.Null(result.Status);
    }

    [Fact]
    public void DecodeStreamingReachMaxNumTokens()
    {
        // Set the max number of tokens to 11.
        _executor.GetMutableExecutorSettings().MaxNumTokens = 11;
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskStatus = Decode(_executor, Detector(1, [2294]), callback: callback);
        callback(taskStatus);
        Assert.Equal(TaskState.MaxNumTokensReached, taskStatus.TaskState);
        // The response is truncated at the max number of tokens.
        Assert.Equal("How's", result.Responses[0]);
        Assert.True(result.Done);
    }

    [Fact]
    public void DecodeStreamingWithMaxOutputTokens()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskStatus = Decode(_executor, Detector(1, [2294]), callback: callback, maxOutputTokens: 3);
        callback(taskStatus);
        Assert.Equal(TaskState.Done, taskStatus.TaskState);
        // The response is truncated at max_output_tokens.
        Assert.Equal("How's", result.Responses[0]);
        Assert.True(result.Done);
        Assert.Null(result.Status);
    }

    [Fact]
    public void DecodeStreamingWithConstrainedDecoding()
    {
        // Fake constraint that expects " How's it".
        var constraint = new FakeConstraint([224, 24, 8, 66, 0], vocabularySize: 2560);
        var executor = PrefilledConstrainedExecutor();
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskStatus = Decode(executor, Detector(1, [0]), callback: callback, decodeConfig: new DecodeConfig { Constraint = constraint });
        callback(taskStatus);
        Assert.Equal(TaskState.Done, taskStatus.TaskState);
        Assert.Equal("How's it", result.Responses[0]);
        Assert.True(result.Done);
    }

    // ---- Byte pair encoding ----

    /// <summary>Port of the test's <c>BytePairEncodingTokenizer</c> mock: TokenIdsToText returns the text expected for
    /// each id sequence, once (EXPECT_CALL(...).WillOnce); any other call fails.</summary>
    private sealed class BytePairEncodingTokenizer : Tokenizer.Tokenizer
    {
        private readonly Dictionary<string, Queue<string>> _expectedTokenIdsToText = [];

        public void ExpectTokenIdsToText(int[] tokenIds, string text)
        {
            string key = string.Join(",", tokenIds);
            if (!_expectedTokenIdsToText.TryGetValue(key, out var queue)) _expectedTokenIdsToText[key] = queue = new Queue<string>();
            queue.Enqueue(text);
        }

        public void VerifyAndClearExpectations() =>
            Assert.All(_expectedTokenIdsToText, kv => Assert.True(kv.Value.Count == 0, $"TokenIdsToText({kv.Key}) was not called."));

        public override TokenizerType TokenizerType => TokenizerType.Unspecified;
        public override int[] TextToTokenIds(string text) => throw new InvalidOperationException("Unexpected call to TextToTokenIds.");
        public override int TokenToId(string token) => throw new InvalidOperationException("Unexpected call to TokenToId.");

        public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
        {
            string key = string.Join(",", tokenIds.ToArray());
            Assert.False(skipSpecialTokens);
            if (!_expectedTokenIdsToText.TryGetValue(key, out var queue) || queue.Count == 0)
                throw new InvalidOperationException($"Unexpected call to TokenIdsToText({key}).");
            return queue.Dequeue();
        }

        public override IReadOnlyList<string> GetTokens() => [];
        public override int VocabSize => 0;
    }

    [Fact]
    public void DecodeBytePairEncodingTokens()
    {
        var tokenizer = new BytePairEncodingTokenizer();
        // Pretend the first and second tokens are incomplete.
        tokenizer.ExpectTokenIdsToText([224], "");
        tokenizer.ExpectTokenIdsToText([224, 24], "");
        tokenizer.ExpectTokenIdsToText([224, 24, 8], " How's");
        tokenizer.ExpectTokenIdsToText([224, 24, 8, 66], " How's ");
        tokenizer.ExpectTokenIdsToText([224, 24, 8, 66, 246], " How's it");
        tokenizer.ExpectTokenIdsToText([224, 24, 8, 66, 246, 18], " How's it ");
        tokenizer.ExpectTokenIdsToText([224, 24, 8, 66, 246, 18, 2295], " How's it going?");

        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]), tokenizer: tokenizer);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // The response is " How's it going?" since "!" is the stop token which is not included in the response.
        Assert.Equal(" How's it going?", Assert.Single(taskResponses.Texts));
        tokenizer.VerifyAndClearExpectations();
    }

    [Fact]
    public void DecodeStopTokenIsPartialBytePairEncodingTokens()
    {
        // No need to call the tokenizer as the stop token is encoded as a partial byte pair encoding token
        // (EXPECT_CALL(...).Times(0)).
        var tokenizer = new BytePairEncodingTokenizer();
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [224, 24]), tokenizer: tokenizer);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // Empty response as the stop token is encoded as a partial byte pair encoding token.
        Assert.Equal("", Assert.Single(taskResponses.Texts));
    }

    private List<string> DecodeByteTokens(int[][] decodeTokens)
    {
        const int vocabSize = 262144;
        var executor = new FakeLlmExecutor(vocabSize, [[2]], decodeTokens);
        // Run prefill first.
        Prefill(executor, [2]);
        var stepResults = new List<string>();
        Decode(executor, Detector(1, [0]), tokenizer: _gemma3Tokenizer, callback: responses =>
        {
            if (responses.TaskState == TaskState.Processing) stepResults.Add(Assert.Single(responses.Texts));
        });
        return stepResults;
    }

    [Fact]
    public void DecodeConsecutiveByteTokens()
    {
        // <0xC2> (432), <0xB0> (414) -> "°"
        var stepResults = DecodeByteTokens([[432], [414], [0]]);
        // 432 -> buffered, output ""
        // 414 -> flushed "°"
        Assert.Equal(["°"], stepResults);
    }

    [Fact]
    public void DecodeConsecutiveByteTokensWithNonByteTokens()
    {
        // <0x6B> (345), <0x6D> (347), <0xC2> (432), <0xB2> (416) -> km²
        var stepResults = DecodeByteTokens([[345], [347], [432], [416], [0]]);
        // 345 -> "k", 347 -> "m", 432 -> "", 416 -> "²"
        Assert.Equal(["k", "m", "²"], stepResults);
    }

    [Fact]
    public void DecodeFullwidthCurrencyByteTokens()
    {
        // <0xEF> (477), <0xBF> (429), <0xA1> (399) -> "￡" (U+FFE1)
        // <0xEF> (477), <0xBF> (429), <0xA6> (404) -> "￦" (U+FFE6)
        var stepResults = DecodeByteTokens([[477], [429], [399], [477], [429], [404], [0]]);
        Assert.Equal(["￡", "￦"], stepResults);
    }

    [Fact]
    public void DecodeConsecutiveByteTokensWithPartialBpeIgnored()
    {
        // <0x6B> (345), <0x6D> (347), <0xC2> (432), <0xB2> (416) -> "km²". Ignore 416 as it is after the stop token 0.
        var stepResults = DecodeByteTokens([[345], [347], [432], [0], [416]]);
        // 345 -> "k", 347 -> "m", 432 -> "\xef\xbf\xbd" (replacement character because it is incomplete)
        Assert.Equal(["k", "m", "\uFFFD"], stepResults);
    }

    // ---- TasksCustomSamplingTest (the cases without an external sampler) ----

    /// <summary>TasksCustomSamplingTest::CreateFakeLlmExecutor: a vocabulary of 2560 and 2 candidates by default.</summary>
    private static FakeLlmExecutor CreateFakeLlmExecutor(int[][]? prefillTokens = null, int[][]? decodeTokens = null, int vocabSize = 2560,
        int batchSize = 2) =>
        new(vocabSize, prefillTokens ?? [], decodeTokens ?? [], batchSize);

    /// <summary>TasksCustomSamplingTest::ApplyScore: prefills BOS, then scores the targets from [batch, 1] decoded ids
    /// (zeros).</summary>
    private Responses ApplyScore(int[][] prefillTokens, int[][] decodeTokens, int vocabSize, int batchSize, string[] targetTexts,
        bool storeTokenLengths = false)
    {
        var decodedIds = new int[batchSize];
        var executor = CreateFakeLlmExecutor(prefillTokens, decodeTokens, vocabSize, batchSize);
        // Run prefill with <bos> token.
        Prefill(executor, [2]);
        return Tasks.Score(executor, _tokenizer, targetTexts, temperature: 1.0f, decodedIds, storeTokenLengths);
    }

    [Fact]
    public void CustomSamplingPrefillSucceed()
    {
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        // "Hello World!" prepended with the bos token id (2).
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds]);
        Assert.Equal(TaskState.Done, Prefill(executor, tokenIds).TaskState);
    }

    [Fact]
    public void CustomSamplingPrefillTooLong()
    {
        var executor = CreateFakeLlmExecutor([HelloWorldTokenIds]);
        // Set the max number of tokens to 3.
        executor.GetMutableExecutorSettings().MaxNumTokens = 3;
        int[] tokenIds = [2, .. _tokenizer.TextToTokenIds("Hello World!")];
        Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted, () => Prefill(executor, tokenIds));
    }

    [Fact]
    public void ScoreExceedsContextLimitReturnsTaggedError()
    {
        // 1. Target alone exceeds max_num_tokens.
        {
            var executor = CreateFakeLlmExecutor([[2]], [], 2560, 1);
            executor.GetMutableExecutorSettings().MaxNumTokens = 3;
            Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted,
                () => Tasks.Score(executor, _tokenizer, ["Hello World!"], 1.0f, [0], storeTokenLengths: false));
        }

        // 2. Target fits in an empty context, but current_step + target_tokens exceeds max_num_tokens.
        {
            var targetIds = _tokenizer.TextToTokenIds("Hello World!");
            var executor = CreateFakeLlmExecutor([[2]], [], 2560, 1);
            executor.GetMutableExecutorSettings().MaxNumTokens = targetIds.Length + 4;
            executor.SetCurrentStep(5);
            Throws<ContextLimitReachedException>(StatusCode.ResourceExhausted,
                () => Tasks.Score(executor, _tokenizer, ["Hello World!"], 1.0f, [0], storeTokenLengths: false));
        }
    }

    [Fact]
    public void ScoreCustomSamplingSingleBatchWithoutTokenLengths()
    {
        var responses = ApplyScore([[2]], [[90], [547], [58], [735], [210], [466], [2294], [0]], 2560, 1, ["Hello World!"], storeTokenLengths: false);
        // Expect a single output candidate. The fake executor returns the decode tokens deterministically: the log
        // probability of the target text "Hello World!" is 0.0f because the decode tokens are the same as the target text.
        Assert.Equal(0.0f, Assert.Single(responses.Scores));
        Assert.Empty(responses.TokenLengths);
        var tokenScores = Assert.Single(responses.TokenScores);
        Assert.Equal(7, tokenScores.Length);
        Assert.All(tokenScores, s => Assert.Equal(0.0f, s));
    }

    [Fact]
    public void ScoreCustomSamplingSingleBatchWithTokenLengths()
    {
        var responses = ApplyScore([[2]], [[90], [547], [58], [735], [210], [466], [2294], [0]], 2560, 1, ["Hello World!"], storeTokenLengths: true);
        Assert.Equal(0.0f, Assert.Single(responses.Scores));
        Assert.Equal(7, Assert.Single(responses.TokenLengths));
        var tokenScores = Assert.Single(responses.TokenScores);
        Assert.Equal(7, tokenScores.Length);
        Assert.All(tokenScores, s => Assert.Equal(0.0f, s));
    }

    private static int[][] TwoTargetsDecodeTokens() =>
        [[224, 90], [24, 547], [8, 58], [66, 735], [246, 210], [18, 466], [2295, 2294], [2294, 0], [0, 0]];

    [Fact]
    public void ScoreCustomSamplingMultiBatchWithoutTokenLengths()
    {
        var responses = ApplyScore([[2]], TwoTargetsDecodeTokens(), 2560, 2, ["How's it going?", "Hello World!"], storeTokenLengths: false);
        Assert.Equal(TaskState.Done, responses.TaskState);
        // The log probabilities of "How's it going?" and "Hello World!" are 0.0f because the decode tokens are the same as
        // the target texts.
        Assert.Equal([0.0f, 0.0f], responses.Scores);
        Assert.Empty(responses.TokenLengths);
        Assert.Equal(2, responses.TokenScores.Count);
        Assert.Equal(7, responses.TokenScores[0].Length);
        Assert.All(responses.TokenScores[0], s => Assert.Equal(0.0f, s));
        Assert.Equal(7, responses.TokenScores[1].Length);
        Assert.All(responses.TokenScores[1], s => Assert.Equal(0.0f, s));
    }

    [Fact]
    public void ScoreSingleTokenTargetsInOneDecodeStep()
    {
        var howIds = _tokenizer.TextToTokenIds("How");
        var itIds = _tokenizer.TextToTokenIds("it");
        Assert.Single(howIds);
        Assert.Single(itIds);
        // The fake executor allows a single decode step, which puts all of the probability on "How".
        var responses = ApplyScore([[2]], [[howIds[0]]], 2560, 1, ["How", "it"], storeTokenLengths: true);
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal([0.0f, float.NegativeInfinity], responses.Scores);
        Assert.Equal([1, 1], responses.TokenLengths);
        Assert.Equal([[0.0f], [float.NegativeInfinity]], responses.TokenScores);
    }

    [Fact]
    public void ScoreCustomSamplingMultiBatchWithTokenLengths()
    {
        var responses = ApplyScore([[2]], TwoTargetsDecodeTokens(), 2560, 2, ["How's it going?", "Hello World!"], storeTokenLengths: true);
        Assert.Equal(TaskState.Done, responses.TaskState);
        Assert.Equal([0.0f, 0.0f], responses.Scores);
        Assert.Equal([7, 7], responses.TokenLengths);
        Assert.Equal(2, responses.TokenScores.Count);
        Assert.Equal(7, responses.TokenScores[0].Length);
        Assert.All(responses.TokenScores[0], s => Assert.Equal(0.0f, s));
        Assert.Equal(7, responses.TokenScores[1].Length);
        Assert.All(responses.TokenScores[1], s => Assert.Equal(0.0f, s));
        Assert.Equal(2, responses.TokenIds.Count);
        Assert.Equal([224, 24, 8, 66, 246, 18, 2295], responses.TokenIds[0]);
        Assert.Equal([90, 547, 58, 735, 210, 466, 2294], responses.TokenIds[1]);
    }

    // ---- TasksCallbackTest ----

    [Fact]
    public void DecodeStreaming_SuccessfulCompletion()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskResponses = Decode(_executor, Detector(1, [2294]), callback: callback);
        callback(taskResponses);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal("How's it going?", result.Responses[0]);
        Assert.True(result.Done);
        Assert.Null(result.Status);
    }

    [Fact]
    public void DecodeStreaming_ErrorCompletion()
    {
        // Set the max number of tokens to 11 to trigger an error.
        _executor.GetMutableExecutorSettings().MaxNumTokens = 11;
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(1);
        var callback = result.Callback;
        var taskResponses = Decode(_executor, Detector(1, [2294]), callback: callback);
        callback(taskResponses);
        Assert.Equal(TaskState.MaxNumTokensReached, taskResponses.TaskState);
        Assert.Equal("How's", result.Responses[0]);
        Assert.True(result.Done);
    }

    [Fact]
    public void DecodeStreaming_SuccessfulCompletion_WithMultipleCandidates()
    {
        const int numOutputCandidates = 3;
        // Rebuild the executor with multiple output candidates with the same prefill and decode tokens.
        _executor = new FakeLlmExecutor(2560, [HelloWorldTokenIds], MultipleCandidatesDecodeTokens(), numOutputCandidates);
        Prefill(_executor, HelloWorldTokenIds);
        var result = new StreamingResult(numOutputCandidates);
        var callback = result.Callback;
        var taskResponses = Decode(_executor, Detector(numOutputCandidates, [2294]), numOutputCandidates, callback: callback);
        callback(taskResponses);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["How's it going?", "Hello World", "How's it going?"], result.Responses);
        Assert.True(result.Done);
        Assert.Null(result.Status);
    }

    // ---- Thinking token budget ----

    [Fact]
    public void DecodeWithThinkingTokenBudget()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var stepTexts = new List<string>();
        var taskResponses = Decode(_executor, Detector(1, [2294]), callback: responses =>
        {
            if (responses.TaskState == TaskState.Processing) stepTexts.Add(Assert.Single(responses.Texts));
        }, decodeConfig: new DecodeConfig { ThinkingTokenBudget = 3, ThinkingEndTokenIds = [2294] });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["How", "'", "s"], stepTexts);
    }

    [Fact]
    public void DecodeWithThinkingTokenBudgetNotReached()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]), decodeConfig: new DecodeConfig { ThinkingTokenBudget = 10, ThinkingEndTokenIds = [8] });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal("How's it going?", Assert.Single(taskResponses.Texts));
    }

    [Fact]
    public void DecodeWithThinkingTokenBudgetUnlimited()
    {
        Prefill(_executor, HelloWorldTokenIds);
        var taskResponses = Decode(_executor, Detector(1, [2294]), decodeConfig: new DecodeConfig { ThinkingTokenBudget = -1, ThinkingEndTokenIds = [8] });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal("How's it going?", Assert.Single(taskResponses.Texts));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(-1)]
    public void DecodeWithThinkingTokenBudgetAndUserConstraint(int thinkingTokenBudget)
    {
        // DecodeWithThinkingTokenBudgetAndUserConstraint (budget 3) and DecodeWithThinkingTokenBudgetUnlimitedAndUserConstraint
        // (budget -1).
        var userConstraint = new FakeConstraint([224, 24, 8, 66, 0], vocabularySize: 2560);
        var executor = new FakeLlmExecutor(2560, [[2]], [[10], [11], [12], [2294], [224], [24], [8], [66], [0]]);
        Prefill(executor, [2]);
        var responses = Decode(executor, Detector(1, [0]),
            decodeConfig: new DecodeConfig { Constraint = userConstraint, ThinkingTokenBudget = thinkingTokenBudget, ThinkingEndTokenIds = [2294] });
        Assert.Equal(TaskState.Done, responses.TaskState);
    }

    [Fact]
    public void DecodeWithThinkingTokenBudgetAndStartTokens()
    {
        // Delimiter tokens: 90, 547 (" He", "ll")
        // Thinking tokens: 224, 24, 8 (" How", "'", "s")
        // What would be next if no budget: 66 (" it")
        // Forced end token: 2294
        var executor = new FakeLlmExecutor(2560, [[2]], [[90], [547], [224], [24], [8], [66], [2294]]);
        Prefill(executor, [2]);
        var stepTexts = new List<string>();
        var taskResponses = Decode(executor, Detector(1, [2294]), callback: responses =>
        {
            if (responses.TaskState == TaskState.Processing) stepTexts.Add(Assert.Single(responses.Texts));
        }, decodeConfig: new DecodeConfig { ThinkingTokenBudget = 3, ThinkingEndTokenIds = [2294], ThinkingStartTokenIds = [90, 547] });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // " He" (90) - start token 1, "ll" (547) - start token 2, " How" (224) - think 1, "'" (24) - think 2, "s" (8) -
        // think 3: 5 tokens before budget hit and forced stop.
        Assert.Equal(["He", "ll", " How", "'", "s"], stepTexts);
    }

    /// <summary>A fake executor that cancels the decode during its decode step.</summary>
    private sealed class CancelDuringDecodeExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeTokens, CancellationTokenSource cancelled)
        : FakeLlmExecutor(vocabSize, prefillTokens, decodeTokens)
    {
        public override int[][] Decode(ExecutorDecodeParams decodeParams)
        {
            var tokens = base.Decode(decodeParams);
            cancelled.Cancel();
            return tokens;
        }
    }

    [Fact]
    public void DecodeCancelledDuringStepDoesNotInvokeStreamingCallback()
    {
        using var cancelled = new CancellationTokenSource();
        var executor = new CancelDuringDecodeExecutor(_tokenizer.VocabSize, [HelloWorldTokenIds], [[224], [2294]], cancelled);
        Prefill(executor, HelloWorldTokenIds);
        int streamingCallbacks = 0;
        Throws<LiteRtLmException>(StatusCode.Cancelled,
            () => Decode(executor, Detector(1, [2294]), callback: _ => ++streamingCallbacks, cancelled: cancelled.Token));
        Assert.Equal(0, streamingCallbacks);
    }

    // ---- TasksCustomSamplingTest (the cases with an external sampler) ----

    /// <summary>A TopPSampler with k = 1 and p = 0.5 over two candidates (the sampler of most cases).</summary>
    private static TopPSampler CustomSampler(float temperature = 1.0f) =>
        TopPSampler.Create(k: 1, p: 0.5f, temperature, batchSize: 2, sequenceSize: 1);

    /// <summary>Tasks::Decode with an external sampler and its decoded ids.</summary>
    private Responses DecodeWithSampler(LlmExecutor executor, StopTokenDetector detector, Sampler sampler, int[] decodedIds,
        Action<Responses>? callback = null, CancellationToken cancelled = default, int maxOutputTokens = int.MaxValue,
        DecodeConfig? decodeConfig = null, Tokenizer.Tokenizer? tokenizer = null, int numOutputCandidates = 2) =>
        Tasks.Decode(executor, tokenizer ?? _tokenizer, detector, numOutputCandidates, _randomState, maxOutputTokens, callback, cancelled,
            decodeConfig, sampler: sampler, decodedIds: decodedIds);

    // " How's it going?!" and " Hello World!" followed by the stop token id (0).
    private static int[][] TwoCandidatesDecodeTokens() =>
        [[224, 90], [24, 547], [8, 58], [66, 735], [246, 210], [18, 466], [2295, 2294], [2294, 0], [0, 0]];

    [Fact]
    public void DecodeCustomSampling()
    {
        var sampler = CustomSampler();
        var decodedIds = new int[2];
        var stopTokenDetector = Detector(2, [0]);
        // The prefill tokens, then the expected prefill tokens after stop tokens are found in decoding with CustomSampling:
        // the last sampled tokens at the stop condition.
        var executor = CreateFakeLlmExecutor([[2], [0, 0]], TwoCandidatesDecodeTokens());
        // Run Prefill with <bos> token.
        Prefill(executor, [2]);

        var taskResponses = DecodeWithSampler(executor, stopTokenDetector, sampler, decodedIds);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(2, taskResponses.Texts.Count);
        // First candidate: " How's it going?!".
        Assert.Equal("How's it going?!", taskResponses.Texts[0]);
        // Second candidate: " Hello World!".
        Assert.Equal("Hello World!", taskResponses.Texts[1]);
        // The scores are all equal to 0.0f (log(1.0f)).
        Assert.Equal([0.0f, 0.0f], taskResponses.Scores);

        // Each of the 9 decode steps drew one uniform per candidate from the session's random state.
        var expectedRng = new RandomState().Sampling;
        var uniforms = new float[2];
        for (int step = 0; step < 9; ++step) SamplerParamsUtil.DrawUniforms(expectedRng, uniforms);
        Assert.Equal(expectedRng.Next(), _randomState.Sampling.Next());
    }

    /// <summary>A fake executor that records the random state of each prefill.</summary>
    private sealed class PrefillRandomStateFakeLlmExecutor(int vocabSize, int[][] prefillTokensSet, int[][] decodeTokensSet, int batchSize)
        : FakeLlmExecutor(vocabSize, prefillTokensSet, decodeTokensSet, batchSize)
    {
        public List<RandomState?> PrefillRandomStates { get; } = [];

        public override void Prefill(ExecutorInputs inputs, ExecutorPrefillParams prefillParams)
        {
            PrefillRandomStates.Add(prefillParams.RandomState);
            base.Prefill(inputs, prefillParams);
        }
    }

    [Fact]
    public void PrefillLastSampledTokensLendsSessionRandomState()
    {
        var sampler = CustomSampler();
        var stopTokenDetector = Detector(2, [0]);

        Responses RunDecode(int[] expectedPendingTokens, bool cancel)
        {
            stopTokenDetector.ResetBatch(2);
            var executor = new PrefillRandomStateFakeLlmExecutor(2560, [[2], expectedPendingTokens], [[224, 90], [0, 0]], 2);
            Prefill(executor, [2]);
            var decodedIds = cancel ? new[] { 224, 90 } : new int[2];
            using var cancelled = new CancellationTokenSource();
            if (cancel) cancelled.Cancel();
            try
            {
                return DecodeWithSampler(executor, stopTokenDetector, sampler, decodedIds, cancelled: cancelled.Token);
            }
            finally
            {
                Assert.Equal(2, executor.PrefillRandomStates.Count);
                Assert.All(executor.PrefillRandomStates, r => Assert.Same(_randomState, r));
            }
        }

        // Normal completion and cancellation both re-pend the last sampled tokens via PrefillLastSampledTokens, lending
        // the session's random state.
        RunDecode([0, 0], cancel: false);
        Throws<LiteRtLmException>(StatusCode.Cancelled, () => RunDecode([224, 90], cancel: true));
    }

    [Fact]
    public void DecodeCustomSamplingWithConstrainedDecoding()
    {
        var sampler = CustomSampler();
        // Fake constraint that expects " How's it".
        var constraint = new FakeConstraint([224, 24, 8, 66, 0], vocabularySize: 2560);
        // " How's it going?!" for both two batches because the constraint is applied.
        var executor = CreateFakeLlmExecutor([[2], [0, 0]],
            [[224, 224], [24, 24], [8, 8], [66, 66], [246, 246], [18, 18], [2295, 2295], [2294, 2294], [0, 0]]);
        // Run prefill with <bos> token.
        Prefill(executor, [2]);
        // Populate with the last pre-filled token.
        int[] decodedIds = [224, 224];
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), sampler, decodedIds,
            decodeConfig: new DecodeConfig { Constraint = constraint });
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // Both candidates: " How's it".
        Assert.Equal(["How's it", "How's it"], taskResponses.Texts);
    }

    [Fact]
    public void DecodeCustomSamplingWithPartialBytePairEncodingTokens()
    {
        var sampler = CustomSampler(temperature: 0.0f);
        // <432, 416> --> "km²", <432, 414> --> "°".
        var executor = CreateFakeLlmExecutor([[2], [0, 0]], [[345, 345], [347, 432], [432, 414], [416, 0], [0, 0]]);
        // Run prefill first.
        Prefill(executor, [2]);
        int[] decodedIds = [345, 345];
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), sampler, decodedIds, tokenizer: _gemma3Tokenizer);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["km²", "k°"], taskResponses.Texts);
    }

    // " How's" / " Hello", then the stop because of the max num tokens or max output tokens.
    private static int[][] TruncatedDecodeTokens() =>
        [[224, 90], [24, 547], [8, 58], [66, 735], [246, 210], [18, 466], [2295, 2294], [2294, 0], [0, 0]];

    [Fact]
    public void DecodeCustomSamplingReachMaxNumTokens()
    {
        var executor = CreateFakeLlmExecutor([[2], [8, 58]], TruncatedDecodeTokens());
        // Set the max number of tokens to 4.
        executor.GetMutableExecutorSettings().MaxNumTokens = 4;
        Prefill(executor, [2]);
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), new int[2]);
        Assert.Equal(TaskState.MaxNumTokensReached, taskResponses.TaskState);
        // Both candidates truncated at the max number of tokens: " How's" and " Hello".
        Assert.Equal(["How's", "Hello"], taskResponses.Texts);
    }

    [Fact]
    public void DecodeCustomSamplingWithMaxOutputTokens()
    {
        var executor = CreateFakeLlmExecutor([[2], [8, 58]], TruncatedDecodeTokens());
        Prefill(executor, [2]);
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), new int[2], maxOutputTokens: 3);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        // Both candidates truncated at the max output tokens: " How's" and " Hello".
        Assert.Equal(["How's", "Hello"], taskResponses.Texts);
    }

    [Fact]
    public void DecodeCustomSamplingStreaming()
    {
        var stopTokenDetector = Detector(2, [0], [2295, 2294]);
        var result = new StreamingResult(2);
        // The last sampled tokens at the stop condition are prefilled again.
        var executor = CreateFakeLlmExecutor([[2], [2294, 0]], TwoCandidatesDecodeTokens());
        Prefill(executor, [2]);
        var callback = result.Callback;
        var taskResponses = DecodeWithSampler(executor, stopTokenDetector, CustomSampler(), new int[2], callback);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        callback(taskResponses);
        // First candidate: " How's it going" - ("?!") are stop tokens that are not included in the output.
        Assert.Equal("How's it going", result.Responses[0]);
        // Second candidate: " Hello World!".
        Assert.Equal("Hello World!", result.Responses[1]);
    }

    [Fact]
    public void DecodeCustomSamplingStreamingReachMaxNumTokens()
    {
        var executor = CreateFakeLlmExecutor([[2], [8, 58]], TruncatedDecodeTokens());
        // Set the max number of tokens to 4.
        executor.GetMutableExecutorSettings().MaxNumTokens = 4;
        Prefill(executor, [2]);
        var result = new StreamingResult(2);
        var callback = result.Callback;
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), new int[2], callback);
        callback(taskResponses);
        Assert.Equal(TaskState.MaxNumTokensReached, taskResponses.TaskState);
        Assert.Equal(["How's", "Hello"], result.Responses);
    }

    [Fact]
    public void DecodeCustomSamplingStreamingWithMaxOutputTokens()
    {
        var executor = CreateFakeLlmExecutor([[2], [8, 58]], TruncatedDecodeTokens());
        Prefill(executor, [2]);
        var result = new StreamingResult(2);
        var callback = result.Callback;
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), new int[2], callback, maxOutputTokens: 3);
        callback(taskResponses);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["How's", "Hello"], result.Responses);
    }

    [Fact]
    public void DecodeComplexStopTokenDetector()
    {
        var stopTokenDetector = Detector(2,
            // This is only a partial stop token sequence matched for the first batch.
            [24, 8, 9],
            // This is a partial stop token sequence matched for the first batch, overlapping with the previous one.
            [224, 24, 9],
            // This is a full stop token sequence matched for the first batch.
            [0],
            // This will be a full match for the second batch.
            [90, 547, 58],
            // This will be a partial match for the second batch, overlapping with the previous stop token sequence.
            [90, 548]);
        var executor = CreateFakeLlmExecutor([[2], [0, 0]], TwoCandidatesDecodeTokens());
        Prefill(executor, [2]);
        var taskResponses = DecodeWithSampler(executor, stopTokenDetector, CustomSampler(), new int[2]);
        Assert.Equal(2, taskResponses.Texts.Count);
        // First candidate: " How's it going?!".
        Assert.Equal("How's it going?!", taskResponses.Texts[0]);
        // Second candidate: "" since the stop token sequence is matched at the beginning of the second batch.
        Assert.Equal("", taskResponses.Texts[1]);
        // The first score is 0.0f (log(1.0f)); the second candidate doesn't have any tokens decoded, so its score is -inf.
        Assert.Equal([0.0f, float.NegativeInfinity], taskResponses.Scores);
    }

    /// <summary>A fake executor that cancels the decode during its first DecodeLogits call (upstream cancels during the
    /// decode delay of that call).</summary>
    private sealed class CancelDuringDecodeLogitsExecutor(int vocabSize, int[][] prefillTokens, int[][] decodeTokens, int batchSize,
        CancellationTokenSource cancelled) : FakeLlmExecutor(vocabSize, prefillTokens, decodeTokens, batchSize)
    {
        public override TensorBuffer DecodeLogits(ExecutorInputs inputs)
        {
            var logits = base.DecodeLogits(inputs);
            cancelled.Cancel();
            return logits;
        }
    }

    [Fact]
    public void DecodeCustomSamplingStreamingWithCancellation()
    {
        using var cancelled = new CancellationTokenSource();
        // The tokens sampled by the cancelled step are prefilled again.
        var executor = new CancelDuringDecodeLogitsExecutor(2560, [[2], [224, 90]], TwoCandidatesDecodeTokens(), 2, cancelled);
        Prefill(executor, [2]);
        var result = new StreamingResult(2);
        Throws<LiteRtLmException>(StatusCode.Cancelled,
            () => DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), new int[2], result.Callback, cancelled.Token));
        // The cancelled step streams nothing.
        Assert.Equal(["", ""], result.Responses);
    }

    [Fact]
    public void DecodeCustomSamplingStreamingWithConstrainedDecoding()
    {
        // Populate with the last pre-filled token.
        int[] decodedIds = [2, 2];
        var result = new StreamingResult(2);
        // Fake constraint that expects " Hello World".
        var constraint = new FakeConstraint([90, 547, 58, 735, 210, 466, 0], vocabularySize: 2560);
        // " Hello World!" for both batches because the constraint is set.
        var executor = CreateFakeLlmExecutor([[2], [0, 0]],
            [[90, 90], [547, 547], [58, 58], [735, 735], [210, 210], [466, 466], [2294, 2294], [0, 0], [0, 0]]);
        Prefill(executor, [2]);
        var callback = result.Callback;
        var taskResponses = DecodeWithSampler(executor, Detector(2, [0]), CustomSampler(), decodedIds, callback,
            decodeConfig: new DecodeConfig { Constraint = constraint });
        callback(taskResponses);
        Assert.Equal(TaskState.Done, taskResponses.TaskState);
        Assert.Equal(["Hello World", "Hello World"], result.Responses);
    }

    [Fact]
    public void DecodeStopTokenAndBPEDetector()
    {
        var tokenizer = new BytePairEncodingTokenizer();
        // batch 1: 224, 24, 8, 66
        tokenizer.ExpectTokenIdsToText([224], "");
        tokenizer.ExpectTokenIdsToText([224, 24], "");
        tokenizer.ExpectTokenIdsToText([224, 24, 8], "BPE");
        tokenizer.ExpectTokenIdsToText([90], "a");
        var stopTokenDetector = Detector(2,
            // Stop right after the BPE sequence.
            [66],
            // Partial stop token sequence, no 544 token - should output.
            [90, 544],
            // This will stop the decoding.
            [547, 58]);
        // The last sampled tokens at the stop condition are prefilled again.
        var executor = CreateFakeLlmExecutor([[2], [66, 735]], [[224, 90], [24, 547], [8, 58], [66, 735], [2294, 2294], [0, 0]]);
        Prefill(executor, [2]);
        var taskResponses = DecodeWithSampler(executor, stopTokenDetector, CustomSampler(), new int[2], tokenizer: tokenizer);
        Assert.Equal(["BPE", "a"], taskResponses.Texts);
        tokenizer.VerifyAndClearExpectations();
    }
}
