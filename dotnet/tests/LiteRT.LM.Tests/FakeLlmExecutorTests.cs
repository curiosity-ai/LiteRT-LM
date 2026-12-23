// Port of runtime/executor/fake_llm_executor_test.cc.
using System.Diagnostics;
using LiteRT;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using Xunit;

namespace LiteRT.LM.Tests;

public class FakeLlmExecutorTests
{
    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    [Fact]
    public void ExecutorSettings()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(3, [[1, 2, 3]], [[3, 2], [0, 0]]);
        Assert.Equal(1024, fakeLlmExecutor.Settings.MaxNumTokens);

        // Set the max num tokens to 100.
        fakeLlmExecutor.GetMutableExecutorSettings().MaxNumTokens = 100;
        Assert.Equal(100, fakeLlmExecutor.Settings.MaxNumTokens);
    }

    [Fact]
    public void UpdateExecutorSettings()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(3, [[1, 2, 3]], [[3, 2], [0, 0]]);
        var newSettings = new LlmExecutorSettings { MaxNumTokens = 200 };
        // The default implementation should return OK.
        fakeLlmExecutor.UpdateExecutorSettings(newSettings);
    }

    [Fact]
    public void Prefill()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(3, [[1, 2, 3]], [[3, 2], [0, 0]]);
        // Only the first two input tokens match the expected prefill tokens.
        int[] inputTokens = [1, 2, 0];
        var inputs = new ExecutorInputs(inputTokens);

        // Fail because the input tokens do not match the expected prefill tokens.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Prefill(inputs)));

        // Succeed because the input tokens match the expected prefill tokens.
        inputTokens[2] = 3;
        fakeLlmExecutor.Prefill(inputs);
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);
    }

    [Fact]
    public void PrefillWithAudio()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(3, [[1, 2, 3]], [[3, 2], [0, 0]], batchSize: 1, projectedAudioEmbedding: [1.0f, 2.0f, 3.0f, 4.0f]);
        using var projectedAudioEmbedding = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 4, 1])));
        projectedAudioEmbedding.Write<float>([1.0f, 2.0f, 3.0f, 0.0f]);
        var inputs = new ExecutorInputs([1, 2, 3], audioData: new ExecutorAudioData { ProjectedAudioEmbeddings = projectedAudioEmbedding });

        // Fail because the input audio embedding does not match the expected the audio embedding set.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Prefill(inputs)));

        // Succeed because the input audio embedding matches the expected audio embedding set.
        projectedAudioEmbedding.AsSpan<float>()[3] = 4.0f;
        fakeLlmExecutor.Prefill(inputs);
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);
    }

    [Fact]
    public void DecodeWithoutPrefillFailed()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(4, [[1, 2, 3]], [[3], [0]]);
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => fakeLlmExecutor.Decode()));
    }

    [Fact]
    public void DecodeToIds()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(4, [[1, 2, 3]], [[3], [0]]);
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);

        // Call Decode for the 1st time. The output tokens should be the 1st decode tokens: 3.
        var outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(4, fakeLlmExecutor.CurrentStep);
        Assert.Equal(3, outputTokens[0][0]);

        // Call Decode for the 2nd time. The output tokens should be the 2nd decode tokens: 0.
        outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(5, fakeLlmExecutor.CurrentStep);
        Assert.Equal(0, outputTokens[0][0]);

        // Call Decode for the 3nd time. Should fail.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Decode()));
    }

    [Fact]
    public void DecodeToLogits()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(4, [[1, 2, 3]], [[3], [0]]);
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);
        var inputs = new ExecutorInputs([3]);

        using var outputLogits = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, 4])));
        // Call Decode for the 1st time. The output logits should have values: [-inf, -inf, -inf, inf].
        fakeLlmExecutor.Decode(inputs, outputLogits);
        Assert.Equal(4, fakeLlmExecutor.CurrentStep);
        var logits = outputLogits.ToArray<float>();
        Assert.True(logits[0] <= 0.0f);
        Assert.True(logits[1] <= 0.0f);
        Assert.True(logits[2] <= 0.0f);
        Assert.True(logits[3] >= 0.0f);

        // Call Decode for the 2nd time. The output logits should have values: [inf, -inf, -inf, -inf].
        fakeLlmExecutor.Decode(inputs, outputLogits);
        Assert.Equal(5, fakeLlmExecutor.CurrentStep);
        logits = outputLogits.ToArray<float>();
        Assert.True(logits[0] >= 0.0f);
        Assert.True(logits[1] <= 0.0f);
        Assert.True(logits[2] <= 0.0f);
        Assert.True(logits[3] <= 0.0f);

        // Call Decode for the 3nd time. Should fail.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Decode(inputs, outputLogits)));
    }

    [Fact]
    public void DecodeLogits()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(4, [[1, 2, 3]], [[3], [0]]);
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);
        var inputs = new ExecutorInputs([3]);

        // Call Decode for the 1st time. The output logits should have values: [-inf, -inf, -inf, inf].
        var outputLogits = fakeLlmExecutor.DecodeLogits(inputs);
        Assert.Equal(4, fakeLlmExecutor.CurrentStep);
        var logits = outputLogits.ToArray<float>();
        Assert.True(logits[0] <= 0.0f);
        Assert.True(logits[1] <= 0.0f);
        Assert.True(logits[2] <= 0.0f);
        Assert.True(logits[3] >= 0.0f);

        // Call Decode for the 2nd time. The output logits should have values: [inf, -inf, -inf, -inf].
        outputLogits = fakeLlmExecutor.DecodeLogits(inputs);
        Assert.Equal(5, fakeLlmExecutor.CurrentStep);
        logits = outputLogits.ToArray<float>();
        Assert.True(logits[0] >= 0.0f);
        Assert.True(logits[1] <= 0.0f);
        Assert.True(logits[2] <= 0.0f);
        Assert.True(logits[3] <= 0.0f);

        // Call Decode for the 3nd time. Should fail.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Decode(inputs, outputLogits)));
    }

    [Fact]
    public void DecodeDelay()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(4, [[1, 2, 3]], [[3], [0]]);
        var delay = TimeSpan.FromMilliseconds(100);
        fakeLlmExecutor.SetDecodeDelay(delay);
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));

        long start = Stopwatch.GetTimestamp();
        fakeLlmExecutor.Decode();
        Assert.True(Stopwatch.GetElapsedTime(start) >= delay);
    }

    [Fact]
    public void MultiplePrefillTriggers()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(10, [[1, 2, 3], [4, 5]], [[6], [7], [8], [9]]);

        // Trigger the first prefill/decode sequence.
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);
        var outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(4, fakeLlmExecutor.CurrentStep);
        Assert.Equal(6, outputTokens[0][0]);
        outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(5, fakeLlmExecutor.CurrentStep);
        Assert.Equal(7, outputTokens[0][0]);

        // Trigger the second prefill/decode sequence.
        fakeLlmExecutor.Prefill(new ExecutorInputs([4, 5]));
        Assert.Equal(7, fakeLlmExecutor.CurrentStep);
        outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(8, fakeLlmExecutor.CurrentStep);
        Assert.Equal(8, outputTokens[0][0]);
        outputTokens = fakeLlmExecutor.Decode();
        Assert.Equal(9, fakeLlmExecutor.CurrentStep);
        Assert.Equal(9, outputTokens[0][0]);

        // Call Prefill for the 3rd time. Should fail.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Prefill(new ExecutorInputs([6]))));
    }

    [Fact]
    public void DecodeWithConstraint()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(10, [[1, 2, 3]], [[4], [0], [4], [0]]);
        // Fake constraint that expects "4, 0".
        var constraint = new FakeConstraint([4, 0], vocabularySize: 10);
        fakeLlmExecutor.Prefill(new ExecutorInputs([1, 2, 3]));
        Assert.Equal(3, fakeLlmExecutor.CurrentStep);

        var decodeParams = new ExecutorDecodeParams { ConstrainedDecoder = new ConstrainedDecoder(constraint, batchSize: 1) };
        // Call Decode for the 1st time. The output tokens should be the 1st decode tokens: 4. (first constraint token)
        var outputTokens = fakeLlmExecutor.Decode(decodeParams);
        Assert.Equal(4, fakeLlmExecutor.CurrentStep);
        Assert.Equal(4, outputTokens[0][0]);

        // Call Decode for the 2nd time. The output tokens should be the 2nd decode tokens: 0. (second constraint token)
        outputTokens = fakeLlmExecutor.Decode(decodeParams);
        Assert.Equal(5, fakeLlmExecutor.CurrentStep);
        Assert.Equal(0, outputTokens[0][0]);

        // Call Decode for the 3rd time. The output tokens should be the 3rd decode tokens: 4. (first constraint token
        // again)
        outputTokens = fakeLlmExecutor.Decode(decodeParams);
        Assert.Equal(6, fakeLlmExecutor.CurrentStep);
        Assert.Equal(4, outputTokens[0][0]);

        // Call Decode for the 2nd time. The output tokens should be the 2nd decode tokens: 0. (second constraint token
        // again)
        outputTokens = fakeLlmExecutor.Decode(decodeParams);
        Assert.Equal(7, fakeLlmExecutor.CurrentStep);
        Assert.Equal(0, outputTokens[0][0]);

        // Call Decode for the 5nd time. Should fail.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => fakeLlmExecutor.Decode(decodeParams)));
    }

    /// <summary>A fake executor that can verify drafts and predicts the tokens 4, 5, 6 and 7, after a prefill of 1, 2,
    /// 3.</summary>
    private static FakeLlmExecutor CreatePrefilledDraftExecutor()
    {
        var executor = new FakeLlmExecutor(10, [[1, 2, 3]], [[4], [5], [6], [7]]);
        executor.SetLlmExecutorProperties(new LlmExecutorProperties { SupportsDraftVerification = true });
        executor.Prefill(new ExecutorInputs([1, 2, 3]));
        return executor;
    }

    [Fact]
    public void DoesntVerifyDraftsByDefault()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(10, [[1, 2, 3]], [[4]]);
        Assert.Equal(new LlmExecutorProperties { SupportsDraftVerification = false }, fakeLlmExecutor.GetLlmExecutorProperties());
        Assert.Equal(StatusCode.FailedPrecondition, Code(() => fakeLlmExecutor.VerifyDraft([4], new ExecutorDecodeParams())));
        Assert.Empty(fakeLlmExecutor.VerifiedDrafts);
    }

    [Fact]
    public void GetLlmExecutorPropertiesReflectsDraftVerificationSupport()
    {
        var fakeLlmExecutor = new FakeLlmExecutor(10, [[1, 2, 3]], [[4]]);
        fakeLlmExecutor.SetLlmExecutorProperties(new LlmExecutorProperties { SupportsDraftVerification = true });
        Assert.Equal(new LlmExecutorProperties { SupportsDraftVerification = true }, fakeLlmExecutor.GetLlmExecutorProperties());
    }

    [Fact]
    public void VerifyDraftAcceptsThePredictedTokens()
    {
        var executor = CreatePrefilledDraftExecutor();
        var result = executor.VerifyDraft([4, 5], new ExecutorDecodeParams());
        Assert.Equal([4, 5, 6], result.Tokens);
        Assert.Equal(2, result.NumAccepted);
        Assert.Equal(6, executor.CurrentStep);
        // Decoding continues after the new tokens.
        Assert.Equal([7], Assert.Single(executor.Decode()));
        Assert.Equal([4, 5], Assert.Single(executor.VerifiedDrafts));
    }

    [Fact]
    public void VerifyDraftReturnsTheCorrection()
    {
        var executor = CreatePrefilledDraftExecutor();
        var result = executor.VerifyDraft([4, 9, 6], new ExecutorDecodeParams());
        Assert.Equal([4, 5], result.Tokens);
        Assert.Equal(1, result.NumAccepted);
        Assert.Equal(5, executor.CurrentStep);
    }

    [Fact]
    public void VerifyDraftStopsAtTheLastPredictedToken()
    {
        var executor = CreatePrefilledDraftExecutor();
        var result = executor.VerifyDraft([4, 5, 6, 7, 8], new ExecutorDecodeParams());
        Assert.Equal([4, 5, 6, 7], result.Tokens);
        Assert.Equal(4, result.NumAccepted);
        Assert.Equal(StatusCode.InvalidArgument, Code(() => executor.VerifyDraft([8], new ExecutorDecodeParams())));
    }

    [Fact]
    public void VerifyDraftAdvancesTheConstrainedDecoder()
    {
        var executor = CreatePrefilledDraftExecutor();
        var constraint = new FakeConstraint([4, 5, 6, 7], vocabularySize: 10);
        var constrainedDecoder = new ConstrainedDecoder(constraint, batchSize: 1);
        var decodeParams = new ExecutorDecodeParams { ConstrainedDecoder = constrainedDecoder };

        Assert.Equal([4], Assert.Single(executor.Decode(decodeParams)));
        var result = executor.VerifyDraft([5], decodeParams);
        Assert.Equal([5, 6], result.Tokens);
        Assert.Equal(1, result.NumAccepted);
        // The decoder's state excludes the pending token 6, as after a decode.
        Assert.Equal(2, ((FakeConstraint.FakeState)constrainedDecoder.GetState(0)).Index);
        Assert.Equal([7], Assert.Single(executor.Decode(decodeParams)));
    }
}
