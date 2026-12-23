// Port of runtime/components/stop_token_detector_test.cc.
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public class StopTokenDetectorTests
{
    [Fact]
    public void AddStopSequence()
    {
        var detector = new StopTokenDetector(1);
        detector.AddStopTokenSequence([1, 2, 3]);

        // Adding an empty sequence should fail
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => detector.AddStopTokenSequence([])).Code);

        // Adding a repeated sequence should be a no-op.
        detector.AddStopTokenSequence([1, 2, 3]);
        Assert.Single(detector.StopSequences);

        detector.AddStopTokenSequence([9]);
        Assert.Equal(2, detector.StopSequences.Count);
    }

    [Fact]
    public void ProcessTokensSingleStopToken()
    {
        var detector = new StopTokenDetector(2); // Batch size 2
        detector.AddStopTokenSequence([5]);

        int[] tokensItem0 = [3, 4, 5, 6, 7];
        int[] tokensItem1 = [1, 0, 6, 5, 99];

        // Simulate processing token by token
        int i;
        for (i = 0; i < tokensItem0.Length; i++)
        {
            detector.ProcessTokens([tokensItem0[i], tokensItem1[i]]);
            if (detector.AllDone()) break;
        }
        // Stop token, 5, is found for all batch items at step 3.
        Assert.Equal(3, i);

        var stepsBeforeStopTokens = detector.GetStepsBeforeStopTokens();
        Assert.Equal(2, stepsBeforeStopTokens.Count);
        // Batch item 0: stop token found at step 2, the current step is 3 -> 3 - 2 + 1(# stop tokens).
        Assert.Equal(2, stepsBeforeStopTokens[0]);
        // Batch item 1: stop token found at step 3, the current step is 3 -> 3 - 3 + 1(# stop tokens).
        Assert.Equal(1, stepsBeforeStopTokens[1]);
    }

    [Fact]
    public void ProcessTokensMultipleStopTokens()
    {
        var detector = new StopTokenDetector(2); // Batch size 2
        detector.AddStopTokenSequence([5]);
        detector.AddStopTokenSequence([7, 8, 9]);

        int[] tokensItem0 = [3, 6, 7, 8, 9, 10, 11, 12];
        int[] tokensItem1 = [1, 0, 0, 0, 0, 6, 5, 99];

        // Simulate processing token by token
        int i;
        for (i = 0; i < tokensItem0.Length; i++)
        {
            detector.ProcessTokens([tokensItem0[i], tokensItem1[i]]);
            if (detector.AllDone()) break;
            if (i < 2) Assert.Equal(0, detector.MaxPartialStopTokenLength(0));
            else if (i < 4) Assert.Equal(i - 1, detector.MaxPartialStopTokenLength(0));
            else Assert.Equal(3, detector.MaxPartialStopTokenLength(0));
            Assert.Equal(0, detector.MaxPartialStopTokenLength(1));
        }
        // Stop tokens are found for all batch items at step 6.
        Assert.Equal(6, i);

        var stepsBeforeStopTokens = detector.GetStepsBeforeStopTokens();
        Assert.Equal(2, stepsBeforeStopTokens.Count);
        // Batch item 0: stop token found at step 4, the current step is 6 -> 6 - 4 + 3(# stop tokens).
        Assert.Equal(5, stepsBeforeStopTokens[0]);
        // Batch item 1: stop token found at step 6, the current step is 6 -> 6 - 6 + 1(# stop tokens).
        Assert.Equal(1, stepsBeforeStopTokens[1]);
    }

    [Fact]
    public void ResetBatch()
    {
        var detector = new StopTokenDetector(1);
        detector.AddStopTokenSequence([1]);
        int[] tokens1 = [0, 2, 3, 1, 5];
        int i;
        for (i = 0; i < tokens1.Length; i++)
        {
            detector.ProcessTokens([tokens1[i]]);
            if (detector.AllDone()) break;
        }
        Assert.Equal(3, i);
        detector.ResetBatch();
        // Batch is not done after reset.
        Assert.False(detector.AllDone());
        Assert.Equal(0, detector.GetStepsBeforeStopTokens()[0]);
    }
}
