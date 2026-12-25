// Ports of runtime/executor/llm_executor_io_types_test.cc's ExecutorPrefillParams / ExecutorDecodeParams cases (the
// BenchmarkInfo cases are in BenchmarkInfoTests), and the prefill progress the CPU executor records per prefill chunk
// (LlmLiteRtCompiledModelExecutorStatic / Dynamic::Prefill's RecordProgress) and the resource manager's use of the
// prefill step (resource_manager.cc's LlmExecutorWithContextHandler::Prefill).
// Port notes: upstream's std::atomic_bool* cancel flag is a CancellationToken? and its std::atomic<uint64_t>* progress
// counter a StrongBox<ulong>; "the same pointer" becomes "the same object".
using System.Runtime.CompilerServices;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class ExecutorIoTypesTests
{
    [Fact]
    public void ExecutorPrefillParamsPrint()
    {
        using var cancel = new CancellationTokenSource();
        cancel.Cancel();
        var p = new ExecutorPrefillParams(currentStep: 10, waitForCompletion: true, cancelFlag: cancel.Token, maxPrefillSequenceLength: 128);
        Assert.Equal("ExecutorPrefillParams: {\n  CurrentStep: 10\n  WaitForCompletion: true\n  CancelFlag: true (atomic)\n" +
                     "  MaxPrefillSequenceLength: 128\n}", p.ToString());
        // With a null cancel flag.
        p.CancelFlag = null;
        p.MaxPrefillSequenceLength = null;
        Assert.Equal("ExecutorPrefillParams: {\n  CurrentStep: 10\n  WaitForCompletion: true\n  CancelFlag: nullptr\n" +
                     "  MaxPrefillSequenceLength: nullopt\n}", p.ToString());
    }

    [Fact]
    public void ExecutorPrefillParamsGetSet()
    {
        using var cancel = new CancellationTokenSource();
        cancel.Cancel();
        var p = new ExecutorPrefillParams(currentStep: 10, waitForCompletion: true, cancelFlag: cancel.Token);
        Assert.Equal(10, p.CurrentStep);
        p.CurrentStep = 20;
        Assert.Equal(20, p.CurrentStep);
        Assert.True(p.WaitForCompletion);
        p.WaitForCompletion = false;
        Assert.False(p.WaitForCompletion);
        Assert.Equal(cancel.Token, p.CancelFlag);
        using var newCancel = new CancellationTokenSource();
        p.CancelFlag = newCancel.Token;
        Assert.Equal(newCancel.Token, p.CancelFlag);
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => p.GetMaxPrefillSequenceLength()).Code);
        p.MaxPrefillSequenceLength = 100;
        Assert.Equal(100, p.GetMaxPrefillSequenceLength());
        // The defaults.
        var d = new ExecutorPrefillParams();
        Assert.Equal(-1, d.CurrentStep);
        Assert.False(d.WaitForCompletion);
        Assert.Null(d.CancelFlag);
        Assert.Null(d.MaxPrefillSequenceLength);
        Assert.Null(d.RandomState);
    }

    [Fact]
    public void ExecutorPrefillParamsGetSetRandomState()
    {
        var p = new ExecutorPrefillParams();
        Assert.Null(p.RandomState);
        var randomState = RandomState.FromSeed(1);
        p.RandomState = randomState;
        Assert.Same(randomState, p.RandomState);
    }

    [Fact]
    public void ExecutorPrefillParamsProgressCounter()
    {
        var p = new ExecutorPrefillParams();
        Assert.Null(p.ProgressCounter);
        // No-op when unset.
        p.RecordProgress();
        var counter = new StrongBox<ulong>(0);
        p.ProgressCounter = counter;
        Assert.Same(counter, p.ProgressCounter);
        p.RecordProgress();
        Assert.Equal(1UL, counter.Value);
        // Copying preserves the counter.
        var copy = p.Copy();
        copy.RecordProgress();
        Assert.Equal(2UL, counter.Value);
    }

    [Fact]
    public void ExecutorDecodeParamsGetSetRandomState()
    {
        var p = new ExecutorDecodeParams();
        Assert.Null(p.RandomState);
        var randomState = RandomState.FromSeed(1);
        p.RandomState = randomState;
        Assert.Same(randomState, p.RandomState);
    }

    private sealed class FakeConstraint(int[] tokenIds, int vocabularySize) : IConstraint
    {
        public int VocabularySize => vocabularySize;
        public object Start() => 0;
        public bool IsEnded(object state) => (int)state == tokenIds.Length;
        public object ComputeNext(object state, int token) => (int)state + 1;
        public LogitMask? ComputeMask(object state)
        {
            var words = new ulong[(vocabularySize + 63) / 64];
            if ((int)state < tokenIds.Length) words[tokenIds[(int)state] / 64] = 1UL << (tokenIds[(int)state] % 64);
            return new BitmapLogitMask(vocabularySize, words);
        }
    }

    [Fact]
    public void ExecutorDecodeParamsGetSetConstrainedDecoder()
    {
        var p = new ExecutorDecodeParams();
        Assert.Null(p.ConstrainedDecoder);
        var decoder = new ConstrainedDecoder(new FakeConstraint([1, 2, 3], vocabularySize: 10), 1);
        p.ConstrainedDecoder = decoder;
        Assert.Same(decoder, p.ConstrainedDecoder);
        p.ConstrainedDecoder = null;
        Assert.Null(p.ConstrainedDecoder);
    }

    [Fact]
    public void ExecutorDecodeParamsSpeculativeDecodingConfig()
    {
        var p = new ExecutorDecodeParams();
        Assert.Equal(new SpeculativeDecodingConfig(), p.SpeculativeDecodingConfig);
        Assert.Null(p.SpeculativeDecodingConfig.Mode);
        foreach (var mode in new[] { SpeculativeDecodingMode.On, SpeculativeDecodingMode.Off, SpeculativeDecodingMode.Adaptive })
        {
            p.SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Mode = mode };
            Assert.Equal(mode, p.SpeculativeDecodingConfig.Mode);
        }
        p.SpeculativeDecodingConfig = new SpeculativeDecodingConfig();
        Assert.Null(p.SpeculativeDecodingConfig.Mode);
    }

    [Fact]
    public void ExecutorDecodeParamsPrintsSpeculativeDecodingConfig()
    {
        var p = new ExecutorDecodeParams();
        Assert.Contains("SpeculativeDecodingConfig: SpeculativeDecodingConfig{mode: Not set, lenience: Not set}", p.ToString());
        p.SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.Adaptive };
        Assert.Contains("SpeculativeDecodingConfig: SpeculativeDecodingConfig{mode: ADAPTIVE, lenience: Not set}", p.ToString());
        Assert.Equal("ExecutorDecodeParams: {\n  ConstrainedDecoder: not set\n  SpeculativeDecodingConfig: " +
                     "SpeculativeDecodingConfig{mode: ADAPTIVE, lenience: Not set}\n}", p.ToString());
    }

    [Fact]
    public void ExecutorDecodeParamsSpeculativeLenience()
    {
        var p = new ExecutorDecodeParams();
        Assert.Null(p.SpeculativeDecodingConfig.Lenience);
        p.SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Lenience = 0.5f };
        Assert.Equal(0.5f, p.SpeculativeDecodingConfig.Lenience);
        Assert.Contains("lenience: 0.5}", p.ToString());
    }

    /// <summary>The static executor records progress after each prefill work group: test_lm has prefill_16 / prefill_64,
    /// so 20 tokens run as two work groups (and the last token stays pending).</summary>
    [Fact]
    public void StaticExecutorRecordsProgressPerWorkGroup()
    {
        using var e = ExecutorTests.CreateExecutor(TestData.Runtime("test_lm.litertlm"));
        var counter = new StrongBox<ulong>(0);
        e.Prefill(new ExecutorInputs([.. Enumerable.Range(2, 20)]), new ExecutorPrefillParams { ProgressCounter = counter });
        Assert.True(counter.Value >= 1);
        ulong first = counter.Value;
        e.Prefill(new ExecutorInputs([5]), new ExecutorPrefillParams { ProgressCounter = counter });
        Assert.Equal(first + 1, counter.Value);
    }
}
