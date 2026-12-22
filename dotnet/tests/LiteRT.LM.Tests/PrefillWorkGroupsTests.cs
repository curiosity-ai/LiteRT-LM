// Port of the GetOptimizedPrefillWorkGroups tests of runtime/executor/litert_compiled_model_executor_utils_test.cc.
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class PrefillWorkGroupsTests
{
    [Fact]
    public void ExactMultiples()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_1024", 1024), ("prefill_1024", 1024) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 2048, null, false));
    }

    [Fact]
    public void MixedRunners()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_1024", 1024), ("prefill_512", 512) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 1536, null, false));
    }

    [Fact]
    public void RemainderWithSmallerRunner()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_1024", 1024), ("prefill_128", 76) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 1100, null, false));
    }

    [Fact]
    public void SingleRunner()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_1024", 1024) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 1024, null, false));
    }

    [Fact]
    public void LargerThanLargest()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        set[32] = "prefill_32";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_128", 88) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 600, null, false));
    }

    [Fact]
    public void SmallestRunnerOnly()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_128", 100) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 100, null, false));
    }

    [Fact]
    public void CautiousUpgradeTopLevel()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        set[32] = "prefill_32";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_512", 256) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 768, null, false));
    }

    [Fact]
    public void CpuGreedyChunking()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[1024] = "prefill_1024";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_128", 128), ("prefill_128", 128), ("prefill_128", 128), ("prefill_128", 128) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 512, null, true));
    }

    [Fact]
    public void CpuGreedyCascadesRemainder()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        set[32] = "prefill_32";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_128", 128), ("prefill_128", 128) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 768, null, true));
    }

    [Fact]
    public void DeepCascadeUpgrade()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[128] = "prefill_128";
        set[32] = "prefill_32";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_128", 80) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 592, null, false));
    }

    [Fact]
    public void FallbackOverride()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[384] = "prefill_384";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_384", 256) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 768, null, false));
    }

    [Fact]
    public void NoUpgradeAfterFallback()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[384] = "prefill_384";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_512", 512), ("prefill_128", 128) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 640, null, false));
    }

    [Fact]
    public void MultipleFullChunksThenUpgrade()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[100] = "prefill_100";
        set[30] = "prefill_30";
        set[10] = "prefill_10";
        Assert.Equal(new (string, int)[] { ("prefill_100", 100), ("prefill_100", 100), ("prefill_100", 80) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 280, null, false));
    }

    [Fact]
    public void DenseTierCascadeTrap()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[600] = "prefill_600";
        set[500] = "prefill_500";
        Assert.Equal(new (string, int)[] { ("prefill_600", 599) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 599, null, false));
    }

    [Fact]
    public void MaxPrefillSequenceLengthAdapts()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[256] = "prefill_256";
        set[128] = "prefill_128";
        Assert.Equal(new (string, int)[] { ("prefill_256", 200) }, ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 200, 256, false));
    }

    [Fact]
    public void MaxPrefillSequenceLengthExceededError()
    {
        var set = ExecutorUtils.NewPrefillSignatureMap();
        set[512] = "prefill_512";
        set[256] = "prefill_256";
        set[128] = "prefill_128";
        Assert.Throws<ContextLimitReachedException>(() => ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 300, 256, false));
        Assert.Throws<ContextLimitReachedException>(() => ExecutorUtils.GetOptimizedPrefillWorkGroups(set, 32, 64, false));
    }
}
