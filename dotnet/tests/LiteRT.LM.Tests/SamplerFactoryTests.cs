// Port of runtime/components/sampler_factory_test.cc (the CPU and UpdateOrRecreateSampler cases).
//
// Not ported: the GPU cases, which install fake OpenCL / WebGPU / Metal sampler C APIs and check which of them
// CreateSampler tries for the environment's GPU backends, and sampler_factory_failed_dlopen_test.cc: the port has no GPU
// samplers. Port additions check what a GPU request does instead (the RET_CHECKs, then the CPU fallback).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SamplerFactoryTests
{
    private static LiteRtLmException ThrowsStatus(StatusCode code, Action action)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        return e;
    }

    [Fact]
    public void CreateSamplerForCpuWorksCorrectly()
    {
        var samplerParams = new SamplerParameters { K = 1, P = 0.0f, Temperature = 1.0f, Seed = 12345, Type = SamplerParameters.Types.Type.TopP };
        var sampler = SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, samplerParams);
        Assert.NotNull(sampler);
        // Make sure the factory creates the correct sampler.
        var topPSampler = Assert.IsType<TopPSampler>(sampler);
        Assert.False(topPSampler.ComputeExactLogProbs);
    }

    [Fact]
    public void CreateSamplerForCpuWithComputeExactLogProbs()
    {
        var samplerParams = new SamplerParameters
        {
            K = 1, P = 0.0f, Temperature = 1.0f, Seed = 12345, Type = SamplerParameters.Types.Type.TopP, ComputeExactLogProbs = true,
        };
        var topPSampler = Assert.IsType<TopPSampler>(SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, samplerParams));
        Assert.True(topPSampler.ComputeExactLogProbs);
    }

    [Fact]
    public void CreateSamplerForCpuSupportsGreedyAndTopK()
    {
        var greedyParams = new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy };
        Assert.IsType<TopPSampler>(SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, greedyParams));

        var topKParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopK, K = 10, Temperature = 0.8f };
        Assert.IsType<TopPSampler>(SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, topKParams));

        var invalidTopK = new SamplerParameters { Type = SamplerParameters.Types.Type.TopK, K = 0 };
        ThrowsStatus(StatusCode.InvalidArgument, () => SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, invalidTopK));
    }

    [Fact]
    public void CreateSamplerForCpuWithUnsupportedSamplerTypeFails()
    {
        var samplerParams = new SamplerParameters { K = 1, P = 0.0f, Temperature = 1.0f, Seed = 12345, Type = (SamplerParameters.Types.Type)99 };
        var e = ThrowsStatus(StatusCode.Unimplemented, () => SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, samplerParams));
        Assert.Contains("not implemented yet.", e.Message);
    }

    [Fact]
    public void CreateSamplerForCpuWithUnspecifiedSamplerTypeReturnsNullptr()
    {
        var samplerParams = new SamplerParameters
        {
            K = 1, P = 0.0f, Temperature = 1.0f, Seed = 12345, Type = SamplerParameters.Types.Type.Unspecified,
        };
        Assert.Null(SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, samplerParams));
    }

    private static SamplerParameters TopPParams(int k, float p, float temperature) =>
        new() { Type = SamplerParameters.Types.Type.TopP, K = k, P = p, Temperature = temperature, Seed = 0 };

    [Fact]
    public void UpdateOrRecreateSamplerCreatesMissingSampler()
    {
        Sampler? sampler = null;
        int maxTopK = 0;
        SamplerFactory.UpdateOrRecreateSampler(ref sampler, ref maxTopK, Backend.Cpu, batchSize: 1, TopPParams(1, 0.0f, 1.0f));
        Assert.IsType<TopPSampler>(sampler);
        Assert.Equal(1, maxTopK);
    }

    [Fact]
    public void UpdateOrRecreateSamplerRecreatesOnlyWhenTopKGrows()
    {
        Sampler? sampler = SamplerFactory.CreateSampler(Backend.Cpu, batchSize: 1, TopPParams(1, 0.0f, 1.0f));
        int maxTopK = 1;

        // A larger top-k recreates the sampler.
        var original = sampler;
        SamplerFactory.UpdateOrRecreateSampler(ref sampler, ref maxTopK, Backend.Cpu, batchSize: 1, TopPParams(40, 0.95f, 1.0f));
        Assert.NotSame(original, sampler);
        Assert.Equal(40, maxTopK);

        // A smaller or equal top-k reconfigures the sampler in place.
        var recreated = sampler;
        SamplerFactory.UpdateOrRecreateSampler(ref sampler, ref maxTopK, Backend.Cpu, batchSize: 1, TopPParams(10, 0.9f, 0.7f));
        Assert.Same(recreated, sampler);
        Assert.Equal(40, maxTopK);

        // Switching to GREEDY (even with k = 0) normalizes to k = 1 and updates in place without failing or shrinking
        // max_top_k.
        var greedy = new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy };
        SamplerFactory.UpdateOrRecreateSampler(ref sampler, ref maxTopK, Backend.Cpu, batchSize: 1, greedy);
        Assert.Same(recreated, sampler);
        Assert.Equal(40, maxTopK);
    }

    [Fact]
    public void UpdateOrRecreateSamplerFailsWithoutSampler()
    {
        Sampler? sampler = null;
        int maxTopK = 0;
        var unspecified = new SamplerParameters { K = 1 };
        ThrowsStatus(StatusCode.Internal,
            () => SamplerFactory.UpdateOrRecreateSampler(ref sampler, ref maxTopK, Backend.Cpu, batchSize: 1, unspecified));
        Assert.Equal(0, maxTopK);
    }

    [Fact]
    public void CreateSamplerForGpuNeedsAnEnvironmentAndTheVocabularySize()
    {
        // Port addition: CreateSampler's RET_CHECKs for the GPU backend.
        ThrowsStatus(StatusCode.Internal, () => SamplerFactory.CreateSampler(Backend.Gpu, batchSize: 1, TopPParams(1, 0.0f, 1.0f), env: null, vocabSize: 201));
        using var env = LiteRT.Environment.Create();
        ThrowsStatus(StatusCode.Internal, () => SamplerFactory.CreateSampler(Backend.Gpu, batchSize: 1, TopPParams(1, 0.0f, 1.0f), env));
    }

    [Fact]
    public void CreateSamplerForGpuFallsBackToCpu()
    {
        // Port addition: without a GPU sampler, a GPU request gets the CPU sampler (upstream's fallback when no GPU
        // sampler is available for the environment).
        using var env = LiteRT.Environment.Create();
        Assert.IsType<TopPSampler>(SamplerFactory.CreateSampler(Backend.Gpu, batchSize: 1, TopPParams(1, 0.0f, 1.0f), env, sequenceSize: 1,
            vocabSize: 201));
        Assert.Null(SamplerFactory.CreateSampler(Backend.Gpu, batchSize: 1, new SamplerParameters(), env, vocabSize: 201));
        ThrowsStatus(StatusCode.InvalidArgument, () => SamplerFactory.CreateSampler(Backend.Npu, batchSize: 1, TopPParams(1, 0.0f, 1.0f)));
    }
}
