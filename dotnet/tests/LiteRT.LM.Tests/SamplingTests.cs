// Ports of runtime/components/random_state_test.cc, sampling_uniforms_test.cc and sampler_params_util_test.cc.
// Reference values: std::minstd_rand0 (libstdc++'s default_random_engine), std::minstd_rand (libc++'s, which the
// port's sessions use) + uniform_real_distribution<double>(0, 1), and std::mt19937_64, recorded with a small C++
// program (g++ 13; minstd_rand is the same engine with the same 64-bit uint_fast32_t result type in libc++ on Linux).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public class SamplingTests
{
    [Theory]
    [InlineData(42, new[] { 0.524587095f, 0.263305545f, 0.196285829f, 0.512318134f, 0.257101625f, 0.815487623f }, 1933904666UL)]
    [InlineData(3, new[] { 0.394613355f, 0.375950396f, 0.656877577f, 0.0365941487f, 0.804078698f, 0.558249116f }, 1058486182UL)]
    [InlineData(0, new[] { 0.131537795f, 0.458650142f, 0.218959183f, 0.678864717f, 0.934692919f, 0.519416392f }, 1784484492UL)]
    [InlineData(-1, new[] { 0.394613355f, 0.375950396f, 0.656877577f, 0.0365941487f, 0.804078698f, 0.558249116f }, 1058486182UL)]
    [InlineData(123456789, new[] { 0.956317604f, 0.561695457f, 0.0661187321f, 0.109956793f, 0.633965731f, 0.449538946f }, 861798677UL)]
    public void DrawUniformsMatchesLibstdcxx(int seed, float[] expected, ulong next)
    {
        var rng = MinstdRand0.FromInt32(seed);
        var u = new float[6];
        SamplerParamsUtil.DrawUniforms(rng, u);
        Assert.Equal(expected, u);
        Assert.Equal(next, rng.Next());
    }

    [Theory]
    [InlineData(42, new[] { 0.571362853f, 0.447673649f, 0.966970444f, 0.716352284f, 0.227522969f, 0.536377013f }, 974199846UL)]
    [InlineData(3, new[] { 0.255097359f, 0.674833834f, 0.569069326f, 0.194025159f, 0.230537355f, 0.681169808f }, 1603502594UL)]
    [InlineData(0, new[] { 0.0850324482f, 0.891611278f, 0.18968977f, 0.398008376f, 0.743512452f, 0.560389936f }, 1250328747UL)]
    [InlineData(-1, new[] { 0.255097359f, 0.674833834f, 0.569069326f, 0.194025159f, 0.230537355f, 0.681169808f }, 1603502594UL)]
    [InlineData(7, new[] { 0.595227122f, 0.241278946f, 0.327828407f, 0.786058724f, 0.204587162f, 0.922729492f }, 162366641UL)]
    [InlineData(123456789, new[] { 0.132060856f, 0.303906262f, 0.135809585f, 0.600608945f, 0.847322524f, 0.137712106f }, 1076054807UL)]
    public void DrawUniformsMatchesLibcxxDefaultEngine(int seed, float[] expected, ulong next)
    {
        var rng = RandomState.FromSeed(seed).Sampling;
        var u = new float[6];
        SamplerParamsUtil.DrawUniforms(rng, u);
        Assert.Equal(expected, u);
        Assert.Equal(next, rng.Next());
    }

    [Fact]
    public void RandomStateFromSeed()
    {
        var s = RandomState.FromSeed(42);
        Assert.Equal(new MinstdRand(42).Next(), s.Sampling.Clone().Next());
        Assert.Equal(5961106551227631073UL, s.DrafterLenience.Next());
        Assert.Equal(16253889352391323056UL, s.DrafterLenience.Next());
        Assert.Equal(7960201250422429318UL, s.DrafterLenience.Next());
        for (int i = 0; i < 1000; i++) s.DrafterLenience.Next();
        Assert.Equal(8213031210331727183UL, s.DrafterLenience.Next());
        // Negative seeds are taken as unsigned 32-bit values for the lenience streams.
        var neg = RandomState.FromSeed(-1);
        Assert.Equal(15798575969826945043UL, neg.DraftVerifierLenience.Next());
        // Copies continue from the original and advance independently.
        var copy = s.Clone();
        Assert.Equal(copy.Sampling.Next(), s.Sampling.Next());
        Assert.Equal(copy.DrafterLenience.Next(), s.DrafterLenience.Next());
    }

    private static SamplerParameters ParamsWithK(int k) => new() { Type = SamplerParameters.Types.Type.TopP, K = k, P = 0.95f, Temperature = 1.0f };

    [Fact]
    public void DrawSamplingUniforms()
    {
        Assert.True(SamplerParamsUtil.SamplingDrawsUniforms(ParamsWithK(40)));
        Assert.False(SamplerParamsUtil.SamplingDrawsUniforms(ParamsWithK(1)));
        var greedyStaleK = new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy, K = 40 };
        Assert.False(SamplerParamsUtil.SamplingDrawsUniforms(greedyStaleK));

        var rng = new MinstdRand0(3);
        var u = new float[4];
        SamplerParamsUtil.DrawSamplingUniforms(ParamsWithK(40), rng, u);
        var expected = new float[4];
        SamplerParamsUtil.DrawUniforms(new MinstdRand0(3), expected);
        Assert.Equal(expected, u);

        var untouched = new MinstdRand0(3);
        var g = new float[] { 0.5f, 0.5f, 0.5f, 0.5f };
        SamplerParamsUtil.DrawSamplingUniforms(ParamsWithK(1), untouched, g);
        Assert.All(g, x => Assert.Equal(0.0f, x));
        Assert.Equal(new MinstdRand0(3).Next(), untouched.Next());
        SamplerParamsUtil.DrawSamplingUniforms(ParamsWithK(1), null, g);
        Assert.Equal(StatusCode.FailedPrecondition,
            Assert.Throws<LiteRtLmException>(() => SamplerParamsUtil.DrawSamplingUniforms(ParamsWithK(40), null, new float[4])).Code);
    }

    [Fact]
    public void ValidateUniforms()
    {
        SamplerParamsUtil.ValidateUniforms([0.0f, 0.5f, 0.99999994f], 3);
        Assert.Throws<LiteRtLmException>(() => SamplerParamsUtil.ValidateUniforms([0.5f], 2));
        foreach (float bad in new[] { -0.1f, 1.0f, 1.5f, float.NaN })
            Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => SamplerParamsUtil.ValidateUniforms([0.5f, bad], 2)).Code);
    }

    [Fact]
    public void NormalizeSamplerParams()
    {
        var g = SamplerParamsUtil.NormalizeSamplerParams(new SamplerParameters { Type = SamplerParameters.Types.Type.Greedy, K = 40, P = 0.9f });
        Assert.Equal(SamplerParameters.Types.Type.TopP, g.Type);
        Assert.Equal(1, g.K);
        Assert.Equal(0.0f, g.P);
        Assert.Equal(1.0f, g.Temperature);
        var k = SamplerParamsUtil.NormalizeSamplerParams(new SamplerParameters { Type = SamplerParameters.Types.Type.TopK, K = 5, P = 0.3f });
        Assert.Equal(SamplerParameters.Types.Type.TopP, k.Type);
        Assert.Equal(5, k.K);
        Assert.Equal(1.0f, k.P);
    }
}
