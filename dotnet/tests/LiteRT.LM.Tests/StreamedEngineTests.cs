// Port of the streamed model loading cases of runtime/core/engine_advanced_impl_test.cc (EngineAdvancedImpl's
// CreateStreamingWeights: model assets created from a FileDataStream), with kMaxNumTokens = 16 (the non-Android value).
// Not ported: CreateEngine_StreamedModelLoading_EnableDebuggerDisabled (the AI Edge debugger is not ported, so
// EngineSettings has no EnableDebugger).
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public class StreamedEngineTests
{
    private const int MaxNumTokens = 16;

    private static LiteRT.LM.Engine.Engine CreateStreamed(FileDataStream stream, int maxNumTokens = MaxNumTokens, Backend? vision = null,
        Backend? audio = null, SpeculativeDecodingMode mode = SpeculativeDecodingMode.Off) =>
        LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelAssets = ModelAssets.Create(stream), Backend = Backend.Cpu, MaxNumTokens = maxNumTokens, VisionBackend = vision,
            AudioBackend = audio, SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Mode = mode },
        });

    private static Responses PrefillAndDecode(LiteRT.LM.Engine.Engine engine)
    {
        var session = engine.CreateSession(SessionConfig.CreateDefault());
        session.RunPrefill("Hello world!");
        return session.RunDecode();
    }

    [Fact]
    public void CreateEngine_StreamedModelLoading()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_lm.litertlm"));
        using var engine = CreateStreamed(stream);
        var responses = PrefillAndDecode(engine);
        Assert.Single(responses.Texts);
        Assert.NotEmpty(responses.Texts[0]);
        Assert.NotNull(responses.ExecutorStats);
        Assert.True(responses.ExecutorStats.PlainSteps >= 1);
    }

    /// <summary>On the CPU backend, the main model's external weights must be read into host memory rather than left as
    /// a weights stream, which only the GPU backends can consume.</summary>
    [Fact]
    public void CreateEngine_StreamedModelLoading_ExternalWeightsOnCpuMatchesFileBacked()
    {
        string modelPath = TestData.Runtime("test_lm_tflite_weights.litertlm");
        using var fileEngine = LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelAssets = ModelAssets.Create(modelPath), Backend = Backend.Cpu, MaxNumTokens = MaxNumTokens,
        });
        using var stream = FileDataStream.Create(modelPath);
        using var streamedEngine = CreateStreamed(stream);
        var fileResponses = PrefillAndDecode(fileEngine);
        var streamedResponses = PrefillAndDecode(streamedEngine);
        Assert.Single(streamedResponses.Texts);
        Assert.NotEmpty(streamedResponses.Texts[0]);
        Assert.Equal(fileResponses.Texts, streamedResponses.Texts);
    }

    /// <summary>On the CPU backend with speculative decoding, both the main model's and the MTP drafter's external
    /// weights are read into host memory and compiled from there, matching the file-backed engine.</summary>
    [Fact]
    public void CreateEngine_StreamedModelLoading_ExternalWeightsMtpOnCpuMatchesFile()
    {
        const int speculativeMaxNumTokens = 16;
        string modelPath = TestData.Runtime("test_lm_tflite_weights.litertlm");
        using var fileEngine = LiteRT.LM.Engine.Engine.Create(new EngineSettings
        {
            ModelPath = modelPath, Backend = Backend.Cpu, MaxNumTokens = speculativeMaxNumTokens,
            SpeculativeDecodingConfig = new SpeculativeDecodingConfig { Mode = SpeculativeDecodingMode.On },
        });
        using var stream = FileDataStream.Create(modelPath);
        using var streamedEngine = CreateStreamed(stream, speculativeMaxNumTokens, mode: SpeculativeDecodingMode.On);
        var fileResponses = PrefillAndDecode(fileEngine);
        var streamedResponses = PrefillAndDecode(streamedEngine);
        Assert.Single(streamedResponses.Texts);
        Assert.NotEmpty(streamedResponses.Texts[0]);
        Assert.Equal(fileResponses.Texts, streamedResponses.Texts);
        Assert.NotNull(streamedResponses.ExecutorStats);
        Assert.True(streamedResponses.ExecutorStats.MtpRounds >= 1);
        Assert.True(streamedResponses.ExecutorStats.MtpNumDraftTokens >= 1);
    }

    [Fact]
    public void CreateEngine_StreamedModelLoading_VisionWithoutVisionModel()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_lm.litertlm"));
        // The engine is still created, matching the non-streamed path, but vision is unavailable.
        using var engine = CreateStreamed(stream, vision: Backend.Cpu);
        // The engine doesn't advertise vision, so callers don't create sessions that fail.
        Assert.Null(engine.Settings.VisionBackend);
        Assert.ThrowsAny<LiteRtLmException>(() => engine.CreateSession(new SessionConfig { VisionModalityEnabled = true }));
        // Text-only sessions still work.
        engine.CreateSession(SessionConfig.CreateDefault());
    }

    [Fact]
    public void CreateEngine_StreamedModelLoading_AudioWithoutAudioModel()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_lm.litertlm"));
        using var engine = CreateStreamed(stream, audio: Backend.Cpu);
        Assert.Null(engine.Settings.AudioBackend);
        Assert.ThrowsAny<LiteRtLmException>(() => engine.CreateSession(new SessionConfig { AudioModalityEnabled = true }));
        engine.CreateSession(SessionConfig.CreateDefault());
    }

    [Theory]
    [InlineData("test_lm.litertlm", false)]
    [InlineData("test_lm_tflite_weights.litertlm", true)]
    public void GetLlmExecutorPropertiesWorksWithStreamedModel(string filename, bool expectedSupportsDraftVerification)
    {
        using var stream = FileDataStream.Create(TestData.Runtime(filename));
        using var engine = CreateStreamed(stream);
        Assert.Equal(new LlmExecutorProperties { SupportsDraftVerification = expectedSupportsDraftVerification }, engine.GetLlmExecutorProperties());
    }

    [Fact]
    public void CreateEngine_StreamedModelLoading_HfTokenizer()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_hf_tokenizer.litertlm"));
        // test_hf_tokenizer.litertlm only has an HF_Tokenizer_Zlib section, so tokenizer loading succeeds but engine
        // creation fails because no TFLiteModel section was provided to initialize the environment.
        var e = Assert.ThrowsAny<LiteRtLmException>(() => CreateStreamed(stream));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Environment was not initialized during streaming.", e.Message);
    }

    /// <summary>Port addition: the streamed engine's greedy decode equals the file-backed engine's on test_lm.</summary>
    [Fact]
    public void StreamedDecodeMatchesFileBacked()
    {
        string modelPath = TestData.Runtime("test_lm.litertlm");
        using var fileEngine = LiteRT.LM.Engine.Engine.Create(new EngineSettings { ModelPath = modelPath, MaxNumTokens = MaxNumTokens });
        using var stream = FileDataStream.Create(modelPath);
        using var streamedEngine = CreateStreamed(stream);
        Assert.Equal(PrefillAndDecode(fileEngine).Texts, PrefillAndDecode(streamedEngine).Texts);
    }
}
