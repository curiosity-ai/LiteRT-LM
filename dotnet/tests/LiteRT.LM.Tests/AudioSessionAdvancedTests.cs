// Ported from runtime/core/audio_session_advanced_test.cc, plus per-session streaming audio context tests of the port.
//
// Port notes: upstream runs the session on a ThreadedExecutionManager with a FakeLlmExecutor, a FakeAudioExecutor
// (Encode / Flush return 4 valid tokens) and a mock tokenizer; the port has no fake executors, so the tests run on the
// streaming-audio test model (tests/golden/streaming_audio) and compare the session's encodings with those of a
// separate audio executor on the same model (fresh state per stream). Flush returns 0 valid tokens there: the engine's
// audio executor buffers no audio (audio_buffering_enabled is false by default). The "without engine" cases
// (FakeEngineForAudioTest with a null engine: NotFound) cannot occur: a port session always has its engine. Prefilled
// embeddings have the model's 32 dimensions instead of the fake executor's 4.
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class AudioSessionAdvancedTests : IDisposable
{
    private static string ModelPath => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "streaming_audio", "streaming_audio_test.litertlm");
    private const int MelBins = 64;
    private const int ModelDimensions = 32;

    private readonly Engine.Engine _engine = Engine.Engine.Create(new EngineSettings { ModelPath = ModelPath, AudioBackend = Backend.Cpu });

    public void Dispose() => _engine.Dispose();

    private static SessionConfig CreateAudioSessionConfig() => new() { AudioModalityEnabled = true, EnableAudioSessionAdvanced = true };

    private AudioSessionAdvanced CreateAudioSession() => AudioSessionAdvanced.FromSession(_engine.CreateSession(CreateAudioSessionConfig()));

    private static AudioLiteRtCompiledModelExecutor CreateReferenceExecutor() =>
        AudioLiteRtCompiledModelExecutor.Create(new AudioExecutorSettings { Backend = Backend.Cpu }, LiteRT.Environment.Create(), ModelPath);

    /// <summary>A [1, frames, 64] spectrogram with values depending on (seed, frame, bin).</summary>
    private static TensorBuffer Spectrogram(int frames, int seed)
    {
        var t = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, frames, MelBins])));
        var s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = MathF.Sin(0.37f * i + seed) * 2.0f - 1.0f;
        return t;
    }

    private static TensorBuffer Floats(float[] data, int[] dims)
    {
        var t = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dims)));
        data.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static float[] Values(TensorBuffer? t) => t is null ? [] : t.AsSpan<float>()[..(int)t.TensorType.Layout.NumElements].ToArray();

    private static void AssertSameEncoding(ExecutorAudioData expected, ExecutorAudioData actual)
    {
        Assert.Equal(expected.ValidTokens, actual.ValidTokens);
        Assert.Equal(Values(expected.ProjectedAudioEmbeddings), Values(actual.ProjectedAudioEmbeddings));
        Assert.Equal(Values(expected.AudioEmbeddings), Values(actual.AudioEmbeddings));
    }

    // ---- audio_session_advanced_test.cc ----

    [Fact]
    public void FromSessionNullptrReturnsError() =>
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => AudioSessionAdvanced.FromSession(null)).Code);

    [Fact]
    public void FromSessionNonAudioSessionReturnsError()
    {
        var session = _engine.CreateSession(SessionConfig.CreateDefault());
        var e = Assert.ThrowsAny<LiteRtLmException>(() => AudioSessionAdvanced.FromSession(session));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Session is not an AudioSessionAdvanced instance. Make sure EnableAudioSessionAdvanced is set in SessionConfig.", e.Message);
    }

    [Fact]
    public void CreateAndFromSessionSuccess()
    {
        Session session = _engine.CreateSession(CreateAudioSessionConfig());
        Assert.IsType<AudioSessionAdvanced>(session);
        Assert.NotNull(AudioSessionAdvanced.FromSession(session));
    }

    [Fact]
    public void EncodeAudioSucceeds()
    {
        var session = CreateAudioSession();
        using var reference = CreateReferenceExecutor();
        var data = session.EncodeAudio(Spectrogram(40, 1));
        Assert.True(data.ValidTokens > 0);
        AssertSameEncoding(reference.Encode(Spectrogram(40, 1)), data);
    }

    [Fact]
    public void EncodeAudioMultipleChunksSucceeds()
    {
        var session = CreateAudioSession();
        using var reference = CreateReferenceExecutor();
        var datas = session.EncodeAudio([Spectrogram(40, 1), Spectrogram(40, 2)]);
        Assert.Equal(2, datas.Count);
        // The second chunk continues the stream of the first.
        AssertSameEncoding(reference.Encode(Spectrogram(40, 1)), datas[0]);
        AssertSameEncoding(reference.Encode(Spectrogram(40, 2)), datas[1]);
    }

    [Fact]
    public void ResetAudioSucceeds()
    {
        var session = CreateAudioSession();
        using var reference = CreateReferenceExecutor();
        session.EncodeAudio(Spectrogram(40, 1));
        session.ResetAudio();
        // After the reset the stream starts over.
        AssertSameEncoding(reference.Encode(Spectrogram(40, 2)), session.EncodeAudio(Spectrogram(40, 2)));
    }

    [Fact]
    public void FlushAudioSucceeds()
    {
        var session = CreateAudioSession();
        session.EncodeAudio(Spectrogram(20, 1));
        Assert.Equal(0, session.FlushAudio().ValidTokens);
    }

    [Fact]
    public void CloneReturnsAudioSessionAdvanced()
    {
        var session = CreateAudioSession();
        var cloned = session.Clone();
        Assert.IsType<AudioSessionAdvanced>(cloned);
        Assert.NotNull(AudioSessionAdvanced.FromSession(cloned));
    }

    [Fact]
    public void RunPrefillWithoutEmbeddingsReturnsError()
    {
        var session = CreateAudioSession();
        var e = Assert.ThrowsAny<LiteRtLmException>(() => session.RunPrefill(new ExecutorAudioData()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("ExecutorAudioData does not contain audio embeddings.", e.Message);
    }

    [Fact]
    public void RunPrefillSingleAudioDataSucceeds()
    {
        var session = CreateAudioSession();
        // 5D tensor [1, 1, 4, 1, 32] -> 4 frames, with valid_tokens = 2.
        var data = Enumerable.Range(0, 4 * ModelDimensions).Select(i => (float)i / 100).ToArray();
        var audioData = new ExecutorAudioData { ProjectedAudioEmbeddings = Floats(data, [1, 1, 4, 1, ModelDimensions]), ValidTokens = 2 };
        int before = session.CurrentStep;
        session.RunPrefill(audioData);
        // The BOS of the first turn plus the two audio tokens; one of them is the pending token.
        Assert.True(session.CurrentStep > before);
    }

    [Fact]
    public void RunPrefillZeroValidTokensReturnsError()
    {
        var session = CreateAudioSession();
        var audioData = new ExecutorAudioData { ProjectedAudioEmbeddings = Floats(new float[ModelDimensions], [1, 1, ModelDimensions]), ValidTokens = 0 };
        var e = Assert.ThrowsAny<LiteRtLmException>(() => session.RunPrefill(audioData));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Invalid valid_tokens (0) for sequence dimension length (1).", e.Message);
    }

    [Fact]
    public void RunPrefillValidTokensExceedsDimensionReturnsError()
    {
        var session = CreateAudioSession();
        var audioData = new ExecutorAudioData { ProjectedAudioEmbeddings = Floats(new float[ModelDimensions], [1, 1, ModelDimensions]), ValidTokens = 5 };
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => session.RunPrefill(audioData)).Code);
    }

    [Fact]
    public void RunPrefillAllTokensValidSucceeds()
    {
        var session = CreateAudioSession();
        var audioData = new ExecutorAudioData { ProjectedAudioEmbeddings = Floats(new float[2 * ModelDimensions], [1, 2, ModelDimensions]), ValidTokens = -1 };
        session.RunPrefill(audioData);
        Assert.True(session.CurrentStep > 0);
    }

    [Fact]
    public void RunPrefillUnprojectedEmbeddingsFallbackSucceeds()
    {
        var session = CreateAudioSession();
        // Unprojected embeddings instead of projected ones.
        var audioData = new ExecutorAudioData { AudioEmbeddings = Floats(new float[2 * ModelDimensions], [1, 2, ModelDimensions]), ValidTokens = 2 };
        session.RunPrefill(audioData);
        Assert.True(session.CurrentStep > 0);
    }

    [Fact]
    public void ExtractAudioEmbeddingsSlicesToValidTokens()
    {
        var session = CreateAudioSession();
        var audioData = new ExecutorAudioData { AudioEmbeddings = Floats([1, 2, 3, 4, 5, 6, 7, 8], [1, 4, 2]), ValidTokens = 2 };
        var extracted = session.ExtractAudioEmbeddings(audioData);
        Assert.Equal([1, 2, 2], extracted.TensorType.Layout.Dimensions.ToArray());
        Assert.Equal([1f, 2f, 3f, 4f], Values(extracted));
    }

    [Fact]
    public void ExtractAudioEmbeddingsWithoutUnprojectedEmbeddingsReturnsError()
    {
        var session = CreateAudioSession();
        var audioData = new ExecutorAudioData { ProjectedAudioEmbeddings = Floats([1, 2], [1, 1, 2]), ValidTokens = 1 };
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => session.ExtractAudioEmbeddings(audioData)).Code);
    }

    // ---- Per-session audio contexts (resource_manager.cc: CreateContextHandler, CloneContextHandler,
    // AcquireExecutorWithContextHandler; serial_execution_manager.cc: RegisterNewSession, ReleaseSession) ----

    [Fact]
    public void SessionsHaveTheirOwnStreamingState()
    {
        var a = CreateAudioSession();
        var b = CreateAudioSession();
        using var refA = CreateReferenceExecutor();
        using var refB = CreateReferenceExecutor();
        AssertSameEncoding(refA.Encode(Spectrogram(40, 1)), a.EncodeAudio(Spectrogram(40, 1)));
        AssertSameEncoding(refB.Encode(Spectrogram(50, 7)), b.EncodeAudio(Spectrogram(50, 7)));
        AssertSameEncoding(refA.Encode(Spectrogram(40, 2)), a.EncodeAudio(Spectrogram(40, 2)));
        AssertSameEncoding(refB.Encode(Spectrogram(30, 8)), b.EncodeAudio(Spectrogram(30, 8)));
        AssertSameEncoding(refA.Encode(Spectrogram(40, 3)), a.EncodeAudio(Spectrogram(40, 3)));
    }

    [Fact]
    public void CloneContinuesTheStreamIndependently()
    {
        var a = CreateAudioSession();
        using var refA = CreateReferenceExecutor();
        using var refClone = CreateReferenceExecutor();
        AssertSameEncoding(refA.Encode(Spectrogram(40, 1)), a.EncodeAudio(Spectrogram(40, 1)));
        refClone.Encode(Spectrogram(40, 1));
        var clone = AudioSessionAdvanced.FromSession(a.Clone());
        AssertSameEncoding(refClone.Encode(Spectrogram(40, 5)), clone.EncodeAudio(Spectrogram(40, 5)));
        AssertSameEncoding(refA.Encode(Spectrogram(40, 2)), a.EncodeAudio(Spectrogram(40, 2)));
        AssertSameEncoding(refClone.Encode(Spectrogram(40, 6)), clone.EncodeAudio(Spectrogram(40, 6)));
    }

    [Fact]
    public void ClosingTheOnlyAudioSessionResetsTheAudioExecutor()
    {
        var a = CreateAudioSession();
        a.EncodeAudio(Spectrogram(40, 1));
        a.Close();
        // A session without its own audio context (the audio modality off) sees the executor's state, which the release
        // reset to a fresh stream.
        var plain = _engine.CreateSession(SessionConfig.CreateDefault());
        using var reference = CreateReferenceExecutor();
        Assert.NotNull(plain);
        AssertSameEncoding(reference.Encode(Spectrogram(40, 2)), _engine.AudioExecutor!.Encode(Spectrogram(40, 2)));
    }

    [Fact]
    public void AudioModalityWithoutAudioOptionsFails()
    {
        using var engine = Engine.Engine.Create(new EngineSettings { ModelPath = ModelPath });
        var e = Assert.ThrowsAny<LiteRtLmException>(() => engine.CreateSession(new SessionConfig { AudioModalityEnabled = true }));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Audio options should not be null.", e.Message);
    }

    [Fact]
    public void AudioModalityOnAModelWithoutAudioFails()
    {
        using var engine = Engine.Engine.Create(new EngineSettings
        {
            ModelPath = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "multimodal_fastvlm", "multimodal_fastvlm_test.litertlm"),
            AudioBackend = Backend.Cpu,
        });
        var e = Assert.ThrowsAny<LiteRtLmException>(() => engine.CreateSession(new SessionConfig { AudioModalityEnabled = true }));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Equal("tf_lite_audio_encoder_hw not found in the model.", e.Message);
    }
}
