// Ports of the LoRA cases of runtime/engine/engine_settings_test.cc (SessionConfigTest.SetAndGetScopedLoraFile,
// SetAndGetAudioScopedLoraFile) and runtime/framework/resource_management/execution_manager_test.cc
// (RegisterNewSessionDeduplicatesAudioScopedLoraFiles, RegisterNewSessionRetriesAudioScopedLoraAfterLoadFailure; the
// engine over the fake executors stands for the execution manager, Engine.CreateForTesting, and ReleaseSession is
// Session.Dispose). The port's threaded and serial execution managers are one, so the cases run once.
// Port additions: the same deduplication and retry for the LLM's LoRA (upstream's open-source resource manager refuses
// it, see Engine.AssignSessionLoras), and the LoRA id each session's context gets.
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Tokenizer;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SessionLoraTests
{
    private static string TempFile(string name, string contents)
    {
        string path = Path.Combine(Path.GetTempPath(), $"litert_lm_session_lora_{System.Environment.ProcessId}_{name}");
        File.WriteAllText(path, contents);
        return path;
    }

    [Fact]
    public void SessionConfig_SetAndGetScopedLoraFile()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        Assert.Null(sessionConfig.ScopedLoraFile);
        using var file = ScopedFile.Open(TempFile("set_and_get_scoped_lora_file.bin", "lora"));
        sessionConfig.ScopedLoraFile = file;
        Assert.Same(file, sessionConfig.ScopedLoraFile);
        sessionConfig.ScopedLoraFile = null;
        Assert.Null(sessionConfig.ScopedLoraFile);
    }

    [Fact]
    public void SessionConfig_SetAndGetAudioScopedLoraFile()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        Assert.Null(sessionConfig.AudioScopedLoraFile);
        using var file = ScopedFile.Open(TempFile("set_and_get_audio_scoped_lora_file.bin", "lora"));
        sessionConfig.AudioScopedLoraFile = file;
        Assert.Same(file, sessionConfig.AudioScopedLoraFile);
        sessionConfig.AudioScopedLoraFile = null;
        Assert.Null(sessionConfig.AudioScopedLoraFile);
    }

    /// <summary>The test's <c>FakeAudioExecutor</c>: records the LoRA ids it loads and uses.</summary>
    private sealed class LoraRecordingAudioExecutor : AudioExecutorBase
    {
        public Exception? LoadLoraError;
        public readonly List<uint> LoadedLoraIds = [];
        public readonly List<uint?> UsedLoraIds = [];

        public override ExecutorAudioData Encode(TensorBuffer spectrogram) => new() { ValidTokens = 3 };

        public override AudioStreamingContext CreateNewContext() => new([]);

        public override AudioStreamingContext CloneContext() => new([]);

        public override void RestoreContext(AudioStreamingContext audioContext) { }

        public override void LoadLoRA(uint loraId, ModelAssets modelAssets)
        {
            if (LoadLoraError is not null) throw LoadLoraError;
            LoadedLoraIds.Add(loraId);
        }

        public override void UseLoRA(uint? loraId) => UsedLoraIds.Add(loraId);
    }

    /// <summary>A fake LLM executor that records the LoRAs it loads and the LoRA ids of the contexts it creates.</summary>
    private sealed class LoraRecordingLlmExecutor() : FakeLlmExecutor(10, [[1, 2, 3]], [[4], [5], [6]])
    {
        public Exception? LoadLoraError;
        public readonly List<uint> LoadedLoraIds = [];
        public readonly List<uint?> ContextLoraIds = [];

        public override void LoadLoRA(uint loraId, ModelAssets modelAssets)
        {
            if (LoadLoraError is not null) throw LoadLoraError;
            LoadedLoraIds.Add(loraId);
        }

        public override ExecutorProcessedContext CreateNewProcessedContext(uint? loraId)
        {
            ContextLoraIds.Add(loraId);
            return base.CreateNewProcessedContext(loraId);
        }
    }

    /// <summary>CreateDefaultSessionConfig: stop token 2294, start token 2.</summary>
    private static SessionConfig CreateDefaultSessionConfig()
    {
        var config = SessionConfig.CreateDefault();
        config.SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.Unspecified };
        config.StopTokenIds = [[2294]];
        config.StartTokenId = 2;
        return config;
    }

    /// <summary>A tokenizer whose text is the token ids separated by spaces.</summary>
    private sealed class IdTokenizer : Tokenizer.Tokenizer
    {
        public override TokenizerType TokenizerType => TokenizerType.Unspecified;

        public override int[] TextToTokenIds(string text) =>
            [.. text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse)];

        public override int TokenToId(string token) => int.Parse(token);

        public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens) =>
            string.Concat(tokenIds.ToArray().Select(t => t + " "));

        public override IReadOnlyList<string> GetTokens() => [];

        public override int VocabSize => 10;
    }

    private static Engine.Engine CreateEngine(LlmExecutor executor, AudioExecutorBase? audioExecutor = null) =>
        Engine.Engine.CreateForTesting(new IdTokenizer(), executor, new EngineSettings { AudioBackend = audioExecutor is null ? null : Backend.Cpu },
            audioExecutor);

    [Fact]
    public void RegisterNewSessionDeduplicatesAudioScopedLoraFiles()
    {
        string loraPath1 = TempFile("audio_lora_1.bin", "lora_weights_1");
        string loraPath2 = TempFile("audio_lora_2.bin", "lora_weights_2_different_size");
        using var scopedLora1 = ScopedFile.Open(loraPath1);
        using var scopedLora1Dup = scopedLora1.Duplicate();
        using var scopedLora2 = ScopedFile.Open(loraPath2);

        var fakeAudioExecutor = new LoraRecordingAudioExecutor();
        using var engine = CreateEngine(new LoraRecordingLlmExecutor(), fakeAudioExecutor);

        var sessionConfig1 = CreateDefaultSessionConfig();
        sessionConfig1.AudioScopedLoraFile = scopedLora1;
        var session1 = engine.CreateSessionAdvanced(sessionConfig1);
        // A second session sharing the same ScopedFile should reuse lora_id 0 without calling LoadLoRA again.
        var session2 = engine.CreateSessionAdvanced(sessionConfig1);
        // A third session with a distinct ScopedFile of the same underlying file should also deduplicate to lora_id 0.
        var sessionConfig1Dup = CreateDefaultSessionConfig();
        sessionConfig1Dup.AudioScopedLoraFile = scopedLora1Dup;
        var session3 = engine.CreateSessionAdvanced(sessionConfig1Dup);
        // A fourth session with a different underlying file should load a new LoRA with lora_id 1.
        var sessionConfig2 = CreateDefaultSessionConfig();
        sessionConfig2.AudioScopedLoraFile = scopedLora2;
        var session4 = engine.CreateSessionAdvanced(sessionConfig2);

        Assert.Equal([0u, 1u], fakeAudioExecutor.LoadedLoraIds);
        Assert.Equal([0u, 0u, 0u, 1u], fakeAudioExecutor.UsedLoraIds);

        session1.Dispose();
        session2.Dispose();
        session3.Dispose();
        session4.Dispose();
    }

    [Fact]
    public void RegisterNewSessionRetriesAudioScopedLoraAfterLoadFailure()
    {
        using var scopedLora = ScopedFile.Open(TempFile("audio_lora_retry.bin", "lora_weights_retry"));
        var fakeAudioExecutor = new LoraRecordingAudioExecutor { LoadLoraError = LiteRtLmException.Internal("Simulated audio LoadLoRA failure") };
        using var engine = CreateEngine(new LoraRecordingLlmExecutor(), fakeAudioExecutor);

        var sessionConfig = CreateDefaultSessionConfig();
        sessionConfig.AudioScopedLoraFile = scopedLora;
        // The first session registration fails during LoadLoRA.
        Assert.Equal(StatusCode.Internal, Assert.Throws<LiteRtLmException>(() => engine.CreateSessionAdvanced(sessionConfig)).Code);
        Assert.Empty(fakeAudioExecutor.LoadedLoraIds);
        Assert.Empty(fakeAudioExecutor.UsedLoraIds);

        // A later session with the same ScopedFile must retry LoadLoRA rather than skip it with a corrupted
        // lora_hash_to_id_ entry.
        fakeAudioExecutor.LoadLoraError = null;
        var session = engine.CreateSessionAdvanced(sessionConfig);
        Assert.Equal([0u], fakeAudioExecutor.LoadedLoraIds);
        Assert.Equal([(uint?)0], fakeAudioExecutor.UsedLoraIds);
        session.Dispose();
    }

    /// <summary>Port addition: sessions with the same LoRA file (by its identity) share one LoRA id and one load; the
    /// id is in each session's new context, and a session without a LoRA gets none.</summary>
    [Fact]
    public void RegisterNewSessionDeduplicatesScopedLoraFiles()
    {
        string loraPath1 = TempFile("lora_1.bin", "lora_weights_1");
        string loraPath2 = TempFile("lora_2.bin", "lora_weights_2_different_size");
        using var scopedLora1 = ScopedFile.Open(loraPath1);
        using var scopedLora1Dup = ScopedFile.Open(loraPath1);
        using var scopedLora2 = ScopedFile.Open(loraPath2);
        var executor = new LoraRecordingLlmExecutor();
        using var engine = CreateEngine(executor);

        var sessions = new List<Session>();
        foreach (var file in new[] { scopedLora1, scopedLora1Dup, null, scopedLora2, scopedLora1 })
        {
            var config = CreateDefaultSessionConfig();
            config.ScopedLoraFile = file;
            sessions.Add(engine.CreateSessionAdvanced(config));
        }
        Assert.Equal([0u, 1u], executor.LoadedLoraIds);
        Assert.Equal([0u, 0u, null, 1u, 0u], executor.ContextLoraIds);
        foreach (var s in sessions) s.Dispose();
    }

    /// <summary>Port addition: a LoRA that fails to load is loaded again by the next session that uses it.</summary>
    [Fact]
    public void RegisterNewSessionRetriesScopedLoraAfterLoadFailure()
    {
        using var scopedLora = ScopedFile.Open(TempFile("lora_retry.bin", "lora_weights_retry"));
        var executor = new LoraRecordingLlmExecutor { LoadLoraError = LiteRtLmException.InvalidArgument("Simulated LoadLoRA failure") };
        using var engine = CreateEngine(executor);
        var config = CreateDefaultSessionConfig();
        config.ScopedLoraFile = scopedLora;
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() => engine.CreateSessionAdvanced(config)).Code);
        Assert.Empty(executor.ContextLoraIds);
        executor.LoadLoraError = null;
        using var session = engine.CreateSessionAdvanced(config);
        Assert.Equal([0u], executor.LoadedLoraIds);
        Assert.Equal([(uint?)0], executor.ContextLoraIds);
    }

    /// <summary>Port addition: GetScopedLoraKey identifies the file behind a handle (two handles of a file share the
    /// key, another file has another one, and a closed file has none).</summary>
    [Fact]
    public void ScopedLoraKeyIdentifiesTheFile()
    {
        string path1 = TempFile("key_1.bin", "a");
        string path2 = TempFile("key_2.bin", "b");
        using var file1 = ScopedFile.Open(path1);
        using var file1Again = ScopedFile.Open(path1);
        using var file2 = ScopedFile.Open(path2);
        string key1 = ScopedLoraKey.Get("scoped_lora:", file1);
        if (OperatingSystem.IsLinux() || OperatingSystem.IsWindows() || OperatingSystem.IsMacOS())
        {
            Assert.StartsWith("scoped_lora:", key1);
            Assert.Equal(key1, ScopedLoraKey.Get("scoped_lora:", file1Again));
            Assert.NotEqual(key1, ScopedLoraKey.Get("scoped_lora:", file2));
        }
        var closed = ScopedFile.Open(path1);
        closed.Dispose();
        Assert.Equal("", ScopedLoraKey.Get("scoped_lora:", closed));
        Assert.Equal("", ScopedLoraKey.Get("scoped_lora:", null));
    }
}
