// Port additions for SessionAdvanced::CloneAsync / Clone (runtime/core/session_advanced.cc; upstream has no unit tests
// for them, TODO b/409401231) on test_lm: the asynchronous clone of a session with queued tasks continues from the
// context those tasks leave, exactly like the synchronous clone of the same session.
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public class SessionCloneAsyncTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromMinutes(2);

    private static LiteRT.LM.Engine.Engine CreateEngine() =>
        LiteRT.LM.Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = 256 });

    private static SessionConfig Config()
    {
        var config = SessionConfig.CreateDefault();
        // Sampled decoding: the clone must also continue from the session's random state.
        config.SamplerParams = new Litert.Lm.Proto.SamplerParameters
        {
            Type = Litert.Lm.Proto.SamplerParameters.Types.Type.TopK, K = 8, Temperature = 1.0f, Seed = 7,
        };
        return config;
    }

    /// <summary>The streamed texts and the end state of a decode task.</summary>
    private sealed class Collector
    {
        public readonly List<TaskState> States = [];
        public string Text = "";
        public Exception? Error;

        public Action<StatusOr<Responses>> Callback => r =>
        {
            if (!r.Ok)
            {
                Error = r.Error;
                return;
            }
            States.Add(r.Value.TaskState);
            if (!TaskStates.IsTaskEndState(r.Value.TaskState) && r.Value.Texts.Count > 0) Text += r.Value.Texts[0];
        };
    }

    [Fact]
    public void CloneAsyncAfterQueuedTasksMatchesClone()
    {
        // The synchronous reference: prefill, decode a few tokens, clone, then continue both with another turn.
        string original, cloned;
        int originalStep, clonedStep;
        using (var engine = CreateEngine())
        {
            var session = engine.CreateSession(Config());
            session.RunPrefill("Tell me a story.");
            session.RunDecode(4);
            var clone = session.Clone();
            clone.RunPrefill("About a cat.");
            cloned = clone.RunDecode(6).Texts[0];
            session.RunPrefill("About a dog.");
            original = session.RunDecode(6).Texts[0];
            originalStep = session.CurrentStep;
            clonedStep = clone.CurrentStep;
        }

        using (var engine = CreateEngine())
        {
            var session = engine.CreateSession(Config());
            // Everything is queued before any of it runs to the end: the clone task waits for the first decode.
            session.RunPrefillAsync([new InputText("Tell me a story.")], null);
            var first = new Collector();
            session.RunDecodeAsync(first.Callback, new DecodeConfig { MaxOutputTokens = 4 });
            var cloneTask = new Collector();
            var clone = session.CloneAsync(cloneTask.Callback);
            clone.RunPrefillAsync([new InputText("About a cat.")], null);
            var cloneDecode = new Collector();
            clone.RunDecodeAsync(cloneDecode.Callback, new DecodeConfig { MaxOutputTokens = 6 });
            session.RunPrefillAsync([new InputText("About a dog.")], null);
            var originalDecode = new Collector();
            session.RunDecodeAsync(originalDecode.Callback, new DecodeConfig { MaxOutputTokens = 6 });
            engine.WaitUntilDone(Timeout);

            Assert.Null(first.Error);
            Assert.Null(cloneTask.Error);
            Assert.Equal([TaskState.Created, TaskState.Queued, TaskState.Processing, TaskState.Done], cloneTask.States);
            Assert.Equal(TaskState.Done, cloneDecode.States[^1]);
            Assert.Equal(TaskState.Done, originalDecode.States[^1]);
            Assert.Equal(cloned, cloneDecode.Text);
            Assert.Equal(original, originalDecode.Text);
            Assert.Equal(originalStep, session.CurrentStep);
            Assert.Equal(clonedStep, clone.CurrentStep);
        }
    }

    [Fact]
    public void CloneWaitsForTheQueuedTasks()
    {
        // Clone is CloneAsync and a wait for the clone: the clone has the context of the prefill queued before it.
        using var engine = CreateEngine();
        var reference = engine.CreateSession(Config());
        reference.RunPrefill("Hello there.");
        int prefilledStep = reference.CurrentStep;
        string expected = reference.RunDecode(5).Texts[0];
        reference.Close();

        var session = engine.CreateSession(Config());
        session.RunPrefillAsync([new InputText("Hello there.")], null);
        var clone = session.Clone();
        Assert.Equal(prefilledStep, clone.CurrentStep);
        Assert.Equal(expected, clone.RunDecode(5).Texts[0]);
        Assert.Equal(expected, session.RunDecode(5).Texts[0]);
    }

    [Fact]
    public void ClosingASessionWaitsForItsTasks()
    {
        // ~SessionAdvanced: the session's queued tasks finish before it is released.
        using var engine = CreateEngine();
        var session = engine.CreateSession(Config());
        session.RunPrefillAsync([new InputText("Hello there.")], null);
        var decode = new Collector();
        session.RunDecodeAsync(decode.Callback, new DecodeConfig { MaxOutputTokens = 5 });
        session.Close();
        Assert.Null(decode.Error);
        Assert.Equal(TaskState.Done, decode.States[^1]);
        Assert.NotEmpty(decode.Text);
    }
}
