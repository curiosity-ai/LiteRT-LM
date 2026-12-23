// Ported from runtime/framework/resource_management/resource_manager_checksum_fake_lm_test.cc (SharedContextFakeLmTest:
// sessions that share their processed context with clones, on the checksum fake LMs), from the context-handler tests of
// runtime/framework/resource_management/resource_manager_test.cc (with the real executor in place of the counting fake:
// the observable steps and tokens), and from runtime/framework/resource_management/utils/resource_manager_utils_test.cc
// (RemoveMatchingTokens).
//
// Port notes: a session is its own context handler; Engine.EnsureActive is AcquireExecutorWithContextHandler and
// Engine.Locked the LockedLlmExecutor it returns. The ring-buffer fake LM is not ported (no local KV caches in the port).
// The counts of the fake executor (cloned / restored contexts, updated runtime states) are checked through what they
// imply: whether the sessions share a processed context and where it is held.
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;
using static LiteRT.LM.Tests.LlmLiteRtVerifierTests;

namespace LiteRT.LM.Tests;

public sealed class SharedProcessedContextTests
{
    // ---- resource_manager_utils_test.cc ----

    private static (string Ids, int Step) Remove(int[] processed, int[] input, int step)
    {
        var ids = new List<int>(input);
        LockedLlmExecutor.RemoveMatchingTokens(processed, ids, ref step);
        return (string.Join(",", ids), step);
    }

    private static (string, int) R(int[] ids, int step) => (string.Join(",", ids), step);

    [Fact]
    public void RemoveMatchingTokens()
    {
        // RemoveAllMatchingTokens
        Assert.Equal(R([], 10), Remove([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0));
        Assert.Equal(R([], 8), Remove([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [3, 4, 5, 6, 7, 8], 2));
        // RemoveAllMatchingPrefixTokens
        Assert.Equal(R([7, 8, 9, 10], 6), Remove([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0));
        Assert.Equal(R([8, 9, 10], 7), Remove([1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9, 10], 2));
        // RemovePartialMatchingTokens
        Assert.Equal(R([6, 7, 8, 9, 10], 5), Remove([1, 2, 3, 4, 5, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0));
        Assert.Equal(R([7, 8, 9, 10], 6), Remove([1, 2, 3, 4, 5, 6, 0, 0, 0, 0], [3, 4, 5, 6, 7, 8, 9, 10], 2));
        // RemoveNoMatchingTokens
        Assert.Equal(R([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0), Remove([0, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0));
        Assert.Equal(R([3, 4, 5, 6, 7, 8, 9, 10], 2), Remove([3, 2, 1, 4, 5, 6, 7, 8, 9, 10], [3, 4, 5, 6, 7, 8, 9, 10], 2));
        // RemoveNegativeTokens: multimodal placeholders never match.
        Assert.Equal(R([-1, -1, -1, -3], 5), Remove([1, 2, 3, 4, 5, -1, -1, -1, -1, -3], [3, 4, 5, -1, -1, -1, -3], 2));
        Assert.Equal(R([-2, -2, -2, -4], 2), Remove([-2, -2, -2, -2, -2, -4], [-2, -2, -2, -4], 2));
    }

    // ---- SharedContextFakeLmTest ----

    public sealed record Case(string Name, string ModelFile, bool Recurrent)
    {
        public override string ToString() => Name;
    }

    public static IEnumerable<object[]> FakeLms() =>
    [
        [new Case("KvCache", "checksum_fake_lm.tflite", false)],
        [new Case("RecurrentState", "checksum_fake_lm_recurrent.tflite", true)],
    ];

    /// <summary>A session as the resource manager sees it, with the tokens that it has processed or holds pending.</summary>
    private sealed class TestSession(Session handler)
    {
        public Session Handler { get; set; } = handler;
        public List<int> Context { get; set; } = [];
    }

    private sealed class Fixture : IDisposable
    {
        private readonly bool _recurrent;
        public readonly LiteRT.LM.Engine.Engine Engine;

        public Fixture(Case c)
        {
            _recurrent = c.Recurrent;
            var executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1 },
                LiteRT.Environment.Create(), LiteRT.Model.CreateFromFile(FakeLmModelPath(c.ModelFile)));
            Engine = LiteRT.LM.Engine.Engine.CreateForExecutorTesting(executor);
        }

        public void Dispose() => Engine.Dispose();

        // A stop token the fake LM never decodes (the engine has no metadata to take them from).
        private SessionConfig Greedy() => new() { SamplerParams = Components.SamplerParamsUtil.GreedySamplerParams(), StopTokenIds = [[VocabSize]] };

        public TestSession CreateSession() => new(Engine.CreateSession(Greedy()));

        /// <summary>A clone of <paramref name="origin"/>, which shares its processed context.</summary>
        public TestSession Clone(TestSession origin) => new(origin.Handler.Clone()) { Context = [.. origin.Context] };

        private LockedLlmExecutor Acquire(TestSession session)
        {
            Engine.EnsureActive(session.Handler);
            return Engine.Locked(session.Handler);
        }

        public void Prefill(TestSession session, params int[] tokens)
        {
            Acquire(session).Prefill(new ExecutorInputs(tokens));
            session.Context.AddRange(tokens);
        }

        public int NextToken(List<int> context)
        {
            int sum = context.Sum(), size = context.Count;
            int checksum = sum + size - 1;
            if (_recurrent) checksum += sum + (sum + size);
            return checksum % VocabSize;
        }

        public void DecodeAndExpectFakeLmTokens(TestSession session, int numSteps)
        {
            var executor = Acquire(session);
            for (int step = 0; step < numSteps; step++)
            {
                var output = executor.Decode(null, null, null);
                Assert.Equal(NextToken(session.Context), Assert.Single(Assert.Single(output)));
                session.Context.Add(output[0][0]);
            }
            Assert.Equal(session.Context.Count, executor.CurrentStep);
        }

        public void GoBackToTheStart(TestSession session)
        {
            Acquire(session).SetCurrentStep(0);
            session.Context.Clear();
        }

        public void Reset(TestSession session)
        {
            Acquire(session).Reset();
            session.Context.Clear();
        }

        public LlmLiteRtCompiledModelExecutor.SavedContext SaveContext(TestSession session) => Acquire(session).SaveContext();

        public void RestoreContext(TestSession session, LlmLiteRtCompiledModelExecutor.SavedContext saved, List<int> savedTokens)
        {
            Acquire(session).RestoreContext(saved);
            session.Context = [.. savedTokens];
        }

        public int CurrentStep(TestSession session) => Acquire(session).CurrentStep;
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void ASessionStartsOverNextToAClone(Case c)
    {
        using var f = new Fixture(c);
        var origin = f.CreateSession();
        f.Prefill(origin, 9, 2, 4, 1, 5);
        f.DecodeAndExpectFakeLmTokens(origin, 4);
        var clone = f.Clone(origin);

        f.GoBackToTheStart(origin);
        f.Prefill(origin, 2, 7, 1);

        f.DecodeAndExpectFakeLmTokens(clone, 3);
        f.DecodeAndExpectFakeLmTokens(origin, 3);
        f.DecodeAndExpectFakeLmTokens(clone, 2);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void ASessionAtTheStartGoesBackToTheStartNextToAClone(Case c)
    {
        using var f = new Fixture(c);
        var origin = f.CreateSession();
        var clone = f.Clone(origin);
        Assert.Same(origin.Handler.Shared, clone.Handler.Shared);

        f.GoBackToTheStart(origin);

        Assert.Same(origin.Handler.Shared, clone.Handler.Shared);
        f.Prefill(origin, 2, 7, 1);
        f.DecodeAndExpectFakeLmTokens(origin, 3);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void ASessionIsResetNextToAClone(Case c)
    {
        using var f = new Fixture(c);
        var origin = f.CreateSession();
        f.Prefill(origin, 9, 2, 4, 1, 5);
        f.DecodeAndExpectFakeLmTokens(origin, 4);
        var clone = f.Clone(origin);

        f.Reset(origin);
        f.Prefill(origin, 2, 7, 1);

        f.DecodeAndExpectFakeLmTokens(clone, 3);
        f.DecodeAndExpectFakeLmTokens(origin, 3);
        f.DecodeAndExpectFakeLmTokens(clone, 2);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void ASessionRestoresASavedContextNextToAClone(Case c)
    {
        using var f = new Fixture(c);
        var origin = f.CreateSession();
        f.Prefill(origin, 9, 2, 4, 1, 5);
        var saved = f.SaveContext(origin);
        var savedTokens = new List<int>(origin.Context);
        f.DecodeAndExpectFakeLmTokens(origin, 4);
        var clone = f.Clone(origin);

        f.RestoreContext(origin, saved, savedTokens);
        f.Prefill(origin, 2, 7, 1);

        f.DecodeAndExpectFakeLmTokens(clone, 3);
        f.DecodeAndExpectFakeLmTokens(origin, 3);
        f.DecodeAndExpectFakeLmTokens(clone, 2);
    }

    [Theory]
    [MemberData(nameof(FakeLms))]
    public void SequentialSessionsAfterResetCurrentHandler(Case c)
    {
        using var f = new Fixture(c);
        var first = f.CreateSession();
        f.Prefill(first, 9, 2, 4, 1, 5, 6, 3, 8, 7, 3, 5, 2, 6, 4, 9, 1, 7);
        f.DecodeAndExpectFakeLmTokens(first, 4);
        // Closing the sole session resets the current handler.
        first.Handler.Close();

        var second = f.CreateSession();
        f.Prefill(second, 2, 7, 1);
        f.DecodeAndExpectFakeLmTokens(second, 16);
    }

    // ---- resource_manager_test.cc (the context-handler tests) ----

    /// <summary>SwitchesToClonesByUpdatingRuntimeState: clones share their source's processed context, which stays in
    /// the executor while the engine switches between them.</summary>
    [Fact]
    public void SwitchesToClonesByUpdatingRuntimeState()
    {
        using var f = new Fixture(new Case("KvCache", "checksum_fake_lm.tflite", false));
        var root = f.CreateSession();
        f.Prefill(root, 3, 1, 4);
        var clone1 = f.Clone(root);
        var clone2 = f.Clone(root);
        f.DecodeAndExpectFakeLmTokens(clone1, 2);
        // The sessions still share one processed context, which the executor holds.
        Assert.Same(root.Handler.Shared, clone1.Handler.Shared);
        Assert.Same(root.Handler.Shared, clone2.Handler.Shared);
        Assert.False(root.Handler.Shared.HasProcessedContext);
        Assert.Equal(3, root.Handler.Shared.NumHandlers);
        // clone2 is behind clone1 (the longest), so its decode separates it; the others keep the processed context.
        f.DecodeAndExpectFakeLmTokens(clone2, 1);
        Assert.NotSame(root.Handler.Shared, clone2.Handler.Shared);
        Assert.Same(root.Handler.Shared, clone1.Handler.Shared);
        Assert.True(root.Handler.Shared.HasProcessedContext);
        Assert.Equal(2, root.Handler.Shared.NumHandlers);
        f.DecodeAndExpectFakeLmTokens(clone1, 1);
        f.DecodeAndExpectFakeLmTokens(root, 2);
        f.DecodeAndExpectFakeLmTokens(clone2, 1);
        Assert.Equal(6, f.CurrentStep(clone1));
        Assert.Equal(5, f.CurrentStep(root));
    }

    [Fact]
    public void SkipsContextSaveWhenSwitchingFromReleasedHandler()
    {
        using var f = new Fixture(new Case("KvCache", "checksum_fake_lm.tflite", false));
        var outgoing = f.CreateSession();
        var incoming = f.CreateSession();
        f.Prefill(outgoing, 3, 1, 4);
        var outgoingShared = outgoing.Handler.Shared;
        outgoing.Handler.Close();
        f.Prefill(incoming, 2, 7, 1);
        // The released handler's context was not saved, and it left its shared context.
        Assert.False(outgoingShared.HasProcessedContext);
        Assert.Equal(0, outgoingShared.NumHandlers);
        f.DecodeAndExpectFakeLmTokens(incoming, 2);
    }

    [Fact]
    public void SavesContextWhenSwitchingFromLiveHandler()
    {
        using var f = new Fixture(new Case("KvCache", "checksum_fake_lm.tflite", false));
        var outgoing = f.CreateSession();
        var incoming = f.CreateSession();
        f.Prefill(outgoing, 3, 1, 4);
        f.Prefill(incoming, 2, 7, 1);
        Assert.True(outgoing.Handler.Shared.HasProcessedContext);
        Assert.Equal(3, f.CurrentStep(outgoing));
        f.DecodeAndExpectFakeLmTokens(outgoing, 2);
        f.DecodeAndExpectFakeLmTokens(incoming, 2);
    }

    [Fact]
    public void SavesContextOfReleasedHandlerWithLiveClone()
    {
        using var f = new Fixture(new Case("KvCache", "checksum_fake_lm.tflite", false));
        var outgoing = f.CreateSession();
        var incoming = f.CreateSession();
        f.Prefill(outgoing, 3, 1, 4);
        var clone = f.Clone(outgoing);
        outgoing.Handler.Close();
        f.Prefill(incoming, 2, 7, 1);
        // The released handler's context is saved for its clone.
        Assert.True(clone.Handler.Shared.HasProcessedContext);
        Assert.Equal(1, clone.Handler.Shared.NumHandlers);
        Assert.Equal(3, f.CurrentStep(clone));
        f.DecodeAndExpectFakeLmTokens(clone, 3);
    }

    [Fact]
    public void SyncsExecutorStepBeforePrefillingSuffixAfterFullPrefixMatch()
    {
        using var f = new Fixture(new Case("KvCache", "checksum_fake_lm.tflite", false));
        var root = f.CreateSession();
        f.Prefill(root, 1, 2);
        Assert.Equal(2, f.CurrentStep(root));
        // Clone root at step 2, then advance root to step 4: the shared processed tokens hold {1, 2, 3, 4} while the clone
        // remains at step 2.
        var clone = f.Clone(root);
        f.Prefill(root, 3, 4);
        Assert.Equal(4, f.CurrentStep(root));
        var prefillStarts = new List<int>();
        f.Engine.Executor.PreGraphRunCallback = (signature, step, _) =>
        {
            if (signature.StartsWith("prefill", StringComparison.Ordinal)) prefillStarts.Add(step);
        };
        // The clone's prefill of {3, 4, 5, 6} skips {3, 4} (up to step 4, the processed token count), and the executor
        // is at step 4 before prefilling the remaining {5, 6}.
        Assert.Equal(2, f.CurrentStep(clone));
        f.Prefill(clone, 3, 4, 5, 6);
        Assert.Equal(6, f.CurrentStep(clone));
        Assert.Equal([1, 2, 3, 4, 5, 6], f.Engine.Executor.ProcessedTokens.GetCopyOfTokens()[0]);
        // One prefill run, which feeds the pending token 4 and 5 (6 stays pending).
        Assert.Single(prefillStarts);
        // Both continue from the shared context: the root, which is now behind, separates on its decode.
        Assert.Same(root.Handler.Shared, clone.Handler.Shared);
        f.DecodeAndExpectFakeLmTokens(clone, 2);
        f.DecodeAndExpectFakeLmTokens(root, 2);
        f.DecodeAndExpectFakeLmTokens(clone, 1);
        Assert.NotSame(root.Handler.Shared, clone.Handler.Shared);
    }
}
