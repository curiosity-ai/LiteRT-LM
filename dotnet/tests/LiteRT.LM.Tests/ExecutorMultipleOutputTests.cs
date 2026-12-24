// Port of the cases of runtime/executor/llm_litert_compiled_model_executor_test.cc on decode signatures with several
// output heads (runtime/testdata/magic_test_decode_batch.tflite, whose decode signature has a batch of 11) and of
// LlmLiteRtCompiledModelExecutorLinearAttentionTest (magic_test_none.tflite and magic_test_decode_batch.tflite):
// CreateExecutorTest_WithMtpDrafter, MultipleOutput_Decode, MultipleOutput_DecodeLogits_EmptyInputs,
// MultipleOutput_DecodeLogits_ValidInputs and the 8 linear-attention cases, with upstream's TfLiteModelResources (the
// model as the prefill / decode model and, optionally, as the MTP drafter, and optional executor metadata).
// Port addition: MultiHeadDecodeMatchesUpstream checks the logits of every head against upstream's TFLite interpreter
// (tools/golden/make_multi_head_golden.py, tests/golden/executor/magic_test_decode_batch.json): greedy decodes on all
// heads, decodes with a different input token per head, and a prefill after them (which continues from head 0).
// Port note: upstream's executor tests use a plain environment, so the magic numbers of the models stay (a context of
// 8209 and a prefill signature of 4099 tokens on magic_test_decode_batch), as here.
using Litert.Lm.Proto;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Tokenizer;
using System.Text.Json;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public class ExecutorMultipleOutputTests
{
    // Decode batch size and vocab size of magic_test_decode_batch.tflite.
    private const int MaxDecodeBatchSize = 11;
    private const int VocabSize = 16000;
    private const string KeyCacheName = "kv_cache_k_0";
    private const string ValueCacheName = "kv_cache_v_0";

    /// <summary>Port of the test's <c>TfLiteModelResources</c>.</summary>
    private sealed class TfLiteModelResources(Model model, bool withMtpDrafter = false) : ModelResources
    {
        public ExecutorMetadata? ExecutorMetadata { get; set; }

        public override bool HasTFLiteModel(LlmModelType modelType) =>
            modelType == LlmModelType.TfLitePrefillDecode || (modelType == LlmModelType.TfLiteMtpDrafter && withMtpDrafter);

        public override Model GetTFLiteModel(LlmModelType modelType) => modelType switch
        {
            LlmModelType.TfLitePrefillDecode => model,
            // Reuse the same model for testing MTP drafter creation.
            LlmModelType.TfLiteMtpDrafter => withMtpDrafter ? model : throw LiteRtLmException.NotFound("MTP Drafter model not found"),
            _ => throw LiteRtLmException.Unimplemented("Unsupported model type"),
        };

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("GetTokenizer not implemented.");

        public override LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("GetLlmMetadata not implemented.");

        public override ExecutorMetadata GetExecutorMetadata() =>
            ExecutorMetadata ?? throw LiteRtLmException.Unimplemented("GetExecutorMetadata not implemented.");

        protected override void Dispose(bool disposing) => model.Dispose();
    }

    private sealed class Fixture : IDisposable
    {
        private readonly LiteRT.Environment _env = LiteRT.Environment.Create();
        public readonly TfLiteModelResources Resources;
        public readonly LlmLiteRtCompiledModelExecutor Executor;

        public Fixture(string modelFile, bool withMtpDrafter = false, ExecutorMetadata? executorMetadata = null, bool? exact = null)
        {
            Resources = new TfLiteModelResources(Model.CreateFromFile(TestData.Runtime(modelFile)), withMtpDrafter)
            {
                ExecutorMetadata = executorMetadata,
            };
            Executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { ExactRequantization = exact }, _env, Resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode),
                resources: Resources);
        }

        public void Dispose()
        {
            Executor.Dispose();
            Resources.Dispose();
            _env.Dispose();
        }
    }

    private static readonly int[] InputTokens = [1, 2, 3, 4, 5];

    [Fact]
    public void CreateExecutorTest_WithMtpDrafter()
    {
        using var f = new Fixture("magic_test_decode_batch.tflite", withMtpDrafter: true);
        Assert.NotNull(f.Executor);
    }

    /// <summary>Prefills 5 tokens and checks the step and the pending token.</summary>
    private static void PrefillFiveTokens(LlmLiteRtCompiledModelExecutor executor)
    {
        Assert.Equal(0, executor.CurrentStep);
        executor.Prefill(InputTokens);
        Assert.Equal(5, executor.CurrentStep);
        var stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4, stepAndToken.Step);
        Assert.Single(stepAndToken.Token);
        Assert.Equal(5, stepAndToken.Token[0].Id);
    }

    [Fact]
    public void MultipleOutput_Decode()
    {
        using var f = new Fixture("magic_test_decode_batch.tflite");
        var executor = f.Executor;
        PrefillFiveTokens(executor);

        // Decode 20 tokens.
        const int decodeSteps = 20;
        for (int i = 0; i < decodeSteps; i++)
        {
            var outputTokens = executor.Decode();
            Assert.Equal(MaxDecodeBatchSize, outputTokens.Length);
            // All tokens should be the same since sampling is strict.
            for (int j = 1; j < MaxDecodeBatchSize; j++) Assert.Equal(outputTokens[0][0], outputTokens[j][0]);
        }
        Assert.Equal(5 + decodeSteps, executor.CurrentStep);
        var stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps, stepAndToken.Step);
        Assert.Equal(MaxDecodeBatchSize, stepAndToken.Token.Count);
        for (int i = 1; i < MaxDecodeBatchSize; i++) Assert.Equal(stepAndToken.Token[0].Id, stepAndToken.Token[i].Id);

        // Prefill once again, and see the token candidates reduced to one.
        executor.Prefill(InputTokens[..1]);
        Assert.Equal(5 + decodeSteps + 1, executor.CurrentStep);
        stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps + 1, stepAndToken.Step);
        Assert.Single(stepAndToken.Token);
    }

    private static void CheckLogits(TensorBuffer logits, Action<float[]> check)
    {
        Assert.Equal(ElementType.Float32, logits.TensorType.ElementType);
        Assert.Equal([MaxDecodeBatchSize, 1, VocabSize], logits.TensorType.Layout.Dimensions);
        var span = logits.AsSpan<float>()[..(int)(logits.PackedSize / sizeof(float))].ToArray();
        Assert.Equal(MaxDecodeBatchSize * VocabSize, span.Length);
        check(span);
    }

    [Fact]
    public void MultipleOutput_DecodeLogits_EmptyInputs()
    {
        using var f = new Fixture("magic_test_decode_batch.tflite");
        var executor = f.Executor;
        PrefillFiveTokens(executor);

        // Decode 20 tokens.
        const int decodeSteps = 20;
        int[] decodeInputs = [];
        for (int i = 0; i < decodeSteps; i++)
        {
            int step = i;
            CheckLogits(executor.DecodeLogits(decodeInputs), logits =>
            {
                // The first logit of the first candidate vs the first logit of the last candidate: the same only for the
                // first decode step.
                if (step == 0) Assert.Equal(logits[0], logits[(MaxDecodeBatchSize - 1) * VocabSize]);
                else if (!float.IsInfinity(logits[0])) Assert.NotEqual(logits[0], logits[(MaxDecodeBatchSize - 1) * VocabSize]);
            });
            // Prepare for the next decode.
            decodeInputs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        }
        // The first pending tokens were processed.
        Assert.Equal(5 + decodeSteps, executor.CurrentStep);
        var stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps, stepAndToken.Step);
        // No pending input token left with DecodeLogits.
        Assert.Empty(stepAndToken.Token);

        // Prefill once again, and see the token candidates reduced to one.
        executor.Prefill(InputTokens[..1]);
        Assert.Equal(5 + decodeSteps + 1, executor.CurrentStep);
        stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps, stepAndToken.Step);
        // The prefilled token is added as the pending input token.
        Assert.Single(stepAndToken.Token);
    }

    [Fact]
    public void MultipleOutput_DecodeLogits_ValidInputs()
    {
        using var f = new Fixture("magic_test_decode_batch.tflite");
        var executor = f.Executor;
        PrefillFiveTokens(executor);

        // Decode 20 tokens.
        const int decodeSteps = 20;
        int[] decodeInputs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        for (int i = 0; i < decodeSteps; i++)
        {
            // The first logit of the first candidate vs the first logit of the last candidate: different for all steps.
            CheckLogits(executor.DecodeLogits(decodeInputs), logits =>
            {
                if (!float.IsInfinity(logits[0])) Assert.NotEqual(logits[0], logits[(MaxDecodeBatchSize - 1) * VocabSize]);
            });
        }
        // The first pending tokens were ignored.
        Assert.Equal(5 + decodeSteps, executor.CurrentStep);
        var stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps, stepAndToken.Step);
        // No pending input token left with DecodeLogits.
        Assert.Empty(stepAndToken.Token);

        // Prefill once again, and see the token candidates reduced to one.
        executor.Prefill(InputTokens[..1]);
        Assert.Equal(5 + decodeSteps + 1, executor.CurrentStep);
        stepAndToken = executor.ProcessedTokens.GetNextUnprocessedToken();
        Assert.Equal(4 + decodeSteps, stepAndToken.Step);
        // The prefilled token is added as the pending input token.
        Assert.Single(stepAndToken.Token);
    }

    [Theory]
    [InlineData("greedy", false)]
    [InlineData("greedy", true)]
    [InlineData("inputs", false)]
    [InlineData("inputs", true)]
    public void MultiHeadDecodeMatchesUpstream(string mode, bool exact)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "executor",
            "magic_test_decode_batch.json")));
        var root = doc.RootElement;
        var golden = root.GetProperty("cases").GetProperty(mode).GetProperty(exact ? "builtin" : "xnnpack");
        int[] prompt = [.. root.GetProperty("prompt").EnumerateArray().Select(x => x.GetInt32())];
        int[] headInputs = [.. root.GetProperty("head_inputs").EnumerateArray().Select(x => x.GetInt32())];
        // XNNPACK's logits are matched to float rounding; the builtin kernels' to the FMA-vs-separate multiply-add
        // differences of exact mode (see ExecutorGoldenTests).
        float tol = exact ? 5e-3f : 1e-5f;
        using var f = new Fixture("magic_test_decode_batch.tflite", exact: exact);
        var executor = f.Executor;
        float[] decodeLogits = [];
        executor.PostGraphRunCallback = (signature, _, buffers) =>
        {
            if (signature == "decode") decodeLogits = buffers["logits"].AsSpan<float>()[..(MaxDecodeBatchSize * VocabSize)].ToArray();
        };
        void Check(JsonElement expected, string what)
        {
            for (int h = 0; h < MaxDecodeBatchSize; h++)
            {
                var e = expected[h];
                var ids = e.GetProperty("top_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                var values = e.GetProperty("top_logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
                for (int i = 0; i < ids.Length; i++)
                {
                    float got = decodeLogits[h * VocabSize + ids[i]];
                    Assert.True(Math.Abs(got - values[i]) <= tol + 1e-5f * Math.Abs(values[i]), $"{what} head {h} id {ids[i]}: expected {values[i]} got {got}");
                }
            }
        }
        // Greedy tokens, which must be upstream's unless the step is a near-tie in exact mode.
        void CheckTokens(int[][] tokens, JsonElement expected, string what)
        {
            Assert.Equal(MaxDecodeBatchSize, tokens.Length);
            for (int h = 0; h < MaxDecodeBatchSize; h++)
            {
                int want = expected[h].GetProperty("top_ids")[0].GetInt32();
                if (tokens[h][0] != want)
                    Assert.True(exact && Math.Abs(decodeLogits[h * VocabSize + tokens[h][0]] - decodeLogits[h * VocabSize + want]) <= tol,
                        $"{what} head {h}: token {tokens[h][0]} instead of {want}");
            }
        }

        executor.Prefill(prompt);
        int step = 0;
        if (mode == "greedy")
        {
            foreach (var expected in golden.GetProperty("steps").EnumerateArray())
            {
                var tokens = executor.Decode();
                Check(expected, $"step {step}");
                CheckTokens(tokens, expected, $"step {step}");
                step++;
            }
            return;
        }
        foreach (var expected in golden.GetProperty("steps").EnumerateArray())
        {
            executor.DecodeLogits(step == 0 ? [] : headInputs);
            Check(expected, $"step {step}");
            step++;
        }
        // A prefill after the decodes continues from head 0; its token is fed to every head by the next decode.
        executor.Prefill(prompt[..1]);
        step = 0;
        foreach (var expected in golden.GetProperty("after_prefill").EnumerateArray())
        {
            var tokens = executor.Decode();
            Check(expected, $"after prefill, step {step}");
            CheckTokens(tokens, expected, $"after prefill, step {step}");
            step++;
        }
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

        public override int VocabSize => ExecutorMultipleOutputTests.VocabSize;
    }

    /// <summary>Port addition: a session with one output candidate per head of the model decodes every head with the
    /// compiled model executor (the runtime config's output heads, BroadcastTokenCandidates on the first decode): each
    /// candidate's tokens are the head's greedy tokens of a direct executor decode.</summary>
    [Fact]
    public void SessionDecodesOneCandidatePerOutputHead()
    {
        const int outputTokens = 4;
        int[][] expected = new int[MaxDecodeBatchSize][];
        using (var direct = new Fixture("magic_test_decode_batch.tflite"))
        {
            direct.Executor.Prefill(InputTokens);
            var steps = Enumerable.Range(0, outputTokens).Select(_ => direct.Executor.Decode()).ToArray();
            for (int h = 0; h < MaxDecodeBatchSize; h++) expected[h] = [.. steps.Select(s => s[h][0])];
        }
        using var f = new Fixture("magic_test_decode_batch.tflite");
        var engine = LiteRT.LM.Engine.Engine.CreateForTesting(new IdTokenizer(), f.Executor);
        var config = SessionConfig.CreateDefault();
        config.NumOutputCandidates = MaxDecodeBatchSize;
        config.MaxOutputTokens = outputTokens;
        config.StopTokenIds = [[VocabSize - 1]];
        config.SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopK, K = 1, Temperature = 1.0f };
        var session = engine.CreateSessionAdvanced(config);
        session.RunPrefill([new InputText(string.Join(' ', InputTokens))]);
        var responses = session.RunDecode();
        Assert.Equal(MaxDecodeBatchSize, responses.Texts.Count);
        for (int h = 0; h < MaxDecodeBatchSize; h++)
        {
            Assert.Equal(expected[h], responses.TokenIds[h]);
            Assert.Equal(string.Concat(expected[h].Select(t => t + " ")), responses.Texts[h]);
        }
    }

    /// <summary>Port addition: several output candidates on a model whose decode signature has a single head fail on the
    /// first decode, like upstream (PrepareFirstDecode's RET_CHECK(decode_state_ != nullptr)).</summary>
    [Fact]
    public void SeveralCandidatesWithoutDecodeBatchFailOnDecode()
    {
        using var f = new Fixture("magic_test_none.tflite");
        f.Executor.UpdateRuntimeConfig(new RuntimeConfig { OutputHeads = 3 });
        f.Executor.Prefill(InputTokens);
        var e = Assert.ThrowsAny<LiteRtLmException>(() => f.Executor.Decode());
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains("decode_state_ != nullptr", e.Message);
    }

    // ---------------------------------------------------------------- LlmLiteRtCompiledModelExecutorLinearAttentionTest

    /// <summary>Port of the fixture: kv_cache_k_0 as a linear attention state and kv_cache_v_0 as a global value cache
    /// (sequence axis 3) in the executor metadata when <paramref name="withLinearAttentionState"/>.</summary>
    private static Fixture CreateLinearAttentionExecutor(string modelFile, bool withLinearAttentionState)
    {
        ExecutorMetadata? metadata = null;
        if (withLinearAttentionState)
        {
            metadata = new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata() };
            StateBuffer Add(string name, StateBuffer.Types.Type type)
            {
                var b = new StateBuffer
                {
                    PrefillInputName = name, PrefillOutputName = name, DecodeInputName = name, DecodeOutputName = name, Type = type,
                };
                metadata.LlmExecutorMetadata.StateBuffers.Add(b);
                return b;
            }
            Add(KeyCacheName, StateBuffer.Types.Type.LinearAttention);
            Add(ValueCacheName, StateBuffer.Types.Type.GlobalValueCache).SequenceAxis = 3;
        }
        return new Fixture(modelFile, executorMetadata: metadata);
    }

    /// <summary>Fills the state buffers with a non-zero value before each graph run, to stand in for the state left by
    /// the tokens processed before.</summary>
    private static void FillStateBuffersBeforeEachGraphRun(LlmLiteRtCompiledModelExecutor executor) =>
        executor.PreGraphRunCallback = (_, _, buffers) =>
        {
            foreach (var name in new[] { KeyCacheName, ValueCacheName })
            {
                Assert.True(buffers.ContainsKey(name), name);
                buffers[name].AsSpan<byte>()[..(int)buffers[name].PackedSize].Fill(7);
            }
        };

    /// <summary>Records the contents of the state buffers before each graph run.</summary>
    private static (Func<byte[]> Key, Func<byte[]> Value) RecordStateBuffersBeforeEachGraphRun(LlmLiteRtCompiledModelExecutor executor)
    {
        byte[] key = [], value = [];
        executor.PreGraphRunCallback = (_, _, buffers) =>
        {
            Assert.True(buffers.ContainsKey(KeyCacheName) && buffers.ContainsKey(ValueCacheName));
            key = buffers[KeyCacheName].AsSpan<byte>()[..(int)buffers[KeyCacheName].PackedSize].ToArray();
            value = buffers[ValueCacheName].AsSpan<byte>()[..(int)buffers[ValueCacheName].PackedSize].ToArray();
        };
        return (() => key, () => value);
    }

    private static void ExpectZeroKeyNonZeroValue((Func<byte[]> Key, Func<byte[]> Value) recorded)
    {
        Assert.All(recorded.Key(), b => Assert.Equal(0, b));
        Assert.Contains(recorded.Value(), b => b != 0);
    }

    [Fact]
    public void PrefillAfterResetStartsFromZeroState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        f.Executor.Decode();
        f.Executor.Reset();
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }

    [Fact]
    public void PrefillInNewContextStartsFromZeroState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        f.Executor.Decode();
        // A new conversation on a shared engine restores a new context at step 0.
        f.Executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig()));
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }

    [Fact]
    public void RestoreContextAtStepZeroStartsFromZeroState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: true);
        // A context saved before its first prefill is at step 0.
        var context = f.Executor.CloneContext();
        Assert.Equal(0, f.Executor.CurrentStep);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        f.Executor.Decode();
        // The state buffers belong to the executor and still hold the sequence that just ran; restoring the context at
        // step 0 must not continue from it.
        f.Executor.RestoreContext(context);
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }

    [Fact]
    public void PrefillAfterRewindToStepZeroStartsFromZeroState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        f.Executor.Decode();
        f.Executor.SetCurrentStep(0);
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }

    [Fact]
    public void PrefillAtNonZeroStepKeepsLinearAttentionState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        Assert.Equal(5, f.Executor.CurrentStep);
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        Assert.Contains(recorded.Key(), b => b != 0);
    }

    [Fact]
    public void PrefillAfterResetKeepsKvCacheWithoutLinearAttentionState()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_none.tflite", withLinearAttentionState: false);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        f.Executor.Decode();
        f.Executor.Reset();
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        Assert.Contains(recorded.Key(), b => b != 0);
        Assert.Contains(recorded.Value(), b => b != 0);
    }

    [Fact]
    public void PrefillAfterResetStartsFromZeroStateWithDecodeBatch()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_decode_batch.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        // Decode runs on the decode state, with one batch entry per output head.
        Assert.Equal(MaxDecodeBatchSize, f.Executor.Decode().Length);
        f.Executor.Reset();
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }

    [Fact]
    public void PrefillAfterRestoreContextAtStepZeroWithDecodeBatch()
    {
        using var f = CreateLinearAttentionExecutor("magic_test_decode_batch.tflite", withLinearAttentionState: true);
        FillStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        // Decode runs on the decode state, with one batch entry per output head.
        Assert.Equal(MaxDecodeBatchSize, f.Executor.Decode().Length);
        // Restoring a step-0 context with output_heads > 1 resets both states and triggers SelectAndCopyFrom(decode
        // state, 0) on the next Prefill, verifying that the decode state had its linear-attention buffer zeroed while
        // keeping the KV caches intact.
        f.Executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { OutputHeads = MaxDecodeBatchSize }));
        var recorded = RecordStateBuffersBeforeEachGraphRun(f.Executor);
        f.Executor.Prefill(InputTokens);
        ExpectZeroKeyNonZeroValue(recorded);
    }
}
