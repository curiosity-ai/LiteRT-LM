// Ported from runtime/executor/llm_litert_compiled_model_executor_checksum_fake_lm_test.cc: the decode, prefill, rewind
// and restore cases of FakeLmExecutorTest (DecodeAfterPrefill ... DecodeUntilTheContextFillsTheKvCache) on the checksum
// fake LMs of runtime/testdata, with upstream's FakeLmModelResources (the executor gets its executor metadata from
// them). The ring variant (checksum_fake_lm_ring.tflite) has a local KV cache that is a ring buffer of 8 entries: its
// executor metadata (FakeLmRingExecutorMetadata) lists the global and local state buffers and the window size, so the
// executor builds its state from the metadata (MetadataBasedCreate) and fills the ring-buffer local attention masks.
// The draft verification cases of the same test are in ExecutorDraftVerificationTests.
// The LoRA variant (checksum_fake_lm_lora.tflite: LoRA weight inputs and lora_param_tensor) runs with zero LoRA buffers,
// and FakeLmLoraParamTensorTest checks them in the pre-graph-run callback.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using Xunit;
using static LiteRT.LM.Tests.LlmLiteRtVerifierTests;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public sealed class ExecutorFakeLmTests
{
    /// <summary>The number of tokens that the local attention of the ring variant sees.</summary>
    private const int FakeLmWindowSize = 8;

    public enum FakeLmVariant { KvCache, Recurrent, Ring }

    public sealed record Case(string Name, string ModelFile, string? EmbedderFile = null, FakeLmVariant Variant = FakeLmVariant.KvCache)
    {
        public override string ToString() => Name;
    }

    public static IEnumerable<object[]> Cases() =>
    [
        [new Case("TokenInput", "checksum_fake_lm.tflite")],
        [new Case("TokenInputWithoutVerify", "checksum_fake_lm_no_verify.tflite")],
        [new Case("TokenInputWithLoraParamTensor", "checksum_fake_lm_lora.tflite")],
        [new Case("TokenInputWithInvalidVerify", "checksum_fake_lm_invalid_verify.tflite")],
        [new Case("EmbeddingInput", "checksum_fake_lm_embedding_input.tflite", "checksum_fake_lm_embedder.tflite")],
        [new Case("RecurrentState", "checksum_fake_lm_recurrent.tflite", Variant: FakeLmVariant.Recurrent)],
        [new Case("RingBufferLocalKvCache", "checksum_fake_lm_ring.tflite", Variant: FakeLmVariant.Ring)],
    ];

    /// <summary>Port of <c>FakeLmNextToken</c>: the token that the fake LM <paramref name="variant"/> predicts.</summary>
    private static int FakeLmNextToken(IReadOnlyList<int> context, FakeLmVariant variant)
    {
        int size = context.Count, sum = context.Sum();
        int checksum = sum + size - 1;
        switch (variant)
        {
            case FakeLmVariant.Recurrent:
                // The state holds the sum of the tokens, and that sum with one more for every token.
                checksum += sum + (sum + size);
                break;
            case FakeLmVariant.Ring:
                checksum += 3 * context.Skip(size - Math.Min(size, FakeLmWindowSize)).Sum();
                break;
        }
        return checksum % VocabSize;
    }

    /// <summary>Port of <c>FakeLmRingExecutorMetadata</c>.</summary>
    private static ExecutorMetadata FakeLmRingExecutorMetadata()
    {
        var metadata = new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata() };
        var llm = metadata.LlmExecutorMetadata;
        void AddStateBuffer(string name, StateBuffer.Types.Type type) => llm.StateBuffers.Add(new StateBuffer
        {
            PrefillInputName = name, PrefillOutputName = name, DecodeInputName = name, DecodeOutputName = name, Type = type, SequenceAxis = 2,
        });
        AddStateBuffer("kv_cache_k_0", StateBuffer.Types.Type.GlobalKeyCache);
        AddStateBuffer("kv_cache_v_0", StateBuffer.Types.Type.GlobalValueCache);
        AddStateBuffer("kv_cache_local_k_0", StateBuffer.Types.Type.LocalKeyCache);
        AddStateBuffer("kv_cache_local_v_0", StateBuffer.Types.Type.LocalValueCache);
        llm.AttentionMaskSettings = new AttentionMaskSettings { SlidingWindowSize = FakeLmWindowSize };
        return metadata;
    }

    /// <summary>Port of <c>FakeLmModelResources</c>: a fake LM as the prefill/decode model, optionally the fake embedder,
    /// and executor metadata.</summary>
    private sealed class FakeLmModelResources(Model model, Model? embedder, ExecutorMetadata? executorMetadata) : ModelResources
    {
        public override bool HasTFLiteModel(LlmModelType modelType) =>
            modelType == LlmModelType.TfLitePrefillDecode || (modelType == LlmModelType.TfLiteEmbedder && embedder is not null);

        public override Model GetTFLiteModel(LlmModelType modelType) => modelType switch
        {
            LlmModelType.TfLitePrefillDecode => model,
            LlmModelType.TfLiteEmbedder when embedder is not null => embedder,
            _ => throw LiteRtLmException.NotFound("The fake LM bundle has no such model."),
        };

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("The fake LM has no tokenizer.");

        public override LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("The fake LM has no LLM metadata.");

        public override ExecutorMetadata GetExecutorMetadata() =>
            executorMetadata ?? throw LiteRtLmException.Unimplemented("The fake LM has no executor metadata.");

        protected override void Dispose(bool disposing)
        {
            model.Dispose();
            embedder?.Dispose();
        }
    }

    private sealed class Fixture : IDisposable
    {
        private readonly LiteRT.Environment _env = LiteRT.Environment.Create();
        private readonly FakeLmModelResources _resources;
        private readonly EmbeddingLookupManager? _embeddingLookup;
        private readonly FakeLmVariant _variant;
        public readonly LlmLiteRtCompiledModelExecutor Executor;
        public List<int> Context = [];

        public Fixture(Case c)
        {
            _variant = c.Variant;
            _resources = new FakeLmModelResources(Model.CreateFromFile(FakeLmModelPath(c.ModelFile)),
                c.EmbedderFile is null ? null : Model.CreateFromFile(FakeLmModelPath(c.EmbedderFile)),
                c.Variant == FakeLmVariant.Ring ? FakeLmRingExecutorMetadata() : null);
            // Port note: upstream's executor initializes the embedding lookups of its resources
            // (InitializeAuxiliaryExecutorComponents); the port's engine does it before creating the executor.
            (_embeddingLookup, _) = ExecutorUtils.InitializeEmbeddingLookups(_env, _resources);
            Executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1 }, _env,
                _resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode), _embeddingLookup, resources: _resources);
        }

        public void Prefill(params int[] tokens)
        {
            Executor.Prefill(tokens);
            Context.AddRange(tokens);
        }

        public void DecodeAndExpectFakeLmTokens(int numSteps)
        {
            for (int step = 0; step < numSteps; step++)
            {
                Assert.Equal(Context.Count, Executor.CurrentStep);
                var output = Executor.Decode(null, null);
                Assert.Single(output);
                Assert.Single(output[0]);
                Assert.True(FakeLmNextToken(Context, _variant) == output[0][0], $"Context size: {Context.Count}");
                Context.Add(output[0][0]);
            }
            Assert.Equal(Context.Count, Executor.CurrentStep);
        }

        public void Rewind(int step)
        {
            Executor.SetCurrentStep(step);
            Context.RemoveRange(step, Context.Count - step);
        }

        /// <summary>Whether SetCurrentStep alone brings the model back (not for a recurrent state).</summary>
        public bool RewindsByMovingTheStep => _variant != FakeLmVariant.Recurrent;

        public void Dispose()
        {
            Executor.Dispose();
            _embeddingLookup?.Dispose();
            _resources.Dispose();
        }
    }

    /// <summary>FakeLmLoraParamTensorTest.ZeroLoraBuffersFillLoraParamTensorRange: running a LoRA-capable model without
    /// an active LoRA binds zero LoRA weight buffers and fills lora_param_tensor with the channel range on every prefill
    /// and decode pass.</summary>
    [Fact]
    public void ZeroLoraBuffersFillLoraParamTensorRange()
    {
        using var f = new Fixture(new Case("TokenInputWithLoraParamTensor", "checksum_fake_lm_lora.tflite"));
        int prefillChecks = 0, decodeChecks = 0;
        f.Executor.PreGraphRunCallback = (signatureName, _, tensorBuffers) =>
        {
            Assert.True(tensorBuffers.TryGetValue("lora_param_tensor", out var param));
            // Element 0 is the start index (0); the rest are the largest non-rank extent across LoRA inputs:
            // max(4 * 16, 48) = 64.
            Assert.Equal([0, 64, 64, 64, 64, 64, 64], param!.AsSpan<int>()[..(int)(param.PackedSize / 4)].ToArray());
            foreach (string weightName in new[] { "key_w_prime_left_0", "query_w_prime_right_0" })
            {
                Assert.True(tensorBuffers.TryGetValue(weightName, out var weight), weightName);
                Assert.All(weight!.AsSpan<ushort>()[..(int)(weight.PackedSize / 2)].ToArray(), v => Assert.Equal(0, v));
            }
            if (signatureName == "decode") ++decodeChecks;
            else ++prefillChecks;
        };
        f.Prefill(3, 1, 4);
        var outputTokens = f.Executor.Decode(null, null);
        Assert.True(prefillChecks > 0);
        Assert.True(decodeChecks > 0);
        // Zeroed LoRA weights leave the base model's checksum output intact.
        Assert.Equal(FakeLmNextToken([3, 1, 4], FakeLmVariant.KvCache), Assert.Single(Assert.Single(outputTokens)));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefill(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        f.DecodeAndExpectFakeLmTokens(6);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefillOfSeveralChunks(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill([.. Enumerable.Range(0, 21).Select(i => (7 * i + 2) % VocabSize)]);
        f.DecodeAndExpectFakeLmTokens(4);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefillThatFollowsPrefill(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        f.Prefill(1, 5, 9, 2, 6);
        f.DecodeAndExpectFakeLmTokens(3);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefillThatFollowsDecode(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        f.DecodeAndExpectFakeLmTokens(2);
        f.Prefill(1, 5, 9, 2, 6);
        f.DecodeAndExpectFakeLmTokens(3);
    }

    /// <summary>By then the ring of the ring variant has wrapped, so the rows that pad the prefill overwrite tokens in it.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefillThatFollowsALongDecode(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4);
        f.DecodeAndExpectFakeLmTokens(20);
        f.Prefill(1, 5, 9);
        f.DecodeAndExpectFakeLmTokens(3);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterRewind(Case c)
    {
        using var f = new Fixture(c);
        // Moving the step doesn't bring back a recurrent state (GTEST_SKIP upstream).
        if (!f.RewindsByMovingTheStep) return;
        f.Prefill(3, 1, 4, 1, 5, 9);
        f.DecodeAndExpectFakeLmTokens(4);
        // Rewinding into the decoded tokens leaves stale KV cache entries behind the new step, which the mask hides.
        f.Rewind(8);
        f.DecodeAndExpectFakeLmTokens(3);
        // Rewinding into the prefilled tokens.
        f.Rewind(3);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterPrefillThatFollowsRewind(Case c)
    {
        using var f = new Fixture(c);
        if (!f.RewindsByMovingTheStep) return;
        f.Prefill(3, 1, 4, 1, 5, 9);
        f.DecodeAndExpectFakeLmTokens(2);
        // The rewind makes the first decoded token pending again.
        f.Rewind(7);
        f.Prefill(2, 6);
        f.DecodeAndExpectFakeLmTokens(2);
        // The rewind makes a prefilled token pending again; a single-token prefill only processes that pending token.
        f.Rewind(3);
        f.Prefill(5);
        f.DecodeAndExpectFakeLmTokens(2);
    }

    /// <summary>Restoring a saved context brings every variant back: it holds the state that later tokens overwrite in
    /// place (the recurrent state, the wrapped ring).</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeAfterRestoreContext(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4, 1, 5, 9);
        f.DecodeAndExpectFakeLmTokens(2);
        var savedContext = f.Executor.SaveContext();
        var savedTokens = new List<int>(f.Context);
        f.DecodeAndExpectFakeLmTokens(20);
        f.Executor.RestoreContext(savedContext);
        f.Context = savedTokens;
        f.DecodeAndExpectFakeLmTokens(4);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DecodeUntilTheContextFillsTheKvCache(Case c)
    {
        using var f = new Fixture(c);
        f.Prefill(3, 1, 4, 1, 5, 9, 2, 6, 5, 3);
        // Ends with kFakeLmContextSize tokens in the context, the last one pending.
        f.DecodeAndExpectFakeLmTokens(ContextSize - 10);
    }
}
