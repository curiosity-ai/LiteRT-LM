// Ported from runtime/executor/llm_litert_compiled_model_executor_mrope_test.cc (the static executor test; its in-code
// models are written by tools/golden/make_mrope_test_models.py to tests/golden/executor_mrope) and the mRoPE tests of
// runtime/executor/litert_compiled_model_executor_utils_test.cc (ComputeMropePositions, GetModelSignatures...).
//
// Also tests of the port for prefills / decodes that take their embeddings from the inputs (models with an embeddings
// input but no embedding lookup: GetEmbeddingsFromInputs / PopulateLastTokenEmbedding / GetTokenToDecode), which no
// upstream test covers, on the same fake LM.
//
// LlmLiteRtCompiledModelExecutorDynamicMropeTest runs the dynamic-shape executor (CreateDynamic) on the model that
// BuildFakeDynamicMropeLmBuffer() builds (fake_dynamic_mrope_lm.tflite, from the same tool).
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Vision;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ExecutorMropeTests
{
    private const int Vis = MultiModalSpecialTokens.Vision;

    // ---- litert_compiled_model_executor_utils_test.cc ----

    [Fact]
    public void GetModelSignaturesFromInputOutputNamesMropePos()
    {
        var signatures = ExecutorUtils.GetModelSignaturesFromInputOutputNames(
            ["input_pos", "mrope_pos", "mask", "embeddings", "per_layer_embeddings"], ["logits"]);
        Assert.Equal("input_pos", signatures.InputPositions);
        Assert.Equal("mrope_pos", signatures.InputMropePositions);
        Assert.Equal("embeddings", signatures.InputEmbeddings);
        Assert.Equal("per_layer_embeddings", signatures.InputPerLayerEmbeddings);
        Assert.Equal("logits", signatures.OutputLogits);
    }

    private static MropePosition P(int t, int h, int w) => new(t, h, w);

    [Fact]
    public void ComputeMropePositionsTextOnly()
    {
        var res = ExecutorUtils.ComputeMropePositions([10, 20, 30, 40], [], 0, 0);
        Assert.Equal([P(0, 0, 0), P(1, 1, 1), P(2, 2, 2), P(3, 3, 3)], res.Positions);
        Assert.Equal([0, 0, 0, 0], res.DeltasAfterStep);
        Assert.Equal(4, res.NextRopePos);
    }

    [Fact]
    public void ComputeMropePositionsSingleImageMatchesHF()
    {
        int[] tokens = [1, 2, 3, Vis, Vis, Vis, Vis, Vis, Vis, 4, 5, 6, 7];
        var res = ExecutorUtils.ComputeMropePositions(tokens, [new VisionGridSize(2, 3)], 0, 0);
        Assert.Equal([P(0, 0, 0), P(1, 1, 1), P(2, 2, 2), P(3, 3, 3), P(3, 3, 4), P(3, 3, 5), P(3, 4, 3), P(3, 4, 4), P(3, 4, 5),
            P(6, 6, 6), P(7, 7, 7), P(8, 8, 8), P(9, 9, 9)], res.Positions);
        // HF get_rope_index: llm_positions.max() + 1 - 13 = 10 - 13 = -3.
        Assert.Equal(10, res.NextRopePos);
        Assert.Equal(-3, res.DeltasAfterStep[^1]);
        Assert.Equal(0, res.DeltasAfterStep[2]);
        Assert.Equal(-3, res.DeltasAfterStep[8]);
    }

    [Fact]
    public void ComputeMropePositionsMultiImageAndVideoFramePairs()
    {
        int[] tokens = [1, 2, Vis, Vis, Vis, Vis, Vis, Vis, 3, 4, Vis, Vis, Vis, Vis, 5, Vis, Vis, Vis, Vis, 6, 7, 8];
        var res = ExecutorUtils.ComputeMropePositions(tokens, [new VisionGridSize(2, 3), new VisionGridSize(2, 2), new VisionGridSize(2, 2)], 0, 0);
        Assert.Equal(15, res.NextRopePos);
        Assert.Equal(-7, res.DeltasAfterStep[^1]);
        Assert.Equal(P(7, 7, 7), res.Positions[10]);
        Assert.Equal(P(7, 8, 8), res.Positions[13]);
        Assert.Equal(P(9, 9, 9), res.Positions[14]);
        Assert.Equal(P(10, 10, 10), res.Positions[15]);
        Assert.Equal(P(10, 11, 11), res.Positions[18]);
        Assert.Equal(P(12, 12, 12), res.Positions[19]);
        Assert.Equal(P(14, 14, 14), res.Positions[21]);
    }

    [Fact]
    public void ComputeMropePositionsMultiTurnContinuation()
    {
        var turn1 = ExecutorUtils.ComputeMropePositions([1, Vis, Vis, Vis, Vis, 2], [new VisionGridSize(2, 2)], 0, 0);
        Assert.Equal(4, turn1.NextRopePos);
        Assert.Equal(-2, turn1.DeltasAfterStep[^1]);
        var turn2 = ExecutorUtils.ComputeMropePositions([10, Vis, Vis, Vis, Vis, 11], [new VisionGridSize(2, 2)], 8, 6);
        Assert.Equal([P(6, 6, 6), P(7, 7, 7), P(7, 7, 8), P(7, 8, 7), P(7, 8, 8), P(9, 9, 9)], turn2.Positions);
        Assert.Equal(10, turn2.NextRopePos);
        Assert.Equal(-4, turn2.DeltasAfterStep[^1]);
    }

    [Fact]
    public void ComputeMropePositionsSentinelOrMismatchedGridDoesNotShiftLaterRuns()
    {
        var res = ExecutorUtils.ComputeMropePositions([Vis, Vis, 10, Vis, Vis, Vis, Vis], [new VisionGridSize(0, 0), new VisionGridSize(2, 2)], 0, 0);
        Assert.Equal([P(0, 0, 0), P(1, 1, 1), P(2, 2, 2), P(3, 3, 3), P(3, 3, 4), P(3, 4, 3), P(3, 4, 4)], res.Positions);
        Assert.Equal(5, res.NextRopePos);
    }

    // ---- llm_litert_compiled_model_executor_mrope_test.cc ----

    private const int ContextSize = 32;

    private sealed record CapturedRun(string SignatureName, int[] InputPos, int[] MropePos);

    private static string Model(string name) => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "executor_mrope", name);

    private static ExecutorInputs MakeVisionInputs(int[] tokens, VisionGridSize[] gridSizes)
    {
        int numVisionTokens = gridSizes.Sum(g => g.Height * g.Width);
        if (numVisionTokens == 0) return new ExecutorInputs(tokens);
        var emb = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, numVisionTokens, 1])));
        emb.AsSpan<float>().Fill(1.0f);
        return new ExecutorInputs(tokens, new ExecutorVisionData(emb) { VisionGridSizes = gridSizes });
    }

    [Fact]
    public void ChunkedVisionPrefillDecodeRollbackAndReset()
    {
        var env = LiteRT.Environment.Create();
        var embedder = LiteRT.Model.CreateFromFile(Model("windowed_cast_embedder_1.tflite"));
        var embeddingLookup = EmbeddingLookupManager.Create(env, embedder, fullySupportsMultiModal: true);
        var lm = LiteRT.Model.CreateFromFile(Model("fake_mrope_lm.tflite"));
        using var executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1 }, env, lm,
            embeddingLookup);
        executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = SamplerParamsUtil.GreedySamplerParams() }));
        var runs = new List<CapturedRun>();
        executor.PreGraphRunCallback = (signature, _, buffers) =>
        {
            Assert.True(buffers.ContainsKey("input_pos"), signature);
            Assert.True(buffers.ContainsKey("mrope_pos"), signature);
            runs.Add(new CapturedRun(signature, buffers["input_pos"].AsSpan<int>().ToArray(), buffers["mrope_pos"].AsSpan<int>().ToArray()));
        };

        // 1 text token + 2x3 image + 1 trailing text token = 8 tokens, in two prefill_4 chunks; step 7 (token 2) is held as
        // pending_mrope_pos {4, 4, 4} with mrope_position_delta = 4 - 7 = -3.
        executor.Prefill(MakeVisionInputs([1, Vis, Vis, Vis, Vis, Vis, Vis, 2], [new VisionGridSize(2, 3)]));
        Assert.Equal(2, runs.Count);
        Assert.Equal("prefill_4", runs[0].SignatureName);
        Assert.Equal([0, 1, 2, 0], runs[0].InputPos);
        Assert.Equal([0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 2, 0], runs[0].MropePos);
        Assert.Equal("prefill_4", runs[1].SignatureName);
        Assert.Equal([3, 4, 5, 6], runs[1].InputPos);
        Assert.Equal([1, 1, 1, 1, 1, 2, 2, 2, 3, 1, 2, 3], runs[1].MropePos);

        // Decode 2 tokens: step 7 uses pending_mrope_pos {4, 4, 4}; step 8 uses step + delta = 5.
        executor.Decode();
        executor.Decode();
        Assert.Equal(4, runs.Count);
        Assert.Equal("decode", runs[2].SignatureName);
        Assert.Equal([7], runs[2].InputPos);
        Assert.Equal([4, 4, 4], runs[2].MropePos);
        Assert.Equal("decode", runs[3].SignatureName);
        Assert.Equal([8], runs[3].InputPos);
        Assert.Equal([5, 5, 5], runs[3].MropePos);

        // Multi-turn: a 2x2 image + 1 text token after the pending decoded token at step 9 (rope 6).
        runs.Clear();
        executor.Prefill(MakeVisionInputs([Vis, Vis, Vis, Vis, 3], [new VisionGridSize(2, 2)]));
        executor.Decode();
        Assert.Equal(3, runs.Count);
        Assert.Equal("prefill_4", runs[0].SignatureName);
        Assert.Equal([9, 10, 11, 12], runs[0].InputPos);
        Assert.Equal([6, 7, 7, 7, 6, 7, 7, 8, 6, 7, 8, 7], runs[0].MropePos);
        Assert.Equal("prefill_4", runs[1].SignatureName);
        Assert.Equal([13, 0, 0, 0], runs[1].InputPos);
        Assert.Equal([7, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0], runs[1].MropePos);
        Assert.Equal("decode", runs[2].SignatureName);
        Assert.Equal([14], runs[2].InputPos);
        Assert.Equal([9, 9, 9], runs[2].MropePos);

        // Lazy rollback: stepping back to 6 then up to 8 keeps the deltas until RollBackProcessedTokens runs.
        executor.SetCurrentStep(6);
        executor.SetCurrentStep(8);
        runs.Clear();
        executor.Prefill(MakeVisionInputs([1, 2], []));
        executor.Decode();
        Assert.Equal(2, runs.Count);
        Assert.Equal("prefill_4", runs[0].SignatureName);
        Assert.Equal([7, 8, 0, 0], runs[0].InputPos);
        Assert.Equal([4, 5, 0, 0, 4, 5, 0, 0, 4, 5, 0, 0], runs[0].MropePos);
        Assert.Equal("decode", runs[1].SignatureName);
        Assert.Equal([9], runs[1].InputPos);
        Assert.Equal([6, 6, 6], runs[1].MropePos);

        // SaveContext / RestoreContext preserves the mRoPE delta and history.
        var saved = executor.SaveContext();
        executor.Reset();
        executor.RestoreContext(saved);
        runs.Clear();
        executor.Decode();
        Assert.Single(runs);
        Assert.Equal("decode", runs[0].SignatureName);
        Assert.Equal([10], runs[0].InputPos);
        Assert.Equal([7, 7, 7], runs[0].MropePos);

        // Speculative draft verification is explicitly guarded for mRoPE models.
        Assert.False(executor.SupportsDraftVerification);
        Assert.Equal(StatusCode.Unimplemented, Assert.ThrowsAny<LiteRtLmException>(() => executor.VerifyDraft([1])).Code);

        // Reset clears mrope_position_delta back to 0.
        runs.Clear();
        executor.Reset();
        executor.Prefill(MakeVisionInputs([1, 2], []));
        executor.Decode();
        Assert.Equal(2, runs.Count);
        Assert.Equal("prefill_4", runs[0].SignatureName);
        Assert.Equal([0, 0, 0, 0], runs[0].InputPos);
        Assert.Equal(new int[12], runs[0].MropePos);
        Assert.Equal("decode", runs[1].SignatureName);
        Assert.Equal([1], runs[1].InputPos);
        Assert.Equal([1, 1, 1], runs[1].MropePos);
    }

    [Fact]
    public void DynamicSingleTokenPendingUnchunkedAndChunkedPrefill()
    {
        var env = LiteRT.Environment.Create();
        foreach (int prefillChunkSize in new[] { 0, 4 })
        {
            var lm = LiteRT.Model.CreateFromFile(Model("fake_dynamic_mrope_lm.tflite"));
            using var executor = LlmLiteRtCompiledModelExecutor.CreateDynamic(
                new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1, PrefillChunkSize = prefillChunkSize }, env, lm);
            executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = SamplerParamsUtil.GreedySamplerParams() }));
            var runs = new List<CapturedRun>();
            executor.PreGraphRunCallback = (signature, _, buffers) =>
            {
                Assert.True(buffers.ContainsKey("input_pos"), signature);
                Assert.True(buffers.ContainsKey("mrope_pos"), signature);
                runs.Add(new CapturedRun(signature, buffers["input_pos"].AsSpan<int>().ToArray(), buffers["mrope_pos"].AsSpan<int>().ToArray()));
            };

            // 1. A single-token prefill into an empty context sets pending_mrope_pos {0, 0, 0} without running the prefill,
            // then Decode() consumes it.
            executor.Prefill(MakeVisionInputs([1], []));
            Assert.Empty(runs);
            executor.Decode();
            var run = Assert.Single(runs);
            Assert.Equal("decode", run.SignatureName);
            Assert.Equal([0], run.InputPos);
            Assert.Equal([0, 0, 0], run.MropePos);

            // 2. Reset, then prefill 1 text + 2x3 image + 1 text (8 tokens) and decode.
            executor.Reset();
            runs.Clear();
            executor.Prefill(MakeVisionInputs([1, Vis, Vis, Vis, Vis, Vis, Vis, 2], [new VisionGridSize(2, 3)]));
            executor.Decode();
            executor.Decode();
            // The last 2 runs are decodes at physical steps 7 (rope 4) and 8 (rope 5).
            Assert.True(runs.Count >= 3);
            var dec1 = runs[^2];
            var dec2 = runs[^1];
            Assert.Equal("decode", dec1.SignatureName);
            Assert.Equal([7], dec1.InputPos);
            Assert.Equal([4, 4, 4], dec1.MropePos);
            Assert.Equal("decode", dec2.SignatureName);
            Assert.Equal([8], dec2.InputPos);
            Assert.Equal([5, 5, 5], dec2.MropePos);

            // 3. A rewind and a return to the max step keep mrope_position_delta (-3).
            int maxStep = executor.CurrentStep;
            executor.SetCurrentStep(6);
            executor.SetCurrentStep(maxStep);
            runs.Clear();
            executor.Decode();
            run = Assert.Single(runs);
            Assert.Equal([9], run.InputPos);
            Assert.Equal([6, 6, 6], run.MropePos);
        }
    }

    /// <summary>The dynamic executor's KV cache grows with the prefills and decodes (LitertState::Resize,
    /// kv_increment_size), and the prefill runs of a chunked prefill are as long as the chunks. The model is the fake
    /// dynamic LM with has_rank set: without it (upstream's buffer) LiteRT's model types are the static shapes, so the
    /// executor sees no dynamic dimension (CompiledModel::GetInputTensorType).</summary>
    [Fact]
    public void DynamicKvCacheGrowsWithTheContext()
    {
        var env = LiteRT.Environment.Create();
        var lm = LiteRT.Model.CreateFromFile(Model("fake_dynamic_mrope_lm_ranked.tflite"));
        using var executor = LlmLiteRtCompiledModelExecutor.CreateDynamic(
            new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1, PrefillChunkSize = 4, KvIncrementSize = 8 }, env, lm);
        executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = SamplerParamsUtil.GreedySamplerParams() }));
        var runs = new List<(string Signature, int Tokens, int[] Mask, int[] KvCache)>();
        executor.PreGraphRunCallback = (signature, _, buffers) => runs.Add((signature, buffers["input_pos"].TensorType.Layout.Dimensions[0],
            buffers["mask"].TensorType.Layout.Dimensions.ToArray(), buffers["kv_cache_k_0"].TensorType.Layout.Dimensions.ToArray()));
        Assert.Equal(1, executor.NumEntries);
        // 6 tokens in chunks of 4 and 2: the first chunk runs 3 tokens (the 4th is pending) into a cache of 3 entries,
        // the second the pending token and 1 more into a cache of 3 + 2.
        executor.Prefill(MakeVisionInputs([1, 2, 3, 1, 2, 3], []));
        Assert.Equal(2, runs.Count);
        Assert.Equal(("prefill", 3), (runs[0].Signature, runs[0].Tokens));
        Assert.Equal([1, 1, 3, 3], runs[0].Mask);
        Assert.Equal([1, 1, 3, 1], runs[0].KvCache);
        Assert.Equal(("prefill", 2), (runs[1].Signature, runs[1].Tokens));
        Assert.Equal([1, 1, 2, 5], runs[1].Mask);
        Assert.Equal([1, 1, 5, 1], runs[1].KvCache);
        Assert.Equal(5, executor.NumEntries);
        // Decodes at steps 5..13: the full cache grows by 8 at step 5.
        runs.Clear();
        for (int i = 0; i < 9; i++) executor.Decode();
        Assert.All(runs, r => Assert.Equal("decode", r.Signature));
        Assert.Equal([1, 1, 1, 13], runs[0].Mask);
        Assert.Equal([1, 1, 13, 1], runs[0].KvCache);
        Assert.Equal([1, 1, 13, 1], runs[7].KvCache);
        Assert.Equal([1, 1, 21, 1], runs[8].KvCache);
        Assert.Equal([1, 1, 1, 21], runs[8].Mask);
        Assert.Equal(21, executor.NumEntries);
        Assert.Equal(15, executor.CurrentStep);
        // A reset starts over from one entry.
        executor.Reset();
        Assert.Equal(1, executor.NumEntries);
    }

    // ---- Embeddings from the inputs (no embedding lookup) ----

    private static ExecutorInputs VisionInputs(int[] tokens, float[] embeddings)
    {
        var emb = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, embeddings.Length, 1])));
        embeddings.CopyTo(emb.AsSpan<float>());
        return new ExecutorInputs(tokens, new ExecutorVisionData(emb));
    }

    [Fact]
    public void PrefillAndDecodeTakeTheEmbeddingsOfTheInputsWithoutAnEmbeddingLookup()
    {
        var env = LiteRT.Environment.Create();
        var lm = LiteRT.Model.CreateFromFile(Model("fake_mrope_lm.tflite"));
        using var executor = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { MaxNumTokens = ContextSize, NumThreads = 1 }, env, lm);
        executor.RestoreContext(LlmLiteRtCompiledModelExecutor.CreateContext(new RuntimeConfig { SamplerParams = SamplerParamsUtil.GreedySamplerParams() }));
        var embeddingInputs = new List<(string Signature, float[] Embeddings)>();
        executor.PreGraphRunCallback = (signature, _, buffers) => embeddingInputs.Add((signature, buffers["embeddings"].AsSpan<float>().ToArray()));

        // Text-only prompts have no embeddings to take.
        var e = Assert.ThrowsAny<LiteRtLmException>(() => executor.Prefill(new ExecutorInputs([1, 2])));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Equal("No embeddings found in inputs.", e.Message);
        executor.Reset();
        embeddingInputs.Clear();

        // The prefill copies the inputs' embeddings into its buffer from the start (CopyOrAssignTensorBuffer); the last
        // token, held for the next step, takes the last of the num_tokens chunks.
        executor.Prefill(VisionInputs([Vis, Vis, Vis, Vis], [1, 2, 3, 4]));
        Assert.Single(embeddingInputs);
        Assert.Equal("prefill_4", embeddingInputs[0].Signature);
        Assert.Equal([1f, 2f, 3f, 4f], embeddingInputs[0].Embeddings);
        executor.Decode();
        Assert.Equal("decode", embeddingInputs[1].Signature);
        Assert.Equal([4f], embeddingInputs[1].Embeddings);

        // The sampled token has no embedding, and there is no lookup to give it one.
        e = Assert.ThrowsAny<LiteRtLmException>(() => executor.Decode());
        Assert.Equal(StatusCode.FailedPrecondition, e.Code);
        Assert.Equal("Decode requires embedding_lookup_ when input_embeddings are used, but embedding_lookup_ is null.", e.Message);

        // A decode with embeddings in its inputs replaces the pending token with them.
        executor.DecodeLogits(VisionInputs([], [7]));
        Assert.Equal("decode", embeddingInputs[2].Signature);
        Assert.Equal([7f], embeddingInputs[2].Embeddings);
    }
}
