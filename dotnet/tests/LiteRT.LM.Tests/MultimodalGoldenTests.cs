// Golden tests of image and audio input through the Conversation API against upstream's engine (litert-lm-api, CPU),
// recorded by tools/golden/make_multimodal_golden.py on tests/golden/multimodal/multimodal_test.litertlm (Gemma 3n-style)
// and by tools/golden/make_multimodal_gemma4_golden.py on tests/golden/multimodal_gemma4 (Gemma 4-style: patchified
// images through a multi-signature ViT with positions_xy, Gemma 4 audio config, visual token budgets) and
// tests/golden/multimodal_generic (generic model with custom media tokens and log-mel config), tests/golden/multimodal_minicpmv
// (MiniCPM-V-4: sliced images through a fused encoder without an adapter), tests/golden/multimodal_fastvlm (FastVLM) and
// tests/golden/multimodal_qwen4 (Qwen 4: merged super-patches, temporal frame pairs, video items, 3D mRoPE positions) and
// tests/golden/multimodal_lfm2 (LFM2-VL: fixed-size patchified images without positions, a single-input encoder) and
// tests/golden/multimodal_gemma4_merged (Gemma 4 with merge_patches and skip_mel_spectrogram_extraction)
// (see the READMEs there): per turn the rendered prompt, the reply and the token count, or the engine's error; for the cases with
// `executor_runs`, every LLM signature run's inputs (input_pos, embeddings, per-layer embeddings, mask) and the decode
// logits, from the engine debugger's tensor dumps.
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class MultimodalGoldenTests
{
    /// <summary>The golden sets: tests/golden/&lt;set&gt;/&lt;set&gt;.json (the Gemma 3n-style, Gemma 4-style and generic-model test
    /// models).</summary>
    private static readonly string[] Sets = ["multimodal", "multimodal_gemma4", "multimodal_generic", "multimodal_minicpmv", "multimodal_fastvlm", "multimodal_qwen4", "multimodal_lfm2", "multimodal_gemma4_merged"];

    private static readonly Dictionary<string, JsonObject> Goldens = Sets.ToDictionary(s => s,
        s => (JsonObject)JsonNode.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", s, s + ".json")))!);

    /// <summary>
    /// The decode logits may differ from the engine's by this much relative to the step's logits (max |logit|, 30 to 50
    /// here). Measured: at most 3.1e-5 absolute (1.2e-5 on logits below 1), 6e-7 relative. The engine's LLM runs on its
    /// CPU accelerator (YNNPACK); on the engine's own inputs, ai-edge-litert's XNNPACK is up to 2.7e-5 off its logits and
    /// the builtin kernels 3.4e-5, so a per-logit bound would be below the kernels' rounding noise.
    /// </summary>
    private const double LogitTolerance = 1e-5;

    /// <summary>The largest logit gap between the engine's top choice and the port's that a near-tie may hide.</summary>
    private const double NearTieTolerance = 5e-3;

    /// <summary>
    /// How far the port's image / audio embedding rows may be from the engine's, relative to max(1, |value|): zero, they
    /// are bit-exact like every other row. They used to differ by up to 1.5e-5 because the engine runs the vision /
    /// audio encoders and adapters through XNNPACK; since the LiteRT port's default mode reproduces XNNPACK's
    /// AVERAGE_POOL_2D / FULLY_CONNECTED / depthwise / TANH / GELU arithmetic they match on all three model sets. The
    /// encoders' inputs, the log-mel spectrograms, are the engine's bit for bit as well (EngineLogMelGoldenTests).
    /// </summary>
    private const double MultimodalEmbeddingTolerance = 0;

    /// <summary>-0.7 * FLT_MAX, the masked value of the attention mask.</summary>
    private const float MaskedValue = -0.7f * float.MaxValue;

    public static IEnumerable<object[]> Cases() =>
        Sets.SelectMany(set => ((JsonArray)Goldens[set]["cases"]!).Select(c => new object[] { set, (string)c!["name"]! }));

    private static JsonObject Case(string set, string name) => (JsonObject)((JsonArray)Goldens[set]["cases"]!).First(c => (string)c!["name"]! == name)!;

    /// <summary>One LLM signature run: its inputs before it ran (and the rows whose token is an image / audio
    /// placeholder) and its logits.</summary>
    internal sealed record Run(string Signature, int Step, int[] InputPos, int[] EmbeddingsShape, float[] Embeddings, int[] PerLayerShape,
        float[] PerLayer, int[] MaskAttendedColumns, bool MaskOtherwiseMasked, HashSet<int> MultimodalRows, int[]? MropePos)
    {
        public float[]? Logits { get; set; }
    }

    /// <summary>
    /// The conversation through the port, end to end: rendered prompts, replies, token counts and errors as the engine
    /// produced them. For the cases with executor runs, the conversation is also run with the engine's image / audio
    /// embeddings (see <see cref="MultimodalEmbeddingTolerance"/>) put in the LLM's inputs, so that every input of every
    /// LLM run is compared with the engine's exactly and the logits within <see cref="LogitTolerance"/>.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string set, string name)
    {
        var c = Case(set, name);
        if (((JsonArray)c["turns"]!).Any(t => t!["executor_runs"] is JsonArray)) RunConversation(Goldens[set], c, withEngineEmbeddings: true);
        RunConversation(Goldens[set], c, withEngineEmbeddings: false);
    }

    private static void RunConversation(JsonObject golden, JsonObject c, bool withEngineEmbeddings)
    {
        string name = (string)c["name"]! + (withEngineEmbeddings ? " (engine embeddings)" : "");
        // "multimodal": vision and audio backends; "vision": a vision backend only (models without audio sections).
        string kind = (string)c["engine"]!;
        using var engine = Engine.Engine.Create(new EngineSettings
        {
            ModelPath = Path.Combine(TestData.Root, (string)golden["model"]!),
            MaxNumTokens = (int)c["max_num_tokens"]!,
            VisionBackend = kind is "multimodal" or "vision" ? Backend.Cpu : null,
            AudioBackend = kind == "multimodal" ? Backend.Cpu : null,
        });
        // The session config the Python binding builds for SamplerConfig(**sampler).
        var sampler = (JsonObject)c["sampler"]!;
        float Get(string key, float dflt) => sampler[key] is JsonValue v ? (float)v : dflt;
        var config = new ConversationConfig
        {
            SessionConfig = new SessionConfig
            {
                SamplerParams = new SamplerParameters
                {
                    Type = SamplerParameters.Types.Type.TopP, K = (int)sampler["top_k"]!, P = Get("top_p", 0.95f), Temperature = Get("temperature", 1.0f),
                    Seed = sampler["seed"] is JsonValue seed ? (int)seed : 0,
                },
            },
        };
        // The C API (and so the Python binding) turns on the modalities the engine has executor settings for.
        SessionConfig.EnableConfiguredModalities(engine.Settings, config.SessionConfig);
        if (c["system"] is JsonValue sys)
            config.Preface = new JsonPreface { Messages = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = (string)sys! }) };
        var conversation = LiteRT.LM.Conversation.Conversation.Create(engine, config);
        // The conversation's visual_token_budget, which the C API (GetDataProcessorArguments) passes to the Gemma 4 and
        // Qwen 4 processors only.
        DataProcessorArguments? processorArgs = null;
        if (c["visual_token_budget"] is JsonValue budget && engine.LlmMetadata?.LlmModelType?.ModelTypeCase is
                LlmModelType.ModelTypeOneofCase.Gemma4 or LlmModelType.ModelTypeOneofCase.Qwen4)
            processorArgs = new DataProcessorArguments { VisualTokenBudget = (int)budget };
        bool greedy = (int)sampler["top_k"]! == 1;

        var runs = new List<Run>();
        JsonArray? expectedRuns = null;
        var executor = engine.Executor;
        executor.PreGraphRunCallback = (signature, step, inputs) =>
        {
            var run = Capture(signature, step, inputs, executor.ProcessedTokens.GetCopyOfTokens()[0]);
            if (withEngineEmbeddings && expectedRuns is not null && runs.Count < expectedRuns.Count)
                PutEngineEmbeddings((JsonObject)expectedRuns[runs.Count]!, run, inputs["embeddings"]);
            runs.Add(run);
        };
        executor.PostGraphRunCallback = (signature, _, outputs) =>
        {
            if (outputs.TryGetValue("logits", out var logits)) runs[^1].Logits = logits.AsSpan<float>()[..(int)logits.TensorType.Layout.NumElements].ToArray();
        };

        int maxOutput = (int)c["max_output_tokens"]!;
        int turnIndex = 0;
        foreach (var t in (JsonArray)c["turns"]!)
        {
            var turn = (JsonObject)t!;
            var message = Resolve((JsonObject)turn["message"]!);
            Assert.Equal((string)turn["rendered"]!, conversation.RenderMessageIntoString(message));
            runs.Clear();
            expectedRuns = turn["executor_runs"] as JsonArray;
            if (turn["error"] is JsonValue err)
            {
                var e = Assert.ThrowsAny<LiteRtLmException>(() =>
                    conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [], Args = processorArgs }));
                AssertUpstreamError((string)err!, e, (JsonObject)turn["message"]!);
                Assert.Equal((int)turn["token_count_after_error"]!, conversation.GetTokenCount());
                turnIndex++;
                continue;
            }
            var reply = conversation.SendMessage(message, new OptionalArgs { MaxOutputTokens = maxOutput, ExtraContext = [], Args = processorArgs });
            reply.Remove(EndOfTurn.FinishReasonKey);
            reply.Remove(EndOfTurn.ExecutorStatsKey);
            if (withEngineEmbeddings && expectedRuns is not null) AssertRunsMatch(expectedRuns, runs, $"{name} turn {turnIndex}");
            string expectedReply = turn["reply"]!.ToJsonString();
            if (expectedReply != reply.ToJsonString())
            {
                // A greedy reply may differ only where the engine's own logits nearly tie (the logits are XNNPACK's).
                Assert.True(greedy && expectedRuns is not null, $"{name} turn {turnIndex}: reply {reply.ToJsonString()} != {expectedReply}");
                AssertDivergesAtNearTie(expectedRuns!, runs, $"{name} turn {turnIndex}");
                // The rest of the conversation continues from a different reply.
                return;
            }
            Assert.Equal((int)turn["token_count"]!, conversation.GetTokenCount());
            turnIndex++;
        }
    }

    /// <summary>Overwrites the image / audio rows of a run's embeddings input with the engine's (they are compared
    /// with <see cref="MultimodalEmbeddingTolerance"/> afterwards).</summary>
    internal static void PutEngineEmbeddings(JsonObject expected, Run run, TensorBuffer embeddings)
    {
        var values = Floats(expected["embeddings"]!);
        var dst = embeddings.AsSpan<float>();
        int rowSize = run.EmbeddingsShape[^1];
        if (values.Length != run.Embeddings.Length) return;
        foreach (int r in run.MultimodalRows) values.AsSpan(r * rowSize, rowSize).CopyTo(dst.Slice(r * rowSize, rowSize));
    }

    /// <summary>The message with media paths made absolute and "@path" blobs replaced by the file's base64, like the
    /// golden script sent it.</summary>
    internal static JsonObject Resolve(JsonObject message)
    {
        var m = (JsonObject)message.DeepClone();
        if (m["content"] is JsonArray items)
            foreach (var node in items) ResolveItem((JsonObject)node!);
        return m;
    }

    /// <summary>resolve_item of make_multimodal_golden.py: media paths, "@path" blobs and "@gradient:k" raw frames, also in
    /// the frames of video items.</summary>
    private static void ResolveItem(JsonObject item)
    {
        if (item["path"] is JsonValue p) item["path"] = Path.Combine(TestData.Root, (string)p!);
        if (item["blob"] is JsonValue b && ((string)b!).StartsWith('@'))
            item["blob"] = Convert.ToBase64String(File.ReadAllBytes(Path.Combine(TestData.Root, ((string)b!)[1..])));
        if (item["pixels"] is JsonValue px && px.TryGetValue(out string? pixels) && pixels.StartsWith("@gradient:", StringComparison.Ordinal))
        {
            int k = int.Parse(pixels["@gradient:".Length..]), width = (int)item["width"]!, height = (int)item["height"]!;
            var bytes = new byte[width * height * 3];
            for (int y = 0, i = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    for (int c = 0; c < 3; c++)
                        bytes[i++] = (byte)((3 * x + 5 * y + 7 * c + 11 * k) % 256);
            item["pixels"] = Convert.ToBase64String(bytes);
        }
        if (item["frames"] is JsonArray frames)
            foreach (var f in frames)
                if (f is JsonObject frame) ResolveItem(frame);
    }

    /// <summary>The inputs of a run; <paramref name="tokens"/> are the executor's processed tokens (and the pending
    /// one), which give each row's token through its position.</summary>
    internal static Run Capture(string signature, int step, IReadOnlyDictionary<string, TensorBuffer> inputs, int[] tokens)
    {
        static float[] Floats(TensorBuffer b) => b.AsSpan<float>()[..(int)b.TensorType.Layout.NumElements].ToArray();
        static int[] Shape(TensorBuffer b) => [.. b.TensorType.Layout.Dimensions];
        var pos = inputs["input_pos"];
        var mask = inputs["mask"];
        var maskDims = mask.TensorType.Layout.Dimensions;
        int rows = maskDims[2], columns = maskDims[3];
        var maskValues = Floats(mask);
        var attended = new int[rows];
        bool otherwiseMasked = true;
        for (int r = 0; r < rows; r++)
        {
            var row = maskValues.AsSpan(r * columns, columns);
            int n = 0;
            while (n < columns && row[n] == 0) n++;
            attended[r] = n;
            for (int k = n; k < columns; k++) otherwiseMasked &= row[k] == MaskedValue;
        }
        var positions = pos.AsSpan<int>()[..(int)pos.TensorType.Layout.NumElements].ToArray();
        // Padding rows (position 0 after row 0) hold no token.
        var multimodalRows = new HashSet<int>();
        for (int r = 0; r < positions.Length; r++)
            if ((r == 0 || positions[r] != 0) && positions[r] < tokens.Length && tokens[positions[r]] is -1 or -2) multimodalRows.Add(r);
        int[]? mrope = inputs.TryGetValue("mrope_pos", out var m) ? m.AsSpan<int>()[..(int)m.TensorType.Layout.NumElements].ToArray() : null;
        return new Run(signature, step, positions, Shape(inputs["embeddings"]), Floats(inputs["embeddings"]), Shape(inputs["per_layer_embeddings"]),
            Floats(inputs["per_layer_embeddings"]), attended, otherwiseMasked, multimodalRows, mrope);
    }

    private static int[] Ints(JsonNode n) => [.. ((JsonArray)n).Select(x => (int)x!)];
    private static float[] Floats(JsonNode n) => [.. ((JsonArray)n).Select(x => (float)(double)x!)];

    internal static void AssertRunsMatch(JsonArray expected, List<Run> actual, string where)
    {
        Assert.Equal(expected.Select(r => $"{r!["signature"]}@{r["step"]}"), actual.Select(r => $"{r.Signature}@{r.Step}"));
        for (int i = 0; i < expected.Count; i++)
        {
            var e = (JsonObject)expected[i]!;
            var a = actual[i];
            string at = $"{where} run {i} ({a.Signature} at step {a.Step})";
            Assert.True(Ints(e["input_pos"]!).SequenceEqual(a.InputPos), $"{at}: input_pos");
            if (e["mrope_pos"] is JsonArray mrope) Assert.True(a.MropePos is not null && Ints(mrope).SequenceEqual(a.MropePos), $"{at}: mrope_pos");
            else Assert.Null(a.MropePos);
            Assert.True(Ints(e["embeddings_shape"]!).SequenceEqual(a.EmbeddingsShape), $"{at}: embeddings shape");
            AssertRowsEqual(Floats(e["embeddings"]!), a.Embeddings, a.EmbeddingsShape[^1], $"{at}: embeddings", a.MultimodalRows);
            Assert.True(Ints(e["per_layer_embeddings_shape"]!).SequenceEqual(a.PerLayerShape), $"{at}: per-layer embeddings shape");
            AssertRowsEqual(Floats(e["per_layer_embeddings"]!), a.PerLayer, a.PerLayerShape[^1] * a.PerLayerShape[^2], $"{at}: per-layer embeddings", []);
            Assert.True(Ints(e["mask_attended_columns"]!).SequenceEqual(a.MaskAttendedColumns), $"{at}: mask");
            Assert.True(a.MaskOtherwiseMasked, $"{at}: mask values other than 0 and -0.7 * FLT_MAX");
            if (e["top_logits"] is JsonObject top)
            {
                Assert.NotNull(a.Logits);
                double scale = a.Logits!.Max(x => Math.Abs((double)x));
                var ids = Ints(top["ids"]!);
                var values = Floats(top["values"]!);
                for (int k = 0; k < ids.Length; k++) AssertLogit(values[k], a.Logits[ids[k]], scale, $"{at}: logit {ids[k]}");
            }
            if (e["logits"] is JsonArray all)
            {
                var values = Floats(all);
                Assert.Equal(values.Length, a.Logits!.Length);
                double scale = values.Max(x => Math.Abs((double)x));
                for (int k = 0; k < values.Length; k++) AssertLogit(values[k], a.Logits[k], scale, $"{at}: logit {k}");
            }
        }
    }

    /// <summary>Bit-exact rows, except the image / audio rows, which are compared with
    /// <see cref="MultimodalEmbeddingTolerance"/>.</summary>
    private static void AssertRowsEqual(float[] expected, float[] actual, int rowSize, string what, HashSet<int> multimodalRows)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            int row = i / rowSize;
            bool equal = multimodalRows.Contains(row)
                ? Math.Abs(actual[i] - expected[i]) <= MultimodalEmbeddingTolerance * Math.Max(1.0, Math.Abs(expected[i]))
                : BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]);
            if (!equal) Assert.Fail($"{what}: row {row} column {i % rowSize}: {actual[i]:R} != {expected[i]:R}");
        }
    }

    private static void AssertLogit(float expected, float actual, double scale, string what) =>
        Assert.True(Math.Abs(actual - expected) <= LogitTolerance * scale, $"{what}: {actual:R} != {expected:R}");

    /// <summary>Where a greedy reply differs, requires that at the first decode step whose choice differs the engine's
    /// own logits put the port's token within <see cref="NearTieTolerance"/> of the engine's.</summary>
    internal static void AssertDivergesAtNearTie(JsonArray expected, List<Run> actual, string where)
    {
        var decodes = expected.Where(r => (string)r!["signature"]! == "decode").Select(r => (JsonObject)r!).ToList();
        var portDecodes = actual.Where(r => r.Signature == "decode").ToList();
        for (int i = 0; i < Math.Min(decodes.Count, portDecodes.Count); i++)
        {
            var top = (JsonObject)decodes[i]["top_logits"]!;
            var ids = Ints(top["ids"]!);
            var values = Floats(top["values"]!);
            var logits = portDecodes[i].Logits!;
            int chosen = 0;
            for (int k = 1; k < logits.Length; k++) if (logits[k] > logits[chosen]) chosen = k;
            if (chosen == ids[0]) continue;
            int j = Array.IndexOf(ids, chosen);
            Assert.True(j >= 0 && values[0] - values[j] < NearTieTolerance,
                $"{where} decode {i}: the port chose {chosen}, the engine {ids[0]}, which is no near-tie in the engine's logits.");
            return;
        }
        Assert.Fail($"{where}: the replies differ but every decode step chose the engine's token.");
    }

    /// <summary>Checks a port exception against the engine's error ("... failed with status NAME (n): NAME: message").
    /// The machine-specific parts of the engine's message are normalized: the repository root of media paths, the
    /// source location LiteRT's error macros prefix ("ERROR: [file:line]\n└ ") and the status payload
    /// (" [type.googleapis.com/...]").</summary>
    internal static void AssertUpstreamError(string upstream, LiteRtLmException e, JsonObject message)
    {
        var m = Regex.Match(upstream, @"status (\w+) \(\d+\): \1: (.*)\z", RegexOptions.Singleline);
        Assert.True(m.Success, upstream);
        string code = m.Groups[1].Value;
        Assert.Equal(code.Replace("_", ""), e.Code.ToString(), ignoreCase: true);
        string expected = m.Groups[2].Value;
        expected = Regex.Replace(expected, @"\AERROR: \[[^\]]+:\d+\]\n└ ", "");
        expected = Regex.Replace(expected, @" \[type\.googleapis\.com/[^\]]*\]\z", "");
        string actual = e.Message;
        var media = new List<JsonNode>();
        if (message["content"] is JsonArray items)
            foreach (var item in items.OfType<JsonObject>())
            {
                media.Add(item);
                if (item["frames"] is JsonArray frames) media.AddRange(frames.OfType<JsonObject>());
            }
        foreach (var item in media)
                if (item["path"] is JsonValue p)
                {
                    string rel = (string)p!;
                    expected = Regex.Replace(expected, @"/\S*/" + Regex.Escape(rel), "<root>/" + rel);
                    actual = actual.Replace(Path.Combine(TestData.Root, rel), "<root>/" + rel, StringComparison.Ordinal);
                }
        Assert.Equal(expected, actual);
    }
}
