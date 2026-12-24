// Port of runtime/util/litert_util_test.cc (the magic number and accelerator cases of CreateEnvironment), and tests that
// the environment's magic number options are applied when the executor compiles the model.
// Not ported: the NPU library / compiler cache cases (CreatetEnvironment_CPUGPUFirst_ExcludesNPUOptions,
// GetEnvironment_NPUFirst_IncludesNPUOptions, the CompilerLibDir / NvidiaDispatchLib / CompilerCacheDir cases,
// CreateEnvironment_EmbeddingEngineSettings_Npu_IncludesNPUOptions / _CPUGPUFirst_ExcludesNPUOptions): the port does
// not set NPU options (PopulateNpuOptions). CreateEnvironment_GpuArtisan_RegistersGpuAccelerator and
// CreateEnvironment_CustomBackend_RegistersGpuAccelerator: the port has neither backend.
// CreateEnvironment_CpuWithGpuSampler_RegistersGpuAccelerator: the port's engine settings have no sampler backend.
// The ModelHasExternalWeights cases: not ported (see LiteRtUtil.cs).
// Goldens: upstream LiteRT's compiled model with the configs of the helper (tools/golden/make_magic_number_golden.py,
// the ai-edge-litert C API through ctypes): the shapes after the replacement and the decode outputs.
using System.Text.Json;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public sealed class LiteRtUtilTests
{
    // FakeModelResources: no model.
    private sealed class FakeModelResources : ModelResources
    {
        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("Unimplemented");

        public override Litert.Lm.Proto.LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("Unimplemented");
    }

    // FakeNpuModelResources: the given model for every model type; the TF_LITE_AUX buffer is missing (the generic
    // compiler-plugin path) when `auxBuffer` is null.
    private sealed class FakeNpuModelResources(Model model, byte[]? auxBuffer) : ModelResources
    {
        public override bool HasTFLiteModel(LlmModelType modelType) =>
            modelType != LlmModelType.TfLiteAux || auxBuffer is { Length: > 0 };

        public override Model GetTFLiteModel(LlmModelType modelType) => model;

        public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) =>
            modelType == LlmModelType.TfLiteAux
                ? auxBuffer ?? throw LiteRtLmException.NotFound("No aux model buffer.")
                : throw LiteRtLmException.Unimplemented("Unimplemented");

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("Unimplemented");

        public override Litert.Lm.Proto.LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("Unimplemented");
    }

    // Loads a real TFLite model from testdata. magic_test_context_length.tflite embeds a magic number for the context
    // length, which triggers magic-number configuration in CreateEnvironment.
    private static Model LoadModelFromFile(string name) => Model.CreateFromFile(TestData.Runtime(name));

    private static EngineSettings Settings(Backend backend, Backend? visionBackend = null, AdvancedSettings? advanced = null) =>
        new() { ModelPath = TestData.Runtime("test_lm_new_metadata.task"), Backend = backend, VisionBackend = visionBackend, AdvancedSettings = advanced };

    private static long? GetAutoRegisterAccelerators(OwnedEnvironment ownedEnv) =>
        ownedEnv.Env.GetOptions().TryGetOption(EnvironmentOptions.Tag.AutoRegisterAccelerators, out var v) ? (long)v : null;

    private static long NpuMask(HardwareAccelerator accelerators) => (long)(accelerators | HardwareAccelerator.Npu);

    private const long CpuMask = (long)HardwareAccelerator.Cpu;
    private const long CpuGpuMask = (long)(HardwareAccelerator.Cpu | HardwareAccelerator.Gpu);

    private static bool HasMagicNumberConfigs(OwnedEnvironment ownedEnv) =>
        ownedEnv.Env.GetOptions().TryGetOption(EnvironmentOptions.Tag.MagicNumberConfigs, out _);

    [Fact]
    public void CreateEnvironment_NpuGenericCompilerPlugin_AppliesMagicNumbers()
    {
        using var model = LoadModelFromFile("magic_test_context_length.tflite");
        // No aux model buffer => the NPU model takes the generic compiler-plugin path, so magic-number configuration
        // must be applied (as it is for CPU and GPU).
        var ownedEnv = LiteRtUtil.CreateEnvironment(Settings(Backend.Npu), new FakeNpuModelResources(model, auxBuffer: null), 0);
        Assert.True(HasMagicNumberConfigs(ownedEnv),
            "Magic-number configs should be applied for an NPU model that uses the generic LiteRT compiler-plugin path.");
    }

    [Fact]
    public void CreateEnvironment_NpuWithAuxExecutor_SkipsMagicNumbers()
    {
        using var model = LoadModelFromFile("magic_test_context_length.tflite");
        // A non-empty aux buffer => specialized TF_LITE_AUX NPU executor, which owns magic-number handling itself.
        var ownedEnv = LiteRtUtil.CreateEnvironment(Settings(Backend.Npu), new FakeNpuModelResources(model, "aux"u8.ToArray()), 0);
        Assert.False(HasMagicNumberConfigs(ownedEnv),
            "Magic-number configs must be skipped when the model ships a specialized TF_LITE_AUX NPU executor.");
    }

    [Fact]
    public void CreateEnvironment_NpuGenericCompilerPlugin_RespectsConfigureMagicNumbersFalse()
    {
        using var model = LoadModelFromFile("magic_test_context_length.tflite");
        var settings = Settings(Backend.Npu, advanced: new AdvancedSettings { ConfigureMagicNumbers = false });
        var ownedEnv = LiteRtUtil.CreateEnvironment(settings, new FakeNpuModelResources(model, auxBuffer: null), 0);
        Assert.False(HasMagicNumberConfigs(ownedEnv),
            "configure_magic_numbers=false must disable magic-number configs even on the generic compiler-plugin path.");
    }

    [Fact]
    public void CreateEnvironment_NpuOnly_RestrictsAutoRegisteredAccelerators()
    {
        // NPU-only runs must not load libLiteRtGpuAccelerator.so.
        Assert.Equal(NpuMask(HardwareAccelerator.Cpu), GetAutoRegisterAccelerators(LiteRtUtil.CreateEnvironment(Settings(Backend.Npu), null, 0)));
    }

    [Fact]
    public void CreateEnvironment_CpuOnly_RestrictsAutoRegisteredAccelerators()
    {
        Assert.Equal(CpuMask, GetAutoRegisterAccelerators(LiteRtUtil.CreateEnvironment(Settings(Backend.Cpu), new FakeModelResources(), 0)));
    }

    [Fact]
    public void CreateEnvironment_Gpu_RegistersGpuAccelerator()
    {
        Assert.Equal(CpuGpuMask, GetAutoRegisterAccelerators(LiteRtUtil.CreateEnvironment(Settings(Backend.Gpu), null, 0)));
    }

    [Fact]
    public void CreateEnvironment_MultimodalNpuAndGpu_RegistersBothAccelerators()
    {
        Assert.Equal(NpuMask(HardwareAccelerator.Cpu | HardwareAccelerator.Gpu),
            GetAutoRegisterAccelerators(LiteRtUtil.CreateEnvironment(Settings(Backend.Npu, visionBackend: Backend.Gpu), null, 0)));
    }

    [Fact]
    public void CreateEnvironment_EmbeddingEngineSettings_RestrictsAccelerators()
    {
        var settings = EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(TestData.Runtime("test_lm_new_metadata.task")), Backend.Npu);
        Assert.Equal(NpuMask(HardwareAccelerator.Cpu), GetAutoRegisterAccelerators(LiteRtUtil.CreateEnvironment(settings, null)));
    }

    // Port tests: the magic number options on the CPU, and their application by the compiled model.

    [Fact]
    public void CreateEnvironment_Cpu_AppliesMagicNumbersOfTheMainModel()
    {
        using var model = LoadModelFromFile("magic_test_both.tflite");
        var ownedEnv = LiteRtUtil.CreateEnvironment(Settings(Backend.Cpu), new FakeNpuModelResources(model, null), 1280);
        var configs = (MagicNumberConfigs)ownedEnv.Env.GetOptions().GetOption(EnvironmentOptions.Tag.MagicNumberConfigs);
        Assert.Same(ownedEnv.MagicNumberConfigsHelper.MagicNumberConfigs, configs);
        // Prefill length 4099: the default target 4096, cut to the context length.
        Assert.Equal([new MagicNumberConfig(8209, 1280, null), new MagicNumberConfig(4099, 1280, "prefill")], configs.Configs.ToArray());
        Assert.False(ownedEnv.Env.GetOptions().TryGetOption(EnvironmentOptions.Tag.MagicNumberVerifications, out _));
        Assert.Equal(CpuMask, GetAutoRegisterAccelerators(ownedEnv));
    }

    [Fact]
    public void ResolveMaxNumTokens()
    {
        Assert.Equal(1280, LiteRtUtil.ResolveMaxNumTokens(1280, 2048));
        Assert.Equal(2048, LiteRtUtil.ResolveMaxNumTokens(0, 2048));
        Assert.Equal(4096, LiteRtUtil.ResolveMaxNumTokens(0, 0));
    }

    [Theory]
    [InlineData("magic_test_both.tflite", 1280, new[] { 1024 }, 1)]
    [InlineData("magic_test_decode_batch.tflite", 1280, new[] { 1024 }, 3)]
    [InlineData("magic_test_multi.tflite", 1280, new[] { 1024, 256 }, 1)]
    public void ExecutorRunsTheReplacedModel(string modelFile, int maxNumTokens, int[] prefillBatchSizes, int numOutputCandidates)
    {
        // The helper's verifications pass on the replaced model (each verified signature equals its test signature
        // in all aspects but superset), the executor's KV cache has the target context length, and its logits have
        // the decode batch's target.
        using var model = LoadModelFromFile(modelFile);
        var advanced = new AdvancedSettings { PrefillBatchSizes = [.. prefillBatchSizes], NumOutputCandidates = numOutputCandidates, VerifyMagicNumbers = true };
        var resources = new FakeNpuModelResources(model, null);
        var ownedEnv = LiteRtUtil.CreateEnvironment(Settings(Backend.Cpu, advanced: advanced), resources, maxNumTokens);
        Assert.NotNull(ownedEnv.MagicNumberConfigsHelper.MagicNumberVerifications);
        var settings = new LlmExecutorSettings { MaxNumTokens = maxNumTokens, AdvancedSettings = advanced };
        using var executor = LlmLiteRtCompiledModelExecutor.CreateForModel(settings, ownedEnv.Env, model);
        Assert.Equal(maxNumTokens, executor.NumEntries);
        int decode = model.GetSignatureIndex("decode");
        Assert.Equal(numOutputCandidates, model.GetOutputTensorType(decode, "logits").Layout.Dimensions[0]);
        foreach (var signature in model.Signatures)
        {
            if (!signature.Key.StartsWith("prefill", StringComparison.Ordinal)) continue;
            int length = model.GetInputTensorType(model.GetSignatureIndex(signature.Key), "input_pos").Layout.Dimensions[^1];
            Assert.True(length <= maxNumTokens && (prefillBatchSizes.Contains(length) || length % 64 == 0), $"{signature.Key}: {length}");
        }
    }

    [Theory]
    [InlineData("magic_test_both.tflite", "magic_test_both_1280.json", 1)]
    [InlineData("magic_test_decode_batch.tflite", "magic_test_decode_batch_1280.json", 3)]
    public void CompiledModelMatchesUpstreamWithTheHelpersConfigs(string modelFile, string golden, int numOutputCandidates)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "magic_numbers", golden)));
        var root = json.RootElement;
        using var model = LoadModelFromFile(modelFile);
        var advanced = new AdvancedSettings { PrefillBatchSizes = [1024], NumOutputCandidates = numOutputCandidates };
        var ownedEnv = LiteRtUtil.CreateEnvironment(Settings(Backend.Cpu, advanced: advanced), new FakeNpuModelResources(model, null), 1280);
        // The helper's configs are those upstream's compiled model was given.
        var configs = ((MagicNumberConfigs)ownedEnv.Env.GetOptions().GetOption(EnvironmentOptions.Tag.MagicNumberConfigs)).Configs.ToArray();
        Assert.Equal(root.GetProperty("configs").EnumerateArray()
            .Select(c => new MagicNumberConfig(c[0].GetInt64(), c[1].GetInt64(), c[2].ValueKind == JsonValueKind.Null ? null : c[2].GetString())), configs);

        using var compiled = CompiledModel.Create(ownedEnv.Env, model, HardwareAccelerator.Cpu);
        var shapes = root.GetProperty("shapes");
        foreach (var signature in model.Signatures)
        {
            int index = model.GetSignatureIndex(signature.Key);
            foreach (var name in signature.InputNames)
                Assert.Equal(shapes.GetProperty($"{signature.Key}_in_{name}").EnumerateArray().Select(d => d.GetInt32()),
                    model.GetInputTensorType(index, name).Layout.Dimensions);
            foreach (var name in signature.OutputNames)
                Assert.Equal(shapes.GetProperty($"{signature.Key}_out_{name}").EnumerateArray().Select(d => d.GetInt32()),
                    model.GetOutputTensorType(index, name).Layout.Dimensions);
        }

        // decode: the golden's tokens, empty KV caches, a mask that attends to position 0.
        var decode = model.GetSignature("decode");
        var inputs = compiled.CreateInputBuffers("decode");
        var outputs = compiled.CreateOutputBuffers("decode");
        try
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                var type = inputs[i].TensorType;
                int n = (int)type.Layout.NumElements;
                switch (decode.InputNames[i])
                {
                    case "tokens":
                        inputs[i].Write<int>(root.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray());
                        break;
                    case "mask":
                        var mask = Enumerable.Repeat(-1e9f, n).ToArray();
                        mask[0] = 0;
                        inputs[i].Write<float>(mask);
                        break;
                    default:
                        inputs[i].Clear();
                        break;
                }
            }
            compiled.Run("decode", inputs, outputs);
            float[] Output(string name)
            {
                var buffer = outputs[decode.OutputNames.ToList().IndexOf(name)];
                var values = new float[buffer.Size / sizeof(float)];
                buffer.Read<float>(values);
                return values;
            }
            var logits = Output("logits");
            int vocab = logits.Length / numOutputCandidates;
            int head = 0;
            foreach (var row in root.GetProperty("top_logits").EnumerateArray())
            {
                foreach (var entry in row.EnumerateArray())
                {
                    float want = entry[1].GetSingle(), got = logits[head * vocab + entry[0].GetInt32()];
                    Assert.True(Math.Abs(got - want) <= 1e-5f + 1e-5f * Math.Abs(want), $"head {head} logit {entry[0]}: {got} vs {want}");
                }
                ++head;
            }
            Assert.Equal(numOutputCandidates, head);
            // kv_cache_k: [1, heads, context, dim], kv_cache_v: [1, heads, dim, context]: the entries at position 0.
            var k = Output("kv_cache_k_0");
            var v = Output("kv_cache_v_0");
            int context = 1280;
            head = 0;
            foreach (var row in root.GetProperty("kv_cache_k_0").EnumerateArray())
            {
                int dim = 0, dims = row.GetArrayLength();
                foreach (var x in row.EnumerateArray())
                    Assert.True(Math.Abs(k[(head * context) * dims + dim++] - x.GetSingle()) <= 1e-5f + 1e-5f * Math.Abs(x.GetSingle()));
                ++head;
            }
            head = 0;
            foreach (var row in root.GetProperty("kv_cache_v_0").EnumerateArray())
            {
                int dim = 0, dims = row.GetArrayLength();
                foreach (var x in row.EnumerateArray())
                    Assert.True(Math.Abs(v[(head * dims + dim++) * context] - x.GetSingle()) <= 1e-5f + 1e-5f * Math.Abs(x.GetSingle()));
                ++head;
            }
        }
        finally
        {
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
    }
}
