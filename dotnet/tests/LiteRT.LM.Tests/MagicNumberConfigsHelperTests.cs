// Port of runtime/executor/magic_number_configs_helper_test.cc. The cases that load a magic_test_*.tflite model are
// one theory row each (the expectations transcribed from the upstream case); the idx_block models are built in code
// like upstream's BuildModel.
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using Xunit;
using static LiteRT.LM.Tests.TfLiteTestModels;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public sealed class MagicNumberConfigsHelperTests
{
    // ModelResourcesMock: every model type is the given model.
    private sealed class ModelResourcesMock(Model model) : ModelResources
    {
        public override bool HasTFLiteModel(LlmModelType modelType) => true;

        public override Model GetTFLiteModel(LlmModelType modelType) => model;

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("No tokenizer.");

        public override Litert.Lm.Proto.LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("No metadata.");
    }

    private static readonly Dictionary<string, Lazy<Model>> Models = new[] { "None", "ContextLength", "Both", "DecodeBatch", "Multi" }
        .ToDictionary(n => n, n => new Lazy<Model>(() => Model.CreateFromFile(TestData.Runtime(
            "magic_test_" + n switch { "None" => "none", "ContextLength" => "context_length", "Both" => "both", "DecodeBatch" => "decode_batch", _ => "multi" }
            + ".tflite"))));

    private static MagicNumberConfig C(long magic, long target, string? prefix) => new(magic, target, prefix);

    public sealed record Case(string Model, int MaxNumTokens, int[] PrefillBatchSizes, int NumOutputCandidates, bool Verify, int NumEnvOptions,
        MagicNumberConfig[] Configs, (string Signature, string TestSignature)[]? Verifications);

    private static readonly Dictionary<string, Case> Cases = new()
    {
        ["None_DefaultSettings"] = new("None", 0, [], 1, false, 0, [], null),
        ["None_ExplictSettings"] = new("None", 1280, [1024], 1, false, 0, [], null),
        ["ContextLength_DefaultSettings"] = new("ContextLength", 0, [], 1, false, 1, [C(8209, 8192, null)], null),
        ["ContextLength_ExplicitSettingsEqualToMagicNumber"] = new("ContextLength", 8209, [], 1, false, 1, [C(8209, 8209, null)], null),
        ["ContextLength_ExplictSettings"] = new("ContextLength", 1280, [], 1, false, 1, [C(8209, 1280, null)], null),
        ["ContextLength_ExplictSettingsLargerThanMagicNumbers"] = new("ContextLength", 9000, [], 1, false, 1, [C(8209, 8192, null)], null),
        ["ContextLength_ExplictSettingsWithVerifications"] = new("ContextLength", 1280, [], 1, true, 2, [C(8209, 1280, null)], [("decode", "test_decode_1280"), ("prefill", "test_prefill_1280")]),
        ["Both_DefaultSettings"] = new("Both", 0, [], 1, false, 1, [C(8209, 8192, null), C(4099, 4096, "prefill")], null),
        ["Both_ExplictSettings"] = new("Both", 1280, [1024], 1, false, 1, [C(8209, 1280, null), C(4099, 1024, "prefill")], null),
        ["Both_ExplictSettingsLargerThanMagicNumbers"] = new("Both", 9000, [5000], 1, false, 1, [C(8209, 8192, null), C(4099, 4096, "prefill")], null),
        ["Both_ExplictSettingsWithVerifications"] = new("Both", 1280, [1024], 1, true, 2, [C(8209, 1280, null), C(4099, 1024, "prefill")], [("decode", "test_decode_1280"), ("prefill", "test_prefill_1280")]),
        ["Both_ExplictSettingsWithVerifications_MatchedPartially"] = new("Both", 1280, [512], 1, true, 2, [C(8209, 1280, null), C(4099, 512, "prefill")], [("decode", "test_decode_1280")]),
        ["DecodeBatch_DefaultSettings"] = new("DecodeBatch", 0, [], 1, false, 1, [C(8209, 8192, null), C(11, 1, "decode"), C(4099, 4096, "prefill")], null),
        ["DecodeBatch_ExplictSettings"] = new("DecodeBatch", 1280, [1024], 3, false, 1, [C(8209, 1280, null), C(11, 3, "decode"), C(4099, 1024, "prefill")], null),
        ["DecodeBatch_ExplictSettingsLargerThanMagicNumbers"] = new("DecodeBatch", 9000, [5000], 20, false, 1, [C(8209, 8192, null), C(11, 8, "decode"), C(4099, 4096, "prefill")], null),
        ["DecodeBatch_ExplictSettingsWithVerifications"] = new("DecodeBatch", 1280, [1024], 3, true, 2, [C(8209, 1280, null), C(11, 3, "decode"), C(4099, 1024, "prefill")], [("decode", "test_decode_1280"), ("prefill", "test_prefill_1280")]),
        ["DecodeBatch_ExplictSettingsWithVerifications_MatchedPartially"] = new("DecodeBatch", 1280, [512], 3, true, 2, [C(8209, 1280, null), C(11, 3, "decode"), C(4099, 512, "prefill")], [("decode", "test_decode_1280")]),
        ["Multi_DefaultSettings"] = new("Multi", 0, [], 1, false, 1, [C(8209, 8192, null), C(67, 64, "prefill"), C(257, 256, "prefill"), C(1031, 1024, "prefill"), C(4099, 4096, "prefill")], null),
        ["Multi_LessExplictSettings"] = new("Multi", 1280, [1024, 128], 1, false, 1, [C(8209, 1280, null), C(67, 64, "prefill"), C(257, 128, "prefill"), C(1031, 1024, "prefill"), C(4099, 1280, "prefill")], null),
        ["Multi_LessExplictSettings_LargerThanMagicNumbers"] = new("Multi", 8192, [512, 6144], 1, false, 1, [C(8209, 8192, null), C(67, 64, "prefill"), C(257, 256, "prefill"), C(1031, 512, "prefill"), C(4099, 4096, "prefill")], null),
        ["Multi_MoreExplictSettings"] = new("Multi", 3072, [1024, 128, 2048, 32, 8], 1, false, 1, [C(8209, 3072, null), C(67, 32, "prefill"), C(257, 128, "prefill"), C(1031, 1024, "prefill"), C(4099, 2048, "prefill")], null),
        ["Multi_MoreExplictSettings_SkipLast"] = new("Multi", 3072, [1024, 128, 256, 512, 2048, 32], 1, false, 1, [C(8209, 3072, null), C(67, 64, "prefill"), C(257, 256, "prefill"), C(1031, 512, "prefill"), C(4099, 1024, "prefill")], null),
        ["Multi_MoreExplictSettings_LargePrefillLengths"] = new("Multi", 256, [1024, 64, 256, 512, 128], 1, false, 1, [C(8209, 256, null), C(67, 64, "prefill"), C(257, 128, "prefill"), C(1031, 256, "prefill"), C(4099, 256, "prefill")], null),
        ["Multi_LessExplictSettingsWithVerifications"] = new("Multi", 1280, [1024, 256], 1, true, 2, [C(8209, 1280, null), C(67, 64, "prefill"), C(257, 256, "prefill"), C(1031, 1024, "prefill"), C(4099, 1280, "prefill")], [("decode", "test_decode_1280"), ("prefill_1031", "test_prefill_1024"), ("prefill_257", "test_prefill_256")]),
        ["Multi_LessExplictSettingsWithVerifications_MatchedPartially"] = new("Multi", 1280, [1024, 128, 512], 1, true, 2, [C(8209, 1280, null), C(67, 64, "prefill"), C(257, 128, "prefill"), C(1031, 512, "prefill"), C(4099, 1024, "prefill")], [("decode", "test_decode_1280"), ("prefill_4099", "test_prefill_1024")]),
    };

    public static TheoryData<string> CaseNames => [.. Cases.Keys];

    private static (MagicNumberConfigsHelper Helper, List<EnvironmentOptions.Option> Options) Run(Model model, int maxNumTokens, AdvancedSettings? advanced)
    {
        var settings = new LlmExecutorSettings { MaxNumTokens = maxNumTokens, AdvancedSettings = advanced };
        var helper = new MagicNumberConfigsHelper();
        return (helper, helper.GetLiteRtEnvOptions(new ModelResourcesMock(model), settings));
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void GetLiteRtEnvOptions(string name)
    {
        var c = Cases[name];
        var advanced = new AdvancedSettings { PrefillBatchSizes = [.. c.PrefillBatchSizes], NumOutputCandidates = c.NumOutputCandidates, VerifyMagicNumbers = c.Verify };
        var (helper, options) = Run(Models[c.Model].Value, c.MaxNumTokens, advanced);
        Assert.Equal(c.NumEnvOptions, options.Count);
        if (c.Configs.Length == 0)
        {
            // No magic number configs and verifications.
            Assert.Null(helper.MagicNumberConfigs);
            Assert.Null(helper.MagicNumberVerifications);
            return;
        }
        Assert.Equal(c.Configs, helper.MagicNumberConfigs!.Configs.ToArray());
        Assert.Same(helper.MagicNumberConfigs, options[0].Value);
        Assert.Equal(EnvironmentOptions.Tag.MagicNumberConfigs, options[0].Tag);
        if (c.Verifications == null)
        {
            Assert.Null(helper.MagicNumberVerifications);
            return;
        }
        Assert.Equal(c.Verifications.Select(v => new MagicNumberVerification(v.Signature, v.TestSignature, IsSuperset: true)), helper.MagicNumberVerifications!.Verifications.ToArray());
        Assert.Equal(EnvironmentOptions.Tag.MagicNumberVerifications, options[1].Tag);
    }

    [Fact]
    public void ContextLength_ExpansionOptIn()
    {
        foreach (int context in new[] { 131072, 262144 })
        {
            var (helper, options) = Run(Models["ContextLength"].Value, context, new AdvancedSettings { AllowContextLengthExpansion = true });
            Assert.Single(options);
            Assert.Equal(C(8209, context, null), helper.MagicNumberConfigs!.Configs[0]);
        }
    }

    [Fact]
    public void ContextExpansionKeepsBatchLimits()
    {
        var (helper, options) = Run(Models["DecodeBatch"].Value, 262144,
            new AdvancedSettings { PrefillBatchSizes = [8192], NumOutputCandidates = 20, AllowContextLengthExpansion = true });
        Assert.Single(options);
        Assert.Equal(3, helper.MagicNumberConfigs!.NumConfigs);
        Assert.Equal(262144, helper.MagicNumberConfigs.Configs[0].TargetNumber);
        Assert.Equal(8, helper.MagicNumberConfigs.Configs[1].TargetNumber);
        Assert.Equal(4096, helper.MagicNumberConfigs.Configs[2].TargetNumber);
    }

    // BuildModel: the signatures of (key, inputs of (name, shape)), each with a "logits" output of shape [1, 1, 16].
    private static byte[] BuildModel(params (string Key, (string Name, int[] Shape)[] Inputs)[] sigs)
    {
        var subgraphs = new List<TfLiteTestModels.Subgraph>();
        var signatures = new List<TfLiteTestModels.Signature>();
        foreach (var (key, inputs) in sigs)
        {
            var tensors = inputs.Select(i => new TfLiteTestModels.Tensor(i.Name, i.Shape)).Append(new TfLiteTestModels.Tensor("logits", [1, 1, 16])).ToArray();
            int n = inputs.Length;
            subgraphs.Add(new TfLiteTestModels.Subgraph(key, tensors, [.. Enumerable.Range(0, n)], [n], []));
            signatures.Add(new TfLiteTestModels.Signature(key, subgraphs.Count - 1, [.. inputs.Select((x, i) => (x.Name, i))], [("logits", n)]));
        }
        return Build("magic_idx_block", [.. subgraphs], [.. signatures]);
    }

    // BuildIdxBlockModel: a block-compressed cache with idx_block_size P = 8209 and R = 4.
    private static byte[] BuildIdxBlockModel(int idxBlockSize = 8209)
    {
        int mask = 4 * idxBlockSize;
        int[] idxBlock = [1, idxBlockSize, 8], testIdxBlock = [1, 1024, 8];
        return BuildModel(
            ("prefill", [("mask", [1, 1, 4099, mask]), ("input_pos", [4099]), ("kv_cache_idx_block_k_0", idxBlock)]),
            ("decode", [("mask", [1, 1, 1, mask]), ("input_pos", [1]), ("kv_cache_idx_block_k_0", idxBlock)]),
            ("test_prefill_4096", [("mask", [1, 1, 4096, 4096]), ("input_pos", [4096]), ("kv_cache_idx_block_k_0", testIdxBlock)]),
            ("test_decode_4096", [("mask", [1, 1, 1, 4096]), ("input_pos", [1]), ("kv_cache_idx_block_k_0", testIdxBlock)]));
    }

    // GetIdxBlockConfigs: the {magic, target} pairs and the number of verifications.
    private static ((long, long)[] Configs, int NumVerifications) GetIdxBlockConfigs(byte[] buffer, int maxNumTokens, AdvancedSettings advanced)
    {
        using var model = Model.CreateFromBuffer(buffer);
        var (helper, _) = Run(model, maxNumTokens, advanced);
        return ([.. (helper.MagicNumberConfigs?.Configs.ToArray() ?? []).Select(c => (c.MagicNumber, c.TargetNumber))], (int)(helper.MagicNumberVerifications?.NumVerifications ?? 0));
    }

    [Fact]
    public void IdxBlock_ResizesContextLength()
    {
        byte[] model = BuildIdxBlockModel();
        // Context length 4 * target covers max_num_tokens.
        Assert.Equal([(8209, 1024), (4099, 4096)], GetIdxBlockConfigs(model, 4096, new()).Configs);
        Assert.Equal([(8209, 1025), (4099, 4096)], GetIdxBlockConfigs(model, 4097, new()).Configs);
        Assert.Equal([(8209, 8192), (4099, 4096)], GetIdxBlockConfigs(model, 32768, new()).Configs);
        Assert.Equal([(8209, 8209), (4099, 4096)], GetIdxBlockConfigs(model, 4 * 8209, new()).Configs);
        // Default or too large max_num_tokens use the default target number.
        Assert.Equal([(8209, 8192), (4099, 4096)], GetIdxBlockConfigs(model, 0, new()).Configs);
        Assert.Equal([(8209, 8192), (4099, 4096)], GetIdxBlockConfigs(model, 65536, new()).Configs);
        Assert.Equal([(8209, 16384), (4099, 4096)], GetIdxBlockConfigs(model, 65536, new() { AllowContextLengthExpansion = true }).Configs);
    }

    [Fact]
    public void IdxBlock_ClampsPrefillLength()
    {
        // Prefill length is clamped to the context length 4 * 256.
        Assert.Equal([(8209, 256), (4099, 1024)], GetIdxBlockConfigs(BuildIdxBlockModel(), 1024, new()).Configs);
    }

    [Fact]
    public void IdxBlock_Verifications()
    {
        Assert.Equal(2, GetIdxBlockConfigs(BuildIdxBlockModel(), 4096, new() { VerifyMagicNumbers = true }).NumVerifications);
    }

    [Fact]
    public void IdxBlock_NonPrimeIsNotMagic()
    {
        // Only the prefill length is a magic number.
        Assert.Equal([(4099, 4096)], GetIdxBlockConfigs(BuildIdxBlockModel(8192), 4096, new()).Configs);
    }
}
