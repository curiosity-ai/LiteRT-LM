// Port of runtime/components/model_resources_hf_dir_test.cc.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class ModelResourcesHfDirTests
{
    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    private static readonly string SentencePieceModel = Path.Combine(TestData.Root, "support", "tokenizer", "testdata", "sentencepiece.model");

    private static string MakeTempDir(string name)
    {
        string dir = Path.Combine(Path.GetTempPath(), "litert_lm_tests", System.Environment.ProcessId.ToString(), "hf_dir_test_", name);
        if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void WriteFile(string dir, string name, string contents) => File.WriteAllText(Path.Combine(dir, name), contents);

    private static string WordLevelTokenizerJson(int vocabSize)
    {
        string[] special = ["<unk>", "<|im_start|>", "<|im_end|>"];
        var added = new List<string>();
        var vocab = new List<string>();
        for (int id = 0; id < 3; id++)
        {
            added.Add($$"""{"id": {{id}}, "content": "{{special[id]}}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}""");
            vocab.Add($"\"{special[id]}\": {id}");
        }
        for (int id = 3; id < vocabSize; id++) vocab.Add($"\"t{id}\": {id}");
        return "{\"version\": \"1.0\", \"truncation\": null, \"padding\": null, \"added_tokens\": [" + string.Join(",", added) +
            "], \"normalizer\": null, \"pre_tokenizer\": {\"type\": \"Whitespace\"}, \"post_processor\": null, \"decoder\": null, " +
            "\"model\": {\"type\": \"WordLevel\", \"vocab\": {" + string.Join(",", vocab) + "}, \"unk_token\": \"<unk>\"}}";
    }

    private static string WriteModelDir(string name, string configFields = "")
    {
        string dir = MakeTempDir(name);
        WriteFile(dir, "config.json", "{\"model_type\": \"custom_hf_model\"" + (configFields.Length == 0 ? "" : ", ") + configFields + "}");
        return dir;
    }

    private static ModelResourcesHfDir CreateResources(string modelDir) => ModelResourcesHfDir.Create(ModelAssets.Create(modelDir));

    [Fact]
    public void ReadsMetadataOfACheckpoint()
    {
        string modelDir = WriteModelDir("checkpoint", "\"text_config\": {\"eos_token_id\": 5, \"max_position_embeddings\": 1024}");
        WriteFile(modelDir, "tokenizer_config.json", """
            {
              "bos_token": {"content": "<s>", "special": true},
              "eos_token": "</s>",
              "chat_template": "{{ messages }}"
            }
            """);
        WriteFile(modelDir, "generation_config.json", """{"eos_token_id": [6, 5]}""");
        var resources = CreateResources(modelDir);
        Assert.Equal(modelDir, resources.ModelDir);
        Assert.Equal("custom_hf_model", resources.ModelType);
        var metadata = resources.GetLlmMetadata();
        Assert.Equal("<s>", metadata.StartToken.TokenStr);
        Assert.Equal(3, metadata.StopTokens.Count);
        Assert.Equal([6], metadata.StopTokens[0].TokenIds.Ids);
        Assert.Equal([5], metadata.StopTokens[1].TokenIds.Ids);
        Assert.Equal("</s>", metadata.StopTokens[2].TokenStr);
        Assert.Equal(1024, metadata.MaxNumTokens);
        Assert.Equal("{{ messages }}", metadata.JinjaPromptTemplate);
        Assert.NotNull(metadata.LlmModelType.GenericModel);

        string noBosDir = WriteModelDir("no_bos");
        WriteFile(noBosDir, "tokenizer_config.json", """{"bos_token": "<|endoftext|>", "add_bos_token": false}""");
        Assert.Null(CreateResources(noBosDir).GetLlmMetadata().StartToken);
    }

    [Fact]
    public void PrefersChatTemplateFileAndSupportsNamedDefault()
    {
        string modelDir = WriteModelDir("chat_template_file");
        WriteFile(modelDir, "tokenizer_config.json", """{"chat_template": "from tokenizer_config"}""");
        WriteFile(modelDir, "chat_template.jinja", "from chat_template.jinja");
        Assert.Equal("from chat_template.jinja", CreateResources(modelDir).GetLlmMetadata().JinjaPromptTemplate);

        string namedDir = WriteModelDir("named_chat_templates");
        WriteFile(namedDir, "tokenizer_config.json", """
            {"chat_template": [
              {"name": "tool_use", "template": "tools"},
              {"name": "default", "template": "chat"}
            ]}
            """);
        Assert.Equal("chat", CreateResources(namedDir).GetLlmMetadata().JinjaPromptTemplate);
    }

    [Fact]
    public void ReadsNestedOrMissingModelTypeWithoutBackendDeps()
    {
        string nestedDir = MakeTempDir("nested_model_type");
        WriteFile(nestedDir, "config.json", """{"text_config": {"model_type": "qwen3_5_text"}, "eos_token_id": 2}""");
        var nested = CreateResources(nestedDir);
        Assert.Equal("qwen3_5_text", nested.ModelType);
        var metadata = nested.GetLlmMetadata();
        Assert.Null(metadata.StartToken);
        Assert.Single(metadata.StopTokens);
        Assert.Equal([2], metadata.StopTokens[0].TokenIds.Ids);
        Assert.Equal(4096, metadata.MaxNumTokens);
        Assert.False(metadata.HasJinjaPromptTemplate);

        string untypedDir = MakeTempDir("untyped");
        WriteFile(untypedDir, "config.json", """{"vocab_size": 32, "max_position_embeddings": 131072}""");
        var untyped = CreateResources(untypedDir);
        Assert.Equal("", untyped.ModelType);
        Assert.Equal(4096, untyped.GetLlmMetadata().MaxNumTokens);
    }

    [Fact]
    public void LoadsHuggingFaceTokenizer()
    {
        string modelDir = WriteModelDir("tokenizer");
        WriteFile(modelDir, "tokenizer.json", WordLevelTokenizerJson(16));
        var tokenizer = CreateResources(modelDir).GetTokenizer();
        Assert.Equal([3, 4, 15], tokenizer.TextToTokenIds("t3 t4 t15"));
        Assert.Equal(2, tokenizer.TokenToId("<|im_end|>"));
        Assert.Equal(16, tokenizer.VocabSize);
    }

    [Fact]
    public void RejectsMissingConfigNonDirectoryOrMalformedJson()
    {
        string emptyDir = MakeTempDir("no_config");
        Assert.Equal(StatusCode.NotFound, Code(() => CreateResources(emptyDir)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CreateResources(Path.Combine(emptyDir, "does_not_exist"))));
        string modelDir = WriteModelDir("not_a_dir");
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CreateResources(Path.Combine(modelDir, "config.json"))));
        string malformedDir = WriteModelDir("malformed");
        WriteFile(malformedDir, "tokenizer_config.json", "{");
        Assert.Equal(StatusCode.InvalidArgument, Code(() => CreateResources(malformedDir)));
    }

    [Fact]
    public void RegistersWithModelResourcesRegistryAndCanLoad()
    {
        Assert.True(ModelResourcesRegistry.Instance.IsRegistered(ModelResourcesHfDir.FormatName));
        var emptyAssets = ModelAssets.Create(MakeTempDir("registry_no_config"));
        Assert.False(ModelResourcesHfDir.CanLoad(emptyAssets));
        Assert.False(ModelResourcesRegistry.Instance.CanLoad(emptyAssets));

        string modelDir = WriteModelDir("registry_valid");
        var dirAssets = ModelAssets.Create(modelDir + "/");
        Assert.True(ModelResourcesHfDir.CanLoad(dirAssets));
        Assert.True(ModelResourcesRegistry.Instance.CanLoad(dirAssets));
        using var resources = ModelResourcesRegistry.Instance.Create(dirAssets);
        var hf = Assert.IsType<ModelResourcesHfDir>(resources);
        Assert.Equal(modelDir, hf.ModelDir);
        Assert.Equal("custom_hf_model", hf.ModelType);
    }

    [Fact]
    public void BosTokenIdFallbackRespectsExplicitNullBosToken()
    {
        // Missing tokenizer_config.json: falls back to the numeric bos_token_id.
        string fallbackDir = MakeTempDir("bos_id_fallback");
        WriteFile(fallbackDir, "config.json", """{"model_type": "gemma4", "bos_token_id": 2}""");
        Assert.Equal([2], CreateResources(fallbackDir).GetLlmMetadata().StartToken.TokenIds.Ids);

        // An explicit "bos_token": null suppresses the fallback (e.g. Qwen checkpoints).
        string nullBosDir = MakeTempDir("bos_explicit_null");
        WriteFile(nullBosDir, "config.json", """{"model_type": "qwen3", "bos_token_id": 151643}""");
        WriteFile(nullBosDir, "tokenizer_config.json", """{"bos_token": null}""");
        Assert.Null(CreateResources(nullBosDir).GetLlmMetadata().StartToken);
    }

    [Fact]
    public void MissingTokenizerFilesReturnsNotFound()
    {
        var resources = CreateResources(WriteModelDir("missing_tokenizer"));
        Assert.Equal(StatusCode.NotFound, Code(() => resources.GetTokenizer()));
    }

    [Fact]
    public void FallsBackToSentencePieceTokenizerModel()
    {
        string modelDir = WriteModelDir("spm_fallback");
        File.Copy(SentencePieceModel, Path.Combine(modelDir, "tokenizer.model"));
        Assert.True(CreateResources(modelDir).GetTokenizer().VocabSize > 0);
    }

    [Fact]
    public void DualTokenizerJsonAndSentencePieceModel()
    {
        string modelDir = WriteModelDir("dual_tokenizers");
        WriteFile(modelDir, "tokenizer.json", WordLevelTokenizerJson(16));
        File.Copy(SentencePieceModel, Path.Combine(modelDir, "tokenizer.model"));
        // tokenizer.json is preferred.
        Assert.Equal(16, CreateResources(modelDir).GetTokenizer().VocabSize);
    }

    [Fact]
    public void RejectsOversizedMetadataFiles()
    {
        const long tooLargeBytes = 16L * 1024 * 1024 + 1;
        static void Resize(string path, long size)
        {
            using var f = new FileStream(path, FileMode.Open);
            f.SetLength(size);
        }

        string oversizedConfigDir = MakeTempDir("oversized_config");
        WriteFile(oversizedConfigDir, "config.json", "{}");
        Resize(Path.Combine(oversizedConfigDir, "config.json"), tooLargeBytes);
        Assert.Equal(StatusCode.ResourceExhausted, Code(() => CreateResources(oversizedConfigDir)));

        // An oversized chat_template.jinja is an error rather than a fallback to tokenizer_config.json.
        string oversizedJinjaDir = WriteModelDir("oversized_jinja");
        WriteFile(oversizedJinjaDir, "tokenizer_config.json", """{"chat_template": "fallback"}""");
        WriteFile(oversizedJinjaDir, "chat_template.jinja", "x");
        Resize(Path.Combine(oversizedJinjaDir, "chat_template.jinja"), tooLargeBytes);
        Assert.Equal(StatusCode.ResourceExhausted, Code(() => CreateResources(oversizedJinjaDir)));

        // So is an oversized tokenizer-compat/chat_template.jinja.
        string oversizedCompatDir = WriteModelDir("oversized_compat_jinja");
        string compatDir = Path.Combine(oversizedCompatDir, "tokenizer-compat");
        Directory.CreateDirectory(compatDir);
        WriteFile(compatDir, "chat_template.jinja", "x");
        Resize(Path.Combine(compatDir, "chat_template.jinja"), tooLargeBytes);
        Assert.Equal(StatusCode.ResourceExhausted, Code(() => CreateResources(oversizedCompatDir)));
    }

    [Fact]
    public void FallsBackToTokenizerCompatDirectory()
    {
        string modelDir = WriteModelDir("tokenizer_compat");
        string compatDir = Path.Combine(modelDir, "tokenizer-compat");
        Directory.CreateDirectory(compatDir);
        WriteFile(compatDir, "tokenizer_config.json", """{"bos_token": null, "eos_token": "<|im_end|>"}""");
        WriteFile(compatDir, "chat_template.jinja", "from tokenizer-compat");
        WriteFile(compatDir, "tokenizer.json", WordLevelTokenizerJson(16));
        var resources = CreateResources(modelDir);
        var metadata = resources.GetLlmMetadata();
        Assert.Null(metadata.StartToken);
        Assert.Single(metadata.StopTokens);
        Assert.Equal("<|im_end|>", metadata.StopTokens[0].TokenStr);
        Assert.Equal("from tokenizer-compat", metadata.JinjaPromptTemplate);
        var tokenizer = resources.GetTokenizer();
        Assert.Equal(16, tokenizer.VocabSize);
        Assert.Equal([3, 4], tokenizer.TextToTokenIds("t3 t4"));

        // Root files take precedence over tokenizer-compat/.
        WriteFile(modelDir, "chat_template.jinja", "from root");
        Assert.Equal("from root", CreateResources(modelDir).GetLlmMetadata().JinjaPromptTemplate);
    }

    [Fact]
    public void ChatTemplateRootPrecedenceOverTokenizerCompat()
    {
        // The root tokenizer_config.json chat_template beats tokenizer-compat/chat_template.jinja.
        string rootCfgDir = WriteModelDir("chat_tmpl_root_cfg_wins");
        string rootCfgCompat = Path.Combine(rootCfgDir, "tokenizer-compat");
        Directory.CreateDirectory(rootCfgCompat);
        WriteFile(rootCfgDir, "tokenizer_config.json", """{"chat_template": "from root tokenizer_config"}""");
        WriteFile(rootCfgCompat, "chat_template.jinja", "from compat jinja");
        Assert.Equal("from root tokenizer_config", CreateResources(rootCfgDir).GetLlmMetadata().JinjaPromptTemplate);

        // Without a root chat_template, tokenizer-compat/tokenizer_config.json's.
        string compatCfgDir = WriteModelDir("chat_tmpl_compat_cfg");
        string compatCfgCompat = Path.Combine(compatCfgDir, "tokenizer-compat");
        Directory.CreateDirectory(compatCfgCompat);
        WriteFile(compatCfgDir, "tokenizer_config.json", """{"bos_token": null}""");
        WriteFile(compatCfgCompat, "tokenizer_config.json", """{"chat_template": "from compat tokenizer_config"}""");
        Assert.Equal("from compat tokenizer_config", CreateResources(compatCfgDir).GetLlmMetadata().JinjaPromptTemplate);
    }

    [Fact]
    public void FallsBackToTokenizerCompatSentencePieceModel()
    {
        string modelDir = WriteModelDir("compat_spm_fallback");
        string compatDir = Path.Combine(modelDir, "tokenizer-compat");
        Directory.CreateDirectory(compatDir);
        File.Copy(SentencePieceModel, Path.Combine(compatDir, "tokenizer.model"));
        Assert.True(CreateResources(modelDir).GetTokenizer().VocabSize > 0);
    }

    [Fact]
    public void PopulatesQwen4MetadataForQwen4ModelTypes()
    {
        foreach (string modelType in new[] { "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "qwen4moe", "qwen4_exp", "qwen4_exp_text", "qwen4exp" })
        {
            string dir = MakeTempDir("qwen4_" + modelType);
            WriteFile(dir, "config.json", $"{{\"model_type\": \"{modelType}\"}}");
            var metadata = CreateResources(dir).GetLlmMetadata();
            Assert.NotNull(metadata.LlmModelType.Qwen4);
            Assert.True(metadata.SupportsThinking);
            Assert.True(metadata.SupportsFunctionCalling);
            Assert.Single(metadata.Channels);
            Assert.Equal("thought", metadata.Channels[0].ChannelName);
            Assert.Equal("<think>", metadata.Channels[0].Start);
            Assert.Equal("</think>", metadata.Channels[0].End);
            Assert.True(metadata.Channels[0].IsReasoningChannel);
            Assert.Equal("<tool_call>", metadata.ToolCallConfig.FenceStart);
            Assert.Equal("</tool_call>", metadata.ToolCallConfig.FenceEnd);
            Assert.NotNull(metadata.ToolCallConfig.RegexSyntax);
        }
    }
}
