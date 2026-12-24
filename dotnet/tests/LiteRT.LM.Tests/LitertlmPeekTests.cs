// Ports of python/litert_lm_builder/litertlm_peek_test.py, litertlm_core_test.py and litertlm_builder_cli_test.py.
// Port notes: the CLI runs in process (LitertlmBuilderCli.Run) instead of as a subprocess; the peek cases that mock
// get_model_type / the section objects build small files instead.
using System.Text;
using Google.Protobuf;
using Litert.Lm.Proto;
using LiteRT.LM.Builder;
using LiteRT.LM.Schema;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LitertlmPeekTests : IDisposable
{
    private readonly string _tempDir = Directory.CreateTempSubdirectory("litertlm_peek_test").FullName;

    public void Dispose() => Directory.Delete(_tempDir, recursive: true);

    private static string Peek(string path, string? dumpDir)
    {
        var sw = new StringWriter { NewLine = "\n" };
        LitertlmPeek.PeekLitertlmFile(path, dumpDir, sw);
        return sw.ToString();
    }

    private string File_(string name, byte[] content)
    {
        string p = Path.Combine(_tempDir, name);
        File.WriteAllBytes(p, content);
        return p;
    }

    [Fact]
    public void ProcessLitertlmFile()
    {
        string stdout = Peek(TestData.Schema("test_tok_tfl_llm.litertlm"), null);
        Assert.NotEmpty(stdout);
        foreach (var s in new[] { "LiteRT-LM Version:", "System Metadata", "Sections", "SP_Tokenizer", "TFLiteModel", "LlmMetadataProto",
                     "<<<<<<<< start of LlmMetadata" })
            Assert.Contains(s, stdout);
    }

    [Fact]
    public void ProcessLitertlmFileHfTokenizer()
    {
        string stdout = Peek(TestData.Schema("test_hf_tokenizer.litertlm"), null);
        foreach (var s in new[] { "LiteRT-LM Version:", "System Metadata", "Sections", "HF_Tokenizer_Zlib" }) Assert.Contains(s, stdout);
    }

    [Fact]
    public void ProcessLitertlmFileTokenizerTflite()
    {
        string stdout = Peek(TestData.Schema("test_tokenizer_tflite.litertlm"), null);
        foreach (var s in new[] { "LiteRT-LM Version:", "System Metadata", "Sections", "SP_Tokenizer", "TFLiteModel" }) Assert.Contains(s, stdout);
    }

    [Fact]
    public void ProcessLitertlmFileWithDumpFiles()
    {
        string dump = Path.Combine(_tempDir, "dump");
        string stdout = Peek(TestData.Schema("test_tok_tfl_llm.litertlm"), dump);
        foreach (var s in new[] { "LiteRT-LM Version:", "System Metadata", "Sections", "SP_Tokenizer", "TFLiteModel", "LlmMetadataProto",
                     "<<<<<<<< start of LlmMetadata" })
            Assert.Contains(s, stdout);
        Assert.True(File.Exists(Path.Combine(dump, "Section0_SP_Tokenizer.spiece")));
        Assert.True(File.Exists(Path.Combine(dump, "Section1_TFLiteModel_tf_lite_prefill_decode.tflite")));
        Assert.True(File.Exists(Path.Combine(dump, "LlmMetadataProto.pbtext")));
        Assert.Equal("""
            [system_metadata]
            entries = [
              { key = "arch", value_type = "String", value = "all" },
              { key = "version", value_type = "String", value = "0.1" },
            ]

            [[section]]
            additional_metadata = [
              { key = "vocab_size", value_type = "Int32", value = 10000 },
              { key = "algorithm", value_type = "String", value = "bpe" },
            ]
            section_type = "SP_Tokenizer"
            data_path = "Section0_SP_Tokenizer.spiece"

            [[section]]
            additional_metadata = [
              { key = "quantized", value_type = "Bool", value = true },
              { key = "model_size", value_type = "Int32", value = 1234567 },
            ]
            model_type = "prefill_decode"
            section_type = "TFLiteModel"
            data_path = "Section1_TFLiteModel_tf_lite_prefill_decode.tflite"

            [[section]]
            additional_metadata = [
              { key = "model", value_type = "String", value = "gemma3" },
            ]
            section_type = "LlmMetadata"
            data_path = "LlmMetadataProto.pbtext"

            [[section]]
            section_type = "GenericBinaryData"
            data_path = "Section3_GenericBinaryData.bin"

            """.ReplaceLineEndings("\n"), File.ReadAllText(Path.Combine(dump, "model.toml")));
    }

    [Fact]
    public void DumpedLitertlmFileCanBeRebuilt()
    {
        string dump = Path.Combine(_tempDir, "dump");
        Peek(TestData.Schema("test_tok_tfl_llm.litertlm"), dump);
        string toml = Path.Combine(dump, "model.toml");
        Assert.True(File.Exists(toml));
        using var f = new FileStream(Path.Combine(_tempDir, "rebuilt.litertlm"), FileMode.Create, FileAccess.ReadWrite);
        LitertLmFileBuilder.FromTomlFile(toml).Build(f);
    }

    [Fact]
    public void PeekLitertlmFileDumpsMultiChunkSections()
    {
        int weightsSize = 2 * LitertlmPeek.DumpChunkSizeBytes + 54321, binarySize = 2 * LitertlmPeek.DumpChunkSizeBytes + 12345;
        byte[] weights = [.. Enumerable.Range(0, weightsSize).Select(i => (byte)(i % 251))];
        byte[] binary = [.. Enumerable.Range(0, binarySize).Select(i => (byte)(i % 241))];
        var builder = new LitertLmFileBuilder();
        builder.AddTfLiteWeights(File_("weights.bin", weights), "prefill_decode");
        builder.AddGenericBinaryData(File_("extra.bin", binary));
        string path = Path.Combine(_tempDir, "multi_chunk.litertlm");
        // Port note: upstream's test runs with google3's DEFAULT_WEIGHTS_IN_MODEL_GRAPH (true); with the OSS default the
        // weights section, which has no model, would be dropped.
        using (var f = new FileStream(path, FileMode.Create, FileAccess.ReadWrite)) builder.Build(f, new BuildOptions { WeightsInModelGraph = true });
        string dump = Path.Combine(_tempDir, "dump");
        LitertlmPeek.PeekLitertlmFile(path, dump, TextWriter.Null);
        Assert.Equal(weights, File.ReadAllBytes(Path.Combine(dump, "Section0_TFLiteWeights_tf_lite_prefill_decode.weight")));
        Assert.Equal(binary, File.ReadAllBytes(Path.Combine(dump, "Section1_GenericBinaryData.bin")));
    }

    // A weights section with and without a model_type (written with the writer, which does not require one).
    [Theory]
    [InlineData("decoder", 0, "Section0_TFLiteWeights_decoder.weight")]
    [InlineData(null, 1, "Section1_TFLiteWeights.weight")]
    public void GetTfLiteWeightFilename(string? modelType, int index, string expected)
    {
        string path = Path.Combine(_tempDir, "w.litertlm");
        File.WriteAllBytes(path, []);
        using (var file = LiteRT.LM.Util.ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            var section = writer.BeginSection(AnySectionDataType.TFLiteWeights,
                modelType == null ? [] : [new LitertlmWriter.StringItem("model_type", modelType)]);
            section.Append("0123456789");
            section.Finish();
            writer.Finish([]);
        }
        using var header = LitertlmPeek.ReadLitertlmHeader(path, TextWriter.Null);
        Assert.Equal(expected, LitertlmPeek.TfLiteWeightFilename(header.Metadata.SectionMetadata.Objects[0], index));
        string dump = Path.Combine(_tempDir, "dump");
        var output = new StringWriter();
        LitertlmPeek.PeekLitertlmFile(path, dump, output);
        Assert.Equal("0123456789"u8.ToArray(), File.ReadAllBytes(Path.Combine(dump, $"Section0_TFLiteWeights{(modelType == null ? "" : "_" + modelType)}.weight")));
        Assert.Contains(" dumped to", output.ToString());
    }

    private sealed class RecordingStream(byte[] data) : MemoryStream(data)
    {
        public List<int> ReadSizes { get; } = [];

        public override int Read(byte[] buffer, int offset, int count)
        {
            ReadSizes.Add(count);
            return base.Read(buffer, offset, count);
        }
    }

    [Theory]
    [InlineData("PREFIX_", "_SUFFIX", "tail")]
    [InlineData("HEADER_", "_TRAILER", "end")]
    public void DumpSectionReadsInBoundedChunks(string prefix, string suffix, string tail)
    {
        const int chunk = LitertlmPeek.DumpChunkSizeBytes;
        byte[] payload = [.. Enumerable.Repeat((byte)'a', chunk), .. Enumerable.Repeat((byte)'b', chunk), .. Encoding.ASCII.GetBytes(tail)];
        var stream = new RecordingStream([.. Encoding.ASCII.GetBytes(prefix), .. payload, .. Encoding.ASCII.GetBytes(suffix)]);
        string path = Path.Combine(_tempDir, "chunked.weight");
        LitertlmPeek.DumpSectionBytes(stream, (ulong)prefix.Length, (ulong)(prefix.Length + payload.Length), path);
        Assert.Equal([chunk, chunk, tail.Length], stream.ReadSizes);
        Assert.Equal(payload, File.ReadAllBytes(path));
    }

    [Fact]
    public void KvpToDict()
    {
        using var header = LitertlmHeader.Read(TestData.Schema("test_tok_tfl_llm.litertlm"));
        var items = header.Metadata.SectionMetadata.Objects[1].Items;
        var dicts = Enumerable.Range(0, items.Length).Select(i => LitertlmPeek.KvpToDict(items[i])).ToList();
        Assert.Contains(("model_type", (object?)"tf_lite_prefill_decode", "String"), dicts);
        Assert.Contains(("quantized", (object?)true, "Bool"), dicts);
        Assert.Contains(("model_size", (object?)1234567, "Int32"), dicts);
    }

    private string ExecutorFile(int maxHistorySize) => File_("executor.pb",
        new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata { MaxHistorySize = maxHistorySize } }.ToByteArray());

    [Fact]
    public void PeekExecutorMetadata()
    {
        var builder = new LitertLmFileBuilder();
        builder.AddExecutorMetadata(ExecutorFile(8));
        string output = Path.Combine(_tempDir, "test.litertlm");
        using (var f = new FileStream(output, FileMode.Create, FileAccess.ReadWrite)) builder.Build(f);
        string stdout = Peek(output, _tempDir);
        Assert.Contains("<<<<<<<< start of ExecutorMetadata", stdout);
        Assert.Contains("max_history_size: 8", stdout);
        Assert.Contains(">>>>>>>> end of ExecutorMetadata", stdout);
    }

    [Fact]
    public void DumpOmitsSha256FromAdditionalMetadata()
    {
        var builder = new LitertLmFileBuilder();
        builder.AddExecutorMetadata(ExecutorFile(8), [new Metadata("custom_key", "custom_value", DType.String)]);
        string output = Path.Combine(_tempDir, "test.litertlm");
        using (var f = new FileStream(output, FileMode.Create, FileAccess.ReadWrite)) builder.Build(f);
        string dump = Path.Combine(_tempDir, "dump");
        // sha256 is still printed.
        Assert.Contains("Key: sha256", Peek(output, dump));
        string toml = File.ReadAllText(Path.Combine(dump, "model.toml"));
        Assert.DoesNotContain("sha256", toml);
        Assert.Contains("custom_key", toml);
        Assert.Contains("custom_value", toml);
    }

    // ---- litertlm_core_test.py ----

    [Theory]
    [InlineData(AnySectionDataType.None, "NONE")]
    [InlineData(AnySectionDataType.GenericBinaryData, "GenericBinaryData")]
    [InlineData(AnySectionDataType.TFLiteModel, "TFLiteModel")]
    [InlineData(AnySectionDataType.SpTokenizer, "SP_Tokenizer")]
    [InlineData(AnySectionDataType.LlmMetadataProto, "LlmMetadataProto")]
    [InlineData(AnySectionDataType.HfTokenizerZlib, "HF_Tokenizer_Zlib")]
    public void AnySectionDataTypeToString(AnySectionDataType type, string expected)
    {
        Assert.Equal(expected, LitertlmCore.AnySectionDataTypeToString(type));
    }

    [Fact]
    public void AnySectionDataTypeToStringUnknown()
    {
        Assert.Throws<ArgumentException>(() => LitertlmCore.AnySectionDataTypeToString(999));
    }
}

public sealed class LitertlmBuilderCliTests : IDisposable
{
    private const string TomlTemplate = """

        # A template for testing the TOML parser.

        [system_metadata]
        entries = [
          { key = "author", value_type = "String", value = "The ODML Authors" }
        ]

        [[section]]
        # Section 0: LlmMetadataProto
        section_type = "LlmMetadata"
        data_path = "{LLM_METADATA_PATH}"

        [[section]]
        # Section 1: HF_Tokenizer
        section_type = "HF_Tokenizer"
        data_path = "{HF_TOKENIZER_PATH}"

        [[section]]
        # Section 2: TFLiteModel (Embedder)
        section_type = "TFLiteModel"
        model_type = "EMBEDDER"
        data_path = "{EMBEDDER_PATH}"

        [[section]]
        # Section 3: TFLiteModel (Prefill/Decode)
        section_type = "TFLiteModel"
        model_type = "PREFILL_DECODE"
        backend_constraint = "GPU"
        data_path = "{PREFILL_DECODE_PATH}"
        additional_metadata = [
          { key = "License", value_type = "String", value = "Example" }
        ]

        """;

    private readonly string _tempDir = Directory.CreateTempSubdirectory("litertlm_builder_cli_test").FullName;

    public void Dispose() => Directory.Delete(_tempDir, recursive: true);

    private string CreatePlaceholderFile(string filename, byte[] content)
    {
        string path = Path.Combine(_tempDir, filename);
        File.WriteAllBytes(path, content);
        return path;
    }

    private string CreatePlaceholderFile(string filename, string content) => CreatePlaceholderFile(filename, Encoding.UTF8.GetBytes(content));

    private static (int Code, string Stdout, string Stderr) Run(params string[] args)
    {
        var stdout = new StringWriter();
        var stderr = new StringWriter();
        int code = LitertlmBuilderCli.Run(args, stdout, stderr);
        return (code, stdout.ToString(), stderr.ToString());
    }

    // _run_command: the arguments, then `output --path <file> --weights-in-model-graph`.
    private string RunCommand(params string[] args)
    {
        string output = Path.Combine(_tempDir, "litertlm.litertlm");
        var (code, stdout, stderr) = Run([.. args, "output", "--path", output, "--weights-in-model-graph"]);
        if (code != 0) throw new InvalidOperationException($"command failed ({code}):\n{stdout}\n{stderr}");
        return output;
    }

    private string PeekFile(string path)
    {
        var sw = new StringWriter { NewLine = "\n" };
        LitertlmPeek.PeekLitertlmFile(path, _tempDir, sw);
        return sw.ToString();
    }

    [Fact]
    public void SystemMetadata()
    {
        string ss = PeekFile(RunCommand("system_metadata", "--str", "key1", "value1"));
        Assert.Contains("Key: key1, Value (String): value1", ss);
        Assert.Contains("Sections (0)", ss);
    }

    [Fact]
    public void LlmMetadataCommand()
    {
        string meta = CreatePlaceholderFile("llm.pb", new LlmMetadata { MaxNumTokens = 123 }.ToByteArray());
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "llm_metadata", "--path", meta));
        Assert.Contains("max_num_tokens: 123", ss);
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Key: my_key, Value (Int32): 23", ss);
    }

    [Fact]
    public void ExecutorMetadataCommand()
    {
        string meta = CreatePlaceholderFile("executor.pb",
            new ExecutorMetadata { LlmExecutorMetadata = new LlmExecutorMetadata { MaxHistorySize = 5 } }.ToByteArray());
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "executor_metadata", "--path", meta));
        Assert.Contains("max_history_size: 5", ss);
        Assert.Contains("Sections (1)", ss);
    }

    [Fact]
    public void TfLiteModel()
    {
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content");
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "tflite_model", "--path", tflite, "--model_type", "prefill_decode",
            "--str_metadata", "model_version", "1.0.1", "--backend_constraint", "CPU"));
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Data Type:    TFLiteModel", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_prefill_decode", ss);
        Assert.Contains("Key: model_version, Value (String): 1.0.1", ss);
        Assert.Contains("Key: backend_constraint, Value (String): cpu", ss);
    }

    [Fact]
    public void TfLiteWeights()
    {
        string weights = CreatePlaceholderFile("model.weights", "dummy tflite weights content");
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "tflite_weights", "--path", weights, "--model_type", "prefill_decode",
            "--str_metadata", "weights_version", "1.0.1"));
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Data Type:    TFLiteWeights", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_prefill_decode", ss);
        Assert.Contains("Key: weights_version, Value (String): 1.0.1", ss);
    }

    [Fact]
    public void SpTokenizer()
    {
        string sp = CreatePlaceholderFile("sp.model", "dummy sp content");
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "sp_tokenizer", "--path", sp, "--str_metadata", "tokenizer_version", "1.0.1"));
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Data Type:    SP_Tokenizer", ss);
        Assert.Contains("Key: tokenizer_version, Value (String): 1.0.1", ss);
    }

    [Fact]
    public void HfTokenizer()
    {
        string hf = CreatePlaceholderFile("tokenizer.json", "{\"version\": \"1.0\"}");
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "hf_tokenizer", "--path", hf, "--str_metadata", "tokenizer_version", "1.0.1"));
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Data Type:    HF_Tokenizer_Zlib", ss);
        Assert.Contains("Key: tokenizer_version, Value (String): 1.0.1", ss);
    }

    [Fact]
    public void EndToEnd()
    {
        string sp = CreatePlaceholderFile("sp.model", "dummy sp content");
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content");
        string meta = CreatePlaceholderFile("llm.pb", new LlmMetadata { MaxNumTokens = 123 }.ToByteArray());
        string ss = PeekFile(RunCommand("system_metadata", "--str", "Authors", "ODML team", "sp_tokenizer", "--path", sp,
            "tflite_model", "--path", tflite, "--model_type", "embedder", "tflite_model", "--path", tflite, "--model_type", "prefill_decode",
            "--backend_constraint", "GPU", "llm_metadata", "--path", meta));
        Assert.Contains("Sections (4)", ss);
        Assert.Contains("Data Type:    SP_Tokenizer", ss);
        Assert.Contains("Data Type:    TFLiteModel", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_embedder", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_prefill_decode", ss);
        Assert.Contains("Key: backend_constraint, Value (String): gpu", ss);
        Assert.Contains("Data Type:    LlmMetadataProto", ss);
        Assert.Contains("max_num_tokens: 123", ss);
    }

    [Fact]
    public void TomlFile()
    {
        string hf = CreatePlaceholderFile("tokenizer.json", "{\"version\": \"1.0\"}").Replace('\\', '/');
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content").Replace('\\', '/');
        string meta = CreatePlaceholderFile("llm.pb", new LlmMetadata { MaxNumTokens = 123 }.ToByteArray()).Replace('\\', '/');
        string toml = CreatePlaceholderFile("test.toml", TomlTemplate.Replace("{LLM_METADATA_PATH}", meta).Replace("{HF_TOKENIZER_PATH}", hf)
            .Replace("{EMBEDDER_PATH}", tflite).Replace("{PREFILL_DECODE_PATH}", tflite));
        string ss = PeekFile(RunCommand("toml", "--path", toml));
        Assert.Contains("Sections (4)", ss);
        Assert.Contains("Data Type:    HF_Tokenizer_Zlib", ss);
        Assert.Contains("Data Type:    TFLiteModel", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_embedder", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_prefill_decode", ss);
        Assert.Contains("Key: backend_constraint, Value (String): gpu", ss);
        Assert.Contains("Data Type:    LlmMetadataProto", ss);
        Assert.Contains("max_num_tokens: 123", ss);
    }

    [Fact]
    public void TomlCannotBeUsedWithOtherArgs()
    {
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content");
        string toml = CreatePlaceholderFile("test.toml", TomlTemplate.Replace("{PREFILL_DECODE_PATH}", tflite));
        Assert.Throws<InvalidOperationException>(() => RunCommand("toml", "--path", toml, "system_metadata", "--str", "key1", "value1"));
    }

    [Fact]
    public void HelpRoot()
    {
        var (code, stdout, _) = Run("--help");
        Assert.Equal(0, code);
        Assert.Contains("Build a LiteRT-LM file from input files and metadata", stdout);
    }

    [Fact]
    public void HelpSubcommand()
    {
        var (code, stdout, _) = Run("system_metadata", "--help");
        Assert.Equal(0, code);
        Assert.Contains("Add one or more system metadata key-value pairs to the LiteRT-LM file.", stdout);
    }

    [Fact]
    public void OutputHelpIncludesWeightPlacementFlags()
    {
        var (code, stdout, _) = Run("output", "--help");
        Assert.Equal(0, code);
        Assert.Contains("--weights-in-model-graph", stdout);
        Assert.Contains("--dedupe-shared-weights", stdout);
        Assert.Contains("--moe-weights-in-model-graph", stdout);
    }

    // Unpacks a checked-in LiteRT-LM model and returns its TOML path.
    private string UnpackTestModel()
    {
        string unpackDir = Path.Combine(_tempDir, "unpacked_test_lm");
        var (code, _, stderr) = Run("unpack", "--input", TestData.Runtime("test_lm.litertlm"), "--output", unpackDir);
        Assert.True(code == 0, stderr);
        return Path.Combine(unpackDir, "model.toml");
    }

    private (int Code, string Output, string Stderr) PackToml(string tomlPath, params string[] outputArgs)
    {
        string output = Path.Combine(_tempDir, "repacked.litertlm");
        var (code, _, stderr) = Run(["toml", "--path", tomlPath, "output", "--path", output, .. outputArgs]);
        return (code, output, stderr);
    }

    [Fact]
    public void NoWeightsInModelGraphAppendsWeightSections()
    {
        var (code, output, stderr) = PackToml(UnpackTestModel(), "--weights-in-model-graph=false");
        Assert.True(code == 0, stderr);
        string ss = PeekFile(output);
        Assert.Contains("Data Type:    TFLiteModel", ss);
        Assert.Contains("Data Type:    TFLiteWeights", ss);
    }

    [Fact]
    public void WeightsInModelGraphHasNoWeightSections()
    {
        var (code, output, stderr) = PackToml(UnpackTestModel(), "--weights-in-model-graph");
        Assert.True(code == 0, stderr);
        string ss = PeekFile(output);
        Assert.Contains("Data Type:    TFLiteModel", ss);
        Assert.DoesNotContain("Data Type:    TFLiteWeights", ss);
    }

    [Fact]
    public void DedupeSharedWeightsRequiresWeightsOutsideModelGraph()
    {
        var (code, _, stderr) = PackToml(UnpackTestModel(), "--weights-in-model-graph", "--dedupe-shared-weights");
        Assert.NotEqual(0, code);
        Assert.Contains("--weights-in-model-graph=false", stderr);
    }

    [Fact]
    public void UnpackCommand()
    {
        string litertlm = RunCommand("system_metadata", "--str", "author", "ODML Team");
        string unpackDir = Path.Combine(_tempDir, "unpacked_cli");
        var (code, _, stderr) = Run("unpack", "--input", litertlm, "--output", unpackDir);
        Assert.True(code == 0, stderr);
        Assert.True(File.Exists(Path.Combine(unpackDir, "model.toml")));
    }

    [Fact]
    public void SpTokenizerWithModelType()
    {
        string sp = CreatePlaceholderFile("sp.model", "dummy sp content");
        string ss = PeekFile(RunCommand("system_metadata", "--int", "my_key", "23", "sp_tokenizer", "--path", sp, "--model_type", "prefill_decode"));
        Assert.Contains("Sections (1)", ss);
        Assert.Contains("Data Type:    SP_Tokenizer", ss);
        Assert.Contains("Key: model_type, Value (String): tf_lite_prefill_decode", ss);
    }

    [Fact]
    public void ValidateMetadataCli()
    {
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content");
        string meta = CreatePlaceholderFile("llm.pb", new LlmMetadata { MaxNumTokens = 123 }.ToByteArray());
        var (code, _, stderr) = Run("tflite_model", "--path", tflite, "--model_type", "prefill_decode", "llm_metadata", "--path", meta,
            "output", "--path", Path.Combine(_tempDir, "invalid.litertlm"), "--validate-metadata");
        Assert.NotEqual(0, code);
        Assert.Contains("supports_thinking", stderr);

        string valid = CreatePlaceholderFile("valid_llm.pb",
            new LlmMetadata { MaxNumTokens = 123, SupportsThinking = true, SupportsFunctionCalling = true }.ToByteArray());
        string validOutput = Path.Combine(_tempDir, "valid.litertlm");
        var (validCode, _, validStderr) = Run("tflite_model", "--path", tflite, "--model_type", "prefill_decode", "llm_metadata", "--path", valid,
            "output", "--path", validOutput, "--validate-metadata", "--weights-in-model-graph");
        Assert.True(validCode == 0, validStderr);
        Assert.True(File.Exists(validOutput));
    }

    [Fact]
    public void ValidateMetadataCliGemma3nVision()
    {
        string tflite = CreatePlaceholderFile("model.tflite", "dummy tflite content");
        string adapter = CreatePlaceholderFile("vision_adapter.tflite", "dummy vision adapter");
        var meta = new LlmMetadata { MaxNumTokens = 1024, SupportsThinking = true, SupportsFunctionCalling = false,
            LlmModelType = new LlmModelType { Gemma3N = new Gemma3N { ImageTensorHeight = 768, ImageTensorWidth = 768 } } };
        string metaPath = CreatePlaceholderFile("gemma3n_llm.pb", meta.ToByteArray());
        string output = Path.Combine(_tempDir, "gemma3n.litertlm");
        var (code, _, stderr) = Run("tflite_model", "--path", tflite, "--model_type", "prefill_decode", "tflite_model", "--path", adapter,
            "--model_type", "vision_adapter", "llm_metadata", "--path", metaPath, "output", "--path", output, "--validate-metadata", "--weights-in-model-graph");
        Assert.True(code == 0, stderr);
        Assert.True(File.Exists(output));
    }

    [Fact]
    public void PeekMain()
    {
        var stdout = new StringWriter();
        Assert.Equal(0, LitertlmBuilderCli.PeekMain(["--litertlm_file", TestData.Schema("test_hf_tokenizer.litertlm")], stdout, TextWriter.Null));
        Assert.Contains("HF_Tokenizer_Zlib", stdout.ToString());
        var stderr = new StringWriter();
        Assert.Equal(1, LitertlmBuilderCli.PeekMain([$"--litertlm_file={TestData.Schema("data.bin")}"], TextWriter.Null, stderr));
        Assert.Contains("Error processing file", stderr.ToString());
    }
}
