// Golden tests of the builder port against upstream's Python builder (python/litert_lm_builder): the recipes of
// tests/golden/litertlm_builder/cases.json built by both (tools/golden/make_litertlm_builder_golden.py records the
// bytes, the peek output and the unpacked files of upstream's builder), peek / unpack of the repository's .litertlm
// files, and Python protobuf's text format on the text protos in inputs/.
using System.Security.Cryptography;
using System.Text.Json;
using Google.Protobuf;
using Litert.Lm.Proto;
using LiteRT.LM.Builder;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LitertLmBuilderGoldenTests : IDisposable
{
    private static readonly string GoldenDir = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "litertlm_builder");
    private static readonly JsonDocument Spec = JsonDocument.Parse(File.ReadAllText(Path.Combine(GoldenDir, "cases.json")));
    private static readonly JsonDocument Golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(GoldenDir, "builder_golden.json")));
    private const string SourceDateEpoch = "1700000000";

    private readonly string _dir = Directory.CreateTempSubdirectory("litertlm_builder_golden").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    public static TheoryData<string> CaseNames => [.. Spec.RootElement.GetProperty("cases").EnumerateObject().Select(p => p.Name)];

    public static TheoryData<string> PeekFiles => [.. Spec.RootElement.GetProperty("peek_files").EnumerateArray().Select(e => e.GetString()!)];

    public static TheoryData<string> TextFormatFiles => [.. Golden.RootElement.GetProperty("text_format").EnumerateObject().Select(p => p.Name)];

    private static object JsonValue(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.String => e.GetString()!,
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.Number when e.TryGetInt64(out long l) => l,
        JsonValueKind.Number when e.TryGetUInt64(out ulong u) => u,
        JsonValueKind.Number => e.GetDouble(),
        _ => throw new ArgumentException(e.ToString()),
    };

    private static Metadata ToMetadata(JsonElement m) =>
        new(m.GetProperty("key").GetString()!, JsonValue(m.GetProperty("value")), Metadata.ParseDType(m.GetProperty("dtype").GetString()!));

    internal static LitertLmFileBuilder RunOps(JsonElement recipe)
    {
        if (recipe.TryGetProperty("toml", out var toml)) return LitertLmFileBuilder.FromTomlStr(toml.GetString()!, TestData.Root);
        var b = new LitertLmFileBuilder();
        foreach (var op in recipe.GetProperty("ops").EnumerateArray())
        {
            string P() => Path.Combine(TestData.Root, op.GetProperty("path").GetString()!);
            string? S(string key) => op.TryGetProperty(key, out var v) ? v.GetString() : null;
            bool? Bo(string key) => op.TryGetProperty(key, out var v) ? v.GetBoolean() : null;
            int? I(string key) => op.TryGetProperty(key, out var v) ? v.GetInt32() : null;
            ModelType? Mt() => op.TryGetProperty("model_type", out var v) ? ModelType.FromObject(JsonValue(v)) : (ModelType?)null;
            List<Metadata>? md = op.TryGetProperty("additional_metadata", out var am) ? [.. am.EnumerateArray().Select(ToMetadata)] : null;
            switch (op.GetProperty("op").GetString())
            {
                case "system": b.AddSystemMetadata(ToMetadata(op)); break;
                case "llm_metadata":
                    b.AddLlmMetadata(P(), md, S("jinja") is { } j ? Path.Combine(TestData.Root, j) : null, S("min_runtime_version"), Bo("supports_thinking"),
                        Bo("supports_function_calling"), I("max_num_patches"), I("pooling_kernel_size"));
                    break;
                case "executor_metadata": b.AddExecutorMetadata(P(), md); break;
                case "embedding_metadata": b.AddEmbeddingMetadata(P(), md); break;
                case "speech2text_metadata": b.AddSpeech2TextMetadata(P(), md); break;
                case "text2speech_metadata": b.AddText2SpeechMetadata(P(), md); break;
                case "text2image_metadata": b.AddText2ImageMetadata(P(), md); break;
                case "any2any_metadata": b.AddAny2AnyMetadata(P(), md); break;
                case "tflite_model": b.AddTfLiteModel(P(), Mt()!.Value, S("backend_constraint"), S("prefer_activation_type"), md); break;
                case "tflite_weights": b.AddTfLiteWeights(P(), Mt()!.Value, md); break;
                case "sp_tokenizer": b.AddSentencePieceTokenizer(P(), Mt(), md); break;
                case "hf_tokenizer": b.AddHfTokenizer(P(), Mt(), md); break;
                case "generic_binary_data": b.AddGenericBinaryData(P(), md); break;
                case "set_backend_constraint": b.SetBackendConstraint(Mt()!.Value, S("backend_constraint")); break;
                default: throw new ArgumentException(op.ToString());
            }
        }
        return b;
    }

    private static Dictionary<string, string> ReadDump(string dir)
    {
        var files = new Dictionary<string, string>();
        foreach (var path in Directory.GetFiles(dir).Order(StringComparer.Ordinal))
        {
            string name = Path.GetFileName(path);
            files[name] = name.EndsWith(".toml", StringComparison.Ordinal) || name.EndsWith(".pbtext", StringComparison.Ordinal)
                ? File.ReadAllText(path)
                : "sha256:" + Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
        }
        return files;
    }

    private static void AssertDump(JsonElement expected, string dir)
    {
        var actual = ReadDump(dir);
        Assert.Equal(expected.EnumerateObject().Select(p => p.Name).Order(StringComparer.Ordinal), actual.Keys);
        foreach (var p in expected.EnumerateObject()) Assert.Equal(p.Value.GetString(), actual[p.Name]);
    }

    private static string Peek(string path, string? dumpDir = null)
    {
        var sw = new StringWriter { NewLine = "\n" };
        LitertlmPeek.PeekLitertlmFile(path, dumpDir, sw);
        return sw.ToString();
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void BuildsTheBytesOfUpstreamsBuilder(string name)
    {
        var recipe = Spec.RootElement.GetProperty("cases").GetProperty(name);
        var expected = Golden.RootElement.GetProperty("cases").GetProperty(name);
        var builder = RunOps(recipe);
        string path = Path.Combine(_dir, name + ".litertlm");
        using (var f = new FileStream(path, FileMode.Create, FileAccess.ReadWrite))
            builder.Build(f, new BuildOptions
            {
                SourceDateEpoch = SourceDateEpoch,
                WeightsInModelGraph = true,
                ValidateMetadata = recipe.TryGetProperty("validate_metadata", out var v) && v.GetBoolean(),
            });

        byte[] data = File.ReadAllBytes(path);
        int headerEnd = (int)BitConverter.ToUInt64(data, 24);
        Assert.Equal(expected.GetProperty("header_hex").GetString(), Convert.ToHexStringLower(data.AsSpan(0, headerEnd)));
        Assert.Equal(expected.GetProperty("size").GetInt64(), data.LongLength);
        Assert.Equal(expected.GetProperty("sha256").GetString(), Convert.ToHexStringLower(SHA256.HashData(data)));
        Assert.Equal(expected.GetProperty("peek").GetString(), Peek(path));
        string dump = Path.Combine(_dir, name + "_dump");
        Peek(path, dump);
        AssertDump(expected.GetProperty("dump"), dump);

        // The unpacked model.toml packs the same sections again.
        var rebuilt = LitertLmFileBuilder.FromTomlFile(Path.Combine(dump, "model.toml"));
        using var ms = new MemoryStream();
        rebuilt.Build(ms, new BuildOptions { SourceDateEpoch = SourceDateEpoch, WeightsInModelGraph = true });
        Assert.Equal(builder.Sections.Select(s => s.DataType), rebuilt.Sections.Select(s => s.DataType));
    }

    [Theory]
    [MemberData(nameof(PeekFiles))]
    public void PeeksAndUnpacksLikeUpstream(string file)
    {
        var expected = Golden.RootElement.GetProperty("peek_files").GetProperty(file);
        string path = Path.Combine(TestData.Root, file);
        Assert.Equal(expected.GetProperty("peek").GetString(), Peek(path));
        string dump = Path.Combine(_dir, "dump");
        Peek(path, dump);
        AssertDump(expected.GetProperty("dump"), dump);
    }

    private static readonly Dictionary<string, MessageParser> Parsers = new()
    {
        ["LlmMetadata"] = LlmMetadata.Parser,
        ["ExecutorMetadata"] = ExecutorMetadata.Parser,
        ["EmbeddingMetadata"] = EmbeddingMetadata.Parser,
        ["Text2SpeechMetadata"] = Text2SpeechMetadata.Parser,
        ["Any2AnyMetadata"] = Any2AnyMetadata.Parser,
    };

    [Theory]
    [MemberData(nameof(TextFormatFiles))]
    public void TextFormatMatchesPythonProtobuf(string file)
    {
        var expected = Golden.RootElement.GetProperty("text_format").GetProperty(file);
        var parser = Parsers[expected.GetProperty("type").GetString()!];
        var message = parser.ParseFrom(ByteString.Empty);
        TextFormat.Merge(File.ReadAllText(Path.Combine(GoldenDir, "inputs", file)), message);
        Assert.Equal(expected.GetProperty("binary_hex").GetString(), Convert.ToHexStringLower(message.ToByteArray()));
        Assert.Equal(expected.GetProperty("text").GetString(), TextFormat.MessageToString(message));
        // The printed text parses back to the same message.
        var reparsed = parser.ParseFrom(ByteString.Empty);
        TextFormat.Merge(TextFormat.MessageToString(message), reparsed);
        Assert.Equal(message, reparsed);
    }
}
