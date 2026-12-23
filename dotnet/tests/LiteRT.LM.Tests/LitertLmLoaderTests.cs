// Port of runtime/util/litert_lm_loader_test.cc and runtime/util/file_format_util_test.cc.
// Not ported: MissingSectionLogsHumanReadableEnumName (the port does not log; the NotFound message names the section,
// checked instead).
using Google.Protobuf;
using Google.Protobuf.WellKnownTypes;
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public class LitertLmLoaderTests
{
    private static readonly string TestLm = TestData.Runtime("test_lm.litertlm");

    private static StatusCode Code(Action action) => Assert.ThrowsAny<LiteRtLmException>(action).Code;

    private static LiteRtLmException Fails(Action action) => Assert.ThrowsAny<LiteRtLmException>(action);

    [Fact]
    public void InitializeWithInvalidOffsets()
    {
        string path = LitertlmTestFiles.TempPath("invalid_offsets.litertlm");
        LitertlmTestFiles.WriteDummyModelFile(path, LitertlmTestFiles.Metadata(new TestSection(100, 50, AnySectionDataType.TFLiteModel)));
        var e = Fails(() => LitertLmLoader.Create(MemoryMappedFile.Create(path)).Dispose());
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("invalid offsets", e.Message);
    }

    [Fact]
    public void GetSectionLocationNotFound()
    {
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(TestLm));
        Assert.Equal(StatusCode.NotFound, Code(() => loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLiteEmbedder))));
    }

    [Fact]
    public void GetEmbeddingMetadataSuccess()
    {
        string path = LitertlmTestFiles.TempPath("test_embedding_metadata.litertlm");
        LitertlmTestFiles.WriteDummyModelFile(path, LitertlmTestFiles.Metadata(new TestSection(32, 64, AnySectionDataType.EmbeddingMetadataProto)));
        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        Assert.NotNull(loader.GetEmbeddingMetadata());
        Assert.Equal(32, loader.GetEmbeddingMetadata()!.Value.Length);
        // A container whose only capability section is EmbeddingMetadata has no LlmMetadata.
        Assert.False(loader.HasLlmMetadata());
    }

    [Fact]
    public void HasLlmMetadataForLlmFile()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.True(loader.HasLlmMetadata());
        Assert.True(loader.GetLlmMetadata().Length > 0);
    }

    [Fact]
    public void InitializeWithSentencePieceFile()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.Null(loader.GetHuggingFaceTokenizer());
        Assert.True(loader.GetSentencePieceTokenizer()!.Value.Length > 0);
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        Assert.True(loader.GetLlmMetadata().Length > 0);
        // A TFLite model the file does not have.
        Assert.Equal(0, loader.GetTFLiteModel(LlmModelType.TfLiteEmbedder).Length);
    }

    [Fact]
    public void InitializeWithHuggingFaceFile()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestData.Runtime("test_hf_tokenizer.litertlm")));
        Assert.True(loader.GetHuggingFaceTokenizer()!.Length > 0);
        Assert.Null(loader.GetSentencePieceTokenizer());
    }

    [Fact]
    public void InitializeWithMemoryMappedFile()
    {
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(TestLm));
        Assert.Null(loader.GetHuggingFaceTokenizer());
        Assert.True(loader.GetSentencePieceTokenizer()!.Value.Length > 0);
        Assert.True(loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length > 0);
        Assert.True(loader.GetLlmMetadata().Length > 0);
        Assert.Equal(0, loader.GetTFLiteModel(LlmModelType.TfLiteEmbedder).Length);
    }

    [Fact]
    public void GetSectionLocationSizeMatch()
    {
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(TestLm));
        var sp = loader.GetSectionLocation(new BufferKey(AnySectionDataType.SpTokenizer));
        Assert.Equal(sp.End - sp.Begin, (ulong)loader.GetSentencePieceTokenizer()!.Value.Length);
        var model = loader.GetSectionLocation(new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLitePrefillDecode));
        Assert.Equal(model.End - model.Begin, (ulong)loader.GetTFLiteModel(LlmModelType.TfLitePrefillDecode).Length);
        var metadata = loader.GetSectionLocation(new BufferKey(AnySectionDataType.LlmMetadataProto));
        Assert.Equal(metadata.End - metadata.Begin, (ulong)loader.GetLlmMetadata().Length);
    }

    [Fact]
    public void GetHuggingFaceTokenizerLargeDecompressionSize()
    {
        int headerSize = LitertlmTestFiles.Metadata(new TestSection(0, 8, AnySectionDataType.HfTokenizerZlib)).Length;
        ulong total = (ulong)(32 + headerSize);
        var metadata = LitertlmTestFiles.Metadata(new TestSection(total, total + 8, AnySectionDataType.HfTokenizerZlib));
        Assert.Equal(headerSize, metadata.Length);
        string path = LitertlmTestFiles.TempPath("large_decompression.bin");
        // The section declares a decompressed size of 1 GiB + 1 byte.
        LitertlmTestFiles.WriteDummyModelFile(path, metadata, BitConverter.GetBytes(1024UL * 1024 * 1024 + 1));
        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        Assert.Null(loader.GetHuggingFaceTokenizer());
    }

    [Fact]
    public void GetTfLiteModelSectionHints()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestData.Runtime("test_lm_with_section_hints.litertlm")));
        Assert.Equal("fp16", loader.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
        Assert.Equal("cpu", loader.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
    }

    [Fact]
    public void GetScopedFileSuccess()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.True(loader.GetScopedFile().IsValid);
        Assert.True(loader.GetSharedScopedFile().IsValid);
    }

    [Fact]
    public void GetScopedFileFailure()
    {
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(TestLm));
        foreach (var get in new Action[] { () => loader.GetScopedFile(), () => loader.GetSharedScopedFile() })
        {
            var e = Fails(get);
            Assert.Equal(StatusCode.InvalidArgument, e.Code);
            Assert.Contains("Model source is not a ScopedFile", e.Message);
        }
    }

    [Fact]
    public void MissingSectionErrorNamesTheSection()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(TestLm));
        Assert.Null(loader.GetExecutorMetadata());
        var e = Fails(() => loader.GetSectionBuffer(new BufferKey(AnySectionDataType.ExecutorMetadataProto)));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Contains("Section not found: ExecutorMetadataProto", e.Message);
    }

    // A model file whose header declares a per-layer embedder section that extends past the end of the file.
    internal static string WriteTruncatedPerLayerEmbedderModelFile(string fileName, bool withEmptyAuxSection = false)
    {
        string path = LitertlmTestFiles.TempPath(fileName);
        var sections = new List<TestSection>
        {
            new(32, 1 << 20, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_per_layer_embedder")),
        };
        if (withEmptyAuxSection) sections.Add(new TestSection(32, 32, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_aux")));
        LitertlmTestFiles.WriteDummyModelFile(path, LitertlmTestFiles.Metadata([.. sections]));
        return path;
    }

    [Fact]
    public void GetSectionBufferReportsMapFailureAsError()
    {
        using var loader = LitertLmLoader.Create(ScopedFile.Open(WriteTruncatedPerLayerEmbedderModelFile("truncated_per_layer_embedder_scoped_file.litertlm")));
        // The section exists in the header, so a mapping failure must not look like a missing section.
        var perLayerKey = new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLitePerLayerEmbedder);
        Assert.True(loader.HasSection(perLayerKey));
        Assert.True(loader.HasTFLiteModel(LlmModelType.TfLitePerLayerEmbedder));
        loader.GetSectionLocation(perLayerKey);
        Assert.Equal(StatusCode.Internal, Code(() => loader.GetSectionBuffer(perLayerKey)));
        // The lossy legacy accessor still degrades to an empty buffer.
        Assert.Equal(0, loader.GetTFLiteModel(LlmModelType.TfLitePerLayerEmbedder).Length);
        // A genuinely absent section is still reported as NotFound.
        var embedderKey = new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLiteEmbedder);
        Assert.False(loader.HasSection(embedderKey));
        Assert.False(loader.HasTFLiteModel(LlmModelType.TfLiteEmbedder));
        Assert.Equal(StatusCode.NotFound, Code(() => loader.GetSectionBuffer(embedderKey)));
    }

    [Fact]
    public void GetSectionBufferRejectsSectionPastMappedFile()
    {
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(WriteTruncatedPerLayerEmbedderModelFile("truncated_per_layer_embedder_mmap.litertlm")));
        var perLayerKey = new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLitePerLayerEmbedder);
        Assert.Equal(StatusCode.OutOfRange, Code(() => loader.GetSectionBuffer(perLayerKey)));
        Assert.Equal(0, loader.GetTFLiteModel(LlmModelType.TfLitePerLayerEmbedder).Length);
        Assert.Equal(StatusCode.NotFound, Code(() => loader.GetSectionBuffer(new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLiteEmbedder))));
    }

    [Fact]
    public void ZeroByteSectionTreatedAsAbsent()
    {
        string path = LitertlmTestFiles.TempPath("zero_byte_section.litertlm");
        LitertlmTestFiles.WriteDummyModelFile(path, LitertlmTestFiles.Metadata(
            new TestSection(0, 0, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_per_layer_embedder"))));
        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        var perLayerKey = new BufferKey(AnySectionDataType.TFLiteModel, LlmModelType.TfLitePerLayerEmbedder);
        Assert.False(loader.HasSection(perLayerKey));
        Assert.False(loader.HasTFLiteModel(LlmModelType.TfLitePerLayerEmbedder));
        Assert.Equal(StatusCode.NotFound, Code(() => loader.GetSectionBuffer(perLayerKey)));
    }

    private static byte[] BytesAt(long begin, long end)
    {
        var bytes = new byte[end - begin];
        for (long o = begin; o < end; o++) bytes[o - begin] = (byte)(o % 251);
        return bytes;
    }

    [Fact]
    public void ScopedFileLoaderMapsSectionsThatAreNotAligned()
    {
        // Port note: MemoryMappedFile::GetOffsetAlignment is the allocation granularity (the page size here).
        long alignment = System.Environment.SystemPageSize;
        string path = LitertlmTestFiles.TempPath("unaligned_sections.litertlm");
        var metadata = LitertlmTestFiles.Metadata(
            new TestSection(200, 216, AnySectionDataType.LlmMetadataProto),
            new TestSection((ulong)alignment + 5, (ulong)alignment + 37, AnySectionDataType.Text2SpeechMetadataProto));
        long headerEnd = 32 + metadata.Length;
        Assert.True(headerEnd <= 200);
        // The rest of the file holds bytes that depend on their offset.
        LitertlmTestFiles.WriteDummyModelFile(path, metadata, BytesAt(headerEnd, alignment + 37));
        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        Assert.Equal(BytesAt(200, 216), loader.GetSectionBuffer(new BufferKey(AnySectionDataType.LlmMetadataProto)).ToArray());
        Assert.Equal(BytesAt(alignment + 5, alignment + 37),
            loader.GetSectionBuffer(new BufferKey(AnySectionDataType.Text2SpeechMetadataProto)).ToArray());
    }

    private static string WriteWithPayload(string name, int payloadSize, char fill, params TestSection[] sections)
    {
        string path = LitertlmTestFiles.TempPath(name);
        LitertlmTestFiles.WriteDummyModelFile(path, LitertlmTestFiles.Metadata(sections), Enumerable.Repeat((byte)fill, payloadSize).ToArray());
        return path;
    }

    [Fact]
    public void LoadCapabilityText2SpeechMetadataAndNamedSections()
    {
        string path = WriteWithPayload("text2speech_capability_model.litertlm", 300, 'a',
            new TestSection(200, 216, AnySectionDataType.Text2SpeechMetadataProto),
            new TestSection(216, 232, AnySectionDataType.GenericBinaryData, ("name", "af_heart")),
            new TestSection(232, 264, AnySectionDataType.GenericBinaryData, ("name", "am_adam")),
            new TestSection(264, 280, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_acoustic")));
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        Assert.Equal(16, loader.GetText2SpeechMetadata()!.Value.Length);
        Assert.Equal(16, loader.GetGenericBinaryData("af_heart")!.Value.Length);
        Assert.Equal(32, loader.GetGenericBinaryData("am_adam")!.Value.Length);
        Assert.Equal(["af_heart", "am_adam"], loader.GetGenericBinaryDataNames().Order());
        Assert.Equal(16, loader.GetTFLiteModel(Text2SpeechMetadata.Types.TfLiteModelType.TfLiteAcoustic).Length);
    }

    [Fact]
    public void LoadCapabilityText2ImageMetadataAndSections()
    {
        string path = WriteWithPayload("text2image_capability_model.litertlm", 300, 'b',
            new TestSection(200, 216, AnySectionDataType.Text2ImageMetadataProto),
            new TestSection(216, 240, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_image_denoiser")),
            new TestSection(240, 272, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_image_decoder")),
            new TestSection(272, 288, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_diffusion_transformer_initial")));
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        Assert.Equal(16, loader.GetText2ImageMetadata()!.Value.Length);
        Assert.Equal(24, loader.GetTFLiteModel(Text2ImageMetadata.Types.TfLiteModelType.TfLiteImageDenoiser).Length);
        Assert.Equal(32, loader.GetTFLiteModel(Text2ImageMetadata.Types.TfLiteModelType.TfLiteImageDecoder).Length);
        Assert.Equal(16, loader.GetTFLiteModel(Text2ImageMetadata.Types.TfLiteModelType.TfLiteDiffusionTransformerInitial).Length);
    }

    [Fact]
    public void LoadCapabilityAny2AnyMetadataAndSections()
    {
        string path = WriteWithPayload("any2any_capability_model.litertlm", 300, 'c',
            new TestSection(200, 216, AnySectionDataType.Any2AnyMetadataProto),
            new TestSection(216, 240, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_vision_encoder")),
            new TestSection(240, 272, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_audio_vocoder")));
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        Assert.Equal(16, loader.GetAny2AnyMetadata()!.Value.Length);
        Assert.Equal(24, loader.GetTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVisionEncoder).Length);
        Assert.Equal(32, loader.GetTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteAudioVocoder).Length);
    }

    [Fact]
    public void LoadCapabilityAny2AnyVisualGenSections()
    {
        string path = WriteWithPayload("any2any_visual_gen_model.litertlm", 400, 'v',
            new TestSection(256, 272, AnySectionDataType.Any2AnyMetadataProto),
            new TestSection(272, 296, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_vq_image_embedder")),
            new TestSection(296, 328, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_gen_head")),
            new TestSection(328, 376, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_vq_image_decoder")));
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        Assert.True(loader.HasTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageEmbedder));
        Assert.True(loader.HasTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteGenHead));
        Assert.True(loader.HasTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageDecoder));
        Assert.Equal(24, loader.GetTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageEmbedder).Length);
        Assert.Equal(32, loader.GetTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteGenHead).Length);
        Assert.Equal(48, loader.GetTFLiteModel(Any2AnyMetadata.Types.TfLiteModelType.TfLiteVqImageDecoder).Length);
    }

    [Fact]
    public void RejectsUnknownArbitraryModelTypeWireString()
    {
        string path = WriteWithPayload("unknown_model_type.litertlm", 256, 'x',
            new TestSection(200, 216, AnySectionDataType.TFLiteModel, ("model_type", "tf_lite_custom_subgraph")));
        var e = Fails(() => LitertLmLoader.Create(MemoryMappedFile.Create(path)).Dispose());
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Unknown model type", e.Message);
    }

    [Fact]
    public void RoundTripsCustomModelAnyInOmniMetadataSections()
    {
        var any2anyIn = new Any2AnyMetadata { Any2AnyModelType = new Any2AnyModelType { CustomModel = Any.Pack(new MiniCpmO { LlmHiddenSize = 2048 }) } };
        byte[] any2anyBytes = any2anyIn.ToByteArray();
        byte[] opaquePayload = [0x08, 0x2a, 0x12, 0x03, (byte)'a', (byte)'b', (byte)'c'];
        var s2tIn = new Speech2TextMetadata
        {
            AsrModelType = new Speech2TextModelType
            {
                CustomModel = new Any { TypeUrl = "type.googleapis.com/example.custom.CustomAsr", Value = ByteString.CopyFrom(opaquePayload) },
            },
        };
        byte[] s2tBytes = s2tIn.ToByteArray();
        byte[] BuildHeader(ulong baseOffset) => LitertlmTestFiles.Metadata(
            new TestSection(baseOffset, baseOffset + (ulong)any2anyBytes.Length, AnySectionDataType.Any2AnyMetadataProto),
            new TestSection(baseOffset + (ulong)any2anyBytes.Length, baseOffset + (ulong)(any2anyBytes.Length + s2tBytes.Length),
                AnySectionDataType.Speech2TextMetadataProto));
        ulong headerEnd = (ulong)(32 + BuildHeader(1).Length);
        var header = BuildHeader(headerEnd);
        Assert.Equal(headerEnd, (ulong)(32 + header.Length));
        string path = LitertlmTestFiles.TempPath("omni_custom_model_any.litertlm");
        LitertlmTestFiles.WriteDummyModelFile(path, header, [.. any2anyBytes, .. s2tBytes]);

        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        var any2anyOut = Any2AnyMetadata.Parser.ParseFrom(loader.GetAny2AnyMetadata()!.Value.Span);
        Assert.NotNull(any2anyOut.Any2AnyModelType.CustomModel);
        Assert.Equal(2048, any2anyOut.Any2AnyModelType.CustomModel.Unpack<MiniCpmO>().LlmHiddenSize);
        var s2tOut = Speech2TextMetadata.Parser.ParseFrom(loader.GetSpeech2TextMetadata()!.Value.Span);
        Assert.Equal("type.googleapis.com/example.custom.CustomAsr", s2tOut.AsrModelType.CustomModel.TypeUrl);
        Assert.Equal(opaquePayload, s2tOut.AsrModelType.CustomModel.Value.ToByteArray());
    }

    [Fact]
    public void IgnoresNonStringSectionItemValues()
    {
        string path = WriteWithPayload("non_string_section_items.litertlm", 600, 'x',
            new TestSection(512, 528, AnySectionDataType.TFLiteModel, ("model_type", 0), ("backend_constraint", 1), ("prefer_activation_type", 2)));
        using var loader = LitertLmLoader.Create(MemoryMappedFile.Create(path));
        Assert.True(loader.HasTFLiteModel(LlmModelType.TfLitePrefillDecode));
        Assert.Null(loader.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
        Assert.Null(loader.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
    }

    // ---------------------------------------------------------------- file_format_util_test.cc

    [Fact]
    public void FileFormatFromPath()
    {
        Assert.Equal(FileFormat.Tflite, FileFormatUtil.GetFileFormatFromPath("/path/to/model.tflite"));
        Assert.Equal(FileFormat.Task, FileFormatUtil.GetFileFormatFromPath("/path/to/model.task"));
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormatFromPath("/path/to/model.litertlm"));
        // The final extension is used.
        Assert.Equal(FileFormat.Task, FileFormatUtil.GetFileFormatFromPath("/path/to/model.litertlm.task"));
    }

    [Fact]
    public void FileFormatFromContents()
    {
        Assert.Equal(FileFormat.Tflite, FileFormatUtil.GetFileFormatFromFileContents(" TFL3otherstuff"u8));
        Assert.Equal(FileFormat.Task, FileFormatUtil.GetFileFormatFromFileContents(" PKblahblah"u8));
        // .litertlm requires the magic signature to be the very first bytes.
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormatFromFileContents("LITERTLM12345"u8));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => FileFormatUtil.GetFileFormatFromFileContents(" LITERTLM12345"u8)));
        // The magic signature is case sensitive.
        Assert.Equal(StatusCode.InvalidArgument, Code(() => FileFormatUtil.GetFileFormatFromFileContents("litertlm12345"u8)));
        Assert.Equal(StatusCode.InvalidArgument, Code(() => FileFormatUtil.GetFileFormatFromFileContents(""u8)));
    }

    [Fact]
    public void FileFormatFromRealFile()
    {
        using var scopedFile = ScopedFile.Open(TestLm);
        using var mapped = MemoryMappedFile.Create(scopedFile, 0, 0);
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormatFromPath(TestLm));
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(TestLm, null));
        // From the scoped file only: the extension cannot be read.
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormatFromFileContents(mapped.Span));
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat("", scopedFile));
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(TestLm, scopedFile));
    }

    [Fact]
    public void FileFormatFromModelAssets()
    {
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(ModelAssets.Create(TestLm)));
        using var scopedFile = ScopedFile.Open(TestLm);
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(ModelAssets.Create(scopedFile)));
        using var scopedFile2 = ScopedFile.Open(TestLm);
        using var mapped = MemoryMappedFile.Create(scopedFile2, 0, 0);
        Assert.Equal(FileFormat.LitertLm, FileFormatUtil.GetFileFormat(ModelAssets.Create(mapped)));
    }
}
