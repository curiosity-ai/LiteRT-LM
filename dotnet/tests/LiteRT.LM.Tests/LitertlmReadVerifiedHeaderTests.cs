// Port of the remaining cases of schema/core/litertlm_read_test.cc (header verification, one test per upstream case;
// HeaderBufferConstructorAndMove and the move checks of ReadVerifiedHeaderReturnsWhereTheHeaderEnds are C++ move
// semantics and have no C# counterpart), plus round trips of files written by the writer and builder ports through
// the reader.
using System.Text;
using Google.FlatBuffers;
using Google.Protobuf;
using Litert.Lm.Proto;
using LiteRT.LM.Builder;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class LitertlmReadVerifiedHeaderTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("litertlm_read_test").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    // MakeHeaderFlatbuffer: a header flatbuffer that declares `sections` (built in the order of flatc's C++ Create
    // functions); with hasSectionMetadata false, it has no section metadata at all.
    private static byte[] MakeHeaderFlatbuffer((ulong Begin, ulong End)[] sections, bool hasSectionMetadata = true)
    {
        var builder = new FlatBufferBuilder(1024);
        var offsets = sections.Select(s => LitertlmHeaderBuilder.CreateSectionObject(builder, 0, s.Begin, s.End, AnySectionDataType.GenericBinaryData)).ToArray();
        int sectionMetadata = hasSectionMetadata ? LitertlmHeaderBuilder.CreateSectionMetadata(builder, LitertlmHeaderBuilder.CreateOffsetVector(builder, offsets)) : 0;
        builder.Finish(LitertlmHeaderBuilder.CreateLiteRTLMMetaData(builder, 0, sectionMetadata));
        return builder.SizedByteArray();
    }

    private static byte[] LittleEndian(ulong value, int numBytes) => [.. Enumerable.Range(0, numBytes).Select(i => (byte)(value >> (8 * i)))];

    // MakeFilePrefix: the preamble followed by the flatbuffer.
    private static byte[] MakeFilePrefix(byte[] flatbuffer, uint majorVersion = Litertlm.MajorVersion, ulong? headerEndOffset = null) =>
    [
        .. "LITERTLM"u8, .. LittleEndian(majorVersion, 4), .. LittleEndian(Litertlm.MinorVersion, 4), .. LittleEndian(Litertlm.PatchVersion, 4),
        .. LittleEndian(0, 4), .. LittleEndian(headerEndOffset ?? (ulong)(Litertlm.HeaderBeginByteOffset + flatbuffer.Length), 8), .. flatbuffer,
    ];

    private static LitertlmHeader ReadVerifiedHeader(ReadOnlySpan<byte> prefix, ulong? fileSize) =>
        LitertlmHeader.Read(prefix, new ReadHeaderOptions { Verify = true, FileSize = fileSize });

    // IsInvalidArgument(message).
    private static void AssertInvalidArgument(string message, Func<LitertlmHeader> read)
    {
        var e = Assert.Throws<LitertlmException>(() => read().Dispose());
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
        Assert.Contains(message, e.Message);
    }

    private string WriteTempFile(string name, byte[] content)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, content);
        return path;
    }

    [Fact]
    public void HeaderIsNotVerifiedByDefault()
    {
        // A section that ends before it begins.
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([(1500, 1000)]));
        using var header = LitertlmHeader.Read(prefix);
        Assert.Equal((ulong)prefix.Length, header.HeaderEndOffset);
    }

    [Fact]
    public void TruncatedHeaderIsInvalidInputOnlyWhenVerified()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([]));
        byte[] truncated = prefix[..^1];
        Assert.Equal(LitertlmErrorKind.Internal, Assert.Throws<LitertlmException>(() => LitertlmHeader.Read(truncated).Dispose()).Kind);
        AssertInvalidArgument("Failed to read header data", () => ReadVerifiedHeader(truncated, null));
    }

    [Fact]
    public void ReadVerifiedHeaderFromAStream()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([(1000, 1500)]));
        using (var header = LitertlmHeader.Read(new MemoryStream(prefix), new ReadHeaderOptions { Verify = true, FileSize = 1500 }))
            Assert.Single(header.Sections);
        AssertInvalidArgument("section 0 covers [1000, 1500)",
            () => LitertlmHeader.Read(new MemoryStream(prefix), new ReadHeaderOptions { Verify = true, FileSize = 1499 }));
    }

    [Fact]
    public void ReadVerifiedHeaderFromAPathUsesTheSizeOfTheFile()
    {
        // The header declares one section, which ends at offset 1500.
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([(1000, 1500)]));
        var content = new byte[1500];
        prefix.CopyTo(content, 0);
        string path = WriteTempFile("whole.litertlm", content);
        LitertlmHeader.Read(path, new ReadHeaderOptions { Verify = true }).Dispose();

        string shortPath = WriteTempFile("cut_short.litertlm", content[..1499]);
        AssertInvalidArgument("section 0 covers [1000, 1500)", () => LitertlmHeader.Read(shortPath, new ReadHeaderOptions { Verify = true }));
        LitertlmHeader.Read(shortPath).Dispose();
    }

    [Fact]
    public void ReadVerifiedHeaderWithoutAFileSizeAcceptsAnySectionEnd()
    {
        ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(1000, 1UL << 40)])), null).Dispose();
        // A section must still lie after the header.
        AssertInvalidArgument("section 0 covers [16, 1000)", () => ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(16, 1000)])), null));
    }

    [Theory]
    [InlineData("schema/testdata/test_tok_tfl_llm.litertlm")]
    [InlineData("schema/testdata/test_tokenizer_tflite.litertlm")]
    [InlineData("schema/testdata/test_hf_tokenizer.litertlm")]
    public void ReadVerifiedHeaderAcceptsFilesOfTheModelBuilder(string file)
    {
        byte[] content = File.ReadAllBytes(Path.Combine(TestData.Root, file));
        using var expected = LitertlmHeader.Read(content);
        using var header = ReadVerifiedHeader(content.AsSpan(0, 16 * 1024), (ulong)content.Length);
        Assert.Equal(expected.MajorVersion, header.MajorVersion);
        Assert.Equal(expected.MinorVersion, header.MinorVersion);
        Assert.Equal(expected.PatchVersion, header.PatchVersion);
        Assert.Equal(expected.HeaderEndOffset, header.HeaderEndOffset);
        Assert.True(header.HeaderEndOffset > (ulong)Litertlm.HeaderBeginByteOffset);
        Assert.True(header.HeaderEndOffset <= Litertlm.BlockSizeBytes);
        Assert.Equal(expected.Sections.Count, header.Sections.Count);
        for (int i = 0; i < header.Sections.Count; i++)
        {
            Assert.Equal(expected.Sections[i].DataType, header.Sections[i].DataType);
            Assert.Equal(expected.Sections[i].BeginOffset, header.Sections[i].BeginOffset);
            Assert.Equal(expected.Sections[i].EndOffset, header.Sections[i].EndOffset);
        }
    }

    [Fact]
    public void ReadVerifiedHeaderReturnsTheDeclaredSections()
    {
        using var header = ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(1000, 1500), (2000, 2000)])), 2000);
        Assert.Equal(Litertlm.MajorVersion, header.MajorVersion);
        Assert.Equal(Litertlm.MinorVersion, header.MinorVersion);
        Assert.Equal(Litertlm.PatchVersion, header.PatchVersion);
        Assert.Equal(2, header.Sections.Count);
        Assert.Equal(1000UL, header.Sections[0].BeginOffset);
        Assert.Equal(1500UL, header.Sections[0].EndOffset);
        Assert.Equal(2000UL, header.Sections[1].BeginOffset);
        Assert.Equal(2000UL, header.Sections[1].EndOffset);
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsAFileThatEndsInThePreamble()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([]));
        AssertInvalidArgument("Failed to read header end offset", () => ReadVerifiedHeader(prefix.AsSpan(0, 31), 31));
        AssertInvalidArgument("Failed to read version bytes", () => ReadVerifiedHeader(prefix.AsSpan(0, 19), 19));
        AssertInvalidArgument("Invalid magic number", () => ReadVerifiedHeader([], 0));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsWrongMagicBytes()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([]));
        prefix[0] = (byte)'X';
        AssertInvalidArgument("Invalid magic number", () => ReadVerifiedHeader(prefix, (ulong)prefix.Length));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsAnotherMajorVersion()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([]), Litertlm.MajorVersion + 1);
        Assert.Equal(LitertlmErrorKind.Unimplemented, Assert.Throws<LitertlmException>(() => ReadVerifiedHeader(prefix, (ulong)prefix.Length).Dispose()).Kind);
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsAHeaderEndOutsideThePrefix()
    {
        byte[] flatbuffer = MakeHeaderFlatbuffer([]);
        // The header would end inside the preamble.
        byte[] prefix = MakeFilePrefix(flatbuffer, headerEndOffset: 31);
        AssertInvalidArgument("smaller than current position", () => ReadVerifiedHeader(prefix, (ulong)prefix.Length));
        // The header would end past the bytes that were passed in.
        prefix = MakeFilePrefix(flatbuffer, headerEndOffset: (ulong)(32 + flatbuffer.Length + 1));
        AssertInvalidArgument("Failed to read header data", () => ReadVerifiedHeader(prefix, 1 << 20));
        // The header would end past the end of the file.
        prefix = MakeFilePrefix(flatbuffer);
        AssertInvalidArgument("past the end of the file", () => ReadVerifiedHeader(prefix, (ulong)prefix.Length - 1));
        // A huge offset must not lead to a huge allocation.
        prefix = MakeFilePrefix(flatbuffer, headerEndOffset: 1UL << 62);
        AssertInvalidArgument("must end within the first 16384 bytes", () => ReadVerifiedHeader(prefix, 1UL << 63));
    }

    [Fact]
    public void ReadVerifiedHeaderReturnsWhereTheHeaderEnds()
    {
        byte[] flatbuffer = MakeHeaderFlatbuffer([]);
        byte[] prefix = MakeFilePrefix(flatbuffer);
        using var header = ReadVerifiedHeader(prefix, (ulong)prefix.Length);
        Assert.Equal((ulong)(Litertlm.HeaderBeginByteOffset + flatbuffer.Length), header.HeaderEndOffset);
        Assert.Equal(Litertlm.MajorVersion, header.MajorVersion);
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsAHeaderPastTheFirstBlock()
    {
        // A valid flatbuffer followed by padding, so that only the place where the header ends decides.
        byte[] flatbuffer = MakeHeaderFlatbuffer([]);
        byte[] PrefixWithHeaderEnd(ulong headerEnd)
        {
            var p = new byte[headerEnd];
            MakeFilePrefix(flatbuffer, headerEndOffset: headerEnd).CopyTo(p, 0);
            return p;
        }
        byte[] prefix = PrefixWithHeaderEnd(Litertlm.BlockSizeBytes + 1);
        AssertInvalidArgument("must end within the first 16384 bytes", () => ReadVerifiedHeader(prefix, (ulong)prefix.Length));
        // A header that ends exactly at the end of the first block is not rejected for where it ends.
        prefix = PrefixWithHeaderEnd(Litertlm.BlockSizeBytes);
        try
        {
            ReadVerifiedHeader(prefix, (ulong)prefix.Length).Dispose();
        }
        catch (LitertlmException e)
        {
            Assert.DoesNotContain("must end within", e.Message);
        }
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsAMalformedFlatbuffer()
    {
        byte[] flatbuffer = MakeHeaderFlatbuffer([(1000, 1500)]);
        // A root offset that points outside the buffer.
        byte[] damaged = (byte[])flatbuffer.Clone();
        damaged.AsSpan(0, 4).Fill(0xFF);
        AssertInvalidArgument("FlatBuffer is corrupt", () => ReadVerifiedHeader(MakeFilePrefix(damaged), 2000));
        // A flatbuffer cut short.
        AssertInvalidArgument("FlatBuffer is corrupt", () => ReadVerifiedHeader(MakeFilePrefix(flatbuffer[..(flatbuffer.Length / 2)]), 2000));
        // No flatbuffer at all.
        AssertInvalidArgument("FlatBuffer is corrupt", () => ReadVerifiedHeader(MakeFilePrefix([]), 2000));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsMissingSectionMetadata()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([], hasSectionMetadata: false));
        AssertInvalidArgument("section metadata is missing", () => ReadVerifiedHeader(prefix, (ulong)prefix.Length));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsASectionOutsideTheFile()
    {
        byte[] prefix = MakeFilePrefix(MakeHeaderFlatbuffer([(1000, 1500)]));
        ReadVerifiedHeader(prefix, 1500).Dispose();
        AssertInvalidArgument("section 0 covers [1000, 1500)", () => ReadVerifiedHeader(prefix, 1499));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsASectionThatEndsBeforeItBegins()
    {
        AssertInvalidArgument("section 0 covers [1500, 1000)", () => ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(1500, 1000)])), 2000));
    }

    [Fact]
    public void ReadVerifiedHeaderRejectsASectionThatOverlapsTheHeader()
    {
        // Offset 16 is inside the 32-byte preamble.
        AssertInvalidArgument("section 0 covers [16, 1000)", () => ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(16, 1000)])), 2000));
    }

    [Theory]
    [InlineData(1000, 1500, 1400, 2000)] // Partial overlap.
    [InlineData(1400, 2000, 1000, 1500)] // Overlap when sections are not listed in offset order.
    [InlineData(1000, 2000, 1200, 1400)] // One section nested inside another.
    [InlineData(1000, 1500, 1000, 1500)] // Identical non-empty ranges.
    [InlineData(1000, 1500, 1200, 1200)] // An empty section strictly inside a non-empty section.
    public void ReadVerifiedHeaderRejectsOverlappingSections(ulong b0, ulong e0, ulong b1, ulong e1)
    {
        AssertInvalidArgument("overlaps", () => ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(b0, e0), (b1, e1)])), 2000));
    }

    [Theory]
    [InlineData(1000, 1500, 1500, 2000)] // Adjacent sections in either order.
    [InlineData(1500, 2000, 1000, 1500)]
    [InlineData(1000, 1000, 1000, 1500)] // An empty section at the start or end of a non-empty section, in either order.
    [InlineData(1000, 1500, 1000, 1000)]
    [InlineData(1000, 1500, 1500, 1500)]
    public void ReadVerifiedHeaderAcceptsAdjacentOutOfOrderAndBoundaryEmptySections(ulong b0, ulong e0, ulong b1, ulong e1)
    {
        ReadVerifiedHeader(MakeFilePrefix(MakeHeaderFlatbuffer([(b0, e0), (b1, e1)])), 2000).Dispose();
    }

    // ---- Round trips through the writer and the builder ports. ----

    [Fact]
    public void FilesOfTheWriterReadBackThroughTheSectionReaders()
    {
        string path = Path.Combine(_dir, "writer.litertlm");
        File.WriteAllBytes(path, []);
        byte[] tflite = File.ReadAllBytes(TestData.Schema("attention.tflite"));
        byte[] sp = File.ReadAllBytes(TestData.Schema("gemma3_tokenizer.spiece"));
        byte[] llm = File.ReadAllBytes(TestData.Schema("llm_metadata.pb"));
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            void Write(AnySectionDataType type, byte[] data, ulong alignment = 1, params (string, string)[] items)
            {
                var s = writer.BeginSection(type, items.Select(i => new LitertlmWriter.StringItem(i.Item1, i.Item2)));
                // Appended in pieces.
                for (int i = 0; i < data.Length; i += 100_000) s.Append(data.AsSpan(i, Math.Min(100_000, data.Length - i)));
                s.Finish(alignment);
            }
            Write(AnySectionDataType.SpTokenizer, sp);
            Write(AnySectionDataType.TFLiteModel, tflite, 64, ("model_type", "tf_lite_prefill_decode"));
            Write(AnySectionDataType.LlmMetadataProto, llm);
            Write(AnySectionDataType.GenericBinaryData, "Dummy Binary Data Content"u8.ToArray(), 1, ("name", "data"));
            writer.Finish([new LitertlmWriter.StringItem("arch", "all")]);
        }
        using (LitertlmHeader.Read(path, new ReadHeaderOptions { Verify = true })) { }
        Assert.Equal(sp, LitertlmReader.ReadSPTokenizer(path, 0));
        using (var model = LitertlmReader.ReadTFLiteFile(path, 1)) Assert.Equal(1, model.Model.Subgraphs.Length);
        Assert.Equal(llm, LitertlmReader.ReadLlmMetadataBytes(path, 2));
        Assert.Equal("Dummy Binary Data Content", Encoding.UTF8.GetString(LitertlmReader.ReadBinaryData(path, 3)));
        using (var any = LitertlmReader.ReadAnyTFLiteFile(path)) Assert.True(any.Verify(out _));
        // The engine's loader finds the sections too.
        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        Assert.Equal(["data"], loader.GetGenericBinaryDataNames());
    }

    [Fact]
    public void FilesOfTheBuilderReadBackThroughTheSectionReaders()
    {
        var builder = new LitertLmFileBuilder();
        builder.AddSystemMetadata(new Metadata("arch", "all", DType.String));
        builder.AddSentencePieceTokenizer(TestData.Schema("gemma3_tokenizer.spiece"));
        builder.AddTfLiteModel(TestData.Schema("attention.tflite"), "prefill_decode");
        builder.AddLlmMetadata(TestData.Schema("llm_metadata.pbtext"));
        builder.AddGenericBinaryData(TestData.Schema("data.bin"));
        builder.AddHfTokenizer(TestData.Schema("tokenizer.json"), "embedder");
        string path = Path.Combine(_dir, "builder.litertlm");
        using (var f = new FileStream(path, FileMode.Create, FileAccess.ReadWrite)) builder.Build(f, new BuildOptions { WeightsInModelGraph = true });

        using (var header = LitertlmHeader.Read(path, new ReadHeaderOptions { Verify = true })) Assert.Equal(5, header.Sections.Count);
        Assert.Equal(File.ReadAllBytes(TestData.Schema("gemma3_tokenizer.spiece")), LitertlmReader.ReadSPTokenizer(path, 0));
        using (var model = LitertlmReader.ReadTFLiteFile(path, 1)) Assert.Equal(1, model.Model.Subgraphs.Length);
        var expectedMetadata = TextFormat.Parse<LlmMetadata>(File.ReadAllText(TestData.Schema("llm_metadata.pbtext")));
        Assert.Equal(expectedMetadata, LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadLlmMetadataBytes(path, 2)));
        Assert.Equal(File.ReadAllBytes(TestData.Schema("data.bin")), LitertlmReader.ReadBinaryData(path, 3));
        Assert.Equal(File.ReadAllText(TestData.Schema("tokenizer.json")), LitertlmReader.ReadAnyHfTokenizerJson(path));
    }
}
