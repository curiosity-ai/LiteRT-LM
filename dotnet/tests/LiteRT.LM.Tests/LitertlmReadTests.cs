// Port of schema/core/litertlm_read_test.cc (the header / section reader).
using System.Buffers.Binary;
using Google.FlatBuffers;
using LiteRT.LM.Schema;
using Xunit;

namespace LiteRT.LM.Tests;

public class LitertlmReadTests
{
    private static readonly string TokTflLlm = TestData.Schema("test_tok_tfl_llm.litertlm");
    private const ulong HeaderPreambleSize = 32;

    /// <summary>MakeFileHeader: preamble (magic, version, padding, header end offset) + metadata bytes.</summary>
    private static byte[] MakeFileHeader(byte[] metadata, ulong? headerEnd = null, uint major = Litertlm.MajorVersion, string magic = "LITERTLM")
    {
        var b = new List<byte>(System.Text.Encoding.ASCII.GetBytes(magic));
        foreach (uint v in new[] { major, Litertlm.MinorVersion, Litertlm.PatchVersion }) b.AddRange(BitConverter.GetBytes(v));
        b.AddRange(new byte[4]);
        b.AddRange(BitConverter.GetBytes(headerEnd ?? HeaderPreambleSize + (ulong)metadata.Length));
        b.AddRange(metadata);
        return b.ToArray();
    }

    // Table builders for the header schema (field slots in declaration order).
    private static int Section(FlatBufferBuilder fb, ulong begin, ulong end, byte type = 1)
    {
        fb.StartTable(4);
        fb.AddUlong(1, begin, 0);
        fb.AddUlong(2, end, 0);
        fb.AddByte(3, type, 0);
        return fb.EndTable();
    }

    private static byte[] Metadata(params (ulong Begin, ulong End)[] sections) => Metadata(sections, withSectionMetadata: true);

    private static byte[] Metadata((ulong Begin, ulong End)[] sections, bool withSectionMetadata)
    {
        var fb = new FlatBufferBuilder(256);
        int sm = 0;
        if (withSectionMetadata)
        {
            var offs = sections.Select(s => Section(fb, s.Begin, s.End)).ToArray();
            fb.StartVector(4, offs.Length, 4);
            for (int i = offs.Length - 1; i >= 0; i--) fb.AddOffset(offs[i]);
            var vec = fb.EndVector();
            fb.StartTable(1);
            fb.AddOffset(0, vec.Value, 0);
            sm = fb.EndTable();
        }
        fb.StartTable(2);
        if (withSectionMetadata) fb.AddOffset(1, sm, 0);
        int root = fb.EndTable();
        fb.Finish(root);
        return fb.SizedByteArray();
    }

    private static byte[] OneSection() => Metadata((16384, 16484));

    private static LitertlmException Fails(byte[] file, ReadHeaderOptions? options = null) =>
        Assert.Throws<LitertlmException>(() => LitertlmHeader.Read(new MemoryStream(file), options).Dispose());

    [Fact]
    public void IsLiteRTLMFile()
    {
        using var fs = File.OpenRead(TokTflLlm);
        Assert.True(Litertlm.IsLiteRTLMFile(fs));
        Assert.False(Litertlm.IsLiteRTLMFile(new MemoryStream("NOTALITERTLMFILE"u8.ToArray())));
        Assert.False(Litertlm.IsLiteRTLMFile("LITERT"u8));
    }

    [Fact]
    public void HeaderReadFileAndStream()
    {
        using (var h = LitertlmHeader.Read(TokTflLlm)) Assert.Equal(2, h.SystemMetadata.Count);
        using var fs = File.OpenRead(TokTflLlm);
        using var h2 = LitertlmHeader.Read(fs);
        Assert.Equal(2, h2.SystemMetadata.Count);
        Assert.Equal(Litertlm.MajorVersion, h2.MajorVersion);
    }

    [Fact]
    public void HeaderReadVerifiedHeader()
    {
        using var h = LitertlmHeader.Read(new MemoryStream(MakeFileHeader(OneSection())));
        Assert.Single(h.Sections);
        Assert.Equal(AnySectionDataType.GenericBinaryData, h.Sections[0].DataType);
        Assert.Equal(16384UL, h.Sections[0].BeginOffset);
    }

    [Fact]
    public void RejectsBytesThatAreNotAFlatBuffer()
    {
        var e = Fails(MakeFileHeader(Enumerable.Repeat((byte)0xff, 64).ToArray()));
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
        Assert.Contains("FlatBuffer is corrupt", e.Message);
    }

    [Fact]
    public void RejectsVectorLengthPastEndOfHeader()
    {
        var md = OneSection();
        // Find the section vector's length (1) and make it huge: root -> section_metadata -> objects vector.
        int root = BinaryPrimitives.ReadInt32LittleEndian(md);
        int Field(int table, int slot)
        {
            int vt = table - BinaryPrimitives.ReadInt32LittleEndian(md.AsSpan(table));
            int fo = BinaryPrimitives.ReadInt16LittleEndian(md.AsSpan(vt + 4 + 2 * slot));
            return table + fo + BinaryPrimitives.ReadInt32LittleEndian(md.AsSpan(table + fo));
        }
        int vec = Field(Field(root, 1), 0);
        BinaryPrimitives.WriteUInt32LittleEndian(md.AsSpan(vec), 0x7FFFFFFF);
        var e = Fails(MakeFileHeader(md));
        Assert.Contains("FlatBuffer is corrupt", e.Message);
    }

    [Fact]
    public void RejectsMissingSectionMetadata()
    {
        var e = Fails(MakeFileHeader(Metadata([], withSectionMetadata: false)));
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
        Assert.Contains("section metadata is missing", e.Message);
    }

    [Fact]
    public void RejectsOversizedAndTruncatedHeaders()
    {
        Assert.Contains("header is too large", Fails(MakeFileHeader([], ulong.MaxValue)).Message);
        Assert.Contains("header is too large", Fails(MakeFileHeader([], HeaderPreambleSize + 64UL * 1024 * 1024 + 1)).Message);
        var e = Fails(MakeFileHeader("abcd"u8.ToArray(), HeaderPreambleSize + 32UL * 1024 * 1024));
        Assert.Equal(LitertlmErrorKind.Internal, e.Kind);
        Assert.Contains("Failed to read header data", e.Message);
        // TruncatedHeaderIsInvalidInputOnlyWhenVerified.
        var v = Fails(MakeFileHeader("abcd"u8.ToArray(), HeaderPreambleSize + 100), new ReadHeaderOptions { Verify = true });
        Assert.Equal(LitertlmErrorKind.InvalidArgument, v.Kind);
    }

    [Fact]
    public void SectionReaders()
    {
        Assert.NotEmpty(LitertlmReader.ReadSPTokenizer(TokTflLlm, 0));
        var md = Litert.Lm.Proto.LlmMetadata.Parser.ParseFrom(LitertlmReader.ReadLlmMetadataBytes(TokTflLlm, 2));
        Assert.NotNull(md);
        using (var model = LitertlmReader.ReadTFLiteFile(TokTflLlm, 1)) Assert.Equal(1, model.Model.Subgraphs.Length);
        Assert.Equal("Dummy Binary Data Content", System.Text.Encoding.UTF8.GetString(LitertlmReader.ReadBinaryData(TokTflLlm, 3)));
        using (var any = LitertlmReader.ReadAnyTFLiteFile(TokTflLlm)) Assert.True(any.Verify(out _));
        var e = Assert.Throws<LitertlmException>(() => LitertlmReader.ReadTFLiteFile(TokTflLlm, 0));
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
    }

    [Fact]
    public void HfTokenizerJson()
    {
        string expected = File.ReadAllText(TestData.Schema("tokenizer.json")).Replace("\r\n", "\n");
        Assert.Equal(expected, LitertlmReader.ReadAnyHfTokenizerJson(TestData.Schema("test_hf_tokenizer.litertlm")));
    }

    [Fact]
    public void DecompressDataInvalidSize()
    {
        var e = Assert.Throws<LitertlmException>(() => LitertlmReader.DecompressData(BitConverter.GetBytes(2UL << 30)));
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
        Assert.Contains("exceeds maximum allowed size", e.Message);
    }

    [Fact]
    public void VerifiedHeaderChecks()
    {
        var verify = new ReadHeaderOptions { Verify = true };
        // Not verified by default: a section past the end of the file is accepted.
        using (LitertlmHeader.Read(new MemoryStream(MakeFileHeader(OneSection())))) { }
        // ReadVerifiedHeaderRejectsASectionOutsideTheFile.
        Assert.Contains("inside the file", Fails(MakeFileHeader(OneSection()), new ReadHeaderOptions { Verify = true, FileSize = 16400 }).Message);
        // Without a file size any section end is accepted.
        using (LitertlmHeader.Read(new MemoryStream(MakeFileHeader(OneSection())), verify)) { }
        // Overlapping sections / a section that overlaps the header.
        Assert.Contains("overlaps section", Fails(MakeFileHeader(Metadata((16384, 16484), (16400, 16500))), verify).Message);
        Assert.Contains("not a range after the header", Fails(MakeFileHeader(Metadata((10, 16484))), verify).Message);
        // An empty section next to another one is accepted in either order.
        using (LitertlmHeader.Read(new MemoryStream(MakeFileHeader(Metadata((16484, 16484), (16384, 16484)))), verify)) { }
        // A header past the first block / wrong magic / another major version / a file that ends in the preamble.
        Assert.Contains("first 16384 bytes", Fails(MakeFileHeader(OneSection(), 20000), verify).Message);
        Assert.Contains("Invalid magic number", Fails(MakeFileHeader(OneSection(), magic: "LITERTLX"), verify).Message);
        var mv = Fails(MakeFileHeader(OneSection(), major: 2), verify);
        Assert.Equal(LitertlmErrorKind.Unimplemented, mv.Kind);
        Assert.Equal(LitertlmErrorKind.InvalidArgument, Fails(MakeFileHeader(OneSection())[..20], verify).Kind);
        // The test files of the model builder pass verification, and the path variant finds the file size itself.
        foreach (var f in Directory.GetFiles(TestData.Schema(""), "*.litertlm").Concat(Directory.GetFiles(TestData.Runtime(""), "*.litertlm")))
            using (var h = LitertlmHeader.Read(f, verify)) Assert.NotEmpty(h.Sections);
    }
}
