// Port of schema/core/litertlm_writer_test.cc, plus byte-for-byte checks against upstream's writer
// (tools/golden/litertlm_writer_golden: litertlm_writer.cc run on the same cases).
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using LiteRT.LM.Builder;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;
using Xunit;
using StringItem = LiteRT.LM.Builder.LitertlmWriter.StringItem;

namespace LiteRT.LM.Tests;

public sealed class LitertlmWriterTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("litertlm_writer_test").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private const ulong Block = Litertlm.BlockSizeBytes;

    // Returns the path of a new empty file named `name` in the test's temporary directory.
    private string CreateEmptyFile(string name)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, []);
        return path;
    }

    // Reads and verifies the header of the LiteRT-LM file in `content`.
    private static LitertlmHeader ReadVerifiedHeader(byte[] content) =>
        LitertlmHeader.Read(content, new ReadHeaderOptions { Verify = true, FileSize = (ulong)content.Length });

    private static byte[] SectionBytes(byte[] content, LitertlmSection s) => content[(int)s.BeginOffset..(int)s.EndOffset];

    private static byte[] B(string s) => Encoding.UTF8.GetBytes(s);

    private static StringItem[] Items(params (string K, string V)[] items) => [.. items.Select(i => new StringItem(i.K, i.V))];

    // Writes a whole section that holds `data` and is described by `items`.
    private static void WriteSection(LitertlmWriter writer, StringItem[] items, byte[] data)
    {
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, items);
        section.Append(data);
        section.Finish();
    }

    private static void AssertStatus(StatusCode code, Action action) =>
        Assert.Equal(code, Assert.Throws<LiteRtLmException>(action).Code);

    [Fact]
    public void WritesSectionsThatTheModelLoaderReadsBack()
    {
        string path = CreateEmptyFile("loader_round_trip.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            var first = writer.BeginSection(AnySectionDataType.GenericBinaryData, Items(("name", "first")));
            first.Append("hello ");
            first.Append("world");
            first.Finish();
            var second = writer.BeginSection(AnySectionDataType.GenericBinaryData, Items(("name", "second")));
            second.Append("!");
            second.Finish();
            writer.Finish([]);
        }

        using var loader = LitertLmLoader.Create(ScopedFile.Open(path));
        Assert.Equal(["first", "second"], loader.GetGenericBinaryDataNames().Order());
        Assert.Equal("hello world", Encoding.UTF8.GetString(loader.GetGenericBinaryData("first")!.Value.Span));
        Assert.Equal("!", Encoding.UTF8.GetString(loader.GetGenericBinaryData("second")!.Value.Span));
    }

    [Fact]
    public void HeaderRecordsVersionMetadataAndSections()
    {
        string path = CreateEmptyFile("header_contents.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, Items(("name", "payload"), ("kind", "test")), B("payload bytes"));
            writer.Finish(Items(("producer", "litertlm_writer_test")));
        }

        byte[] content = File.ReadAllBytes(path);
        using var header = ReadVerifiedHeader(content);
        Assert.Equal(Litertlm.MajorVersion, header.MajorVersion);
        Assert.Equal(Litertlm.MinorVersion, header.MinorVersion);
        Assert.Equal(Litertlm.PatchVersion, header.PatchVersion);

        var systemEntries = header.Metadata.SystemMetadata.Entries;
        Assert.Equal(1, systemEntries.Length);
        Assert.Equal("producer", systemEntries[0].Key);
        Assert.Equal("litertlm_writer_test", systemEntries[0].ValueAsStringValue.Value);

        var sections = header.Metadata.SectionMetadata.Objects;
        Assert.Equal(1, sections.Length);
        var section = sections[0];
        Assert.Equal(AnySectionDataType.GenericBinaryData, section.DataType);
        Assert.Equal(2, section.Items.Length);
        Assert.Equal("name", section.Items[0].Key);
        Assert.Equal("payload", section.Items[0].ValueAsStringValue.Value);
        Assert.Equal("kind", section.Items[1].Key);
        Assert.Equal("test", section.Items[1].ValueAsStringValue.Value);
        Assert.Equal(B("payload bytes"), SectionBytes(content, header.Sections[0]));
    }

    [Fact]
    public void SectionsStartOnBlockBoundariesAfterTheFirstBlock()
    {
        string path = CreateEmptyFile("block_alignment.litertlm");
        // The second section ends exactly on a block boundary, where the third one then starts.
        byte[] oneBlock = Enumerable.Repeat((byte)'b', (int)Block).ToArray();
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], B("a"));
            WriteSection(writer, [], oneBlock);
            WriteSection(writer, [], B("c"));
            writer.Finish([]);
        }

        byte[] content = File.ReadAllBytes(path);
        using var header = ReadVerifiedHeader(content);
        var s = header.Sections;
        Assert.Equal(3, s.Count);
        Assert.Equal(Block, s[0].BeginOffset);
        Assert.Equal(Block + 1, s[0].EndOffset);
        Assert.Equal(2 * Block, s[1].BeginOffset);
        Assert.Equal(3 * Block, s[1].EndOffset);
        Assert.Equal(3 * Block, s[2].BeginOffset);
        Assert.Equal(3 * Block + 1, s[2].EndOffset);
        Assert.Equal(B("a"), SectionBytes(content, s[0]));
        Assert.Equal(oneBlock, SectionBytes(content, s[1]));
        Assert.Equal(B("c"), SectionBytes(content, s[2]));
        Assert.Equal((long)(3 * Block + 1), content.LongLength);
    }

    [Fact]
    public void SizeCountsTheBytesOfItsOwnSection()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("section_size.litertlm"));
        var writer = LitertlmWriter.Create(file);

        var first = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        Assert.Equal(0UL, first.Size);
        first.Append("abc");
        first.Append("de");
        Assert.Equal(5UL, first.Size);
        first.Finish();

        var second = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        Assert.Equal(0UL, second.Size);
    }

    [Fact]
    public void AlignToPadsTheSectionWithZeros()
    {
        string path = CreateEmptyFile("aligned_section.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
            section.Append("abc");
            section.AlignTo(8);
            Assert.Equal(8UL, section.Size);
            section.Append("de");
            section.Finish();
            writer.Finish([]);
        }

        byte[] content = File.ReadAllBytes(path);
        using var header = ReadVerifiedHeader(content);
        Assert.Single(header.Sections);
        Assert.Equal([.. B("abc"), 0, 0, 0, 0, 0, .. B("de")], SectionBytes(content, header.Sections[0]));
    }

    [Fact]
    public void AlignToLeavesAnAlignedSectionUnchanged()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("already_aligned.litertlm"));
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);

        section.AlignTo(8);
        Assert.Equal(0UL, section.Size);

        section.Append("12345678");
        section.AlignTo(8);
        section.AlignTo(4);
        section.AlignTo(1);
        Assert.Equal(8UL, section.Size);
    }

    [Fact]
    public void AlignToFailsForAnAlignmentOfZero()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("align_to_zero.litertlm"));
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        section.Append("abc");

        AssertStatus(StatusCode.InvalidArgument, () => section.AlignTo(0));
        Assert.Equal(3UL, section.Size);
    }

    [Fact]
    public void AlignToFailsWhenThePaddingOverflowsTheFileOffset()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("align_overflow.litertlm"));
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        section.Append("a");

        // The padded section would end past the largest 64-bit offset, where the offset wraps around to one before
        // the start of the section.
        AssertStatus(StatusCode.InvalidArgument, () => section.AlignTo(ulong.MaxValue));
        // The padded section would end past the largest offset of a file.
        AssertStatus(StatusCode.InvalidArgument, () => section.AlignTo(1UL << 63));
        AssertStatus(StatusCode.InvalidArgument, () => section.Finish(ulong.MaxValue));

        // The section is unchanged and still open.
        Assert.Equal(1UL, section.Size);
        section.Finish();
        writer.Finish([]);
    }

    [Fact]
    public void FinishPadsTheSectionToItsAlignment()
    {
        string path = CreateEmptyFile("padded_last_section.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
            section.Append("abc");
            section.Finish(alignment: 8);
            writer.Finish([]);
        }

        // The padding ends the file, which is as long as if it had been written.
        byte[] content = File.ReadAllBytes(path);
        Assert.Equal((long)(Block + 8), content.LongLength);
        using var header = ReadVerifiedHeader(content);
        Assert.Single(header.Sections);
        Assert.Equal([.. B("abc"), 0, 0, 0, 0, 0], SectionBytes(content, header.Sections[0]));
    }

    [Fact]
    public void FinishWithAnAlignmentOfZeroLeavesTheSectionOpen()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("finish_to_zero.litertlm"));
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);

        AssertStatus(StatusCode.InvalidArgument, () => section.Finish(alignment: 0));

        section.Append("abc");
        section.Finish();
        writer.Finish([]);
    }

    [Fact]
    public void CallsOnAFinishedSectionFail()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("finished_section.litertlm"));
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        section.Append("abc");
        section.Finish();

        AssertStatus(StatusCode.FailedPrecondition, () => section.Append("data"));
        AssertStatus(StatusCode.FailedPrecondition, () => section.AlignTo(8));
        AssertStatus(StatusCode.FailedPrecondition, () => section.Finish());
        Assert.Equal(0UL, section.Size);
    }

    [Fact]
    public void WriterWaitsForTheOpenSectionToFinish()
    {
        string path = CreateEmptyFile("open_section.litertlm");
        using var file = ScopedFile.OpenWritable(path);
        var writer = LitertlmWriter.Create(file);
        var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
        section.Append("abc");

        AssertStatus(StatusCode.FailedPrecondition, () => writer.BeginSection(AnySectionDataType.GenericBinaryData, []));
        AssertStatus(StatusCode.FailedPrecondition, () => writer.Finish([]));
        Assert.False(Litertlm.IsLiteRTLMFile(ReadShared(path)));

        section.Finish();
        writer.Finish([]);
        Assert.True(Litertlm.IsLiteRTLMFile(ReadShared(path)));
    }

    [Fact]
    public void ASectionDestroyedBeforeFinishLeavesTheFileIncomplete()
    {
        string path = CreateEmptyFile("dropped_section.litertlm");
        using var file = ScopedFile.OpenWritable(path);
        var writer = LitertlmWriter.Create(file);
        // Port note: the C++ section goes out of scope; here the reference is dropped.
        writer.BeginSection(AnySectionDataType.GenericBinaryData, []).Append("abc");

        AssertStatus(StatusCode.FailedPrecondition, () => writer.BeginSection(AnySectionDataType.GenericBinaryData, []));
        AssertStatus(StatusCode.FailedPrecondition, () => writer.Finish([]));
        Assert.False(Litertlm.IsLiteRTLMFile(ReadShared(path)));
    }

    [Fact]
    public void SectionStaysOpenWhenItAndItsWriterAreMoved()
    {
        string path = CreateEmptyFile("moved_writer.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            var section = writer.BeginSection(AnySectionDataType.GenericBinaryData, []);
            section.Append("abc");

            // Port note: C++ moves the objects; C# copies the references.
            var movedWriter = writer;
            var movedSection = section;
            movedSection.Append("de");
            Assert.Equal(5UL, movedSection.Size);
            movedSection.Finish();
            movedWriter.Finish([]);
        }

        byte[] content = File.ReadAllBytes(path);
        using var header = ReadVerifiedHeader(content);
        Assert.Single(header.Sections);
        Assert.Equal(B("abcde"), SectionBytes(content, header.Sections[0]));
    }

    [Fact]
    public void FinishWithNoSectionsWritesAValidFile()
    {
        string path = CreateEmptyFile("no_sections.litertlm");
        using (var file = ScopedFile.OpenWritable(path)) LitertlmWriter.Create(file).Finish([]);

        using var header = ReadVerifiedHeader(File.ReadAllBytes(path));
        Assert.Equal(0, header.Metadata.SectionMetadata.Objects.Length);
    }

    [Fact]
    public void EmptyLastSectionLiesInsideTheFile()
    {
        string path = CreateEmptyFile("empty_last_section.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, Items(("name", "empty")), []);
            writer.Finish([]);
        }

        byte[] content = File.ReadAllBytes(path);
        Assert.Equal((long)Block, content.LongLength);
        using var header = ReadVerifiedHeader(content);
        Assert.Single(header.Sections);
        Assert.Equal(Block, header.Sections[0].BeginOffset);
        Assert.Equal(Block, header.Sections[0].EndOffset);
    }

    [Fact]
    public void FileIsInvalidUntilFinish()
    {
        string path = CreateEmptyFile("unfinished.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], B("data that was written before the crash"));
        }

        byte[] content = File.ReadAllBytes(path);
        Assert.False(Litertlm.IsLiteRTLMFile(content));
        var e = Assert.Throws<LitertlmException>(() => ReadVerifiedHeader(content).Dispose());
        Assert.Equal(LitertlmErrorKind.InvalidArgument, e.Kind);
    }

    [Fact]
    public void CreateInvalidatesAnEarlierFile()
    {
        string path = CreateEmptyFile("rewritten.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], B("the first version of the file"));
            writer.Finish([]);
        }
        Assert.True(Litertlm.IsLiteRTLMFile(File.ReadAllBytes(path)));

        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], B("a second version that is never finished"));
        }

        Assert.False(Litertlm.IsLiteRTLMFile(File.ReadAllBytes(path)));
    }

    [Fact]
    public void RewritingAFileDropsTheBytesOfTheEarlierOne()
    {
        string path = CreateEmptyFile("shorter_rewrite.litertlm");
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], Enumerable.Repeat((byte)'x', 3 * (int)Block).ToArray());
            writer.Finish([]);
        }
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            WriteSection(writer, [], B("short"));
            writer.Finish([]);
        }

        byte[] content = File.ReadAllBytes(path);
        Assert.Equal((long)Block + 5, content.LongLength);
        using var header = ReadVerifiedHeader(content);
        Assert.Single(header.Sections);
        Assert.Equal(B("short"), SectionBytes(content, header.Sections[0]));
    }

    [Fact]
    public void CallsAfterFinishFail()
    {
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("calls_after_finish.litertlm"));
        var writer = LitertlmWriter.Create(file);
        WriteSection(writer, [], B("data"));
        writer.Finish([]);

        AssertStatus(StatusCode.FailedPrecondition, () => writer.BeginSection(AnySectionDataType.GenericBinaryData, []));
        AssertStatus(StatusCode.FailedPrecondition, () => writer.Finish([]));
    }

    [Fact]
    public void FinishFailsWhenTheHeaderDoesNotFitInTheFirstBlock()
    {
        string path = CreateEmptyFile("header_too_large.litertlm");
        using var file = ScopedFile.OpenWritable(path);
        var writer = LitertlmWriter.Create(file);
        WriteSection(writer, [], B("data"));

        AssertStatus(StatusCode.InvalidArgument, () => writer.Finish(Items(("too_long", new string('x', (int)Block)))));
        Assert.False(Litertlm.IsLiteRTLMFile(ReadShared(path)));
    }

    [Fact]
    public void CreateFailsOnAClosedFile()
    {
        using var closedFile = new ScopedFile();

        AssertStatus(StatusCode.InvalidArgument, () => LitertlmWriter.Create(closedFile));
    }

    [Fact]
    public void CreateFailsOnAReadOnlyFile()
    {
        using var file = ScopedFile.Open(CreateEmptyFile("read_only.litertlm"));

        Assert.ThrowsAny<LiteRtLmException>(() => LitertlmWriter.Create(file));
    }

    // Reads a file that this process still has open for writing.
    private static byte[] ReadShared(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        var bytes = new byte[fs.Length];
        fs.ReadExactly(bytes);
        return bytes;
    }

    // ---- Byte-for-byte equality with upstream's writer (the cases of tools/golden/litertlm_writer_golden/harness.cc). ----

    private sealed record Sec(AnySectionDataType Type, StringItem[] Items, string[] Chunks, ulong[] AlignAfter, ulong FinishAlign = 1);

    private static readonly Dictionary<string, (Sec[] Sections, StringItem[] System)> GoldenCases = new()
    {
        ["two_sections.litertlm"] = ([new(AnySectionDataType.GenericBinaryData, Items(("name", "first")), ["hello ", "world"], []),
            new(AnySectionDataType.GenericBinaryData, Items(("name", "second")), ["!"], [])], []),
        ["metadata.litertlm"] = ([new(AnySectionDataType.GenericBinaryData, Items(("name", "payload"), ("kind", "test")), ["payload bytes"], [])],
            Items(("producer", "litertlm_writer_test"))),
        ["blocks.litertlm"] = ([new(AnySectionDataType.GenericBinaryData, [], ["a"], []),
            new(AnySectionDataType.GenericBinaryData, [], [new string('b', 16384)], []),
            new(AnySectionDataType.GenericBinaryData, [], ["c"], [])], []),
        ["aligned.litertlm"] = ([new(AnySectionDataType.GenericBinaryData, [], ["abc", "de"], [8]),
            new(AnySectionDataType.TFLiteModel, Items(("model_type", "tf_lite_prefill_decode")), ["xyz"], [], 64)], []),
        ["no_sections.litertlm"] = ([], []),
        ["empty_last.litertlm"] = ([new(AnySectionDataType.GenericBinaryData, Items(("name", "empty")), [], [])], []),
        ["mixed.litertlm"] = ([
            new(AnySectionDataType.SpTokenizer, Items(("model_type", "tf_lite_prefill_decode"), ("vocab_size", "10000")), ["sp model bytes"], []),
            new(AnySectionDataType.TFLiteModel, Items(("model_type", "tf_lite_embedder"), ("backend_constraint", "cpu"), ("name", "x")),
                [new string('m', 40000)], [], 16),
            new(AnySectionDataType.LlmMetadataProto, [], ["\x08\x7b"], []),
            new(AnySectionDataType.TFLiteWeights, Items(("model_type", "tf_lite_embedder"), ("name", "x")), ["w1", "w2"], [64], 4096),
            new(AnySectionDataType.HfTokenizerZlib, Items(("name", "x")), ["zz"], [])],
            Items(("Authors", "The ODML Authors"), ("uuid", "my-uuid"), ("name", "x"), ("empty", ""))),
    };

    public static TheoryData<string> GoldenCaseNames => [.. GoldenCases.Keys];

    [Theory]
    [MemberData(nameof(GoldenCaseNames))]
    public void WritesTheBytesOfUpstreamsWriter(string name)
    {
        var (sections, system) = GoldenCases[name];
        string path = CreateEmptyFile(name);
        using (var file = ScopedFile.OpenWritable(path))
        {
            var writer = LitertlmWriter.Create(file);
            foreach (var s in sections)
            {
                var section = writer.BeginSection(s.Type, s.Items);
                for (int i = 0; i < s.Chunks.Length; i++)
                {
                    section.Append(Encoding.Latin1.GetBytes(s.Chunks[i]));
                    if (i < s.AlignAfter.Length && s.AlignAfter[i] != 0) section.AlignTo(s.AlignAfter[i]);
                }
                section.Finish(s.FinishAlign);
            }
            writer.Finish(system);
        }

        byte[] content = File.ReadAllBytes(path);
        using var golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "litertlm_writer", "writer_golden.json")));
        var expected = golden.RootElement.GetProperty(name);
        string headerHex = Convert.ToHexStringLower(content.AsSpan(0, Math.Min(content.Length, (int)Block)).TrimEnd((byte)0));
        Assert.Equal(expected.GetProperty("header_hex").GetString(), headerHex);
        Assert.Equal(expected.GetProperty("size").GetInt64(), content.LongLength);
        Assert.Equal(expected.GetProperty("sha256").GetString(), Convert.ToHexStringLower(SHA256.HashData(content)));
        // And the port's reader accepts it.
        using var header = ReadVerifiedHeader(content);
        Assert.Equal(sections.Length, header.Sections.Count);
    }
}
