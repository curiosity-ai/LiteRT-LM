// Port of runtime/util/data_stream_test.cc, runtime/util/file_data_stream_test.cc,
// runtime/util/streamed_weights_uploader_test.cc and runtime/util/litert_lm_streaming_loader_test.cc (the gmock
// MockDataStream is a stream whose preamble read returns the case's bytes).
using LiteRT.LM.Schema;
using LiteRT.LM.Util;
using Xunit;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public class DataStreamTests
{
    private static string TestModelPath => TestData.Runtime("test_lm.litertlm");

    private static LiteRtLmException Status(Action a) => Assert.ThrowsAny<LiteRtLmException>(a);

    // ---------------------------------------------------------------- data_stream_test.cc

    [Fact]
    public void SubStreamReadAndPreserve()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 8);
        var buffer = new byte[8];
        subStream.ReadAndPreserve(buffer, 0);
        Assert.Equal("LITERTLM", System.Text.Encoding.ASCII.GetString(buffer));
    }

    [Fact]
    public void SubStreamReadAndDiscard()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 8);
        var buffer = new byte[8];
        subStream.ReadAndDiscard(buffer, 0);
        Assert.Equal("LITERTLM", System.Text.Encoding.ASCII.GetString(buffer));
    }

    [Fact]
    public void SubStreamReadOutOfBounds()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 8);
        var buffer = new byte[9];
        var e = Status(() => subStream.ReadAndPreserve(buffer.AsSpan(0, 1), 8));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Contains("Exceeded bounds of substream", e.Message);
        e = Status(() => subStream.ReadAndPreserve(buffer.AsSpan(0, 9), 0));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Contains("Exceeded bounds of substream", e.Message);
    }

    [Fact]
    public void SubStreamDiscard()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        stream.OpenSubStream(0, 8).Discard(0, 8);
    }

    [Fact]
    public void SubStreamDiscardOutOfBounds()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 8);
        var e = Status(() => subStream.Discard(8, 1));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Contains("Exceeded bounds of substream", e.Message);
        e = Status(() => subStream.Discard(0, 9));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Contains("Exceeded bounds of substream", e.Message);
    }

    [Fact]
    public void SubStreamOfSubStream()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subSubStream = stream.OpenSubStream(0, 8).OpenSubStream(1, 7);
        var buffer = new byte[7];
        subSubStream.ReadAndPreserve(buffer, 0);
        Assert.Equal("ITERTLM", System.Text.Encoding.ASCII.GetString(buffer));
    }

    [Fact]
    public void SubStreamCannotOverlap()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        _ = stream.OpenSubStream(0, 10);
        foreach (var (offset, size) in new[] { (5UL, 10UL), (0UL, 1UL), (9UL, 10UL) })
        {
            var e = Status(() => stream.OpenSubStream(offset, size));
            Assert.Equal(StatusCode.AlreadyExists, e.Code);
            Assert.Contains("overlaps with an existing locked region", e.Message);
        }
        // Non-overlapping should succeed.
        _ = stream.OpenSubStream(10, 10);
    }

    [Fact]
    public void SubStreamCannotBeCreatedAfterPreviousIsDestroyed()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        using (var subStream1 = (SubStream)stream.OpenSubStream(0, 10))
            Assert.Equal(StatusCode.AlreadyExists, Status(() => stream.OpenSubStream(0, 10)).Code);
        // Even though subStream1 is disposed, a new stream on the same region cannot be created.
        Assert.Equal(StatusCode.AlreadyExists, Status(() => stream.OpenSubStream(0, 10)).Code);
    }

    [Fact]
    public void SubStreamOfSubStreamOutOfBounds()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 8);
        foreach (var (offset, size) in new[] { (0UL, 9UL), (1UL, 8UL), (8UL, 1UL) })
        {
            var e = Status(() => subStream.OpenSubStream(offset, size));
            Assert.Equal(StatusCode.OutOfRange, e.Code);
            Assert.Contains("Exceeded bounds of substream", e.Message);
        }
    }

    [Fact]
    public void SubSubStreamCannotOverlap()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var subStream = stream.OpenSubStream(0, 100);
        _ = subStream.OpenSubStream(10, 20);
        foreach (var (offset, size) in new[] { (15UL, 20UL), (0UL, 11UL) })
        {
            var e = Status(() => subStream.OpenSubStream(offset, size));
            Assert.Equal(StatusCode.AlreadyExists, e.Code);
            Assert.Contains("overlaps with an existing locked region", e.Message);
        }
        // Non-overlapping should succeed.
        _ = subStream.OpenSubStream(30, 10);
    }

    // ---------------------------------------------------------------- file_data_stream_test.cc

    [Fact]
    public void FileDataStreamCreateSuccessfully()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        Assert.NotNull(stream);
    }

    [Fact]
    public void FileDataStreamCreateFailsForInvalidPath()
    {
        var e = Status(() => FileDataStream.Create("invalid/path/to/file.ext"));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Contains("Failed to open file", e.Message);
    }

    [Fact]
    public void FileDataStreamReadAndPreserve()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        // The very beginning of the test model is a header, starting with the "LITERTLM" magic number.
        var buffer = new byte[8];
        stream.ReadAndPreserve(buffer, 0);
        Assert.Equal("LITERTLM", System.Text.Encoding.ASCII.GetString(buffer));
    }

    [Fact]
    public void FileDataStreamReadAndDiscard()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var buffer = new byte[8];
        // Since it's a file stream, ReadAndDiscard just acts like ReadAndPreserve.
        stream.ReadAndDiscard(buffer, 0);
        Assert.Equal("LITERTLM", System.Text.Encoding.ASCII.GetString(buffer));
    }

    [Fact]
    public void FileDataStreamReadOutOfBounds()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var buffer = new byte[8];
        // 100 GB is well out of bounds.
        var e = Status(() => stream.ReadAndPreserve(buffer, 100UL * 1024 * 1024 * 1024));
        Assert.Equal(StatusCode.OutOfRange, e.Code);
        Assert.Contains("Read past end of file", e.Message);
    }

    [Fact]
    public void FileDataStreamDiscardDoesNotFail()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        stream.Discard(0, 100);
    }

    // ---------------------------------------------------------------- streamed_weights_uploader_test.cc

    private sealed class MemoryDataStream(string data) : DataStream
    {
        private readonly byte[] _data = System.Text.Encoding.ASCII.GetBytes(data);
        public List<(ulong Offset, ulong Size)> Discarded { get; } = [];

        public override void ReadAndDiscard(Span<byte> buffer, ulong offset) => ReadAndPreserve(buffer, offset);

        public override void ReadAndPreserve(Span<byte> buffer, ulong offset)
        {
            if (offset + (ulong)buffer.Length > (ulong)_data.Length) throw LiteRtLmException.OutOfRange("Read beyond end of stream");
            _data.AsSpan((int)offset, buffer.Length).CopyTo(buffer);
        }

        public override void Discard(ulong offset, ulong size) => Discarded.Add((offset, size));
    }

    [Fact]
    public void StreamedWeightsUploaderDiscardsSectionWhenDestroyed()
    {
        var fileStream = new MemoryDataStream("header_weights");
        var weightsStream = fileStream.OpenSubStream(7, 7);
        using (var uploader = new StreamedWeightsUploader(weightsStream))
        {
            uploader.SetOnOptions(new LiteRT.Options());
            Assert.Empty(fileStream.Discarded);
        }
        // Dropping the section's stream discards the section, whether or not compilation read all of it.
        Assert.Equal(new[] { (7UL, 7UL) }, fileStream.Discarded);
    }

    // ---------------------------------------------------------------- litert_lm_streaming_loader_test.cc

    [Fact]
    public void LoadTestModel()
    {
        using var stream = FileDataStream.Create(TestModelPath);
        var loader = new LitertLmStreamingLoader(stream);
        // The test model should have multiple sections (e.g. tokenizer, metadata, TFLite model).
        int numSections = 0;
        while (loader.GetNextSection() is { } section)
        {
            numSections++;
            // The section stream should be accessible and readable.
            Assert.NotNull(section.DataStream);
            Assert.True(section.Section.EndOffset - section.Section.BeginOffset > 0);
        }
        // Expect at least tokenizer, metadata, and tflite model.
        Assert.True(numSections >= 3);
    }

    [Fact]
    public void GetTfLiteModelSectionHints()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_lm_with_section_hints.litertlm"));
        var loader = new LitertLmStreamingLoader(stream);
        loader.LoadHeader();
        Assert.Equal("fp16", loader.GetTFLiteModelPreferActivationType(LlmModelType.TfLitePrefillDecode));
        Assert.Equal("cpu", loader.GetTFLiteModelBackendConstraint(LlmModelType.TfLitePrefillDecode));
    }

    [Fact]
    public void LoadHfTokenizerModel()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_hf_tokenizer.litertlm"));
        var loader = new LitertLmStreamingLoader(stream);
        var section = loader.GetNextSection();
        Assert.NotNull(section);
        Assert.Equal(AnySectionDataType.HfTokenizerZlib, section.Section.DataType);
    }

    /// <summary>The gmock MockDataStream: the read of the preamble (ReadAndDiscard(_, 0, sizeof(HeaderPreamble))) returns
    /// <paramref name="preamble"/>; any other call fails the test.</summary>
    private sealed class MockDataStream(HeaderPreamble preamble) : DataStream
    {
        private int _calls;

        public override void ReadAndDiscard(Span<byte> buffer, ulong offset)
        {
            Assert.Equal(0UL, offset);
            Assert.Equal(HeaderPreamble.Size, buffer.Length);
            Assert.Equal(1, ++_calls);
            preamble.WriteTo(buffer);
        }

        public override void ReadAndPreserve(Span<byte> buffer, ulong offset) => Assert.Fail("Unexpected ReadAndPreserve");

        public override void Discard(ulong offset, ulong size) => Assert.Fail("Unexpected Discard");
    }

    [Theory]
    [InlineData("INVALID!", 1024UL, "Invalid magic number")]
    // 20MB is larger than kLitertLmHeaderMaxSize (16KB).
    [InlineData("LITERTLM", 20UL * 1024 * 1024, "Header end offset is too large")]
    // Smaller than sizeof(HeaderPreamble), which is 32.
    [InlineData("LITERTLM", 8UL, "Header end offset is too small")]
    public void InvalidPreamble(string magic, ulong headerEndOffset, string message)
    {
        var loader = new LitertLmStreamingLoader(new MockDataStream(new HeaderPreamble(magic, 0, 0, 0, headerEndOffset)));
        var e = Status(() => loader.GetNextSection());
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Contains(message, e.Message);
    }
}
