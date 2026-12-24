// Port of schema/core/litertlm_writer.{h,cc} (LitertlmWriter, LitertlmWriter::Section) and of the
// CreateKeyValuePair templates of schema/core/litertlm_header.h.
// Port notes: the writer lives in its own assembly next to the builder (it writes through LiteRT.LM's ScopedFile and
// reports upstream's absl::Status codes as LiteRtLmException). The header FlatBuffer is built with Google.FlatBuffers,
// calling the builder in the order of flatc's generated C++ Create* functions (fields added by descending size, in
// reverse declaration order), so the header bytes equal upstream's. C++ move semantics have no C# counterpart: a
// writer and its open section are references, and a section that is dropped before Finish leaves the writer waiting
// for it, like a destroyed C++ section.
using System.Text;
using Google.FlatBuffers;
using LiteRT.LM.Schema;
using LiteRT.LM.Util;

namespace LiteRT.LM.Builder;

/// <summary>Port of <c>LitertlmWriter</c>: writes a LiteRT-LM (.litertlm) file to an open file, one section at a
/// time. The bytes of a section can be appended in pieces; the header, which makes the file valid, is written last by
/// <see cref="Finish"/>, so a write that stops early leaves a file that readers reject. Not thread-safe.</summary>
public sealed class LitertlmWriter
{
    /// <summary>Port of <c>LitertlmWriter::StringItem</c>: a string key and value stored in the header, for the
    /// whole file or for one section.</summary>
    public readonly record struct StringItem(string Key, string Value);

    // Port of LitertlmWriter::State::SectionEntry.
    private sealed class SectionEntry(AnySectionDataType dataType, IReadOnlyList<StringItem> items, ulong beginOffset)
    {
        public AnySectionDataType DataType { get; } = dataType;
        public IReadOnlyList<StringItem> Items { get; } = items;
        public ulong BeginOffset { get; } = beginOffset;
        public ulong EndOffset { get; set; } = beginOffset;
    }

    // The largest offset in a file on any platform. A section never ends past it, which also keeps the sums of
    // offsets below from wrapping around.
    private const ulong MaxFileOffset = long.MaxValue;

    private readonly ScopedFile _file;
    // The sections started so far. The last one is still open if _hasOpenSection is true, in which case its
    // EndOffset is where the next appended byte goes.
    private readonly List<SectionEntry> _sections = [];
    private bool _hasOpenSection;
    private bool _finished;

    private LitertlmWriter(ScopedFile file) => _file = file;

    /// <summary>Port of <c>LitertlmWriter::Create</c>: starts a LiteRT-LM file in <paramref name="file"/>, which must
    /// be open for writing and outlive the writer. Everything already in the file is removed, so it holds no valid
    /// LiteRT-LM file until <see cref="Finish"/> succeeds.</summary>
    public static LitertlmWriter Create(ScopedFile file)
    {
        if (!file.IsValid) throw LiteRtLmException.InvalidArgument("Cannot write a LiteRT-LM file to a file that is closed.");
        // Drop any earlier content, so that an old header never describes the sections written from here on.
        ScopedFileIo.ResizeFile(file, 0);
        return new LitertlmWriter(file);
    }

    /// <summary>Port of <c>BeginSection</c>: starts a section of type <paramref name="dataType"/> described by
    /// <paramref name="items"/>. Sections are stored in the order they are started, and only one can be open.</summary>
    public Section BeginSection(AnySectionDataType dataType, IEnumerable<StringItem> items)
    {
        if (_finished) throw LiteRtLmException.FailedPrecondition("Cannot start a section after the LiteRT-LM file was finished.");
        if (_hasOpenSection)
            throw LiteRtLmException.FailedPrecondition("Cannot start a section of a LiteRT-LM file while another is open.");
        // The first block is reserved for the preamble and the header.
        ulong begin = _sections.Count == 0 ? Litertlm.BlockSizeBytes : RoundUpToBlockSize(_sections[^1].EndOffset);
        _sections.Add(new SectionEntry(dataType, [.. items], begin));
        _hasOpenSection = true;
        return new Section(this);
    }

    /// <summary>Port of <c>Finish</c>: writes the header with <paramref name="systemMetadata"/> as the file-level
    /// metadata. After this succeeds the file is complete and every other call on the writer fails. Fails without
    /// writing the header if a section is still open or if the header does not fit in the first block.</summary>
    public void Finish(IEnumerable<StringItem> systemMetadata)
    {
        if (_finished) throw LiteRtLmException.FailedPrecondition("The LiteRT-LM file was already finished.");
        if (_hasOpenSection) throw LiteRtLmException.FailedPrecondition("Cannot finish a LiteRT-LM file while one of its sections is open.");

        var builder = new FlatBufferBuilder(1024);
        var sectionOffsets = new int[_sections.Count];
        for (int i = 0; i < _sections.Count; i++)
        {
            var section = _sections[i];
            int items = CreateItems(builder, section.Items);
            sectionOffsets[i] = LitertlmHeaderBuilder.CreateSectionObject(builder, items, section.BeginOffset, section.EndOffset, section.DataType);
        }
        int sectionMetadata = LitertlmHeaderBuilder.CreateSectionMetadata(builder, LitertlmHeaderBuilder.CreateOffsetVector(builder, sectionOffsets));
        int systemMetadataOffset = LitertlmHeaderBuilder.CreateSystemMetadata(builder, CreateItems(builder, [.. systemMetadata]));
        builder.Finish(LitertlmHeaderBuilder.CreateLiteRTLMMetaData(builder, systemMetadataOffset, sectionMetadata));
        byte[] flatbuffer = builder.SizedByteArray();

        ulong headerEnd = (ulong)Litertlm.HeaderBeginByteOffset + (ulong)flatbuffer.Length;
        if (headerEnd > Litertlm.BlockSizeBytes)
            throw LiteRtLmException.InvalidArgument($"The LiteRT-LM header needs {headerEnd} bytes, but only the first " +
                $"{Litertlm.BlockSizeBytes} bytes of the file are reserved for it. Use fewer or shorter metadata items.");

        // The preamble: magic bytes, the format version, 4 bytes of padding, and the offset of the end of the header
        // flatbuffer that follows it.
        var header = new byte[headerEnd];
        Encoding.ASCII.GetBytes(Litertlm.MagicBytes, header);
        AppendLittleEndian(Litertlm.MajorVersion, 4, header, 8);
        AppendLittleEndian(Litertlm.MinorVersion, 4, header, 12);
        AppendLittleEndian(Litertlm.PatchVersion, 4, header, 16);
        AppendLittleEndian(0, 4, header, 20);
        AppendLittleEndian(headerEnd, 8, header, 24);
        flatbuffer.CopyTo(header, Litertlm.HeaderBeginByteOffset);

        // A last section that is empty or ends with padding ends past the last byte written. Grow the file to that
        // offset, so that every section lies inside the file.
        if (_sections.Count > 0) ScopedFileIo.ResizeFile(_file, _sections[^1].EndOffset);

        // Written last and in one call: until it is there, the file starts with zeros and readers reject it.
        ScopedFileIo.WriteFileAt(_file, 0, header);
        _finished = true;
    }

    // Returns `offset` rounded up to a multiple of the block size.
    private static ulong RoundUpToBlockSize(ulong offset) =>
        (offset + Litertlm.BlockSizeBytes - 1) / Litertlm.BlockSizeBytes * Litertlm.BlockSizeBytes;

    // Writes `value` to `out` in little-endian byte order, using `numBytes` bytes.
    private static void AppendLittleEndian(ulong value, int numBytes, byte[] output, int at)
    {
        for (int i = 0; i < numBytes; ++i) output[at + i] = (byte)((value >> (8 * i)) & 0xFF);
    }

    private static int CreateItems(FlatBufferBuilder builder, IReadOnlyList<StringItem> items)
    {
        var offsets = new int[items.Count];
        for (int i = 0; i < items.Count; i++) offsets[i] = LitertlmHeaderBuilder.CreateKeyValuePair(builder, items[i].Key, items[i].Value);
        return LitertlmHeaderBuilder.CreateOffsetVector(builder, offsets);
    }

    /// <summary>Port of <c>LitertlmWriter::Section</c>: writes one section of a LiteRT-LM file. The section is open
    /// until <see cref="Finish"/> succeeds; while it is open, the writer neither starts another section nor completes
    /// the file.</summary>
    public sealed class Section
    {
        // The writer the section belongs to. Null once the section was finished.
        private LitertlmWriter? _writer;

        internal Section(LitertlmWriter writer) => _writer = writer;

        // A section that is not finished is the last one in the writer's state: the writer starts no other section
        // while it is open.
        private SectionEntry Entry => _writer!._sections[^1];

        /// <summary>Port of <c>Append</c>: appends <paramref name="data"/> to the section.</summary>
        public void Append(ReadOnlySpan<byte> data)
        {
            if (_writer == null)
                throw LiteRtLmException.FailedPrecondition("Cannot append to a section of a LiteRT-LM file that was finished.");
            var section = Entry;
            ScopedFileIo.WriteFileAt(_writer._file, section.EndOffset, data);
            section.EndOffset += (ulong)data.Length;
        }

        /// <summary><see cref="Append(ReadOnlySpan{byte})"/> of a string's UTF-8 bytes (upstream appends a
        /// <c>string_view</c>).</summary>
        public void Append(string data) => Append(Encoding.UTF8.GetBytes(data));

        /// <summary>Port of <c>AlignTo</c>: pads the section with zeros until its size is a multiple of
        /// <paramref name="alignment"/> bytes. A section starts at a multiple of the block size in the file, so an
        /// alignment that divides the block size also aligns the byte in the file. Fails if the alignment is 0, or if
        /// the padded section would end past the largest offset in a file.</summary>
        public void AlignTo(ulong alignment)
        {
            if (_writer == null)
                throw LiteRtLmException.FailedPrecondition("Cannot align a section of a LiteRT-LM file that was finished.");
            if (alignment == 0) throw LiteRtLmException.InvalidArgument("Cannot align a section of a LiteRT-LM file to 0 bytes.");
            // The padding is not written. Like the gap between two sections, it reads as zeros once a later write or
            // LitertlmWriter.Finish grows the file past it.
            ulong remainder = Size % alignment;
            if (remainder == 0) return;
            ulong padding = alignment - remainder;
            var section = Entry;
            if (section.EndOffset > MaxFileOffset || padding > MaxFileOffset - section.EndOffset)
                throw LiteRtLmException.InvalidArgument(
                    $"Aligning a section of {Size} bytes of a LiteRT-LM file to {alignment} bytes overflows the file offset.");
            section.EndOffset += padding;
        }

        /// <summary>Port of <c>Size</c>: the size of the section so far in bytes, padding included, or 0 once the
        /// section was finished.</summary>
        public ulong Size => _writer == null ? 0 : Entry.EndOffset - Entry.BeginOffset;

        /// <summary>Port of <c>Finish</c>: pads the section as <see cref="AlignTo"/> does and ends it. After this
        /// succeeds the writer can start the next section or complete the file, and every other call on this object
        /// fails.</summary>
        public void Finish(ulong alignment = 1)
        {
            if (_writer == null) throw LiteRtLmException.FailedPrecondition("The section of the LiteRT-LM file was already finished.");
            AlignTo(alignment);
            _writer._hasOpenSection = false;
            _writer = null;
        }
    }
}
