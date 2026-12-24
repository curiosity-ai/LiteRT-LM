// Port of schema/core/litertlm_header.h and schema/core/litertlm_read.{h,cc} (header reading and verification,
// section readers): the .litertlm container is "LITERTLM", three uint32 version numbers, 4 bytes of padding, the
// uint64 offset where the header ends, then a LiteRTLMMetaData FlatBuffer describing the sections that follow.
using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using LiteRT.Schema.FlatBuffers;

namespace LiteRT.LM.Schema;

/// <summary>Constants of litertlm_header.h.</summary>
public static class Litertlm
{
    public const uint MajorVersion = 1;
    public const uint MinorVersion = 9;
    public const uint PatchVersion = 0;
    public const string MagicBytes = "LITERTLM";
    public const int HeaderEndLocationByteOffset = 24;
    public const int HeaderBeginByteOffset = 32;
    public const string SectionSha256Key = "sha256";
    public const ulong BlockSizeBytes = 16 * 1024;

    /// <summary>Port of <c>IsLiteRTLMFile</c>.</summary>
    public static bool IsLiteRTLMFile(ReadOnlySpan<byte> content) =>
        content.Length >= 8 && content[..8].SequenceEqual("LITERTLM"u8);

    /// <summary>Port of <c>IsLiteRTLMFile(std::istream&amp;)</c>: reads the first 8 bytes.</summary>
    public static bool IsLiteRTLMFile(Stream stream)
    {
        Span<byte> magic = stackalloc byte[8];
        return stream.ReadAtLeast(magic, 8, throwOnEndOfStream: false) == 8 && IsLiteRTLMFile(magic);
    }

    /// <summary>Port of <c>AnySectionDataTypeToString</c>.</summary>
    public static string ToName(this AnySectionDataType t) => t switch
    {
        AnySectionDataType.None => "NONE",
        AnySectionDataType.GenericBinaryData => "GenericBinaryData",
        AnySectionDataType.Deprecated => "Deprecated",
        AnySectionDataType.TFLiteModel => "TFLiteModel",
        AnySectionDataType.SpTokenizer => "SP_Tokenizer",
        AnySectionDataType.LlmMetadataProto => "LlmMetadataProto",
        AnySectionDataType.HfTokenizerZlib => "HF_Tokenizer_Zlib",
        AnySectionDataType.TFLiteWeights => "TFLiteWeights",
        AnySectionDataType.EmbeddingMetadataProto => "EmbeddingMetadataProto",
        AnySectionDataType.ExecutorMetadataProto => "ExecutorMetadataProto",
        AnySectionDataType.Text2SpeechMetadataProto => "Text2SpeechMetadataProto",
        AnySectionDataType.Speech2TextMetadataProto => "Speech2TextMetadataProto",
        AnySectionDataType.Text2ImageMetadataProto => "Text2ImageMetadataProto",
        AnySectionDataType.Any2AnyMetadataProto => "Any2AnyMetadataProto",
        _ => $"Unknown({(byte)t})",
    };
}

/// <summary>Port of <c>ReadHeaderOptions</c>.</summary>
public sealed class ReadHeaderOptions
{
    /// <summary>Also verify where the header and its sections lie in the file (damaged or untrusted files).</summary>
    public bool Verify { get; init; }

    /// <summary>The whole file's size, if known; with <see cref="Verify"/>, every section must lie inside it.</summary>
    public ulong? FileSize { get; init; }
}

/// <summary>A malformed .litertlm file or section (upstream's InvalidArgument / Unimplemented / Internal statuses).</summary>
public sealed class LitertlmException(string message, LitertlmErrorKind kind = LitertlmErrorKind.InvalidArgument) : Exception(message)
{
    public LitertlmErrorKind Kind { get; } = kind;
}

public enum LitertlmErrorKind { InvalidArgument, Unimplemented, Internal }

/// <summary>One section of the file (a <c>SectionObject</c>, copied out of the header).</summary>
public sealed record LitertlmSection(int Index, AnySectionDataType DataType, ulong BeginOffset, ulong EndOffset,
    IReadOnlyDictionary<string, object?> Items)
{
    public ulong Size => EndOffset - BeginOffset;
}

/// <summary>Port of <c>LitertlmHeader</c>: the verified header FlatBuffer and the version it declares.</summary>
public sealed unsafe class LitertlmHeader : IDisposable
{
    private byte* _buffer;
    private readonly int _length;

    public uint MajorVersion { get; }
    public uint MinorVersion { get; }
    public uint PatchVersion { get; }

    /// <summary>Where the header ends, as the file declares it (the preamble and the FlatBuffer together).</summary>
    public ulong HeaderEndOffset { get; }

    /// <summary>The sections, in header order.</summary>
    public IReadOnlyList<LitertlmSection> Sections { get; }

    /// <summary>The system metadata entries (key → boxed value: byte, sbyte, ushort, short, uint, int, float, bool, string, ulong, long, double).</summary>
    public IReadOnlyDictionary<string, object?> SystemMetadata { get; }

    private LitertlmHeader(byte* buffer, int length, uint major, uint minor, uint patch, ulong headerEnd)
    {
        _buffer = buffer;
        _length = length;
        MajorVersion = major;
        MinorVersion = minor;
        PatchVersion = patch;
        HeaderEndOffset = headerEnd;
        var md = Metadata;
        var sections = new List<LitertlmSection>();
        var objects = md.SectionMetadata.Objects;
        for (int i = 0; i < objects.Length; i++)
        {
            var o = objects[i];
            sections.Add(new LitertlmSection(i, o.DataType, o.BeginOffset, o.EndOffset,
                o.HasItems ? Entries(o.Items) : new Dictionary<string, object?>()));
        }
        Sections = sections;
        SystemMetadata = !md.SystemMetadata.IsNull ? Entries(md.SystemMetadata.Entries) : new Dictionary<string, object?>();
    }

    /// <summary>The header FlatBuffer (valid until the header is disposed).</summary>
    public LiteRTLMMetaData Metadata => FlatBufferRoot.GetRoot<LiteRTLMMetaData>(_buffer, _length);

    private static Dictionary<string, object?> Entries(TableVector<KeyValuePair> kvs)
    {
        var d = new Dictionary<string, object?>();
        for (int i = 0; i < kvs.Length; i++)
        {
            var kv = kvs[i];
            d[kv.Key!] = Value(kv);
        }
        return d;
    }

    /// <summary>The value of a <c>KeyValuePair</c> (a <c>VData</c> union member), boxed.</summary>
    public static object? Value(KeyValuePair kv) => kv.ValueType switch
    {
        VDataType.UInt8 => kv.ValueAsUInt8.Value,
        VDataType.Int8 => kv.ValueAsInt8.Value,
        VDataType.UInt16 => kv.ValueAsUInt16.Value,
        VDataType.Int16 => kv.ValueAsInt16.Value,
        VDataType.UInt32 => kv.ValueAsUInt32.Value,
        VDataType.Int32 => kv.ValueAsInt32.Value,
        VDataType.Float32 => kv.ValueAsFloat32.Value,
        VDataType.Bool => kv.ValueAsBool.Value,
        VDataType.StringValue => kv.ValueAsStringValue.Value,
        VDataType.UInt64 => kv.ValueAsUInt64.Value,
        VDataType.Int64 => kv.ValueAsInt64.Value,
        VDataType.Double => kv.ValueAsDouble.Value,
        _ => null,
    };

    /// <summary>Port of <c>ReadHeaderFromLiteRTLM(const std::string&amp;)</c>.</summary>
    public static LitertlmHeader Read(string path, ReadHeaderOptions? options = null)
    {
        options ??= new ReadHeaderOptions();
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.RandomAccess);
        // The variant that takes a path finds the file size itself.
        if (options.Verify && options.FileSize == null) options = new ReadHeaderOptions { Verify = true, FileSize = (ulong)fs.Length };
        return Read(fs, options);
    }

    /// <summary>Port of <c>ReadHeaderFromLiteRTLM(const void* data, size_t length)</c>.</summary>
    public static LitertlmHeader Read(ReadOnlySpan<byte> data, ReadHeaderOptions? options = null)
    {
        // An empty span pins to a null pointer, which UnmanagedMemoryStream rejects.
        if (data.IsEmpty) return Read(new MemoryStream([]), options);
        fixed (byte* p = data)
        using (var ms = new UnmanagedMemoryStream(p, data.Length))
            return Read(ms, options);
    }

    /// <summary>Port of <c>ReadHeaderFromLiteRTLM(std::istream&amp;)</c>.</summary>
    public static LitertlmHeader Read(Stream stream, ReadHeaderOptions? options = null)
    {
        options ??= new ReadHeaderOptions();
        long start = stream.Position;
        // 0. Magic number and version.
        Span<byte> pre = stackalloc byte[8];
        int got = stream.ReadAtLeast(pre, 8, throwOnEndOfStream: false);
        if (got != 8 || !Litertlm.IsLiteRTLMFile(pre))
            throw new LitertlmException($"Invalid magic number or failed to read: {System.Text.Encoding.Latin1.GetString(pre[..got])}");
        Span<byte> buf = stackalloc byte[24];
        if (stream.ReadAtLeast(buf[..12], 12, throwOnEndOfStream: false) != 12) throw ReadError(options, "Failed to read version bytes.");
        uint major = BinaryPrimitives.ReadUInt32LittleEndian(buf), minor = BinaryPrimitives.ReadUInt32LittleEndian(buf[4..]),
            patch = BinaryPrimitives.ReadUInt32LittleEndian(buf[8..]);
        // Bail out for a major version this reader does not know.
        if (major != Litertlm.MajorVersion)
            throw new LitertlmException($"Unimplemented Error: This reader doesn't support version {major}, expected version {Litertlm.MajorVersion}.",
                LitertlmErrorKind.Unimplemented);
        // 1. Skip 4 bytes of padding.
        if (stream.ReadAtLeast(buf[..4], 4, throwOnEndOfStream: false) != 4) throw ReadError(options, "Failed to skip padding after version.");
        // 2. The header end offset.
        if (stream.ReadAtLeast(buf[..8], 8, throwOnEndOfStream: false) != 8) throw ReadError(options, "Failed to read header end offset.");
        ulong headerEnd = BinaryPrimitives.ReadUInt64LittleEndian(buf);
        ulong current = (ulong)(stream.Position - start);
        if (headerEnd < current) throw new LitertlmException("Invalid header end offset: smaller than current position.");
        if (options.Verify)
        {
            // The loaders read no more than the first block to find the header.
            if (headerEnd > Litertlm.BlockSizeBytes)
                throw new LitertlmException($"Invalid LiteRT-LM header: it ends at offset {headerEnd}, but a header must end within the first {Litertlm.BlockSizeBytes} bytes of the file.");
            if (options.FileSize is { } fsz && headerEnd > fsz)
                throw new LitertlmException($"Invalid LiteRT-LM header: it ends at offset {headerEnd}, which is past the end of the file ({fsz} bytes).");
        }
        ulong headerSize = headerEnd - current;
        // Bound the size before allocating; the builders write headers of a few KiB.
        const ulong maxHeaderSize = 64UL * 1024 * 1024;
        if (headerSize > maxHeaderSize) throw new LitertlmException("Invalid header end offset: the header is too large.");
        // 3. The header data, read in chunks so a short file fails before the declared size is allocated.
        var bytes = new List<byte[]>();
        ulong read = 0;
        while (read < headerSize)
        {
            int n = (int)Math.Min(headerSize - read, 64 * 1024);
            var chunk = new byte[n];
            if (stream.ReadAtLeast(chunk, n, throwOnEndOfStream: false) != n) throw ReadError(options, "Failed to read header data.");
            bytes.Add(chunk);
            read += (ulong)n;
        }
        byte* hb = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(headerSize, 1), 16);
        long off = 0;
        foreach (var c in bytes) { c.CopyTo(new Span<byte>(hb + off, c.Length)); off += c.Length; }
        try
        {
            // 4. Verify the FlatBuffer before following any offset in it.
            var verifier = new Verifier(hb, (long)headerSize);
            long root = verifier.VerifyRoot(default);
            if (root < 0 || !LiteRTLMMetaData.Verify(verifier, root) || !RequiredFieldsPresent(hb, (int)headerSize))
                throw new LitertlmException("Invalid LiteRT-LM header: the metadata FlatBuffer is corrupt.");
            var md = FlatBufferRoot.GetRoot<LiteRTLMMetaData>(hb, (int)headerSize);
            // The schema does not require section_metadata, but its readers dereference it.
            if (md.SectionMetadata.IsNull) throw new LitertlmException("Invalid LiteRT-LM header: the section metadata is missing.");
            if (options.Verify) VerifySectionRanges(md, headerEnd, options.FileSize);
            return new LitertlmHeader(hb, (int)headerSize, major, minor, patch, headerEnd);
        }
        catch
        {
            NativeMemory.AlignedFree(hb);
            throw;
        }
    }

    /// <summary>
    /// The <c>(required)</c> fields of the schema (<c>SystemMetadata.entries</c>, <c>SectionMetadata.objects</c>,
    /// <c>KeyValuePair.key</c> / <c>value</c>), which flatc's verifier checks. Port note: the shared generator does
    /// not emit required-field checks, so they are made here, on the already bounds-verified buffer.
    /// </summary>
    private static bool RequiredFieldsPresent(byte* hb, int size)
    {
        var md = FlatBufferRoot.GetRoot<LiteRTLMMetaData>(hb, size);
        if (!md.SystemMetadata.IsNull)
        {
            if (!md.SystemMetadata.HasEntries || !KeysAndValues(md.SystemMetadata.Entries)) return false;
        }
        if (!md.SectionMetadata.IsNull)
        {
            if (!md.SectionMetadata.HasObjects) return false;
            var objects = md.SectionMetadata.Objects;
            for (int i = 0; i < objects.Length; i++)
                if (objects[i].HasItems && !KeysAndValues(objects[i].Items)) return false;
        }
        return true;
    }

    private static bool KeysAndValues(TableVector<KeyValuePair> kvs)
    {
        for (int i = 0; i < kvs.Length; i++)
            if (kvs[i].Key == null || kvs[i].ValueType == VDataType.None) return false;
        return true;
    }

    /// <summary>Port of <c>ReadError</c>: a verified file that ends early is invalid input, anything else internal.</summary>
    private static LitertlmException ReadError(ReadHeaderOptions options, string message) =>
        new(message, options.Verify ? LitertlmErrorKind.InvalidArgument : LitertlmErrorKind.Internal);

    /// <summary>Port of <c>VerifySectionRanges</c>: non-overlapping sections after the header and inside the file.</summary>
    private static void VerifySectionRanges(LiteRTLMMetaData md, ulong headerEnd, ulong? fileSize)
    {
        var objects = md.SectionMetadata.Objects;
        var ordered = new List<(ulong Begin, ulong End, int Index)>(objects.Length);
        for (int i = 0; i < objects.Length; i++)
        {
            var s = objects[i];
            if (s.BeginOffset > s.EndOffset || s.BeginOffset < headerEnd || (fileSize is { } f && s.EndOffset > f))
                throw new LitertlmException($"Invalid LiteRT-LM header: section {i} covers [{s.BeginOffset}, {s.EndOffset}), which is not a range " +
                    $"after the header (ending at {headerEnd}){(fileSize is { } fs ? $" and inside the file ({fs} bytes)" : "")}.");
            ordered.Add((s.BeginOffset, s.EndOffset, i));
        }
        // Ties broken by end offset, so an empty section [x, x) next to [x, y) is accepted in either order.
        ordered.Sort();
        for (int i = 1; i < ordered.Count; i++)
        {
            var (pb, pe, pi) = ordered[i - 1];
            var (cb, ce, ci) = ordered[i];
            if (cb < pe)
                throw new LitertlmException($"Invalid LiteRT-LM header: section {ci} [{cb}, {ce}) overlaps section {pi} [{pb}, {pe}).");
        }
    }

    public void Dispose()
    {
        if (_buffer != null) NativeMemory.AlignedFree(_buffer);
        _buffer = null;
    }
}

/// <summary>
/// Port of the section readers of litertlm_read.cc (<c>ReadValueTFromSection</c>, <c>ReadSectionInto*</c>,
/// <c>ReadAny*</c>, <c>DecompressData</c>).
/// </summary>
public static class LitertlmReader
{
    /// <summary>Port of <c>ReadValueTFromSection</c>'s checks: the index, the section's type and a non-empty range.</summary>
    public static LitertlmSection CheckedSection(LitertlmHeader header, int sectionIndex, AnySectionDataType expected)
    {
        if (sectionIndex < 0 || sectionIndex >= header.Sections.Count)
            throw new LitertlmException($"Invalid section index: {sectionIndex}, num sections = {header.Sections.Count}");
        var s = header.Sections[sectionIndex];
        if (s.DataType != expected)
            throw new LitertlmException($"Section {sectionIndex} is not the expected type.  It is: {s.DataType.ToName()}, expected {(int)expected}");
        if (s.BeginOffset > s.EndOffset)
            throw new LitertlmException($"Section {sectionIndex} has invalid offsets: begin_offset ({s.BeginOffset}) > end_offset ({s.EndOffset}).");
        if (s.Size == 0) throw new LitertlmException($"Section {sectionIndex} has zero size.");
        return s;
    }

    /// <summary>Port of <c>ReadSectionIntoBinaryData</c>.</summary>
    public static byte[] ReadSectionBytes(string path, LitertlmSection section)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        fs.Seek((long)section.BeginOffset, SeekOrigin.Begin);
        var data = new byte[checked((int)section.Size)];
        if (fs.ReadAtLeast(data, data.Length, throwOnEndOfStream: false) != data.Length)
            throw new LitertlmException($"Could not read {data.Length} bytes from stream.", LitertlmErrorKind.Internal);
        return data;
    }

    /// <summary>Port of <c>ReadBinaryDataFromSection</c>.</summary>
    public static byte[] ReadBinaryData(string path, int sectionIndex)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadSectionBytes(path, CheckedSection(h, sectionIndex, AnySectionDataType.GenericBinaryData));
    }

    /// <summary>Port of <c>ReadSPTokenizerFromSection</c>: the serialized SentencePiece ModelProto.</summary>
    public static byte[] ReadSPTokenizer(string path, int sectionIndex)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadSectionBytes(path, CheckedSection(h, sectionIndex, AnySectionDataType.SpTokenizer));
    }

    /// <summary>Port of <c>ReadLlmMetadataFromSection</c>: the serialized LlmMetadata protobuf.</summary>
    public static byte[] ReadLlmMetadataBytes(string path, int sectionIndex)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadSectionBytes(path, CheckedSection(h, sectionIndex, AnySectionDataType.LlmMetadataProto));
    }

    /// <summary>Port of <c>ReadHfTokenizerJsonFromSection</c> (zlib-compressed tokenizer.json).</summary>
    public static string ReadHfTokenizerJson(string path, int sectionIndex)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadHfTokenizerJson(path, CheckedSection(h, sectionIndex, AnySectionDataType.HfTokenizerZlib));
    }

    public static string ReadHfTokenizerJson(string path, LitertlmSection section) =>
        System.Text.Encoding.UTF8.GetString(DecompressData(ReadSectionBytes(path, section)));

    /// <summary>
    /// Port of <c>DecompressData</c>: a little-endian uint64 uncompressed size, then zlib data.
    /// </summary>
    public static byte[] DecompressData(ReadOnlySpan<byte> compressed)
    {
        if (compressed.Length < 8) throw new LitertlmException("Data too short to contain compressed size.", LitertlmErrorKind.Internal);
        ulong size = BinaryPrimitives.ReadUInt64LittleEndian(compressed);
        const ulong max = 1UL << 30; // 1 GB
        if (size > max) throw new LitertlmException($"Uncompressed size {size} exceeds maximum allowed size {max}.");
        var output = new byte[size];
        using var src = new MemoryStream(compressed[8..].ToArray());
        try
        {
            using var z = new ZLibStream(src, CompressionMode.Decompress);
            int n = z.ReadAtLeast(output, output.Length, throwOnEndOfStream: false);
            // uncompress() fails with Z_BUF_ERROR when the data inflates to more than the declared size.
            if (n == output.Length && z.ReadByte() != -1) throw new LitertlmException("Output buffer was not large enough.", LitertlmErrorKind.Internal);
            // Port note: zlib's uncompress() accepts a shorter stream and reports its length; the declared size is
            // what the builders write, so a shorter result is returned truncated like upstream's resize-less output.
            if (n != output.Length) Array.Resize(ref output, n);
        }
        catch (InvalidDataException)
        {
            throw new LitertlmException("Invalid or incomplete compressed data.", LitertlmErrorKind.Internal);
        }
        return output;
    }

    /// <summary>Port of <c>ReadTFLiteFileFromSection</c>: the section memory-mapped as a TFLite model.</summary>
    public static LiteRT.Runtime.FlatBufferModel ReadTFLiteFile(string path, int sectionIndex)
    {
        using var h = LitertlmHeader.Read(path);
        var s = CheckedSection(h, sectionIndex, AnySectionDataType.TFLiteModel);
        return LiteRT.Runtime.FlatBufferModel.BuildFromFile(path, (long)s.BeginOffset, (long)s.Size);
    }

    /// <summary>Port of <c>ReadAnyTFLiteFile</c>: the first TFLite model section.</summary>
    public static LiteRT.Runtime.FlatBufferModel ReadAnyTFLiteFile(string path)
    {
        int index;
        using (var h = LitertlmHeader.Read(path)) index = FindFirst(h, AnySectionDataType.TFLiteModel);
        return ReadTFLiteFile(path, index);
    }

    /// <summary>Port of <c>ReadAnyHfTokenizerJson</c>.</summary>
    public static string ReadAnyHfTokenizerJson(string path)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadHfTokenizerJson(path, CheckedSection(h, FindFirst(h, AnySectionDataType.HfTokenizerZlib), AnySectionDataType.HfTokenizerZlib));
    }

    /// <summary>Port of <c>ReadAnySPTokenizer</c>.</summary>
    public static byte[] ReadAnySPTokenizer(string path)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadSectionBytes(path, CheckedSection(h, FindFirst(h, AnySectionDataType.SpTokenizer), AnySectionDataType.SpTokenizer));
    }

    /// <summary>Port of <c>ReadAnyLlmMetadata</c> (the serialized protobuf).</summary>
    public static byte[] ReadAnyLlmMetadataBytes(string path)
    {
        using var h = LitertlmHeader.Read(path);
        return ReadSectionBytes(path, CheckedSection(h, FindFirst(h, AnySectionDataType.LlmMetadataProto), AnySectionDataType.LlmMetadataProto));
    }

    /// <summary>Port of <c>ReadAnyT</c>: the first section of the given type.</summary>
    public static int FindFirst(LitertlmHeader header, AnySectionDataType type)
    {
        foreach (var s in header.Sections)
            if (s.DataType == type) return s.Index;
        throw new LitertlmException($"No section of type {type.ToName()} found.", LitertlmErrorKind.InvalidArgument);
    }
}
