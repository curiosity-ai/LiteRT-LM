// Port of runtime/util/zip_utils.{h,cc} (ExtractFilesfromZipFile), runtime/util/model_asset_bundle_resources.{h,cc}
// and ExtractOrConvertLlmMetadata of runtime/util/metadata_util.{h,cc}: the files of a .task bundle (an uncompressed
// zip archive) and its LlmMetadata.
// Port note: upstream reads the archive with minizip's unzip; the port reads the zip (and zip64) central directory
// itself, on the memory-mapped bundle, with the same results (each file's data offset and uncompressed size) and
// errors.
using System.Buffers.Binary;
using Litert.Lm.Proto;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>OffsetAndSize</c>.</summary>
public readonly record struct OffsetAndSize(long Offset, long Size);

/// <summary>Port of runtime/util/zip_utils.h.</summary>
public static unsafe class ZipUtils
{
    private static LiteRtLmException Unknown(string message) => new(StatusCode.Unknown, message);

    /// <summary>Port of <c>ExtractFilesfromZipFile</c>: the files of an uncompressed zip archive (name → where its data
    /// lies in <paramref name="data"/>).</summary>
    public static Dictionary<string, OffsetAndSize> ExtractFilesfromZipFile(byte* data, long length)
    {
        // End of central directory record: 22 bytes plus a comment of up to 65535 bytes.
        long eocd = -1;
        for (long p = length - 22; p >= 0 && p >= length - 22 - 65535; p--)
        {
            if (U32(data, p) == 0x06054b50)
            {
                eocd = p;
                break;
            }
        }
        if (eocd < 0) throw Unknown("Unable to open zip archive.");
        ulong entries = U16(data, eocd + 10);
        ulong cdOffset = U32(data, eocd + 16);
        if (entries == 0xFFFF || cdOffset == 0xFFFFFFFF)
        {
            // Zip64: the locator precedes the end of central directory record.
            long locator = eocd - 20;
            if (locator < 0 || U32(data, locator) != 0x07064b50) throw Unknown("Unable to get zip archive info.");
            long zip64Eocd = (long)U64(data, locator + 8);
            if (zip64Eocd < 0 || zip64Eocd + 56 > length || U32(data, zip64Eocd) != 0x06064b50) throw Unknown("Unable to get zip archive info.");
            entries = U64(data, zip64Eocd + 32);
            cdOffset = U64(data, zip64Eocd + 48);
        }
        var files = new Dictionary<string, OffsetAndSize>(StringComparer.Ordinal);
        long cd = (long)cdOffset;
        for (ulong i = 0; i < entries; i++)
        {
            if (cd < 0 || cd + 46 > length || U32(data, cd) != 0x02014b50) throw Unknown("Unable to read associated file in zip archive.");
            int method = U16(data, cd + 10);
            ulong uncompressedSize = U32(data, cd + 24);
            ulong compressedSize = U32(data, cd + 20);
            int nameLength = U16(data, cd + 28), extraLength = U16(data, cd + 30), commentLength = U16(data, cd + 32);
            ulong localOffset = U32(data, cd + 42);
            if (cd + 46 + nameLength + extraLength > length) throw Unknown("Unable to read the file in zip archive.");
            string name = System.Text.Encoding.UTF8.GetString(new ReadOnlySpan<byte>(data + cd + 46, nameLength));
            // The zip64 extended information extra field holds the values that are 0xFFFFFFFF above, in order.
            long extra = cd + 46 + nameLength, extraEnd = extra + extraLength;
            while (extra + 4 <= extraEnd)
            {
                int id = U16(data, extra), size = U16(data, extra + 2);
                if (id == 0x0001)
                {
                    long q = extra + 4;
                    if (uncompressedSize == 0xFFFFFFFF && q + 8 <= extraEnd) { uncompressedSize = U64(data, q); q += 8; }
                    if (compressedSize == 0xFFFFFFFF && q + 8 <= extraEnd) { compressedSize = U64(data, q); q += 8; }
                    if (localOffset == 0xFFFFFFFF && q + 8 <= extraEnd) localOffset = U64(data, q);
                }
                extra += 4 + size;
            }
            // Files are opened raw: the data is expected to be stored without compression.
            if (method != 0) throw Unknown("Expected uncompressed zip archive.");
            long local = (long)localOffset;
            if (local < 0 || local + 30 > length || U32(data, local) != 0x04034b50) throw Unknown("Unable to read the file in zip archive.");
            long position = local + 30 + U16(data, local + 26) + U16(data, local + 28);
            if (position == 0 || position > length || (long)uncompressedSize > length - position)
                throw Unknown("Unable to get position in zip archive.");
            files[name] = new OffsetAndSize(position, (long)uncompressedSize);
            cd += 46 + nameLength + extraLength + commentLength;
        }
        return files;
    }

    private static ushort U16(byte* d, long p) => BinaryPrimitives.ReadUInt16LittleEndian(new ReadOnlySpan<byte>(d + p, 2));
    private static uint U32(byte* d, long p) => BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(d + p, 4));
    private static ulong U64(byte* d, long p) => BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(d + p, 8));
}

/// <summary>Port of <c>ModelAssetBundleResources</c>: the files of a model asset bundle (.task).</summary>
public sealed unsafe class ModelAssetBundleResources : IDisposable
{
    private readonly MemoryMappedFile _mappedFile;
    private readonly Dictionary<string, OffsetAndSize> _files;

    private ModelAssetBundleResources(string tag, MemoryMappedFile mappedFile, Dictionary<string, OffsetAndSize> files)
    {
        Tag = tag;
        _mappedFile = mappedFile;
        _files = files;
    }

    /// <summary>Port of <c>ModelAssetBundleResources::Create(tag, ScopedFile)</c>: maps the whole bundle; the resources
    /// own the file.</summary>
    public static ModelAssetBundleResources Create(string tag, ScopedFile modelAssetBundleFile)
    {
        if (!modelAssetBundleFile.IsValid) throw LiteRtLmException.InvalidArgument("The model asset bundle file is not valid.");
        using (modelAssetBundleFile)
            return Create(tag, MemoryMappedFile.Create(modelAssetBundleFile, 0, 0));
    }

    /// <summary>Port of <c>ModelAssetBundleResources::Create(tag, MemoryMappedFile)</c>; the resources own the mapping.</summary>
    public static ModelAssetBundleResources Create(string tag, MemoryMappedFile modelAssetBundleFile)
    {
        try
        {
            var files = ZipUtils.ExtractFilesfromZipFile(modelAssetBundleFile.Data, modelAssetBundleFile.Length);
            return new ModelAssetBundleResources(tag, modelAssetBundleFile, files);
        }
        catch
        {
            modelAssetBundleFile.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>GetTag</c>.</summary>
    public string Tag { get; }

    /// <summary>The path of the bundle, when it was mapped from one (for file-backed model loading).</summary>
    public string? Path => _mappedFile.Path;

    /// <summary>Port of <c>GetFile</c>: the contents of the file, valid while the resources live.</summary>
    public ReadOnlyMemory<byte> GetFile(string filename)
    {
        var region = GetFileRegion(filename);
        if (region.Size > int.MaxValue) throw LiteRtLmException.OutOfRange($"{filename} ({region.Size} bytes) is too large for a buffer.");
        return new UnmanagedMemoryManager(_mappedFile.Data + region.Offset, (int)region.Size).Memory;
    }

    /// <summary>Where <paramref name="filename"/> lies in the bundle file. Port addition, for file-backed model loading
    /// (the LiteRT port maps a model's file range).</summary>
    public OffsetAndSize GetFileRegion(string filename) =>
        _files.TryGetValue(filename, out var r)
            ? new OffsetAndSize(_mappedFile.Offset + r.Offset, r.Size)
            : throw LiteRtLmException.NotFound($"No file with name: {filename}. All files in the model asset bundle are: {string.Join(", ", ListFiles())}");

    /// <summary>Port of <c>ListFiles</c>.</summary>
    public IReadOnlyList<string> ListFiles() => [.. _files.Keys];

    public void Dispose() => _mappedFile.Dispose();
}

/// <summary>Port of runtime/util/metadata_util.h.</summary>
public static class MetadataUtil
{
    /// <summary>Port of <c>ExtractOrConvertLlmMetadata</c>: an LlmMetadata proto with a start token.</summary>
    public static LlmMetadata ExtractOrConvertLlmMetadata(ReadOnlySpan<byte> data)
    {
        LlmMetadata metadata;
        try
        {
            metadata = LlmMetadata.Parser.ParseFrom(data);
        }
        catch (Google.Protobuf.InvalidProtocolBufferException)
        {
            throw LiteRtLmException.InvalidArgument("Failed to parse LlmMetadata.");
        }
        if (metadata.StartToken is null) throw LiteRtLmException.InvalidArgument("Failed to parse LlmMetadata.");
        return metadata;
    }
}
