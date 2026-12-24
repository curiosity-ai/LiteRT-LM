// Port of runtime/util/file_data_stream.{h,cc}: a DataStream over a file on disk (random access, so discarding is a
// no-op).
// Port notes: the file is a SafeFileHandle read with RandomAccess (upstream's std::ifstream with seekg / read), closed
// when the stream is disposed (upstream's destructor). A read past the end fails with OutOfRange like upstream's; the
// byte count it reports is what the file had from the offset.
using Microsoft.Win32.SafeHandles;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>FileDataStream</c>.</summary>
public sealed class FileDataStream : DataStream, IDisposable
{
    private SafeFileHandle? _file;

    private FileDataStream(SafeFileHandle file) => _file = file;

    /// <summary>Port of <c>FileDataStream::Create</c>: NotFound when the file cannot be opened.</summary>
    public static FileDataStream Create(string filePath)
    {
        try
        {
            return new FileDataStream(File.OpenHandle(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            throw LiteRtLmException.NotFound($"Failed to open file: {filePath}");
        }
    }

    /// <summary>Same as <see cref="ReadAndPreserve"/>: a file keeps its data.</summary>
    public override void ReadAndDiscard(Span<byte> buffer, ulong offset) => ReadAndPreserve(buffer, offset);

    public override void ReadAndPreserve(Span<byte> buffer, ulong offset)
    {
        var file = _file ?? throw LiteRtLmException.Internal("File is not open.");
        if (offset > long.MaxValue) throw LiteRtLmException.Internal($"Failed to seek to offset {offset}");
        int total = 0;
        while (total < buffer.Length)
        {
            int read = RandomAccess.Read(file, buffer[total..], (long)offset + total);
            if (read == 0) break;
            total += read;
        }
        if (total != buffer.Length)
            throw LiteRtLmException.OutOfRange($"Read past end of file. Requested {buffer.Length} bytes, but only {total} bytes were read.");
    }

    /// <summary>A no-op for a random-access file stream.</summary>
    public override void Discard(ulong offset, ulong size)
    {
    }

    public void Dispose()
    {
        _file?.Dispose();
        _file = null;
    }
}
