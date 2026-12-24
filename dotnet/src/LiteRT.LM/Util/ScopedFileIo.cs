// Port of runtime/util/scoped_file_io.{h,cc}: positional writes to and resizing of an open ScopedFile.
// Port note: both platforms of upstream (pwrite / ftruncate, WriteFile with an OVERLAPPED offset /
// SetFileInformationByHandle) map to .NET's RandomAccess, which writes at an offset without moving the file position.
namespace LiteRT.LM.Util;

/// <summary>Port of <c>WriteFileAt</c> / <c>ResizeFile</c>.</summary>
public static class ScopedFileIo
{
    // File offsets are signed (off_t, LONGLONG).
    private const ulong MaxOffset = long.MaxValue;

    /// <summary>Port of <c>WriteFileAt</c>: writes all of <paramref name="data"/> to <paramref name="file"/> at byte
    /// <paramref name="offset"/>, growing the file if the write ends past its current size. The file position does
    /// not move.</summary>
    public static void WriteFileAt(ScopedFile file, ulong offset, ReadOnlySpan<byte> data)
    {
        if (!file.IsValid) throw LiteRtLmException.InvalidArgument("Cannot write to a file that is closed.");
        if (offset > MaxOffset || (ulong)data.Length > MaxOffset - offset)
            throw LiteRtLmException.InvalidArgument($"Writing {data.Length} bytes at offset {offset} overflows the file offset.");
        if (data.IsEmpty) return;
        try
        {
            RandomAccess.Write(file.Handle, data, (long)offset);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or NotSupportedException)
        {
            throw new LiteRtLmException(StatusCode.Unknown, $"Failed to write {data.Length} bytes at offset {offset}: {e.Message}", e);
        }
    }

    /// <summary>Port of <c>ResizeFile</c>: sets the size of <paramref name="file"/> to <paramref name="size"/> bytes:
    /// bytes past it are dropped, and a file that grows reads as zeros.</summary>
    public static void ResizeFile(ScopedFile file, ulong size)
    {
        if (!file.IsValid) throw LiteRtLmException.InvalidArgument("Cannot resize a file that is closed.");
        if (size > MaxOffset) throw LiteRtLmException.InvalidArgument($"File size {size} is too large.");
        try
        {
            RandomAccess.SetLength(file.Handle, (long)size);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or NotSupportedException or ArgumentException)
        {
            throw new LiteRtLmException(StatusCode.Unknown, $"Failed to resize the file to {size} bytes: {e.Message}", e);
        }
    }
}
