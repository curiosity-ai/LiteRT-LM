// Port of runtime/util/scoped_file.h (litert::support::ScopedFile, support/util/scoped_file.h) and
// runtime/util/memory_mapped_file.h (MemoryMappedFile): an open model file (read-only, or writable for the
// .litertlm writer) and a read-only mapping of (part of) a file.
// Port note: the LiteRT port loads a model from a file range by path (Model.CreateFromFile(path, offset, length)), so
// a ScopedFile keeps the path it was opened from next to its handle.
using System.IO.MemoryMappedFiles;
using Microsoft.Win32.SafeHandles;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>ScopedFile</c>: an open file, closed when disposed.</summary>
public sealed class ScopedFile : IDisposable
{
    private SafeFileHandle? _handle;

    /// <summary>Port of the default constructor: a file that is not open (<see cref="IsValid"/> is false).</summary>
    public ScopedFile()
    {
        Path = "";
    }

    private ScopedFile(string path, SafeFileHandle handle)
    {
        Path = path;
        _handle = handle;
    }

    /// <summary>The path the file was opened from.</summary>
    public string Path { get; }

    /// <summary>Port of <c>ScopedFile::Open</c>.</summary>
    public static ScopedFile Open(string path)
    {
        try
        {
            return new ScopedFile(path, File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess));
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException)
        {
            throw LiteRtLmException.NotFound($"Failed to open file: {path}");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            throw LiteRtLmException.Internal($"Failed to open file: {path}: {e.Message}");
        }
    }

    /// <summary>Port of <c>ScopedFile::OpenWritable</c>: opens an existing file for reading and writing.</summary>
    public static ScopedFile OpenWritable(string path)
    {
        try
        {
            return new ScopedFile(path, File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read, FileOptions.RandomAccess))
            {
                IsWritable = true,
            };
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException)
        {
            throw LiteRtLmException.NotFound($"Failed to open file: {path}");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            throw LiteRtLmException.Internal($"Failed to open file: {path}: {e.Message}");
        }
    }

    /// <summary>Whether the file was opened with <see cref="OpenWritable"/>.</summary>
    public bool IsWritable { get; private init; }

    /// <summary>Port of <c>IsValid</c>.</summary>
    public bool IsValid => _handle is { IsInvalid: false, IsClosed: false };

    /// <summary>The handle (the <c>PlatformFile</c>).</summary>
    public SafeFileHandle Handle => _handle ?? throw LiteRtLmException.FailedPrecondition("The file is closed.");

    /// <summary>Port of <c>GetSize</c>.</summary>
    public long GetSize() => RandomAccess.GetLength(Handle);

    /// <summary>Port of <c>Duplicate</c>: another open handle to the same file.</summary>
    /// <remarks>Port note: .NET has no portable dup(); the file is opened again from its path.</remarks>
    public ScopedFile Duplicate()
    {
        if (!IsValid) throw LiteRtLmException.FailedPrecondition("The file is closed.");
        return Open(Path);
    }

    public void Dispose()
    {
        _handle?.Dispose();
        _handle = null;
    }
}

/// <summary>Port of <c>MemoryMappedFile</c>: a read-only mapping of a file region.</summary>
public sealed unsafe class MemoryMappedFile : IDisposable
{
    private System.IO.MemoryMappedFiles.MemoryMappedFile? _mmf;
    private MemoryMappedViewAccessor? _view;
    private byte* _data;

    private MemoryMappedFile(System.IO.MemoryMappedFiles.MemoryMappedFile? mmf, MemoryMappedViewAccessor? view, byte* data, long length)
    {
        _mmf = mmf;
        _view = view;
        _data = data;
        Length = length;
    }

    /// <summary>The path of the mapped file, when it was mapped from a path (for file-backed model loading).</summary>
    public string? Path { get; private init; }

    /// <summary>Where the mapping begins in the file.</summary>
    public long Offset { get; private init; }

    /// <summary>Port of <c>length</c>.</summary>
    public long Length { get; }

    /// <summary>Port of <c>data</c>.</summary>
    public byte* Data => _data;

    /// <summary>The mapped bytes (at most 2 GiB can be viewed as a span).</summary>
    public ReadOnlySpan<byte> Span => Length > int.MaxValue
        ? throw LiteRtLmException.OutOfRange($"The mapping ({Length} bytes) is too large for a span.")
        : new(_data, (int)Length);

    /// <summary>Port of <c>MemoryMappedFile::GetOffsetAlignment</c>: the alignment of mapping offsets (the page size;
    /// the allocation granularity, 64 KiB, on Windows).</summary>
    public static int GetOffsetAlignment() => OperatingSystem.IsWindows() ? 64 * 1024 : System.Environment.SystemPageSize;

    /// <summary>Port of <c>MemoryMappedFile::Create(absl::string_view path)</c>: maps the whole file.</summary>
    public static MemoryMappedFile Create(string path)
    {
        using var file = ScopedFile.Open(path);
        var m = Create(file, 0, 0);
        return new MemoryMappedFile(m._mmf, m._view, m._data, m.Length) { Path = path };
    }

    /// <summary>Port of <c>MemoryMappedFile::Create(PlatformFile file, uint64_t offset, uint64_t size, key)</c>: maps
    /// [offset, offset + size) of the file; a size of 0 maps the rest of the file. A region past the end of the file
    /// is an error (Internal), not a mapping that faults when it is read.</summary>
    public static MemoryMappedFile Create(ScopedFile file, long offset, long size)
    {
        if (!file.IsValid) throw LiteRtLmException.InvalidArgument("Invalid ScopedFile provided.");
        long fileSize = file.GetSize();
        if (size == 0) size = fileSize - offset;
        if (offset < 0 || size < 0 || offset > fileSize || size > fileSize - offset)
            throw LiteRtLmException.Internal($"Failed to map [{offset}, {offset + size}): the file has {fileSize} bytes.");
        if (size == 0) return new MemoryMappedFile(null, null, null, 0) { Path = file.Path, Offset = offset };
        try
        {
            var mmf = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(file.Handle, null, 0, MemoryMappedFileAccess.Read,
                HandleInheritability.None, leaveOpen: true);
            var view = mmf.CreateViewAccessor(offset, size, MemoryMappedFileAccess.Read);
            byte* p = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            p += view.PointerOffset;
            return new MemoryMappedFile(mmf, view, p, size) { Path = file.Path, Offset = offset };
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            throw LiteRtLmException.Internal($"Failed to map the file: {e.Message}");
        }
    }

    public void Dispose()
    {
        if (_view is not null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _view = null;
        }
        _mmf?.Dispose();
        _mmf = null;
        _data = null;
    }
}

/// <summary>A read-only <see cref="Memory{T}"/> over unmanaged bytes that something else keeps alive (a mapped
/// section): upstream's <c>litert::BufferRef&lt;uint8_t&gt;</c>.</summary>
internal sealed unsafe class UnmanagedMemoryManager(byte* data, int length) : System.Buffers.MemoryManager<byte>
{
    public override Span<byte> GetSpan() => new(data, length);

    public override System.Buffers.MemoryHandle Pin(int elementIndex = 0) => new(data + elementIndex);

    public override void Unpin() { }

    protected override void Dispose(bool disposing) { }
}
