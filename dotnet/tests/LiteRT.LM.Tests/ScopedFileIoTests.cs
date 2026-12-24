// Port of runtime/util/scoped_file_io_test.cc.
using System.Runtime.InteropServices;
using System.Text;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed partial class ScopedFileIoTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("scoped_file_io_test").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string CreateEmptyFile(string name)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, []);
        return path;
    }

    private static string ReadFile(string path) => Encoding.Latin1.GetString(File.ReadAllBytes(path));

    private static byte[] B(string s) => Encoding.Latin1.GetBytes(s);

    private static void AssertStatus(StatusCode code, Action action) =>
        Assert.Equal(code, Assert.Throws<LiteRtLmException>(action).Code);

    [LibraryImport("libc", EntryPoint = "lseek", SetLastError = true)]
    private static partial long LSeek(int fd, long offset, int whence);

    // Returns the current position of `file` (where reads and writes without an explicit offset start).
    private static long GetFilePosition(ScopedFile file) => LSeek((int)file.Handle.DangerousGetHandle(), 0, 1);

    [Fact]
    public void WriteFileAtWritesAtOffsetsInAnyOrder()
    {
        string path = CreateEmptyFile("write_any_order.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 5, B("world"));
            ScopedFileIo.WriteFileAt(file, 0, B("hello"));
        }

        Assert.Equal("helloworld", ReadFile(path));
    }

    [Fact]
    public void WriteFileAtPastTheEndLeavesZerosInTheGap()
    {
        string path = CreateEmptyFile("write_gap.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 0, B("ab"));
            ScopedFileIo.WriteFileAt(file, 4, B("cd"));
        }

        Assert.Equal("ab\0\0cd", ReadFile(path));
    }

    [Fact]
    public void WriteFileAtOverwritesWithoutChangingTheSize()
    {
        string path = CreateEmptyFile("overwrite.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 0, B("abcdef"));
            ScopedFileIo.WriteFileAt(file, 2, B("XY"));
        }

        Assert.Equal("abXYef", ReadFile(path));
    }

    [Fact]
    public void WriteFileAtWithNoDataDoesNotGrowTheFile()
    {
        string path = CreateEmptyFile("write_empty.bin");
        using (var file = ScopedFile.OpenWritable(path)) ScopedFileIo.WriteFileAt(file, 100, []);

        Assert.Equal("", ReadFile(path));
    }

    [Fact]
    public void WriteFileAtDoesNotMoveTheFilePosition()
    {
        // Port note: the position is read with lseek, so this case runs on Unix only.
        if (OperatingSystem.IsWindows()) return;
        using var file = ScopedFile.OpenWritable(CreateEmptyFile("write_position.bin"));
        Assert.Equal(0, GetFilePosition(file));

        ScopedFileIo.WriteFileAt(file, 3, B("abc"));

        Assert.Equal(0, GetFilePosition(file));
    }

    [Fact]
    public void WriteFileAtRejectsAnOffsetThatOverflows()
    {
        string path = CreateEmptyFile("write_overflow.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            // The write would end past the largest offset.
            AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.WriteFileAt(file, ulong.MaxValue - 1, B("abc")));
            // File offsets are signed: the write would start at the largest one and end past it.
            AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.WriteFileAt(file, long.MaxValue, B("ab")));
            // An offset past the largest one is invalid even when nothing is written.
            AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.WriteFileAt(file, 1UL << 63, []));
        }

        Assert.Equal("", ReadFile(path));
    }

    [Fact]
    public void WriteFileAtFailsOnAClosedFile()
    {
        AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.WriteFileAt(new ScopedFile(), 0, B("data")));
    }

    [Fact]
    public void WriteFileAtFailsOnAReadOnlyFile()
    {
        using var file = ScopedFile.Open(CreateEmptyFile("read_only.bin"));

        Assert.ThrowsAny<LiteRtLmException>(() => ScopedFileIo.WriteFileAt(file, 0, B("data")));
    }

    [Fact]
    public void ResizeFileShrinksTheFile()
    {
        string path = CreateEmptyFile("shrink.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 0, B("abcdef"));
            ScopedFileIo.ResizeFile(file, 2);
        }

        Assert.Equal("ab", ReadFile(path));
    }

    [Fact]
    public void ResizeFileGrowsTheFileWithZeros()
    {
        string path = CreateEmptyFile("grow.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 0, B("ab"));
            ScopedFileIo.ResizeFile(file, 4);
        }

        Assert.Equal("ab\0\0", ReadFile(path));
    }

    [Fact]
    public void ResizeFileRejectsASizeThatOverflows()
    {
        string path = CreateEmptyFile("resize_overflow.bin");
        using (var file = ScopedFile.OpenWritable(path))
        {
            ScopedFileIo.WriteFileAt(file, 0, B("ab"));
            AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.ResizeFile(file, ulong.MaxValue));
        }

        Assert.Equal("ab", ReadFile(path));
    }

    [Fact]
    public void ResizeFileFailsOnAReadOnlyFile()
    {
        using var file = ScopedFile.Open(CreateEmptyFile("resize_read_only.bin"));

        Assert.ThrowsAny<LiteRtLmException>(() => ScopedFileIo.ResizeFile(file, 4));
    }

    [Fact]
    public void ResizeFileFailsOnAClosedFile()
    {
        AssertStatus(StatusCode.InvalidArgument, () => ScopedFileIo.ResizeFile(new ScopedFile(), 4));
    }
}
