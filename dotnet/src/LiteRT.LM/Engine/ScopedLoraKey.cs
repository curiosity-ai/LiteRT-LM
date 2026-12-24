// Port of GetScopedLoraKey (runtime/framework/resource_management/resource_manager.cc): a key that identifies the
// file behind a scoped LoRA file, so that sessions given the same file (the same handle, or another handle of the same
// file) share one loaded LoRA.
// Port note: .NET has no managed fstat; the key comes from statx (Linux), fstat (macOS) or GetFileInformationByHandle
// (Windows) through P/Invoke. On Linux, st_dev is rebuilt from statx's major / minor numbers with glibc's makedev. On
// other platforms, or when the call fails, the key is empty, as upstream's is when fstat fails (each session then
// loads the LoRA again).
using System.Runtime.InteropServices;
using LiteRT.LM.Util;

namespace LiteRT.LM.Engine;

internal static partial class ScopedLoraKey
{
    /// <summary>Port of <c>GetScopedLoraKey</c>: "&lt;prefix&gt;dev:..:ino:..:size:..:mtime:.." (Windows:
    /// "&lt;prefix&gt;vol:..:idx:..:..:size:..:.."), empty for an invalid file or when the file's identity is unknown.</summary>
    public static string Get(string prefix, ScopedFile? scopedFile)
    {
        if (scopedFile is null || !scopedFile.IsValid) return "";
        try
        {
            if (OperatingSystem.IsWindows()) return GetWindows(prefix, scopedFile);
            if (OperatingSystem.IsLinux()) return GetLinux(prefix, scopedFile);
            if (OperatingSystem.IsMacOS()) return GetMacOS(prefix, scopedFile);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
        }
        return "";
    }

    // ---- Windows: GetFileInformationByHandle ----

    [StructLayout(LayoutKind.Sequential)]
    private struct ByHandleFileInformation
    {
        public uint FileAttributes;
        public long CreationTime, LastAccessTime, LastWriteTime;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh, FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh, FileIndexLow;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetFileInformationByHandle(nint file, out ByHandleFileInformation info);

    private static string GetWindows(string prefix, ScopedFile file)
    {
        bool added = false;
        var handle = file.Handle;
        try
        {
            handle.DangerousAddRef(ref added);
            if (!GetFileInformationByHandle(handle.DangerousGetHandle(), out var info)) return "";
            return $"{prefix}vol:{info.VolumeSerialNumber}:idx:{info.FileIndexHigh}:{info.FileIndexLow}:size:{info.FileSizeHigh}:{info.FileSizeLow}";
        }
        finally
        {
            if (added) handle.DangerousRelease();
        }
    }

    // ---- Linux: statx (its struct has the same layout on every architecture) ----

    private const int AtEmptyPath = 0x1000;
    private const uint StatxBasicStats = 0x7ff;

    [StructLayout(LayoutKind.Sequential)]
    private struct StatxTimestamp
    {
        public long Sec;
        public uint Nsec;
        public int Reserved;
    }

    [StructLayout(LayoutKind.Sequential)]
    private unsafe struct Statx
    {
        public uint Mask, Blksize;
        public ulong Attributes;
        public uint Nlink, Uid, Gid;
        public ushort Mode, Spare0;
        public ulong Ino, Size, Blocks, AttributesMask;
        public StatxTimestamp Atime, Btime, Ctime, Mtime;
        public uint RdevMajor, RdevMinor, DevMajor, DevMinor;
        public fixed ulong Spare2[14];
    }

    [LibraryImport("libc", EntryPoint = "statx", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int StatxCall(int dirfd, string pathname, int flags, uint mask, out Statx buf);

    /// <summary>glibc's <c>gnu_dev_makedev</c>.</summary>
    private static ulong MakeDev(uint major, uint minor) =>
        ((ulong)(major & 0xfffff000) << 32) | ((ulong)(major & 0xfff) << 8) | ((ulong)(minor & 0xffffff00) << 12) | (minor & 0xff);

    private static string GetLinux(string prefix, ScopedFile file)
    {
        bool added = false;
        var handle = file.Handle;
        try
        {
            handle.DangerousAddRef(ref added);
            if (StatxCall((int)handle.DangerousGetHandle(), "", AtEmptyPath, StatxBasicStats, out var st) != 0 || st.Ino == 0) return "";
            return $"{prefix}dev:{MakeDev(st.DevMajor, st.DevMinor)}:ino:{st.Ino}:size:{(long)st.Size}:mtime:{st.Mtime.Sec}";
        }
        finally
        {
            if (added) handle.DangerousRelease();
        }
    }

    // ---- macOS: fstat (64-bit inode struct stat) ----

    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct MacStat
    {
        [FieldOffset(0)] public int Dev;
        [FieldOffset(8)] public ulong Ino;
        [FieldOffset(48)] public long MtimeSec;
        [FieldOffset(96)] public long Size;
    }

    [LibraryImport("libc", EntryPoint = "fstat")]
    private static partial int MacFstat(int fd, out MacStat buf);

    private static string GetMacOS(string prefix, ScopedFile file)
    {
        bool added = false;
        var handle = file.Handle;
        try
        {
            handle.DangerousAddRef(ref added);
            if (MacFstat((int)handle.DangerousGetHandle(), out var st) != 0 || st.Ino == 0) return "";
            return $"{prefix}dev:{st.Dev}:ino:{st.Ino}:size:{st.Size}:mtime:{st.MtimeSec}";
        }
        finally
        {
            if (added) handle.DangerousRelease();
        }
    }
}
