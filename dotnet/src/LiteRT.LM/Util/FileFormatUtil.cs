// Port of runtime/util/file_format_util.{h,cc}: the format of a model file, from its path or its first bytes.
using LiteRT.LM.Executor;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>FileFormat</c>.</summary>
public enum FileFormat { Tflite, Task, LitertLm }

/// <summary>Port of runtime/util/file_format_util.h.</summary>
public static class FileFormatUtil
{
    private const int MaxMagicSignatureLength = 8;

    /// <summary>Port of <c>GetFileFormatFromFileContents</c>.</summary>
    public static FileFormat GetFileFormatFromFileContents(ReadOnlySpan<byte> contents)
    {
        var header = contents[..Math.Min(contents.Length, MaxMagicSignatureLength)];
        if (header.IndexOf("TFL3"u8) >= 0) return FileFormat.Tflite;
        if (header.IndexOf("PK"u8) >= 0) return FileFormat.Task;
        if (header.StartsWith("LITERTLM"u8)) return FileFormat.LitertLm;
        throw LiteRtLmException.InvalidArgument("Unsupported or unknown file format.");
    }

    /// <summary>Port of <c>GetFileFormatFromPath</c>.</summary>
    public static FileFormat GetFileFormatFromPath(string modelPath)
    {
        if (modelPath.EndsWith(".tflite", StringComparison.Ordinal)) return FileFormat.Tflite;
        if (modelPath.EndsWith(".task", StringComparison.Ordinal)) return FileFormat.Task;
        if (modelPath.EndsWith(".litertlm", StringComparison.Ordinal)) return FileFormat.LitertLm;
        throw LiteRtLmException.InvalidArgument("Unsupported or unknown file format.");
    }

    /// <summary>Port of <c>GetFileFormat(model_path, scoped_file)</c>: the extension of the path if it is known,
    /// otherwise the first bytes of the file.</summary>
    public static FileFormat GetFileFormat(string modelPath, ScopedFile? scopedFile)
    {
        // Trust the extension of the path if it matches a known format.
        if (modelPath.EndsWith(".tflite", StringComparison.Ordinal) || modelPath.EndsWith(".task", StringComparison.Ordinal) ||
            modelPath.EndsWith(".litertlm", StringComparison.Ordinal) || scopedFile is null)
            return GetFileFormatFromPath(modelPath);
        // Otherwise, inspect the first bytes of the file.
        long bytesToMap = Math.Min(scopedFile.GetSize(), MaxMagicSignatureLength);
        Span<byte> header = stackalloc byte[MaxMagicSignatureLength];
        int n = RandomAccess.Read(scopedFile.Handle, header[..(int)bytesToMap], 0);
        return GetFileFormatFromFileContents(header[..n]);
    }

    /// <summary>Port of <c>GetFileFormat(const ModelAssets&amp;)</c>.</summary>
    public static FileFormat GetFileFormat(ModelAssets modelAssets)
    {
        if (modelAssets.HasMemoryMappedFile)
        {
            var mm = modelAssets.GetMemoryMappedFile();
            var span = mm.Length == 0 ? ReadOnlySpan<byte>.Empty : mm.Span[..(int)Math.Min(mm.Length, MaxMagicSignatureLength)];
            return GetFileFormatFromFileContents(span);
        }
        return GetFileFormat(modelAssets.Path ?? "", modelAssets.HasScopedFile ? modelAssets.GetScopedFile() : null);
    }
}
