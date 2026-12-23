// Port of ModelAssets of runtime/executor/executor_settings_base.{h,cc}: where a model comes from (a path, an open
// file, a memory-mapped file or a data stream).
// Port note: the assets do not own the file, mapping or stream they were created with (upstream shares them with
// std::shared_ptr); the model resources open their own handle on the same path.
using LiteRT.LM.Util;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>ModelAssets</c>.</summary>
public sealed class ModelAssets
{
    private readonly ScopedFile? _scopedFile;
    private readonly MemoryMappedFile? _memoryMappedFile;
    private readonly DataStream? _dataStream;

    private ModelAssets(string? path, ScopedFile? scopedFile, MemoryMappedFile? memoryMappedFile, DataStream? dataStream)
    {
        Path = string.IsNullOrEmpty(path) ? null : path;
        _scopedFile = scopedFile;
        _memoryMappedFile = memoryMappedFile;
        _dataStream = dataStream;
    }

    public static ModelAssets Create(string modelPath) => new(modelPath, null, null, null);

    public static ModelAssets Create(ScopedFile modelFile, string modelPath = "") => new(modelPath, modelFile, null, null);

    public static ModelAssets Create(MemoryMappedFile modelFile, string modelPath = "") => new(modelPath, null, modelFile, null);

    public static ModelAssets Create(DataStream dataStream) => new(null, null, null, dataStream);

    /// <summary>The path, or null (upstream's empty <c>path_</c>).</summary>
    public string? Path { get; }

    public bool HasScopedFile => _scopedFile is not null;
    public bool HasMemoryMappedFile => _memoryMappedFile is not null;
    public bool HasDataStream => _dataStream is not null;

    /// <summary>Port of <c>FakeWeightsMode</c> (not used on the CPU path).</summary>
    public int FakeWeightsMode { get; set; }

    /// <summary>Port of <c>IsDirectory</c>: the assets are a path to an existing directory.</summary>
    public bool IsDirectory() =>
        !HasMemoryMappedFile && !HasScopedFile && !HasDataStream && Path is not null && Directory.Exists(Path);

    /// <summary>Port of <c>GetPath</c>.</summary>
    public string GetPath() => Path ?? throw LiteRtLmException.InvalidArgument("Assets were not created with a path.");

    public ScopedFile GetScopedFile() => _scopedFile ?? throw LiteRtLmException.InvalidArgument("Assets were not created with a scoped file.");

    public MemoryMappedFile GetMemoryMappedFile() =>
        _memoryMappedFile ?? throw LiteRtLmException.InvalidArgument("Assets were not created with a memory mapped file.");

    public DataStream GetDataStream() => _dataStream ?? throw LiteRtLmException.InvalidArgument("Assets were not created with a data stream.");

    /// <summary>Port of <c>GetOrCreateScopedFile</c>: a new read-only handle the caller owns (port note: on the path of
    /// the assets' file when they hold one).</summary>
    public ScopedFile GetOrCreateScopedFile()
    {
        if (_scopedFile is not null) return ScopedFile.Open(_scopedFile.Path);
        if (Path is not null) return ScopedFile.Open(Path);
        if (_memoryMappedFile is not null) throw LiteRtLmException.InvalidArgument("Cannot create ScopedFile from MemoryMappedFile.");
        throw LiteRtLmException.InvalidArgument("Assets do not have a valid file source.");
    }

    public override string ToString() =>
        HasScopedFile ? $"model_file: {_scopedFile!.Path}\n"
        : HasMemoryMappedFile ? "model_file memory mapped file\n"
        : HasDataStream ? "model_file is loading from a data stream\n"
        : Path is not null ? $"model_path: {Path}\n" : "model_path is empty \n";
}
