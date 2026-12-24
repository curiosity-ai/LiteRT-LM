// Port of runtime/util/litert_lm_streaming_loader.{h,cc}: reads a .litertlm file from a DataStream and returns its
// sections one by one, in the order of their offsets (each as a SubStream of the file's stream), so that the model never
// needs to be held in memory at once.
// Port notes: the header's sections are LitertlmSection records (the flatbuffer's SectionObject); errors are exceptions.
// The section streams are SubStreams, which discard their section when disposed (upstream's shared_ptr release).
// Logging (ABSL_VLOG / LOG(WARNING)) is dropped.
using System.Buffers.Binary;
using LiteRT.LM.Schema;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>HeaderPreamble</c>: the part of the header before the section metadata flatbuffer.</summary>
public readonly record struct HeaderPreamble(string Magic, uint MajorVersion, uint MinorVersion, uint PatchVersion, ulong HeaderEndOffset)
{
    /// <summary><c>sizeof(HeaderPreamble)</c>: magic (8), three versions (12), padding (4), header end offset (8).</summary>
    public const int Size = 32;

    /// <summary>The preamble as stored in the file (little-endian).</summary>
    public static HeaderPreamble Parse(ReadOnlySpan<byte> bytes) => new(System.Text.Encoding.Latin1.GetString(bytes[..8]),
        BinaryPrimitives.ReadUInt32LittleEndian(bytes[8..]), BinaryPrimitives.ReadUInt32LittleEndian(bytes[12..]),
        BinaryPrimitives.ReadUInt32LittleEndian(bytes[16..]), BinaryPrimitives.ReadUInt64LittleEndian(bytes[24..]));

    /// <summary>Writes the preamble as stored in the file (padding zeroed).</summary>
    public void WriteTo(Span<byte> bytes)
    {
        bytes[..Size].Clear();
        System.Text.Encoding.Latin1.GetBytes(Magic.AsSpan(0, Math.Min(8, Magic.Length)), bytes);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[8..], MajorVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[12..], MinorVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[16..], PatchVersion);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes[24..], HeaderEndOffset);
    }
}

/// <summary>Port of <c>SectionInfo</c>: a section of the model, its buffer key and hints, and (when returned by
/// <see cref="LitertLmStreamingLoader.GetNextSection"/>) the stream of its bytes.</summary>
public sealed record SectionInfo(LitertlmSection Section, BufferKey BufferKey, string? BackendConstraint, string? PreferActivationType,
    DataStream? DataStream);

/// <summary>Port of <c>LitertLmStreamingLoader</c>.</summary>
public sealed class LitertLmStreamingLoader(DataStream dataStream)
{
    private readonly DataStream _dataStream = dataStream;
    private readonly List<SectionInfo> _orderedSectionInfo = [];
    private readonly Dictionary<BufferKey, TfLiteSectionHint> _sectionHintsMap = [];
    private int _nextSectionIndex;
    private bool _headerLoaded;

    /// <summary>Port of <c>LoadHeader</c>: reads the header (with ReadAndPreserve when
    /// <paramref name="preserveStream"/>, so it stays in the stream for later readers). Optional: GetNextSection loads
    /// it first.</summary>
    public void LoadHeader(bool preserveStream = false)
    {
        if (_headerLoaded) return;
        void Read(Span<byte> buffer, ulong offset)
        {
            if (preserveStream) _dataStream.ReadAndPreserve(buffer, offset);
            else _dataStream.ReadAndDiscard(buffer, offset);
        }

        Span<byte> preambleBytes = stackalloc byte[HeaderPreamble.Size];
        Read(preambleBytes, 0);
        var preamble = HeaderPreamble.Parse(preambleBytes);
        // Check the magic number.
        if (preamble.Magic != "LITERTLM")
            throw LiteRtLmException.Internal($"Invalid magic number. Expected 'LITERTLM', got '{preamble.Magic}'");
        // Sanity check: the header end offset should be less than the max size.
        if (preamble.HeaderEndOffset > LitertLmLoader.LitertLmHeaderMaxSize)
            throw LiteRtLmException.Internal($"Header end offset is too large: {preamble.HeaderEndOffset}");
        // Ensure the header size is at least the preamble size.
        if (preamble.HeaderEndOffset < HeaderPreamble.Size)
            throw LiteRtLmException.Internal($"Header end offset is too small: {preamble.HeaderEndOffset}");

        // The entire header: the preamble, then the rest from the stream.
        var headerData = new byte[preamble.HeaderEndOffset];
        preambleBytes.CopyTo(headerData);
        if (headerData.Length > HeaderPreamble.Size) Read(headerData.AsSpan(HeaderPreamble.Size), HeaderPreamble.Size);

        using var header = LitertLmLoader.ReadHeader(headerData);
        // Record the section metadata.
        foreach (var section in header.Sections)
        {
            var (key, hint) = LitertLmLoader.ExtractBufferKeyAndTfLiteSectionHint(section);
            _sectionHintsMap[key] = hint;
            _orderedSectionInfo.Add(new SectionInfo(section, key, hint.BackendConstraint, hint.PreferActivationType, null));
        }
        // Sort by section begin offset since this is the order the stream will provide them in. Port note: a stable
        // sort, where upstream's std::sort leaves equal offsets in an unspecified order.
        var sorted = _orderedSectionInfo.OrderBy(s => s.Section.BeginOffset).ToList();
        _orderedSectionInfo.Clear();
        _orderedSectionInfo.AddRange(sorted);
        _headerLoaded = true;
    }

    /// <summary>Port of <c>HasSection</c> (after <see cref="LoadHeader"/>).</summary>
    public bool HasSection(BufferKey key) => _sectionHintsMap.ContainsKey(key);

    /// <summary>Port of <c>GetNextSection</c>: the next section with a SubStream over its bytes (owned by the caller),
    /// or null when there are no more sections.</summary>
    public SectionInfo? GetNextSection()
    {
        if (!_headerLoaded) LoadHeader();
        if (_nextSectionIndex >= _orderedSectionInfo.Count) return null;
        var info = _orderedSectionInfo[_nextSectionIndex];
        if (info.Section.BeginOffset > info.Section.EndOffset)
            throw LiteRtLmException.Internal(
                $"Section begin offset ({info.Section.BeginOffset}) is greater than end offset ({info.Section.EndOffset})");
        // Open the substream.
        var subStream = _dataStream.OpenSubStream(info.Section.BeginOffset, info.Section.EndOffset - info.Section.BeginOffset);
        _nextSectionIndex++;
        return info with { DataStream = subStream };
    }

    /// <summary>Port of <c>GetTFLiteModelBackendConstraint</c>: null when the model type has no TFLiteModel section.</summary>
    public string? GetTFLiteModelBackendConstraint(LlmModelType modelType) =>
        GetTFLiteModelBackendConstraint(Components.ModelResources.TfLiteModelTypeToWireString(modelType));

    public string? GetTFLiteModelBackendConstraint(string modelTypeStr) =>
        _sectionHintsMap.TryGetValue(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr), out var h) ? h.BackendConstraint : null;

    /// <summary>Port of <c>GetTFLiteModelPreferActivationType</c>: null when the model type has no TFLiteModel section.</summary>
    public string? GetTFLiteModelPreferActivationType(LlmModelType modelType) =>
        GetTFLiteModelPreferActivationType(Components.ModelResources.TfLiteModelTypeToWireString(modelType));

    public string? GetTFLiteModelPreferActivationType(string modelTypeStr) =>
        _sectionHintsMap.TryGetValue(new BufferKey(AnySectionDataType.TFLiteModel, modelTypeStr), out var h) ? h.PreferActivationType : null;

    public string? GetTFLiteModelBackendConstraint<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelBackendConstraint(Components.ModelResources.TfLiteModelTypeToWireString(modelType));

    public string? GetTFLiteModelPreferActivationType<T>(T modelType) where T : struct, Enum =>
        GetTFLiteModelPreferActivationType(Components.ModelResources.TfLiteModelTypeToWireString(modelType));
}
