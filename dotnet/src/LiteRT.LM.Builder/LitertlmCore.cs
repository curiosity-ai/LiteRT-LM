// Port of python/litert_lm_builder/litertlm_core.py: the file format constants and section type names shared by the
// builder and peek tools.
using LiteRT.LM.Schema;

namespace LiteRT.LM.Builder;

/// <summary>Port of <c>litertlm_core</c>.</summary>
public static class LitertlmCore
{
    public const uint LitertlmMajorVersion = Litertlm.MajorVersion;
    public const uint LitertlmMinorVersion = Litertlm.MinorVersion;
    public const uint LitertlmPatchVersion = Litertlm.PatchVersion;
    public static ReadOnlySpan<byte> HeaderMagicBytes => "LITERTLM"u8;
    public const int BlockSize = 16 * 1024;
    public const int HeaderBeginByteOffset = 32;
    public const int HeaderEndLocationByteOffset = 24;

    // The schema's AnySectionDataType names (SECTION_DATA_TYPE_TO_STRING_MAP).
    private static readonly string[] SectionDataTypeNames =
    [
        "NONE", "GenericBinaryData", "Deprecated", "TFLiteModel", "SP_Tokenizer", "LlmMetadataProto", "HF_Tokenizer_Zlib",
        "TFLiteWeights", "EmbeddingMetadataProto", "ExecutorMetadataProto", "Text2SpeechMetadataProto",
        "Speech2TextMetadataProto", "Text2ImageMetadataProto", "Any2AnyMetadataProto",
    ];

    /// <summary>Port of <c>any_section_data_type_to_string</c>: the schema name of a section type
    /// (e.g. <c>SP_Tokenizer</c>).</summary>
    public static string AnySectionDataTypeToString(int dataType) =>
        dataType >= 0 && dataType < SectionDataTypeNames.Length
            ? SectionDataTypeNames[dataType]
            : throw new ArgumentException($"Unknown AnySectionDataType value: {dataType}");

    /// <inheritdoc cref="AnySectionDataTypeToString(int)"/>
    public static string AnySectionDataTypeToString(AnySectionDataType dataType) => AnySectionDataTypeToString((int)dataType);
}
