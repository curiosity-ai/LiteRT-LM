// Builds the tables of schema/core/litertlm_header_schema.fbs with Google.FlatBuffers, in the two orders upstream's
// writers use:
//  - the C++ order: flatc's generated Create* functions (schema/core/litertlm_header_schema_generated.h, fields added
//    by descending size, in reverse declaration order) and the CreateKeyValuePair templates of
//    schema/core/litertlm_header.h; used by LitertlmWriter (litertlm_writer.cc);
//  - the Python order: the object API's Pack methods of litertlm_header_schema_py_generated.py (children first, then
//    the fields in declaration order); used by LitertLmFileBuilder (litertlm_builder.py).
// FlatBuffers places fields in the order they are added, so each writer's header bytes are reproduced only by its
// own order.
using Google.FlatBuffers;
using LiteRT.LM.Schema;

namespace LiteRT.LM.Builder;

/// <summary>A typed <c>KeyValuePair</c> value: the <c>VData</c> union member and its value (byte, sbyte, ushort,
/// short, uint, int, float, bool, string, ulong, long or double).</summary>
public readonly record struct KeyValue(string Key, VDataType Type, object Value);

internal static class LitertlmHeaderBuilder
{
    // Field slots (declaration order) of the schema's tables.
    private const int KeyValuePairKey = 0, KeyValuePairValueType = 1, KeyValuePairValue = 2;
    private const int SectionObjectItems = 0, SectionObjectBeginOffset = 1, SectionObjectEndOffset = 2, SectionObjectDataType = 3;

    /// <summary>A vector of table offsets (<c>CreateVector(std::vector&lt;Offset&lt;T&gt;&gt;)</c> /
    /// <c>Start*Vector</c> + <c>PrependUOffsetTRelative</c> + <c>EndVector</c>; both lay it out the same way).</summary>
    public static int CreateOffsetVector(FlatBufferBuilder b, int[] offsets)
    {
        b.StartVector(4, offsets.Length, 4);
        for (int i = offsets.Length - 1; i >= 0; i--) b.AddOffset(offsets[i]);
        return b.EndVector().Value;
    }

    private static int CreateString(FlatBufferBuilder b, string s) => b.CreateString(s).Value;

    // ---- C++ order ----

    /// <summary><c>CreateSectionObject</c>.</summary>
    public static int CreateSectionObject(FlatBufferBuilder b, int items, ulong beginOffset, ulong endOffset, AnySectionDataType dataType)
    {
        b.StartTable(4);
        b.AddUlong(SectionObjectEndOffset, endOffset, 0);
        b.AddUlong(SectionObjectBeginOffset, beginOffset, 0);
        b.AddOffset(SectionObjectItems, items, 0);
        b.AddByte(SectionObjectDataType, (byte)dataType, 0);
        return b.EndTable();
    }

    /// <summary><c>CreateSectionMetadata</c>.</summary>
    public static int CreateSectionMetadata(FlatBufferBuilder b, int objects)
    {
        b.StartTable(1);
        b.AddOffset(0, objects, 0);
        return b.EndTable();
    }

    /// <summary><c>CreateSystemMetadata</c>.</summary>
    public static int CreateSystemMetadata(FlatBufferBuilder b, int entries)
    {
        b.StartTable(1);
        b.AddOffset(0, entries, 0);
        return b.EndTable();
    }

    /// <summary><c>CreateLiteRTLMMetaData</c>.</summary>
    public static int CreateLiteRTLMMetaData(FlatBufferBuilder b, int systemMetadata, int sectionMetadata)
    {
        b.StartTable(2);
        b.AddOffset(1, sectionMetadata, 0);
        b.AddOffset(0, systemMetadata, 0);
        return b.EndTable();
    }

    /// <summary>The <c>CreateKeyValuePair(builder, key, std::string value)</c> specialization of litertlm_header.h:
    /// the key, the value string and its <c>StringValue</c> table, then the pair.</summary>
    public static int CreateKeyValuePair(FlatBufferBuilder b, string key, string value)
    {
        int keyOffset = CreateString(b, key);
        // NB: The StringValue object *must* be created before the KeyValuePairBuilder.
        int valueOffset = CreateValueTable(b, VDataType.StringValue, CreateString(b, value));
        return FinishKeyValuePair(b, keyOffset, VDataType.StringValue, valueOffset);
    }

    /// <summary>The generic <c>CreateKeyValuePair&lt;T&gt;</c> template of litertlm_header.h (the key, the value
    /// table, then the pair), for every <c>VData</c> member.</summary>
    public static int CreateKeyValuePair(FlatBufferBuilder b, KeyValue kv)
    {
        if (kv.Type == VDataType.StringValue) return CreateKeyValuePair(b, kv.Key, (string)kv.Value);
        int keyOffset = CreateString(b, kv.Key);
        int valueOffset = CreateValueTable(b, kv.Type, kv.Value);
        return FinishKeyValuePair(b, keyOffset, kv.Type, valueOffset);
    }

    private static int FinishKeyValuePair(FlatBufferBuilder b, int key, VDataType type, int value)
    {
        b.StartTable(3);
        b.AddOffset(KeyValuePairKey, key, 0);
        b.AddOffset(KeyValuePairValue, value, 0);
        b.AddByte(KeyValuePairValueType, (byte)type, 0);
        return b.EndTable();
    }

    // ---- Python order ----

    /// <summary><c>KeyValuePairT.Pack</c>: the key, the value (<c>&lt;Member&gt;T.Pack</c>), then the fields in
    /// declaration order.</summary>
    public static int PackKeyValuePair(FlatBufferBuilder b, KeyValue kv)
    {
        int key = CreateString(b, kv.Key);
        int value = kv.Type == VDataType.StringValue
            ? CreateValueTable(b, kv.Type, CreateString(b, (string)kv.Value))
            : CreateValueTable(b, kv.Type, kv.Value);
        b.StartTable(3);
        b.AddOffset(KeyValuePairKey, key, 0);
        b.AddByte(KeyValuePairValueType, (byte)kv.Type, 0);
        b.AddOffset(KeyValuePairValue, value, 0);
        return b.EndTable();
    }

    /// <summary><c>SectionObjectT.Pack</c>.</summary>
    public static int PackSectionObject(FlatBufferBuilder b, IReadOnlyList<KeyValue>? items, ulong beginOffset, ulong endOffset, AnySectionDataType dataType)
    {
        int itemsOffset = items == null ? 0 : CreateOffsetVector(b, [.. items.Select(kv => PackKeyValuePair(b, kv))]);
        b.StartTable(4);
        if (items != null) b.AddOffset(SectionObjectItems, itemsOffset, 0);
        b.AddUlong(SectionObjectBeginOffset, beginOffset, 0);
        b.AddUlong(SectionObjectEndOffset, endOffset, 0);
        b.AddByte(SectionObjectDataType, (byte)dataType, 0);
        return b.EndTable();
    }

    /// <summary><c>SectionMetadataT.Pack</c> / <c>SystemMetadataT.Pack</c> (one vector field).</summary>
    public static int PackVectorTable(FlatBufferBuilder b, int[] elements)
    {
        int vector = CreateOffsetVector(b, elements);
        b.StartTable(1);
        b.AddOffset(0, vector, 0);
        return b.EndTable();
    }

    /// <summary><c>LiteRTLMMetaDataT.Pack</c> with packed children.</summary>
    public static int PackLiteRTLMMetaData(FlatBufferBuilder b, int systemMetadata, int sectionMetadata)
    {
        b.StartTable(2);
        b.AddOffset(0, systemMetadata, 0);
        b.AddOffset(1, sectionMetadata, 0);
        return b.EndTable();
    }

    // ---- value tables ----

    // The union member table holding `value` (a string offset for StringValue). Every member has one field, so both
    // orders build it the same way.
    private static int CreateValueTable(FlatBufferBuilder b, VDataType type, object value)
    {
        b.StartTable(1);
        switch (type)
        {
            case VDataType.UInt8: b.AddByte(0, Convert.ToByte(value), 0); break;
            case VDataType.Int8: b.AddSbyte(0, Convert.ToSByte(value), 0); break;
            case VDataType.UInt16: b.AddUshort(0, Convert.ToUInt16(value), 0); break;
            case VDataType.Int16: b.AddShort(0, Convert.ToInt16(value), 0); break;
            case VDataType.UInt32: b.AddUint(0, Convert.ToUInt32(value), 0); break;
            case VDataType.Int32: b.AddInt(0, Convert.ToInt32(value), 0); break;
            case VDataType.Float32: b.AddFloat(0, Convert.ToSingle(value), 0); break;
            case VDataType.Bool: b.AddBool(0, Convert.ToBoolean(value), false); break;
            case VDataType.StringValue: b.AddOffset(0, (int)value, 0); break;
            case VDataType.UInt64: b.AddUlong(0, Convert.ToUInt64(value), 0); break;
            case VDataType.Int64: b.AddLong(0, Convert.ToInt64(value), 0); break;
            case VDataType.Double: b.AddDouble(0, Convert.ToDouble(value), 0); break;
            default: throw new ArgumentException($"Unsupported value type: {type}");
        }
        return b.EndTable();
    }
}
