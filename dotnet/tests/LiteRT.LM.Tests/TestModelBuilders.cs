// Builders for the in-code test files of the ported tests: .litertlm headers (upstream builds them with flatc's
// generated schema::Create* functions) and small TFLite models (upstream: tflite::Create*). The tables are written by
// field slot, in schema declaration order.
using Google.FlatBuffers;

namespace LiteRT.LM.Tests;

/// <summary>A section of a test .litertlm header: its range, data type and items (string or int values).</summary>
internal sealed record TestSection(ulong Begin, ulong End, Schema.AnySectionDataType Type, params (string Key, object Value)[] Items);

internal static class LitertlmTestFiles
{
    private static int KeyValue(FlatBufferBuilder fb, string key, object value)
    {
        var k = fb.CreateString(key);
        byte unionType;
        int v;
        switch (value)
        {
            case string s:
            {
                var sv = fb.CreateString(s);
                fb.StartTable(1);
                fb.AddOffset(0, sv.Value, 0);
                v = fb.EndTable();
                unionType = 9; // VData_StringValue
                break;
            }
            case int i:
                fb.StartTable(1);
                fb.AddInt(0, i, int.MinValue); // force the value to be written
                v = fb.EndTable();
                unionType = 6; // VData_Int32
                break;
            default:
                throw new ArgumentException($"Unsupported item value {value}.");
        }
        fb.StartTable(3);
        fb.AddOffset(0, k.Value, 0);
        fb.AddByte(1, unionType, 0);
        fb.AddOffset(2, v, 0);
        return fb.EndTable();
    }

    /// <summary>The header FlatBuffer (LiteRTLMMetaData) declaring <paramref name="sections"/>.</summary>
    public static byte[] Metadata(params TestSection[] sections)
    {
        var fb = new FlatBufferBuilder(1024);
        var objects = new int[sections.Length];
        for (int i = 0; i < sections.Length; i++)
        {
            var s = sections[i];
            int items = 0;
            if (s.Items.Length > 0)
            {
                var kvs = s.Items.Select(it => KeyValue(fb, it.Key, it.Value)).ToArray();
                fb.StartVector(4, kvs.Length, 4);
                for (int j = kvs.Length - 1; j >= 0; j--) fb.AddOffset(kvs[j]);
                items = fb.EndVector().Value;
            }
            fb.StartTable(4);
            if (items != 0) fb.AddOffset(0, items, 0);
            fb.AddUlong(1, s.Begin, ulong.MaxValue);
            fb.AddUlong(2, s.End, ulong.MaxValue);
            fb.AddByte(3, (byte)s.Type, 0);
            objects[i] = fb.EndTable();
        }
        fb.StartVector(4, objects.Length, 4);
        for (int i = objects.Length - 1; i >= 0; i--) fb.AddOffset(objects[i]);
        var vec = fb.EndVector();
        fb.StartTable(1);
        fb.AddOffset(0, vec.Value, 0);
        int sm = fb.EndTable();
        fb.StartTable(2);
        fb.AddOffset(1, sm, 0);
        fb.Finish(fb.EndTable());
        return fb.SizedByteArray();
    }

    /// <summary>Port of the tests' <c>WriteDummyModelFile</c>: "LITERTLM", version 1.0.0, padding, the header end offset
    /// (32 + metadata size), the metadata and then <paramref name="payload"/>.</summary>
    public static void WriteDummyModelFile(string path, byte[] metadata, ReadOnlySpan<byte> payload = default)
    {
        using var f = File.Create(path);
        f.Write("LITERTLM"u8);
        Span<byte> b = stackalloc byte[8];
        foreach (uint v in new uint[] { 1, 0, 0, 0 })
        {
            BitConverter.TryWriteBytes(b, v);
            f.Write(b[..4]);
        }
        BitConverter.TryWriteBytes(b, (ulong)(32 + metadata.Length));
        f.Write(b);
        f.Write(metadata);
        f.Write(payload);
    }

    /// <summary>A path in a fresh temporary directory of the test run.</summary>
    public static string TempPath(string name)
    {
        string dir = Path.Combine(Path.GetTempPath(), "litert_lm_tests", System.Environment.ProcessId.ToString());
        Directory.CreateDirectory(dir);
        return Path.Combine(dir, name);
    }
}

/// <summary>A small TFLite model built in code (port of the tests' flatbuffer builders).</summary>
internal static class TfLiteTestModels
{
    /// <summary>TensorType values.</summary>
    public const sbyte Float32 = 0, Int32 = 2, Int8 = 9;

    /// <summary>A tensor; constant when <see cref="Data"/> is set; <see cref="ShapeSignature"/> (with -1 for dynamic
    /// dimensions) also sets has_rank.</summary>
    public sealed record Tensor(string Name, int[] Shape, sbyte Type = Float32, byte[]? Data = null, int[]? ShapeSignature = null);

    /// <summary>An operator by builtin code (ADD = 0, MEAN = 40, TILE = 69), with an optional builtin options table
    /// (its union type and a builder returning the table offset).</summary>
    public sealed record Op(int BuiltinCode, int[] Inputs, int[] Outputs, byte OptionsType = 0, Func<FlatBufferBuilder, int>? Options = null);

    /// <summary>BuiltinOptions_ReducerOptions.</summary>
    public const byte ReducerOptionsType = 27;

    /// <summary>ReducerOptions { keep_dims }.</summary>
    public static int ReducerOptions(FlatBufferBuilder fb, bool keepDims)
    {
        fb.StartTable(1);
        fb.AddBool(0, keepDims, !keepDims);
        return fb.EndTable();
    }

    /// <summary>The little-endian bytes of int32 values (a constant tensor's data).</summary>
    public static byte[] Int32Bytes(params int[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    public sealed record Subgraph(string Name, Tensor[] Tensors, int[] Inputs, int[] Outputs, Op[] Ops);

    public sealed record Signature(string Key, int SubgraphIndex, (string Name, int Tensor)[] Inputs, (string Name, int Tensor)[] Outputs);

    private static int IntVector(FlatBufferBuilder fb, int[] values)
    {
        fb.StartVector(4, values.Length, 4);
        for (int i = values.Length - 1; i >= 0; i--) fb.AddInt(values[i]);
        return fb.EndVector().Value;
    }

    private static int OffsetVector(FlatBufferBuilder fb, int[] offsets)
    {
        fb.StartVector(4, offsets.Length, 4);
        for (int i = offsets.Length - 1; i >= 0; i--) fb.AddOffset(offsets[i]);
        return fb.EndVector().Value;
    }

    /// <summary>A model (version 3) with <paramref name="subgraphs"/>, <paramref name="signatures"/> and the external
    /// buffer groups named <paramref name="externalBufferGroups"/>.</summary>
    public static byte[] Build(string description, Subgraph[] subgraphs, Signature[] signatures, string[]? externalBufferGroups = null)
    {
        var fb = new FlatBufferBuilder(1024);
        // Operator codes: one per distinct builtin code.
        var codes = subgraphs.SelectMany(s => s.Ops).Select(o => o.BuiltinCode).Distinct().ToList();
        var opcodeOffsets = codes.Select(c =>
        {
            fb.StartTable(4);
            fb.AddSbyte(0, (sbyte)Math.Min(c, 127), 0);
            fb.AddInt(2, 1, 1);
            fb.AddInt(3, c, 0);
            return fb.EndTable();
        }).ToArray();
        // Buffers: 0 is the empty buffer; each constant tensor has its own.
        var bufferData = new List<byte[]?> { null };
        var subgraphOffsets = new List<int>();
        foreach (var sg in subgraphs)
        {
            var tensorOffsets = new List<int>();
            foreach (var t in sg.Tensors)
            {
                uint buffer = 0;
                if (t.Data is not null)
                {
                    buffer = (uint)bufferData.Count;
                    bufferData.Add(t.Data);
                }
                var name = fb.CreateString(t.Name);
                int shape = IntVector(fb, t.Shape);
                int shapeSignature = t.ShapeSignature is null ? 0 : IntVector(fb, t.ShapeSignature);
                fb.StartTable(9);
                fb.AddOffset(0, shape, 0);
                fb.AddSbyte(1, t.Type, -1);
                fb.AddUint(2, buffer, uint.MaxValue);
                fb.AddOffset(3, name.Value, 0);
                if (shapeSignature != 0)
                {
                    fb.AddOffset(7, shapeSignature, 0);
                    fb.AddBool(8, true, false);
                }
                tensorOffsets.Add(fb.EndTable());
            }
            var opOffsets = new List<int>();
            foreach (var op in sg.Ops)
            {
                int ins = IntVector(fb, op.Inputs), outs = IntVector(fb, op.Outputs);
                int options = op.Options?.Invoke(fb) ?? 0;
                fb.StartTable(5);
                fb.AddUint(0, (uint)codes.IndexOf(op.BuiltinCode), uint.MaxValue);
                fb.AddOffset(1, ins, 0);
                fb.AddOffset(2, outs, 0);
                if (options != 0)
                {
                    fb.AddByte(3, op.OptionsType, 0);
                    fb.AddOffset(4, options, 0);
                }
                opOffsets.Add(fb.EndTable());
            }
            int tensors = OffsetVector(fb, [.. tensorOffsets]);
            int inputs = IntVector(fb, sg.Inputs), outputs = IntVector(fb, sg.Outputs);
            int ops = OffsetVector(fb, [.. opOffsets]);
            var sgName = fb.CreateString(sg.Name);
            fb.StartTable(5);
            fb.AddOffset(0, tensors, 0);
            fb.AddOffset(1, inputs, 0);
            fb.AddOffset(2, outputs, 0);
            fb.AddOffset(3, ops, 0);
            fb.AddOffset(4, sgName.Value, 0);
            subgraphOffsets.Add(fb.EndTable());
        }
        var bufferOffsets = bufferData.Select(d =>
        {
            int data = 0;
            if (d is not null)
            {
                fb.StartVector(1, d.Length, 16);
                for (int i = d.Length - 1; i >= 0; i--) fb.AddByte(d[i]);
                data = fb.EndVector().Value;
            }
            fb.StartTable(1);
            if (data != 0) fb.AddOffset(0, data, 0);
            return fb.EndTable();
        }).ToArray();
        int TensorMaps((string Name, int Tensor)[] maps) => OffsetVector(fb, maps.Select(m =>
        {
            var n = fb.CreateString(m.Name);
            fb.StartTable(2);
            fb.AddOffset(0, n.Value, 0);
            fb.AddUint(1, (uint)m.Tensor, uint.MaxValue);
            return fb.EndTable();
        }).ToArray());
        var signatureOffsets = signatures.Select(s =>
        {
            int ins = TensorMaps(s.Inputs), outs = TensorMaps(s.Outputs);
            var key = fb.CreateString(s.Key);
            fb.StartTable(5);
            fb.AddOffset(0, ins, 0);
            fb.AddOffset(1, outs, 0);
            fb.AddOffset(2, key.Value, 0);
            fb.AddUint(4, (uint)s.SubgraphIndex, uint.MaxValue);
            return fb.EndTable();
        }).ToArray();
        int groups = 0;
        if (externalBufferGroups is not null)
        {
            groups = OffsetVector(fb, externalBufferGroups.Select(g =>
            {
                var n = fb.CreateString(g);
                fb.StartTable(1);
                fb.AddOffset(0, n.Value, 0);
                return fb.EndTable();
            }).ToArray());
        }
        int opcodesVec = OffsetVector(fb, opcodeOffsets), subgraphsVec = OffsetVector(fb, [.. subgraphOffsets]);
        int buffersVec = OffsetVector(fb, bufferOffsets), signaturesVec = OffsetVector(fb, signatureOffsets);
        var desc = fb.CreateString(description);
        fb.StartTable(9);
        fb.AddUint(0, 3, 0);
        fb.AddOffset(1, opcodesVec, 0);
        fb.AddOffset(2, subgraphsVec, 0);
        fb.AddOffset(3, desc.Value, 0);
        fb.AddOffset(4, buffersVec, 0);
        fb.AddOffset(7, signaturesVec, 0);
        if (groups != 0) fb.AddOffset(8, groups, 0);
        fb.Finish(fb.EndTable(), "TFL3");
        return fb.SizedByteArray();
    }

    /// <summary>A model without subgraphs that only declares external buffer groups (upstream's
    /// BuildModelWithExternalBufferGroups).</summary>
    public static byte[] BuildModelWithExternalBufferGroups(params string[] groupNames)
    {
        var fb = new FlatBufferBuilder(256);
        var names = groupNames.Select(g => fb.CreateString(g)).ToArray();
        var groups = names.Select(n =>
        {
            fb.StartTable(1);
            fb.AddOffset(0, n.Value, 0);
            return fb.EndTable();
        }).ToArray();
        int vec = OffsetVector(fb, groups);
        fb.StartTable(9);
        fb.AddUint(0, 3, 0);
        fb.AddOffset(8, vec, 0);
        fb.Finish(fb.EndTable(), "TFL3");
        return fb.SizedByteArray();
    }
}
