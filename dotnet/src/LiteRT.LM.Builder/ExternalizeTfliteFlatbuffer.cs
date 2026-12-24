// Port of python/litert_lm_builder/externalize_tflite_flatbuffer.py: moves the large constants that LiteRT-LM's scoped
// external-weight path consumes (input 1 of FULLY_CONNECTED, CONV_2D, DEPTHWISE_CONV_2D with depth multiplier 1,
// EMBEDDING_LOOKUP and odml.rotated_linear; optionally inputs 3..8 of the 10-input CUSTOM "moe" op) out of a TFLite
// FlatBuffer into one weight blob, and points the payloads of one model at byte-identical copies in another model's
// blob (CollectExternalWeightDigests / RedirectExternalWeights).
//
// Port notes:
// - The Python object API (tflite_schema_py_generated) becomes the FlatBuffers C# object API generated from LiteRT's
//   schema.fbs (Generated/TfliteSchema.g.cs, tools/gen_tflite_schema.sh, which makes absent vectors unpack to null
//   like Python's None). Both object APIs pack the same model, but lay it out in a different byte order, so the
//   written FlatBuffers hold the same model as Python's, not the same bytes (the weight blob is byte for byte the
//   same).
// - logging becomes the optional `log` callback.
using System.Security.Cryptography;
using Google.FlatBuffers;
using tflite;

namespace LiteRT.LM.Builder;

/// <summary>Port of externalize_tflite_flatbuffer.py.</summary>
public static class ExternalizeTfliteFlatbuffer
{
    private const int LiteRtHostMemoryBufferAlignment = 64;
    private const int TfliteBufferAlignment = 16;

    /// <summary>If the buffers left inline would exceed this size, the buffers that were appended in the input model are
    /// appended to the output model again instead of being packed into the FlatBuffer (2 GiB limit).</summary>
    internal static long MaxInlineBufferBytes = 1L << 30;

    /// <summary>Identity of a weight payload: (byte length, sha256 digest).</summary>
    public readonly record struct WeightDigest(long Length, string Sha256Hex);

    /// <summary>Summary of one <see cref="RedirectExternalWeights"/> call.</summary>
    public readonly record struct RedirectResult(int RedirectedBuffers, long RemovedBytes);

    private static BuiltinOperator BuiltinCode(OperatorCodeT code)
    {
        int builtin = (int)code.BuiltinCode;
        if (builtin == 0 && code.DeprecatedBuiltinCode != 0) return (BuiltinOperator)code.DeprecatedBuiltinCode;
        return (BuiltinOperator)builtin;
    }

    private static string CustomCode(OperatorCodeT code) => code.CustomCode ?? "";

    private static long TensorElementCount(TensorT tensor)
    {
        if (tensor.Shape is null) return 0;
        if (tensor.Shape.Count == 0 || tensor.Shape.Any(d => d < 0)) return 0;
        long count = 1;
        foreach (int d in tensor.Shape) count *= d;
        return count;
    }

    private static byte[]? BufferBytes(BufferT buffer) => buffer.Data is { Count: > 0 } d ? [.. d] : null;

    /// <summary>The object model of a TFLite FlatBuffer (<c>ModelT.InitFromPackedBuf</c>); absent vectors are null.</summary>
    internal static ModelT LoadModel(byte[] bytes) => tflite.Model.GetRootAsModel(new ByteBuffer(bytes)).UnPack();

    /// <summary>_materialize_appended_buffer_data: moves the payloads appended after the FlatBuffer into the buffers.
    /// Returns the indices of buffers whose non-empty payloads were appended.</summary>
    private static HashSet<int> MaterializeAppendedBufferData(ModelT model, byte[] inputBytes)
    {
        long inputSize = inputBytes.Length;
        var appended = new HashSet<int>();
        var buffers = model.Buffers ?? [];
        for (int i = 0; i < buffers.Count; i++)
        {
            var buffer = buffers[i];
            ulong offset = buffer.Offset, size = buffer.Size;
            if (offset == 0 && size == 0) continue;
            if (size == 0)
            {
                // Zero-length appended payload: TFLite reads offset > 1 with size == 0 as a non-null, zero-byte
                // constant, which is what an empty inline vector encodes.
                if (buffer.Data is null && offset > 1) buffer.Data = [];
                buffer.Offset = 0;
                buffer.Size = 0;
                continue;
            }
            if (offset <= 1)
                throw new ArgumentException($"TFLite buffer {i} has invalid external range: offset={offset}, size={size}");
            if (BufferBytes(buffer) is not null) throw new ArgumentException($"TFLite buffer {i} has both inline and appended data");
            ulong end = offset + size;
            if (end > (ulong)inputSize)
                throw new ArgumentException($"TFLite buffer {i} range exceeds the model file: offset={offset}, size={size}, file_size={inputSize}");
            buffer.Data = [.. inputBytes.AsSpan((int)offset, (int)size)];
            buffer.Offset = 0;
            buffer.Size = 0;
            appended.Add(i);
        }
        return appended;
    }

    private static byte[]? CustomOptionsBytes(OperatorT op) => op.CustomOptions is { Count: > 0 } d ? [.. d] : null;

    /// <summary>_materialize_appended_custom_options: moves appended Operator.largeCustomOptions into customOptions.</summary>
    private static HashSet<(int, int)> MaterializeAppendedCustomOptions(ModelT model, byte[] inputBytes)
    {
        long inputSize = inputBytes.Length;
        var appended = new HashSet<(int, int)>();
        var subgraphs = model.Subgraphs ?? [];
        for (int s = 0; s < subgraphs.Count; s++)
        {
            var ops = subgraphs[s].Operators ?? [];
            for (int o = 0; o < ops.Count; o++)
            {
                var op = ops[o];
                ulong offset = op.LargeCustomOptionsOffset, size = op.LargeCustomOptionsSize;
                if (offset == 0 && size == 0) continue;
                if (size == 0)
                {
                    if (op.CustomOptions is null && offset > 1) op.CustomOptions = [];
                    op.LargeCustomOptionsOffset = 0;
                    op.LargeCustomOptionsSize = 0;
                    continue;
                }
                if (offset <= 1)
                    throw new ArgumentException(
                        $"TFLite operator ({s}, {o}) has invalid external custom options range: offset={offset}, size={size}");
                if (CustomOptionsBytes(op) is not null)
                    throw new ArgumentException($"TFLite operator ({s}, {o}) has both inline and appended custom options");
                ulong end = offset + size;
                if (end > (ulong)inputSize)
                    throw new ArgumentException($"TFLite operator ({s}, {o}) custom options range exceeds the model file: " +
                                                $"offset={offset}, size={size}, file_size={inputSize}");
                op.CustomOptions = [.. inputBytes.AsSpan((int)offset, (int)size)];
                op.LargeCustomOptionsOffset = 0;
                op.LargeCustomOptionsSize = 0;
                appended.Add((s, o));
            }
        }
        return appended;
    }

    /// <summary>_bias_tensor_indices: (subgraph, tensor) of the biases (input 2) of FULLY_CONNECTED / CONV_2D /
    /// DEPTHWISE_CONV_2D.</summary>
    private static HashSet<(int, int)> BiasTensorIndices(ModelT model)
    {
        var result = new HashSet<(int, int)>();
        var subgraphs = model.Subgraphs ?? [];
        for (int s = 0; s < subgraphs.Count; s++)
            foreach (var op in subgraphs[s].Operators ?? [])
            {
                if (op.Inputs is null || op.Inputs.Count <= 2) continue;
                var code = BuiltinCode(model.OperatorCodes[(int)op.OpcodeIndex]);
                if (code is BuiltinOperator.FULLY_CONNECTED or BuiltinOperator.CONV_2D or BuiltinOperator.DEPTHWISE_CONV_2D
                    && op.Inputs[2] >= 0)
                    result.Add((s, op.Inputs[2]));
            }
        return result;
    }

    /// <summary>_shareable_weight_tensor_indices: the externalizable weights.</summary>
    private static HashSet<(int, int)> ShareableWeightTensorIndices(ModelT model, bool externalizeMoeWeights)
    {
        var weights = new HashSet<(int, int)>();
        var inline = new HashSet<(int, int)>();
        var subgraphs = model.Subgraphs ?? [];
        for (int s = 0; s < subgraphs.Count; s++)
            foreach (var op in subgraphs[s].Operators ?? [])
            {
                if (op.Inputs is null || op.Inputs.Count <= 1) continue;
                var opcode = model.OperatorCodes[(int)op.OpcodeIndex];
                var code = BuiltinCode(opcode);
                if (code is BuiltinOperator.EMBEDDING_LOOKUP or BuiltinOperator.FULLY_CONNECTED or BuiltinOperator.CONV_2D
                    or BuiltinOperator.DEPTHWISE_CONV_2D)
                {
                    int weightIdx = op.Inputs[1];
                    if (weightIdx < 0) continue;
                    weights.Add((s, weightIdx));
                    // The GPU parser transposes these weights on the CPU: keep them inline even if another supported
                    // operator shares the tensor.
                    if (code == BuiltinOperator.DEPTHWISE_CONV_2D && op.BuiltinOptions?.AsDepthwiseConv2DOptions()?.DepthMultiplier != 1)
                        inline.Add((s, weightIdx));
                }
                else if (code == BuiltinOperator.STABLEHLO_COMPOSITE)
                {
                    if (op.BuiltinOptions2?.AsStableHLOCompositeOptions()?.Name != "odml.rotated_linear") continue;
                    // (x, weight, *optionals): inputs[1] is the large linear weight, inputs[2:] small inline tensors.
                    if (op.Inputs[1] >= 0) weights.Add((s, op.Inputs[1]));
                    for (int i = 2; i < op.Inputs.Count; i++)
                        if (op.Inputs[i] >= 0) inline.Add((s, op.Inputs[i]));
                }
                else if (externalizeMoeWeights && code == BuiltinOperator.CUSTOM && CustomCode(opcode) == "moe")
                {
                    // Activations in inputs 0..2; the GPU parser binds the quantized expert weights and block scales of
                    // the 10+-input op (inputs 3..8) to external buffers and copies the rest on the CPU.
                    IEnumerable<int> external = [], inlineInputs = [];
                    if (op.Inputs.Count >= 10)
                    {
                        external = op.Inputs.Skip(3).Take(6);
                        inlineInputs = op.Inputs.Skip(9);
                    }
                    else if (op.Inputs.Count == 7)
                    {
                        inlineInputs = op.Inputs.Skip(3);
                    }
                    foreach (int i in external)
                        if (i >= 0) weights.Add((s, i));
                    foreach (int i in inlineInputs)
                        if (i >= 0) inline.Add((s, i));
                }
            }
        weights.ExceptWith(inline);
        return weights;
    }

    private static HashSet<(int, int)> SubgraphInputIndices(ModelT model)
    {
        var result = new HashSet<(int, int)>();
        var subgraphs = model.Subgraphs ?? [];
        for (int s = 0; s < subgraphs.Count; s++)
            foreach (int t in subgraphs[s].Inputs ?? [])
                if (t >= 0) result.Add((s, t));
        return result;
    }

    private static HashSet<int> ReferencedBuffers(ModelT model, HashSet<(int, int)> externalized)
    {
        var referenced = new HashSet<int>();
        var subgraphs = model.Subgraphs ?? [];
        for (int s = 0; s < subgraphs.Count; s++)
        {
            var tensors = subgraphs[s].Tensors ?? [];
            for (int t = 0; t < tensors.Count; t++)
                if (!externalized.Contains((s, t))) referenced.Add((int)tensors[t].Buffer);
        }
        return referenced;
    }

    /// <summary>_ensure_group: the index of <paramref name="groupName"/> in the external buffer groups (group 0 is an
    /// empty placeholder).</summary>
    private static int EnsureGroup(ModelT model, string groupName)
    {
        model.ExternalBufferGroups ??= [];
        if (model.ExternalBufferGroups.Count == 0) model.ExternalBufferGroups.Add(new ExternalBufferGroupT { Name = "" });
        for (int i = 0; i < model.ExternalBufferGroups.Count; i++)
            if (model.ExternalBufferGroups[i].Name == groupName) return i;
        model.ExternalBufferGroups.Add(new ExternalBufferGroupT { Name = groupName });
        return model.ExternalBufferGroups.Count - 1;
    }

    /// <summary>_make_external_buffer_id: like LiteRT's flatbuffer_export.cc, ids have the MSB set.</summary>
    private static uint MakeExternalBufferId(ModelT model) => (1u << 31) | (uint)(model.ExternalBuffers?.Count ?? 0);

    private static long InlinePayloadBytes(ModelT model)
    {
        long total = 0;
        foreach (var b in model.Buffers ?? [])
            if (b.Data is not null) total += b.Data.Count;
        foreach (var sg in model.Subgraphs ?? [])
            foreach (var op in sg.Operators ?? [])
                if (op.CustomOptions is not null) total += op.CustomOptions.Count;
        return total;
    }

    private static byte[] PackFlatbuffer(ModelT model)
    {
        var builder = new FlatBufferBuilder(1024);
        builder.Finish(tflite.Model.Pack(builder, model).Value, "TFL3");
        return builder.SizedByteArray();
    }

    private static long AlignUp(long value, long alignment) => (value + alignment - 1) / alignment * alignment;

    /// <summary>_write_model: serializes <paramref name="model"/>; appended buffers and custom options are appended
    /// again when the inline payload would approach the FlatBuffer size limit.</summary>
    private static void WriteModel(ModelT model, HashSet<int> appendedBuffers, string outputModel, HashSet<(int, int)>? appendedCustomOptions)
    {
        long remaining = InlinePayloadBytes(model);
        var reappendPayloads = new List<(int Index, byte[] Data)>();
        var reappendCustomOptions = new List<(int Subgraph, int Op, byte[] Data)>();
        if (remaining >= MaxInlineBufferBytes)
        {
            foreach (int i in appendedBuffers.Order())
            {
                var buf = model.Buffers[i];
                if (BufferBytes(buf) is not { } data) continue;
                reappendPayloads.Add((i, data));
                buf.Data = null;
                buf.Offset = 1;
                buf.Size = (ulong)data.Length;
            }
            foreach (var (s, o) in (appendedCustomOptions ?? []).Order())
            {
                var op = model.Subgraphs[s].Operators[o];
                if (CustomOptionsBytes(op) is not { } data) continue;
                reappendCustomOptions.Add((s, o, data));
                op.CustomOptions = null;
                op.LargeCustomOptionsOffset = 1;
                op.LargeCustomOptionsSize = (ulong)data.Length;
            }
        }
        var packed = PackFlatbuffer(model);
        if (reappendPayloads.Count == 0 && reappendCustomOptions.Count == 0)
        {
            File.WriteAllBytes(outputModel, packed);
            return;
        }
        long cursor = packed.Length;
        foreach (var (i, data) in reappendPayloads)
        {
            cursor = AlignUp(cursor, TfliteBufferAlignment);
            model.Buffers[i].Offset = (ulong)cursor;
            cursor += data.Length;
        }
        foreach (var (s, o, data) in reappendCustomOptions)
        {
            cursor = AlignUp(cursor, TfliteBufferAlignment);
            model.Subgraphs[s].Operators[o].LargeCustomOptionsOffset = (ulong)cursor;
            cursor += data.Length;
        }
        packed = PackFlatbuffer(model);
        using var output = File.Create(outputModel);
        output.Write(packed);
        foreach (var (i, data) in reappendPayloads)
        {
            long pad = (long)model.Buffers[i].Offset - output.Position;
            if (pad > 0) output.Write(new byte[pad]);
            output.Write(data);
        }
        foreach (var (s, o, data) in reappendCustomOptions)
        {
            long pad = (long)model.Subgraphs[s].Operators[o].LargeCustomOptionsOffset - output.Position;
            if (pad > 0) output.Write(new byte[pad]);
            output.Write(data);
        }
    }

    /// <summary>
    /// externalize: writes <c>model.tflite</c> and the weight file <paramref name="groupName"/> into
    /// <paramref name="outputDir"/>, moving the eligible weights of <paramref name="inputModel"/> with more than
    /// <paramref name="numElementsThreshold"/> elements into the weight file (64-byte aligned, identical payloads
    /// stored once) after the contents of <paramref name="existingWeights"/>, if given. With
    /// <paramref name="externalizeMoeWeights"/> the quantized expert weights and block scales of 10-input CUSTOM "moe"
    /// ops move too (CPU only).
    /// </summary>
    public static void Externalize(string inputModel, string outputDir, string groupName, long numElementsThreshold,
        string? existingWeights = null, bool externalizeMoeWeights = false, Action<string>? log = null)
    {
        Directory.CreateDirectory(outputDir);
        string outputModel = Path.Combine(outputDir, "model.tflite");
        string outputWeights = Path.Combine(outputDir, groupName);
        var inputBytes = File.ReadAllBytes(inputModel);
        var model = LoadModel(inputBytes);
        var appendedBuffers = MaterializeAppendedBufferData(model, inputBytes);
        var appendedCustomOptions = MaterializeAppendedCustomOptions(model, inputBytes);
        model.ExternalBuffers ??= [];

        int? groupIdx = null;
        var biasTensors = BiasTensorIndices(model);
        var shareable = ShareableWeightTensorIndices(model, externalizeMoeWeights);
        var inputTensors = SubgraphInputIndices(model);
        var externalized = new HashSet<(int, int)>();
        var candidateBuffers = new HashSet<int>();
        var bytesCache = new Dictionary<(long, string), (long Offset, long Length)>();
        long totalExternalizedBytes = 0;

        using (var weightsFile = File.Create(outputWeights))
        {
            if (existingWeights is not null)
                using (var existing = File.OpenRead(existingWeights))
                    existing.CopyTo(weightsFile);
            var subgraphs = model.Subgraphs ?? [];
            for (int s = 0; s < subgraphs.Count; s++)
            {
                var tensors = subgraphs[s].Tensors ?? [];
                for (int t = 0; t < tensors.Count; t++)
                {
                    var tensor = tensors[t];
                    var key = (s, t);
                    if (!shareable.Contains(key) || inputTensors.Contains(key) || biasTensors.Contains(key)) continue;
                    if (tensor.ExternalBuffer != 0 || tensor.IsVariable) continue;
                    if (TensorElementCount(tensor) <= numElementsThreshold) continue;
                    int bufferIdx = (int)tensor.Buffer;
                    if (bufferIdx <= 0 || bufferIdx >= (model.Buffers?.Count ?? 0)) continue;
                    if (BufferBytes(model.Buffers![bufferIdx]) is not { } data) continue;

                    var cacheKey = ((long)data.Length, Convert.ToHexString(SHA256.HashData(data)));
                    if (!bytesCache.TryGetValue(cacheKey, out var placement))
                    {
                        long padding = (-weightsFile.Position) % LiteRtHostMemoryBufferAlignment;
                        if (padding < 0) padding += LiteRtHostMemoryBufferAlignment;
                        if (padding != 0) weightsFile.Write(new byte[padding]);
                        placement = (weightsFile.Position, data.Length);
                        weightsFile.Write(data);
                        bytesCache[cacheKey] = placement;
                        totalExternalizedBytes += data.Length;
                    }
                    groupIdx ??= EnsureGroup(model, groupName);
                    model.ExternalBuffers.Add(new ExternalBufferT
                    {
                        Id = MakeExternalBufferId(model), Group = (uint)groupIdx.Value, Offset = (ulong)placement.Offset,
                        Length = (ulong)placement.Length, Packing = "unpacked",
                    });
                    tensor.ExternalBuffer = model.ExternalBuffers[^1].Id;
                    candidateBuffers.Add(bufferIdx);
                    tensor.Buffer = 0;
                    externalized.Add(key);
                }
            }
        }

        var stillReferenced = ReferencedBuffers(model, externalized);
        int clearedBuffers = 0;
        foreach (int bufferIdx in candidateBuffers)
        {
            if (stillReferenced.Contains(bufferIdx) || bufferIdx < 0 || bufferIdx >= model.Buffers!.Count) continue;
            model.Buffers[bufferIdx].Data = null;
            model.Buffers[bufferIdx].Offset = 0;
            model.Buffers[bufferIdx].Size = 0;
            clearedBuffers++;
        }

        // Nothing changed: keep the input model (including any appended buffer data) byte for byte.
        if (externalized.Count == 0) File.WriteAllBytes(outputModel, inputBytes);
        else WriteModel(model, appendedBuffers, outputModel, appendedCustomOptions);
        log?.Invoke($"Externalized {inputModel}: wrote {outputModel} and {outputWeights} ({new FileInfo(outputWeights).Length:N0} bytes, " +
                    $"{totalExternalizedBytes:N0} newly externalized); externalized tensors: {externalized.Count:N0}, cleared buffers: " +
                    $"{clearedBuffers:N0}");
    }

    private static WeightDigest Digest(ReadOnlySpan<byte> data) => new(data.Length, Convert.ToHexString(SHA256.HashData(data)));

    private static int? FindGroup(ModelT model, string groupName)
    {
        var groups = model.ExternalBufferGroups ?? [];
        for (int i = 0; i < groups.Count; i++)
            if (groups[i].Name == groupName) return i;
        return null;
    }

    /// <summary>collect_external_weight_digests: where each external payload of <paramref name="inputModel"/> in
    /// <paramref name="groupName"/> lives in <paramref name="weights"/> (digest -> (offset, length); the first
    /// placement wins).</summary>
    public static Dictionary<WeightDigest, (long Offset, long Length)> CollectExternalWeightDigests(string inputModel, string weights,
        string groupName)
    {
        var model = LoadModel(File.ReadAllBytes(inputModel));
        var placements = new Dictionary<WeightDigest, (long, long)>();
        if (FindGroup(model, groupName) is not int groupIdx) return placements;
        var blob = File.ReadAllBytes(weights);
        foreach (var eb in model.ExternalBuffers ?? [])
        {
            if (eb.Group != (uint)groupIdx) continue;
            ulong offset = eb.Offset, length = eb.Length;
            if (offset + length > (ulong)blob.Length)
                throw new ArgumentException($"External buffer {eb.Id} [{offset}, {offset + length}) exceeds weight file {weights} ({blob.Length} bytes)");
            placements.TryAdd(Digest(blob.AsSpan((int)offset, (int)length)), ((long)offset, (long)length));
        }
        return placements;
    }

    /// <summary>
    /// redirect_external_weights: every external buffer of <paramref name="inputModel"/> in <paramref name="groupName"/>
    /// whose payload digest is in <paramref name="redirects"/> is pointed at (group, offset, length) instead, and the
    /// model's own blob is compacted to the payloads still referenced (64-byte aligned). When nothing matches, both
    /// outputs are copies of the inputs.
    /// </summary>
    public static RedirectResult RedirectExternalWeights(string inputModel, string inputWeights, string outputDir, string groupName,
        IReadOnlyDictionary<WeightDigest, (string Group, long Offset, long Length)> redirects, Action<string>? log = null)
    {
        Directory.CreateDirectory(outputDir);
        string outputModel = Path.Combine(outputDir, "model.tflite");
        string outputWeights = Path.Combine(outputDir, groupName);
        var inputBytes = File.ReadAllBytes(inputModel);
        var model = LoadModel(inputBytes);
        if (FindGroup(model, groupName) is not int groupIdx || redirects.Count == 0)
        {
            File.Copy(inputModel, outputModel, overwrite: true);
            File.Copy(inputWeights, outputWeights, overwrite: true);
            return new RedirectResult(0, 0);
        }
        var appendedBuffers = MaterializeAppendedBufferData(model, inputBytes);
        var appendedCustomOptions = MaterializeAppendedCustomOptions(model, inputBytes);
        var blob = File.ReadAllBytes(inputWeights);
        var kept = new List<ExternalBufferT>();
        int redirected = 0;
        foreach (var eb in model.ExternalBuffers ?? [])
        {
            if (eb.Group != (uint)groupIdx) continue;
            long offset = (long)eb.Offset, length = (long)eb.Length;
            if (!redirects.TryGetValue(Digest(blob.AsSpan((int)offset, (int)length)), out var target))
            {
                kept.Add(eb);
                continue;
            }
            if (target.Group == groupName) throw new ArgumentException($"Redirect target group must differ from '{groupName}'");
            if (target.Length != length) throw new ArgumentException($"Redirect length {target.Length} != payload length {length}");
            eb.Group = (uint)EnsureGroup(model, target.Group);
            eb.Offset = (ulong)target.Offset;
            redirected++;
        }
        if (redirected == 0)
        {
            File.Copy(inputModel, outputModel, overwrite: true);
            File.Copy(inputWeights, outputWeights, overwrite: true);
            return new RedirectResult(0, 0);
        }
        var newOffsets = new Dictionary<(long, long), long>();
        using (var weightsFile = File.Create(outputWeights))
        {
            // sorted(kept, key=offset): a stable sort.
            foreach (var eb in kept.OrderBy(b => b.Offset))
            {
                var key = ((long)eb.Offset, (long)eb.Length);
                if (!newOffsets.TryGetValue(key, out long newOffset))
                {
                    long padding = (-weightsFile.Position) % LiteRtHostMemoryBufferAlignment;
                    if (padding < 0) padding += LiteRtHostMemoryBufferAlignment;
                    if (padding != 0) weightsFile.Write(new byte[padding]);
                    newOffset = weightsFile.Position;
                    newOffsets[key] = newOffset;
                    weightsFile.Write(blob.AsSpan((int)key.Item1, (int)key.Item2));
                }
                eb.Offset = (ulong)newOffset;
            }
        }
        WriteModel(model, appendedBuffers, outputModel, appendedCustomOptions);
        long removed = new FileInfo(inputWeights).Length - new FileInfo(outputWeights).Length;
        log?.Invoke($"Redirected {redirected} external buffer(s) of {inputModel}; weight file {outputWeights}: " +
                    $"{new FileInfo(outputWeights).Length:N0} bytes ({removed:N0} removed)");
        return new RedirectResult(redirected, removed);
    }
}
