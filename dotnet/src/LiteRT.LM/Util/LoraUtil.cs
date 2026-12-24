// Port of runtime/util/lora_util.{h,cc}: MemoryMappedFileWithAutoAlignment, MmapBufferRef, the LoRA input names
// (IsLoRAInputName, IsLoRABufferInputName) and the lora_param_tensor channel range (ComputeLoRAParamTensorEnd,
// FillLoRAParamTensorValues, PopulateLoRAParamTensor, InitLoRAParamTensorIfPresent). BufferRef / OwningBufferRef port
// litert/cc/litert_buffer_ref.h, which the LoRA data hands its tensors out as.
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>litert::BufferRef&lt;uint8_t&gt;</c>: a read-only view of bytes that something else keeps alive.
/// Subclasses that own their bytes release them when disposed.</summary>
public unsafe class BufferRef : IDisposable
{
    /// <summary>A view of <paramref name="size"/> bytes at <paramref name="data"/> (the caller keeps them alive).</summary>
    public BufferRef(byte* data, long size)
    {
        Data = data;
        Size = size;
    }

    /// <summary>Port of <c>BufferRef(data, end_offset, start_offset)</c>: the bytes [start, end) of <paramref name="data"/>.</summary>
    public BufferRef(byte* data, long endOffset, long startOffset) : this(data + startOffset, endOffset - startOffset)
    {
    }

    /// <summary>Port of <c>Data</c>.</summary>
    public byte* Data { get; protected set; }

    /// <summary>Port of <c>Size</c>.</summary>
    public long Size { get; protected set; }

    /// <summary>The bytes (at most 2 GiB can be viewed as a span).</summary>
    public ReadOnlySpan<byte> Span => new(Data, checked((int)Size));

    public virtual void Dispose() => GC.SuppressFinalize(this);
}

/// <summary>Port of <c>litert::OwningBufferRef&lt;uint8_t&gt;</c>: a copy of the bytes it is created from.</summary>
public sealed unsafe class OwningBufferRef : BufferRef
{
    public OwningBufferRef(ReadOnlySpan<byte> bytes) : base((byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(bytes.Length, 1), 64), bytes.Length) =>
        bytes.CopyTo(new Span<byte>(Data, bytes.Length));

    public override void Dispose()
    {
        if (Data != null) NativeMemory.AlignedFree(Data);
        Data = null;
        Size = 0;
        base.Dispose();
    }
}

/// <summary>Port of <c>MemoryMappedFileWithAutoAlignment</c>: a mapping of [offset, offset + size) of a file at any
/// offset (the mapping itself starts at the aligned offset below it).</summary>
public sealed unsafe class MemoryMappedFileWithAutoAlignment : IDisposable
{
    private readonly MemoryMappedFile _file;
    // Internal offset and size when accessing the file.
    private readonly ulong _offset;

    private MemoryMappedFileWithAutoAlignment(MemoryMappedFile file, ulong offset, ulong size)
    {
        _file = file;
        _offset = offset;
        Length = size;
    }

    /// <summary>Port of <c>data</c>: the data at the requested offset.</summary>
    public byte* Data => _file.Data + _offset;

    /// <summary>Port of <c>length</c>.</summary>
    public ulong Length { get; }

    private static ulong AlignByN(ulong number, ulong n)
    {
        ulong q = number / n;
        return unchecked((number % n == 0 ? q : q + 1) * n);
    }

    /// <summary>Port of <c>MemoryMappedFileWithAutoAlignment::Create</c>: <paramref name="size"/> 0 maps to the end of the
    /// file. Port note: the mapping key (for optimizing several mappings of a file) is not used by the port's
    /// <see cref="MemoryMappedFile"/>.</summary>
    public static MemoryMappedFileWithAutoAlignment Create(ScopedFile file, ulong offset = 0, ulong size = 0, string key = "")
    {
        _ = key;
        ulong alignment = (ulong)MemoryMappedFile.GetOffsetAlignment();
        ulong alignedOffset = offset / alignment * alignment;
        ulong mapSize = size == 0 ? 0 : AlignByN(unchecked(offset - alignedOffset + size), alignment);
        // Port note: the port's MemoryMappedFile fails (Internal) for a region past the end of the file, where
        // upstream's mmap maps whole pages past it; the region is clamped to the file, so the checks below report a
        // view past the end of the file instead.
        ulong fileSize = (ulong)file.GetSize();
        ulong regionLength = alignedOffset >= fileSize ? 0 : Math.Min(mapSize == 0 ? ulong.MaxValue : mapSize, fileSize - alignedOffset);
        var region = regionLength == 0
            ? MemoryMappedFile.Create(file, (long)fileSize, 0)
            : MemoryMappedFile.Create(file, (long)alignedOffset, (long)regionLength);
        try
        {
            // The view has to start and end inside the mapping. The mapping itself does not ensure this in two cases:
            // with a size of 0 it ends where the file ends, which can be at or before the offset, and a size close to
            // the largest value makes the mapping size wrap around to a small one.
            ulong internalOffset = offset - alignedOffset;
            ulong mappingEnd = alignedOffset + regionLength;
            if (internalOffset >= regionLength)
                throw LiteRtLmException.Internal($"Check failed: internal_offset < region->length() Offset ({offset}) is not before the end of the mapping ({mappingEnd}).");
            ulong availableSize = regionLength - internalOffset;
            if (size > availableSize)
                throw LiteRtLmException.Internal($"Check failed: size <= available_size Size ({size}) from offset ({offset}) goes past the end of the mapping ({mappingEnd}).");
            return new MemoryMappedFileWithAutoAlignment(region, internalOffset, size == 0 ? availableSize : size);
        }
        catch
        {
            region.Dispose();
            throw;
        }
    }

    public void Dispose() => _file.Dispose();
}

/// <summary>Port of <c>MmapBufferRef</c>: a <see cref="BufferRef"/> over a mapped file region it owns.</summary>
public sealed unsafe class MmapBufferRef : BufferRef
{
    private MemoryMappedFileWithAutoAlignment? _mappedFile;

    public MmapBufferRef(MemoryMappedFileWithAutoAlignment mappedFile) : base(mappedFile.Data, checked((long)mappedFile.Length)) =>
        _mappedFile = mappedFile;

    public override void Dispose()
    {
        _mappedFile?.Dispose();
        _mappedFile = null;
        Data = null;
        Size = 0;
        base.Dispose();
    }
}

/// <summary>The functions of lora_util.h.</summary>
public static partial class LoraUtil
{
    /// <summary>Port of <c>kLoRAParamTensorName</c>.</summary>
    public const string LoRAParamTensorName = "lora_param_tensor";

    // Port of kLoRAInputNamePattern. Port note: RE2 FullMatch becomes ^...\z, and \d becomes [0-9] (.NET's \d also
    // matches non-ASCII digits).
    [GeneratedRegex(@"^(?:(?:query|key|value|post)_w_prime_(?:left|right)_?[0-9]+|lora_atten_(?:q|k|v|o)_(?:a|b)_prime_weight_[0-9]+|" +
                    @"transformer\.layer_[0-9]+\.attn\.(?:q|k|v|attn_vec_einsum)\.w_prime_(?:left|right))\z", RegexOptions.CultureInvariant)]
    private static partial Regex LoRAInputNamePattern();

    /// <summary>Port of <c>IsLoRAInputName</c>: "(query|key|value|post)_w_prime_(left|right)[_]&lt;layer&gt;",
    /// "lora_atten_(q|k|v|o)_(a|b)_prime_weight_&lt;layer&gt;" or
    /// "transformer.layer_&lt;layer&gt;.attn.(q|k|v|attn_vec_einsum).w_prime_(left|right)".</summary>
    public static bool IsLoRAInputName(string name) => LoRAInputNamePattern().IsMatch(name);

    /// <summary>Port of <c>IsLoRABufferInputName</c>: a LoRA weight input or <c>lora_param_tensor</c>.</summary>
    public static bool IsLoRABufferInputName(string name) => IsLoRAInputName(name) || name == LoRAParamTensorName;

    /// <summary>Port of <c>ComputeLoRAParamTensorEnd</c>. GPU models exported with runtime-BMM LoRA read the channel
    /// range of every LoRA BMM op from <c>lora_param_tensor</c>: element 0 is the start index and the others are end
    /// indices. The ends are the largest non-rank extent of any LoRA input (all dimensions but the rank, multiplied),
    /// where the rank is the dimension that every LoRA input has.</summary>
    public static int ComputeLoRAParamTensorEnd(IReadOnlyList<int[]> loraInputDims)
    {
        if (loraInputDims.Count == 0)
            throw LiteRtLmException.Internal($"Check failed: !lora_input_dims.empty() {LoRAParamTensorName} is an input but there are no LoRA inputs.");
        int FindSharedRank(int minCandidate)
        {
            int rank = 0;
            foreach (int candidate in loraInputDims[0])
            {
                if (candidate < minCandidate || (rank > 0 && candidate >= rank)) continue;
                bool shared = true;
                foreach (var dims in loraInputDims)
                    if (Array.IndexOf(dims, candidate) < 0)
                    {
                        shared = false;
                        break;
                    }
                if (shared) rank = candidate;
            }
            return rank;
        }
        // Prefer shared dimensions > 1 so singleton batch / spatial dimensions (e.g. [1, 32, 1, 1536]) do not shadow the
        // actual LoRA rank.
        int modelRank = FindSharedRank(2);
        if (modelRank == 0) modelRank = FindSharedRank(1);
        if (modelRank <= 0) throw LiteRtLmException.Internal("Check failed: model_rank > 0 Could not find a LoRA rank shared by all LoRA inputs.");
        long maxExtent = 0;
        foreach (var dims in loraInputDims)
        {
            if (dims.Length == 0) throw LiteRtLmException.Internal("Check failed: !dims.empty() LoRA input has empty dimensions.");
            long numElements = 1;
            foreach (int dim in dims)
            {
                if (dim <= 0) throw LiteRtLmException.Internal($"Check failed: dim > 0 LoRA input has non-positive dimension: {dim}");
                numElements *= dim;
            }
            maxExtent = Math.Max(maxExtent, numElements / modelRank);
        }
        if (maxExtent > int.MaxValue) throw LiteRtLmException.Internal("Check failed: max_extent <= std::numeric_limits<int32_t>::max()");
        return (int)maxExtent;
    }

    /// <summary>Port of <c>FillLoRAParamTensorValues</c>: the start index 0, then the end index in every other
    /// element.</summary>
    public static void FillLoRAParamTensorValues(IReadOnlyList<int[]> loraInputDims, Span<int> parameters)
    {
        // Element 0 is the start index; at least one end index must follow.
        if (parameters.Length < 2) throw LiteRtLmException.Internal($"Check failed: params.size() >= 2 Unexpected size of {LoRAParamTensorName}");
        int end = ComputeLoRAParamTensorEnd(loraInputDims);
        parameters.Fill(end);
        parameters[0] = 0;
    }

    /// <summary>Port of <c>PopulateLoRAParamTensor</c>: fills <paramref name="paramBuffer"/> with the channel range of
    /// the LoRA inputs of <paramref name="signatureName"/>.</summary>
    public static void PopulateLoRAParamTensor(CompiledModel compiledModel, string signatureName, TensorBuffer paramBuffer)
    {
        var loraDims = new List<int[]>();
        foreach (string inputName in compiledModel.GetSignatureInputNames(signatureName))
        {
            if (!IsLoRAInputName(inputName)) continue;
            loraDims.Add(compiledModel.GetInputTensorType(signatureName, inputName).Layout.Dimensions.ToArray());
        }
        var bytes = paramBuffer.AsBytes()[..(int)paramBuffer.PackedSize];
        FillLoRAParamTensorValues(loraDims, MemoryMarshal.Cast<byte, int>(bytes));
    }

    /// <summary>Port of <c>InitLoRAParamTensorIfPresent</c>: <see cref="PopulateLoRAParamTensor"/> on the
    /// <c>lora_param_tensor</c> buffer of <paramref name="inputBuffers"/>, if it has one.</summary>
    public static void InitLoRAParamTensorIfPresent(CompiledModel compiledModel, string signatureName, IReadOnlyDictionary<string, TensorBuffer> inputBuffers)
    {
        if (!inputBuffers.TryGetValue(LoRAParamTensorName, out var paramBuffer)) return;
        PopulateLoRAParamTensor(compiledModel, signatureName, paramBuffer);
    }
}
