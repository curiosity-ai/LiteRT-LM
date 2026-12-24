// Port of runtime/util/lora_data.{h,cc}: the LoRA weights of a LoRA .tflite file (a flatbuffer whose tensors name the
// LoRA inputs of the model and whose buffers, usually stored after the flatbuffer, hold their weights), read from a
// file (memory-mapped, each tensor mapped on demand) or from a caller-owned buffer.
using LiteRT.Runtime;
using LiteRT.Schema.FlatBuffers;

namespace LiteRT.LM.Util;

/// <summary>Port of <c>LoraData</c>.</summary>
public abstract class LoraData : IDisposable
{
    /// <summary>Port of <c>LoraData::CreateFromFilePath</c>.</summary>
    public static LoraData CreateFromFilePath(string filePath) => CreateFromScopedFile(ScopedFile.Open(filePath), ownsFile: true);

    /// <summary>Port of <c>LoraData::CreateFromScopedFile</c>. Port note: upstream shares the file (shared_ptr); here the
    /// caller keeps <paramref name="file"/> open while the LoRA data is used, unless <paramref name="ownsFile"/>.</summary>
    public static unsafe LoraData CreateFromScopedFile(ScopedFile file, bool ownsFile = false)
    {
        string key = $"FileLoraData_{Interlocked.Increment(ref s_nextKey) - 1}";
        MemoryMappedFileWithAutoAlignment? mappedFile = null;
        try
        {
            mappedFile = MemoryMappedFileWithAutoAlignment.Create(file, offset: 0, size: 0, key);
            var model = CreateFlatBufferModelFromBuffer(mappedFile.Data, mappedFile.Length);
            return new FileLoraData(file, ownsFile, mappedFile, model, key);
        }
        catch
        {
            mappedFile?.Dispose();
            if (ownsFile) file.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>LoraData::CreateFromBuffer</c>: the caller keeps the bytes of <paramref name="buffer"/> alive.</summary>
    public static unsafe LoraData CreateFromBuffer(BufferRef buffer) =>
        new BufferLoraData(buffer, CreateFlatBufferModelFromBuffer(buffer.Data, (ulong)buffer.Size));

    private static int s_nextKey;

    /// <summary>Port of <c>GetLoRARank</c>.</summary>
    public abstract int GetLoRARank();

    /// <summary>Port of <c>ReadTensor</c>: the data of the tensor named <paramref name="name"/> (the caller disposes it).</summary>
    public abstract BufferRef ReadTensor(string name);

    /// <summary>Port of <c>HasTensor</c>.</summary>
    public abstract bool HasTensor(string name);

    /// <summary>Port of <c>GetAllTensorNames</c>.</summary>
    public abstract List<string> GetAllTensorNames();

    public virtual void Dispose() => GC.SuppressFinalize(this);

    private static unsafe FlatBufferModel CreateFlatBufferModelFromBuffer(byte* bufferAddr, ulong bufferSize)
    {
        // tflite::ModelBufferHasIdentifier.
        bool obfuscated = bufferSize < 8 || !FlatBufferRoot.HasIdentifier(new ReadOnlySpan<byte>(bufferAddr, 8), "TFL3"u8);
        if (obfuscated) throw LiteRtLmException.Unimplemented("Input is not valid flatbuffer model. Deobfuscation is not supported yet.");
        try
        {
            return FlatBufferModel.VerifyAndBuildFromBuffer(bufferAddr, checked((long)bufferSize));
        }
        catch (Exception e) when (e is InvalidDataException or OverflowException)
        {
            throw LiteRtLmException.Internal("Check failed: model Error building tflite model.");
        }
    }

    /// <summary>Port of <c>FlatBufferLoraData</c>: LoRA data based on a FlatBufferModel.</summary>
    private abstract class FlatBufferLoraData : LoraData
    {
        private const string LoRARank = "lora_rank";

        protected abstract FlatBufferModel GetFlatBufferModel();

        /// <summary>Reads the data stored at the given offset and size.</summary>
        protected abstract BufferRef ReadData(ulong offset, ulong size);

        public override int GetLoRARank()
        {
            var metadata = GetMetadata(LoRARank) ?? throw LiteRtLmException.NotFound("No LoRA metadata found.");
            return (int)metadata.Buffer;
        }

        public override BufferRef ReadTensor(string name)
        {
            var buffer = GetBuffer(name) ?? throw LiteRtLmException.NotFound($"No buffer found for tensor: {name}");
            return ReadData(buffer.Offset, buffer.Size);
        }

        public override bool HasTensor(string name) => GetBuffer(name) is not null;

        public override List<string> GetAllTensorNames()
        {
            var tensorNames = new List<string>();
            var subgraphs = GetFlatBufferModel().Model.Subgraphs;
            for (int s = 0; s < subgraphs.Length; s++)
            {
                var tensors = subgraphs[s].Tensors;
                for (int t = 0; t < tensors.Length; t++) tensorNames.Add(tensors[t].Name ?? "");
            }
            return tensorNames;
        }

        private global::LiteRT.Schema.Tflite.Metadata? GetMetadata(string name)
        {
            var metadata = GetFlatBufferModel().Model.Metadata;
            for (int i = 0; i < metadata.Length; i++)
                if (metadata[i].Name == name) return metadata[i];
            return null;
        }

        private global::LiteRT.Schema.Tflite.Buffer? GetBuffer(string name)
        {
            var model = GetFlatBufferModel().Model;
            var buffers = model.Buffers;
            var subgraphs = model.Subgraphs;
            for (int s = 0; s < subgraphs.Length; s++)
            {
                var tensors = subgraphs[s].Tensors;
                for (int t = 0; t < tensors.Length; t++)
                {
                    var tensor = tensors[t];
                    if (tensor.Name != name) continue;
                    if (tensor.Buffer >= buffers.Length) continue;
                    return buffers[(int)tensor.Buffer];
                }
            }
            return null;
        }
    }

    /// <summary>Port of <c>FileLoraData</c>: FlatBufferModel-based LoRA data backed by a file.</summary>
    private sealed class FileLoraData(ScopedFile file, bool ownsFile, MemoryMappedFileWithAutoAlignment region, FlatBufferModel model, string key)
        : FlatBufferLoraData
    {
        protected override FlatBufferModel GetFlatBufferModel() => model;

        protected override BufferRef ReadData(ulong offset, ulong size) =>
            new MmapBufferRef(MemoryMappedFileWithAutoAlignment.Create(file, offset, size, key));

        public override void Dispose()
        {
            model.Dispose();
            region.Dispose();
            if (ownsFile) file.Dispose();
            base.Dispose();
        }
    }

    /// <summary>Port of <c>BufferLoraData</c>: FlatBufferModel-based LoRA data backed by a BufferRef.</summary>
    private sealed unsafe class BufferLoraData(BufferRef data, FlatBufferModel model) : FlatBufferLoraData
    {
        protected override FlatBufferModel GetFlatBufferModel() => model;

        protected override BufferRef ReadData(ulong offset, ulong size) =>
            new(data.Data, endOffset: checked((long)(offset + size)), startOffset: checked((long)offset));

        public override void Dispose()
        {
            model.Dispose();
            base.Dispose();
        }
    }
}
