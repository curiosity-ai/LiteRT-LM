// Ports of runtime/util/lora_util_test.cc, runtime/util/lora_data_test.cc, runtime/components/lora_test.cc and
// runtime/components/lora_manager_test.cc.
using System.Runtime.InteropServices;
using System.Text;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using Xunit;
using MemoryMappedFile = LiteRT.LM.Util.MemoryMappedFile;

namespace LiteRT.LM.Tests;

/// <summary>A CPU compiled model of a test model file, disposed with its model.</summary>
internal sealed class TestCompiledModel : IDisposable
{
    public TestCompiledModel(string path)
    {
        Env = LiteRT.Environment.Create();
        Model = Model.CreateFromFile(path);
        Compiled = CompiledModel.Create(Env, Model, HardwareAccelerator.Cpu);
    }

    public LiteRT.Environment Env { get; }
    public Model Model { get; }
    public CompiledModel Compiled { get; }

    public void Dispose()
    {
        Compiled.Dispose();
        Model.Dispose();
    }
}

/// <summary>Port of lora_util_test.cc.</summary>
public sealed class LoraUtilTests
{
    private static string TempFile(string name, string contents)
    {
        string path = Path.Combine(Path.GetTempPath(), $"litert_lm_lora_util_{System.Environment.ProcessId}_{name}");
        File.WriteAllBytes(path, Encoding.Latin1.GetBytes(contents));
        return path;
    }

    private static unsafe void CheckContents(MemoryMappedFileWithAutoAlignment file, string expected)
    {
        Assert.Equal((ulong)expected.Length, file.Length);
        Assert.Equal(expected, Encoding.Latin1.GetString(new ReadOnlySpan<byte>(file.Data, (int)file.Length)));
    }

    [Fact]
    public void MemoryMappedFileWithAutoAlignment_SucceedsMapping()
    {
        string path = TempFile("file.txt", "foo bar");
        using var handle = ScopedFile.Open(path);
        using var file = MemoryMappedFileWithAutoAlignment.Create(handle);
        CheckContents(file, "foo bar");
    }

    [Fact]
    public void MemoryMappedFileWithAutoAlignment_SucceedsMappingLengthAndOffset()
    {
        int alignment = MemoryMappedFile.GetOffsetAlignment();
        Assert.True(alignment > 10);
        string contents = "BEGIN_" + new string('A', alignment - 10) + "ALIGN1_" + new string('B', alignment - 10) + "ALIGN2_" + "END";
        string path = TempFile("file2.txt", contents);
        using var scopedFile = ScopedFile.Open(path);
        ulong a = (ulong)alignment;
        // Case 1: offset = 0, size = 0 (whole file).
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile)) CheckContents(f, contents);
        // Case 2: offset = alignment, size = 0 (from offset to end).
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, a)) CheckContents(f, contents[alignment..]);
        // Case 3: offset = 0, size = 3.
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, 0, 3)) CheckContents(f, "BEG");
        // Case 4: offset = alignment - 2, size = 5.
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, a - 2, 5)) CheckContents(f, "IGN1_");
        // Case 5: offset = alignment + 1, size = 3 (unaligned offset).
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, a + 1, 3)) CheckContents(f, "1_B");
        // Case 6: offset = alignment - 1, size = 0 (unaligned offset to end).
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, a - 1)) CheckContents(f, contents[(alignment - 1)..]);
        // Case 7: offset = 1, size = 5 (unaligned offset).
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, 1, 5)) CheckContents(f, "EGIN_");
        // Case 8: offset = 2 * alignment - 10, size = 6.
        using (var f = MemoryMappedFileWithAutoAlignment.Create(scopedFile, 2 * a - 10, 6)) CheckContents(f, "BBBALI");
    }

    [Fact]
    public void MemoryMappedFileWithAutoAlignment_FailsMappingFromTheEndOfTheFileOrPastIt()
    {
        int alignment = MemoryMappedFile.GetOffsetAlignment();
        // The file ends 100 bytes after an aligned offset.
        ulong fileSize = (ulong)alignment + 100;
        string path = TempFile("past_end.txt", new string('A', (int)fileSize));
        using var scopedFile = ScopedFile.Open(path);
        // The end of the file, and an offset past it that is before the next aligned offset.
        foreach (ulong offset in new[] { fileSize, fileSize + 50 })
        {
            var e = Assert.Throws<LiteRtLmException>(() => MemoryMappedFileWithAutoAlignment.Create(scopedFile, offset));
            Assert.Contains("is not before the end", e.Message);
        }
        // The end of a file that ends at an aligned offset.
        string alignedPath = TempFile("aligned_end.txt", new string('A', alignment));
        using var alignedFile = ScopedFile.Open(alignedPath);
        Assert.Throws<LiteRtLmException>(() => MemoryMappedFileWithAutoAlignment.Create(alignedFile, (ulong)alignment));
    }

    [Fact]
    public void MemoryMappedFileWithAutoAlignment_FailsMappingASizeThatWrapsAround()
    {
        int alignment = MemoryMappedFile.GetOffsetAlignment();
        ulong fileSize = (ulong)alignment + 100;
        string path = TempFile("wrap_around.txt", new string('A', (int)fileSize));
        using var scopedFile = ScopedFile.Open(path);
        const ulong maxSize = ulong.MaxValue;
        // Rounded up to the alignment, the size wraps around to 0, which maps the whole file.
        var e = Assert.Throws<LiteRtLmException>(() => MemoryMappedFileWithAutoAlignment.Create(scopedFile, 0, maxSize));
        Assert.Contains("goes past the end", e.Message);
        // The end of the range wraps around to 40, which maps the first aligned block of the file.
        e = Assert.Throws<LiteRtLmException>(() => MemoryMappedFileWithAutoAlignment.Create(scopedFile, 50, maxSize - 9));
        Assert.Contains("goes past the end", e.Message);
        // The offset is past the end of the file, and the end of the range wraps around to the aligned offset below it,
        // which maps the last 100 bytes.
        e = Assert.Throws<LiteRtLmException>(() => MemoryMappedFileWithAutoAlignment.Create(scopedFile, fileSize + 50, maxSize - 149));
        Assert.Contains("is not before the end", e.Message);
    }

    [Fact]
    public void MemoryMappedFileWithAutoAlignment_FailsMappingNonExistentFile() =>
        Assert.Throws<LiteRtLmException>(() => ScopedFile.Open(Path.Combine(Path.GetTempPath(), "litert_lm_no_such_dir", "bad.txt")));

    [Fact]
    public void IsLoRAInputName_MatchesValidPattern1()
    {
        Assert.True(LoraUtil.IsLoRAInputName("query_w_prime_left_0"));
        Assert.True(LoraUtil.IsLoRAInputName("key_w_prime_right_34"));
        Assert.True(LoraUtil.IsLoRAInputName("value_w_prime_left_9"));
        Assert.True(LoraUtil.IsLoRAInputName("post_w_prime_right_123"));
    }

    [Fact]
    public void IsLoRAInputName_MatchesValidPattern2()
    {
        Assert.True(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_weight_0"));
        Assert.True(LoraUtil.IsLoRAInputName("lora_atten_k_b_prime_weight_34"));
        Assert.True(LoraUtil.IsLoRAInputName("lora_atten_v_a_prime_weight_9"));
        Assert.True(LoraUtil.IsLoRAInputName("lora_atten_o_b_prime_weight_123"));
    }

    [Fact]
    public void IsLoRAInputName_MatchesGpuPattern()
    {
        Assert.True(LoraUtil.IsLoRAInputName("transformer.layer_0.attn.q.w_prime_left"));
        Assert.True(LoraUtil.IsLoRAInputName("transformer.layer_10.attn.k.w_prime_right"));
        Assert.True(LoraUtil.IsLoRAInputName("transformer.layer_34.attn.attn_vec_einsum.w_prime_left"));
    }

    [Fact]
    public void IsLoRAInputName_RejectsIncorrectComponentCount()
    {
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_left"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_weight"));
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_left_0_extra"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_weight_0_extra"));
    }

    [Fact]
    public void IsLoRAInputName_RejectsInvalidPrefixOrKeywords()
    {
        Assert.False(LoraUtil.IsLoRAInputName("badprefix_w_prime_left_0"));
        Assert.False(LoraUtil.IsLoRAInputName("query_x_prime_left_0"));
        Assert.False(LoraUtil.IsLoRAInputName("query_w_bad_left_0"));
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_badside_0"));
        Assert.False(LoraUtil.IsLoRAInputName("bad_atten_q_a_prime_weight_0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_bad_q_a_prime_weight_0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_x_a_prime_weight_0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_x_prime_weight_0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_bad_weight_0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_bad_0"));
    }

    [Fact]
    public void IsLoRAInputName_RejectsNonNumericLayerNumber()
    {
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_left_ten"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_weight_one"));
        Assert.False(LoraUtil.IsLoRAInputName("key_w_prime_right_"));
        Assert.False(LoraUtil.IsLoRAInputName("key_w_prime_right_1a"));
    }

    [Fact]
    public void IsLoRAInputName_RejectsPartialOrIncompleteMatches()
    {
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_left_0_but_theres_more"));
        Assert.False(LoraUtil.IsLoRAInputName("not_the_start_query_w_prime_left_0"));
    }

    [Fact]
    public void IsLoRAInputName_MatchesAudioEncoderPattern()
    {
        // The audio encoder names its LoRA inputs without "_" before the layer.
        Assert.True(LoraUtil.IsLoRAInputName("query_w_prime_left0"));
        Assert.True(LoraUtil.IsLoRAInputName("key_w_prime_right11"));
        Assert.True(LoraUtil.IsLoRAInputName("value_w_prime_left5"));
        Assert.True(LoraUtil.IsLoRAInputName("post_w_prime_right23"));
        Assert.False(LoraUtil.IsLoRAInputName("query_w_prime_left__0"));
        Assert.False(LoraUtil.IsLoRAInputName("lora_atten_q_a_prime_weight0"));
    }

    [Fact]
    public void IsLoRAInputName_RejectsEmptyAndMalformedStrings()
    {
        Assert.False(LoraUtil.IsLoRAInputName(""));
        Assert.False(LoraUtil.IsLoRAInputName("____"));
        Assert.False(LoraUtil.IsLoRAInputName("just_a_string"));
    }

    [Fact]
    public void IsLoRABufferInputName_MatchesLoRAWeightInputs()
    {
        Assert.True(LoraUtil.IsLoRABufferInputName("query_w_prime_left_0"));
        Assert.True(LoraUtil.IsLoRABufferInputName("lora_atten_o_b_prime_weight_12"));
        Assert.True(LoraUtil.IsLoRABufferInputName("value_w_prime_right3"));
        Assert.True(LoraUtil.IsLoRABufferInputName("transformer.layer_0.attn.q.w_prime_left"));
    }

    [Fact]
    public void IsLoRABufferInputName_MatchesLoRAParamTensor() => Assert.True(LoraUtil.IsLoRABufferInputName("lora_param_tensor"));

    [Fact]
    public void IsLoRABufferInputName_RejectsOtherModelInputs()
    {
        Assert.False(LoraUtil.IsLoRABufferInputName("src_inputs"));
        Assert.False(LoraUtil.IsLoRABufferInputName("mask"));
        Assert.False(LoraUtil.IsLoRABufferInputName("prev_mask"));
        Assert.False(LoraUtil.IsLoRABufferInputName("lora_param_tensor_0"));
        Assert.False(LoraUtil.IsLoRABufferInputName(""));
    }

    [Fact]
    public void LoRAParamTensor_ComputesLargestNonRankExtentAcross2DAnd3DShapes()
    {
        // Rank 32 is the only shared dimension across {32, 4, 16} and {48, 32}; largest non-rank extent is
        // max(4 * 16, 48) = 64.
        int[][] loraDims = [[32, 4, 16], [48, 32]];
        Assert.Equal(64, LoraUtil.ComputeLoRAParamTensorEnd(loraDims));
        var parameters = new int[7];
        Array.Fill(parameters, -1);
        LoraUtil.FillLoRAParamTensorValues(loraDims, parameters);
        Assert.Equal([0, 64, 64, 64, 64, 64, 64], parameters);
    }

    [Fact]
    public void LoRAParamTensor_IgnoresSingletonBatchDimensionsWhenFindingRank()
    {
        // Rank must resolve to 32 rather than 1, giving max(1536, 8 * 256) = 2048.
        int[][] loraDims = [[1, 32, 1, 1536], [1, 8, 256, 32]];
        Assert.Equal(2048, LoraUtil.ComputeLoRAParamTensorEnd(loraDims));
    }

    [Fact]
    public void LoRAParamTensor_FailsOnInvalidInputs()
    {
        Assert.Throws<LiteRtLmException>(() => LoraUtil.ComputeLoRAParamTensorEnd([]));
        Assert.Throws<LiteRtLmException>(() => LoraUtil.ComputeLoRAParamTensorEnd([[32, 64], [16, 48]]));
        var tooShort = new int[1];
        Assert.Throws<LiteRtLmException>(() => LoraUtil.FillLoRAParamTensorValues([[32, 64]], tooShort));
    }

    [Fact]
    public void LoRAParamTensor_PopulatesBufferFromCompiledModelSignature()
    {
        using var m = new TestCompiledModel(TestData.Runtime("checksum_fake_lm_lora.tflite"));
        foreach (string signature in new[] { "prefill_8", "decode" })
        {
            using var paramBuffer = m.Compiled.CreateInputBuffer(signature, LoraUtil.LoRAParamTensorName);
            LoraUtil.PopulateLoRAParamTensor(m.Compiled, signature, paramBuffer);
            Assert.Equal([0, 64, 64, 64, 64, 64, 64], paramBuffer.AsSpan<int>()[..7].ToArray());
        }
    }

    [Fact]
    public void LoRAParamTensor_InitLoRAParamTensorIfPresentHandlesPresentAndAbsent()
    {
        using var m = new TestCompiledModel(TestData.Runtime("checksum_fake_lm_lora.tflite"));
        var buffersMap = new Dictionary<string, TensorBuffer>();
        // No-op when lora_param_tensor is absent from the map.
        LoraUtil.InitLoRAParamTensorIfPresent(m.Compiled, "decode", buffersMap);
        Assert.Empty(buffersMap);
        // Populates lora_param_tensor in place when present in the map.
        using var paramBuffer = m.Compiled.CreateInputBuffer("decode", LoraUtil.LoRAParamTensorName);
        paramBuffer.Clear();
        buffersMap[LoraUtil.LoRAParamTensorName] = paramBuffer;
        LoraUtil.InitLoRAParamTensorIfPresent(m.Compiled, "decode", buffersMap);
        Assert.Equal([0, 64, 64, 64, 64, 64, 64], buffersMap[LoraUtil.LoRAParamTensorName].AsSpan<int>()[..7].ToArray());
    }
}

/// <summary>Port of lora_data_test.cc (LoraDataTests/LoraDataTest, parameterized by the load type).</summary>
public sealed class LoraDataTests
{
    public enum LoraLoadType { FilePath, ScopedFile, Buffer }

    private static string LoraFilePath => TestData.Runtime("test_gpu_lora_rank32_f16_all_ones.tflite");

    /// <summary>The LoRA data of the load type, with what it needs kept alive.</summary>
    private sealed class Loaded : IDisposable
    {
        public required LoraData Lora;
        public IDisposable[] KeepAlive = [];

        public void Dispose()
        {
            Lora.Dispose();
            foreach (var d in KeepAlive) d.Dispose();
        }
    }

    private static unsafe Loaded CreateLoraData(LoraLoadType loadType)
    {
        switch (loadType)
        {
            case LoraLoadType.FilePath:
                return new Loaded { Lora = LoraData.CreateFromFilePath(LoraFilePath) };
            case LoraLoadType.ScopedFile:
            {
                var scopedFile = ModelAssets.Create(LoraFilePath).GetOrCreateScopedFile();
                return new Loaded { Lora = LoraData.CreateFromScopedFile(scopedFile), KeepAlive = [scopedFile] };
            }
            default:
            {
                var scopedFile = ModelAssets.Create(LoraFilePath).GetOrCreateScopedFile();
                var mappedFile = MemoryMappedFile.Create(scopedFile, 0, 0);
                var buffer = new BufferRef(mappedFile.Data, mappedFile.Length);
                return new Loaded { Lora = LoraData.CreateFromBuffer(buffer), KeepAlive = [mappedFile, scopedFile] };
            }
        }
    }

    public static TheoryData<LoraLoadType> LoadTypes => [LoraLoadType.FilePath, LoraLoadType.ScopedFile, LoraLoadType.Buffer];

    [Theory, MemberData(nameof(LoadTypes))]
    public void CanCreateLoraData(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        Assert.NotNull(loaded.Lora);
    }

    [Theory, MemberData(nameof(LoadTypes))]
    public void GetLoraRankWorksAsExpected(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        Assert.Equal(32, loaded.Lora.GetLoRARank());
    }

    [Theory, MemberData(nameof(LoadTypes))]
    public void ReadTensorDataWorksAsExpected(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        foreach (int i in new[] { 0, 5, 10, 15, 20 })
        {
            string tensorName = $"transformer.layer_{i}.attn.q.w_prime_left";
            using var tensor = loaded.Lora.ReadTensor(tensorName);
            Assert.Equal(32 * 2048 * 2, tensor.Size);
            // 1.0f in float16 is 0x3C00.
            var actual = MemoryMarshal.Cast<byte, ushort>(tensor.Span);
            Assert.Equal(32 * 2048, actual.Length);
            foreach (ushort v in actual) Assert.Equal((ushort)0x3C00, v);
        }
    }

    [Theory, MemberData(nameof(LoadTypes))]
    public void ReadTensorDataFailsForUnknownTensor(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        var e = Assert.Throws<LiteRtLmException>(() => loaded.Lora.ReadTensor("unknown_tensor"));
        Assert.Equal(StatusCode.NotFound, e.Code);
    }

    [Theory, MemberData(nameof(LoadTypes))]
    public void HasTensorWorksAsExpected(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        foreach (int i in new[] { 0, 5, 10, 15, 20 }) Assert.True(loaded.Lora.HasTensor($"transformer.layer_{i}.attn.q.w_prime_left"));
        Assert.False(loaded.Lora.HasTensor("unknown_tensor"));
    }

    [Theory, MemberData(nameof(LoadTypes))]
    public void GetAllTensorNamesWorksAsExpected(LoraLoadType loadType)
    {
        using var loaded = CreateLoraData(loadType);
        var tensorNames = loaded.Lora.GetAllTensorNames();
        foreach (int i in new[] { 0, 5, 10, 15, 20 }) Assert.Contains($"transformer.layer_{i}.attn.q.w_prime_left", tensorNames);
    }
}

/// <summary>Port of lora_test.cc.</summary>
public sealed class LoraTests : IDisposable
{
    private static string LoraFilePath => TestData.Runtime("test_lora_rank32_f16_all_ones.tflite");
    private static string ModelFilePath => TestData.Runtime("litert_dummy_lora32_f16_model.tflite");
    private static string LoRAParamModelFilePath => TestData.Runtime("litert_dummy_lora_param_tensor_model.tflite");
    private const ushort Fp16One = 0x3C00;

    private readonly TestCompiledModel _model = new(ModelFilePath);
    private readonly LoraData _loraData = LoraData.CreateFromFilePath(LoraFilePath);
    private bool _loraDataMoved;

    public void Dispose()
    {
        if (!_loraDataMoved) _loraData.Dispose();
        _model.Dispose();
    }

    /// <summary>std::move(lora_data_): LoRA::Create takes the data.</summary>
    private LoraData MoveLoraData()
    {
        _loraDataMoved = true;
        return _loraData;
    }

    /// <summary>Wraps a LoraData and adds a prefix to all of its tensor names, to simulate a LoRA converted with tensor
    /// names that don't match the model's inputs.</summary>
    private sealed class RenamedLoraData(LoraData loraData) : LoraData
    {
        private const string Prefix = "renamed_";

        public override int GetLoRARank() => loraData.GetLoRARank();

        public override BufferRef ReadTensor(string name) =>
            name.StartsWith(Prefix, StringComparison.Ordinal) ? loraData.ReadTensor(name[Prefix.Length..])
                : throw LiteRtLmException.NotFound($"No tensor: {name}");

        public override bool HasTensor(string name) => name.StartsWith(Prefix, StringComparison.Ordinal) && loraData.HasTensor(name[Prefix.Length..]);

        public override List<string> GetAllTensorNames() => [.. loraData.GetAllTensorNames().Select(n => Prefix + n)];

        public override void Dispose()
        {
            loraData.Dispose();
            base.Dispose();
        }
    }

    /// <summary>Wraps a LoraData and only exposes the tensors in <paramref name="names"/>, to simulate a LoRA that
    /// covers only some of the model's LoRA inputs.</summary>
    private sealed class SubsetLoraData(LoraData loraData, SortedSet<string> names) : LoraData
    {
        public override int GetLoRARank() => loraData.GetLoRARank();

        public override BufferRef ReadTensor(string name) =>
            HasTensor(name) ? loraData.ReadTensor(name) : throw LiteRtLmException.NotFound($"No tensor: {name}");

        public override bool HasTensor(string name) => names.Contains(name) && loraData.HasTensor(name);

        public override List<string> GetAllTensorNames() => [.. names];

        public override void Dispose()
        {
            loraData.Dispose();
            base.Dispose();
        }
    }

    /// <summary>A rank 32 LoraData whose tensors are all zeros, with the given names and sizes in bytes.</summary>
    private sealed class ZerosLoraData(SortedDictionary<string, long> sizes) : LoraData
    {
        public override int GetLoRARank() => 32;

        public override BufferRef ReadTensor(string name) =>
            sizes.TryGetValue(name, out long size) ? new OwningBufferRef(new byte[size]) : throw LiteRtLmException.NotFound($"No tensor: {name}");

        public override bool HasTensor(string name) => sizes.ContainsKey(name);

        public override List<string> GetAllTensorNames() => [.. sizes.Keys];
    }

    /// <summary>A LoraData matching the LoRA inputs of the lora_param_tensor test model, so that LoRA::Create accepts it.</summary>
    private static LoraData CreateLoRAParamModelLoraData(CompiledModel compiledModel)
    {
        var sizes = new SortedDictionary<string, long>(StringComparer.Ordinal);
        foreach (string name in new[] { "key_w_prime_left_99", "query_w_prime_right_99" })
        {
            using var buffer = compiledModel.CreateInputBuffer("serving_default", name);
            sizes[name] = buffer.PackedSize;
        }
        return new ZerosLoraData(sizes);
    }

    private static void AssertAll(TensorBuffer buffer, ushort expected)
    {
        Assert.True(buffer.PackedSize > 0);
        foreach (ushort v in buffer.AsSpan<ushort>()[..(int)(buffer.PackedSize / 2)]) Assert.Equal(expected, v);
    }

    [Fact]
    public void CreateLoRASuccess()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
    }

    [Fact]
    public void GetLoRABufferSuccess()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        using var buffer = lora.GetLoRABuffer("query_w_prime_left_20");
        AssertAll(buffer, Fp16One);
    }

    [Fact]
    public void GetLoRABufferReturnsZerosForNoData()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        // Test lora doesn't have k/v for layer > 20.
        using var buffer = lora.GetLoRABuffer("value_w_prime_left_20");
        Assert.True(buffer.PackedSize > 0);
        foreach (byte b in buffer.AsBytes()[..(int)buffer.PackedSize]) Assert.Equal(0, b);
    }

    [Fact]
    public void GetLoRABufferReturnsErrorForUnknownTensor()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => lora.GetLoRABuffer("unknown_tensor")).Code);
    }

    [Fact]
    public void GetLoRABuffersSuccess()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        var buffers = lora.GetLoRABuffers();
        // There are 280 LoRA tensors in the model.
        Assert.Equal(280, buffers.Count);
        Assert.Contains("query_w_prime_left_10", buffers.Keys);
        Assert.Contains("value_w_prime_right_15", buffers.Keys);
        Assert.Contains("key_w_prime_left_0", buffers.Keys);
        Assert.Contains("post_w_prime_right_30", buffers.Keys);
        foreach (var b in buffers.Values) b.Dispose();
    }

    [Fact]
    public void NoLoRAParamTensorForModelWithoutIt()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => lora.GetLoRABuffer("lora_param_tensor")).Code);
    }

    [Fact]
    public void FillsLoRAParamTensor()
    {
        // Model inputs: key_w_prime_left_99 [32, 4, 16], query_w_prime_right_99 [48, 32] and lora_param_tensor [1, 1, 1, 7].
        using var m = new TestCompiledModel(LoRAParamModelFilePath);
        using var lora = LoRA.Create(CreateLoRAParamModelLoraData(m.Compiled), m.Compiled, "serving_default");
        using var buffer = lora.GetLoRABuffer("lora_param_tensor");
        // Element 0 is the start index. The others are the largest non-rank extent over LoRA inputs. The rank is 32, the
        // only dimension both inputs have (not the smallest dimension 4): max(4 * 16, 48) = 64.
        Assert.Equal([0, 64, 64, 64, 64, 64, 64], buffer.AsSpan<int>()[..7].ToArray());
    }

    [Fact]
    public void GetLoRABuffersForOtherSignatureSuccess()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        var prefillBuffers = lora.GetLoRABuffers("prefill");
        Assert.Equal(280, prefillBuffers.Count);
        AssertAll(prefillBuffers["query_w_prime_left_20"], Fp16One);
        foreach (var b in prefillBuffers.Values) b.Dispose();
    }

    [Fact]
    public void GetLoRABuffersReusesBuffersWhenTypesMatch()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        var decodeBuffers = lora.GetLoRABuffers("decode");
        var prefillBuffers = lora.GetLoRABuffers("prefill");
        Assert.Equal(decodeBuffers.Count, prefillBuffers.Count);
        // On CPU both signatures accept host memory, so no extra buffers are created and both signatures share the same
        // underlying buffers.
        foreach (var (name, decodeBuffer) in decodeBuffers)
        {
            Assert.True(prefillBuffers.TryGetValue(name, out var prefillBuffer), name);
            Assert.Same(decodeBuffer.Get(), prefillBuffer!.Get());
        }
        foreach (var b in decodeBuffers.Values.Concat(prefillBuffers.Values)) b.Dispose();
    }

    [Fact]
    public void GetLoRABuffersDefaultsToCreationSignature()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        var defaultBuffers = lora.GetLoRABuffers();
        var decodeBuffers = lora.GetLoRABuffers("decode");
        Assert.Equal(defaultBuffers.Count, decodeBuffers.Count);
        foreach (var (name, buffer) in defaultBuffers)
        {
            Assert.True(decodeBuffers.TryGetValue(name, out var decodeBuffer), name);
            Assert.Same(decodeBuffer!.Get(), buffer.Get());
        }
        foreach (var b in defaultBuffers.Values.Concat(decodeBuffers.Values)) b.Dispose();
    }

    [Fact]
    public void GetLoRABuffersIncludesLoRAParamTensor()
    {
        // The model only has the "serving_default" signature.
        using var m = new TestCompiledModel(LoRAParamModelFilePath);
        using var lora = LoRA.Create(CreateLoRAParamModelLoraData(m.Compiled), m.Compiled, "serving_default");
        var buffers = lora.GetLoRABuffers("serving_default");
        Assert.Equal(3, buffers.Count);
        // Same values as in FillsLoRAParamTensor: start 0, then max(4 * 16, 48).
        Assert.Equal([0, 64, 64, 64, 64, 64, 64], buffers["lora_param_tensor"].AsSpan<int>()[..7].ToArray());
        foreach (var b in buffers.Values) b.Dispose();
    }

    [Fact]
    public void GetLoRABuffersReturnsErrorForUnknownSignature()
    {
        using var lora = LoRA.Create(MoveLoraData(), _model.Compiled, "decode");
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => lora.GetLoRABuffers("unknown_signature")).Code);
    }

    [Fact]
    public void CreateLoRAFailsWhenNoTensorMatchesModelInputs()
    {
        var e = Assert.Throws<LiteRtLmException>(() => LoRA.Create(new RenamedLoraData(MoveLoraData()), _model.Compiled, "decode"));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("None of the 280 LoRA inputs", e.Message);
    }

    [Fact]
    public void CreateLoRAZeroFillsInputsMissingFromPartialLoRA()
    {
        // Only one of the 280 LoRA inputs has a tensor in the LoRA data.
        using var lora = LoRA.Create(new SubsetLoraData(MoveLoraData(), new SortedSet<string>(StringComparer.Ordinal) { "query_w_prime_left_20" }),
            _model.Compiled, "decode");
        using var matched = lora.GetLoRABuffer("query_w_prime_left_20");
        AssertAll(matched, Fp16One);
        using var missing = lora.GetLoRABuffer("query_w_prime_left_10");
        Assert.True(missing.PackedSize > 0);
        foreach (byte b in missing.AsBytes()[..(int)missing.PackedSize]) Assert.Equal(0, b);
    }
}

/// <summary>Port of lora_manager_test.cc.</summary>
public sealed class LoraManagerTests : IDisposable
{
    // LoRA inputs of the test model: {query,key,value,post}_w_prime_{left,right} for each of its 35 layers.
    private const int NumModelLoRAInputs = 8 * 35;
    private static string LoraOnesFilePath => TestData.Runtime("test_lora_rank32_f16_all_ones.tflite");
    private static string LoraTwosFilePath => TestData.Runtime("test_lora_rank32_f16_all_twos.tflite");
    private const ushort Fp16One = 0x3C00, Fp16Two = 0x4000;

    private readonly TestCompiledModel _model = new(TestData.Runtime("litert_dummy_lora32_f16_model.tflite"));
    private readonly LoraManager _loraManager;

    public LoraManagerTests() => _loraManager = LoraManager.Create(_model.Compiled, "decode");

    public void Dispose()
    {
        _loraManager.Dispose();
        _model.Dispose();
    }

    private static ushort First(Dictionary<string, TensorBuffer> buffers, string name)
    {
        Assert.True(buffers.TryGetValue(name, out var buffer));
        ushort v = buffer!.AsSpan<ushort>()[0];
        foreach (var b in buffers.Values) b.Dispose();
        return v;
    }

    [Fact]
    public void LoadLoRASuccess() => _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));

    [Fact]
    public void UseLoRASuccess()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        _loraManager.UseLoRA(0);
    }

    [Fact]
    public void UseLoRAUnknownIdFails() =>
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => _loraManager.UseLoRA(1)).Code);

    [Fact]
    public void GetCurrentLoRAIdSuccess()
    {
        Assert.Null(_loraManager.GetCurrentLoRAId());
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        Assert.Null(_loraManager.GetCurrentLoRAId());
        _loraManager.UseLoRA(0);
        Assert.Equal(0u, _loraManager.GetCurrentLoRAId());
        _loraManager.UseLoRA(null);
        Assert.Null(_loraManager.GetCurrentLoRAId());
    }

    [Fact]
    public void GetLoRABuffersFailsBeforeUse()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        Assert.Equal(StatusCode.FailedPrecondition, Assert.Throws<LiteRtLmException>(() => _loraManager.GetLoRABuffers()).Code);
    }

    [Fact]
    public void GetLoRABuffersSuccess()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        _loraManager.UseLoRA(0);
        var buffers = _loraManager.GetLoRABuffers();
        Assert.Equal(NumModelLoRAInputs, buffers.Count);
        var buffer = buffers["query_w_prime_left_10"];
        Assert.True(buffer.PackedSize > 0);
        foreach (ushort v in buffer.AsSpan<ushort>()[..(int)(buffer.PackedSize / 2)]) Assert.Equal(Fp16One, v);
        foreach (var b in buffers.Values) b.Dispose();
    }

    [Fact]
    public void GetLoRABuffersForSignatureSuccess()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        _loraManager.UseLoRA(0);
        var buffers = _loraManager.GetLoRABuffers("prefill");
        Assert.Equal(NumModelLoRAInputs, buffers.Count);
        foreach (var b in buffers.Values) b.Dispose();
        Assert.Equal(StatusCode.NotFound, Assert.Throws<LiteRtLmException>(() => _loraManager.GetLoRABuffers("unknown_signature")).Code);
    }

    [Fact]
    public void GetLoRABuffersForSignatureFailsBeforeUse() =>
        Assert.Equal(StatusCode.FailedPrecondition, Assert.Throws<LiteRtLmException>(() => _loraManager.GetLoRABuffers("prefill")).Code);

    [Fact]
    public void LoadMultipleLoRAsSuccess()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        _loraManager.LoadLoRA(1, ModelAssets.Create(LoraTwosFilePath));
    }

    [Fact]
    public void SwitchBetweenLoRAs()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        _loraManager.LoadLoRA(1, ModelAssets.Create(LoraTwosFilePath));
        // Use LoRA 0 (all ones).
        _loraManager.UseLoRA(0);
        Assert.Equal(Fp16One, First(_loraManager.GetLoRABuffers(), "query_w_prime_left_10"));
        // Use LoRA 1 (all twos).
        _loraManager.UseLoRA(1);
        Assert.Equal(Fp16Two, First(_loraManager.GetLoRABuffers(), "query_w_prime_left_10"));
        // Switch back to LoRA 0.
        _loraManager.UseLoRA(0);
        Assert.Equal(Fp16One, First(_loraManager.GetLoRABuffers(), "query_w_prime_left_10"));
    }

    /// <summary>Port addition: loading an id twice is AlreadyExists (LoraManager::LoadLoRA).</summary>
    [Fact]
    public void LoadLoRATwiceFails()
    {
        _loraManager.LoadLoRA(0, ModelAssets.Create(LoraOnesFilePath));
        Assert.Equal(StatusCode.AlreadyExists, Assert.Throws<LiteRtLmException>(() => _loraManager.LoadLoRA(0, ModelAssets.Create(LoraTwosFilePath))).Code);
    }
}
