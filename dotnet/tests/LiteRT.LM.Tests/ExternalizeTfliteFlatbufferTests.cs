// Port of python/litert_lm_builder/externalize_tflite_flatbuffer_test.py.
// Port notes: the models are built with the FlatBuffers C# object API (Generated/TfliteSchema.g.cs) in place of the
// Python one, and read back with ExternalizeTfliteFlatbuffer.LoadModel (absent vectors are null, like Python's None).
// mock.patch of _MAX_INLINE_BUFFER_BYTES sets the internal MaxInlineBufferBytes.
// test_materialized_buffers_pack_like_generated_code and test_materializes_appended_buffers_without_numpy check
// Python's numpy / memoryview payload paths, which have no C# counterpart (the port has one path).
using System.Security.Cryptography;
using Google.FlatBuffers;
using LiteRT.LM.Builder;
using tflite;
using Xunit;

namespace LiteRT.LM.Tests;

[Collection(nameof(ExternalizeTfliteFlatbufferTests))]
[CollectionDefinition(nameof(ExternalizeTfliteFlatbufferTests), DisableParallelization = true)]
public sealed class ExternalizeTfliteFlatbufferTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("externalize_test_").FullName;

    public void Dispose()
    {
        ExternalizeTfliteFlatbuffer.MaxInlineBufferBytes = 1L << 30;
        Directory.Delete(_root, recursive: true);
    }

    private string NewDir()
    {
        string dir = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static TensorT Float32Tensor(int[] shape, uint bufferIndex) =>
        new() { Shape = [.. shape], Type = TensorType.FLOAT32, Buffer = bufferIndex };

    private static OperatorCodeT Code(BuiltinOperator op, string? customCode = null) =>
        new() { BuiltinCode = op, DeprecatedBuiltinCode = (sbyte)Math.Min((int)op, 127), CustomCode = customCode };

    private static byte[] Pack(ModelT model)
    {
        var builder = new FlatBufferBuilder(1024);
        builder.Finish(tflite.Model.Pack(builder, model).Value, "TFL3");
        return builder.SizedByteArray();
    }

    private static ModelT Load(string path) => ExternalizeTfliteFlatbuffer.LoadModel(File.ReadAllBytes(path));

    private static ExternalizeTfliteFlatbuffer.WeightDigest Digest(byte[] data) => new(data.Length, Convert.ToHexString(SHA256.HashData(data)));

    private static byte[] Repeat(byte[] pattern, int count) => [.. Enumerable.Repeat(pattern, count).SelectMany(b => b)];

    private static byte[] Range(int n) => [.. Enumerable.Range(0, n).Select(i => (byte)i)];

    [Theory]
    [InlineData(new[] { 1 })]
    [InlineData(new[] { 2 })]
    [InlineData(new[] { 128 })]
    [InlineData(new[] { 1, 128 })]
    [InlineData(new[] { 128, 1 })]
    public void DepthwiseWeightsRequireUnitDepthMultiplier(int[] multipliers)
    {
        byte[] weightData = Repeat([0x00, 0x00, 0x80, 0x3f], 3 * 3 * 128);
        byte[] biasData = new byte[128 * 4];
        string root = NewDir();
        var model = new ModelT { Version = 3, OperatorCodes = [Code(BuiltinOperator.DEPTHWISE_CONV_2D)] };
        model.Buffers = [new BufferT(), new BufferT { Data = [.. weightData] }, new BufferT { Data = [.. biasData] }];
        var subgraph = new SubGraphT { Tensors = [Float32Tensor([1, 3, 3, 128], 1), Float32Tensor([128], 2)], Inputs = [], Outputs = [], Operators = [] };
        foreach (int multiplier in multipliers)
        {
            int inputIndex = subgraph.Tensors.Count;
            subgraph.Tensors.AddRange([Float32Tensor([1, 3, 3, 128 / multiplier], 0), Float32Tensor([1, 1, 1, 128], 0)]);
            subgraph.Inputs.Add(inputIndex);
            subgraph.Outputs.Add(inputIndex + 1);
            subgraph.Operators.Add(new OperatorT
            {
                OpcodeIndex = 0, Inputs = [inputIndex, 0, 1], Outputs = [inputIndex + 1],
                BuiltinOptions = BuiltinOptionsUnion.FromDepthwiseConv2DOptions(new DepthwiseConv2DOptionsT
                {
                    DepthMultiplier = multiplier, Padding = Padding.VALID, StrideH = 1, StrideW = 1, DilationHFactor = 1, DilationWFactor = 1,
                }),
            });
        }
        model.Subgraphs = [subgraph];
        string inputModel = Path.Combine(root, "input.tflite");
        File.WriteAllBytes(inputModel, Pack(model));

        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 256);
        var processed = Load(Path.Combine(outputDir, "model.tflite"));
        var weight = processed.Subgraphs[0].Tensors[0];
        if (multipliers.All(m => m == 1))
        {
            Assert.NotEqual(0u, weight.ExternalBuffer);
            Assert.Equal(0u, weight.Buffer);
            Assert.Equal(weightData, File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
        }
        else
        {
            Assert.Equal(0u, weight.ExternalBuffer);
            Assert.Equal(weightData, processed.Buffers[(int)weight.Buffer].Data!.ToArray());
            Assert.True(processed.ExternalBuffers is null or { Count: 0 });
            Assert.Empty(File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
        }
        Assert.Equal(biasData, processed.Buffers[2].Data!.ToArray());
    }

    [Fact]
    public void PreservesExistingWeightBlob()
    {
        string root = NewDir();
        string inputModel = Path.Combine(root, "input.tflite");
        string existingWeights = Path.Combine(root, "existing_weights");
        File.WriteAllBytes(existingWeights, "existing external weights"u8.ToArray());
        File.WriteAllBytes(inputModel, Pack(new ModelT { Version = 3, OperatorCodes = [], Subgraphs = [], Buffers = [] }));

        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 256, existingWeights);

        Assert.Equal(File.ReadAllBytes(inputModel), File.ReadAllBytes(Path.Combine(outputDir, "model.tflite")));
        Assert.Equal(File.ReadAllBytes(existingWeights), File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
    }

    // _write_appended_buffer_model: a FullyConnected model whose buffers use appended data.
    private static (string Model, byte[] Weight, byte[] Bias) WriteAppendedBufferModel(string root, bool emptyBuffer = false)
    {
        string inputModel = Path.Combine(root, "input.tflite");
        byte[] weightData = Range(64);
        byte[] biasData = "bias data bytes!"u8.ToArray();
        var model = new ModelT { Version = 3, OperatorCodes = [Code(BuiltinOperator.FULLY_CONNECTED)] };
        var subgraph = new SubGraphT
        {
            Tensors = [Float32Tensor([1, 4], 0), Float32Tensor([4, 4], 1), Float32Tensor([4], 2), Float32Tensor([1, 4], 0)],
            Inputs = [0], Outputs = [3], Operators = [new OperatorT { OpcodeIndex = 0, Inputs = [0, 1, 2], Outputs = [3] }],
        };
        model.Subgraphs = [subgraph];
        model.Buffers = [new BufferT(), new BufferT { Offset = 1, Size = (ulong)weightData.Length }, new BufferT { Offset = 1, Size = (ulong)biasData.Length }];
        if (emptyBuffer)
        {
            subgraph.Tensors.Add(Float32Tensor([0], 3));
            model.Buffers.Add(new BufferT { Offset = 1, Size = 0 });
        }
        byte[] placeholder = Pack(model);
        int weightOffset = (placeholder.Length + 15) / 16 * 16;
        int biasOffset = (weightOffset + weightData.Length + 15) / 16 * 16;
        model.Buffers[1].Offset = (ulong)weightOffset;
        model.Buffers[2].Offset = (ulong)biasOffset;
        if (emptyBuffer) model.Buffers[3].Offset = (ulong)(biasOffset + biasData.Length);
        byte[] packed = Pack(model);
        Assert.Equal(placeholder.Length, packed.Length);
        var input = new List<byte>(packed);
        input.AddRange(new byte[weightOffset - input.Count]);
        input.AddRange(weightData);
        input.AddRange(new byte[biasOffset - input.Count]);
        input.AddRange(biasData);
        File.WriteAllBytes(inputModel, [.. input]);
        return (inputModel, weightData, biasData);
    }

    [Fact]
    public void ExternalizesAppendedTfliteBuffersWithoutLosingBias()
    {
        string root = NewDir();
        var (inputModel, weightData, biasData) = WriteAppendedBufferModel(root);
        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 4);

        Assert.Equal(weightData, File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
        var processed = Load(Path.Combine(outputDir, "model.tflite"));
        var weightTensor = processed.Subgraphs[0].Tensors[1];
        Assert.NotEqual(0u, weightTensor.ExternalBuffer);
        Assert.Equal(0u, weightTensor.Buffer);
        var bias = processed.Buffers[2];
        Assert.Equal(biasData, bias.Data!.ToArray());
        Assert.Equal(0ul, bias.Offset);
        Assert.Equal(0ul, bias.Size);
    }

    [Fact]
    public void ReappendsLargeUnexternalizedBuffersWhenExceedingInlineLimit()
    {
        string root = NewDir();
        string inputModel = Path.Combine(root, "input.tflite");
        byte[] fcWeightData = Range(64);
        byte[] unexternalizedData = Repeat("moe_expert_weights!"u8.ToArray(), 8);
        var model = new ModelT
        {
            Version = 3, OperatorCodes = [Code(BuiltinOperator.FULLY_CONNECTED), Code(BuiltinOperator.CUSTOM, "custom:moe")],
        };
        model.Subgraphs =
        [
            new SubGraphT
            {
                Tensors = [Float32Tensor([1, 4], 0), Float32Tensor([4, 4], 1), Float32Tensor([4, 4], 2), Float32Tensor([1, 4], 0), Float32Tensor([1, 4], 0)],
                Inputs = [0], Outputs = [4],
                Operators = [new OperatorT { OpcodeIndex = 0, Inputs = [0, 1], Outputs = [3] }, new OperatorT { OpcodeIndex = 1, Inputs = [3, 2], Outputs = [4] }],
            },
        ];
        model.Buffers = [new BufferT(), new BufferT { Offset = 1, Size = (ulong)fcWeightData.Length }, new BufferT { Offset = 1, Size = (ulong)unexternalizedData.Length }];
        byte[] placeholder = Pack(model);
        int fcOffset = (placeholder.Length + 15) / 16 * 16;
        int moeOffset = (fcOffset + fcWeightData.Length + 15) / 16 * 16;
        model.Buffers[1].Offset = (ulong)fcOffset;
        model.Buffers[2].Offset = (ulong)moeOffset;
        var input = new List<byte>(Pack(model));
        input.AddRange(new byte[fcOffset - input.Count]);
        input.AddRange(fcWeightData);
        input.AddRange(new byte[moeOffset - input.Count]);
        input.AddRange(unexternalizedData);
        File.WriteAllBytes(inputModel, [.. input]);

        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.MaxInlineBufferBytes = 32;
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 4);

        Assert.Equal(fcWeightData, File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
        byte[] outputBytes = File.ReadAllBytes(Path.Combine(outputDir, "model.tflite"));
        var moeBuf = ExternalizeTfliteFlatbuffer.LoadModel(outputBytes).Buffers[2];
        Assert.Null(moeBuf.Data);
        Assert.True(moeBuf.Offset > 0);
        Assert.Equal((ulong)unexternalizedData.Length, moeBuf.Size);
        Assert.Equal(0ul, moeBuf.Offset % 16);
        Assert.Equal(unexternalizedData, outputBytes.AsSpan((int)moeBuf.Offset, (int)moeBuf.Size).ToArray());
    }

    [Fact]
    public void AcceptsZeroLengthAppendedBuffer()
    {
        string root = NewDir();
        var (inputModel, weightData, biasData) = WriteAppendedBufferModel(root, emptyBuffer: true);
        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 4);

        Assert.Equal(weightData, File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
        var processed = Load(Path.Combine(outputDir, "model.tflite"));
        Assert.Equal(biasData, processed.Buffers[2].Data!.ToArray());
        Assert.Equal(3u, processed.Subgraphs[0].Tensors[4].Buffer);
        var empty = processed.Buffers[3];
        // Still a present-but-empty vector, like TFLite's view of the input.
        Assert.NotNull(empty.Data);
        Assert.Empty(empty.Data);
        Assert.Equal(0ul, empty.Offset);
        Assert.Equal(0ul, empty.Size);
    }

    [Theory]
    [InlineData(0ul)]
    [InlineData(1ul)]
    public void RejectsSentinelOffsetWithAppendedSize(ulong offset)
    {
        // Python calls _materialize_appended_buffer_data directly; the port goes through Externalize.
        string root = NewDir();
        var model = new ModelT { Version = 3, Buffers = [new BufferT(), new BufferT { Offset = offset, Size = 4 }] };
        string inputModel = Path.Combine(root, "input.tflite");
        File.WriteAllBytes(inputModel, Pack(model));
        Assert.Contains("invalid external range",
            Assert.Throws<ArgumentException>(() => ExternalizeTfliteFlatbuffer.Externalize(inputModel, Path.Combine(root, "out"), "tflite_weights", 4)).Message);
    }

    [Fact]
    public void CopiesModelUnchangedWhenNothingIsExternalized()
    {
        string root = NewDir();
        var (inputModel, _, _) = WriteAppendedBufferModel(root);
        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 1024);
        Assert.Equal(File.ReadAllBytes(inputModel), File.ReadAllBytes(Path.Combine(outputDir, "model.tflite")));
        Assert.Empty(File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
    }

    // _write_fc_model: a FLOAT32 model chaining one FullyConnected op per [4,4] weight.
    private static void WriteFcModel(string path, byte[][] weights)
    {
        var model = new ModelT { Version = 3, OperatorCodes = [Code(BuiltinOperator.FULLY_CONNECTED)], Buffers = [new BufferT()] };
        var subgraph = new SubGraphT { Tensors = [Float32Tensor([1, 4], 0)], Inputs = [0], Operators = [] };
        int activation = 0;
        foreach (var weight in weights)
        {
            model.Buffers.Add(new BufferT { Data = [.. weight] });
            subgraph.Tensors.Add(Float32Tensor([4, 4], (uint)(model.Buffers.Count - 1)));
            subgraph.Tensors.Add(Float32Tensor([1, 4], 0));
            subgraph.Operators.Add(new OperatorT { OpcodeIndex = 0, Inputs = [activation, subgraph.Tensors.Count - 2], Outputs = [subgraph.Tensors.Count - 1] });
            activation = subgraph.Tensors.Count - 1;
        }
        subgraph.Outputs = [activation];
        model.Subgraphs = [subgraph];
        File.WriteAllBytes(path, Pack(model));
    }

    private (string Model, string Weights) ExternalizeFc(string root, string name, params byte[][] weights)
    {
        string source = Path.Combine(root, $"{name}.tflite");
        WriteFcModel(source, weights);
        string outputDir = Path.Combine(root, name);
        ExternalizeTfliteFlatbuffer.Externalize(source, outputDir, "tflite_weights", 4);
        return (Path.Combine(outputDir, "model.tflite"), Path.Combine(outputDir, "tflite_weights"));
    }

    [Fact]
    public void CollectExternalWeightDigests()
    {
        string root = NewDir();
        byte[] first = Range(64), second = Repeat("B"u8.ToArray(), 64);
        var (model, weights) = ExternalizeFc(root, "m", first, second, first);
        var placements = ExternalizeTfliteFlatbuffer.CollectExternalWeightDigests(model, weights, "tflite_weights");
        Assert.Equal(new Dictionary<ExternalizeTfliteFlatbuffer.WeightDigest, (long, long)> { [Digest(first)] = (0, 64), [Digest(second)] = (64, 64) },
            placements);
        Assert.Empty(ExternalizeTfliteFlatbuffer.CollectExternalWeightDigests(model, weights, "other_group"));
    }

    [Fact]
    public void RedirectPointsSharedPayloadAtOtherGroupAndCompacts()
    {
        string root = NewDir();
        byte[] table = Range(64), own = Repeat("E"u8.ToArray(), 64);
        var (model, weights) = ExternalizeFc(root, "embedder", table, own);
        const long ownerOffset = 128; // Where the owner model stores the same payload.
        var result = ExternalizeTfliteFlatbuffer.RedirectExternalWeights(model, weights, Path.Combine(root, "redirected"), "tflite_weights",
            new Dictionary<ExternalizeTfliteFlatbuffer.WeightDigest, (string, long, long)>
            {
                [Digest(table)] = ("tflite_weights:tf_lite_prefill_decode", ownerOffset, table.Length),
            });

        Assert.Equal(1, result.RedirectedBuffers);
        Assert.Equal(64, result.RemovedBytes);
        // Only the unshared payload stays in the model's own blob, at offset 0.
        Assert.Equal(own, File.ReadAllBytes(Path.Combine(root, "redirected", "tflite_weights")));
        var processed = Load(Path.Combine(root, "redirected", "model.tflite"));
        var groups = processed.ExternalBufferGroups.Select(g => g.Name).ToList();
        var byId = processed.ExternalBuffers.ToDictionary(b => b.Id);
        var tableRef = byId[processed.Subgraphs[0].Tensors[1].ExternalBuffer];
        var ownRef = byId[processed.Subgraphs[0].Tensors[3].ExternalBuffer];
        Assert.Equal("tflite_weights:tf_lite_prefill_decode", groups[(int)tableRef.Group]);
        Assert.Equal(((ulong)ownerOffset, 64ul), (tableRef.Offset, tableRef.Length));
        Assert.Equal("tflite_weights", groups[(int)ownRef.Group]);
        Assert.Equal((0ul, 64ul), (ownRef.Offset, ownRef.Length));
    }

    [Fact]
    public void RedirectWithoutMatchCopiesInputs()
    {
        string root = NewDir();
        var (model, weights) = ExternalizeFc(root, "m", Repeat("A"u8.ToArray(), 64));
        var result = ExternalizeTfliteFlatbuffer.RedirectExternalWeights(model, weights, Path.Combine(root, "out"), "tflite_weights",
            new Dictionary<ExternalizeTfliteFlatbuffer.WeightDigest, (string, long, long)> { [Digest(Repeat("Z"u8.ToArray(), 64))] = ("tflite_weights:x", 0, 64) });
        Assert.Equal(0, result.RedirectedBuffers);
        Assert.Equal(File.ReadAllBytes(model), File.ReadAllBytes(Path.Combine(root, "out", "model.tflite")));
        Assert.Equal(File.ReadAllBytes(weights), File.ReadAllBytes(Path.Combine(root, "out", "tflite_weights")));
    }

    [Fact]
    public void RedirectRejectsOwnGroupTarget()
    {
        string root = NewDir();
        byte[] payload = Repeat("A"u8.ToArray(), 64);
        var (model, weights) = ExternalizeFc(root, "m", payload);
        Assert.Contains("must differ", Assert.Throws<ArgumentException>(() => ExternalizeTfliteFlatbuffer.RedirectExternalWeights(model, weights,
            Path.Combine(root, "out"), "tflite_weights",
            new Dictionary<ExternalizeTfliteFlatbuffer.WeightDigest, (string, long, long)> { [Digest(payload)] = ("tflite_weights", 0, 64) })).Message);
    }

    // _write_appended_custom_options_model: the appended-buffer model plus a CUSTOM "moe" op with appended options.
    private static string WriteAppendedCustomOptionsModel(string root, byte[] customOptions, Func<int, ulong>? offsetOverride = null)
    {
        var (inputModel, weightData, biasData) = WriteAppendedBufferModel(root);
        var model = Load(inputModel);
        // _materialize_appended_buffer_data.
        model.Buffers[1] = new BufferT { Data = [.. weightData] };
        model.Buffers[2] = new BufferT { Data = [.. biasData] };
        model.OperatorCodes.Add(Code(BuiltinOperator.CUSTOM, "moe"));
        var customOp = new OperatorT { OpcodeIndex = 1, Inputs = [3], Outputs = [3], LargeCustomOptionsOffset = 1, LargeCustomOptionsSize = (ulong)customOptions.Length };
        model.Subgraphs[0].Operators.Add(customOp);
        byte[] packed = Pack(model);
        int offset = (packed.Length + 15) / 16 * 16;
        customOp.LargeCustomOptionsOffset = offsetOverride?.Invoke(offset) ?? (ulong)offset;
        packed = Pack(model);
        string outPath = Path.Combine(root, "input_custom_opts.tflite");
        File.WriteAllBytes(outPath, [.. packed, .. new byte[offset - packed.Length], .. customOptions]);
        return outPath;
    }

    [Fact]
    public void ExternalizesModelPreservingAppendedCustomOptionsInline()
    {
        string root = NewDir();
        byte[] customPayload = "flexbuffer_moe_silu_opts"u8.ToArray();
        string inputModel = WriteAppendedCustomOptionsModel(root, customPayload);
        string outputDir = Path.Combine(root, "out");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 4);
        var customOp = Load(Path.Combine(outputDir, "model.tflite")).Subgraphs[0].Operators[1];
        Assert.Equal(customPayload, customOp.CustomOptions!.ToArray());
        Assert.Equal(0ul, customOp.LargeCustomOptionsOffset);
        Assert.Equal(0ul, customOp.LargeCustomOptionsSize);
    }

    [Fact]
    public void ReappendsCustomOptionsWhenInlineLimitExceeded()
    {
        string root = NewDir();
        byte[] customPayload = "large_custom_option_payload_bytes"u8.ToArray();
        string inputModel = WriteAppendedCustomOptionsModel(root, customPayload);
        string outputDir = Path.Combine(root, "out");
        ExternalizeTfliteFlatbuffer.MaxInlineBufferBytes = 1;
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 4);
        byte[] outBytes = File.ReadAllBytes(Path.Combine(outputDir, "model.tflite"));
        var customOp = ExternalizeTfliteFlatbuffer.LoadModel(outBytes).Subgraphs[0].Operators[1];
        Assert.Null(customOp.CustomOptions);
        Assert.True(customOp.LargeCustomOptionsOffset > 1);
        Assert.Equal((ulong)customPayload.Length, customOp.LargeCustomOptionsSize);
        Assert.Equal(customPayload, outBytes.AsSpan((int)customOp.LargeCustomOptionsOffset, (int)customOp.LargeCustomOptionsSize).ToArray());
    }

    [Fact]
    public void RejectsOutOfBoundsAppendedCustomOptions()
    {
        string root = NewDir();
        // Python rewrites the offset in the object model and calls _materialize_appended_custom_options; the port writes
        // a model whose custom options offset is past the end of the file and externalizes it.
        string inputModel = WriteAppendedCustomOptionsModel(root, "abcd"u8.ToArray(), offset => (ulong)offset + 4 + 64);
        Assert.Contains("custom options range exceeds",
            Assert.Throws<ArgumentException>(() => ExternalizeTfliteFlatbuffer.Externalize(inputModel, Path.Combine(root, "out"), "tflite_weights", 4)).Message);
    }

    // The model of _externalize_moe_model: one CUSTOM "moe" op whose every input is a 16-element constant (above the
    // threshold of 8), so only the op-specific rules decide which tensors are externalized; tensor i is moe input i.
    internal static byte[] MoeModelBytes(int numInputs, bool addFullyConnected = false)
    {
        var model = new ModelT
        {
            Version = 3, OperatorCodes = [Code(BuiltinOperator.CUSTOM, "moe"), Code(BuiltinOperator.FULLY_CONNECTED)], Buffers = [new BufferT()],
        };
        var subgraph = new SubGraphT { Tensors = [] };
        for (int idx = 0; idx < numInputs; idx++)
        {
            model.Buffers.Add(new BufferT { Data = [.. Enumerable.Repeat((byte)idx, 16 * 4)] });
            subgraph.Tensors.Add(Float32Tensor([16], (uint)(model.Buffers.Count - 1)));
        }
        int outputIdx = subgraph.Tensors.Count;
        subgraph.Tensors.Add(Float32Tensor([1, 4], 0));
        subgraph.Inputs = [];
        subgraph.Outputs = [outputIdx];
        subgraph.Operators = [new OperatorT { OpcodeIndex = 0, Inputs = [.. Enumerable.Range(0, numInputs)], Outputs = [outputIdx] }];
        if (addFullyConnected)
            for (int weightIdx = 3; weightIdx < numInputs; weightIdx++)
                subgraph.Operators.Add(new OperatorT { OpcodeIndex = 1, Inputs = [outputIdx, weightIdx, -1], Outputs = [outputIdx] });
        model.Subgraphs = [subgraph];
        return Pack(model);
    }

    // _externalize_moe_model.
    private List<TensorT> ExternalizeMoeModel(int numInputs, bool addFullyConnected = false, bool externalizeMoeWeights = true)
    {
        string root = NewDir();
        string inputModel = Path.Combine(root, "moe.tflite");
        File.WriteAllBytes(inputModel, MoeModelBytes(numInputs, addFullyConnected));
        string outputDir = Path.Combine(root, "out");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 8, externalizeMoeWeights: externalizeMoeWeights);
        return Load(Path.Combine(outputDir, "model.tflite")).Subgraphs[0].Tensors;
    }

    private static void AssertInline(List<TensorT> tensors, int idx)
    {
        Assert.True(tensors[idx].ExternalBuffer == 0, $"tensor {idx}");
        Assert.True(tensors[idx].Buffer != 0, $"tensor {idx}");
    }

    private static void AssertExternalized(List<TensorT> tensors, int idx)
    {
        Assert.True(tensors[idx].ExternalBuffer != 0, $"tensor {idx}");
        Assert.True(tensors[idx].Buffer == 0, $"tensor {idx}");
    }

    [Theory]
    [InlineData(7)]
    [InlineData(10)]
    public void KeepsMoeInputsInlineByDefault(int numInputs)
    {
        var tensors = ExternalizeMoeModel(numInputs, externalizeMoeWeights: false);
        for (int idx = 0; idx < numInputs; idx++) AssertInline(tensors, idx);
    }

    [Fact]
    public void ExternalizesQuantizedMoeWeightsAndBlockScales()
    {
        var tensors = ExternalizeMoeModel(10);
        // Activations (src, top_weights, top_indices).
        for (int idx = 0; idx < 3; idx++) AssertInline(tensors, idx);
        // Expert weights and block scales.
        for (int idx = 3; idx < 9; idx++) AssertExternalized(tensors, idx);
        // per_expert_scale, which the GPU parser copies on the CPU.
        AssertInline(tensors, 9);
    }

    [Fact]
    public void KeepsFp32MoeWeightsAndScalesInline()
    {
        var tensors = ExternalizeMoeModel(7);
        for (int idx = 0; idx < 7; idx++) AssertInline(tensors, idx);
    }

    [Theory]
    [InlineData(7, 0, 0)]
    [InlineData(10, 3, 9)]
    public void KeepsMoeInputsCopiedOnCpuInlineWhenShared(int numInputs, int externalizedBegin, int externalizedEnd)
    {
        var tensors = ExternalizeMoeModel(numInputs, addFullyConnected: true);
        for (int idx = 3; idx < numInputs; idx++)
        {
            if (idx >= externalizedBegin && idx < externalizedEnd) AssertExternalized(tensors, idx);
            else AssertInline(tensors, idx);
        }
    }

    [Fact]
    public void IgnoresMoeWithUnsupportedInputCount()
    {
        var tensors = ExternalizeMoeModel(8);
        for (int idx = 0; idx < 8; idx++) AssertInline(tensors, idx);
    }

    [Fact]
    public void ExternalizesRotatedMoeWeightsKeepsRotationsInline()
    {
        var tensors = ExternalizeMoeModel(12);
        for (int idx = 0; idx < 3; idx++) AssertInline(tensors, idx);
        for (int idx = 3; idx < 9; idx++) AssertExternalized(tensors, idx);
        for (int idx = 9; idx < 12; idx++) AssertInline(tensors, idx);
    }

    [Fact]
    public void RotatedLinearCompositeExternalizesWeightOnly()
    {
        string root = NewDir();
        byte[] weightData = Repeat([0x01], 16 * 16);
        byte[] biasData = Repeat([0x00, 0x00, 0x80, 0x3f], 16);
        byte[] rotDData = Repeat([0x02], 8 * 8);
        byte[] rotMData = Repeat([0x03], 2 * 2);
        var model = new ModelT
        {
            Version = 3,
            OperatorCodes = [new OperatorCodeT { BuiltinCode = BuiltinOperator.STABLEHLO_COMPOSITE, DeprecatedBuiltinCode = (sbyte)BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES }],
            Buffers = [new BufferT(), new BufferT { Data = [.. weightData] }, new BufferT { Data = [.. biasData] }, new BufferT { Data = [.. rotDData] }, new BufferT { Data = [.. rotMData] }],
        };
        var subgraph = new SubGraphT
        {
            Tensors =
            [
                Float32Tensor([1, 16], 0), Float32Tensor([16, 16], 1), Float32Tensor([16], 2), Float32Tensor([8, 8], 3), Float32Tensor([2, 2], 4),
                Float32Tensor([1, 16], 0),
            ],
            Inputs = [0], Outputs = [5],
            Operators =
            [
                new OperatorT
                {
                    OpcodeIndex = 0, Inputs = [0, 1, 2, 3, 4], Outputs = [5],
                    BuiltinOptions2 = BuiltinOptions2Union.FromStableHLOCompositeOptions(new StableHLOCompositeOptionsT
                    {
                        Name = "odml.rotated_linear", DecompositionSubgraphIndex = 1,
                    }),
                },
            ],
        };
        var decomp = new SubGraphT
        {
            Tensors = [Float32Tensor([1, 16], 0), Float32Tensor([16, 16], 0), Float32Tensor([16], 0), Float32Tensor([8, 8], 0), Float32Tensor([2, 2], 0)],
            Inputs = [0, 1, 2, 3, 4], Outputs = [0], Operators = [],
        };
        model.Subgraphs = [subgraph, decomp];
        string inputModel = Path.Combine(root, "input.tflite");
        File.WriteAllBytes(inputModel, Pack(model));
        string outputDir = Path.Combine(root, "output");
        ExternalizeTfliteFlatbuffer.Externalize(inputModel, outputDir, "tflite_weights", 1);
        var tensors = Load(Path.Combine(outputDir, "model.tflite")).Subgraphs[0].Tensors;
        AssertExternalized(tensors, 1);
        foreach (int idx in new[] { 2, 3, 4 }) AssertInline(tensors, idx);
        Assert.Equal(weightData, File.ReadAllBytes(Path.Combine(outputDir, "tflite_weights")));
    }
}
