// Port of runtime/components/embedding_lookup/embedding_lookup_end_of_multi_modal_test.cc.
//
// The model is runtime/components/testdata/dummy_end_of_multi_modal_model.tflite: no input, a fixed [1, 1, 4, 32] output
// with tensor[v, t, n, d] = (d + n * 100 + t * 1000 + v * 10000) * 2.
//
// Port notes: std::vector<float>& outputs are float[]s; "null output tensor" tests pass a null TensorBuffer. Where
// upstream fills an output tensor through a uint8_t pointer for size / sizeof(float) elements (LookupAllSpecialTokens,
// LookupNoSpecialTokens), the port fills the same bytes.
// CreateWithExternalWeightScopedFile / CreateWithWeightInMemoryMap use the externalized model of
// ExternalWeightTestModels (ExternalizeEndOfMultiModalModel, recreated by tools/golden/make_external_weight_models.py).
using LiteRT.LM.Components.EmbeddingLookup;
using Xunit;
using static LiteRT.LM.Tests.EmbeddingLookupTextUpstreamTests;

namespace LiteRT.LM.Tests;

public sealed class EndOfMultiModalEmbeddingTests
{
    private const int SpecialToken = -3;
    private readonly LiteRT.Environment _env = LiteRT.Environment.Create();

    private static Model CreateModelFromFile() =>
        Model.CreateFromFile(Path.Combine(TestData.Root, "runtime", "components", "testdata", "dummy_end_of_multi_modal_model.tflite"));

    private static TensorBuffer GetTensorBuffer(int[] dimensions)
    {
        long bufferSize = sizeof(float);
        foreach (int dim in dimensions) bufferSize *= dim;
        var buffer = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dimensions)), bufferSize);
        // Clear the buffer to 0.
        buffer.AsBytes().Clear();
        return buffer;
    }

    private EndOfMultiModalEmbedding GetEndOfMultiModalEmbedding() => EndOfMultiModalEmbedding.Create(_env, CreateModelFromFile(), SpecialToken);

    private static float Expected(int idx2, int idx3) => (float)((100.0 * idx2 + idx3) * 2);

    private static void ExpectEndOfMultiModal(ReadOnlySpan<float> output, int offset)
    {
        for (int idx2 = 0; idx2 < 4; ++idx2)
            for (int idx3 = 0; idx3 < 32; ++idx3)
                Assert.Equal(Expected(idx2, idx3), output[offset + idx2 * 32 + idx3], 1e-5);
    }

    private static void ExpectFiller(ReadOnlySpan<float> output, int offset)
    {
        for (int i = 0; i < 4 * 32; ++i) Assert.Equal(99, output[offset + i], 1e-5);
    }

    [Fact]
    public void LookupDecodeVector()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputVector = new float[4 * 32];
        AssertStatus(StatusCode.Unimplemented, "LookupDecode is not implemented for EndOfMultiModalEmbedding.",
            () => embedding.LookupDecode(-3, outputVector));
    }

    [Fact]
    public void LookupDecode()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 1, 4, 32]);
        AssertStatus(StatusCode.Unimplemented, "LookupDecode is not implemented for EndOfMultiModalEmbedding",
            () => embedding.LookupDecode(-3, outputTensor));
    }

    [Fact]
    public void LookupPrefillVector()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputVector = new float[4 * 32];
        embedding.LookupPrefill(-3, outputVector);
        ExpectEndOfMultiModal(outputVector, 0);
    }

    [Fact]
    public void LookupPrefillVectorBadOutputVector()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputVector = new float[4 * 32 + 1];
        AssertStatus(StatusCode.InvalidArgument, "The output vector is not the correct size for the end of multi-modal",
            () => embedding.LookupPrefill(-3, outputVector));
    }

    [Fact]
    public void LookupPrefillVectorNonSpecialToken()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputVector = new float[4 * 32];
        Array.Fill(outputVector, 99);
        embedding.LookupPrefill(1, outputVector);
        foreach (float f in outputVector) Assert.Equal(99, f);
    }

    [Fact]
    public void LookupPrefill()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsSpan<float>().Fill(99);
        int[] tokens = [-3, 2, -3];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0)
            if (tokens[idx0] == -3) ExpectEndOfMultiModal(output, idx0 * 4 * 32);
            else ExpectFiller(output, idx0 * 4 * 32);
    }

    [Fact]
    public void LookupAllSpecialTokens()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsBytes()[..(int)(outputTensor.Size / sizeof(float))].Fill(99);
        int[] tokens = [-3, -3, -3];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectEndOfMultiModal(output, idx0 * 4 * 32);
    }

    [Fact]
    public void LookupNoSpecialTokens()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        int n = (int)(outputTensor.Size / sizeof(float));
        outputTensor.AsBytes()[..n].Fill(99);
        embedding.LookupPrefill([1, 2, 3], outputTensor, 0);
        var bytes = outputTensor.AsBytes();
        for (int i = 0; i < n; ++i) Assert.Equal(99, bytes[i]);
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDimNum()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the EndOfMultiModalEmbedding model must be have the same number of dimensions",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDimSize()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the EndOfMultiModalEmbedding model must be have the same dimensions",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDim0()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([3, 1, 4, 256]);
        AssertStatus(StatusCode.Unimplemented, "The output tensor to fill from the EndOfMultiModalEmbedding model must be have the 0th dimension as 1.",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDim1()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 1, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument,
            "The output tensor to fill from the EndOfMultiModalEmbedding model must have a 1st dimension that is at least the same size as the number of tokens",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillLargerOutputTensor()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsSpan<float>().Fill(99);
        int[] tokens = [1, -3, 3];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length + 1; ++idx0)
        {
            int token = idx0 < tokens.Length ? tokens[idx0] : 0;
            if (token == -3) ExpectEndOfMultiModal(output, idx0 * 4 * 32);
            else ExpectFiller(output, idx0 * 4 * 32);
        }
    }

    [Fact]
    public void LookupPrefillNullOutputTensor()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        AssertStatus(StatusCode.InvalidArgument, "Output tensor is null", () => embedding.LookupPrefill([1, -3, 3], null, 0));
    }

    [Fact]
    public void LookupPrefillWithOffset()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        int[] tokens = [-3, -3];
        const int floatOffset = 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        embedding.LookupPrefill(tokens, outputTensor, byteOffset);
        var bytes = outputTensor.AsBytes();
        for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectEndOfMultiModal(output, floatOffset + idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillWithOffsetAndFewerTokensThanOutputTensor()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        int[] tokens = [-3];
        const int floatOffset = 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        embedding.LookupPrefill(tokens, outputTensor, byteOffset);
        var bytes = outputTensor.AsBytes();
        // Check that the first token is not overwritten.
        for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
        // Check that the last token is not overwritten.
        for (int i = byteOffset * 2; i < byteOffset * 3; ++i) Assert.Equal(99, bytes[i]);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectEndOfMultiModal(output, floatOffset + idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillWithBadOffset()
    {
        var embedding = GetEndOfMultiModalEmbedding();
        var outputTensor = GetTensorBuffer([1, 2, 4, 32]);
        const int byteOffset = 4 * 32 * sizeof(float);
        AssertStatus(StatusCode.InvalidArgument,
            "The byte offset and the total number of bytes to be written must not exceed the size of the output tensor",
            () => embedding.LookupPrefill([1, -3], outputTensor, byteOffset));
    }

    [Fact]
    public void CreateWithExternalWeightScopedFile()
    {
        using var externalModel = ExternalWeightTestModels.CreateModel();
        // Without external weights configured, compiling the externalized model fails.
        Assert.ThrowsAny<Exception>(() => EndOfMultiModalEmbedding.Create(_env, externalModel, SpecialToken));

        string weightsPath = ExternalWeightTestModels.WriteWeightsFile("eoa_external_weights");
        try
        {
            var scopedFile = Util.ScopedFile.Open(weightsPath);
            var sections = new Dictionary<string, ScopedWeightSection>
            {
                [ExternalWeightTestModels.GroupName] = new(0, (ulong)ExternalWeightTestModels.ExternalWeights.Length),
            };
            var embedding = EndOfMultiModalEmbedding.Create(_env, externalModel, SpecialToken,
                new ExternalWeightConfig { ExternalWeightFile = scopedFile, ExternalWeightSections = sections });
            var outputVector = new float[4 * 32];
            embedding.LookupPrefill(SpecialToken, outputVector);
            ExternalWeightTestModels.AssertEndOfMultiModalEmbedding(outputVector);
        }
        finally
        {
            File.Delete(weightsPath);
        }
    }

    [Fact]
    public void CreateWithWeightInMemoryMap()
    {
        using var externalModel = ExternalWeightTestModels.CreateModel();
        var weightMap = new Dictionary<string, ReadOnlyMemory<byte>> { [ExternalWeightTestModels.GroupName] = ExternalWeightTestModels.ExternalWeights };
        var embedding = EndOfMultiModalEmbedding.Create(_env, externalModel, SpecialToken, new ExternalWeightConfig { WeightInMemoryMap = weightMap });
        var outputVector = new float[4 * 32];
        embedding.LookupPrefill(SpecialToken, outputVector);
        ExternalWeightTestModels.AssertEndOfMultiModalEmbedding(outputVector);
    }
}
