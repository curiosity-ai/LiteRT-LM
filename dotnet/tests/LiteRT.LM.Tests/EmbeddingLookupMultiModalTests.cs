// Port of runtime/components/embedding_lookup/embedding_lookup_multi_modal_test.cc.
//
// Port notes: the [4, 2, 3] embedding buffer that upstream wraps around static host memory
// (TensorBuffer::CreateFromHostMemory) is a managed TensorBuffer holding the same 24 floats; output tensors are
// zero-initialised managed buffers like upstream's GetTensorBuffer; std::vector<float>& outputs are float[]s.
//
// Skipped: none.
using LiteRT.LM.Components.EmbeddingLookup;
using Xunit;
using static LiteRT.LM.Tests.EmbeddingLookupTextUpstreamTests;

namespace LiteRT.LM.Tests;

public sealed class EmbeddingLookupMultiModalTests
{
    private const int SpecialToken = -1;

    private static EmbeddingLookupMultiModal GetEmbeddingLookupMultiModal()
    {
        float[] data = [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f];
        var buffer = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([4, 2, 3])), 24 * sizeof(float));
        data.CopyTo(buffer.AsSpan<float>());
        return EmbeddingLookupMultiModal.Create(buffer, SpecialToken);
    }

    private static TensorBuffer GetTensorBuffer(int[] dimensions, ElementType elementType = ElementType.Float32)
    {
        long bufferSize = sizeof(float);
        foreach (int dim in dimensions) bufferSize *= dim;
        var buffer = TensorBuffer.CreateManaged(new RankedTensorType(elementType, new Layout(dimensions)), bufferSize);
        // Clear the buffer to 0.
        buffer.AsBytes().Clear();
        return buffer;
    }

    private static int NumFloats(TensorBuffer t) => (int)(t.Size / 4);

    [Fact]
    public void LookupPrefillAllSpecialTokens()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        embedding.LookupPrefill([SpecialToken, SpecialToken, SpecialToken, SpecialToken], outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int i = 0; i < NumFloats(outputTensor); ++i) Assert.Equal(i + 1.0f, output[i]);
    }

    [Fact]
    public void LookupPrefillNoSpecialTokens()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        embedding.LookupPrefill([1, 2, 3, 4], outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int i = 0; i < NumFloats(outputTensor); ++i) Assert.Equal(0.0f, output[i]);
    }

    [Fact]
    public void LookupPrefillSingleSpecialToken()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        embedding.LookupPrefill([1, SpecialToken, 3, 4], outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        float embeddingValue = 1.0f;
        for (int i = 0; i < NumFloats(outputTensor); ++i)
        {
            // Only the second token out of four should have been updated.
            if (i >= 6 && i < 12) Assert.Equal(embeddingValue++, output[i]);
            else Assert.Equal(0.0f, output[i]);
        }
    }

    [Fact]
    public void LookupPrefillVectorNoSpecialToken()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputVector = new float[2 * 3];
        embedding.LookupPrefill(1, outputVector);
        foreach (float f in outputVector) Assert.Equal(0.0f, f);
    }

    [Fact]
    public void LookupPrefillVectorSpecialToken()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputVector = new float[2 * 3];
        embedding.LookupPrefill(-1, outputVector);
        float embeddingValue = 1.0f;
        foreach (float f in outputVector) Assert.Equal(embeddingValue++, f);
    }

    [Fact]
    public void LookupPrefillVectorTooSmall()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputVector = new float[4 * 2 * 3 + 1];
        AssertStatus(StatusCode.InvalidArgument, "The embedding buffer is not large enough to contain the number of requested tokens.",
            () => embedding.LookupPrefill(-1, outputVector));
    }

    [Fact]
    public void LookupPrefillMultipleSpecialTokens()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        embedding.LookupPrefill([1, SpecialToken, 3, SpecialToken], outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        float embeddingValue = 1.0f;
        for (int i = 0; i < NumFloats(outputTensor); ++i)
        {
            // Only the second token and fourth tokens out of four should have been updated.
            if ((i >= 6 && i < 12) || (i >= 18 && i < 24)) Assert.Equal(embeddingValue++, output[i]);
            else Assert.Equal(0.0f, output[i]);
        }
    }

    [Fact]
    public void LookupPrefillLargerOutputTensor()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        embedding.LookupPrefill([1, SpecialToken, SpecialToken], outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        float embeddingValue = 1.0f;
        for (int i = 0; i < NumFloats(outputTensor); ++i)
        {
            if (i >= 6 && i < 18) Assert.Equal(embeddingValue++, output[i]);
            else Assert.Equal(0.0f, output[i]);
        }
    }

    [Fact]
    public void LookupPrefillMultipleCalls()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 2, 2, 3]);
        int[] tokens = [1, SpecialToken];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        int numFloats = NumFloats(outputTensor);
        float embeddingValue = 1.0f;
        {
            var output = outputTensor.AsSpan<float>();
            for (int i = 0; i < numFloats; ++i)
            {
                if (i >= 6) Assert.Equal(embeddingValue++, output[i]);
                else Assert.Equal(0.0f, output[i]);
            }
        }

        embedding.LookupPrefill(tokens, outputTensor, 0);
        {
            var output = outputTensor.AsSpan<float>();
            for (int i = 0; i < numFloats; ++i)
            {
                if (i >= 6) Assert.Equal(embeddingValue++, output[i]);
                else Assert.Equal(0.0f, output[i]);
            }
        }
    }

    [Fact]
    public void LookupPrefillWithOffset()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        const int floatOffset = 2 * 3;
        const int byteOffset = floatOffset * sizeof(float);
        outputTensor.AsBytes()[..byteOffset].Fill(99);

        // Upstream passes byte_offset 0 here (the first token is not special, so its bytes are left as they are).
        embedding.LookupPrefill([1, SpecialToken, 3], outputTensor, 0);

        var bytes = outputTensor.AsBytes();
        for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
        var output = outputTensor.AsSpan<float>();
        float embeddingValue = 1.0f;
        for (int i = floatOffset; i < NumFloats(outputTensor); ++i)
        {
            // Only the second token out of four should have been updated.
            if (i >= 6 && i < 12) Assert.Equal(embeddingValue++, output[i]);
            else Assert.Equal(0.0f, output[i]);
        }
    }

    [Fact]
    public void LookupPrefillWithBadOffset()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        int[] tokens = [1, SpecialToken, 2, 3];
        const int byteOffset = 2 * 3 * sizeof(float);
        outputTensor.AsBytes()[..byteOffset].Fill(99);

        embedding.LookupPrefill(tokens, outputTensor, 0);
        AssertStatus(StatusCode.InvalidArgument,
            "The byte offset and the total number of bytes to be written must not exceed the size of the output tensor",
            () => embedding.LookupPrefill(tokens, outputTensor, byteOffset));
    }

    [Fact]
    public void LookupPrefillNullOutputTensor()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        AssertStatus(StatusCode.InvalidArgument, "Output tensor is null",
            () => embedding.LookupPrefill([1, SpecialToken, 3, SpecialToken], null, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorTyp()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 1, 4, 32], ElementType.Float16);
        AssertStatus(StatusCode.Unimplemented, "The output tensor type for multimodal embedding lookup must be float32",
            () => embedding.LookupPrefill([1, SpecialToken, 3, SpecialToken], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillWrongDimensions()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 2]);
        AssertStatus(StatusCode.Unimplemented, "The output tensor provided to the Embedding LookupPrefill function must have at least 3 dimensions",
            () => embedding.LookupPrefill([1, 2], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadDimension0()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([2, 4, 2, 3]);
        AssertStatus(StatusCode.Unimplemented,
            "The output tensor to fill with the multimodal embeddings must be have the 0th dimension as 1. Other sizes are not supported yet",
            () => embedding.LookupPrefill([1, 2, 3, 4], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadSize()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        AssertStatus(StatusCode.InvalidArgument,
            "The output tensor to fill from the multimodal embeddings must have a 1st dimension that is at least the same size as the number of tokens",
            () => embedding.LookupPrefill([1, 2, 3, 4, 5], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillTooManySpecialTokens()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 5, 2, 3]);
        AssertStatus(StatusCode.InvalidArgument, "The embedding buffer is not large enough to contain the number of requested tokens",
            () => embedding.LookupPrefill([SpecialToken, SpecialToken, SpecialToken, SpecialToken, SpecialToken], outputTensor, 0));
    }

    [Fact]
    public void LookupDecode()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputTensor = GetTensorBuffer([1, 4, 2, 3]);
        AssertStatus(StatusCode.Unimplemented, "Multimodal embedding lookup is not supported for single token decode case.",
            () => embedding.LookupDecode(SpecialToken, outputTensor));
    }

    [Fact]
    public void LookupDecodeVectorNoSpecialToken()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputVector = new float[2 * 3];
        AssertStatus(StatusCode.Unimplemented, "Multimodal embedding lookup is not supported for single token decode case.",
            () => embedding.LookupDecode(1, outputVector));
    }

    [Fact]
    public void LookupDecodeVectorSpecialToken()
    {
        var embedding = GetEmbeddingLookupMultiModal();
        var outputVector = new float[2 * 3];
        AssertStatus(StatusCode.Unimplemented, "Multimodal embedding lookup is not supported for single token decode case.",
            () => embedding.LookupDecode(SpecialToken, outputVector));
    }
}
