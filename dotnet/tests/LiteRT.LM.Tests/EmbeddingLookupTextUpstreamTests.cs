// Port of runtime/components/embedding_lookup/embedding_lookup_text_test.cc.
//
// The models are runtime/components/testdata/dummy_embedding_cpu_model.tflite and the cast embedders that
// windowed_cast_embedder_test_util.cc builds in code, recreated by tools/golden/make_windowed_cast_embedder_models.py
// under tests/golden/embedding_lookup/.
//
// Port notes: std::vector<float>& outputs are Span<float>s; status checks are LiteRtLmException codes and message
// substrings; "null output tensor" tests pass a null TensorBuffer.
//
// Skipped: none.
using LiteRT.LM.Components.EmbeddingLookup;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class EmbeddingLookupTextUpstreamTests
{
    private static readonly string TestdataDir = Path.Combine(TestData.Root, "runtime", "components", "testdata");
    internal static readonly string GoldenDir = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "embedding_lookup");

    private readonly LiteRT.Environment _env = LiteRT.Environment.Create();

    // The model is a dummy embedding model that takes a token as input and returns an embedding vector. The embedding
    // table has the shape [10, 1, 4, 32]; table[idx_0, idx_1, idx_2, idx_3] = idx_0*10000 + idx_1*1000 + idx_2*100 + idx_3.
    private static Model CreateModelFromFile() => Model.CreateFromFile(Path.Combine(TestdataDir, "dummy_embedding_cpu_model.tflite"));

    private EmbeddingLookupText GetEmbeddingLookupText(string? signatureKey = null) =>
        EmbeddingLookupText.Create(_env, CreateModelFromFile(), signatureKey);

    private static TensorBuffer GetTensorBuffer(int[] dimensions) =>
        TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dimensions)));

    internal static Model WindowedCastEmbedder(string name) => Model.CreateFromBuffer(File.ReadAllBytes(Path.Combine(GoldenDir, name)));

    internal static void AssertStatus(StatusCode code, string substring, Action action)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        Assert.Contains(substring, e.Message);
    }

    private static void ExpectTokenEmbedding(ReadOnlySpan<float> output, int token, int offset = 0)
    {
        for (int idx2 = 0; idx2 < 4; ++idx2)
            for (int idx3 = 0; idx3 < 32; ++idx3)
            {
                float expected = (float)(10000.0 * token + 100.0 * idx2 + idx3);
                Assert.Equal(expected, output[offset + idx2 * 32 + idx3], 1e-5);
            }
    }

    [Fact]
    public void LookupDecodeVector()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32];
        int token = 1;
        embedding.LookupDecode(token, outputVector);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupDecodeVectorBadOutputVector()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32 + 1];
        AssertStatus(StatusCode.InvalidArgument, "The text embedding lookup output vector must be of size",
            () => embedding.LookupDecode(1, outputVector));
    }

    [Fact]
    public void LookupDecodeVectorNegativeToken()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32];
        embedding.LookupDecode(-1, outputVector);
        ExpectTokenEmbedding(outputVector, 0);
    }

    [Fact]
    public void LookupDecode()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 1, 4, 32]);
        int token = 1;
        embedding.LookupDecode(token, outputTensor);
        ExpectTokenEmbedding(outputTensor.AsSpan<float>(), token);
    }

    [Fact]
    public void LookupDecodeBadOutputTensorDimNum()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 1, 4]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same number of dimensions",
            () => embedding.LookupDecode(1, outputTensor));
    }

    [Fact]
    public void LookupDecodeBadOutputTensorDimSize()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 1, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same dimensions",
            () => embedding.LookupDecode(1, outputTensor));
    }

    [Fact]
    public void LookupDecodeNullOutputTensor()
    {
        using var embedding = GetEmbeddingLookupText();
        AssertStatus(StatusCode.InvalidArgument, "Decode output tensor buffer is null", () => embedding.LookupDecode(1, (TensorBuffer?)null));
    }

    [Fact]
    public void LookupPrefillVector()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32];
        int token = 1;
        embedding.LookupPrefill(token, outputVector);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupPrefillVectorBadOutputVector()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32 + 1];
        AssertStatus(StatusCode.InvalidArgument, "The text embedding lookup output vector must be of size",
            () => embedding.LookupPrefill(1, outputVector));
    }

    [Fact]
    public void LookupPrefillVectorNegativeToken()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputVector = new float[4 * 32];
        embedding.LookupPrefill(-1, outputVector);
        ExpectTokenEmbedding(outputVector, 0);
    }

    [Fact]
    public void GetFloatsPerToken()
    {
        using var embedding = GetEmbeddingLookupText();
        Assert.Equal(4 * 32, embedding.FloatsPerToken);
    }

    private void LookupPrefillTokens(int[] tokens)
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0], idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefill() => LookupPrefillTokens([1, 2, 3]);

    [Fact]
    public void LookupPrefillDecendingTokens() => LookupPrefillTokens([3, 2, 1]);

    [Fact]
    public void LookupPrefillRepeatedToken() => LookupPrefillTokens([1, 1, 1]);

    [Fact]
    public void LookupPrefillBadOutputTensorDimNum()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same number of dimensions",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDimSize()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same dimensions",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDim0()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([3, 1, 4, 256]);
        AssertStatus(StatusCode.Unimplemented, "The output tensor to fill from the Embedding model must be have the 0th dimension as 1.",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillBadOutputTensorDim1()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 1, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument,
            "The output tensor to fill from the Embedding model must have a 1st dimension that is at least the same size as the number of tokens",
            () => embedding.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillLargerOutputTensor()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        int[] tokens = [1, 2, 3];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length + 1; ++idx0)
        {
            int token = idx0 < tokens.Length ? tokens[idx0] : 0;
            ExpectTokenEmbedding(output, token, idx0 * 4 * 32);
        }
    }

    [Fact]
    public void LookupPrefillNullOutputTensor()
    {
        using var embedding = GetEmbeddingLookupText();
        AssertStatus(StatusCode.InvalidArgument, "Prefill output tensor buffer is null", () => embedding.LookupPrefill([1, 2, 3], null, 0));
    }

    [Fact]
    public void LookupPrefillNegativeToken()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsSpan<float>().Fill(9999.0f);
        int[] tokens = [1, -1, 2];
        embedding.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        // If the token is negative, the expected value is the value of token 0.
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0] < 0 ? 0 : tokens[idx0], idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillWithOffset()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        int[] tokens = [1, 2];
        const int tokenOffset = 1;
        const int floatOffset = tokenOffset * 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        embedding.LookupPrefill(tokens, outputTensor, byteOffset);
        var bytes = outputTensor.AsBytes();
        for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0], floatOffset + idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillWithOffsetAndDefaultEmbedding()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        int[] tokens = [1];
        const int tokenOffset = 1;
        const int floatOffset = tokenOffset * 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        embedding.LookupPrefill(tokens, outputTensor, byteOffset);
        // Check that the first token is not overwritten.
        var bytes = outputTensor.AsBytes();
        for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0], floatOffset + idx0 * 4 * 32);
        // Check that the last token is filled with the default embedding.
        ExpectTokenEmbedding(output, 0, floatOffset * 2);
    }

    [Fact]
    public void LookupPrefillWithBadOffset()
    {
        using var embedding = GetEmbeddingLookupText();
        var outputTensor = GetTensorBuffer([1, 2, 4, 32]);
        const int byteOffset = 1 * 4 * 32 * sizeof(float);
        AssertStatus(StatusCode.InvalidArgument,
            "The byte offset and the total number of bytes to be written must not exceed the size of the output tensor",
            () => embedding.LookupPrefill([1, 2], outputTensor, byteOffset));
    }

    [Fact]
    public void LookupDecodeVectorSpecifySignatureKey()
    {
        using var embedding = GetEmbeddingLookupText("serving_default");
        var outputVector = new float[4 * 32];
        int token = 1;
        embedding.LookupDecode(token, outputVector);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupDecodeVectorSpecifySignatureKeyNotFound()
    {
        var model = CreateModelFromFile();
        Assert.ThrowsAny<LiteRtLmException>(() => EmbeddingLookupText.Create(_env, model, "not_found"));
    }

    [Fact]
    public void CreateFromCompiledModel()
    {
        var compiledModel = CompiledModel.Create(_env, CreateModelFromFile(), HardwareAccelerator.Cpu);
        using var embedding = EmbeddingLookupText.Create(_env, compiledModel);
        Assert.NotNull(embedding);
        var outputVector = new float[4 * 32];
        embedding.LookupDecode(1, outputVector);
    }

    [Fact]
    public void WindowedRejectsNonInt32Input()
    {
        var model = WindowedCastEmbedder("windowed_cast_embedder_3_float32.tflite");
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => EmbeddingLookupText.Create(_env, model)).Code);
    }

    [Fact]
    public void WindowedRejectsNonUnitLeadingDimensions()
    {
        // A batched [2, 2] input must not be treated as a window of 4 tokens.
        var model = WindowedCastEmbedder("cast_embedder_2x2.tflite");
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => EmbeddingLookupText.Create(_env, model)).Code);
    }

    [Fact]
    public void WindowedStatelessPrefillAndDecode()
    {
        const int kWindowSize = 3;
        using var embedding = EmbeddingLookupText.Create(_env, WindowedCastEmbedder("windowed_cast_embedder_3.tflite"));
        Assert.Equal(kWindowSize, embedding.TokenWindowSize);
        Assert.Equal([-1.0f, -1.0f, 0.0f], embedding.DefaultEmbeddingVector.ToArray());

        // Prefill without preceding tokens left-pads with -1.
        int[] chunk1 = [10, 20, 30, 40];
        var outputTensor = GetTensorBuffer([1, chunk1.Length, kWindowSize]);
        embedding.LookupPrefill(chunk1, outputTensor, 0);
        Assert.Equal([
            -1.0f, -1.0f, 10.0f, // token 0
            -1.0f, 10.0f, 20.0f, // token 1
            10.0f, 20.0f, 30.0f, // token 2
            20.0f, 30.0f, 40.0f, // token 3
        ], outputTensor.AsSpan<float>()[..(chunk1.Length * kWindowSize)].ToArray());

        // Subsequent prefill with explicit preceding_tokens continues seamlessly.
        int[] chunk2 = [50, 60];
        var outputTensor2 = GetTensorBuffer([1, chunk2.Length, kWindowSize]);
        embedding.LookupPrefill(chunk2, outputTensor2, 0, preceding: [20, 30, 40]);
        Assert.Equal([
            30.0f, 40.0f, 50.0f, // token 0
            40.0f, 50.0f, 60.0f, // token 1
        ], outputTensor2.AsSpan<float>()[..(chunk2.Length * kWindowSize)].ToArray());

        // Stateless check: single-token LookupDecode does NOT inherit state from previous calls.
        var decodeVec = new float[kWindowSize];
        embedding.LookupDecode(70, decodeVec);
        Assert.Equal([-1.0f, -1.0f, 70.0f], decodeVec);

        // Windowed LookupDecode takes `[preceding..., current_token]`.
        embedding.LookupDecode([50, 60, 70], decodeVec);
        Assert.Equal([50.0f, 60.0f, 70.0f], decodeVec);
    }

    [Fact]
    public void WindowedPrecedingTokensVariants()
    {
        const int kWindowSize = 3;
        using var embedding = EmbeddingLookupText.Create(_env, WindowedCastEmbedder("windowed_cast_embedder_3.tflite"));
        var output = new float[kWindowSize];

        // Single token -> left-padded with `-1`: `[-1, -1, 7]`.
        embedding.LookupDecode([7], output);
        Assert.Equal([-1.0f, -1.0f, 7.0f], output);

        // Short window (2 < window_size) -> `[-1, 42, 8]`.
        embedding.LookupDecode([42, 8], output);
        Assert.Equal([-1.0f, 42.0f, 8.0f], output);

        // Exact window (3 == window_size) -> `[100, 200, 9]`.
        embedding.LookupDecode([100, 200, 9], output);
        Assert.Equal([100.0f, 200.0f, 9.0f], output);

        // Long window (> window_size) keeps only the trailing 3 -> `[4, 5, 10]`.
        embedding.LookupDecode([1, 2, 3, 4, 5, 10], output);
        Assert.Equal([4.0f, 5.0f, 10.0f], output);

        // Empty window is rejected.
        Assert.ThrowsAny<LiteRtLmException>(() => embedding.LookupDecode(ReadOnlySpan<int>.Empty, output));
    }

    [Fact]
    public void WindowedNegativeTokenPassthrough()
    {
        const int kWindowSize = 3;
        using var embedding = EmbeddingLookupText.Create(_env, WindowedCastEmbedder("windowed_cast_embedder_3.tflite"));

        int[] tokens = [10, -2, 20];
        var outputTensor = GetTensorBuffer([1, tokens.Length, kWindowSize]);
        embedding.LookupPrefill(tokens, outputTensor, 0);
        Assert.Equal([
            -1.0f, -1.0f, 10.0f, // token 0
            -1.0f, 10.0f, -2.0f, // negative token passed through
            10.0f, -2.0f, 20.0f, // negative token retained in window
        ], outputTensor.AsSpan<float>()[..(tokens.Length * kWindowSize)].ToArray());

        var singleOut = new float[kWindowSize];
        embedding.LookupPrefill([-2, 20, -3], singleOut);
        Assert.Equal([-2.0f, 20.0f, -3.0f], singleOut);
    }
}
