// Port of runtime/components/embedding_lookup/embedding_lookup_manager_test.cc.
//
// The models are runtime/components/testdata/dummy_embedding_cpu_model.tflite (text embeddings
// 10000 * token + 100 * idx2 + idx3 of shape [1, 1, 4, 32]), dummy_end_of_multi_modal_model.tflite (special token -3,
// (100 * idx2 + idx3) * 2) and the windowed cast embedder of windowed_cast_embedder_test_util.cc, recreated by
// tools/golden/make_windowed_cast_embedder_models.py under tests/golden/embedding_lookup/.
//
// Port notes: ExecutorInputs is replaced by UpdateMultiModalEmbeddings(vision, projectedAudio) (ExecutorInputs with
// no vision / audio data -> (null, null)); upstream's std::vector<float>& outputs, which the manager resizes to
// floats_per_token, are the float[]s the C# manager returns; status checks are LiteRtLmException codes and message
// substrings.
// CreateWithEndOfMultiModalExternalWeights uses the externalized model of ExternalWeightTestModels.
using LiteRT.LM.Components.EmbeddingLookup;
using Xunit;
using static LiteRT.LM.Tests.EmbeddingLookupTextUpstreamTests;

namespace LiteRT.LM.Tests;

public sealed class EmbeddingLookupManagerTests : IDisposable
{
    private static readonly string TestdataDir = Path.Combine(TestData.Root, "runtime", "components", "testdata");

    private readonly LiteRT.Environment _env = LiteRT.Environment.Create();
    private readonly Model _textEmbeddingModel;
    private readonly Model _endOfMultiModalModel;
    private EmbeddingLookupManager _embeddingLookupManager;

    public EmbeddingLookupManagerTests()
    {
        _textEmbeddingModel = Model.CreateFromFile(Path.Combine(TestdataDir, "dummy_embedding_cpu_model.tflite"));
        _endOfMultiModalModel = Model.CreateFromFile(Path.Combine(TestdataDir, "dummy_end_of_multi_modal_model.tflite"));
        var endOfMultiModalEmbeddingModels = new Dictionary<int, Model> { [-3] = _endOfMultiModalModel };
        _embeddingLookupManager = EmbeddingLookupManager.Create(_env, _textEmbeddingModel, endOfMultiModalEmbeddingModels,
            fullySupportsMultiModal: true, signatureKey: null);
    }

    public void Dispose() => _embeddingLookupManager.Dispose();

    private void UseManager(EmbeddingLookupManager manager)
    {
        _embeddingLookupManager.Dispose();
        _embeddingLookupManager = manager;
    }

    private static TensorBuffer Embeddings(float first)
    {
        // 2 embedding columns, each with 128 elements.
        var buffer = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([2, 4, 32])), 256 * sizeof(float));
        var d = buffer.AsSpan<float>();
        for (int i = 0; i < 256; i++) d[i] = first + i;
        return buffer;
    }

    private void UpdateMultiModalEmbeddings() =>
        // Vision embeddings 1..256, audio embeddings 257..512.
        _embeddingLookupManager.UpdateMultiModalEmbeddings(Embeddings(1.0f), Embeddings(257.0f));

    private static TensorBuffer GetTensorBuffer(int[] dimensions)
    {
        long bufferSize = sizeof(float);
        foreach (int dim in dimensions) bufferSize *= dim;
        return TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dimensions)), bufferSize);
    }

    private static float TextValue(int token, int idx2, int idx3) => (float)(10000.0 * token + 100.0 * idx2 + idx3);
    private static float EndOfMultiModalValue(int idx2, int idx3) => (float)((100.0 * idx2 + idx3) * 2);

    private static void ExpectTokenEmbedding(ReadOnlySpan<float> output, int token, int offset = 0)
    {
        for (int idx2 = 0; idx2 < 4; ++idx2)
            for (int idx3 = 0; idx3 < 32; ++idx3)
                Assert.Equal(TextValue(token, idx2, idx3), output[offset + idx2 * 32 + idx3], 1e-5);
    }

    /// <summary>The shared check of the mixed text / multimodal / end-of-multimodal tests: <paramref name="multiModalToken"/>
    /// positions hold consecutive values from <paramref name="multiModalValue"/>, -3 the end-of-multimodal embedding, and
    /// the rest (non-negative) the text embedding.</summary>
    private static void ExpectMixed(ReadOnlySpan<float> output, int[] tokens, int multiModalToken, float multiModalValue, int floatOffset = 0)
    {
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0)
        {
            int token = tokens[idx0];
            for (int idx2 = 0; idx2 < 4; ++idx2)
                for (int idx3 = 0; idx3 < 32; ++idx3)
                {
                    int offset = floatOffset + idx0 * 4 * 32 + idx2 * 32 + idx3;
                    if (token == multiModalToken) Assert.Equal(multiModalValue++, output[offset]);
                    else if (token == -3) Assert.Equal(EndOfMultiModalValue(idx2, idx3), output[offset], 1e-5);
                    else Assert.Equal(TextValue(token, idx2, idx3), output[offset], 1e-5);
                }
        }
    }

    [Fact]
    public void LookupDecodeTextSingleTokenVector()
    {
        int token = 1;
        var outputVector = _embeddingLookupManager.LookupDecode(token);
        Assert.Equal(4 * 32, outputVector.Length);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupDecodeTextSingleTokenVectorNonEmpty()
    {
        // Upstream passes a vector of 4 * 32 * 2 elements of 99 bytes, which the manager resizes; the C# manager returns
        // a vector of the right size.
        int token = 1;
        var outputVector = _embeddingLookupManager.LookupDecode(token);
        Assert.Equal(4 * 32, outputVector.Length);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupDecodeTextSingleNegativeTokenVector()
    {
        AssertStatus(StatusCode.InvalidArgument, "Multimodal embeddings are not supported during decode",
            () => _embeddingLookupManager.LookupDecode(-1));
        AssertStatus(StatusCode.InvalidArgument, "Multimodal embeddings are not supported during decode",
            () => _embeddingLookupManager.LookupDecode(-2));
    }

    [Fact]
    public void LookupDecodeTextSingleToken()
    {
        var outputTensor = GetTensorBuffer([1, 1, 4, 32]);
        int token = 1;
        _embeddingLookupManager.LookupDecode(token, outputTensor);
        ExpectTokenEmbedding(outputTensor.AsSpan<float>(), token);
    }

    [Fact]
    public void LookupDecodeTextSingleTokenBadOutputTensorDimNum()
    {
        var outputTensor = GetTensorBuffer([1, 1, 4]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same number of dimensions",
            () => _embeddingLookupManager.LookupDecode(1, outputTensor));
    }

    [Fact]
    public void LookupDecodeTextSingleTokenBadOutputTensorDimSize()
    {
        var outputTensor = GetTensorBuffer([1, 1, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same dimensions",
            () => _embeddingLookupManager.LookupDecode(1, outputTensor));
    }

    [Fact]
    public void LookupDecodeTextSingleTokenNullOutputTensor()
    {
        AssertStatus(StatusCode.InvalidArgument, "Decode output tensor buffer is null", () => _embeddingLookupManager.LookupDecode(1, null));
    }

    [Fact]
    public void LookupPrefillTextSingleTokenVector()
    {
        int token = 1;
        var outputVector = _embeddingLookupManager.LookupPrefill(token);
        Assert.Equal(4 * 32, outputVector.Length);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupPrefillTextSingleTokenVectorNonEmpty()
    {
        // See LookupDecodeTextSingleTokenVectorNonEmpty.
        int token = 1;
        var outputVector = _embeddingLookupManager.LookupPrefill(token);
        Assert.Equal(4 * 32, outputVector.Length);
        ExpectTokenEmbedding(outputVector, token);
    }

    [Fact]
    public void LookupPrefillSingleNegativeTokenVector()
    {
        UpdateMultiModalEmbeddings();
        {
            int token = -1;
            var outputVector = _embeddingLookupManager.LookupPrefill(token);
            float multiModalEmbeddingValue = 1.0f;
            foreach (float value in outputVector) Assert.Equal(multiModalEmbeddingValue++, value);
            outputVector = _embeddingLookupManager.LookupPrefill(token);
            foreach (float value in outputVector) Assert.Equal(multiModalEmbeddingValue++, value);
        }
        {
            int token = -2;
            var outputVector = _embeddingLookupManager.LookupPrefill(token);
            float multiModalEmbeddingValue = 257.0f;
            foreach (float value in outputVector) Assert.Equal(multiModalEmbeddingValue++, value);
            outputVector = _embeddingLookupManager.LookupPrefill(token);
            foreach (float value in outputVector) Assert.Equal(multiModalEmbeddingValue++, value);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    private void CheckLookupPrefillTextMultipleTokens(int[] tokens)
    {
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0], idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillTextMultipleTokens() => CheckLookupPrefillTextMultipleTokens([1, 2, 3]);

    [Fact]
    public void LookupPrefillTextMultipleTokensDecendingTokens() => CheckLookupPrefillTextMultipleTokens([3, 2, 1]);

    [Fact]
    public void LookupPrefillTextMultipleTokensRepeatedToken() => CheckLookupPrefillTextMultipleTokens([1, 1, 1]);

    [Fact]
    public void LookupPrefillTextMultipleTokensBadOutputTensorDimNum()
    {
        var outputTensor = GetTensorBuffer([1, 3, 4]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same number of dimensions",
            () => _embeddingLookupManager.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensBadOutputTensorDimSize()
    {
        var outputTensor = GetTensorBuffer([1, 3, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument, "The output tensor from the Embedding model must be have the same dimensions",
            () => _embeddingLookupManager.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensBadOutputTensorDim0()
    {
        var outputTensor = GetTensorBuffer([3, 1, 4, 256]);
        AssertStatus(StatusCode.Unimplemented, "The output tensor to fill from the Embedding model must be have the 0th dimension as 1.",
            () => _embeddingLookupManager.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensBadOutputTensorDim1()
    {
        var outputTensor = GetTensorBuffer([1, 1, 4, 256]);
        AssertStatus(StatusCode.InvalidArgument,
            "The output tensor to fill from the Embedding model must have a 1st dimension that is at least the same size as the number of tokens",
            () => _embeddingLookupManager.LookupPrefill([1, 2, 3], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensNullOutputTensor()
    {
        AssertStatus(StatusCode.InvalidArgument, "Prefill output tensor buffer is null",
            () => _embeddingLookupManager.LookupPrefill([1, 2, 3], null, 0));
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensNegativeToken()
    {
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsSpan<float>().Fill(9999.0f);
        int[] tokens = [1, -1, -2, 2];
        _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
        var output = outputTensor.AsSpan<float>();
        // If the token is negative, the expected value is embedding for token 0.
        for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0] < 0 ? 0 : tokens[idx0], idx0 * 4 * 32);
    }

    [Fact]
    public void LookupPrefillTextAndMultimodalMultipleTokens()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        {
            int[] tokens = [1, -1, -1, 2];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -1, 1.0f);
        }
        {
            int[] tokens = [1, -2, -2, 2];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -2, 257.0f);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillMultimodalMultipleTokens()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 2, 4, 32]);
        {
            int[] tokens = [-1, -1];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -1, 1.0f);
        }
        {
            int[] tokens = [-2, -2];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -2, 257.0f);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillMultimodalTooManyTokens()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        // The provided vision embeddings only have 2 columns, mapping to 2 tokens, so the request for 3 tokens will exceed
        // the capacity of the embeddings.
        AssertStatus(StatusCode.InvalidArgument, "The embedding buffer is not large enough to contain the number of requested tokens",
            () => _embeddingLookupManager.LookupPrefill([-1, -1, -1], outputTensor, 0));
        // The provided audio embeddings only have 2 columns, mapping to 2 tokens, so the request for 3 tokens will exceed
        // the capacity of the embeddings.
        AssertStatus(StatusCode.InvalidArgument, "The embedding buffer is not large enough to contain the number of requested tokens",
            () => _embeddingLookupManager.LookupPrefill([-2, -2, -2], outputTensor, 0));
    }

    [Fact]
    public void LookupPrefillMultimodalMultipleLookups()
    {
        UpdateMultiModalEmbeddings();
        float multiModalEmbeddingValue = 1.0f;
        const int numRepeats = 2;
        foreach (int token in new[] { -1, -2 })
            for (int i = 0; i < numRepeats; ++i)
            {
                var outputTensor = GetTensorBuffer([1, 1, 4, 32]);
                _embeddingLookupManager.LookupPrefill([token], outputTensor, 0);
                var output = outputTensor.AsSpan<float>();
                for (int j = 0; j < 4 * 32; ++j) Assert.Equal(multiModalEmbeddingValue++, output[j]);
            }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillMultimodalNotAllTokensUsed()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 1, 4, 32]);
        {
            int[] tokens = [-1];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -1, 1.0f);
        }
        {
            int[] tokens = [-2];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -2, 257.0f);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillTextAndMultimodalMultipleTokensWithOffset()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        const int floatOffset = 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        foreach (var (tokens, mmToken, first) in new[] { (new[] { -1, -1, 2 }, -1, 1.0f), (new[] { -2, -2, 2 }, -2, 257.0f) })
        {
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, tokenOffset: 1);
            var bytes = outputTensor.AsBytes();
            for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, mmToken, first, floatOffset);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillTextAndMultimodalMultipleTokensWithBadOffset()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        AssertStatus(StatusCode.InvalidArgument,
            "The byte offset and the total number of bytes to be written must not exceed the size of the output tensor",
            () => _embeddingLookupManager.LookupPrefill([1, -1, -1, 2], outputTensor, tokenOffset: 1));
        AssertStatus(StatusCode.InvalidArgument,
            "The byte offset and the total number of bytes to be written must not exceed the size of the output tensor",
            () => _embeddingLookupManager.LookupPrefill([1, -2, -2, 2], outputTensor, tokenOffset: 1));
    }

    private void UsePartialMultiModalManager(string? signatureKey = null)
    {
        UseManager(EmbeddingLookupManager.Create(_env, _textEmbeddingModel, fullySupportsMultiModal: false, signatureKey: signatureKey));
        // ExecutorInputs inputs(std::nullopt, std::nullopt, std::nullopt);
        _embeddingLookupManager.UpdateMultiModalEmbeddings(null, null);
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensWithPartialMultiModalSupport()
    {
        UsePartialMultiModalManager();
        var outputTensor = GetTensorBuffer([1, 3, 4, 32]);
        foreach (int[] tokens in new[] { new[] { 1, -1, 2 }, new[] { 1, -2, 2 } })
        {
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            var output = outputTensor.AsSpan<float>();
            // If the token is negative, the expected value is the embedding value for token 0.
            for (int idx0 = 0; idx0 < tokens.Length; ++idx0) ExpectTokenEmbedding(output, tokens[idx0] < 0 ? 0 : tokens[idx0], idx0 * 4 * 32);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillMultimodalMultipleTokensWithPartialMultiModalSupport()
    {
        UsePartialMultiModalManager();
        var outputTensor = GetTensorBuffer([1, 2, 4, 32]);
        foreach (int[] tokens in new[] { new[] { -1, -1 }, new[] { -2, -2 } })
        {
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            var output = outputTensor.AsSpan<float>();
            for (int idx0 = 0; idx0 < tokens.Length; ++idx0)
                for (int idx2 = 0; idx2 < 4; ++idx2)
                    for (int idx3 = 0; idx3 < 32; ++idx3)
                        // If the token is negative, the expected value is the embedding value for token 0.
                        Assert.Equal((float)(100.0 * idx2 + idx3), output[idx0 * 4 * 32 + idx2 * 32 + idx3]);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillTextMultipleTokensWithPartialMultiModalSupportWithOffset()
    {
        UsePartialMultiModalManager();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        const int floatOffset = 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        foreach (int[] tokens in new[] { new[] { 1, -1, 2 }, new[] { 1, -2, 2 } })
        {
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, tokenOffset: 1);
            var bytes = outputTensor.AsBytes();
            for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
            var output = outputTensor.AsSpan<float>();
            for (int idx0 = 0; idx0 < tokens.Length; ++idx0)
                ExpectTokenEmbedding(output, tokens[idx0] < 0 ? 0 : tokens[idx0], floatOffset + idx0 * 4 * 32);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    private void ExpectDefaultEmbeddingForNegativeTokenVectors()
    {
        foreach (int token in new[] { -1, -2 })
        {
            var outputVector = _embeddingLookupManager.LookupPrefill(token);
            ExpectTokenEmbedding(outputVector, 0);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillTokenVectorWithPartialMultiModalSupport()
    {
        UsePartialMultiModalManager();
        ExpectDefaultEmbeddingForNegativeTokenVectors();
    }

    [Fact]
    public void LookupPrefillTokenSpecifySignatureKey()
    {
        UsePartialMultiModalManager("serving_default");
        ExpectDefaultEmbeddingForNegativeTokenVectors();
    }

    [Fact]
    public void LookupPrefillPartialMultiModalSupportWithEmbeddings()
    {
        UseManager(EmbeddingLookupManager.Create(_env, _textEmbeddingModel, fullySupportsMultiModal: false, signatureKey: null));
        AssertStatus(StatusCode.InvalidArgument, "When fully_supports_multi_modal_ is false, multimodal embeddings must not be provided",
            UpdateMultiModalEmbeddings);
    }

    [Fact]
    public void CreateWithPartialMultiModalSupportAndEndOfMultiModalEmbeddings()
    {
        var endOfMultiModalEmbeddingModels = new Dictionary<int, Model> { [-3] = _endOfMultiModalModel };
        AssertStatus(StatusCode.InvalidArgument, "When fully_supports_multi_modal is false, end_of_multi_modal_embedding_models must be empty",
            () => EmbeddingLookupManager.Create(_env, _textEmbeddingModel, endOfMultiModalEmbeddingModels, fullySupportsMultiModal: false,
                signatureKey: null));
    }

    [Fact]
    public void LookupPrefillTextAndMultimodalMultipleTokensAndEndOfMultiModal()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        {
            int[] tokens = [1, -1, -1, -3];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -1, 1.0f);
        }
        {
            int[] tokens = [1, -2, -2, -3];
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, -2, 257.0f);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void LookupPrefillMultimodalMultipleTokensAndEndOfMultiModal()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        int[] tokens = [-1, -3, -1, -3];
        _embeddingLookupManager.LookupPrefill(tokens, outputTensor, 0);
        // If the token is -3, the expected value is the end of multi-modal embedding value.
        ExpectMixed(outputTensor.AsSpan<float>(), tokens, -1, 1.0f);
    }

    [Fact]
    public void LookupPrefillTextAndMultimodalAndEndOfMultiModalWithOffset()
    {
        UpdateMultiModalEmbeddings();
        var outputTensor = GetTensorBuffer([1, 4, 4, 32]);
        outputTensor.AsBytes().Fill(99);
        const int floatOffset = 4 * 32;
        const int byteOffset = floatOffset * sizeof(float);
        foreach (var (tokens, mmToken, first) in new[] { (new[] { -1, -1, 3 }, -1, 1.0f), (new[] { -2, -2, -3 }, -2, 257.0f) })
        {
            _embeddingLookupManager.LookupPrefill(tokens, outputTensor, tokenOffset: 1);
            var bytes = outputTensor.AsBytes();
            for (int i = 0; i < byteOffset; ++i) Assert.Equal(99, bytes[i]);
            ExpectMixed(outputTensor.AsSpan<float>(), tokens, mmToken, first, floatOffset);
        }
        _embeddingLookupManager.CleanupMultiModalEmbeddings();
    }

    [Fact]
    public void CreateFromPrebuiltEmbeddingLookupText()
    {
        var model = Model.CreateFromFile(Path.Combine(TestdataDir, "dummy_embedding_cpu_model.tflite"));
        var textLookup = EmbeddingLookupText.Create(_env, model, null);
        using var manager = EmbeddingLookupManager.Create(_env, textLookup);
        Assert.NotNull(manager);
        var outputVector = manager.LookupDecode(1);
        Assert.Equal(4 * 32, outputVector.Length);
    }

    [Fact]
    public void WindowedPrefillAndDecodeForwardPrecedingTokens()
    {
        const int kWindowSize = 3;
        var model = WindowedCastEmbedder("windowed_cast_embedder_3.tflite");
        using var manager = EmbeddingLookupManager.Create(_env, model, fullySupportsMultiModal: false);

        // Batched prefill preserves negative tokens without overwriting with default embedding and honors
        // `preceding_tokens`.
        int[] tokens = [10, -2, 20];
        var outputTensor = GetTensorBuffer([1, tokens.Length, kWindowSize]);
        manager.LookupPrefill(tokens, outputTensor, tokenOffset: 0, preceding: [5, 6]);
        Assert.Equal([
            5.0f, 6.0f, 10.0f, // token 0
            6.0f, 10.0f, -2.0f, // negative token
            10.0f, -2.0f, 20.0f, // after negative
        ], outputTensor.AsSpan<float>()[..(tokens.Length * kWindowSize)].ToArray());

        // Windowed single-token prefill passes negative token through.
        var singleVec = manager.LookupPrefill([-2, 20, -3]);
        Assert.Equal([-2.0f, 20.0f, -3.0f], singleVec);

        // Windowed decode forwards the token window cleanly.
        var decodeVec = manager.LookupDecode([20, -3, 30]);
        Assert.Equal([20.0f, -3.0f, 30.0f], decodeVec);
    }

    [Fact]
    public void CreateWithEndOfMultiModalExternalWeights()
    {
        using var externalEoaModel = ExternalWeightTestModels.CreateModel();
        var endOfMultiModalModels = new Dictionary<int, Model> { [-3] = externalEoaModel };
        // Creating without end-of-multimodal external weights fails.
        Assert.ThrowsAny<Exception>(() => EmbeddingLookupManager.Create(_env, _textEmbeddingModel, endOfMultiModalModels,
            fullySupportsMultiModal: true, signatureKey: null));

        var weightMap = new Dictionary<string, ReadOnlyMemory<byte>> { [ExternalWeightTestModels.GroupName] = ExternalWeightTestModels.ExternalWeights };
        var eoaExternalWeights = new Dictionary<int, ExternalWeightConfig> { [-3] = new() { WeightInMemoryMap = weightMap } };
        UseManager(EmbeddingLookupManager.Create(_env, _textEmbeddingModel, endOfMultiModalModels, fullySupportsMultiModal: true,
            signatureKey: null, externalWeights: null, endOfMultiModalExternalWeights: eoaExternalWeights));

        var outputVector = _embeddingLookupManager.LookupPrefill(-3);
        ExternalWeightTestModels.AssertEndOfMultiModalEmbedding(outputVector);
    }
}
