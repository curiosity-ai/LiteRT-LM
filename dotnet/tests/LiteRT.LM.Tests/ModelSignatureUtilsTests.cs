// Port of runtime/executor/model_signature_utils_test.cc. The dummy text encoder and vision models are built by the
// ports of the same builders (EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer,
// EmbeddingEngineTests.BuildDummyVisionModelBuffer: same signature input / output shapes).
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;
using Xunit;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Tests;

public sealed class ModelSignatureUtilsTests
{
    private sealed class FakeModelResources(Model? textModel, Model? visionModel) : ModelResources
    {
        public override bool HasTFLiteModel(string modelTypeStr) => modelTypeStr switch
        {
            "tf_lite_text_encoder" => textModel != null,
            "tf_lite_vision_encoder" or "tf_lite_vision_adapter" => visionModel != null,
            _ => false,
        };

        public override Model GetTFLiteModel(string modelTypeStr) => modelTypeStr switch
        {
            "tf_lite_text_encoder" => textModel ?? throw LiteRtLmException.NotFound("Text encoder model not found."),
            "tf_lite_vision_encoder" or "tf_lite_vision_adapter" => visionModel ?? throw LiteRtLmException.NotFound("Vision model not found."),
            _ => throw LiteRtLmException.NotFound("Model not found."),
        };

        public override Tokenizer.Tokenizer GetTokenizer() => throw LiteRtLmException.Unimplemented("No tokenizer.");

        public override Litert.Lm.Proto.LlmMetadata GetLlmMetadata() => throw LiteRtLmException.Unimplemented("No metadata.");
    }

    private static void AssertStatus(StatusCode code, Action action, string? substring = null)
    {
        var e = Assert.Throws<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        if (substring != null) Assert.Contains(substring, e.Message);
    }

    private static SignatureInfo S(string name, int length, int batchSize = 1, int[]? inputShape = null) =>
        new() { SignatureName = name, Length = length, BatchSize = batchSize, InputShape = inputShape ?? [] };

    [Fact]
    public void GetAvailableSignaturesForTextEncoder()
    {
        using var model = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(
            ["encoder_256", "encoder_512", "encoder_1024"], [256, 512, 1024], 64));
        var signatures = ModelSignatureUtils.GetAvailableSignatures(model, EmbeddingModelType.TfLiteTextEncoder);
        Assert.Equal(3, signatures.Count);
        int[] lengths = [256, 512, 1024];
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal($"encoder_{lengths[i]}", signatures[i].SignatureName);
            Assert.Equal(lengths[i], signatures[i].Length);
            Assert.Equal([1, lengths[i], 64], signatures[i].InputShape);
            Assert.Equal([1, lengths[i], 64], signatures[i].OutputShape);
        }
    }

    [Fact]
    public void GetAvailableSignaturesForVisionModel()
    {
        using var model = Model.CreateFromBuffer(EmbeddingEngineTests.BuildDummyVisionModelBuffer(["vision_70", "vision_280"], [70, 280], 128));
        var signatures = ModelSignatureUtils.GetAvailableSignatures(model, EmbeddingModelType.TfLiteVisionEncoder);
        Assert.Equal(2, signatures.Count);
        Assert.Equal("vision_70", signatures[0].SignatureName);
        Assert.Equal(70, signatures[0].Length);
        Assert.Equal([1, 280, 3], signatures[0].InputShape);
        Assert.Equal([1, 70, 128], signatures[0].OutputShape);
        Assert.Equal("vision_280", signatures[1].SignatureName);
        Assert.Equal(280, signatures[1].Length);
        Assert.Equal([1, 1120, 3], signatures[1].InputShape);
        Assert.Equal([1, 280, 128], signatures[1].OutputShape);
    }

    [Fact]
    public void GetAvailableSignaturesFromModelResources()
    {
        using var text = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_128"], [128], 32));
        using var vision = Model.CreateFromBuffer(EmbeddingEngineTests.BuildDummyVisionModelBuffer(["vision_280"], [280], 64));
        var resources = new FakeModelResources(text, vision);
        var textSignatures = ModelSignatureUtils.GetAvailableSignatures(resources, EmbeddingModelType.TfLiteTextEncoder);
        Assert.Single(textSignatures);
        Assert.Equal("encoder_128", textSignatures[0].SignatureName);
        Assert.Equal(128, textSignatures[0].Length);
        var visionSignatures = ModelSignatureUtils.GetAvailableSignatures(resources, EmbeddingModelType.TfLiteVisionEncoder);
        Assert.Single(visionSignatures);
        Assert.Equal("vision_280", visionSignatures[0].SignatureName);
        Assert.Equal(280, visionSignatures[0].Length);
    }

    [Fact]
    public void UnsupportedModelTypeReturnsError()
    {
        using var text = Model.CreateFromBuffer(EmbeddingTestModels.BuildDummyMultiSignatureEncoderModelBuffer(["encoder_128"], [128], 32));
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.GetAvailableSignatures(text, EmbeddingModelType.TfLiteEmbedder));
    }

    [Fact]
    public void SelectTextEncoderSignatures_Success()
    {
        SignatureInfo[] signatures = [S("encoder_1024", 1024), S("encoder_256", 256), S("encoder_512", 512)];

        var result = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, maxInputLength: 500);
        Assert.Equal(["encoder_256", "encoder_512"], result.SignatureNames);
        Assert.Equal([256, 512], result.SignatureLengths);
        Assert.Equal(512, result.MaxSignatureLength);

        // Exact match.
        var exact = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, maxInputLength: 256);
        Assert.Equal(["encoder_256"], exact.SignatureNames);
        Assert.Equal([256], exact.SignatureLengths);
        Assert.Equal(256, exact.MaxSignatureLength);

        // Exceeds all signatures.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 2000),
            "exceeds maximum available signature length");
        // Same, with min_input_length filtering every signature out first: the error still names the real ceiling.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 2000, 2000),
            "exceeds maximum available signature length (1024)");

        // min_input_length filtering.
        var min = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 1024, 512);
        Assert.Equal(["encoder_512", "encoder_1024"], min.SignatureNames);
        Assert.Equal([512, 1024], min.SignatureLengths);
        Assert.Equal(1024, min.MaxSignatureLength);

        // min_input_length == max_input_length selects a single signature.
        var single = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 512, 512);
        Assert.Equal(["encoder_512"], single.SignatureNames);
        Assert.Equal([512], single.SignatureLengths);
        Assert.Equal(512, single.MaxSignatureLength);

        // min_input_length > max_input_length.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 256, 512));
        // min_input_length == 0 is valid.
        Assert.Equal(["encoder_256", "encoder_512"], ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 512, 0).SignatureNames);
        // A negative min_input_length.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 512, -1));
        // min_input_length filters out everything up to max_input_length.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 512, 1024));

        // min_input_length only loads all signatures >= min_input_length.
        var minOnly = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, null, 512);
        Assert.Equal(["encoder_512", "encoder_1024"], minOnly.SignatureNames);
        Assert.Equal([512, 1024], minOnly.SignatureLengths);
        Assert.Equal(1024, minOnly.MaxSignatureLength);
    }

    [Fact]
    public void SelectTextEncoderSignatures_InvalidLengthReturnsError()
    {
        SignatureInfo[] signatures = [S("encoder_256", 256)];
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 0));
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures(signatures, -10));
    }

    [Fact]
    public void SelectTextEncoderSignatures_EmptySignaturesReturnsError()
    {
        AssertStatus(StatusCode.NotFound, () => ModelSignatureUtils.SelectTextEncoderSignatures([], 100));
    }

    [Fact]
    public void SelectTextEncoderSignatures_SelectsBatchedSignaturesInRange()
    {
        // Batched signatures sort before the batch size 1 signatures of the same length, and must neither replace them
        // nor stop the selection early.
        SignatureInfo[] signatures =
        [
            S("encoder_4x64", 64, 4), S("encoder_4x128", 128, 4), S("encoder_1x64", 64), S("encoder_1x128", 128), S("encoder_4x512", 512, 4),
            S("encoder_1x512", 512),
        ];
        var result = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, 100);
        Assert.Equal(["encoder_1x64", "encoder_1x128", "encoder_4x64", "encoder_4x128"], result.SignatureNames);
        Assert.Equal([64, 128, 64, 128], result.SignatureLengths);
        Assert.Equal(128, result.MaxSignatureLength);

        var min = ModelSignatureUtils.SelectTextEncoderSignatures(signatures, null, 128);
        Assert.Equal(["encoder_1x128", "encoder_1x512", "encoder_4x128", "encoder_4x512"], min.SignatureNames);
        Assert.Equal(512, min.MaxSignatureLength);

        // A batched signature longer than every batch size 1 signature does not count towards the capacity.
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectTextEncoderSignatures([S("encoder_1x128", 128), S("encoder_4x512", 512, 4)], 256),
            "exceeds maximum available signature length (128)");

        // A dynamic (non-positive) batch dimension is treated as batch size 1.
        var dynamic = ModelSignatureUtils.SelectTextEncoderSignatures([S("encoder_dyn_128", 128, -1), S("encoder_4x128", 128, 4)], 128);
        Assert.Equal(["encoder_dyn_128", "encoder_4x128"], dynamic.SignatureNames);
    }

    [Fact]
    public void SelectTextEncoderSignatures_OnlyBatchedSignaturesReturnsError()
    {
        AssertStatus(StatusCode.FailedPrecondition, () => ModelSignatureUtils.SelectTextEncoderSignatures([S("encoder_4x128", 128, 4)], 100), "batch size 1");
    }

    [Fact]
    public void SelectVisionEncoderSignatures_Success()
    {
        SignatureInfo[] signatures = [S("vision_280", 280, inputShape: [1, 1120, 3]), S("vision_70", 70, inputShape: [1, 280, 3]),
            S("vision_140", 140, inputShape: [1, 560, 3])];
        var r70 = ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 70);
        Assert.Equal(["vision_70"], r70.SignatureNames);
        Assert.Equal([70], r70.SignatureLengths);
        Assert.Equal(70, r70.MaxSignatureLength);
        var r100 = ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 100);
        Assert.Equal(["vision_70", "vision_140"], r100.SignatureNames);
        Assert.Equal([70, 140], r100.SignatureLengths);
        Assert.Equal(140, r100.MaxSignatureLength);
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 500),
            "exceeds maximum available signature length");
    }

    [Fact]
    public void SelectVisionEncoderSignatures_InvalidLengthReturnsError()
    {
        SignatureInfo[] signatures = [S("vision_70", 70)];
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 0));
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, -5));
    }

    [Fact]
    public void SelectVisionEncoderSignatures_EmptySignaturesReturnsError()
    {
        AssertStatus(StatusCode.NotFound, () => ModelSignatureUtils.SelectVisionEncoderSignatures([], 100));
    }

    [Fact]
    public void SelectVisionEncoderSignatures_MinVisionTokensSkipsSmallerSignatures()
    {
        SignatureInfo[] signatures = [S("vision_280", 280), S("vision_70", 70), S("vision_140", 140)];
        // min == max selects a single signature.
        Assert.Equal(["vision_140"], ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 140, 140).SignatureNames);
        // min == max between signature sizes selects the next larger signature.
        Assert.Equal(["vision_280"], ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 200, 200).SignatureNames);
        // A lower min keeps the signatures in [min, max].
        Assert.Equal(["vision_140", "vision_280"], ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 280, 100).SignatureNames);
    }

    [Fact]
    public void SelectVisionEncoderSignatures_InvalidMinVisionTokensReturnsError()
    {
        SignatureInfo[] signatures = [S("vision_70", 70), S("vision_140", 140)];
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 140, -1));
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionEncoderSignatures(signatures, 70, 140), "must not exceed");
    }

    [Fact]
    public void SelectVisionAdapterSignatures_MinVisionTokensSelectsSingleSignature()
    {
        SignatureInfo[] signatures = [S("adapter_280", 280), S("adapter_70", 70), S("adapter_140", 140)];
        var result = ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, 280, 280);
        Assert.NotNull(result);
        Assert.Equal(["adapter_280"], result.SignatureNames);
    }

    [Fact]
    public void SelectVisionAdapterSignatures_Success()
    {
        SignatureInfo[] signatures = [S("adapter_280", 280), S("adapter_70", 70), S("adapter_140", 140)];
        var r70 = ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, 70);
        Assert.NotNull(r70);
        Assert.Equal(["adapter_70"], r70.SignatureNames);
        Assert.Equal([70], r70.SignatureLengths);
        Assert.Equal(70, r70.MaxSignatureLength);
        var r100 = ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, 100);
        Assert.NotNull(r100);
        Assert.Equal(["adapter_70", "adapter_140"], r100.SignatureNames);
        Assert.Equal([70, 140], r100.SignatureLengths);
        Assert.Equal(140, r100.MaxSignatureLength);
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, 500),
            "exceeds maximum available signature length");
    }

    [Fact]
    public void SelectVisionAdapterSignatures_EmptyReturnsNullopt()
    {
        Assert.Null(ModelSignatureUtils.SelectVisionAdapterSignatures([], 70));
    }

    [Fact]
    public void SelectVisionAdapterSignatures_InvalidLengthReturnsError()
    {
        SignatureInfo[] signatures = [S("adapter_70", 70)];
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, 0));
        AssertStatus(StatusCode.InvalidArgument, () => ModelSignatureUtils.SelectVisionAdapterSignatures(signatures, -1));
    }

    [Fact]
    public void GetSignatureInputLength_ReturnsCorrectDimension()
    {
        Assert.Equal(280, ModelSignatureUtils.GetSignatureInputLength(new SignatureInfo { InputShape = [1, 280, 64] }));
        Assert.Equal(64, ModelSignatureUtils.GetSignatureInputLength(new SignatureInfo { InputShape = [128, 64] }));
        Assert.Equal(512, ModelSignatureUtils.GetSignatureInputLength(new SignatureInfo { InputShape = [512] }));
        Assert.Equal(0, ModelSignatureUtils.GetSignatureInputLength(new SignatureInfo()));
    }
}
