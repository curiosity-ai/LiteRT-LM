// Port of runtime/executor/model_signature_utils.{h,cc}: the signatures of text encoder and vision models (their
// lengths, batch sizes and shapes) and the selection of the signatures to load by capacity.
// Port note: std::sort of the signatures by length is not stable upstream; the port sorts stably (equal lengths keep
// the model's order).
using LiteRT;
using LiteRT.LM.Components;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>SignatureInfo</c>: a model signature's name, its capacity (sequence length for text encoders,
/// visual token count for vision models), its batch size (text encoders with a [batch, seq, dim] input; 1 otherwise)
/// and its input / output shapes.</summary>
public sealed record SignatureInfo
{
    public SignatureInfo() { }

    /// <summary>A signature of batch size 1.</summary>
    public SignatureInfo(string signatureName, int length, int[] inputShape, int[] outputShape)
        : this(signatureName, length, 1, inputShape, outputShape) { }

    public SignatureInfo(string signatureName, int length, int batchSize, int[] inputShape, int[] outputShape)
    {
        SignatureName = signatureName;
        Length = length;
        BatchSize = batchSize;
        InputShape = inputShape;
        OutputShape = outputShape;
    }

    public string SignatureName { get; init; } = "";
    public int Length { get; init; }
    public int BatchSize { get; init; } = 1;
    public int[] InputShape { get; init; } = [];
    public int[] OutputShape { get; init; } = [];
}

/// <summary>Port of <c>SelectedTextSignaturesInfo</c>: the selected signatures (batch size 1 ones by ascending length,
/// then batched ones in their length range) and the length of the longest batch size 1 one.</summary>
public sealed record SelectedTextSignaturesInfo(IReadOnlyList<string> SignatureNames, IReadOnlyList<int> SignatureLengths, int MaxSignatureLength);

/// <summary>Port of <c>model_signature_utils</c>.</summary>
public static class ModelSignatureUtils
{
    private const string EmbeddingsName = "embeddings";
    private const string FeaturesName = "features";

    // GetTextEncoderSignatures: every signature with inputs; its shape from the input named like "embeddings" (else
    // input 0): [batch, seq, dim], [seq, dim] or [seq].
    private static List<SignatureInfo> GetTextEncoderSignatures(Model model)
    {
        var infos = new List<SignatureInfo>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var signature = model.GetSignature(i);
            if (signature.InputNames.Count == 0) continue;
            string name = signature.InputNames.FirstOrDefault(n => n.Contains(EmbeddingsName, StringComparison.Ordinal)) ?? signature.InputNames[0];
            int[] input = [.. model.GetInputTensorType(i, name).Layout.Dimensions];
            int batchSize = 1, length = 0;
            if (input.Length == 3)
            {
                batchSize = input[0];
                length = input[1];
            }
            else if (input.Length is 2 or 1)
            {
                length = input[0];
            }
            int[] output = signature.OutputNames.Count > 0 ? [.. model.GetOutputTensorType(i, 0).Layout.Dimensions] : [];
            infos.Add(new SignatureInfo(signature.Key, length, batchSize, input, output));
        }
        if (infos.Count == 0) throw LiteRtLmException.NotFound("No text encoder signatures found in model.");
        return infos;
    }

    // GetVisionModelSignatures: every signature; its length is dimension -2 of the "features" output (else output 0).
    private static List<SignatureInfo> GetVisionModelSignatures(Model model)
    {
        var infos = new List<SignatureInfo>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var signature = model.GetSignature(i);
            int[] input = signature.InputNames.Count > 0 ? [.. model.GetInputTensorType(i, 0).Layout.Dimensions] : [];
            int[] output = [];
            int length = 0;
            int features = -1;
            for (int k = 0; k < signature.OutputNames.Count; k++)
                if (signature.OutputNames[k] == FeaturesName) features = k;
            if (features < 0 && signature.OutputNames.Count > 0) features = 0;
            if (features >= 0)
            {
                output = [.. model.GetOutputTensorType(i, features).Layout.Dimensions];
                if (output.Length >= 2) length = output[^2];
            }
            infos.Add(new SignatureInfo(signature.Key, length, input, output));
        }
        if (infos.Count == 0) throw LiteRtLmException.NotFound("No vision signatures found in model.");
        return infos;
    }

    /// <summary>Port of <c>GetAvailableSignatures(model, model_type)</c> for TF_LITE_TEXT_ENCODER,
    /// TF_LITE_VISION_ENCODER and TF_LITE_VISION_ADAPTER.</summary>
    public static List<SignatureInfo> GetAvailableSignatures(Model model, EmbeddingModelType modelType) => modelType switch
    {
        EmbeddingModelType.TfLiteTextEncoder => GetTextEncoderSignatures(model),
        EmbeddingModelType.TfLiteVisionEncoder or EmbeddingModelType.TfLiteVisionAdapter => GetVisionModelSignatures(model),
        _ => throw LiteRtLmException.InvalidArgument($"Unsupported model type for signature inspection: {ModelResources.TfLiteModelTypeName(modelType)}"),
    };

    /// <summary>Port of <c>GetAvailableSignatures(resources, model_type)</c>.</summary>
    public static List<SignatureInfo> GetAvailableSignatures(ModelResources resources, EmbeddingModelType modelType)
    {
        // Port note: ModelResources.GetTFLiteModel throws (NotFound) instead of returning a null model.
        return GetAvailableSignatures(resources.GetTFLiteModel(modelType), modelType);
    }

    /// <summary>Port of <c>SelectSignaturesByCapacity</c>: by ascending length, the signatures of at least
    /// <paramref name="minCapacity"/>, up to the smallest one that holds <paramref name="targetCapacity"/> (all of
    /// them without a target).</summary>
    public static SelectedTextSignaturesInfo SelectSignaturesByCapacity(IReadOnlyList<SignatureInfo> signatures, int? targetCapacity = null,
        int? minCapacity = null)
    {
        if (targetCapacity is <= 0) throw LiteRtLmException.InvalidArgument($"Target capacity must be positive, got: {targetCapacity}");
        if (minCapacity is int min)
        {
            if (min < 0) throw LiteRtLmException.InvalidArgument($"min_capacity must be non-negative, got: {min}");
            if (targetCapacity is int t && min > t)
                throw LiteRtLmException.InvalidArgument($"min_capacity ({min}) cannot be greater than target_capacity ({t})");
        }
        if (targetCapacity is null && minCapacity is null)
            throw LiteRtLmException.InvalidArgument("At least one of target_capacity or min_capacity must be set.");
        if (signatures.Count == 0) throw LiteRtLmException.NotFound("No signatures found in model.");
        var sorted = signatures.OrderBy(s => s.Length).ToList();
        // Early exit if no signature is long enough.
        if (targetCapacity is int target && target > sorted[^1].Length)
            throw LiteRtLmException.InvalidArgument($"Requested target capacity ({target}) exceeds maximum available signature length ({sorted[^1].Length}).");
        var names = new List<string>();
        var lengths = new List<int>();
        foreach (var sig in sorted)
        {
            if (minCapacity is int m && sig.Length < m) continue;
            names.Add(sig.SignatureName);
            lengths.Add(sig.Length);
            if (targetCapacity is int tc && sig.Length >= tc) break;
        }
        if (names.Count == 0) throw LiteRtLmException.NotFound("No signatures could be selected.");
        return new SelectedTextSignaturesInfo(names, lengths, lengths[^1]);
    }

    /// <summary>Port of <c>SelectTextEncoderSignatures</c>: the batch size 1 signatures selected by capacity
    /// (<paramref name="maxInputLength"/>, <paramref name="minInputLength"/>), then the batched signatures (batch size
    /// &gt; 1) whose length is in the range of the selected ones.</summary>
    public static SelectedTextSignaturesInfo SelectTextEncoderSignatures(IReadOnlyList<SignatureInfo> signatures, int? maxInputLength = null,
        int? minInputLength = null)
    {
        if (maxInputLength is int max && max <= 0) throw LiteRtLmException.InvalidArgument($"max_input_length must be positive, got: {max}");
        if (minInputLength is int min && min < 0) throw LiteRtLmException.InvalidArgument($"min_input_length must be non-negative, got: {min}");
        if (signatures.Count == 0) throw LiteRtLmException.NotFound("No text encoder signatures found in model.");
        // Select among the batch size 1 signatures, which serve single inputs. The batched signatures only serve
        // inputs that also fit a selected batch size 1 signature, so they are added for the same length range.
        var single = signatures.Where(s => s.BatchSize <= 1).ToList();
        var batched = signatures.Where(s => s.BatchSize > 1).ToList();
        if (single.Count == 0) throw LiteRtLmException.FailedPrecondition("No text encoder signature with batch size 1 found in model.");
        var result = SelectSignaturesByCapacity(single, maxInputLength, minInputLength);
        var names = result.SignatureNames.ToList();
        var lengths = result.SignatureLengths.ToList();
        int minLength = lengths.Min();
        foreach (var sig in batched.OrderBy(s => s.Length))
        {
            if (sig.Length >= minLength && sig.Length <= result.MaxSignatureLength)
            {
                names.Add(sig.SignatureName);
                lengths.Add(sig.Length);
            }
        }
        return new SelectedTextSignaturesInfo(names, lengths, result.MaxSignatureLength);
    }

    /// <summary>Port of <c>SelectTextEncoderSignatures(resources, ...)</c>.</summary>
    public static SelectedTextSignaturesInfo SelectTextEncoderSignatures(ModelResources resources, int? maxInputLength = null, int? minInputLength = null) =>
        SelectTextEncoderSignatures(GetAvailableSignatures(resources, EmbeddingModelType.TfLiteTextEncoder), maxInputLength, minInputLength);

    // ValidateVisionTokensPerImage.
    private static void ValidateVisionTokensPerImage(int visionTokensPerImage, int? minVisionTokensPerImage)
    {
        if (visionTokensPerImage <= 0)
            throw LiteRtLmException.InvalidArgument($"vision_tokens_per_image must be positive, got: {visionTokensPerImage}");
        if (minVisionTokensPerImage is < 0)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image must be non-negative, got: {minVisionTokensPerImage}");
        if (minVisionTokensPerImage is int min && min > visionTokensPerImage)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image ({min}) must not exceed vision_tokens_per_image ({visionTokensPerImage}).");
    }

    /// <summary>Port of <c>SelectVisionEncoderSignatures</c>.</summary>
    public static SelectedTextSignaturesInfo SelectVisionEncoderSignatures(IReadOnlyList<SignatureInfo> signatures, int visionTokensPerImage,
        int? minVisionTokensPerImage = null)
    {
        ValidateVisionTokensPerImage(visionTokensPerImage, minVisionTokensPerImage);
        if (signatures.Count == 0) throw LiteRtLmException.NotFound("No vision encoder signatures found in model.");
        return SelectSignaturesByCapacity(signatures, visionTokensPerImage, minVisionTokensPerImage);
    }

    /// <summary>Port of <c>SelectVisionEncoderSignatures(resources, ...)</c>.</summary>
    public static SelectedTextSignaturesInfo SelectVisionEncoderSignatures(ModelResources resources, int visionTokensPerImage,
        int? minVisionTokensPerImage = null) =>
        SelectVisionEncoderSignatures(GetAvailableSignatures(resources, EmbeddingModelType.TfLiteVisionEncoder), visionTokensPerImage, minVisionTokensPerImage);

    /// <summary>Port of <c>SelectVisionAdapterSignatures</c>: null when there is no adapter signature.</summary>
    public static SelectedTextSignaturesInfo? SelectVisionAdapterSignatures(IReadOnlyList<SignatureInfo> signatures, int visionTokensPerImage,
        int? minVisionTokensPerImage = null)
    {
        if (signatures.Count == 0) return null;
        ValidateVisionTokensPerImage(visionTokensPerImage, minVisionTokensPerImage);
        return SelectSignaturesByCapacity(signatures, visionTokensPerImage, minVisionTokensPerImage);
    }

    /// <summary>Port of <c>SelectVisionAdapterSignatures(resources, ...)</c>: null when the resources have no adapter
    /// signatures (or they cannot be read).</summary>
    public static SelectedTextSignaturesInfo? SelectVisionAdapterSignatures(ModelResources resources, int visionTokensPerImage,
        int? minVisionTokensPerImage = null)
    {
        List<SignatureInfo> adapterSignatures;
        try
        {
            adapterSignatures = GetAvailableSignatures(resources, EmbeddingModelType.TfLiteVisionAdapter);
        }
        catch (LiteRtLmException)
        {
            return null;
        }
        return adapterSignatures.Count == 0 ? null : SelectVisionAdapterSignatures(adapterSignatures, visionTokensPerImage, minVisionTokensPerImage);
    }

    /// <summary>Port of <c>GetSignatureInputLength</c>: dimension 1 of the input shape (dimension 0 of a rank-1 one), or
    /// 0 without an input.</summary>
    public static int GetSignatureInputLength(SignatureInfo signature) =>
        signature.InputShape.Length == 0 ? 0 : signature.InputShape.Length >= 2 ? signature.InputShape[1] : signature.InputShape[0];
}
