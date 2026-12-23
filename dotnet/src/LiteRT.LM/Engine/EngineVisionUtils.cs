// Port of runtime/core/engine_vision_utils.{h,cc} (MaybeSelectVisionSignatures) and the vision parts of
// runtime/executor/model_signature_utils.{h,cc} (GetVisionModelSignatures, SelectSignaturesByCapacity,
// SelectVisionEncoderSignatures, SelectVisionAdapterSignatures).
using Litert.Lm.Proto;
using LiteRT.LM.Executor.Vision;

namespace LiteRT.LM.Engine;

/// <summary>SignatureInfo (vision models): a signature's name, its visual token count and its first input / output
/// shapes.</summary>
public sealed record VisionSignatureInfo(string SignatureName, int Length, int[] InputShape, int[] OutputShape);

/// <summary>SelectedTextSignaturesInfo: the selected signatures, by ascending length.</summary>
public sealed record SelectedSignaturesInfo(IReadOnlyList<string> SignatureNames, IReadOnlyList<int> SignatureLengths, int MaxSignatureLength);

public static class EngineVisionUtils
{
    private const string Features = "features";

    /// <summary>GetVisionModelSignatures: every signature, its length being dimension -2 of the <c>features</c> output
    /// (or output 0).</summary>
    public static List<VisionSignatureInfo> GetVisionModelSignatures(Model model)
    {
        var infos = new List<VisionSignatureInfo>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var sig = model.GetSignature(i);
            int[] input = sig.InputNames.Count > 0 ? [.. model.GetInputTensorType(i, 0).Layout.Dimensions] : [];
            int[] output = [];
            int length = 0;
            int features = -1;
            for (int k = 0; k < sig.OutputNames.Count; k++) if (sig.OutputNames[k] == Features) features = k;
            if (features < 0 && sig.OutputNames.Count > 0) features = 0;
            if (features >= 0)
            {
                output = [.. model.GetOutputTensorType(i, features).Layout.Dimensions];
                if (output.Length >= 2) length = output[^2];
            }
            infos.Add(new VisionSignatureInfo(sig.Key, length, input, output));
        }
        if (infos.Count == 0) throw LiteRtLmException.NotFound("No vision signatures found in model.");
        return infos;
    }

    /// <summary>SelectSignaturesByCapacity: by ascending length, the signatures of at least
    /// <paramref name="minCapacity"/> up to the first one of at least <paramref name="targetCapacity"/>.</summary>
    public static SelectedSignaturesInfo SelectSignaturesByCapacity(IReadOnlyList<VisionSignatureInfo> signatures, int? targetCapacity, int? minCapacity)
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
        // std::sort by length (the order of equal lengths is unspecified upstream; the port keeps the model's order).
        var sorted = signatures.OrderBy(s => s.Length).ToList();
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
        return new SelectedSignaturesInfo(names, lengths, lengths[^1]);
    }

    private static void ValidateVisionTokensPerImage(int visionTokensPerImage, int? minVisionTokensPerImage)
    {
        if (visionTokensPerImage <= 0)
            throw LiteRtLmException.InvalidArgument($"vision_tokens_per_image must be positive, got: {visionTokensPerImage}");
        if (minVisionTokensPerImage is < 0)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image must be non-negative, got: {minVisionTokensPerImage}");
        if (minVisionTokensPerImage is int min && min > visionTokensPerImage)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image ({min}) must not exceed vision_tokens_per_image ({visionTokensPerImage}).");
    }

    /// <summary>SelectVisionEncoderSignatures.</summary>
    public static SelectedSignaturesInfo SelectVisionEncoderSignatures(IReadOnlyList<VisionSignatureInfo> signatures, int visionTokensPerImage,
        int? minVisionTokensPerImage)
    {
        ValidateVisionTokensPerImage(visionTokensPerImage, minVisionTokensPerImage);
        if (signatures.Count == 0) throw LiteRtLmException.NotFound("No vision encoder signatures found in model.");
        return SelectSignaturesByCapacity(signatures, visionTokensPerImage, minVisionTokensPerImage);
    }

    /// <summary>SelectVisionAdapterSignatures: null when there is no adapter signature.</summary>
    public static SelectedSignaturesInfo? SelectVisionAdapterSignatures(IReadOnlyList<VisionSignatureInfo> signatures, int visionTokensPerImage,
        int? minVisionTokensPerImage)
    {
        if (signatures.Count == 0) return null;
        ValidateVisionTokensPerImage(visionTokensPerImage, minVisionTokensPerImage);
        return SelectSignaturesByCapacity(signatures, visionTokensPerImage, minVisionTokensPerImage);
    }

    /// <summary>GetVisionTokensPerImageFromMetadata: max_num_patches / pooling_kernel_size^2 of the Gemma 4, generic,
    /// LFM2 or Qwen 4 model type (null without a patch budget).</summary>
    public static int? GetVisionTokensPerImageFromMetadata(LlmMetadata? metadata)
    {
        if (metadata?.LlmModelType is not { } modelType) return null;
        int maxNumPatches = 0, poolingKernelSize = 1;
        switch (modelType.ModelTypeCase)
        {
            case LlmModelType.ModelTypeOneofCase.Gemma4:
                maxNumPatches = modelType.Gemma4.MaxNumPatches;
                poolingKernelSize = modelType.Gemma4.PoolingKernelSize > 0 ? modelType.Gemma4.PoolingKernelSize : 3;
                break;
            case LlmModelType.ModelTypeOneofCase.GenericModel:
                maxNumPatches = modelType.GenericModel.MaxNumPatches;
                if (modelType.GenericModel.PoolingKernelSize > 0) poolingKernelSize = modelType.GenericModel.PoolingKernelSize;
                break;
            case LlmModelType.ModelTypeOneofCase.Lfm2:
                maxNumPatches = modelType.Lfm2.MaxNumPatches;
                poolingKernelSize = modelType.Lfm2.PoolingKernelSize > 0 ? modelType.Lfm2.PoolingKernelSize : 2;
                break;
            case LlmModelType.ModelTypeOneofCase.Qwen4:
                maxNumPatches = modelType.Qwen4.MaxNumPatches > 0 ? modelType.Qwen4.MaxNumPatches : 2304;
                poolingKernelSize = modelType.Qwen4.PoolingKernelSize > 0 ? modelType.Qwen4.PoolingKernelSize : 2;
                break;
        }
        if (maxNumPatches <= 0) return null;
        return maxNumPatches / (poolingKernelSize * poolingKernelSize);
    }

    /// <summary>
    /// MaybeSelectVisionSignatures: with a vision executor and a vision encoder, limits the vision signatures to those
    /// needed for the engine's max vision tokens per image (by default the model type's patch budget, which then
    /// becomes the engine's max vision tokens per image).
    /// </summary>
    public static void MaybeSelectVisionSignatures(EngineSettings settings, VisionExecutorSettings? visionSettings, Model? visionEncoder,
        Model? visionAdapter, LlmMetadata? metadata)
    {
        if (visionSettings is null) return;
        int? limit = null;
        if (settings.MaxVisionTokensPerImage is int max)
        {
            if (max <= 0) throw LiteRtLmException.InvalidArgument($"max_vision_tokens_per_image must be positive, got: {max}");
            if (visionEncoder is null) return;
            if (GetVisionTokensPerImageFromMetadata(metadata).HasValue) limit = max;
        }
        else
        {
            if (visionEncoder is null) return;
            limit = GetVisionTokensPerImageFromMetadata(metadata);
            if (limit is > 0) settings.MaxVisionTokensPerImage = limit;
        }
        if (limit is not > 0) return;
        var encoder = SelectVisionEncoderSignatures(GetVisionModelSignatures(visionEncoder), limit.Value, settings.MinVisionTokensPerImage);
        visionSettings.EncoderSelectedSignatures = encoder.SignatureNames;
        if (visionAdapter is { NumSignatures: > 0 }
            && SelectVisionAdapterSignatures(GetVisionModelSignatures(visionAdapter), limit.Value, settings.MinVisionTokensPerImage) is { } adapter)
            visionSettings.AdapterSelectedSignatures = adapter.SignatureNames;
    }
}
