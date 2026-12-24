// Port of runtime/core/engine_vision_utils.{h,cc} (MaybeSelectVisionSignatures; the signature selection is
// Executor/ModelSignatureUtils.cs).
using Litert.Lm.Proto;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Vision;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Engine;

public static class EngineVisionUtils
{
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
        var encoder = ModelSignatureUtils.SelectVisionEncoderSignatures(
            ModelSignatureUtils.GetAvailableSignatures(visionEncoder, EmbeddingModelType.TfLiteVisionEncoder), limit.Value, settings.MinVisionTokensPerImage);
        visionSettings.EncoderSelectedSignatures = encoder.SignatureNames;
        if (visionAdapter is { NumSignatures: > 0 }
            && ModelSignatureUtils.SelectVisionAdapterSignatures(ModelSignatureUtils.GetAvailableSignatures(visionAdapter, EmbeddingModelType.TfLiteVisionAdapter),
                limit.Value, settings.MinVisionTokensPerImage) is { } adapter)
            visionSettings.AdapterSelectedSignatures = adapter.SignatureNames;
    }
}
