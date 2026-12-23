// Port of runtime/components/model_resources_task.{h,cc}: the ModelResources of a .task bundle (a zip archive with
// the TFLite models named by model type, TOKENIZER_MODEL and METADATA).
using Litert.Lm.Proto;
using LiteRT.LM.Tokenizer;
using LiteRT.LM.Util;
using Model = LiteRT.Model;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>ModelResourcesTask</c>.</summary>
public sealed class ModelResourcesTask : ModelResources
{
    private readonly ModelAssetBundleResources _modelAssetBundleResources;
    private readonly object _lock = new();
    private readonly Dictionary<LlmModelType, Model> _modelMap = new();
    private LlmMetadata? _llmMetadata;

    private ModelResourcesTask(ModelAssetBundleResources modelAssetBundleResources) =>
        _modelAssetBundleResources = modelAssetBundleResources;

    /// <summary>Port of <c>ModelResourcesTask::Create</c>: the resources own the bundle.</summary>
    public static ModelResourcesTask Create(ModelAssetBundleResources modelAssetBundleResources) => new(modelAssetBundleResources);

    public override bool HasTFLiteModel(LlmModelType modelType)
    {
        lock (_lock)
            if (_modelMap.ContainsKey(modelType)) return true;
        try
        {
            return _modelAssetBundleResources.GetFile(TfLiteModelTypeName(modelType)).Length > 0;
        }
        catch (LiteRtLmException)
        {
            return false;
        }
    }

    public override ReadOnlyMemory<byte> GetTFLiteModelBuffer(LlmModelType modelType) =>
        _modelAssetBundleResources.GetFile(TfLiteModelTypeName(modelType));

    public override Model GetTFLiteModel(LlmModelType modelType)
    {
        lock (_lock)
        {
            if (_modelMap.TryGetValue(modelType, out var cached)) return cached;
            ReadOnlyMemory<byte> buffer;
            try
            {
                buffer = _modelAssetBundleResources.GetFile(TfLiteModelTypeName(modelType));
            }
            catch (LiteRtLmException)
            {
                throw LiteRtLmException.NotFound($"{TfLiteModelTypeName(modelType)} not found in the model.");
            }
            var model = CreateLiteRtModelFromBuffer(buffer.Span);
            _modelMap[modelType] = model;
            return model;
        }
    }

    public override Tokenizer.Tokenizer GetTokenizer() =>
        SentencePieceTokenizer.CreateFromBuffer(_modelAssetBundleResources.GetFile("TOKENIZER_MODEL").Span);

    public override LlmMetadata GetLlmMetadata()
    {
        lock (_lock)
            return _llmMetadata ??= MetadataUtil.ExtractOrConvertLlmMetadata(_modelAssetBundleResources.GetFile("METADATA").Span);
    }

    protected override void Dispose(bool disposing)
    {
        lock (_lock)
        {
            foreach (var m in _modelMap.Values) m.Dispose();
            _modelMap.Clear();
        }
        _modelAssetBundleResources.Dispose();
    }
}
