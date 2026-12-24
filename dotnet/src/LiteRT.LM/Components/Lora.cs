// Port of runtime/components/lora.{h,cc}: a LoRA's weights in the tensor buffers of a compiled model's LoRA inputs, for
// the signature it is created with and for the model's other signatures (sharing the buffers whose type they accept).
// Port note: LiteRT's TensorBuffer handles are reference counted like upstream's (TensorBuffer.Duplicate): the
// buffers this class hands out are duplicates the caller disposes. The LoRA disposes its own handles; it does not own
// the compiled model.
using System.Diagnostics;
using LiteRT.LM.Util;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>LoRA</c>: the LoRA weight loading, filling the LoRA weights into tensor buffers.</summary>
public sealed class LoRA : IDisposable
{
    private readonly LoraData _loraData;
    private readonly CompiledModel _compiledModel;
    private readonly string _signatureName;
    // Signature name -> LoRA input name -> TensorBuffer.
    private readonly Dictionary<string, Dictionary<string, TensorBuffer>> _loraBuffersBySignature = new(StringComparer.Ordinal);
    // The buffers created for signatures other than the primary one (each signature holds duplicates of them).
    private readonly List<TensorBuffer> _extraBuffers = [];

    private LoRA(LoraData loraData, CompiledModel compiledModel, string signatureName)
    {
        _loraData = loraData;
        _compiledModel = compiledModel;
        _signatureName = signatureName;
    }

    /// <summary>Port of <c>LoRA::Create</c>: takes ownership of <paramref name="loraData"/> (disposed on failure too).</summary>
    public static LoRA Create(LoraData loraData, CompiledModel compiledModel, string signatureName)
    {
        var lora = new LoRA(loraData, compiledModel, signatureName);
        try
        {
            lora.Init();
        }
        catch
        {
            lora.Dispose();
            throw;
        }
        return lora;
    }

    /// <summary>Port of <c>Init</c>: creates the tensor buffers of the LoRA inputs of every signature and copies the
    /// weights from the LoRA data. Buffers are shared across signatures whenever their buffer type is supported.</summary>
    private void Init()
    {
        var inputNames = _compiledModel.GetSignatureInputNames(_signatureName);
        // LoRA inputs of the model that have no matching tensor in the LoRA data. They are filled with zeros, i.e. the
        // LoRA has no effect on them. Only collected for the signature the LoRA was created with.
        var unmatchedInputNames = new List<string>();

        // Creates a TensorBuffer for `inputName` of `signature` and fills it with the LoRA weights for that input.
        TensorBuffer CreateFilledBuffer(string signature, string inputName)
        {
            var tensorBuffer = _compiledModel.CreateInputBuffer(signature, inputName);
            try
            {
                long tensorBufferSize = tensorBuffer.PackedSize;
                var dst = tensorBuffer.AsBytes()[..(int)tensorBufferSize];
                if (_loraData.HasTensor(inputName))
                {
                    using var loraTensorData = _loraData.ReadTensor(inputName);
                    if (tensorBufferSize != loraTensorData.Size)
                        throw LiteRtLmException.Internal($"Check failed: tensor_buffer_size == lora_tensor_data->Size() LoRA tensor size mismatch " +
                                                         $"between model input and Lora Data: {tensorBufferSize} vs. {loraTensorData.Size}");
                    loraTensorData.Span.CopyTo(dst);
                }
                else
                {
                    // Fill the buffer with zeros if the tensor is not in LoraData.
                    dst.Clear();
                    if (signature == _signatureName) unmatchedInputNames.Add(inputName);
                }
                return tensorBuffer;
            }
            catch
            {
                tensorBuffer.Dispose();
                throw;
            }
        }

        // Creates a TensorBuffer for `inputName` of `signature`: the channel range for lora_param_tensor, the LoRA
        // weights otherwise.
        TensorBuffer CreateBuffer(string signature, string inputName)
        {
            if (inputName != LoraUtil.LoRAParamTensorName) return CreateFilledBuffer(signature, inputName);
            var paramBuffer = _compiledModel.CreateInputBuffer(signature, LoraUtil.LoRAParamTensorName);
            try
            {
                LoraUtil.PopulateLoRAParamTensor(_compiledModel, signature, paramBuffer);
            }
            catch
            {
                paramBuffer.Dispose();
                throw;
            }
            return paramBuffer;
        }

        // The buffers of the signature the LoRA was created with.
        var primaryBuffers = new Dictionary<string, TensorBuffer>(StringComparer.Ordinal);
        _loraBuffersBySignature[_signatureName] = primaryBuffers;
        foreach (string inputName in inputNames)
        {
            if (!LoraUtil.IsLoRABufferInputName(inputName)) continue;
            primaryBuffers[inputName] = CreateBuffer(_signatureName, inputName);
        }

        // A LoRA that matches none of the model's LoRA inputs has no effect at all, which is almost certainly a naming
        // mismatch between the LoRA file and the model (e.g. a LoRA converted for a different model or backend).
        int numLoraInputs = inputNames.Count(LoraUtil.IsLoRAInputName);
        if (numLoraInputs > 0 && unmatchedInputNames.Count == numLoraInputs)
        {
            var loraTensorNamesInData = _loraData.GetAllTensorNames();
            throw LiteRtLmException.InvalidArgument(
                $"None of the {numLoraInputs} LoRA inputs of signature '{_signatureName}' has a matching tensor in the LoRA data (e.g. model " +
                $"input '{unmatchedInputNames[0]}', LoRA tensor '{(loraTensorNamesInData.Count == 0 ? "<none>" : loraTensorNamesInData[0])}'). " +
                "Check that the LoRA was converted with tensor names for this model.");
        }
        if (unmatchedInputNames.Count > 0)
        {
            const int MaxNamesToLog = 5;
            Trace.TraceWarning($"{unmatchedInputNames.Count} of {numLoraInputs} LoRA inputs of signature '{_signatureName}' have no matching " +
                               $"tensor in the LoRA data and are filled with zeros, e.g. {string.Join(", ", unmatchedInputNames.Take(MaxNamesToLog))}");
        }

        // Other signatures may require different buffer types for the same LoRA input (e.g. on GPU, host memory where a
        // LoRA input has no consumer). Reuse an existing buffer when its type is supported, otherwise create one of a
        // supported type holding the same weights.
        // LoRA input name -> buffers created for signatures other than the primary.
        var extraBuffers = new Dictionary<string, List<TensorBuffer>>(StringComparer.Ordinal);
        foreach (string signatureKey in _compiledModel.GetSignatureKeys())
        {
            if (signatureKey == _signatureName) continue;
            var signatureBuffers = new Dictionary<string, TensorBuffer>(StringComparer.Ordinal);
            bool signatureRunnable = true;
            foreach (string inputName in _compiledModel.GetSignatureInputNames(signatureKey))
            {
                if (!LoraUtil.IsLoRABufferInputName(inputName)) continue;
                TensorBufferRequirements requirements;
                try
                {
                    requirements = _compiledModel.GetInputBufferRequirements(signatureKey, inputName);
                }
                catch (LiteRtException e)
                {
                    // Requirements are unavailable for signatures that are not active in the compiled model; such
                    // signatures cannot be run, so skip them. GetLoRABuffers() returns NotFound for a skipped signature.
                    Trace.TraceWarning($"No LoRA buffers for signature '{signatureKey}': buffer requirements of input '{inputName}' are unavailable: {e.Message}");
                    signatureRunnable = false;
                    break;
                }
                var supportedTypes = requirements.SupportedTypes;
                bool IsSupported(TensorBuffer buffer) => supportedTypes.Contains(buffer.BufferType);

                TensorBuffer? reusable = null;
                if (primaryBuffers.TryGetValue(inputName, out var primary) && IsSupported(primary)) reusable = primary;
                else if (extraBuffers.TryGetValue(inputName, out var extras))
                    reusable = extras.FirstOrDefault(IsSupported);
                if (reusable is null)
                {
                    reusable = CreateBuffer(signatureKey, inputName);
                    _extraBuffers.Add(reusable);
                    if (!extraBuffers.TryGetValue(inputName, out var list)) extraBuffers[inputName] = list = [];
                    list.Add(reusable);
                }
                signatureBuffers[inputName] = reusable.Duplicate();
            }
            if (signatureRunnable) _loraBuffersBySignature[signatureKey] = signatureBuffers;
            else foreach (var b in signatureBuffers.Values) b.Dispose();
        }
    }

    /// <summary>Port of <c>GetLoRABuffer</c>: a duplicate of the buffer of the LoRA input <paramref name="name"/> of the
    /// signature the LoRA was created with.</summary>
    public TensorBuffer GetLoRABuffer(string name)
    {
        var buffers = _loraBuffersBySignature[_signatureName];
        if (!buffers.TryGetValue(name, out var buffer)) throw LiteRtLmException.NotFound("LoRA tensor not found.");
        return buffer.Duplicate();
    }

    /// <summary>Port of <c>GetLoRABuffers()</c>: duplicates of the buffers of the signature the LoRA was created with.</summary>
    public Dictionary<string, TensorBuffer> GetLoRABuffers() => GetLoRABuffers(_signatureName);

    /// <summary>Port of <c>GetLoRABuffers(signature_name)</c>: duplicates of the buffers of the LoRA inputs of
    /// <paramref name="signatureName"/>. They hold the same LoRA weights for every signature, in buffer types that the
    /// signature supports.</summary>
    public Dictionary<string, TensorBuffer> GetLoRABuffers(string signatureName)
    {
        var buffers = GetSignatureBuffers(signatureName);
        var result = new Dictionary<string, TensorBuffer>(buffers.Count, StringComparer.Ordinal);
        foreach (var (name, buffer) in buffers) result[name] = buffer.Duplicate();
        return result;
    }

    /// <summary>The LoRA's own buffers of <paramref name="signatureName"/>, not duplicated (they stay owned by the LoRA):
    /// for binding them on every graph run without allocating.</summary>
    internal Dictionary<string, TensorBuffer> GetSignatureBuffers(string signatureName) =>
        _loraBuffersBySignature.TryGetValue(signatureName, out var buffers) ? buffers
            : throw LiteRtLmException.NotFound($"No LoRA buffers for signature: {signatureName}");

    public void Dispose()
    {
        foreach (var buffers in _loraBuffersBySignature.Values)
            foreach (var b in buffers.Values) b.Dispose();
        _loraBuffersBySignature.Clear();
        foreach (var b in _extraBuffers) b.Dispose();
        _extraBuffers.Clear();
        _loraData.Dispose();
    }
}
