// Port of runtime/components/lora_manager.{h,cc}: the LoRAs loaded for a compiled model by id, and the one in use.
using LiteRT.LM.Executor;
using LiteRT.LM.Util;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>LoraManager</c>.</summary>
public sealed class LoraManager : IDisposable
{
    private readonly CompiledModel _compiledModel;
    private readonly string _signatureName;
    private readonly Dictionary<uint, LoraData> _loraData = [];
    private readonly Dictionary<uint, LoRA> _loras = [];
    private uint? _currentLoraId;

    private LoraManager(CompiledModel compiledModel, string signatureName)
    {
        _compiledModel = compiledModel;
        _signatureName = signatureName;
    }

    /// <summary>Port of <c>LoraManager::Create</c>: <paramref name="compiledModel"/> creates the LoRA buffers and has
    /// the LoRA inputs of <paramref name="signatureName"/>.</summary>
    public static LoraManager Create(CompiledModel compiledModel, string signatureName) => new(compiledModel, signatureName);

    /// <summary>Port of <c>GetCurrentLoRAId</c>.</summary>
    public uint? GetCurrentLoRAId() => _currentLoraId;

    /// <summary>Port of <c>LoadLoRA</c>: reads the LoRA of <paramref name="modelAssets"/> under
    /// <paramref name="loraId"/>, without using it (see <see cref="UseLoRA"/>).</summary>
    public void LoadLoRA(uint loraId, ModelAssets modelAssets)
    {
        if (_loraData.ContainsKey(loraId)) throw LiteRtLmException.AlreadyExists("LoRA ID already exists");
        var scopedFile = modelAssets.GetOrCreateScopedFile();
        _loraData[loraId] = LoraData.CreateFromScopedFile(scopedFile, ownsFile: true);
    }

    /// <summary>Port of <c>UseLoRA</c>: uses the LoRA of <paramref name="loraId"/> (null: no LoRA), creating its
    /// buffers on its first use.</summary>
    public void UseLoRA(uint? loraId)
    {
        if (loraId is not uint id)
        {
            _currentLoraId = null;
            return;
        }
        if (_loras.ContainsKey(id))
        {
            _currentLoraId = id;
            return;
        }
        if (!_loraData.Remove(id, out var data)) throw LiteRtLmException.NotFound("LoRA ID not found");
        // LoRA::Create takes the data (and disposes it if it fails, like the moved-from unique_ptr upstream).
        _loras[id] = LoRA.Create(data, _compiledModel, _signatureName);
        _currentLoraId = id;
    }

    /// <summary>Port of <c>GetLoRABuffers()</c>: duplicates of the current LoRA's buffers.</summary>
    public Dictionary<string, TensorBuffer> GetLoRABuffers() => GetLoRABuffers(_signatureName);

    /// <summary>Port of <c>GetLoRABuffers(signature_name)</c>.</summary>
    public Dictionary<string, TensorBuffer> GetLoRABuffers(string signatureName) => CurrentLoRA().GetLoRABuffers(signatureName);

    /// <summary>The current LoRA's own buffers of <paramref name="signatureName"/> (not duplicated): see
    /// <see cref="LoRA.GetSignatureBuffers"/>.</summary>
    internal Dictionary<string, TensorBuffer> GetSignatureBuffers(string signatureName) => CurrentLoRA().GetSignatureBuffers(signatureName);

    private LoRA CurrentLoRA()
    {
        if (_currentLoraId is not uint id) throw LiteRtLmException.FailedPrecondition("No LoRA ID is set");
        return _loras.TryGetValue(id, out var lora) ? lora : throw LiteRtLmException.NotFound("LoRA ID not found");
    }

    public void Dispose()
    {
        foreach (var d in _loraData.Values) d.Dispose();
        _loraData.Clear();
        foreach (var l in _loras.Values) l.Dispose();
        _loras.Clear();
        _currentLoraId = null;
    }
}
