// Port of runtime/executor/litert/state.{h,cc} (HeuristicBasedCreate, GetStateBuffers, SyncShapes, Resize, CommitRun,
// Reset) for the kInplace and kPingPong allocation policies.
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LitertState</c>: the KV-cache (and linear-attention state) buffers of a model.</summary>
public sealed class LitertState : IDisposable
{
    public enum AllocationPolicy { Inplace = 0, PingPong = 1, GpuOptimizedInplace = 2 }

    private readonly Dictionary<string, TensorBuffer> _bank1;
    // StateBuffer::dynamic_dim of the bank-1 buffers that have one.
    private readonly Dictionary<string, int> _dynamicDims;
    private readonly Dictionary<string, TensorBuffer>? _bank2;
    private readonly HashSet<string> _linearAttention;
    private bool _bank1IsInput = true;

    public int BatchSize { get; }
    public int NumEntries { get; private set; }
    public AllocationPolicy Policy { get; }

    private LitertState(int batchSize, int numEntries, Dictionary<string, TensorBuffer> bank1, Dictionary<string, TensorBuffer>? bank2,
        HashSet<string> linearAttention, AllocationPolicy policy, Dictionary<string, int> dynamicDims)
    {
        _dynamicDims = dynamicDims;
        _linearAttention = linearAttention;
        BatchSize = batchSize;
        NumEntries = numEntries;
        _bank1 = bank1;
        _bank2 = bank2;
        Policy = policy;
    }

    public bool Contains(string name) => _bank1.ContainsKey(name);

    /// <summary>Port of <c>IsRewindable</c>: moving the step back undoes runs unless the state has recurrent
    /// (linear-attention) buffers. Port note: local KV caches are not ported, so only those count.</summary>
    public bool IsRewindable => _linearAttention.Count == 0;

    private Dictionary<string, TensorBuffer> ActiveInputBank => _bank2 != null && !_bank1IsInput ? _bank2 : _bank1;

    /// <summary>Port of <c>LitertState::HeuristicBasedCreate</c> (no executor metadata).</summary>
    public static LitertState Create(CompiledModel compiled, Model model, string signatureName, AllocationPolicy policy, int batchSize,
        bool clearKvCacheBeforePrefill)
    {
        if (policy == AllocationPolicy.GpuOptimizedInplace) throw LiteRtLmException.Unimplemented("kGpuOptimizedInplace is not ported.");
        var sig = model.GetSignature(signatureName);
        var inputNames = sig.InputNames;
        var (kRoot, vRoot) = ExecutorUtils.GetKVCacheRootNames(inputNames, sig.OutputNames);
        var keys = new List<string>();
        var values = new List<string>();
        var linear = new List<string>();
        string mask = "";
        foreach (var n in inputNames)
        {
            if (ExecutorUtils.IsLinearAttentionStateName(n)) linear.Add(n);
            else
            {
                if (n.StartsWith(kRoot, StringComparison.Ordinal)) keys.Add(n);
                if (n.StartsWith(vRoot, StringComparison.Ordinal)) values.Add(n);
            }
            if (n.Contains("mask", StringComparison.Ordinal)) mask = n;
        }
        if (keys.Count == 0 != (values.Count == 0) || (keys.Count == 0 && linear.Count == 0))
            throw LiteRtLmException.FailedPrecondition("No KV cache inputs found.");
        int? kDynamicDim = null, vDynamicDim = null;
        if (keys.Count > 0)
        {
            kDynamicDim = DynamicShapes.GetDynamicDimIndex(compiled, signatureName, keys[0]);
            vDynamicDim = DynamicShapes.GetDynamicDimIndex(compiled, signatureName, values[0]);
            if (kDynamicDim.HasValue != vDynamicDim.HasValue) throw LiteRtLmException.Internal("Check failed: k_dynamic_dim.has_value() == v_dynamic_dim.has_value()");
        }
        var dynamicDims = new Dictionary<string, int>();
        TensorBuffer CreateBuffer(string name, bool clear, int? dynamicDim = null)
        {
            if (dynamicDim.HasValue)
            {
                DynamicShapes.ResolveDynamicShape(compiled, signatureName, name, newValue: 1);
                dynamicDims[name] = dynamicDim.Value;
            }
            var b = compiled.CreateInputBuffer(signatureName, name);
            if (clear) b.AsSpan<byte>().Clear();
            return b;
        }
        var bank1 = new Dictionary<string, TensorBuffer>();
        foreach (var n in keys) bank1[n] = CreateBuffer(n, clearKvCacheBeforePrefill, kDynamicDim);
        foreach (var n in values) bank1[n] = CreateBuffer(n, clearKvCacheBeforePrefill, vDynamicDim);
        foreach (var n in linear) bank1[n] = CreateBuffer(n, clearKvCacheBeforePrefill);
        Dictionary<string, TensorBuffer>? bank2 = null;
        if (policy == AllocationPolicy.PingPong)
        {
            bank2 = [];
            foreach (var n in bank1.Keys) bank2[n] = TensorBuffer.CreateManaged(compiled.GetOutputTensorType(signatureName, n));
        }
        // A dynamic KV cache starts with one entry (Resize grows it).
        int contextSize = 1;
        if (kDynamicDim.HasValue) contextSize = 1;
        else if (mask.Length > 0)
        {
            var dims = compiled.GetInputTensorType(signatureName, mask).Layout.Dimensions;
            if (dims.Length != 4) throw LiteRtLmException.Internal("The attention mask must be 4D.");
            contextSize = dims[3];
        }
        else if (keys.Count > 0)
        {
            var dims = compiled.GetInputTensorType(signatureName, keys[0]).Layout.Dimensions;
            if (dims.Length < 3) throw LiteRtLmException.Internal("The key cache must have at least 3 dimensions.");
            contextSize = dims[2];
        }
        else contextSize = int.MaxValue;
        return new LitertState(batchSize, contextSize, bank1, bank2, [.. linear], policy, dynamicDims);
    }

    /// <summary>Whether the KV cache has a dynamic dimension (a dynamic-shape model).</summary>
    public bool IsDynamic => _dynamicDims.Count > 0;

    /// <summary>Port of <c>LitertState::Resize</c>: grows the dynamic KV cache to <paramref name="numEntries"/> entries,
    /// keeping its contents, and resizes the inputs of <paramref name="signatureName"/> to match.</summary>
    public void Resize(CompiledModel compiled, string signatureName, int numEntries)
    {
        if (_bank2 != null) throw LiteRtLmException.InvalidArgument("Out of place KV cache cannot be resized.");
        if (_dynamicDims.Count == 0) throw LiteRtLmException.InvalidArgument("KV cache is not dynamic and cannot be resized.");
        int entriesToAdd = numEntries - NumEntries;
        if (entriesToAdd <= 0) return;
        foreach (var name in _dynamicDims.Keys) DynamicShapes.ResolveDynamicShape(compiled, signatureName, name, numEntries);
        foreach (var (name, dim) in _dynamicDims)
        {
            var old = _bank1[name];
            _bank1[name] = DynamicShapes.ResizeTensorBuffer(old, dim, entriesToAdd);
            old.Dispose();
        }
        NumEntries = numEntries;
    }

    /// <summary>Port of <c>LitertState::SyncShapes</c>: resizes the dynamic state inputs of
    /// <paramref name="signatureName"/> to the current number of entries (GetStateBuffers does it before every run).</summary>
    public void SyncShapes(CompiledModel compiled, string signatureName)
    {
        foreach (var name in _dynamicDims.Keys) DynamicShapes.ResolveDynamicShape(compiled, signatureName, name, NumEntries);
    }

    /// <summary>Port of <c>GetStateBuffers</c>: the buffers the next run reads and writes (it does not commit).</summary>
    public void AddStateBuffers(Dictionary<string, TensorBuffer> inputs, Dictionary<string, TensorBuffer> outputs)
    {
        var input = ActiveInputBank;
        var output = _bank2 == null ? input : _bank1IsInput ? _bank2 : _bank1;
        foreach (var (name, buffer) in input) inputs[name] = buffer;
        foreach (var (name, buffer) in output) outputs[name] = buffer;
    }

    /// <summary>Port of <c>CommitRun</c>: with two banks, the one just written now holds the state.</summary>
    public void CommitRun()
    {
        if (_bank2 != null) _bank1IsInput = !_bank1IsInput;
    }

    /// <summary>Port of <c>GetCurrentBuffer</c>.</summary>
    public TensorBuffer GetCurrentBuffer(string name) =>
        ActiveInputBank.TryGetValue(name, out var b) ? b : throw LiteRtLmException.NotFound($"The state has no tensor {name}.");

    /// <summary>Port of <c>CloneState</c>: a copy of the buffers that hold the state.</summary>
    public Dictionary<string, byte[]> CloneActive() => ActiveInputBank.ToDictionary(kv => kv.Key, kv => kv.Value.AsSpan<byte>().ToArray());

    /// <summary>Port of <c>RestoreState</c>: copies a <see cref="CloneActive"/> snapshot back.</summary>
    public void RestoreActive(Dictionary<string, byte[]> snapshot)
    {
        foreach (var (name, buffer) in ActiveInputBank)
        {
            if (!snapshot.TryGetValue(name, out var bytes)) throw LiteRtLmException.Internal($"The saved state has no tensor {name}.");
            bytes.CopyTo(buffer.AsSpan<byte>());
        }
    }

    /// <summary>Port of <c>CopyLocalOrRecurrentState</c>: a copy of the buffers that later steps overwrite in place
    /// (the recurrent, linear-attention state; the port has no local KV caches).</summary>
    public Dictionary<string, byte[]> CopyLocalOrRecurrentState() =>
        ActiveInputBank.Where(kv => _linearAttention.Contains(kv.Key)).ToDictionary(kv => kv.Key, kv => kv.Value.AsSpan<byte>().ToArray());

    /// <summary>Port of <c>RestoreLocalOrRecurrentState</c>.</summary>
    public void RestoreLocalOrRecurrentState(Dictionary<string, byte[]> snapshot)
    {
        var bank = ActiveInputBank;
        foreach (var (name, bytes) in snapshot)
        {
            if (!bank.TryGetValue(name, out var buffer)) throw LiteRtLmException.Internal($"Missing state buffer: {name}");
            bytes.CopyTo(buffer.AsSpan<byte>());
        }
    }

    /// <summary>Port of <c>LitertState::Clear</c>: zeroes every state buffer.</summary>
    public void Clear()
    {
        foreach (var b in _bank1.Values) b.AsSpan<byte>().Clear();
        if (_bank2 != null) foreach (var b in _bank2.Values) b.AsSpan<byte>().Clear();
    }

    /// <summary>
    /// Port of <c>LitertState::Reset</c>: only recurrent (linear-attention) state needs zeroing for a new
    /// sequence, as KV caches are masked by position from step 0; for ping-pong only the bank read next.
    /// </summary>
    public void Reset()
    {
        foreach (var (name, b) in ActiveInputBank)
            if (_linearAttention.Contains(name)) b.AsSpan<byte>().Clear();
    }

    public void Dispose()
    {
        foreach (var b in _bank1.Values) b.Dispose();
        if (_bank2 != null) foreach (var b in _bank2.Values) b.Dispose();
    }
}
