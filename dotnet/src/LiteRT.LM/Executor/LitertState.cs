// Port of runtime/executor/litert/state.{h,cc} (HeuristicBasedCreate, GetStateBuffers, CommitRun, Reset) for
// the kInplace and kPingPong allocation policies.
using LiteRT;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LitertState</c>: the KV-cache (and linear-attention state) buffers of a model.</summary>
public sealed class LitertState : IDisposable
{
    public enum AllocationPolicy { Inplace = 0, PingPong = 1, GpuOptimizedInplace = 2 }

    private readonly Dictionary<string, TensorBuffer> _bank1;
    private readonly Dictionary<string, TensorBuffer>? _bank2;
    private readonly HashSet<string> _linearAttention;
    private bool _bank1IsInput = true;

    public int BatchSize { get; }
    public int NumEntries { get; }
    public AllocationPolicy Policy { get; }

    private LitertState(int batchSize, int numEntries, Dictionary<string, TensorBuffer> bank1, Dictionary<string, TensorBuffer>? bank2,
        HashSet<string> linearAttention, AllocationPolicy policy)
    {
        _linearAttention = linearAttention;
        BatchSize = batchSize;
        NumEntries = numEntries;
        _bank1 = bank1;
        _bank2 = bank2;
        Policy = policy;
    }

    public bool Contains(string name) => _bank1.ContainsKey(name);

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
        TensorBuffer CreateBuffer(string name, bool clear)
        {
            var b = compiled.CreateInputBuffer(signatureName, name);
            if (clear) b.AsSpan<byte>().Clear();
            return b;
        }
        var bank1 = new Dictionary<string, TensorBuffer>();
        foreach (var n in keys.Concat(values).Concat(linear)) bank1[n] = CreateBuffer(n, clearKvCacheBeforePrefill);
        Dictionary<string, TensorBuffer>? bank2 = null;
        if (policy == AllocationPolicy.PingPong)
        {
            bank2 = [];
            foreach (var n in bank1.Keys) bank2[n] = TensorBuffer.CreateManaged(compiled.GetOutputTensorType(signatureName, n));
        }
        // Port note: dynamic KV-cache dimensions (ResolveDynamicShape) are not supported yet.
        int contextSize;
        if (mask.Length > 0)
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
        return new LitertState(batchSize, contextSize, bank1, bank2, [.. linear], policy);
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
