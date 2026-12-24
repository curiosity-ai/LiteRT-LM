// Port of runtime/executor/litert/state.{h,cc} (HeuristicBasedCreate, MetadataBasedCreate, GetStateBuffers, SyncShapes,
// Resize, CommitRun, Reset, SelectAndCopyFrom / BroadcastAndCopyFrom between the batch-1 state and the decode state of
// several output heads) for the kInplace and kPingPong allocation policies.
using Litert.Lm.Proto;
using LiteRT;
using StateBufferType = Litert.Lm.Proto.StateBuffer.Types.Type;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LitertState</c>: the KV-cache (and linear-attention state) buffers of a model.</summary>
public sealed class LitertState : IDisposable
{
    public enum AllocationPolicy { Inplace = 0, PingPong = 1, GpuOptimizedInplace = 2 }

    private readonly Dictionary<string, TensorBuffer> _bank1;
    // StateBuffer::dynamic_dim of the bank-1 buffers that have one.
    private readonly Dictionary<string, int> _dynamicDims;
    private readonly Dictionary<string, TensorBuffer>? _bank2;
    // StateBuffer::type of the bank-1 buffers (TYPE_UNSPECIFIED for the heuristic KV caches).
    private readonly Dictionary<string, StateBufferType> _types;
    private bool _bank1IsInput = true;

    public int BatchSize { get; }
    public int NumEntries { get; private set; }
    public AllocationPolicy Policy { get; }

    private LitertState(int batchSize, int numEntries, Dictionary<string, TensorBuffer> bank1, Dictionary<string, TensorBuffer>? bank2,
        Dictionary<string, StateBufferType> types, AllocationPolicy policy, Dictionary<string, int> dynamicDims)
    {
        _dynamicDims = dynamicDims;
        _types = types;
        BatchSize = batchSize;
        NumEntries = numEntries;
        _bank1 = bank1;
        _bank2 = bank2;
        Policy = policy;
    }

    public bool Contains(string name) => _bank1.ContainsKey(name);

    /// <summary>Port of <c>IsLocalOrRecurrentStateBuffer</c>: buffers that later steps overwrite in place (local
    /// ring-buffer KV caches, linear-attention state).</summary>
    private static bool IsLocalOrRecurrentStateBuffer(StateBufferType type) =>
        type is StateBufferType.LocalKeyCache or StateBufferType.LocalValueCache or StateBufferType.LinearAttention;

    private bool IsLocalOrRecurrent(string name) => _types.TryGetValue(name, out var t) && IsLocalOrRecurrentStateBuffer(t);

    /// <summary>Port of <c>IsRewindable</c>: moving the step back undoes runs unless the state has local or recurrent
    /// buffers.</summary>
    public bool IsRewindable => !_types.Values.Any(IsLocalOrRecurrentStateBuffer);

    /// <summary>Port of <c>LitertState::Create</c>: from the executor metadata's state buffers when there is metadata
    /// (MetadataBasedCreate), from the signature's tensor names otherwise (HeuristicBasedCreate).</summary>
    public static LitertState Create(CompiledModel compiled, Model model, string signatureName, ExecutorMetadata? executorMetadata,
        AllocationPolicy policy, int batchSize, bool clearKvCacheBeforePrefill) =>
        executorMetadata is null
            ? Create(compiled, model, signatureName, policy, batchSize, clearKvCacheBeforePrefill)
            : MetadataBasedCreate(compiled, signatureName, executorMetadata, policy, batchSize, clearKvCacheBeforePrefill);

    /// <summary>Port of <c>LitertState::MetadataBasedCreate</c>: the state buffers the executor metadata lists, with
    /// their types; the context size is the smallest sequence size of the global KV caches.</summary>
    private static LitertState MetadataBasedCreate(CompiledModel compiled, string signatureName, ExecutorMetadata executorMetadata,
        AllocationPolicy policy, int batchSize, bool clearKvCacheBeforePrefill)
    {
        if (policy == AllocationPolicy.GpuOptimizedInplace) throw LiteRtLmException.Unimplemented("kGpuOptimizedInplace is not ported.");
        var metas = new List<(string Name, StateBufferType Type, int? DynamicDim)>();
        int? maxSupportedSequenceSize = null;
        foreach (var stateBuffer in executorMetadata.LlmExecutorMetadata?.StateBuffers ?? [])
        {
            var names = new[] { stateBuffer.PrefillInputName, stateBuffer.PrefillOutputName, stateBuffer.DecodeInputName, stateBuffer.DecodeOutputName }
                .Where(n => n.Length > 0).ToList();
            for (int i = 1; i < names.Count; ++i)
                if (names[0] != names[i])
                    throw LiteRtLmException.Internal("Current implementation requires all state names in StateBuffer to be the same: " +
                        $"{names[0]} vs {names[i]}");
            if (names.Count == 0) throw LiteRtLmException.Internal("At least one state name must be defined");
            string inputName = names[0];
            bool isGlobal;
            switch (stateBuffer.Type)
            {
                case StateBufferType.GlobalKeyCache:
                case StateBufferType.GlobalValueCache:
                    isGlobal = true;
                    break;
                case StateBufferType.LocalKeyCache:
                case StateBufferType.LocalValueCache:
                case StateBufferType.LinearAttention:
                    isGlobal = false;
                    break;
                default:
                    throw LiteRtLmException.InvalidArgument($"Unsupported state buffer type: {(int)stateBuffer.Type}");
            }
            // Port note: the C# CompiledModel reports current shapes; a dynamic dimension is read from the shape signature.
            var dimensions = DynamicShapes.GetInputShapeSignature(compiled, signatureName, inputName);
            int? dynamicDim = null;
            if (stateBuffer.HasSequenceAxis)
            {
                int axis = stateBuffer.SequenceAxis;
                if (axis < 0 || axis >= dimensions.Length) throw LiteRtLmException.Internal($"Check failed: invalid sequence axis {axis}");
                if (dimensions[axis] == -1) dynamicDim = axis;
                else if (isGlobal)
                {
                    int seqSize = dimensions[axis];
                    maxSupportedSequenceSize = maxSupportedSequenceSize.HasValue ? Math.Min(maxSupportedSequenceSize.Value, seqSize) : seqSize;
                }
            }
            else if (stateBuffer.Type != StateBufferType.LinearAttention)
                throw LiteRtLmException.Internal("Sequence axis must be defined for state buffers in the current implementation.");
            metas.Add((inputName, stateBuffer.Type, dynamicDim));
        }
        if (metas.Count == 0) throw LiteRtLmException.InvalidArgument("No state buffers found for the current signature");
        var dynamicDims = new Dictionary<string, int>();
        var bank1 = new Dictionary<string, TensorBuffer>();
        var types = new Dictionary<string, StateBufferType>();
        foreach (var (name, type, dynamicDim) in metas)
        {
            if (dynamicDim.HasValue)
            {
                DynamicShapes.ResolveDynamicShape(compiled, signatureName, name, newValue: 1);
                dynamicDims[name] = dynamicDim.Value;
            }
            var b = compiled.CreateInputBuffer(signatureName, name);
            if (clearKvCacheBeforePrefill) b.AsSpan<byte>().Clear();
            bank1[name] = b;
            types[name] = type;
        }
        Dictionary<string, TensorBuffer>? bank2 = null;
        if (policy == AllocationPolicy.PingPong)
        {
            bank2 = [];
            foreach (var (name, _, _) in metas) bank2[name] = TensorBuffer.CreateManaged(compiled.GetOutputTensorType(signatureName, name));
        }
        int contextSize = 1;
        if (dynamicDims.Count == 0) contextSize = maxSupportedSequenceSize ?? int.MaxValue;
        return new LitertState(batchSize, contextSize, bank1, bank2, types, policy, dynamicDims);
    }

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
        var types = bank1.Keys.ToDictionary(n => n, n => linear.Contains(n) ? StateBufferType.LinearAttention : StateBufferType.Unspecified);
        return new LitertState(batchSize, contextSize, bank1, bank2, types, policy, dynamicDims);
    }

    /// <summary>Port of <c>SelectAndCopyFrom</c>: copies the batch entry <paramref name="batchIndex"/> of
    /// <paramref name="other"/> (a state with a larger batch) into this state. The KV caches are laid out as
    /// [batch * X, ...] or [1, batch * X, ...], so an entry is a contiguous block of this state's buffer size.</summary>
    public void SelectAndCopyFrom(LitertState other, int batchIndex)
    {
        if (_bank2 is not null || other._bank2 is not null) throw LiteRtLmException.Internal("Check failed: !bank_2_state_buffers_.has_value()");
        if (other.BatchSize <= BatchSize) throw LiteRtLmException.Internal($"Check failed: {other.BatchSize} > {BatchSize}");
        if (batchIndex >= other.BatchSize) throw LiteRtLmException.Internal($"Check failed: {batchIndex} < {other.BatchSize}");
        if (NumEntries != other.NumEntries) throw LiteRtLmException.Internal($"Check failed: {NumEntries} == {other.NumEntries}");
        foreach (var (name, buffer) in _bank1)
        {
            if (!other._bank1.TryGetValue(name, out var src)) throw LiteRtLmException.Internal($"Check failed: the other state has {name}");
            int size = (int)buffer.PackedSize;
            src.AsSpan<byte>().Slice(batchIndex * size, size).CopyTo(buffer.AsSpan<byte>()[..size]);
        }
    }

    /// <summary>Port of <c>BroadcastAndCopyFrom</c>: copies the batch-1 state <paramref name="other"/> into every batch
    /// entry of this state.</summary>
    public void BroadcastAndCopyFrom(LitertState other)
    {
        if (_bank2 is not null || other._bank2 is not null) throw LiteRtLmException.Internal("Check failed: !bank_2_state_buffers_.has_value()");
        if (other.BatchSize != 1) throw LiteRtLmException.Internal($"Check failed: {other.BatchSize} == 1");
        if (BatchSize <= other.BatchSize) throw LiteRtLmException.Internal($"Check failed: {BatchSize} > {other.BatchSize}");
        if (NumEntries != other.NumEntries) throw LiteRtLmException.Internal($"Check failed: {NumEntries} == {other.NumEntries}");
        foreach (var (name, buffer) in _bank1)
        {
            if (!other._bank1.TryGetValue(name, out var src)) throw LiteRtLmException.Internal($"Check failed: the other state has {name}");
            int srcSize = (int)src.PackedSize;
            var srcBytes = src.AsSpan<byte>()[..srcSize];
            var dst = buffer.AsSpan<byte>();
            for (int i = 0; i < BatchSize; i++) srcBytes.CopyTo(dst.Slice(i * srcSize, srcSize));
        }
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
    /// (local ring-buffer KV caches and the recurrent, linear-attention state).</summary>
    public Dictionary<string, byte[]> CopyLocalOrRecurrentState() =>
        ActiveInputBank.Where(kv => IsLocalOrRecurrent(kv.Key)).ToDictionary(kv => kv.Key, kv => kv.Value.AsSpan<byte>().ToArray());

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
            if (_types.TryGetValue(name, out var t) && t is not (StateBufferType.GlobalKeyCache or StateBufferType.GlobalValueCache
                    or StateBufferType.LocalKeyCache or StateBufferType.LocalValueCache or StateBufferType.Unspecified))
                b.AsSpan<byte>().Clear();
    }

    public void Dispose()
    {
        foreach (var b in _bank1.Values) b.Dispose();
        if (_bank2 != null) foreach (var b in _bank2.Values) b.Dispose();
    }
}
