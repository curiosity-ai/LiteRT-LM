// Port of runtime/executor/vision_litert_compiled_model_executor.{h,cc}, vision/vision_executor_settings.h (the CPU
// settings), vision/vision_executor_utils.{h,cc} (GetVisionExecutorPropertiesFromModelResources) and
// vision/vision_executor_base.h.
//
// Port note: only the CPU backend exists; run options and latency stats are not ported.
using LiteRT.LM.Components;
using LiteRT.LM.Schema;

namespace LiteRT.LM.Executor.Vision;

/// <summary>VisionExecutorSettings (CPU).</summary>
public sealed class VisionExecutorSettings : IExecutorSettingsBase
{
    public Backend EncoderBackend { get; set; } = Backend.Cpu;
    public Backend AdapterBackend { get; set; } = Backend.Cpu;
    public IReadOnlyList<string> EncoderSelectedSignatures { get; set; } = [];
    public IReadOnlyList<string> AdapterSelectedSignatures { get; set; } = [];

    /// <summary>ExecutorSettingsBase's backend: the encoder's.</summary>
    Backend IExecutorSettingsBase.Backend => EncoderBackend;
    public ActivationDataType? ActivationDataType { get; set; }
    public bool EnableMixedPrecision { get; set; }
    public bool Fp16Fp32Accum { get; set; }
    public string CacheDir { get; set; } = "";

    /// <summary>A copy (upstream copies the settings by value).</summary>
    public VisionExecutorSettings Clone() => (VisionExecutorSettings)MemberwiseClone();
}

/// <summary>VisionExecutorProperties.</summary>
public sealed record VisionExecutorProperties(int NumTokensPerImage, int? PatchNumShrinkFactor);

/// <summary>VisionEncoderVariant.</summary>
public sealed record VisionEncoderVariant(string SignatureName, int MaxNumPatches, int NumSoftTokens);

/// <summary>VisionGridSize.</summary>
public readonly record struct VisionGridSize(int Height, int Width);

/// <summary>ExecutorVisionData: the embeddings of one image (and its grid, when known).</summary>
public sealed class ExecutorVisionData(TensorBuffer embeddings)
{
    public TensorBuffer Embeddings { get; } = embeddings;
    /// <summary>Per-layer embeddings of the vision tokens (models whose LLM takes per-layer embeddings without a
    /// per-layer embedding lookup).</summary>
    public TensorBuffer? PerLayerEmbeddings { get; set; }
    public IReadOnlyList<VisionGridSize> VisionGridSizes { get; set; } = [];
}

public sealed class VisionLiteRtCompiledModelExecutor : VisionExecutorBase
{
    internal const string Features = "features";
    internal const string Images = "images";
    internal const string PositionsXy = "positions_xy";
    internal const string Mask = "mask";
    internal const string VisionTemporalFrameInput = "images_t1";
    internal const string VisionLengthPrefix = "vision_";
    private const string VisionAdapterSignaturePrefix = "vision_adapter_";
    // SetCpuOptions(cpu_options, 4): the vision models run on 4 threads.
    private const int CpuThreads = 4;

    private sealed class Submodel(Model model, CompiledModel compiled) : IDisposable
    {
        public Model Model { get; } = model;
        public CompiledModel Compiled { get; } = compiled;
        private readonly Dictionary<int, TensorBuffer[]> _inputs = [];
        private readonly Dictionary<int, TensorBuffer[]> _outputs = [];

        public TensorBuffer[] Inputs(int signature) =>
            _inputs.TryGetValue(signature, out var b) ? b : _inputs[signature] = Compiled.CreateInputBuffers(signature);

        public TensorBuffer[] Outputs(int signature) =>
            _outputs.TryGetValue(signature, out var b) ? b : _outputs[signature] = Compiled.CreateOutputBuffers(signature);

        public void Dispose() => Compiled.Dispose();
    }

    private readonly VisionExecutorSettings _settings;
    private readonly Submodel _encoder;
    private readonly Submodel? _adapter;
    private readonly int[] _expectedInputDimension;
    private readonly VisionExecutorProperties _properties;

    private VisionLiteRtCompiledModelExecutor(VisionExecutorSettings settings, Submodel encoder, Submodel? adapter, int[] expectedInputDimension,
        VisionExecutorProperties properties)
    {
        _settings = settings;
        _encoder = encoder;
        _adapter = adapter;
        _expectedInputDimension = expectedInputDimension;
        _properties = properties;
    }

    /// <summary>Create from a .litertlm file: its tf_lite_vision_encoder section and optional tf_lite_vision_adapter.</summary>
    public static VisionLiteRtCompiledModelExecutor Create(VisionExecutorSettings settings, LiteRT.Environment env, string litertlmPath)
    {
        using var header = LitertlmHeader.Read(litertlmPath);
        Model? Section(string type)
        {
            var s = header.Sections.FirstOrDefault(x => x.DataType == AnySectionDataType.TFLiteModel && x.Items.TryGetValue("model_type", out var t)
                && string.Equals(t as string, type, StringComparison.OrdinalIgnoreCase));
            return s is null ? null : Model.CreateFromFile(litertlmPath, (long)s.BeginOffset, (long)s.Size);
        }
        var encoderModel = Section("tf_lite_vision_encoder") ?? throw LiteRtLmException.NotFound("tf_lite_vision_encoder not found in the model.");
        return Create(settings, env, encoderModel, Section("tf_lite_vision_adapter"));
    }

    /// <summary>Create(settings, env, resources) with the encoder and optional adapter models; <paramref name="resources"/>,
    /// when given, supplies their external weights (SetExternalWeightOptions).</summary>
    public static VisionLiteRtCompiledModelExecutor Create(VisionExecutorSettings settings, LiteRT.Environment env, Model encoderModel, Model? adapterModel,
        ModelResources? resources = null)
    {
        var encoder = CreateSubmodel(env, encoderModel, settings.EncoderBackend, settings.EncoderSelectedSignatures, "encoder", resources,
            "tf_lite_vision_encoder");
        Submodel? adapter = null;
        try
        {
            if (adapterModel is not null)
                adapter = CreateSubmodel(env, adapterModel, settings.AdapterBackend, settings.AdapterSelectedSignatures, "adapter", resources,
                    "tf_lite_vision_adapter");
            var properties = GetVisionExecutorProperties(encoderModel, adapterModel);

            // The expected input dimension of the single-tensor Encode overload (single-signature, single-input encoders).
            int[] expected = [];
            var dims = encoderModel.GetInputTensorType(0, 0).Layout.Dimensions;
            if (encoderModel.NumSignatures == 1 && encoderModel.GetSignature(0).InputNames.Count == 1)
            {
                if (dims.Length == 4)
                {
                    if (dims[3] < 3 || dims[3] > 4)
                        throw LiteRtLmException.FailedPrecondition($"Expected encoder input tensor to have 3 or 4 channels but got {dims[3]}");
                }
                else if (dims.Length != 3)
                    throw LiteRtLmException.FailedPrecondition($"Expected encoder input tensor to have 3 or 4 dimensions, but got {dims.Length}");
                expected = [.. dims];
            }
            return new VisionLiteRtCompiledModelExecutor(settings, encoder, adapter, expected, properties);
        }
        catch
        {
            encoder.Dispose();
            adapter?.Dispose();
            throw;
        }
    }

    private static Submodel CreateSubmodel(LiteRT.Environment env, Model model, Backend backend, IReadOnlyList<string> selected, string role,
        ModelResources? resources, string modelType)
    {
        if (backend is not (Backend.Cpu or Backend.Unspecified)) throw LiteRtLmException.InvalidArgument($"Unsupported {role} backend: {backend}");
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        options.Cpu.NumThreads = CpuThreads;
        // Port note: upstream passes the selected signatures to the runtime so that only those are compiled; the port
        // compiles all signatures and uses only the selected ones.
        _ = selected;
        return new Submodel(model, ExecutorUtils.CompileWithExternalWeights(env, model, options, resources, modelType));
    }

    public VisionExecutorProperties GetVisionExecutorProperties() => _properties;

    /// <summary>GetExpectedInputDimension: the encoder input of the single-tensor Encode (empty for other encoders).</summary>
    public override IReadOnlyList<int> GetExpectedInputDimension() => _expectedInputDimension;

    public IReadOnlyList<VisionEncoderVariant> GetSupportedVariants() =>
        GetVisionEncoderVariants(_encoder.Model, _settings.EncoderSelectedSignatures);

    /// <summary>Encode(input_image_tensor): runs the encoder (and the adapter) on signature 0.</summary>
    public override ExecutorVisionData Encode(TensorBuffer inputImage, CancellationToken cancellation = default)
    {
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
        var encoderInputs = _encoder.Inputs(0);
        var data = inputImage.AsSpan<float>();
        var dst = encoderInputs[0].AsSpan<float>();
        if (data.Length > dst.Length)
            throw LiteRtLmException.InvalidArgument($"The image tensor has {data.Length} values but the encoder input holds {dst.Length}.");
        data.CopyTo(dst);
        if (_adapter is null)
        {
            var encoderOutputs = _encoder.Compiled.CreateOutputBuffers(0);
            Run(_encoder.Compiled, encoderInputs, encoderOutputs, cancellation);
            return new ExecutorVisionData(encoderOutputs[0]);
        }
        var adapterOutputs = _adapter.Compiled.CreateOutputBuffers(0);
        if (adapterOutputs.Length != 1)
            throw LiteRtLmException.Internal($"The Vision Adapter model must have exactly one output buffer but got {adapterOutputs.Length}");
        var features = _encoder.Outputs(0);
        Run(_encoder.Compiled, encoderInputs, features, cancellation);
        Run(_adapter.Compiled, features, adapterOutputs, cancellation);
        return new ExecutorVisionData(adapterOutputs[0]);
    }

    /// <summary>Encode(input_maps): picks the encoder (and adapter) signature for the number of patches of
    /// <c>images</c>, feeds the named inputs, and returns the valid rows of the output.</summary>
    public override ExecutorVisionData Encode(IReadOnlyDictionary<string, TensorBuffer> inputMaps, CancellationToken cancellation = default)
    {
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
        if (!inputMaps.TryGetValue(Images, out var images)) throw LiteRtLmException.InvalidArgument($"{Images} is not found in the input maps.");
        var imageDims = images.TensorType.Layout.Dimensions;
        if (imageDims.Length < 2) throw LiteRtLmException.Internal("Check failed: images_dimensions.size() >= 2");
        int numPatchesFromInput = imageDims[1];
        int encoderSig = GetVitSignatureIndex(_encoder.Model, _properties, numPatchesFromInput, _settings.EncoderSelectedSignatures);
        int? adapterSig = _adapter is null ? null
            : GetVitSignatureIndex(_adapter.Model, _properties, numPatchesFromInput, _settings.AdapterSelectedSignatures);
        var encoderInputs = _encoder.Inputs(encoderSig);
        var encoderSignature = _encoder.Model.GetSignature(encoderSig);
        var signatureInputNames = encoderSignature.InputNames;
        // ValidateTemporalFrameInput.
        if (signatureInputNames.Contains(VisionTemporalFrameInput) && !inputMaps.ContainsKey(VisionTemporalFrameInput))
            throw LiteRtLmException.InvalidArgument($"The vision encoder signature requires a `{VisionTemporalFrameInput}` input (second temporal frame), which was not provided.");

        foreach (var (key, value) in inputMaps)
        {
            int inputIndex = IndexOf(signatureInputNames, key);
            if (inputIndex < 0)
            {
                // Inputs this signature does not consume (e.g. positions_xy) are skipped; the images input of a
                // single-signature model may be unnamed, in which case input 0 is used.
                if (key != Images) continue;
                if (_encoder.Model.NumSignatures > 1) throw LiteRtLmException.InvalidArgument($"FindInputIndex failed for signature: {key}");
                inputIndex = 0;
            }
            var dst = encoderInputs[inputIndex];
            dst.AsBytes().Clear();
            switch (value.TensorType.ElementType)
            {
                case ElementType.Float32:
                {
                    var src = value.AsSpan<float>();
                    var d = dst.AsSpan<float>();
                    if (src.Length > d.Length) throw LiteRtLmException.InvalidArgument($"Input {key} is larger than the encoder input.");
                    src.CopyTo(d);
                    break;
                }
                case ElementType.Int32:
                {
                    // The positions start at -1: the input may be shorter than the encoder input.
                    var d = dst.AsSpan<int>();
                    d.Fill(-1);
                    var src = value.AsSpan<int>();
                    if (src.Length > d.Length) throw LiteRtLmException.InvalidArgument($"Input {key} is larger than the encoder input.");
                    src.CopyTo(d);
                    break;
                }
                default:
                    throw LiteRtLmException.InvalidArgument("Unsupported input tensor type");
            }
        }

        var encoderOutputs = _encoder.Outputs(encoderSig);
        RunSignature(_encoder.Compiled, encoderSig, encoderInputs, encoderOutputs, cancellation);

        int numPatches;
        int maskIndex = IndexOf(encoderSignature.OutputNames, Mask);
        if (maskIndex < 0)
        {
            if (_properties.PatchNumShrinkFactor is not { } shrink)
                throw LiteRtLmException.Internal("patch_num_shrink_factor is not set in the vision executor properties.");
            numPatches = (numPatchesFromInput + shrink - 1) / shrink;
        }
        else if (_adapter is null && inputMaps.TryGetValue(PositionsXy, out var positions) && _properties.PatchNumShrinkFactor is { } shrink)
        {
            var positionsDims = positions.TensorType.Layout.Dimensions;
            if (positionsDims.Length < 2) throw LiteRtLmException.Internal("Check failed: positions_dims.size() >= 2");
            numPatches = (positionsDims[^2] + shrink - 1) / shrink;
        }
        else
        {
            numPatches = 0;
            foreach (byte b in encoderOutputs[maskIndex].AsBytes()) if (b != 0) numPatches++;
        }

        int featuresIndex = IndexOf(encoderSignature.OutputNames, Features);
        if (featuresIndex < 0) throw LiteRtLmException.NotFound($"Output {Features} not found in signature {encoderSignature.Key}.");
        var encoderOutputDims = encoderOutputs[featuresIndex].TensorType.Layout.Dimensions;
        if (encoderOutputDims.Length < 2) throw LiteRtLmException.Internal("Check failed: encoder_output_dimensions.size() >= 2");
        int encoderOutputDim = encoderOutputDims[^1];
        TensorBuffer source = encoderOutputs[featuresIndex];
        int sourceOutputRows = encoderOutputDims[^2];
        int outputDim = encoderOutputDim;

        if (_adapter is not null)
        {
            int a = adapterSig!.Value;
            var adapterInputs = _adapter.Inputs(a);
            var adapterOutputs = _adapter.Outputs(a);
            if (adapterOutputs.Length != 1)
                throw LiteRtLmException.Internal($"The Vision Adapter model must have exactly one output buffer but got {adapterOutputs.Length}");
            var adapterInputNames = _adapter.Model.GetSignature(a).InputNames;
            if (adapterInputNames.Count == 0) throw LiteRtLmException.InvalidArgument("The Vision Adapter model must have at least one input.");
            string featuresInputName = adapterInputNames.Contains(Features) ? Features : adapterInputNames[0];
            int featuresInputIndex = IndexOf(adapterInputNames, featuresInputName);
            var features = encoderOutputs[featuresIndex].AsSpan<float>();
            int toCopy = (int)Math.Min(features.Length, (long)numPatches * encoderOutputDim);
            var dst = adapterInputs[featuresInputIndex];
            if (toCopy * sizeof(float) > dst.PackedSize) throw LiteRtLmException.Internal("Check failed: copy_bytes <= adapter_packed_size");
            var dstFloats = dst.AsSpan<float>();
            features[..toCopy].CopyTo(dstFloats);
            dst.AsBytes()[(toCopy * sizeof(float))..].Clear();
            foreach (string name in adapterInputNames)
            {
                if (name == featuresInputName) continue;
                int encoderOutput = IndexOf(encoderSignature.OutputNames, name);
                if (encoderOutput < 0)
                    throw LiteRtLmException.InvalidArgument($"Vision adapter input '{name}' has no matching encoder output to feed it.");
                var input = adapterInputs[IndexOf(adapterInputNames, name)];
                input.AsBytes().Clear();
                encoderOutputs[encoderOutput].AsSpan<float>().CopyTo(input.AsSpan<float>());
            }
            RunSignature(_adapter.Compiled, a, adapterInputs, adapterOutputs, cancellation);
            var adapterDims = adapterOutputs[0].TensorType.Layout.Dimensions;
            if (adapterDims.Length < 2) throw LiteRtLmException.Internal("Check failed: adapter_output_dimensions.size() >= 2");
            source = adapterOutputs[0];
            sourceOutputRows = adapterDims[^2];
            outputDim = adapterDims[^1];
        }

        // The output keeps the valid rows, capped at the output buffer's capacity.
        int outputRows = Math.Min(numPatches, sourceOutputRows);
        var output = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, outputRows, outputDim])));
        int elements = outputRows * outputDim;
        if (elements > 0) source.AsSpan<float>()[..elements].CopyTo(output.AsSpan<float>());
        var data = new ExecutorVisionData(output);
        if (inputMaps.TryGetValue(PositionsXy, out var positionsXy)
            && ExtractVisionGridSizeFromPositionsXy(positionsXy, outputRows, numPatches, sourceOutputRows, _properties.PatchNumShrinkFactor ?? 1) is { } grid)
            data.VisionGridSizes = [grid];
        return data;
    }

    /// <summary>ExtractVisionGridSizeFromPositionsXy: the (height, width) grid that the valid positions span, when the
    /// positions are at token resolution.</summary>
    internal static VisionGridSize? ExtractVisionGridSizeFromPositionsXy(TensorBuffer positionsXy, int outputRows, int numPatches, int sourceOutputRows,
        int patchNumShrinkFactor)
    {
        if (outputRows <= 0 || numPatches > sourceOutputRows || patchNumShrinkFactor != 1) return null;
        if (positionsXy.TensorType.ElementType != ElementType.Int32) return null;
        var positions = positionsXy.AsSpan<int>();
        int totalPairs = positions.Length / 2;
        if (totalPairs < outputRows) return null;
        int maxX = -1, maxY = -1;
        for (int i = 0; i < totalPairs; i++)
        {
            int x = positions[i * 2], y = positions[i * 2 + 1];
            if (i < outputRows)
            {
                if (x < 0 || y < 0) return null;
                maxX = Math.Max(maxX, x);
                maxY = Math.Max(maxY, y);
            }
            else if (x >= 0 || y >= 0) return null;
        }
        if (maxX >= 0 && maxY >= 0 && ((long)maxY + 1) * ((long)maxX + 1) == outputRows) return new VisionGridSize(maxY + 1, maxX + 1);
        return null;
    }

    private static void RunSignature(CompiledModel model, int signature, TensorBuffer[] inputs, TensorBuffer[] outputs, CancellationToken cancellation)
    {
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
        model.Run(signature, inputs, outputs);
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
    }

    private static void Run(CompiledModel model, TensorBuffer[] inputs, TensorBuffer[] outputs, CancellationToken cancellation)
    {
        // RunCancellable: a cancelled encode fails before (or after) the model runs.
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
        model.Run(0, inputs, outputs);
        if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Vision encoding was cancelled.");
    }

    public override void Dispose()
    {
        _encoder.Dispose();
        _adapter?.Dispose();
    }

    // ---- Signature helpers (vision_litert_compiled_model_executor.cc, vision_executor_utils.cc) ----

    private static int IndexOf(IReadOnlyList<string> names, string name)
    {
        for (int i = 0; i < names.Count; i++) if (names[i] == name) return i;
        return -1;
    }

    /// <summary>GetSignatureTokenLength: dimension -2 of the <c>features</c> output (or output 0).</summary>
    internal static int GetSignatureTokenLength(Model model, int signature)
    {
        var sig = model.GetSignature(signature);
        int output = IndexOf(sig.OutputNames, Features);
        if (output < 0 && sig.OutputNames.Count > 0) output = 0;
        if (output >= 0)
        {
            var dims = model.GetOutputTensorType(signature, output).Layout.Dimensions;
            if (dims.Length >= 2 && dims[^2] > 0) return dims[^2];
        }
        throw LiteRtLmException.InvalidArgument($"Failed to determine token length from output tensor dimensions for signature: {sig.Key}");
    }

    private static bool IsSelectableVitSignature(Signature sig, IReadOnlyList<string> selected) =>
        sig.Key.StartsWith(VisionLengthPrefix, StringComparison.Ordinal) && (selected.Count == 0 || selected.Contains(sig.Key));

    /// <summary>GetSignaturePatchCapacity: dimension 1 of the patchified <c>images</c> input.</summary>
    private static int GetSignaturePatchCapacity(Model model, int signature, bool isSingleSignature)
    {
        var sig = model.GetSignature(signature);
        int input = IndexOf(sig.InputNames, Images);
        if (input < 0 && isSingleSignature && sig.InputNames.Count > 0) input = 0;
        if (input < 0) throw LiteRtLmException.InvalidArgument($"No {Images} input found in signature: {sig.Key}");
        var dims = model.GetInputTensorType(signature, input).Layout.Dimensions;
        if (dims.Length != 3 || dims[1] <= 0)
            throw LiteRtLmException.InvalidArgument($"Failed to determine the number of patches from the {Images} input of signature {sig.Key}: " +
                $"expected a [batch, num_patches, patch_dim] tensor with a positive num_patches, got [{string.Join(", ", dims.ToArray())}]");
        return dims[1];
    }

    /// <summary>GetVisionEncoderVariants: the selectable signatures, by soft token count (stable).</summary>
    public static IReadOnlyList<VisionEncoderVariant> GetVisionEncoderVariants(Model model, IReadOnlyList<string> selected)
    {
        bool single = model.NumSignatures == 1;
        var variants = new List<VisionEncoderVariant>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var sig = model.GetSignature(i);
            if (!single && !IsSelectableVitSignature(sig, selected)) continue;
            int patches = GetSignaturePatchCapacity(model, i, single);
            variants.Add(new VisionEncoderVariant(sig.Key, patches, GetSignatureTokenLength(model, i)));
        }
        return [.. variants.OrderBy(v => v.NumSoftTokens)];
    }

    /// <summary>GetVitSignatureIndex: the shortest selectable signature with at least num_patches / shrink tokens.</summary>
    internal static int GetVitSignatureIndex(Model model, VisionExecutorProperties properties, int numPatches,
        IReadOnlyList<string> selected)
    {
        if (model.NumSignatures == 1) return 0;
        if (properties.PatchNumShrinkFactor is not { } shrink)
            throw LiteRtLmException.InvalidArgument("Multi-signature vision models require patch_num_shrink_factor to be set.");
        int? best = null;
        int bestLength = int.MaxValue, maxAvailable = 0;
        bool found = false;
        int maxNumTokens = numPatches / shrink;
        for (int i = 0; i < model.NumSignatures; i++)
        {
            if (!IsSelectableVitSignature(model.GetSignature(i), selected)) continue;
            found = true;
            int length = GetSignatureTokenLength(model, i);
            maxAvailable = Math.Max(maxAvailable, length);
            if (length >= maxNumTokens && length < bestLength)
            {
                bestLength = length;
                best = i;
            }
        }
        if (best is { } b) return b;
        if (!found) throw LiteRtLmException.InvalidArgument($"No matching signature found with prefix {VisionLengthPrefix}");
        throw LiteRtLmException.InvalidArgument($"No signature found with prefix {VisionLengthPrefix} and length greater than or equal to {maxNumTokens}. " +
            $"This would truncate the input image, please set max_num_tokens to at most {maxAvailable}.");
    }

    private static int AdapterTokenLength(Model adapter, int signature)
    {
        var dims = adapter.GetOutputTensorType(signature, 0).Layout.Dimensions;
        if (dims.Length < 2) throw LiteRtLmException.InvalidArgument($"The adapter output tensor has invalid dimensions: {dims.Length}");
        return dims[^2];
    }

    private static int EncoderTokenLength(Model model, int signature)
    {
        var sig = model.GetSignature(signature);
        int output = IndexOf(sig.OutputNames, Features);
        var dims = model.GetOutputTensorType(signature, output < 0 ? 0 : output).Layout.Dimensions;
        if (dims.Length < 2) throw LiteRtLmException.InvalidArgument($"The encoder output tensor has invalid dimensions: {dims.Length}");
        return dims[^2];
    }

    private static string? EncoderBudgetSuffix(string key) =>
        key.StartsWith(VisionLengthPrefix, StringComparison.Ordinal) && !key.StartsWith(VisionAdapterSignaturePrefix, StringComparison.Ordinal)
            ? key[VisionLengthPrefix.Length..] : null;

    private static string? AdapterBudgetSuffix(string key) =>
        key.StartsWith(VisionAdapterSignaturePrefix, StringComparison.Ordinal) ? key[VisionAdapterSignaturePrefix.Length..] : null;

    /// <summary>SelectMaxBudgetSignaturePair: the encoder signature (paired with an adapter signature by name) with the
    /// largest visual token budget.</summary>
    private static (int EncoderSignature, int NumTokens) SelectMaxBudgetSignaturePair(Model encoderModel, Model? adapterModel)
    {
        int numEncoder = encoderModel.NumSignatures, numAdapter = adapterModel?.NumSignatures ?? 0;
        if (numEncoder <= 1 && numAdapter <= 1)
            return (0, adapterModel is not null ? AdapterTokenLength(adapterModel, 0) : EncoderTokenLength(encoderModel, 0));
        if (adapterModel is null)
        {
            bool hasPrefixed = Enumerable.Range(0, numEncoder).Any(i => EncoderBudgetSuffix(encoderModel.GetSignature(i).Key) is not null);
            (int, int)? best = null;
            for (int i = 0; i < numEncoder; i++)
            {
                if (hasPrefixed && EncoderBudgetSuffix(encoderModel.GetSignature(i).Key) is null) continue;
                int tokens = EncoderTokenLength(encoderModel, i);
                if (best is null || tokens > best.Value.Item2) best = (i, tokens);
            }
            return best ?? throw LiteRtLmException.InvalidArgument("No valid vision encoder signature found.");
        }
        var bySuffix = new Dictionary<string, int>(StringComparer.Ordinal);
        var byKey = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < numEncoder; i++)
        {
            string key = encoderModel.GetSignature(i).Key;
            byKey.TryAdd(key, i);
            if (EncoderBudgetSuffix(key) is { } suffix) bySuffix.TryAdd(suffix, i);
        }
        (int, int)? bestMatched = null;
        for (int j = 0; j < numAdapter; j++)
        {
            string key = adapterModel!.GetSignature(j).Key;
            int adapterTokens = AdapterTokenLength(adapterModel, j);
            int? matched = null;
            if (AdapterBudgetSuffix(key) is { } suffix && bySuffix.TryGetValue(suffix, out int e)) matched = e;
            if (matched is null && byKey.TryGetValue(key, out int k)) matched = k;
            if (matched is null && numAdapter == 1)
                for (int i = 0; i < numEncoder; i++)
                {
                    int t;
                    try { t = EncoderTokenLength(encoderModel, i); }
                    catch (LiteRtLmException) { continue; }
                    if (t == adapterTokens)
                    {
                        matched = i;
                        break;
                    }
                }
            if (matched is { } m && (bestMatched is null || adapterTokens > bestMatched.Value.Item2)) bestMatched = (m, adapterTokens);
        }
        return bestMatched ?? throw LiteRtLmException.InvalidArgument("No matching signature names found between vision encoder and vision adapter.");
    }

    /// <summary>GetVisionExecutorPropertiesFromModelResources.</summary>
    public static VisionExecutorProperties GetVisionExecutorProperties(Model encoderModel, Model? adapterModel)
    {
        var (sigIndex, numTokens) = SelectMaxBudgetSignaturePair(encoderModel, adapterModel);
        int? shrink = null;
        var inputNames = encoderModel.GetSignature(sigIndex).InputNames;
        if (inputNames.Count > 0)
        {
            if (numTokens <= 0) throw LiteRtLmException.FailedPrecondition("Vision encoder num_tokens_per_image must be positive.");
            int positions = IndexOf(inputNames, PositionsXy);
            if (adapterModel is null && positions >= 0)
            {
                var dims = encoderModel.GetInputTensorType(sigIndex, positions).Layout.Dimensions;
                if (dims.Length < 2) throw LiteRtLmException.FailedPrecondition("positions_xy tensor must have at least 2 dimensions.");
                int factor = dims[^2] / numTokens;
                if (factor <= 0) throw LiteRtLmException.FailedPrecondition("Fused vision encoder positions capacity is smaller than num_tokens_per_image.");
                shrink = factor;
            }
            else
            {
                int images = IndexOf(inputNames, Images);
                var dims = encoderModel.GetInputTensorType(sigIndex, images < 0 ? 0 : images).Layout.Dimensions;
                if (dims.Length < 2) throw LiteRtLmException.FailedPrecondition("Vision encoder input tensor must have at least 2 dimensions.");
                shrink = dims[^2] / numTokens;
            }
        }
        return new VisionExecutorProperties(numTokens, shrink);
    }
}
