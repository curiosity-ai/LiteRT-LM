// Port of runtime/executor/audio_litert_compiled_model_executor.{h,cc}, audio/audio_executor_utils.{h,cc}
// (GetAudioExecutorPropertiesFromModelResources) and the CPU part of audio/audio_executor_settings.h.
//
// Port note: only the CPU backend exists, so the encoder and adapter always use host buffers and upstream's buffer
// sharing between them (ShouldShareProducerBuffer) reduces to copies. LoRA loading (LoraManager) is not ported: the
// LoRA weight inputs stay zero and lora_param_tensor holds the LoRA channel range (lora_util.cc
// InitLoRAParamTensorIfPresent), as upstream leaves them when no LoRA is in use. Run options and latency stats are not
// ported.
using System.Text.RegularExpressions;
using LiteRT.LM.Components;
using LiteRT.LM.Schema;

namespace LiteRT.LM.Executor.Audio;

/// <summary>AudioExecutorSettings (CPU).</summary>
public sealed class AudioExecutorSettings : IExecutorSettingsBase
{
    public Backend Backend { get; set; } = Backend.Cpu;
    public Backend AdapterBackend { get; set; } = Backend.Cpu;
    public int NumThreads { get; set; } = 4;
    public bool AudioBufferingEnabled { get; set; }
    public ActivationDataType? ActivationDataType { get; set; }
    public bool EnableMixedPrecision { get; set; }
    public bool Fp16Fp32Accum { get; set; }
    public string CacheDir { get; set; } = "";

    /// <summary>A copy (upstream copies the settings by value).</summary>
    public AudioExecutorSettings Clone() => (AudioExecutorSettings)MemberwiseClone();
}

/// <summary>AudioExecutorProperties.</summary>
public sealed record AudioExecutorProperties(bool IsStreamingModel, int StreamingChunkSize, int StreamingChunkOverlapSize, int AudioShrinkFactor);

/// <summary>ExecutorAudioData.</summary>
public sealed class ExecutorAudioData
{
    public TensorBuffer? ProjectedAudioEmbeddings { get; set; }
    public TensorBuffer? AudioEmbeddings { get; set; }
    /// <summary>Per-layer embeddings of the audio tokens.</summary>
    public TensorBuffer? PerLayerEmbeddings { get; set; }
    public int ValidTokens { get; set; }
}

/// <summary>AudioStreamingContext: a streaming encoder's state buffers, buffered spectrogram and first-chunk flag.</summary>
public sealed class AudioStreamingContext(Dictionary<string, byte[]> stateBuffers)
{
    internal Dictionary<string, byte[]> StateBuffers { get; } = stateBuffers;
    internal List<float> BufferedSpectrogram { get; set; } = [];
    public bool IsFirstChunk { get; set; } = true;

    public AudioStreamingContext Clone() => new(StateBuffers.ToDictionary(kv => kv.Key, kv => (byte[])kv.Value.Clone()))
    {
        BufferedSpectrogram = [.. BufferedSpectrogram],
        IsFirstChunk = IsFirstChunk,
    };
}

public sealed class AudioLiteRtCompiledModelExecutor : AudioExecutorBase
{
    private static readonly string[] AudioInputNames = ["audio", "src_inputs", "segment_values"];
    private const string FeaturesName = "features";
    private const string MaskName = "mask";
    private const string MaskOutName = "mask_out";
    private const string SegmentMaskName = "segment_mask";
    private const string PrevMaskName = "prev_mask";
    private const string PrevPrefix = "prev_";
    private const string FeatureStatesNamePattern = "feature_state";

    private const string LoRAParamTensorName = "lora_param_tensor";

    // runtime/util/lora_util.cc: kLoRAInputNamePattern, IsLoRAInputName, IsLoRABufferInputName.
    // Port note: RE2 FullMatch becomes ^...\z, and \d becomes [0-9] (.NET's \d also matches non-ASCII digits).
    private static readonly Regex LoRAInputNamePattern = new(
        @"^(?:(?:query|key|value|post)_w_prime_(?:left|right)_?[0-9]+|lora_atten_(?:q|k|v|o)_(?:a|b)_prime_weight_[0-9]+|" +
        @"transformer\.layer_[0-9]+\.attn\.(?:q|k|v|attn_vec_einsum)\.w_prime_(?:left|right))\z", RegexOptions.CultureInvariant);

    private static bool IsLoRAInputName(string name) => LoRAInputNamePattern.IsMatch(name);

    private static bool IsLoRABufferInputName(string name) => IsLoRAInputName(name) || name == LoRAParamTensorName;

    /// <summary>lora_util.cc ComputeLoRAParamTensorEnd: the largest non-rank extent of the LoRA inputs.</summary>
    private static int ComputeLoRAParamTensorEnd(List<int[]> loraInputDims)
    {
        if (loraInputDims.Count == 0) throw LiteRtLmException.Internal($"{LoRAParamTensorName} is an input but there are no LoRA inputs.");
        int FindSharedRank(int minCandidate)
        {
            int rank = 0;
            foreach (int candidate in loraInputDims[0])
            {
                if (candidate < minCandidate || (rank > 0 && candidate >= rank)) continue;
                if (loraInputDims.All(d => d.Contains(candidate))) rank = candidate;
            }
            return rank;
        }
        int modelRank = FindSharedRank(2);
        if (modelRank == 0) modelRank = FindSharedRank(1);
        if (modelRank <= 0) throw LiteRtLmException.Internal("Could not find a LoRA rank shared by all LoRA inputs.");
        long maxExtent = 0;
        foreach (var dims in loraInputDims)
        {
            if (dims.Length == 0) throw LiteRtLmException.Internal("LoRA input has empty dimensions.");
            long numElements = 1;
            foreach (int dim in dims)
            {
                if (dim <= 0) throw LiteRtLmException.Internal($"LoRA input has non-positive dimension: {dim}");
                numElements *= dim;
            }
            maxExtent = Math.Max(maxExtent, numElements / modelRank);
        }
        if (maxExtent > int.MaxValue) throw LiteRtLmException.Internal("Check failed: max_extent <= int32 max");
        return (int)maxExtent;
    }

    /// <summary>lora_util.cc InitLoRAParamTensorIfPresent / PopulateLoRAParamTensor / FillLoRAParamTensorValues.</summary>
    private static void InitLoRAParamTensorIfPresent(Model model, Dictionary<string, TensorBuffer> inputs)
    {
        if (!inputs.TryGetValue(LoRAParamTensorName, out var paramBuffer)) return;
        var loraDims = new List<int[]>();
        foreach (string name in model.GetSignature(0).InputNames)
            if (IsLoRAInputName(name)) loraDims.Add(model.GetInputTensorType(0, name).Layout.Dimensions.ToArray());
        var bytes = paramBuffer.AsBytes();
        var parameters = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(bytes[..(int)paramBuffer.PackedSize]);
        if (parameters.Length < 2) throw LiteRtLmException.Internal($"Unexpected size of {LoRAParamTensorName}");
        parameters.Fill(ComputeLoRAParamTensorEnd(loraDims));
        parameters[0] = 0;
    }

    private static bool IsStreamingStateBufferName(string name) =>
        name != SegmentMaskName && !AudioInputNames.Contains(name) && !IsLoRABufferInputName(name);

    /// <summary>AudioEncoder: the encoder's compiled model and its named input / output buffers.</summary>
    private sealed class Encoder : IDisposable
    {
        public required CompiledModel Compiled;
        public required string SignatureKey;
        public required bool IsStreaming;
        public required bool AudioBufferingEnabled;
        public readonly List<string> InputNames = [];
        public readonly List<string> OutputNames = [];
        public readonly Dictionary<string, TensorBuffer> Inputs = new(StringComparer.Ordinal);
        public readonly Dictionary<string, TensorBuffer> Outputs = new(StringComparer.Ordinal);
        public string SpectrogramName = "";
        public string? InputMaskName;
        public string? OutputMaskName;
        public List<float> BufferedSpectrogram = [];
        public bool IsFirstChunk = true;

        public TensorBuffer Spectrogram => Inputs[SpectrogramName];
        public TensorBuffer? InputMask => InputMaskName is null ? null : Inputs[InputMaskName];
        public TensorBuffer? OutputMask => OutputMaskName is null ? null : Outputs[OutputMaskName];
        public TensorBuffer Features => Outputs[FeaturesName];

        /// <summary>InitializeBuffers.</summary>
        public void InitializeBuffers(Model model)
        {
            var sig = model.GetSignature(0);
            var inputs = Compiled.CreateInputBuffers(0);
            for (int i = 0; i < sig.InputNames.Count; i++)
            {
                inputs[i].AsBytes().Clear();
                InputNames.Add(sig.InputNames[i]);
                Inputs[sig.InputNames[i]] = inputs[i];
            }
            InitLoRAParamTensorIfPresent(model, Inputs);
            SpectrogramName = AudioInputNames.FirstOrDefault(Inputs.ContainsKey)
                ?? throw LiteRtLmException.InvalidArgument($"The Audio Encoder model must have an audio input buffer with name in {string.Join(", ", AudioInputNames)}");
            var outputs = Compiled.CreateOutputBuffers(0);
            for (int i = 0; i < sig.OutputNames.Count; i++)
            {
                outputs[i].AsBytes().Clear();
                OutputNames.Add(sig.OutputNames[i]);
                Outputs[sig.OutputNames[i]] = outputs[i];
            }
            if (!Outputs.ContainsKey(FeaturesName)) throw LiteRtLmException.InvalidArgument("The Audio Encoder model must have a features output buffer.");
        }

        public void ClearNonLoraInputBuffers(string? skip = null)
        {
            foreach (var (name, buffer) in Inputs)
                if (!IsLoRABufferInputName(name) && name != skip) buffer.AsBytes().Clear();
        }

        /// <summary>Reset: the static encoder clears its inputs; the streaming one also restarts its state.</summary>
        public void Reset()
        {
            if (!IsStreaming)
            {
                ClearNonLoraInputBuffers();
                return;
            }
            ClearNonLoraInputBuffers(PrevMaskName);
            if (Inputs.TryGetValue(PrevMaskName, out var prev)) FillPrevMaskWithOnes(prev);
            BufferedSpectrogram.Clear();
            IsFirstChunk = true;
        }

        /// <summary>SwapInternalStateBuffers: an output named like an input becomes that input for the next chunk.</summary>
        public void SwapInternalStateBuffers()
        {
            foreach (string name in InputNames)
                if (Outputs.TryGetValue(name, out var output))
                {
                    Outputs[name] = Inputs[name];
                    Inputs[name] = output;
                }
        }

        public Dictionary<string, byte[]> BuildStateBuffers(bool copyCurrent)
        {
            var state = new Dictionary<string, byte[]>(StringComparer.Ordinal);
            foreach (var (name, buffer) in Inputs)
            {
                if (!IsStreamingStateBufferName(name)) continue;
                var bytes = new byte[buffer.PackedSize];
                if (copyCurrent) buffer.AsBytes().CopyTo(bytes);
                else if (name == PrevMaskName) Array.Fill(bytes, (byte)1, 0, (int)buffer.TensorType.Layout.NumElements);
                state[name] = bytes;
            }
            return state;
        }

        public void Dispose() => Compiled.Dispose();
    }

    private sealed class Adapter : IDisposable
    {
        public required CompiledModel Compiled;
        public required TensorBuffer[] Inputs;
        public required TensorBuffer[] Outputs;
        public required int FeaturesIndex;
        public int? MaskIndex;
        public void Dispose() => Compiled.Dispose();
    }

    private readonly AudioExecutorSettings _settings;
    private readonly AudioExecutorProperties _properties;
    private readonly Encoder _encoder;
    private readonly Adapter? _adapter;
    private readonly int _sequenceLength, _outputSequenceLength, _spectrogramFeatureDimensions;
    private readonly int _projectedAudioEmbeddingDimensions, _audioEmbeddingDimensions, _encoderShrinkingFactor;

    private AudioLiteRtCompiledModelExecutor(AudioExecutorSettings settings, AudioExecutorProperties properties, Encoder encoder, Adapter? adapter,
        int sequenceLength, int outputSequenceLength, int spectrogramFeatureDimensions, int projectedDims, int audioDims, int shrink)
    {
        _settings = settings;
        _properties = properties;
        _encoder = encoder;
        _adapter = adapter;
        _sequenceLength = sequenceLength;
        _outputSequenceLength = outputSequenceLength;
        _spectrogramFeatureDimensions = spectrogramFeatureDimensions;
        _projectedAudioEmbeddingDimensions = projectedDims;
        _audioEmbeddingDimensions = audioDims;
        _encoderShrinkingFactor = shrink;
    }

    public AudioExecutorProperties GetAudioExecutorProperties() => _properties;

    /// <summary>Create from a .litertlm file: its tf_lite_audio_encoder_hw section and optional tf_lite_audio_adapter.</summary>
    public static AudioLiteRtCompiledModelExecutor Create(AudioExecutorSettings settings, LiteRT.Environment env, string litertlmPath)
    {
        using var header = LitertlmHeader.Read(litertlmPath);
        Model? Section(string type)
        {
            var s = header.Sections.FirstOrDefault(x => x.DataType == AnySectionDataType.TFLiteModel && x.Items.TryGetValue("model_type", out var t)
                && string.Equals(t as string, type, StringComparison.OrdinalIgnoreCase));
            return s is null ? null : Model.CreateFromFile(litertlmPath, (long)s.BeginOffset, (long)s.Size);
        }
        var encoder = Section("tf_lite_audio_encoder_hw") ?? throw LiteRtLmException.NotFound("tf_lite_audio_encoder_hw not found in the model.");
        return Create(settings, env, encoder, Section("tf_lite_audio_adapter"));
    }

    /// <summary>GetAudioExecutorPropertiesFromModelResources.</summary>
    public static AudioExecutorProperties GetAudioExecutorProperties(Model encoderModel, Model? adapterModel)
    {
        var inputNames = encoderModel.GetSignature(0).InputNames;
        bool hasAdapter = adapterModel is not null;
        // IsStreamingEncoder: a prev_* input, or no adapter (such encoders have no internal state).
        bool streaming = inputNames.Any(n => n.Contains(PrevPrefix, StringComparison.Ordinal)) || !hasAdapter;
        string maskName = inputNames.Contains(SegmentMaskName) ? SegmentMaskName : MaskName;
        int inputSequenceLength;
        if (inputNames.Contains(maskName)) inputSequenceLength = (int)encoderModel.GetInputTensorType(0, maskName).Layout.NumElements;
        else
        {
            var dims = encoderModel.GetInputTensorType(0, 0).Layout.Dimensions;
            if (dims.Length < 2) throw LiteRtLmException.InvalidArgument("Input tensor at index 0 must have at least 2 dimensions");
            inputSequenceLength = dims[^2];
        }
        int outputSequenceLength;
        if (hasAdapter) outputSequenceLength = adapterModel!.GetOutputTensorType(0, 0).Layout.Dimensions[^2];
        else if (streaming)
        {
            var dims = encoderModel.GetOutputTensorType(0, FeaturesName).Layout.Dimensions;
            if (dims.Length < 2) throw LiteRtLmException.Internal("Check failed: features dimensions >= 2");
            outputSequenceLength = dims[^2];
        }
        else outputSequenceLength = encoderModel.GetOutputTensorType(0, 0).Layout.Dimensions[^2];
        if (outputSequenceLength <= 0) throw LiteRtLmException.Internal("Check failed: output_sequence_length > 0");
        bool hasFeatureStates = inputNames.Any(n => n.Contains(FeatureStatesNamePattern, StringComparison.Ordinal));
        if (streaming && hasFeatureStates)
        {
            string name = FeatureStatesNamePattern + "_0";
            if (!inputNames.Contains(name)) throw LiteRtLmException.NotFound("The Audio Streaming Encoder model must have a feature_states input buffer.");
            int overlap = (int)encoderModel.GetInputTensorType(0, name).Layout.NumElements;
            return new AudioExecutorProperties(true, inputSequenceLength, overlap, (inputSequenceLength - overlap) / outputSequenceLength);
        }
        return new AudioExecutorProperties(streaming, streaming ? inputSequenceLength : 0, 0, inputSequenceLength / outputSequenceLength);
    }

    private static CompiledModel Compile(LiteRT.Environment env, Model model, Backend backend, int numThreads, string label, ModelResources? resources,
        string modelType)
    {
        if (backend is not (Backend.Cpu or Backend.Unspecified)) throw LiteRtLmException.InvalidArgument($"Unsupported backend for {label}: {backend}");
        if (model.NumSignatures != 1)
            throw LiteRtLmException.InvalidArgument($"The {label} model must have exactly one signature but got {model.NumSignatures}");
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        options.Cpu.NumThreads = numThreads;
        return ExecutorUtils.CompileWithExternalWeights(env, model, options, resources, modelType);
    }

    /// <summary>Create(settings, env, resources); <paramref name="resources"/>, when given, supplies the models' external
    /// weights (SetExternalWeightOptions).</summary>
    public static AudioLiteRtCompiledModelExecutor Create(AudioExecutorSettings settings, LiteRT.Environment env, Model encoderModel, Model? adapterModel,
        ModelResources? resources = null)
    {
        var properties = GetAudioExecutorProperties(encoderModel, adapterModel);
        var encoder = new Encoder
        {
            Compiled = Compile(env, encoderModel, settings.Backend, settings.NumThreads,
                properties.IsStreamingModel ? "Audio Streaming Encoder" : "Audio Static Encoder", resources, "tf_lite_audio_encoder_hw"),
            SignatureKey = encoderModel.GetSignature(0).Key,
            IsStreaming = properties.IsStreamingModel,
            AudioBufferingEnabled = settings.AudioBufferingEnabled,
        };
        Adapter? adapter = null;
        try
        {
            encoder.InitializeBuffers(encoderModel);
            if (properties.IsStreamingModel)
            {
                if (encoder.Inputs.ContainsKey(SegmentMaskName)) encoder.InputMaskName = SegmentMaskName;
                if (encoder.Outputs.ContainsKey(MaskName)) encoder.OutputMaskName = MaskName;
                if (encoder.Inputs.TryGetValue(PrevMaskName, out var prev)) FillPrevMaskWithOnes(prev);
            }
            else
            {
                if (encoder.Inputs.ContainsKey(MaskName)) encoder.InputMaskName = MaskName;
                if (encoder.Outputs.ContainsKey(MaskName)) encoder.OutputMaskName = MaskName;
                else if (encoder.Outputs.ContainsKey(MaskOutName)) encoder.OutputMaskName = MaskOutName;
            }

            if (adapterModel is not null)
            {
                var compiled = Compile(env, adapterModel, settings.AdapterBackend, settings.NumThreads, "Audio Adapter", resources, "tf_lite_audio_adapter");
                var inputs = compiled.CreateInputBuffers(0);
                if (inputs.Length is not (1 or 2))
                {
                    compiled.Dispose();
                    throw LiteRtLmException.InvalidArgument($"The Audio Adapter model must have 1 or 2 input buffers but got {inputs.Length}");
                }
                var outputs = compiled.CreateOutputBuffers(0);
                foreach (var b in inputs) b.AsBytes().Clear();
                foreach (var b in outputs) b.AsBytes().Clear();
                if (outputs.Length != 1)
                {
                    compiled.Dispose();
                    throw LiteRtLmException.InvalidArgument($"The Audio Adapter model must have exactly one output buffer but got {outputs.Length}");
                }
                int? features = null, mask = null;
                var names = adapterModel.GetSignature(0).InputNames;
                for (int i = 0; i < names.Count; i++)
                {
                    if (names[i].Contains(FeaturesName, StringComparison.Ordinal)) features = i;
                    else if (names[i].Contains(MaskName, StringComparison.Ordinal)) mask = i;
                }
                if (features is null)
                {
                    compiled.Dispose();
                    throw LiteRtLmException.InvalidArgument("The Audio Adapter model must have a features input buffer.");
                }
                adapter = new Adapter { Compiled = compiled, Inputs = inputs, Outputs = outputs, FeaturesIndex = features.Value, MaskIndex = mask };
            }

            int sequenceLength;
            if (encoder.InputMask is { } inputMask) sequenceLength = (int)inputMask.TensorType.Layout.NumElements;
            else
            {
                var dims = encoder.Spectrogram.TensorType.Layout.Dimensions;
                if (dims.Length < 2) throw LiteRtLmException.InvalidArgument("Spectrogram tensor must have at least 2 dimensions");
                sequenceLength = dims[^2];
            }
            int spectrogramFeatureDimensions = encoder.Spectrogram.TensorType.Layout.Dimensions[^1];
            var encoderDims = encoder.Features.TensorType.Layout.Dimensions;
            if (encoderDims.Length < 2) throw LiteRtLmException.Internal("Check failed: encoder_dims.size() >= 2");
            int outputSequenceLength = encoderDims[^2];
            int audioDims = encoderDims[^1], projectedDims = audioDims;
            if (adapter is not null)
            {
                var adapterDims = adapter.Outputs[0].TensorType.Layout.Dimensions;
                if (adapterDims.Length < 2) throw LiteRtLmException.Internal("Check failed: adapter_dims.size() >= 2");
                outputSequenceLength = adapterDims[^2];
                projectedDims = adapterDims[^1];
            }
            if (outputSequenceLength <= 0) throw LiteRtLmException.Internal("Check failed: output_sequence_length > 0");
            if (!properties.IsStreamingModel && adapter is not null && encoder.Outputs.Count != adapter.Inputs.Length)
                throw LiteRtLmException.InvalidArgument("The number of output buffers of the audio encoder must be equal to the number of input buffers " +
                    $"of the audio adapter, but got {encoder.Outputs.Count} and {adapter.Inputs.Length}");
            if (adapter is not null)
            {
                if (adapter.MaskIndex is not null && encoder.OutputMask is null)
                    throw LiteRtLmException.InvalidArgument("Audio adapter expects a mask input, but audio encoder does not provide a mask output.");
                var encoderType = encoder.Features.TensorType.ElementType;
                var adapterType = adapter.Inputs[adapter.FeaturesIndex].TensorType.ElementType;
                if (!(encoderType == adapterType || (encoderType == ElementType.Float16 && adapterType == ElementType.Float32)))
                    throw LiteRtLmException.InvalidArgument("Unsupported type mismatch between audio encoder and adapter");
            }
            return new AudioLiteRtCompiledModelExecutor(settings, properties, encoder, adapter, sequenceLength, outputSequenceLength,
                spectrogramFeatureDimensions, projectedDims, audioDims, properties.AudioShrinkFactor);
        }
        catch
        {
            encoder.Dispose();
            adapter?.Dispose();
            throw;
        }
    }

    public override void Reset() => _encoder.Reset();

    // Test accessors (upstream's test fixture is a friend of the executor and reads these members).
    internal Dictionary<string, TensorBuffer> EncoderInputBuffersMap => _encoder.Inputs;
    internal TensorBuffer? EncoderOutputMaskBuffer => _encoder.OutputMask;
    internal TensorBuffer EncoderOutputFeaturesBuffer => _encoder.Features;
    internal TensorBuffer? AdapterMaskBuffer
    {
        get => _adapter?.MaskIndex is { } i ? _adapter.Inputs[i] : null;
        set { if (_adapter?.MaskIndex is { } i && value is not null) _adapter.Inputs[i] = value; }
    }
    internal TensorBuffer AdapterFeaturesBuffer
    {
        get => _adapter!.Inputs[_adapter.FeaturesIndex];
        set => _adapter!.Inputs[_adapter.FeaturesIndex] = value;
    }

    public override void Dispose()
    {
        _encoder.Dispose();
        _adapter?.Dispose();
    }

    // ---- Helpers ----

    private static int GetValidCount(ReadOnlySpan<byte> mask)
    {
        for (int i = mask.Length - 1; i >= 0; i--) if (mask[i] != 0) return i + 1;
        return 0;
    }

    private static void FillOnesWithZeroPadding(TensorBuffer buffer, int numOnes)
    {
        var bytes = buffer.AsBytes();
        if (numOnes > bytes.Length) throw LiteRtLmException.Internal("Check failed: num_ones <= packed_size");
        bytes[..numOnes].Fill(1);
        bytes[numOnes..].Clear();
    }

    private static void FillPrevMaskWithOnes(TensorBuffer buffer) => FillOnesWithZeroPadding(buffer, (int)buffer.TensorType.Layout.NumElements);

    private static int CeilIntDiv(int a, int b) => (a + b - 1) / b;

    private static ReadOnlySpan<byte> MaskBytes(TensorBuffer mask)
    {
        var t = mask.TensorType.ElementType;
        if (t is not (ElementType.Bool or ElementType.UInt8 or ElementType.Int8))
            throw LiteRtLmException.InvalidArgument($"Unexpected tensor element type: {(int)t}");
        return mask.AsBytes()[..(int)mask.TensorType.Layout.NumElements];
    }

    private static ReadOnlySpan<float> Floats(TensorBuffer buffer)
    {
        if (buffer.TensorType.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument($"Unexpected tensor element type: {(int)buffer.TensorType.ElementType}");
        return buffer.AsSpan<float>()[..(int)buffer.TensorType.Layout.NumElements];
    }

    /// <summary>FillEncoderInputBuffers: the spectrogram (fp16 when the model takes it) and the mask, zero padded.</summary>
    private void FillEncoderInputBuffers(ReadOnlySpan<float> spectrogram, ReadOnlySpan<byte> mask, bool hasMask, int numFrames)
    {
        var buffer = _encoder.Spectrogram;
        var bytes = buffer.AsBytes();
        if (buffer.TensorType.ElementType == ElementType.Float16)
        {
            var dst = buffer.AsSpan<Half>();
            if (spectrogram.Length > dst.Length) throw LiteRtLmException.Internal("Check failed: written_bytes <= packed_size");
            for (int i = 0; i < spectrogram.Length; i++) dst[i] = (Half)spectrogram[i];
            bytes[(spectrogram.Length * 2)..].Clear();
        }
        else
        {
            var dst = buffer.AsSpan<float>();
            if (spectrogram.Length > dst.Length) throw LiteRtLmException.Internal("Check failed: written_bytes <= packed_size");
            spectrogram.CopyTo(dst);
            bytes[(spectrogram.Length * 4)..].Clear();
        }
        if (_encoder.InputMask is { } maskBuffer)
        {
            if (hasMask)
            {
                var mb = maskBuffer.AsBytes();
                if (mask.Length > mb.Length) throw LiteRtLmException.Internal("Check failed: written_bytes <= packed_size");
                mask.CopyTo(mb);
                mb[mask.Length..].Clear();
            }
            else FillOnesWithZeroPadding(maskBuffer, numFrames);
        }
    }

    /// <summary>EncodeInternal: one chunk; writes the valid rows into the slices and returns their count.</summary>
    private int EncodeInternal(ReadOnlySpan<float> spectrogram, ReadOnlySpan<byte> mask, bool hasMask, Span<float> projected, Span<float> audio)
    {
        int numFrames = spectrogram.Length / _spectrogramFeatureDimensions;
        FillEncoderInputBuffers(spectrogram, mask, hasMask, numFrames);
        _encoder.Compiled.Run(_encoder.SignatureKey, _encoder.Inputs, _encoder.Outputs);

        int validTokens;
        if (_encoder.OutputMask is { } outputMask)
        {
            var m = MaskBytes(outputMask);
            validTokens = GetValidCount(m);
            if (_adapter?.MaskIndex is { } mi)
            {
                var dst = _adapter.Inputs[mi].AsBytes();
                m.CopyTo(dst);
            }
        }
        else
        {
            int inputValid = hasMask ? GetValidCount(mask) : numFrames;
            validTokens = Math.Min(_outputSequenceLength, CeilIntDiv(inputValid, _encoderShrinkingFactor));
        }
        if (validTokens < 0 || validTokens > _outputSequenceLength) throw LiteRtLmException.Internal("Check failed: chunk_valid_tokens in range");
        if ((long)validTokens * _projectedAudioEmbeddingDimensions > projected.Length)
            throw LiteRtLmException.Internal($"Projected audio embeddings slice too small for {validTokens} valid tokens.");
        if (!audio.IsEmpty && (long)validTokens * _audioEmbeddingDimensions > audio.Length)
            throw LiteRtLmException.Internal($"Audio embeddings slice too small for {validTokens} valid tokens.");

        var encoderOutput = _encoder.Features;
        if (_adapter is not null)
        {
            var adapterInput = _adapter.Inputs[_adapter.FeaturesIndex];
            if (encoderOutput.TensorType.ElementType == ElementType.Float16 && adapterInput.TensorType.ElementType == ElementType.Float32)
            {
                var src = encoderOutput.AsSpan<Half>();
                var dst = adapterInput.AsSpan<float>();
                long n = encoderOutput.TensorType.Layout.NumElements;
                for (int i = 0; i < n; i++) dst[i] = (float)src[i];
            }
            else
            {
                var dst = adapterInput.AsBytes();
                encoderOutput.AsBytes()[..dst.Length].CopyTo(dst);
            }
            if (!audio.IsEmpty) adapterInput.AsSpan<float>()[..(validTokens * _audioEmbeddingDimensions)].CopyTo(audio);
            _adapter.Compiled.Run(0, _adapter.Inputs, _adapter.Outputs);
            _adapter.Outputs[0].AsSpan<float>()[..(validTokens * _projectedAudioEmbeddingDimensions)].CopyTo(projected);
        }
        else
        {
            int total = validTokens * _projectedAudioEmbeddingDimensions;
            if (encoderOutput.TensorType.ElementType == ElementType.Float16)
            {
                var src = encoderOutput.AsSpan<Half>();
                for (int i = 0; i < total; i++) projected[i] = (float)src[i];
            }
            else encoderOutput.AsSpan<float>()[..total].CopyTo(projected);
        }
        if (_encoder.IsStreaming) _encoder.SwapInternalStateBuffers();
        return validTokens;
    }

    /// <summary>Encode(spectrogram, mask).</summary>
    public override ExecutorAudioData Encode(TensorBuffer spectrogram, TensorBuffer mask)
    {
        var specDims = spectrogram.TensorType.Layout.Dimensions;
        var maskDims = mask.TensorType.Layout.Dimensions;
        if (specDims.Length < 2) throw LiteRtLmException.InvalidArgument("Spectrogram tensor must have at least 2 dimensions");
        if (maskDims.Length == 0) throw LiteRtLmException.InvalidArgument("Mask tensor must have at least 1 dimension");
        int specSeqLen = specDims[^2], specFeatureDim = specDims[^1], maskSeqLen = maskDims[^1];
        if (specSeqLen != maskSeqLen)
            throw LiteRtLmException.InvalidArgument($"Spectrogram sequence length ({specSeqLen}) must match mask sequence length ({maskSeqLen})");
        if (specFeatureDim != _spectrogramFeatureDimensions)
            throw LiteRtLmException.InvalidArgument($"Spectrogram feature dimension ({specFeatureDim}) must match model expectation ({_spectrogramFeatureDimensions})");
        var spec = Floats(spectrogram);
        var m = MaskBytes(mask);
        if (spec.Length != specSeqLen * _spectrogramFeatureDimensions || m.Length != maskSeqLen)
            throw LiteRtLmException.InvalidArgument("Spectrogram and mask tensors must hold exactly one sequence.");
        return EncodeSpectrogramData(spec.ToArray(), m.ToArray(), GetValidCount(m));
    }

    /// <summary>Encode(spectrogram).</summary>
    public override ExecutorAudioData Encode(TensorBuffer spectrogram)
    {
        var dims = spectrogram.TensorType.Layout.Dimensions;
        if (dims.Length < 2) throw LiteRtLmException.InvalidArgument($"Spectrogram tensor must have at least 2 dimensions, but got {dims.Length}");
        int specSeqLen = dims[^2], specFeatureDim = dims[^1];
        if (specFeatureDim != _spectrogramFeatureDimensions)
            throw LiteRtLmException.InvalidArgument($"Spectrogram feature dimension ({specFeatureDim}) must match model expectation ({_spectrogramFeatureDimensions})");
        var spec = Floats(spectrogram);
        if (spec.Length != specSeqLen * _spectrogramFeatureDimensions)
            throw LiteRtLmException.InvalidArgument("Spectrogram tensor must hold exactly one sequence.");
        return EncodeSpectrogramData(spec.ToArray(), null, specSeqLen);
    }

    private ExecutorAudioData EncodeSpectrogramData(float[] spectrogram, byte[]? mask, int inputSequenceLength)
    {
        // Frames buffered by the previous call come first.
        if (_encoder.BufferedSpectrogram.Count > 0 && _settings.AudioBufferingEnabled)
        {
            int bufferLength = _encoder.BufferedSpectrogram.Count / _spectrogramFeatureDimensions;
            spectrogram = [.. _encoder.BufferedSpectrogram, .. spectrogram];
            if (mask is not null) mask = [.. Enumerable.Repeat((byte)1, bufferLength), .. mask];
            inputSequenceLength += bufferLength;
            _encoder.BufferedSpectrogram.Clear();
        }
        return EncodeSpecsAndMasks(spectrogram, mask, inputSequenceLength, isFlush: !_settings.AudioBufferingEnabled);
    }

    /// <summary>Flush: encodes the frames a streaming encoder buffered.</summary>
    public override ExecutorAudioData Flush()
    {
        if (_encoder.BufferedSpectrogram.Count == 0 || !_settings.AudioBufferingEnabled || !_encoder.IsStreaming) return new ExecutorAudioData();
        float[] buffered = [.. _encoder.BufferedSpectrogram];
        return EncodeSpecsAndMasks(buffered, null, buffered.Length / _spectrogramFeatureDimensions, isFlush: true);
    }

    private ExecutorAudioData EncodeSpecsAndMasks(float[] spectrogram, byte[]? mask, int totalFrames, bool isFlush)
    {
        int featureDim = _spectrogramFeatureDimensions;
        int windowSize = _sequenceLength, overlap = 0, stride = windowSize;
        if (_encoder.IsStreaming)
        {
            windowSize = _properties.StreamingChunkSize;
            overlap = _properties.StreamingChunkOverlapSize;
            stride = windowSize - overlap;
        }
        if (stride <= 0) throw LiteRtLmException.Internal("Invalid stride size (window_size <= overlap_size).");
        // A streaming encoder buffers frames until it has one full window.
        if (!isFlush && _encoder.IsStreaming && totalFrames < windowSize && _settings.AudioBufferingEnabled)
        {
            _encoder.BufferedSpectrogram.AddRange(spectrogram);
            return new ExecutorAudioData();
        }
        // The first chunk of a stream gets `overlap` masked-out zero frames of left context.
        if (_encoder.IsStreaming && overlap > 0 && totalFrames > 0 && _encoder.IsFirstChunk)
        {
            spectrogram = [.. new float[overlap * featureDim], .. spectrogram];
            mask = mask is not null ? [.. new byte[overlap], .. mask] : [.. new byte[overlap], .. Enumerable.Repeat((byte)1, totalFrames)];
            totalFrames += overlap;
            _encoder.IsFirstChunk = false;
        }
        int n = totalFrames > windowSize ? CeilIntDiv(totalFrames - overlap, stride) : 1;
        int chunkMaxTokens = _outputSequenceLength;
        int maxTokens = n * chunkMaxTokens;
        var projected = new float[maxTokens * _projectedAudioEmbeddingDimensions];
        float[]? audio = _adapter is not null ? new float[maxTokens * _audioEmbeddingDimensions] : null;
        int totalValid = 0, pos = 0;
        while (pos + windowSize <= totalFrames || (isFlush && pos + overlap < totalFrames))
        {
            int chunkLen = Math.Min(windowSize, totalFrames - pos);
            var specSlice = spectrogram.AsSpan(pos * featureDim, chunkLen * featureDim);
            var maskSlice = mask is null ? default : mask.AsSpan(pos, chunkLen);
            int capacity = Math.Min(chunkMaxTokens, maxTokens - totalValid);
            var projectedSlice = projected.AsSpan(totalValid * _projectedAudioEmbeddingDimensions, capacity * _projectedAudioEmbeddingDimensions);
            var audioSlice = audio is null ? Span<float>.Empty : audio.AsSpan(totalValid * _audioEmbeddingDimensions, capacity * _audioEmbeddingDimensions);
            totalValid += EncodeInternal(specSlice, maskSlice, mask is not null, projectedSlice, audioSlice);
            pos += stride;
        }
        if (!isFlush && pos < totalFrames && _encoder.IsStreaming && _settings.AudioBufferingEnabled)
            _encoder.BufferedSpectrogram.AddRange(spectrogram.AsSpan(pos * featureDim).ToArray());
        else _encoder.BufferedSpectrogram.Clear();

        int bufferTokens = Math.Max(1, totalValid);
        var projectedTensor = Tensor(projected, bufferTokens, _projectedAudioEmbeddingDimensions);
        var audioTensor = audio is not null ? Tensor(audio, bufferTokens, _audioEmbeddingDimensions) : Tensor(projected, bufferTokens, _projectedAudioEmbeddingDimensions);
        return new ExecutorAudioData { ProjectedAudioEmbeddings = projectedTensor, AudioEmbeddings = audioTensor, ValidTokens = totalValid };
    }

    private static TensorBuffer Tensor(float[] data, int tokens, int dims)
    {
        var t = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, tokens, dims])));
        data.AsSpan(0, tokens * dims).CopyTo(t.AsSpan<float>());
        return t;
    }

    // ---- Contexts (streaming encoders) ----

    /// <summary>CreateNewContext: a fresh streaming state (prev_mask set to ones); none for static encoders.</summary>
    public AudioStreamingContext CreateNewContext()
    {
        if (!_encoder.IsStreaming) throw LiteRtLmException.Unimplemented("CreateNewContext is only supported for streaming models.");
        return new AudioStreamingContext(_encoder.BuildStateBuffers(copyCurrent: false));
    }

    /// <summary>CloneContext: a copy of the encoder's current streaming state.</summary>
    public AudioStreamingContext CloneContext()
    {
        if (!_encoder.IsStreaming) throw LiteRtLmException.Unimplemented("CloneContext is only supported for streaming models.");
        return new AudioStreamingContext(_encoder.BuildStateBuffers(copyCurrent: true))
        {
            BufferedSpectrogram = _encoder.AudioBufferingEnabled ? [.. _encoder.BufferedSpectrogram] : [],
            IsFirstChunk = _encoder.IsFirstChunk,
        };
    }

    /// <summary>RestoreContext.</summary>
    public void RestoreContext(AudioStreamingContext context)
    {
        if (!_encoder.IsStreaming) throw LiteRtLmException.Unimplemented("RestoreContext is only supported for streaming models.");
        foreach (var (name, bytes) in context.StateBuffers)
        {
            if (!_encoder.Inputs.TryGetValue(name, out var buffer))
                throw LiteRtLmException.InvalidArgument($"The Audio Streaming Encoder model must have a {name} input buffer.");
            if (!IsStreamingStateBufferName(name)) continue;
            // CopyBuffer (common_utils.cc): the snapshot must fit in the destination buffer.
            var dst = buffer.AsBytes();
            if (bytes.Length > buffer.PackedSize || bytes.Length > dst.Length)
                throw new LiteRtLmException(StatusCode.Unknown, $"State buffer {name} of {bytes.Length} bytes does not fit in {buffer.PackedSize} bytes.");
            bytes.CopyTo(dst);
        }
        if (_encoder.AudioBufferingEnabled) _encoder.BufferedSpectrogram = [.. context.BufferedSpectrogram];
        _encoder.IsFirstChunk = context.IsFirstChunk;
    }
}
