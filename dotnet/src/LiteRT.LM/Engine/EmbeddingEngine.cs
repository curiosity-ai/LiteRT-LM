// Port of runtime/engine/embedding_engine.h (EmbeddingOptions, EmbeddingResponse, EmbeddingEngine) and
// runtime/core/embedding_engine_impl.{h,cc} (EmbeddingEngineImpl): embeddings of text, image and audio inputs. The
// inputs get the model's special tokens (BOS / EOS, start / end of image and audio), are tokenized and encoded (images
// and audio by the vision / audio executors, eagerly or on first use), and the embedding executor turns them into one
// vector, optionally truncated and L2-normalized.
// Port notes:
// - CreateStreamingWeights (a DataStream model asset, read section by section with LitertLmStreamingLoader into
//   ModelResourcesStreaming): only the CPU text encoder is ported, so its weights are always read into host memory; a
//   weights stream kept for another backend is dropped when CompileTextEncoder rejects the backend.
// - The LiteRT vision and audio executors of the port do not profile (their StartProfiling / StopProfiling report
//   empty stats), so the engine's executor stats only hold the embedding executor's with them.
// - Errors that upstream returns through LITERT_ASSIGN_OR_RETURN / LITERT_RETURN_IF_ERROR get the status codes of
//   that conversion (LiteRtStatusMacros.Propagate), e.g. FAILED_PRECONDITION becomes INTERNAL, like upstream's.
// - The Pixel CPU affinity setup does not apply.
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Embedding;
using LiteRT.LM.Executor.Vision;
using LiteRT.LM.Util;
using EmbeddingModelType = Litert.Lm.Proto.EmbeddingMetadata.Types.TfLiteModelType;
using EmbeddingModelTypeProto = Litert.Lm.Proto.EmbeddingModelType;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>EmbeddingOptions</c>.</summary>
public sealed record EmbeddingOptions
{
    /// <summary>L2-normalize the output embedding.</summary>
    public bool Normalize { get; init; } = true;

    /// <summary>Insert the BOS, EOS, start / end of image and start / end of audio tokens.</summary>
    public bool InsertSpecialTokens { get; init; } = true;

    /// <summary>How inputs longer than the longest signature are handled.</summary>
    public InputOverflowStrategy InputOverflowStrategy { get; init; } = InputOverflowStrategy.Error;

    /// <summary>The vision soft tokens per image (overrides max_num_patches for this computation).</summary>
    public int? VisionTokensPerImage { get; init; }

    /// <summary>The size to truncate the embedding to (non-negative, at most the default output size).</summary>
    public int? OutputSize { get; init; }
}

/// <summary>Port of <c>EmbeddingResponse</c>.</summary>
public sealed class EmbeddingResponse
{
    public float[] Embedding { get; set; } = [];
    public int InputLength { get; set; }
    public int? TruncatedLength { get; set; }
    public int NumChunks { get; set; } = 1;
}

/// <summary>Port of <c>SelectedVisionSignatureInfo</c>.</summary>
public sealed record SelectedVisionSignatureInfo(IReadOnlyList<string> SignatureNames, IReadOnlyList<int> SignatureLengths, int MaxSignatureLength,
    IReadOnlyList<string> AdapterSignatureNames, IReadOnlyList<int> AdapterSignatureLengths, int MaxNumPatches);

/// <summary>Port of <c>SpecialTokens</c>.</summary>
public sealed class SpecialTokens
{
    public int[] BosTokenIds { get; set; } = [];
    public int[] EosTokenIds { get; set; } = [];
    public int[] StartOfImageTokenIds { get; set; } = [];
    public int[] EndOfImageTokenIds { get; set; } = [];
    public int[] StartOfAudioTokenIds { get; set; } = [];
    public int[] EndOfAudioTokenIds { get; set; } = [];
    public bool HasEndOfVisionModel { get; set; }
    public bool HasEndOfAudioModel { get; set; }
}

/// <summary>Port of <c>EmbeddingEngine</c>.</summary>
public abstract class EmbeddingEngine : IDisposable
{
    /// <summary>Computes the embedding of one request.</summary>
    public abstract EmbeddingResponse ComputeEmbedding(IReadOnlyList<InputData> contents, EmbeddingOptions options);

    /// <summary>Computes the embeddings of a batch of requests.</summary>
    public abstract IReadOnlyList<EmbeddingResponse> ComputeEmbeddingBatch(IReadOnlyList<IReadOnlyList<InputData>> contents, EmbeddingOptions options);

    /// <summary>The benchmark info, or null.</summary>
    public abstract BenchmarkInfo? GetBenchmarkInfo();

    /// <summary>The benchmark info, created (with default parameters) if there is none.</summary>
    public abstract BenchmarkInfo GetMutableBenchmarkInfo();

    /// <summary>The embedding metadata.</summary>
    public abstract EmbeddingMetadata? GetEmbeddingMetadata();

    /// <summary>The text encoder signatures selected at creation, or null.</summary>
    public abstract SelectedSignaturesInfo? GetSelectedTextSignaturesInfo();

    /// <summary>The vision signatures selected (at creation or first image), or null.</summary>
    public abstract SelectedVisionSignatureInfo? GetSelectedVisionSignatureInfo();

    /// <summary>Unloads the vision encoder (requires lazy loading of the multimodal encoders).</summary>
    public virtual void UnloadVisionEncoder() => throw LiteRtLmException.Unimplemented("UnloadVisionEncoder is not implemented.");

    /// <summary>Unloads the audio encoder (requires lazy loading of the multimodal encoders).</summary>
    public virtual void UnloadAudioEncoder() => throw LiteRtLmException.Unimplemented("UnloadAudioEncoder is not implemented.");

    protected virtual void Dispose(bool disposing) { }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}

/// <summary>Port of <c>LazyMultimodalLoadingConfig</c>.</summary>
internal sealed class LazyMultimodalLoadingConfig
{
    public required ModelResources Resources { get; init; }
    public VisionExecutorSettings? VisionExecutorSettings { get; init; }
    public AudioExecutorSettings? AudioExecutorSettings { get; init; }
    public int? VisionTokensPerImage { get; init; }
    public int? MinVisionTokensPerImage { get; init; }
    public int VisionMaxNumPatches { get; init; }
}

/// <summary>Port of <c>EmbeddingEngineImpl</c>.</summary>
public sealed class EmbeddingEngineImpl : EmbeddingEngine
{
    private const string MarkVisionExecutor = "vision_executor";
    private const string MarkImagePreprocessor = "image_preprocessor";
    private const string MarkAudioExecutor = "audio_executor";
    private const string MarkAudioPreprocessor = "audio_preprocessor";

    /// <summary>Port of <c>kMaxTextRequestsPerExecutorBatch</c>.</summary>
    public const int MaxTextRequestsPerExecutorBatch = 64;

    private readonly LiteRT.Environment _env;
    private readonly Tokenizer.Tokenizer? _tokenizer;
    private readonly EmbeddingExecutorBase _embeddingExecutor;
    private VisionExecutorBase? _visionExecutor;
    private AudioExecutorBase? _audioExecutor;
    private BenchmarkInfo? _benchmarkInfo;
    private readonly SpecialTokens _specialTokens;
    private readonly ImagePreprocessor? _imagePreprocessor;
    private readonly ImagePreprocessParameter? _imagePreprocessParameter;
    private readonly AudioPreprocessor? _audioPreprocessor;
    private readonly EmbeddingMetadata? _metadata;
    private readonly SelectedSignaturesInfo? _selectedTextSignaturesInfo;
    private SelectedVisionSignatureInfo? _selectedVisionSignatureInfo;
    private readonly LazyMultimodalLoadingConfig? _lazyMultimodalLoadingConfig;
    // The resources and environment the engine owns (all the models of the executors).
    private ModelResources? _ownedResources;
    private LiteRT.Environment? _ownedEnvironment;

    /// <summary>Port of the <c>EmbeddingEngineImpl</c> constructor.</summary>
    public EmbeddingEngineImpl(LiteRT.Environment env, Tokenizer.Tokenizer? tokenizer, EmbeddingExecutorBase embeddingExecutor,
        VisionExecutorBase? visionExecutor = null, AudioExecutorBase? audioExecutor = null,
        BenchmarkInfo? benchmarkInfo = null, SpecialTokens? specialTokens = null, ImagePreprocessor? imagePreprocessor = null,
        ImagePreprocessParameter? imagePreprocessParameter = null, AudioPreprocessor? audioPreprocessor = null, EmbeddingMetadata? metadata = null,
        SelectedSignaturesInfo? selectedTextSignaturesInfo = null, SelectedVisionSignatureInfo? selectedVisionSignatureInfo = null)
        : this(env, tokenizer, embeddingExecutor, visionExecutor, audioExecutor, benchmarkInfo, specialTokens, imagePreprocessor,
            imagePreprocessParameter, audioPreprocessor, metadata, selectedTextSignaturesInfo, selectedVisionSignatureInfo, null) { }

    private EmbeddingEngineImpl(LiteRT.Environment env, Tokenizer.Tokenizer? tokenizer, EmbeddingExecutorBase embeddingExecutor,
        VisionExecutorBase? visionExecutor, AudioExecutorBase? audioExecutor, BenchmarkInfo? benchmarkInfo,
        SpecialTokens? specialTokens, ImagePreprocessor? imagePreprocessor, ImagePreprocessParameter? imagePreprocessParameter,
        AudioPreprocessor? audioPreprocessor, EmbeddingMetadata? metadata, SelectedSignaturesInfo? selectedTextSignaturesInfo,
        SelectedVisionSignatureInfo? selectedVisionSignatureInfo, LazyMultimodalLoadingConfig? lazyMultimodalLoadingConfig)
    {
        _env = env;
        // Like upstream (an OwnedEnvironment moved in), the engine owns the environment.
        _ownedEnvironment = env;
        _tokenizer = tokenizer;
        _embeddingExecutor = embeddingExecutor;
        _visionExecutor = visionExecutor;
        _audioExecutor = audioExecutor;
        _benchmarkInfo = benchmarkInfo;
        _specialTokens = specialTokens ?? new SpecialTokens();
        _imagePreprocessor = imagePreprocessor;
        _imagePreprocessParameter = imagePreprocessParameter;
        _audioPreprocessor = audioPreprocessor;
        _metadata = metadata;
        _selectedTextSignaturesInfo = selectedTextSignaturesInfo;
        _selectedVisionSignatureInfo = selectedVisionSignatureInfo;
        _lazyMultimodalLoadingConfig = lazyMultimodalLoadingConfig;
    }

    // ---------------------------------------------------------------- metadata helpers

    private static int[] TokenUnionToTokenIds(TokenUnion tokenUnion, Tokenizer.Tokenizer tokenizer) =>
        tokenUnion.TokenUnionCase switch
        {
            TokenUnion.TokenUnionOneofCase.TokenIds => [.. tokenUnion.TokenIds.Ids],
            TokenUnion.TokenUnionOneofCase.TokenStr => tokenizer.TextToTokenIds(tokenUnion.TokenStr),
            _ => throw LiteRtLmException.InvalidArgument("Neither token_str nor token_ids is set in TokenUnion."),
        };

    /// <summary>Port of <c>ExtractSpecialTokens</c>.</summary>
    private static SpecialTokens ExtractSpecialTokens(EmbeddingMetadata metadata, Tokenizer.Tokenizer tokenizer)
    {
        var special = new SpecialTokens();
        if (metadata.BosToken is not null) special.BosTokenIds = TokenUnionToTokenIds(metadata.BosToken, tokenizer);
        if (metadata.EosToken is not null) special.EosTokenIds = TokenUnionToTokenIds(metadata.EosToken, tokenizer);
        if (metadata.EmbeddingModelType?.EmbeddingGemmaV2 is { } gemma)
        {
            if (gemma.StartOfImageToken is not null) special.StartOfImageTokenIds = TokenUnionToTokenIds(gemma.StartOfImageToken, tokenizer);
            if (gemma.EndOfImageToken is not null) special.EndOfImageTokenIds = TokenUnionToTokenIds(gemma.EndOfImageToken, tokenizer);
            if (gemma.StartOfAudioToken is not null) special.StartOfAudioTokenIds = TokenUnionToTokenIds(gemma.StartOfAudioToken, tokenizer);
            if (gemma.EndOfAudioToken is not null) special.EndOfAudioTokenIds = TokenUnionToTokenIds(gemma.EndOfAudioToken, tokenizer);
        }
        return special;
    }

    /// <summary>Port of <c>ExtractImagePreprocessParameter</c>.</summary>
    private static ImagePreprocessParameter? ExtractImagePreprocessParameter(EmbeddingMetadata metadata)
    {
        if (metadata.EmbeddingModelType?.EmbeddingGemmaV2 is not { } gemma) return null;
        if (gemma.PatchWidth <= 0 && gemma.PatchHeight <= 0 && gemma.MaxNumPatches <= 0 && gemma.PoolingKernelSize <= 0) return null;
        return new ImagePreprocessParameter
        {
            Patchify = new ImagePreprocessParameter.PatchifyConfig(gemma.PatchWidth, gemma.PatchHeight, gemma.MaxNumPatches,
                gemma.PoolingKernelSize > 0 ? gemma.PoolingKernelSize : 3),
        };
    }

    /// <summary>Port of <c>GetVisionTokensPerImageFromMetadata</c>.</summary>
    private static int? GetVisionTokensPerImageFromMetadata(EmbeddingMetadata metadata)
    {
        if (metadata.EmbeddingModelType?.EmbeddingGemmaV2 is not { MaxNumPatches: > 0 } gemma) return null;
        int poolingKernelSize = gemma.PoolingKernelSize > 0 ? gemma.PoolingKernelSize : 3;
        return gemma.MaxNumPatches / (poolingKernelSize * poolingKernelSize);
    }

    /// <summary>Port of <c>ExtractAudioPreprocessor</c>: the configured MiniAudio preprocessor, or for EmbeddingGemma v2
    /// the default Gemma 4 one.</summary>
    private static AudioPreprocessor? ExtractAudioPreprocessor(EmbeddingMetadata metadata)
    {
        if (metadata.AudioPreprocessor?.PreprocessorCase == Litert.Lm.Proto.AudioPreprocessorConfig.PreprocessorOneofCase.Miniaudio)
        {
            var m = metadata.AudioPreprocessor.Miniaudio;
            var padding = m.FftPaddingType == MiniAudioPreprocessorConfig.Types.FftPaddingType.Center
                ? Components.Preprocessor.AudioPreprocessorConfig.FftPaddingType.Center
                : Components.Preprocessor.AudioPreprocessorConfig.FftPaddingType.Right;
            var config = Components.Preprocessor.AudioPreprocessorConfig.Create(m.SampleRateHz, m.NumChannels, m.FrameLength, m.HopLength,
                m.FftLength, m.InputScale, m.PreEmphasisFactor, m.NumMelBins, m.MelLowHz, m.MelHighHz, m.MelFloor, m.NormalizeMel,
                m.AddFloorToMelBeforeLog, m.SemicausalPadding, m.NonZeroHanning, m.PeriodicHanning, padding, m.SkipMelSpectrogramExtraction);
            return AudioPreprocessorMiniAudio.Create(config);
        }
        // Backward compatibility: EmbeddingGemma v2 without a configured preprocessor uses the Gemma 4 one.
        if (metadata.EmbeddingModelType?.EmbeddingGemmaV2 is { } gemma)
            return AudioPreprocessorMiniAudio.Create(Components.Preprocessor.AudioPreprocessorConfig.CreateDefaultGemma4Config(gemma.SkipMelSpectrogramExtraction));
        return null;
    }

    /// <summary>Port of <c>L2Norm</c>.</summary>
    private static float[] L2Norm(float[] vec)
    {
        float sumSq = 0.0f;
        foreach (float v in vec) sumSq += v * v;
        if (sumSq <= 0.0) return vec;
        float norm = MathF.Sqrt(sumSq);
        var result = (float[])vec.Clone();
        for (int i = 0; i < result.Length; i++) result[i] /= norm;
        return result;
    }

    /// <summary>Port of <c>SelectAndApplyVisionSignatures</c>.</summary>
    private static SelectedVisionSignatureInfo SelectAndApplyVisionSignatures(ModelResources resources, int visionTokensPerImage,
        int? minVisionTokensPerImage, int maxNumPatches, VisionExecutorSettings visionExecutorSettings)
    {
        var encoder = EngineVisionUtils.SelectVisionEncoderSignatures(
            EngineVisionUtils.GetVisionModelSignatures(resources.GetTFLiteModel(EmbeddingModelType.TfLiteVisionEncoder)), visionTokensPerImage,
            minVisionTokensPerImage);
        visionExecutorSettings.EncoderSelectedSignatures = encoder.SignatureNames;
        SelectedSignaturesInfo? adapter = null;
        // SelectVisionAdapterSignatures(resources, ...): no adapter when its signatures cannot be read.
        List<VisionSignatureInfo>? adapterSignatures = null;
        try
        {
            adapterSignatures = EngineVisionUtils.GetVisionModelSignatures(resources.GetTFLiteModel(EmbeddingModelType.TfLiteVisionAdapter));
        }
        catch (LiteRtLmException)
        {
        }
        if (adapterSignatures is { Count: > 0 })
            adapter = EngineVisionUtils.SelectVisionAdapterSignatures(adapterSignatures, visionTokensPerImage, minVisionTokensPerImage);
        if (adapter is not null) visionExecutorSettings.AdapterSelectedSignatures = adapter.SignatureNames;
        return new SelectedVisionSignatureInfo(encoder.SignatureNames, encoder.SignatureLengths, encoder.MaxSignatureLength,
            adapter?.SignatureNames ?? [], adapter?.SignatureLengths ?? [], maxNumPatches);
    }

    /// <summary>Port of <c>ResolveMinVisionTokensPerImage</c>.</summary>
    private static void ResolveMinVisionTokensPerImage(EmbeddingEngineSettings settings, int visionTokensPerImage)
    {
        if (!settings.MinVisionTokensPerImage.HasValue && settings.VisionExecutorSettings is not null &&
            ExecutorSettingsUtil.LoadsSingleVisionSignatureByDefault(settings.VisionExecutorSettings.EncoderBackend))
            settings.MinVisionTokensPerImage = visionTokensPerImage;
        if (settings.MinVisionTokensPerImage is int min && min > visionTokensPerImage)
            throw LiteRtLmException.InvalidArgument($"min_vision_tokens_per_image ({min}) cannot be greater than vision_tokens_per_image ({visionTokensPerImage})");
    }

    /// <summary>Port of <c>ResolveAndValidateSettings</c>.</summary>
    private static void ResolveAndValidateSettings(ModelResources resources, EmbeddingEngineSettings settings, EmbeddingMetadata? metadataFromFile)
    {
        settings.ResolveDefaults(metadataFromFile,
            resources.GetTFLiteModelPreferActivationType(EmbeddingModelType.TfLiteTextEncoder),
            resources.GetTFLiteModelPreferActivationType(EmbeddingModelType.TfLiteVisionEncoder),
            resources.GetTFLiteModelPreferActivationType(EmbeddingModelType.TfLiteAudioEncoderHw));
        settings.Validate(
            resources.GetTFLiteModelBackendConstraint(EmbeddingModelType.TfLiteTextEncoder),
            resources.GetTFLiteModelBackendConstraint(EmbeddingModelType.TfLiteVisionEncoder),
            resources.GetTFLiteModelBackendConstraint(EmbeddingModelType.TfLiteAudioEncoderHw));
    }

    /// <summary>Port of <c>SetTextEncoderSignaturesFromSettings</c>: the text encoder signatures selected by the input
    /// length bounds (null when neither is set, which loads every signature).</summary>
    private static SelectedSignaturesInfo? SetTextEncoderSignaturesFromSettings(ModelResources resources, EmbeddingEngineSettings settings)
    {
        if (!settings.MaxInputLength.HasValue && !settings.MinInputLength.HasValue) return null;
        var info = EmbeddingExecutorUtils.SelectTextEncoderSignatures(resources, settings.MaxInputLength, settings.MinInputLength);
        settings.MainExecutorSettings.SelectedSignatures = info.SignatureNames;
        return info;
    }

    /// <summary>Port of <c>ValidateOutputSize</c>.</summary>
    private static void ValidateOutputSize(int? outputSize, long defaultOutputSize)
    {
        if (outputSize is not int size) return;
        if (size < 0) throw LiteRtLmException.InvalidArgument($"output_size cannot be negative, got: {size}");
        if (size > defaultOutputSize)
            throw LiteRtLmException.InvalidArgument($"output_size cannot be larger than default output embedding size ({defaultOutputSize}), got: {size}");
    }

    /// <summary>Upstream's <c>GetTFLiteModel(model_type).ok()</c>.</summary>
    private static bool HasModel(ModelResources resources, EmbeddingModelType modelType)
    {
        try
        {
            _ = resources.GetTFLiteModel(modelType);
            return true;
        }
        catch (LiteRtLmException)
        {
            return false;
        }
    }

    // ---------------------------------------------------------------- creation

    /// <summary>Port of <c>Create(resources, env, settings, benchmark_info)</c>: without a tokenizer (pre-tokenized
    /// inputs only).</summary>
    public static EmbeddingEngine Create(ModelResources? resources, LiteRT.Environment? env, EmbeddingEngineSettings settings,
        BenchmarkInfo? benchmarkInfo = null) =>
        Create(resources, env, Task.FromResult<Tokenizer.Tokenizer?>(null), settings, benchmarkInfo);

    /// <summary>Port of <c>Create(resources, env, tokenizer, settings, benchmark_info)</c>.</summary>
    public static EmbeddingEngine Create(ModelResources? resources, LiteRT.Environment? env, Tokenizer.Tokenizer? tokenizer,
        EmbeddingEngineSettings settings, BenchmarkInfo? benchmarkInfo = null) =>
        Create(resources, env, Task.FromResult(tokenizer), settings, benchmarkInfo);

    /// <summary>Port of <c>Create(resources, env, tokenizer_future, settings, benchmark_info)</c>: the tokenizer may still
    /// be created on another thread; it is waited for once the executors exist, and always before this returns. Like
    /// upstream (which takes them by unique_ptr), the engine owns <paramref name="resources"/> and
    /// <paramref name="env"/>, which are disposed with it, or when the creation fails.</summary>
    public static EmbeddingEngine Create(ModelResources? resources, LiteRT.Environment? env, Task<Tokenizer.Tokenizer?>? tokenizerTask,
        EmbeddingEngineSettings settings, BenchmarkInfo? benchmarkInfo = null)
    {
        EmbeddingEngineImpl? engine = null;
        try
        {
            if (tokenizerTask is null) throw LiteRtLmException.InvalidArgument("Tokenizer future must be valid.");
            if (resources is null) throw LiteRtLmException.InvalidArgument("ModelResources cannot be null.");
            if (env is null) throw LiteRtLmException.InvalidArgument("OwnedEnvironment cannot be null.");
            engine = CreateCore(resources, env, tokenizerTask, settings, benchmarkInfo);
            engine._ownedResources = resources;
            return engine;
        }
        finally
        {
            // The task creating the tokenizer may borrow the resources: it is waited for on every path.
            try { tokenizerTask?.Wait(); } catch (AggregateException) { }
            if (engine is null)
            {
                resources?.Dispose();
                env?.Dispose();
            }
        }
    }

    private static EmbeddingEngineImpl CreateCore(ModelResources resources, LiteRT.Environment env, Task<Tokenizer.Tokenizer?> tokenizerTask,
        EmbeddingEngineSettings settings, BenchmarkInfo? benchmarkInfo)
    {
        // Resolve and validate first, then read the resolved metadata back out.
        EmbeddingMetadata? metadataFromFile = null;
        try
        {
            metadataFromFile = resources.GetEmbeddingMetadata();
        }
        catch (LiteRtLmException)
        {
        }
        LiteRtStatusMacros.Propagate(() => ResolveAndValidateSettings(resources, settings, metadataFromFile));
        EmbeddingMetadata? metadata = settings.EmbeddingMetadata?.Clone();

        // vision_tokens_per_image defaults to the metadata's.
        if (settings.VisionExecutorSettings is not null && !settings.VisionTokensPerImage.HasValue && metadata is not null &&
            GetVisionTokensPerImageFromMetadata(metadata) is int fromMetadata && fromMetadata > 0)
            settings.VisionTokensPerImage = fromMetadata;

        var selectedTextSignaturesInfo = LiteRtStatusMacros.Propagate(() => SetTextEncoderSignaturesFromSettings(resources, settings));

        bool lazy = settings.LazyLoadMultimodalEncoders;
        // With lazy loading, the model is not read until the first image input.
        bool hasVisionEncoder = !lazy && HasModel(resources, EmbeddingModelType.TfLiteVisionEncoder);
        SelectedVisionSignatureInfo? selectedVisionSignatureInfo = null;
        int visionMaxNumPatches = 0;
        if (settings.VisionTokensPerImage is int visionTokensPerImage)
        {
            if (settings.VisionExecutorSettings is null) throw LiteRtLmException.FailedPrecondition("Vision executor settings are not configured.");
            if (visionTokensPerImage <= 0) throw LiteRtLmException.InvalidArgument($"vision_tokens_per_image must be positive, got: {visionTokensPerImage}");
            LiteRtStatusMacros.Propagate(() => ResolveMinVisionTokensPerImage(settings, visionTokensPerImage));
            int poolingKernelSize = 1;
            if (metadata?.EmbeddingModelType?.EmbeddingGemmaV2 is { } g) poolingKernelSize = g.PoolingKernelSize > 0 ? g.PoolingKernelSize : 3;
            visionMaxNumPatches = visionTokensPerImage * poolingKernelSize * poolingKernelSize;
            metadata ??= new EmbeddingMetadata();
            metadata.EmbeddingModelType ??= new EmbeddingModelTypeProto();
            metadata.EmbeddingModelType.EmbeddingGemmaV2 ??= new EmbeddingGemmaV2();
            metadata.EmbeddingModelType.EmbeddingGemmaV2.MaxNumPatches = visionMaxNumPatches;
            if (poolingKernelSize > 1) metadata.EmbeddingModelType.EmbeddingGemmaV2.PoolingKernelSize = poolingKernelSize;
            // Selecting the signatures reads the vision encoder: deferred to the first image with lazy loading. A model
            // without a vision encoder stays usable for text (upstream logs a warning).
            if (hasVisionEncoder)
                selectedVisionSignatureInfo = LiteRtStatusMacros.Propagate(() => SelectAndApplyVisionSignatures(resources, visionTokensPerImage,
                    settings.MinVisionTokensPerImage, visionMaxNumPatches, settings.VisionExecutorSettings));
        }

        ImagePreprocessParameter? imagePreprocessParameter = null;
        AudioPreprocessor? audioPreprocessor = null;
        if (metadata is not null)
        {
            imagePreprocessParameter = ExtractImagePreprocessParameter(metadata);
            audioPreprocessor = LiteRtStatusMacros.Propagate(() => ExtractAudioPreprocessor(metadata));
        }

        if (settings.IsBenchmarkEnabled && benchmarkInfo is null)
        {
            benchmarkInfo = new BenchmarkInfo(settings.BenchmarkParams!);
            benchmarkInfo.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        }
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Executor);

        VisionLiteRtCompiledModelExecutor? visionExecutor = null;
        AudioLiteRtCompiledModelExecutor? audioExecutor = null;
        EmbeddingLiteRtCompiledModelExecutor? embeddingExecutor = null;
        try
        {
            if (hasVisionEncoder && settings.VisionExecutorSettings is not null)
                visionExecutor = LiteRtStatusMacros.Propagate(() => CreateVisionExecutor(settings.VisionExecutorSettings, env, resources));
            if (!lazy && HasModel(resources, EmbeddingModelType.TfLiteAudioEncoderHw) && settings.AudioExecutorSettings is not null)
                audioExecutor = LiteRtStatusMacros.Propagate(() => CreateAudioExecutor(settings.AudioExecutorSettings, env, resources));
            bool hasEndOfVisionModel = HasModel(resources, EmbeddingModelType.TfLiteEndOfVision);
            bool hasEndOfAudioModel = HasModel(resources, EmbeddingModelType.TfLiteEndOfAudio);
            var imagePreprocessor = imagePreprocessParameter is not null ? new StbImagePreprocessor() : null;
            LazyMultimodalLoadingConfig? lazyConfig = lazy
                ? new LazyMultimodalLoadingConfig
                {
                    Resources = resources,
                    VisionExecutorSettings = settings.VisionExecutorSettings?.Clone(),
                    AudioExecutorSettings = settings.AudioExecutorSettings?.Clone(),
                    VisionTokensPerImage = settings.VisionTokensPerImage,
                    MinVisionTokensPerImage = settings.MinVisionTokensPerImage,
                    VisionMaxNumPatches = visionMaxNumPatches,
                }
                : null;
            embeddingExecutor = LiteRtStatusMacros.Propagate(() => EmbeddingLiteRtCompiledModelExecutor.Create(settings.MainExecutorSettings, env, resources));
            benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Executor);

            // Now that the executors are created, wait for the tokenizer.
            var tokenizer = LiteRtStatusMacros.Propagate(() => tokenizerTask.GetAwaiter().GetResult());
            var specialTokens = metadata is not null && tokenizer is not null
                ? LiteRtStatusMacros.Propagate(() => ExtractSpecialTokens(metadata, tokenizer))
                : new SpecialTokens();
            specialTokens.HasEndOfVisionModel = hasEndOfVisionModel;
            specialTokens.HasEndOfAudioModel = hasEndOfAudioModel;
            benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);
            return new EmbeddingEngineImpl(env, tokenizer, embeddingExecutor, visionExecutor, audioExecutor, benchmarkInfo, specialTokens,
                imagePreprocessor, imagePreprocessParameter, audioPreprocessor, metadata, selectedTextSignaturesInfo, selectedVisionSignatureInfo,
                lazyConfig);
        }
        catch
        {
            embeddingExecutor?.Dispose();
            visionExecutor?.Dispose();
            audioExecutor?.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>VisionLiteRtCompiledModelExecutor::Create(settings, env, resources)</c>.</summary>
    private static VisionLiteRtCompiledModelExecutor CreateVisionExecutor(VisionExecutorSettings settings, LiteRT.Environment env, ModelResources resources) =>
        VisionLiteRtCompiledModelExecutor.Create(settings, env,
            resources.GetTFLiteModel(EmbeddingModelType.TfLiteVisionEncoder) ?? throw LiteRtLmException.Internal("The vision encoder model is null."),
            resources.HasTFLiteModel(EmbeddingModelType.TfLiteVisionAdapter) ? resources.GetTFLiteModel(EmbeddingModelType.TfLiteVisionAdapter) : null);

    /// <summary>Port of <c>AudioLiteRtCompiledModelExecutor::Create(settings, env, resources)</c>.</summary>
    private static AudioLiteRtCompiledModelExecutor CreateAudioExecutor(AudioExecutorSettings settings, LiteRT.Environment env, ModelResources resources) =>
        AudioLiteRtCompiledModelExecutor.Create(settings, env,
            resources.GetTFLiteModel(EmbeddingModelType.TfLiteAudioEncoderHw) ?? throw LiteRtLmException.Internal("The audio encoder model is null."),
            resources.HasTFLiteModel(EmbeddingModelType.TfLiteAudioAdapter) ? resources.GetTFLiteModel(EmbeddingModelType.TfLiteAudioAdapter) : null);

    /// <summary>Port of <c>CreateStreamingWeights</c>: the engine of a .litertlm model read section by section from the
    /// data stream of the main executor settings' model assets. The text encoder (and the embedder) are compiled as soon
    /// as their weights are in host memory; the vision and audio encoders are created eagerly (lazy loading needs the
    /// stream again).</summary>
    public static EmbeddingEngine CreateStreamingWeights(EmbeddingEngineSettings settings)
    {
        // With LazyLoadMultimodalEncoders, upstream logs that the encoders are loaded at creation time.
        var dataStream = settings.MainExecutorSettings.ModelAssets.GetDataStream();
        var loader = new LitertLmStreamingLoader(dataStream);
        loader.LoadHeader();

        EmbeddingMetadata? embeddingMetadata = null;
        Tokenizer.Tokenizer? tokenizer = null;
        LiteRT.Environment? env = null;
        EmbeddingLookupManager? embeddingLookup = null, perLayerEmbeddingLookup = null;
        CompiledTextEncoderInfo? compiledTextEncoderInfo = null;
        SelectedSignaturesInfo? selectedTextSignaturesInfo = null;
        BenchmarkInfo? benchmarkInfo = null;
        if (settings.IsBenchmarkEnabled)
        {
            benchmarkInfo = new BenchmarkInfo(settings.BenchmarkParams!);
            benchmarkInfo.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        }
        var resources = new ModelResourcesStreaming();
        // The stream of the text encoder's TFLiteWeights section, from which its weights are uploaded while it is
        // compiled (not on the CPU).
        DataStream? textEncoderWeightsStream = null;
        VisionLiteRtCompiledModelExecutor? visionExecutor = null;
        AudioLiteRtCompiledModelExecutor? audioExecutor = null;
        EmbeddingLiteRtCompiledModelExecutor? embeddingExecutor = null;

        // The streamed path cannot resolve the settings up front: the metadata they depend on arrives partway through
        // the stream. Run whenever a section feeds into the settings, and before anything reads them.
        void ResolveAndValidate() => ResolveAndValidateSettings(resources, settings, embeddingMetadata);
        LiteRT.Environment Env() => env ??= LiteRT.Environment.Create();

        try
        {
            settings.Validate();
            for (;;)
            {
                var section = loader.GetNextSection();
                if (section is null) break;
                // The section's stream is dropped (its section discarded) at the end of the iteration, unless it is the
                // text encoder's weights stream kept for its compilation.
                var sectionStream = section.DataStream;
                ulong size = section.Section.EndOffset - section.Section.BeginOffset;
                try
                {
                switch (section.Section.DataType)
                {
                    case Schema.AnySectionDataType.None:
                    case Schema.AnySectionDataType.GenericBinaryData:
                    case Schema.AnySectionDataType.Deprecated:
                        // "Skipping non-essential section".
                        break;
                    case Schema.AnySectionDataType.EmbeddingMetadataProto:
                    {
                        var buffer = Engine.ReadSectionIntoHostBuffer(section, "EmbeddingMetadataProto");
                        try
                        {
                            embeddingMetadata = EmbeddingMetadata.Parser.ParseFrom(buffer);
                        }
                        catch (Google.Protobuf.InvalidProtocolBufferException)
                        {
                            throw LiteRtLmException.Internal("Failed to parse EmbeddingMetadataProto");
                        }
                        resources.SetEmbeddingMetadata(embeddingMetadata);
                        ResolveAndValidate();
                        break;
                    }
                    case Schema.AnySectionDataType.SpTokenizer:
                    {
                        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
                        var buffer = Engine.ReadSectionIntoHostBuffer(section, "SP_Tokenizer");
                        tokenizer = Tokenizer.SentencePieceTokenizer.CreateFromBuffer(buffer);
                        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
                        break;
                    }
                    case Schema.AnySectionDataType.HfTokenizerZlib:
                    {
                        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
                        var compressed = Engine.ReadSectionIntoHostBuffer(section, "HF_Tokenizer_Zlib");
                        byte[] json;
                        try
                        {
                            json = Schema.LitertlmReader.DecompressData(compressed);
                        }
                        catch (Schema.LitertlmException e)
                        {
                            throw LiteRtLmException.Internal(e.Message);
                        }
                        tokenizer = Tokenizer.HuggingFaceTokenizer.CreateFromJson(System.Text.Encoding.UTF8.GetString(json));
                        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
                        break;
                    }
                    case Schema.AnySectionDataType.TFLiteModel:
                    {
                        if (section.BufferKey.ModelType is not { } modelTypeStr)
                            throw LiteRtLmException.InvalidArgument("Model type is not set for TFLiteModel section.");
                        var modelType = ParseEmbeddingModelType(modelTypeStr);
                        resources.SetModelBuffer(modelTypeStr, Engine.ReadSectionIntoHostBuffer(section, modelTypeStr));
                        if (modelType == EmbeddingModelType.TfLiteTextEncoder) Env();
                        break;
                    }
                    case Schema.AnySectionDataType.TFLiteWeights:
                    {
                        if (section.BufferKey.ModelType is not { } modelTypeStr)
                            throw LiteRtLmException.InvalidArgument("Model type is not set for TFLiteWeights section.");
                        var modelType = ParseEmbeddingModelType(modelTypeStr);
                        switch (modelType)
                        {
                            case EmbeddingModelType.TfLitePerLayerEmbedder:
                                resources.SetWeightsFromStream(modelType, section.DataStream!, size);
                                break;
                            case EmbeddingModelType.TfLiteEmbedder:
                                resources.SetWeightsFromStream(modelType, section.DataStream!, size);
                                Env();
                                if (HasModel(resources, EmbeddingModelType.TfLiteEmbedder))
                                {
                                    // Port note: the lookups of an earlier embedder weights section are replaced.
                                    embeddingLookup?.Dispose();
                                    perLayerEmbeddingLookup?.Dispose();
                                    (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(Env(), resources);
                                }
                                break;
                            case EmbeddingModelType.TfLiteTextEncoder:
                                // Last chance to resolve the settings: the backend decides how the weights are handed to
                                // the compiler, and compiling below freezes them.
                                ResolveAndValidate();
                                if (settings.MainExecutorSettings.Backend == Backend.Cpu)
                                {
                                    // The CPU backend restores external weights from host memory and cannot consume a
                                    // weights stream, so read them in here.
                                    resources.SetWeightsFromStream(modelType, section.DataStream!, size);
                                }
                                else
                                {
                                    // Kept past this iteration: the stream is dropped once the encoder is compiled.
                                    textEncoderWeightsStream = section.DataStream;
                                }
                                Env();
                                if (HasModel(resources, EmbeddingModelType.TfLiteTextEncoder))
                                {
                                    selectedTextSignaturesInfo = SetTextEncoderSignaturesFromSettings(resources, settings);
                                    compiledTextEncoderInfo = EmbeddingLiteRtCompiledModelExecutor.CompileTextEncoder(settings.MainExecutorSettings, Env(),
                                        resources, TakeStream(ref textEncoderWeightsStream));
                                }
                                break;
                            case EmbeddingModelType.TfLiteVisionEncoder:
                            case EmbeddingModelType.TfLiteVisionAdapter:
                            case EmbeddingModelType.TfLiteAudioEncoderHw:
                            case EmbeddingModelType.TfLiteAudioAdapter:
                                // Vision and audio weights are always stored in host memory before being loaded.
                                resources.SetWeightsFromStream(modelType, section.DataStream!, size);
                                break;
                            default:
                                // No other model is compiled from streamed weights; the section is discarded when its
                                // stream is dropped.
                                break;
                        }
                        break;
                    }
                    default:
                        // "Unhandled section data type".
                        break;
                }
                }
                finally
                {
                    if (!ReferenceEquals(sectionStream, textEncoderWeightsStream)) (sectionStream as IDisposable)?.Dispose();
                }
            }

            // Covers bundles that never hit a resolution point above, e.g. ones without a metadata section.
            ResolveAndValidate();
            if (tokenizer is null) throw LiteRtLmException.InvalidArgument("Tokenizer cannot be null.");
            Env();
            if (embeddingLookup is null) (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(Env(), resources);
            if (compiledTextEncoderInfo is null)
            {
                selectedTextSignaturesInfo ??= SetTextEncoderSignaturesFromSettings(resources, settings);
                compiledTextEncoderInfo = EmbeddingLiteRtCompiledModelExecutor.CompileTextEncoder(settings.MainExecutorSettings, Env(), resources,
                    TakeStream(ref textEncoderWeightsStream));
            }

            // vision_tokens_per_image defaults to the metadata's.
            if (settings.VisionExecutorSettings is not null && !settings.VisionTokensPerImage.HasValue && settings.EmbeddingMetadata is { } md &&
                GetVisionTokensPerImageFromMetadata(md) is int fromMetadata && fromMetadata > 0)
                settings.VisionTokensPerImage = fromMetadata;

            bool hasVisionEncoder = HasModel(resources, EmbeddingModelType.TfLiteVisionEncoder);
            SelectedVisionSignatureInfo? selectedVisionSignatureInfo = null;
            if (settings.VisionTokensPerImage is int visionTokensPerImage)
            {
                if (settings.VisionExecutorSettings is null) throw LiteRtLmException.FailedPrecondition("Vision executor settings are not configured.");
                if (visionTokensPerImage <= 0) throw LiteRtLmException.InvalidArgument($"vision_tokens_per_image must be positive, got: {visionTokensPerImage}");
                LiteRtStatusMacros.Propagate(() => ResolveMinVisionTokensPerImage(settings, visionTokensPerImage));
                int poolingKernelSize = 1;
                if (settings.EmbeddingMetadata?.EmbeddingModelType?.EmbeddingGemmaV2 is { } g) poolingKernelSize = g.PoolingKernelSize > 0 ? g.PoolingKernelSize : 3;
                int maxNumPatches = visionTokensPerImage * poolingKernelSize * poolingKernelSize;
                var metadata = settings.GetMutableEmbeddingMetadata();
                metadata.EmbeddingModelType ??= new EmbeddingModelTypeProto();
                metadata.EmbeddingModelType.EmbeddingGemmaV2 ??= new EmbeddingGemmaV2();
                metadata.EmbeddingModelType.EmbeddingGemmaV2.MaxNumPatches = maxNumPatches;
                if (poolingKernelSize > 1) metadata.EmbeddingModelType.EmbeddingGemmaV2.PoolingKernelSize = poolingKernelSize;
                // The value may come from the model metadata rather than the caller, so a text-only model must still be
                // usable (upstream logs a warning).
                if (hasVisionEncoder)
                    selectedVisionSignatureInfo = LiteRtStatusMacros.Propagate(() => SelectAndApplyVisionSignatures(resources, visionTokensPerImage,
                        settings.MinVisionTokensPerImage, maxNumPatches, settings.VisionExecutorSettings));
            }

            var specialTokens = new SpecialTokens();
            ImagePreprocessParameter? imagePreprocessParameter = null;
            AudioPreprocessor? audioPreprocessor = null;
            if (settings.EmbeddingMetadata is { } resolved)
            {
                specialTokens = LiteRtStatusMacros.Propagate(() => ExtractSpecialTokens(resolved, tokenizer));
                imagePreprocessParameter = ExtractImagePreprocessParameter(resolved);
                audioPreprocessor = LiteRtStatusMacros.Propagate(() => ExtractAudioPreprocessor(resolved));
            }

            benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Executor);
            if (hasVisionEncoder && settings.VisionExecutorSettings is { } visionSettings)
            {
                visionExecutor = LiteRtStatusMacros.Propagate(() => CreateVisionExecutor(visionSettings, Env(), resources));
                // The weights are kept in host memory only on the CPU (the adapter always runs on the CPU).
                if (visionSettings.EncoderBackend != Backend.Cpu) resources.ReleaseWeights(EmbeddingModelType.TfLiteVisionEncoder);
            }
            if (HasModel(resources, EmbeddingModelType.TfLiteAudioEncoderHw) && settings.AudioExecutorSettings is { } audioSettings)
            {
                audioExecutor = LiteRtStatusMacros.Propagate(() => CreateAudioExecutor(audioSettings, Env(), resources));
                if (audioSettings.Backend != Backend.Cpu) resources.ReleaseWeights(EmbeddingModelType.TfLiteAudioEncoderHw);
            }
            specialTokens.HasEndOfVisionModel = HasModel(resources, EmbeddingModelType.TfLiteEndOfVision);
            specialTokens.HasEndOfAudioModel = HasModel(resources, EmbeddingModelType.TfLiteEndOfAudio);
            var imagePreprocessor = imagePreprocessParameter is not null ? new StbImagePreprocessor() : null;

            var info = compiledTextEncoderInfo;
            var lookup = embeddingLookup;
            var perLayerLookup = perLayerEmbeddingLookup;
            embeddingExecutor = LiteRtStatusMacros.Propagate(() =>
                EmbeddingLiteRtCompiledModelExecutor.Create(settings.MainExecutorSettings, Env(), resources, lookup, perLayerLookup, info));
            // The executor owns them now.
            compiledTextEncoderInfo = null;
            embeddingLookup = perLayerEmbeddingLookup = null;
            benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Executor);
            benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);
            var engine = new EmbeddingEngineImpl(Env(), tokenizer, embeddingExecutor, visionExecutor, audioExecutor, benchmarkInfo, specialTokens,
                imagePreprocessor, imagePreprocessParameter, audioPreprocessor, settings.EmbeddingMetadata, selectedTextSignaturesInfo,
                selectedVisionSignatureInfo, null)
            {
                _ownedResources = resources,
            };
            return engine;
        }
        catch
        {
            (textEncoderWeightsStream as IDisposable)?.Dispose();
            embeddingExecutor?.Dispose();
            compiledTextEncoderInfo?.Dispose();
            embeddingLookup?.Dispose();
            perLayerEmbeddingLookup?.Dispose();
            visionExecutor?.Dispose();
            audioExecutor?.Dispose();
            resources.Dispose();
            env?.Dispose();
            throw;
        }

        static DataStream? TakeStream(ref DataStream? stream)
        {
            var taken = stream;
            stream = null;
            return taken;
        }
    }

    /// <summary>Port of <c>ParseEmbeddingModelType</c>: TF_LITE_MODEL_TYPE_UNSPECIFIED for a model type that is not of the
    /// embedding capability.</summary>
    private static EmbeddingModelType ParseEmbeddingModelType(string modelTypeStr) =>
        ModelResources.TryParseTfLiteModelType(modelTypeStr.ToUpperInvariant(), out EmbeddingModelType t) ? t : default;

    /// <summary>Port of <c>Create(settings)</c>: the model resources of the settings' model assets (owned by the engine),
    /// with the tokenizer created on another thread while the executors are.</summary>
    public static EmbeddingEngine Create(EmbeddingEngineSettings settings)
    {
        var modelAssets = settings.MainExecutorSettings.ModelAssets;
        if (modelAssets.HasDataStream) return CreateStreamingWeights(settings);
        var resources = ExecutorUtils.BuildLiteRtCompiledModelResources(modelAssets, settings.MainExecutorSettings.Backend == Backend.Npu);
        BenchmarkInfo? benchmarkInfo = null;
        if (settings.IsBenchmarkEnabled)
        {
            benchmarkInfo = new BenchmarkInfo(settings.BenchmarkParams!);
            benchmarkInfo.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        }
        TimeSpan tokenizerDuration = TimeSpan.Zero;
        var tokenizerTask = Task.Run<Tokenizer.Tokenizer?>(() =>
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            var tokenizer = resources.GetTokenizer() ?? throw LiteRtLmException.InvalidArgument("Tokenizer cannot be null.");
            tokenizerDuration = System.Diagnostics.Stopwatch.GetElapsedTime(start);
            return tokenizer;
        });
        // The engine owns the resources and the environment (disposed by Create on failure).
        var engine = (EmbeddingEngineImpl)Create(resources, LiteRT.Environment.Create(), tokenizerTask, settings, benchmarkInfo);
        if (benchmarkInfo is not null) engine.GetMutableBenchmarkInfo().InitPhaseRecord(BenchmarkInfo.InitPhase.Tokenizer, tokenizerDuration);
        return engine;
    }

    // ---------------------------------------------------------------- lazy multimodal encoders

    /// <summary>Port of <c>EnsureVisionExecutorLoaded</c>.</summary>
    private void EnsureVisionExecutorLoaded()
    {
        if (_visionExecutor is not null) return;
        if (_lazyMultimodalLoadingConfig?.VisionExecutorSettings is not { } visionSettings)
            throw LiteRtLmException.FailedPrecondition("Vision executor is not available for image input.");
        var config = _lazyMultimodalLoadingConfig;
        if (!HasModel(config.Resources, EmbeddingModelType.TfLiteVisionEncoder))
            throw LiteRtLmException.FailedPrecondition("Vision executor is not available for image input: the model does not contain a vision encoder.");
        if (config.VisionTokensPerImage is int tokens && _selectedVisionSignatureInfo is null)
            _selectedVisionSignatureInfo = LiteRtStatusMacros.Propagate(() => SelectAndApplyVisionSignatures(config.Resources, tokens,
                config.MinVisionTokensPerImage, config.VisionMaxNumPatches, visionSettings));
        _visionExecutor = LiteRtStatusMacros.Propagate(() => CreateVisionExecutor(visionSettings, _env, config.Resources));
        // Profiling of this request was started before the executor existed.
        if (_benchmarkInfo is not null) _visionExecutor.StartProfiling();
    }

    /// <summary>Port of <c>EnsureAudioExecutorLoaded</c>.</summary>
    private void EnsureAudioExecutorLoaded()
    {
        if (_audioExecutor is not null) return;
        if (_lazyMultimodalLoadingConfig?.AudioExecutorSettings is not { } audioSettings)
            throw LiteRtLmException.FailedPrecondition("Audio executor is not available for audio input.");
        var config = _lazyMultimodalLoadingConfig;
        if (!HasModel(config.Resources, EmbeddingModelType.TfLiteAudioEncoderHw))
            throw LiteRtLmException.FailedPrecondition("Audio executor is not available for audio input: the model does not contain an audio encoder.");
        _audioExecutor = LiteRtStatusMacros.Propagate(() => CreateAudioExecutor(audioSettings, _env, config.Resources));
        // Profiling of this request was started before the executor existed.
        if (_benchmarkInfo is not null) _audioExecutor.StartProfiling();
    }

    /// <summary>Port of <c>UnloadVisionEncoder</c>.</summary>
    public override void UnloadVisionEncoder()
    {
        if (_lazyMultimodalLoadingConfig?.VisionExecutorSettings is null)
            throw LiteRtLmException.FailedPrecondition("Unloading the vision encoder requires lazy loading of the multimodal encoders " +
                "(EmbeddingEngineSettings::SetLazyLoadMultimodalEncoders) and a configured vision modality, so that the encoder can be reloaded " +
                "on the next image input.");
        _visionExecutor?.Dispose();
        _visionExecutor = null;
    }

    /// <summary>Port of <c>UnloadAudioEncoder</c>.</summary>
    public override void UnloadAudioEncoder()
    {
        if (_lazyMultimodalLoadingConfig?.AudioExecutorSettings is null)
            throw LiteRtLmException.FailedPrecondition("Unloading the audio encoder requires lazy loading of the multimodal encoders " +
                "(EmbeddingEngineSettings::SetLazyLoadMultimodalEncoders) and a configured audio modality, so that the encoder can be reloaded " +
                "on the next audio input.");
        _audioExecutor?.Dispose();
        _audioExecutor = null;
    }

    /// <summary>Whether the vision encoder is loaded (port addition for the lazy loading tests).</summary>
    internal bool IsVisionEncoderLoaded => _visionExecutor is not null;

    /// <summary>Whether the audio encoder is loaded (port addition for the lazy loading tests).</summary>
    internal bool IsAudioEncoderLoaded => _audioExecutor is not null;

    // ---------------------------------------------------------------- embedding

    /// <summary>Port of <c>InsertSpecialTokens</c>.</summary>
    private List<InputData> InsertSpecialTokens(IReadOnlyList<InputData> contents)
    {
        var newContents = new List<InputData>();
        if (_specialTokens.BosTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.BosTokenIds.Clone()));
        foreach (var item in contents)
        {
            switch (item)
            {
                case InputImage image:
                    if (_specialTokens.StartOfImageTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.StartOfImageTokenIds.Clone()));
                    newContents.Add(image.CreateCopy());
                    if (_specialTokens.HasEndOfVisionModel) newContents.Add(new InputImageEnd());
                    else if (_specialTokens.EndOfImageTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.EndOfImageTokenIds.Clone()));
                    break;
                case InputAudio audio:
                    if (_specialTokens.StartOfAudioTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.StartOfAudioTokenIds.Clone()));
                    newContents.Add(audio.CreateCopy());
                    if (_specialTokens.HasEndOfAudioModel) newContents.Add(new InputAudioEnd());
                    else if (_specialTokens.EndOfAudioTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.EndOfAudioTokenIds.Clone()));
                    break;
                default:
                    newContents.Add(item.CreateCopy());
                    break;
            }
        }
        if (_specialTokens.EosTokenIds.Length > 0) newContents.Add(new InputText((int[])_specialTokens.EosTokenIds.Clone()));
        return newContents;
    }

    private ExecutorVisionData EncodeImage(InputImage image)
    {
        _benchmarkInfo?.TimeMarkDelta(MarkVisionExecutor);
        var data = LiteRtStatusMacros.Propagate(() => image.IsTensorBuffer ? _visionExecutor!.Encode(image.Tensor!) : _visionExecutor!.Encode(image.TensorMap!));
        _benchmarkInfo?.TimeMarkDelta(MarkVisionExecutor);
        return data;
    }

    /// <summary>Port of <c>ProcessAndCombineContents</c>.</summary>
    private ExecutorInputs ProcessAndCombineContents(IReadOnlyList<InputData> contents, EmbeddingOptions options)
    {
        if (options.VisionTokensPerImage is int v && v <= 0) throw LiteRtLmException.InvalidArgument($"vision_tokens_per_image must be positive, got: {v}");
        var combined = new List<int>();
        var allImageData = new List<ExecutorVisionData>();
        var allAudioData = new List<ExecutorAudioData>();
        foreach (var content in contents)
        {
            switch (content)
            {
                case InputText text when text.IsTensorBuffer:
                    combined.AddRange(text.GetPreprocessedTextTensor());
                    break;
                case InputText text:
                {
                    if (_tokenizer is null)
                        throw LiteRtLmException.InvalidArgument("Raw text input requires a tokenizer, but no tokenizer was provided.");
                    _benchmarkInfo?.TimeTextToTokenIdsStart();
                    var tokenIds = LiteRtStatusMacros.Propagate(() => _tokenizer.TextToTokenIds(text.GetRawTextString()));
                    if (_benchmarkInfo is not null && _benchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0)
                        Array.Resize(ref tokenIds, _benchmarkInfo.GetBenchmarkParams().NumPrefillTokens);
                    combined.AddRange(tokenIds);
                    _benchmarkInfo?.TimeTextToTokenIdsEnd(tokenIds.Length);
                    break;
                }
                case InputImage image:
                {
                    // Compiles the vision encoder here if it is loaded lazily.
                    EnsureVisionExecutorLoaded();
                    ExecutorVisionData data;
                    if (image.IsTensorBuffer || image.IsTensorBufferMap)
                    {
                        data = EncodeImage(image);
                    }
                    else
                    {
                        if (_imagePreprocessor is null) throw LiteRtLmException.FailedPrecondition("Image preprocessor is not available for raw image input.");
                        if (_imagePreprocessParameter is null)
                            throw LiteRtLmException.FailedPrecondition("Image preprocess parameter is not available for raw image input.");
                        var parameter = _imagePreprocessParameter.Clone();
                        if (options.VisionTokensPerImage is int tokens && parameter.Patchify is { } patchify)
                        {
                            int pooling = Math.Max(patchify.PoolingKernelSize, 1);
                            parameter.Patchify = patchify with { MaxNumPatches = tokens * pooling * pooling };
                        }
                        _benchmarkInfo?.TimeMarkDelta(MarkImagePreprocessor);
                        var preprocessed = LiteRtStatusMacros.Propagate(() => _imagePreprocessor.Preprocess(image, parameter));
                        _benchmarkInfo?.TimeMarkDelta(MarkImagePreprocessor);
                        if (!preprocessed.IsTensorBuffer && !preprocessed.IsTensorBufferMap)
                            throw LiteRtLmException.Internal("Failed to get tensor buffer from preprocessed image.");
                        data = EncodeImage(preprocessed);
                    }
                    var dims = data.Embeddings.TensorType.Layout.Dimensions;
                    combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Vision, dims[^2]));
                    allImageData.Add(data);
                    break;
                }
                case InputImageEnd:
                    combined.Add(MultiModalSpecialTokens.VisionEnd);
                    break;
                case InputAudio audio:
                {
                    // Compiles the audio encoder here if it is loaded lazily.
                    EnsureAudioExecutorLoaded();
                    TensorBuffer spectrogram;
                    if (audio.IsTensorBuffer)
                    {
                        spectrogram = audio.GetPreprocessedAudioTensor();
                    }
                    else
                    {
                        if (_audioPreprocessor is null) throw LiteRtLmException.FailedPrecondition("Audio preprocessor is not available for unprocessed audio input.");
                        _benchmarkInfo?.TimeMarkDelta(MarkAudioPreprocessor);
                        var preprocessed = LiteRtStatusMacros.Propagate(() => _audioPreprocessor.Preprocess(audio));
                        _benchmarkInfo?.TimeMarkDelta(MarkAudioPreprocessor);
                        spectrogram = preprocessed.GetPreprocessedAudioTensor();
                    }
                    _benchmarkInfo?.TimeMarkDelta(MarkAudioExecutor);
                    var data = LiteRtStatusMacros.Propagate(() => _audioExecutor!.Encode(spectrogram));
                    _benchmarkInfo?.TimeMarkDelta(MarkAudioExecutor);
                    if (data.ValidTokens > 0)
                    {
                        allAudioData.Add(data);
                        combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, data.ValidTokens));
                    }
                    break;
                }
                case InputAudioEnd:
                    if (_audioExecutor is not null)
                    {
                        var flushed = _audioExecutor.Flush();
                        if (flushed.ValidTokens > 0)
                        {
                            allAudioData.Add(flushed);
                            combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, flushed.ValidTokens));
                        }
                        // A stateful (streaming) audio encoder is reset.
                        _audioPreprocessor?.Reset();
                        _audioExecutor.Reset();
                    }
                    combined.Add(MultiModalSpecialTokens.AudioEnd);
                    break;
                default:
                    throw LiteRtLmException.InvalidArgument("Unsupported input type in contents.");
            }
        }
        if (combined.Count == 0) throw LiteRtLmException.InvalidArgument("No token IDs found in contents.");
        var combinedImageData = allImageData.Count > 0 ? ExecutorDataUtil.CombineExecutorVisionData(allImageData) : null;
        var combinedAudioData = allAudioData.Count > 0 ? ExecutorDataUtil.CombineExecutorAudioData(allAudioData) : null;
        int[] tokenIdArray = [.. combined];
        if (_benchmarkInfo is not null && _benchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0 && allImageData.Count == 0 && allAudioData.Count == 0)
            Array.Resize(ref tokenIdArray, _benchmarkInfo.GetBenchmarkParams().NumPrefillTokens);
        return new ExecutorInputs(tokenIdArray, combinedImageData, combinedAudioData);
    }

    /// <summary>Port of <c>GetComputeEmbeddingOptions</c>.</summary>
    private ComputeEmbeddingOptions GetComputeEmbeddingOptions(EmbeddingOptions options) => new()
    {
        InputOverflowStrategy = options.InputOverflowStrategy,
        EosTokenIds = options.InsertSpecialTokens && _specialTokens.EosTokenIds.Length > 0 ? _specialTokens.EosTokenIds : [],
    };

    /// <summary>Port of <c>ToEmbeddingResponse</c>.</summary>
    private static EmbeddingResponse ToEmbeddingResponse(EmbeddingOutput output, EmbeddingOptions options)
    {
        var response = new EmbeddingResponse
        {
            Embedding = output.Embedding,
            InputLength = output.InputLength,
            TruncatedLength = output.TruncatedLength,
            NumChunks = output.NumChunks,
        };
        ValidateOutputSize(options.OutputSize, response.Embedding.Length);
        if (options.OutputSize is int size) response.Embedding = response.Embedding[..size];
        if (options.Normalize) response.Embedding = L2Norm(response.Embedding);
        return response;
    }

    private EmbeddingResponse ComputeEmbeddingInternal(ExecutorInputs inputs, EmbeddingOptions options) =>
        ToEmbeddingResponse(LiteRtStatusMacros.Propagate(() => _embeddingExecutor.ComputeEmbedding(inputs, GetComputeEmbeddingOptions(options))), options);

    public override EmbeddingResponse ComputeEmbedding(IReadOnlyList<InputData> contents, EmbeddingOptions options)
    {
        if (_benchmarkInfo is not null)
        {
            _benchmarkInfo.TimePrefillTurnStart();
            StartExecutorProfiling();
        }
        var toProcess = options.InsertSpecialTokens ? LiteRtStatusMacros.Propagate(() => InsertSpecialTokens(contents)) : contents;
        var executorInputs = LiteRtStatusMacros.Propagate(() => ProcessAndCombineContents(toProcess, options));
        var response = ComputeEmbeddingInternal(executorInputs, options);
        if (_benchmarkInfo is not null)
        {
            _benchmarkInfo.TimePrefillTurnEnd(executorInputs.TokenIds.Length);
            StopExecutorProfiling();
        }
        return response;
    }

    public override IReadOnlyList<EmbeddingResponse> ComputeEmbeddingBatch(IReadOnlyList<IReadOnlyList<InputData>> contents, EmbeddingOptions options)
    {
        if (_benchmarkInfo is not null)
        {
            _benchmarkInfo.TimePrefillTurnStart();
            StartExecutorProfiling();
        }
        // Fail fast on an invalid output size instead of after running the batch.
        if (options.OutputSize is int outputSize)
        {
            int embeddingDimension = _embeddingExecutor.GetEmbeddingDimension();
            if (embeddingDimension >= 0) ValidateOutputSize(outputSize, embeddingDimension);
            else if (outputSize < 0) throw LiteRtLmException.InvalidArgument($"output_size cannot be negative, got: {outputSize}");
        }
        var responses = new EmbeddingResponse?[contents.Count];
        // Text-only requests are deferred so that the executor can batch them, in windows of at most
        // kMaxTextRequestsPerExecutorBatch requests; requests with image or audio inputs run right away.
        var textExecutorInputs = new List<ExecutorInputs>();
        var textIndices = new List<int>();
        long totalTokens = 0;
        var computeOptions = GetComputeEmbeddingOptions(options);
        void FlushTextRequests()
        {
            if (textExecutorInputs.Count == 0) return;
            var outputs = LiteRtStatusMacros.Propagate(() => _embeddingExecutor.ComputeEmbeddingBatch(textExecutorInputs, computeOptions));
            if (outputs.Count != textIndices.Count) throw LiteRtLmException.Internal("Check failed: embedding_outputs.size() == text_indices.size()");
            for (int j = 0; j < textIndices.Count; j++) responses[textIndices[j]] = ToEmbeddingResponse(outputs[j], options);
            textExecutorInputs.Clear();
            textIndices.Clear();
        }
        for (int i = 0; i < contents.Count; i++)
        {
            var toProcess = options.InsertSpecialTokens ? LiteRtStatusMacros.Propagate(() => InsertSpecialTokens(contents[i])) : contents[i];
            var executorInputs = LiteRtStatusMacros.Propagate(() => ProcessAndCombineContents(toProcess, options));
            if (_benchmarkInfo is not null) totalTokens += executorInputs.TokenIds.Length;
            if (executorInputs.VisionData is not null || executorInputs.AudioData is not null)
            {
                responses[i] = ComputeEmbeddingInternal(executorInputs, options);
            }
            else
            {
                textExecutorInputs.Add(executorInputs);
                textIndices.Add(i);
                if (textExecutorInputs.Count >= MaxTextRequestsPerExecutorBatch) FlushTextRequests();
            }
        }
        FlushTextRequests();
        var batchResponses = new List<EmbeddingResponse>(responses.Length);
        foreach (var response in responses) batchResponses.Add(response ?? throw LiteRtLmException.Internal("Check failed: response.has_value()"));
        if (_benchmarkInfo is not null)
        {
            _benchmarkInfo.TimePrefillTurnEnd(totalTokens);
            StopExecutorProfiling();
        }
        return batchResponses;
    }

    public override BenchmarkInfo? GetBenchmarkInfo() => _benchmarkInfo;

    public override BenchmarkInfo GetMutableBenchmarkInfo() => _benchmarkInfo ??= new BenchmarkInfo(new BenchmarkParams());

    public override EmbeddingMetadata? GetEmbeddingMetadata() => _metadata;

    public override SelectedSignaturesInfo? GetSelectedTextSignaturesInfo() => _selectedTextSignaturesInfo;

    public override SelectedVisionSignatureInfo? GetSelectedVisionSignatureInfo() => _selectedVisionSignatureInfo;

    /// <summary>Port of <c>GetSpecialTokens</c>.</summary>
    public SpecialTokens GetSpecialTokens() => _specialTokens;

    /// <summary>Port of <c>GetImagePreprocessParameter</c>.</summary>
    public ImagePreprocessParameter? GetImagePreprocessParameter() => _imagePreprocessParameter;

    /// <summary>Port of <c>GetImagePreprocessor</c>.</summary>
    public ImagePreprocessor? GetImagePreprocessor() => _imagePreprocessor;

    /// <summary>Port of <c>GetAudioPreprocessor</c>.</summary>
    public AudioPreprocessor? GetAudioPreprocessor() => _audioPreprocessor;

    /// <summary>The embedding executor (port addition for the tests).</summary>
    internal EmbeddingExecutorBase EmbeddingExecutor => _embeddingExecutor;

    /// <summary>Port of <c>StartExecutorProfiling</c>.</summary>
    private void StartExecutorProfiling()
    {
        _embeddingExecutor.StartProfiling();
        _visionExecutor?.StartProfiling();
        _audioExecutor?.StartProfiling();
    }

    /// <summary>Port of <c>StopExecutorProfiling</c>: the embedding executor's stats, with the vision and audio stats
    /// as substats.</summary>
    private void StopExecutorProfiling()
    {
        var stats = _embeddingExecutor.StopProfiling();
        foreach (var subStats in new[] { _visionExecutor?.StopProfiling(), _audioExecutor?.StopProfiling() })
            if (subStats is not null && (subStats.Latencies.Count > 0 || subStats.Metrics.Count > 0)) stats.Substats.Add(subStats);
        _benchmarkInfo?.SetExecutorStats(stats);
    }

    protected override void Dispose(bool disposing)
    {
        _embeddingExecutor.Dispose();
        _visionExecutor?.Dispose();
        _audioExecutor?.Dispose();
        _ownedResources?.Dispose();
        _ownedEnvironment?.Dispose();
    }
}
