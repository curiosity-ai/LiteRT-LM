// Port of runtime/core/engine_advanced_impl.cc and runtime/core/session_advanced.cc (the session utilities of
// runtime/core/session_utils.cc are in SessionUtils.cs), the vision / audio executor handling of
// runtime/framework/resource_management/resource_manager.cc (AcquireVisionExecutor, AcquireAudioExecutor) and
// SerialExecutionManager::ProcessAndCombineContents / EncodeAudio / ResetAudio / FlushAudio, and the audio contexts of
// ResourceManager::CreateContextHandler / CloneContextHandler / AcquireExecutorWithContextHandler (each session with the
// audio modality on a streaming encoder has its own streaming state, switched with the LLM context), and the LLM context
// handling of those (ContextHandler.cs: a clone shares its source's processed context). The sessions' prefill, decode,
// scoring and clone tasks run on the engine's ExecutionManager (ExecutionManager.cs, ThreadedExecutionManager), which
// switches the executor's context to the task's session (EnsureActive); the synchronous session API queues a task and
// waits for the session, like upstream.
// With EngineSettings.BenchmarkParams set, the engine times its init phases and each session records into its own
// BenchmarkInfo (the execution manager's SessionInfo::benchmark_info). Port note: without session ids,
// GetMutableBenchmarkInfo fails with "Session does not have benchmark info." (upstream names the session id).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Executor;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Vision;
using LiteRT.LM.Schema;
using LiteRT.LM.Tokenizer;
using LiteRT.LM.Util;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>EngineSettings</c> (the CPU settings).</summary>
public sealed class EngineSettings
{
    public string ModelPath { get; set; } = "";
    /// <summary>The main executor's model assets (GetModelAssets); null loads <see cref="ModelPath"/>. Assets backed by a
    /// <see cref="DataStream"/> load the model section by section (EngineAdvancedImpl::CreateStreamingWeights).</summary>
    public ModelAssets? ModelAssets { get; set; }
    public Backend Backend { get; set; } = Backend.Cpu;
    /// <summary>The context size; 0 uses the model's.</summary>
    public int MaxNumTokens { get; set; }
    public int NumThreads { get; set; } = -1;
    /// <summary>The vision executor's backend (its VisionExecutorSettings); null disables image input.</summary>
    public Backend? VisionBackend { get; set; }
    /// <summary>The audio executor's backend (its AudioExecutorSettings); null disables audio input.</summary>
    public Backend? AudioBackend { get; set; }
    /// <summary>The most vision tokens an image may take (GetMaxVisionTokensPerImage); by default the model type's
    /// patch budget, set when the engine is created (MaybeSelectVisionSignatures).</summary>
    public int? MaxVisionTokensPerImage { get; set; }
    /// <summary>The fewest vision tokens of the vision signatures to load (GetMinVisionTokensPerImage).</summary>
    public int? MinVisionTokensPerImage { get; set; }
    /// <summary>The default speculative decoding (MTP) configuration of the engine's sessions
    /// (SetSpeculativeDecodingConfig); a mode other than Off loads the MTP drafter with the engine.</summary>
    public SpeculativeDecodingConfig SpeculativeDecodingConfig { get; set; } = new();
    /// <summary>The main executor's advanced settings (GetAdvancedSettings); null for the defaults. The engine reads the
    /// magic number fields (CreateEnvironment) and passes the others to the executor.</summary>
    public AdvancedSettings? AdvancedSettings { get; set; }

    /// <summary>The benchmark parameters (GetBenchmarkParams); benchmarking is enabled when they are set.</summary>
    public BenchmarkParams? BenchmarkParams { get; set; }

    /// <summary>Port of <c>IsBenchmarkEnabled</c>.</summary>
    public bool IsBenchmarkEnabled => BenchmarkParams is not null;

    /// <summary>Port of <c>GetMutableBenchmarkParams</c>: the benchmark parameters, set (enabling benchmarking) to
    /// defaults if they were not.</summary>
    public BenchmarkParams GetMutableBenchmarkParams() => BenchmarkParams ??= new BenchmarkParams();

    /// <summary>A copy (upstream's engine keeps its EngineSettings by value).</summary>
    public EngineSettings Clone()
    {
        var c = (EngineSettings)MemberwiseClone();
        c.BenchmarkParams = BenchmarkParams?.Clone();
        return c;
    }
}

/// <summary>Port of <c>Engine</c> (EngineAdvancedImpl): loads a .litertlm model and creates sessions.</summary>
public sealed class Engine : IDisposable
{
    private readonly LlmExecutor _executor;
    private readonly VisionLiteRtCompiledModelExecutor? _visionExecutor;
    private readonly AudioExecutorBase? _audioExecutor;
    private readonly Func<string, Model?> _getModel;
    /// <summary>The model resources the engine was created from (owned by the engine; null for the test seams).</summary>
    private ModelResources? _modelResources;
    /// <summary>The engine's benchmark info (init phases); each session starts with a copy. Null when benchmarking is
    /// disabled.</summary>
    private readonly BenchmarkInfo? _benchmarkInfo;
    private Session? _activeSession;
    /// <summary>The sessions that are not closed (the execution manager's session list).</summary>
    private readonly HashSet<Session> _livingSessions = new(ReferenceEqualityComparer.Instance);

    public Tokenizer.Tokenizer Tokenizer { get; }
    public LlmMetadata? LlmMetadata { get; }
    public EngineSettings Settings { get; }

    private Engine(EngineSettings settings, Tokenizer.Tokenizer tokenizer, LlmMetadata? metadata, LlmExecutor executor,
        VisionLiteRtCompiledModelExecutor? visionExecutor, AudioExecutorBase? audioExecutor, Func<string, Model?> getModel,
        BenchmarkInfo? benchmarkInfo = null)
    {
        _benchmarkInfo = benchmarkInfo;
        Settings = settings;
        Tokenizer = tokenizer;
        LlmMetadata = metadata;
        _executor = executor;
        _visionExecutor = visionExecutor;
        _audioExecutor = audioExecutor;
        _getModel = getModel;
        ExecutionManager = new ExecutionManager(this);
    }

    /// <summary>Port of <c>Engine::kDefaultTimeout</c>: how long a wait for a session's tasks may see no progress.</summary>
    public static readonly TimeSpan DefaultTimeout = TimeSpan.FromMinutes(10);

    /// <summary>The engine's execution manager (ThreadedExecutionManager): the task graph of its sessions.</summary>
    internal ExecutionManager ExecutionManager { get; }

    /// <summary>The resource manager's executor mutex: held while a task or a session operation uses the executor.</summary>
    internal object ExecutorLock { get; } = new();

    private int _nextSessionId;

    /// <summary>Port of <c>EngineT::WaitUntilDone</c> (WaitUntilAllDone): waits until the engine is done with all the
    /// tasks; DeadlineExceeded when <paramref name="timeout"/> is reached first.</summary>
    public void WaitUntilDone(TimeSpan timeout) => ExecutionManager.WaitUntilAllDone(timeout);

    /// <summary>Test seam, like upstream's resource manager tests (ResourceManager::Create without model resources): an
    /// engine over <paramref name="executor"/> without tokenizer or metadata, whose sessions are driven through
    /// <see cref="EnsureActive"/> and <see cref="Locked"/>.</summary>
    internal static Engine CreateForExecutorTesting(LlmExecutor executor) =>
        new(new EngineSettings(), null!, null, executor, null, null, _ => null);

    /// <summary>Test seam, like upstream's session tests (a ThreadedExecutionManager over <paramref name="executor"/>
    /// without model resources): an engine over <paramref name="tokenizer"/> and <paramref name="executor"/> (e.g. a fake
    /// executor) without metadata or vision executor, and with <paramref name="audioExecutor"/> if given. Its sessions come from
    /// <see cref="CreateSessionAdvanced"/> (SessionAdvanced::Create).</summary>
    internal static Engine CreateForTesting(Tokenizer.Tokenizer tokenizer, LlmExecutor executor, EngineSettings? settings = null,
        AudioExecutorBase? audioExecutor = null) =>
        new(settings ?? new EngineSettings(), tokenizer, null, executor, null, audioExecutor, _ => null);

    /// <summary>Creates an engine from a .litertlm file (port of <c>EngineFactory::CreateDefault</c> on the CPU).</summary>
    public static Engine Create(EngineSettings settings)
    {
        // The engine updates its own copy (e.g. MaybeSelectVisionSignatures sets the max vision tokens per image).
        settings = settings.Clone();
        // Model assets backed by a data stream are loaded section by section through the streaming path.
        if (settings.ModelAssets is { HasDataStream: true }) return CreateStreamingWeights(settings);
        BenchmarkInfo? benchmarkInfo = settings.BenchmarkParams is { } benchmarkParams ? new BenchmarkInfo(benchmarkParams) : null;
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.ModelAssets);
        // The model resources: a format registered with ModelResourcesRegistry (e.g. Hugging Face checkpoint
        // directories), else a .litertlm or .task file. Port note: the TFLite models of a .litertlm file are always
        // file-backed (memory-mapped by file range), because the LiteRT port's buffer-backed models copy the buffer;
        // upstream's buffer-backed models point into the mapped section, so both share the file's pages.
        var modelAssets = settings.ModelAssets ?? ModelAssets.Create(settings.ModelPath);
        ModelResources resources = ModelResourcesRegistry.Instance.CanLoad(modelAssets)
            ? ModelResourcesRegistry.Instance.Create(modelAssets)
            : ExecutorUtils.BuildLiteRtCompiledModelResources(modelAssets, enableFileBackedModelLoading: true);
        try
        {
            return Create(settings, resources, benchmarkInfo);
        }
        catch
        {
            resources.Dispose();
            throw;
        }
    }

    /// <summary>Port of <c>ReadSectionIntoHostBuffer</c>: the bytes of a section's stream.</summary>
    internal static byte[] ReadSectionIntoHostBuffer(SectionInfo section, string sectionName)
    {
        // Port note: host buffers are managed arrays, limited to int.MaxValue bytes; there is no WebAssembly limit.
        ulong size = ModelResourcesStreaming.ResolveHostMemorySectionSize(section.Section.BeginOffset, section.Section.EndOffset, sectionName,
            alignmentPadding: 0, wasmHostLimitBytes: null, maxSize: int.MaxValue);
        var buffer = new byte[size];
        if (buffer.Length > 0) section.DataStream!.ReadAndDiscard(buffer, 0);
        return buffer;
    }

    /// <summary>Port of <c>EngineAdvancedImpl::CreateStreamingWeights</c>: the engine of a .litertlm model read section
    /// by section from the data stream of the settings' model assets (ModelResourcesStreaming). On the CPU, the
    /// TFLiteWeights sections are read into host memory, from which the models are compiled after all the sections are
    /// read. Port notes: the tokenizer and the engine settings' update from the metadata (MaybeUpdateAndValidate) are
    /// used by the engine creation after the stream, which also creates the executor; only the CPU backend is ported, so
    /// a main model on another backend, which upstream compiles while its weights section streams, fails with
    /// Unimplemented there. The AI Edge debugger is not ported.</summary>
    private static Engine CreateStreamingWeights(EngineSettings settings)
    {
        BenchmarkInfo? benchmarkInfo = settings.BenchmarkParams is { } benchmarkParams ? new BenchmarkInfo(benchmarkParams) : null;
        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Total);
        var dataStream = settings.ModelAssets!.GetDataStream();
        var loader = new LitertLmStreamingLoader(dataStream);
        loader.LoadHeader();

        LlmMetadata? llmMetadata = null;
        // The environment must outlive everything created from it.
        LiteRT.Environment? env = null;
        var resources = new ModelResourcesStreaming();
        try
        {
            foreach (var modelType in new[]
                { LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode, LlmMetadata.Types.TfLiteModelType.TfLiteVisionEncoder,
                  LlmMetadata.Types.TfLiteModelType.TfLiteAudioEncoderHw })
            {
                if (loader.GetTFLiteModelBackendConstraint(modelType) is { } bc) resources.SetTFLiteModelBackendConstraint(modelType, bc);
                if (loader.GetTFLiteModelPreferActivationType(modelType) is { } pat) resources.SetTFLiteModelPreferActivationType(modelType, pat);
            }
            Tokenizer.Tokenizer? tokenizer = null;
            // Whether the settings could be updated from the model's metadata (maybe_set_engine_settings): models with
            // streamed weights are compiled only after that.
            bool engineSettingsUpdated = false;
            void MaybeSetEngineSettings()
            {
                if (llmMetadata is null || (tokenizer is null && (llmMetadata.LlmModelType is null || engineSettingsUpdated))) return;
                engineSettingsUpdated = true;
            }

            for (;;)
            {
                var section = loader.GetNextSection();
                if (section is null) break;
                // The section's stream is dropped (its section discarded) at the end of the iteration.
                using var sectionStream = section.DataStream as IDisposable;
                switch (section.Section.DataType)
                {
                    case AnySectionDataType.None:
                    case AnySectionDataType.GenericBinaryData:
                    case AnySectionDataType.Deprecated:
                        // "Skipping section with data type: ..."
                        break;
                    case AnySectionDataType.LlmMetadataProto:
                    {
                        var buffer = ReadSectionIntoHostBuffer(section, "LlmMetadataProto");
                        try
                        {
                            llmMetadata = LlmMetadata.Parser.ParseFrom(buffer);
                        }
                        catch (Google.Protobuf.InvalidProtocolBufferException)
                        {
                            throw LiteRtLmException.Internal("Failed to parse LlmMetadata");
                        }
                        resources.SetLlmMetadata(llmMetadata);
                        MaybeSetEngineSettings();
                        break;
                    }
                    case AnySectionDataType.SpTokenizer:
                    {
                        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
                        var buffer = ReadSectionIntoHostBuffer(section, "SP_Tokenizer");
                        tokenizer = SentencePieceTokenizer.CreateFromBuffer(buffer);
                        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
                        MaybeSetEngineSettings();
                        break;
                    }
                    case AnySectionDataType.TFLiteModel:
                    {
                        if (section.BufferKey.ModelType is not { } modelTypeStr)
                            throw LiteRtLmException.InvalidArgument("Model type is not set for TFLiteModel section.");
                        var modelType = ModelResources.ParseLlmTfLiteModelType(modelTypeStr);
                        if (modelType == LlmMetadata.Types.TfLiteModelType.Unspecified)
                            throw LiteRtLmException.Unimplemented("kUnknown is not implemented");
                        if (section.BackendConstraint is { } bc) resources.SetTFLiteModelBackendConstraint(modelType, bc);
                        if (section.PreferActivationType is { } pat) resources.SetTFLiteModelPreferActivationType(modelType, pat);
                        resources.SetModelBuffer(modelType, ReadSectionIntoHostBuffer(section, ModelResources.TfLiteModelTypeToWireString(modelType)));
                        if (modelType == LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode && env is null)
                        {
                            if (llmMetadata is null) throw LiteRtLmException.Internal("LlmMetadata must be parsed before TFLiteModel.");
                            env = LiteRtUtil.CreateEnvironment(settings, resources,
                                LiteRtUtil.ResolveMaxNumTokens(settings.MaxNumTokens, llmMetadata.MaxNumTokens)).Env;
                        }
                        break;
                    }
                    case AnySectionDataType.TFLiteWeights:
                    {
                        if (section.BufferKey.ModelType is not { } modelTypeStr)
                            throw LiteRtLmException.InvalidArgument("Model type is not set for TFLiteWeights section.");
                        var modelType = ModelResources.ParseLlmTfLiteModelType(modelTypeStr);
                        string wireName = ModelResources.TfLiteModelTypeToWireString(modelType);
                        ulong begin = section.Section.BeginOffset, end = section.Section.EndOffset;
                        if (end < begin)
                            throw LiteRtLmException.InvalidArgument($"Section '{wireName}' has end_offset ({end}) < begin_offset ({begin}).");
                        ulong HostWeightsSize() => ModelResourcesStreaming.ResolveHostWeightsSectionSize(begin, end, wireName);
                        switch (modelType)
                        {
                            case LlmMetadata.Types.TfLiteModelType.TfLitePerLayerEmbedder:
                            case LlmMetadata.Types.TfLiteModelType.TfLiteEmbedder:
                                resources.SetWeightsFromStream(modelType, section.DataStream!, HostWeightsSize());
                                break;
                            case LlmMetadata.Types.TfLiteModelType.TfLiteVisionEncoder:
                            case LlmMetadata.Types.TfLiteModelType.TfLiteVisionAdapter:
                                // Vision weights are always stored in host memory; the vision executor is compiled from
                                // them after all sections are processed. Skipped when vision is not enabled.
                                if (settings.VisionBackend is null) break;
                                resources.SetWeightsFromStream(modelType, section.DataStream!, HostWeightsSize());
                                break;
                            case LlmMetadata.Types.TfLiteModelType.TfLiteAudioEncoderHw:
                            case LlmMetadata.Types.TfLiteModelType.TfLiteAudioAdapter:
                                if (settings.AudioBackend is null) break;
                                resources.SetWeightsFromStream(modelType, section.DataStream!, HostWeightsSize());
                                break;
                            default:
                            {
                                // The weights stream can be consumed only once, so sessions of this engine can't load
                                // the drafter lazily.
                                if (modelType == LlmMetadata.Types.TfLiteModelType.TfLiteMtpDrafter &&
                                    settings.SpeculativeDecodingConfig.Mode == SpeculativeDecodingMode.Off) break;
                                bool mainOrDrafter = modelType is LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode
                                    or LlmMetadata.Types.TfLiteModelType.TfLiteMtpDrafter;
                                if (mainOrDrafter && settings.Backend == Backend.Cpu)
                                {
                                    // The CPU backend restores external weights from host memory and cannot consume a
                                    // weights stream, so read them in here; the model is compiled from them after all
                                    // sections are processed.
                                    resources.SetWeightsFromStream(modelType, section.DataStream!, HostWeightsSize());
                                    break;
                                }
                                if (env is null) throw LiteRtLmException.Internal("Environment must be created before compilation.");
                                if (mainOrDrafter && !engineSettingsUpdated)
                                    throw LiteRtLmException.FailedPrecondition("Engine settings must be updated from LlmMetadata (and, for model files " +
                                        "without LlmModelType, the tokenizer) before models with streamed weights can be compiled. Make sure these " +
                                        "sections precede the TFLiteWeights sections.");
                                if (mainOrDrafter)
                                {
                                    // Port note: upstream compiles the model here, uploading its weights from the stream
                                    // (on the Web); the port's executor runs on the CPU only.
                                    using var uploader = new StreamedWeightsUploader(section.DataStream!);
                                    throw LiteRtLmException.Unimplemented($"Backend {settings.Backend} is not ported yet; use the CPU.");
                                }
                                // No other model is compiled from streamed weights. The section is discarded when its
                                // stream is dropped.
                                break;
                            }
                        }
                        break;
                    }
                    case AnySectionDataType.HfTokenizerZlib:
                    {
                        benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
                        var compressed = ReadSectionIntoHostBuffer(section, "HF_Tokenizer_Zlib");
                        byte[] json;
                        try
                        {
                            json = LitertlmReader.DecompressData(compressed);
                        }
                        catch (LitertlmException e)
                        {
                            throw LiteRtLmException.Internal(e.Message);
                        }
                        tokenizer = HuggingFaceTokenizer.CreateFromJson(System.Text.Encoding.UTF8.GetString(json));
                        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
                        MaybeSetEngineSettings();
                        break;
                    }
                    case AnySectionDataType.ExecutorMetadataProto:
                    {
                        var buffer = ReadSectionIntoHostBuffer(section, "ExecutorMetadataProto");
                        ExecutorMetadata executorMetadata;
                        try
                        {
                            executorMetadata = ExecutorMetadata.Parser.ParseFrom(buffer);
                        }
                        catch (Google.Protobuf.InvalidProtocolBufferException)
                        {
                            throw LiteRtLmException.Internal("Failed to parse ExecutorMetadata");
                        }
                        resources.SetExecutorMetadata(executorMetadata);
                        break;
                    }
                    default:
                        // EmbeddingMetadataProto and the other capabilities' metadata: "Skipping section with data type".
                        break;
                }
            }

            if (env is null) throw LiteRtLmException.Internal("Environment was not initialized during streaming.");
            if (tokenizer is null) throw LiteRtLmException.Internal("Failed to build tokenizer for streaming.");
            return Create(settings, resources, benchmarkInfo, tokenizer, env, streamed: true);
        }
        catch
        {
            resources.Dispose();
            env?.Dispose();
            throw;
        }
    }

    /// <summary>The engine over <paramref name="resources"/>. The streaming path (<paramref name="streamed"/>) gives the
    /// tokenizer and environment it created while reading the stream and times only its own init phases.</summary>
    private static Engine Create(EngineSettings settings, ModelResources resources, BenchmarkInfo? benchmarkInfo,
        Tokenizer.Tokenizer? streamedTokenizer = null, LiteRT.Environment? streamedEnv = null, bool streamed = false)
    {
        if (!streamed) benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.ModelAssets);
        if (!streamed) benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.LlmMetadata);
        // The engine updates its own copy of the metadata (MaybeUpdateAndValidate). Port note: a file without
        // LlmMetadata runs with the defaults (upstream fails with NotFound).
        LlmMetadata? metadata;
        try
        {
            metadata = resources.GetLlmMetadata().Clone();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.NotFound)
        {
            metadata = null;
        }
        if (!streamed) benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.LlmMetadata);
        // Port note: upstream loads the tokenizer in parallel with the executor and records its duration
        // (InitPhaseRecord); the port loads it first, on the calling thread.
        if (!streamed) benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Tokenizer);
        Tokenizer.Tokenizer tokenizer = streamedTokenizer ?? resources.GetTokenizer();
        if (!streamed) benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Tokenizer);
        if (metadata != null)
        {
            ResolveTokenStrings(metadata, tokenizer);
            Conversation.ModelTypeUtils.FillMetadataDefaults(metadata, tokenizer);
        }
        // The prefill / decode model (a TFLite section without model type is the prefill / decode model).
        var model = resources.GetTFLiteModel(LlmMetadata.Types.TfLiteModelType.TfLitePrefillDecode);
        // ModelResources::GetTFLiteModel: the models of the other TFLite sections, by model type (loaded once).
        Func<string, Model?> GetModel = resources.TryGetTFLiteModel;
        if (!streamed) benchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Executor);
        int maxNumTokens = settings.MaxNumTokens;
        if (maxNumTokens == 0 && metadata is { MaxNumTokens: > 0 }) maxNumTokens = metadata.MaxNumTokens;
        // CreateEnvironment: the LiteRT environment with the magic number options of the model (applied when the
        // executors compile their models).
        var env = streamedEnv ?? LiteRtUtil.CreateEnvironment(settings, resources,
            LiteRtUtil.ResolveMaxNumTokens(settings.MaxNumTokens, metadata?.MaxNumTokens ?? 0)).Env;
        // InitializeAuxiliaryExecutorComponents: the embedding lookups of models that take embeddings.
        var (embeddingLookup, perLayerEmbeddingLookup) = ExecutorUtils.InitializeEmbeddingLookups(env, resources);
        LlmLiteRtCompiledModelExecutor executor;
        try
        {
            SpeculativeDecodingConfig.Validate(settings.SpeculativeDecodingConfig);
            executor = LlmLiteRtCompiledModelExecutor.CreateForModel(
                new LlmExecutorSettings
                {
                    Backend = settings.Backend, MaxNumTokens = maxNumTokens, NumThreads = settings.NumThreads,
                    SpeculativeDecodingConfig = settings.SpeculativeDecodingConfig, AdvancedSettings = settings.AdvancedSettings,
                },
                env, model, embeddingLookup, perLayerEmbeddingLookup, GetModel, resources);
        }
        catch
        {
            embeddingLookup?.Dispose();
            perLayerEmbeddingLookup?.Dispose();
            throw;
        }
        VisionLiteRtCompiledModelExecutor? vision = null;
        AudioLiteRtCompiledModelExecutor? audio = null;
        try
        {
            // Vision / audio executor settings on a model without the encoder disable the modality (upstream logs a
            // warning).
            if (settings.VisionBackend is Backend visionBackend && GetModel("tf_lite_vision_encoder") is { } visionEncoder)
            {
                var visionSettings = new VisionExecutorSettings { EncoderBackend = visionBackend };
                var visionAdapter = GetModel("tf_lite_vision_adapter");
                EngineVisionUtils.MaybeSelectVisionSignatures(settings, visionSettings, visionEncoder, visionAdapter, metadata);
                vision = VisionLiteRtCompiledModelExecutor.Create(visionSettings, env, visionEncoder, visionAdapter, resources);
            }
            if (settings.AudioBackend is Backend audioBackend && GetModel("tf_lite_audio_encoder_hw") is { } audioEncoder)
                audio = AudioLiteRtCompiledModelExecutor.Create(new AudioExecutorSettings { Backend = audioBackend }, env, audioEncoder,
                    GetModel("tf_lite_audio_adapter"), resources);
            if (streamed && resources is ModelResourcesStreaming streaming)
            {
                // The encoders' weights stay in host memory only on the CPU (the adapters always run on the CPU).
                if (vision is not null && settings.VisionBackend != Backend.Cpu) streaming.ReleaseWeights("tf_lite_vision_encoder");
                if (audio is not null && settings.AudioBackend != Backend.Cpu) streaming.ReleaseWeights("tf_lite_audio_encoder_hw");
                // Settings of a modality the model lacks are cleared, so that the engine doesn't report its support.
                if (vision is null) settings.VisionBackend = null;
                if (audio is null) settings.AudioBackend = null;
            }
        }
        catch
        {
            vision?.Dispose();
            executor.Dispose();
            throw;
        }
        if (!streamed) benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Executor);
        benchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Total);
        return new Engine(settings, tokenizer, metadata, executor, vision, audio, GetModel, benchmarkInfo) { _modelResources = resources };
    }

    /// <summary>Port of <c>ResourceManager::AcquireVisionExecutor</c>.</summary>
    internal VisionLiteRtCompiledModelExecutor AcquireVisionExecutor() => _visionExecutor ??
        throw LiteRtLmException.InvalidArgument("Vision executor should not be null, please TryLoadingVisionExecutor() first.");

    /// <summary>Port of <c>ResourceManager::AcquireAudioExecutor</c>.</summary>
    internal AudioExecutorBase AcquireAudioExecutor() => _audioExecutor ??
        throw LiteRtLmException.InvalidArgument("Audio executor should not be null, please TryLoadingAudioExecutor() first.");

    /// <summary>The vision executor, null when image input is disabled.</summary>
    public VisionLiteRtCompiledModelExecutor? VisionExecutor => _visionExecutor;

    /// <summary>The audio executor, null when audio input is disabled.</summary>
    public AudioExecutorBase? AudioExecutor => _audioExecutor;

    /// <summary>Port of <c>GetVisionExecutorProperties</c> (GetVisionExecutorPropertiesFromModelResources).</summary>
    public VisionExecutorProperties GetVisionExecutorProperties() =>
        VisionLiteRtCompiledModelExecutor.GetVisionExecutorProperties(
            _getModel("tf_lite_vision_encoder") ?? throw LiteRtLmException.NotFound("TF_LITE_VISION_ENCODER not found in the model."),
            _getModel("tf_lite_vision_adapter"));

    /// <summary>Port of <c>GetAudioExecutorProperties</c> (GetAudioExecutorPropertiesFromModelResources).</summary>
    public AudioExecutorProperties GetAudioExecutorProperties() =>
        AudioLiteRtCompiledModelExecutor.GetAudioExecutorProperties(
            _getModel("tf_lite_audio_encoder_hw") ?? throw LiteRtLmException.NotFound("TF_LITE_AUDIO_ENCODER_HW not found in the model."),
            _getModel("tf_lite_audio_adapter"));

    /// <summary>Port of <c>SerialExecutionManager::ProcessAndCombineContents</c>: token ids of the text, the
    /// images' and audios' embeddings (encoded by the vision / audio executors) with their placeholder ids, and the
    /// end tokens.</summary>
    internal ExecutorInputs ProcessAndCombineContents(IReadOnlyList<InputData> preprocessedContents, BenchmarkInfo? benchmarkInfo = null)
    {
        var combined = new List<int>();
        var images = new List<ExecutorVisionData>();
        var audios = new List<ExecutorAudioData>();
        foreach (var content in preprocessedContents)
        {
            switch (content)
            {
                case InputText text:
                    combined.AddRange(text.GetPreprocessedTextTensor());
                    break;
                case InputImage image:
                {
                    benchmarkInfo?.TimeMarkDelta("vision_executor");
                    ExecutorVisionData data;
                    if (image.IsTensorBuffer) data = AcquireVisionExecutor().Encode(image.Tensor!);
                    else if (image.IsTensorBufferMap) data = AcquireVisionExecutor().Encode(image.TensorMap!);
                    else throw LiteRtLmException.FailedPrecondition("Image tensor or tensor map is null in preprocessed_contents.");
                    benchmarkInfo?.TimeMarkDelta("vision_executor");
                    // The last two dimensions are [..., image_token_num, model_dimension].
                    var dims = data.Embeddings.TensorType.Layout.Dimensions;
                    combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Vision, dims[^2]));
                    images.Add(data);
                    break;
                }
                case InputImageEnd:
                    combined.Add(MultiModalSpecialTokens.VisionEnd);
                    break;
                case InputAudio audio:
                {
                    ExecutorAudioData data;
                    if (audio.IsAudioEmbeddings)
                    {
                        var tensor = audio.GetPreprocessedAudioTensor();
                        var dims = tensor.TensorType.Layout.Dimensions;
                        int validTokens = dims.Length == 5 ? dims[2] : dims.Length >= 2 ? dims[^2] : 0;
                        data = new ExecutorAudioData { ProjectedAudioEmbeddings = tensor, ValidTokens = validTokens };
                    }
                    else
                    {
                        if (!audio.IsTensorBuffer) throw LiteRtLmException.FailedPrecondition("The audio is not a preprocessed tensor.");
                        var spectrogram = audio.GetPreprocessedAudioTensor();
                        benchmarkInfo?.TimeMarkDelta("audio_executor");
                        data = AcquireAudioExecutor().Encode(spectrogram);
                        benchmarkInfo?.TimeMarkDelta("audio_executor");
                    }
                    if (data.ValidTokens > 0)
                    {
                        audios.Add(data);
                        combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, data.ValidTokens));
                    }
                    break;
                }
                case InputAudioEnd:
                    // The audio end token is allowed without an audio executor; with one, the frames a streaming
                    // encoder buffered are flushed first.
                    if (_audioExecutor is not null)
                    {
                        var flushed = _audioExecutor.Flush();
                        if (flushed.ValidTokens > 0)
                        {
                            audios.Add(flushed);
                            combined.AddRange(Enumerable.Repeat(MultiModalSpecialTokens.Audio, flushed.ValidTokens));
                        }
                    }
                    combined.Add(MultiModalSpecialTokens.AudioEnd);
                    break;
                default:
                    throw LiteRtLmException.InvalidArgument("Unsupported input type in preprocessed_contents.");
            }
        }
        if (combined.Count == 0) throw LiteRtLmException.InvalidArgument("No token IDs found in preprocessed_contents.");
        return new ExecutorInputs([.. combined],
            images.Count > 0 ? ExecutorDataUtil.CombineExecutorVisionData(images) : null,
            audios.Count > 0 ? ExecutorDataUtil.CombineExecutorAudioData(audios) : null);
    }

    /// <summary>Port of the token-string resolution of <c>EngineSettings::MaybeUpdateAndValidate</c>.</summary>
    private static void ResolveTokenStrings(LlmMetadata metadata, Tokenizer.Tokenizer tokenizer)
    {
        void Resolve(TokenUnion t)
        {
            if (!t.HasTokenStr) return;
            // Read the string first: token_str and token_ids are a oneof, so setting the ids clears it.
            string str = t.TokenStr;
            int[] ids;
            try { ids = [tokenizer.TokenToId(str)]; }
            catch (LiteRtLmException) { ids = tokenizer.TextToTokenIds(str); }
            t.TokenIds = new TokenIds();
            t.TokenIds.Ids.Add(ids);
        }
        foreach (var s in metadata.StopTokens) Resolve(s);
        if (metadata.StartToken != null) Resolve(metadata.StartToken);
    }

    /// <summary>The engine's compiled model executor. Port note: upstream's engine doesn't expose its executor; tests use
    /// it to check the executor's state.</summary>
    public LlmLiteRtCompiledModelExecutor Executor =>
        _executor as LlmLiteRtCompiledModelExecutor ?? throw LiteRtLmException.FailedPrecondition("The engine's executor is not a compiled model executor.");

    /// <summary>The engine's LLM executor.</summary>
    internal LlmExecutor LlmExecutor => _executor;

    /// <summary>Port of <c>Engine::GetLlmExecutorProperties</c>: the LLM executor's properties (immutable, like upstream's
    /// captured at engine creation; the port reads them once, on first use).</summary>
    public LlmExecutorProperties GetLlmExecutorProperties() => _llmExecutorProperties ??= _executor.GetLlmExecutorProperties();

    private LlmExecutorProperties? _llmExecutorProperties;

    /// <summary>Port of <c>Engine::CreateSession</c>.</summary>
    public Session CreateSession(SessionConfig? config = null)
    {
        config ??= SessionConfig.CreateDefault();
        // Each session has its own benchmark info, which is populated with the session-specific information.
        var sessionBenchmarkInfo = _benchmarkInfo?.Clone();
        sessionBenchmarkInfo?.TimeInitPhaseStart(BenchmarkInfo.InitPhase.Session);
        config.MaybeUpdateAndValidate(LlmMetadata, Settings);
        var session = CreateSessionAdvanced(config, sessionBenchmarkInfo);
        sessionBenchmarkInfo?.TimeInitPhaseEnd(BenchmarkInfo.InitPhase.Session);
        return session;
    }

    /// <summary>Port of <c>SessionAdvanced::Create</c> (with ResourceManager::CreateContextHandler and
    /// RegisterNewSession): a session over <paramref name="config"/> as is.</summary>
    internal Session CreateSessionAdvanced(SessionConfig config, BenchmarkInfo? sessionBenchmarkInfo = null)
    {
        if (sessionBenchmarkInfo is not null && sessionBenchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0 && config.ApplyPromptTemplateInSession)
        {
            // SessionAdvanced::Create: "Benchmark has num_prefill_tokens > 0; forcing apply_prompt_template_in_session to
            // false."
            config.ApplyPromptTemplateInSession = false;
        }
        Session session = config.EnableAudioSessionAdvanced ? new AudioSessionAdvanced(this, config) : new Session(this, config);
        return RegisterNewSession(session, config, sessionBenchmarkInfo);
    }

    /// <summary>Port of <c>RegisterNewSession</c> (with ResourceManager::CreateContextHandler): gives
    /// <paramref name="session"/> a context handler with a fresh context and registers it.</summary>
    internal Session RegisterNewSession(Session session, SessionConfig config, BenchmarkInfo? benchmarkInfo)
    {
        // The session's context handler starts with a fresh context; it is restored when the session first runs. The
        // audio context needs no executor state (CreateNewContext builds a fresh one).
        // CreateContextHandler assigns the session's LoRA ids (loading new LoRAs) and loads the audio executor first;
        // RegisterNewSession then checks both modalities.
        uint? loraId = AssignSessionLoras(config);
        if (config.AudioModalityEnabled) TryLoadingAudioExecutor();
        var audioContext = CreateAudioContext(config);
        if (config.VisionModalityEnabled) TryLoadingVisionExecutor();
        // ContextHandler::Create(CreateNewContext(lora_id, ...)): a fresh processed context of its own, the session's
        // runtime config and a new runtime state.
        // Port note: without the executor lock (upstream holds executor_mutex_): a new context reads no executor state,
        // and the port's tasks hold the lock for their whole run (a decode can wait for the caller creating a session).
        session.InitializeContextHandler(new SharedProcessedContext(_executor.CreateNewProcessedContext(loraId)),
            new RuntimeConfig { SamplerParams = config.SamplerParams, OutputHeads = config.NumOutputCandidates }, new RuntimeState());
        session.Sampler = CreateExternalSampler(config);
        session.AudioContext = audioContext;
        session.BenchmarkInfo = benchmarkInfo;
        Register(session);
        return session;
    }

    /// <summary>RegisterNewSession's sampler: with UseExternalSampler, the sampler of the session config's backend (CPU
    /// only), sampler parameters and output candidates (null for TYPE_UNSPECIFIED parameters: the executor samples).</summary>
    internal static Sampler? CreateExternalSampler(SessionConfig config)
    {
        if (!config.UseExternalSampler) return null;
        if (config.SamplerBackend != Backend.Cpu) throw LiteRtLmException.InvalidArgument("External sampler currently only supports CPU backend.");
        // Port note: upstream passes the engine's LiteRT environment, which only a GPU sampler uses.
        return SamplerFactory.CreateSampler(config.SamplerBackend, config.NumOutputCandidates, config.SamplerParams);
    }

    /// <summary>Port of <c>ResourceManager::TryLoadingAudioExecutor</c> (the port loads the executor with the engine).</summary>
    private void TryLoadingAudioExecutor()
    {
        if (_audioExecutor is not null) return;
        if (Settings.AudioBackend is null) throw LiteRtLmException.InvalidArgument("Audio options should not be null.");
        throw LiteRtLmException.NotFound("tf_lite_audio_encoder_hw not found in the model.");
    }

    /// <summary>Port of <c>ResourceManager::TryLoadingVisionExecutor</c>.</summary>
    private void TryLoadingVisionExecutor()
    {
        if (_visionExecutor is not null) return;
        if (Settings.VisionBackend is null) throw LiteRtLmException.InvalidArgument("Vision options should not be null.");
        throw LiteRtLmException.NotFound("tf_lite_vision_encoder not found in the model.");
    }

    /// <summary>The audio context of ResourceManager::CreateContextHandler: a new streaming state for a session with the
    /// audio modality on a streaming encoder, none otherwise.</summary>
    private AudioStreamingContext? CreateAudioContext(SessionConfig config)
    {
        if (!config.AudioModalityEnabled) return null;
        var audio = AcquireAudioExecutor();
        // A session without an audio LoRA turns off the LoRA of an earlier session.
        if (config.AudioScopedLoraFile is null)
        {
            try
            {
                audio.UseLoRA(null);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
            {
            }
        }
        AudioExecutorProperties properties;
        try
        {
            properties = audio.GetAudioExecutorProperties();
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.Unimplemented)
        {
            return null;
        }
        return properties.IsStreamingModel ? audio.CreateNewContext() : null;
    }

    // lora_mutex_ and lora_hash_to_id_: the LoRA id of each LoRA key (a LoRA path or a scoped file's identity).
    private readonly object _loraLock = new();
    private readonly Dictionary<string, uint> _loraHashToId = new(StringComparer.Ordinal);

    /// <summary>Port of <c>ResourceManager::AssignLoraId</c>: the LoRA id of <paramref name="loraPath"/> (a new one for a
    /// new path), a new id for a scoped file without a path (used once), null without either.</summary>
    internal uint? AssignLoraId(string loraPath, bool hasScopedLoraFile)
    {
        lock (_loraLock) return AssignLoraIdLocked(loraPath, hasScopedLoraFile);
    }

    private uint? AssignLoraIdLocked(string loraPath, bool hasScopedLoraFile)
    {
        if (loraPath.Length == 0 && !hasScopedLoraFile) return null;
        uint? loraId = null;
        if (loraPath.Length > 0)
        {
            // A LoRA given by both a path and a scoped file uses the path as the key.
            if (!_loraHashToId.ContainsKey(loraPath)) _loraHashToId[loraPath] = (uint)_loraHashToId.Count;
            loraId = _loraHashToId[loraPath];
        }
        else if (hasScopedLoraFile)
        {
            // A scoped file without a path is assumed to be used only once: a unique id for this session.
            uint nextId = (uint)_loraHashToId.Count;
            loraId = nextId;
            _loraHashToId[$"scoped_lora:{nextId}"] = nextId;
        }
        return loraId;
    }

    /// <summary>The LoRA part of <c>ResourceManager::CreateContextHandler</c>: the LoRA id of the session's LoRA (the
    /// LLM executor loads a LoRA file it has not seen), and the audio LoRA, which the audio executor loads (if new) and
    /// uses. Port note: upstream's open-source build fails a session with a LoRA ("Lora is not supported.") where the
    /// internal build loads it into the LLM executor; the port loads it (see LlmLiteRtCompiledModelExecutor).</summary>
    private uint? AssignSessionLoras(SessionConfig config)
    {
        uint? loraId = null;
        if (config.ScopedLoraFile is { } loraFile)
        {
            lock (_loraLock)
            {
                string loraKey = ScopedLoraKey.Get("scoped_lora:", loraFile);
                bool loraIsLoaded = loraKey.Length > 0 && _loraHashToId.ContainsKey(loraKey);
                uint candidateLoraId = loraIsLoaded ? _loraHashToId[loraKey] : (uint)_loraHashToId.Count;
                if (!loraIsLoaded)
                {
                    var modelAssets = ModelAssets.Create(loraFile, modelPath: "");
                    lock (ExecutorLock) _executor.LoadLoRA(candidateLoraId, modelAssets);
                }
                loraId = AssignLoraIdLocked(loraKey, hasScopedLoraFile: true);
            }
        }
        // Find the audio LoRA id.
        if (config.AudioScopedLoraFile is { } audioLoraFile)
        {
            TryLoadingAudioExecutor();
            lock (_loraLock)
            {
                var audioExecutor = AcquireAudioExecutor();
                string audioLoraKey = ScopedLoraKey.Get("scoped_audio_lora:", audioLoraFile);
                bool audioLoraIsLoaded = audioLoraKey.Length > 0 && _loraHashToId.ContainsKey(audioLoraKey);
                uint candidateAudioLoraId = audioLoraIsLoaded ? _loraHashToId[audioLoraKey] : (uint)_loraHashToId.Count;
                if (!audioLoraIsLoaded) audioExecutor.LoadLoRA(candidateAudioLoraId, ModelAssets.Create(audioLoraFile, modelPath: ""));
                uint? audioLoraId = AssignLoraIdLocked(audioLoraKey, hasScopedLoraFile: true);
                audioExecutor.UseLoRA(audioLoraId!.Value);
            }
        }
        return loraId;
    }

    /// <summary>Port of <c>ResourceManager::AcquireExecutorWithContextHandler</c>: gives the executor to
    /// <paramref name="s"/>, saving the context of the session that had it (unless it was closed) and restoring
    /// <paramref name="s"/>'s.</summary>
    /// <summary>Serializes the work that runs on the caller's thread outside the execution manager's tasks (the audio
    /// session's encoder calls).</summary>
    internal SemaphoreSlim Gate { get; } = new(1, 1);

    internal T RunSerialized<T>(Func<T> work)
    {
        Gate.Wait();
        try
        {
            return work();
        }
        finally
        {
            Gate.Release();
        }
    }

    /// <summary>Port of <c>ResourceManager::AcquireExecutorWithContextHandler</c>: loads <paramref name="s"/>'s context in
    /// the executor. Between sessions that share a processed context only the runtime config and state are switched;
    /// otherwise the outgoing session's context is saved (unless it was closed and shares it with no other session) and
    /// the incoming one's restored.</summary>
    internal void EnsureActive(Session s)
    {
        if (s.IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        if (ReferenceEquals(_activeSession, s)) return;
        var current = _activeSession;
        // A released handler needs no snapshot once no other handler shares its processed context.
        bool discardCurrentHandler = current is { IsClosed: true } && current.Shared.NumHandlers == 1;
        if (current is not null && ReferenceEquals(s.Shared, current.Shared))
        {
            current.SavedConfig = _executor.GetRuntimeConfig();
            current.SavedState = _executor.GetRuntimeState();
            var (newConfig, newState) = s.RetrieveRuntimeConfigAndState();
            _executor.UpdateRuntimeConfig(newConfig);
            _executor.UpdateRuntimeState(newState);
        }
        else
        {
            // Save the outgoing context if it can still be used, then restore the incoming context.
            if (current is not null && !discardCurrentHandler)
            {
                current.SavedConfig = _executor.GetRuntimeConfig();
                current.SavedState = _executor.GetRuntimeState();
                current.Shared.SetProcessedContext(_executor.CloneProcessedContext());
            }
            var (newConfig, newState) = s.RetrieveRuntimeConfigAndState();
            _executor.RestoreContext(s.Shared.RetrieveProcessedContext(), newConfig, newState);
        }
        // Save the outgoing audio context (the audio executor holds its live state) if its handler is still needed, then
        // restore the incoming one.
        if (current is not null && !discardCurrentHandler && current.AudioContext is not null) current.AudioContext = AcquireAudioExecutor().CloneContext();
        if (s.AudioContext is { } audioContext) AcquireAudioExecutor().RestoreContext(audioContext.Clone());
        // The engine drops its reference to a released handler, which leaves the sessions sharing its context.
        if (current is { IsClosed: true }) current.Shared.RemoveHandler(current);
        _activeSession = s;
    }

    /// <summary>Port of <c>ResourceManager::CloneContextHandler</c>: <paramref name="clone"/> shares
    /// <paramref name="source"/>'s processed context, with copies of its runtime config and state (live from the executor
    /// when the source is loaded).</summary>
    internal void CloneContextHandler(Session source, Session clone)
    {
        // The clone's own (fresh) context is replaced: the engine no longer holds it.
        if (ReferenceEquals(_activeSession, clone))
        {
            clone.Shared.RemoveHandler(clone);
            _activeSession = null;
        }
        RuntimeConfig runtimeConfig;
        RuntimeState runtimeState;
        if (source.SavedConfig is not null && source.SavedState is not null)
        {
            runtimeConfig = new RuntimeConfig { SamplerParams = source.SavedConfig.SamplerParams?.Clone(), OutputHeads = source.SavedConfig.OutputHeads };
            runtimeState = source.SavedState.Clone();
        }
        else
        {
            if (!ReferenceEquals(_activeSession, source))
                throw LiteRtLmException.Internal("The provided context handler does not have the runtime config and runtime state, assuming it is " +
                                                 "loaded by the manager, but the manager does not have the same handler.");
            runtimeConfig = _executor.GetRuntimeConfig();
            runtimeState = _executor.GetRuntimeState();
        }
        clone.InitializeContextHandler(source.Shared, runtimeConfig, runtimeState);
    }

    /// <summary>The executor as <paramref name="s"/> uses it (the LockedLlmExecutor of its context handler).</summary>
    internal LockedLlmExecutor Locked(Session s) => new(_executor, s);

    /// <summary>The audio context of ResourceManager::CloneContextHandler: live from the audio executor when the session
    /// is loaded, otherwise a copy of its stored one.</summary>
    internal AudioStreamingContext? CloneAudioContextOf(Session s)
    {
        if (s.AudioContext is null) return null;
        return ReferenceEquals(_activeSession, s) ? AcquireAudioExecutor().CloneContext() : s.AudioContext.Clone();
    }

    /// <summary>Registers a session (RegisterNewSession): it gets a session id.</summary>
    private void Register(Session s)
    {
        s.SessionId = Interlocked.Increment(ref _nextSessionId) - 1;
        lock (_livingSessions) _livingSessions.Add(s);
    }

    /// <summary>ReleaseSession: drops the session's context; when it is the only session and has the audio modality,
    /// the audio executor is reset so that a streaming encoder starts clean for the next use.</summary>
    internal void Release(Session s)
    {
        bool resetAudio, empty;
        lock (_livingSessions)
        {
            resetAudio = _livingSessions.Count == 1 && _livingSessions.Contains(s) && s.Config.AudioModalityEnabled;
            _livingSessions.Remove(s);
            empty = _livingSessions.Count == 0;
        }
        if (resetAudio) _audioExecutor?.Reset();
        // The session drops its context handler: unless the engine has it loaded (it keeps it until another session
        // runs), it leaves the sessions sharing its processed context. ResetCurrentHandler: with no session left the
        // executor is reset and holds no handler.
        if (!ReferenceEquals(_activeSession, s)) s.Shared.RemoveHandler(s);
        if (empty)
        {
            _executor.Reset();
            _activeSession?.Shared.RemoveHandler(_activeSession);
            _activeSession = null;
        }
    }

    public void Dispose()
    {
        // ~ThreadedExecutionManager: waits until all the tasks are done.
        try
        {
            ExecutionManager.WaitUntilAllDone(DefaultTimeout);
        }
        catch (Exception e)
        {
            System.Diagnostics.Trace.TraceError($"Waiting for the engine's tasks failed: {e.Message}");
        }
        _executor.Dispose();
        _visionExecutor?.Dispose();
        _audioExecutor?.Dispose();
        _modelResources?.Dispose();
    }
}

/// <summary>Port of <c>SessionInterface::TaskController</c>: controls an asynchronous task.</summary>
public class TaskController
{
    /// <summary>Waits until the task is done (and its callback returned); DeadlineExceeded when
    /// <paramref name="timeout"/> is reached first.</summary>
    public virtual void WaitUntilDone(TimeSpan timeout) => throw LiteRtLmException.Unimplemented("Not implemented.");

    /// <summary>Cancels the task (a no-op once it is done).</summary>
    public virtual void Cancel() => throw LiteRtLmException.Unimplemented("Not implemented.");
}

/// <summary>Port of <c>SessionAdvanced</c>.</summary>
/// <remarks>Port note: upstream's asynchronous API takes <c>absl::AnyInvocable&lt;void(absl::StatusOr&lt;Responses&gt;)&gt;</c>
/// callbacks that see every state of a task (Created, Queued, Processing, the streamed responses, the end state or the
/// error); the port keeps that callback API (<see cref="StatusOr{T}"/>) rather than Tasks, whose single completion
/// cannot carry those calls. The synchronous methods are the asynchronous ones followed by <see cref="WaitUntilDone()"/>,
/// like upstream. Upstream's destructor (~SessionAdvanced) is <see cref="Close"/> (or <see cref="Dispose"/>).</remarks>
public class Session : IDisposable
{
    /// <summary>Port of <c>SessionAdvanced::SessionState</c>.</summary>
    private enum SessionState { Fresh, Prefilled, Decoded }

    /// <summary>Port of <c>AdvancedTaskController</c>.</summary>
    private sealed class AdvancedTaskController(int taskId, CancellationTokenSource cancelled, ExecutionManager executionManager, Session session)
        : TaskController
    {
        public int TaskId => taskId;

        public override void WaitUntilDone(TimeSpan timeout)
        {
            try
            {
                executionManager.WaitUntilDone(taskId, timeout);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded && timeout >= Engine.DefaultTimeout)
            {
                session._waitTimedOut = true;
                throw;
            }
        }

        public override void Cancel() => ExecutionManager.Cancel(cancelled);
    }

    private readonly Engine _engine;
    // mutex_: protects the session state and the last task ids.
    private readonly object _mutex = new();
    private SessionState _state = SessionState.Fresh;
    /// <summary>last_task_ids_: the last tasks that might be executing in the session.</summary>
    private HashSet<int> _lastTaskIds = [];
    /// <summary>Set when WaitUntilDone times out, so that Close cancels and releases at once.</summary>
    private volatile bool _waitTimedOut;
    /// <summary>Set by the first <see cref="Close"/>.</summary>
    private int _closeStarted;

    // ---- SessionInfo (the execution manager's state of the session) ----

    /// <summary>The session id (RegisterNewSession).</summary>
    internal int SessionId { get; set; }

    /// <summary>The session's active tasks (SessionInfo::active_tasks, under the execution manager's lock).</summary>
    internal HashSet<int> ActiveTasks { get; } = [];

    /// <summary>Set by ReleaseSession (SessionInfo::is_released).</summary>
    internal volatile bool IsReleased;

    internal RandomState RandomState { get; set; }

    /// <summary>The token the session's next decode starts from (SessionInfo::last_prefill_token_id): the last token of
    /// the context, see <see cref="ExecutionManager.UpdateLastPrefillTokenId"/>.</summary>
    internal int LastPrefillTokenId { get; set; }

    /// <summary>The session's external sampler (SessionInfo::sampler), created when the session config sets
    /// UseExternalSampler; null when the LLM executor samples.</summary>
    internal Sampler? Sampler { get; set; }

    internal StopTokenDetector StopTokenDetector { get; }

    /// <summary>Whether the session's last tasks ended with TaskState kMaxNumTokensReached: the tasks that follow them
    /// then get that state without running (a full context stays full until the session rewinds).</summary>
    internal bool MaxNumTokensReached
    {
        get
        {
            HashSet<int> lastTaskIds;
            lock (_mutex) lastTaskIds = [.. _lastTaskIds];
            return _engine.ExecutionManager.AnyTaskInState(lastTaskIds, TaskState.MaxNumTokensReached);
        }
    }

    public SessionConfig Config { get; }

    /// <summary>The processed context the session shares (its context handler's shared_processed_context_).</summary>
    internal SharedProcessedContext Shared { get; private set; } = null!;

    /// <summary>The session's runtime config and state while the executor does not have them (null while it does).</summary>
    internal RuntimeConfig? SavedConfig { get; set; }
    internal RuntimeState? SavedState { get; set; }

    /// <summary>Gives the session a context handler over <paramref name="shared"/> (leaving the one it had).</summary>
    internal void InitializeContextHandler(SharedProcessedContext shared, RuntimeConfig runtimeConfig, RuntimeState runtimeState)
    {
        Shared?.RemoveHandler(this);
        Shared = shared;
        shared.AddHandler(this);
        SavedConfig = runtimeConfig;
        SavedState = runtimeState;
    }

    /// <summary>Port of <c>ContextHandler::UpdateSharedProcessedContext</c>.</summary>
    internal void UpdateSharedProcessedContext(SharedProcessedContext newShared)
    {
        if (ReferenceEquals(Shared, newShared)) return;
        Shared.RemoveHandler(this);
        Shared = newShared;
        newShared.AddHandler(this);
    }

    /// <summary>RetrieveRuntimeConfig / RetrieveRuntimeState: the executor takes them.</summary>
    internal (RuntimeConfig Config, RuntimeState State) RetrieveRuntimeConfigAndState()
    {
        var config = SavedConfig ?? throw LiteRtLmException.Internal("Runtime config not found.");
        var state = SavedState ?? throw LiteRtLmException.Internal("Runtime state not found.");
        SavedConfig = null;
        SavedState = null;
        return (config, state);
    }

    /// <summary>The session's audio context (the context handler's): the streaming encoder's state while another session
    /// has the audio executor; null for sessions without the audio modality or with a static encoder.</summary>
    internal AudioStreamingContext? AudioContext { get; set; }

    internal Engine Engine => _engine;

    /// <summary>The session's benchmark info (the execution manager's SessionInfo::benchmark_info); null when
    /// benchmarking is disabled.</summary>
    internal BenchmarkInfo? BenchmarkInfo { get; set; }

    /// <summary>Port of <c>GetBenchmarkInfo</c>: a copy of the session's benchmark info.</summary>
    public BenchmarkInfo GetBenchmarkInfo() => BenchmarkInfo?.Clone() ??
        throw LiteRtLmException.Internal("Benchmark is not enabled. Please make sure the BenchmarkParams is set in the EngineSettings.");

    /// <summary>Port of <c>GetMutableBenchmarkInfo</c> (ExecutionManager::GetMutableBenchmarkInfo): the session's
    /// benchmark info itself.</summary>
    public BenchmarkInfo GetMutableBenchmarkInfo() => BenchmarkInfo ??
        throw LiteRtLmException.InvalidArgument("Session does not have benchmark info.");

    public bool IsClosed { get; private set; }

    internal Session(Engine engine, SessionConfig config)
    {
        _engine = engine;
        Config = config;
        // RegisterNewSession: the stop token detector of the session's stop token sequences.
        StopTokenDetector = new StopTokenDetector(config.NumOutputCandidates);
        foreach (var s in config.StopTokenIds) StopTokenDetector.AddStopTokenSequence(s);
        RandomState = RandomState.FromSeed(config.SamplerParams.Seed);
    }

    private ExecutionManager ExecutionManager => _engine.ExecutionManager;

    private ExecutionManager CheckedExecutionManager()
    {
        if (IsClosed) throw LiteRtLmException.FailedPrecondition("The session is closed.");
        return _engine.ExecutionManager;
    }

    /// <summary>SessionUtils.ApplyPromptTemplates with the session's config and the engine's tokenizer.</summary>
    private List<InputData> ApplyPromptTemplates(IReadOnlyList<InputData> contents, SessionUtils.ContentType contentType, bool isFirstTurn) =>
        SessionUtils.ApplyPromptTemplates(contents, contentType, Config, _engine.Tokenizer, isFirstTurn);

    /// <summary>SessionUtils.PreprocessContents with the session's config, the engine's tokenizer and the session's
    /// benchmark info.</summary>
    private List<InputData> PreprocessContents(IReadOnlyList<InputData> contents) =>
        SessionUtils.PreprocessContents(contents, Config, _engine.Tokenizer, BenchmarkInfo);

    /// <summary>Port of <c>ForgetPrefillIfInputDoesNotFit</c>: the callback of prefill task <paramref name="taskId"/>,
    /// which calls <paramref name="callback"/>. A prefill whose input does not fit in the context window fails with
    /// ResourceExhausted before it changes the context; if no task follows it yet, the session goes back to the state and
    /// the task dependencies it had before the prefill, so that the next task does not depend on the failed one.</summary>
    private Action<StatusOr<Responses>> ForgetPrefillIfInputDoesNotFit(int taskId, Action<StatusOr<Responses>>? callback)
    {
        var stateBeforePrefill = _state;
        var taskIdsBeforePrefill = _lastTaskIds;
        return responses =>
        {
            if (responses.Code == StatusCode.ResourceExhausted)
            {
                lock (_mutex)
                {
                    if (_lastTaskIds.Count == 1 && _lastTaskIds.Contains(taskId))
                    {
                        _state = stateBeforePrefill;
                        _lastTaskIds = taskIdsBeforePrefill;
                    }
                }
            }
            callback?.Invoke(responses);
        };
    }

    /// <summary>Port of <c>RunPrefill</c>: prefills <paramref name="contents"/> (BOS and prompt templates applied) and
    /// waits until the session is done. An input that doesn't fit in the space left in the context window fails with
    /// ResourceExhausted and leaves the context unchanged; the session can still be used.</summary>
    public void RunPrefill(IReadOnlyList<InputData> contents) => _ = RunPrefillAndGetFinalResponses(contents);

    /// <summary>RunPrefill that returns the prefill's last response: an OK prefill can still end in a state other than
    /// kDone, such as kDependentTaskFailed when an earlier task of the session failed.</summary>
    internal Responses RunPrefillAndGetFinalResponses(IReadOnlyList<InputData> contents)
    {
        StatusOr<Responses> status = new Responses(TaskState.Unknown);
        RunPrefillAsync(contents, r =>
        {
            if (!r.Ok || TaskStates.IsTaskEndState(r.Value.TaskState)) status = r;
        });
        // Waits on the session, whose timeout restarts on progress, rather than on the task, whose timeout is a total
        // deadline.
        WaitOrCancel();
        return status.Value;
    }

    /// <summary>RunPrefill of raw texts.</summary>
    public void RunPrefill(IReadOnlyList<string> contents) => RunPrefill(contents.Select(c => (InputData)new InputText(c)).ToList());

    public void RunPrefill(string text) => RunPrefill([new InputText(text)]);

    /// <summary>Waits until the session is done; if that fails (e.g. on the stall timeout), cancels its tasks and
    /// rethrows.</summary>
    private void WaitOrCancel()
    {
        try
        {
            WaitUntilDone();
        }
        catch (LiteRtLmException)
        {
            CancelProcess();
            throw;
        }
    }

    /// <summary>Port of <c>RunPrefillAsync</c>: queues the prefill of <paramref name="contents"/> and returns at once;
    /// <paramref name="callback"/> receives the task's states and finally its end state or error.</summary>
    public TaskController RunPrefillAsync(IReadOnlyList<InputData> contents, Action<StatusOr<Responses>>? callback) =>
        RunPrefillAsync(contents, callback, default);

    /// <summary><see cref="RunPrefillAsync(IReadOnlyList{InputData}, Action{StatusOr{Responses}}?)"/> that
    /// <paramref name="cancellation"/> cancels like the task controller.</summary>
    /// <remarks>Port note: the port's CancellationToken of the conversation's turns. A prefill that it cancelled is, like a
    /// prefill that doesn't fit, dropped from the session's task dependencies when no task follows it yet, so that the
    /// session's next tasks run (a task cancelled through its controller or <see cref="CancelProcess"/> leaves its
    /// dependents cancelled, like upstream).</remarks>
    internal TaskController RunPrefillAsync(IReadOnlyList<InputData> contents, Action<StatusOr<Responses>>? callback, CancellationToken cancellation)
    {
        if (contents.Count == 0) throw LiteRtLmException.InvalidArgument("Input is empty.");
        lock (_mutex)
        {
            var cancelled = new CancellationTokenSource();
            var executionManager = CheckedExecutionManager();
            List<InputData> preprocessedContents;
            // A benchmark with num_prefill_tokens > 0 prefills the contents without prompt templates (and BOS).
            if (BenchmarkInfo is not null && BenchmarkInfo.GetBenchmarkParams().NumPrefillTokens > 0)
                preprocessedContents = PreprocessContents(contents);
            else
            {
                bool isFirstTurn = _state == SessionState.Fresh;
                var contentType = Config.ApplyPromptTemplateInSession
                    ? isFirstTurn || _state == SessionState.Decoded ? SessionUtils.ContentType.First : SessionUtils.ContentType.Middle
                    : SessionUtils.ContentType.NA;
                preprocessedContents = PreprocessContents(ApplyPromptTemplates(contents, contentType, isFirstTurn));
            }
            int taskId = executionManager.GetNewTaskId();
            var registration = new CancellationRegistrationHolder();
            executionManager.AddPrefillTask(this, taskId, preprocessedContents, _lastTaskIds, cancelled,
                ForgetPrefillIfInputDoesNotFit(taskId, ForgetIfCancelledBy(cancellation, taskId, registration, callback)));
            _state = SessionState.Prefilled;
            _lastTaskIds = [taskId];
            var controller = new AdvancedTaskController(taskId, cancelled, executionManager, this);
            if (cancellation.CanBeCanceled) registration.Set(cancellation.Register(controller.Cancel));
            return controller;
        }
    }

    /// <summary>Holds the registration of a task's CancellationToken until the task ends.</summary>
    private sealed class CancellationRegistrationHolder
    {
        private CancellationTokenRegistration _registration;
        private bool _ended;

        public void Set(CancellationTokenRegistration registration)
        {
            bool ended;
            lock (this)
            {
                ended = _ended;
                if (!ended) _registration = registration;
            }
            if (ended) registration.Dispose();
        }

        public void End()
        {
            CancellationTokenRegistration registration;
            lock (this)
            {
                _ended = true;
                registration = _registration;
                _registration = default;
            }
            registration.Dispose();
        }
    }

    /// <summary>The callback of task <paramref name="taskId"/> for a task that <paramref name="cancellation"/> cancels: once
    /// it ended Cancelled with <paramref name="cancellation"/> cancelled and no task follows it yet, the session goes back to
    /// the state and the task dependencies it had before the task.</summary>
    private Action<StatusOr<Responses>>? ForgetIfCancelledBy(CancellationToken cancellation, int taskId, CancellationRegistrationHolder registration,
        Action<StatusOr<Responses>>? callback)
    {
        if (!cancellation.CanBeCanceled) return callback;
        var stateBeforeTask = _state;
        var taskIdsBeforeTask = _lastTaskIds;
        return responses =>
        {
            bool isEnd = !responses.Ok || TaskStates.IsTaskEndState(responses.Value.TaskState);
            if (isEnd) registration.End();
            if (isEnd && cancellation.IsCancellationRequested && responses.Ok && responses.Value.TaskState == TaskState.Cancelled)
            {
                lock (_mutex)
                {
                    if (_lastTaskIds.Count == 1 && _lastTaskIds.Contains(taskId))
                    {
                        _state = stateBeforeTask;
                        _lastTaskIds = taskIdsBeforeTask;
                    }
                }
            }
            callback?.Invoke(responses);
        };
    }

    /// <summary>Port of <c>PrefillPreprocessedContents</c>: like <see cref="RunPrefillAsync"/>, for contents that are
    /// already preprocessed (token ids, image / audio tensors): no BOS or prompt templates are added.</summary>
    public TaskController PrefillPreprocessedContents(IReadOnlyList<InputData> preprocessedContents, Action<StatusOr<Responses>>? callback)
    {
        lock (_mutex)
        {
            var cancelled = new CancellationTokenSource();
            var executionManager = CheckedExecutionManager();
            int taskId = executionManager.GetNewTaskId();
            executionManager.AddPrefillTask(this, taskId, [.. preprocessedContents], _lastTaskIds, cancelled,
                ForgetPrefillIfInputDoesNotFit(taskId, callback));
            _state = SessionState.Prefilled;
            _lastTaskIds = [taskId];
            return new AdvancedTaskController(taskId, cancelled, executionManager, this);
        }
    }

    /// <summary>Port of <c>RunDecode</c>: decodes until a stop token, the output budget or the context limit.</summary>
    public Responses RunDecode(int? maxOutputTokens = null, Action<Responses>? onStep = null, CancellationToken cancellation = default) =>
        RunDecode(new DecodeConfig { MaxOutputTokens = maxOutputTokens }, onStep, cancellation);

    /// <summary>Port of <c>RunDecode(decode_config)</c>: decodes with the config's output limit and decoding constraints
    /// and waits until the session is done; the streamed responses are collected into one.</summary>
    /// <remarks>Port note: <paramref name="onStep"/> (each streamed response) and <paramref name="cancellation"/> are the
    /// port's. A decode that <paramref name="cancellation"/> cancels fails with Cancelled ("Process cancelled."), and one
    /// whose <paramref name="onStep"/> throws ends before its next step with that exception; either is then, like a
    /// prefill that doesn't fit, dropped from the session's task dependencies, so that the session's next tasks run (a
    /// decode cancelled by <see cref="CancelProcess"/> returns its Cancelled state like upstream).</remarks>
    public Responses RunDecode(DecodeConfig decodeConfig, Action<Responses>? onStep = null, CancellationToken cancellation = default)
    {
        int numCandidates = Config.NumOutputCandidates;
        var collected = new Responses(TaskState.Created)
        {
            Texts = [.. Enumerable.Repeat("", numCandidates)],
            Scores = [.. new float[numCandidates]],
            TokenIds = [.. Enumerable.Range(0, numCandidates).Select(_ => Array.Empty<int>())],
        };
        Exception? error = null;
        Exception? onStepError = null;
        using var onStepFailed = new CancellationTokenSource();
        using var decodeCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellation, onStepFailed.Token);
        int numDecodeTokens = 0;
        var tokenIds = Enumerable.Range(0, numCandidates).Select(_ => new List<int>()).ToArray();
        void DecodeSyncCallback(StatusOr<Responses> result)
        {
            if (error is not null || onStepError is not null) return;
            if (!result.Ok)
            {
                error = result.Error;
                return;
            }
            var responses = result.Value;
            collected.TaskState = responses.TaskState;
            bool isEnd = TaskStates.IsTaskEndState(responses.TaskState);
            // A response of a task that is not completed and has no text or score adds nothing.
            if (!isEnd && responses.Texts.Count == 0 && responses.Scores.Count == 0) return;
            if (!isEnd && responses.Texts.Count > 0 && onStep is not null)
            {
                try
                {
                    onStep(responses);
                }
                catch (Exception e)
                {
                    // The step callback's failure ends the decode like a cancellation (before its next step) and is
                    // rethrown.
                    onStepError = e;
                    onStepFailed.Cancel();
                    return;
                }
            }
            // Accumulates the scores, the texts and the token ids.
            if (collected.Scores.Count == responses.Scores.Count)
                for (int i = 0; i < responses.Scores.Count; i++) collected.Scores[i] += responses.Scores[i];
            if (collected.Texts.Count == responses.Texts.Count)
            {
                numDecodeTokens++;
                for (int i = 0; i < responses.Texts.Count; i++) collected.Texts[i] += responses.Texts[i];
            }
            else if (responses.Texts.Count > 0)
            {
                error = LiteRtLmException.Internal($"Decode responses size mismatch: {collected.Texts.Count} vs {responses.Texts.Count}");
                return;
            }
            if (tokenIds.Length == responses.TokenIds.Count)
                for (int i = 0; i < responses.TokenIds.Count; i++) tokenIds[i].AddRange(responses.TokenIds[i]);
            // Normalizes the scores by the number of decode tokens once the task is completed.
            if (isEnd)
            {
                collected.ExecutorStats = responses.ExecutorStats;
                for (int i = 0; i < responses.Scores.Count; i++) collected.Scores[i] /= Math.Max(1, numDecodeTokens);
            }
        }
        HashSet<int> taskIdsBeforeDecode;
        int decodeTaskId;
        lock (_mutex)
        {
            taskIdsBeforeDecode = _lastTaskIds;
            RunDecodeAsyncLocked(DecodeSyncCallback, decodeConfig, decodeCancellation.Token);
            decodeTaskId = _lastTaskIds.Single();
        }
        WaitOrCancel();
        void ForgetDecode()
        {
            lock (_mutex)
            {
                if (_lastTaskIds.Count == 1 && _lastTaskIds.Contains(decodeTaskId)) _lastTaskIds = taskIdsBeforeDecode;
            }
        }
        if (onStepError is not null)
        {
            ForgetDecode();
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(onStepError);
        }
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
        if (collected.TaskState == TaskState.Cancelled && cancellation.IsCancellationRequested)
        {
            ForgetDecode();
            throw new LiteRtLmException(StatusCode.Cancelled, "Process cancelled.");
        }
        for (int i = 0; i < numCandidates; i++) collected.TokenIds[i] = [.. tokenIds[i]];
        return collected;
    }

    /// <summary>Port of <c>RunDecodeAsync</c>: queues the decode (after the prompt template's model prefix) and returns
    /// at once; <paramref name="callback"/> receives the task's states, each streamed response and finally the end state
    /// (with the turn's executor stats) or the error.</summary>
    public TaskController RunDecodeAsync(Action<StatusOr<Responses>>? callback, DecodeConfig? decodeConfig = null)
    {
        lock (_mutex) return RunDecodeAsyncLocked(callback, decodeConfig ?? new DecodeConfig(), default);
    }

    /// <summary><see cref="RunDecodeAsync(Action{StatusOr{Responses}}?, DecodeConfig?)"/> that
    /// <paramref name="cancellation"/> cancels like the task controller.</summary>
    /// <remarks>Port note: see <see cref="RunPrefillAsync(IReadOnlyList{InputData}, Action{StatusOr{Responses}}?, CancellationToken)"/>:
    /// a decode that <paramref name="cancellation"/> cancelled is dropped from the session's task dependencies (its tokens
    /// stay in the context).</remarks>
    internal TaskController RunDecodeAsync(Action<StatusOr<Responses>>? callback, DecodeConfig decodeConfig, CancellationToken cancellation)
    {
        lock (_mutex)
        {
            var registration = new CancellationRegistrationHolder();
            var controller = RunDecodeAsyncLocked(callback, decodeConfig, default, cancellation, registration);
            if (cancellation.CanBeCanceled) registration.Set(cancellation.Register(controller.Cancel));
            return controller;
        }
    }

    private TaskController RunDecodeAsyncLocked(Action<StatusOr<Responses>>? callback, DecodeConfig decodeConfig, CancellationToken extraCancellation,
        CancellationToken forgetCancellation = default, CancellationRegistrationHolder? registration = null)
    {
        if (_state != SessionState.Prefilled) throw LiteRtLmException.Internal("Session is not prefilled yet.");
        var cancelled = new CancellationTokenSource();
        var executionManager = CheckedExecutionManager();
        // A last prefill before the decode sets the prompt up for it (the model turn prefix).
        if (Config.ApplyPromptTemplateInSession)
        {
            var templatedContents = ApplyPromptTemplates([new InputText("")], SessionUtils.ContentType.Last, isFirstTurn: false);
            if (templatedContents.Count > 0)
            {
                var preprocessedContents = PreprocessContents(templatedContents);
                int prefillTaskId = executionManager.GetNewTaskId();
                executionManager.AddPrefillTask(this, prefillTaskId, preprocessedContents, _lastTaskIds, cancelled, _ => { });
                _lastTaskIds = [prefillTaskId];
            }
        }
        _state = SessionState.Decoded;
        int taskId = executionManager.GetNewTaskId();
        // AddDecodeTask: the decode config's suppress tokens, or else the session config's.
        if (decodeConfig.SuppressTokensConfig is null && Config.SuppressTokens.Count > 0)
        {
            decodeConfig = decodeConfig.Clone();
            decodeConfig.SuppressTokensConfig = new SuppressTokensConfig(Config.SuppressTokens);
        }
        if (registration is not null) callback = ForgetIfCancelledBy(forgetCancellation, taskId, registration, callback);
        executionManager.AddDecodeTask(this, taskId, _lastTaskIds, decodeConfig, decodeConfig.MaxOutputTokens ?? Config.MaxOutputTokens, cancelled,
            callback, extraCancellation);
        _lastTaskIds = [taskId];
        return new AdvancedTaskController(taskId, cancelled, executionManager, this);
    }

    /// <summary>Port of <c>ValidateScoringTargets</c>: one target text, or several that are each a single token (with
    /// one output candidate).</summary>
    private void ValidateScoringTargets(IReadOnlyList<string> targetText)
    {
        if (targetText.Count == 0) throw LiteRtLmException.InvalidArgument("Target text must not be empty.");
        if (targetText.Count == 1) return;
        if (Config.NumOutputCandidates != 1)
            throw LiteRtLmException.InvalidArgument("Scoring several target texts requires num_output_candidates == 1.");
        bool allSingleToken = targetText.All(text =>
        {
            try
            {
                return _engine.Tokenizer.TextToTokenIds(text).Length == 1;
            }
            catch (LiteRtLmException)
            {
                return false;
            }
        });
        if (!allSingleToken) throw LiteRtLmException.InvalidArgument("Target text size should be 1 unless every target text is a single token.");
    }

    /// <summary>Port of <c>RunTextScoring</c>: log-likelihoods of the target texts after the prefilled context.</summary>
    public Responses RunTextScoring(IReadOnlyList<string> targetTexts, bool storeTokenLengths = false)
    {
        StatusOr<Responses>? collected = null;
        RunTextScoringAsync(targetTexts, r => collected = r, storeTokenLengths);
        WaitOrCancel();
        return collected?.Value ?? throw LiteRtLmException.Internal("The scoring task gave no responses.");
    }

    /// <summary>Port of <c>RunTextScoringAsync</c>: queues the scoring of <paramref name="targetText"/> (rejected before
    /// any work is queued if the targets are invalid) and returns at once.</summary>
    public TaskController RunTextScoringAsync(IReadOnlyList<string> targetText, Action<StatusOr<Responses>>? callback, bool storeTokenLengths = false)
    {
        lock (_mutex)
        {
            ValidateScoringTargets(targetText);
            var executionManager = CheckedExecutionManager();
            var cancelled = new CancellationTokenSource();
            int taskId = executionManager.GetNewTaskId();
            executionManager.AddTextScoringTask(this, taskId, _lastTaskIds, [.. targetText], storeTokenLengths, cancelled, callback);
            return new AdvancedTaskController(taskId, cancelled, executionManager, this);
        }
    }

    /// <summary>Port of <c>GenerateContent</c> (deprecated upstream in favour of Conversation or RunPrefill /
    /// RunDecode): prefill then decode.</summary>
    public Responses GenerateContent(IReadOnlyList<InputData> contents)
    {
        RunPrefill(contents);
        return RunDecode(new DecodeConfig());
    }

    /// <summary>Port of <c>GenerateContentStream</c> (deprecated upstream): queues the prefill and, once it is done, the
    /// decode, whose responses stream to <paramref name="callback"/>; returns at once. A prefill that fails passes its
    /// error to the callback; one that ends otherwise than done, Cancelled ("Prefill task finished in cancelled state.").</summary>
    public void GenerateContentStream(IReadOnlyList<InputData> contents, Action<StatusOr<Responses>> callback, DecodeConfig? decodeConfig = null)
    {
        decodeConfig ??= new DecodeConfig();
        void PrefillCallback(StatusOr<Responses> prefillResponses)
        {
            if (!prefillResponses.Ok)
            {
                callback(prefillResponses);
                return;
            }
            var state = prefillResponses.Value.TaskState;
            if (state == TaskState.Done)
            {
                try
                {
                    RunDecodeAsync(callback, decodeConfig);
                }
                catch (LiteRtLmException e)
                {
                    System.Diagnostics.Trace.TraceError($"Failed to start decode task: {e.Message}");
                }
            }
            else if (TaskStates.IsTaskEndState(state))
            {
                callback(new LiteRtLmException(StatusCode.Cancelled, "Prefill task finished in cancelled state."));
            }
        }
        RunPrefillAsync(contents, PrefillCallback);
    }

    /// <summary>Port of <c>CancelProcess</c>: cancels the session's ongoing and queued tasks (they end with
    /// Cancelled; the tasks that depend on them with DependentTaskCancelled). Reusing the session afterwards is not
    /// supported upstream (its next tasks depend on the cancelled ones).</summary>
    public void CancelProcess()
    {
        if (IsClosed) return;
        try
        {
            ExecutionManager.CancelAllTasksInSession(this);
        }
        catch (LiteRtLmException e)
        {
            System.Diagnostics.Trace.TraceError($"Failed to cancel all tasks in session: {e.Message}");
        }
    }

    /// <summary>Port of <c>WaitUntilDone</c>: waits until all tasks of the session are done; DeadlineExceeded only if no
    /// task made progress for <see cref="Engine.DefaultTimeout"/>.</summary>
    public void WaitUntilDone()
    {
        var executionManager = CheckedExecutionManager();
        try
        {
            executionManager.WaitUntilSessionDone(this, Engine.DefaultTimeout);
            _waitTimedOut = false;
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.DeadlineExceeded)
        {
            _waitTimedOut = true;
            throw;
        }
    }

    /// <summary>Port of <c>SessionAdvanced::Clone</c>: <see cref="CloneAsync"/>, then waits until the clone is done.</summary>
    /// <remarks>Port note: like upstream's unique_ptr, a clone that is not returned is closed (~SessionAdvanced).</remarks>
    public Session Clone()
    {
        Exception? error = null;
        Session clone;
        lock (_mutex) clone = CloneAsyncLocked(r => error = r.Error);
        try
        {
            clone.WaitUntilDone();
        }
        catch (LiteRtLmException)
        {
            clone.CancelProcess();
            clone.Close();
            throw;
        }
        if (error is not null)
        {
            clone.Close();
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
        }
        return clone;
    }

    /// <summary>Port of <c>CloneAsync</c>: a new session on the same engine that gets, once this session's queued tasks
    /// are done (AddCloneSessionTask), this session's processed context (shared, CloneContextHandler), copies of its
    /// runtime config and state, random state, last prefill token and benchmark info; it has this session's config and
    /// state now. Checkpoints are not copied. Returns at once; <paramref name="callback"/> receives the clone task's
    /// states.</summary>
    public Session CloneAsync(Action<StatusOr<Responses>>? callback)
    {
        lock (_mutex) return CloneAsyncLocked(callback);
    }

    /// <summary>A new session of this session's kind (CloneAsyncLocked).</summary>
    private protected virtual Session CreateClone() => new(_engine, Config);

    private Session CloneAsyncLocked(Action<StatusOr<Responses>>? callback)
    {
        var executionManager = CheckedExecutionManager();
        int taskId = executionManager.GetNewTaskId();
        // RegisterNewSession: the clone starts with a context of its own, which the clone task replaces.
        var clone = _engine.RegisterNewSession(CreateClone(), Config, BenchmarkInfo?.Clone());
        executionManager.AddCloneSessionTask(this, taskId, _lastTaskIds, clone, new CancellationTokenSource(), callback);
        _lastTaskIds = [taskId];
        clone._state = _state;
        clone._lastTaskIds = [taskId];
        return clone;
    }

    /// <summary>Closes the session (~SessionAdvanced): waits for its tasks (cancels them if that fails, e.g. on the
    /// stall timeout), or, if a wait for the session already timed out, cancels them without waiting again; then releases
    /// it; its context is dropped. Closing a closed session does nothing.</summary>
    public void Close()
    {
        if (Interlocked.Exchange(ref _closeStarted, 1) != 0) return;
        var executionManager = ExecutionManager;
        if (_waitTimedOut)
        {
            System.Diagnostics.Trace.TraceWarning($"Session {SessionId} already timed out waiting for in-flight tasks; cancelling and releasing without waiting again.");
            executionManager.CancelAllTasksInSession(this);
        }
        else
        {
            if (executionManager.HasActiveTasks(this))
                System.Diagnostics.Trace.TraceWarning($"Session {SessionId} destroyed before in-flight tasks finished; waiting for completion before releasing the session.");
            try
            {
                executionManager.WaitUntilSessionDone(this, Engine.DefaultTimeout);
            }
            catch (LiteRtLmException e)
            {
                System.Diagnostics.Trace.TraceWarning($"Waiting for in-flight tasks while closing the session failed: {e.Message}");
                executionManager.CancelAllTasksInSession(this);
            }
            catch (Exception e)
            {
                // A callback's exception is the caller's to observe, not the release's.
                System.Diagnostics.Trace.TraceWarning($"A callback of the session failed: {e.Message}");
            }
        }
        executionManager.ReleaseSession(this);
        lock (_engine.ExecutorLock) _engine.Release(this);
        IsClosed = true;
    }

    /// <summary><see cref="Close"/>.</summary>
    public void Dispose()
    {
        Close();
        GC.SuppressFinalize(this);
    }

    /// <summary>Port of <c>GetCurrentStep</c>.</summary>
    public int CurrentStep
    {
        get
        {
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                return _engine.LlmExecutor.CurrentStep;
            }
        }
    }

    /// <summary>Port of <c>CheckpointInfo</c>.</summary>
    private sealed record Checkpoint(int Step, SessionState State, HashSet<int> LastTaskIds, ExecutorProcessedContext? Context);

    private readonly Dictionary<string, Checkpoint> _checkpoints = new(StringComparer.Ordinal);

    private void DropCheckpointsAfter(int step)
    {
        foreach (var k in _checkpoints.Where(p => p.Value.Step > step).Select(p => p.Key).ToList()) _checkpoints.Remove(k);
    }

    /// <summary>Port of <c>SaveCheckpoint</c>: remembers the current step under <paramref name="label"/>.</summary>
    public void SaveCheckpoint(string label)
    {
        lock (_mutex)
        lock (_engine.ExecutorLock)
        {
            _engine.EnsureActive(this);
            _checkpoints[label] = new Checkpoint(_engine.LlmExecutor.CurrentStep, _state, _lastTaskIds, null);
        }
    }

    /// <summary>Port of <c>RewindToCheckpoint</c>: also restores the task dependencies of the checkpoint, so that a task
    /// that failed after it doesn't fail the tasks that follow the rewind.</summary>
    public void RewindToCheckpoint(string label)
    {
        lock (_mutex)
        {
            if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
            _state = cp.State;
            _lastTaskIds = cp.LastTaskIds;
            DropCheckpointsAfter(cp.Step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                var executor = _engine.Locked(this);
                executor.SetCurrentStep(cp.Step);
                ExecutionManager.UpdateLastPrefillTokenId(executor, this);
            }
        }
    }

    /// <summary>Port of <c>RewindToStep</c>: moves the session to <paramref name="step"/> (prefilled past step 0, fresh
    /// at it) and drops the checkpoints after it. It breaks the dependency chain: the end states of the earlier tasks
    /// no longer carry over.</summary>
    public void RewindToStep(int step)
    {
        lock (_mutex)
        {
            CheckedExecutionManager();
            _state = step > 0 ? SessionState.Prefilled : SessionState.Fresh;
            _lastTaskIds = [];
            DropCheckpointsAfter(step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                var executor = _engine.Locked(this);
                executor.SetCurrentStep(step);
                ExecutionManager.UpdateLastPrefillTokenId(executor, this);
            }
        }
    }

    /// <summary>Port of <c>SaveContext</c>: saves the executor context under <paramref name="label"/>.</summary>
    public void SaveContext(string label)
    {
        lock (_mutex)
        lock (_engine.ExecutorLock)
        {
            _engine.EnsureActive(this);
            int currentStep = _engine.LlmExecutor.CurrentStep;
            // The context saved with the same label is released first, so that both are not alive at once.
            _checkpoints.Remove(label);
            _checkpoints[label] = new Checkpoint(currentStep, _state, _lastTaskIds, _engine.Locked(this).SaveContext());
        }
    }

    /// <summary>Port of <c>RestoreContext</c>: restores and consumes the context saved under <paramref name="label"/>.</summary>
    public void RestoreContext(string label)
    {
        lock (_mutex)
        {
            if (!_checkpoints.TryGetValue(label, out var cp)) throw LiteRtLmException.NotFound($"Checkpoint not found: {label}");
            if (cp.Context is null) throw LiteRtLmException.FailedPrecondition($"Checkpoint does not contain context: {label}");
            _state = cp.State;
            _lastTaskIds = cp.LastTaskIds;
            _checkpoints.Remove(label);
            DropCheckpointsAfter(cp.Step);
            lock (_engine.ExecutorLock)
            {
                _engine.EnsureActive(this);
                var executor = _engine.Locked(this);
                executor.SetCurrentStep(cp.Step);
                ExecutionManager.UpdateLastPrefillTokenId(executor, this);
                executor.RestoreContext(cp.Context);
                ExecutionManager.UpdateLastPrefillTokenId(executor, this);
            }
        }
    }
}
