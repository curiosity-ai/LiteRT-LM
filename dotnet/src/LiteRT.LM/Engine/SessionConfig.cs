// Port of SessionConfig (runtime/engine/engine_settings.{h,cc}): CreateDefault, MaybeUpdateAndValidate and
// MergeSamplerParams.
// Port note: ExecutorBackendRegistry (custom backends and their traits: default sampler backend, use_external_sampler)
// is not ported; MaybeUpdateAndValidate resolves the sampler backend as for an unregistered backend.
using Litert.Lm.Proto;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>SessionConfig</c> (text sessions).</summary>
public sealed class SessionConfig
{
    public SamplerParameters SamplerParams { get; set; } = new() { Type = SamplerParameters.Types.Type.Unspecified };
    public int MaxOutputTokens { get; set; } = int.MaxValue;
    public bool ApplyPromptTemplateInSession { get; set; } = true;
    public int StartTokenId { get; set; } = -1;
    public List<int[]> StopTokenIds { get; set; } = [];
    public int NumOutputCandidates { get; set; } = 1;
    /// <summary>The backend of the sampler (GetSamplerBackend); Unspecified: MaybeUpdateAndValidate resolves it from the
    /// sampler parameters, the model's metadata or the main executor's backend.</summary>
    public Executor.Backend SamplerBackend { get; set; } = Executor.Backend.Unspecified;
    /// <summary>Whether the session samples with a sampler of its own (UseExternalSampler) instead of the LLM executor's:
    /// the decode then takes logits from the executor (DecodeLogits) and samples them on <see cref="SamplerBackend"/>,
    /// which must be the CPU.</summary>
    public bool UseExternalSampler { get; set; }
    public PromptTemplates? PromptTemplates { get; set; }
    /// <summary>The model type (GetLlmModelType); filled from the model's metadata by MaybeUpdateAndValidate when unset.</summary>
    public LlmModelType? LlmModelType { get; set; }
    public HashSet<int> SuppressTokens { get; set; } = [];
    /// <summary>Whether the session takes audio input: the audio executor is loaded when the session is created and,
    /// for a streaming encoder, the session gets its own audio (streaming state) context.</summary>
    public bool AudioModalityEnabled { get; set; }
    /// <summary>Whether the session takes image input: the vision executor is loaded when the session is created.</summary>
    public bool VisionModalityEnabled { get; set; }
    /// <summary>Whether Engine.CreateSession creates an <see cref="AudioSessionAdvanced"/>.</summary>
    public bool EnableAudioSessionAdvanced { get; set; }
    /// <summary>The session's speculative decoding (MTP) configuration; fields left unset inherit the engine's when the
    /// session is created.</summary>
    public Executor.SpeculativeDecodingConfig SpeculativeDecodingConfig { get; set; } = new();
    /// <summary>Port of <c>GetScopedLoraFile</c> / <c>SetScopedLoraFile</c>: the LoRA the session applies to the model
    /// (null: none). Sessions given the same file share one loaded LoRA. The caller keeps the file open while sessions
    /// are created with it (upstream shares it, shared_ptr).</summary>
    public Util.ScopedFile? ScopedLoraFile { get; set; }
    /// <summary>Port of <c>GetAudioScopedLoraFile</c> / <c>SetAudioScopedLoraFile</c>: the LoRA of the audio encoder.</summary>
    public Util.ScopedFile? AudioScopedLoraFile { get; set; }

    /// <summary>Port of <c>EnableConfiguredModalities</c> (c/c_api_internal.cc, what the C API and the Python binding do
    /// for every session / conversation): the modalities whose executor settings the engine has.</summary>
    public static void EnableConfiguredModalities(EngineSettings engineSettings, SessionConfig sessionConfig)
    {
        if (engineSettings.AudioBackend is not null) sessionConfig.AudioModalityEnabled = true;
        if (engineSettings.VisionBackend is not null) sessionConfig.VisionModalityEnabled = true;
    }

    /// <summary>Port of <c>SessionConfig::CreateDefault</c>.</summary>
    public static SessionConfig CreateDefault() => new();

    /// <summary>Port of <c>ValidateSamplerParams</c>.</summary>
    public static void ValidateSamplerParams(SamplerParameters p)
    {
        switch (p.Type)
        {
            case SamplerParameters.Types.Type.Unspecified:
                if (p.HasK && p.K <= 0) throw LiteRtLmException.InvalidArgument($"Sampler top-k must be >= 1, but got: {p.K}");
                if (p.HasP && !(p.P >= 0.0f && p.P <= 1.0f)) throw LiteRtLmException.InvalidArgument($"Sampler top-p must be in [0, 1], but got: {p.P}");
                if (p.HasTemperature && !(p.Temperature >= 0.0f && float.IsFinite(p.Temperature)))
                    throw LiteRtLmException.InvalidArgument($"Sampler temperature must be finite and >= 0, but got: {p.Temperature}");
                return;
            case SamplerParameters.Types.Type.Greedy:
                return;
            case SamplerParameters.Types.Type.TopK:
                break;
            case SamplerParameters.Types.Type.TopP:
                if (!(p.P >= 0.0f && p.P <= 1.0f)) throw LiteRtLmException.InvalidArgument($"Sampler top-p must be in [0, 1], but got: {p.P}");
                break;
            default:
                throw LiteRtLmException.InvalidArgument($"Unsupported sampler type: {(int)p.Type}");
        }
        if (p.K <= 0) throw LiteRtLmException.InvalidArgument($"Sampler top-k must be >= 1, but got: {p.K}");
        if (!(p.Temperature >= 0.0f && float.IsFinite(p.Temperature)))
            throw LiteRtLmException.InvalidArgument($"Sampler temperature must be finite and >= 0, but got: {p.Temperature}");
    }

    /// <summary>Port of <c>MergeSamplerParams</c>: the session's set fields override the model's.</summary>
    public static SamplerParameters MergeSamplerParams(SamplerParameters model, SamplerParameters session)
    {
        var merged = model.Clone();
        if (session.Type != SamplerParameters.Types.Type.Unspecified) merged.Type = session.Type;
        else if (session.HasK || session.HasP || session.HasTemperature)
        {
            switch (model.Type)
            {
                case SamplerParameters.Types.Type.Greedy:
                    merged.Type = SamplerParameters.Types.Type.TopP;
                    merged.K = 1;
                    merged.P = 1.0f;
                    merged.Temperature = 1.0f;
                    break;
                case SamplerParameters.Types.Type.TopK:
                    merged.Type = SamplerParameters.Types.Type.TopP;
                    merged.P = 1.0f;
                    break;
            }
        }
        if (session.HasK) merged.K = session.K;
        if (session.HasP) merged.P = session.P;
        if (session.HasTemperature) merged.Temperature = session.Temperature;
        if (session.HasSeed) merged.Seed = session.Seed;
        if (session.Backend != SamplerParameters.Types.Backend.Unspecified) merged.Backend = session.Backend;
        if (session.ComputeExactLogProbs) merged.ComputeExactLogProbs = true;
        return merged;
    }

    /// <summary>Port of <c>SessionConfig::MaybeUpdateAndValidate</c>: fills unset fields from the model's metadata and
    /// the speculative decoding config from the engine's.</summary>
    public void MaybeUpdateAndValidate(LlmMetadata? metadata, EngineSettings? engineSettings = null)
    {
        if (StopTokenIds.Count == 0 && metadata == null) throw LiteRtLmException.InvalidArgument("Required: set stop tokens, or provide LlmMetadata.");
        if (metadata != null)
        {
            if (metadata.SamplerParams != null) SamplerParams = MergeSamplerParams(metadata.SamplerParams, SamplerParams);
            if (SamplerBackend == Executor.Backend.Unspecified)
            {
                // Prefer the sampler backend from the user-provided value, and only if it is unspecified, use the value
                // from LlmMetadata. If it is still unspecified, it is set later from the main executor settings.
                var backendToUse = SamplerParams.Backend;
                if (backendToUse == SamplerParameters.Types.Backend.Unspecified && metadata.SamplerParams != null)
                    backendToUse = metadata.SamplerParams.Backend;
                if (backendToUse != SamplerParameters.Types.Backend.Unspecified)
                    SamplerBackend = backendToUse == SamplerParameters.Types.Backend.Gpu ? Executor.Backend.Gpu : Executor.Backend.Cpu;
            }
            if (StartTokenId == -1 && metadata.StartToken != null && metadata.StartToken.TokenIds?.Ids.Count > 0)
                StartTokenId = metadata.StartToken.TokenIds.Ids[0];
            if (StopTokenIds.Count == 0)
                foreach (var stop in metadata.StopTokens)
                    if (stop.TokenIds?.Ids.Count > 0) StopTokenIds.Add([.. stop.TokenIds.Ids]);
            if (PromptTemplates?.User == null && metadata.PromptTemplates != null) PromptTemplates = metadata.PromptTemplates;
            if ((LlmModelType?.ModelTypeCase ?? Litert.Lm.Proto.LlmModelType.ModelTypeOneofCase.None) == Litert.Lm.Proto.LlmModelType.ModelTypeOneofCase.None)
                LlmModelType = metadata.LlmModelType;
            if (metadata.SuppressTokens?.Ids.Count > 0) SuppressTokens = [.. metadata.SuppressTokens.Ids];
        }
        if (StopTokenIds.Count == 0)
            throw LiteRtLmException.InvalidArgument("Stop tokens are required. Either set the stop token ids or provide a valid stop token in the model file/engine settings.");
        if (NumOutputCandidates < 1)
            throw LiteRtLmException.InvalidArgument($"Number of output candidates need to be at least 1, but got: {NumOutputCandidates}");
        ValidateSamplerParams(SamplerParams);
        // If the sampler backend is not specified, then use the same backend as the main executor settings.
        if (SamplerBackend == Executor.Backend.Unspecified)
            SamplerBackend = engineSettings?.Backend == Executor.Backend.Gpu ? Executor.Backend.Gpu : Executor.Backend.Cpu;
        // Fields of the speculative decoding config left unset inherit the engine's configuration; validation runs after
        // the inheritance so that it also covers an engine config that was not validated yet.
        var engineConfig = engineSettings?.SpeculativeDecodingConfig ?? new Executor.SpeculativeDecodingConfig();
        SpeculativeDecodingConfig = SpeculativeDecodingConfig with
        {
            Mode = SpeculativeDecodingConfig.Mode ?? engineConfig.Mode ?? Executor.SpeculativeDecodingMode.Off,
            Lenience = SpeculativeDecodingConfig.Lenience ?? engineConfig.Lenience,
        };
        Executor.SpeculativeDecodingConfig.Validate(SpeculativeDecodingConfig);
    }
}
