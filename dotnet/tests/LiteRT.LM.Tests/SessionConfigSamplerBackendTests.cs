// Port of the sampler backend and model type cases of runtime/engine/engine_settings_test.cc's SessionConfigTest
// (MaybeUpdateAndValidate's backend / model type part, MaybeUpdateAndValidatePickGpuAsSamplerBackend,
// MaybeUpdateAndValidateSamplerBackendFromMetadata, MaybeUpdateAndValidateSamplerBackendNotOverwrittenFromCreation,
// MaybeUpdateAndValidateSamplerBackendFromMetadataWithCustomParams, SetAndGetSamplerBackend).
//
// Port note: the port's MaybeUpdateAndValidate takes the model's metadata as EngineSettings::MaybeUpdateAndValidate leaves
// it (stop tokens as token ids, the inferred model type), so the cases build that metadata instead of running the engine
// settings' validation with a mock tokenizer.
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class SessionConfigSamplerBackendTests
{
    /// <summary>The test's CreateLlmMetadata after EngineSettings::MaybeUpdateAndValidate.</summary>
    private static LlmMetadata CreateLlmMetadata()
    {
        var metadata = new LlmMetadata
        {
            StartToken = new TokenUnion { TokenIds = new TokenIds { Ids = { 2 } } },
            SamplerParams = new SamplerParameters { Type = SamplerParameters.Types.Type.TopP, K = 1, P = 0.95f, Temperature = 1.0f, Seed = 0 },
            PromptTemplates = new PromptTemplates
            {
                User = new PromptAffixes { Prefix = "<start>user", Suffix = "<end>" },
                Model = new PromptAffixes { Prefix = "<start>model", Suffix = "<end>" },
            },
            LlmModelType = new LlmModelType { GenericModel = new GenericModel() },
        };
        metadata.StopTokens.Add(new TokenUnion { TokenIds = new TokenIds { Ids = { 1 } } });
        return metadata;
    }

    [Fact]
    public void MaybeUpdateAndValidate()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.MaybeUpdateAndValidate(CreateLlmMetadata(), new EngineSettings());
        Assert.Equal(Backend.Cpu, sessionConfig.SamplerBackend);
        Assert.Equal(LlmModelType.ModelTypeOneofCase.GenericModel, sessionConfig.LlmModelType!.ModelTypeCase);
    }

    [Fact]
    public void MaybeUpdateAndValidatePickGpuAsSamplerBackend()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.MaybeUpdateAndValidate(CreateLlmMetadata(), new EngineSettings { Backend = Backend.Gpu });
        Assert.Equal(Backend.Gpu, sessionConfig.SamplerBackend);
    }

    [Fact]
    public void MaybeUpdateAndValidateSamplerBackendFromMetadata()
    {
        var metadata = CreateLlmMetadata();
        metadata.SamplerParams.Backend = SamplerParameters.Types.Backend.Gpu;
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.MaybeUpdateAndValidate(metadata, new EngineSettings { Backend = Backend.Cpu });
        Assert.Equal(Backend.Gpu, sessionConfig.SamplerBackend);
    }

    [Fact]
    public void MaybeUpdateAndValidateSamplerBackendNotOverwrittenFromCreation()
    {
        var metadata = CreateLlmMetadata();
        metadata.SamplerParams.Backend = SamplerParameters.Types.Backend.Gpu;
        var sessionConfig = SessionConfig.CreateDefault();
        // Explicitly set the sampler backend to CPU during session config creation from user.
        sessionConfig.SamplerBackend = Backend.Cpu;
        sessionConfig.MaybeUpdateAndValidate(metadata, new EngineSettings { Backend = Backend.Cpu });
        // When the user explicitly sets the sampler backend, the sampler backend from metadata should not overwrite it.
        Assert.Equal(Backend.Cpu, sessionConfig.SamplerBackend);
    }

    [Fact]
    public void MaybeUpdateAndValidateSamplerBackendFromMetadataWithCustomParams()
    {
        var metadata = CreateLlmMetadata();
        metadata.SamplerParams.Backend = SamplerParameters.Types.Backend.Gpu;
        var sessionConfig = SessionConfig.CreateDefault();
        sessionConfig.SamplerParams.Type = SamplerParameters.Types.Type.TopP;
        sessionConfig.SamplerParams.K = 10;
        sessionConfig.SamplerParams.P = 0.5f;
        sessionConfig.MaybeUpdateAndValidate(metadata, new EngineSettings { Backend = Backend.Cpu });
        // The users provided custom sampler params are retained, and the sampler backend from metadata is used.
        Assert.Equal(Backend.Gpu, sessionConfig.SamplerBackend);
        Assert.Equal(SamplerParameters.Types.Type.TopP, sessionConfig.SamplerParams.Type);
        Assert.Equal(10, sessionConfig.SamplerParams.K);
        Assert.Equal(0.5f, sessionConfig.SamplerParams.P);
    }

    [Fact]
    public void SetAndGetSamplerBackend()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        Assert.Equal(Backend.Unspecified, sessionConfig.SamplerBackend);
        sessionConfig.SamplerBackend = Backend.Cpu;
        Assert.Equal(Backend.Cpu, sessionConfig.SamplerBackend);
        sessionConfig.SamplerBackend = Backend.Gpu;
        Assert.Equal(Backend.Gpu, sessionConfig.SamplerBackend);
    }
}
