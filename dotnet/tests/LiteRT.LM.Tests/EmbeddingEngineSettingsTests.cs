// Port of runtime/engine/embedding_engine_settings_test.cc (all cases).
using Litert.Lm.Proto;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class EmbeddingEngineSettingsTests
{
    private static EmbeddingEngineSettings Create(Backend backend = Backend.Cpu, Backend? vision = null, Backend? audio = null,
        string path = "test_embedding_model.tflite") => EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(path), backend, vision, audio);

    private static string ValidateMessage(EmbeddingEngineSettings settings) => Assert.ThrowsAny<LiteRtLmException>(() => settings.Validate()).Message;

    [Fact]
    public void CreateDefaultBasic()
    {
        var settings = Create();
        Assert.Equal(Backend.Cpu, settings.MainExecutorSettings.Backend);
        Assert.Null(settings.VisionExecutorSettings);
        Assert.Null(settings.AudioExecutorSettings);
    }

    [Fact]
    public void CreateDefaultWithoutBackendUsesCpu()
    {
        var settings = EmbeddingEngineSettings.CreateDefault(ModelAssets.Create("test_embedding_model.tflite"));
        Assert.Equal(Backend.Cpu, settings.MainExecutorSettings.Backend);
        Assert.Null(settings.VisionExecutorSettings);
        Assert.Null(settings.AudioExecutorSettings);
    }

    [Fact]
    public void CreateDefaultUnspecifiedBackendResolvesToDefaultBackend()
    {
        var settings = Create(Backend.Unspecified);
        Assert.Equal(ExecutorSettingsUtil.GetDefaultBackend(), settings.MainExecutorSettings.Backend);
        Assert.Equal(Backend.Cpu, settings.MainExecutorSettings.Backend);
    }

    [Fact]
    public void CreateDefaultMultimodal()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, Backend.Cpu, "test_multimodal_embedding.litertlm");
        Assert.Equal(Backend.Cpu, settings.MainExecutorSettings.Backend);
        Assert.NotNull(settings.VisionExecutorSettings);
        Assert.NotNull(settings.AudioExecutorSettings);
    }

    [Fact]
    public void BenchmarkSettings()
    {
        var settings = Create();
        Assert.False(settings.IsBenchmarkEnabled);
        Assert.Null(settings.BenchmarkParams);
        settings.GetMutableBenchmarkParams();
        Assert.True(settings.IsBenchmarkEnabled);
        Assert.NotNull(settings.BenchmarkParams);
    }

    [Fact]
    public void StreamOutputFormatting()
    {
        string s = Create().ToString();
        Assert.Contains("EmbeddingEngineSettings:", s);
        Assert.Contains("LazyLoadMultimodalEncoders: false", s);
    }

    [Fact]
    public void ModifyMainExecutorSettings()
    {
        var settings = Create();
        Assert.Equal(4, settings.MainExecutorSettings.NumThreads);
        settings.MainExecutorSettings.NumThreads = 8;
        Assert.Equal(8, settings.MainExecutorSettings.NumThreads);
        settings.MainExecutorSettings.CacheDir = "/tmp/cache";
        Assert.Equal("/tmp/cache", settings.MainExecutorSettings.CacheDir);
    }

    [Fact]
    public void MaxInputLengthGetterAndSetter()
    {
        var settings = Create();
        Assert.Null(settings.MaxInputLength);
        settings.MaxInputLength = 512;
        Assert.Equal(512, settings.MaxInputLength);
    }

    [Fact]
    public void VisionTokensPerImageGetterAndSetter()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, null, "test_multimodal_embedding.litertlm");
        Assert.Null(settings.VisionTokensPerImage);
        settings.VisionTokensPerImage = 70;
        Assert.Equal(70, settings.VisionTokensPerImage);
    }

    [Fact]
    public void MinVisionTokensPerImageGetterAndSetter()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, null, "test_multimodal_embedding.litertlm");
        Assert.Null(settings.MinVisionTokensPerImage);
        settings.MinVisionTokensPerImage = 70;
        Assert.Equal(70, settings.MinVisionTokensPerImage);
        settings.MinVisionTokensPerImage = null;
        Assert.Null(settings.MinVisionTokensPerImage);
    }

    [Fact]
    public void ValidateAcceptsMinVisionTokensPerImage()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, null, "test_multimodal_embedding.litertlm");
        settings.MinVisionTokensPerImage = 140;
        settings.VisionTokensPerImage = 280;
        settings.Validate();
    }

    [Fact]
    public void ValidateRejectsNegativeMinVisionTokensPerImage()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, null, "test_multimodal_embedding.litertlm");
        settings.MinVisionTokensPerImage = -1;
        Assert.Contains("min_vision_tokens_per_image must be non-negative", ValidateMessage(settings));
    }

    [Fact]
    public void ValidateRejectsMinVisionTokensGreaterThanVisionTokens()
    {
        var settings = Create(Backend.Cpu, Backend.Cpu, null, "test_multimodal_embedding.litertlm");
        settings.MinVisionTokensPerImage = 280;
        settings.VisionTokensPerImage = 140;
        Assert.Contains("cannot be greater than vision_tokens_per_image", ValidateMessage(settings));
    }

    [Fact]
    public void ResolveDefaultsUserSettingTakesPrecedence()
    {
        var settings = Create(Backend.Gpu);
        settings.MainExecutorSettings.ActivationDataType = ActivationDataType.Float32;
        settings.ResolveDefaults(null, "fp16");
        Assert.Equal(ActivationDataType.Float32, settings.MainExecutorSettings.ActivationDataType);
    }

    [Fact]
    public void ResolveDefaultsPreferActivationTypeTakesPrecedenceOverGpuDefault()
    {
        var settings = Create(Backend.Gpu);
        settings.ResolveDefaults(null, "fp32");
        Assert.Equal(ActivationDataType.Float32, settings.MainExecutorSettings.ActivationDataType);
    }

    [Fact]
    public void ResolveDefaultsPreferActivationTypeMixedPrecision()
    {
        var settings = Create(Backend.Gpu);
        settings.ResolveDefaults(null, "fp32_fp16");
        Assert.Equal(ActivationDataType.Float32, settings.MainExecutorSettings.ActivationDataType);
        Assert.True(settings.MainExecutorSettings.EnableMixedPrecision);
    }

    [Fact]
    public void Fp32AccumPerSectionAndCallerPrecedence()
    {
        var settings = Create(Backend.Gpu, Backend.Gpu, Backend.Cpu, "test_embedding.tflite");
        settings.VisionExecutorSettings!.ActivationDataType = ActivationDataType.Float32;
        settings.ResolveDefaults(null, "fp16_fp32_accum", "fp16_fp32_accum", "fp16_fp32_accum");
        Assert.Equal(ActivationDataType.Float32, settings.MainExecutorSettings.ActivationDataType);
        Assert.True(settings.MainExecutorSettings.UsesGpuFp16WithFp32Accum());
        Assert.False(settings.VisionExecutorSettings.UsesGpuFp16WithFp32Accum());
        Assert.Equal(ActivationDataType.Float32, settings.AudioExecutorSettings!.ActivationDataType);
        Assert.False(settings.AudioExecutorSettings.UsesGpuFp16WithFp32Accum());
    }

    [Fact]
    public void ResolveDefaultsGpuFallbackToFloat16()
    {
        var settings = Create(Backend.Gpu);
        settings.ResolveDefaults(null, null);
        Assert.Equal(ActivationDataType.Float16, settings.MainExecutorSettings.ActivationDataType);
    }

    [Fact]
    public void ResolveDefaultsCpuNoDefaultActivationType()
    {
        var settings = Create();
        settings.ResolveDefaults(null, null);
        Assert.Null(settings.MainExecutorSettings.ActivationDataType);
    }

    [Fact]
    public void ResolveDefaultsMultimodal()
    {
        var settings = Create(Backend.Gpu, Backend.Cpu, Backend.Gpu, "test_multimodal_embedding.litertlm");
        settings.ResolveDefaults(null, "fp16", "fp32", null);
        Assert.Equal(ActivationDataType.Float16, settings.MainExecutorSettings.ActivationDataType);
        Assert.Equal(ActivationDataType.Float32, settings.VisionExecutorSettings!.ActivationDataType);
        Assert.Equal(ActivationDataType.Float16, settings.AudioExecutorSettings!.ActivationDataType);
    }

    [Fact]
    public void ValidateBackendConstraintSuccess() => Create(Backend.Gpu).Validate("cpu,gpu");

    [Fact]
    public void ValidateBackendConstraintMismatch() =>
        Assert.ThrowsAny<LiteRtLmException>(() => Create(Backend.Gpu).Validate("cpu"));

    [Fact]
    public void ValidateBackendConstraintStripsWhitespace()
    {
        var settings = Create(Backend.Gpu);
        settings.Validate("cpu, gpu");
        settings.Validate(" GPU , npu ");
        Assert.ThrowsAny<LiteRtLmException>(() => settings.Validate("cpu, npu"));
    }

    [Fact]
    public void ValidateInvalidCacheDir()
    {
        var settings = Create();
        settings.MainExecutorSettings.CacheDir = "/non_existent_directory_for_test/invalid";
        Assert.ThrowsAny<LiteRtLmException>(() => settings.Validate());
    }

    [Fact]
    public void ResolveDefaultsAdoptsMetadata()
    {
        var settings = Create();
        settings.ResolveDefaults(new EmbeddingMetadata { MinInputLength = 64, MaxInputLength = 512 });
        Assert.NotNull(settings.EmbeddingMetadata);
        Assert.Equal(64, settings.MinInputLength);
        Assert.Equal(512, settings.MaxInputLength);
    }

    [Fact]
    public void ResolveDefaultsCallerMetadataTakesPrecedence()
    {
        var settings = Create();
        settings.GetMutableEmbeddingMetadata().MaxInputLength = 128;
        settings.ResolveDefaults(new EmbeddingMetadata { MaxInputLength = 512 });
        Assert.Equal(128, settings.MaxInputLength);
    }

    [Fact]
    public void ResolveDefaultsExplicitSettingTakesPrecedence()
    {
        var settings = Create();
        settings.MaxInputLength = 256;
        settings.MinInputLength = 32;
        settings.ResolveDefaults(new EmbeddingMetadata { MinInputLength = 64, MaxInputLength = 512 });
        Assert.Equal(32, settings.MinInputLength);
        Assert.Equal(256, settings.MaxInputLength);
    }

    [Fact]
    public void ResolveDefaultsNullMetadataIsOk()
    {
        var settings = Create();
        settings.ResolveDefaults(null);
        Assert.Null(settings.EmbeddingMetadata);
        Assert.Null(settings.MinInputLength);
        Assert.Null(settings.MaxInputLength);
    }

    [Fact]
    public void ValidateRejectsNonPositiveMaxInputLengthFromMetadata()
    {
        var settings = Create();
        settings.ResolveDefaults(new EmbeddingMetadata { MaxInputLength = -1 });
        Assert.ThrowsAny<LiteRtLmException>(() => settings.Validate());
    }

    [Fact]
    public void ValidateRejectsZeroMaxInputLengthFromMetadata()
    {
        var settings = Create();
        settings.ResolveDefaults(new EmbeddingMetadata { MaxInputLength = 0 });
        Assert.Contains("max_input_length must be positive", ValidateMessage(settings));
    }

    [Fact]
    public void ValidateRejectsNegativeMinInputLength()
    {
        var settings = Create();
        settings.MinInputLength = -1;
        Assert.ThrowsAny<LiteRtLmException>(() => settings.Validate());
    }

    [Fact]
    public void ValidateRejectsMinGreaterThanMax()
    {
        var settings = Create();
        settings.MinInputLength = 512;
        settings.MaxInputLength = 128;
        Assert.Contains("cannot be greater than max_input_length", ValidateMessage(settings));
    }

    [Fact]
    public void ResolveDefaultsIsIdempotent()
    {
        var settings = Create(Backend.Gpu);
        var metadata = new EmbeddingMetadata { MaxInputLength = 512 };
        settings.ResolveDefaults(metadata);
        settings.ResolveDefaults(metadata);
        settings.Validate();
        Assert.Equal(512, settings.MaxInputLength);
        Assert.Equal(ActivationDataType.Float16, settings.MainExecutorSettings.ActivationDataType);
    }
}
