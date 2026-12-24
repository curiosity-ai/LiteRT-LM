// Port of the CreateStreamingWeights* cases of runtime/core/embedding_engine_impl_test.cc (EmbeddingEngineImpl's
// streamed creation from a FileDataStream over runtime/testdata/test_embedding.litertlm and
// test_embedding_external_weights.litertlm).
using Litert.Lm.Proto;
using LiteRT.LM.Components;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Util;
using Xunit;

namespace LiteRT.LM.Tests;

public class EmbeddingEngineStreamingTests
{
    private static readonly string ModelPath = TestData.Runtime("test_embedding.litertlm");

    private static EmbeddingEngineSettings StreamedSettings(FileDataStream stream, Backend? vision = null) =>
        EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(stream), Backend.Cpu, vision, null);

    [Fact]
    public void CreateStreamingWeightsSuccess()
    {
        using var stream = FileDataStream.Create(ModelPath);
        using var engine = EmbeddingEngineImpl.CreateStreamingWeights(StreamedSettings(stream));
        Assert.NotNull(engine);
    }

    /// <summary>On the CPU backend, the text encoder's external weights must be read into host memory rather than left as
    /// a weights stream, which only the GPU backends can consume.</summary>
    [Fact]
    public void CreateStreamingWeightsWithExternalWeightsOnCpuMatchesInlineWeights()
    {
        using var stream = FileDataStream.Create(TestData.Runtime("test_embedding_external_weights.litertlm"));
        using var externalEngine = EmbeddingEngineImpl.CreateStreamingWeights(StreamedSettings(stream));
        using var inlineEngine = EmbeddingEngineImpl.Create(ModelResourcesLitertLm.Create(LitertLmLoader.Create(ScopedFile.Open(ModelPath))),
            LiteRT.Environment.Create(), EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(ModelPath), Backend.Cpu));
        var options = new EmbeddingOptions { Normalize = false };
        var externalResponse = externalEngine.ComputeEmbedding([new InputText([1, 2, 3])], options);
        var inlineResponse = inlineEngine.ComputeEmbedding([new InputText([1, 2, 3])], options);
        Assert.NotEmpty(externalResponse.Embedding);
        Assert.Equal(inlineResponse.Embedding.Length, externalResponse.Embedding.Length);
        for (int i = 0; i < inlineResponse.Embedding.Length; i++)
            Assert.True(MathF.Abs(externalResponse.Embedding[i] - inlineResponse.Embedding[i]) <= 1e-5f, $"[{i}]");
    }

    /// <summary>max_input_length from the embedding metadata reaches the text encoder signature auto-selection.</summary>
    [Fact]
    public void CreateStreamingWeightsWithMetadataMaxInputLengthAutoSelectsSignatures()
    {
        using var stream = FileDataStream.Create(ModelPath);
        var settings = StreamedSettings(stream);
        Assert.Null(settings.MaxInputLength);
        settings.SetEmbeddingMetadata(new EmbeddingMetadata { MaxInputLength = 128 });
        using var engine = EmbeddingEngineImpl.CreateStreamingWeights(settings);
        var info = engine.GetSelectedTextSignaturesInfo();
        Assert.NotNull(info);
        Assert.NotEmpty(info.SignatureNames);
        Assert.All(info.SignatureLengths, length => Assert.Equal(128, length));
    }

    /// <summary>min_input_length reaches the text encoder signature auto-selection on the streaming path.</summary>
    [Fact]
    public void CreateStreamingWeightsWithMetadataMinInputLengthAutoSelectsSignatures()
    {
        using var stream = FileDataStream.Create(ModelPath);
        var settings = StreamedSettings(stream);
        Assert.Null(settings.MinInputLength);
        settings.SetEmbeddingMetadata(new EmbeddingMetadata { MinInputLength = 128 });
        using var engine = EmbeddingEngineImpl.CreateStreamingWeights(settings);
        var info = engine.GetSelectedTextSignaturesInfo();
        Assert.NotNull(info);
        Assert.NotEmpty(info.SignatureNames);
        Assert.All(info.SignatureLengths, length => Assert.True(length >= 128));
    }

    [Fact]
    public void CreateStreamingWeightsWithSettingsMinInputLengthAutoSelectsSignatures()
    {
        using var stream = FileDataStream.Create(ModelPath);
        var settings = StreamedSettings(stream);
        settings.MinInputLength = 128;
        using var engine = EmbeddingEngineImpl.CreateStreamingWeights(settings);
        var info = engine.GetSelectedTextSignaturesInfo();
        Assert.NotNull(info);
        Assert.NotEmpty(info.SignatureNames);
        Assert.All(info.SignatureLengths, length => Assert.True(length >= 128));
    }

    [Theory]
    [InlineData(-1, null, StatusCode.InvalidArgument, null)]
    [InlineData(512, 128, StatusCode.InvalidArgument, null)]
    [InlineData(null, -1, StatusCode.InvalidArgument, null)]
    [InlineData(null, 1000, StatusCode.InvalidArgument, "exceeds maximum available signature length")]
    [InlineData(1000, null, StatusCode.NotFound, null)]
    public void CreateStreamingWeightsWithInvalidInputLengthsReturnsError(int? minInputLength, int? maxInputLength, StatusCode code, string? message)
    {
        // CreateStreamingWeightsWith{InvalidMinInputLength, MinGreaterThanMax, InvalidMaxInputLength,
        // MaxInputLengthExceedingSignatures, MinInputLengthExceedingSignatures}ReturnsError.
        using var stream = FileDataStream.Create(ModelPath);
        var settings = StreamedSettings(stream);
        settings.MinInputLength = minInputLength;
        settings.MaxInputLength = maxInputLength;
        var e = Assert.ThrowsAny<LiteRtLmException>(() => EmbeddingEngineImpl.CreateStreamingWeights(settings));
        Assert.Equal(code, e.Code);
        if (message is not null) Assert.Contains(message, e.Message);
    }

    [Fact]
    public void CreateStreamingWeightsWithVisionTokensPerImageSucceedsIfNoVisionModel()
    {
        using var stream = FileDataStream.Create(ModelPath);
        var settings = StreamedSettings(stream, Backend.Cpu);
        settings.VisionTokensPerImage = 70;
        using var engine = EmbeddingEngineImpl.CreateStreamingWeights(settings);
        Assert.NotNull(engine);
        Assert.Null(engine.GetSelectedVisionSignatureInfo());
    }

    /// <summary>Port addition: EmbeddingEngineImpl::Create takes the streaming path for model assets backed by a data
    /// stream, and the streamed engine computes the same embedding as the file-backed one.</summary>
    [Fact]
    public void CreateWithDataStreamAssetsMatchesFileBacked()
    {
        using var stream = FileDataStream.Create(ModelPath);
        using var streamed = EmbeddingEngineImpl.Create(StreamedSettings(stream));
        using var fileBacked = EmbeddingEngineImpl.Create(EmbeddingEngineSettings.CreateDefault(ModelAssets.Create(ModelPath), Backend.Cpu));
        var options = new EmbeddingOptions { Normalize = true };
        Assert.Equal(fileBacked.ComputeEmbedding([new InputText([1, 2, 3])], options).Embedding,
            streamed.ComputeEmbedding([new InputText([1, 2, 3])], options).Embedding);
    }
}
