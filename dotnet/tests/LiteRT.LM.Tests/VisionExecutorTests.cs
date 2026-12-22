// Tests of the vision executor (port of runtime/executor/vision_litert_compiled_model_executor_test.cc, the tests that
// use the repository's dummy vision models) and golden outputs of those models from the TFLite interpreter
// (tools/golden/make_vision_golden.py).
using System.Text.Json.Nodes;
using LiteRT.LM.Executor.Vision;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class VisionExecutorTests
{
    private static string WithAdapter => TestData.Runtime("dummy_vision_with_adapter.litertlm");
    private static string WithoutAdapter => TestData.Runtime("dummy_vision_without_adapter.litertlm");

    private static VisionLiteRtCompiledModelExecutor Create(string path) =>
        VisionLiteRtCompiledModelExecutor.Create(new VisionExecutorSettings(), LiteRT.Environment.Create(), path);

    private static TensorBuffer Input(float[] data)
    {
        var b = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 10, 8])));
        data.CopyTo(b.AsSpan<float>());
        return b;
    }

    [Fact]
    public void CreateExecutorTest()
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(() => Create(TestData.Runtime("test_lm.litertlm")));
        Assert.Equal(StatusCode.NotFound, e.Code);
        Assert.Equal("tf_lite_vision_encoder not found in the model.", e.Message);
    }

    [Fact]
    public void GetSupportedVariants()
    {
        using var executor = Create(WithAdapter);
        var variants = executor.GetSupportedVariants();
        Assert.Single(variants);
        Assert.NotEmpty(variants[0].SignatureName);
        Assert.Equal(10, variants[0].MaxNumPatches);
        Assert.Equal(5, variants[0].NumSoftTokens);
    }

    [Fact]
    public void Properties()
    {
        using var withAdapter = Create(WithAdapter);
        Assert.Equal(new VisionExecutorProperties(5, 2), withAdapter.GetVisionExecutorProperties());
        Assert.Equal([1, 10, 8], withAdapter.GetExpectedInputDimension());
        using var withoutAdapter = Create(WithoutAdapter);
        Assert.Equal(new VisionExecutorProperties(5, 2), withoutAdapter.GetVisionExecutorProperties());
    }

    [Fact]
    public void EncodeWithCancellation()
    {
        using var executor = Create(WithAdapter);
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var e = Assert.ThrowsAny<LiteRtLmException>(() => executor.Encode(Input(new float[80]), cts.Token));
        Assert.Equal(StatusCode.Cancelled, e.Code);
        var e2 = Assert.ThrowsAny<LiteRtLmException>(() => executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = Input(new float[80]) }, cts.Token));
        Assert.Equal(StatusCode.Cancelled, e2.Code);
    }

    /// <summary>CreateAndRunExecutorWithAdapterTest: shapes, buffer reuse across repeated single-buffer and map-based
    /// Encode calls.</summary>
    [Fact]
    public void CreateAndRunExecutorWithAdapterTest()
    {
        using var executor = Create(WithAdapter);
        var ones = Enumerable.Repeat(1.0f, 80).ToArray();
        var twos = Enumerable.Repeat(2.0f, 80).ToArray();
        var output = executor.Encode(Input(ones)).Embeddings;
        Assert.Equal([1, 5, 6], output.TensorType.Layout.Dimensions);
        float[] first = output.AsSpan<float>().ToArray();
        Assert.Equal(30, first.Length);
        float[] second = executor.Encode(Input(twos)).Embeddings.AsSpan<float>().ToArray();
        Assert.NotEqual(first, second);
        Assert.Equal(first, executor.Encode(Input(ones)).Embeddings.AsSpan<float>().ToArray());
        Assert.Equal(first, executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = Input(ones) }).Embeddings.AsSpan<float>().ToArray());
        Assert.Equal(second, executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = Input(twos) }).Embeddings.AsSpan<float>().ToArray());
    }

    [Fact]
    public void EncodeInputMapsRequiresImages()
    {
        using var executor = Create(WithAdapter);
        var e = Assert.ThrowsAny<LiteRtLmException>(() => executor.Encode(new Dictionary<string, TensorBuffer>()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("images is not found in the input maps.", e.Message);
    }

    public static IEnumerable<object[]> GoldenIndices() =>
        Enumerable.Range(0, ((JsonArray)Golden["cases"]!).Count).Select(i => new object[] { i });

    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "vision", "vision.json")))!;

    [Theory]
    [MemberData(nameof(GoldenIndices))]
    public void MatchesInterpreter(int index)
    {
        var c = (JsonObject)Golden["cases"]![index]!;
        using var executor = Create(Path.Combine(TestData.Root, (string)c["model"]!));
        float[] input = [.. ((JsonArray)c["input"]!).Select(v => (float)v!)];
        float[] expected = [.. ((JsonArray)c["output"]!).Select(v => (float)v!)];
        int[] shape = [.. ((JsonArray)c["output_shape"]!).Select(v => (int)v!)];
        foreach (var output in new[]
                 {
                     executor.Encode(Input(input)).Embeddings,
                     executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = Input(input) }).Embeddings,
                 })
        {
            Assert.Equal(shape, output.TensorType.Layout.Dimensions);
            var actual = output.AsSpan<float>();
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * Math.Max(1, Math.Abs(expected[i])), $"{i}: {expected[i]} vs {actual[i]}");
        }
    }

    // GetVisionEncoderVariantsTest (the models come from tools/golden/make_vision_signature_models.py).
    private static Model SignatureModel(string name) =>
        Model.CreateFromFile(Path.Combine(TestData.Root, "dotnet", "tests", "golden", "vision", name + ".tflite"));

    [Fact]
    public void MultiSignatureSortedBySoftTokens()
    {
        using var model = SignatureModel("multi_sorted");
        Assert.Equal(
            [new VisionEncoderVariant("vision_64", 256, 64), new VisionEncoderVariant("vision_128", 512, 128), new VisionEncoderVariant("vision_256", 1024, 256)],
            VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, []));
    }

    [Fact]
    public void MultiSignatureFilteredBySelection()
    {
        using var model = SignatureModel("multi_selection");
        Assert.Equal([new VisionEncoderVariant("vision_64", 256, 64), new VisionEncoderVariant("vision_256", 1024, 256)],
            VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, ["vision_256", "vision_64"]));
        Assert.Empty(VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, ["serving_default"]));
    }

    [Fact]
    public void SingleSignatureIsAlwaysUsed()
    {
        using var model = SignatureModel("single");
        VisionEncoderVariant[] expected = [new("serving_default", 64, 16)];
        Assert.Equal(expected, VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, []));
        Assert.Equal(expected, VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, ["vision_64"]));
    }

    [Theory]
    [InlineData("non_patchified_4d", "[1, 224, 224, 3]")]
    [InlineData("non_patchified_2d", "[64, 3]")]
    public void NonPatchifiedImageInputFails(string name, string shape)
    {
        using var model = SignatureModel(name);
        var e = Assert.ThrowsAny<LiteRtLmException>(() => VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, []));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("[batch, num_patches, patch_dim]", e.Message);
        Assert.Contains("got " + shape, e.Message);
    }

    [Fact]
    public void MultiSignatureWithoutImagesInputFails()
    {
        using var model = SignatureModel("multi_without_images");
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => VisionLiteRtCompiledModelExecutor.GetVisionEncoderVariants(model, [])).Code);
    }

    /// <summary>Encode(input maps) on a multi-signature encoder picks the shortest signature that holds the patches.</summary>
    [Fact]
    public void EncodeInputMapsPicksTheSignature()
    {
        using var model = SignatureModel("multi_selection");
        using var executor = VisionLiteRtCompiledModelExecutor.Create(new VisionExecutorSettings(), LiteRT.Environment.Create(), model, null);
        Assert.Equal(new VisionExecutorProperties(256, 4), executor.GetVisionExecutorProperties());
        // 300 patches need 300 / 4 = 75 tokens: vision_128 is the smallest signature that holds them.
        var images = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 300, 3])));
        images.AsSpan<float>().Fill(1.0f);
        var output = executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = images }).Embeddings;
        // No mask output: ceil(300 / 4) = 75 rows of the 128-token features.
        Assert.Equal([1, 75, 8], output.TensorType.Layout.Dimensions);
        Assert.All(output.AsSpan<float>().ToArray(), v => Assert.Equal(3.0f, v));
        var big = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 2048, 3])));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => executor.Encode(new Dictionary<string, TensorBuffer> { ["images"] = big }));
        Assert.Contains("please set max_num_tokens to at most 256", e.Message);
    }
}
