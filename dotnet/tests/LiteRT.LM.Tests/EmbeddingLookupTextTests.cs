// Tests of EmbeddingLookupText against test_embedding.litertlm's embedder run with the TFLite interpreter
// (tools/golden/make_embedding_lookup_golden.py): single tokens, prefill into a larger tensor with default-embedding
// padding, negative tokens, and the error checks of embedding_lookup_text.cc.
using System.Text.Json.Nodes;
using LiteRT.LM.Components.EmbeddingLookup;
using LiteRT.LM.Schema;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class EmbeddingLookupTextTests
{
    private static readonly JsonObject Golden = (JsonObject)JsonNode.Parse(File.ReadAllText(
        Path.Combine(TestData.Root, "dotnet", "tests", "golden", "embedding_lookup", "test_embedding.json")))!;

    private static EmbeddingLookupText Create()
    {
        string path = Path.Combine(TestData.Root, (string)Golden["model"]!);
        using var header = LitertlmHeader.Read(path);
        var s = header.Sections.First(x => x.DataType == AnySectionDataType.TFLiteModel && x.Items.TryGetValue("model_type", out var t)
            && string.Equals(t as string, "tf_lite_embedder", StringComparison.OrdinalIgnoreCase));
        return EmbeddingLookupText.Create(LiteRT.Environment.Create(), Model.CreateFromFile(path, (long)s.BeginOffset, (long)s.Size));
    }

    private static float[] Expected(int token) =>
        [.. ((JsonArray)((JsonArray)Golden["cases"]!).Cast<JsonObject>().Single(c => (int)c["token"]! == token)["embedding"]!).Select(v => (float)v!)];

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6f * Math.Max(1, Math.Abs(expected[i])), $"{i}");
    }

    [Fact]
    public void Shapes()
    {
        using var lookup = Create();
        Assert.Equal(1, lookup.TokenWindowSize);
        Assert.Equal(512, lookup.FloatsPerToken);
        Assert.Equal([1, 1, 512], lookup.OutputBufferType.Layout.Dimensions);
        AssertClose(Expected(0), lookup.DefaultEmbeddingVector);
    }

    [Fact]
    public void LookupMatchesInterpreter()
    {
        using var lookup = Create();
        var v = new float[512];
        foreach (var c in ((JsonArray)Golden["cases"]!).Cast<JsonObject>())
        {
            int token = (int)c["token"]!;
            lookup.LookupPrefill([token], v);
            AssertClose(Expected(token), v);
            lookup.LookupDecode([5, token], v);
            AssertClose(Expected(token), v);
        }
        // Negative (multimodal) tokens get the default embedding.
        lookup.LookupPrefill([-3], v);
        AssertClose(Expected(0), v);
    }

    [Fact]
    public void PrefillIntoTensorPadsWithTheDefaultEmbedding()
    {
        using var lookup = Create();
        var output = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 5, 512])));
        lookup.LookupPrefill([17, 50], output, byteOffset: 512 * 4);
        var data = output.AsSpan<float>();
        AssertClose(Expected(17), data.Slice(512, 512));
        AssertClose(Expected(50), data.Slice(1024, 512));
        AssertClose(Expected(0), data.Slice(1536, 512));
        AssertClose(Expected(0), data.Slice(2048, 512));
        var decode = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, 512])));
        lookup.LookupDecode(98, decode);
        AssertClose(Expected(98), decode.AsSpan<float>());
    }

    [Fact]
    public void ErrorChecks()
    {
        using var lookup = Create();
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([], new float[512])).Code);
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([1], new float[511])).Code);
        var small = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 1, 512])));
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([1, 2], small, 0)).Code);
        var twoD = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 512])));
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([1], twoD, 0)).Code);
        var batch2 = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([2, 4, 512])));
        Assert.Equal(StatusCode.Unimplemented, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([1], batch2, 0)).Code);
        var wrong = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 4, 256])));
        Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => lookup.LookupPrefill([1], wrong, 0)).Code);
    }
}
