// Tests of StbResize (port of support/preprocessor/stb_resize.cc): golden outputs of stb_image_resize2 at the commit
// upstream pins, recorded with tools/golden/make_stb_resize_golden.py (stb_harness.c, default x86-64 SSE2 build).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class StbResizeTests
{
    private static readonly string Dir = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "stb_resize");
    private static readonly Lazy<byte[]> Data = new(() => File.ReadAllBytes(Path.Combine(Dir, "data.bin")));
    private static readonly Lazy<Dictionary<string, JsonNode>> Cases = new(() =>
        JsonNode.Parse(File.ReadAllText(Path.Combine(Dir, "cases.json")))!["cases"]!.AsArray()
            .ToDictionary(c => (string)c!["name"]!, c => c!));

    public static TheoryData<string> CaseNames()
    {
        var names = new TheoryData<string>();
        foreach (var name in Cases.Value.Keys) names.Add(name);
        return names;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void MatchesStbImageResize2(string name)
    {
        var c = Cases.Value[name];
        int w = (int)c["width"]!, h = (int)c["height"]!, channels = (int)c["channels"]!;
        int ow = (int)c["output_width"]!, oh = (int)c["output_height"]!;
        var input = Data.Value.AsSpan((int)c["input_offset"]!, w * h * channels);
        var expected = Data.Value.AsSpan((int)c["output_offset"]!, ow * oh * channels).ToArray();

        var output = new byte[ow * oh * channels];
        StbResize.ResizeSrgbUint8(input, w, h, output, ow, oh, channels);

        Assert.Equal(expected, output);
    }

    [Fact]
    public void GoldenSetCoversEveryChannelCount()
    {
        var counts = Cases.Value.Values.Select(c => (int)c["channels"]!).Distinct().Order().ToArray();
        Assert.Equal([1, 2, 3, 4], counts);
    }

    [Fact]
    public void OutputIsDeterministicAndLeavesTailUntouched()
    {
        var rng = new Random(7);
        var input = new byte[37 * 23 * 3];
        rng.NextBytes(input);
        var a = new byte[19 * 41 * 3 + 5];
        var b = new byte[19 * 41 * 3 + 5];
        a.AsSpan(19 * 41 * 3).Fill(0xAB);
        StbResize.ResizeSrgbUint8(input, 37, 23, a, 19, 41, 3);
        StbResize.ResizeSrgbUint8(input, 37, 23, b, 19, 41, 3);
        Assert.Equal(a.AsSpan(0, 19 * 41 * 3).ToArray(), b.AsSpan(0, 19 * 41 * 3).ToArray());
        Assert.All(a.AsSpan(19 * 41 * 3).ToArray(), v => Assert.Equal(0xAB, v));
    }

    [Fact]
    public void ConstantImageStaysConstant()
    {
        var input = new byte[13 * 9 * 4];
        for (int i = 0; i < input.Length; i += 4) { input[i] = 200; input[i + 1] = 17; input[i + 2] = 99; input[i + 3] = 255; }
        var output = new byte[31 * 5 * 4];
        StbResize.ResizeSrgbUint8(input, 13, 9, output, 31, 5, 4);
        for (int i = 0; i < output.Length; i += 4)
            Assert.Equal(new byte[] { 200, 17, 99, 255 }, output.AsSpan(i, 4).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(5)]
    [InlineData(-1)]
    public void RejectsUnsupportedChannelCount(int channels)
    {
        var e = Assert.Throws<LiteRtLmException>(() => StbResize.ResizeSrgbUint8(new byte[64], 2, 2, new byte[64], 2, 2, channels));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal($"Unsupported channel count for resizing: {channels}", e.Message);
    }

    [Fact]
    public void EmptyImageFails()
    {
        var e = Assert.Throws<LiteRtLmException>(() => StbResize.ResizeSrgbUint8(new byte[16], 2, 2, new byte[16], 0, 2, 3));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Failed to resize image.", e.Message);
    }

    [Fact]
    public void RejectsShortBuffers()
    {
        Assert.Throws<LiteRtLmException>(() => StbResize.ResizeSrgbUint8(new byte[11], 2, 2, new byte[12], 2, 2, 3));
        Assert.Throws<LiteRtLmException>(() => StbResize.ResizeSrgbUint8(new byte[12], 2, 2, new byte[11], 2, 2, 3));
    }
}
