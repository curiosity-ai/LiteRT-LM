// Port of support/preprocessor/image_preprocessor_utils_test.cc and pixel_convert_test.cc.
using LiteRT.LM.Components.Preprocessor;
using Xunit;
using Config = LiteRT.LM.Components.Preprocessor.ImagePreprocessParameter.PatchifyConfig;

namespace LiteRT.LM.Tests;

public sealed class ImagePreprocessorUtilsTests
{
    private static void AssertError(StatusCode code, string message, Action action, bool substring = false)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        if (substring) Assert.Contains(message, e.Message);
        else Assert.Equal(message, e.Message);
    }

    private static float[] Range(int n, float step = 1) => [.. Enumerable.Range(0, n).Select(i => i * step)];

    private static IReadOnlyDictionary<string, TensorBuffer> Map(InputImage image)
    {
        Assert.True(image.IsTensorBufferMap);
        return image.TensorMap!;
    }

    [Fact]
    public void SquareImageNoResize() =>
        Assert.Equal((1000, 1000), ImagePreprocessorUtils.GetAspectRatioPreservingSize(1000, 1000, new Config(10, 10, 10000, 1)));

    [Fact]
    public void RectangularImageDownscale() =>
        Assert.Equal((168, 280), ImagePreprocessorUtils.GetAspectRatioPreservingSize(1600, 900, new Config(14, 14, 256, 2)));

    [Fact]
    public void InvalidPatchSize() =>
        AssertError(StatusCode.InvalidArgument, "Patch width must be equal to patch height",
            () => ImagePreprocessorUtils.GetAspectRatioPreservingSize(1600, 900, new Config(14, 16, 256, 2)), substring: true);

    [Fact]
    public void ZeroTargetHeightAdjusted() =>
        Assert.Equal((28, 1792), ImagePreprocessorUtils.GetAspectRatioPreservingSize(1000, 10, new Config(14, 14, 256, 2)));

    [Fact]
    public void ZeroTargetWidthAdjusted() =>
        Assert.Equal((1792, 28), ImagePreprocessorUtils.GetAspectRatioPreservingSize(10, 1000, new Config(14, 14, 256, 2)));

    [Fact]
    public void ZeroByZeroImageError() =>
        AssertError(StatusCode.InvalidArgument, "Attempting to resize to a 0 x 0 image.",
            () => ImagePreprocessorUtils.GetAspectRatioPreservingSize(1, 1, new Config(14, 14, 1, 2)), substring: true);

    [Fact]
    public void ZeroHeightOrWidthError()
    {
        var config = new Config(16, 16, 1, 1);
        AssertError(StatusCode.InvalidArgument, "Input image has zero width or height.",
            () => ImagePreprocessorUtils.GetAspectRatioPreservingSize(1, 0, config), substring: true);
        AssertError(StatusCode.InvalidArgument, "Input image has zero width or height.",
            () => ImagePreprocessorUtils.GetAspectRatioPreservingSize(0, 1, config), substring: true);
    }

    private static ImagePreprocessParameter Param(int[] dims, Config? config) => new() { TargetDimensions = dims, Patchify = config };

    [Fact]
    public void PatchifyImageSuccess()
    {
        var map = Map(ImagePreprocessorUtils.PatchifyImage(Range(48), Param([1, 4, 4, 3], new Config(2, 2, 4, 1))));
        Assert.Equal([1, 4, 12], map["images"].TensorType.Layout.Dimensions);
        Assert.Equal([1, 4, 2], map["positions_xy"].TensorType.Layout.Dimensions);
        Assert.Equal([0, 0, 1, 0, 0, 1, 1, 1], map["positions_xy"].AsSpan<int>().ToArray());
        Assert.Equal([0f, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23],
            map["images"].AsSpan<float>()[..24].ToArray());
    }

    [Fact]
    public void PatchifyImageMissingConfig() =>
        AssertError(StatusCode.Internal, "Patchify config is not set.", () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 4, 3], null)));

    [Fact]
    public void PatchifyImageInvalidPatchSize()
    {
        AssertError(StatusCode.InvalidArgument, "Patch width must be positive.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 4, 3], new Config(0, 2, 4, 1))));
        AssertError(StatusCode.InvalidArgument, "Patch height must be positive.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 4, 3], new Config(2, -1, 4, 1))));
    }

    [Fact]
    public void PatchifyImageMismatchedDataSize() =>
        AssertError(StatusCode.InvalidArgument, "Image data size does not match target dimensions.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[47], Param([1, 4, 4, 3], new Config(2, 2, 4, 1))));

    [Fact]
    public void PatchifyImageNotDivisible() =>
        AssertError(StatusCode.InvalidArgument, "Image dimensions must be divisible by patch size.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 4, 3], new Config(3, 2, 4, 1))));

    [Fact]
    public void PatchifyImageExceedsMaxPatches() =>
        AssertError(StatusCode.InvalidArgument, "exceeds max_num_patches",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 4, 3], new Config(2, 2, 3, 1))), substring: true);

    [Fact]
    public void PatchifyImageZeroWidthOrHeight()
    {
        AssertError(StatusCode.InvalidArgument, "Image data size does not match target dimensions.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 0, 4, 3], new Config(1, 1, 1, 1))));
        AssertError(StatusCode.InvalidArgument, "Image data size does not match target dimensions.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[48], Param([1, 4, 0, 3], new Config(1, 1, 1, 1))));
    }

    private static void AssertMergedPatches(float[] image, float[] data, int width, int channels, int mph, int mpw, int patchesH, int patchesW)
    {
        int patchDim = mph * mpw * channels;
        for (int mh = 0; mh < patchesH; mh++)
            for (int mw = 0; mw < patchesW; mw++)
                for (int ph = 0; ph < mph; ph++)
                    for (int pw = 0; pw < mpw; pw++)
                        for (int c = 0; c < channels; c++)
                        {
                            int src = ((mh * mph + ph) * width + mw * mpw + pw) * channels + c;
                            int dst = (mh * patchesW + mw) * patchDim + (ph * mpw + pw) * channels + c;
                            Assert.Equal(image[src], data[dst]);
                        }
    }

    [Fact]
    public void PatchifyImageMergePatchesSuccess()
    {
        var image = Range(96);
        var map = Map(ImagePreprocessorUtils.PatchifyImage(image, Param([1, 4, 8, 3], new Config(2, 2, 8, 2, true, true))));
        Assert.Equal([1, 2, 48], map["images"].TensorType.Layout.Dimensions);
        Assert.Equal([1, 2, 2], map["positions_xy"].TensorType.Layout.Dimensions);
        Assert.Equal([0, 0, 1, 0], map["positions_xy"].AsSpan<int>().ToArray());
        AssertMergedPatches(image, map["images"].AsSpan<float>().ToArray(), 8, 3, 4, 4, 1, 2);
    }

    [Fact]
    public void PatchifyImageMergePatches2x2Grid()
    {
        var image = Range(64);
        var map = Map(ImagePreprocessorUtils.PatchifyImage(image, Param([1, 8, 8, 1], new Config(2, 2, 16, 2, true, true))));
        Assert.Equal([1, 4, 16], map["images"].TensorType.Layout.Dimensions);
        Assert.Equal([1, 4, 2], map["positions_xy"].TensorType.Layout.Dimensions);
        Assert.Equal([0, 0, 1, 0, 0, 1, 1, 1], map["positions_xy"].AsSpan<int>().ToArray());
        AssertMergedPatches(image, map["images"].AsSpan<float>().ToArray(), 8, 1, 4, 4, 2, 2);
    }

    [Fact]
    public void PatchifyImageMergePatchesNotDivisible() =>
        AssertError(StatusCode.InvalidArgument, "Image dimensions must be divisible by patch size.",
            () => ImagePreprocessorUtils.PatchifyImage(new float[108], Param([1, 6, 6, 3], new Config(2, 2, 16, 2, MergePatches: true))));

    [Fact]
    public void PatchifyImageMergePatchesExceedsMaxSubPatches() =>
        AssertError(StatusCode.InvalidArgument, "exceeds max_num_patches",
            () => ImagePreprocessorUtils.PatchifyImage(new float[96], Param([1, 4, 8, 3], new Config(2, 2, 6, 2, MergePatches: true))), substring: true);

    [Fact]
    public void PatchifyImageMergePatchesEmitPositionsFalse()
    {
        var map = Map(ImagePreprocessorUtils.PatchifyImage(new float[96], Param([1, 4, 8, 3], new Config(2, 2, 8, 2, false, true))));
        Assert.True(map.ContainsKey("images"));
        Assert.False(map.ContainsKey("positions_xy"));
        Assert.Equal([1, 2, 48], map["images"].TensorType.Layout.Dimensions);
    }

    public static IEnumerable<object[]> PatchGrids() =>
    [
        [4, 4, new Config(2, 2, 4, 1)],
        [6, 12, new Config(2, 2, 18, 3)],
        [12, 6, new Config(2, 2, 18, 3, MergePatches: true)],
    ];

    [Theory]
    [MemberData(nameof(PatchGrids))]
    public void MatchesPatchifyImagePositions(int height, int width, Config config)
    {
        var parameter = Param([1, height, width, 3], config);
        var patchified = Map(ImagePreprocessorUtils.PatchifyImage(new float[height * width * 3], parameter));
        var positionsOnly = Map(ImagePreprocessorUtils.CreatePatchPositionsImage(height, width, parameter));
        Assert.False(positionsOnly.ContainsKey("images"));
        Assert.Equal(patchified["positions_xy"].TensorType.Layout.Dimensions, positionsOnly["positions_xy"].TensorType.Layout.Dimensions);
    }

    [Fact]
    public void CreatePatchPositionsImageMissingConfig() =>
        AssertError(StatusCode.InvalidArgument, "Patchify config is not set.", () => ImagePreprocessorUtils.CreatePatchPositionsImage(4, 4, Param([], null)));

    [Fact]
    public void CreatePatchPositionsImageNoPositions() =>
        AssertError(StatusCode.InvalidArgument, "Patchify config does not emit patch positions.",
            () => ImagePreprocessorUtils.CreatePatchPositionsImage(4, 4, Param([], new Config(2, 2, 4, 1, EmitPositions: false))));

    [Fact]
    public void CreatePatchPositionsImageNotDivisible() =>
        AssertError(StatusCode.InvalidArgument, "Image dimensions must be divisible by patch size.",
            () => ImagePreprocessorUtils.CreatePatchPositionsImage(4, 5, Param([], new Config(2, 2, 4, 1))));

    [Fact]
    public void PrecedenceWhenBothAreSet()
    {
        var parameter = Param([1, 224, 112, 3], new Config(16, 16, 49, 3));
        Assert.Equal(new ImageSize(96, 96), ImagePreprocessorUtils.ComputeResizedImageSize(1024, 1024, parameter));
    }

    [Fact]
    public void UsesWhicheverIsSet()
    {
        Assert.Equal(new ImageSize(112, 224), ImagePreprocessorUtils.ComputeResizedImageSize(1024, 1024, Param([1, 224, 112, 3], null)));
        Assert.Equal(new ImageSize(96, 96), ImagePreprocessorUtils.ComputeResizedImageSize(1024, 1024, Param([], new Config(16, 16, 49, 3))));
    }

    [Fact]
    public void InvalidParameter()
    {
        AssertError(StatusCode.InvalidArgument, "Either target dimensions or a patchify config",
            () => ImagePreprocessorUtils.ComputeResizedImageSize(1024, 1024, new ImagePreprocessParameter()), substring: true);
        AssertError(StatusCode.InvalidArgument, "Target dimensions must be",
            () => ImagePreprocessorUtils.ComputeResizedImageSize(1024, 1024, Param([224, 112], null)), substring: true);
    }

    private static InputImage Raw() => new("raw image bytes"u8.ToArray());

    [Fact]
    public void PatchifiedImageWithPositions()
    {
        var dryRun = Map(ImagePreprocessorUtils.CreateDryRunImage(Raw(), new ImageSize(12, 6), Param([], new Config(2, 2, 18, 3))));
        Assert.False(dryRun.ContainsKey("images"));
        Assert.Equal([1, 18, 2], dryRun["positions_xy"].TensorType.Layout.Dimensions);
    }

    [Fact]
    public void PatchifiedImageWithoutPositionsValidatesPatchGrid()
    {
        var parameter = Param([], new Config(2, 2, 4, 1, EmitPositions: false));
        Assert.Equal("raw image bytes"u8.ToArray(), ImagePreprocessorUtils.CreateDryRunImage(Raw(), new ImageSize(4, 4), parameter).GetRawImageBytes());
        AssertError(StatusCode.InvalidArgument, "Image dimensions must be divisible by patch size.",
            () => ImagePreprocessorUtils.CreateDryRunImage(Raw(), new ImageSize(5, 4), parameter));
        AssertError(StatusCode.InvalidArgument, "exceeds max_num_patches",
            () => ImagePreprocessorUtils.CreateDryRunImage(Raw(), new ImageSize(6, 4), parameter), substring: true);
    }

    [Fact]
    public void FixedSizeImageIsCopied() =>
        Assert.Equal("raw image bytes"u8.ToArray(),
            ImagePreprocessorUtils.CreateDryRunImage(Raw(), new ImageSize(112, 224), Param([1, 224, 112, 3], null)).GetRawImageBytes());

    [Fact]
    public void CreatePatchPositionsImageNonPositiveDimensions()
    {
        var parameter = Param([], new Config(2, 2, 4, 1));
        foreach (var (h, w) in new[] { (0, 4), (4, 0), (-4, 4), (4, -4) })
            AssertError(StatusCode.InvalidArgument, "Image dimensions must be positive.", () => ImagePreprocessorUtils.CreatePatchPositionsImage(h, w, parameter));
    }

    [Fact]
    public void PatchifyImageUint8FusedSuccess()
    {
        const int n = 4 * 4 * 3;
        byte[] u8 = [.. Enumerable.Range(0, n).Select(i => (byte)((i * 13 + 7) % 256))];
        float[] scale = [1.0f / 255.0f, 1.0f / 128.0f, 2.0f / 255.0f];
        float[] offset = [-0.5f, 0.0f, 0.5f];
        float[] f = [.. Enumerable.Range(0, n).Select(i => u8[i] * scale[i % 3] + offset[i % 3])];
        var parameter = Param([1, 4, 4, 3], new Config(2, 2, 4, 1));
        var expected = Map(ImagePreprocessorUtils.PatchifyImage(f, parameter))["images"].AsSpan<float>().ToArray();
        var actual = Map(ImagePreprocessorUtils.PatchifyImage(u8, parameter, scale, offset))["images"].AsSpan<float>().ToArray();
        for (int i = 0; i < n; i++) Assert.True(Math.Abs(actual[i] - expected[i]) <= 1e-5f, $"index {i}");
    }

    [Fact]
    public void PatchifyImageRowFillerMatchesSpanOverload()
    {
        const int batch = 2, height = 4, width = 8, channels = 3, n = batch * height * width * channels;
        var image = Range(n, 0.25f);
        var parameter = Param([batch, height, width, channels], new Config(2, 2, 8, 2, true, true));
        var expected = Map(ImagePreprocessorUtils.PatchifyImage(image, parameter));
        var actual = Map(ImagePreprocessorUtils.PatchifyImage(parameter, (b, srcH, srcW, numPixels, c, dst) =>
        {
            Assert.Equal(channels, c);
            int src = ((b * height + srcH) * width + srcW) * c;
            image.AsSpan(src, numPixels * c).CopyTo(dst);
        }));
        Assert.Equal(expected["images"].AsSpan<float>().ToArray(), actual["images"].AsSpan<float>().ToArray());
        Assert.Equal(expected["positions_xy"].AsSpan<int>()[..8].ToArray(), actual["positions_xy"].AsSpan<int>()[..8].ToArray());
    }

    [Fact]
    public void PatchifyImageRowFillerErrorPaths()
    {
        bool called = false;
        ImagePreprocessorUtils.PatchRowFiller noop = (_, _, _, _, _, _) => called = true;
        AssertError(StatusCode.Internal, "Patchify config is not set.", () => ImagePreprocessorUtils.PatchifyImage(new ImagePreprocessParameter(), noop));
        AssertError(StatusCode.Internal, "Patchify config is not set.", () => ImagePreprocessorUtils.PatchifyImage(Param([1, 4, 4, 3], null), noop));
        var config = new Config(2, 2, 4, 1);
        AssertError(StatusCode.InvalidArgument, "Target dimensions must be 4.", () => ImagePreprocessorUtils.PatchifyImage(Param([], config), noop));
        AssertError(StatusCode.InvalidArgument, "Target dimensions must be 4.", () => ImagePreprocessorUtils.PatchifyImage(Param([1, 4, 4], config), noop));
        foreach (var dims in new[] { new[] { 0, 4, 4, 3 }, [-1, 4, 4, 3], [1, 4, 4, 0], [1, 4, 4, -3] })
            AssertError(StatusCode.InvalidArgument, "Batch size and channels must be positive.", () => ImagePreprocessorUtils.PatchifyImage(Param(dims, config), noop));
        Assert.False(called);
    }

    // pixel_convert_test.cc.
    private static byte[] MakePixels(int count) => [.. Enumerable.Range(0, count).Select(i => (byte)((i * 17 + 5) % 256))];

    private static void ExpectAffine(byte[] src, float[] dst, int channels, float[] scale, float[] offset)
    {
        Assert.Equal(src.Length, dst.Length);
        for (int i = 0; i < src.Length; i++)
            Assert.True(Math.Abs(dst[i] - (src[i] * scale[i % channels] + offset[i % channels])) <= 1e-5f, $"index {i}");
    }

    [Fact]
    public void RgbMatchesScalarReferenceAroundVectorBoundaries()
    {
        float[] scale = [1.0f / 255.0f, 1.0f / 128.0f, 2.0f / 255.0f];
        float[] offset = [-0.5f, 0.1f, -1.0f];
        foreach (int numPixels in new[] { 0, 1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 256, 528, 896 })
        {
            var src = MakePixels(numPixels * 3);
            var dst = new float[numPixels * 3];
            PixelConvert.ConvertUint8ToFloat(src, dst, numPixels, 3, scale, offset);
            ExpectAffine(src, dst, 3, scale, offset);
        }
    }

    [Fact]
    public void SingleChannelMatchesScalarReference()
    {
        float[] scale = [1.0f / 255.0f];
        float[] offset = [-0.5f];
        foreach (int numPixels in new[] { 0, 1, 7, 15, 16, 17, 33, 64, 65, 100 })
        {
            var src = MakePixels(numPixels);
            var dst = new float[numPixels];
            PixelConvert.ConvertUint8ToFloat(src, dst, numPixels, 1, scale, offset);
            ExpectAffine(src, dst, 1, scale, offset);
        }
    }

    [Fact]
    public void FourChannelsUsesGenericPath()
    {
        float[] scale = [1.0f, 0.5f, 0.25f, 2.0f];
        float[] offset = [0.0f, 1.0f, -1.0f, 0.5f];
        var src = MakePixels(37 * 4);
        var dst = new float[37 * 4];
        PixelConvert.ConvertUint8ToFloat(src, dst, 37, 4, scale, offset);
        ExpectAffine(src, dst, 4, scale, offset);
    }
}
