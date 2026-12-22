// Port of support/preprocessor/stb_image_preprocessor_test.cc (StbImagePreprocessorTest.*).
//
// Every upstream test is ported, with upstream's names, inputs, expected values and tolerances. None is skipped.
// The test image is upstream's support/preprocessor/testdata/apple.png. EXPECT_* checks of upstream that are
// non-fatal are collected per test (Expect / ExpectNear) and reported together, so a failing test lists every
// mismatching value like gtest does; ASSERT_* checks are fatal xUnit assertions.
using System.Text;
using LiteRT.LM.Components.Preprocessor;
using Xunit;
using Config = LiteRT.LM.Components.Preprocessor.ImagePreprocessParameter.PatchifyConfig;

namespace LiteRT.LM.Tests;

public sealed class StbImagePreprocessorTests
{
    private static string TestdataPath(string name) => Path.Combine(TestData.Root, "support", "preprocessor", "testdata", name);

    private static byte[] ReadStbImagePreprocessorTestImage(string name) => File.ReadAllBytes(TestdataPath(name));

    /// <summary>The bytes of a C string literal: each char is one byte (all chars here are &lt;= 0xFF).</summary>
    private static byte[] B(string s) => Encoding.Latin1.GetBytes(s);

    private static void AssertStatus(StatusCode code, Action action, string? message = null)
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(action);
        Assert.Equal(code, e.Code);
        if (message != null) Assert.Equal(message, e.Message);
    }

    /// <summary>Collects non-fatal expectation failures (gtest EXPECT_*).</summary>
    private sealed class Expectations
    {
        private readonly List<string> _failures = [];

        public void Near(float actual, float expected, float tolerance, string what)
        {
            // EXPECT_NEAR: |val1 - val2| <= abs_error, in double.
            if (!(Math.Abs((double)actual - expected) <= tolerance))
                _failures.Add($"{what}: {actual:R} is not within {tolerance} of {expected:R}");
        }

        public void True(bool condition, string what)
        {
            if (!condition) _failures.Add(what);
        }

        public void Equal<T>(T expected, T actual, string what)
        {
            if (!EqualityComparer<T>.Default.Equals(expected, actual)) _failures.Add($"{what}: expected {expected}, got {actual}");
        }

        public void Verify() => Assert.True(_failures.Count == 0, string.Join("\n", _failures));
    }

    private static IReadOnlyDictionary<string, TensorBuffer> Map(InputImage image)
    {
        Assert.True(image.IsTensorBufferMap);
        return image.TensorMap!;
    }

    private static TensorBuffer Tensor(InputImage image)
    {
        Assert.True(image.IsTensorBuffer);
        return image.Tensor!;
    }

    private static ImagePreprocessParameter WithTargetDimensions(params int[] dims) => new() { TargetDimensions = dims };

    private static ImagePreprocessParameter WithPatchify(int patchWidth, int patchHeight, int maxNumPatches, int poolingKernelSize) =>
        new() { Patchify = new Config(patchWidth, patchHeight, maxNumPatches, poolingKernelSize) };

    private readonly record struct Sample(int Y, int X, float R, float G, float B, string Label);

    private static void ExpectSamples(Expectations e, ReadOnlySpan<float> data, Func<int, int, int> pixelIndex, float tolerance,
        params Sample[] samples)
    {
        foreach (var s in samples)
        {
            int idx = pixelIndex(s.Y, s.X);
            e.Near(data[idx + 0], s.R, tolerance, $"R at {s.Label}");
            e.Near(data[idx + 1], s.G, tolerance, $"G at {s.Label}");
            e.Near(data[idx + 2], s.B, tolerance, $"B at {s.Label}");
        }
    }

    [Fact]
    public void PreprocessSuccess()
    {
        var preprocessor = new StbImagePreprocessor();
        string imagePath = TestdataPath("apple.png");
        Assert.True(File.Exists(imagePath), $"Failed to open image file: {imagePath}");
        byte[] imageBytes = File.ReadAllBytes(imagePath);
        // Target dimensions: Batch=1, Height=224, Width=224, Channels=3 (RGB)
        var parameter = WithTargetDimensions(1, 224, 224, 3);

        var inputImage = new InputImage(imageBytes);
        var preprocessedImage = preprocessor.Preprocess(inputImage, parameter);
        var preprocessedTensor = Tensor(preprocessedImage);

        // Verify the output tensor properties.
        var e = new Expectations();
        e.Equal(TensorBufferType.HostMemory, preprocessedTensor.BufferType, "buffer type");
        Assert.Equal([1, 224, 224, 3], preprocessedTensor.TensorType.Layout.Dimensions);

        // Verify pixel values are in the range [0.0, 1.0].
        var data = preprocessedTensor.AsSpan<float>();
        int numElements = 224 * 224 * 3;
        for (int i = 0; i < numElements; ++i)
        {
            e.True(data[i] >= 0.0f, $"data[{i}] = {data[i]} < 0");
            e.True(data[i] <= 1.0f, $"data[{i}] = {data[i]} > 1");
        }

        // Sample a few fixed locations to detect issues like incorrect rotation, color channel order, or scaling.
        const float kTolerance = 1e-6f;
        const int height = 224, width = 224, channels = 3;
        int GetPixelIndex(int y, int x) => (y * width + x) * channels;
        ExpectSamples(e, data, GetPixelIndex, kTolerance,
            new Sample(0, 0, 0.26666668f, 0.20000000f, 0.12941177f, "(0,0)"),
            new Sample(0, width - 1, 0.96470588f, 0.96078432f, 0.94509804f, "(0,223)"),
            new Sample(height / 2, width / 2, 0.37647059f, 0.00784314f, 0.00392157f, "(112,112)"),
            new Sample(height - 1, 0, 0.41960785f, 0.26274511f, 0.16470589f, "(223,0)"),
            new Sample(height - 1, width - 1, 0.78823530f, 0.72156864f, 0.64705884f, "(223,223)"));
        e.Verify();
    }

    [Fact]
    public void PreprocessFailedWithInvalidDimensions()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] dummyBytes = B("dummy");
        // Invalid dimensions size (e.g., missing channels).
        var parameter = WithTargetDimensions(1, 224, 224);
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(new InputImage(dummyBytes), parameter));
    }

    [Fact]
    public void PreprocessFailedWithInvalidImage()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] invalidImageBytes = B("invalid_image_bytes");
        var parameter = WithTargetDimensions(1, 224, 224, 3);
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(new InputImage(invalidImageBytes), parameter),
            "Failed to decode image. Reason: unknown image type");
    }

    private static Func<int, int, int> PatchPixelIndex(int patchSize, int width, int channels) => (y, x) =>
    {
        int stride = patchSize * patchSize * channels;
        return ((y / patchSize) * (width / patchSize) + x / patchSize) * stride + ((y % patchSize) * patchSize + x % patchSize) * channels;
    };

    [Fact]
    public void PreprocessWithPatchify()
    {
        var preprocessor = new StbImagePreprocessor();
        string imagePath = TestdataPath("apple.png");
        Assert.True(File.Exists(imagePath), $"Failed to open image file: {imagePath}");
        byte[] imageBytes = File.ReadAllBytes(imagePath);

        const int kPatchSize = 16;
        var parameter = WithPatchify(kPatchSize, kPatchSize, maxNumPatches: 4096, poolingKernelSize: 3);

        var inputImage = new InputImage(imageBytes);
        var preprocessedImage = preprocessor.Preprocess(inputImage, parameter);

        var tensorMap = Map(preprocessedImage);
        var e = new Expectations();
        e.True(tensorMap.ContainsKey("images"), "contains images");
        e.True(tensorMap.ContainsKey("positions_xy"), "contains positions_xy");

        var imagesTensor = tensorMap["images"];
        // The apple.png is 1024x1024.
        // 1024 / 16 = 64. 64 * 64 = 4096 patches.
        // 16 * 16 * 3 = 768 elements per patch.
        Assert.Equal([1, 3969, 768], imagesTensor.TensorType.Layout.Dimensions);

        var positionsTensor = tensorMap["positions_xy"];
        Assert.Equal([1, 3969, 2], positionsTensor.TensorType.Layout.Dimensions);

        // Verify positions.
        var positions = positionsTensor.AsSpan<int>();
        for (int h = 0; h < 63; ++h)
            for (int w = 0; w < 63; ++w)
            {
                int idx = h * 63 + w;
                e.Equal(w, positions[idx * 2], $"positions[{idx}].x");
                e.Equal(h, positions[idx * 2 + 1], $"positions[{idx}].y");
            }

        // Verify image values.
        var data = imagesTensor.AsSpan<float>();
        const float kTolerance = 1e-6f;
        const int height = 1008, width = 1008, channels = 3;
        ExpectSamples(e, data, PatchPixelIndex(kPatchSize, width, channels), kTolerance,
            new Sample(0, 0, 0.27058824f, 0.20392157f, 0.12549020f, "(0,0)"),
            new Sample(0, width - 1, 0.97647058f, 0.97254902f, 0.95686275f, "(0,1023)"),
            new Sample(height / 2, width / 2, 0.35294118f, 0.00784314f, 0.00392157f, "(512,512)"),
            new Sample(height - 1, 0, 0.42745098f, 0.26274511f, 0.16470589f, "(1023,0)"),
            new Sample(height - 1, width - 1, 0.68235296f, 0.61568630f, 0.51372552f, "(1023,1023)"));
        e.Verify();
    }

    [Fact]
    public void PreprocessWithPatchifyResize()
    {
        var preprocessor = new StbImagePreprocessor();
        string imagePath = TestdataPath("apple.png");
        Assert.True(File.Exists(imagePath), $"Failed to open image file: {imagePath}");
        byte[] imageBytes = File.ReadAllBytes(imagePath);

        // Max 49 patches means it should resize to 112x112 (112/16 = 7, 7*7=49).
        const int kPatchSize = 16;
        var parameter = WithPatchify(kPatchSize, kPatchSize, maxNumPatches: 49, poolingKernelSize: 3);

        var inputImage = new InputImage(imageBytes);
        var preprocessedImage = preprocessor.Preprocess(inputImage, parameter);

        var tensorMap = Map(preprocessedImage);
        var imagesTensor = tensorMap["images"];
        Assert.Equal([1, 36, 768], imagesTensor.TensorType.Layout.Dimensions);

        var positionsTensor = tensorMap["positions_xy"];
        Assert.Equal([1, 36, 2], positionsTensor.TensorType.Layout.Dimensions);

        // Verify image values.
        var data = imagesTensor.AsSpan<float>();
        const float kTolerance = 1e-6f;
        const int height = 96, width = 96, channels = 3;
        var e = new Expectations();
        ExpectSamples(e, data, PatchPixelIndex(kPatchSize, width, channels), kTolerance,
            new Sample(0, 0, 0.26666668f, 0.20000000f, 0.13333334f, "(0,0)"),
            new Sample(0, width - 1, 0.94901961f, 0.94117647f, 0.92156863f, "(0,111)"),
            new Sample(height / 2, width / 2, 0.41568628f, 0.01176471f, 0.011764706f, "(56,56)"),
            new Sample(height - 1, 0, 0.42745098f, 0.27450982f, 0.16862746f, "(111,0)"),
            new Sample(height - 1, width - 1, 0.83137256f, 0.76862746f, 0.70196080f, "(111,111)"));
        e.Verify();
    }

    [Fact]
    public void DecodeSuccess()
    {
        var preprocessor = new StbImagePreprocessor();
        string imagePath = TestdataPath("apple.png");
        Assert.True(File.Exists(imagePath), $"Failed to open image file: {imagePath}");
        byte[] imageBytes = File.ReadAllBytes(imagePath);

        var decoded = preprocessor.Decode(imageBytes);
        Assert.Equal(1024, decoded.Width);
        Assert.Equal(1024, decoded.Height);
        Assert.Equal(1024 * 1024 * 3, decoded.Pixels.Length);
    }

    [Fact]
    public void DecodeFailedWithInvalidImage()
    {
        var preprocessor = new StbImagePreprocessor();
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Decode(B("invalid image data")));
    }

    // Preprocessing decoded pixels is meant to be the encoded-bytes pipeline with the decode lifted out, so the two
    // must agree exactly. Comparing the tensors element by element, rather than spot-checking pixels, is what makes
    // this a regression test: any future change that touches only one of the two paths fails here.
    [Fact]
    public void PreprocessDecodedImageMatchesEncodedBytes()
    {
        var preprocessor = new StbImagePreprocessor();
        string imagePath = TestdataPath("apple.png");
        Assert.True(File.Exists(imagePath), $"Failed to open image file: {imagePath}");
        byte[] imageBytes = File.ReadAllBytes(imagePath);

        // Same configuration as PreprocessWithPatchifyResize: 49 patches of 16x16 pixels, which resizes the 1024x1024
        // apple down to 96x96 and yields 36 pooled patches of 768 values.
        var parameter = WithPatchify(16, 16, maxNumPatches: 49, poolingKernelSize: 3);

        var inputImage = new InputImage(imageBytes);
        var fromBytes = preprocessor.Preprocess(inputImage, parameter);
        var decoded = preprocessor.Decode(imageBytes);
        var fromPixels = preprocessor.Preprocess(decoded, parameter);

        var pixelsMap = Map(fromPixels);
        var bytesMap = Map(fromBytes);

        var pixelsImages = pixelsMap["images"];
        Assert.Equal([1, 36, 768], pixelsImages.TensorType.Layout.Dimensions);

        var bytesImages = bytesMap["images"];
        var pixelsData = pixelsImages.AsSpan<float>();
        var bytesData = bytesImages.AsSpan<float>();
        for (int i = 0; i < 36 * 768; ++i)
            Assert.True(pixelsData[i] == bytesData[i], $"Mismatch at element {i}: {pixelsData[i]:R} vs {bytesData[i]:R}");
    }

    // A DecodedImage carries no header, so its dimensions are the only description of the buffer. A mismatch has to
    // be rejected rather than read past the end.
    [Fact]
    public void PreprocessDecodedImageRejectsWrongPixelCount()
    {
        var preprocessor = new StbImagePreprocessor();
        var decoded = new DecodedImage(new byte[4 * 4 * 3 - 1], 4, 4);
        var parameter = WithPatchify(2, 2, maxNumPatches: 4, poolingKernelSize: 1);
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(decoded, parameter));
    }

    // Zero and negative dimensions have to be caught before they are multiplied out, since a negative one wraps round
    // into a huge unsigned size.
    [Fact]
    public void PreprocessDecodedImageRejectsNonPositiveDims()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithPatchify(2, 2, maxNumPatches: 4, poolingKernelSize: 1);

        var zeroWidth = new DecodedImage([], 0, 4);
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(zeroWidth, parameter));

        var negativeHeight = new DecodedImage([], 4, -4);
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(negativeHeight, parameter));
    }

    [Fact]
    public void GetResizedImageSizeMatchesPatchifiedPreprocess()
    {
        var preprocessor = new StbImagePreprocessor();
        var inputImage = new InputImage(ReadStbImagePreprocessorTestImage("apple.png"));
        foreach (int maxNumPatches in new[] { 49, 4096 })
        {
            var parameter = WithPatchify(16, 16, maxNumPatches, poolingKernelSize: 3);
            ImageSize size = preprocessor.GetResizedImageSize(inputImage, parameter);
            var preprocessed = preprocessor.Preprocess(inputImage, parameter);
            var tensorMap = Map(preprocessed);
            // The resized image is split into 16x16 patches.
            Assert.Equal([1, (size.Width / 16) * (size.Height / 16), 2], tensorMap["positions_xy"].TensorType.Layout.Dimensions);
        }
    }

    [Fact]
    public void GetResizedImageSizeWithPatchify()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithPatchify(16, 16, maxNumPatches: 49, poolingKernelSize: 3);
        // The 1024x1024 test image is resized to 96x96 to fit 49 patches; see PreprocessWithPatchifyResize.
        ImageSize size = preprocessor.GetResizedImageSize(new InputImage(ReadStbImagePreprocessorTestImage("apple.png")), parameter);
        Assert.Equal(96, size.Width);
        Assert.Equal(96, size.Height);
    }

    [Fact]
    public void GetResizedImageSizeWithTargetDimensions()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithTargetDimensions(1, 224, 112, 3);
        ImageSize size = preprocessor.GetResizedImageSize(new InputImage(ReadStbImagePreprocessorTestImage("apple.png")), parameter);
        Assert.Equal(112, size.Width);
        Assert.Equal(224, size.Height);
    }

    [Fact]
    public void GetResizedImageSizeFailsWithInvalidImage()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithTargetDimensions(1, 224, 224, 3);
        AssertStatus(StatusCode.InvalidArgument,
            () => preprocessor.GetResizedImageSize(new InputImage(B("invalid_image_bytes")), parameter));
    }

    [Fact]
    public void GetResizedImageSizeOfPreprocessedImageIsUnimplemented()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithTargetDimensions(1, 224, 112, 3);
        var preprocessed = preprocessor.Preprocess(new InputImage(ReadStbImagePreprocessorTestImage("apple.png")), parameter);
        AssertStatus(StatusCode.Unimplemented, () => preprocessor.GetResizedImageSize(preprocessed, parameter));
    }

    [Fact]
    public void DryRunPatchifiedImageMatchesPreprocess()
    {
        var preprocessor = new StbImagePreprocessor();
        var inputImage = new InputImage(ReadStbImagePreprocessorTestImage("apple.png"));
        var parameter = WithPatchify(16, 16, maxNumPatches: 49, poolingKernelSize: 3);
        var preprocessed = preprocessor.Preprocess(inputImage, parameter);
        parameter.DryRun = true;
        var dryRun = preprocessor.Preprocess(inputImage, parameter);

        var preprocessedMap = Map(preprocessed);
        var dryRunMap = Map(dryRun);
        // Only the patch positions are computed in a dry run.
        Assert.False(dryRunMap.ContainsKey("images"));
        Assert.Equal(preprocessedMap["positions_xy"].TensorType.Layout.Dimensions, dryRunMap["positions_xy"].TensorType.Layout.Dimensions);
    }

    [Fact]
    public void DryRunFixedSizeImageIsNotDecoded()
    {
        var preprocessor = new StbImagePreprocessor();
        var parameter = WithTargetDimensions(1, 224, 112, 3);
        parameter.DryRun = true;
        var dryRun = preprocessor.Preprocess(new InputImage(ReadStbImagePreprocessorTestImage("apple.png")), parameter);
        Assert.False(dryRun.IsTensorBuffer);
        Assert.False(dryRun.IsTensorBufferMap);

        // The image header is still validated.
        AssertStatus(StatusCode.InvalidArgument, () => preprocessor.Preprocess(new InputImage(B("invalid_image_bytes")), parameter));
    }

    // Minimal valid 32x16 4:4:4 baseline JPEG with 4 solid 16x8 color quadrants:
    //   top-left = Red (255,0,0),     top-right = Green (0,255,0)
    //   bottom-left = Blue (0,0,255), bottom-right = Yellow (255,255,0)
    private static byte[] MakeQuadColorJpeg32x16() =>
    [
        0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xff,
        0xc0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x20, 0x03, 0x01, 0x11, 0x00,
        0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00,
        0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
        0x00, 0x3f, 0x00, 0x93, 0x0a, 0x54, 0xea, 0xff, 0x00, 0x00, 0x00, 0x2a,
        0x4b, 0x4a, 0xcd, 0x62, 0xb4, 0x00, 0x02, 0x83, 0xb5, 0xea, 0x05, 0x56,
        0x00, 0x00, 0x17, 0x89, 0x96, 0x01, 0xd3, 0x4c, 0x00, 0x00, 0xff, 0xd9,
    ];

    private static void AppendU16(List<byte> output, ushort v, bool littleEndian)
    {
        if (littleEndian)
        {
            output.Add((byte)(v & 0xFF));
            output.Add((byte)((v >> 8) & 0xFF));
        }
        else
        {
            output.Add((byte)((v >> 8) & 0xFF));
            output.Add((byte)(v & 0xFF));
        }
    }

    private static void AppendU32(List<byte> output, uint v, bool littleEndian)
    {
        if (littleEndian)
        {
            output.Add((byte)(v & 0xFF));
            output.Add((byte)((v >> 8) & 0xFF));
            output.Add((byte)((v >> 16) & 0xFF));
            output.Add((byte)((v >> 24) & 0xFF));
        }
        else
        {
            output.Add((byte)((v >> 24) & 0xFF));
            output.Add((byte)((v >> 16) & 0xFF));
            output.Add((byte)((v >> 8) & 0xFF));
            output.Add((byte)(v & 0xFF));
        }
    }

    private static byte[] WrapApp1(ReadOnlySpan<byte> payload)
    {
        var seg = new List<byte> { 0xFF, 0xE1 };
        ushort len = (ushort)(payload.Length + 2);
        seg.Add((byte)((len >> 8) & 0xFF));
        seg.Add((byte)(len & 0xFF));
        seg.AddRange(payload);
        return [.. seg];
    }

    private static byte[] WrapApp1(List<byte> payload) => WrapApp1(payload.ToArray());

    private static byte[] MakeExifApp1(ushort orientation, bool littleEndian, bool includePrecedingTag = false, ushort tagType = 3,
        uint tagCount = 1)
    {
        var payload = new List<byte>(B("Exif\0\0"));
        payload.AddRange(B(littleEndian ? "II" : "MM"));
        AppendU16(payload, 42, littleEndian);
        AppendU32(payload, 8, littleEndian); // IFD0 offset.
        AppendU16(payload, (ushort)(includePrecedingTag ? 2 : 1), littleEndian);
        if (includePrecedingTag)
        {
            // Unrelated tag (0x010F Make) preceding Orientation.
            AppendU16(payload, 0x010F, littleEndian);
            AppendU16(payload, 3, littleEndian);
            AppendU32(payload, 1, littleEndian);
            AppendU16(payload, 0, littleEndian);
            AppendU16(payload, 0, littleEndian);
        }
        AppendU16(payload, 0x0112, littleEndian);
        AppendU16(payload, tagType, littleEndian);
        AppendU32(payload, tagCount, littleEndian);
        AppendU16(payload, orientation, littleEndian);
        AppendU16(payload, 0, littleEndian);
        AppendU32(payload, 0, littleEndian); // Next IFD offset.
        return WrapApp1(payload);
    }

    private static byte[] InjectAfterSoi(byte[] jpeg, ReadOnlySpan<byte> segments) => [.. jpeg.AsSpan(0, 2), .. segments, .. jpeg.AsSpan(2)];

    /// <summary>HasPixelNear(x, y, expected): the RGB pixel at (x, y) is within 6 of <paramref name="expected"/>.</summary>
    private static void ExpectPixelNear(Expectations e, DecodedImage arg, int x, int y, int[] expected, string context)
    {
        if (x < 0 || y < 0 || x >= arg.Width || y >= arg.Height)
        {
            e.True(false, $"{context}: pixel ({x},{y}) is out of bounds for {arg.Width}x{arg.Height}");
            return;
        }
        long idx = ((long)y * arg.Width + x) * 3;
        if (idx + 2 >= arg.Pixels.Length)
        {
            e.True(false, $"{context}: pixel buffer too small: size={arg.Pixels.Length}");
            return;
        }
        const int kTolerance = 6;
        int r = arg.Pixels[idx + 0], g = arg.Pixels[idx + 1], b = arg.Pixels[idx + 2];
        e.True(Math.Abs(r - expected[0]) <= kTolerance && Math.Abs(g - expected[1]) <= kTolerance && Math.Abs(b - expected[2]) <= kTolerance,
            $"{context}: pixel at ({x},{y}) is ({r},{g},{b}), expected ({expected[0]},{expected[1]},{expected[2]}) +/- {kTolerance}");
    }

    private static readonly int[] kRed = [255, 0, 0];
    private static readonly int[] kGreen = [0, 255, 0];
    private static readonly int[] kBlue = [0, 0, 255];
    private static readonly int[] kYellow = [255, 255, 0];

    private readonly record struct OrientationCase(ushort Orientation, int ExpectedW, int ExpectedH, int[] Tl, int[] Tr, int[] Bl, int[] Br);

    private static void ExpectTensorCorners(Expectations e, ReadOnlySpan<float> data, OrientationCase c, float tolerance, string context)
    {
        void Corner(ReadOnlySpan<float> d, int x, int y, int[] expected)
        {
            long idx = ((long)y * c.ExpectedW + x) * 3;
            e.Near(d[(int)idx + 0], expected[0] / 255.0f, tolerance, $"{context}: tensor R at ({x},{y})");
            e.Near(d[(int)idx + 1], expected[1] / 255.0f, tolerance, $"{context}: tensor G at ({x},{y})");
            e.Near(d[(int)idx + 2], expected[2] / 255.0f, tolerance, $"{context}: tensor B at ({x},{y})");
        }
        Corner(data, 0, 0, c.Tl);
        Corner(data, c.ExpectedW - 1, 0, c.Tr);
        Corner(data, 0, c.ExpectedH - 1, c.Bl);
        Corner(data, c.ExpectedW - 1, c.ExpectedH - 1, c.Br);
    }

    private static void ExpectDecodedCorners(Expectations e, DecodedImage decoded, OrientationCase c, string context)
    {
        e.Equal(c.ExpectedW, decoded.Width, $"{context}: width");
        e.Equal(c.ExpectedH, decoded.Height, $"{context}: height");
        ExpectPixelNear(e, decoded, 0, 0, c.Tl, context);
        ExpectPixelNear(e, decoded, c.ExpectedW - 1, 0, c.Tr, context);
        ExpectPixelNear(e, decoded, 0, c.ExpectedH - 1, c.Bl, context);
        ExpectPixelNear(e, decoded, c.ExpectedW - 1, c.ExpectedH - 1, c.Br, context);
    }

    [Fact]
    public void DecodeAndPreprocessHonorAllExifOrientations()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] baseJpeg = MakeQuadColorJpeg32x16();

        OrientationCase[] cases =
        [
            new(1, 32, 16, kRed, kGreen, kBlue, kYellow),
            new(2, 32, 16, kGreen, kRed, kYellow, kBlue),
            new(3, 32, 16, kYellow, kBlue, kGreen, kRed),
            new(4, 32, 16, kBlue, kYellow, kRed, kGreen),
            new(5, 16, 32, kRed, kBlue, kGreen, kYellow),
            new(6, 16, 32, kBlue, kRed, kYellow, kGreen),
            new(7, 16, 32, kYellow, kGreen, kBlue, kRed),
            new(8, 16, 32, kGreen, kYellow, kRed, kBlue),
        ];

        var e = new Expectations();
        foreach (bool littleEndian in new[] { true, false })
            foreach (var c in cases)
            {
                string trace = $"orientation={c.Orientation} little_endian={littleEndian}";
                byte[] jpeg = InjectAfterSoi(baseJpeg, MakeExifApp1(c.Orientation, littleEndian));

                var decoded = preprocessor.Decode(jpeg);
                ExpectDecodedCorners(e, decoded, c, trace);

                // Verify Preprocess() also applies EXIF orientation to the output tensor.
                var param = WithTargetDimensions(1, c.ExpectedH, c.ExpectedW, 3);
                var processed = preprocessor.Preprocess(new InputImage(jpeg), param);
                var tensor = Tensor(processed);
                ExpectTensorCorners(e, tensor.AsSpan<float>(), c, 0.03f, trace);
            }
        e.Verify();
    }

    [Fact]
    public void ExifParsingSkipsXmpAndHandlesMultipleIfdTagsAndPadding()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] baseJpeg = MakeQuadColorJpeg32x16();
        byte[] xmpApp1 = WrapApp1(B("http://ns.adobe.com/xap/1.0/\0<x/>"));
        Assert.Equal(33 + 4, xmpApp1.Length);
        // Extra 0xFF padding byte before XMP APP1 + EXIF APP1 with a preceding IFD0 tag.
        var segments = new List<byte> { 0xFF };
        segments.AddRange(xmpApp1);
        segments.AddRange(MakeExifApp1(orientation: 6, littleEndian: false, includePrecedingTag: true));

        byte[] jpeg = InjectAfterSoi(baseJpeg, segments.ToArray());
        var decoded = preprocessor.Decode(jpeg);
        var e = new Expectations();
        e.Equal(16, decoded.Width, "width");
        e.Equal(32, decoded.Height, "height");
        ExpectPixelNear(e, decoded, 0, 0, [0, 0, 255], "Blue TL");
        ExpectPixelNear(e, decoded, 15, 0, [255, 0, 0], "Red TR");
        ExpectPixelNear(e, decoded, 0, 31, [255, 255, 0], "Yellow BL");
        ExpectPixelNear(e, decoded, 15, 31, [0, 255, 0], "Green BR");
        e.Verify();
    }

    [Fact]
    public void GetResizedImageSizeAndDryRunHonorExifSwap()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] baseJpeg = MakeQuadColorJpeg32x16();

        var param = WithPatchify(16, 16, maxNumPatches: 2, poolingKernelSize: 1);

        byte[] uprightJpeg = InjectAfterSoi(baseJpeg, MakeExifApp1(1, littleEndian: true));
        ImageSize uprightSize = preprocessor.GetResizedImageSize(new InputImage(uprightJpeg), param);
        var e = new Expectations();
        e.Equal(32, uprightSize.Width, "upright width");
        e.Equal(16, uprightSize.Height, "upright height");

        var uprightPrep = preprocessor.Preprocess(new InputImage(uprightJpeg), param);
        var uprightPos = Map(uprightPrep)["positions_xy"].AsSpan<int>();
        // 32x16 with 16x16 patches -> 2 columns x 1 row: (0,0) and (1,0).
        e.Equal(0, uprightPos[0], "upright pos[0]");
        e.Equal(0, uprightPos[1], "upright pos[1]");
        e.Equal(1, uprightPos[2], "upright pos[2]");
        e.Equal(0, uprightPos[3], "upright pos[3]");

        foreach (ushort orientation in new ushort[] { 5, 6, 7, 8 })
        {
            byte[] rotatedJpeg = InjectAfterSoi(baseJpeg, MakeExifApp1(orientation, littleEndian: true));
            ImageSize rotatedSize = preprocessor.GetResizedImageSize(new InputImage(rotatedJpeg), param);
            e.Equal(16, rotatedSize.Width, $"orientation {orientation}: width");
            e.Equal(32, rotatedSize.Height, $"orientation {orientation}: height");

            var preprocessed = preprocessor.Preprocess(new InputImage(rotatedJpeg), param);
            var prepMap = Map(preprocessed);
            int[] prepPosDims = prepMap["positions_xy"].TensorType.Layout.Dimensions;
            var pos = prepMap["positions_xy"].AsSpan<int>();
            // 16x32 with 16x16 patches -> 1 column x 2 rows: (0,0) and (0,1).
            e.Equal(0, pos[0], $"orientation {orientation}: pos[0]");
            e.Equal(0, pos[1], $"orientation {orientation}: pos[1]");
            e.Equal(0, pos[2], $"orientation {orientation}: pos[2]");
            e.Equal(1, pos[3], $"orientation {orientation}: pos[3]");

            var dryParam = param.Clone();
            dryParam.DryRun = true;
            var dryRun = preprocessor.Preprocess(new InputImage(rotatedJpeg), dryParam);
            int[] dryPosDims = Map(dryRun)["positions_xy"].TensorType.Layout.Dimensions;
            e.True(dryPosDims.SequenceEqual(prepPosDims), $"orientation {orientation}: dry-run dims [{string.Join(",", dryPosDims)}]");
            e.True(dryPosDims.SequenceEqual([1, 2, 2]), $"orientation {orientation}: dry-run dims [{string.Join(",", dryPosDims)}] != [1,2,2]");
        }
        e.Verify();
    }

    [Fact]
    public void PreprocessRotatedJpegWithNonThreeChannels()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] rotatedJpeg = InjectAfterSoi(MakeQuadColorJpeg32x16(), MakeExifApp1(6, littleEndian: true));

        var e = new Expectations();
        foreach (int channels in new[] { 1, 4 })
        {
            string trace = $"channels={channels}";
            var param = WithTargetDimensions(1, 32, 16, channels);
            var processed = preprocessor.Preprocess(new InputImage(rotatedJpeg), param);
            var tensor = Tensor(processed);
            Assert.Equal([1, 32, 16, channels], tensor.TensorType.Layout.Dimensions);

            var data = tensor.AsSpan<float>();
            if (channels == 4)
            {
                // Orientation 6 places Blue (0,0,255) at top-left and Red (255,0,0) at top-right, with opaque alpha = 1.0.
                e.Near(data[0], 0.0f, 0.03f, $"{trace}: data[0]");
                e.Near(data[1], 0.0f, 0.03f, $"{trace}: data[1]");
                e.Near(data[2], 1.0f, 0.03f, $"{trace}: data[2]");
                e.Near(data[3], 1.0f, 0.03f, $"{trace}: data[3]");
                const int trIdx = 15 * 4;
                e.Near(data[trIdx + 0], 1.0f, 0.03f, $"{trace}: data[tr+0]");
                e.Near(data[trIdx + 1], 0.0f, 0.03f, $"{trace}: data[tr+1]");
                e.Near(data[trIdx + 2], 0.0f, 0.03f, $"{trace}: data[tr+2]");
                e.Near(data[trIdx + 3], 1.0f, 0.03f, $"{trace}: data[tr+3]");
            }
            else
            {
                // Grayscale: Blue (0,0,255) at TL has much lower luminance than Yellow (255,255,0) at BL.
                float tlLuma = data[0];
                float blLuma = data[31 * 16];
                e.True(tlLuma < 0.25f, $"{trace}: tl_luma {tlLuma} >= 0.25");
                e.True(blLuma > 0.75f, $"{trace}: bl_luma {blLuma} <= 0.75");
            }
        }
        e.Verify();
    }

    private static byte[] Concat(params byte[][] parts) => [.. parts.SelectMany(p => p)];

    [Fact]
    public void ParseJpegExifOrientationSecurityGuards()
    {
        // Non-JPEG / truncated SOI.
        Assert.Equal(1, ExifOrientation.ParseJpeg(B("")));
        Assert.Equal(1, ExifOrientation.ParseJpeg(B("\xFF")));
        Assert.Equal(1, ExifOrientation.ParseJpeg(B("\x89PNG")));

        // Non-0xFF junk byte immediately after SOI.
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0x00, 0xE1]));

        // 0xFF fill bytes reaching EOF (pos >= size).
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0xFF, 0xFF, 0xFF]));

        // Standalone markers (0x01 TEM, 0xD0 RST0, 0xD8 SOI) before valid EXIF APP1.
        {
            byte[] bytes = Concat([0xFF, 0xD8, 0xFF, 0x01, 0xFF, 0xD0, 0xFF, 0xD8], MakeExifApp1(6, littleEndian: true));
            Assert.Equal(6, ExifOrientation.ParseJpeg(bytes));
        }

        // Stop at EOI (0xD9) or SOS (0xDA) before any EXIF APP1.
        {
            byte[] eoiBytes = Concat([0xFF, 0xD8, 0xFF, 0xD9], MakeExifApp1(6, littleEndian: true));
            Assert.Equal(1, ExifOrientation.ParseJpeg(eoiBytes));

            byte[] sosBytes = Concat([0xFF, 0xD8, 0xFF, 0xDA], MakeExifApp1(6, littleEndian: true));
            Assert.Equal(1, ExifOrientation.ParseJpeg(sosBytes));
        }

        // 0xFF 0x00 stuffed byte outside entropy scan.
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0xFF, 0x00, 0x00, 0x04]));

        // Truncated segment length (size - pos < 2).
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0xFF, 0xE1, 0x00]));

        // Invalid segment length (seg_len < 2).
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x01]));

        // Segment length exceeding remaining buffer (seg_len - 2 > size - (pos + 2)).
        Assert.Equal(1, ExifOrientation.ParseJpeg([0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x20, 0x00, 0x00]));

        // IFD0 offset == 0xFFFFFFFF (overflow guard).
        {
            var payload = new List<byte>(B("Exif\0\0II"));
            AppendU16(payload, 42, true);
            AppendU32(payload, 0xFFFFFFFFu, true);
            byte[] bytes = Concat([0xFF, 0xD8], WrapApp1(payload));
            Assert.Equal(1, ExifOrientation.ParseJpeg(bytes));
        }

        // Huge entry_count == 0xFFFF clamped to available bytes in TIFF payload.
        {
            var payload = new List<byte>(B("Exif\0\0II"));
            AppendU16(payload, 42, true);
            AppendU32(payload, 8, true);
            AppendU16(payload, 0xFFFF, true);
            byte[] bytes = Concat([0xFF, 0xD8], WrapApp1(payload));
            Assert.Equal(1, ExifOrientation.ParseJpeg(bytes));
        }

        // Exact boundary ifd0_offset == tiff_len - 2 (fits 2-byte entry count = 0) and ifd0_offset == tiff_len - 1
        // (rejected by tiff_len - ifd0_offset < 2).
        {
            var payloadExact = new List<byte>(B("Exif\0\0II"));
            AppendU16(payloadExact, 42, true);
            AppendU32(payloadExact, 8, true);
            AppendU16(payloadExact, 0, true); // tiff_len == 10, ifd0_offset == 8.
            byte[] bytesExact = Concat([0xFF, 0xD8], WrapApp1(payloadExact));
            Assert.Equal(1, ExifOrientation.ParseJpeg(bytesExact));

            var payloadShort = new List<byte>(B("Exif\0\0II"));
            AppendU16(payloadShort, 42, true);
            AppendU32(payloadShort, 8, true);
            payloadShort.Add(0); // tiff_len == 9, ifd0_offset == 8.
            byte[] bytesShort = Concat([0xFF, 0xD8], WrapApp1(payloadShort));
            Assert.Equal(1, ExifOrientation.ParseJpeg(bytesShort));
        }
    }

    [Fact]
    public void MalformedExifFallsBackToOrientationOne()
    {
        var preprocessor = new StbImagePreprocessor();
        byte[] baseJpeg = MakeQuadColorJpeg32x16();

        var badSegments = new List<byte[]>
        {
            // 1. Out-of-range orientation values (0 and 9).
            MakeExifApp1(0, true),
            MakeExifApp1(9, false),
            // 2. Wrong EXIF tag type (LONG instead of SHORT) and count (2 instead of 1).
            MakeExifApp1(6, true, false, tagType: 4, 1),
            MakeExifApp1(6, true, false, tagType: 3, 2),
        };
        // 3. Invalid TIFF byte order ("XX").
        {
            byte[] p = [.. B("Exif\0\0XX"), 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00];
            Assert.Equal(14, p.Length);
            badSegments.Add(WrapApp1(p));
        }
        // 4. Invalid TIFF magic (43 instead of 42).
        {
            var p = new List<byte>(B("Exif\0\0II"));
            AppendU16(p, 43, true);
            AppendU32(p, 8, true);
            badSegments.Add(WrapApp1(p));
        }
        // 5. Out-of-bounds IFD0 offset.
        {
            var p = new List<byte>(B("Exif\0\0II"));
            AppendU16(p, 42, true);
            AppendU32(p, 9999, true);
            badSegments.Add(WrapApp1(p));
        }
        // 6. Valid EXIF APP1 without an Orientation tag.
        {
            var p = new List<byte>(B("Exif\0\0II"));
            AppendU16(p, 42, true);
            AppendU32(p, 8, true);
            AppendU16(p, 1, true);
            AppendU16(p, 0x010F, true);
            AppendU16(p, 3, true);
            AppendU32(p, 1, true);
            AppendU16(p, 0, true);
            AppendU16(p, 0, true);
            badSegments.Add(WrapApp1(p));
        }
        // 7. Truncated EXIF APP1 payload (too short for TIFF header).
        badSegments.Add(WrapApp1(B("Exif\0\0II")));

        var e = new Expectations();
        for (int i = 0; i < badSegments.Count; ++i)
        {
            string trace = $"bad_segment_index={i}";
            byte[] jpeg = InjectAfterSoi(baseJpeg, badSegments[i]);
            var decoded = preprocessor.Decode(jpeg);
            e.Equal(32, decoded.Width, $"{trace}: width");
            e.Equal(16, decoded.Height, $"{trace}: height");
            ExpectPixelNear(e, decoded, 0, 0, [255, 0, 0], trace);
        }
        e.Verify();
    }

    private static uint ComputePngCrc32(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte ch in data)
        {
            crc ^= ch;
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc & 1u) != 0 ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
        return ~crc;
    }

    private static byte[] MakePngChunk(string type, ReadOnlySpan<byte> payload)
    {
        var chunk = new List<byte>(12 + payload.Length);
        AppendU32(chunk, (uint)payload.Length, littleEndian: false);
        chunk.AddRange(B(type));
        chunk.AddRange(payload);
        uint crc = ComputePngCrc32(chunk.ToArray().AsSpan(4, 4 + payload.Length));
        AppendU32(chunk, crc, littleEndian: false);
        return [.. chunk];
    }

    private static byte[] MakeTiffExifPayload(ushort orientation, bool littleEndian)
    {
        var tiff = new List<byte>(B(littleEndian ? "II" : "MM"));
        AppendU16(tiff, 42, littleEndian);
        AppendU32(tiff, 8, littleEndian);
        AppendU16(tiff, 1, littleEndian);
        AppendU16(tiff, 0x0112, littleEndian);
        AppendU16(tiff, 3, littleEndian);
        AppendU32(tiff, 1, littleEndian);
        AppendU16(tiff, orientation, littleEndian);
        AppendU16(tiff, 0, littleEndian);
        AppendU32(tiff, 0, littleEndian);
        return [.. tiff];
    }

    private static readonly byte[] PngSignature = [0x89, (byte)'P', (byte)'N', (byte)'G', (byte)'\r', (byte)'\n', 0x1a, (byte)'\n'];

    // Builds a valid uncompressed-zlib 4x2 RGB PNG with 4 solid 2x1 quadrants:
    //   top-left = Red (255,0,0),     top-right = Green (0,255,0)
    //   bottom-left = Blue (0,0,255), bottom-right = Yellow (255,255,0)
    // Optionally inserts an `eXIf` chunk before or after `IDAT`.
    private static byte[] MakeQuadColorPng4x2(byte[]? exifTiff = null, bool exifAfterIdat = false)
    {
        exifTiff ??= [];
        var png = new List<byte>(PngSignature);

        var ihdr = new List<byte>();
        AppendU32(ihdr, 4, littleEndian: false); // width
        AppendU32(ihdr, 2, littleEndian: false); // height
        ihdr.Add(8); // bit depth
        ihdr.Add(2); // color type = RGB
        ihdr.Add(0); // compression
        ihdr.Add(0); // filter
        ihdr.Add(0); // interlace
        png.AddRange(MakePngChunk("IHDR", ihdr.ToArray()));

        if (exifTiff.Length != 0 && !exifAfterIdat) png.AddRange(MakePngChunk("eXIf", exifTiff));

        // Two scanlines: filter byte (0) + 4 RGB pixels per row = 13 bytes/row.
        byte[] rawScanlines =
        [
            0, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 0,
            0, 0, 0, 255, 0, 0, 255, 255, 255, 0, 255, 255, 0,
        ];
        ushort kRawLen = (ushort)rawScanlines.Length;
        var zlib = new List<byte>
        {
            0x78, // CMF
            0x01, // FLG
            0x01, // BFINAL=1, BTYPE=00 (stored)
        };
        AppendU16(zlib, kRawLen, littleEndian: true);
        AppendU16(zlib, (ushort)~kRawLen, littleEndian: true);
        zlib.AddRange(rawScanlines);
        uint s1 = 1, s2 = 0;
        foreach (byte b in rawScanlines)
        {
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        AppendU32(zlib, (s2 << 16) | s1, littleEndian: false);
        png.AddRange(MakePngChunk("IDAT", zlib.ToArray()));

        if (exifTiff.Length != 0 && exifAfterIdat) png.AddRange(MakePngChunk("eXIf", exifTiff));
        png.AddRange(MakePngChunk("IEND", []));
        return [.. png];
    }

    [Fact]
    public void DecodeAndPreprocessHonorPngExifOrientations()
    {
        var preprocessor = new StbImagePreprocessor();

        OrientationCase[] cases =
        [
            new(1, 4, 2, kRed, kGreen, kBlue, kYellow),
            new(2, 4, 2, kGreen, kRed, kYellow, kBlue),
            new(3, 4, 2, kYellow, kBlue, kGreen, kRed),
            new(4, 4, 2, kBlue, kYellow, kRed, kGreen),
            new(5, 2, 4, kRed, kBlue, kGreen, kYellow),
            new(6, 2, 4, kBlue, kRed, kYellow, kGreen),
            new(7, 2, 4, kYellow, kGreen, kBlue, kRed),
            new(8, 2, 4, kGreen, kYellow, kRed, kBlue),
        ];

        var e = new Expectations();
        foreach (bool littleEndian in new[] { true, false })
            foreach (bool afterIdat in new[] { false, true })
                foreach (var c in cases)
                {
                    string trace = $"orientation={c.Orientation} little_endian={littleEndian} after_idat={afterIdat}";
                    byte[] png = MakeQuadColorPng4x2(MakeTiffExifPayload(c.Orientation, littleEndian), afterIdat);

                    var decoded = preprocessor.Decode(png);
                    ExpectDecodedCorners(e, decoded, c, trace);

                    var param = WithTargetDimensions(1, c.ExpectedH, c.ExpectedW, 3);
                    var processed = preprocessor.Preprocess(new InputImage(png), param);
                    var tensor = Tensor(processed);
                    ExpectTensorCorners(e, tensor.AsSpan<float>(), c, 0.01f, trace);
                }
        e.Verify();
    }

    [Fact]
    public void GetResizedImageSizeHonorsPngExifSwap()
    {
        var preprocessor = new StbImagePreprocessor();
        var param = WithPatchify(2, 2, maxNumPatches: 2, poolingKernelSize: 1);

        byte[] uprightPng = MakeQuadColorPng4x2();
        ImageSize uprightSize = preprocessor.GetResizedImageSize(new InputImage(uprightPng), param);
        Assert.Equal(4, uprightSize.Width);
        Assert.Equal(2, uprightSize.Height);

        byte[] rotatedPng = MakeQuadColorPng4x2(MakeTiffExifPayload(6, littleEndian: true));
        ImageSize rotatedSize = preprocessor.GetResizedImageSize(new InputImage(rotatedPng), param);
        Assert.Equal(2, rotatedSize.Width);
        Assert.Equal(4, rotatedSize.Height);
    }

    [Fact]
    public void ParsePngExifOrientationSecurityGuards()
    {
        // Non-PNG / truncated signature.
        Assert.Equal(1, ExifOrientation.ParsePng(B("")));
        Assert.Equal(1, ExifOrientation.ParsePng(B("\x89PNG\r\n")));
        Assert.Equal(1, ExifOrientation.ParsePng([0xFF, 0xD8, 0xFF, 0xE0]));

        // Truncated chunk header / missing CRC.
        Assert.Equal(1, ExifOrientation.ParsePng([.. PngSignature, 0x00, 0x00, 0x00]));

        // Chunk length > 2^31 - 1 (high bit set).
        Assert.Equal(1, ExifOrientation.ParsePng([.. PngSignature, 0x80, 0x00, 0x00, 0x00, .. B("eXIf"), 0x00, 0x00, 0x00, 0x00]));

        // Chunk length exceeding remaining buffer.
        Assert.Equal(1, ExifOrientation.ParsePng([.. PngSignature, 0x00, 0x00, 0x00, 0x40, .. B("eXIfII*"), 0x00]));

        // Malformed TIFF inside eXIf falls back to 1.
        {
            byte[] badPng = Concat(PngSignature, MakePngChunk("eXIf", B("not_a_tiff")), MakePngChunk("IEND", []));
            Assert.Equal(1, ExifOrientation.ParsePng(badPng));
        }

        // eXIf chunk placed after IEND is ignored.
        {
            byte[] trailingExif = Concat(MakeQuadColorPng4x2(), MakePngChunk("eXIf", MakeTiffExifPayload(6, littleEndian: true)));
            Assert.Equal(1, ExifOrientation.ParsePng(trailingExif));
        }

        // Large PNGs (>1024 chunks, e.g. >8 MiB of 8 KiB libpng IDAT chunks) still find post-IDAT eXIf chunks, while
        // pathological streams beyond 65536 chunks remain bounded and fall back to orientation 1.
        {
            byte[] emptyAncillary = MakePngChunk("tEXt", []);
            var largePng = new List<byte>(8 + 2000 * emptyAncillary.Length + 64);
            largePng.AddRange(PngSignature);
            for (int i = 0; i < 2000; ++i) largePng.AddRange(emptyAncillary);
            largePng.AddRange(MakePngChunk("eXIf", MakeTiffExifPayload(6, littleEndian: true)));
            largePng.AddRange(MakePngChunk("IEND", []));
            Assert.Equal(6, ExifOrientation.ParsePng(largePng.ToArray()));

            var manyChunks = new List<byte>(8 + 65537 * emptyAncillary.Length + 64);
            manyChunks.AddRange(PngSignature);
            for (int i = 0; i < 65537; ++i) manyChunks.AddRange(emptyAncillary);
            manyChunks.AddRange(MakePngChunk("eXIf", MakeTiffExifPayload(6, littleEndian: true)));
            manyChunks.AddRange(MakePngChunk("IEND", []));
            Assert.Equal(1, ExifOrientation.ParsePng(manyChunks.ToArray()));
        }
    }
}
