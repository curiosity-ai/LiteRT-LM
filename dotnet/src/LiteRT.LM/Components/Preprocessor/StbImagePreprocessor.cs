// Port of support/preprocessor/stb_image_preprocessor.{h,cc} (StbImagePreprocessor: decode with stb_image, apply the
// EXIF orientation, resize with stb_image_resize2, rescale / normalize, and optionally patchify).
namespace LiteRT.LM.Components.Preprocessor;

public sealed class StbImagePreprocessor : ImagePreprocessor
{
    /// <summary>kDesiredChannels: images for patchifying encoders are decoded to RGB.</summary>
    private const int DesiredChannels = 3;

    /// <summary>MaybeResizeImageWithSameAspectRatio: resizes to fit the patchify config; returns null when the image
    /// already has that size. Updates the parameter's target dimensions.</summary>
    private static byte[]? MaybeResizeImageWithSameAspectRatio(byte[] image, ImagePreprocessParameter parameter)
    {
        var dims = parameter.TargetDimensions;
        int height = dims[1], width = dims[2];
        var (newHeight, newWidth) = ImagePreprocessorUtils.GetAspectRatioPreservingSize(width, height, parameter.Patchify!);
        if (newHeight == height && newWidth == width) return null;
        parameter.TargetDimensions = [dims[0], newHeight, newWidth, dims[3]];
        int batch = dims[0], channels = dims[3];
        var resized = new byte[batch * newHeight * newWidth * channels];
        for (int i = 0; i < batch; i++)
            StbResize.ResizeSrgbUint8(image.AsSpan(i * height * width * channels, height * width * channels), width, height,
                resized.AsSpan(i * newHeight * newWidth * channels, newHeight * newWidth * channels), newWidth, newHeight, channels);
        return resized;
    }

    /// <summary>PreprocessDecodedPixels: resize, rescale / normalize and optionally patchify HWC pixels.</summary>
    private static InputImage PreprocessDecodedPixels(byte[] pixels, int width, int height, int channels, ImagePreprocessParameter parameter)
    {
        var dims = parameter.TargetDimensions;
        var updated = parameter.Clone();
        byte[] resizedPixels;
        if (dims.Length == 0)
        {
            updated.TargetDimensions = [1, height, width, channels];
            resizedPixels = MaybeResizeImageWithSameAspectRatio(pixels, updated) ?? pixels;
        }
        else
        {
            int targetHeight = dims[1], targetWidth = dims[2], targetChannels = dims[3];
            resizedPixels = new byte[targetWidth * targetHeight * targetChannels];
            StbResize.ResizeSrgbUint8(pixels, width, height, resizedPixels, targetWidth, targetHeight, targetChannels);
        }
        var final = updated.TargetDimensions;
        int b = final[0], h = final[1], w = final[2], c = final[3];
        // float = uint8 * scale[c] + offset[c].
        float rescale = updated.Normalization?.RescaleFactor ?? 1.0f / 255.0f;
        var scale = Enumerable.Repeat(rescale, c).ToArray();
        var offset = new float[c];
        if (updated.Normalization is { } norm)
        {
            if (norm.Mean.Length != c || norm.Std.Length != c)
                throw LiteRtLmException.InvalidArgument($"Normalization mean/std size does not match the number of channels ({c}).");
            for (int ch = 0; ch < c; ch++)
            {
                scale[ch] = rescale / norm.Std[ch];
                offset[ch] = -norm.Mean[ch] / norm.Std[ch];
            }
        }
        if (updated.Patchify is not null) return ImagePreprocessorUtils.PatchifyImage(resizedPixels, updated, scale, offset);
        var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([b, h, w, c])));
        PixelConvert.ConvertUint8ToFloat(resizedPixels, tensor.AsSpan<float>(), b * h * w, c, scale, offset);
        return new InputImage(tensor);
    }

    /// <summary>Preprocess(input_image, parameter).</summary>
    public override InputImage Preprocess(InputImage input, ImagePreprocessParameter parameter)
    {
        if (input.IsTensorBuffer) return new InputImage(input.Tensor!);
        if (parameter.DryRun) return ImagePreprocessorUtils.CreateDryRunImage(input, GetResizedImageSize(input, parameter), parameter);
        byte[] bytes = input.GetRawImageBytes();
        var dims = parameter.TargetDimensions;
        if (parameter.Patchify is null && dims.Length != 4)
            throw LiteRtLmException.InvalidArgument($"Target dimensions must be (batch, height, width, channels). Got dimensions size: {dims.Length}");
        int desired = parameter.Patchify is not null ? DesiredChannels : dims[3];
        var decoded = StbImage.LoadFromMemory(bytes, out int width, out int height, out _, desired)
            ?? throw LiteRtLmException.InvalidArgument($"Failed to decode image. Reason: {StbImage.FailureReason}");
        int orientation = ExifOrientation.Parse(bytes);
        if (ExifOrientation.Apply(decoded, width, height, desired, orientation) is { } oriented)
            return PreprocessDecodedPixels(oriented.Pixels, oriented.Width, oriented.Height, desired, parameter);
        return PreprocessDecodedPixels(decoded, width, height, desired, parameter);
    }

    /// <summary>Preprocess(decoded_image, parameter).</summary>
    public InputImage Preprocess(DecodedImage decoded, ImagePreprocessParameter parameter)
    {
        if (decoded.Width <= 0 || decoded.Height <= 0)
            throw LiteRtLmException.InvalidArgument($"Decoded image dimensions must be positive, got {decoded.Width}x{decoded.Height}.");
        long expected = (long)decoded.Width * decoded.Height * DesiredChannels;
        if (decoded.Pixels.Length != expected)
            throw LiteRtLmException.InvalidArgument(
                $"Decoded image carries {decoded.Pixels.Length} bytes, but {decoded.Width}x{decoded.Height} RGB needs {expected}.");
        var dims = parameter.TargetDimensions;
        if (dims.Length == 0)
        {
            if (parameter.Patchify is null)
                throw LiteRtLmException.InvalidArgument(
                    "Preprocessing a decoded image needs either target dimensions or a patchify config to determine the output size.");
        }
        else if (dims.Length != 4)
            throw LiteRtLmException.InvalidArgument($"Target dimensions must be (batch, height, width, channels). Got dimensions size: {dims.Length}");
        else if (dims[3] != DesiredChannels)
            throw LiteRtLmException.InvalidArgument($"A decoded image is 8-bit RGB, but the target dimensions ask for {dims[3]} channels.");
        return PreprocessDecodedPixels(decoded.Pixels, decoded.Width, decoded.Height, DesiredChannels, parameter);
    }

    /// <summary>Decode: RGB pixels in EXIF orientation.</summary>
    public DecodedImage Decode(ReadOnlySpan<byte> bytes)
    {
        var decoded = StbImage.LoadFromMemory(bytes, out int width, out int height, out _, DesiredChannels)
            ?? throw LiteRtLmException.InvalidArgument($"Failed to decode image. Reason: {StbImage.FailureReason}");
        int orientation = ExifOrientation.Parse(bytes);
        if (ExifOrientation.Apply(decoded, width, height, DesiredChannels, orientation) is { } oriented)
            return new DecodedImage(oriented.Pixels, oriented.Width, oriented.Height);
        return new DecodedImage(decoded, width, height);
    }

    /// <summary>GetResizedImageSize: the size Preprocess resizes the raw image to.</summary>
    public ImageSize GetResizedImageSize(InputImage input, ImagePreprocessParameter parameter)
    {
        if (input.IsTensorBuffer || input.IsTensorBufferMap)
            throw LiteRtLmException.Unimplemented("Getting the resized image size of a preprocessed image is not supported.");
        byte[] bytes = input.GetRawImageBytes();
        if (!StbImage.InfoFromMemory(bytes, out int width, out int height, out _))
            throw LiteRtLmException.InvalidArgument($"Failed to read image header. Reason: {StbImage.FailureReason}");
        int orientation = ExifOrientation.Parse(bytes);
        if (orientation is >= 5 and <= 8) (width, height) = (height, width);
        return ImagePreprocessorUtils.ComputeResizedImageSize(width, height, parameter);
    }
}
