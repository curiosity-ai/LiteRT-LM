// Port of support/preprocessor/image_preprocessor.h (ImagePreprocessParameter, DecodedImage, ImageSize),
// image_preprocessor_utils.{h,cc}, pixel_convert.{h,cc} and the EXIF parsing / orientation of stb_image_preprocessor.cc,
// plus the InputImage of support/util/io_types.h that the preprocessors produce.
//
// Port note: pixel_convert.cc runs Highway's best target at run time; on AVX2 and AVX-512 its MulAdd is fused, over
// blocks of one u8 vector (32 or 64 pixels), with the scalar tail doing an unfused multiply and add. ConvertUint8ToFloat
// reproduces that split for the CPU it runs on.
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>ImagePreprocessParameter.</summary>
public sealed class ImagePreprocessParameter
{
    /// <summary>PatchifyConfig.</summary>
    public sealed record PatchifyConfig(int PatchWidth, int PatchHeight, int MaxNumPatches, int PoolingKernelSize, bool EmitPositions = true,
        bool MergePatches = false);

    /// <summary>NormalizationConfig.</summary>
    public sealed record NormalizationConfig(float[] Mean, float[] Std, float RescaleFactor = 1.0f);

    /// <summary>The target (batch, height, width, channels); empty when the size follows the patchify config.</summary>
    public int[] TargetDimensions { get; set; } = [];
    public PatchifyConfig? Patchify { get; set; }
    public NormalizationConfig? Normalization { get; set; }
    /// <summary>A dry run only computes what is needed to count the image's tokens.</summary>
    public bool DryRun { get; set; }

    public ImagePreprocessParameter Clone() => (ImagePreprocessParameter)MemberwiseClone();
}

/// <summary>DecodedImage: 8-bit RGB pixels, HWC.</summary>
public sealed record DecodedImage(byte[] Pixels, int Width, int Height);

/// <summary>ImageSize.</summary>
public readonly record struct ImageSize(int Width, int Height);

/// <summary>InputImage: raw image bytes, a preprocessed image tensor, or a tensor map (patchified images).</summary>
public sealed class InputImage : Engine.InputData
{
    public byte[]? RawBytes { get; }
    public TensorBuffer? Tensor { get; }
    public IReadOnlyDictionary<string, TensorBuffer>? TensorMap { get; }

    public InputImage(byte[] rawBytes) => RawBytes = rawBytes;
    public InputImage(TensorBuffer tensor) => Tensor = tensor;
    public InputImage(IReadOnlyDictionary<string, TensorBuffer> map) => TensorMap = map;

    public bool IsTensorBuffer => Tensor is not null;
    public bool IsTensorBufferMap => TensorMap is not null;

    public byte[] GetRawImageBytes() => RawBytes ?? throw LiteRtLmException.FailedPrecondition("The image is not raw image bytes.");

    /// <summary>CreateCopy: tensors are shared (upstream duplicates the buffer handles), raw bytes are copied.</summary>
    public override Engine.InputData CreateCopy() =>
        Tensor is not null ? new InputImage(Tensor) : TensorMap is not null ? new InputImage(TensorMap) : new InputImage((byte[])RawBytes!.Clone());
}

/// <summary>pixel_convert.h: ConvertUint8ToFloat.</summary>
public static class PixelConvert
{
    /// <summary>The pixels per Highway u8 vector of the best target, and whether its MulAdd is fused.</summary>
    private static (int Lanes, bool Fused) HighwayTarget() =>
        Avx512BW.IsSupported ? (64, true) : Avx2.IsSupported && Fma.IsSupported ? (32, true) : (Vector128.IsHardwareAccelerated ? 16 : 1, false);

    /// <summary>dst = src * scale[c] + offset[c] over interleaved pixels.</summary>
    public static void ConvertUint8ToFloat(ReadOnlySpan<byte> src, Span<float> dst, int numPixels, int channels, ReadOnlySpan<float> scale,
        ReadOnlySpan<float> offset)
    {
        if (channels is 3 or 1)
        {
            var (lanes, fused) = HighwayTarget();
            int i = 0;
            for (; i + lanes <= numPixels && lanes > 1; i += lanes)
                for (int k = i * channels; k < (i + lanes) * channels; k++)
                {
                    int c = k % channels;
                    dst[k] = fused ? MathF.FusedMultiplyAdd(src[k], scale[c], offset[c]) : src[k] * scale[c] + offset[c];
                }
            for (int k = i * channels; k < numPixels * channels; k++)
            {
                int c = k % channels;
                dst[k] = src[k] * scale[c] + offset[c];
            }
            return;
        }
        for (int k = 0; k < numPixels * channels; k++)
        {
            int c = k % channels;
            dst[k] = src[k] * scale[c] + offset[c];
        }
    }
}

/// <summary>image_preprocessor_utils.h.</summary>
public static class ImagePreprocessorUtils
{
    /// <summary>GetAspectRatioPreservingSize: (height, width) fitting max_num_patches, in multiples of
    /// pooling_kernel_size * patch_width.</summary>
    public static (int Height, int Width) GetAspectRatioPreservingSize(int width, int height, ImagePreprocessParameter.PatchifyConfig config)
    {
        if (config.PatchWidth != config.PatchHeight) throw LiteRtLmException.InvalidArgument("Patch width must be equal to patch height.");
        if (width == 0 || height == 0) throw LiteRtLmException.InvalidArgument("Input image has zero width or height.");
        float totalPx = width * height;
        float targetPx = config.MaxNumPatches * (config.PatchWidth * config.PatchHeight);
        float factor = MathF.Sqrt(targetPx / totalPx);
        float idealHeight = factor * height;
        float idealWidth = factor * width;
        int sideMult = config.PoolingKernelSize * config.PatchWidth;
        int targetHeight = (int)MathF.Floor(idealHeight / sideMult) * sideMult;
        int targetWidth = (int)MathF.Floor(idealWidth / sideMult) * sideMult;
        if (targetHeight == 0 && targetWidth == 0) throw LiteRtLmException.InvalidArgument("Attempting to resize to a 0 x 0 image.");
        int maxSideLength = config.MaxNumPatches / (config.PoolingKernelSize * config.PoolingKernelSize) * sideMult;
        if (targetHeight == 0)
        {
            targetHeight = sideMult;
            targetWidth = Math.Min((int)MathF.Floor((float)width / height) * sideMult, maxSideLength);
        }
        else if (targetWidth == 0)
        {
            targetWidth = sideMult;
            targetHeight = Math.Min((int)MathF.Floor((float)height / width) * sideMult, maxSideLength);
        }
        if (targetHeight * targetWidth > targetPx) throw LiteRtLmException.InvalidArgument("Resizing exceeds max patches.");
        return (targetHeight, targetWidth);
    }

    private readonly record struct PatchGrid(int NumPatchesH, int NumPatchesW, int ModelPatchHeight, int ModelPatchWidth)
    {
        public int NumPatches => NumPatchesH * NumPatchesW;
    }

    private static PatchGrid ComputePatchGrid(int height, int width, ImagePreprocessParameter.PatchifyConfig config)
    {
        if (height <= 0 || width <= 0) throw LiteRtLmException.InvalidArgument("Image dimensions must be positive.");
        if (config.PatchWidth <= 0) throw LiteRtLmException.InvalidArgument("Patch width must be positive.");
        if (config.PatchHeight <= 0) throw LiteRtLmException.InvalidArgument("Patch height must be positive.");
        bool merge = config.MergePatches && config.PoolingKernelSize > 1;
        int kernel = merge ? config.PoolingKernelSize : 1;
        int mph = config.PatchHeight * kernel, mpw = config.PatchWidth * kernel;
        if (height % mph != 0 || width % mpw != 0) throw LiteRtLmException.InvalidArgument("Image dimensions must be divisible by patch size.");
        int numSubPatches = height / config.PatchHeight * (width / config.PatchWidth);
        if (config.MaxNumPatches > 0 && numSubPatches > config.MaxNumPatches)
            throw LiteRtLmException.InvalidArgument($"Number of patches ({numSubPatches}) exceeds max_num_patches ({config.MaxNumPatches}).");
        return new PatchGrid(height / mph, width / mpw, mph, mpw);
    }

    /// <summary>Fills one patch row: (batch, src_h, src_w, model_patch_width, channels, dst_row).</summary>
    public delegate void PatchRowFiller(int batch, int srcH, int srcW, int modelPatchWidth, int channels, Span<float> dstRow);

    /// <summary>PatchifyImage: the image of the parameter's target dimensions (NHWC) as an <c>images</c> tensor of
    /// [batch, patches, patch_dim] and, unless disabled, a <c>positions_xy</c> tensor of (x, y) patch positions.</summary>
    public static InputImage PatchifyImage(ImagePreprocessParameter parameter, PatchRowFiller fillRow, long? imageDataSize = null)
    {
        var config = parameter.Patchify ?? throw LiteRtLmException.Internal("Patchify config is not set.");
        var dims = parameter.TargetDimensions;
        if (dims.Length != 4) throw LiteRtLmException.InvalidArgument("Target dimensions must be 4.");
        int batch = dims[0], height = dims[1], width = dims[2], channels = dims[3];
        if (batch <= 0 || channels <= 0) throw LiteRtLmException.InvalidArgument("Batch size and channels must be positive.");
        if (imageDataSize is { } size && (height < 0 || width < 0 || size != (long)batch * height * width * channels))
            throw LiteRtLmException.InvalidArgument("Image data size does not match target dimensions.");
        var grid = ComputePatchGrid(height, width, config);
        int numPatches = grid.NumPatches, patchDim = grid.ModelPatchHeight * grid.ModelPatchWidth * channels;
        var patches = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([batch, numPatches, patchDim])));
        var dst = patches.AsSpan<float>();
        for (int b = 0; b < batch; b++)
            for (int mh = 0; mh < grid.NumPatchesH; mh++)
                for (int mw = 0; mw < grid.NumPatchesW; mw++)
                {
                    int global = b * numPatches + mh * grid.NumPatchesW + mw;
                    for (int ph = 0; ph < grid.ModelPatchHeight; ph++)
                    {
                        long index = (long)global * patchDim + (long)ph * grid.ModelPatchWidth * channels;
                        fillRow(b, mh * grid.ModelPatchHeight + ph, mw * grid.ModelPatchWidth, grid.ModelPatchWidth, channels,
                            dst.Slice((int)index, grid.ModelPatchWidth * channels));
                    }
                }
        var map = new Dictionary<string, TensorBuffer>(StringComparer.Ordinal) { ["images"] = patches };
        if (config.EmitPositions) map["positions_xy"] = Positions(batch, grid);
        return new InputImage(map);
    }

    private static TensorBuffer Positions(int batch, PatchGrid grid)
    {
        var positions = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([batch, grid.NumPatches, 2])));
        var p = positions.AsSpan<int>();
        for (int b = 0; b < batch; b++)
            for (int mh = 0; mh < grid.NumPatchesH; mh++)
                for (int mw = 0; mw < grid.NumPatchesW; mw++)
                {
                    int global = b * grid.NumPatches + mh * grid.NumPatchesW + mw;
                    p[global * 2] = mw;
                    p[global * 2 + 1] = mh;
                }
        return positions;
    }

    /// <summary>PatchifyImage(float image).</summary>
    public static InputImage PatchifyImage(float[] imageData, ImagePreprocessParameter parameter)
    {
        var dims = parameter.TargetDimensions;
        return PatchifyImage(parameter, (b, srcH, srcW, mpw, channels, dstRow) =>
        {
            long src = (((long)b * dims[1] + srcH) * dims[2] + srcW) * channels;
            imageData.AsSpan((int)src, mpw * channels).CopyTo(dstRow);
        }, imageData.Length);
    }

    /// <summary>PatchifyImage(uint8 image, row converter).</summary>
    public static InputImage PatchifyImage(byte[] imageData, ImagePreprocessParameter parameter, float[] scale, float[] offset)
    {
        var dims = parameter.TargetDimensions;
        return PatchifyImage(parameter, (b, srcH, srcW, mpw, channels, dstRow) =>
        {
            long src = (((long)b * dims[1] + srcH) * dims[2] + srcW) * channels;
            PixelConvert.ConvertUint8ToFloat(imageData.AsSpan((int)src, mpw * channels), dstRow, mpw, channels, scale, offset);
        }, imageData.Length);
    }

    /// <summary>CreatePatchPositionsImage: only the positions_xy tensor (dry runs). Its values are not set.</summary>
    public static InputImage CreatePatchPositionsImage(int height, int width, ImagePreprocessParameter parameter)
    {
        var config = parameter.Patchify ?? throw LiteRtLmException.InvalidArgument("Patchify config is not set.");
        if (!config.EmitPositions) throw LiteRtLmException.InvalidArgument("Patchify config does not emit patch positions.");
        var grid = ComputePatchGrid(height, width, config);
        var positions = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([1, grid.NumPatches, 2])));
        return new InputImage(new Dictionary<string, TensorBuffer>(StringComparer.Ordinal) { ["positions_xy"] = positions });
    }

    /// <summary>ComputeResizedImageSize.</summary>
    public static ImageSize ComputeResizedImageSize(int originalWidth, int originalHeight, ImagePreprocessParameter parameter)
    {
        if (parameter.Patchify is { } config)
        {
            var (h, w) = GetAspectRatioPreservingSize(originalWidth, originalHeight, config);
            return new ImageSize(w, h);
        }
        var dims = parameter.TargetDimensions;
        if (dims.Length == 0)
            throw LiteRtLmException.InvalidArgument("Either target dimensions or a patchify config is required to determine the resized image size.");
        if (dims.Length != 4)
            throw LiteRtLmException.InvalidArgument($"Target dimensions must be (batch, height, width, channels). Got dimensions size: {dims.Length}");
        return new ImageSize(dims[2], dims[1]);
    }

    /// <summary>CreateDryRunImage.</summary>
    public static InputImage CreateDryRunImage(InputImage input, ImageSize resized, ImagePreprocessParameter parameter)
    {
        if (parameter.Patchify is { } config)
        {
            if (config.EmitPositions) return CreatePatchPositionsImage(resized.Height, resized.Width, parameter);
            ComputePatchGrid(resized.Height, resized.Width, config);
        }
        return input;
    }
}

/// <summary>The EXIF orientation of stb_image_preprocessor.cc.</summary>
public static class ExifOrientation
{
    private const int Default = 1;

    private static int ParseTiff(ReadOnlySpan<byte> tiff)
    {
        if (tiff.Length < 8) return Default;
        bool little;
        if (tiff[0] == 'I' && tiff[1] == 'I') little = true;
        else if (tiff[0] == 'M' && tiff[1] == 'M') little = false;
        else return Default;
        int U16(ReadOnlySpan<byte> t, int o) => little ? t[o] | (t[o + 1] << 8) : (t[o] << 8) | t[o + 1];
        uint U32(ReadOnlySpan<byte> t, int o) => little
            ? t[o] | ((uint)t[o + 1] << 8) | ((uint)t[o + 2] << 16) | ((uint)t[o + 3] << 24)
            : ((uint)t[o] << 24) | ((uint)t[o + 1] << 16) | ((uint)t[o + 2] << 8) | t[o + 3];
        if (U16(tiff, 2) != 42) return Default;
        uint ifd0 = U32(tiff, 4);
        if (ifd0 < 8 || ifd0 > tiff.Length || tiff.Length - ifd0 < 2) return Default;
        int entryCount = U16(tiff, (int)ifd0);
        int entries = (int)ifd0 + 2;
        int bounded = Math.Min(entryCount, (tiff.Length - entries) / 12);
        for (int i = 0; i < bounded; i++)
        {
            int entry = entries + i * 12;
            if (U16(tiff, entry) != 0x0112) continue;
            if (U16(tiff, entry + 2) == 3 && U32(tiff, entry + 4) == 1)
            {
                int orientation = U16(tiff, entry + 8);
                if (orientation is >= 1 and <= 8) return orientation;
            }
            return Default;
        }
        return Default;
    }

    /// <summary>internal::ParseJpegExifOrientation.</summary>
    public static int ParseJpeg(ReadOnlySpan<byte> bytes)
    {
        int size = bytes.Length;
        if (size < 2 || bytes[0] != 0xFF || bytes[1] != 0xD8) return Default;
        int pos = 2;
        while (pos < size)
        {
            if (bytes[pos] != 0xFF) return Default;
            while (pos < size && bytes[pos] == 0xFF) pos++;
            if (pos >= size) return Default;
            byte marker = bytes[pos++];
            if (marker is 0xDA or 0xD9) break;
            if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
            if (marker == 0x00 || size - pos < 2) return Default;
            int segLen = (bytes[pos] << 8) | bytes[pos + 1];
            if (segLen < 2 || segLen - 2 > size - (pos + 2)) return Default;
            int payload = pos + 2, payloadLen = segLen - 2;
            pos += segLen;
            if (marker != 0xE1) continue;
            if (payloadLen < 6 + 8 || !bytes.Slice(payload, 6).SequenceEqual("Exif\0\0"u8)) continue;
            return ParseTiff(bytes.Slice(payload + 6, payloadLen - 6));
        }
        return Default;
    }

    /// <summary>internal::ParsePngExifOrientation.</summary>
    public static int ParsePng(ReadOnlySpan<byte> bytes)
    {
        ReadOnlySpan<byte> signature = [0x89, (byte)'P', (byte)'N', (byte)'G', (byte)'\r', (byte)'\n', 0x1a, (byte)'\n'];
        if (bytes.Length < 8 || !bytes[..8].SequenceEqual(signature)) return Default;
        long pos = 8;
        for (int chunks = 0; chunks < 65536; chunks++)
        {
            if (bytes.Length - pos < 12) return Default;
            int p = (int)pos;
            uint len = ((uint)bytes[p] << 24) | ((uint)bytes[p + 1] << 16) | ((uint)bytes[p + 2] << 8) | bytes[p + 3];
            if (len > 0x7FFFFFFFu) return Default;
            var type = bytes.Slice(p + 4, 4);
            long payload = pos + 8, remaining = bytes.Length - payload;
            if (len > remaining || remaining - len < 4) return Default;
            if (type.SequenceEqual("eXIf"u8)) return ParseTiff(bytes.Slice((int)payload, (int)len));
            if (type.SequenceEqual("IEND"u8)) break;
            pos = payload + len + 4;
        }
        return Default;
    }

    /// <summary>internal::ParseExifOrientation.</summary>
    public static int Parse(ReadOnlySpan<byte> bytes) =>
        bytes.Length >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 ? ParseJpeg(bytes) : ParsePng(bytes);

    /// <summary>ApplyExifOrientation: the reoriented HWC pixels, or null for orientation 1 (or invalid inputs).</summary>
    public static (byte[] Pixels, int Width, int Height)? Apply(ReadOnlySpan<byte> src, int width, int height, int channels, int orientation)
    {
        if (orientation <= 1 || orientation > 8 || width <= 0 || height <= 0 || channels <= 0) return null;
        int w = width, h = height, c = channels;
        bool swap = orientation >= 5;
        int outW = swap ? height : width, outH = swap ? width : height;
        int rowBytes = w * c;
        var dst = new byte[w * h * c];
        for (int y = 0; y < h; y++)
        {
            var srcRow = src.Slice(y * rowBytes, rowBytes);
            for (int x = 0; x < w; x++)
            {
                int d = orientation switch
                {
                    2 => y * rowBytes + (w - 1 - x) * c,
                    3 => (h - 1 - y) * rowBytes + (w - 1 - x) * c,
                    4 => (h - 1 - y) * rowBytes + x * c,
                    5 => (x * outW + y) * c,
                    6 => (x * outW + (h - 1 - y)) * c,
                    7 => ((w - 1 - x) * outW + (h - 1 - y)) * c,
                    _ => ((w - 1 - x) * outW + y) * c,
                };
                srcRow.Slice(x * c, c).CopyTo(dst.AsSpan(d, c));
            }
        }
        return (dst, outW, outH);
    }
}
