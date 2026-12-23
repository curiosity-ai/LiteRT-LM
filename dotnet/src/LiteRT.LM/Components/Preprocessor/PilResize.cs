// Port of runtime/components/preprocessor/pil_resize.{h,cc}: a bit-exact port of Pillow's BICUBIC resize for 8-bit
// RGB images (src/libImaging/Resample.c): two separable passes with per-output-pixel int32 fixed-point coefficient
// tables (22 fractional bits), a uint8 intermediate after the horizontal pass, and a pass skipped when its axis is
// unchanged.
namespace LiteRT.LM.Components.Preprocessor;

public static class PilResize
{
    private const double BicubicSupport = 2.0;
    // Pillow's PRECISION_BITS: 32 bits minus 8 for the value minus 2 for headroom.
    private const int PrecisionBits = 32 - 8 - 2;
    private const int FixedOne = 1 << PrecisionBits;
    private const int Channels = 3;

    /// <summary>Pillow's bicubic filter (a = -0.5).</summary>
    private static double BicubicFilter(double x)
    {
        const double a = -0.5;
        if (x < 0.0) x = -x;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    }

    /// <summary>Pillow's clip8: arithmetic shift down out of fixed point, then saturate.</summary>
    private static byte Clip8(int value)
    {
        int shifted = value >> PrecisionBits;
        if (shifted < 0) return 0;
        if (shifted > 255) return 255;
        return (byte)shifted;
    }

    /// <summary>Pillow's normalize_coeffs_8bpc: round away from zero into fixed point.</summary>
    private static int ToFixed(double value) => (int)(value < 0 ? -0.5 + value * FixedOne : 0.5 + value * FixedOne);

    private sealed class Coeffs
    {
        public int KSize;
        /// <summary>Two entries per output pixel: the first contributing input index and the number of inputs.</summary>
        public int[] Bounds = [];
        public int[] Kk = [];
    }

    private static Coeffs PrecomputeCoeffs(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize;
        double filterscale = Math.Max(scale, 1.0);
        double support = BicubicSupport * filterscale;
        int ksize = (int)Math.Ceiling(support) * 2 + 1;
        var coeffs = new Coeffs { KSize = ksize, Bounds = new int[outSize * 2], Kk = new int[outSize * ksize] };
        var window = new double[ksize];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = (xx + 0.5) * scale;
            double inverseFilterscale = 1.0 / filterscale;
            int xmin = (int)(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int)(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            double weightSum = 0.0;
            for (int x = 0; x < xmax; x++)
            {
                double weight = BicubicFilter((x + xmin - center + 0.5) * inverseFilterscale);
                window[x] = weight;
                weightSum += weight;
            }
            int kk = xx * ksize;
            for (int x = 0; x < xmax; x++)
            {
                if (weightSum != 0.0) window[x] /= weightSum;
                coeffs.Kk[kk + x] = ToFixed(window[x]);
            }
            coeffs.Bounds[xx * 2] = xmin;
            coeffs.Bounds[xx * 2 + 1] = xmax;
        }
        return coeffs;
    }

    /// <summary>Resamples along x: [src_h, src_w, 3] -> [src_h, dst_w, 3].</summary>
    private static byte[] ResampleHorizontal(ReadOnlySpan<byte> src, int srcW, int srcH, int dstW)
    {
        var coeffs = PrecomputeCoeffs(srcW, dstW);
        var output = new byte[srcH * dstW * Channels];
        for (int yy = 0; yy < srcH; yy++)
        {
            var srcRow = src.Slice(yy * srcW * Channels, srcW * Channels);
            int outRow = yy * dstW * Channels;
            for (int xx = 0; xx < dstW; xx++)
            {
                int xmin = coeffs.Bounds[xx * 2], xsize = coeffs.Bounds[xx * 2 + 1];
                int kk = xx * coeffs.KSize;
                for (int ch = 0; ch < Channels; ch++)
                {
                    int sum = 1 << (PrecisionBits - 1);
                    for (int x = 0; x < xsize; x++) sum += srcRow[(xmin + x) * Channels + ch] * coeffs.Kk[kk + x];
                    output[outRow + xx * Channels + ch] = Clip8(sum);
                }
            }
        }
        return output;
    }

    /// <summary>Resamples along y: [src_h, width, 3] -> [dst_h, width, 3].</summary>
    private static byte[] ResampleVertical(byte[] src, int width, int srcH, int dstH)
    {
        var coeffs = PrecomputeCoeffs(srcH, dstH);
        var output = new byte[dstH * width * Channels];
        for (int yy = 0; yy < dstH; yy++)
        {
            int ymin = coeffs.Bounds[yy * 2], ysize = coeffs.Bounds[yy * 2 + 1];
            int kk = yy * coeffs.KSize;
            int outRow = yy * width * Channels;
            for (int xx = 0; xx < width; xx++)
            {
                for (int ch = 0; ch < Channels; ch++)
                {
                    int sum = 1 << (PrecisionBits - 1);
                    for (int y = 0; y < ysize; y++) sum += src[((ymin + y) * width + xx) * Channels + ch] * coeffs.Kk[kk + y];
                    output[outRow + xx * Channels + ch] = Clip8(sum);
                }
            }
        }
        return output;
    }

    /// <summary>PilResizeBicubicRgb: HWC uint8 [src_h * src_w * 3] -> HWC uint8 [dst_h * dst_w * 3]; empty for
    /// degenerate sizes. Port note: a null source pointer becomes a null array.</summary>
    public static byte[] PilResizeBicubicRgb(byte[]? src, int srcW, int srcH, int dstW, int dstH)
    {
        if (src is null || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return [];
        // Pillow skips a pass when the corresponding axis is unchanged, which also skips its rounding.
        byte[] intermediate = srcW != dstW
            ? ResampleHorizontal(src, srcW, srcH, dstW)
            : src.AsSpan(0, srcW * srcH * Channels).ToArray();
        if (srcH == dstH) return intermediate;
        return ResampleVertical(intermediate, dstW, srcH, dstH);
    }
}
