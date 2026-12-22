// Port of support/preprocessor/stb_resize.{h,cc} and the parts of stb_image_resize2.h (commit f58f558) it uses.
//
// Upstream calls stbir_resize(input, w, h, 0, output, ow, oh, 0, (stbir_pixel_layout)channels, STBIR_TYPE_UINT8_SRGB,
// STBIR_EDGE_CLAMP, STBIR_FILTER_CATMULLROM). The public layout cast maps 1 -> STBIR_1CHANNEL, 2 -> STBIR_2CHANNEL,
// 3 -> STBIR_RGB and 4 -> STBIR_RGBA (non-premultiplied alpha: stbir alpha-weights the colors with its "fancy" 7-float
// R G B A Rpm Gpm Bpm internal layout and decodes/encodes alpha linearly while R, G, B go through sRGB).
//
// Only that configuration is ported: one split, no input/output callbacks, no sub-rects, CLAMP edges, the Catmull-Rom
// kernel on both axes (support 2), UINT8_SRGB in and out. Everything on that path follows stbir: sampler setup, the
// gather/scatter choice, polyphase coefficient generation, double-precision renormalisation, edge folding, trimming,
// coefficient packing (including the right-edge back-off), the vertical-first cost model, ring buffers, and the
// decode/alpha-weight/encode coders.
//
// Float evaluation order follows the default x86-64 build (STBIR_SSE2, no AVX, no FMA - stbir turns contraction off).
// The SSE2 horizontal gather kernels accumulate per lane; for 1, 2 and 3 channels each output channel ends up with four
// partial sums (taps 0,4,8.. / 1,5,9.. / 2,6,10.. / 3,7,11..) combined as (s0 + s2) + (s1 + s3), and for the 7-float
// alpha layout two partial sums (even / odd taps) combined as even + odd. Kernels for 1-3 taps sum sequentially,
// except the 2-channel 3-tap kernel, which computes (t0 + t2) + t1. The vertical passes, the coders and the alpha
// (un)weighting are element-wise and evaluate identically in the SIMD and scalar builds.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>sRGB uint8 image resizing with stb_image_resize2 (Catmull-Rom filter, clamped edges).</summary>
public static unsafe class StbResize
{
    /// <summary>
    /// Resizes an interleaved (HWC) uint8 sRGB image with 1-4 channels (4 = RGBA with non-premultiplied alpha). Port of
    /// <c>litert::support::ResizeSrgbUint8</c>.
    /// </summary>
    public static void ResizeSrgbUint8(ReadOnlySpan<byte> input, int inputWidth, int inputHeight, Span<byte> output,
        int outputWidth, int outputHeight, int channels)
    {
        if (channels < 1 || channels > 4)
            throw LiteRtLmException.InvalidArgument($"Unsupported channel count for resizing: {channels}");
        // Port note: stbir_resize fails (returns null, which upstream reports as "Failed to resize image.") for empty
        // images; it takes raw pointers, so the spans are additionally checked to cover the images.
        if (inputWidth <= 0 || inputHeight <= 0 || outputWidth <= 0 || outputHeight <= 0)
            throw LiteRtLmException.Internal("Failed to resize image.");
        if ((long)inputWidth * inputHeight * channels > input.Length)
            throw LiteRtLmException.InvalidArgument("Input buffer is smaller than the input image.");
        if ((long)outputWidth * outputHeight * channels > output.Length)
            throw LiteRtLmException.InvalidArgument("Output buffer is smaller than the output image.");

        fixed (byte* inp = input)
        fixed (byte* outp = output)
        {
            var resizer = new Resizer();
            try
            {
                if (!resizer.Build(inp, inputWidth, inputHeight, outp, outputWidth, outputHeight, channels))
                    throw LiteRtLmException.Internal("Failed to resize image.");
                resizer.Run();
            }
            finally
            {
                resizer.Free();
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Constants and tables.

    private const float SmallFloat = (float)1 / (1 << 20) / (1 << 20) / (1 << 20) / (1 << 20) / (1 << 20) / (1 << 20);
    private const float MaxUint8AsFloat = 255.0f;
    private const float MaxUint8AsFloatInverted = 3.9215689e-03f; // (1.0f/255.0f)
    private const float FloatEmptyMarker = 3.0e+38F;
    private const int InputCallbackPadding = 3;
    private const int ForceGatherFilterScanlinesAmount = 32;
    private const int MergeRunsPixelThreshold = 16;
    // Port note: extra zeroed floats after every scratch buffer (stbir relies on a few floats of slack; reads past the
    // valid data only ever meet zero coefficients or ignored lanes).
    private const int Slack = 64;

    private static readonly float[] SrgbUcharToLinearFloat =
    [
        0.000000f, 0.000304f, 0.000607f, 0.000911f, 0.001214f, 0.001518f, 0.001821f, 0.002125f, 0.002428f, 0.002732f, 0.003035f,
        0.003347f, 0.003677f, 0.004025f, 0.004391f, 0.004777f, 0.005182f, 0.005605f, 0.006049f, 0.006512f, 0.006995f, 0.007499f,
        0.008023f, 0.008568f, 0.009134f, 0.009721f, 0.010330f, 0.010960f, 0.011612f, 0.012286f, 0.012983f, 0.013702f, 0.014444f,
        0.015209f, 0.015996f, 0.016807f, 0.017642f, 0.018500f, 0.019382f, 0.020289f, 0.021219f, 0.022174f, 0.023153f, 0.024158f,
        0.025187f, 0.026241f, 0.027321f, 0.028426f, 0.029557f, 0.030713f, 0.031896f, 0.033105f, 0.034340f, 0.035601f, 0.036889f,
        0.038204f, 0.039546f, 0.040915f, 0.042311f, 0.043735f, 0.045186f, 0.046665f, 0.048172f, 0.049707f, 0.051269f, 0.052861f,
        0.054480f, 0.056128f, 0.057805f, 0.059511f, 0.061246f, 0.063010f, 0.064803f, 0.066626f, 0.068478f, 0.070360f, 0.072272f,
        0.074214f, 0.076185f, 0.078187f, 0.080220f, 0.082283f, 0.084376f, 0.086500f, 0.088656f, 0.090842f, 0.093059f, 0.095307f,
        0.097587f, 0.099899f, 0.102242f, 0.104616f, 0.107023f, 0.109462f, 0.111932f, 0.114435f, 0.116971f, 0.119538f, 0.122139f,
        0.124772f, 0.127438f, 0.130136f, 0.132868f, 0.135633f, 0.138432f, 0.141263f, 0.144128f, 0.147027f, 0.149960f, 0.152926f,
        0.155926f, 0.158961f, 0.162029f, 0.165132f, 0.168269f, 0.171441f, 0.174647f, 0.177888f, 0.181164f, 0.184475f, 0.187821f,
        0.191202f, 0.194618f, 0.198069f, 0.201556f, 0.205079f, 0.208637f, 0.212231f, 0.215861f, 0.219526f, 0.223228f, 0.226966f,
        0.230740f, 0.234551f, 0.238398f, 0.242281f, 0.246201f, 0.250158f, 0.254152f, 0.258183f, 0.262251f, 0.266356f, 0.270498f,
        0.274677f, 0.278894f, 0.283149f, 0.287441f, 0.291771f, 0.296138f, 0.300544f, 0.304987f, 0.309469f, 0.313989f, 0.318547f,
        0.323143f, 0.327778f, 0.332452f, 0.337164f, 0.341914f, 0.346704f, 0.351533f, 0.356400f, 0.361307f, 0.366253f, 0.371238f,
        0.376262f, 0.381326f, 0.386430f, 0.391573f, 0.396755f, 0.401978f, 0.407240f, 0.412543f, 0.417885f, 0.423268f, 0.428691f,
        0.434154f, 0.439657f, 0.445201f, 0.450786f, 0.456411f, 0.462077f, 0.467784f, 0.473532f, 0.479320f, 0.485150f, 0.491021f,
        0.496933f, 0.502887f, 0.508881f, 0.514918f, 0.520996f, 0.527115f, 0.533276f, 0.539480f, 0.545725f, 0.552011f, 0.558340f,
        0.564712f, 0.571125f, 0.577581f, 0.584078f, 0.590619f, 0.597202f, 0.603827f, 0.610496f, 0.617207f, 0.623960f, 0.630757f,
        0.637597f, 0.644480f, 0.651406f, 0.658375f, 0.665387f, 0.672443f, 0.679543f, 0.686685f, 0.693872f, 0.701102f, 0.708376f,
        0.715694f, 0.723055f, 0.730461f, 0.737911f, 0.745404f, 0.752942f, 0.760525f, 0.768151f, 0.775822f, 0.783538f, 0.791298f,
        0.799103f, 0.806952f, 0.814847f, 0.822786f, 0.830770f, 0.838799f, 0.846873f, 0.854993f, 0.863157f, 0.871367f, 0.879622f,
        0.887923f, 0.896269f, 0.904661f, 0.913099f, 0.921582f, 0.930111f, 0.938686f, 0.947307f, 0.955974f, 0.964686f, 0.973445f,
        0.982251f, 0.991102f, 1.0f
    ];

    // From https://gist.github.com/rygorous/2203834
    private static readonly uint[] Fp32ToSrgb8Tab4 =
    [
        0x0073000d, 0x007a000d, 0x0080000d, 0x0087000d, 0x008d000d, 0x0094000d, 0x009a000d, 0x00a1000d,
        0x00a7001a, 0x00b4001a, 0x00c1001a, 0x00ce001a, 0x00da001a, 0x00e7001a, 0x00f4001a, 0x0101001a,
        0x010e0033, 0x01280033, 0x01410033, 0x015b0033, 0x01750033, 0x018f0033, 0x01a80033, 0x01c20033,
        0x01dc0067, 0x020f0067, 0x02430067, 0x02760067, 0x02aa0067, 0x02dd0067, 0x03110067, 0x03440067,
        0x037800ce, 0x03df00ce, 0x044600ce, 0x04ad00ce, 0x051400ce, 0x057b00c5, 0x05dd00bc, 0x063b00b5,
        0x06970158, 0x07420142, 0x07e30130, 0x087b0120, 0x090b0112, 0x09940106, 0x0a1700fc, 0x0a9500f2,
        0x0b0f01cb, 0x0bf401ae, 0x0ccb0195, 0x0d950180, 0x0e56016e, 0x0f0d015e, 0x0fbc0150, 0x10630143,
        0x11070264, 0x1238023e, 0x1357021d, 0x14660201, 0x156601e9, 0x165a01d3, 0x174401c0, 0x182401af,
        0x18fe0331, 0x1a9602fe, 0x1c1502d2, 0x1d7e02ad, 0x1ed4028d, 0x201a0270, 0x21520256, 0x227d0240,
        0x239f0443, 0x25c003fe, 0x27bf03c4, 0x29a10392, 0x2b6a0367, 0x2d1d0341, 0x2ebe031f, 0x304d0300,
        0x31d105b0, 0x34a80555, 0x37520507, 0x39d504c5, 0x3c37048b, 0x3e7c0458, 0x40a8042a, 0x42bd0401,
        0x44c20798, 0x488e071e, 0x4c1c06b6, 0x4f76065d, 0x52a50610, 0x55ac05cc, 0x5892058f, 0x5b590559,
        0x5e0c0a23, 0x631c0980, 0x67db08f6, 0x6c55087f, 0x70940818, 0x74a007bd, 0x787d076c, 0x7c330723
    ];

    // stbir__compute_weights[5][STBIR_RESIZE_CLASSIFICATIONS][4]: 0=1chan, 1=2chan, 2=3chan, 3=4chan, 4=7chan.
    private static readonly float[,,] ComputeWeights =
    {
        {
            { 1.00000f, 1.00000f, 0.31250f, 1.00000f },
            { 0.56250f, 0.59375f, 0.00000f, 0.96875f },
            { 1.00000f, 0.06250f, 0.00000f, 1.00000f },
            { 0.00000f, 0.09375f, 1.00000f, 1.00000f },
            { 1.00000f, 1.00000f, 1.00000f, 1.00000f },
            { 0.03125f, 0.12500f, 1.00000f, 1.00000f },
            { 0.06250f, 0.12500f, 0.00000f, 1.00000f },
            { 0.00000f, 1.00000f, 0.00000f, 0.03125f },
        }, {
            { 0.00000f, 0.84375f, 0.00000f, 0.03125f },
            { 0.09375f, 0.93750f, 0.00000f, 0.78125f },
            { 0.87500f, 0.21875f, 0.00000f, 0.96875f },
            { 0.09375f, 0.09375f, 1.00000f, 1.00000f },
            { 1.00000f, 1.00000f, 1.00000f, 1.00000f },
            { 0.03125f, 0.12500f, 1.00000f, 1.00000f },
            { 0.06250f, 0.12500f, 0.00000f, 1.00000f },
            { 0.00000f, 1.00000f, 0.00000f, 0.53125f },
        }, {
            { 0.00000f, 0.53125f, 0.00000f, 0.03125f },
            { 0.06250f, 0.96875f, 0.00000f, 0.53125f },
            { 0.87500f, 0.18750f, 0.00000f, 0.93750f },
            { 0.00000f, 0.09375f, 1.00000f, 1.00000f },
            { 1.00000f, 1.00000f, 1.00000f, 1.00000f },
            { 0.03125f, 0.12500f, 1.00000f, 1.00000f },
            { 0.06250f, 0.12500f, 0.00000f, 1.00000f },
            { 0.00000f, 1.00000f, 0.00000f, 0.56250f },
        }, {
            { 0.00000f, 0.50000f, 0.00000f, 0.71875f },
            { 0.06250f, 0.84375f, 0.00000f, 0.87500f },
            { 1.00000f, 0.50000f, 0.50000f, 0.96875f },
            { 1.00000f, 0.09375f, 0.31250f, 0.50000f },
            { 1.00000f, 1.00000f, 1.00000f, 1.00000f },
            { 1.00000f, 0.03125f, 0.03125f, 0.53125f },
            { 0.18750f, 0.12500f, 0.00000f, 1.00000f },
            { 0.00000f, 1.00000f, 0.03125f, 0.18750f },
        }, {
            { 0.00000f, 0.59375f, 0.00000f, 0.96875f },
            { 0.06250f, 0.81250f, 0.06250f, 0.59375f },
            { 0.75000f, 0.43750f, 0.12500f, 0.96875f },
            { 0.87500f, 0.06250f, 0.18750f, 0.43750f },
            { 1.00000f, 1.00000f, 1.00000f, 1.00000f },
            { 0.15625f, 0.12500f, 1.00000f, 1.00000f },
            { 0.06250f, 0.12500f, 0.00000f, 1.00000f },
            { 0.00000f, 1.00000f, 0.03125f, 0.34375f },
        },
    };

    // ---------------------------------------------------------------------------------------------------------------
    // Data structures (stbir__contributors, stbir__scale_info, stbir__sampler, stbir__span).

    private struct Contributors
    {
        public int N0; // First contributing pixel
        public int N1; // Last contributing pixel
    }

    private struct ScaleInfo
    {
        public int InputFullSize;
        public int OutputSubSize;
        public float Scale;
        public float InvScale;
        public float PixelShift; // starting shift in output pixel space (in pixels)
        public bool ScaleIsRational;
        public uint ScaleNumerator, ScaleDenominator;
    }

    private struct Span
    {
        public int N0; // First pixel of decode buffer to write to
        public int N1; // Last pixel of decode that will be written to
        public int PixelOffsetForInput; // Pixel offset into input_scanline
    }

    private sealed class Sampler
    {
        public Contributors* Contributors;
        public float* Coefficients;
        public Contributors* GatherPrescatterContributors;
        public float* GatherPrescatterCoefficients;
        public ScaleInfo ScaleInfo;
        public int CoefficientWidth;
        public int FilterPixelWidth;
        public int FilterPixelMargin;
        public int NumContributors;
        public int ContributorsSize; // in elements (stbir: bytes)
        public int CoefficientsSize; // in floats (stbir: bytes)
        public int Lowest, Highest, Widest; // stbir__filter_extent_info
        public int IsGather; // 0 = scatter, 1 = gather with scale >= 1, 2 = gather with scale < 1
        public int GatherPrescatterNumContributors;
        public int GatherPrescatterCoefficientWidth;
        public int GatherPrescatterContributorsSize;
        public int GatherPrescatterCoefficientsSize;

        public Sampler Clone() => (Sampler)MemberwiseClone();
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Filter (stbir__filter_catmullrom / stbir__support_two).

    // Port note: the kernel and support callbacks are fixed to STBIR_FILTER_CATMULLROM (support 2 on both axes).
    private const float Support = 2.0f;

    private static float FilterCatmullRom(float x)
    {
        if (x < 0.0f) x = -x;
        if (x < 1.0f)
            return 1.0f - x * x * (2.5f - 1.5f * x);
        else if (x < 2.0f)
            return 2.0f - x * (4.0f + x * (0.5f * x - 2.5f));
        return 0.0f;
    }

    // This is the maximum number of input samples that can affect an output sample with the given filter from the
    // output pixel's perspective.
    private static int GetFilterPixelWidth(float scale)
    {
        if (scale >= (1.0f - SmallFloat)) // upscale
            return (int)MathF.Ceiling(Support * 2.0f);
        else
            return (int)MathF.Ceiling(Support * 2.0f / scale);
    }

    // this is how many coefficents per run of the filter (which is different from the filter_pixel_width depending on
    // if we are scattering or gathering)
    private static int GetCoefficientWidth(Sampler samp, int isGather)
    {
        float scale = samp.ScaleInfo.Scale;
        return isGather switch
        {
            1 => (int)MathF.Ceiling(Support * 2.0f),
            2 => (int)MathF.Ceiling(Support * 2.0f / scale),
            _ => (int)MathF.Ceiling(Support * 2.0f),
        };
    }

    private static int GetContributors(Sampler samp, int isGather) =>
        isGather != 0 ? samp.ScaleInfo.OutputSubSize : samp.ScaleInfo.InputFullSize + samp.FilterPixelMargin * 2;

    // stbir__edge_clamp_full / stbir__edge_wrap for STBIR_EDGE_CLAMP.
    private static int EdgeClamp(int n, int max)
    {
        if (n < 0) return 0;
        if (n >= max) return max - 1;
        return n;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Coefficient generation.

    private static void CalculateInPixelRange(out int firstPixel, out int lastPixel, float outPixelCenter,
        float outFilterRadius, float invScale, float outShift)
    {
        float outPixelInfluenceLowerbound = outPixelCenter - outFilterRadius;
        float outPixelInfluenceUpperbound = outPixelCenter + outFilterRadius;

        float inPixelInfluenceLowerbound = (outPixelInfluenceLowerbound + outShift) * invScale;
        float inPixelInfluenceUpperbound = (outPixelInfluenceUpperbound + outShift) * invScale;

        int first = (int)MathF.Floor(inPixelInfluenceLowerbound + 0.5f);
        int last = (int)MathF.Floor(inPixelInfluenceUpperbound - 0.5f);
        if (last < first) last = first; // point sample mode can span a value *right* at 0.5, and cause these to cross

        firstPixel = first;
        lastPixel = last;
    }

    private static void CalculateCoefficientsForGatherUpsample(float outFilterRadius, ref ScaleInfo scaleInfo,
        int numContributors, Contributors* contributors, float* coefficientGroup, int coefficientWidth)
    {
        float invScale = scaleInfo.InvScale;
        float outShift = scaleInfo.PixelShift;
        int numerator = (int)scaleInfo.ScaleNumerator;
        bool polyphase = scaleInfo.ScaleIsRational && numerator < numContributors;

        // Looping through out pixels
        int end = numContributors;
        if (polyphase) end = numerator;
        for (int n = 0; n < end; n++)
        {
            float outPixelCenter = (float)n + 0.5f;
            float inCenterOfOut = (outPixelCenter + outShift) * invScale;

            CalculateInPixelRange(out int inFirstPixel, out int inLastPixel, outPixelCenter, outFilterRadius,
                invScale, outShift);

            // make sure we never generate a range larger than our precalculated coeff width
            if ((inLastPixel - inFirstPixel + 1) > coefficientWidth)
                inLastPixel = inFirstPixel + coefficientWidth - 1;

            int lastNonZero = -1;
            for (int i = 0; i <= inLastPixel - inFirstPixel; i++)
            {
                float inPixelCenter = (float)(i + inFirstPixel) + 0.5f;
                float coeff = FilterCatmullRom(inCenterOfOut - inPixelCenter);

                // kill denormals
                if ((coeff < SmallFloat) && (coeff > -SmallFloat))
                {
                    if (i == 0) // if we're at the front, just eat zero contributors
                    {
                        ++inFirstPixel;
                        i--;
                        continue;
                    }
                    coeff = 0; // make sure is fully zero (should keep denormals away)
                }
                else
                {
                    lastNonZero = i;
                }

                coefficientGroup[i] = coeff;
            }

            inLastPixel = lastNonZero + inFirstPixel; // kills trailing zeros
            contributors->N0 = inFirstPixel;
            contributors->N1 = inLastPixel;

            ++contributors;
            coefficientGroup += coefficientWidth;
        }
    }

    private static void InsertCoeff(Contributors* contribs, float* coeffs, int newPixel, float newCoeff, int maxWidth)
    {
        if (newPixel <= contribs->N1) // before the end
        {
            if (newPixel < contribs->N0) // before the front?
            {
                if ((contribs->N1 - newPixel + 1) <= maxWidth)
                {
                    // Port note: copied verbatim from stbir (the loops look inverted upstream); this branch is not
                    // reached with CLAMP edges, where every inserted pixel lies at or after the contributor's start.
                    int j, o = contribs->N0 - newPixel;
                    for (j = contribs->N1 - contribs->N0; j <= 0; j--)
                        coeffs[j + o] = coeffs[j];
                    for (j = 1; j < o; j--)
                        coeffs[j] = coeffs[0];
                    coeffs[0] = newCoeff;
                    contribs->N0 = newPixel;
                }
            }
            else
            {
                coeffs[newPixel - contribs->N0] += newCoeff;
            }
        }
        else
        {
            if ((newPixel - contribs->N0 + 1) <= maxWidth)
            {
                int e = newPixel - contribs->N0;
                for (int j = (contribs->N1 - contribs->N0) + 1; j < e; j++) // clear in-betweens coeffs if there are any
                    coeffs[j] = 0;

                coeffs[e] = newCoeff;
                contribs->N1 = newPixel;
            }
        }
    }

    private static void CalculateOutPixelRange(out int firstPixel, out int lastPixel, float inPixelCenter,
        float inPixelsRadius, float scale, float outShift, int outSize)
    {
        float inPixelInfluenceLowerbound = inPixelCenter - inPixelsRadius;
        float inPixelInfluenceUpperbound = inPixelCenter + inPixelsRadius;
        float outPixelInfluenceLowerbound = inPixelInfluenceLowerbound * scale - outShift;
        float outPixelInfluenceUpperbound = inPixelInfluenceUpperbound * scale - outShift;
        int outFirstPixel = (int)MathF.Floor(outPixelInfluenceLowerbound + 0.5f);
        int outLastPixel = (int)MathF.Floor(outPixelInfluenceUpperbound - 0.5f);

        if (outFirstPixel < 0)
            outFirstPixel = 0;
        if (outLastPixel >= outSize)
            outLastPixel = outSize - 1;
        firstPixel = outFirstPixel;
        lastPixel = outLastPixel;
    }

    private static void CalculateCoefficientsForGatherDownsample(int start, int end, float inPixelsRadius,
        ref ScaleInfo scaleInfo, int coefficientWidth, Contributors* contributors, float* coefficientGroup)
    {
        int firstOutInited = -1;
        float scale = scaleInfo.Scale;
        float outShift = scaleInfo.PixelShift;
        int outSize = scaleInfo.OutputSubSize;
        int numerator = (int)scaleInfo.ScaleNumerator;
        bool polyphase = scaleInfo.ScaleIsRational && numerator < outSize;

        // Loop through the input pixels
        for (int inPixel = start; inPixel < end; inPixel++)
        {
            float inPixelCenter = (float)inPixel + 0.5f;
            float outCenterOfIn = inPixelCenter * scale - outShift;

            CalculateOutPixelRange(out int outFirstPixel, out int outLastPixel, inPixelCenter, inPixelsRadius, scale,
                outShift, outSize);

            if (outFirstPixel > outLastPixel)
                continue;

            // clamp or exit if we are using polyphase filtering, and the limit is up
            if (polyphase)
            {
                // when polyphase, you only have to do coeffs up to the numerator count
                if (outFirstPixel == numerator)
                    break;

                // don't do any extra work, clamp last pixel at numerator too
                if (outLastPixel >= numerator)
                    outLastPixel = numerator - 1;
            }

            for (int i = 0; i <= outLastPixel - outFirstPixel; i++)
            {
                float outPixelCenter = (float)(i + outFirstPixel) + 0.5f;
                float x = outPixelCenter - outCenterOfIn;
                float coeff = FilterCatmullRom(x) * scale;

                // kill the coeff if it's too small (avoid denormals)
                if ((coeff < SmallFloat) && (coeff > -SmallFloat))
                    coeff = 0.0f;

                int outp = i + outFirstPixel;
                float* coeffs = coefficientGroup + outp * coefficientWidth;
                Contributors* contribs = contributors + outp;

                // is this the first time this output pixel has been seen?  Init it.
                if (outp > firstOutInited)
                {
                    firstOutInited = outp;
                    contribs->N0 = inPixel;
                    contribs->N1 = inPixel;
                    coeffs[0] = coeff;
                }
                else
                {
                    // insert on end (always in order)
                    if (coeffs[0] == 0.0f) // if the first coefficent is zero, then zap it for this coeffs
                        contribs->N0 = inPixel;
                    contribs->N1 = inPixel;
                    coeffs[inPixel - contribs->N0] = coeff;
                }
            }
        }
    }

    private static void CleanupGatheredCoefficients(Sampler filterInfo, ref ScaleInfo scaleInfo, int numContributors,
        Contributors* contributors, float* coefficientGroup, int coefficientWidth)
    {
        int inputSize = scaleInfo.InputFullSize;
        int inputLastN1 = inputSize - 1;
        int lowest = 0x7fffffff;
        int highest = -0x7fffffff;
        int widest = -1;
        int numerator = (int)scaleInfo.ScaleNumerator;
        int denominator = (int)scaleInfo.ScaleDenominator;
        bool polyphase = scaleInfo.ScaleIsRational && numerator < numContributors;

        // weight all the coeffs for each sample
        float* coeffs = coefficientGroup;
        Contributors* contribs = contributors;
        int end = numContributors;
        if (polyphase) end = numerator;
        for (int n = 0; n < end; n++)
        {
            // STBIR_RENORM_TYPE is double (STBIR_RENORMALIZE_IN_FLOAT is not defined).
            double totalFilter = 0;

            // add all contribs
            int e = contribs->N1 - contribs->N0;
            for (int i = 0; i <= e; i++)
                totalFilter += (double)coeffs[i];

            // rescale
            if ((totalFilter < SmallFloat) && (totalFilter > -SmallFloat))
            {
                // all coeffs are extremely small, just zero it
                contribs->N1 = contribs->N0;
                coeffs[0] = 0.0f;
            }
            else
            {
                // if the total isn't 1.0, rescale everything
                if ((totalFilter < (1.0f - SmallFloat)) || (totalFilter > (1.0f + SmallFloat)))
                {
                    double filterScale = 1.0 / totalFilter;

                    // scale them all
                    for (int i = 0; i <= e; i++)
                        coeffs[i] = (float)(coeffs[i] * filterScale);
                }
            }
            ++contribs;
            coeffs += coefficientWidth;
        }

        // if we have a rational for the scale, we can exploit the polyphaseness to not calculate most of the
        // coefficients, so we copy them here
        if (polyphase)
        {
            Contributors* prevContribs = contributors;
            Contributors* curContribs = contributors + numerator;

            for (int n = numerator; n < numContributors; n++)
            {
                curContribs->N0 = prevContribs->N0 + denominator;
                curContribs->N1 = prevContribs->N1 + denominator;
                ++curContribs;
                ++prevContribs;
            }
            // stbir_overlapping_memcpy: a forward copy (the destination is after the source).
            OverlappingCopy(coefficientGroup + numerator * coefficientWidth, coefficientGroup,
                (numContributors - numerator) * coefficientWidth);
        }

        coeffs = coefficientGroup;
        contribs = contributors;

        for (int n = 0; n < numContributors; n++)
        {
            // for clamp and reflect, calculate the true inbounds position (based on edge type) and just add that to
            // the existing weight

            // right hand side first
            if (contribs->N1 > inputLastN1)
            {
                int start = contribs->N0;
                int endi = contribs->N1;
                contribs->N1 = inputLastN1;
                for (int i = inputSize; i <= endi; i++)
                    InsertCoeff(contribs, coeffs, EdgeClamp(i, inputSize), coeffs[i - start], coefficientWidth);
            }

            // now check left hand edge
            if (contribs->N0 < 0)
            {
                float* c = coeffs - (contribs->N0 + 1);

                // reinsert the coeffs with it reflected or clamped (insert accumulates, if the coeffs exist)
                for (int i = -1; i > contribs->N0; i--)
                    InsertCoeff(contribs, coeffs, EdgeClamp(i, inputSize), *c--, coefficientWidth);
                int saveN0 = contribs->N0;
                float saveN0Coeff = c[0]; // save it, since we didn't do the final one (i==n0), because there might be too many coeffs to hold (before we resize)!

                // now slide all the coeffs down (since we have accumulated them in the positive contribs) and reset
                // the first contrib
                contribs->N0 = 0;
                for (int i = 0; i <= contribs->N1; i++)
                    coeffs[i] = coeffs[i - saveN0];

                // now that we have shrunk down the contribs, we insert the first one safely
                InsertCoeff(contribs, coeffs, EdgeClamp(saveN0, inputSize), saveN0Coeff, coefficientWidth);
            }

            if (contribs->N0 <= contribs->N1)
            {
                int diff = contribs->N1 - contribs->N0 + 1;
                while (diff != 0 && (coeffs[diff - 1] == 0.0f))
                    --diff;

                contribs->N1 = contribs->N0 + diff - 1;

                if (contribs->N0 <= contribs->N1)
                {
                    if (contribs->N0 < lowest)
                        lowest = contribs->N0;
                    if (contribs->N1 > highest)
                        highest = contribs->N1;
                    if (diff > widest)
                        widest = diff;
                }

                // re-zero out unused coefficients (if any)
                for (int i = diff; i < coefficientWidth; i++)
                    coeffs[i] = 0.0f;
            }

            ++contribs;
            coeffs += coefficientWidth;
        }
        filterInfo.Lowest = lowest;
        filterInfo.Highest = highest;
        filterInfo.Widest = widest;
    }

    private static void OverlappingCopy(float* dest, float* src, int count)
    {
        // Port note: stbir_overlapping_memcpy copies forward in blocks; with dest > src that is element order.
        for (int i = 0; i < count; i++)
            dest[i] = src[i];
    }

    private static int PackCoefficients(int numContributors, Contributors* contributors, float* coefficents,
        int coefficientWidth, int widest, int row0, int row1)
    {
        int rowEnd = row1 + 1;
        _ = row0; // only used in an assert

        if (coefficientWidth != widest)
        {
            // Port note: the STBIR_MOVE_n unrolled copies move `widest` floats per contributor from stride
            // coefficient_width to stride widest, front to back.
            float* pc = coefficents;
            float* coeffs = coefficents;
            float* pcEnd = coefficents + numContributors * widest;
            do
            {
                for (int i = 0; i < widest; i++)
                    pc[i] = coeffs[i];
                pc += widest;
                coeffs += coefficientWidth;
            } while (pc < pcEnd);
        }

        // some horizontal routines read one float off the end (which is then masked off), so put in a sentinal so we
        // don't read an snan or denormal
        coefficents[widest * numContributors] = 8888.0f;

        // the minimum we might read for unrolled filters widths is 12. So, we need to make sure we never read outside
        // the decode buffer, by possibly moving the sample area back into the scanline, and putting zeros weights
        // first. we start on the right edge and check until we're well past the possible clip area (2*widest).
        {
            Contributors* contribs = contributors + numContributors - 1;
            float* coeffs = coefficents + widest * (numContributors - 1);

            // go until no chance of clipping (this is usually less than 8 lops)
            while ((contribs >= contributors) && ((contribs->N0 + widest * 2) >= rowEnd))
            {
                // might we clip??
                if ((contribs->N0 + widest) > rowEnd)
                {
                    int stopRange = widest;

                    // if range is larger than 12, it will be handled by generic loops that can terminate on the exact
                    // length of this contrib n1, instead of a fixed widest amount - so calculate this
                    if (widest > 12)
                    {
                        // how far will be read in the n_coeff loop (which depends on the widest count mod4);
                        int mod = widest & 3;
                        stopRange = (((contribs->N1 - contribs->N0 + 1) - mod + 3) & ~3) + mod;

                        // the n_coeff loops do a minimum amount of coeffs, so factor that in!
                        if (stopRange < (8 + mod)) stopRange = 8 + mod;
                    }

                    // now see if we still clip with the refined range
                    if ((contribs->N0 + stopRange) > rowEnd)
                    {
                        int newN0 = rowEnd - stopRange;
                        int num = contribs->N1 - contribs->N0 + 1;
                        int backup = contribs->N0 - newN0;
                        float* fromCo = coeffs + num - 1;
                        float* toCo = fromCo + backup;

                        // move the coeffs over
                        while (num != 0)
                        {
                            *toCo-- = *fromCo--;
                            --num;
                        }
                        // zero new positions
                        while (toCo >= coeffs)
                            *toCo-- = 0;
                        // set new start point
                        contribs->N0 = newN0;
                    }
                }
                --contribs;
                coeffs -= widest;
            }
        }

        return widest;
    }

    private static void CalculateFilters(Sampler samp, Sampler? otherAxisForPivot)
    {
        float scale = samp.ScaleInfo.Scale;
        float invScale = samp.ScaleInfo.InvScale;
        int inputFullSize = samp.ScaleInfo.InputFullSize;
        int gatherNumContributors = samp.NumContributors;
        Contributors* gatherContributors = samp.Contributors;
        float* gatherCoeffs = samp.Coefficients;
        int gatherCoefficientWidth = samp.CoefficientWidth;

        switch (samp.IsGather)
        {
            case 1: // gather upsample
            {
                float outPixelsRadius = Support * scale;

                CalculateCoefficientsForGatherUpsample(outPixelsRadius, ref samp.ScaleInfo, gatherNumContributors,
                    gatherContributors, gatherCoeffs, gatherCoefficientWidth);

                CleanupGatheredCoefficients(samp, ref samp.ScaleInfo, gatherNumContributors, gatherContributors,
                    gatherCoeffs, gatherCoefficientWidth);
                break;
            }

            default: // 0: scatter downsample (only on vertical), 2: gather downsample
            {
                int filterPixelMargin = samp.FilterPixelMargin;
                bool jumpRightToPivot = false;

                // if this is a scatter, we do a downsample gather to get the coeffs, and then pivot after
                if (samp.IsGather == 0)
                {
                    // check if we are using the same gather downsample on the horizontal as this vertical, if so,
                    // then we don't have to generate them, we can just pivot from the horizontal.
                    if (otherAxisForPivot != null)
                    {
                        gatherContributors = otherAxisForPivot.Contributors;
                        gatherCoeffs = otherAxisForPivot.Coefficients;
                        gatherCoefficientWidth = otherAxisForPivot.CoefficientWidth;
                        gatherNumContributors = otherAxisForPivot.NumContributors;
                        samp.Lowest = otherAxisForPivot.Lowest;
                        samp.Highest = otherAxisForPivot.Highest;
                        samp.Widest = otherAxisForPivot.Widest;
                        jumpRightToPivot = true;
                    }
                    else
                    {
                        gatherContributors = samp.GatherPrescatterContributors;
                        gatherCoeffs = samp.GatherPrescatterCoefficients;
                        gatherCoefficientWidth = samp.GatherPrescatterCoefficientWidth;
                        gatherNumContributors = samp.GatherPrescatterNumContributors;
                    }
                }

                if (!jumpRightToPivot)
                {
                    float inPixelsRadius = Support * invScale;
                    int inputEnd = inputFullSize + filterPixelMargin;
                    CalculateCoefficientsForGatherDownsample(-filterPixelMargin, inputEnd, inPixelsRadius,
                        ref samp.ScaleInfo, gatherCoefficientWidth, gatherContributors, gatherCoeffs);

                    CleanupGatheredCoefficients(samp, ref samp.ScaleInfo, gatherNumContributors, gatherContributors,
                        gatherCoeffs, gatherCoefficientWidth);
                }

                if (samp.IsGather == 0)
                {
                    // if this is a scatter (vertical only), then we need to pivot the coeffs
                    int highestSet = (-filterPixelMargin) - 1;
                    for (int n = 0; n < gatherNumContributors; n++)
                    {
                        int gn0 = gatherContributors->N0, gn1 = gatherContributors->N1;
                        int scatterCoefficientWidth = samp.CoefficientWidth;
                        float* scatterCoeffs = samp.Coefficients + (gn0 + filterPixelMargin) * scatterCoefficientWidth;
                        float* gCoeffs = gatherCoeffs;
                        Contributors* scatterContributors = samp.Contributors + (gn0 + filterPixelMargin);

                        for (int k = gn0; k <= gn1; k++)
                        {
                            float gc = *gCoeffs++;

                            // skip zero and denormals - must skip zeros to avoid adding coeffs beyond
                            // scatter_coefficient_width (which happens when pivoting from horizontal, which might have
                            // dummy zeros)
                            if ((gc >= SmallFloat) || (gc <= -SmallFloat))
                            {
                                if ((k > highestSet) || (scatterContributors->N0 > scatterContributors->N1))
                                {
                                    // if we are skipping over several contributors, we need to clear the skipped ones
                                    Contributors* clearContributors = samp.Contributors + (highestSet + filterPixelMargin + 1);
                                    while (clearContributors < scatterContributors)
                                    {
                                        clearContributors->N0 = 0;
                                        clearContributors->N1 = -1;
                                        ++clearContributors;
                                    }
                                    scatterContributors->N0 = n;
                                    scatterContributors->N1 = n;
                                    scatterCoeffs[0] = gc;
                                    highestSet = k;
                                }
                                else
                                {
                                    InsertCoeff(scatterContributors, scatterCoeffs, n, gc, scatterCoefficientWidth);
                                }
                            }
                            ++scatterContributors;
                            scatterCoeffs += scatterCoefficientWidth;
                        }

                        ++gatherContributors;
                        gatherCoeffs += gatherCoefficientWidth;
                    }

                    // now clear any unset contribs
                    {
                        Contributors* clearContributors = samp.Contributors + (highestSet + filterPixelMargin + 1);
                        Contributors* endContributors = samp.Contributors + samp.NumContributors;
                        while (clearContributors < endContributors)
                        {
                            clearContributors->N0 = 0;
                            clearContributors->N1 = -1;
                            ++clearContributors;
                        }
                    }
                }
                break;
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Sampler setup (stbir__set_sampler, stbir__get_conservative_extents, stbir__get_extents).

    private static void SetSampler(Sampler samp, ref ScaleInfo scaleInfo, bool alwaysGather)
    {
        samp.ScaleInfo = scaleInfo;
        samp.FilterPixelWidth = GetFilterPixelWidth(scaleInfo.Scale);
        // Gather is always better, but in extreme downsamples, you have to most or all of the data in memory. For
        // horizontal, we always have all the pixels, so we always use gather here (always_gather==1). For vertical, we
        // use gather if scaling up (which means we will have samp->filter_pixel_width scanlines in memory at once).
        samp.IsGather = 0;
        if (scaleInfo.Scale >= (1.0f - SmallFloat))
            samp.IsGather = 1;
        else if (alwaysGather || (samp.FilterPixelWidth <= ForceGatherFilterScanlinesAmount))
            samp.IsGather = 2;

        // pre calculate stuff based on the above
        samp.CoefficientWidth = GetCoefficientWidth(samp, samp.IsGather);

        // This is how much to expand buffers to account for filters seeking outside the image boundaries.
        samp.FilterPixelMargin = samp.FilterPixelWidth / 2;

        samp.NumContributors = GetContributors(samp, samp.IsGather);

        samp.ContributorsSize = samp.NumContributors;
        samp.CoefficientsSize = samp.NumContributors * samp.CoefficientWidth + InputCallbackPadding; // extra is padding

        samp.GatherPrescatterContributors = null;
        samp.GatherPrescatterCoefficients = null;
        if (samp.IsGather == 0)
        {
            samp.GatherPrescatterCoefficientWidth = samp.FilterPixelWidth;
            samp.GatherPrescatterNumContributors = GetContributors(samp, 2);
            samp.GatherPrescatterContributorsSize = samp.GatherPrescatterNumContributors;
            samp.GatherPrescatterCoefficientsSize = samp.GatherPrescatterNumContributors * samp.GatherPrescatterCoefficientWidth;
        }
    }

    private static Contributors GetConservativeExtents(Sampler samp)
    {
        Contributors range;
        float scale = samp.ScaleInfo.Scale;
        float outShift = samp.ScaleInfo.PixelShift;
        int inputFullSize = samp.ScaleInfo.InputFullSize;
        float invScale = samp.ScaleInfo.InvScale;

        if (samp.IsGather == 1)
        {
            float outFilterRadius = Support * scale;

            CalculateInPixelRange(out int inFirstPixel, out _, 0.5f, outFilterRadius, invScale, outShift);
            range.N0 = inFirstPixel;
            CalculateInPixelRange(out _, out int inLastPixel, ((float)(samp.ScaleInfo.OutputSubSize - 1)) + 0.5f,
                outFilterRadius, invScale, outShift);
            range.N1 = inLastPixel;
        }
        else // downsample gather, refine
        {
            float inPixelsRadius = Support * invScale;
            int filterPixelMargin = samp.FilterPixelMargin;
            int outputSubSize = samp.ScaleInfo.OutputSubSize;

            // get a conservative area of the input range
            CalculateInPixelRange(out int inFirstPixel, out _, 0, 0, invScale, outShift);
            range.N0 = inFirstPixel;
            CalculateInPixelRange(out _, out int inLastPixel, (float)outputSubSize, 0, invScale, outShift);
            range.N1 = inLastPixel;

            // now go through the margin to the start of area to find bottom
            int n = range.N0 + 1;
            int inputEnd = -filterPixelMargin;
            while (n >= inputEnd)
            {
                CalculateOutPixelRange(out int outFirstPixel, out int outLastPixel, ((float)n) + 0.5f, inPixelsRadius,
                    scale, outShift, outputSubSize);
                if (outFirstPixel > outLastPixel)
                    break;

                if ((outFirstPixel < outputSubSize) || (outLastPixel >= 0))
                    range.N0 = n;
                --n;
            }

            // now go through the end of the area through the margin to find top
            n = range.N1 - 1;
            inputEnd = n + 1 + filterPixelMargin;
            while (n <= inputEnd)
            {
                CalculateOutPixelRange(out int outFirstPixel, out int outLastPixel, ((float)n) + 0.5f, inPixelsRadius,
                    scale, outShift, outputSubSize);
                if (outFirstPixel > outLastPixel)
                    break;
                if ((outFirstPixel < outputSubSize) || (outLastPixel >= 0))
                    range.N1 = n;
                ++n;
            }
        }

        // for non-edge-wrap modes, we never read over the edge, so clamp
        if (range.N0 < 0)
            range.N0 = 0;
        if (range.N1 >= inputFullSize)
            range.N1 = inputFullSize - 1;
        return range;
    }

    // get information on the extents of a sampler
    private static void GetExtents(Sampler samp, Span* spans, int* edgeSizes)
    {
        int minN = 0x7fffffff, maxN = -0x7fffffff;
        int minLeft = 0x7fffffff, maxLeft = -0x7fffffff;
        int minRight = 0x7fffffff, maxRight = -0x7fffffff;
        Contributors* contributors = samp.Contributors;
        int outputSubSize = samp.ScaleInfo.OutputSubSize;
        int inputFullSize = samp.ScaleInfo.InputFullSize;
        int filterPixelMargin = samp.FilterPixelMargin;

        int stop = outputSubSize;
        for (int j = 0; j < stop; j++)
        {
            if (contributors[j].N0 < minN)
            {
                minN = contributors[j].N0;
                stop = j + filterPixelMargin; // if we find a new min, only scan another filter width
                if (stop > outputSubSize) stop = outputSubSize;
            }
        }

        stop = 0;
        for (int j = outputSubSize - 1; j >= stop; j--)
        {
            if (contributors[j].N1 > maxN)
            {
                maxN = contributors[j].N1;
                stop = j - filterPixelMargin; // if we find a new max, only scan another filter width
                if (stop < 0) stop = 0;
            }
        }

        // now calculate how much into the margins we really read
        int leftMargin = 0;
        if (minN < 0)
        {
            leftMargin = -minN;
            minN = 0;
        }

        int rightMargin = 0;
        if (maxN >= inputFullSize)
        {
            rightMargin = maxN - inputFullSize + 1;
            maxN = inputFullSize - 1;
        }

        // index 1 is margin pixel extents (how many pixels we hang over the edge)
        edgeSizes[0] = leftMargin;
        edgeSizes[1] = rightMargin;

        // index 2 is pixels read from the input
        spans[0].N0 = minN;
        spans[0].N1 = maxN;
        spans[0].PixelOffsetForInput = minN;

        // default to no other input range
        spans[1].N0 = 0;
        spans[1].N1 = -1;
        spans[1].PixelOffsetForInput = 0;

        // convert margin pixels to the pixels within the input (min and max)
        for (int j = -leftMargin; j < 0; j++)
        {
            int p = EdgeClamp(j, inputFullSize);
            if (p < minLeft) minLeft = p;
            if (p > maxLeft) maxLeft = p;
        }

        for (int j = inputFullSize; j < (inputFullSize + rightMargin); j++)
        {
            int p = EdgeClamp(j, inputFullSize);
            if (p < minRight) minRight = p;
            if (p > maxRight) maxRight = p;
        }

        // merge the left margin pixel region if it connects within 4 pixels of main pixel region
        if (minLeft != 0x7fffffff)
        {
            if (((minLeft <= minN) && ((maxLeft + MergeRunsPixelThreshold) >= minN)) ||
                ((minN <= minLeft) && ((maxN + MergeRunsPixelThreshold) >= maxLeft)))
            {
                spans[0].N0 = minN = Math.Min(minN, minLeft);
                spans[0].N1 = maxN = Math.Max(maxN, maxLeft);
                spans[0].PixelOffsetForInput = minN;
                leftMargin = 0;
            }
        }

        // merge the right margin pixel region if it connects within 4 pixels of main pixel region
        if (minRight != 0x7fffffff)
        {
            if (((minRight <= minN) && ((maxRight + MergeRunsPixelThreshold) >= minN)) ||
                ((minN <= minRight) && ((maxN + MergeRunsPixelThreshold) >= maxRight)))
            {
                spans[0].N0 = minN = Math.Min(minN, minRight);
                spans[0].N1 = maxN = Math.Max(maxN, maxRight);
                spans[0].PixelOffsetForInput = minN;
                rightMargin = 0;
            }
        }

        // you get two ranges when you have the WRAP edge mode and you are doing just the a piece of the resize so you
        // need to get a second run of pixels from the opposite side of the scanline (which you wouldn't need except
        // for WRAP)

        // if we can't merge the min_left range, add it as a second range
        if ((leftMargin != 0) && (minLeft != 0x7fffffff))
        {
            Span* newspan = spans + 1;
            if (minLeft < spans[0].N0)
            {
                spans[1].PixelOffsetForInput = spans[0].N0;
                spans[1].N0 = spans[0].N0;
                spans[1].N1 = spans[0].N1;
                --newspan;
            }
            newspan->PixelOffsetForInput = minLeft;
            newspan->N0 = -leftMargin;
            newspan->N1 = (maxLeft - minLeft) - leftMargin;
            edgeSizes[0] = 0; // don't need to copy the left margin, since we are directly decoding into the margin
        }
        // if we can't merge the min_left range, add it as a second range
        else if ((rightMargin != 0) && (minRight != 0x7fffffff))
        {
            Span* newspan = spans + 1;
            if (minRight < spans[0].N0)
            {
                spans[1].PixelOffsetForInput = spans[0].N0;
                spans[1].N0 = spans[0].N0;
                spans[1].N1 = spans[0].N1;
                --newspan;
            }
            newspan->PixelOffsetForInput = minRight;
            newspan->N0 = spans[1].N1 + 1;
            newspan->N1 = spans[1].N1 + 1 + (maxRight - minRight);
            edgeSizes[1] = 0; // don't need to copy the right margin, since we are directly decoding into the margin
        }

        // sort the spans into write output order
        if ((spans[1].N1 > spans[1].N0) && (spans[0].N0 > spans[1].N0))
        {
            Span tspan = spans[0];
            spans[0] = spans[1];
            spans[1] = tspan;
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Scale and rational helpers (stbir__double_to_rational, stbir__calculate_region_transform).

    // converts a double to a rational that has less than one float bit of error (returns 0 if unable to do so)
    private static bool DoubleToRational(double f, uint limit, out uint numer, out uint denom, bool limitDenom)
    {
        double err;
        ulong top, bot;
        ulong numerLast = 0;
        ulong denomLast = 1;
        ulong numerEstimate = 1;
        ulong denomEstimate = 0;

        // scale to past float error range
        top = (ulong)(f * (double)(1 << 25));
        bot = 1 << 25;

        // keep refining, but usually stops in a few loops - usually 5 for bad cases
        for (;;)
        {
            ulong est, temp;

            // hit limit, break out and do best full range estimate
            if ((limitDenom ? denomEstimate : numerEstimate) >= limit)
                break;

            // is the current error less than 1 bit of a float? if so, we're done
            if (denomEstimate != 0)
            {
                err = ((double)numerEstimate / (double)denomEstimate) - f;
                if (err < 0.0) err = -err;
                if (err < (1.0 / (double)(1 << 24)))
                {
                    // yup, found it
                    numer = (uint)numerEstimate;
                    denom = (uint)denomEstimate;
                    return true;
                }
            }

            // no more refinement bits left? break out and do full range estimate
            if (bot == 0)
                break;

            // gcd the estimate bits
            est = top / bot;
            temp = top % bot;
            top = bot;
            bot = temp;

            // move remainders
            temp = est * denomEstimate + denomLast;
            denomLast = denomEstimate;
            denomEstimate = temp;

            // move remainders
            temp = est * numerEstimate + numerLast;
            numerLast = numerEstimate;
            numerEstimate = temp;
        }

        // we didn't fine anything good enough for float, use a full range estimate
        if (limitDenom)
        {
            numerEstimate = (ulong)(f * (double)limit + 0.5);
            denomEstimate = limit;
        }
        else
        {
            numerEstimate = limit;
            denomEstimate = (ulong)(((double)limit / f) + 0.5);
        }

        numer = (uint)numerEstimate;
        denom = (uint)denomEstimate;

        err = (denomEstimate != 0) ? (((double)(uint)numerEstimate / (double)(uint)denomEstimate) - f) : 1.0;
        if (err < 0.0) err = -err;
        return err < (1.0 / (double)(1 << 24));
    }

    // Port note: stbir__calculate_region_transform for the full-image case (output sub-rect = whole output, input
    // s0 = 0, s1 = 1), where clipping is a no-op and the pixel shift is zero.
    private static bool CalculateRegionTransform(ref ScaleInfo scaleInfo, int outputFullRange, int inputFullRange)
    {
        double inputS0 = 0, inputS1 = 1;
        double inputS = inputS1 - inputS0;
        int outputSubRange = outputFullRange;

        // null area
        if ((outputFullRange == 0) || (inputFullRange == 0) || (outputSubRange == 0) || (inputS <= SmallFloat))
            return false;

        double outputRange = (double)outputFullRange;
        double inputRange = (double)inputFullRange;

        double outputS = ((double)outputSubRange) / outputRange;

        // figure out the scaling to use
        double ratio = outputS / inputS;

        // save scale before clipping
        double scale = (outputRange / inputRange) * ratio;
        scaleInfo.Scale = (float)scale;
        scaleInfo.InvScale = (float)(1.0 / scale);

        // calculate and store the starting source offsets in output pixel space
        scaleInfo.PixelShift = (float)(inputS0 * ratio * outputRange);

        scaleInfo.ScaleIsRational = DoubleToRational(scale, (uint)((scale <= 1.0) ? outputFullRange : inputFullRange),
            out scaleInfo.ScaleNumerator, out scaleInfo.ScaleDenominator, scale >= 1.0);

        scaleInfo.InputFullSize = inputFullRange;
        scaleInfo.OutputSubSize = outputSubRange;

        return true;
    }

    // Figure out whether to scale along the horizontal or vertical first (stbir__should_do_vertical_first).
    private static bool ShouldDoVerticalFirst(int weightsIndex, int horizontalFilterPixelWidth, float horizontalScale,
        int horizontalOutputSize, int verticalFilterPixelWidth, float verticalScale, int verticalOutputSize,
        int isGather)
    {
        int vClassification;

        // categorize the resize into buckets
        if ((verticalOutputSize <= 4) || (horizontalOutputSize <= 4))
            vClassification = (verticalOutputSize < horizontalOutputSize) ? 6 : 7;
        else if (verticalScale <= 1.0f)
            vClassification = (isGather != 0) ? 1 : 0;
        else if (verticalScale <= 2.0f)
            vClassification = 2;
        else if (verticalScale <= 3.0f)
            vClassification = 3;
        else if (verticalScale <= 4.0f)
            vClassification = 5;
        else
            vClassification = 6;

        float w0 = ComputeWeights[weightsIndex, vClassification, 0];
        float w1 = ComputeWeights[weightsIndex, vClassification, 1];
        float w2 = ComputeWeights[weightsIndex, vClassification, 2];
        float w3 = ComputeWeights[weightsIndex, vClassification, 3];

        // this is the costs when you don't take into account modern CPUs with high ipc and simd and caches - wish we
        // had a better estimate (float expressions, stored to doubles)
        double hCost = (float)((float)((float)horizontalFilterPixelWidth * w0) +
                               (float)((float)(horizontalScale * (float)verticalFilterPixelWidth) * w1));
        double vCost = (float)((float)((float)verticalFilterPixelWidth * w2) +
                               (float)((float)(verticalScale * (float)horizontalFilterPixelWidth) * w3));

        // use computation estimate to decide vertical first or not
        return vCost <= hCost;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Coders (stbir__decode_uint8_srgb, stbir__decode_uint8_srgb4_linearalpha, stbir__encode_uint8_srgb,
    // stbir__encode_uint8_srgb4_linearalpha), alpha weighting (stbir__fancy_alpha_weight_4ch / unweight_4ch).

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte LinearToSrgbUchar(float x)
    {
        // Port note: the SSE2 encoder clamps with max/min to [2^-13, 1-eps] before the table lookup instead of
        // branching; the table's first and last entries make both forms produce 0 and 255 there, so one function
        // serves both the SIMD (>= 16 values) and the scalar remnant paths.
        const uint almostOne = 0x3f7fffff; // 1-eps
        const uint minVal = (127 - 13) << 23;

        // Clamp to [2^(-13), 1-eps]; these two values map to 0 and 1, respectively. The tests are carefully written
        // so that NaNs map to 0, same as in the reference implementation.
        if (!(x > BitConverter.UInt32BitsToSingle(minVal))) // written this way to catch NaNs
            return 0;
        if (x > BitConverter.UInt32BitsToSingle(almostOne))
            return 255;

        // Do the table lookup and unpack bias, scale
        uint u = BitConverter.SingleToUInt32Bits(x);
        uint tab = Fp32ToSrgb8Tab4[(u - minVal) >> 20];
        uint bias = (tab >> 16) << 9;
        uint scale = tab & 0xffff;

        // Grab next-highest mantissa bits and perform linear interpolation
        uint t = (u >> 12) & 0xff;
        return (byte)((bias + scale * t) >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte LinearAlphaToUchar(float e)
    {
        float f = e * MaxUint8AsFloat + 0.5f;
        // Port note: STBIR_CLAMP then truncation (the SSE2 path's max/min/cvtt agree for every non-NaN value).
        if (f < 0) f = 0;
        if (f > 255) f = 255;
        return (byte)f;
    }

    private static float* Decode(float* decode, int widthTimesChannels, byte* input, int channels)
    {
        float* decodeEnd = decode + widthTimesChannels;
        float[] table = SrgbUcharToLinearFloat;
        if (channels == 4)
        {
            do
            {
                decode[0] = table[input[0]];
                decode[1] = table[input[1]];
                decode[2] = table[input[2]];
                decode[3] = ((float)input[3]) * MaxUint8AsFloatInverted;
                input += 4;
                decode += 4;
            } while (decode < decodeEnd);
        }
        else
        {
            for (int i = 0; i < widthTimesChannels; i++)
                decode[i] = table[input[i]];
        }
        return decodeEnd;
    }

    // fancy alpha means we expand to keep both premultipied and non-premultiplied color channels
    private static void FancyAlphaWeight4Ch(float* outBuffer, int widthTimesChannels)
    {
        float* output = outBuffer;
        float* endDecode = outBuffer + (widthTimesChannels / 4) * 7; // decode buffer aligned to end of out_buffer
        float* decode = endDecode - widthTimesChannels;

        // fancy alpha is stored internally as R G B A Rpm Gpm Bpm
        // Port note: the scalar form; the SSE2 form computes the same products (alpha * channel) per element.
        while (decode < endDecode)
        {
            float r = decode[0], g = decode[1], b = decode[2], alpha = decode[3];
            output[0] = r;
            output[1] = g;
            output[2] = b;
            output[3] = alpha;
            output[4] = r * alpha;
            output[5] = g * alpha;
            output[6] = b * alpha;
            output += 7;
            decode += 4;
        }
    }

    private static void FancyAlphaUnweight4Ch(float* encodeBuffer, int widthTimesChannels)
    {
        float* encode = encodeBuffer;
        float* input = encodeBuffer;
        float* endOutput = encodeBuffer + widthTimesChannels;

        // fancy RGBA is stored internally as R G B A Rpm Gpm Bpm
        do
        {
            float alpha = input[3];
            if (alpha < SmallFloat)
            {
                encode[0] = input[0];
                encode[1] = input[1];
                encode[2] = input[2];
            }
            else
            {
                float ialpha = 1.0f / alpha;
                encode[0] = input[4] * ialpha;
                encode[1] = input[5] * ialpha;
                encode[2] = input[6] * ialpha;
            }
            encode[3] = alpha;

            input += 7;
            encode += 4;
        } while (encode < endOutput);
    }

    private static void Encode(byte* output, int widthTimesChannels, float* encode, int channels)
    {
        if (channels == 4)
        {
            for (int i = 0; i < widthTimesChannels; i += 4)
            {
                output[i] = LinearToSrgbUchar(encode[i]);
                output[i + 1] = LinearToSrgbUchar(encode[i + 1]);
                output[i + 2] = LinearToSrgbUchar(encode[i + 2]);
                output[i + 3] = LinearAlphaToUchar(encode[i + 3]);
            }
        }
        else
        {
            for (int i = 0; i < widthTimesChannels; i++)
                output[i] = LinearToSrgbUchar(encode[i]);
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Horizontal gather (stbir__horizontal_gather_{1,2,3,7}_channels_with_{1..12,n}_coeffs, SSE2 variants).

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void HorizontalGather(float* outputBuffer, int outputSubSize, float* decodeBuffer,
        Contributors* horizontalContributors, float* horizontalCoefficients, int coefficientWidth, int widest, int ec)
    {
        // Port note: stbir picks one of 16 unrolled SSE2 kernels per channel count from `widest`; the kernels are
        // expressed here through the per-lane summation order they produce (see the file header).
        int mod = widest & 3;
        float* output = outputBuffer;
        for (int o = 0; o < outputSubSize; o++)
        {
            float* decode = decodeBuffer + horizontalContributors->N0 * ec;
            float* hc = horizontalCoefficients;
            int count = widest;
            if (widest > 12)
            {
                // the n_coeffs kernels: 4 coeffs, then n more blocks of 4 (at least one), then a `mod` remnant
                int n = ((horizontalContributors->N1 - horizontalContributors->N0 + 1) - (4 + mod) + 3) >> 2;
                if (n < 1) n = 1;
                count = 4 + 4 * n + mod;
            }

            if (count <= 3)
            {
                float h0 = hc[0], h1 = hc[1], h2 = hc[2];
                for (int ch = 0; ch < ec; ch++)
                {
                    float* d = decode + ch;
                    float tot = h0 * d[0];
                    if (count == 2)
                        tot = tot + h1 * d[ec];
                    else if (count == 3)
                        tot = ec == 2 ? (tot + h2 * d[2 * ec]) + h1 * d[ec] : (tot + h1 * d[ec]) + h2 * d[2 * ec];
                    output[ch] = tot;
                }
            }
            else if (ec == 7)
            {
                for (int ch = 0; ch < 7; ch++)
                {
                    float* d = decode + ch;
                    float even = hc[0] * d[0];
                    float odd = hc[1] * d[7];
                    int k = 2;
                    for (; k + 1 < count; k += 2)
                    {
                        even = even + hc[k] * d[k * 7];
                        odd = odd + hc[k + 1] * d[(k + 1) * 7];
                    }
                    if (k < count)
                        even = even + hc[k] * d[k * 7];
                    output[ch] = even + odd;
                }
            }
            else
            {
                for (int ch = 0; ch < ec; ch++)
                {
                    float* d = decode + ch;
                    float t0 = hc[0] * d[0];
                    float t1 = hc[1] * d[ec];
                    float t2 = hc[2] * d[2 * ec];
                    float t3 = hc[3] * d[3 * ec];
                    int k = 4;
                    for (; k + 3 < count; k += 4)
                    {
                        t0 = t0 + hc[k] * d[k * ec];
                        t1 = t1 + hc[k + 1] * d[(k + 1) * ec];
                        t2 = t2 + hc[k + 2] * d[(k + 2) * ec];
                        t3 = t3 + hc[k + 3] * d[(k + 3) * ec];
                    }
                    if (k < count) t0 = t0 + hc[k] * d[k * ec];
                    if (k + 1 < count) t1 = t1 + hc[k + 1] * d[(k + 1) * ec];
                    if (k + 2 < count) t2 = t2 + hc[k + 2] * d[(k + 2) * ec];
                    output[ch] = (t0 + t2) + (t1 + t3);
                }
            }

            horizontalCoefficients += coefficientWidth;
            ++horizontalContributors;
            output += ec;
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Vertical gather / scatter (stbir__vertical_gather_with_N_coeffs[_cont], stbir__vertical_scatter_with_N_coeffs[_cont]).

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VerticalGather(float* output, float* verticalCoefficients, float** inputs, int count,
        int length, bool cont)
    {
        float* input0 = inputs[0];
        float c0s = verticalCoefficients[0];
        if (count == 1 && !cont)
        {
            // check single channel one weight
            if ((c0s >= (1.0f - 0.000001f)) && (c0s <= (1.0f + 0.000001f)))
            {
                Buffer.MemoryCopy(input0, output, (long)length * sizeof(float), (long)length * sizeof(float));
                return;
            }
        }

        if (cont)
        {
            for (int j = 0; j < length; j++)
                output[j] = output[j] + input0[j] * c0s;
        }
        else
        {
            for (int j = 0; j < length; j++)
                output[j] = input0[j] * c0s;
        }
        for (int k = 1; k < count; k++)
        {
            float* inp = inputs[k];
            float cs = verticalCoefficients[k];
            for (int j = 0; j < length; j++)
                output[j] = output[j] + inp[j] * cs;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void VerticalScatter(float** outputs, float* verticalCoefficients, float* input, int length,
        int count, bool blend)
    {
        for (int k = 0; k < count; k++)
        {
            float* outp = outputs[k];
            float cs = verticalCoefficients[k];
            if (blend)
            {
                for (int j = 0; j < length; j++)
                    outp[j] = outp[j] + input[j] * cs;
            }
            else
            {
                for (int j = 0; j < length; j++)
                    outp[j] = input[j] * cs;
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // The resize itself (stbir__info, stbir__alloc_internal_mem_and_build_samplers, stbir__perform_resize).

    private sealed class Resizer
    {
        private readonly List<IntPtr> _allocations = [];

        private Sampler _horizontal = new();
        private Sampler _vertical = new();
        private Contributors _conservative;
        private readonly Span* _spans = (Span*)NativeMemory.AllocZeroed(2, (nuint)sizeof(Span));
        private readonly int* _edgeSizes = (int*)NativeMemory.AllocZeroed(2, sizeof(int));

        private byte* _inputData;
        private byte* _outputData;
        private int _inputStrideBytes, _outputStrideBytes;
        private int _channels, _effectiveChannels;
        private bool _verticalFirst;
        private bool _alphaWeight;
        private int _ringBufferNumEntries, _ringBufferLengthFloats;

        // stbir__per_split_info (one split)
        private float* _decodeBuffer;
        private float* _ringBuffer;
        private float* _verticalBuffer;
        private int _ringBufferFirstScanline, _ringBufferLastScanline, _ringBufferBeginIndex;
        private int _startOutputY, _endOutputY, _startInputY, _endInputY;

        private float* Alloc(long floats)
        {
            var p = (float*)NativeMemory.AllocZeroed((nuint)(floats + Slack), sizeof(float));
            _allocations.Add((IntPtr)p);
            return p;
        }

        private Contributors* AllocContributors(int count)
        {
            var p = (Contributors*)NativeMemory.AllocZeroed((nuint)(count + Slack), (nuint)sizeof(Contributors));
            _allocations.Add((IntPtr)p);
            return p;
        }

        public void Free()
        {
            foreach (var p in _allocations) NativeMemory.Free((void*)p);
            _allocations.Clear();
            NativeMemory.Free(_spans);
            NativeMemory.Free(_edgeSizes);
        }

        // stbir__perform_build + stbir__alloc_internal_mem_and_build_samplers + stbir__update_info_from_resize.
        public bool Build(byte* input, int inputW, int inputH, byte* output, int outputW, int outputH, int channels)
        {
            ScaleInfo hsi = default, vsi = default;
            // do horizontal clip and scale calcs
            if (!CalculateRegionTransform(ref hsi, outputW, inputW))
                return false;
            // do vertical clip and scale calcs
            if (!CalculateRegionTransform(ref vsi, outputH, inputH))
                return false;

            var horizontal = new Sampler();
            var vertical = new Sampler();
            SetSampler(horizontal, ref hsi, alwaysGather: true);
            var conservative = GetConservativeExtents(horizontal);
            SetSampler(vertical, ref vsi, alwaysGather: false);

            // splits stays 1 (STBIR_FORCE_MINIMUM_SCANLINES_FOR_SPLITS only lowers it).
            int conservativeSplitOutputSize = vertical.ScaleInfo.OutputSubSize; // stbir__get_max_split(1, h)

            // Layouts 1..4 map to STBIRI_1CHANNEL, STBIRI_2CHANNEL, STBIRI_RGB, STBIRI_RGBA. Only RGBA (non-premultiplied
            // in and out, no fast_alpha) is alpha weighted, with the "fancy" 7-float layout.
            int effectiveChannels = channels == 4 ? 7 : channels;
            _alphaWeight = channels == 4;

            // get vertical first (stbir_channel_count_index: 1 -> 0, 2 -> 1, 3 -> 2, 7 -> 4)
            int weightsIndex = effectiveChannels == 7 ? 4 : effectiveChannels - 1;
            _verticalFirst = ShouldDoVerticalFirst(weightsIndex, horizontal.FilterPixelWidth,
                horizontal.ScaleInfo.Scale, horizontal.ScaleInfo.OutputSubSize, vertical.FilterPixelWidth,
                vertical.ScaleInfo.Scale, vertical.ScaleInfo.OutputSubSize, vertical.IsGather);

            // sometimes read one float off in some of the unrolled loops (with a weight of zero coeff, so it doesn't
            // have an effect)
            int decodeBufferFloats = (conservative.N1 - conservative.N0 + 1) * effectiveChannels + InputCallbackPadding;
            int ringBufferLengthFloats = horizontal.ScaleInfo.OutputSubSize * effectiveChannels + InputCallbackPadding;
            // if we do vertical first, the ring buffer holds a whole decoded line
            if (_verticalFirst)
                ringBufferLengthFloats = (decodeBufferFloats + 3) & ~3;
            // Port note: entries are spaced by their length plus slack (stbir pads to avoid 4K aliasing; the layout
            // does not affect results).
            ringBufferLengthFloats += Slack;

            // One extra entry because floating point precision problems sometimes cause an extra to be necessary.
            int allocRingBufferNumEntries = vertical.FilterPixelWidth + 1;

            // we never need more ring buffer entries than the scanlines we're outputting when in scatter mode
            if ((vertical.IsGather == 0) && (allocRingBufferNumEntries > conservativeSplitOutputSize))
                allocRingBufferNumEntries = conservativeSplitOutputSize;

            int verticalBufferFloats = horizontal.ScaleInfo.OutputSubSize * effectiveChannels + 1;

            _channels = channels;
            _effectiveChannels = effectiveChannels;
            _ringBufferLengthFloats = ringBufferLengthFloats;

            _decodeBuffer = Alloc(decodeBufferFloats);
            _ringBuffer = Alloc((long)allocRingBufferNumEntries * ringBufferLengthFloats);
            _verticalBuffer = Alloc(verticalBufferFloats);

            // alloc memory for to-be-pivoted coeffs (if necessary)
            // Port note: stbir borrows the decode/ring buffers for these when they are big enough; separate buffers
            // give the same results.
            if (vertical.IsGather == 0)
            {
                vertical.GatherPrescatterContributors = AllocContributors(vertical.GatherPrescatterContributorsSize);
                vertical.GatherPrescatterCoefficients = Alloc(vertical.GatherPrescatterCoefficientsSize);
            }

            horizontal.Contributors = AllocContributors(horizontal.ContributorsSize);
            horizontal.Coefficients = Alloc(horizontal.CoefficientsSize);

            bool copyHorizontal = false;
            Sampler? possiblyUseHorizontalForPivot = null;

            // are the two filters identical?? (happens a lot with mipmap generation)
            if (horizontal.ScaleInfo.OutputSubSize == vertical.ScaleInfo.OutputSubSize)
            {
                float diffScale = horizontal.ScaleInfo.Scale - vertical.ScaleInfo.Scale;
                float diffShift = horizontal.ScaleInfo.PixelShift - vertical.ScaleInfo.PixelShift;
                if (diffScale < 0.0f) diffScale = -diffScale;
                if (diffShift < 0.0f) diffShift = -diffShift;
                if ((diffScale <= SmallFloat) && (diffShift <= SmallFloat))
                {
                    if (horizontal.IsGather == vertical.IsGather)
                        copyHorizontal = true;
                    else
                        // everything matches, but vertical is scatter, horizontal is gather, use horizontal coeffs
                        // for vertical pivot coeffs
                        possiblyUseHorizontalForPivot = horizontal;
                }
            }

            if (!copyHorizontal)
            {
                vertical.Contributors = AllocContributors(vertical.ContributorsSize);
                vertical.Coefficients = Alloc(vertical.CoefficientsSize);
            }

            CalculateFilters(horizontal, null);

            _conservative = conservative;

            // get exact extents
            GetExtents(horizontal, _spans, _edgeSizes);

            // pack the horizontal coeffs
            horizontal.CoefficientWidth = PackCoefficients(horizontal.NumContributors, horizontal.Contributors,
                horizontal.Coefficients, horizontal.CoefficientWidth, horizontal.Widest, conservative.N0,
                conservative.N1);

            _horizontal = horizontal.Clone();

            if (copyHorizontal)
            {
                _vertical = horizontal.Clone();
            }
            else
            {
                CalculateFilters(vertical, possiblyUseHorizontalForPivot);
                _vertical = vertical.Clone();
            }

            // setup the vertical split ranges (stbir__get_split_info with one split)
            _startOutputY = 0;
            _endOutputY = _vertical.ScaleInfo.OutputSubSize;
            _startInputY = -_vertical.FilterPixelMargin;
            _endInputY = _vertical.ScaleInfo.InputFullSize + _vertical.FilterPixelMargin;

            // now we know precisely how many entries we need
            _ringBufferNumEntries = _vertical.Widest;

            // we never need more ring buffer entries than the scanlines we're outputting
            if ((_vertical.IsGather == 0) && (_ringBufferNumEntries > conservativeSplitOutputSize))
                _ringBufferNumEntries = conservativeSplitOutputSize;
            if (_ringBufferNumEntries > allocRingBufferNumEntries)
                throw new InvalidOperationException("stbir ring buffer sizing invariant violated.");

            // stbir__update_info_from_resize: strides of 0 mean packed rows.
            _inputData = input;
            _outputData = output;
            _inputStrideBytes = channels * horizontal.ScaleInfo.InputFullSize;
            _outputStrideBytes = channels * horizontal.ScaleInfo.OutputSubSize;
            return true;
        }

        public void Run()
        {
            if (_vertical.IsGather != 0)
                VerticalGatherLoop();
            else
                VerticalScatterLoop();
        }

        private void DecodeScanline(int n, float* outputBuffer)
        {
            int channels = _channels;
            int effectiveChannels = _effectiveChannels;
            int row = EdgeClamp(n, _vertical.ScaleInfo.InputFullSize);
            byte* inputPlaneData = _inputData + (long)row * _inputStrideBytes;
            Span* spans = _spans;
            float* fullDecodeBuffer = outputBuffer - _conservative.N0 * effectiveChannels;
            float* lastDecoded = null;

            do
            {
                if (spans->N1 < spans->N0)
                    break;

                int width = spans->N1 + 1 - spans->N0;
                float* decodeBuffer = fullDecodeBuffer + spans->N0 * effectiveChannels;
                float* endDecode = fullDecodeBuffer + (spans->N1 + 1) * effectiveChannels;
                int widthTimesChannels = width * channels;

                // read directly out of input plane by default
                byte* inputData = inputPlaneData + spans->PixelOffsetForInput * channels;

                // convert the pixels info the float decode_buffer, (we index from end_decode, so that when
                // channels<effective_channels, we are right justified in the buffer)
                lastDecoded = Decode(endDecode - widthTimesChannels, widthTimesChannels, inputData, channels);

                if (_alphaWeight)
                    FancyAlphaWeight4Ch(decodeBuffer, widthTimesChannels);

                ++spans;
            } while (spans <= &_spans[1]);

            // some of the horizontal gathers read one float off the edge (which is masked out), but we force a zero
            // here to make sure no NaNs leak in
            lastDecoded[0] = 0.0f;
            // we clear this extra float, because the final output pixel filter kernel might have used one less coeff
            // than the max filter width
            lastDecoded[1] = 0.0f;
        }

        private void ResampleHorizontalGather(float* outputBuffer, float* inputBuffer)
        {
            float* decodeBuffer = inputBuffer - (_conservative.N0 * _effectiveChannels);
            HorizontalGather(outputBuffer, _horizontal.ScaleInfo.OutputSubSize, decodeBuffer,
                _horizontal.Contributors, _horizontal.Coefficients, _horizontal.CoefficientWidth, _horizontal.Widest,
                _effectiveChannels);
        }

        private void EncodeScanline(byte* outputBufferData, float* encodeBuffer)
        {
            int numPixels = _horizontal.ScaleInfo.OutputSubSize;
            int widthTimesChannels = numPixels * _channels;

            // un-alpha weight if we need to
            if (_alphaWeight)
                FancyAlphaUnweight4Ch(encodeBuffer, widthTimesChannels);

            // convert into the output buffer
            Encode(outputBufferData, widthTimesChannels, encodeBuffer, _channels);
        }

        // Get the ring buffer pointer for an index
        private float* GetRingBufferEntry(int index) => _ringBuffer + (long)index * _ringBufferLengthFloats;

        // Get the specified scan line from the ring buffer
        private float* GetRingBufferScanline(int getScanline)
        {
            int ringBufferIndex = (_ringBufferBeginIndex + (getScanline - _ringBufferFirstScanline)) % _ringBufferNumEntries;
            return GetRingBufferEntry(ringBufferIndex);
        }

        private void ResampleVerticalGather(int n, int contribN0, int contribN1, float* verticalCoefficients)
        {
            float* encodeBuffer = _verticalBuffer;
            float* decodeBuffer = _decodeBuffer;
            int width = _verticalFirst ? (_conservative.N1 - _conservative.N0 + 1) : _horizontal.ScaleInfo.OutputSubSize;
            int widthTimesChannels = _effectiveChannels * width;

            // loop over the contributing scanlines and scale into the buffer
            {
                float** inputs = stackalloc float*[8];
                int k = 0, total = contribN1 - contribN0 + 1;
                do
                {
                    int cnt = total;
                    if (cnt > 8) cnt = 8;
                    for (int i = 0; i < cnt; i++)
                        inputs[i] = GetRingBufferScanline(k + i + contribN0);

                    // call the N scanlines at a time function (up to 8 scanlines of blending at once)
                    VerticalGather(_verticalFirst ? decodeBuffer : encodeBuffer, verticalCoefficients + k, inputs, cnt,
                        widthTimesChannels, cont: k != 0);
                    k += cnt;
                    total -= cnt;
                } while (total != 0);
            }

            if (_verticalFirst)
            {
                // Now resample the gathered vertical data in the horizontal axis into the encode buffer
                decodeBuffer[widthTimesChannels] = 0.0f; // clear two over for horizontals with a remnant of 3
                decodeBuffer[widthTimesChannels + 1] = 0.0f;
                ResampleHorizontalGather(encodeBuffer, decodeBuffer);
            }

            EncodeScanline(_outputData + (long)n * _outputStrideBytes, encodeBuffer);
        }

        private void DecodeAndResampleForVerticalGatherLoop(int n)
        {
            // Decode the nth scanline from the source image into the decode buffer.
            DecodeScanline(n, _decodeBuffer);

            // update new end scanline
            _ringBufferLastScanline = n;

            // get ring buffer
            int ringBufferIndex = (_ringBufferBeginIndex + (_ringBufferLastScanline - _ringBufferFirstScanline)) % _ringBufferNumEntries;
            float* ringBuffer = GetRingBufferEntry(ringBufferIndex);

            // Now resample it into the ring buffer.
            ResampleHorizontalGather(ringBuffer, _decodeBuffer);
        }

        private void VerticalGatherLoop()
        {
            Contributors* verticalContributors = _vertical.Contributors;
            float* verticalCoefficients = _vertical.Coefficients;

            int startOutputY = _startOutputY;
            int endOutputY = _endOutputY;

            verticalContributors += startOutputY;
            verticalCoefficients += startOutputY * _vertical.CoefficientWidth;

            // initialize the ring buffer for gathering
            _ringBufferBeginIndex = 0;
            _ringBufferFirstScanline = verticalContributors->N0;
            _ringBufferLastScanline = _ringBufferFirstScanline - 1; // means "empty"

            for (int y = startOutputY; y < endOutputY; y++)
            {
                int inFirstScanline = verticalContributors->N0;
                int inLastScanline = verticalContributors->N1;

                // Load in new scanlines
                while (inLastScanline > _ringBufferLastScanline)
                {
                    // make sure there was room in the ring buffer when we add new scanlines
                    if ((_ringBufferLastScanline - _ringBufferFirstScanline + 1) == _ringBufferNumEntries)
                    {
                        _ringBufferFirstScanline++;
                        _ringBufferBeginIndex++;
                    }

                    if (_verticalFirst)
                    {
                        float* ringBuffer = GetRingBufferScanline(++_ringBufferLastScanline);
                        // Decode the nth scanline from the source image into the decode buffer.
                        DecodeScanline(_ringBufferLastScanline, ringBuffer);
                    }
                    else
                    {
                        DecodeAndResampleForVerticalGatherLoop(_ringBufferLastScanline + 1);
                    }
                }

                // Now all buffers should be ready to write a row of vertical sampling, so do it.
                ResampleVerticalGather(y, inFirstScanline, inLastScanline, verticalCoefficients);

                ++verticalContributors;
                verticalCoefficients += _vertical.CoefficientWidth;
            }
        }

        private static bool BufferIsEmpty(float* ptr) => ptr[0] == FloatEmptyMarker;

        private void EncodeFirstScanlineFromScatter()
        {
            // evict a scanline out into the output buffer
            float* ringBufferEntry = GetRingBufferEntry(_ringBufferBeginIndex);

            // dump the scanline out
            EncodeScanline(_outputData + (long)_ringBufferFirstScanline * _outputStrideBytes, ringBufferEntry);

            // mark it as empty
            ringBufferEntry[0] = FloatEmptyMarker;

            // advance the first scanline
            _ringBufferFirstScanline++;
            if (++_ringBufferBeginIndex == _ringBufferNumEntries)
                _ringBufferBeginIndex = 0;
        }

        private void HorizontalResampleAndEncodeFirstScanlineFromScatter()
        {
            // evict a scanline out into the output buffer
            float* ringBufferEntry = GetRingBufferEntry(_ringBufferBeginIndex);

            // Now resample it into the buffer.
            ResampleHorizontalGather(_verticalBuffer, ringBufferEntry);

            // dump the scanline out
            EncodeScanline(_outputData + (long)_ringBufferFirstScanline * _outputStrideBytes, _verticalBuffer);

            // mark it as empty
            ringBufferEntry[0] = FloatEmptyMarker;

            // advance the first scanline
            _ringBufferFirstScanline++;
            if (++_ringBufferBeginIndex == _ringBufferNumEntries)
                _ringBufferBeginIndex = 0;
        }

        private void HandleScanlineForScatter()
        {
            if (_verticalFirst)
                HorizontalResampleAndEncodeFirstScanlineFromScatter();
            else
                EncodeFirstScanlineFromScatter();
        }

        private void ResampleVerticalScatter(int n0, int n1, float* verticalCoefficients, float* verticalBuffer,
            int length)
        {
            float** outputs = stackalloc float*[8];
            int k = 0, total = n1 - n0 + 1;
            do
            {
                int n = total;
                if (n > 8) n = 8;
                for (int i = 0; i < n; i++)
                {
                    outputs[i] = GetRingBufferScanline(k + i + n0);
                    if ((i != 0) && (BufferIsEmpty(outputs[i]) != BufferIsEmpty(outputs[0]))) // make sure runs are of the same type
                    {
                        n = i;
                        break;
                    }
                }
                // call the scatter to N scanlines at a time function (up to 8 scanlines of scattering at once)
                VerticalScatter(outputs, verticalCoefficients + k, verticalBuffer, length, n,
                    blend: !BufferIsEmpty(outputs[0]));
                k += n;
                total -= n;
            } while (total != 0);
        }

        private void VerticalScatterLoop()
        {
            Contributors* verticalContributors = _vertical.Contributors;
            float* verticalCoefficients = _vertical.Coefficients;
            int width = _verticalFirst ? (_conservative.N1 - _conservative.N0 + 1) : _horizontal.ScaleInfo.OutputSubSize;
            int widthTimesChannels = _effectiveChannels * width;

            int startOutputY = _startOutputY;
            int endOutputY = _endOutputY;
            int startInputY = _startInputY;
            int endInputY = _endInputY;

            // adjust for starting offset start_input_y
            int y = startInputY + _vertical.FilterPixelMargin;
            verticalContributors += y;
            verticalCoefficients += _vertical.CoefficientWidth * y;

            float* scanlineScatterBuffer;
            int scanlineScatterLength;
            if (_verticalFirst)
            {
                scanlineScatterBuffer = _decodeBuffer;
                scanlineScatterLength = _effectiveChannels * (_conservative.N1 - _conservative.N0 + 1);
            }
            else
            {
                scanlineScatterBuffer = _verticalBuffer;
                scanlineScatterLength = _effectiveChannels * _horizontal.ScaleInfo.OutputSubSize;
            }

            // initialize the ring buffer for scattering
            _ringBufferFirstScanline = startOutputY;
            _ringBufferLastScanline = -1;
            _ringBufferBeginIndex = -1;

            // mark all the buffers as empty to start
            for (y = 0; y < _ringBufferNumEntries; y++)
            {
                float* decodeBuffer = GetRingBufferEntry(y);
                decodeBuffer[widthTimesChannels] = 0.0f; // clear two over for horizontals with a remnant of 3
                decodeBuffer[widthTimesChannels + 1] = 0.0f;
                decodeBuffer[0] = FloatEmptyMarker; // only used on scatter
            }

            // do the loop in input space
            for (y = startInputY; y < endInputY; y++)
            {
                int outFirstScanline = verticalContributors->N0;
                int outLastScanline = verticalContributors->N1;

                if ((outLastScanline >= outFirstScanline) &&
                    (((outFirstScanline >= startOutputY) && (outFirstScanline < endOutputY)) ||
                     ((outLastScanline >= startOutputY) && (outLastScanline < endOutputY))))
                {
                    float* vc = verticalCoefficients;

                    // clip the region
                    if (outFirstScanline < startOutputY)
                    {
                        vc += startOutputY - outFirstScanline;
                        outFirstScanline = startOutputY;
                    }

                    if (outLastScanline >= endOutputY)
                        outLastScanline = endOutputY - 1;

                    // if very first scanline, init the index
                    if (_ringBufferBeginIndex < 0)
                        _ringBufferBeginIndex = outFirstScanline - startOutputY;

                    // Decode the nth scanline from the source image into the decode buffer.
                    DecodeScanline(y, _decodeBuffer);

                    // When horizontal first, we resample horizontally into the vertical buffer before we scatter it out
                    if (!_verticalFirst)
                        ResampleHorizontalGather(_verticalBuffer, _decodeBuffer);

                    // Now it's sitting in the buffer ready to be distributed into the ring buffers.

                    // evict from the ringbuffer, if we need are full
                    if (((_ringBufferLastScanline - _ringBufferFirstScanline + 1) == _ringBufferNumEntries) &&
                        (outLastScanline > _ringBufferLastScanline))
                        HandleScanlineForScatter();

                    // Now the horizontal buffer is ready to write to all ring buffer rows, so do it.
                    ResampleVerticalScatter(outFirstScanline, outLastScanline, vc, scanlineScatterBuffer,
                        scanlineScatterLength);

                    // update the end of the buffer
                    if (outLastScanline > _ringBufferLastScanline)
                        _ringBufferLastScanline = outLastScanline;
                }
                ++verticalContributors;
                verticalCoefficients += _vertical.CoefficientWidth;
            }

            // now evict the scanlines that are left over in the ring buffer
            while (_ringBufferFirstScanline < endOutputY)
                HandleScanlineForScatter();
        }
    }
}
