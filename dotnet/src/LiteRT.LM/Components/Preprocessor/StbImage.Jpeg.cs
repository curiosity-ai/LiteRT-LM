// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// This file: the baseline/progressive JPEG decoder (stbi__jpeg_*, stbi__decode_jpeg_*, load_jpeg_image), with the
// kernels the x86-64 build selects in stbi__setup_jpeg (STBI_SSE2): stbi__idct_simd, stbi__YCbCr_to_RGB_simd and
// stbi__resample_row_hv_2_simd.
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.LM.Components.Preprocessor;

public static unsafe partial class StbImage
{
    private const int FastBits = 9; // FAST_BITS

    [StructLayout(LayoutKind.Sequential)]
    private struct Huffman
    {
        public fixed byte Fast[1 << FastBits];
        public fixed ushort Code[256];
        public fixed byte Values[256];
        public fixed byte Size[257];
        public fixed uint MaxCode[18];
        public fixed int Delta[17];
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JpegComp
    {
        public int Id;
        public int H, V;
        public int Tq;
        public int Hd, Ha;
        public int DcPred;
        public int X, Y, W2, H2;
        public byte* Data;
        public void* RawData, RawCoeff;
        public byte* Linebuf;
        public short* Coeff;
        public int CoeffW, CoeffH;
    }

    // Port note: stbi__jpeg holds its tables as inline arrays; here they are separate arrays carved out of the same
    // (zeroed) allocation, and the kernel function pointers are fixed to the SSE2 selection of stbi__setup_jpeg.
    [StructLayout(LayoutKind.Sequential)]
    private struct Jpeg
    {
        public Context* S;
        public Huffman* HuffDc; // [4]
        public Huffman* HuffAc; // [4]
        public ushort* Dequant; // [4][64]
        public short* FastAc;   // [4][1 << FAST_BITS]

        public int ImgHMax, ImgVMax;
        public int ImgMcuX, ImgMcuY;
        public int ImgMcuW, ImgMcuH;

        public JpegComp* ImgComp; // [4]

        public uint CodeBuffer;
        public int CodeBits;
        public byte Marker;
        public int NoMore;

        public int Progressive;
        public int SpecStart;
        public int SpecEnd;
        public int SuccHigh;
        public int SuccLow;
        public int EobRun;
        public int Jfif;
        public int App14ColorTransform;
        public int Rgb;

        public int ScanN;
        public fixed int Order[4];
        public int RestartInterval, Todo;
    }

    private static Jpeg* AllocJpeg(Context* s)
    {
        long size = sizeof(Jpeg) + 8L * sizeof(Huffman) + 4 * 64 * 2 + 4 * (1 << FastBits) * 2 + 4L * sizeof(JpegComp);
        byte* p = (byte*)Malloc(size);
        if (p == null) return null;
        var j = (Jpeg*)p;
        p += sizeof(Jpeg);
        j->HuffDc = (Huffman*)p; p += 4 * sizeof(Huffman);
        j->HuffAc = (Huffman*)p; p += 4 * sizeof(Huffman);
        j->Dequant = (ushort*)p; p += 4 * 64 * 2;
        j->FastAc = (short*)p; p += 4 * (1 << FastBits) * 2;
        j->ImgComp = (JpegComp*)p;
        j->S = s;
        return j;
    }

    private static int BuildHuffman(Huffman* h, int* count)
    {
        int i, j, k = 0;
        uint code;
        // build size list for each symbol (from JPEG spec)
        for (i = 0; i < 16; ++i)
        {
            for (j = 0; j < count[i]; ++j)
            {
                h->Size[k++] = (byte)(i + 1);
                if (k >= 257) return Err("bad size list");
            }
        }
        h->Size[k] = 0;

        // compute actual symbols (from jpeg spec)
        code = 0;
        k = 0;
        for (j = 1; j <= 16; ++j)
        {
            // compute delta to add to code to compute symbol id
            h->Delta[j] = k - (int)code;
            if (h->Size[k] == j)
            {
                while (h->Size[k] == j)
                    h->Code[k++] = (ushort)code++;
                if (code - 1 >= (1u << j)) return Err("bad code lengths");
            }
            // compute largest code + 1 for this size, preshifted as needed later
            h->MaxCode[j] = code << (16 - j);
            code <<= 1;
        }
        h->MaxCode[j] = 0xffffffff;

        // build non-spec acceleration table; 255 is flag for not-accelerated
        new Span<byte>(h->Fast, 1 << FastBits).Fill(255);
        for (i = 0; i < k; ++i)
        {
            int s = h->Size[i];
            if (s <= FastBits)
            {
                int c = h->Code[i] << (FastBits - s);
                int m = 1 << (FastBits - s);
                for (j = 0; j < m; ++j)
                    h->Fast[c + j] = (byte)i;
            }
        }
        return 1;
    }

    // build a table that decodes both magnitude and value of small ACs in one go.
    private static void BuildFastAc(short* fastAc, Huffman* h)
    {
        for (int i = 0; i < (1 << FastBits); ++i)
        {
            byte fast = h->Fast[i];
            fastAc[i] = 0;
            if (fast < 255)
            {
                int rs = h->Values[fast];
                int run = (rs >> 4) & 15;
                int magbits = rs & 15;
                int len = h->Size[fast];

                if (magbits != 0 && len + magbits <= FastBits)
                {
                    // magnitude code followed by receive_extend code
                    int k = ((i << len) & ((1 << FastBits) - 1)) >> (FastBits - magbits);
                    int m = 1 << (magbits - 1);
                    if (k < m) k += (int)((~0u << magbits) + 1);
                    // if the result is small enough, we can fit it in fast_ac table
                    if (k >= -128 && k <= 127)
                        fastAc[i] = (short)((k * 256) + (run * 16) + (len + magbits));
                }
            }
        }
    }

    private static void GrowBufferUnsafe(Jpeg* j)
    {
        do
        {
            uint b = j->NoMore != 0 ? 0u : Get8(j->S);
            if (b == 0xff)
            {
                int c = Get8(j->S);
                while (c == 0xff) c = Get8(j->S); // consume fill bytes
                if (c != 0)
                {
                    j->Marker = (byte)c;
                    j->NoMore = 1;
                    return;
                }
            }
            j->CodeBuffer |= b << (24 - j->CodeBits);
            j->CodeBits += 8;
        } while (j->CodeBits <= 24);
    }

    // (1 << n) - 1
    private static ReadOnlySpan<uint> BMask => [0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535];

    // decode a jpeg huffman value from the bitstream
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int JpegHuffDecode(Jpeg* j, Huffman* h)
    {
        int c, k;

        if (j->CodeBits < 16) GrowBufferUnsafe(j);

        // look at the top FAST_BITS and determine what symbol ID it is, if the code is <= FAST_BITS
        c = (int)((j->CodeBuffer >> (32 - FastBits)) & ((1 << FastBits) - 1));
        k = h->Fast[c];
        if (k < 255)
        {
            int s = h->Size[k];
            if (s > j->CodeBits)
                return -1;
            j->CodeBuffer <<= s;
            j->CodeBits -= s;
            return h->Values[k];
        }
        return JpegHuffDecodeSlow(j, h);
    }

    private static int JpegHuffDecodeSlow(Jpeg* j, Huffman* h)
    {
        int k;
        uint temp = j->CodeBuffer >> 16;
        for (k = FastBits + 1; ; ++k)
            if (temp < h->MaxCode[k])
                break;
        if (k == 17)
        {
            // error! code not found
            j->CodeBits -= 16;
            return -1;
        }

        if (k > j->CodeBits)
            return -1;

        // convert the huffman code to the symbol id
        int c = (int)((j->CodeBuffer >> (32 - k)) & BMask[k]) + h->Delta[k];
        if (c < 0 || c >= 256) // symbol id out of bounds!
            return -1;

        // convert the id to a symbol
        j->CodeBits -= k;
        j->CodeBuffer <<= k;
        return h->Values[c];
    }

    // bias[n] = (-1<<n) + 1
    private static ReadOnlySpan<int> JBias => [0, -1, -3, -7, -15, -31, -63, -127, -255, -511, -1023, -2047, -4095, -8191, -16383, -32767];

    // combined JPEG 'receive' and JPEG 'extend', since baseline always extends everything it receives.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ExtendReceive(Jpeg* j, int n)
    {
        if (j->CodeBits < n) GrowBufferUnsafe(j);
        if (j->CodeBits < n) return 0; // ran out of bits from stream, return 0s intead of continuing

        int sgn = (int)(j->CodeBuffer >> 31); // sign bit always in MSB
        uint k = BitOperations.RotateLeft(j->CodeBuffer, n);
        uint mask = BMask[n];
        j->CodeBuffer = k & ~mask;
        k &= mask;
        j->CodeBits -= n;
        return (int)k + (JBias[n] & (sgn - 1));
    }

    // get some unsigned bits
    private static int JpegGetBits(Jpeg* j, int n)
    {
        if (j->CodeBits < n) GrowBufferUnsafe(j);
        if (j->CodeBits < n) return 0;
        uint k = BitOperations.RotateLeft(j->CodeBuffer, n);
        j->CodeBuffer = k & ~BMask[n];
        k &= BMask[n];
        j->CodeBits -= n;
        return (int)k;
    }

    private static int JpegGetBit(Jpeg* j)
    {
        if (j->CodeBits < 1) GrowBufferUnsafe(j);
        if (j->CodeBits < 1) return 0;
        uint k = j->CodeBuffer;
        j->CodeBuffer <<= 1;
        --j->CodeBits;
        return (int)(k & 0x80000000);
    }

    // given a value that's at position X in the zigzag stream, where does it appear in the 8x8 matrix coded as row-major?
    private static ReadOnlySpan<byte> JpegDezigzag =>
    [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
        // let corrupt input sample past end
        63, 63, 63, 63, 63, 63, 63, 63,
        63, 63, 63, 63, 63, 63, 63,
    ];

    // decode one 64-entry block--
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int JpegDecodeBlock(Jpeg* j, short* data, Huffman* hdc, Huffman* hac, short* fac, int b, ushort* dequant)
    {
        int diff, dc, k;
        int t;

        if (j->CodeBits < 16) GrowBufferUnsafe(j);
        t = JpegHuffDecode(j, hdc);
        if (t < 0 || t > 15) return Err("bad huffman code");

        // 0 all the ac values now so we can do it 32-bits at a time
        new Span<short>(data, 64).Clear();

        diff = t != 0 ? ExtendReceive(j, t) : 0;
        if (!AddIntsValid(j->ImgComp[b].DcPred, diff)) return Err("bad delta");
        dc = j->ImgComp[b].DcPred + diff;
        j->ImgComp[b].DcPred = dc;
        if (!Mul2ShortsValid(dc, dequant[0])) return Err("can't merge dc and ac");
        data[0] = (short)(dc * dequant[0]);

        ReadOnlySpan<byte> dezigzag = JpegDezigzag;
        // decode AC components, see JPEG spec
        k = 1;
        do
        {
            int zig;
            int c, r, s;
            if (j->CodeBits < 16) GrowBufferUnsafe(j);
            c = (int)((j->CodeBuffer >> (32 - FastBits)) & ((1 << FastBits) - 1));
            r = fac[c];
            if (r != 0)
            {
                // fast-AC path
                k += (r >> 4) & 15; // run
                s = r & 15; // combined length
                if (s > j->CodeBits) return Err("bad huffman code");
                j->CodeBuffer <<= s;
                j->CodeBits -= s;
                // decode into unzigzag'd location
                zig = dezigzag[k++];
                data[zig] = (short)((r >> 8) * dequant[zig]);
            }
            else
            {
                int rs = JpegHuffDecode(j, hac);
                if (rs < 0) return Err("bad huffman code");
                s = rs & 15;
                r = rs >> 4;
                if (s == 0)
                {
                    if (rs != 0xf0) break; // end block
                    k += 16;
                }
                else
                {
                    k += r;
                    // decode into unzigzag'd location
                    zig = dezigzag[k++];
                    data[zig] = (short)(ExtendReceive(j, s) * dequant[zig]);
                }
            }
        } while (k < 64);
        return 1;
    }

    private static int JpegDecodeBlockProgDc(Jpeg* j, short* data, Huffman* hdc, int b)
    {
        int diff, dc;
        int t;
        if (j->SpecEnd != 0) return Err("can't merge dc and ac");

        if (j->CodeBits < 16) GrowBufferUnsafe(j);

        if (j->SuccHigh == 0)
        {
            // first scan for DC coefficient, must be first
            new Span<short>(data, 64).Clear(); // 0 all the ac values now
            t = JpegHuffDecode(j, hdc);
            if (t < 0 || t > 15) return Err("can't merge dc and ac");
            diff = t != 0 ? ExtendReceive(j, t) : 0;

            if (!AddIntsValid(j->ImgComp[b].DcPred, diff)) return Err("bad delta");
            dc = j->ImgComp[b].DcPred + diff;
            j->ImgComp[b].DcPred = dc;
            if (!Mul2ShortsValid(dc, 1 << j->SuccLow)) return Err("can't merge dc and ac");
            data[0] = (short)(dc * (1 << j->SuccLow));
        }
        else
        {
            // refinement scan for DC coefficient
            if (JpegGetBit(j) != 0)
                data[0] += (short)(1 << j->SuccLow);
        }
        return 1;
    }

    private static int JpegDecodeBlockProgAc(Jpeg* j, short* data, Huffman* hac, short* fac)
    {
        int k;
        if (j->SpecStart == 0) return Err("can't merge dc and ac");
        ReadOnlySpan<byte> dezigzag = JpegDezigzag;

        if (j->SuccHigh == 0)
        {
            int shift = j->SuccLow;

            if (j->EobRun != 0)
            {
                --j->EobRun;
                return 1;
            }

            k = j->SpecStart;
            do
            {
                int zig;
                int c, r, s;
                if (j->CodeBits < 16) GrowBufferUnsafe(j);
                c = (int)((j->CodeBuffer >> (32 - FastBits)) & ((1 << FastBits) - 1));
                r = fac[c];
                if (r != 0)
                {
                    // fast-AC path
                    k += (r >> 4) & 15; // run
                    s = r & 15; // combined length
                    if (s > j->CodeBits) return Err("bad huffman code");
                    j->CodeBuffer <<= s;
                    j->CodeBits -= s;
                    zig = dezigzag[k++];
                    data[zig] = (short)((r >> 8) * (1 << shift));
                }
                else
                {
                    int rs = JpegHuffDecode(j, hac);
                    if (rs < 0) return Err("bad huffman code");
                    s = rs & 15;
                    r = rs >> 4;
                    if (s == 0)
                    {
                        if (r < 15)
                        {
                            j->EobRun = 1 << r;
                            if (r != 0)
                                j->EobRun += JpegGetBits(j, r);
                            --j->EobRun;
                            break;
                        }
                        k += 16;
                    }
                    else
                    {
                        k += r;
                        zig = dezigzag[k++];
                        data[zig] = (short)(ExtendReceive(j, s) * (1 << shift));
                    }
                }
            } while (k <= j->SpecEnd);
        }
        else
        {
            // refinement scan for these AC coefficients
            short bit = (short)(1 << j->SuccLow);

            if (j->EobRun != 0)
            {
                --j->EobRun;
                for (k = j->SpecStart; k <= j->SpecEnd; ++k)
                {
                    short* p = &data[dezigzag[k]];
                    if (*p != 0)
                        if (JpegGetBit(j) != 0)
                            if ((*p & bit) == 0)
                            {
                                if (*p > 0)
                                    *p += bit;
                                else
                                    *p -= bit;
                            }
                }
            }
            else
            {
                k = j->SpecStart;
                do
                {
                    int r, s;
                    int rs = JpegHuffDecode(j, hac);
                    if (rs < 0) return Err("bad huffman code");
                    s = rs & 15;
                    r = rs >> 4;
                    if (s == 0)
                    {
                        if (r < 15)
                        {
                            j->EobRun = (1 << r) - 1;
                            if (r != 0)
                                j->EobRun += JpegGetBits(j, r);
                            r = 64; // force end of block
                        }
                        // else: r=15 s=0 should write 16 0s, so we just do a run of 15 0s and then write s (which is 0)
                    }
                    else
                    {
                        if (s != 1) return Err("bad huffman code");
                        // sign bit
                        if (JpegGetBit(j) != 0)
                            s = bit;
                        else
                            s = -bit;
                    }

                    // advance by r
                    while (k <= j->SpecEnd)
                    {
                        short* p = &data[dezigzag[k++]];
                        if (*p != 0)
                        {
                            if (JpegGetBit(j) != 0)
                                if ((*p & bit) == 0)
                                {
                                    if (*p > 0)
                                        *p += bit;
                                    else
                                        *p -= bit;
                                }
                        }
                        else
                        {
                            if (r == 0)
                            {
                                *p = (short)s;
                                break;
                            }
                            --r;
                        }
                    }
                } while (k <= j->SpecEnd);
            }
        }
        return 1;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // IDCT: stbi__idct_simd (the kernel the SSE2 build uses). It matches the generic stbi__idct_block for in-range
    // coefficients, but its 16-bit adds wrap, its column-pass results saturate to int16 and it has no DC-only
    // shortcut, so for extreme (corrupt) coefficients it differs from the scalar kernel; both of the implementations
    // below reproduce the SSE2 arithmetic exactly.

    private static int F2F(float x) => (int)(x * 4096 + 0.5);

    private static readonly short Rot0_0a = (short)F2F(0.5411961f), Rot0_0b = (short)(F2F(0.5411961f) + F2F(-1.847759065f));
    private static readonly short Rot0_1a = (short)(F2F(0.5411961f) + F2F(0.765366865f)), Rot0_1b = (short)F2F(0.5411961f);
    private static readonly short Rot1_0a = (short)(F2F(1.175875602f) + F2F(-0.899976223f)), Rot1_0b = (short)F2F(1.175875602f);
    private static readonly short Rot1_1a = (short)F2F(1.175875602f), Rot1_1b = (short)(F2F(1.175875602f) + F2F(-2.562915447f));
    private static readonly short Rot2_0a = (short)(F2F(-1.961570560f) + F2F(0.298631336f)), Rot2_0b = (short)F2F(-1.961570560f);
    private static readonly short Rot2_1a = (short)F2F(-1.961570560f), Rot2_1b = (short)(F2F(-1.961570560f) + F2F(3.072711026f));
    private static readonly short Rot3_0a = (short)(F2F(-0.390180644f) + F2F(2.053119869f)), Rot3_0b = (short)F2F(-0.390180644f);
    private static readonly short Rot3_1a = (short)F2F(-0.390180644f), Rot3_1b = (short)(F2F(-0.390180644f) + F2F(1.501321110f));

    private const int IdctBias0 = 512;
    private const int IdctBias1 = 65536 + (128 << 17);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void IdctBlock(byte* output, int outStride, short* data)
    {
        if (Sse2.IsSupported) IdctSse2(output, outStride, data);
        else IdctSimdScalar(output, outStride, data);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static short Sat16(int v) => (short)Math.Clamp(v, short.MinValue, short.MaxValue);

    // One 1D pass of stbi__idct_simd's dct_pass on one lane: in[k] = row k of the lane, out[k] = packed row k.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void IdctPassLane(short r0, short r1, short r2, short r3, short r4, short r5, short r6, short r7,
        int bias, int shift, short* o, int ostep)
    {
        unchecked
        {
            // even part
            int t2e = r2 * Rot0_0a + r6 * Rot0_0b;
            int t3e = r2 * Rot0_1a + r6 * Rot0_1b;
            short sum04 = (short)(r0 + r4);
            short dif04 = (short)(r0 - r4);
            int t0e = sum04 << 12;
            int t1e = dif04 << 12;
            int x0 = t0e + t3e;
            int x3 = t0e - t3e;
            int x1 = t1e + t2e;
            int x2 = t1e - t2e;
            // odd part
            int y0o = r7 * Rot2_0a + r3 * Rot2_0b;
            int y2o = r7 * Rot2_1a + r3 * Rot2_1b;
            int y1o = r5 * Rot3_0a + r1 * Rot3_0b;
            int y3o = r5 * Rot3_1a + r1 * Rot3_1b;
            short sum17 = (short)(r1 + r7);
            short sum35 = (short)(r3 + r5);
            int y4o = sum17 * Rot1_0a + sum35 * Rot1_0b;
            int y5o = sum17 * Rot1_1a + sum35 * Rot1_1b;
            int x4 = y0o + y4o;
            int x5 = y1o + y5o;
            int x6 = y2o + y5o;
            int x7 = y3o + y4o;
            // butterflies, bias, shift and pack (saturating)
            o[0 * ostep] = Sat16((x0 + bias + x7) >> shift);
            o[7 * ostep] = Sat16((x0 + bias - x7) >> shift);
            o[1 * ostep] = Sat16((x1 + bias + x6) >> shift);
            o[6 * ostep] = Sat16((x1 + bias - x6) >> shift);
            o[2 * ostep] = Sat16((x2 + bias + x5) >> shift);
            o[5 * ostep] = Sat16((x2 + bias - x5) >> shift);
            o[3 * ostep] = Sat16((x3 + bias + x4) >> shift);
            o[4 * ostep] = Sat16((x3 + bias - x4) >> shift);
        }
    }

    // Scalar emulation of stbi__idct_simd (for hardware without SSE2), lane by lane.
    internal static void IdctSimdScalar(byte* output, int outStride, short* data)
    {
        short* tmp = stackalloc short[64];
        short* row = stackalloc short[8];
        // column pass: lane c of row k is data[k*8+c]; result stays in [k*8+c]
        for (int c = 0; c < 8; ++c)
        {
            short* d = data + c;
            IdctPassLane(d[0], d[8], d[16], d[24], d[32], d[40], d[48], d[56], IdctBias0, 10, tmp + c, 8);
        }
        // (transpose) row pass: lane l takes row l of the column-pass result; result k is output pixel (l, k)
        for (int l = 0; l < 8; ++l)
        {
            short* t = tmp + l * 8;
            IdctPassLane(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], IdctBias1, 17, row, 1);
            byte* o = output + l * outStride;
            for (int k = 0; k < 8; ++k) o[k] = (byte)Math.Clamp((int)row[k], 0, 255); // packus
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<short> DctConst(short x, short y) => Vector128.Create(x, y, x, y, x, y, x, y);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void IdctSse2(byte* output, int outStride, short* data)
    {
        Vector128<short> rot0_0 = DctConst(Rot0_0a, Rot0_0b);
        Vector128<short> rot0_1 = DctConst(Rot0_1a, Rot0_1b);
        Vector128<short> rot1_0 = DctConst(Rot1_0a, Rot1_0b);
        Vector128<short> rot1_1 = DctConst(Rot1_1a, Rot1_1b);
        Vector128<short> rot2_0 = DctConst(Rot2_0a, Rot2_0b);
        Vector128<short> rot2_1 = DctConst(Rot2_1a, Rot2_1b);
        Vector128<short> rot3_0 = DctConst(Rot3_0a, Rot3_0b);
        Vector128<short> rot3_1 = DctConst(Rot3_1a, Rot3_1b);

        Vector128<short> row0 = Sse2.LoadVector128(data + 0 * 8);
        Vector128<short> row1 = Sse2.LoadVector128(data + 1 * 8);
        Vector128<short> row2 = Sse2.LoadVector128(data + 2 * 8);
        Vector128<short> row3 = Sse2.LoadVector128(data + 3 * 8);
        Vector128<short> row4 = Sse2.LoadVector128(data + 4 * 8);
        Vector128<short> row5 = Sse2.LoadVector128(data + 5 * 8);
        Vector128<short> row6 = Sse2.LoadVector128(data + 6 * 8);
        Vector128<short> row7 = Sse2.LoadVector128(data + 7 * 8);

        // column pass
        DctPass(ref row0, ref row1, ref row2, ref row3, ref row4, ref row5, ref row6, ref row7,
            Vector128.Create(IdctBias0), 10, rot0_0, rot0_1, rot1_0, rot1_1, rot2_0, rot2_1, rot3_0, rot3_1);

        // 16bit 8x8 transpose
        Interleave16(ref row0, ref row4);
        Interleave16(ref row1, ref row5);
        Interleave16(ref row2, ref row6);
        Interleave16(ref row3, ref row7);
        Interleave16(ref row0, ref row2);
        Interleave16(ref row1, ref row3);
        Interleave16(ref row4, ref row6);
        Interleave16(ref row5, ref row7);
        Interleave16(ref row0, ref row1);
        Interleave16(ref row2, ref row3);
        Interleave16(ref row4, ref row5);
        Interleave16(ref row6, ref row7);

        // row pass
        DctPass(ref row0, ref row1, ref row2, ref row3, ref row4, ref row5, ref row6, ref row7,
            Vector128.Create(IdctBias1), 17, rot0_0, rot0_1, rot1_0, rot1_1, rot2_0, rot2_1, rot3_0, rot3_1);

        // pack
        Vector128<byte> p0 = Sse2.PackUnsignedSaturate(row0, row1);
        Vector128<byte> p1 = Sse2.PackUnsignedSaturate(row2, row3);
        Vector128<byte> p2 = Sse2.PackUnsignedSaturate(row4, row5);
        Vector128<byte> p3 = Sse2.PackUnsignedSaturate(row6, row7);

        // 8bit 8x8 transpose
        Interleave8(ref p0, ref p2);
        Interleave8(ref p1, ref p3);
        Interleave8(ref p0, ref p1);
        Interleave8(ref p2, ref p3);
        Interleave8(ref p0, ref p2);
        Interleave8(ref p1, ref p3);

        // store
        Sse2.StoreScalar((long*)output, p0.AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, Sse2.Shuffle(p0.AsInt32(), 0x4e).AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, p2.AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, Sse2.Shuffle(p2.AsInt32(), 0x4e).AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, p1.AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, Sse2.Shuffle(p1.AsInt32(), 0x4e).AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, p3.AsInt64()); output += outStride;
        Sse2.StoreScalar((long*)output, Sse2.Shuffle(p3.AsInt32(), 0x4e).AsInt64());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Interleave16(ref Vector128<short> a, ref Vector128<short> b)
    {
        Vector128<short> tmp = a;
        a = Sse2.UnpackLow(a, b);
        b = Sse2.UnpackHigh(tmp, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Interleave8(ref Vector128<byte> a, ref Vector128<byte> b)
    {
        Vector128<byte> tmp = a;
        a = Sse2.UnpackLow(a, b);
        b = Sse2.UnpackHigh(tmp, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DctRot(Vector128<short> x, Vector128<short> y, Vector128<short> c0, Vector128<short> c1,
        out Vector128<int> out0L, out Vector128<int> out0H, out Vector128<int> out1L, out Vector128<int> out1H)
    {
        Vector128<short> lo = Sse2.UnpackLow(x, y);
        Vector128<short> hi = Sse2.UnpackHigh(x, y);
        out0L = Sse2.MultiplyAddAdjacent(lo, c0);
        out0H = Sse2.MultiplyAddAdjacent(hi, c0);
        out1L = Sse2.MultiplyAddAdjacent(lo, c1);
        out1H = Sse2.MultiplyAddAdjacent(hi, c1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DctBfly32o(out Vector128<short> out0, out Vector128<short> out1, Vector128<int> aL,
        Vector128<int> aH, Vector128<int> bL, Vector128<int> bH, Vector128<int> bias, [ConstantExpected] byte s)
    {
        Vector128<int> abiasedL = Sse2.Add(aL, bias);
        Vector128<int> abiasedH = Sse2.Add(aH, bias);
        Vector128<int> sumL = Sse2.Add(abiasedL, bL);
        Vector128<int> sumH = Sse2.Add(abiasedH, bH);
        Vector128<int> difL = Sse2.Subtract(abiasedL, bL);
        Vector128<int> difH = Sse2.Subtract(abiasedH, bH);
        out0 = Sse2.PackSignedSaturate(Sse2.ShiftRightArithmetic(sumL, s), Sse2.ShiftRightArithmetic(sumH, s));
        out1 = Sse2.PackSignedSaturate(Sse2.ShiftRightArithmetic(difL, s), Sse2.ShiftRightArithmetic(difH, s));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DctPass(ref Vector128<short> row0, ref Vector128<short> row1, ref Vector128<short> row2,
        ref Vector128<short> row3, ref Vector128<short> row4, ref Vector128<short> row5, ref Vector128<short> row6,
        ref Vector128<short> row7, Vector128<int> bias, [ConstantExpected] byte shift,
        Vector128<short> rot0_0, Vector128<short> rot0_1, Vector128<short> rot1_0, Vector128<short> rot1_1,
        Vector128<short> rot2_0, Vector128<short> rot2_1, Vector128<short> rot3_0, Vector128<short> rot3_1)
    {
        // even part
        DctRot(row2, row6, rot0_0, rot0_1, out var t2eL, out var t2eH, out var t3eL, out var t3eH);
        Vector128<short> sum04 = Sse2.Add(row0, row4);
        Vector128<short> dif04 = Sse2.Subtract(row0, row4);
        Vector128<int> t0eL = Sse2.ShiftRightArithmetic(Sse2.UnpackLow(Vector128<short>.Zero, sum04).AsInt32(), 4);
        Vector128<int> t0eH = Sse2.ShiftRightArithmetic(Sse2.UnpackHigh(Vector128<short>.Zero, sum04).AsInt32(), 4);
        Vector128<int> t1eL = Sse2.ShiftRightArithmetic(Sse2.UnpackLow(Vector128<short>.Zero, dif04).AsInt32(), 4);
        Vector128<int> t1eH = Sse2.ShiftRightArithmetic(Sse2.UnpackHigh(Vector128<short>.Zero, dif04).AsInt32(), 4);
        Vector128<int> x0L = Sse2.Add(t0eL, t3eL), x0H = Sse2.Add(t0eH, t3eH);
        Vector128<int> x3L = Sse2.Subtract(t0eL, t3eL), x3H = Sse2.Subtract(t0eH, t3eH);
        Vector128<int> x1L = Sse2.Add(t1eL, t2eL), x1H = Sse2.Add(t1eH, t2eH);
        Vector128<int> x2L = Sse2.Subtract(t1eL, t2eL), x2H = Sse2.Subtract(t1eH, t2eH);
        // odd part
        DctRot(row7, row3, rot2_0, rot2_1, out var y0oL, out var y0oH, out var y2oL, out var y2oH);
        DctRot(row5, row1, rot3_0, rot3_1, out var y1oL, out var y1oH, out var y3oL, out var y3oH);
        Vector128<short> sum17 = Sse2.Add(row1, row7);
        Vector128<short> sum35 = Sse2.Add(row3, row5);
        DctRot(sum17, sum35, rot1_0, rot1_1, out var y4oL, out var y4oH, out var y5oL, out var y5oH);
        Vector128<int> x4L = Sse2.Add(y0oL, y4oL), x4H = Sse2.Add(y0oH, y4oH);
        Vector128<int> x5L = Sse2.Add(y1oL, y5oL), x5H = Sse2.Add(y1oH, y5oH);
        Vector128<int> x6L = Sse2.Add(y2oL, y5oL), x6H = Sse2.Add(y2oH, y5oH);
        Vector128<int> x7L = Sse2.Add(y3oL, y4oL), x7H = Sse2.Add(y3oH, y4oH);
        DctBfly32o(out row0, out row7, x0L, x0H, x7L, x7H, bias, shift);
        DctBfly32o(out row1, out row6, x1L, x1H, x6L, x6H, bias, shift);
        DctBfly32o(out row2, out row5, x2L, x2H, x5L, x5H, bias, shift);
        DctBfly32o(out row3, out row4, x3L, x3H, x4L, x4H, bias, shift);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Markers, headers, entropy-coded data

    private const int MarkerNone = 0xff; // STBI__MARKER_none

    private static byte GetMarker(Jpeg* j)
    {
        byte x;
        if (j->Marker != MarkerNone)
        {
            x = j->Marker;
            j->Marker = MarkerNone;
            return x;
        }
        x = Get8(j->S);
        if (x != 0xff) return MarkerNone;
        while (x == 0xff)
            x = Get8(j->S); // consume repeated 0xff fill bytes
        return x;
    }

    private static bool IsRestart(int x) => x >= 0xd0 && x <= 0xd7;

    // after a restart interval, stbi__jpeg_reset the entropy decoder and the dc prediction
    private static void JpegReset(Jpeg* j)
    {
        j->CodeBits = 0;
        j->CodeBuffer = 0;
        j->NoMore = 0;
        j->ImgComp[0].DcPred = j->ImgComp[1].DcPred = j->ImgComp[2].DcPred = j->ImgComp[3].DcPred = 0;
        j->Marker = MarkerNone;
        j->Todo = j->RestartInterval != 0 ? j->RestartInterval : 0x7fffffff;
        j->EobRun = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int ParseEntropyCodedData(Jpeg* z)
    {
        JpegReset(z);
        if (z->Progressive == 0)
        {
            short* data = stackalloc short[64];
            if (z->ScanN == 1)
            {
                int n = z->Order[0];
                JpegComp* comp = &z->ImgComp[n];
                // non-interleaved data, we just need to process one block at a time, in trivial scanline order
                int w = (comp->X + 7) >> 3;
                int h = (comp->Y + 7) >> 3;
                for (int j = 0; j < h; ++j)
                {
                    for (int i = 0; i < w; ++i)
                    {
                        int ha = comp->Ha;
                        if (JpegDecodeBlock(z, data, z->HuffDc + comp->Hd, z->HuffAc + ha, z->FastAc + ha * (1 << FastBits), n, z->Dequant + comp->Tq * 64) == 0) return 0;
                        IdctBlock(comp->Data + comp->W2 * j * 8 + i * 8, comp->W2, data);
                        // every data block is an MCU, so countdown the restart interval
                        if (--z->Todo <= 0)
                        {
                            if (z->CodeBits < 24) GrowBufferUnsafe(z);
                            // if it's NOT a restart, then just bail, so we get corrupt data rather than no data
                            if (!IsRestart(z->Marker)) return 1;
                            JpegReset(z);
                        }
                    }
                }
                return 1;
            }
            else
            {
                // interleaved
                for (int j = 0; j < z->ImgMcuY; ++j)
                {
                    for (int i = 0; i < z->ImgMcuX; ++i)
                    {
                        // scan an interleaved mcu... process scan_n components in order
                        for (int k = 0; k < z->ScanN; ++k)
                        {
                            int n = z->Order[k];
                            JpegComp* comp = &z->ImgComp[n];
                            // scan out an mcu's worth of this component
                            for (int y = 0; y < comp->V; ++y)
                            {
                                for (int x = 0; x < comp->H; ++x)
                                {
                                    int x2 = (i * comp->H + x) * 8;
                                    int y2 = (j * comp->V + y) * 8;
                                    int ha = comp->Ha;
                                    if (JpegDecodeBlock(z, data, z->HuffDc + comp->Hd, z->HuffAc + ha, z->FastAc + ha * (1 << FastBits), n, z->Dequant + comp->Tq * 64) == 0) return 0;
                                    IdctBlock(comp->Data + comp->W2 * y2 + x2, comp->W2, data);
                                }
                            }
                        }
                        // after all interleaved components, that's an interleaved MCU, so now count down the restart interval
                        if (--z->Todo <= 0)
                        {
                            if (z->CodeBits < 24) GrowBufferUnsafe(z);
                            if (!IsRestart(z->Marker)) return 1;
                            JpegReset(z);
                        }
                    }
                }
                return 1;
            }
        }
        else
        {
            if (z->ScanN == 1)
            {
                int n = z->Order[0];
                JpegComp* comp = &z->ImgComp[n];
                int w = (comp->X + 7) >> 3;
                int h = (comp->Y + 7) >> 3;
                for (int j = 0; j < h; ++j)
                {
                    for (int i = 0; i < w; ++i)
                    {
                        short* data = comp->Coeff + 64 * (i + j * comp->CoeffW);
                        if (z->SpecStart == 0)
                        {
                            if (JpegDecodeBlockProgDc(z, data, &z->HuffDc[comp->Hd], n) == 0)
                                return 0;
                        }
                        else
                        {
                            int ha = comp->Ha;
                            if (JpegDecodeBlockProgAc(z, data, &z->HuffAc[ha], z->FastAc + ha * (1 << FastBits)) == 0)
                                return 0;
                        }
                        // every data block is an MCU, so countdown the restart interval
                        if (--z->Todo <= 0)
                        {
                            if (z->CodeBits < 24) GrowBufferUnsafe(z);
                            if (!IsRestart(z->Marker)) return 1;
                            JpegReset(z);
                        }
                    }
                }
                return 1;
            }
            else
            {
                // interleaved
                for (int j = 0; j < z->ImgMcuY; ++j)
                {
                    for (int i = 0; i < z->ImgMcuX; ++i)
                    {
                        for (int k = 0; k < z->ScanN; ++k)
                        {
                            int n = z->Order[k];
                            JpegComp* comp = &z->ImgComp[n];
                            for (int y = 0; y < comp->V; ++y)
                            {
                                for (int x = 0; x < comp->H; ++x)
                                {
                                    int x2 = i * comp->H + x;
                                    int y2 = j * comp->V + y;
                                    short* data = comp->Coeff + 64 * (x2 + y2 * comp->CoeffW);
                                    if (JpegDecodeBlockProgDc(z, data, &z->HuffDc[comp->Hd], n) == 0)
                                        return 0;
                                }
                            }
                        }
                        if (--z->Todo <= 0)
                        {
                            if (z->CodeBits < 24) GrowBufferUnsafe(z);
                            if (!IsRestart(z->Marker)) return 1;
                            JpegReset(z);
                        }
                    }
                }
                return 1;
            }
        }
    }

    private static void JpegDequantize(short* data, ushort* dequant)
    {
        for (int i = 0; i < 64; ++i)
            data[i] = (short)(data[i] * dequant[i]);
    }

    private static void JpegFinish(Jpeg* z)
    {
        if (z->Progressive != 0)
        {
            // dequantize and idct the data
            for (int n = 0; n < z->S->ImgN; ++n)
            {
                JpegComp* comp = &z->ImgComp[n];
                int w = (comp->X + 7) >> 3;
                int h = (comp->Y + 7) >> 3;
                for (int j = 0; j < h; ++j)
                {
                    for (int i = 0; i < w; ++i)
                    {
                        short* data = comp->Coeff + 64 * (i + j * comp->CoeffW);
                        JpegDequantize(data, z->Dequant + comp->Tq * 64);
                        IdctBlock(comp->Data + comp->W2 * j * 8 + i * 8, comp->W2, data);
                    }
                }
            }
        }
    }

    private static int ProcessMarker(Jpeg* z, int m)
    {
        int L;
        switch (m)
        {
            case MarkerNone: // no marker found
                return Err("expected marker");

            case 0xDD: // DRI - specify restart interval
                if (Get16BE(z->S) != 4) return Err("bad DRI len");
                z->RestartInterval = Get16BE(z->S);
                return 1;

            case 0xDB: // DQT - define quantization table
                L = Get16BE(z->S) - 2;
                while (L > 0)
                {
                    int q = Get8(z->S);
                    int p = q >> 4, sixteen = p != 0 ? 1 : 0;
                    int t = q & 15;
                    if (p != 0 && p != 1) return Err("bad DQT type");
                    if (t > 3) return Err("bad DQT table");

                    for (int i = 0; i < 64; ++i)
                        z->Dequant[t * 64 + JpegDezigzag[i]] = (ushort)(sixteen != 0 ? Get16BE(z->S) : Get8(z->S));
                    L -= sixteen != 0 ? 129 : 65;
                }
                return L == 0 ? 1 : 0;

            case 0xC4: // DHT - define huffman table
                L = Get16BE(z->S) - 2;
                int* sizes = stackalloc int[16];
                while (L > 0)
                {
                    byte* v;
                    int i, n = 0;
                    int q = Get8(z->S);
                    int tc = q >> 4;
                    int th = q & 15;
                    if (tc > 1 || th > 3) return Err("bad DHT header");
                    for (i = 0; i < 16; ++i)
                    {
                        sizes[i] = Get8(z->S);
                        n += sizes[i];
                    }
                    if (n > 256) return Err("bad DHT header"); // Loop over i < n would write past end of values!
                    L -= 17;
                    if (tc == 0)
                    {
                        if (BuildHuffman(z->HuffDc + th, sizes) == 0) return 0;
                        v = z->HuffDc[th].Values;
                    }
                    else
                    {
                        if (BuildHuffman(z->HuffAc + th, sizes) == 0) return 0;
                        v = z->HuffAc[th].Values;
                    }
                    for (i = 0; i < n; ++i)
                        v[i] = Get8(z->S);
                    if (tc != 0)
                        BuildFastAc(z->FastAc + th * (1 << FastBits), z->HuffAc + th);
                    L -= n;
                }
                return L == 0 ? 1 : 0;
        }

        // check for comment block or APP blocks
        if ((m >= 0xE0 && m <= 0xEF) || m == 0xFE)
        {
            L = Get16BE(z->S);
            if (L < 2)
            {
                if (m == 0xFE)
                    return Err("bad COM len");
                else
                    return Err("bad APP len");
            }
            L -= 2;

            if (m == 0xE0 && L >= 5)
            {
                // JFIF APP0 segment
                ReadOnlySpan<byte> tag = "JFIF\0"u8;
                bool ok = true;
                for (int i = 0; i < 5; ++i)
                    if (Get8(z->S) != tag[i])
                        ok = false;
                L -= 5;
                if (ok)
                    z->Jfif = 1;
            }
            else if (m == 0xEE && L >= 12)
            {
                // Adobe APP14 segment
                ReadOnlySpan<byte> tag = "Adobe\0"u8;
                bool ok = true;
                for (int i = 0; i < 6; ++i)
                    if (Get8(z->S) != tag[i])
                        ok = false;
                L -= 6;
                if (ok)
                {
                    Get8(z->S); // version
                    Get16BE(z->S); // flags0
                    Get16BE(z->S); // flags1
                    z->App14ColorTransform = Get8(z->S); // color transform
                    L -= 6;
                }
            }

            Skip(z->S, L);
            return 1;
        }

        return Err("unknown marker");
    }

    // after we see SOS
    private static int ProcessScanHeader(Jpeg* z)
    {
        int Ls = Get16BE(z->S);
        z->ScanN = Get8(z->S);
        if (z->ScanN < 1 || z->ScanN > 4 || z->ScanN > z->S->ImgN) return Err("bad SOS component count");
        if (Ls != 6 + 2 * z->ScanN) return Err("bad SOS len");
        for (int i = 0; i < z->ScanN; ++i)
        {
            int id = Get8(z->S), which;
            int q = Get8(z->S);
            for (which = 0; which < z->S->ImgN; ++which)
                if (z->ImgComp[which].Id == id)
                    break;
            if (which == z->S->ImgN) return 0; // no match
            z->ImgComp[which].Hd = q >> 4; if (z->ImgComp[which].Hd > 3) return Err("bad DC huff");
            z->ImgComp[which].Ha = q & 15; if (z->ImgComp[which].Ha > 3) return Err("bad AC huff");
            z->Order[i] = which;
        }

        {
            z->SpecStart = Get8(z->S);
            z->SpecEnd = Get8(z->S); // should be 63, but might be 0
            int aa = Get8(z->S);
            z->SuccHigh = aa >> 4;
            z->SuccLow = aa & 15;
            if (z->Progressive != 0)
            {
                if (z->SpecStart > 63 || z->SpecEnd > 63 || z->SpecStart > z->SpecEnd || z->SuccHigh > 13 || z->SuccLow > 13)
                    return Err("bad SOS");
            }
            else
            {
                if (z->SpecStart != 0) return Err("bad SOS");
                if (z->SuccHigh != 0 || z->SuccLow != 0) return Err("bad SOS");
                z->SpecEnd = 63;
            }
        }

        return 1;
    }

    private static int FreeJpegComponents(Jpeg* z, int ncomp, int why)
    {
        for (int i = 0; i < ncomp; ++i)
        {
            JpegComp* c = &z->ImgComp[i];
            if (c->RawData != null)
            {
                Free(c->RawData);
                c->RawData = null;
                c->Data = null;
            }
            if (c->RawCoeff != null)
            {
                Free(c->RawCoeff);
                c->RawCoeff = null;
                c->Coeff = null;
            }
            if (c->Linebuf != null)
            {
                Free(c->Linebuf);
                c->Linebuf = null;
            }
        }
        return why;
    }

    private const int ScanLoad = 0, ScanType = 1, ScanHeader = 2; // STBI__SCAN_*

    private static int ProcessFrameHeader(Jpeg* z, int scan)
    {
        Context* s = z->S;
        int Lf, p, i, q, hMax = 1, vMax = 1, c;
        Lf = Get16BE(s); if (Lf < 11) return Err("bad SOF len"); // JPEG
        p = Get8(s); if (p != 8) return Err("only 8-bit"); // JPEG baseline
        s->ImgY = (uint)Get16BE(s); if (s->ImgY == 0) return Err("no header height"); // Legal, but we don't handle it--but neither does IJG
        s->ImgX = (uint)Get16BE(s); if (s->ImgX == 0) return Err("0 width"); // JPEG requires
        if (s->ImgY > MaxDimensions) return Err("too large");
        if (s->ImgX > MaxDimensions) return Err("too large");
        c = Get8(s);
        if (c != 3 && c != 1 && c != 4) return Err("bad component count");
        s->ImgN = c;
        for (i = 0; i < c; ++i)
        {
            z->ImgComp[i].Data = null;
            z->ImgComp[i].Linebuf = null;
        }

        if (Lf != 8 + 3 * s->ImgN) return Err("bad SOF len");

        z->Rgb = 0;
        ReadOnlySpan<byte> rgb = "RGB"u8;
        for (i = 0; i < s->ImgN; ++i)
        {
            z->ImgComp[i].Id = Get8(s);
            if (s->ImgN == 3 && z->ImgComp[i].Id == rgb[i])
                ++z->Rgb;
            q = Get8(s);
            z->ImgComp[i].H = q >> 4; if (z->ImgComp[i].H == 0 || z->ImgComp[i].H > 4) return Err("bad H");
            z->ImgComp[i].V = q & 15; if (z->ImgComp[i].V == 0 || z->ImgComp[i].V > 4) return Err("bad V");
            z->ImgComp[i].Tq = Get8(s); if (z->ImgComp[i].Tq > 3) return Err("bad TQ");
        }

        if (scan != ScanLoad) return 1;

        if (!Mad3SizesValid((int)s->ImgX, (int)s->ImgY, s->ImgN, 0)) return Err("too large");

        for (i = 0; i < s->ImgN; ++i)
        {
            if (z->ImgComp[i].H > hMax) hMax = z->ImgComp[i].H;
            if (z->ImgComp[i].V > vMax) vMax = z->ImgComp[i].V;
        }

        // check that plane subsampling factors are integer ratios; our resamplers can't deal with fractional ratios
        for (i = 0; i < s->ImgN; ++i)
        {
            if (hMax % z->ImgComp[i].H != 0) return Err("bad H");
            if (vMax % z->ImgComp[i].V != 0) return Err("bad V");
        }

        // compute interleaved mcu info
        z->ImgHMax = hMax;
        z->ImgVMax = vMax;
        z->ImgMcuW = hMax * 8;
        z->ImgMcuH = vMax * 8;
        // these sizes can't be more than 17 bits
        z->ImgMcuX = (int)((s->ImgX + (uint)z->ImgMcuW - 1) / (uint)z->ImgMcuW);
        z->ImgMcuY = (int)((s->ImgY + (uint)z->ImgMcuH - 1) / (uint)z->ImgMcuH);

        for (i = 0; i < s->ImgN; ++i)
        {
            JpegComp* comp = &z->ImgComp[i];
            // number of effective pixels (e.g. for non-interleaved MCU)
            comp->X = (int)((s->ImgX * (uint)comp->H + (uint)hMax - 1) / (uint)hMax);
            comp->Y = (int)((s->ImgY * (uint)comp->V + (uint)vMax - 1) / (uint)vMax);
            // to simplify generation, we'll allocate enough memory to decode the bogus oversized data from using
            // interleaved MCUs and their big blocks (e.g. a 16x16 iMCU on an image of width 33); we won't discard
            // the extra data until colorspace conversion
            comp->W2 = z->ImgMcuX * comp->H * 8;
            comp->H2 = z->ImgMcuY * comp->V * 8;
            comp->Coeff = null;
            comp->RawCoeff = null;
            comp->Linebuf = null;
            comp->RawData = MallocMad2(comp->W2, comp->H2, 15);
            if (comp->RawData == null)
                return FreeJpegComponents(z, i + 1, Err("outofmem"));
            // align blocks for idct using mmx/sse
            comp->Data = (byte*)(((nuint)comp->RawData + 15) & ~(nuint)15);
            if (z->Progressive != 0)
            {
                // w2, h2 are multiples of 8 (see above)
                comp->CoeffW = comp->W2 / 8;
                comp->CoeffH = comp->H2 / 8;
                comp->RawCoeff = MallocMad3(comp->W2, comp->H2, sizeof(short), 15);
                if (comp->RawCoeff == null)
                    return FreeJpegComponents(z, i + 1, Err("outofmem"));
                comp->Coeff = (short*)(((nuint)comp->RawCoeff + 15) & ~(nuint)15);
            }
        }

        return 1;
    }

    private static bool IsDnl(int x) => x == 0xdc;
    private static bool IsSoi(int x) => x == 0xd8;
    private static bool IsEoi(int x) => x == 0xd9;
    private static bool IsSof(int x) => x == 0xc0 || x == 0xc1 || x == 0xc2;
    private static bool IsSos(int x) => x == 0xda;
    private static bool IsSofProgressive(int x) => x == 0xc2;

    private static int DecodeJpegHeader(Jpeg* z, int scan)
    {
        int m;
        z->Jfif = 0;
        z->App14ColorTransform = -1; // valid values are 0,1,2
        z->Marker = MarkerNone; // initialize cached marker to empty
        m = GetMarker(z);
        if (!IsSoi(m)) return Err("no SOI");
        if (scan == ScanType) return 1;
        m = GetMarker(z);
        while (!IsSof(m))
        {
            if (ProcessMarker(z, m) == 0) return 0;
            m = GetMarker(z);
            while (m == MarkerNone)
            {
                // some files have extra padding after their blocks, so ok, we'll scan
                if (AtEof(z->S)) return Err("no SOF");
                m = GetMarker(z);
            }
        }
        z->Progressive = IsSofProgressive(m) ? 1 : 0;
        if (ProcessFrameHeader(z, scan) == 0) return 0;
        return 1;
    }

    private static byte SkipJpegJunkAtEnd(Jpeg* j)
    {
        // some JPEGs have junk at end, skip over it but if we find what looks like a valid marker, resume there
        while (!AtEof(j->S))
        {
            byte x = Get8(j->S);
            while (x == 0xff)
            {
                // might be a marker
                if (AtEof(j->S)) return MarkerNone;
                x = Get8(j->S);
                if (x != 0x00 && x != 0xff)
                {
                    // not a stuffed zero or lead-in to another marker, looks like an actual marker, return it
                    return x;
                }
                // stuffed zero has x=0 now which ends the loop, meaning we go back to regular scan loop.
                // repeated 0xff keeps trying to read the next byte of the marker.
            }
        }
        return MarkerNone;
    }

    // decode image to YCbCr format
    private static int DecodeJpegImage(Jpeg* j)
    {
        int m;
        for (m = 0; m < 4; m++)
        {
            j->ImgComp[m].RawData = null;
            j->ImgComp[m].RawCoeff = null;
        }
        j->RestartInterval = 0;
        if (DecodeJpegHeader(j, ScanLoad) == 0) return 0;
        m = GetMarker(j);
        while (!IsEoi(m))
        {
            if (IsSos(m))
            {
                if (ProcessScanHeader(j) == 0) return 0;
                if (ParseEntropyCodedData(j) == 0) return 0;
                if (j->Marker == MarkerNone)
                {
                    j->Marker = SkipJpegJunkAtEnd(j);
                    // if we reach eof without hitting a marker, stbi__get_marker() below will fail and we'll eventually return 0
                }
                m = GetMarker(j);
                if (IsRestart(m))
                    m = GetMarker(j);
            }
            else if (IsDnl(m))
            {
                int Ld = Get16BE(j->S);
                uint NL = (uint)Get16BE(j->S);
                if (Ld != 4) return Err("bad DNL len");
                if (NL != j->S->ImgY) return Err("bad DNL height");
                m = GetMarker(j);
            }
            else
            {
                if (ProcessMarker(j, m) == 0) return 1;
                m = GetMarker(j);
            }
        }
        if (j->Progressive != 0)
            JpegFinish(j);
        return 1;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // static jfif-centered resampling (across block boundaries)

    private static byte Div4(int x) => (byte)(x >> 2);
    private static byte Div16(int x) => (byte)(x >> 4);

    private static byte* ResampleRowV2(byte* output, byte* inNear, byte* inFar, int w)
    {
        // need to generate two samples vertically for every one in input
        for (int i = 0; i < w; ++i)
            output[i] = Div4(3 * inNear[i] + inFar[i] + 2);
        return output;
    }

    private static byte* ResampleRowH2(byte* output, byte* inNear, int w)
    {
        // need to generate two samples horizontally for every one in input
        int i;
        byte* input = inNear;

        if (w == 1)
        {
            // if only one sample, can't do any interpolation
            output[0] = output[1] = input[0];
            return output;
        }

        output[0] = input[0];
        output[1] = Div4(input[0] * 3 + input[1] + 2);
        for (i = 1; i < w - 1; ++i)
        {
            int n = 3 * input[i] + 2;
            output[i * 2 + 0] = Div4(n + input[i - 1]);
            output[i * 2 + 1] = Div4(n + input[i + 1]);
        }
        output[i * 2 + 0] = Div4(input[w - 2] * 3 + input[w - 1] + 2);
        output[i * 2 + 1] = input[w - 1];

        return output;
    }

    // Port note: stbi__resample_row_hv_2_simd (the SSE2 build's kernel) computes, for 8 pixels at a time, exactly the
    // values of the scalar stbi__resample_row_hv_2 (3*a + b + 8 >> 4 in 16-bit lanes that cannot overflow, with the
    // same boundary handling), so the scalar loop is ported.
    private static byte* ResampleRowHv2(byte* output, byte* inNear, byte* inFar, int w)
    {
        // need to generate 2x2 samples for every one in input
        int i, t0, t1;
        if (w == 1)
        {
            output[0] = output[1] = Div4(3 * inNear[0] + inFar[0] + 2);
            return output;
        }

        t1 = 3 * inNear[0] + inFar[0];
        output[0] = Div4(t1 + 2);
        for (i = 1; i < w; ++i)
        {
            t0 = t1;
            t1 = 3 * inNear[i] + inFar[i];
            output[i * 2 - 1] = Div16(3 * t0 + t1 + 8);
            output[i * 2] = Div16(3 * t1 + t0 + 8);
        }
        output[w * 2 - 1] = Div4(t1 + 2);

        return output;
    }

    private static byte* ResampleRowGeneric(byte* output, byte* inNear, int w, int hs)
    {
        // resample with nearest-neighbor
        for (int i = 0; i < w; ++i)
            for (int j = 0; j < hs; ++j)
                output[i * hs + j] = inNear[i];
        return output;
    }

    // this is a reduced-precision calculation of YCbCr-to-RGB introduced to make sure the code produces the same
    // results in both SIMD and scalar
    private static int Float2Fixed(float x) => ((int)(x * 4096.0f + 0.5f)) << 8;

    private static readonly int CrR = Float2Fixed(1.40200f);
    private static readonly int CrG = -Float2Fixed(0.71414f);
    private static readonly int CbG = -Float2Fixed(0.34414f);
    private static readonly int CbB = Float2Fixed(1.77200f);

    // Port note: the SSE2 build runs stbi__YCbCr_to_RGB_simd, whose step == 4 loop (mulhi on cr/cb << 8, y*16 + 8,
    // >> 4, packus) yields exactly the scalar fixed-point results: floor((C*c + 4096*y + 2048) / 4096) for R and B,
    // and for G the extra flooring of the Cr product at 1/256 cannot cross a multiple of 4096, as in the scalar
    // `& 0xffff0000` on the Cb product. So the scalar row conversion is ported for every step.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void YCbCrToRgbRow(byte* output, byte* y, byte* pcb, byte* pcr, int count, int step)
    {
        int crR = CrR, crG = CrG, cbG = CbG, cbB = CbB;
        for (int i = 0; i < count; ++i)
        {
            int yFixed = (y[i] << 20) + (1 << 19); // rounding
            int cr = pcr[i] - 128;
            int cb = pcb[i] - 128;
            int r = yFixed + cr * crR;
            int g = yFixed + (cr * crG) + (int)((uint)(cb * cbG) & 0xffff0000);
            int b = yFixed + cb * cbB;
            r >>= 20;
            g >>= 20;
            b >>= 20;
            if ((uint)r > 255) { if (r < 0) r = 0; else r = 255; }
            if ((uint)g > 255) { if (g < 0) g = 0; else g = 255; }
            if ((uint)b > 255) { if (b < 0) b = 0; else b = 255; }
            output[0] = (byte)r;
            output[1] = (byte)g;
            output[2] = (byte)b;
            output[3] = 255;
            output += step;
        }
    }

    private struct Resample
    {
        public int Kind; // 0: row_1, 1: v_2, 2: h_2, 3: hv_2, 4: generic
        public byte* Line0, Line1;
        public int Hs, Vs;   // expansion factor in each axis
        public int WLores;   // horizontal pixels pre-expansion
        public int YStep;    // how far through vertical expansion we are
        public int YPos;     // which pre-expansion row we're on
    }

    // fast 0..255 * 0..255 => 0..255 rounded multiplication
    private static byte Blinn8x8(byte x, byte y)
    {
        uint t = (uint)(x * y + 128);
        return (byte)((t + (t >> 8)) >> 8);
    }

    private static void CleanupJpeg(Jpeg* j) => FreeJpegComponents(j, j->S->ImgN, 0);

    private static byte* LoadJpegImage(Jpeg* z, int* outX, int* outY, int* comp, int reqComp)
    {
        int n, decodeN;
        bool isRgb;
        z->S->ImgN = 0; // make stbi__cleanup_jpeg safe

        // validate req_comp
        if (reqComp < 0 || reqComp > 4) return ErrPuc("bad req_comp");

        // load a jpeg image from whichever source, but leave in YCbCr format
        if (DecodeJpegImage(z) == 0)
        {
            CleanupJpeg(z);
            return null;
        }

        // determine actual number of components to generate
        n = reqComp != 0 ? reqComp : z->S->ImgN >= 3 ? 3 : 1;

        isRgb = z->S->ImgN == 3 && (z->Rgb == 3 || (z->App14ColorTransform == 0 && z->Jfif == 0));

        if (z->S->ImgN == 3 && n < 3 && !isRgb)
            decodeN = 1;
        else
            decodeN = z->S->ImgN;

        // nothing to do if no components requested; check this now to avoid accessing uninitialized coutput[0] later
        if (decodeN <= 0)
        {
            CleanupJpeg(z);
            return null;
        }

        // resample and color-convert
        byte** coutput = stackalloc byte*[4];
        Resample* resComp = stackalloc Resample[4];
        for (int k = 0; k < 4; ++k) coutput[k] = null;
        uint imgX = z->S->ImgX, imgY = z->S->ImgY;

        for (int k = 0; k < decodeN; ++k)
        {
            Resample* r = &resComp[k];

            // allocate line buffer big enough for upsampling off the edges with upsample factor of 4
            z->ImgComp[k].Linebuf = (byte*)Malloc(imgX + 3);
            if (z->ImgComp[k].Linebuf == null)
            {
                CleanupJpeg(z);
                return ErrPuc("outofmem");
            }

            r->Hs = z->ImgHMax / z->ImgComp[k].H;
            r->Vs = z->ImgVMax / z->ImgComp[k].V;
            r->YStep = r->Vs >> 1;
            r->WLores = (int)((imgX + (uint)r->Hs - 1) / (uint)r->Hs);
            r->YPos = 0;
            r->Line0 = r->Line1 = z->ImgComp[k].Data;

            if (r->Hs == 1 && r->Vs == 1) r->Kind = 0;
            else if (r->Hs == 1 && r->Vs == 2) r->Kind = 1;
            else if (r->Hs == 2 && r->Vs == 1) r->Kind = 2;
            else if (r->Hs == 2 && r->Vs == 2) r->Kind = 3;
            else r->Kind = 4;
        }

        // can't error after this so, this is safe
        byte* output = (byte*)MallocMad3(n, (int)imgX, (int)imgY, 1);
        if (output == null)
        {
            CleanupJpeg(z);
            return ErrPuc("outofmem");
        }

        // now go ahead and resample
        for (uint j = 0; j < imgY; ++j)
        {
            byte* outp = output + n * imgX * j;
            for (int k = 0; k < decodeN; ++k)
            {
                Resample* r = &resComp[k];
                bool yBot = r->YStep >= (r->Vs >> 1);
                byte* inNear = yBot ? r->Line1 : r->Line0;
                byte* inFar = yBot ? r->Line0 : r->Line1;
                byte* lb = z->ImgComp[k].Linebuf;
                coutput[k] = r->Kind switch
                {
                    0 => inNear,
                    1 => ResampleRowV2(lb, inNear, inFar, r->WLores),
                    2 => ResampleRowH2(lb, inNear, r->WLores),
                    3 => ResampleRowHv2(lb, inNear, inFar, r->WLores),
                    _ => ResampleRowGeneric(lb, inNear, r->WLores, r->Hs),
                };
                if (++r->YStep >= r->Vs)
                {
                    r->YStep = 0;
                    r->Line0 = r->Line1;
                    if (++r->YPos < z->ImgComp[k].Y)
                        r->Line1 += z->ImgComp[k].W2;
                }
            }
            byte* outq = outp;
            if (n >= 3)
            {
                byte* y = coutput[0];
                if (z->S->ImgN == 3)
                {
                    if (isRgb)
                    {
                        for (uint i = 0; i < imgX; ++i)
                        {
                            outq[0] = y[i];
                            outq[1] = coutput[1][i];
                            outq[2] = coutput[2][i];
                            outq[3] = 255;
                            outq += n;
                        }
                    }
                    else
                    {
                        YCbCrToRgbRow(outq, y, coutput[1], coutput[2], (int)imgX, n);
                    }
                }
                else if (z->S->ImgN == 4)
                {
                    if (z->App14ColorTransform == 0)
                    {
                        // CMYK
                        for (uint i = 0; i < imgX; ++i)
                        {
                            byte m = coutput[3][i];
                            outq[0] = Blinn8x8(coutput[0][i], m);
                            outq[1] = Blinn8x8(coutput[1][i], m);
                            outq[2] = Blinn8x8(coutput[2][i], m);
                            outq[3] = 255;
                            outq += n;
                        }
                    }
                    else if (z->App14ColorTransform == 2)
                    {
                        // YCCK
                        YCbCrToRgbRow(outq, y, coutput[1], coutput[2], (int)imgX, n);
                        for (uint i = 0; i < imgX; ++i)
                        {
                            byte m = coutput[3][i];
                            outq[0] = Blinn8x8((byte)(255 - outq[0]), m);
                            outq[1] = Blinn8x8((byte)(255 - outq[1]), m);
                            outq[2] = Blinn8x8((byte)(255 - outq[2]), m);
                            outq += n;
                        }
                    }
                    else
                    {
                        // YCbCr + alpha?  Ignore the fourth channel for now
                        YCbCrToRgbRow(outq, y, coutput[1], coutput[2], (int)imgX, n);
                    }
                }
                else
                {
                    for (uint i = 0; i < imgX; ++i)
                    {
                        outq[0] = outq[1] = outq[2] = y[i];
                        outq[3] = 255; // not used if n==3
                        outq += n;
                    }
                }
            }
            else
            {
                if (isRgb)
                {
                    if (n == 1)
                    {
                        for (uint i = 0; i < imgX; ++i)
                            *outq++ = ComputeY(coutput[0][i], coutput[1][i], coutput[2][i]);
                    }
                    else
                    {
                        for (uint i = 0; i < imgX; ++i, outq += 2)
                        {
                            outq[0] = ComputeY(coutput[0][i], coutput[1][i], coutput[2][i]);
                            outq[1] = 255;
                        }
                    }
                }
                else if (z->S->ImgN == 4 && z->App14ColorTransform == 0)
                {
                    for (uint i = 0; i < imgX; ++i)
                    {
                        byte m = coutput[3][i];
                        byte r = Blinn8x8(coutput[0][i], m);
                        byte g = Blinn8x8(coutput[1][i], m);
                        byte b = Blinn8x8(coutput[2][i], m);
                        outq[0] = ComputeY(r, g, b);
                        outq[1] = 255;
                        outq += n;
                    }
                }
                else if (z->S->ImgN == 4 && z->App14ColorTransform == 2)
                {
                    for (uint i = 0; i < imgX; ++i)
                    {
                        outq[0] = Blinn8x8((byte)(255 - coutput[0][i]), coutput[3][i]);
                        outq[1] = 255;
                        outq += n;
                    }
                }
                else
                {
                    byte* y = coutput[0];
                    if (n == 1)
                        for (uint i = 0; i < imgX; ++i) outq[i] = y[i];
                    else
                        for (uint i = 0; i < imgX; ++i) { *outq++ = y[i]; *outq++ = 255; }
                }
            }
        }
        CleanupJpeg(z);
        *outX = (int)imgX;
        *outY = (int)imgY;
        if (comp != null) *comp = z->S->ImgN >= 3 ? 3 : 1; // report original components, not output
        return output;
    }

    private static byte* JpegLoad(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        Jpeg* j = AllocJpeg(s);
        if (j == null) return ErrPuc("outofmem");
        byte* result = LoadJpegImage(j, x, y, comp, reqComp);
        Free(j);
        return result;
    }

    private static int JpegTest(Context* s)
    {
        Jpeg* j = AllocJpeg(s);
        if (j == null) return Err("outofmem");
        int r = DecodeJpegHeader(j, ScanType);
        Rewind(s);
        Free(j);
        return r;
    }

    private static int JpegInfoRaw(Jpeg* j, int* x, int* y, int* comp)
    {
        if (DecodeJpegHeader(j, ScanHeader) == 0)
        {
            Rewind(j->S);
            return 0;
        }
        if (x != null) *x = (int)j->S->ImgX;
        if (y != null) *y = (int)j->S->ImgY;
        if (comp != null) *comp = j->S->ImgN >= 3 ? 3 : 1;
        return 1;
    }

    private static int JpegInfo(Context* s, int* x, int* y, int* comp)
    {
        Jpeg* j = AllocJpeg(s);
        if (j == null) return Err("outofmem");
        int result = JpegInfoRaw(j, x, y, comp);
        Free(j);
        return result;
    }
}
