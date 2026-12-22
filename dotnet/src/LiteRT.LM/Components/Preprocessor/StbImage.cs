// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// Upstream builds stb_image with no configuration macros (third_party/stb/stb.BUILD: a translation unit holding only
// `#define STB_IMAGE_IMPLEMENTATION` + `#include "stb_image.h"`), so every format is compiled in (JPEG, PNG, BMP, PSD,
// TGA, GIF, HDR, PIC, PNM), failure strings are the short ones (neither STBI_NO_FAILURE_STRINGS nor
// STBI_FAILURE_USERMSG), the failure reason is thread-local, no vertical flip / unpremultiply / iPhone-PNG conversion
// is configured, and on x86-64 the SSE2 JPEG kernels are used. This port reproduces that build bit-exactly
// (stbi_load_from_memory + stbi_failure_reason), including the SSE2 IDCT's 16-bit wrap-around and saturation.
//
// This file: the public API, the memory context (stbi__context / stbi__start_mem / stbi__get8 ...), the format
// dispatch (stbi__load_main, stbi__load_and_postprocess_8bit, stbi_info_from_memory / stbi__info_main), the 16->8-bit
// conversion and stbi__convert_format.
// The decoders are in StbImage.Jpeg.cs, StbImage.Png.cs (with stb's zlib), StbImage.Bmp.cs, StbImage.Gif.cs and
// StbImage.Other.cs (TGA, PSD, PIC, HDR, PNM).
//
// Port note: the C code is ported almost line for line over unmanaged pointers. Allocations go through Malloc/Free/
// Realloc, which keep every live block on a per-call list so that whatever an error path of the C code leaks (or
// what a port of it would otherwise have to track) is released when LoadFromMemory returns; the decoded image is
// copied into a managed array. Blocks are zero-initialised (C's malloc is not): a few corrupt-input paths of stb read
// memory they never wrote (e.g. a palette index past the PLTE entries), which this port answers with zeros.
// Debug-only STBI_ASSERTs are not ported.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>Port of stb_image's <c>stbi_load_from_memory</c> / <c>stbi_info_from_memory</c> / <c>stbi_failure_reason</c>.</summary>
public static unsafe partial class StbImage
{
    private const int MaxDimensions = 1 << 24; // STBI_MAX_DIMENSIONS

    [ThreadStatic] private static string? t_failureReason;

    /// <summary>
    /// <c>stbi_failure_reason()</c>: the reason of the last failure on this thread (stb never clears it, so after a
    /// successful load it may hold a reason set while probing the formats).
    /// </summary>
    public static string? FailureReason => t_failureReason;

    /// <summary>
    /// <c>stbi_load_from_memory(data, len, &amp;width, &amp;height, &amp;channelsInFile, desiredChannels)</c>: decodes an
    /// image into interleaved 8-bit pixels with <paramref name="desiredChannels"/> channels (or
    /// <paramref name="channelsInFile"/> when 0). Returns null on failure (see <see cref="FailureReason"/>).
    /// </summary>
    public static byte[]? LoadFromMemory(ReadOnlySpan<byte> data, out int width, out int height, out int channelsInFile,
        int desiredChannels)
    {
        int x = 0, y = 0, comp = 0;
        try
        {
            fixed (byte* buffer = data)
            {
                Context s;
                StartMem(&s, buffer, data.Length);
                byte* result = LoadAndPostprocess8Bit(&s, &x, &y, &comp, desiredChannels);
                width = x;
                height = y;
                channelsInFile = comp;
                if (result == null) return null;
                long n = (long)x * y * (desiredChannels != 0 ? desiredChannels : comp);
                var output = GC.AllocateUninitializedArray<byte>(checked((int)n));
                new ReadOnlySpan<byte>(result, output.Length).CopyTo(output);
                return output;
            }
        }
        finally
        {
            FreeAll();
        }
    }

    /// <summary>
    /// <c>stbi_info_from_memory(data, len, &amp;width, &amp;height, &amp;channels)</c>: reads the image's dimensions and
    /// channel count from its header without decoding the pixels. Returns false on failure (see
    /// <see cref="FailureReason"/>).
    /// </summary>
    /// <remarks>Port note: on failure stb leaves in the outputs whatever a format's probe wrote before it gave up
    /// (callers ignore them); the port sets them to 0.</remarks>
    public static bool InfoFromMemory(ReadOnlySpan<byte> data, out int width, out int height, out int channels)
    {
        int x = 0, y = 0, comp = 0;
        int r;
        try
        {
            fixed (byte* buffer = data)
            {
                Context s;
                StartMem(&s, buffer, data.Length);
                r = InfoMain(&s, &x, &y, &comp);
            }
        }
        finally
        {
            FreeAll();
        }
        if (r == 0)
        {
            width = height = channels = 0;
            return false;
        }
        width = x;
        height = y;
        channels = comp;
        return true;
    }

    // stbi__info_main: note the probe order differs from stbi__load_main's.
    private static int InfoMain(Context* s, int* x, int* y, int* comp)
    {
        if (JpegInfo(s, x, y, comp) != 0) return 1;
        if (PngInfo(s, x, y, comp) != 0) return 1;
        if (GifInfo(s, x, y, comp) != 0) return 1;
        if (BmpInfo(s, x, y, comp) != 0) return 1;
        if (PsdInfo(s, x, y, comp) != 0) return 1;
        if (PicInfo(s, x, y, comp) != 0) return 1;
        if (PnmInfo(s, x, y, comp) != 0) return 1;
        if (HdrInfo(s, x, y, comp) != 0) return 1;
        // test tga last because it's a crappy test!
        if (TgaInfo(s, x, y, comp) != 0) return 1;
        return Err("unknown image type");
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Allocation (STBI_MALLOC / STBI_REALLOC / STBI_FREE)

    [StructLayout(LayoutKind.Sequential)]
    private struct Block
    {
        public Block* Prev, Next;
        private nuint _pad0, _pad1; // keep the payload 16-byte aligned on 32-bit targets too
    }

    [ThreadStatic] private static Block* t_blocks;

    private static void* Malloc(long size)
    {
        if (size < 0) return null;
        Block* b;
        try
        {
            b = (Block*)NativeMemory.AllocZeroed((nuint)size + (nuint)sizeof(Block));
        }
        catch (OutOfMemoryException)
        {
            return null;
        }
        Link(b);
        return b + 1;
    }

    private static void* Realloc(void* p, long size)
    {
        if (p == null) return Malloc(size);
        if (size < 0) return null;
        Block* b = (Block*)p - 1;
        Unlink(b);
        Block* nb;
        try
        {
            nb = (Block*)NativeMemory.Realloc(b, (nuint)size + (nuint)sizeof(Block));
        }
        catch (OutOfMemoryException)
        {
            nb = null;
        }
        if (nb == null)
        {
            Link(b); // realloc failure leaves the old block alive
            return null;
        }
        Link(nb);
        return nb + 1;
    }

    private static void Free(void* p)
    {
        if (p == null) return;
        Block* b = (Block*)p - 1;
        Unlink(b);
        NativeMemory.Free(b);
    }

    private static void Link(Block* b)
    {
        b->Prev = null;
        b->Next = t_blocks;
        if (t_blocks != null) t_blocks->Prev = b;
        t_blocks = b;
    }

    private static void Unlink(Block* b)
    {
        if (b->Prev != null) b->Prev->Next = b->Next; else t_blocks = b->Next;
        if (b->Next != null) b->Next->Prev = b->Prev;
    }

    private static void FreeAll()
    {
        Block* b = t_blocks;
        t_blocks = null;
        while (b != null)
        {
            Block* next = b->Next;
            NativeMemory.Free(b);
            b = next;
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Errors (stbi__err in the default mode: the short string)

    private static int Err(string str)
    {
        t_failureReason = str;
        return 0;
    }

    private static byte* ErrPuc(string str)
    {
        t_failureReason = str;
        return null;
    }

    private static float* ErrPf(string str)
    {
        t_failureReason = str;
        return null;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Size checks

    private static bool AddSizesValid(int a, int b)
    {
        if (b < 0) return false;
        return a <= int.MaxValue - b;
    }

    private static bool Mul2SizesValid(int a, int b)
    {
        if (a < 0 || b < 0) return false;
        if (b == 0) return true;
        return a <= int.MaxValue / b;
    }

    private static bool Mad2SizesValid(int a, int b, int add) => Mul2SizesValid(a, b) && AddSizesValid(a * b, add);

    private static bool Mad3SizesValid(int a, int b, int c, int add) =>
        Mul2SizesValid(a, b) && Mul2SizesValid(a * b, c) && AddSizesValid(a * b * c, add);

    private static bool Mad4SizesValid(int a, int b, int c, int d, int add) =>
        Mul2SizesValid(a, b) && Mul2SizesValid(a * b, c) && Mul2SizesValid(a * b * c, d) &&
        AddSizesValid(a * b * c * d, add);

    private static void* MallocMad2(int a, int b, int add) => Mad2SizesValid(a, b, add) ? Malloc(a * b + add) : null;

    private static void* MallocMad3(int a, int b, int c, int add) =>
        Mad3SizesValid(a, b, c, add) ? Malloc(a * b * c + add) : null;

    private static void* MallocMad4(int a, int b, int c, int d, int add) =>
        Mad4SizesValid(a, b, c, d, add) ? Malloc(a * b * c * d + add) : null;

    private static bool AddIntsValid(int a, int b)
    {
        if ((a >= 0) != (b >= 0)) return true;
        if (a < 0 && b < 0) return a >= int.MinValue - b;
        return a <= int.MaxValue - b;
    }

    private static bool Mul2ShortsValid(int a, int b)
    {
        if (b == 0 || b == -1) return true;
        if ((a >= 0) == (b >= 0)) return a <= short.MaxValue / b;
        if (b < 0) return a <= short.MinValue / b;
        return a >= short.MinValue / b;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // stbi__context (memory only: stbi_load_from_memory never reads from callbacks)

    private struct Context
    {
        public uint ImgX, ImgY;
        public int ImgN, ImgOutN;
        public int CallbackAlreadyRead; // always 0 for memory input
        public byte* ImgBuffer, ImgBufferEnd;
        public byte* ImgBufferOriginal, ImgBufferOriginalEnd;
    }

    private static void StartMem(Context* s, byte* buffer, int len)
    {
        *s = default;
        s->ImgBuffer = s->ImgBufferOriginal = buffer;
        s->ImgBufferEnd = s->ImgBufferOriginalEnd = buffer + len;
    }

    private static void Rewind(Context* s)
    {
        s->ImgBuffer = s->ImgBufferOriginal;
        s->ImgBufferEnd = s->ImgBufferOriginalEnd;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte Get8(Context* s)
    {
        if (s->ImgBuffer < s->ImgBufferEnd) return *s->ImgBuffer++;
        return 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool AtEof(Context* s) => s->ImgBuffer >= s->ImgBufferEnd;

    private static void Skip(Context* s, int n)
    {
        if (n == 0) return;
        if (n < 0)
        {
            s->ImgBuffer = s->ImgBufferEnd;
            return;
        }
        s->ImgBuffer += n;
    }

    private static int GetN(Context* s, byte* buffer, int n)
    {
        if (s->ImgBuffer + n <= s->ImgBufferEnd)
        {
            Buffer.MemoryCopy(s->ImgBuffer, buffer, n, n);
            s->ImgBuffer += n;
            return 1;
        }
        return 0;
    }

    private static int Get16BE(Context* s)
    {
        int z = Get8(s);
        return (z << 8) + Get8(s);
    }

    private static uint Get32BE(Context* s)
    {
        uint z = (uint)Get16BE(s);
        return (z << 16) + (uint)Get16BE(s);
    }

    private static int Get16LE(Context* s)
    {
        int z = Get8(s);
        return z + (Get8(s) << 8);
    }

    private static uint Get32LE(Context* s)
    {
        uint z = (uint)Get16LE(s);
        z += (uint)Get16LE(s) << 16;
        return z;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // stbi__load_main / stbi__load_and_postprocess_8bit

    private struct ResultInfo
    {
        public int BitsPerChannel;
        public int NumChannels;
        public int ChannelOrder;
    }

    private static void* LoadMain(Context* s, int* x, int* y, int* comp, int reqComp, ResultInfo* ri, int bpc)
    {
        *ri = default;
        ri->BitsPerChannel = 8;

        // test the formats with a very explicit header first (at least a FOURCC or distinctive magic number first)
        if (PngTest(s) != 0) return PngLoad(s, x, y, comp, reqComp, ri);
        if (BmpTest(s) != 0) return BmpLoad(s, x, y, comp, reqComp);
        if (GifTest(s) != 0) return GifLoad(s, x, y, comp, reqComp);
        if (PsdTest(s) != 0) return PsdLoad(s, x, y, comp, reqComp, ri, bpc);
        if (PicTest(s) != 0) return PicLoad(s, x, y, comp, reqComp);

        // then the formats that can end up attempting to load with just 1 or 2 bytes matching expectations
        if (JpegTest(s) != 0) return JpegLoad(s, x, y, comp, reqComp);
        if (PnmTest(s) != 0) return PnmLoad(s, x, y, comp, reqComp, ri);

        if (HdrTest(s) != 0)
        {
            float* hdr = HdrLoad(s, x, y, comp, reqComp);
            return HdrToLdr(hdr, *x, *y, reqComp != 0 ? reqComp : *comp);
        }

        // test tga last because it's a crappy test!
        if (TgaTest(s) != 0) return TgaLoad(s, x, y, comp, reqComp);

        return ErrPuc("unknown image type");
    }

    private static byte* Convert16To8(ushort* orig, int w, int h, int channels)
    {
        int imgLen = w * h * channels;
        byte* reduced = (byte*)Malloc(imgLen);
        if (reduced == null) return ErrPuc("outofmem");
        for (int i = 0; i < imgLen; ++i)
            reduced[i] = (byte)((orig[i] >> 8) & 0xFF);
        Free(orig);
        return reduced;
    }

    private static byte* LoadAndPostprocess8Bit(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        ResultInfo ri;
        void* result = LoadMain(s, x, y, comp, reqComp, &ri, 8);
        if (result == null) return null;
        if (ri.BitsPerChannel != 8)
            result = Convert16To8((ushort*)result, *x, *y, reqComp == 0 ? *comp : reqComp);
        // stbi__vertically_flip_on_load is never set by upstream.
        return (byte*)result;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Generic converter from built-in img_n to req_comp

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte ComputeY(int r, int g, int b) => (byte)(((r * 77) + (g * 150) + (29 * b)) >> 8);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ushort ComputeY16(int r, int g, int b) => (ushort)(((r * 77) + (g * 150) + (29 * b)) >> 8);

    private static byte* ConvertFormat(byte* data, int imgN, int reqComp, uint x, uint y)
    {
        if (reqComp == imgN) return data;

        byte* good = (byte*)MallocMad3(reqComp, (int)x, (int)y, 0);
        if (good == null)
        {
            Free(data);
            return ErrPuc("outofmem");
        }

        for (int j = 0; j < (int)y; ++j)
        {
            byte* src = data + j * x * imgN;
            byte* dest = good + j * x * reqComp;
            int i;
            switch (imgN * 8 + reqComp)
            {
                case 1 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 2) { dest[0] = src[0]; dest[1] = 255; }
                    break;
                case 1 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 3) { dest[0] = dest[1] = dest[2] = src[0]; }
                    break;
                case 1 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 4) { dest[0] = dest[1] = dest[2] = src[0]; dest[3] = 255; }
                    break;
                case 2 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 1) { dest[0] = src[0]; }
                    break;
                case 2 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 3) { dest[0] = dest[1] = dest[2] = src[0]; }
                    break;
                case 2 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 4) { dest[0] = dest[1] = dest[2] = src[0]; dest[3] = src[1]; }
                    break;
                case 3 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 4) { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; dest[3] = 255; }
                    break;
                case 3 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 1) { dest[0] = ComputeY(src[0], src[1], src[2]); }
                    break;
                case 3 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 2) { dest[0] = ComputeY(src[0], src[1], src[2]); dest[1] = 255; }
                    break;
                case 4 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 1) { dest[0] = ComputeY(src[0], src[1], src[2]); }
                    break;
                case 4 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 2) { dest[0] = ComputeY(src[0], src[1], src[2]); dest[1] = src[3]; }
                    break;
                case 4 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 3) { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; }
                    break;
                default:
                    Free(data);
                    Free(good);
                    return ErrPuc("unsupported");
            }
        }

        Free(data);
        return good;
    }

    private static ushort* ConvertFormat16(ushort* data, int imgN, int reqComp, uint x, uint y)
    {
        if (reqComp == imgN) return data;

        ushort* good = (ushort*)Malloc((long)(uint)(reqComp * x * y * 2));
        if (good == null)
        {
            Free(data);
            return (ushort*)ErrPuc("outofmem");
        }

        for (int j = 0; j < (int)y; ++j)
        {
            ushort* src = data + j * x * imgN;
            ushort* dest = good + j * x * reqComp;
            int i;
            switch (imgN * 8 + reqComp)
            {
                case 1 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 2) { dest[0] = src[0]; dest[1] = 0xffff; }
                    break;
                case 1 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 3) { dest[0] = dest[1] = dest[2] = src[0]; }
                    break;
                case 1 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 1, dest += 4) { dest[0] = dest[1] = dest[2] = src[0]; dest[3] = 0xffff; }
                    break;
                case 2 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 1) { dest[0] = src[0]; }
                    break;
                case 2 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 3) { dest[0] = dest[1] = dest[2] = src[0]; }
                    break;
                case 2 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 2, dest += 4) { dest[0] = dest[1] = dest[2] = src[0]; dest[3] = src[1]; }
                    break;
                case 3 * 8 + 4:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 4) { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; dest[3] = 0xffff; }
                    break;
                case 3 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 1) { dest[0] = ComputeY16(src[0], src[1], src[2]); }
                    break;
                case 3 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 3, dest += 2) { dest[0] = ComputeY16(src[0], src[1], src[2]); dest[1] = 0xffff; }
                    break;
                case 4 * 8 + 1:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 1) { dest[0] = ComputeY16(src[0], src[1], src[2]); }
                    break;
                case 4 * 8 + 2:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 2) { dest[0] = ComputeY16(src[0], src[1], src[2]); dest[1] = src[3]; }
                    break;
                case 4 * 8 + 3:
                    for (i = (int)x - 1; i >= 0; --i, src += 4, dest += 3) { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; }
                    break;
                default:
                    Free(data);
                    Free(good);
                    return (ushort*)ErrPuc("unsupported");
            }
        }

        Free(data);
        return good;
    }
}
