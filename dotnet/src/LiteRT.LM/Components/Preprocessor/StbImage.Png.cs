// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// This file: stb's zlib decoder (stbi__zbuild_huffman, stbi__parse_zlib, ..., stbi_zlib_decode_malloc_guesssize_headerflag)
// and the PNG decoder (stbi__parse_png_file, stbi__create_png_image*, stbi__do_png, stbi__png_info).
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.Preprocessor;

public static unsafe partial class StbImage
{
    // ---------------------------------------------------------------------------------------------------------------
    // zlib

    private const int ZFastBits = 9; // STBI__ZFAST_BITS
    private const int ZFastMask = (1 << ZFastBits) - 1;
    private const int ZNSyms = 288; // STBI__ZNSYMS

    [StructLayout(LayoutKind.Sequential)]
    private struct ZHuffman
    {
        public fixed ushort Fast[1 << ZFastBits];
        public fixed ushort FirstCode[16];
        public fixed int MaxCode[17];
        public fixed ushort FirstSymbol[16];
        public fixed byte Size[ZNSyms];
        public fixed ushort Value[ZNSyms];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BitReverse16(int n)
    {
        n = ((n & 0xAAAA) >> 1) | ((n & 0x5555) << 1);
        n = ((n & 0xCCCC) >> 2) | ((n & 0x3333) << 2);
        n = ((n & 0xF0F0) >> 4) | ((n & 0x0F0F) << 4);
        n = ((n & 0xFF00) >> 8) | ((n & 0x00FF) << 8);
        return n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BitReverse(int v, int bits) => BitReverse16(v) >> (16 - bits);

    private static int ZBuildHuffman(ZHuffman* z, byte* sizelist, int num)
    {
        int i, k = 0;
        int code;
        int* nextCode = stackalloc int[16];
        int* sizes = stackalloc int[17];

        // DEFLATE spec for generating codes
        new Span<int>(sizes, 17).Clear();
        new Span<ushort>(z->Fast, 1 << ZFastBits).Clear();
        for (i = 0; i < num; ++i)
            ++sizes[sizelist[i]];
        sizes[0] = 0;
        for (i = 1; i < 16; ++i)
            if (sizes[i] > (1 << i))
                return Err("bad sizes");
        code = 0;
        for (i = 1; i < 16; ++i)
        {
            nextCode[i] = code;
            z->FirstCode[i] = (ushort)code;
            z->FirstSymbol[i] = (ushort)k;
            code = code + sizes[i];
            if (sizes[i] != 0)
                if (code - 1 >= (1 << i)) return Err("bad codelengths");
            z->MaxCode[i] = code << (16 - i); // preshift for inner loop
            code <<= 1;
            k += sizes[i];
        }
        z->MaxCode[16] = 0x10000; // sentinel
        for (i = 0; i < num; ++i)
        {
            int s = sizelist[i];
            if (s != 0)
            {
                int c = nextCode[s] - z->FirstCode[s] + z->FirstSymbol[s];
                ushort fastv = (ushort)((s << 9) | i);
                z->Size[c] = (byte)s;
                z->Value[c] = (ushort)i;
                if (s <= ZFastBits)
                {
                    int j = BitReverse(nextCode[s], s);
                    while (j < (1 << ZFastBits))
                    {
                        z->Fast[j] = fastv;
                        j += 1 << s;
                    }
                }
                ++nextCode[s];
            }
        }
        return 1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ZBuf
    {
        public byte* ZBuffer, ZBufferEnd;
        public int NumBits;
        public int HitZeofOnce;
        public uint CodeBuffer;

        public byte* ZOut;
        public byte* ZOutStart;
        public byte* ZOutEnd;
        public int ZExpandable;

        public ZHuffman ZLength, ZDistance;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ZEof(ZBuf* z) => z->ZBuffer >= z->ZBufferEnd;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte ZGet8(ZBuf* z) => ZEof(z) ? (byte)0 : *z->ZBuffer++;

    private static void FillBits(ZBuf* z)
    {
        do
        {
            if (z->CodeBuffer >= (1u << z->NumBits))
            {
                z->ZBuffer = z->ZBufferEnd; // treat this as EOF so we fail.
                return;
            }
            z->CodeBuffer |= (uint)ZGet8(z) << z->NumBits;
            z->NumBits += 8;
        } while (z->NumBits <= 24);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint ZReceive(ZBuf* z, int n)
    {
        if (z->NumBits < n) FillBits(z);
        uint k = z->CodeBuffer & (uint)((1 << n) - 1);
        z->CodeBuffer >>= n;
        z->NumBits -= n;
        return k;
    }

    private static int ZHuffmanDecodeSlowpath(ZBuf* a, ZHuffman* z)
    {
        int b, s, k;
        // not resolved by fast table, so compute it the slow way; use jpeg approach, which requires MSbits at top
        k = BitReverse((int)a->CodeBuffer, 16);
        for (s = ZFastBits + 1; ; ++s)
            if (k < z->MaxCode[s])
                break;
        if (s >= 16) return -1; // invalid code!
        // code size is s, so:
        b = (k >> (16 - s)) - z->FirstCode[s] + z->FirstSymbol[s];
        if (b >= ZNSyms) return -1; // some data was corrupt somewhere!
        if (z->Size[b] != s) return -1; // was originally an assert, but report failure instead.
        a->CodeBuffer >>= s;
        a->NumBits -= s;
        return z->Value[b];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ZHuffmanDecode(ZBuf* a, ZHuffman* z)
    {
        int b, s;
        if (a->NumBits < 16)
        {
            if (ZEof(a))
            {
                if (a->HitZeofOnce == 0)
                {
                    // This is the first time we hit eof, insert 16 extra padding btis to allow us to keep going; if we
                    // actually consume any of them though, that is invalid data. This is caught later.
                    a->HitZeofOnce = 1;
                    a->NumBits += 16; // add 16 implicit zero bits
                }
                else
                {
                    // We already inserted our extra 16 padding bits and are again out, this stream is actually
                    // prematurely terminated.
                    return -1;
                }
            }
            else
            {
                FillBits(a);
            }
        }
        b = z->Fast[a->CodeBuffer & ZFastMask];
        if (b != 0)
        {
            s = b >> 9;
            a->CodeBuffer >>= s;
            a->NumBits -= s;
            return b & 511;
        }
        return ZHuffmanDecodeSlowpath(a, z);
    }

    private static int ZExpand(ZBuf* z, byte* zout, int n) // need to make room for n bytes
    {
        byte* q;
        uint cur, limit;
        z->ZOut = zout;
        if (z->ZExpandable == 0) return Err("output buffer limit");
        cur = (uint)(z->ZOut - z->ZOutStart);
        limit = (uint)(z->ZOutEnd - z->ZOutStart);
        if (uint.MaxValue - cur < (uint)n) return Err("outofmem");
        while (cur + (uint)n > limit)
        {
            if (limit > uint.MaxValue / 2) return Err("outofmem");
            limit *= 2;
        }
        q = (byte*)Realloc(z->ZOutStart, limit);
        if (q == null) return Err("outofmem");
        z->ZOutStart = q;
        z->ZOut = q + cur;
        z->ZOutEnd = q + limit;
        return 1;
    }

    private static ReadOnlySpan<int> ZLengthBase =>
    [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13,
        15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
        67, 83, 99, 115, 131, 163, 195, 227, 258, 0, 0,
    ];

    private static ReadOnlySpan<int> ZLengthExtra => [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0, 0, 0];

    private static ReadOnlySpan<int> ZDistBase =>
    [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577, 0, 0,
    ];

    private static ReadOnlySpan<int> ZDistExtra => [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 0, 0];

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int ParseHuffmanBlock(ZBuf* a)
    {
        byte* zout = a->ZOut;
        for (;;)
        {
            int z = ZHuffmanDecode(a, &a->ZLength);
            if (z < 256)
            {
                if (z < 0) return Err("bad huffman code"); // error in huffman codes
                if (zout >= a->ZOutEnd)
                {
                    if (ZExpand(a, zout, 1) == 0) return 0;
                    zout = a->ZOut;
                }
                *zout++ = (byte)z;
            }
            else
            {
                byte* p;
                int len, dist;
                if (z == 256)
                {
                    a->ZOut = zout;
                    if (a->HitZeofOnce != 0 && a->NumBits < 16)
                    {
                        // The first time we hit zeof, we inserted 16 extra zero bits into our bit buffer so the
                        // decoder can just do its speculative decoding. But if we actually consumed any of those bits
                        // (which is the case when num_bits < 16), the stream actually read past the end so it is
                        // malformed.
                        return Err("unexpected end");
                    }
                    return 1;
                }
                if (z >= 286) return Err("bad huffman code"); // per DEFLATE, length codes 286 and 287 must not appear in compressed data
                z -= 257;
                len = ZLengthBase[z];
                if (ZLengthExtra[z] != 0) len += (int)ZReceive(a, ZLengthExtra[z]);
                z = ZHuffmanDecode(a, &a->ZDistance);
                if (z < 0 || z >= 30) return Err("bad huffman code"); // per DEFLATE, distance codes 30 and 31 must not appear in compressed data
                dist = ZDistBase[z];
                if (ZDistExtra[z] != 0) dist += (int)ZReceive(a, ZDistExtra[z]);
                if (zout - a->ZOutStart < dist) return Err("bad dist");
                if (len > a->ZOutEnd - zout)
                {
                    if (ZExpand(a, zout, len) == 0) return 0;
                    zout = a->ZOut;
                }
                p = zout - dist;
                if (dist == 1)
                {
                    // run of one byte; common in images.
                    byte v = *p;
                    if (len != 0) { do *zout++ = v; while (--len != 0); }
                }
                else
                {
                    if (len != 0) { do *zout++ = *p++; while (--len != 0); }
                }
            }
        }
    }

    private static ReadOnlySpan<byte> LengthDezigzag => [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    private static int ComputeHuffmanCodes(ZBuf* a)
    {
        ZHuffman zCodelength;
        byte* lencodes = stackalloc byte[286 + 32 + 137]; // padding for maximum single op
        byte* codelengthSizes = stackalloc byte[19];
        int i, n;

        int hlit = (int)ZReceive(a, 5) + 257;
        int hdist = (int)ZReceive(a, 5) + 1;
        int hclen = (int)ZReceive(a, 4) + 4;
        int ntot = hlit + hdist;

        new Span<byte>(codelengthSizes, 19).Clear();
        for (i = 0; i < hclen; ++i)
        {
            int s = (int)ZReceive(a, 3);
            codelengthSizes[LengthDezigzag[i]] = (byte)s;
        }
        if (ZBuildHuffman(&zCodelength, codelengthSizes, 19) == 0) return 0;

        n = 0;
        while (n < ntot)
        {
            int c = ZHuffmanDecode(a, &zCodelength);
            if (c < 0 || c >= 19) return Err("bad codelengths");
            if (c < 16)
                lencodes[n++] = (byte)c;
            else
            {
                byte fill = 0;
                if (c == 16)
                {
                    c = (int)ZReceive(a, 2) + 3;
                    if (n == 0) return Err("bad codelengths");
                    fill = lencodes[n - 1];
                }
                else if (c == 17)
                {
                    c = (int)ZReceive(a, 3) + 3;
                }
                else if (c == 18)
                {
                    c = (int)ZReceive(a, 7) + 11;
                }
                else
                {
                    return Err("bad codelengths");
                }
                if (ntot - n < c) return Err("bad codelengths");
                new Span<byte>(lencodes + n, c).Fill(fill);
                n += c;
            }
        }
        if (n != ntot) return Err("bad codelengths");
        if (ZBuildHuffman(&a->ZLength, lencodes, hlit) == 0) return 0;
        if (ZBuildHuffman(&a->ZDistance, lencodes + hlit, hdist) == 0) return 0;
        return 1;
    }

    private static int ParseUncompressedBlock(ZBuf* a)
    {
        // Port note: header[4] in C; the drain loop below never writes more than 4 bytes for valid bit counts
        // (num_bits <= 32), the extra room only guards against corrupt states.
        byte* header = stackalloc byte[8];
        int len, nlen, k;
        if ((a->NumBits & 7) != 0)
            ZReceive(a, a->NumBits & 7); // discard
        // drain the bit-packed data into header
        k = 0;
        while (a->NumBits > 0 && k < 8)
        {
            header[k++] = (byte)(a->CodeBuffer & 255);
            a->CodeBuffer >>= 8;
            a->NumBits -= 8;
        }
        if (a->NumBits < 0) return Err("zlib corrupt");
        // now fill header the normal way
        while (k < 4)
            header[k++] = ZGet8(a);
        len = header[1] * 256 + header[0];
        nlen = header[3] * 256 + header[2];
        if (nlen != (len ^ 0xffff)) return Err("zlib corrupt");
        if (a->ZBuffer + len > a->ZBufferEnd) return Err("read past buffer");
        if (a->ZOut + len > a->ZOutEnd)
            if (ZExpand(a, a->ZOut, len) == 0) return 0;
        Buffer.MemoryCopy(a->ZBuffer, a->ZOut, len, len);
        a->ZBuffer += len;
        a->ZOut += len;
        return 1;
    }

    private static int ParseZlibHeader(ZBuf* a)
    {
        int cmf = ZGet8(a);
        int cm = cmf & 15;
        int flg = ZGet8(a);
        if (ZEof(a)) return Err("bad zlib header"); // zlib spec
        if ((cmf * 256 + flg) % 31 != 0) return Err("bad zlib header"); // zlib spec
        if ((flg & 32) != 0) return Err("no preset dict"); // preset dictionary not allowed in png
        if (cm != 8) return Err("bad compression"); // DEFLATE required for png
        return 1;
    }

    private static readonly byte[] ZDefaultLength = CreateZDefaultLength();
    private static readonly byte[] ZDefaultDistance = CreateZDefaultDistance();

    private static byte[] CreateZDefaultLength()
    {
        var t = new byte[ZNSyms];
        int i;
        for (i = 0; i <= 143; ++i) t[i] = 8;
        for (; i <= 255; ++i) t[i] = 9;
        for (; i <= 279; ++i) t[i] = 7;
        for (; i <= 287; ++i) t[i] = 8;
        return t;
    }

    private static byte[] CreateZDefaultDistance()
    {
        var t = new byte[32];
        Array.Fill(t, (byte)5);
        return t;
    }

    private static int ParseZlib(ZBuf* a, int parseHeader)
    {
        int final, type;
        if (parseHeader != 0)
            if (ParseZlibHeader(a) == 0) return 0;
        a->NumBits = 0;
        a->CodeBuffer = 0;
        a->HitZeofOnce = 0;
        do
        {
            final = (int)ZReceive(a, 1);
            type = (int)ZReceive(a, 2);
            if (type == 0)
            {
                if (ParseUncompressedBlock(a) == 0) return 0;
            }
            else if (type == 3)
            {
                return 0;
            }
            else
            {
                if (type == 1)
                {
                    // use fixed code lengths
                    fixed (byte* dl = ZDefaultLength)
                        if (ZBuildHuffman(&a->ZLength, dl, ZNSyms) == 0) return 0;
                    fixed (byte* dd = ZDefaultDistance)
                        if (ZBuildHuffman(&a->ZDistance, dd, 32) == 0) return 0;
                }
                else
                {
                    if (ComputeHuffmanCodes(a) == 0) return 0;
                }
                if (ParseHuffmanBlock(a) == 0) return 0;
            }
        } while (final == 0);
        return 1;
    }

    private static int DoZlib(ZBuf* a, byte* obuf, int olen, int exp, int parseHeader)
    {
        a->ZOutStart = obuf;
        a->ZOut = obuf;
        a->ZOutEnd = obuf + olen;
        a->ZExpandable = exp;
        return ParseZlib(a, parseHeader);
    }

    private static byte* ZlibDecodeMallocGuesssizeHeaderflag(byte* buffer, int len, int initialSize, int* outlen, int parseHeader)
    {
        // Port note: stbi__zbuf (two zlib Huffman tables) lives on the stack in C; here it is a malloc'ed block.
        var a = (ZBuf*)Malloc(sizeof(ZBuf));
        if (a == null) return null;
        byte* p = (byte*)Malloc(initialSize);
        if (p == null)
        {
            Free(a);
            return null;
        }
        a->ZBuffer = buffer;
        a->ZBufferEnd = buffer + len;
        byte* result;
        if (DoZlib(a, p, initialSize, 1, parseHeader) != 0)
        {
            if (outlen != null) *outlen = (int)(a->ZOut - a->ZOutStart);
            result = a->ZOutStart;
        }
        else
        {
            Free(a->ZOutStart);
            result = null;
        }
        Free(a);
        return result;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // PNG

    private struct PngChunk
    {
        public uint Length;
        public uint Type;
    }

    private static PngChunk GetChunkHeader(Context* s)
    {
        PngChunk c;
        c.Length = Get32BE(s);
        c.Type = Get32BE(s);
        return c;
    }

    private static ReadOnlySpan<byte> PngSig => [137, 80, 78, 71, 13, 10, 26, 10];

    private static int CheckPngHeader(Context* s)
    {
        for (int i = 0; i < 8; ++i)
            if (Get8(s) != PngSig[i]) return Err("bad png sig");
        return 1;
    }

    private struct Png
    {
        public Context* S;
        public byte* IData, Expanded, Out;
        public int Depth;
    }

    private const int FNone = 0, FSub = 1, FUp = 2, FAvg = 3, FPaeth = 4, FAvgFirst = 5;

    private static ReadOnlySpan<byte> FirstRowFilter => [FNone, FSub, FNone, FAvgFirst, FSub]; // Paeth with b=c=0 turns out to be equivalent to sub

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Paeth(int a, int b, int c)
    {
        int thresh = c * 3 - (a + b);
        int lo = a < b ? a : b;
        int hi = a < b ? b : a;
        int t0 = (hi <= thresh) ? lo : c;
        int t1 = (thresh <= lo) ? hi : t0;
        return t1;
    }

    private static ReadOnlySpan<byte> DepthScaleTable => [0, 0xff, 0x55, 0, 0x11, 0, 0, 0, 0x01];

    // adds an extra all-255 alpha channel; dest == src is legal; img_n must be 1 or 3
    private static void CreatePngAlphaExpand8(byte* dest, byte* src, uint x, int imgN)
    {
        int i;
        // must process data backwards since we allow dest==src
        if (imgN == 1)
        {
            for (i = (int)x - 1; i >= 0; --i)
            {
                dest[i * 2 + 1] = 255;
                dest[i * 2 + 0] = src[i];
            }
        }
        else
        {
            for (i = (int)x - 1; i >= 0; --i)
            {
                dest[i * 4 + 3] = 255;
                dest[i * 4 + 2] = src[i * 3 + 2];
                dest[i * 4 + 1] = src[i * 3 + 1];
                dest[i * 4 + 0] = src[i * 3 + 0];
            }
        }
    }

    // create the png data from post-deflated data
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int CreatePngImageRaw(Png* a, byte* raw, uint rawLen, int outN, uint x, uint y, int depth, int color)
    {
        int bytes = depth == 16 ? 2 : 1;
        Context* s = a->S;
        uint i, j, stride = (uint)(x * outN * bytes);
        uint imgLen, imgWidthBytes;
        byte* filterBuf;
        int allOk = 1;
        int k;
        int imgN = s->ImgN; // copy it into a local for later

        int outputBytes = outN * bytes;
        int filterBytes = imgN * bytes;
        int width = (int)x;

        a->Out = (byte*)MallocMad3((int)x, (int)y, outputBytes, 0); // extra bytes to write off the end into
        if (a->Out == null) return Err("outofmem");

        // note: error exits here don't need to clean up a->out individually, stbi__do_png always does on error.
        if (!Mad3SizesValid(imgN, (int)x, depth, 7)) return Err("too large");
        imgWidthBytes = (uint)(((imgN * x * depth) + 7) >> 3);
        if (!Mad2SizesValid((int)imgWidthBytes, (int)y, (int)imgWidthBytes)) return Err("too large");
        imgLen = (imgWidthBytes + 1) * y;

        // we used to check for exact match between raw_len and img_len on non-interlaced PNGs, but issue #276
        // reported a PNG in the wild that had extra data at the end (all zeros), so just check for raw_len < img_len always.
        if (rawLen < imgLen) return Err("not enough pixels");

        // Allocate two scan lines worth of filter workspace buffer.
        filterBuf = (byte*)MallocMad2((int)imgWidthBytes, 2, 0);
        if (filterBuf == null) return Err("outofmem");

        // Filtering for low-bit-depth images
        if (depth < 8)
        {
            filterBytes = 1;
            width = (int)imgWidthBytes;
        }

        for (j = 0; j < y; ++j)
        {
            // cur/prior filter buffers alternate
            byte* cur = filterBuf + (j & 1) * imgWidthBytes;
            byte* prior = filterBuf + (~j & 1) * imgWidthBytes;
            byte* dest = a->Out + stride * j;
            int nk = width * filterBytes;
            int filter = *raw++;

            // check filter type
            if (filter > 4)
            {
                allOk = Err("invalid filter");
                break;
            }

            // if first row, use special filter that doesn't sample previous row
            if (j == 0) filter = FirstRowFilter[filter];

            // perform actual filtering
            switch (filter)
            {
                case FNone:
                    Buffer.MemoryCopy(raw, cur, nk, nk);
                    break;
                case FSub:
                    Buffer.MemoryCopy(raw, cur, filterBytes, filterBytes);
                    for (k = filterBytes; k < nk; ++k)
                        cur[k] = (byte)(raw[k] + cur[k - filterBytes]);
                    break;
                case FUp:
                    for (k = 0; k < nk; ++k)
                        cur[k] = (byte)(raw[k] + prior[k]);
                    break;
                case FAvg:
                    for (k = 0; k < filterBytes; ++k)
                        cur[k] = (byte)(raw[k] + (prior[k] >> 1));
                    for (k = filterBytes; k < nk; ++k)
                        cur[k] = (byte)(raw[k] + ((prior[k] + cur[k - filterBytes]) >> 1));
                    break;
                case FPaeth:
                    for (k = 0; k < filterBytes; ++k)
                        cur[k] = (byte)(raw[k] + prior[k]); // prior[k] == stbi__paeth(0,prior[k],0)
                    for (k = filterBytes; k < nk; ++k)
                        cur[k] = (byte)(raw[k] + Paeth(cur[k - filterBytes], prior[k], prior[k - filterBytes]));
                    break;
                case FAvgFirst:
                    Buffer.MemoryCopy(raw, cur, filterBytes, filterBytes);
                    for (k = filterBytes; k < nk; ++k)
                        cur[k] = (byte)(raw[k] + (cur[k - filterBytes] >> 1));
                    break;
            }

            raw += nk;

            // expand decoded bits in cur to dest, also adding an extra alpha channel if desired
            if (depth < 8)
            {
                byte scale = color == 0 ? DepthScaleTable[depth] : (byte)1; // scale grayscale values to 0..255 range
                byte* inp = cur;
                byte* outp = dest;
                byte inb = 0;
                uint nsmp = x * (uint)imgN;

                // expand bits to bytes first
                if (depth == 4)
                {
                    for (i = 0; i < nsmp; ++i)
                    {
                        if ((i & 1) == 0) inb = *inp++;
                        *outp++ = (byte)(scale * (inb >> 4));
                        inb = (byte)(inb << 4);
                    }
                }
                else if (depth == 2)
                {
                    for (i = 0; i < nsmp; ++i)
                    {
                        if ((i & 3) == 0) inb = *inp++;
                        *outp++ = (byte)(scale * (inb >> 6));
                        inb = (byte)(inb << 2);
                    }
                }
                else
                {
                    for (i = 0; i < nsmp; ++i)
                    {
                        if ((i & 7) == 0) inb = *inp++;
                        *outp++ = (byte)(scale * (inb >> 7));
                        inb = (byte)(inb << 1);
                    }
                }

                // insert alpha=255 values if desired
                if (imgN != outN)
                    CreatePngAlphaExpand8(dest, dest, x, imgN);
            }
            else if (depth == 8)
            {
                if (imgN == outN)
                    Buffer.MemoryCopy(cur, dest, x * imgN, x * imgN);
                else
                    CreatePngAlphaExpand8(dest, cur, x, imgN);
            }
            else if (depth == 16)
            {
                // convert the image data from big-endian to platform-native
                ushort* dest16 = (ushort*)dest;
                uint nsmp = x * (uint)imgN;

                if (imgN == outN)
                {
                    for (i = 0; i < nsmp; ++i, ++dest16, cur += 2)
                        *dest16 = (ushort)((cur[0] << 8) | cur[1]);
                }
                else
                {
                    if (imgN == 1)
                    {
                        for (i = 0; i < x; ++i, dest16 += 2, cur += 2)
                        {
                            dest16[0] = (ushort)((cur[0] << 8) | cur[1]);
                            dest16[1] = 0xffff;
                        }
                    }
                    else
                    {
                        for (i = 0; i < x; ++i, dest16 += 4, cur += 6)
                        {
                            dest16[0] = (ushort)((cur[0] << 8) | cur[1]);
                            dest16[1] = (ushort)((cur[2] << 8) | cur[3]);
                            dest16[2] = (ushort)((cur[4] << 8) | cur[5]);
                            dest16[3] = 0xffff;
                        }
                    }
                }
            }
        }

        Free(filterBuf);
        if (allOk == 0) return 0;

        return 1;
    }

    private static ReadOnlySpan<int> XOrig => [0, 4, 0, 2, 0, 1, 0];
    private static ReadOnlySpan<int> YOrig => [0, 0, 4, 0, 2, 0, 1];
    private static ReadOnlySpan<int> XSpc => [8, 8, 4, 4, 2, 2, 1];
    private static ReadOnlySpan<int> YSpc => [8, 8, 8, 4, 4, 2, 2];

    private static int CreatePngImage(Png* a, byte* imageData, uint imageDataLen, int outN, int depth, int color, int interlaced)
    {
        int bytes = depth == 16 ? 2 : 1;
        int outBytes = outN * bytes;
        byte* final;
        if (interlaced == 0)
            return CreatePngImageRaw(a, imageData, imageDataLen, outN, a->S->ImgX, a->S->ImgY, depth, color);

        // de-interlacing
        final = (byte*)MallocMad3((int)a->S->ImgX, (int)a->S->ImgY, outBytes, 0);
        if (final == null) return Err("outofmem");
        for (int p = 0; p < 7; ++p)
        {
            int i, j, x, y;
            x = (int)((a->S->ImgX - (uint)XOrig[p] + (uint)XSpc[p] - 1) / (uint)XSpc[p]);
            y = (int)((a->S->ImgY - (uint)YOrig[p] + (uint)YSpc[p] - 1) / (uint)YSpc[p]);
            if (x != 0 && y != 0)
            {
                uint imgLen = (uint)(((((a->S->ImgN * x * depth) + 7) >> 3) + 1) * y);
                if (CreatePngImageRaw(a, imageData, imageDataLen, outN, (uint)x, (uint)y, depth, color) == 0)
                {
                    Free(final);
                    return 0;
                }
                for (j = 0; j < y; ++j)
                {
                    for (i = 0; i < x; ++i)
                    {
                        int outY = j * YSpc[p] + YOrig[p];
                        int outX = i * XSpc[p] + XOrig[p];
                        Buffer.MemoryCopy(a->Out + (j * x + i) * outBytes,
                            final + outY * a->S->ImgX * outBytes + outX * outBytes, outBytes, outBytes);
                    }
                }
                Free(a->Out);
                imageData += imgLen;
                imageDataLen -= imgLen;
            }
        }
        a->Out = final;

        return 1;
    }

    private static int ComputeTransparency(Png* z, byte* tc, int outN)
    {
        Context* s = z->S;
        uint i, pixelCount = s->ImgX * s->ImgY;
        byte* p = z->Out;

        // compute color-based transparency, assuming we've already got 255 as the alpha value in the output
        if (outN == 2)
        {
            for (i = 0; i < pixelCount; ++i)
            {
                p[1] = (byte)(p[0] == tc[0] ? 0 : 255);
                p += 2;
            }
        }
        else
        {
            for (i = 0; i < pixelCount; ++i)
            {
                if (p[0] == tc[0] && p[1] == tc[1] && p[2] == tc[2])
                    p[3] = 0;
                p += 4;
            }
        }
        return 1;
    }

    private static int ComputeTransparency16(Png* z, ushort* tc, int outN)
    {
        Context* s = z->S;
        uint i, pixelCount = s->ImgX * s->ImgY;
        ushort* p = (ushort*)z->Out;

        if (outN == 2)
        {
            for (i = 0; i < pixelCount; ++i)
            {
                p[1] = (ushort)(p[0] == tc[0] ? 0 : 65535);
                p += 2;
            }
        }
        else
        {
            for (i = 0; i < pixelCount; ++i)
            {
                if (p[0] == tc[0] && p[1] == tc[1] && p[2] == tc[2])
                    p[3] = 0;
                p += 4;
            }
        }
        return 1;
    }

    private static int ExpandPngPalette(Png* a, byte* palette, int palImgN)
    {
        uint i, pixelCount = a->S->ImgX * a->S->ImgY;
        byte* p, tempOut, orig = a->Out;

        p = (byte*)MallocMad2((int)pixelCount, palImgN, 0);
        if (p == null) return Err("outofmem");

        tempOut = p;

        if (palImgN == 3)
        {
            for (i = 0; i < pixelCount; ++i)
            {
                int n = orig[i] * 4;
                p[0] = palette[n];
                p[1] = palette[n + 1];
                p[2] = palette[n + 2];
                p += 3;
            }
        }
        else
        {
            for (i = 0; i < pixelCount; ++i)
            {
                int n = orig[i] * 4;
                p[0] = palette[n];
                p[1] = palette[n + 1];
                p[2] = palette[n + 2];
                p[3] = palette[n + 3];
                p += 4;
            }
        }
        Free(a->Out);
        a->Out = tempOut;

        return 1;
    }

    private static uint PngType(char a, char b, char c, char d) => ((uint)a << 24) + ((uint)b << 16) + ((uint)c << 8) + d;

    private static readonly uint ChunkCgBI = PngType('C', 'g', 'B', 'I');
    private static readonly uint ChunkIHDR = PngType('I', 'H', 'D', 'R');
    private static readonly uint ChunkPLTE = PngType('P', 'L', 'T', 'E');
    private static readonly uint ChunkTRNS = PngType('t', 'R', 'N', 'S');
    private static readonly uint ChunkIDAT = PngType('I', 'D', 'A', 'T');
    private static readonly uint ChunkIEND = PngType('I', 'E', 'N', 'D');

    private static int ParsePngFile(Png* z, int scan, int reqComp)
    {
        byte* palette = stackalloc byte[1024];
        new Span<byte>(palette, 1024).Clear();
        byte palImgN = 0;
        byte hasTrans = 0;
        byte* tc = stackalloc byte[3];
        ushort* tc16 = stackalloc ushort[3];
        tc[0] = tc[1] = tc[2] = 0;
        tc16[0] = tc16[1] = tc16[2] = 0;
        uint ioff = 0, idataLimit = 0, i, palLen = 0;
        int first = 1, k, interlace = 0, color = 0, isIphone = 0;
        Context* s = z->S;

        z->Expanded = null;
        z->IData = null;
        z->Out = null;

        if (CheckPngHeader(s) == 0) return 0;

        if (scan == ScanType) return 1;

        for (;;)
        {
            PngChunk c = GetChunkHeader(s);
            if (c.Type == ChunkCgBI)
            {
                isIphone = 1;
                Skip(s, (int)c.Length);
            }
            else if (c.Type == ChunkIHDR)
            {
                int comp, filter;
                if (first == 0) return Err("multiple IHDR");
                first = 0;
                if (c.Length != 13) return Err("bad IHDR len");
                s->ImgX = Get32BE(s);
                s->ImgY = Get32BE(s);
                if (s->ImgY > MaxDimensions) return Err("too large");
                if (s->ImgX > MaxDimensions) return Err("too large");
                z->Depth = Get8(s); if (z->Depth != 1 && z->Depth != 2 && z->Depth != 4 && z->Depth != 8 && z->Depth != 16) return Err("1/2/4/8/16-bit only");
                color = Get8(s); if (color > 6) return Err("bad ctype");
                if (color == 3 && z->Depth == 16) return Err("bad ctype");
                if (color == 3) palImgN = 3; else if ((color & 1) != 0) return Err("bad ctype");
                comp = Get8(s); if (comp != 0) return Err("bad comp method");
                filter = Get8(s); if (filter != 0) return Err("bad filter method");
                interlace = Get8(s); if (interlace > 1) return Err("bad interlace method");
                if (s->ImgX == 0 || s->ImgY == 0) return Err("0-pixel image");
                if (palImgN == 0)
                {
                    s->ImgN = ((color & 2) != 0 ? 3 : 1) + ((color & 4) != 0 ? 1 : 0);
                    if ((1u << 30) / s->ImgX / (uint)s->ImgN < s->ImgY) return Err("too large");
                }
                else
                {
                    // if paletted, then pal_n is our final components, and img_n is # components to decompress/filter.
                    s->ImgN = 1;
                    if ((1u << 30) / s->ImgX / 4 < s->ImgY) return Err("too large");
                }
                // even with SCAN_header, have to scan to see if we have a tRNS
            }
            else if (c.Type == ChunkPLTE)
            {
                if (first != 0) return Err("first not IHDR");
                if (c.Length > 256 * 3) return Err("invalid PLTE");
                palLen = c.Length / 3;
                if (palLen * 3 != c.Length) return Err("invalid PLTE");
                for (i = 0; i < palLen; ++i)
                {
                    palette[i * 4 + 0] = Get8(s);
                    palette[i * 4 + 1] = Get8(s);
                    palette[i * 4 + 2] = Get8(s);
                    palette[i * 4 + 3] = 255;
                }
            }
            else if (c.Type == ChunkTRNS)
            {
                if (first != 0) return Err("first not IHDR");
                if (z->IData != null) return Err("tRNS after IDAT");
                if (palImgN != 0)
                {
                    if (scan == ScanHeader) { s->ImgN = 4; return 1; }
                    if (palLen == 0) return Err("tRNS before PLTE");
                    if (c.Length > palLen) return Err("bad tRNS len");
                    palImgN = 4;
                    for (i = 0; i < c.Length; ++i)
                        palette[i * 4 + 3] = Get8(s);
                }
                else
                {
                    if ((s->ImgN & 1) == 0) return Err("tRNS with alpha");
                    if (c.Length != (uint)s->ImgN * 2) return Err("bad tRNS len");
                    hasTrans = 1;
                    // non-paletted with tRNS = constant alpha. if header-scanning, we can stop now.
                    if (scan == ScanHeader) { ++s->ImgN; return 1; }
                    if (z->Depth == 16)
                    {
                        for (k = 0; k < s->ImgN && k < 3; ++k)
                            tc16[k] = (ushort)Get16BE(s); // copy the values as-is
                    }
                    else
                    {
                        for (k = 0; k < s->ImgN && k < 3; ++k)
                            tc[k] = (byte)((byte)(Get16BE(s) & 255) * DepthScaleTable[z->Depth]); // non 8-bit images will be larger
                    }
                }
            }
            else if (c.Type == ChunkIDAT)
            {
                if (first != 0) return Err("first not IHDR");
                if (palImgN != 0 && palLen == 0) return Err("no PLTE");
                if (scan == ScanHeader)
                {
                    // header scan definitely stops at first IDAT
                    if (palImgN != 0)
                        s->ImgN = palImgN;
                    return 1;
                }
                if (c.Length > (1u << 30)) return Err("IDAT size limit");
                if ((int)(ioff + c.Length) < (int)ioff) return 0;
                if (ioff + c.Length > idataLimit)
                {
                    byte* p;
                    if (idataLimit == 0) idataLimit = c.Length > 4096 ? c.Length : 4096;
                    while (ioff + c.Length > idataLimit)
                        idataLimit *= 2;
                    p = (byte*)Realloc(z->IData, idataLimit);
                    if (p == null) return Err("outofmem");
                    z->IData = p;
                }
                if (GetN(s, z->IData + ioff, (int)c.Length) == 0) return Err("outofdata");
                ioff += c.Length;
            }
            else if (c.Type == ChunkIEND)
            {
                uint rawLen, bpl;
                if (first != 0) return Err("first not IHDR");
                if (scan != ScanLoad) return 1;
                if (z->IData == null) return Err("no IDAT");
                // initial guess for decoded data size to avoid unnecessary reallocs
                bpl = (s->ImgX * (uint)z->Depth + 7) / 8; // bytes per line, per component
                rawLen = bpl * s->ImgY * (uint)s->ImgN /* pixels */ + s->ImgY /* filter mode per row */;
                z->Expanded = ZlibDecodeMallocGuesssizeHeaderflag(z->IData, (int)ioff, (int)rawLen, (int*)&rawLen, isIphone == 0 ? 1 : 0);
                if (z->Expanded == null) return 0; // zlib should set error
                Free(z->IData); z->IData = null;
                if ((reqComp == s->ImgN + 1 && reqComp != 3 && palImgN == 0) || hasTrans != 0)
                    s->ImgOutN = s->ImgN + 1;
                else
                    s->ImgOutN = s->ImgN;
                if (CreatePngImage(z, z->Expanded, rawLen, s->ImgOutN, z->Depth, color, interlace) == 0) return 0;
                if (hasTrans != 0)
                {
                    if (z->Depth == 16)
                    {
                        if (ComputeTransparency16(z, tc16, s->ImgOutN) == 0) return 0;
                    }
                    else
                    {
                        if (ComputeTransparency(z, tc, s->ImgOutN) == 0) return 0;
                    }
                }
                // stbi__de_iphone is only applied when stbi_convert_iphone_png_to_rgb was enabled (never upstream).
                if (palImgN != 0)
                {
                    // pal_img_n == 3 or 4
                    s->ImgN = palImgN; // record the actual colors we had
                    s->ImgOutN = palImgN;
                    if (reqComp >= 3) s->ImgOutN = reqComp;
                    if (ExpandPngPalette(z, palette, s->ImgOutN) == 0)
                        return 0;
                }
                else if (hasTrans != 0)
                {
                    // non-paletted image with tRNS -> source image has (constant) alpha
                    ++s->ImgN;
                }
                Free(z->Expanded); z->Expanded = null;
                // end of PNG chunk, read and skip CRC
                Get32BE(s);
                return 1;
            }
            else
            {
                // if critical, fail
                if (first != 0) return Err("first not IHDR");
                if ((c.Type & (1 << 29)) == 0)
                {
                    // Port note: stb formats this into a static (not thread-safe) buffer.
                    string invalidChunk = string.Create(24, c.Type, static (span, type) =>
                    {
                        "XXXX PNG chunk not known".CopyTo(span);
                        span[0] = (char)(byte)(type >> 24);
                        span[1] = (char)(byte)(type >> 16);
                        span[2] = (char)(byte)(type >> 8);
                        span[3] = (char)(byte)type;
                    });
                    // stbi_failure_reason() returns this as a C string: it ends at the first NUL of the chunk type.
                    int nul = invalidChunk.IndexOf('\0');
                    return Err(nul >= 0 ? invalidChunk[..nul] : invalidChunk);
                }
                Skip(s, (int)c.Length);
            }
            // end of PNG chunk, read and skip CRC
            Get32BE(s);
        }
    }

    private static void* DoPng(Png* p, int* x, int* y, int* n, int reqComp, ResultInfo* ri)
    {
        void* result = null;
        if (reqComp < 0 || reqComp > 4) return ErrPuc("bad req_comp");
        if (ParsePngFile(p, ScanLoad, reqComp) != 0)
        {
            if (p->Depth <= 8)
                ri->BitsPerChannel = 8;
            else if (p->Depth == 16)
                ri->BitsPerChannel = 16;
            else
                return ErrPuc("bad bits_per_channel");
            result = p->Out;
            p->Out = null;
            if (reqComp != 0 && reqComp != p->S->ImgOutN)
            {
                if (ri->BitsPerChannel == 8)
                    result = ConvertFormat((byte*)result, p->S->ImgOutN, reqComp, p->S->ImgX, p->S->ImgY);
                else
                    result = ConvertFormat16((ushort*)result, p->S->ImgOutN, reqComp, p->S->ImgX, p->S->ImgY);
                p->S->ImgOutN = reqComp;
                if (result == null) return result;
            }
            *x = (int)p->S->ImgX;
            *y = (int)p->S->ImgY;
            if (n != null) *n = p->S->ImgN;
        }
        Free(p->Out); p->Out = null;
        Free(p->Expanded); p->Expanded = null;
        Free(p->IData); p->IData = null;

        return result;
    }

    private static void* PngLoad(Context* s, int* x, int* y, int* comp, int reqComp, ResultInfo* ri)
    {
        Png p;
        p.S = s;
        return DoPng(&p, x, y, comp, reqComp, ri);
    }

    private static int PngTest(Context* s)
    {
        int r = CheckPngHeader(s);
        Rewind(s);
        return r;
    }

    private static int PngInfoRaw(Png* p, int* x, int* y, int* comp)
    {
        if (ParsePngFile(p, ScanHeader, 0) == 0)
        {
            Rewind(p->S);
            return 0;
        }
        if (x != null) *x = (int)p->S->ImgX;
        if (y != null) *y = (int)p->S->ImgY;
        if (comp != null) *comp = p->S->ImgN;
        return 1;
    }

    private static int PngInfo(Context* s, int* x, int* y, int* comp)
    {
        Png p;
        p.S = s;
        return PngInfoRaw(&p, x, y, comp);
    }
}
