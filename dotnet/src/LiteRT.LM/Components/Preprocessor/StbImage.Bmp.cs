// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// This file: the Microsoft/Windows BMP decoder (stbi__bmp_test, stbi__bmp_parse_header, stbi__bmp_load, stbi__bmp_info).
namespace LiteRT.LM.Components.Preprocessor;

public static unsafe partial class StbImage
{
    private static int BmpTestRaw(Context* s)
    {
        if (Get8(s) != 'B') return 0;
        if (Get8(s) != 'M') return 0;
        Get32LE(s); // discard filesize
        Get16LE(s); // discard reserved
        Get16LE(s); // discard reserved
        Get32LE(s); // discard data offset
        int sz = (int)Get32LE(s);
        return (sz == 12 || sz == 40 || sz == 56 || sz == 108 || sz == 124) ? 1 : 0;
    }

    private static int BmpTest(Context* s)
    {
        int r = BmpTestRaw(s);
        Rewind(s);
        return r;
    }

    // returns 0..31 for the highest set bit
    private static int HighBit(uint z)
    {
        int n = 0;
        if (z == 0) return -1;
        if (z >= 0x10000) { n += 16; z >>= 16; }
        if (z >= 0x00100) { n += 8; z >>= 8; }
        if (z >= 0x00010) { n += 4; z >>= 4; }
        if (z >= 0x00004) { n += 2; z >>= 2; }
        if (z >= 0x00002) { n += 1; }
        return n;
    }

    private static int BitCount(uint a)
    {
        a = (a & 0x55555555) + ((a >> 1) & 0x55555555); // max 2
        a = (a & 0x33333333) + ((a >> 2) & 0x33333333); // max 4
        a = (a + (a >> 4)) & 0x0f0f0f0f; // max 8 per 4, now 8 bits
        a = a + (a >> 8); // max 16 per 8 bits
        a = a + (a >> 16); // max 32 per 8 bits
        return (int)(a & 0xff);
    }

    private static ReadOnlySpan<uint> ShiftSignedMulTable => [0, 0xff, 0x55, 0x49, 0x11, 0x21, 0x41, 0x81, 0x01];
    private static ReadOnlySpan<int> ShiftSignedShiftTable => [0, 0, 0, 1, 0, 2, 4, 6, 0];

    // extract an arbitrarily-aligned N-bit value (N=bits) from v, and then make it 8-bits long and fractionally
    // extend it to full full range.
    private static int ShiftSigned(uint v, int shift, int bits)
    {
        if (shift < 0)
            v <<= -shift;
        else
            v >>= shift;
        v >>= 8 - bits;
        return (int)(v * ShiftSignedMulTable[bits]) >> ShiftSignedShiftTable[bits];
    }

    private struct BmpData
    {
        public int Bpp, Offset, Hsz;
        public uint Mr, Mg, Mb, Ma, AllA;
        public int ExtraRead;
    }

    private static int BmpSetMaskDefaults(BmpData* info, int compress)
    {
        // BI_BITFIELDS specifies masks explicitly, don't override
        if (compress == 3)
            return 1;

        if (compress == 0)
        {
            if (info->Bpp == 16)
            {
                info->Mr = 31u << 10;
                info->Mg = 31u << 5;
                info->Mb = 31u << 0;
            }
            else if (info->Bpp == 32)
            {
                info->Mr = 0xffu << 16;
                info->Mg = 0xffu << 8;
                info->Mb = 0xffu << 0;
                info->Ma = 0xffu << 24;
                info->AllA = 0; // if all_a is 0 at end, then we loaded alpha channel but it was all 0
            }
            else
            {
                // otherwise, use defaults, which is all-0
                info->Mr = info->Mg = info->Mb = info->Ma = 0;
            }
            return 1;
        }
        return 0; // error
    }

    private static bool BmpParseHeader(Context* s, BmpData* info)
    {
        int hsz;
        if (Get8(s) != 'B' || Get8(s) != 'M') return ErrPuc("not BMP") != null;
        Get32LE(s); // discard filesize
        Get16LE(s); // discard reserved
        Get16LE(s); // discard reserved
        info->Offset = (int)Get32LE(s);
        info->Hsz = hsz = (int)Get32LE(s);
        info->Mr = info->Mg = info->Mb = info->Ma = 0;
        info->ExtraRead = 14;

        if (info->Offset < 0) return ErrPuc("bad BMP") != null;

        if (hsz != 12 && hsz != 40 && hsz != 56 && hsz != 108 && hsz != 124) return ErrPuc("unknown BMP") != null;
        if (hsz == 12)
        {
            s->ImgX = (uint)Get16LE(s);
            s->ImgY = (uint)Get16LE(s);
        }
        else
        {
            s->ImgX = Get32LE(s);
            s->ImgY = Get32LE(s);
        }
        if (Get16LE(s) != 1) return ErrPuc("bad BMP") != null;
        info->Bpp = Get16LE(s);
        if (hsz != 12)
        {
            int compress = (int)Get32LE(s);
            if (compress == 1 || compress == 2) return ErrPuc("BMP RLE") != null;
            if (compress >= 4) return ErrPuc("BMP JPEG/PNG") != null; // this includes PNG/JPEG modes
            if (compress == 3 && info->Bpp != 16 && info->Bpp != 32) return ErrPuc("bad BMP") != null; // bitfields requires 16 or 32 bits/pixel
            Get32LE(s); // discard sizeof
            Get32LE(s); // discard hres
            Get32LE(s); // discard vres
            Get32LE(s); // discard colorsused
            Get32LE(s); // discard max important
            if (hsz == 40 || hsz == 56)
            {
                if (hsz == 56)
                {
                    Get32LE(s);
                    Get32LE(s);
                    Get32LE(s);
                    Get32LE(s);
                }
                if (info->Bpp == 16 || info->Bpp == 32)
                {
                    if (compress == 0)
                    {
                        BmpSetMaskDefaults(info, compress);
                    }
                    else if (compress == 3)
                    {
                        info->Mr = Get32LE(s);
                        info->Mg = Get32LE(s);
                        info->Mb = Get32LE(s);
                        info->ExtraRead += 12;
                        // not documented, but generated by photoshop and handled by mspaint
                        if (info->Mr == info->Mg && info->Mg == info->Mb)
                        {
                            // ?!?!?
                            return ErrPuc("bad BMP") != null;
                        }
                    }
                    else
                        return ErrPuc("bad BMP") != null;
                }
            }
            else
            {
                // V4/V5 header
                if (hsz != 108 && hsz != 124)
                    return ErrPuc("bad BMP") != null;
                info->Mr = Get32LE(s);
                info->Mg = Get32LE(s);
                info->Mb = Get32LE(s);
                info->Ma = Get32LE(s);
                if (compress != 3) // override mr/mg/mb unless in BI_BITFIELDS mode, as per docs
                    BmpSetMaskDefaults(info, compress);
                Get32LE(s); // discard color space
                for (int i = 0; i < 12; ++i)
                    Get32LE(s); // discard color space parameters
                if (hsz == 124)
                {
                    Get32LE(s); // discard rendering intent
                    Get32LE(s); // discard offset of profile data
                    Get32LE(s); // discard size of profile data
                    Get32LE(s); // discard reserved
                }
            }
        }
        return true;
    }

    private static byte* BmpLoad(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        byte* output;
        uint mr, mg, mb, ma, allA;
        byte* pal = stackalloc byte[256 * 4];
        new Span<byte>(pal, 256 * 4).Clear();
        int psize = 0, i, j, width;
        int flipVertically, pad, target;
        BmpData info;
        info = default;

        info.AllA = 255;
        if (!BmpParseHeader(s, &info))
            return null; // error code already set

        flipVertically = (int)s->ImgY > 0 ? 1 : 0;
        int signedY = (int)s->ImgY;
        s->ImgY = (uint)(signedY < 0 ? -signedY : signedY); // abs(INT_MIN) stays INT_MIN, as in C

        if (s->ImgY > MaxDimensions) return ErrPuc("too large");
        if (s->ImgX > MaxDimensions) return ErrPuc("too large");

        mr = info.Mr;
        mg = info.Mg;
        mb = info.Mb;
        ma = info.Ma;
        allA = info.AllA;

        if (info.Hsz == 12)
        {
            if (info.Bpp < 24)
                psize = (info.Offset - info.ExtraRead - 24) / 3;
        }
        else
        {
            if (info.Bpp < 16)
                psize = (info.Offset - info.ExtraRead - info.Hsz) >> 2;
        }
        if (psize == 0)
        {
            // accept some number of extra bytes after the header, but if the offset points either to before the header
            // ends or implies a large amount of extra data, reject the file as malformed
            long bytesReadSoFarL = s->CallbackAlreadyRead + (s->ImgBuffer - s->ImgBufferOriginal);
            int bytesReadSoFar = (int)bytesReadSoFarL;
            int headerLimit = 1024; // max we actually read is below 256 bytes currently.
            int extraDataLimit = 256 * 4; // what ordinarily goes here is a palette; 256 entries*4 bytes is its max size.
            if (bytesReadSoFar <= 0 || bytesReadSoFar > headerLimit)
            {
                return ErrPuc("bad header");
            }
            // we established that bytes_read_so_far is positive and sensible.
            if (info.Offset < bytesReadSoFar || info.Offset - bytesReadSoFar > extraDataLimit)
            {
                return ErrPuc("bad offset");
            }
            else
            {
                Skip(s, info.Offset - bytesReadSoFar);
            }
        }

        if (info.Bpp == 24 && ma == 0xff000000)
            s->ImgN = 3;
        else
            s->ImgN = ma != 0 ? 4 : 3;
        if (reqComp != 0 && reqComp >= 3) // we can directly decode 3 or 4
            target = reqComp;
        else
            target = s->ImgN; // if they want monochrome, we'll post-convert

        // sanity-check size
        if (!Mad3SizesValid(target, (int)s->ImgX, (int)s->ImgY, 0))
            return ErrPuc("too large");

        output = (byte*)MallocMad3(target, (int)s->ImgX, (int)s->ImgY, 0);
        if (output == null) return ErrPuc("outofmem");
        if (info.Bpp < 16)
        {
            int z = 0;
            if (psize == 0 || psize > 256) { Free(output); return ErrPuc("invalid"); }
            for (i = 0; i < psize; ++i)
            {
                pal[i * 4 + 2] = Get8(s);
                pal[i * 4 + 1] = Get8(s);
                pal[i * 4 + 0] = Get8(s);
                if (info.Hsz != 12) Get8(s);
                pal[i * 4 + 3] = 255;
            }
            Skip(s, info.Offset - info.ExtraRead - info.Hsz - psize * (info.Hsz == 12 ? 3 : 4));
            if (info.Bpp == 1) width = (int)((s->ImgX + 7) >> 3);
            else if (info.Bpp == 4) width = (int)((s->ImgX + 1) >> 1);
            else if (info.Bpp == 8) width = (int)s->ImgX;
            else { Free(output); return ErrPuc("bad bpp"); }
            pad = (-width) & 3;
            if (info.Bpp == 1)
            {
                for (j = 0; j < (int)s->ImgY; ++j)
                {
                    int bitOffset = 7, v = Get8(s);
                    for (i = 0; i < (int)s->ImgX; ++i)
                    {
                        int color = (v >> bitOffset) & 0x1;
                        output[z++] = pal[color * 4 + 0];
                        output[z++] = pal[color * 4 + 1];
                        output[z++] = pal[color * 4 + 2];
                        if (target == 4) output[z++] = 255;
                        if (i + 1 == (int)s->ImgX) break;
                        if (--bitOffset < 0)
                        {
                            bitOffset = 7;
                            v = Get8(s);
                        }
                    }
                    Skip(s, pad);
                }
            }
            else
            {
                for (j = 0; j < (int)s->ImgY; ++j)
                {
                    for (i = 0; i < (int)s->ImgX; i += 2)
                    {
                        int v = Get8(s), v2 = 0;
                        if (info.Bpp == 4)
                        {
                            v2 = v & 15;
                            v >>= 4;
                        }
                        output[z++] = pal[v * 4 + 0];
                        output[z++] = pal[v * 4 + 1];
                        output[z++] = pal[v * 4 + 2];
                        if (target == 4) output[z++] = 255;
                        if (i + 1 == (int)s->ImgX) break;
                        v = info.Bpp == 8 ? Get8(s) : v2;
                        output[z++] = pal[v * 4 + 0];
                        output[z++] = pal[v * 4 + 1];
                        output[z++] = pal[v * 4 + 2];
                        if (target == 4) output[z++] = 255;
                    }
                    Skip(s, pad);
                }
            }
        }
        else
        {
            int rshift = 0, gshift = 0, bshift = 0, ashift = 0, rcount = 0, gcount = 0, bcount = 0, acount = 0;
            int z = 0;
            int easy = 0;
            Skip(s, info.Offset - info.ExtraRead - info.Hsz);
            if (info.Bpp == 24) width = 3 * (int)s->ImgX;
            else if (info.Bpp == 16) width = 2 * (int)s->ImgX;
            else /* bpp = 32 and pad = 0 */ width = 0;
            pad = (-width) & 3;
            if (info.Bpp == 24)
            {
                easy = 1;
            }
            else if (info.Bpp == 32)
            {
                if (mb == 0xff && mg == 0xff00 && mr == 0x00ff0000 && ma == 0xff000000)
                    easy = 2;
            }
            if (easy == 0)
            {
                if (mr == 0 || mg == 0 || mb == 0) { Free(output); return ErrPuc("bad masks"); }
                // right shift amt to put high bit in position #7
                rshift = HighBit(mr) - 7; rcount = BitCount(mr);
                gshift = HighBit(mg) - 7; gcount = BitCount(mg);
                bshift = HighBit(mb) - 7; bcount = BitCount(mb);
                ashift = HighBit(ma) - 7; acount = BitCount(ma);
                if (rcount > 8 || gcount > 8 || bcount > 8 || acount > 8) { Free(output); return ErrPuc("bad masks"); }
            }
            for (j = 0; j < (int)s->ImgY; ++j)
            {
                if (easy != 0)
                {
                    for (i = 0; i < (int)s->ImgX; ++i)
                    {
                        byte a;
                        output[z + 2] = Get8(s);
                        output[z + 1] = Get8(s);
                        output[z + 0] = Get8(s);
                        z += 3;
                        a = easy == 2 ? Get8(s) : (byte)255;
                        allA |= a;
                        if (target == 4) output[z++] = a;
                    }
                }
                else
                {
                    int bpp = info.Bpp;
                    for (i = 0; i < (int)s->ImgX; ++i)
                    {
                        uint v = bpp == 16 ? (uint)Get16LE(s) : Get32LE(s);
                        uint a;
                        output[z++] = (byte)ShiftSigned(v & mr, rshift, rcount);
                        output[z++] = (byte)ShiftSigned(v & mg, gshift, gcount);
                        output[z++] = (byte)ShiftSigned(v & mb, bshift, bcount);
                        a = ma != 0 ? (uint)ShiftSigned(v & ma, ashift, acount) : 255u;
                        allA |= a;
                        if (target == 4) output[z++] = (byte)a;
                    }
                }
                Skip(s, pad);
            }
        }

        // if alpha channel is all 0s, replace with all 255s
        if (target == 4 && allA == 0)
            for (i = (int)(4 * s->ImgX * s->ImgY) - 1; i >= 0; i -= 4)
                output[i] = 255;

        if (flipVertically != 0)
        {
            byte t;
            for (j = 0; j < (int)s->ImgY >> 1; ++j)
            {
                byte* p1 = output + j * s->ImgX * target;
                byte* p2 = output + (s->ImgY - 1 - j) * s->ImgX * target;
                for (i = 0; i < (int)s->ImgX * target; ++i)
                {
                    t = p1[i]; p1[i] = p2[i]; p2[i] = t;
                }
            }
        }

        if (reqComp != 0 && reqComp != target)
        {
            output = ConvertFormat(output, target, reqComp, s->ImgX, s->ImgY);
            if (output == null) return output; // stbi__convert_format frees input on failure
        }

        *x = (int)s->ImgX;
        *y = (int)s->ImgY;
        if (comp != null) *comp = s->ImgN;
        return output;
    }

    private static int BmpInfo(Context* s, int* x, int* y, int* comp)
    {
        BmpData info = default;
        info.AllA = 255;
        if (!BmpParseHeader(s, &info))
        {
            Rewind(s);
            return 0;
        }
        if (x != null) *x = (int)s->ImgX;
        if (y != null) *y = (int)s->ImgY;
        if (comp != null)
        {
            if (info.Bpp == 24 && info.Ma == 0xff000000)
                *comp = 3;
            else
                *comp = info.Ma != 0 ? 4 : 3;
        }
        return 1;
    }
}
