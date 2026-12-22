// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// This file: the GIF decoder (stbi__gif_test, stbi__gif_header, stbi__process_gif_raster, stbi__gif_load_next,
// stbi__gif_load, stbi__gif_info). stbi_load returns the first frame only.
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.Preprocessor;

public static unsafe partial class StbImage
{
    [StructLayout(LayoutKind.Sequential)]
    private struct GifLzw
    {
        public short Prefix;
        public byte First;
        public byte Suffix;
    }

    // Port note: stbi__gif's pal[256][4] / lpal[256][4] / codes[8192] are separate arrays after the struct in one
    // zeroed allocation (the C code keeps the struct on the stack and memsets it).
    [StructLayout(LayoutKind.Sequential)]
    private struct Gif
    {
        public int W, H;
        public byte* Out;        // output buffer (always 4 components)
        public byte* Background; // The current "background" as far as a gif is concerned
        public byte* History;
        public int Flags, BgIndex, Ratio, Transparent, EFlags;
        public byte* Pal;        // [256][4]
        public byte* LPal;       // [256][4]
        public GifLzw* Codes;    // [8192]
        public byte* ColorTable;
        public int Parse, Step;
        public int LFlags;
        public int StartX, StartY;
        public int MaxX, MaxY;
        public int CurX, CurY;
        public int LineSize;
        public int Delay;
    }

    private static int GifTestRaw(Context* s)
    {
        if (Get8(s) != 'G' || Get8(s) != 'I' || Get8(s) != 'F' || Get8(s) != '8') return 0;
        int sz = Get8(s);
        if (sz != '9' && sz != '7') return 0;
        if (Get8(s) != 'a') return 0;
        return 1;
    }

    private static int GifTest(Context* s)
    {
        int r = GifTestRaw(s);
        Rewind(s);
        return r;
    }

    private static void GifParseColortable(Context* s, byte* pal, int numEntries, int transp)
    {
        for (int i = 0; i < numEntries; ++i)
        {
            pal[i * 4 + 2] = Get8(s);
            pal[i * 4 + 1] = Get8(s);
            pal[i * 4 + 0] = Get8(s);
            pal[i * 4 + 3] = (byte)(transp == i ? 0 : 255);
        }
    }

    private static int GifHeader(Context* s, Gif* g, int* comp, int isInfo)
    {
        byte version;
        if (Get8(s) != 'G' || Get8(s) != 'I' || Get8(s) != 'F' || Get8(s) != '8')
            return Err("not GIF");

        version = Get8(s);
        if (version != '7' && version != '9') return Err("not GIF");
        if (Get8(s) != 'a') return Err("not GIF");

        t_failureReason = "";
        g->W = Get16LE(s);
        g->H = Get16LE(s);
        g->Flags = Get8(s);
        g->BgIndex = Get8(s);
        g->Ratio = Get8(s);
        g->Transparent = -1;

        if (g->W > MaxDimensions) return Err("too large");
        if (g->H > MaxDimensions) return Err("too large");

        if (comp != null) *comp = 4; // can't actually tell whether it's 3 or 4 until we parse the comments

        if (isInfo != 0) return 1;

        if ((g->Flags & 0x80) != 0)
            GifParseColortable(s, g->Pal, 2 << (g->Flags & 7), -1);

        return 1;
    }

    // Port note: stbi__out_gif_code recurses on the prefix chain before emitting the code's own pixel; the chain is
    // walked into a buffer and emitted root first instead, which performs the same steps in the same order (prefixes
    // always have lower indices than their codes, so the chain is at most 8192 long).
    private static void OutGifCode(Gif* g, ushort code, ushort* chain)
    {
        int n = 0;
        int c = code;
        for (;;)
        {
            chain[n++] = (ushort)c;
            int prefix = g->Codes[c].Prefix;
            if (prefix < 0) break;
            c = prefix;
        }
        while (n > 0)
            OutGifCodeOne(g, chain[--n]);
    }

    private static void OutGifCodeOne(Gif* g, ushort code)
    {
        byte* p, c;
        int idx;

        if (g->CurY >= g->MaxY) return;

        idx = g->CurX + g->CurY;
        p = &g->Out[idx];
        g->History[idx / 4] = 1;

        c = &g->ColorTable[g->Codes[code].Suffix * 4];
        if (c[3] > 128)
        {
            // don't render transparent pixels;
            p[0] = c[2];
            p[1] = c[1];
            p[2] = c[0];
            p[3] = c[3];
        }
        g->CurX += 4;

        if (g->CurX >= g->MaxX)
        {
            g->CurX = g->StartX;
            g->CurY += g->Step;

            while (g->CurY >= g->MaxY && g->Parse > 0)
            {
                g->Step = (1 << g->Parse) * g->LineSize;
                g->CurY = g->StartY + (g->Step >> 1);
                --g->Parse;
            }
        }
    }

    private static byte* ProcessGifRaster(Context* s, Gif* g)
    {
        byte lzwCs;
        int len, initCode;
        uint first;
        int codesize, codemask, avail, oldcode, bits, validBits, clear;
        GifLzw* p;
        ushort* chain = stackalloc ushort[8192 + 1];

        lzwCs = Get8(s);
        if (lzwCs > 12) return null;
        clear = 1 << lzwCs;
        first = 1;
        codesize = lzwCs + 1;
        codemask = (1 << codesize) - 1;
        bits = 0;
        validBits = 0;
        for (initCode = 0; initCode < clear; initCode++)
        {
            g->Codes[initCode].Prefix = -1;
            g->Codes[initCode].First = (byte)initCode;
            g->Codes[initCode].Suffix = (byte)initCode;
        }

        // support no starting clear code
        avail = clear + 2;
        oldcode = -1;

        len = 0;
        for (;;)
        {
            if (validBits < codesize)
            {
                if (len == 0)
                {
                    len = Get8(s); // start new block
                    if (len == 0)
                        return g->Out;
                }
                --len;
                bits |= Get8(s) << validBits;
                validBits += 8;
            }
            else
            {
                int code = bits & codemask;
                bits >>= codesize;
                validBits -= codesize;
                if (code == clear)
                {
                    // clear code
                    codesize = lzwCs + 1;
                    codemask = (1 << codesize) - 1;
                    avail = clear + 2;
                    oldcode = -1;
                    first = 0;
                }
                else if (code == clear + 1)
                {
                    // end of stream code
                    Skip(s, len);
                    while ((len = Get8(s)) > 0)
                        Skip(s, len);
                    return g->Out;
                }
                else if (code <= avail)
                {
                    if (first != 0)
                    {
                        return ErrPuc("no clear code");
                    }

                    if (oldcode >= 0)
                    {
                        p = &g->Codes[avail++];
                        if (avail > 8192)
                        {
                            return ErrPuc("too many codes");
                        }

                        p->Prefix = (short)oldcode;
                        p->First = g->Codes[oldcode].First;
                        p->Suffix = code == avail ? p->First : g->Codes[code].First;
                    }
                    else if (code == avail)
                        return ErrPuc("illegal code in raster");

                    OutGifCode(g, (ushort)code, chain);

                    if ((avail & codemask) == 0 && avail <= 0x0FFF)
                    {
                        codesize++;
                        codemask = (1 << codesize) - 1;
                    }

                    oldcode = code;
                }
                else
                {
                    return ErrPuc("illegal code in raster");
                }
            }
        }
    }

    // stb_image only returns the first frame, so the disposal handling of later frames is never reached from
    // stbi_load; it is ported for completeness of stbi__gif_load_next.
    private static byte* GifLoadNext(Context* s, Gif* g, int* comp, byte* twoBack)
    {
        int dispose;
        int firstFrame;
        int pi;
        int pcount;

        // on first frame, any non-written pixels get the background colour (non-transparent)
        firstFrame = 0;
        if (g->Out == null)
        {
            if (GifHeader(s, g, comp, 0) == 0) return null; // stbi__g_failure_reason set by stbi__gif_header
            if (!Mad3SizesValid(4, g->W, g->H, 0))
                return ErrPuc("too large");
            pcount = g->W * g->H;
            g->Out = (byte*)Malloc(4 * pcount);
            g->Background = (byte*)Malloc(4 * pcount);
            g->History = (byte*)Malloc(pcount);
            if (g->Out == null || g->Background == null || g->History == null)
                return ErrPuc("outofmem");

            // image is treated as "transparent" at the start - ie, nothing overwrites the current background;
            // (the blocks are zeroed already, as the C memsets do)
            firstFrame = 1;
        }
        else
        {
            // second frame - how do we dispose of the previous one?
            dispose = (g->EFlags & 0x1C) >> 2;
            pcount = g->W * g->H;

            if (dispose == 3 && twoBack == null)
            {
                dispose = 2; // if I don't have an image to revert back to, default to the old background
            }

            if (dispose == 3)
            {
                // use previous graphic
                for (pi = 0; pi < pcount; ++pi)
                {
                    if (g->History[pi] != 0)
                        Buffer.MemoryCopy(&twoBack[pi * 4], &g->Out[pi * 4], 4, 4);
                }
            }
            else if (dispose == 2)
            {
                // restore what was changed last frame to background before that frame;
                for (pi = 0; pi < pcount; ++pi)
                {
                    if (g->History[pi] != 0)
                        Buffer.MemoryCopy(&g->Background[pi * 4], &g->Out[pi * 4], 4, 4);
                }
            }

            // background is what out is after the undoing of the previou frame;
            Buffer.MemoryCopy(g->Out, g->Background, 4 * g->W * g->H, 4 * g->W * g->H);
        }

        // clear my history;
        new Span<byte>(g->History, g->W * g->H).Clear();

        for (;;)
        {
            int tag = Get8(s);
            switch (tag)
            {
                case 0x2C: // Image Descriptor
                {
                    int x, y, w, h;
                    byte* o;

                    x = Get16LE(s);
                    y = Get16LE(s);
                    w = Get16LE(s);
                    h = Get16LE(s);
                    if (((x + w) > g->W) || ((y + h) > g->H))
                        return ErrPuc("bad Image Descriptor");

                    g->LineSize = g->W * 4;
                    g->StartX = x * 4;
                    g->StartY = y * g->LineSize;
                    g->MaxX = g->StartX + w * 4;
                    g->MaxY = g->StartY + h * g->LineSize;
                    g->CurX = g->StartX;
                    g->CurY = g->StartY;

                    // if the width of the specified rectangle is 0, that means we may not see *any* pixels or the
                    // image is malformed; to make sure this is caught, move the current y down to max_y (which is
                    // what out_gif_code checks).
                    if (w == 0)
                        g->CurY = g->MaxY;

                    g->LFlags = Get8(s);

                    if ((g->LFlags & 0x40) != 0)
                    {
                        g->Step = 8 * g->LineSize; // first interlaced spacing
                        g->Parse = 3;
                    }
                    else
                    {
                        g->Step = g->LineSize;
                        g->Parse = 0;
                    }

                    if ((g->LFlags & 0x80) != 0)
                    {
                        GifParseColortable(s, g->LPal, 2 << (g->LFlags & 7), (g->EFlags & 0x01) != 0 ? g->Transparent : -1);
                        g->ColorTable = g->LPal;
                    }
                    else if ((g->Flags & 0x80) != 0)
                    {
                        g->ColorTable = g->Pal;
                    }
                    else
                        return ErrPuc("missing color table");

                    o = ProcessGifRaster(s, g);
                    if (o == null) return null;

                    // if this was the first frame,
                    pcount = g->W * g->H;
                    if (firstFrame != 0 && g->BgIndex > 0)
                    {
                        // if first frame, any pixel not drawn to gets the background color
                        for (pi = 0; pi < pcount; ++pi)
                        {
                            if (g->History[pi] == 0)
                            {
                                g->Pal[g->BgIndex * 4 + 3] = 255; // just in case it was made transparent, undo that; It will be reset next frame if need be;
                                Buffer.MemoryCopy(&g->Pal[g->BgIndex * 4], &g->Out[pi * 4], 4, 4);
                            }
                        }
                    }

                    return o;
                }

                case 0x21: // Comment Extension.
                {
                    int len;
                    int ext = Get8(s);
                    if (ext == 0xF9)
                    {
                        // Graphic Control Extension.
                        len = Get8(s);
                        if (len == 4)
                        {
                            g->EFlags = Get8(s);
                            g->Delay = 10 * Get16LE(s); // delay - 1/100th of a second, saving as 1/1000ths.

                            // unset old transparent
                            if (g->Transparent >= 0)
                            {
                                g->Pal[g->Transparent * 4 + 3] = 255;
                            }
                            if ((g->EFlags & 0x01) != 0)
                            {
                                g->Transparent = Get8(s);
                                if (g->Transparent >= 0)
                                {
                                    g->Pal[g->Transparent * 4 + 3] = 0;
                                }
                            }
                            else
                            {
                                // don't need transparent
                                Skip(s, 1);
                                g->Transparent = -1;
                            }
                        }
                        else
                        {
                            Skip(s, len);
                            break;
                        }
                    }
                    while ((len = Get8(s)) != 0)
                    {
                        Skip(s, len);
                    }
                    break;
                }

                case 0x3B: // gif stream termination code
                    return (byte*)s; // using '1' causes warning on some compilers

                default:
                    return ErrPuc("unknown code");
            }
        }
    }

    private static Gif* AllocGif()
    {
        long size = sizeof(Gif) + 256 * 4 + 256 * 4 + 8192L * sizeof(GifLzw);
        byte* p = (byte*)Malloc(size);
        if (p == null) return null;
        var g = (Gif*)p;
        p += sizeof(Gif);
        g->Pal = p; p += 256 * 4;
        g->LPal = p; p += 256 * 4;
        g->Codes = (GifLzw*)p;
        return g;
    }

    private static byte* GifLoad(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        byte* u;
        Gif* g = AllocGif();
        if (g == null) return ErrPuc("outofmem");

        u = GifLoadNext(s, g, comp, null);
        if (u == (byte*)s) u = null; // end of animated gif marker
        if (u != null)
        {
            *x = g->W;
            *y = g->H;

            // moved conversion to after successful load so that the same can be done for multiple frames.
            if (reqComp != 0 && reqComp != 4)
                u = ConvertFormat(u, 4, reqComp, (uint)g->W, (uint)g->H);
        }
        else if (g->Out != null)
        {
            // if there was an error and we allocated an image buffer, free it!
            Free(g->Out);
        }

        // free buffers needed for multiple frame loading;
        Free(g->History);
        Free(g->Background);
        Free(g);

        return u;
    }

    // Port note: stbi__gif_info_raw has no return statement on its success path (undefined behaviour); the builds
    // tried (gcc -O2 as C and C++, clang++ -O2) all report success there, so the port returns 1.
    private static int GifInfoRaw(Context* s, int* x, int* y, int* comp)
    {
        Gif* g = AllocGif();
        if (g == null) return Err("outofmem");
        if (GifHeader(s, g, comp, 1) == 0)
        {
            Free(g);
            Rewind(s);
            return 0;
        }
        if (x != null) *x = g->W;
        if (y != null) *y = g->H;
        Free(g);
        return 1;
    }

    private static int GifInfo(Context* s, int* x, int* y, int* comp) => GifInfoRaw(s, x, y, comp);
}
