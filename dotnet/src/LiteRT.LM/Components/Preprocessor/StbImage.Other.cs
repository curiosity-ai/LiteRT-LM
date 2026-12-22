// Port of the decoders of stb_image.h (commit f58f558) that support/preprocessor/stb_image_preprocessor.cc uses.
//
// This file: the remaining formats upstream's build compiles in and stbi__load_main probes: Photoshop PSD, Softimage
// PIC, PNM (P5/P6), Radiance HDR (with stbi__hdr_to_ldr) and Targa TGA, each with its stbi__*_info.
namespace LiteRT.LM.Components.Preprocessor;

public static unsafe partial class StbImage
{
    // ---------------------------------------------------------------------------------------------------------------
    // Targa Truevision - TGA

    private static int TgaGetComp(int bitsPerPixel, int isGrey, int* isRgb16)
    {
        // only RGB or RGBA (incl. 16bit) or grey allowed
        if (isRgb16 != null) *isRgb16 = 0;
        switch (bitsPerPixel)
        {
            case 8: return 1; // STBI_grey
            case 16:
                if (isGrey != 0) return 2; // STBI_grey_alpha
                if (isRgb16 != null) *isRgb16 = 1;
                return 3;
            case 15:
                if (isRgb16 != null) *isRgb16 = 1;
                return 3; // STBI_rgb
            case 24:
            case 32: return bitsPerPixel / 8;
            default: return 0;
        }
    }

    private static int TgaInfo(Context* s, int* x, int* y, int* comp)
    {
        int tgaW, tgaH, tgaComp, tgaImageType, tgaBitsPerPixel, tgaColormapBpp;
        int sz, tgaColormapType;
        Get8(s); // discard Offset
        tgaColormapType = Get8(s); // colormap type
        if (tgaColormapType > 1)
        {
            Rewind(s);
            return 0; // only RGB or indexed allowed
        }
        tgaImageType = Get8(s); // image type
        if (tgaColormapType == 1)
        {
            // colormapped (paletted) image
            if (tgaImageType != 1 && tgaImageType != 9)
            {
                Rewind(s);
                return 0;
            }
            Skip(s, 4); // skip index of first colormap entry and number of entries
            sz = Get8(s); // check bits per palette color entry
            if ((sz != 8) && (sz != 15) && (sz != 16) && (sz != 24) && (sz != 32))
            {
                Rewind(s);
                return 0;
            }
            Skip(s, 4); // skip image x and y origin
            tgaColormapBpp = sz;
        }
        else
        {
            // "normal" image w/o colormap - only RGB or grey allowed, +/- RLE
            if ((tgaImageType != 2) && (tgaImageType != 3) && (tgaImageType != 10) && (tgaImageType != 11))
            {
                Rewind(s);
                return 0; // only RGB or grey allowed, +/- RLE
            }
            Skip(s, 9); // skip colormap specification and image x/y origin
            tgaColormapBpp = 0;
        }
        tgaW = Get16LE(s);
        if (tgaW < 1)
        {
            Rewind(s);
            return 0; // test width
        }
        tgaH = Get16LE(s);
        if (tgaH < 1)
        {
            Rewind(s);
            return 0; // test height
        }
        tgaBitsPerPixel = Get8(s); // bits per pixel
        Get8(s); // ignore alpha bits
        if (tgaColormapBpp != 0)
        {
            if ((tgaBitsPerPixel != 8) && (tgaBitsPerPixel != 16))
            {
                // when using a colormap, tga_bits_per_pixel is the size of the indexes
                Rewind(s);
                return 0;
            }
            tgaComp = TgaGetComp(tgaColormapBpp, 0, null);
        }
        else
        {
            tgaComp = TgaGetComp(tgaBitsPerPixel, (tgaImageType == 3) || (tgaImageType == 11) ? 1 : 0, null);
        }
        if (tgaComp == 0)
        {
            Rewind(s);
            return 0;
        }
        if (x != null) *x = tgaW;
        if (y != null) *y = tgaH;
        if (comp != null) *comp = tgaComp;
        return 1; // seems to have passed everything
    }

    private static int TgaTest(Context* s)
    {
        int res = 0;
        int sz, tgaColorType;
        Get8(s); // discard Offset
        tgaColorType = Get8(s); // color type
        if (tgaColorType > 1) goto errorEnd; // only RGB or indexed allowed
        sz = Get8(s); // image type
        if (tgaColorType == 1)
        {
            // colormapped (paletted) image
            if (sz != 1 && sz != 9) goto errorEnd; // colortype 1 demands image type 1 or 9
            Skip(s, 4); // skip index of first colormap entry and number of entries
            sz = Get8(s); // check bits per palette color entry
            if ((sz != 8) && (sz != 15) && (sz != 16) && (sz != 24) && (sz != 32)) goto errorEnd;
            Skip(s, 4); // skip image x and y origin
        }
        else
        {
            // "normal" image w/o colormap
            if ((sz != 2) && (sz != 3) && (sz != 10) && (sz != 11)) goto errorEnd; // only RGB or grey allowed, +/- RLE
            Skip(s, 9); // skip colormap specification and image x/y origin
        }
        if (Get16LE(s) < 1) goto errorEnd; // test width
        if (Get16LE(s) < 1) goto errorEnd; // test height
        sz = Get8(s); // bits per pixel
        if ((tgaColorType == 1) && (sz != 8) && (sz != 16)) goto errorEnd; // for colormapped images, bpp is size of an index
        if ((sz != 8) && (sz != 15) && (sz != 16) && (sz != 24) && (sz != 32)) goto errorEnd;

        res = 1; // if we got this far, everything's good and we can return 1 instead of 0

    errorEnd:
        Rewind(s);
        return res;
    }

    // read 16bit value and convert to 24bit RGB
    private static void TgaReadRgb16(Context* s, byte* output)
    {
        ushort px = (ushort)Get16LE(s);
        ushort fiveBitMask = 31;
        // we have 3 channels with 5bits each
        int r = (px >> 10) & fiveBitMask;
        int g = (px >> 5) & fiveBitMask;
        int b = px & fiveBitMask;
        // Note that this saves the data in RGB(A) order, so it doesn't need to be swapped later
        output[0] = (byte)((r * 255) / 31);
        output[1] = (byte)((g * 255) / 31);
        output[2] = (byte)((b * 255) / 31);
    }

    private static byte* TgaLoad(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        // read in the TGA header stuff
        int tgaOffset = Get8(s);
        int tgaIndexed = Get8(s);
        int tgaImageType = Get8(s);
        int tgaIsRle = 0;
        int tgaPaletteStart = Get16LE(s);
        int tgaPaletteLen = Get16LE(s);
        int tgaPaletteBits = Get8(s);
        Get16LE(s); // tga_x_origin
        Get16LE(s); // tga_y_origin
        int tgaWidth = Get16LE(s);
        int tgaHeight = Get16LE(s);
        int tgaBitsPerPixel = Get8(s);
        int tgaComp, tgaRgb16 = 0;
        int tgaInverted = Get8(s);
        // image data
        byte* tgaData;
        byte* tgaPalette = null;
        int i, j;
        byte* rawData = stackalloc byte[4];
        rawData[0] = rawData[1] = rawData[2] = rawData[3] = 0;
        int rleCount = 0;
        int rleRepeating = 0;
        int readNextPixel = 1;

        if (tgaHeight > MaxDimensions) return ErrPuc("too large");
        if (tgaWidth > MaxDimensions) return ErrPuc("too large");

        // do a tiny bit of precessing
        if (tgaImageType >= 8)
        {
            tgaImageType -= 8;
            tgaIsRle = 1;
        }
        tgaInverted = 1 - ((tgaInverted >> 5) & 1);

        // If I'm paletted, then I'll use the number of bits from the palette
        if (tgaIndexed != 0) tgaComp = TgaGetComp(tgaPaletteBits, 0, &tgaRgb16);
        else tgaComp = TgaGetComp(tgaBitsPerPixel, tgaImageType == 3 ? 1 : 0, &tgaRgb16);

        if (tgaComp == 0) // shouldn't really happen, stbi__tga_test() should have ensured basic consistency
            return ErrPuc("bad format");

        // tga info
        *x = tgaWidth;
        *y = tgaHeight;
        if (comp != null) *comp = tgaComp;

        if (!Mad3SizesValid(tgaWidth, tgaHeight, tgaComp, 0))
            return ErrPuc("too large");

        tgaData = (byte*)MallocMad3(tgaWidth, tgaHeight, tgaComp, 0);
        if (tgaData == null) return ErrPuc("outofmem");

        // skip to the data's starting position (offset usually = 0)
        Skip(s, tgaOffset);

        if (tgaIndexed == 0 && tgaIsRle == 0 && tgaRgb16 == 0)
        {
            for (i = 0; i < tgaHeight; ++i)
            {
                int row = tgaInverted != 0 ? tgaHeight - i - 1 : i;
                byte* tgaRow = tgaData + row * tgaWidth * tgaComp;
                GetN(s, tgaRow, tgaWidth * tgaComp);
            }
        }
        else
        {
            // do I need to load a palette?
            if (tgaIndexed != 0)
            {
                if (tgaPaletteLen == 0)
                {
                    // you have to have at least one entry!
                    Free(tgaData);
                    return ErrPuc("bad palette");
                }

                // any data to skip? (offset usually = 0)
                Skip(s, tgaPaletteStart);
                // load the palette
                tgaPalette = (byte*)MallocMad2(tgaPaletteLen, tgaComp, 0);
                if (tgaPalette == null)
                {
                    Free(tgaData);
                    return ErrPuc("outofmem");
                }
                if (tgaRgb16 != 0)
                {
                    byte* palEntry = tgaPalette;
                    for (i = 0; i < tgaPaletteLen; ++i)
                    {
                        TgaReadRgb16(s, palEntry);
                        palEntry += tgaComp;
                    }
                }
                else if (GetN(s, tgaPalette, tgaPaletteLen * tgaComp) == 0)
                {
                    Free(tgaData);
                    Free(tgaPalette);
                    return ErrPuc("bad palette");
                }
            }
            // load the data
            for (i = 0; i < tgaWidth * tgaHeight; ++i)
            {
                // if I'm in RLE mode, do I need to get a RLE stbi__pngchunk?
                if (tgaIsRle != 0)
                {
                    if (rleCount == 0)
                    {
                        // yep, get the next byte as a RLE command
                        int rleCmd = Get8(s);
                        rleCount = 1 + (rleCmd & 127);
                        rleRepeating = rleCmd >> 7;
                        readNextPixel = 1;
                    }
                    else if (rleRepeating == 0)
                    {
                        readNextPixel = 1;
                    }
                }
                else
                {
                    readNextPixel = 1;
                }
                // OK, if I need to read a pixel, do it now
                if (readNextPixel != 0)
                {
                    // load however much data we did have
                    if (tgaIndexed != 0)
                    {
                        // read in index, then perform the lookup
                        int palIdx = tgaBitsPerPixel == 8 ? Get8(s) : Get16LE(s);
                        if (palIdx >= tgaPaletteLen)
                        {
                            // invalid index
                            palIdx = 0;
                        }
                        palIdx *= tgaComp;
                        for (j = 0; j < tgaComp; ++j)
                        {
                            rawData[j] = tgaPalette[palIdx + j];
                        }
                    }
                    else if (tgaRgb16 != 0)
                    {
                        TgaReadRgb16(s, rawData);
                    }
                    else
                    {
                        // read in the data raw
                        for (j = 0; j < tgaComp; ++j)
                        {
                            rawData[j] = Get8(s);
                        }
                    }
                    // clear the reading flag for the next pixel
                    readNextPixel = 0;
                } // end of reading a pixel

                // copy data
                for (j = 0; j < tgaComp; ++j)
                    tgaData[i * tgaComp + j] = rawData[j];

                // in case we're in RLE mode, keep counting down
                --rleCount;
            }
            // do I need to invert the image?
            if (tgaInverted != 0)
            {
                for (j = 0; j * 2 < tgaHeight; ++j)
                {
                    int index1 = j * tgaWidth * tgaComp;
                    int index2 = (tgaHeight - 1 - j) * tgaWidth * tgaComp;
                    for (i = tgaWidth * tgaComp; i > 0; --i)
                    {
                        byte temp = tgaData[index1];
                        tgaData[index1] = tgaData[index2];
                        tgaData[index2] = temp;
                        ++index1;
                        ++index2;
                    }
                }
            }
            // clear my palette, if I had one
            if (tgaPalette != null)
            {
                Free(tgaPalette);
            }
        }

        // swap RGB - if the source data was RGB16, it already is in the right order
        if (tgaComp >= 3 && tgaRgb16 == 0)
        {
            byte* tgaPixel = tgaData;
            for (i = 0; i < tgaWidth * tgaHeight; ++i)
            {
                byte temp = tgaPixel[0];
                tgaPixel[0] = tgaPixel[2];
                tgaPixel[2] = temp;
                tgaPixel += tgaComp;
            }
        }

        // convert to target component count
        if (reqComp != 0 && reqComp != tgaComp)
            tgaData = ConvertFormat(tgaData, tgaComp, reqComp, (uint)tgaWidth, (uint)tgaHeight);

        return tgaData;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Photoshop PSD loader

    private static int PsdTest(Context* s)
    {
        int r = Get32BE(s) == 0x38425053 ? 1 : 0;
        Rewind(s);
        return r;
    }

    private static int PsdInfo(Context* s, int* x, int* y, int* comp)
    {
        int channelCount, dummy, depth;
        if (x == null) x = &dummy;
        if (y == null) y = &dummy;
        if (comp == null) comp = &dummy;
        if (Get32BE(s) != 0x38425053)
        {
            Rewind(s);
            return 0;
        }
        if (Get16BE(s) != 1)
        {
            Rewind(s);
            return 0;
        }
        Skip(s, 6);
        channelCount = Get16BE(s);
        if (channelCount < 0 || channelCount > 16)
        {
            Rewind(s);
            return 0;
        }
        *y = (int)Get32BE(s);
        *x = (int)Get32BE(s);
        depth = Get16BE(s);
        if (depth != 8 && depth != 16)
        {
            Rewind(s);
            return 0;
        }
        if (Get16BE(s) != 3)
        {
            Rewind(s);
            return 0;
        }
        *comp = 4;
        return 1;
    }

    private static int PsdDecodeRle(Context* s, byte* p, int pixelCount)
    {
        int count, nleft, len;

        count = 0;
        while ((nleft = pixelCount - count) > 0)
        {
            len = Get8(s);
            if (len == 128)
            {
                // No-op.
            }
            else if (len < 128)
            {
                // Copy next len+1 bytes literally.
                len++;
                if (len > nleft) return 0; // corrupt data
                count += len;
                while (len != 0)
                {
                    *p = Get8(s);
                    p += 4;
                    len--;
                }
            }
            else if (len > 128)
            {
                byte val;
                // Next -len+1 bytes in the dest are replicated from next source byte. (Interpret len as a negative 8-bit int.)
                len = 257 - len;
                if (len > nleft) return 0; // corrupt data
                val = Get8(s);
                count += len;
                while (len != 0)
                {
                    *p = val;
                    p += 4;
                    len--;
                }
            }
        }

        return 1;
    }

    private static void* PsdLoad(Context* s, int* x, int* y, int* comp, int reqComp, ResultInfo* ri, int bpc)
    {
        int pixelCount;
        int channelCount, compression;
        int channel, i;
        int bitdepth;
        int w, h;
        byte* output;

        // Check identifier
        if (Get32BE(s) != 0x38425053) // "8BPS"
            return ErrPuc("not PSD");

        // Check file type version.
        if (Get16BE(s) != 1)
            return ErrPuc("wrong version");

        // Skip 6 reserved bytes.
        Skip(s, 6);

        // Read the number of channels (R, G, B, A, etc).
        channelCount = Get16BE(s);
        if (channelCount < 0 || channelCount > 16)
            return ErrPuc("wrong channel count");

        // Read the rows and columns of the image.
        h = (int)Get32BE(s);
        w = (int)Get32BE(s);

        if (h > MaxDimensions) return ErrPuc("too large");
        if (w > MaxDimensions) return ErrPuc("too large");

        // Make sure the depth is 8 bits.
        bitdepth = Get16BE(s);
        if (bitdepth != 8 && bitdepth != 16)
            return ErrPuc("unsupported bit depth");

        // Make sure the color mode is RGB.
        if (Get16BE(s) != 3)
            return ErrPuc("wrong color format");

        // Skip the Mode Data.  (It's the palette for indexed color; other info for other modes.)
        Skip(s, (int)Get32BE(s));

        // Skip the image resources.  (resolution, pen tool paths, etc)
        Skip(s, (int)Get32BE(s));

        // Skip the reserved data.
        Skip(s, (int)Get32BE(s));

        // Find out if the data is compressed.
        compression = Get16BE(s);
        if (compression > 1)
            return ErrPuc("bad compression");

        // Check size
        if (!Mad3SizesValid(4, w, h, 0))
            return ErrPuc("too large");

        // Create the destination image.
        if (compression == 0 && bitdepth == 16 && bpc == 16)
        {
            output = (byte*)MallocMad3(8, w, h, 0);
            ri->BitsPerChannel = 16;
        }
        else
            output = (byte*)Malloc(4 * w * h);

        if (output == null) return ErrPuc("outofmem");
        pixelCount = w * h;

        // Finally, the image data.
        if (compression != 0)
        {
            // RLE as used by .PSD and .TIFF; the RLE-compressed data is preceded by a 2-byte data count for each row
            // in the data, which we're going to just skip.
            Skip(s, h * channelCount * 2);

            // Read the RLE data by channel.
            for (channel = 0; channel < 4; channel++)
            {
                byte* p = output + channel;
                if (channel >= channelCount)
                {
                    // Fill this channel with default data.
                    for (i = 0; i < pixelCount; i++, p += 4)
                        *p = (byte)(channel == 3 ? 255 : 0);
                }
                else
                {
                    // Read the RLE data.
                    if (PsdDecodeRle(s, p, pixelCount) == 0)
                    {
                        Free(output);
                        return ErrPuc("corrupt");
                    }
                }
            }
        }
        else
        {
            // We're at the raw image data.  It's each channel in order (Red, Green, Blue, Alpha, ...) where each
            // channel consists of an 8-bit (or 16-bit) value for each pixel in the image.

            // Read the data by channel.
            for (channel = 0; channel < 4; channel++)
            {
                if (channel >= channelCount)
                {
                    // Fill this channel with default data.
                    if (bitdepth == 16 && bpc == 16)
                    {
                        ushort* q = (ushort*)output + channel;
                        ushort val = (ushort)(channel == 3 ? 65535 : 0);
                        for (i = 0; i < pixelCount; i++, q += 4)
                            *q = val;
                    }
                    else
                    {
                        byte* p = output + channel;
                        byte val = (byte)(channel == 3 ? 255 : 0);
                        for (i = 0; i < pixelCount; i++, p += 4)
                            *p = val;
                    }
                }
                else
                {
                    if (ri->BitsPerChannel == 16)
                    {
                        // output bpc
                        ushort* q = (ushort*)output + channel;
                        for (i = 0; i < pixelCount; i++, q += 4)
                            *q = (ushort)Get16BE(s);
                    }
                    else
                    {
                        byte* p = output + channel;
                        if (bitdepth == 16)
                        {
                            // input bpc
                            for (i = 0; i < pixelCount; i++, p += 4)
                                *p = (byte)(Get16BE(s) >> 8);
                        }
                        else
                        {
                            for (i = 0; i < pixelCount; i++, p += 4)
                                *p = Get8(s);
                        }
                    }
                }
            }
        }

        // remove weird white matte from PSD
        if (channelCount >= 4)
        {
            if (ri->BitsPerChannel == 16)
            {
                for (i = 0; i < w * h; ++i)
                {
                    ushort* pixel = (ushort*)output + 4 * i;
                    if (pixel[3] != 0 && pixel[3] != 65535)
                    {
                        float a = pixel[3] / 65535.0f;
                        float ra = 1.0f / a;
                        float invA = 65535.0f * (1 - ra);
                        pixel[0] = (ushort)(int)(pixel[0] * ra + invA);
                        pixel[1] = (ushort)(int)(pixel[1] * ra + invA);
                        pixel[2] = (ushort)(int)(pixel[2] * ra + invA);
                    }
                }
            }
            else
            {
                for (i = 0; i < w * h; ++i)
                {
                    byte* pixel = output + 4 * i;
                    if (pixel[3] != 0 && pixel[3] != 255)
                    {
                        float a = pixel[3] / 255.0f;
                        float ra = 1.0f / a;
                        float invA = 255.0f * (1 - ra);
                        // Port note: float -> unsigned char in C (x86: cvttss2si, then the low byte); .NET's float ->
                        // byte conversion saturates, so convert through int.
                        pixel[0] = (byte)(int)(pixel[0] * ra + invA);
                        pixel[1] = (byte)(int)(pixel[1] * ra + invA);
                        pixel[2] = (byte)(int)(pixel[2] * ra + invA);
                    }
                }
            }
        }

        // convert to desired output format
        if (reqComp != 0 && reqComp != 4)
        {
            if (ri->BitsPerChannel == 16)
                output = (byte*)ConvertFormat16((ushort*)output, 4, reqComp, (uint)w, (uint)h);
            else
                output = ConvertFormat(output, 4, reqComp, (uint)w, (uint)h);
            if (output == null) return output; // stbi__convert_format frees input on failure
        }

        if (comp != null) *comp = 4;
        *y = h;
        *x = w;

        return output;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Softimage PIC loader

    private static int PicIs4(Context* s, ReadOnlySpan<byte> str)
    {
        for (int i = 0; i < 4; ++i)
            if (Get8(s) != str[i])
                return 0;
        return 1;
    }

    private static int PicTestCore(Context* s)
    {
        if (PicIs4(s, [0x53, 0x80, 0xF6, 0x34]) == 0)
            return 0;

        for (int i = 0; i < 84; ++i)
            Get8(s);

        if (PicIs4(s, "PICT"u8) == 0)
            return 0;

        return 1;
    }

    private struct PicPacket
    {
        public byte Size, Type, Channel;
    }

    private static byte* ReadVal(Context* s, int channel, byte* dest)
    {
        int mask = 0x80;
        for (int i = 0; i < 4; ++i, mask >>= 1)
        {
            if ((channel & mask) != 0)
            {
                if (AtEof(s)) return ErrPuc("bad file");
                dest[i] = Get8(s);
            }
        }
        return dest;
    }

    private static void CopyVal(int channel, byte* dest, byte* src)
    {
        int mask = 0x80;
        for (int i = 0; i < 4; ++i, mask >>= 1)
            if ((channel & mask) != 0)
                dest[i] = src[i];
    }

    private static byte* PicLoadCore(Context* s, int width, int height, int* comp, byte* result)
    {
        int actComp = 0, numPackets = 0, y, chained;
        PicPacket* packets = stackalloc PicPacket[10];
        byte* value = stackalloc byte[4];

        // this will (should...) cater for even some bizarre stuff like having data for the same channel in multiple packets.
        do
        {
            PicPacket* packet;

            if (numPackets == 10)
                return ErrPuc("bad format");

            packet = &packets[numPackets++];

            chained = Get8(s);
            packet->Size = Get8(s);
            packet->Type = Get8(s);
            packet->Channel = Get8(s);

            actComp |= packet->Channel;

            if (AtEof(s)) return ErrPuc("bad file");
            if (packet->Size != 8) return ErrPuc("bad format");
        } while (chained != 0);

        *comp = (actComp & 0x10) != 0 ? 4 : 3; // has alpha channel?

        for (y = 0; y < height; ++y)
        {
            for (int packetIdx = 0; packetIdx < numPackets; ++packetIdx)
            {
                PicPacket* packet = &packets[packetIdx];
                byte* dest = result + y * width * 4;

                switch (packet->Type)
                {
                    default:
                        return ErrPuc("bad format");

                    case 0:
                    {
                        // uncompressed
                        for (int x = 0; x < width; ++x, dest += 4)
                            if (ReadVal(s, packet->Channel, dest) == null)
                                return null;
                        break;
                    }

                    case 1:
                    {
                        // Pure RLE
                        int left = width, i;

                        while (left > 0)
                        {
                            byte count;

                            count = Get8(s);
                            if (AtEof(s)) return ErrPuc("bad file");

                            if (count > left)
                                count = (byte)left;

                            if (ReadVal(s, packet->Channel, value) == null) return null;

                            for (i = 0; i < count; ++i, dest += 4)
                                CopyVal(packet->Channel, dest, value);
                            left -= count;
                        }
                        break;
                    }

                    case 2:
                    {
                        // Mixed RLE
                        int left = width;
                        while (left > 0)
                        {
                            int count = Get8(s), i;
                            if (AtEof(s)) return ErrPuc("bad file");

                            if (count >= 128)
                            {
                                // Repeated
                                if (count == 128)
                                    count = Get16BE(s);
                                else
                                    count -= 127;
                                if (count > left)
                                    return ErrPuc("bad file");

                                if (ReadVal(s, packet->Channel, value) == null)
                                    return null;

                                for (i = 0; i < count; ++i, dest += 4)
                                    CopyVal(packet->Channel, dest, value);
                            }
                            else
                            {
                                // Raw
                                ++count;
                                if (count > left) return ErrPuc("bad file");

                                for (i = 0; i < count; ++i, dest += 4)
                                    if (ReadVal(s, packet->Channel, dest) == null)
                                        return null;
                            }
                            left -= count;
                        }
                        break;
                    }
                }
            }
        }

        return result;
    }

    private static byte* PicLoad(Context* s, int* px, int* py, int* comp, int reqComp)
    {
        byte* result;
        int i, x, y, internalComp = 0;

        if (comp == null) comp = &internalComp;

        for (i = 0; i < 92; ++i)
            Get8(s);

        x = Get16BE(s);
        y = Get16BE(s);

        if (y > MaxDimensions) return ErrPuc("too large");
        if (x > MaxDimensions) return ErrPuc("too large");

        if (AtEof(s)) return ErrPuc("bad file");
        if (!Mad3SizesValid(x, y, 4, 0)) return ErrPuc("too large");

        Get32BE(s); // skip `ratio'
        Get16BE(s); // skip `fields'
        Get16BE(s); // skip `pad'

        // intermediate buffer is RGBA
        result = (byte*)MallocMad3(x, y, 4, 0);
        if (result == null) return ErrPuc("outofmem");
        new Span<byte>(result, x * y * 4).Fill(0xff);

        if (PicLoadCore(s, x, y, comp, result) == null)
        {
            // Port note: C goes on to call stbi__convert_format(NULL, ...), which returns NULL for req_comp 4 and
            // otherwise dereferences NULL; failing here is the only defined outcome.
            Free(result);
            return null;
        }
        *px = x;
        *py = y;
        if (reqComp == 0) reqComp = *comp;
        result = ConvertFormat(result, 4, reqComp, (uint)x, (uint)y);

        return result;
    }

    private static int PicTest(Context* s)
    {
        int r = PicTestCore(s);
        Rewind(s);
        return r;
    }

    private static int PicInfo(Context* s, int* x, int* y, int* comp)
    {
        int actComp = 0, numPackets = 0, chained, dummy;
        PicPacket* packets = stackalloc PicPacket[10];

        if (x == null) x = &dummy;
        if (y == null) y = &dummy;
        if (comp == null) comp = &dummy;

        if (PicIs4(s, [0x53, 0x80, 0xF6, 0x34]) == 0)
        {
            Rewind(s);
            return 0;
        }

        Skip(s, 88);

        *x = Get16BE(s);
        *y = Get16BE(s);
        if (AtEof(s))
        {
            Rewind(s);
            return 0;
        }
        if ((*x) != 0 && (1 << 28) / (*x) < (*y))
        {
            Rewind(s);
            return 0;
        }

        Skip(s, 8);

        do
        {
            if (numPackets == 10)
                return 0; // (no rewind, as in stb)

            PicPacket* packet = &packets[numPackets++];
            chained = Get8(s);
            packet->Size = Get8(s);
            packet->Type = Get8(s);
            packet->Channel = Get8(s);
            actComp |= packet->Channel;

            if (AtEof(s))
            {
                Rewind(s);
                return 0;
            }
            if (packet->Size != 8)
            {
                Rewind(s);
                return 0;
            }
        } while (chained != 0);

        *comp = (actComp & 0x10) != 0 ? 4 : 3;

        return 1;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Radiance RGBE HDR loader

    private static int HdrTestCore(Context* s, ReadOnlySpan<byte> signature)
    {
        for (int i = 0; i < signature.Length; ++i)
            if (Get8(s) != signature[i])
                return 0;
        Rewind(s);
        return 1;
    }

    private static int HdrTest(Context* s)
    {
        int r = HdrTestCore(s, "#?RADIANCE\n"u8);
        Rewind(s);
        if (r == 0)
        {
            r = HdrTestCore(s, "#?RGBE\n"u8);
            Rewind(s);
        }
        return r;
    }

    private const int HdrBufLen = 1024; // STBI__HDR_BUFLEN

    private static byte* HdrGetToken(Context* z, byte* buffer)
    {
        int len = 0;
        byte c = Get8(z);

        while (!AtEof(z) && c != '\n')
        {
            buffer[len++] = c;
            if (len == HdrBufLen - 1)
            {
                // flush to end of line
                while (!AtEof(z) && Get8(z) != '\n')
                {
                }
                break;
            }
            c = Get8(z);
        }

        buffer[len] = 0;
        return buffer;
    }

    private static int StrCmp(byte* a, ReadOnlySpan<byte> b)
    {
        // strcmp against a literal without its terminator
        int i = 0;
        for (; i < b.Length; ++i)
        {
            if (a[i] != b[i]) return a[i] - b[i];
        }
        return a[i];
    }

    private static bool StartsWith(byte* a, ReadOnlySpan<byte> b)
    {
        // strncmp(a, b, b.Length) == 0
        for (int i = 0; i < b.Length; ++i)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    // strtol(nptr, &endptr, 10) truncated to int, as the C code does with (int) strtol(...)
    private static int StrToL(byte* nptr, out byte* endptr)
    {
        byte* p = nptr;
        while (*p == ' ' || (*p >= '\t' && *p <= '\r')) ++p;
        bool neg = false;
        if (*p == '+' || *p == '-')
        {
            neg = *p == '-';
            ++p;
        }
        if (*p < '0' || *p > '9')
        {
            endptr = nptr;
            return 0;
        }
        ulong acc = 0;
        bool overflow = false;
        ulong limit = neg ? 9223372036854775808UL : long.MaxValue;
        while (*p >= '0' && *p <= '9')
        {
            ulong d = (ulong)(*p - '0');
            if (!overflow)
            {
                if (acc > (limit - d) / 10) overflow = true;
                else acc = acc * 10 + d;
            }
            ++p;
        }
        endptr = p;
        long v = overflow ? (neg ? long.MinValue : long.MaxValue) : (neg ? (long)(0 - acc) : (long)acc);
        return (int)v;
    }

    private static void HdrConvert(float* output, byte* input, int reqComp)
    {
        if (input[3] != 0)
        {
            float f1;
            // Exponent
            f1 = (float)Math.ScaleB(1.0, input[3] - (128 + 8));
            if (reqComp <= 2)
                output[0] = (input[0] + input[1] + input[2]) * f1 / 3;
            else
            {
                output[0] = input[0] * f1;
                output[1] = input[1] * f1;
                output[2] = input[2] * f1;
            }
            if (reqComp == 2) output[1] = 1;
            if (reqComp == 4) output[3] = 1;
        }
        else
        {
            switch (reqComp)
            {
                case 4:
                    output[3] = 1;
                    output[0] = output[1] = output[2] = 0;
                    break;
                case 3:
                    output[0] = output[1] = output[2] = 0;
                    break;
                case 2:
                    output[1] = 1;
                    output[0] = 0;
                    break;
                case 1:
                    output[0] = 0;
                    break;
            }
        }
    }

    private static float* HdrLoad(Context* s, int* x, int* y, int* comp, int reqComp)
    {
        byte* buffer = stackalloc byte[HdrBufLen];
        byte* token;
        int valid = 0;
        int width, height;
        byte* scanline;
        float* hdrData;
        int len;
        byte count, value;
        int i, j, k, c1, c2, z;
        byte* headerToken;
        byte* rgbe = stackalloc byte[4];

        // Check identifier
        headerToken = HdrGetToken(s, buffer);
        if (StrCmp(headerToken, "#?RADIANCE"u8) != 0 && StrCmp(headerToken, "#?RGBE"u8) != 0)
            return ErrPf("not HDR");

        // Parse header
        for (;;)
        {
            token = HdrGetToken(s, buffer);
            if (token[0] == 0) break;
            if (StrCmp(token, "FORMAT=32-bit_rle_rgbe"u8) == 0) valid = 1;
        }

        if (valid == 0) return ErrPf("unsupported format");

        // Parse width and height; can't use sscanf() if we're not using stdio!
        token = HdrGetToken(s, buffer);
        if (!StartsWith(token, "-Y "u8)) return ErrPf("unsupported data layout");
        token += 3;
        height = StrToL(token, out token);
        while (*token == ' ') ++token;
        if (!StartsWith(token, "+X "u8)) return ErrPf("unsupported data layout");
        token += 3;
        width = StrToL(token, out _);

        if (height > MaxDimensions) return ErrPf("too large");
        if (width > MaxDimensions) return ErrPf("too large");

        *x = width;
        *y = height;

        if (comp != null) *comp = 3;
        if (reqComp == 0) reqComp = 3;

        if (!Mad4SizesValid(width, height, reqComp, sizeof(float), 0))
            return ErrPf("too large");

        // Read data
        hdrData = (float*)MallocMad4(width, height, reqComp, sizeof(float), 0);
        if (hdrData == null)
            return ErrPf("outofmem");

        // Load image data; image data is stored as some number of sca
        if (width < 8 || width >= 32768)
        {
            // Read flat data
            HdrReadFlat(s, hdrData, width, height, reqComp, 0, 0, rgbe);
        }
        else
        {
            // Read RLE-encoded data
            scanline = null;

            for (j = 0; j < height; ++j)
            {
                c1 = Get8(s);
                c2 = Get8(s);
                len = Get8(s);
                if (c1 != 2 || c2 != 2 || (len & 0x80) != 0)
                {
                    // not run-length encoded, so we have to actually use THIS data as a decoded pixel (note this
                    // can't be a valid pixel--one of RGB must be >= 128)
                    rgbe[0] = (byte)c1;
                    rgbe[1] = (byte)c2;
                    rgbe[2] = (byte)len;
                    rgbe[3] = Get8(s);
                    HdrConvert(hdrData, rgbe, reqComp);
                    Free(scanline);
                    // Port note: `i = 1; j = 0; goto main_decode_loop;` re-enters the flat loop's body at pixel (0, 1).
                    HdrReadFlat(s, hdrData, width, height, reqComp, 0, 1, rgbe);
                    return hdrData;
                }
                len <<= 8;
                len |= Get8(s);
                if (len != width) { Free(hdrData); Free(scanline); return ErrPf("invalid decoded scanline length"); }
                if (scanline == null)
                {
                    scanline = (byte*)MallocMad2(width, 4, 0);
                    if (scanline == null)
                    {
                        Free(hdrData);
                        return ErrPf("outofmem");
                    }
                }

                for (k = 0; k < 4; ++k)
                {
                    int nleft;
                    i = 0;
                    while ((nleft = width - i) > 0)
                    {
                        count = Get8(s);
                        if (count > 128)
                        {
                            // Run
                            value = Get8(s);
                            count -= 128;
                            if (count == 0 || count > nleft) { Free(hdrData); Free(scanline); return ErrPf("corrupt"); }
                            for (z = 0; z < count; ++z)
                                scanline[i++ * 4 + k] = value;
                        }
                        else
                        {
                            // Dump
                            if (count == 0 || count > nleft) { Free(hdrData); Free(scanline); return ErrPf("corrupt"); }
                            for (z = 0; z < count; ++z)
                                scanline[i++ * 4 + k] = Get8(s);
                        }
                    }
                }
                for (i = 0; i < width; ++i)
                    HdrConvert(hdrData + (j * width + i) * reqComp, scanline + i * 4, reqComp);
            }
            if (scanline != null)
                Free(scanline);
        }

        return hdrData;
    }

    private static void HdrReadFlat(Context* s, float* hdrData, int width, int height, int reqComp, int j0, int i0, byte* rgbe)
    {
        for (int j = j0; j < height; ++j)
        {
            for (int i = j == j0 ? i0 : 0; i < width; ++i)
            {
                GetN(s, rgbe, 4);
                HdrConvert(hdrData + j * width * reqComp + i * reqComp, rgbe, reqComp);
            }
        }
    }

    private const float H2LGammaI = 1.0f / 2.2f, H2LScaleI = 1.0f;

    private static byte* HdrToLdr(float* data, int x, int y, int comp)
    {
        int i, k, n;
        byte* output;
        if (data == null) return null;
        output = (byte*)MallocMad3(x, y, comp, 0);
        if (output == null) { Free(data); return ErrPuc("outofmem"); }
        // compute number of non-alpha components
        if ((comp & 1) != 0) n = comp; else n = comp - 1;
        for (i = 0; i < x * y; ++i)
        {
            for (k = 0; k < n; ++k)
            {
                float z = (float)Math.Pow(data[i * comp + k] * H2LScaleI, H2LGammaI) * 255 + 0.5f;
                if (z < 0) z = 0;
                if (z > 255) z = 255;
                output[i * comp + k] = (byte)(int)z;
            }
            if (k < comp)
            {
                float z = data[i * comp + k] * 255 + 0.5f;
                if (z < 0) z = 0;
                if (z > 255) z = 255;
                output[i * comp + k] = (byte)(int)z;
            }
        }
        Free(data);
        return output;
    }

    private static int HdrInfo(Context* s, int* x, int* y, int* comp)
    {
        byte* buffer = stackalloc byte[HdrBufLen];
        byte* token;
        int valid = 0;
        int dummy;

        if (x == null) x = &dummy;
        if (y == null) y = &dummy;
        if (comp == null) comp = &dummy;

        if (HdrTest(s) == 0)
        {
            Rewind(s);
            return 0;
        }

        for (;;)
        {
            token = HdrGetToken(s, buffer);
            if (token[0] == 0) break;
            if (StrCmp(token, "FORMAT=32-bit_rle_rgbe"u8) == 0) valid = 1;
        }

        if (valid == 0)
        {
            Rewind(s);
            return 0;
        }
        token = HdrGetToken(s, buffer);
        if (!StartsWith(token, "-Y "u8))
        {
            Rewind(s);
            return 0;
        }
        token += 3;
        *y = StrToL(token, out token);
        while (*token == ' ') ++token;
        if (!StartsWith(token, "+X "u8))
        {
            Rewind(s);
            return 0;
        }
        token += 3;
        *x = StrToL(token, out _);
        *comp = 3;
        return 1;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Portable Gray Map and Portable Pixel Map loader (binary P5 / P6 only)

    private static int PnmTest(Context* s)
    {
        byte p = Get8(s);
        byte t = Get8(s);
        if (p != 'P' || (t != '5' && t != '6'))
        {
            Rewind(s);
            return 0;
        }
        return 1;
    }

    private static void* PnmLoad(Context* s, int* x, int* y, int* comp, int reqComp, ResultInfo* ri)
    {
        byte* output;
        int ix, iy, n;

        ri->BitsPerChannel = PnmInfo(s, &ix, &iy, &n);
        s->ImgX = (uint)ix;
        s->ImgY = (uint)iy;
        s->ImgN = n;
        if (ri->BitsPerChannel == 0)
            return null;

        if (s->ImgY > MaxDimensions) return ErrPuc("too large");
        if (s->ImgX > MaxDimensions) return ErrPuc("too large");

        *x = (int)s->ImgX;
        *y = (int)s->ImgY;
        if (comp != null) *comp = s->ImgN;

        if (!Mad4SizesValid(s->ImgN, (int)s->ImgX, (int)s->ImgY, ri->BitsPerChannel / 8, 0))
            return ErrPuc("too large");

        output = (byte*)MallocMad4(s->ImgN, (int)s->ImgX, (int)s->ImgY, ri->BitsPerChannel / 8, 0);
        if (output == null) return ErrPuc("outofmem");
        if (GetN(s, output, (int)(s->ImgN * s->ImgX * s->ImgY * (uint)(ri->BitsPerChannel / 8))) == 0)
        {
            Free(output);
            return ErrPuc("bad PNM");
        }

        if (reqComp != 0 && reqComp != s->ImgN)
        {
            if (ri->BitsPerChannel == 16)
                output = (byte*)ConvertFormat16((ushort*)output, s->ImgN, reqComp, s->ImgX, s->ImgY);
            else
                output = ConvertFormat(output, s->ImgN, reqComp, s->ImgX, s->ImgY);
            if (output == null) return output; // stbi__convert_format frees input on failure
        }
        return output;
    }

    private static bool PnmIsSpace(sbyte c) => c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';

    private static void PnmSkipWhitespace(Context* s, sbyte* c)
    {
        for (;;)
        {
            while (!AtEof(s) && PnmIsSpace(*c))
                *c = (sbyte)Get8(s);

            if (AtEof(s) || *c != '#')
                break;

            while (!AtEof(s) && *c != '\n' && *c != '\r')
                *c = (sbyte)Get8(s);
        }
    }

    private static bool PnmIsDigit(sbyte c) => c >= '0' && c <= '9';

    private static int PnmGetInteger(Context* s, sbyte* c)
    {
        int value = 0;

        while (!AtEof(s) && PnmIsDigit(*c))
        {
            value = value * 10 + (*c - '0');
            *c = (sbyte)Get8(s);
            if ((value > 214748364) || (value == 214748364 && *c > '7'))
                return Err("integer parse overflow");
        }

        return value;
    }

    // Port note: stbi__pnm_info writes the dimensions through int pointers into s->img_x/img_y/img_n; here through
    // locals that the caller stores.
    private static int PnmInfo(Context* s, int* x, int* y, int* comp)
    {
        int maxv;
        sbyte c, p, t;

        Rewind(s);

        // Get identifier
        p = (sbyte)Get8(s);
        t = (sbyte)Get8(s);
        *x = (int)s->ImgX;
        *y = (int)s->ImgY;
        *comp = s->ImgN;
        if (p != 'P' || (t != '5' && t != '6'))
        {
            Rewind(s);
            return 0;
        }

        *comp = t == '6' ? 3 : 1; // '5' is 1-component .pgm; '6' is 3-component .ppm

        c = (sbyte)Get8(s);
        PnmSkipWhitespace(s, &c);

        *x = PnmGetInteger(s, &c); // read width
        if (*x == 0)
            return Err("invalid width");
        PnmSkipWhitespace(s, &c);

        *y = PnmGetInteger(s, &c); // read height
        if (*y == 0)
            return Err("invalid width");
        PnmSkipWhitespace(s, &c);

        maxv = PnmGetInteger(s, &c); // read max value
        if (maxv > 65535)
            return Err("max value > 65535");
        else if (maxv > 255)
            return 16;
        else
            return 8;
    }
}
