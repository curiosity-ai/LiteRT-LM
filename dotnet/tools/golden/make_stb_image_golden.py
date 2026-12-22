"""Records golden data for StbImage (the C# port of the stb_image decoders that
support/preprocessor/stb_image_preprocessor.cc calls through stbi_load_from_memory / stbi_failure_reason).

The test images are written by this script (Pillow, ImageMagick's `convert` for the JPEG sampling factors Pillow
cannot produce, and small hand-written encoders for PNG / BMP / PSD / HDR / PIC variants), then decoded by a small C
harness (stb_harness.c next to this script) compiled against stb_image.h at the commit upstream pins
(f58f558c120e9b32c217290b80bad1a0729fbb2c, see MODULE.bazel / the @stb repository rule), with default x86-64 flags so
that stb_image takes its SSE2 JPEG paths like upstream's build:

    git clone https://github.com/nothings/stb && git -C stb checkout f58f558c120e9b32c217290b80bad1a0729fbb2c
    gcc -O2 -I stb dotnet/tools/golden/stb_harness.c -lm -o /tmp/stb_harness

`stb_harness decode <image> <desired_channels> <out.raw>` prints "w h channels_in_file" (or "error <reason>") and
writes the decoded pixels; `stb_harness info <image>` prints what stbi_info_from_memory reads from the header
("w h channels" or "error <reason>").

Usage (Python with numpy + Pillow, and ImageMagick's `convert` on PATH):

    python make_stb_image_golden.py <harness> <output dir>

Writes <output dir>/<case>.<ext> (the encoded test images), <output dir>/cases.json and <output dir>/outputs.bin.gz
(the harness's decoded pixels, concatenated; cases.json records, per case and desired channel count, either the dims
with the byte offset/length in the uncompressed outputs.bin, or the failure reason; and under "info" the
stbi_info_from_memory result).
"""
import gzip
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np
from PIL import Image


def smooth_image(w, h, c, seed):
    """A smooth colour image with some noise (compresses well, still exercises the kernels)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    chans = []
    for k in range(c):
        fx, fy, ph = rng.uniform(0.05, 0.4), rng.uniform(0.05, 0.4), rng.uniform(0, 6.28)
        v = 127.5 + 100 * np.sin(fx * x + ph) * np.cos(fy * y + k) + rng.normal(0, 4, size=(h, w))
        chans.append(v)
    a = np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8)
    return a


def noise_image(w, h, c, seed, hi=256):
    rng = np.random.default_rng(seed)
    return rng.integers(0, hi, size=(h, w, c), dtype=np.int64)


def pil(a, mode=None):
    if a.shape[2] == 1:
        return Image.fromarray(a[:, :, 0], mode or "L")
    return Image.fromarray(a, mode)


def save_pil(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def magick(im, ext, args):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src.png")
        dst = os.path.join(d, "dst." + ext)
        im.save(src)
        subprocess.run(["convert", src] + args + [dst], check=True)
        return open(dst, "rb").read()


# --------------------------------------------------------------------------------------------------------------------
# PNG writer (all colour types / bit depths, filters, interlacing, tRNS, chunk tricks)

def png_chunk(t, data):
    return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)


def png_pack_rows(samples, depth):
    """samples: (h, w*c) array of ints -> list of packed scanlines (bytes, no filter byte)."""
    rows = []
    for r in samples:
        if depth == 16:
            rows.append(b"".join(struct.pack(">H", int(v)) for v in r))
        elif depth == 8:
            rows.append(bytes(int(v) for v in r))
        else:
            per = 8 // depth
            out = bytearray()
            for i in range(0, len(r), per):
                byte = 0
                for k in range(per):
                    v = int(r[i + k]) if i + k < len(r) else 0
                    byte |= v << (8 - depth * (k + 1))
                out.append(byte)
            rows.append(bytes(out))
    return rows


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def png_filter(rows, bpp, filters):
    out = bytearray()
    prev = bytes(len(rows[0])) if rows else b""
    for j, row in enumerate(rows):
        ft = filters[j % len(filters)]
        out.append(ft)
        for i, v in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            pred = [0, a, b, (a + b) >> 1, paeth(a, b, c)][ft]
            out.append((v - pred) & 255)
        prev = row
    return bytes(out)


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def make_png(pix, color, depth, interlace=False, filters=(0, 1, 2, 3, 4), trns=None, plte=None, level=9,
             strategy=None, idat_split=None, extra_chunks=(), iphone=False, raw_override=None):
    h, w, c = pix.shape
    bpp = max(1, c * depth // 8)
    if interlace:
        raw = b""
        for (x0, y0, dx, dy) in ADAM7:
            sub = pix[y0::dy, x0::dx]
            if sub.shape[0] == 0 or sub.shape[1] == 0:
                continue
            rows = png_pack_rows(sub.reshape(sub.shape[0], -1), depth)
            raw += png_filter(rows, bpp, filters)
    else:
        rows = png_pack_rows(pix.reshape(h, -1), depth)
        raw = png_filter(rows, bpp, filters)
    if raw_override is not None:
        raw = raw_override(raw)
    if strategy is not None:
        co = zlib.compressobj(level, zlib.DEFLATED, -15 if iphone else 15, 9, strategy)
    else:
        co = zlib.compressobj(level, zlib.DEFLATED, -15 if iphone else 15)
    z = co.compress(raw) + co.flush()
    out = b"\x89PNG\r\n\x1a\n"
    if iphone:
        out += png_chunk(b"CgBI", b"\x50\x00\x20\x06")
    out += png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, 1 if interlace else 0))
    for t, d in extra_chunks:
        out += png_chunk(t, d)
    if plte is not None:
        out += png_chunk(b"PLTE", bytes(np.asarray(plte, dtype=np.uint8).reshape(-1)))
    if trns is not None:
        out += png_chunk(b"tRNS", trns)
    parts = [z] if not idat_split else [z[i:i + idat_split] for i in range(0, len(z), idat_split)]
    for p in parts:
        out += png_chunk(b"IDAT", p)
    out += png_chunk(b"IEND", b"")
    return out


# --------------------------------------------------------------------------------------------------------------------
# BMP writer

def make_bmp(pix, bpp, hsz=40, top_down=False, palette=None, masks=None, compress=None, alpha_mask=None):
    """pix: (h, w, 3) RGB uint8 for bpp >= 16 (or (h, w, 4) for alpha), or (h, w) indices for bpp <= 8."""
    h, w = pix.shape[0], pix.shape[1]
    rows = []
    for j in range(h):
        r = pix[j]
        if bpp in (1, 4, 8):
            per = 8 // bpp
            out = bytearray()
            for i in range(0, w, per):
                byte = 0
                for k in range(per):
                    if i + k < w:
                        byte |= int(r[i + k]) << (8 - bpp * (k + 1))
                out.append(byte)
        elif bpp == 24:
            out = bytearray()
            for p in r:
                out += bytes([p[2], p[1], p[0]])
        elif bpp == 16:
            out = bytearray()
            mr, mg, mb = masks or (0x7c00, 0x03e0, 0x001f)
            for p in r:
                v = 0
                for val, m in zip(p[:3], (mr, mg, mb)):
                    bits = bin(m).count("1")
                    shift = (m & -m).bit_length() - 1
                    v |= ((int(val) >> (8 - bits)) << shift) & m
                out += struct.pack("<H", v)
        elif bpp == 32:
            out = bytearray()
            for p in r:
                a = p[3] if len(p) > 3 else 0
                out += bytes([p[2], p[1], p[0], a])
        while len(out) % 4:
            out.append(0)
        rows.append(bytes(out))
    if not top_down:
        rows = rows[::-1]
    data = b"".join(rows)
    pal = b""
    if palette is not None:
        for p in palette:
            pal += bytes([p[2], p[1], p[0]]) + (b"" if hsz == 12 else b"\x00")
    if compress is None:
        compress = 3 if masks is not None or alpha_mask is not None else 0
    extra = b""
    if hsz == 12:
        info = struct.pack("<IHHHH", 12, w, h, 1, bpp)
    else:
        info = struct.pack("<IiiHHIIiiII", hsz, w, -h if top_down else h, 1, bpp, compress, len(data), 2835, 2835,
                           len(palette) if palette is not None else 0, 0)
        if hsz == 40 and compress == 3:
            extra = struct.pack("<III", *masks)
        elif hsz >= 108:
            mr, mg, mb = masks or ((0x00ff0000, 0x0000ff00, 0x000000ff) if bpp == 32 else (0x7c00, 0x03e0, 0x1f))
            ma = alpha_mask or 0
            v4 = struct.pack("<IIII", mr, mg, mb, ma) + b"BGRs" + bytes(36) + bytes(12)
            if hsz == 124:
                v4 += bytes(16)
            info += v4
    off = 14 + len(info) + len(extra) + len(pal)
    filesize = off + len(data)
    return b"BM" + struct.pack("<IHHI", filesize, 0, 0, off) + info + extra + pal + data


# --------------------------------------------------------------------------------------------------------------------
# PSD / HDR / PIC writers (formats stbi__load_main probes; minimal)

def packbits(vals, max_run, run_code, lit_code, max_lit, min_run=2):
    """Run-length encodes vals: runs of >= min_run equal values as (run_code(n), v), the rest as literals."""
    out = bytearray()
    i = 0

    def run_at(k):
        n = 1
        while k + n < len(vals) and n < max_run and vals[k + n] == vals[k]:
            n += 1
        return n

    while i < len(vals):
        n = run_at(i)
        if n >= min_run:
            out += bytes([run_code(n), vals[i]])
            i += n
            continue
        start = i
        while i < len(vals) and i - start < max_lit and run_at(i) < min_run:
            i += 1
        out += bytes([lit_code(i - start)]) + bytes(vals[start:i])
    return bytes(out)


def make_psd(pix, channels, depth=8, rle=False):
    h, w, _ = pix.shape
    out = b"8BPS" + struct.pack(">H", 1) + bytes(6) + struct.pack(">HIIHH", channels, h, w, depth, 3)
    out += struct.pack(">I", 0) + struct.pack(">I", 0) + struct.pack(">I", 0)
    out += struct.pack(">H", 1 if rle else 0)
    planes = [pix[:, :, k] for k in range(channels)]
    if not rle:
        for p in planes:
            if depth == 16:
                out += b"".join(struct.pack(">H", int(v) * 257) for v in p.reshape(-1))
            else:
                out += bytes(int(v) for v in p.reshape(-1))
    else:
        out += bytes(h * channels * 2)  # row byte counts (skipped by stb)
        for p in planes:
            out += packbits([int(v) for v in p.reshape(-1)], max_run=128, run_code=lambda n: 257 - n,
                            lit_code=lambda n: n - 1, max_lit=128)
    return out


def make_hdr(rgbe, rle):
    h, w, _ = rgbe.shape
    out = b"#?RADIANCE\n# made by make_stb_image_golden.py\nFORMAT=32-bit_rle_rgbe\n\n" + \
        ("-Y %d +X %d\n" % (h, w)).encode()
    for j in range(h):
        if rle:
            out += bytes([2, 2, w >> 8, w & 255])
            for k in range(4):
                out += packbits([int(v) for v in rgbe[j, :, k]], max_run=127, run_code=lambda n: 128 + n,
                                lit_code=lambda n: n, max_lit=128, min_run=3)
        else:
            out += bytes(int(v) for v in rgbe[j].reshape(-1))
    return out


def make_pic(pix, alpha):
    h, w, _ = pix.shape
    out = b"\x53\x80\xF6\x34" + bytes(84) + b"PICT" + struct.pack(">HH", w, h) + struct.pack(">IHH", 0, 0, 0)
    # one uncompressed RGB packet (+ one RLE alpha packet)
    out += bytes([1 if alpha else 0, 8, 0, 0xE0])
    if alpha:
        out += bytes([0, 8, 2, 0x10])
    for j in range(h):
        for i in range(w):
            out += bytes(int(v) for v in pix[j, i, :3])
        if alpha:
            # mixed RLE: a run of the whole row
            out += bytes([128]) + struct.pack(">H", w) + bytes([int(pix[j, 0, 3])])
    return out


# --------------------------------------------------------------------------------------------------------------------

def jpeg_segment(d, marker):
    """Offset of the first segment with the given marker (walking the segment lengths up to SOS)."""
    i = 2
    while True:
        assert d[i] == 0xFF
        if d[i + 1] == marker:
            return i
        assert d[i + 1] != 0xDA
        i += 2 + struct.unpack(">H", bytes(d[i + 2:i + 4]))[0]


def jpeg_cases():
    cases = {}
    rgb = smooth_image(37, 29, 3, 1)
    gray = smooth_image(33, 21, 1, 2)
    im = pil(rgb)
    cases["jpeg_444"] = save_pil(im, "JPEG", quality=90, subsampling=0)
    cases["jpeg_422"] = save_pil(im, "JPEG", quality=85, subsampling=1)
    cases["jpeg_420"] = save_pil(im, "JPEG", quality=75, subsampling=2)
    cases["jpeg_411"] = save_pil(im, "JPEG", quality=80, subsampling="4:1:1")
    cases["jpeg_440"] = magick(im, "jpg", ["-quality", "85", "-sampling-factor", "1x2,1x1,1x1"])
    cases["jpeg_h4v2"] = magick(im, "jpg", ["-quality", "85", "-sampling-factor", "4x2,1x1,1x1"])
    cases["jpeg_h1v4"] = magick(im, "jpg", ["-quality", "85", "-sampling-factor", "1x4,1x1,1x1"])
    cases["jpeg_q100"] = save_pil(im, "JPEG", quality=100, subsampling=0)
    cases["jpeg_q5"] = save_pil(im, "JPEG", quality=5, subsampling=2)
    cases["jpeg_gray"] = save_pil(pil(gray), "JPEG", quality=90)
    cases["jpeg_prog_420"] = save_pil(im, "JPEG", quality=80, subsampling=2, progressive=True)
    cases["jpeg_prog_444"] = save_pil(im, "JPEG", quality=95, subsampling=0, progressive=True)
    cases["jpeg_prog_gray"] = save_pil(pil(gray), "JPEG", quality=85, progressive=True)
    cases["jpeg_prog_optimized"] = save_pil(im, "JPEG", quality=70, progressive=True, optimize=True)
    cases["jpeg_restart"] = save_pil(im, "JPEG", quality=80, subsampling=2, restart_marker_blocks=3)
    cases["jpeg_restart_rows"] = save_pil(im, "JPEG", quality=80, subsampling=0, restart_marker_rows=1)
    cases["jpeg_prog_restart"] = save_pil(im, "JPEG", quality=80, progressive=True, restart_marker_blocks=2)
    cases["jpeg_rgb"] = save_pil(im, "JPEG", quality=90, keep_rgb=True)
    cmyk = Image.fromarray(smooth_image(19, 23, 4, 3), "CMYK")
    cases["jpeg_cmyk"] = save_pil(cmyk, "JPEG", quality=90)
    # YCCK: the same file with the Adobe APP14 colour transform switched to 2 (stb then runs its YCCK path).
    d = bytearray(cases["jpeg_cmyk"])
    i = d.find(b"Adobe")
    assert i > 0
    d[i + 11] = 2
    cases["jpeg_ycck"] = bytes(d)
    cases["jpeg_1x1"] = save_pil(pil(smooth_image(1, 1, 3, 4)), "JPEG", quality=90)
    cases["jpeg_2x1_420"] = save_pil(pil(smooth_image(2, 1, 3, 5)), "JPEG", quality=90, subsampling=2)
    cases["jpeg_17x9_420"] = save_pil(pil(smooth_image(17, 9, 3, 6)), "JPEG", quality=90, subsampling=2)
    cases["jpeg_noise_444"] = save_pil(pil(noise_image(16, 16, 3, 7).astype(np.uint8)), "JPEG", quality=100, subsampling=0)
    # dequantisation far beyond what an encoder produces (AC quantisers 255 on a quality-100 noise image): the
    # coefficients wrap to int16 in stbi__jpeg_decode_block, and the SSE2 IDCT's 16-bit adds / int16 saturation then
    # give other pixels than stb's generic IDCT would
    d = bytearray(cases["jpeg_noise_444"])
    j = jpeg_segment(d, 0xDB)
    for k in range(1, 64):
        d[j + 5 + k] = 255
    cases["jpeg_extreme_dequant"] = bytes(d)
    cases["jpeg_exif"] = save_pil(im, "JPEG", quality=80, exif=b"Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x00")
    cases["jpeg_big_prog"] = save_pil(pil(smooth_image(96, 80, 3, 8)), "JPEG", quality=60, progressive=True)
    # truncated in the middle of the entropy-coded data: stb decodes the rest from zero bits
    cases["jpeg_truncated_scan"] = cases["jpeg_420"][: len(cases["jpeg_420"]) * 2 // 3]
    # (no truncated progressive JPEG: when the data ends before EOI, stb's marker loop "fails" with success before
    # stbi__jpeg_finish, so it returns its never-IDCT'd, uninitialised component planes; likewise for a file cut in
    # a segment after SOF)
    # junk after EOI and padding between segments
    cases["jpeg_trailing_junk"] = cases["jpeg_444"] + b"\x00\x13\xff\x00garbage"
    # failures
    cases["jpeg_soi_only"] = b"\xff\xd8"
    cases["jpeg_cut_before_sof"] = cases["jpeg_420"][:jpeg_segment(cases["jpeg_420"], 0xC0) - 30]
    d = bytearray(cases["jpeg_420"])
    i = jpeg_segment(d, 0xC0)
    d[i + 4] = 12  # 12-bit precision
    cases["jpeg_12bit"] = bytes(d)
    d = bytearray(cases["jpeg_420"])
    d[i + 9] = 2  # 2 components
    cases["jpeg_bad_ncomp"] = bytes(d)
    d = bytearray(cases["jpeg_420"])
    d[i + 11] = 0x35  # luma sampling h=3, v=5
    cases["jpeg_bad_sampling"] = bytes(d)
    d = bytearray(cases["jpeg_420"])
    d[i + 5:i + 7] = b"\x00\x00"  # zero height
    cases["jpeg_zero_height"] = bytes(d)
    d = bytearray(cases["jpeg_420"])
    j = jpeg_segment(d, 0xDB)
    d[j + 4] = 0x20  # DQT precision 2
    cases["jpeg_bad_dqt"] = bytes(d)
    # (a bad DHT is not used: libjpeg writes DHT after SOF, where stb records the error but still returns the
    # never-decoded, uninitialised component planes)
    return cases


def png_cases():
    cases = {}
    w, h = 13, 11
    g8 = smooth_image(w, h, 1, 10)
    rgb8 = smooth_image(w, h, 3, 11)
    rgba8 = smooth_image(w, h, 4, 12)
    ga8 = smooth_image(w, h, 2, 13)
    for depth in (1, 2, 4, 8, 16):
        hi = 1 << depth
        pix = noise_image(w, h, 1, 20 + depth, hi) if depth < 8 else (
            g8.astype(np.int64) if depth == 8 else noise_image(w, h, 1, 25, 65536))
        cases["png_gray%d" % depth] = make_png(pix, 0, depth)
        cases["png_gray%d_interlaced" % depth] = make_png(pix, 0, depth, interlace=True)
    for depth in (1, 2, 4, 8):
        n = 1 << depth
        pal = noise_image(n, 1, 3, 30 + depth).reshape(n, 3)
        idx = noise_image(w, h, 1, 40 + depth, n)
        cases["png_pal%d" % depth] = make_png(idx, 3, depth, plte=pal)
        trns = bytes(int(v) for v in noise_image(max(1, n // 2), 1, 1, 50 + depth).reshape(-1))
        cases["png_pal%d_trns" % depth] = make_png(idx, 3, depth, plte=pal, trns=trns)
    cases["png_pal8_interlaced_trns"] = make_png(noise_image(w, h, 1, 60, 200), 3, 8,
                                                 plte=noise_image(200, 1, 3, 61).reshape(200, 3), interlace=True,
                                                 trns=bytes(range(0, 250, 2)))
    cases["png_rgb8"] = make_png(rgb8.astype(np.int64), 2, 8)
    cases["png_rgb8_interlaced"] = make_png(rgb8.astype(np.int64), 2, 8, interlace=True)
    cases["png_rgb16"] = make_png(noise_image(w, h, 3, 70, 65536), 2, 16)
    cases["png_rgb16_interlaced"] = make_png(noise_image(w, h, 3, 71, 65536), 2, 16, interlace=True)
    cases["png_ga8"] = make_png(ga8.astype(np.int64), 4, 8)
    cases["png_ga16"] = make_png(noise_image(w, h, 2, 72, 65536), 4, 16)
    cases["png_rgba8"] = make_png(rgba8.astype(np.int64), 6, 8)
    cases["png_rgba8_interlaced"] = make_png(rgba8.astype(np.int64), 6, 8, interlace=True)
    cases["png_rgba16"] = make_png(noise_image(w, h, 4, 73, 65536), 6, 16)
    # tRNS colour keys (the key value occurs in the image)
    gk = g8.astype(np.int64)
    cases["png_gray8_trns"] = make_png(gk, 0, 8, trns=struct.pack(">H", int(gk[3, 4, 0])))
    g2 = noise_image(w, h, 1, 74, 4)
    cases["png_gray2_trns"] = make_png(g2, 0, 2, trns=struct.pack(">H", 2))
    g16 = noise_image(w, h, 1, 75, 4) * 21845
    cases["png_gray16_trns"] = make_png(g16, 0, 16, trns=struct.pack(">H", 21845))
    rk = rgb8.astype(np.int64)
    rk[2:5, 2:6] = (10, 20, 30)
    cases["png_rgb8_trns"] = make_png(rk, 2, 8, trns=struct.pack(">HHH", 10, 20, 30))
    r16 = noise_image(w, h, 3, 76, 3) * 30000
    cases["png_rgb16_trns"] = make_png(r16, 2, 16, trns=struct.pack(">HHH", 30000, 0, 60000))
    # filters / zlib variants
    for f in range(5):
        cases["png_rgb8_filter%d" % f] = make_png(rk, 2, 8, filters=(f,))
    cases["png_stored"] = make_png(rk, 2, 8, level=0)
    cases["png_fixed_huffman"] = make_png(rk, 2, 8, strategy=zlib.Z_FIXED)
    cases["png_rle_strategy"] = make_png(rk, 2, 8, strategy=zlib.Z_RLE)
    cases["png_split_idat"] = make_png(rk, 2, 8, idat_split=7)
    cases["png_ancillary_chunks"] = make_png(rk, 2, 8, extra_chunks=[(b"tEXt", b"Comment\x00hello"),
                                                                     (b"gAMA", struct.pack(">I", 45455))])
    cases["png_iphone_cgbi"] = make_png(rgba8.astype(np.int64), 6, 8, iphone=True)
    cases["png_1x1"] = make_png(np.array([[[200]]]), 0, 8)
    cases["png_wide_1row"] = make_png(smooth_image(70, 1, 3, 77).astype(np.int64), 2, 8)
    cases["png_pillow_rgba"] = save_pil(Image.fromarray(rgba8, "RGBA"), "PNG", optimize=True)
    # failures
    ok = cases["png_rgb8"]
    cases["png_bad_sig"] = b"\x89PNX" + ok[4:]
    cases["png_truncated_idat"] = ok[: len(ok) - 30]
    cases["png_unknown_critical"] = make_png(rk, 2, 8, extra_chunks=[(b"ABCD", b"xyz")])
    cases["png_bad_filter"] = make_png(rk, 2, 8, raw_override=lambda raw: bytes([7]) + raw[1:])
    cases["png_bad_ctype"] = make_png(rk, 2, 8)[:0] + ok[:25] + bytes([5]) + ok[26:]
    cases["png_bad_depth"] = ok[:24] + bytes([3]) + ok[25:]
    cases["png_bad_zlib_header"] = make_png(rk, 2, 8)
    d = bytearray(cases["png_bad_zlib_header"])
    j = d.find(b"IDAT")
    d[j + 4] = 0x79
    cases["png_bad_zlib_header"] = bytes(d)
    d = bytearray(make_png(rk, 2, 8, level=6))
    j = d.find(b"IDAT")
    for k in range(j + 10, j + 40):
        d[k] ^= 0x5a
    cases["png_corrupt_deflate"] = bytes(d)
    cases["png_not_enough_pixels"] = make_png(rk, 2, 8, raw_override=lambda raw: raw[: len(raw) // 2])
    cases["png_no_idat"] = ok[:33] + png_chunk(b"IEND", b"")
    cases["png_zero_width"] = ok[:16] + b"\x00\x00\x00\x00" + ok[20:]
    cases["png_trns_with_alpha"] = make_png(rgba8.astype(np.int64), 6, 8, trns=b"\x00\x01")
    cases["png_missing_iend"] = ok[: ok.rfind(b"IEND") - 4]
    return cases


def bmp_cases():
    cases = {}
    w, h = 11, 7
    rgb = smooth_image(w, h, 3, 80)
    rgba = smooth_image(w, h, 4, 81)
    for bpp in (1, 4, 8):
        n = 1 << bpp
        pal = noise_image(n, 1, 3, 82 + bpp).reshape(n, 3)
        idx = noise_image(w, h, 1, 85 + bpp, n)[:, :, 0]
        cases["bmp_pal%d" % bpp] = make_bmp(idx, bpp, palette=pal)
    cases["bmp_pal8_os2"] = make_bmp(noise_image(w, h, 1, 90, 256)[:, :, 0], 8, hsz=12,
                                     palette=noise_image(256, 1, 3, 91).reshape(256, 3))
    cases["bmp_rgb24"] = make_bmp(rgb, 24)
    cases["bmp_rgb24_topdown"] = make_bmp(rgb, 24, top_down=True)
    cases["bmp_rgb24_os2"] = make_bmp(rgb, 24, hsz=12)
    cases["bmp_rgb24_v5"] = make_bmp(rgb, 24, hsz=124)
    cases["bmp_rgb16_555"] = make_bmp(rgb, 16)
    cases["bmp_rgb16_565"] = make_bmp(rgb, 16, masks=(0xf800, 0x07e0, 0x001f))
    cases["bmp_rgb32_noalpha"] = make_bmp(np.concatenate([rgb, np.zeros((h, w, 1), np.uint8)], axis=2), 32)
    cases["bmp_rgba32_v4"] = make_bmp(rgba, 32, hsz=108, alpha_mask=0xff000000)
    cases["bmp_rgba32_v5_topdown"] = make_bmp(rgba, 32, hsz=124, alpha_mask=0xff000000, top_down=True)
    cases["bmp_rgb32_bitfields"] = make_bmp(np.concatenate([rgb, np.zeros((h, w, 1), np.uint8)], axis=2), 32,
                                            masks=(0x0000ff00, 0x00ff0000, 0xff000000))
    cases["bmp_pillow_rgb"] = save_pil(pil(rgb), "BMP")
    cases["bmp_pillow_l"] = save_pil(pil(smooth_image(w, h, 1, 92)), "BMP")
    # failures
    d = bytearray(cases["bmp_rgb24"])
    struct.pack_into("<I", d, 30, 1)
    cases["bmp_rle"] = bytes(d)
    d = bytearray(cases["bmp_rgb24"])
    struct.pack_into("<I", d, 10, 5)
    cases["bmp_bad_offset"] = bytes(d)
    d = bytearray(cases["bmp_rgb24"])
    struct.pack_into("<H", d, 26, 2)
    cases["bmp_bad_planes"] = bytes(d)
    return cases


def gif_cases():
    cases = {}
    w, h = 15, 12
    p = Image.fromarray(smooth_image(w, h, 3, 100)).quantize(colors=16)
    cases["gif_basic"] = save_pil(p, "GIF")
    cases["gif_interlaced"] = save_pil(p, "GIF", interlace=True)
    cases["gif_not_interlaced"] = save_pil(p, "GIF", interlace=False)
    cases["gif_transparent"] = save_pil(p, "GIF", transparency=3)
    pal256 = Image.fromarray(noise_image(w, h, 3, 101).astype(np.uint8)).quantize(colors=200)
    cases["gif_256"] = save_pil(pal256, "GIF")
    frames = [Image.fromarray(smooth_image(w, h, 3, 102 + k)).quantize(colors=8) for k in range(3)]
    cases["gif_animated"] = save_pil(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=50, loop=0)
    # first frame only covering part of the canvas, with a background colour index (stb fills the rest from the
    # global palette, in its stored BGR order)
    gif = bytearray(b"GIF89a" + struct.pack("<HHBBB", 8, 6, 0xF1, 2, 0))
    gif += bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 200, 100, 50])
    gif += b"\x2c" + struct.pack("<HHHHB", 2, 1, 4, 3, 0)
    # LZW min code size 2: codes clear=4, end=5; emit pixel indices 0,1,2,3,... as 3-bit codes
    bits, nbits, out = 0, 0, bytearray()
    codes = [4] + [k % 4 for k in range(12)] + [5]
    size = 3
    avail = 6
    for n, c in enumerate(codes):
        bits |= c << nbits
        nbits += size
        while nbits >= 8:
            out.append(bits & 255)
            bits >>= 8
            nbits -= 8
        if n >= 2 and c < 4:
            avail += 1
            if avail == (1 << size) and size < 12:
                size += 1
    if nbits:
        out.append(bits & 255)
    gif += bytes([2, len(out)]) + out + b"\x00\x3b"
    cases["gif_partial_bg"] = bytes(gif)
    # failures
    cases["gif_trailer_only"] = b"GIF89a" + struct.pack("<HHBBB", 4, 4, 0, 0, 0) + b"\x3b"
    cases["gif_truncated_header"] = b"GIF8"
    cases["gif_no_color_table"] = b"GIF89a" + struct.pack("<HHBBB", 4, 4, 0, 0, 0) + b"\x2c" + \
        struct.pack("<HHHHB", 0, 0, 4, 4, 0) + b"\x02\x01\x44\x00\x3b"
    cases["gif_bad_descriptor"] = b"GIF89a" + struct.pack("<HHBBB", 4, 4, 0x80, 0, 0) + bytes(6) + b"\x2c" + \
        struct.pack("<HHHHB", 2, 0, 4, 4, 0) + b"\x02\x01\x44\x00\x3b"
    cases["gif_unknown_block"] = b"GIF89a" + struct.pack("<HHBBB", 4, 4, 0x80, 0, 0) + bytes(6) + b"\x99"
    return cases


def other_cases():
    cases = {}
    rgb = smooth_image(9, 7, 3, 110)
    rgba = smooth_image(9, 7, 4, 111)
    cases["tga_rgb"] = save_pil(pil(rgb), "TGA")
    cases["tga_rgba_rle"] = save_pil(Image.fromarray(rgba, "RGBA"), "TGA", compression="tga_rle")
    cases["tga_gray"] = save_pil(pil(smooth_image(9, 7, 1, 112)), "TGA")
    cases["tga_pal"] = save_pil(Image.fromarray(rgb).quantize(colors=10), "TGA")
    cases["pnm_p6"] = save_pil(pil(rgb), "PPM")
    cases["pnm_p5"] = save_pil(pil(smooth_image(9, 7, 1, 113)), "PPM")
    p5_16 = noise_image(5, 4, 1, 114, 65536)
    cases["pnm_p5_16"] = b"P5\n# comment\n5 4\n65535\n" + b"".join(struct.pack(">H", int(v)) for v in p5_16.reshape(-1))
    cases["psd_rgb"] = make_psd(rgb, 3)
    cases["psd_rgba"] = make_psd(rgba, 4)
    cases["psd_rgba_rle"] = make_psd(rgba, 4, rle=True)
    cases["psd_rgb16"] = make_psd(rgb, 3, depth=16)
    rgbe = noise_image(9, 3, 4, 115).astype(np.uint8)
    rgbe[:, :, 3] = np.clip(rgbe[:, :, 3], 120, 140)
    rgbe[1, 2, 3] = 0
    cases["hdr_flat_in_rle_width"] = make_hdr(rgbe, rle=False)  # width >= 8 without RLE: stb's goto path
    rgbe3 = noise_image(5, 2, 4, 118).astype(np.uint8)
    rgbe3[:, :, 3] = np.clip(rgbe3[:, :, 3], 120, 140)
    cases["hdr_flat"] = make_hdr(rgbe3, rle=False)
    rgbe2 = noise_image(12, 3, 4, 116).astype(np.uint8)
    rgbe2[:, :, 3] = np.clip(rgbe2[:, :, 3], 125, 135)
    rgbe2[:, 3:9, :] = rgbe2[:, 3:4, :]
    cases["hdr_rle"] = make_hdr(rgbe2, rle=True)
    cases["pic_rgb"] = make_pic(rgb, alpha=False)
    cases["pic_rgba"] = make_pic(rgba, alpha=True)
    # failures
    cases["empty"] = b""
    cases["random_bytes"] = bytes(int(v) for v in noise_image(64, 1, 1, 117).reshape(-1))
    cases["pnm_truncated"] = cases["pnm_p6"][:-10]
    cases["pnm_zero_width"] = b"P6 0 4 255\n" + bytes(10)
    cases["psd_bad_mode"] = cases["psd_rgb"][:24] + b"\x00\x04" + cases["psd_rgb"][26:]
    cases["hdr_no_format"] = b"#?RADIANCE\n\n-Y 1 +X 1\n" + bytes(4)
    return cases


DESIRED = [0, 1, 2, 3, 4]
# larger images: only the channel count upstream's patchifying encoders request
DESIRED_ONLY = {"jpeg_big_prog": [3]}


def main():
    harness, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    all_cases = {}
    for gen in (jpeg_cases, png_cases, bmp_cases, gif_cases, other_cases):
        all_cases.update(gen())
    ext = {"jpeg": "jpg", "png": "png", "bmp": "bmp", "gif": "gif", "tga": "tga", "pnm": "pnm", "psd": "psd",
           "hdr": "hdr", "pic": "pic"}
    blob = bytearray()
    meta = []
    with tempfile.TemporaryDirectory() as d:
        for name, data in all_cases.items():
            fname = name + "." + ext.get(name.split("_")[0], "bin")
            path = os.path.join(out_dir, fname)
            with open(path, "wb") as f:
                f.write(data)
            results = []
            for dc in DESIRED_ONLY.get(name, DESIRED):
                raw = os.path.join(d, "out.raw")
                if os.path.exists(raw):
                    os.remove(raw)
                r = subprocess.run([harness, "decode", path, str(dc), raw], capture_output=True, check=True)
                line = r.stdout.decode("latin-1").rstrip("\n")
                if line.startswith("error "):
                    results.append({"desired": dc, "error": line[len("error "):]})
                    continue
                w, h, c = map(int, line.split())
                px = open(raw, "rb").read()
                assert len(px) == w * h * (dc or c), (name, dc)
                results.append({"desired": dc, "width": w, "height": h, "channels": c, "offset": len(blob),
                                "length": len(px)})
                blob += px
            r = subprocess.run([harness, "info", path], capture_output=True, check=True)
            line = r.stdout.decode("latin-1").rstrip("\n")
            if line.startswith("error "):
                info = {"error": line[len("error "):]}
            else:
                w, h, c = map(int, line.split())
                info = {"width": w, "height": h, "channels": c}
            meta.append({"name": name, "file": fname, "results": results, "info": info})
    with open(os.path.join(out_dir, "cases.json"), "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(m, separators=(",", ":")) for m in meta) + "\n]\n")
    with open(os.path.join(out_dir, "outputs.bin.gz"), "wb") as f:
        f.write(gzip.compress(bytes(blob), compresslevel=9, mtime=0))
    total = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
    print("%d cases, outputs %d bytes raw, golden dir %d bytes" % (len(meta), len(blob), total))
    for m in meta:
        errs = sorted({r["error"] for r in m["results"] if "error" in r})
        info = m["info"]
        print(m["name"], "errors:" if errs else "ok", ", ".join(errs),
              "| info: " + (info["error"] if "error" in info else "%(width)d %(height)d %(channels)d" % info))


if __name__ == "__main__":
    main()
