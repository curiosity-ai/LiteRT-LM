"""Records golden data for StbResize (the C# port of support/preprocessor/stb_resize.cc): small uint8 images resized
by stb_image_resize2's stbir_resize(..., (stbir_pixel_layout)channels, STBIR_TYPE_UINT8_SRGB, STBIR_EDGE_CLAMP,
STBIR_FILTER_CATMULLROM), exactly as upstream's ResizeSrgbUint8 calls it.

The resizing is done by a small C harness (stb_harness.c next to this script) compiled against the stb headers at the
commit upstream pins (f58f558c120e9b32c217290b80bad1a0729fbb2c, see MODULE.bazel / the @stb repository rule), with
default x86-64 flags so that stbir takes its SSE2 path like upstream's build:

    git clone https://github.com/nothings/stb && git -C stb checkout f58f558c120e9b32c217290b80bad1a0729fbb2c
    gcc -O2 -I stb dotnet/tools/golden/stb_harness.c -lm -o /tmp/stb_harness

Usage: python make_stb_resize_golden.py <harness> <output dir>

Writes <output dir>/cases.json and <output dir>/data.bin: per case, the input image followed by the harness's output
image (interleaved HWC uint8), at the byte offsets recorded in cases.json.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np


def source(kind, w, h, c, rng):
    if kind == "random":
        return rng.integers(0, 256, size=(h, w, c), dtype=np.uint8)
    if kind == "gradient":
        y, x = np.mgrid[0:h, 0:w]
        chans = [(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) * 255 // max(w + h - 2, 1)),
                 255 - (x * 255 // max(w - 1, 1))]
        return np.stack(chans[:c], axis=-1).astype(np.uint8)
    if kind == "checker":
        y, x = np.mgrid[0:h, 0:w]
        v = np.where(((x // 2) + (y // 2)) % 2 == 0, 255, 0).astype(np.uint8)
        return np.repeat(v[:, :, None], c, axis=-1)
    if kind == "alpha":  # random colors, alpha with fully transparent and opaque runs
        img = rng.integers(0, 256, size=(h, w, c), dtype=np.uint8)
        a = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        a[rng.random((h, w)) < 0.25] = 0
        a[rng.random((h, w)) < 0.25] = 255
        img[:, :, c - 1] = a
        return img
    raise ValueError(kind)


# (name, source, w, h, ow, oh, channels)
CASES = []
for c in (1, 2, 3, 4):
    CASES += [
        (f"identity_c{c}", "random", 7, 5, 7, 5, c),
        (f"up_c{c}", "random", 5, 4, 13, 11, c),
        (f"up_gradient_c{c}", "gradient", 6, 5, 23, 19, c),
        (f"down_c{c}", "random", 40, 30, 13, 9, c),
        (f"down_gradient_c{c}", "gradient", 37, 29, 14, 11, c),
        (f"upx_downy_c{c}", "random", 6, 40, 17, 11, c),
        (f"downx_upy_c{c}", "random", 40, 6, 11, 17, c),
        (f"nonint_c{c}", "random", 33, 27, 20, 41, c),
        (f"onepixel_up_c{c}", "random", 1, 1, 5, 3, c),
        (f"onepixel_down_c{c}", "random", 7, 7, 1, 1, c),
        (f"row_c{c}", "random", 9, 1, 4, 1, c),
        (f"column_c{c}", "random", 1, 9, 1, 20, c),
        (f"row_to_block_c{c}", "random", 9, 1, 6, 5, c),
        (f"half_c{c}", "random", 30, 22, 15, 11, c),
        (f"twothirds_c{c}", "random", 30, 21, 20, 14, c),
        (f"third_c{c}", "random", 36, 27, 12, 9, c),
        (f"wide_down_n_coeffs_c{c}", "random", 100, 4, 7, 4, c),
        (f"wide_down_mod1_c{c}", "random", 101, 3, 9, 3, c),
        (f"wide_down_mod2_c{c}", "random", 90, 3, 8, 3, c),
        (f"wide_down_mod3_c{c}", "random", 64, 3, 5, 3, c),
        (f"polyphase_up_c{c}", "random", 20, 10, 30, 15, c),
        (f"scatter_c{c}", "random", 3, 270, 2, 8, c),
        (f"checker_c{c}", "checker", 16, 12, 11, 17, c),
        (f"medium_c{c}", "gradient", 64, 48, 56, 42, c),
    ]
CASES += [
    ("scatter_square_c1", "random", 150, 150, 6, 6, 1),
    ("scatter_upx_c3", "random", 4, 200, 9, 7, 3),
    ("scatter_horizontal_first_c4", "alpha", 120, 60, 3, 5, 4),
    ("alpha_up_c4", "alpha", 9, 8, 21, 19, 4),
    ("alpha_down_c4", "alpha", 40, 31, 17, 13, 4),
    ("alpha_c2", "alpha", 20, 17, 11, 23, 2),
    ("medium_random_c3", "random", 64, 48, 56, 42, 3),
    ("medium_random_c4", "alpha", 48, 40, 31, 52, 4),
]


def main():
    harness, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1234)
    manifest = []
    blob = bytearray()
    with tempfile.TemporaryDirectory() as tmp:
        inp = os.path.join(tmp, "in.raw")
        outp = os.path.join(tmp, "out.raw")
        for name, kind, w, h, ow, oh, c in CASES:
            img = source(kind, w, h, c, rng)
            img.tofile(inp)
            r = subprocess.run([harness, "resize", inp, str(w), str(h), str(c), str(ow), str(oh), outp],
                               capture_output=True, text=True, check=True)
            if r.stdout.strip() != "ok":
                raise RuntimeError(f"{name}: {r.stdout}")
            res = open(outp, "rb").read()
            assert len(res) == ow * oh * c
            in_offset = len(blob)
            blob += img.tobytes()
            out_offset = len(blob)
            blob += res
            manifest.append({"name": name, "width": w, "height": h, "channels": c, "output_width": ow,
                             "output_height": oh, "input_offset": in_offset, "output_offset": out_offset})
    with open(os.path.join(out, "data.bin"), "wb") as f:
        f.write(blob)
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump({"cases": manifest}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
