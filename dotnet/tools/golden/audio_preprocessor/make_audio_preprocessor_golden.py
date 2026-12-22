"""Records golden data for the C# port of LiteRT-LM's audio preprocessing (dotnet/src/LiteRT.LM/Components/Preprocessor:
KissFft.cs, Pffft.cs, MiniAudio.*.cs, AudioPreprocessorUtils.cs, MelFilterbank.cs).

The data comes from audio_harness.cc (next to this script), which compiles upstream's
support/preprocessor/audio_preprocessor_utils.cc and mel_filterbank.cc unmodified, together with the third-party code
upstream builds them with, at the versions upstream pins:

  * miniaudio 0.11.22 (WORKSPACE: https://github.com/mackron/miniaudio/archive/refs/tags/0.11.22.tar.gz,
    sha256 bcb07bfb27e6fa94d34da73ba2d5642d4940b208ec2a660dbf4e52e6b7cd492f), with audio_preprocessor_miniaudio.cc's
    build options (MA_DR_FLAC_NO_SIMD, decoder-only).
  * kissfft 131.1.0 (TensorFlow's @kissfft, https://github.com/mborgerding/kissfft/archive/refs/tags/131.1.0.tar.gz),
    float build, as AudioPreprocessorMiniAudio uses kiss_fftr.
  * PFFFT v1.0.0 (jpommier, revision 02fe7715a5bf8bfd914681c53429600f94e0f536) as vendored in Chromium's
    third_party/pffft/src (pffft.c sha256 4c717c40537126e443ab013854969ca1a144b8ba51fd0c3c8f0604eeeb33a985), compiled
    with its default SSE path on x86-64 like upstream's build.

Usage:
  python3 make_audio_preprocessor_golden.py <output dir> [--deps <dir with miniaudio-0.11.22, kissfft-131.1.0, pffft>]

Without --deps the sources are downloaded into a temporary directory. ffmpeg is used to encode the FLAC inputs.
Writes <output dir>/cases.json and <output dir>/data.bin (raw little-endian bytes at the offsets in cases.json).
"""
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TESTDATA = os.path.join(REPO, "support", "preprocessor", "testdata")
MINIAUDIO_URL = "https://github.com/mackron/miniaudio/archive/refs/tags/0.11.22.tar.gz"
KISSFFT_URL = "https://github.com/mborgerding/kissfft/archive/refs/tags/131.1.0.tar.gz"
PFFFT_URL = "https://chromium.googlesource.com/chromium/src/+/main/third_party/pffft/src/{}?format=TEXT"
PFFFT_SHA256 = "4c717c40537126e443ab013854969ca1a144b8ba51fd0c3c8f0604eeeb33a985"


def fetch_deps(root):
    import base64
    import tarfile
    for url, name in [(MINIAUDIO_URL, "miniaudio.tgz"), (KISSFFT_URL, "kissfft.tgz")]:
        path = os.path.join(root, name)
        urllib.request.urlretrieve(url, path)
        with tarfile.open(path) as t:
            t.extractall(root)
    os.makedirs(os.path.join(root, "pffft"), exist_ok=True)
    for f in ["pffft.c", "pffft.h"]:
        with urllib.request.urlopen(PFFFT_URL.format(f)) as r:
            data = base64.b64decode(r.read())
        with open(os.path.join(root, "pffft", f), "wb") as out:
            out.write(data)


def write_config_header(gen_dir):
    """Extracts AudioPreprocessorConfig verbatim from upstream's audio_preprocessor.h (the AudioPreprocessor interface
    needs LiteRT's TensorBuffer and is left out)."""
    src = open(os.path.join(REPO, "support", "preprocessor", "audio_preprocessor.h")).read()
    start = src.index("class AudioPreprocessorConfig {")
    end = src.index("// Interface for audio preprocessing.")
    os.makedirs(os.path.join(gen_dir, "support", "preprocessor"), exist_ok=True)
    with open(os.path.join(gen_dir, "support", "preprocessor", "audio_preprocessor.h"), "w") as f:
        f.write("#pragma once\n#include <array>\n#include <ostream>\n#include \"absl_shim.h\"\n"
                "namespace litert::support {\n" + src[start:end] + "}  // namespace litert::support\n")


def build_harness(deps, work):
    gen = os.path.join(work, "gen")
    write_config_header(gen)
    pffft_c = os.path.join(deps, "pffft", "pffft.c")
    assert hashlib.sha256(open(pffft_c, "rb").read()).hexdigest() == PFFFT_SHA256, "unexpected pffft.c"
    kiss = os.path.join(deps, "kissfft-131.1.0")
    ma = os.path.join(deps, "miniaudio-0.11.22")
    objs = []
    for c in [os.path.join(kiss, "kiss_fft.c"), os.path.join(kiss, "kiss_fftr.c"), pffft_c]:
        o = os.path.join(work, os.path.basename(c) + ".o")
        subprocess.check_call(["gcc", "-O2", "-I", kiss, "-c", c, "-o", o])
        objs.append(o)
    exe = os.path.join(work, "audio_harness")
    subprocess.check_call(
        ["g++", "-O2", "-std=c++17", "-I", gen, "-I", os.path.join(HERE, "shim"), "-I", REPO, "-I", kiss, "-I",
         os.path.join(deps, "pffft"), "-I", ma, os.path.join(HERE, "audio_harness.cc"),
         os.path.join(REPO, "support", "preprocessor", "audio_preprocessor_utils.cc"),
         os.path.join(REPO, "support", "preprocessor", "mel_filterbank.cc")] + objs + ["-lm", "-o", exe])
    return exe


class Golden:
    def __init__(self):
        self.data = bytearray()
        self.cases = []

    def blob(self, b):
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data)
        self.data += b
        return {"offset": off, "size": len(b)}


def f32(a):
    return np.asarray(a, dtype="<f4").tobytes()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def wav_bytes(fmt_tag, channels, rate, bits, payload, extensible=False, container=b"RIFF"):
    be = container == b"RIFX"
    e = ">" if be else "<"
    block_align = channels * bits // 8
    if extensible:
        guid = struct.pack(e + "H", fmt_tag) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = struct.pack(e + "HHIIHHHHI", 0xFFFE, channels, rate, rate * block_align, block_align, bits, 22, bits,
                          (1 << channels) - 1) + guid
    else:
        fmt = struct.pack(e + "HHIIHH", fmt_tag, channels, rate, rate * block_align, block_align, bits)
    chunks = b"fmt " + struct.pack(e + "I", len(fmt)) + fmt
    chunks += b"LIST" + struct.pack(e + "I", 5) + b"abcde\x00"  # an odd-sized chunk to skip (with padding)
    chunks += b"data" + struct.pack(e + "I", len(payload)) + payload
    return container + struct.pack(e + "I", 4 + len(chunks)) + b"WAVE" + chunks


def synth(n, channels, rate, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rate
    out = []
    for c in range(channels):
        x = 0.4 * np.sin(2 * math.pi * (220 + 110 * c) * t) + 0.2 * np.sin(2 * math.pi * 3150 * t) + 0.05 * rng.standard_normal(n)
        out.append(np.clip(x, -0.99, 0.99))
    return np.stack(out, axis=1)


def main():
    out_dir = sys.argv[1]
    deps = None
    if "--deps" in sys.argv:
        deps = sys.argv[sys.argv.index("--deps") + 1]
    work = tempfile.mkdtemp()
    if deps is None:
        deps = os.path.join(work, "deps")
        os.makedirs(deps)
        fetch_deps(deps)
    exe = build_harness(deps, work)
    g = Golden()

    def run(*args):
        return subprocess.check_output([exe] + [str(a) for a in args]).decode().strip()

    def tmp(name, b):
        p = os.path.join(work, name)
        with open(p, "wb") as f:
            f.write(b)
        return p

    def read(p):
        return open(p, "rb").read()

    # FFT goldens: power spectra of random frames.
    rng = np.random.default_rng(1234)
    for kind, sizes in [("kissfft", [28, 400, 480, 512, 1024]), ("pffft", [480, 512, 1024])]:
        for n in sizes:
            frames = (rng.standard_normal((3, n)) * 0.1).astype("<f4")
            frames[2] = 0
            frames[2, 0] = 1.0  # An impulse.
            inp = tmp("frames.bin", frames.tobytes())
            outp = os.path.join(work, "spec.bin")
            run(kind, n, inp, outp)
            g.cases.append({"kind": kind, "name": f"{kind}_{n}", "fft_length": n, "input": g.blob(frames.tobytes()),
                            "output": g.blob(read(outp))})

    # Log-mel goldens on the first 0.25 s of the decoded test audio, and digests of the whole file.
    pcm_all = np.fromfile(os.path.join(TESTDATA, "decoded_audio_samples.bin"), dtype="<f4")
    head = pcm_all[:4000]
    for config, fft in [("usm", "kiss"), ("gemma4", "kiss"), ("slv1", "kiss"), ("usm_slaney", "kiss"),
                        ("usm_slaney_power", "kiss"), ("usm", "pffft"), ("gemma4", "pffft")]:
        outp = os.path.join(work, "mel.bin")
        run("mel", config, fft, tmp("pcm.bin", head.tobytes()), outp)
        mel_head = read(outp)
        run("mel", config, fft, tmp("pcm_all.bin", pcm_all.tobytes()), outp)
        mel_all = read(outp)
        g.cases.append({"kind": "mel", "name": f"mel_{config}_{fft}", "config": config, "fft": fft,
                        "input": {"testdata": "decoded_audio_samples.bin", "num_samples": len(head)}, "output": g.blob(mel_head),
                        "full_output_floats": len(mel_all) // 4, "full_output_sha256": sha(mel_all)})

    # Decoding goldens (DecodeAudio + GetDecodedFrameCount).
    def decode_case(name, audio, rate, keep=None):
        outp = os.path.join(work, "dec.bin")
        if os.path.exists(outp):
            os.remove(outp)
        r = run("decode", rate, tmp("audio.bin", audio), outp)
        case = {"kind": "decode", "name": name, "sample_rate_hz": rate}
        case["audio"] = g.blob(audio) if keep is None else {"testdata": keep}
        if r.startswith("error"):
            case["error_code"] = int(r.split()[1])
        else:
            pcm = read(outp)
            case["frame_count"] = int(r)
            case["num_frames"] = len(pcm) // 4
            case["sha256"] = sha(pcm)
            # Small outputs are stored whole, long ones (the test audio file) by their first 1000 samples.
            case["output_head"] = g.blob(pcm if len(pcm) <= 4 * 3000 else pcm[:4 * 1000])
        g.cases.append(case)

    sample_wav = read(os.path.join(TESTDATA, "audio_sample.wav"))
    for rate in [16000, 24000, 8000, 44100, 22050]:
        decode_case(f"audio_sample_{rate}", sample_wav, rate, keep="audio_sample.wav")

    n = 700
    for channels in [1, 2, 3]:
        x = synth(n, channels, 16000, channels)
        s16 = np.round(x * 32767).astype("<i2").tobytes()
        decode_case(f"wav_s16_{channels}ch", wav_bytes(1, channels, 16000, 16, s16), 16000)
        decode_case(f"wav_s16_{channels}ch_to_24k", wav_bytes(1, channels, 16000, 16, s16), 24000)
    x = synth(n, 1, 16000, 7)
    u8 = np.round(x * 127 + 128).astype("u1").tobytes()
    decode_case("wav_u8", wav_bytes(1, 1, 16000, 8, u8), 16000)
    s24 = b"".join(struct.pack("<i", int(round(v * 8388607)))[:3] for v in x[:, 0])
    decode_case("wav_s24", wav_bytes(1, 1, 16000, 24, s24), 16000)
    s32 = np.round(x * 2147483000).astype("<i4").tobytes()
    decode_case("wav_s32", wav_bytes(1, 1, 16000, 32, s32), 16000)
    decode_case("wav_f32", wav_bytes(3, 1, 16000, 32, x.astype("<f4").tobytes()), 16000)
    decode_case("wav_f64", wav_bytes(3, 1, 16000, 64, x.astype("<f8").tobytes()), 16000)
    decode_case("wav_alaw", wav_bytes(6, 1, 16000, 8, bytes(range(256)) * 2), 16000)
    decode_case("wav_mulaw", wav_bytes(7, 1, 16000, 8, bytes(range(256)) * 2), 16000)
    decode_case("wav_extensible_s16", wav_bytes(1, 1, 16000, 16, np.round(x * 32767).astype("<i2").tobytes(), extensible=True), 16000)
    decode_case("wav_rifx_s16", wav_bytes(1, 1, 16000, 16, np.round(x * 32767).astype(">i2").tobytes(), container=b"RIFX"), 16000)
    x48 = synth(1500, 2, 48000, 11)
    decode_case("wav_s16_48k_stereo_to_16k", wav_bytes(1, 2, 48000, 16, np.round(x48 * 32767).astype("<i2").tobytes()), 16000)
    decode_case("not_audio", b"not an audio file", 16000)

    # FLAC goldens, encoded with ffmpeg from synthetic PCM (mono / stereo decorrelation / 24-bit / LPC orders).
    flac_specs = [("flac_mono_s16", 1, "s16", 16000, ["-compression_level", "5"]),
                  ("flac_stereo_s16", 2, "s16", 16000, ["-compression_level", "8"]),
                  ("flac_stereo_s16_fixed", 2, "s16", 16000, ["-compression_level", "0"]),
                  ("flac_mono_s24", 1, "s32", 16000, ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"]),
                  ("flac_stereo_44k", 2, "s16", 44100, ["-compression_level", "12", "-lpc_type", "cholesky"])]
    for name, channels, fmt, rate, extra in flac_specs:
        x = synth(3000, channels, rate, len(name))
        raw = np.round(x * 32767).astype("<i2").tobytes()
        raw_path = tmp("raw.pcm", raw)
        flac_path = os.path.join(work, name + ".flac")
        subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", str(channels),
                               "-i", raw_path, "-map_metadata", "-1", "-c:a", "flac"] + extra + [flac_path])
        decode_case(name, read(flac_path), 16000)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "data.bin"), "wb") as f:
        f.write(g.data)
    with open(os.path.join(out_dir, "cases.json"), "w") as f:
        json.dump({"cases": g.cases}, f, indent=1)
    print(f"{len(g.cases)} cases, {len(g.data)} bytes")


if __name__ == "__main__":
    main()
