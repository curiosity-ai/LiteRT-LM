"""Records multimodal Conversation golden data for the C# port from upstream's engine (litert-lm-api) on
tests/golden/multimodal/multimodal_test.litertlm (built by make_multimodal_test_model.py).

Each case is a conversation (greedy unless a sampler is given) with text, image and / or audio content; every turn
records the message (media paths relative to the repository root), the string the message renders to
(render_message_to_string), the reply, the session's token count afterwards, or the error exactly as the engine
reports it. With --intermediates (the default) the engine's debugger (ExperimentalFlags.enable_debugger) is on and,
for the cases marked below, every LLM signature run of a turn is recorded from its tensor dumps: signature, step,
input_pos, the embeddings / per_layer_embeddings rows the executor fed (image and audio embeddings placed in the
prompt), the attention mask (as the number of attended leading columns per row) and the decode logits (all of them
for the first decode step of a turn, the top 16 for every step).

Usage (the litert-lm-api venv; run from a directory outside the repository, e.g. /tmp, with python -I):
  python -I make_multimodal_golden.py <repo root> <output json> [--no-intermediates]
"""
import argparse
import array
import base64
import glob
import json
import os
import shutil
import struct
import tempfile

import litert_lm

MODEL = "dotnet/tests/golden/multimodal/multimodal_test.litertlm"
MAX_NUM_TOKENS = 256
MAX_OUTPUT_TOKENS = 10
TOP_LOGITS = 16
APPLE = "support/preprocessor/testdata/apple.png"
RECT = "runtime/testdata/colored_rect_163_586_615_957.jpg"
IMAGE_70 = "runtime/testdata/test_image_70.png"
SPEECH = "runtime/components/testdata/audio_sample.wav"  # 16 kHz mono, 5.76 s
WONDERFUL = "runtime/testdata/have_a_wonderful_day.wav"  # 24 kHz mono, 2.13 s (resampled to 16 kHz)
AUDIO_10S = "runtime/testdata/test_audio_10s.wav"


def image(path):
    return {"type": "image", "path": path}


def audio(path):
    return {"type": "audio", "path": path}


def text(t):
    return {"type": "text", "text": t}


GREEDY = {"top_k": 1}
CASES = [
    {"name": "text_three_turns", "intermediates": True, "turns": ["Hello", "What is in this picture?", "Thanks"]},
    {"name": "text_system", "system": "You describe images.", "turns": ["Hi there", "Count the objects."]},
    {"name": "image_apple", "intermediates": True,
     "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors.", "Thanks"]},
    {"name": "image_rect", "turns": [[image(RECT), text("What is in this picture?")], "Describe the colors."]},
    {"name": "image_70", "turns": [[image(IMAGE_70), text("What is in this picture?")]]},
    {"name": "image_text_first", "turns": [[text("Look at this:"), image(APPLE), text("What is it?")]]},
    {"name": "image_blob", "turns": [[{"type": "image", "blob": "@" + APPLE}, text("What is in this picture?")]]},
    {"name": "two_images", "intermediates": True,
     "turns": [[image(APPLE), image(RECT), text("Compare the two images.")]]},
    {"name": "image_second_turn", "turns": ["Hello", [image(RECT), text("And this one?")], "Thanks"]},
    {"name": "audio_speech", "intermediates": True,
     "turns": [[audio(SPEECH), text("Listen to the audio and tell me what you hear.")], "Tell me more."]},
    {"name": "audio_wonderful", "intermediates": True,
     "turns": [[audio(WONDERFUL), text("Listen to the audio and tell me what you hear.")], "Tell me more."]},
    {"name": "audio_10s", "turns": [[audio(AUDIO_10S), text("What do you hear?")]]},
    {"name": "audio_blob", "turns": [[{"type": "audio", "blob": "@" + WONDERFUL}, text("What do you hear?")]]},
    {"name": "image_and_audio", "intermediates": True,
     "turns": [[image(APPLE), audio(WONDERFUL), text("What is this?")], "Thanks"]},
    {"name": "audio_and_image", "turns": [[audio(SPEECH), image(RECT), text("What is this?")]]},
    {"name": "sampled_image_top_k_seed_7", "sampler": {"top_k": 40, "temperature": 3.0, "seed": 7},
     "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors."]},
    {"name": "sampled_audio_top_p_seed_42", "sampler": {"top_k": 64, "top_p": 0.9, "temperature": 2.5, "seed": 42},
     "turns": [[audio(WONDERFUL), text("What do you hear?")], "Tell me more."]},
    {"name": "sampled_text_top_k_seed_1", "sampler": {"top_k": 16, "temperature": 2.0, "seed": 1},
     "turns": ["Hello", "Tell me more."]},
    # Errors.
    {"name": "error_missing_image", "turns": [[image("runtime/testdata/does_not_exist.png"), text("What is it?")]]},
    {"name": "error_image_not_an_image", "turns": [[image(SPEECH), text("What is it?")]]},
    {"name": "error_audio_not_audio", "turns": [[audio(APPLE), text("What is it?")]]},
    {"name": "error_context_overflow", "turns": [
        [audio(AUDIO_10S), audio(AUDIO_10S), audio(AUDIO_10S), image(APPLE), text("What is it?")],
        [audio(AUDIO_10S), audio(AUDIO_10S), image(RECT), text("And now?")],
        [audio(AUDIO_10S), audio(AUDIO_10S), image(RECT), text("And now?")]]},
    {"name": "error_image_without_vision_backend", "engine": "text_only",
     "turns": ["Hello", [image(APPLE), text("What is in this picture?")]]},
    {"name": "error_audio_without_audio_backend", "engine": "text_only",
     "turns": [[audio(WONDERFUL), text("What do you hear?")]]},
]


NEG_MASK = struct.unpack("<f", struct.pack("<f", -0.7 * 3.4028234663852886e38))[0]  # -0.7 * FLT_MAX in float32


def load_safetensors(path):
    """Returns the metadata and {name: (shape, flat values)} of a safetensors file (no numpy in the engine's venv)."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    tensors = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        code = {"F32": "f", "I32": "i"}.get(v["dtype"])
        if code is None:
            continue
        s, e = v["data_offsets"]
        values = array.array(code)
        values.frombytes(data[8 + n + s:8 + n + e])
        tensors[k] = (v["shape"], values.tolist())
    return header.get("__metadata__", {}), tensors


def f32(values):
    """Floats with 9 significant digits, which round-trip float32."""
    return [float(f"{x:.9g}") for x in values]


def mask_summary(shape, values):
    """Per query row, the number of leading attended (0) columns; the rest must be -0.7 * FLT_MAX."""
    width = shape[-1]
    out = []
    for i in range(0, len(values), width):
        row = values[i:i + width]
        n = next((j for j, x in enumerate(row) if x != 0), width)
        assert all(x == 0 for x in row[:n]) and all(x == NEG_MASK for x in row[n:]), "mask is not a causal prefix"
        out.append(n)
    return out


def collect_runs(paths, seen):
    """Groups new tensor dumps by (signature, step) into executor runs, in step order."""
    runs = {}
    for p in paths:
        p = str(p)
        if p in seen:
            continue
        seen.add(p)
        meta, tensors = load_safetensors(p)
        key = (int(meta["step"]), meta["signature"])
        for name, t in tensors.items():
            runs.setdefault(key, {})[name] = t
    out = []
    full_logits = True
    for (step, sig), t in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1] == "decode")):
        run = {"signature": sig, "step": step, "input_pos": t["pre_input_pos"][1],
               "embeddings_shape": t["pre_embeddings"][0], "embeddings": f32(t["pre_embeddings"][1]),
               "per_layer_embeddings_shape": t["pre_per_layer_embeddings"][0],
               "per_layer_embeddings": f32(t["pre_per_layer_embeddings"][1]),
               "mask_attended_columns": mask_summary(*t["pre_mask"])}
        if "pre_mrope_pos" in t:  # 3D mRoPE models: [3, T] (T, H, W) positions
            run["mrope_pos"] = t["pre_mrope_pos"][1]
        if "post_logits" in t:
            logits = f32(t["post_logits"][1])
            if full_logits:  # the first decode step of the turn
                run["logits"] = logits
                full_logits = False
            top = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:TOP_LOGITS]
            run["top_logits"] = {"ids": top, "values": [logits[i] for i in top]}
        out.append(run)
    return out


def gradient_pixels(width, height, k):
    """The raw RGB888 frame "@gradient:k" of a video item: byte (y, x, c) = (3x + 5y + 7c + 11k) mod 256."""
    return bytes((3 * x + 5 * y + 7 * c + 11 * k) % 256 for y in range(height) for x in range(width) for c in range(3))


def resolve_item(root, item):
    item = dict(item)
    if "path" in item:
        item["path"] = os.path.join(root, item["path"])
    if "blob" in item and item["blob"].startswith("@"):
        with open(os.path.join(root, item["blob"][1:]), "rb") as f:
            item["blob"] = base64.b64encode(f.read()).decode("ascii")
    if isinstance(item.get("pixels"), str) and item["pixels"].startswith("@gradient:"):
        k = int(item["pixels"][len("@gradient:"):])
        item["pixels"] = base64.b64encode(gradient_pixels(item["width"], item["height"], k)).decode("ascii")
    if isinstance(item.get("frames"), list):  # video items
        item["frames"] = [resolve_item(root, f) if isinstance(f, dict) else f for f in item["frames"]]
    return item


def resolve(root, content):
    """Message content with absolute media paths ("@path" blobs are read and base64 encoded, "@gradient:k" raw video
    frames generated), also inside the frames of video items."""
    if isinstance(content, str):
        return content
    return [resolve_item(root, item) for item in content]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("output")
    ap.add_argument("--no-intermediates", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    intermediates = not args.no_intermediates
    cache = tempfile.mkdtemp(prefix="mm_golden_")
    if intermediates:
        litert_lm.ExperimentalFlags.enable_debugger = True
    engines = {}

    def engine(kind):
        if kind not in engines:
            kwargs = {}
            if kind == "multimodal":
                kwargs = {"vision_backend": litert_lm.Backend.CPU(), "audio_backend": litert_lm.Backend.CPU()}
            engines[kind] = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(),
                                             max_num_tokens=MAX_NUM_TOKENS,
                                             cache_dir=cache if intermediates else ":nocache", **kwargs)
        return engines[kind]

    cases = []
    try:
        for spec in CASES:
            kind = spec.get("engine", "multimodal")
            sampler = spec.get("sampler", GREEDY)
            case = {"name": spec["name"], "engine": kind, "sampler": sampler, "max_num_tokens": MAX_NUM_TOKENS,
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "system": spec.get("system"), "turns": []}
            conv = engine(kind).create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler),
                                                    system_message=spec.get("system"))
            seen = set()
            for turn in spec["turns"]:
                # Media paths are stored relative to the repository root, blobs as "@<path>" (base64 of the file).
                entry = {"message": {"role": "user", "content": turn}}
                message = {"role": "user", "content": resolve(root, turn)}
                try:
                    entry["rendered"] = conv.render_message_to_string(message)
                    entry["reply"] = conv.send_message(message, max_output_tokens=MAX_OUTPUT_TOKENS)
                    entry["token_count"] = conv.token_count
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                    entry["token_count_after_error"] = conv.token_count
                if intermediates:
                    artifacts = conv.get_debug_artifacts()
                    runs = collect_runs(artifacts.tensor_paths if artifacts else [], seen)
                    if spec.get("intermediates") and runs:
                        entry["executor_runs"] = runs
                case["turns"].append(entry)
            conv.close()
            cases.append(case)
            print(spec["name"], [t.get("reply", {}).get("content", t.get("error")) for t in case["turns"]])
    finally:
        engines.clear()
        shutil.rmtree(cache, ignore_errors=True)
        for p in glob.glob(os.path.join(root, os.path.dirname(MODEL), "*.xnnpack_cache")):
            os.remove(p)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "engine": "litert-lm-api " + getattr(litert_lm, "__version__", "0.21.0"),
                   "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(cases)} cases -> {args.output}")


if __name__ == "__main__":
    main()
