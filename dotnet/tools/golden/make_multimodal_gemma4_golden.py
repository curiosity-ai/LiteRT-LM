"""Records multimodal Conversation golden data for the C# port from upstream's engine (litert-lm-api) on the Gemma 4-style
and generic-model test models built by make_multimodal_gemma4_test_model.py (tests/golden/multimodal_gemma4/ and
tests/golden/multimodal_generic/).

Same format and recording as make_multimodal_golden.py (whose helpers this script uses): per turn the message (media
paths relative to the repository root), the rendered string, the reply and the token count, or the engine's error;
with the debugger on, the LLM signature runs of the cases marked `intermediates`. A case may also give the
conversation's `visual_token_budget` (Engine.create_conversation(visual_token_budget=...); the C API passes it to the
Gemma 4 and Qwen 4 processors only).

Usage (the litert-lm-api venv; run from a directory outside the repository, e.g. /tmp, with python -I):
  python -I make_multimodal_gemma4_golden.py <repo root> <gemma4 | gemma4_merged | generic | minicpmv | fastvlm | qwen4 | lfm2> <output json>
      [--no-intermediates]
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

# python -I leaves the script's directory off sys.path; the helpers live next to this script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import litert_lm  # noqa: E402
from make_multimodal_golden import (APPLE, AUDIO_10S, GREEDY, IMAGE_70, RECT, SPEECH, WONDERFUL, audio,  # noqa: E402
                                    collect_runs, image, resolve, text)

MODELS = {
    "gemma4": "dotnet/tests/golden/multimodal_gemma4/multimodal_gemma4_test.litertlm",
    "generic": "dotnet/tests/golden/multimodal_generic/multimodal_generic_test.litertlm",
    "minicpmv": "dotnet/tests/golden/multimodal_minicpmv/multimodal_minicpmv_test.litertlm",
    "fastvlm": "dotnet/tests/golden/multimodal_fastvlm/multimodal_fastvlm_test.litertlm",
    "qwen4": "dotnet/tests/golden/multimodal_qwen4/multimodal_qwen4_test.litertlm",
    "gemma4_merged": "dotnet/tests/golden/multimodal_gemma4_merged/multimodal_gemma4_merged_test.litertlm",
    "lfm2": "dotnet/tests/golden/multimodal_lfm2/multimodal_lfm2_test.litertlm",
}
MAX_NUM_TOKENS = {"minicpmv": 1024, "qwen4": 1024}  # default 512
APPLE_BMP = "support/preprocessor/testdata/apple.bmp"


def video(*frames, **extra):
    return {"type": "video", "frames": list(frames), **extra}


def frame(path, timestamp=None):
    f = {"path": path}
    if timestamp is not None:
        f["timestamp"] = timestamp
    return f


def raw_frame(width, height, k, timestamp=None):
    f = {"pixels": f"@gradient:{k}", "width": width, "height": height}
    if timestamp is not None:
        f["timestamp"] = timestamp
    return f
MINICPMV_DIR = "dotnet/tests/golden/multimodal_minicpmv/"
M600, M400, M1400 = (MINICPMV_DIR + n for n in ("minicpmv_600x500.png", "minicpmv_400x900.png", "minicpmv_1400x500.png"))
MAX_OUTPUT_TOKENS = 10

COMMON = [
    {"name": "text_three_turns", "intermediates": True, "turns": ["Hello", "What is in this picture?", "Thanks"]},
    {"name": "text_system", "system": "You describe images.", "turns": ["Hi there", "Count the objects."]},
    {"name": "image_apple", "intermediates": True,
     "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors.", "Thanks"]},
    {"name": "image_rect", "intermediates": True,
     "turns": [[image(RECT), text("What is in this picture?")], "Describe the colors."]},
    {"name": "image_70", "turns": [[image(IMAGE_70), text("What is in this picture?")]]},
    {"name": "image_text_first", "turns": [[text("Look at this:"), image(APPLE), text("What is it?")]]},
    {"name": "image_blob", "turns": [[{"type": "image", "blob": "@" + RECT}, text("What is in this picture?")]]},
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
    {"name": "error_image_without_vision_backend", "engine": "text_only",
     "turns": ["Hello", [image(APPLE), text("What is in this picture?")]]},
    {"name": "error_audio_without_audio_backend", "engine": "text_only",
     "turns": [[audio(WONDERFUL), text("What do you hear?")]]},
]

# Image-only models (MiniCPM-V, FastVLM).
VISION_ONLY = [
    {"name": "text_three_turns", "intermediates": True, "turns": ["Hello", "What is in this picture?", "Thanks"]},
    {"name": "text_system", "system": "You describe images.", "turns": ["Hi there", "Count the objects."]},
    {"name": "image_70", "intermediates": True,
     "turns": [[image(IMAGE_70), text("What is in this picture?")], "Describe the colors."]},
    {"name": "image_text_first", "turns": [[text("Look at this:"), image(IMAGE_70), text("What is it?")]]},
    {"name": "image_blob", "turns": [[{"type": "image", "blob": "@" + IMAGE_70}, text("What is in this picture?")]]},
    {"name": "image_second_turn", "turns": ["Hello", [image(IMAGE_70), text("And this one?")], "Thanks"]},
    {"name": "sampled_image_top_k_seed_7", "sampler": {"top_k": 40, "temperature": 3.0, "seed": 7},
     "turns": [[image(IMAGE_70), text("What is in this picture?")], "Describe the colors."]},
    {"name": "error_missing_image", "turns": [[image("runtime/testdata/does_not_exist.png"), text("What is it?")]]},
    {"name": "error_image_not_an_image", "turns": [[image(SPEECH), text("What is it?")]]},
    {"name": "error_image_without_vision_backend", "engine": "text_only",
     "turns": ["Hello", [image(IMAGE_70), text("What is in this picture?")]]},
    {"name": "error_audio_item", "turns": [[audio(WONDERFUL), text("What do you hear?")]]},
]

CASES = {
    "minicpmv": VISION_ONLY + [
        # Thumbnail + 2x1 grid (one row), 1x2 grid (two rows joined by a newline), 3x1 grid, 2x3 grid (apple).
        {"name": "image_600x500", "intermediates": True, "turns": [[image(M600), text("What is in this picture?")]]},
        {"name": "image_400x900", "intermediates": True, "turns": [[image(M400), text("What is in this picture?")]]},
        {"name": "image_1400x500", "turns": [[image(M1400), text("What is in this picture?")]]},
        {"name": "image_apple", "intermediates": True, "turns": [[image(APPLE), text("What is in this picture?")]]},
        {"name": "two_images", "intermediates": True,
         "turns": [[image(IMAGE_70), image(M600), text("Compare the two images.")], "Thanks"]},
        {"name": "image_rect", "turns": [[image(RECT), text("What is in this picture?")]]},
        {"name": "error_context_overflow", "turns": [
            [image(APPLE), text("What is it?")], [image(APPLE), text("And now?")], [image(RECT), text("And now?")]]},
    ],
    "qwen4": VISION_ONLY + [
        {"name": "image_apple", "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors.", "Thanks"]},
        {"name": "image_rect", "intermediates": True, "turns": [[image(RECT), text("What is in this picture?")]]},
        {"name": "two_images", "intermediates": True,
         "turns": [[image(APPLE), image(IMAGE_70), text("Compare the two images.")]]},
        {"name": "image_budget_4", "visual_token_budget": 4, "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], [image(RECT), text("And this one?")]]},
        # Videos: frame pairs <t seconds><|vision_start|>[pair]<|vision_end|>, mRoPE grids per pair.
        {"name": "video_three_frames", "intermediates": True,
         "turns": [[video(frame(APPLE, 0.0), frame(APPLE_BMP, 0.5), frame(APPLE, 1.0)), text("What happens?")],
                   "Tell me more."]},
        {"name": "video_raw_frames_fps", "intermediates": True,
         "turns": [[video(raw_frame(96, 64, 0), raw_frame(96, 64, 1), raw_frame(96, 64, 2), raw_frame(96, 64, 3),
                          fps=4.0), text("What happens?")]]},
        {"name": "video_and_image", "intermediates": True,
         "turns": [[image(RECT), video(raw_frame(64, 64, 4), raw_frame(64, 64, 5)), text("Compare them.")]]},
        {"name": "video_budget_8", "visual_token_budget": 8, "intermediates": True,
         "turns": [[video(raw_frame(128, 128, 6), raw_frame(128, 128, 7), raw_frame(128, 128, 8)),
                    text("What happens?")]]},
        {"name": "video_second_turn", "turns": ["Hello", [video(frame(IMAGE_70), frame(IMAGE_70)), text("And this?")]]},
        {"name": "error_video_frame_sizes",
         "turns": [[video(frame(APPLE), frame(IMAGE_70)), text("What happens?")]]},
        {"name": "error_video_no_frames", "turns": [[video(), text("What happens?")]]},
        {"name": "error_video_bad_pixels",
         "turns": [[video({"pixels": "AAAA", "width": 2, "height": 2}), text("What happens?")]]},
        {"name": "error_video_missing_frame",
         "turns": [[video(frame("runtime/testdata/does_not_exist.png")), text("What happens?")]]},
        {"name": "error_budget_zero", "visual_token_budget": 0, "turns": ["Hello"]},
    ],
    "lfm2": VISION_ONLY + [
        {"name": "image_apple", "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors.", "Thanks"]},
        {"name": "image_rect", "intermediates": True,
         "turns": [[image(RECT), text("What is in this picture?")], "Describe the colors."]},
        {"name": "image_bmp", "turns": [[image(APPLE_BMP), text("What is in this picture?")]]},
        {"name": "two_images", "intermediates": True,
         "turns": [[image(APPLE), image(RECT), text("Compare the two images.")]]},
        {"name": "image_budget_ignored", "visual_token_budget": 1,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
    ],
    "fastvlm": VISION_ONLY + [
        {"name": "image_apple", "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], "Describe the colors.", "Thanks"]},
        {"name": "image_rect", "intermediates": True,
         "turns": [[image(RECT), text("What is in this picture?")], "Describe the colors."]},
        {"name": "two_images", "intermediates": True,
         "turns": [[image(APPLE), image(RECT), text("Compare the two images.")]]},
        {"name": "image_budget_ignored", "visual_token_budget": 1,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
    ],
    "gemma4": COMMON + [
        # Visual token budgets: 4 tokens (36 patches) runs the vision_4 signatures, 9 tokens (81 patches) vision_16
        # with 9 of its 16 rows valid.
        {"name": "image_budget_4", "visual_token_budget": 4, "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], [image(RECT), text("And this one?")]]},
        {"name": "image_budget_9", "visual_token_budget": 9, "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
        {"name": "image_budget_16_two_images", "visual_token_budget": 16,
         "turns": [[image(IMAGE_70), image(APPLE), text("Compare the two images.")]]},
        {"name": "error_budget_zero", "visual_token_budget": 0, "turns": ["Hello"]},
        {"name": "error_budget_above_max", "visual_token_budget": 20,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
        {"name": "error_context_overflow", "turns": [
            [audio(AUDIO_10S), image(APPLE), text("What is it?")],
            [audio(AUDIO_10S), image(RECT), text("And now?")],
            [audio(AUDIO_10S), image(RECT), text("And now?")]]},
    ],
    # merge_patches: 3x3 patch groups are one encoder row; skip_mel_spectrogram_extraction: 640-sample PCM frames.
    "gemma4_merged": [dict(c, intermediates=c["name"] in ("image_apple", "audio_wonderful", "image_and_audio")) for c in COMMON] + [
        {"name": "image_budget_4", "visual_token_budget": 4, "intermediates": True,
         "turns": [[image(APPLE), text("What is in this picture?")], [image(RECT), text("And this one?")]]},
        {"name": "image_budget_9", "visual_token_budget": 9,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
        {"name": "image_budget_16_two_images", "visual_token_budget": 16,
         "turns": [[image(IMAGE_70), image(APPLE), text("Compare the two images.")]]},
    ],
    "generic": COMMON + [
        # The C API passes visual_token_budget to the Gemma 4 / Qwen 4 processors only: no effect here.
        {"name": "image_budget_ignored", "visual_token_budget": 1,
         "turns": [[image(APPLE), text("What is in this picture?")]]},
        {"name": "error_context_overflow", "turns": [
            [audio(AUDIO_10S), audio(AUDIO_10S), image(APPLE), text("What is it?")],
            [audio(AUDIO_10S), audio(AUDIO_10S), image(RECT), text("And now?")],
            [audio(AUDIO_10S), audio(AUDIO_10S), image(RECT), text("And now?")]]},
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("variant", choices=sorted(MODELS))
    ap.add_argument("output")
    ap.add_argument("--no-intermediates", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    model = MODELS[args.variant]
    max_num_tokens = MAX_NUM_TOKENS.get(args.variant, 512)
    intermediates = not args.no_intermediates
    cache = tempfile.mkdtemp(prefix="mm4_golden_")
    if intermediates:
        litert_lm.ExperimentalFlags.enable_debugger = True
    engines = {}

    def engine(kind):
        if kind not in engines:
            kwargs = {}
            if kind == "multimodal":
                kwargs = {"vision_backend": litert_lm.Backend.CPU(), "audio_backend": litert_lm.Backend.CPU()}
            elif kind == "vision":  # models without audio sections
                kwargs = {"vision_backend": litert_lm.Backend.CPU()}
            engines[kind] = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(),
                                             max_num_tokens=max_num_tokens,
                                             cache_dir=cache if intermediates else ":nocache", **kwargs)
        return engines[kind]

    cases = []
    try:
        for spec in CASES[args.variant]:
            kind = spec.get("engine", "vision" if args.variant in ("minicpmv", "fastvlm", "qwen4", "lfm2") else "multimodal")
            sampler = spec.get("sampler", GREEDY)
            case = {"name": spec["name"], "engine": kind, "sampler": sampler, "max_num_tokens": max_num_tokens,
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "system": spec.get("system"),
                    "visual_token_budget": spec.get("visual_token_budget"), "turns": []}
            conv = engine(kind).create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler),
                                                    system_message=spec.get("system"),
                                                    visual_token_budget=spec.get("visual_token_budget"))
            seen = set()
            for turn in spec["turns"]:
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
        for p in glob.glob(os.path.join(root, os.path.dirname(model), "*.xnnpack_cache")):
            os.remove(p)
        for p in glob.glob(os.path.join(root, "runtime", "testdata", "*.xnnpack_cache")):
            os.remove(p)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"model": model, "engine": "litert-lm-api " + getattr(litert_lm, "__version__", "0.21.0"),
                   "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(cases)} cases -> {args.output}")


if __name__ == "__main__":
    main()
