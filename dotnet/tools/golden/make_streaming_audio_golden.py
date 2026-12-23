"""Records golden data for streaming audio across turns and sessions from upstream's engine (litert-lm-api) on
tests/golden/streaming_audio/streaming_audio_test.litertlm (make_multimodal_gemma4_test_model.py, variant streaming).

The C API (and so the Python binding) enables the audio modality of every conversation of an engine with an audio
backend (EnableConfiguredModalities), so each conversation's session has its own streaming encoder context: the encoder's
recurrent state and first-chunk flag carry over from turn to turn within a conversation, are switched with the LLM context
between conversations, are cloned with Conversation.clone(), and the audio executor is reset when the only session closes.

Each case is a list of steps on named conversations (created on first use): a message (recorded like
make_multimodal_golden.py: rendered string, reply, token count or error, and with the debugger on the LLM signature runs
of the steps marked `intermediates`), {"clone": [source, new]} or {"close": name}.

Usage (the litert-lm-api venv; run from a directory outside the repository, e.g. /tmp, with python -I):
  python -I make_streaming_audio_golden.py <repo root> <output json> [--no-intermediates]
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import litert_lm  # noqa: E402
from make_multimodal_golden import AUDIO_10S, GREEDY, SPEECH, WONDERFUL, audio, collect_runs, resolve, text  # noqa: E402

MODEL = "dotnet/tests/golden/streaming_audio/streaming_audio_test.litertlm"
MAX_NUM_TOKENS = 1024
MAX_OUTPUT_TOKENS = 8


def say(conv, content, intermediates=False):
    return {"conv": conv, "content": content, "intermediates": intermediates}


A_W = [audio(WONDERFUL), text("What do you hear?")]
A_S = [audio(SPEECH), text("And now?")]
CASES = [
    {"name": "audio_across_turns",
     "steps": [say("a", A_W, True), say("a", A_S, True), say("a", A_W, True)]},
    {"name": "text_then_audio", "steps": [say("a", "Hello"), say("a", A_W, True), say("a", "Thanks")]},
    {"name": "two_conversations_interleaved",
     "steps": [say("a", A_W, True), say("b", A_W, True), say("a", A_S, True), say("b", A_S, True), say("a", A_W, True)]},
    {"name": "close_and_reopen",
     "steps": [say("a", A_W), say("a", A_S), {"close": "a"}, say("b", A_W, True), say("b", A_S, True)]},
    {"name": "clone_continues_the_stream",
     # Then the original continues: it shares its processed context with its clone (SharedProcessedContext), so its
     # next prefill reuses the tokens its clone processed meanwhile that match its input (the user prefix before the
     # audio), and separates from the clone, which goes on with the context it had.
     "steps": [say("a", A_W), {"clone": ["a", "b"]}, say("b", A_S, True), say("b", A_W, True), say("a", A_S, True), say("a", "Thanks"),
               say("b", "Thanks")]},
    {"name": "two_audios_in_one_turn",
     "steps": [say("a", [audio(WONDERFUL), audio(SPEECH), text("Compare them.")], True), say("a", A_W, True)]},
    {"name": "audio_10s", "steps": [say("a", [audio(AUDIO_10S), text("What do you hear?")]), say("a", A_W, True)]},
    {"name": "sampled_top_k_seed_3", "sampler": {"top_k": 40, "temperature": 2.0, "seed": 3},
     "steps": [say("a", A_W), say("b", A_W), say("a", A_S)]},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("output")
    ap.add_argument("--no-intermediates", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    intermediates = not args.no_intermediates
    cache = tempfile.mkdtemp(prefix="stream_golden_")
    if intermediates:
        litert_lm.ExperimentalFlags.enable_debugger = True
    cases = []
    try:
        for spec in CASES:
            # A fresh engine per case: the audio executor's state does not leak between cases.
            engine = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(),
                                      audio_backend=litert_lm.Backend.CPU(), max_num_tokens=MAX_NUM_TOKENS,
                                      cache_dir=cache if intermediates else ":nocache")
            sampler = spec.get("sampler", GREEDY)
            case = {"name": spec["name"], "sampler": sampler, "max_num_tokens": MAX_NUM_TOKENS,
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "steps": []}
            convs = {}
            seen = set()

            def conv(name):
                if name not in convs:
                    convs[name] = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler))
                return convs[name]

            for step in spec["steps"]:
                if "close" in step:
                    convs.pop(step["close"]).close()
                    case["steps"].append({"close": step["close"]})
                    continue
                if "clone" in step:
                    src, dst = step["clone"]
                    convs[dst] = conv(src).clone()
                    case["steps"].append({"clone": [src, dst]})
                    continue
                c = conv(step["conv"])
                entry = {"conv": step["conv"], "message": {"role": "user", "content": step["content"]}}
                message = {"role": "user", "content": resolve(root, step["content"])}
                try:
                    entry["rendered"] = c.render_message_to_string(message)
                    entry["reply"] = c.send_message(message, max_output_tokens=MAX_OUTPUT_TOKENS)
                    entry["token_count"] = c.token_count
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                    entry["token_count_after_error"] = c.token_count
                if intermediates:
                    artifacts = c.get_debug_artifacts()
                    runs = collect_runs(artifacts.tensor_paths if artifacts else [], seen)
                    if step.get("intermediates") and runs:
                        entry["executor_runs"] = runs
                case["steps"].append(entry)
            for c in convs.values():
                c.close()
            del engine
            cases.append(case)
            print(spec["name"], [s.get("reply", {}).get("content", s.get("error")) if "conv" in s else s for s in case["steps"]])
    finally:
        shutil.rmtree(cache, ignore_errors=True)
        for p in glob.glob(os.path.join(root, os.path.dirname(MODEL), "*.xnnpack_cache")):
            os.remove(p)
        for p in glob.glob(os.path.join(root, "runtime", "testdata", "*.xnnpack_cache")):
            os.remove(p)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "engine": "litert-lm-api " + getattr(litert_lm, "__version__", "0.21.0"),
                   "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(cases)} cases -> {args.output}")


if __name__ == "__main__":
    main()
