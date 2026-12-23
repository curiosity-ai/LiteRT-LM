"""Records speculative decoding (MTP) golden data for the C# port from upstream's engine (litert-lm-api) on the test model
of make_mtp_test_model.py (tests/golden/speculative/, see the README there).

Per case: the engine's and the conversation's speculative decoding configs, the sampler, and per turn the message, the
streamed chunks (a speculative round emits all its tokens in one chunk), the reply, the token count and the executor
stats of the turn (mtp_rounds, mtp_num_draft_tokens, mtp_num_accepted_tokens, mtp_emitted_tokens, plain_steps, ...;
latencies dropped). Every greedy case is also run with speculative decoding off, and the replies must be the same
("plain_replies").

Usage (the litert-lm-api venv; run from a directory outside the repository, e.g. /tmp, with python -I):
  python -I make_speculative_golden.py <repo root> <output json>
"""
import glob
import json
import os
import sys

import litert_lm

MODEL = "dotnet/tests/golden/speculative/speculative_test.litertlm"
MAX_OUTPUT_TOKENS = 24
ON, OFF, ADAPTIVE = (litert_lm.SpeculativeDecodingMode.ON, litert_lm.SpeculativeDecodingMode.OFF,
                     litert_lm.SpeculativeDecodingMode.ADAPTIVE)
MODE_NAMES = {ON: "ON", OFF: "OFF", ADAPTIVE: "ADAPTIVE"}
TURNS = ["Hello", "Tell me more about the weather today.", "Thanks"]
GREEDY = {"top_k": 1}

CASES = [
    {"name": "greedy_engine_on", "engine": {"mode": ON}, "turns": TURNS},
    {"name": "greedy_engine_off", "engine": {"mode": OFF}, "turns": TURNS},
    {"name": "greedy_session_on", "engine": {}, "session": {"mode": ON}, "turns": TURNS},
    {"name": "greedy_engine_on_session_off", "engine": {"mode": ON}, "session": {"mode": OFF}, "turns": TURNS},
    {"name": "greedy_adaptive", "engine": {"mode": ADAPTIVE}, "turns": TURNS, "timing_dependent": True},
    {"name": "greedy_max_output_10", "engine": {"mode": ON}, "max_output_tokens": 10, "turns": TURNS},
    {"name": "greedy_lenience_0_5", "engine": {"mode": ON, "lenience": 0.5}, "sampler": dict(GREEDY, seed=11),
     "turns": TURNS},
    {"name": "greedy_lenience_1", "engine": {"mode": ON, "lenience": 1.0}, "turns": TURNS[:2]},
    {"name": "sampled_top_k_seed_3", "engine": {"mode": ON}, "sampler": {"top_k": 16, "temperature": 2.0, "seed": 3},
     "turns": TURNS},
    {"name": "sampled_top_p_seed_42", "engine": {"mode": ON},
     "sampler": {"top_k": 64, "top_p": 0.9, "temperature": 1.5, "seed": 42}, "turns": TURNS},
    {"name": "sampled_lenience_0_3_seed_5", "engine": {"mode": ON, "lenience": 0.3},
     "sampler": {"top_k": 8, "temperature": 1.0, "seed": 5}, "turns": TURNS},
    {"name": "sampled_off_seed_3", "engine": {"mode": OFF}, "sampler": {"top_k": 16, "temperature": 2.0, "seed": 3},
     "turns": TURNS},
    # The end of the context window: rounds that would not fit decode plainly.
    {"name": "greedy_context_limit", "engine": {"mode": ON}, "max_num_tokens": 64, "max_output_tokens": 64,
     "turns": ["Thanks", "Thanks"]},
]


def spec_config(c):
    if not c:
        return None
    return litert_lm.SpeculativeDecodingConfig(mode=c.get("mode"), lenience=c.get("lenience"))


def describe(c):
    if c is None:
        return None
    return {k: (MODE_NAMES[v] if k == "mode" else v) for k, v in c.items()}


def run_case(root, spec, plain=False):
    engine_cfg = dict(spec.get("engine", {}))
    session_cfg = spec.get("session")
    if plain:
        engine_cfg, session_cfg = {"mode": OFF}, None
    engine = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(),
                              max_num_tokens=spec.get("max_num_tokens", 512), cache_dir=":nocache",
                              speculative_decoding_config=spec_config(engine_cfg))
    conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(**spec.get("sampler", GREEDY)),
                                      speculative_decoding_config=spec_config(session_cfg))
    turns = []
    for t in spec["turns"]:
        message = {"role": "user", "content": t}
        entry = {"message": message}
        try:
            chunks, stats, finish = [], None, None
            for m in conv.send_message_stream(message, max_output_tokens=spec.get("max_output_tokens",
                                                                                   MAX_OUTPUT_TOKENS)):
                if m._finish_reason is not None:
                    finish = m._finish_reason
                    stats = m._executor_stats
                    continue
                d = m.to_json()
                chunks.append("".join(c.get("text", "") for c in d.get("content", []) if c.get("type") == "text"))
            entry["chunks"] = chunks
            entry["reply"] = "".join(chunks)
            entry["finish_reason"] = finish
            if stats is not None:
                entry["executor_stats"] = dict(stats.metrics)
            entry["token_count"] = conv.token_count
        except Exception as e:  # noqa: BLE001
            entry["error"] = str(e)
            entry["token_count_after_error"] = conv.token_count
        turns.append(entry)
    conv.close()
    del engine
    return turns


def main():
    root, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    cases = []
    try:
        for spec in CASES:
            turns = run_case(root, spec)
            case = {"name": spec["name"], "engine_config": describe(spec.get("engine")),
                    "session_config": describe(spec.get("session")), "sampler": spec.get("sampler", GREEDY),
                    "max_num_tokens": spec.get("max_num_tokens", 512),
                    "max_output_tokens": spec.get("max_output_tokens", MAX_OUTPUT_TOKENS),
                    "timing_dependent": spec.get("timing_dependent", False), "turns": turns}
            sampler = spec.get("sampler", GREEDY)
            exact = not spec.get("engine", {}).get("lenience")
            if sampler.get("top_k", 1) == 1 and exact:
                case["plain_replies"] = [t.get("reply", t.get("error")) for t in run_case(root, spec, plain=True)]
            cases.append(case)
            print(spec["name"], [(t.get("chunks"), t.get("executor_stats")) for t in turns])
    finally:
        for p in glob.glob(os.path.join(root, os.path.dirname(MODEL), "*.xnnpack_cache")):
            os.remove(p)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "engine": "litert-lm-api " + getattr(litert_lm, "__version__", "0.21.0"),
                   "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
