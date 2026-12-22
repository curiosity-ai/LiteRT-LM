"""Records golden data for several sessions on one engine (upstream's execution manager switches the executor's
context between them): two greedy conversations on the same engine with interleaved turns, and a third conversation
created after the first one is closed.

Usage: python make_multi_session_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODELS = ["runtime/testdata/fake_gemma4.litertlm", "runtime/testdata/test_lm.litertlm"]
# (conversation index, user message); conversation 2 is created after conversation 0 is closed. ("clone", a, b)
# clones conversation a into b. Each script runs greedy and with seeded top-k sampling (the clone continues from the
# original's random state).
SCRIPT = [(0, "Hello"), (1, "What is 2+2?"), (0, "Tell me more."), (1, "Thanks"), ("close", 0), (2, "Hi again"),
          ("clone", 1, 3), (3, "Go on"), (1, "Go on"), ("clone", 3, 4), (4, "Why?"), (3, "Why?")]
SAMPLERS = [{"top_k": 1}, {"top_k": 40, "top_p": 0.9, "temperature": 1.0, "seed": 7}]
MAX_OUTPUT_TOKENS = 8


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for model in MODELS:
      for sampler in SAMPLERS:
        engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=256)
        convs = {}
        turns = []

        def conv(i):
            if i not in convs:
                convs[i] = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler))
            return convs[i]

        conv(0)
        conv(1)
        for step in SCRIPT:
            if step[0] == "clone":
                convs[step[2]] = convs[step[1]].clone()
                turns.append({"clone": [step[1], step[2]]})
                continue
            who, text = step
            if who == "close":
                convs.pop(text).close()
                turns.append({"close": text})
                continue
            entry = {"conversation": who, "message": text}
            try:
                reply = conv(who).send_message({"role": "user", "content": text}, max_output_tokens=MAX_OUTPUT_TOKENS)
                entry["reply"] = "".join(c.get("text", "") for c in reply["content"])
                entry["token_count"] = conv(who).token_count
            except Exception as e:  # noqa: BLE001
                entry["error"] = str(e)
            turns.append(entry)
        for c in convs.values():
            c.close()
        engine.close()
        cases.append({"model": model, "sampler": sampler, "max_output_tokens": MAX_OUTPUT_TOKENS, "turns": turns})
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
