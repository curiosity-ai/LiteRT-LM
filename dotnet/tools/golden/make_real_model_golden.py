#!/usr/bin/env python3
"""Greedy multi-turn conversations of a real model, recorded with upstream's engine (litert-lm-api).

Usage: make_real_model_golden.py <Qwen3-0.6B.litertlm> <out.json>   (python -I, venv with litert-lm-api)

The model is litert-community/Qwen3-0.6B on HuggingFace (Qwen3-0.6B.litertlm). RealModelGoldenTests replays the
conversations when LITERT_LM_REAL_MODELS_DIR holds it.
"""
import json
import sys

import litert_lm

CONVERSATIONS = [
    ["What is the capital of France? Answer in one sentence.", "And of Italy?"],
    ["Write a haiku about the ocean."],
    ["Explain in two sentences why the sky is blue."],
    ["What is 17 * 23? Show the steps briefly."],
]


def main():
    model, out = sys.argv[1], sys.argv[2]
    engine = litert_lm.Engine(model, backend=litert_lm.Backend.CPU(), max_num_tokens=1024)
    res = []
    for turns in CONVERSATIONS:
        conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1))
        entries = []
        for t in turns:
            r = conv.send_message({"role": "user", "content": t}, max_output_tokens=160)
            entries.append({"prompt": t, "reply": r, "token_count": conv.token_count})
        res.append(entries)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
