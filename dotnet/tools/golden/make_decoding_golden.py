"""Records golden data for the decoding constraints (repetition / presence / frequency penalties, no-repeat n-gram,
suppressed tokens) from upstream's engine (litert-lm-api): greedy conversation replies with each option set.

The suppressed tokens are the first tokens of the reply without options (so suppressing them changes the reply).

Usage: python make_decoding_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODELS = [
    "runtime/testdata/test_lm.litertlm",
    "runtime/testdata/fake_gemma4.litertlm",
    "runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm",
]
PROMPTS = ["Hello", "Tell me a story about a dragon."]
MAX_OUTPUT_TOKENS = 16
OPTIONS = [
    {},
    {"repetition_penalty": {"repetition_penalty": 1.3}},
    {"repetition_penalty": {"repetition_penalty": 2.0, "window_size": 3}},
    {"repetition_penalty": {"presence_penalty": 0.05}},
    {"repetition_penalty": {"frequency_penalty": 0.02}},
    {"repetition_penalty": {"repetition_penalty": 1.1, "presence_penalty": 0.01, "frequency_penalty": 0.01, "window_size": 5}},
    {"no_repeat_ngram": {"no_repeat_ngram_size": 1}},
    {"no_repeat_ngram": {"no_repeat_ngram_size": 2}},
    {"no_repeat_ngram": {"no_repeat_ngram_size": 1, "window_size": 3}},
    {"no_repeat_ngram": {"no_repeat_ngram_size": 3, "window_size": 4}},
    {"suppress_tokens": "first_reply_tokens"},
    {"repetition_penalty": {"repetition_penalty": 1.2}, "no_repeat_ngram": {"no_repeat_ngram_size": 2},
     "suppress_tokens": "first_reply_tokens"},
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for model in MODELS:
        engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=256)
        for prompt in PROMPTS:
            first_reply_tokens = None
            for opt in OPTIONS:
                kwargs = {}
                case = {"model": model, "prompt": prompt, "max_output_tokens": MAX_OUTPUT_TOKENS}
                if "repetition_penalty" in opt:
                    kwargs["repetition_penalty_config"] = litert_lm.RepetitionPenaltyConfig(**opt["repetition_penalty"])
                    case["repetition_penalty"] = opt["repetition_penalty"]
                if "no_repeat_ngram" in opt:
                    kwargs["no_repeat_ngram_config"] = litert_lm.NoRepeatNgramConfig(**opt["no_repeat_ngram"])
                    case["no_repeat_ngram"] = opt["no_repeat_ngram"]
                if "suppress_tokens" in opt:
                    kwargs["suppress_tokens_config"] = litert_lm.SuppressTokensConfig(suppress_tokens=first_reply_tokens)
                    case["suppress_tokens"] = first_reply_tokens
                conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1))
                try:
                    reply = conv.send_message({"role": "user", "content": prompt}, max_output_tokens=MAX_OUTPUT_TOKENS, **kwargs)
                    case["reply"] = "".join(c.get("text", "") for c in reply["content"])
                except Exception as e:  # noqa: BLE001
                    case["error"] = str(e)
                conv.close()
                if not opt:
                    first_reply_tokens = engine.tokenize(case["reply"])[:3]
                cases.append(case)
        engine.close()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
