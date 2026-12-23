"""Records session golden data for the C# port of LiteRT-LM from upstream's engine (litert-lm-api).

For each prompt, a session without the prompt template prefills the text and decodes with several sampler
configurations; the decoded text, the scores, and text-scoring results are stored as JSON.

Usage: python make_session_golden.py <repo root> <output json> [<model> <max_num_tokens>]
  (default model runtime/testdata/fake_gemma4.litertlm, 160 tokens; tests/golden/session/test_lm_dynamic.json is
  runtime/testdata/test_lm_dynamic.litertlm, 128 tokens: the dynamic-shape executor)
"""
import json
import os
import sys

import litert_lm

PROMPTS = [
    "Hello",
    "Hello world, this is a test.",
    "The capital of France is",
    "def fibonacci(n):",
    "日本語のテキスト",
    # The prompt of tests/golden/thinking/thought_open.jinja with thinking enabled (thinking.json's sampled cases).
    "<|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n",
]

SAMPLERS = [
    {"name": "greedy", "top_k": 1},
    {"name": "top_k_40_seed_7", "top_k": 40, "temperature": 1.0, "seed": 7},
    {"name": "top_p_0.9_seed_42", "top_k": 64, "top_p": 0.9, "temperature": 0.8, "seed": 42},
    {"name": "top_k_40_top_p_0.9_seed_7", "top_k": 40, "top_p": 0.9, "temperature": 1.0, "seed": 7},
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "runtime/testdata/fake_gemma4.litertlm"
    max_num_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 160
    engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=max_num_tokens)
    cases = []
    for prompt in PROMPTS:
        for s in SAMPLERS:
            cfg = litert_lm.SamplerConfig(top_k=s.get("top_k"), top_p=s.get("top_p"), temperature=s.get("temperature"), seed=s.get("seed"))
            session = engine.create_session(apply_prompt_template=False, sampler_config=cfg, max_output_tokens=24)
            session.run_prefill([prompt])
            try:
                r = session.run_decode()
                cases.append({"prompt": prompt, "sampler": s, "max_output_tokens": 24, "texts": list(r.texts),
                              "scores": list(r.scores) if r.scores else []})
            except litert_lm.LiteRtLmError as e:
                # test_lm_dynamic's logits cover more ids than its tokenizer: the error names the decoded token.
                cases.append({"prompt": prompt, "sampler": s, "max_output_tokens": 24, "error": str(e)})
            session.close()
        # Several targets are only allowed when each is a single token.
        for targets in [[" the answer is 42"], ["!", "?", " the"]]:
            session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1))
            session.run_prefill([prompt])
            try:
                sc = session.run_text_scoring(targets, store_token_lengths=True)
                cases.append({"prompt": prompt, "scoring": targets, "texts": list(sc.texts), "scores": list(sc.scores),
                              "token_lengths": list(sc.token_lengths) if sc.token_lengths else [],
                              "token_scores": [list(t) for t in sc.token_scores] if sc.token_scores else []})
            except litert_lm.LiteRtLmError as e:
                cases.append({"prompt": prompt, "scoring": targets, "error": str(e)})
            session.close()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": model, "max_num_tokens": max_num_tokens, "bos_token_id": engine.bos_token_id,
                   "eos_token_ids": engine.eos_token_ids, "cases": cases}, f, ensure_ascii=False, indent=1)
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
