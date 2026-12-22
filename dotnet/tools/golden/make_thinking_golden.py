"""Records golden data for thinking budgets (the thinking budget constraint): single greedy and seeded turns on
fake_gemma4 with thinking enabled or not and budgets -1 / 0 / 1 / 3, under the model's template (the thought channel is
not opened by the prompt) and under tests/golden/thinking/thought_open.jinja (the prompt opens it, so the budget forces
the channel's end).

Usage: python make_thinking_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODEL = "runtime/testdata/fake_gemma4.litertlm"
TEMPLATES = [None, "dotnet/tests/golden/thinking/thought_open.jinja"]
THINKING = [None, (False, -1), (True, -1), (True, 0), (True, 1), (True, 3)]
SAMPLERS = [{"top_k": 1}, {"top_k": 40, "top_p": 0.9, "temperature": 1.0, "seed": 7}]
MAX_OUTPUT_TOKENS = 12


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    engine = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(), max_num_tokens=160)
    for template in TEMPLATES:
        kwargs = {}
        if template is not None:
            with open(os.path.join(root, template), encoding="utf-8") as f:
                kwargs["chat_template"] = f.read()
        for thinking in THINKING:
            for sampler in SAMPLERS:
                case = {"template": template, "sampler": sampler, "max_output_tokens": MAX_OUTPUT_TOKENS}
                if thinking is not None:
                    case["thinking"] = {"enable_thinking": thinking[0], "thinking_token_budget": thinking[1]}
                conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler), **kwargs)
                try:
                    tc = None if thinking is None else litert_lm.ThinkingConfig(enable_thinking=thinking[0], thinking_token_budget=thinking[1])
                    reply = conv.send_message({"role": "user", "content": "Hello"}, max_output_tokens=MAX_OUTPUT_TOKENS, thinking_config=tc)
                    case["reply"] = reply
                    case["token_count"] = conv.token_count
                except Exception as e:  # noqa: BLE001
                    case["error"] = str(e)
                conv.close()
                cases.append(case)
    engine.close()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
