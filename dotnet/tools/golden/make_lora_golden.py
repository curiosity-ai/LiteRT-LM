"""Records LoRA golden data for the C# port of LiteRT-LM from upstream's engine (litert-lm-api).

test_lm_lora.litertlm's model has LoRA inputs; the sessions apply runtime/testdata's rank-32 LoRAs (all ones, all twos,
or none) through the session config's LoRA path (litert_lm_session_config_set_lora_path, a scoped LoRA file). Recorded:
greedy and seeded decodes and text scoring per LoRA; sessions with different LoRAs that take turns on the engine (the
executor switches the LoRA with the session's context); and a clone of a LoRA session.
Not recorded: a LoRA whose tensor names match none of the model's LoRA inputs. runtime/components/lora.cc fails it
(InvalidArgument, "None of the N LoRA inputs ..."; ported with lora_test.cc), but the wheel applies
test_gpu_lora_rank32_f16_all_ones.tflite ("transformer.layer_<i>.attn.q.w_prime_left") to test_lm_lora.litertlm like
test_lora_rank32_f16_all_ones.tflite ("query_w_prime_left_<i>"): its LoRA code is not the open-source one.

Usage: python make_lora_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODEL = "runtime/testdata/test_lm_lora.litertlm"
MAX_NUM_TOKENS = 32
LORAS = [None, "runtime/testdata/test_lora_rank32_f16_all_ones.tflite", "runtime/testdata/test_lora_rank32_f16_all_twos.tflite"]
PROMPTS = ["Hello", "Hi", "def f"]
SAMPLERS = [{"top_k": 1}, {"top_k": 40, "temperature": 1.0, "seed": 7}]
MAX_OUTPUT_TOKENS = 8
# Turns of sessions with different LoRAs on one engine: (session, LoRA index, "prefill" text | "decode").
# (A session prefills and decodes once: the model's prefill signature fills most of its context.)
INTERLEAVED = [(0, 1, "Hello"), (1, 2, "Hello"), (2, 0, "Hello"), (0, 1, "decode"), (1, 2, "decode"), (2, 0, "decode"),
               (3, 1, "Hi"), (4, 2, "Hi"), (4, 2, "decode"), (3, 1, "decode")]
INTERLEAVED_MAX_OUTPUT_TOKENS = 3


def lora_config(root, lora):
    return litert_lm.LoraConfig(lora_path=os.path.join(root, lora)) if lora else None


def main():
    root, out = sys.argv[1], sys.argv[2]
    engine = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(), max_num_tokens=MAX_NUM_TOKENS)
    cases = []
    for lora in LORAS:
        for prompt in PROMPTS:
            for sampler in SAMPLERS:
                session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(**sampler),
                                                max_output_tokens=MAX_OUTPUT_TOKENS, lora_config=lora_config(root, lora))
                session.run_prefill([prompt])
                r = session.run_decode()
                cases.append({"lora": lora, "prompt": prompt, "sampler": sampler, "max_output_tokens": MAX_OUTPUT_TOKENS,
                              "texts": list(r.texts)})
                session.close()
            session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1),
                                            lora_config=lora_config(root, lora))
            session.run_prefill([prompt])
            sc = session.run_text_scoring([" the"], store_token_lengths=True)
            cases.append({"lora": lora, "prompt": prompt, "scoring": [" the"], "scores": list(sc.scores),
                          "token_lengths": list(sc.token_lengths) if sc.token_lengths else []})
            session.close()

    # Sessions with different LoRAs taking turns.
    sessions = {}
    turns = []
    for who, lora_index, action in INTERLEAVED:
        if who not in sessions:
            sessions[who] = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1),
                                                  max_output_tokens=INTERLEAVED_MAX_OUTPUT_TOKENS,
                                                  lora_config=lora_config(root, LORAS[lora_index]))
        if action == "decode":
            turns.append({"session": who, "lora": LORAS[lora_index], "decode": list(sessions[who].run_decode().texts)})
        else:
            sessions[who].run_prefill([action])
            turns.append({"session": who, "lora": LORAS[lora_index], "prefill": action})
    for s in sessions.values():
        s.close()
    cases.append({"interleaved": turns, "max_output_tokens": INTERLEAVED_MAX_OUTPUT_TOKENS})

    # A clone of a LoRA session continues with the LoRA.
    session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1), max_output_tokens=4,
                                    lora_config=lora_config(root, LORAS[2]))
    session.run_prefill(["Hello"])
    clone = session.clone()
    cases.append({"clone": {"lora": LORAS[2], "prompt": "Hello", "clone": list(clone.run_decode().texts),
                            "original": list(session.run_decode().texts)}, "max_output_tokens": 4})
    clone.close()
    session.close()

    engine.close()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "max_num_tokens": MAX_NUM_TOKENS, "cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
