"""Records Conversation golden data for the C# port of LiteRT-LM from upstream's engine (litert-lm-api).

For each model and conversation, every user turn records the prompt text the message renders to
(render_message_to_string), the reply of a greedy decode, and the number of tokens in the session afterwards (which
checks that channel content, e.g. thinking, is rewound out of the KV cache like upstream does).

Usage: python make_conversation_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODELS = [
    "runtime/testdata/test_lm.litertlm",
    "runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm",
    "runtime/testdata/fake_gemma4.litertlm",
    "runtime/testdata/test_lm_no_model_type.litertlm",
]

CONVERSATIONS = {
    "three_turns": {"turns": ["Hello", "What is 2+2?", "Tell me more."]},
    "system": {"system": "You are a helpful assistant.", "turns": ["Hi there", "Thanks"]},
    "content_list": {"turns": [[{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}], "Again"]},
}
MAX_OUTPUT_TOKENS = 12


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for model in MODELS:
        try:
            engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=256)
        except Exception as e:  # noqa: BLE001
            cases.append({"model": model, "engine_error": str(e)})
            continue
        for name, conv_spec in CONVERSATIONS.items():
            case = {"model": model, "name": name, "max_num_tokens": 256, "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "system": conv_spec.get("system"), "turns": []}
            try:
                conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1),
                                                  system_message=conv_spec.get("system"))
            except Exception as e:  # noqa: BLE001
                case["create_error"] = str(e)
                cases.append(case)
                continue
            for turn in conv_spec["turns"]:
                message = {"role": "user", "content": turn}
                entry = {"message": message}
                try:
                    entry["rendered"] = conv.render_message_to_string(message)
                    entry["reply"] = conv.send_message(message, max_output_tokens=MAX_OUTPUT_TOKENS)
                    entry["token_count"] = conv.token_count
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                case["turns"].append(entry)
                if "error" in entry:
                    break
            conv.close()
            cases.append(case)
        engine.close() if hasattr(engine, "close") else None
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
