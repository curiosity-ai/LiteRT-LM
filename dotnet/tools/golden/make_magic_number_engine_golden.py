"""Records upstream's engine (litert-lm-api) on a .litertlm whose prefill-decode model has magic numbers.

The model is runtime/testdata/magic_test_both.tflite (context length 8209, prefill length 4099) with
runtime/components/testdata/gemma3_sentencepiece.model (its ids cover the model's 16000 logits) and an LlmMetadata
without max_num_tokens; the engine runs with max_num_tokens 1280, so CreateEnvironment's magic number configs are
8209 -> 1280 and 4099 -> 1280 (the default target 4096, cut to the context). The C# test builds the same file with the
port's builder (MagicNumberEngineGoldenTests). Greedy decode texts and scores per prompt go to the JSON.

Usage: python -I make_magic_number_engine_golden.py <repo root> <output json>   (needs flatc and litert-lm-api)
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_multimodal_test_model import prepare_builder  # noqa: E402

import litert_lm  # noqa: E402

PROMPTS = ["Hello", "The capital of France is", "def fibonacci(n):"]
METADATA = """start_token { token_ids { ids: 2 } }
stop_tokens { token_ids { ids: 1 } }
llm_model_type { generic_model {} }
"""
MAX_NUM_TOKENS = 1280
MAX_OUTPUT_TOKENS = 8


def main():
    root, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    work = tempfile.mkdtemp(prefix="magic_engine_")
    try:
        meta = os.path.join(work, "llm_metadata.textproto")
        with open(meta, "w", encoding="utf-8") as f:
            f.write(METADATA)
        prepare_builder(root, work)
        from litert_lm_builder import litertlm_builder

        b = litertlm_builder.LitertLmFileBuilder()
        b.add_system_metadata(litertlm_builder.Metadata(key="Authors", value="LiteRT-LM C# port test model",
                                                        dtype=litertlm_builder.DType.STRING))
        b.add_llm_metadata(meta)
        b.add_sentencepiece_tokenizer(os.path.join(root, "runtime", "components", "testdata", "gemma3_sentencepiece.model"))
        b.add_tflite_model(os.path.join(root, "runtime", "testdata", "magic_test_both.tflite"), "prefill_decode")
        model = os.path.join(work, "magic_test_both.litertlm")
        with open(model, "wb") as f:
            b.build(f, weights_in_model_graph=True)

        engine = litert_lm.Engine(model, backend=litert_lm.Backend.CPU(), max_num_tokens=MAX_NUM_TOKENS)
        cases = []
        for prompt in PROMPTS:
            session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1),
                                            max_output_tokens=MAX_OUTPUT_TOKENS)
            session.run_prefill([prompt])
            r = session.run_decode()
            cases.append({"prompt": prompt, "texts": list(r.texts), "scores": list(r.scores) if r.scores else []})
            session.close()
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"metadata": METADATA, "max_num_tokens": MAX_NUM_TOKENS, "max_output_tokens": MAX_OUTPUT_TOKENS,
                       "cases": cases}, f, ensure_ascii=False, indent=1)
        print(f"{len(cases)} cases")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
