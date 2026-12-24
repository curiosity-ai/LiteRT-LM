"""Records greedy decodes of runtime/testdata/test_lm_tflite_weights.litertlm (external weights in TFLiteWeights
sections, with an MTP drafter) from upstream's engine (litert-lm-api) with speculative decoding off and on, for
TfLiteWeightsSessionGoldenTests (the file-backed counterpart of engine_advanced_impl_test's
CreateEngine_StreamedModelLoading_ExternalWeightsMtpOnCpuMatchesFile: 16 tokens, prompt "Hello world!", no template).

Usage: python -I make_external_weights_speculative_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODEL = "runtime/testdata/test_lm_tflite_weights.litertlm"
PROMPT = "Hello world!"
MAX_NUM_TOKENS = 16


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for name, mode in [("OFF", litert_lm.SpeculativeDecodingMode.OFF), ("ON", litert_lm.SpeculativeDecodingMode.ON)]:
        engine = litert_lm.Engine(os.path.join(root, MODEL), backend=litert_lm.Backend.CPU(), max_num_tokens=MAX_NUM_TOKENS,
                                  cache_dir=":nocache",
                                  speculative_decoding_config=litert_lm.SpeculativeDecodingConfig(mode=mode))
        session = engine.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1))
        session.run_prefill([PROMPT])
        cases.append({"mode": name, "texts": list(session.run_decode().texts)})
        session.close()
        del engine
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "prompt": PROMPT, "max_num_tokens": MAX_NUM_TOKENS, "cases": cases}, f, ensure_ascii=False, indent=1)
    print(cases)


if __name__ == "__main__":
    main()
