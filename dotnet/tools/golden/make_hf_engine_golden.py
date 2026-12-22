"""Records tests/golden/session/deepseek_hf_tokenizer.json: litert-lm-api 0.21.0 on test_lm_deepseek_metadata_tokenizer.litertlm
(a HuggingFace tokenizer section): tokenization and 16-token greedy decodes without the prompt template.

Usage: python make_hf_engine_golden.py <litert-lm root> <output json>
"""
import json, sys, litert_lm
m = sys.argv[1] + "/runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm"
eng = litert_lm.Engine(m, backend=litert_lm.Backend.CPU(), max_num_tokens=160)
cases = []
for p in ["Hello world", "The capital of France is", "def fibonacci(n):"]:
    s = eng.create_session(apply_prompt_template=False, sampler_config=litert_lm.SamplerConfig(top_k=1), max_output_tokens=16)
    s.run_prefill([p]); r = s.run_decode()
    cases.append({"prompt": p, "tokens": list(eng.tokenize(p)), "text": r.texts[0]})
    s.close()
json.dump({"cases": cases}, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
print(len(cases), "cases")
