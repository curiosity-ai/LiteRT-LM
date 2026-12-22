"""Records executor golden data: greedy decoding of the prefill/decode TFLite section of a .litertlm file run by
upstream's TFLite interpreter with the builtin kernels (BUILTIN_WITHOUT_DEFAULT_DELEGATES, the kernels the C# LiteRT
port follows) and with XNNPACK (AUTO, what LiteRT-LM's CPU engine runs).

The driver follows LlmLiteRtCompiledModelExecutor: the prompt is prefilled except its last token, which the first
decode step feeds; masks are causal with -0.7 * FLT_MAX for masked positions; the KV caches are updated in place.

Usage: python make_executor_golden.py <file.litertlm> <section begin> <section end> <output json>
"""
import json
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

PROMPTS = [[2, 9259], [2, 9259, 1902, 236764, 672, 563, 496, 1594, 236761], [2, 818, 5279, 529, 7001, 563],
           [2, 2063, 10779, 78113, 236769, 236749, 1473], [2, 94951, 236945, 95830]]
STEPS = 12
TOPK = 20


def run(model_path, resolver, prompt):
    it = Interpreter(model_path=model_path, experimental_op_resolver_type=resolver, num_threads=1)
    pre, dec = it.get_signature_runner("prefill"), it.get_signature_runner("decode")
    pd = pre.get_input_details()
    n = pd["tokens"]["shape"][1]
    ctx = pd["mask"]["shape"][3]
    neg = np.float32(-0.7 * np.finfo(np.float32).max)
    kv = {k: np.zeros(v["shape"], np.float32) for k, v in pd.items() if "cache" in k}
    m = len(prompt) - 1
    tokens = np.zeros((1, n), np.int32)
    tokens[0, :m] = prompt[:m]
    pos = np.zeros((n,), np.int32)
    pos[:m] = np.arange(m)
    mask = np.full((1, 1, n, ctx), neg, np.float32)
    for s in range(m):
        mask[0, 0, s, : s + 1] = 0
    out = pre(tokens=tokens, input_pos=pos, mask=mask, **kv)
    kv = {k: out[k] for k in kv}
    steps = []
    token, step = prompt[-1], m
    for _ in range(STEPS):
        dm = np.full((1, 1, 1, ctx), neg, np.float32)
        dm[0, 0, 0, : step + 1] = 0
        o = dec(tokens=np.array([[token]], np.int32), input_pos=np.array([step], np.int32), mask=dm, **kv)
        kv = {k: o[k] for k in kv}
        logits = o["logits"].reshape(-1).astype(np.float32)
        top = np.argsort(-logits, kind="stable")[:TOPK]
        steps.append({"top_ids": top.tolist(), "top_logits": [float(logits[i]) for i in top],
                      "sum": float(logits.astype(np.float64).sum())})
        token = int(np.argmax(logits))
        step += 1
    return steps


def main():
    path, begin, end, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with open(path, "rb") as f:
        f.seek(begin)
        data = f.read(end - begin)
    model_path = out + ".tflite.tmp"
    with open(model_path, "wb") as f:
        f.write(data)
    cases = []
    for prompt in PROMPTS:
        cases.append({"prompt": prompt,
                      "builtin": run(model_path, OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, prompt),
                      "xnnpack": run(model_path, OpResolverType.AUTO, prompt)})
    import os
    os.remove(model_path)
    with open(out, "w") as f:
        json.dump({"model": path.split("/")[-1], "steps": STEPS, "cases": cases}, f, indent=0)
    print(f"{len(cases)} prompts")


if __name__ == "__main__":
    main()
