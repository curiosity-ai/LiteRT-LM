"""Records golden data for decoding with several output heads: runtime/testdata/magic_test_decode_batch.tflite (a
decode signature with a batch of 11, one entry per output head; prefill with a batch of 1) run by upstream's TFLite
interpreter with XNNPACK (AUTO, what LiteRT-LM's CPU engine runs) and with the builtin kernels
(BUILTIN_WITHOUT_DEFAULT_DELEGATES).

The driver follows LlmLiteRtCompiledModelExecutor with output_heads = 11: the prompt is prefilled except its last token,
which the first decode feeds to every head; the first decode broadcasts the prefill KV cache to every batch entry of the
decode state (BroadcastAndCopyFrom); the decode tokens are either each head's greedy token (Decode) or given per head
(DecodeLogits with inputs); a prefill after the decodes continues from head 0 (SelectAndCopyFrom(decode state, 0)): its
single token stays pending, and the next decode feeds it to every head. Like upstream's executor, that decode writes one
position past the last decoded one: DecodeLogits with input tokens leaves current_step one ahead of the processed
tokens, and the skipped prefill adds its pending token after them (position 8 of the KV cache stays empty). Masks are causal with -0.7 * FLT_MAX for masked
positions; the KV caches are updated in place.

Usage: python make_multi_head_golden.py <magic_test_decode_batch.tflite> <output json>
"""
import json
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

PROMPT = [1, 2, 3, 4, 5]
HEADS = 11
TOPK = 8
GREEDY_STEPS = 6
INPUT_STEPS = 4
AFTER_PREFILL_STEPS = 3
HEAD_INPUTS = list(range(1, HEADS + 1))


def summarize(logits):
    heads = []
    for h in range(HEADS):
        row = logits[h].reshape(-1).astype(np.float32)
        top = np.argsort(-row, kind="stable")[:TOPK]
        heads.append({"top_ids": top.tolist(), "top_logits": [float(row[i]) for i in top],
                      "sum": float(row.astype(np.float64).sum())})
    return heads


def run(model_path, resolver, mode):
    it = Interpreter(model_path=model_path, experimental_op_resolver_type=resolver, num_threads=4)
    pre, dec = it.get_signature_runner("prefill"), it.get_signature_runner("decode")
    pd = pre.get_input_details()
    n = pd["tokens"]["shape"][1]
    ctx = pd["mask"]["shape"][3]
    neg = np.float32(-0.7 * np.finfo(np.float32).max)
    kv = {k: np.zeros(v["shape"], np.float32) for k, v in pd.items() if "cache" in k}

    def prefill(tokens, start):
        t = np.zeros((1, n), np.int32)
        t[0, :len(tokens)] = tokens
        pos = np.zeros((n,), np.int32)
        pos[:len(tokens)] = np.arange(start, start + len(tokens))
        mask = np.full((1, 1, n, ctx), neg, np.float32)
        for s in range(len(tokens)):
            mask[0, 0, s, : start + s + 1] = 0
        out = pre(tokens=t, input_pos=pos, mask=mask, **kv)
        return {k: out[k] for k in kv}

    def decode(state, tokens, step):
        dm = np.full((1, 1, 1, ctx), neg, np.float32)
        dm[0, 0, 0, : step + 1] = 0
        o = dec(tokens=np.array(tokens, np.int32).reshape(HEADS, 1), input_pos=np.array([step], np.int32), mask=dm, **state)
        return {k: o[k] for k in state}, o["logits"].reshape(HEADS, -1)

    m = len(PROMPT) - 1
    kv = prefill(PROMPT[:m], 0)
    # BroadcastAndCopyFrom: the batch axis of the KV caches is axis 1 ([1, batch, ...]).
    state = {k: np.repeat(v, HEADS, axis=1) for k, v in kv.items()}
    steps = []
    tokens, step = [PROMPT[-1]] * HEADS, m
    num_steps = GREEDY_STEPS if mode == "greedy" else INPUT_STEPS
    for i in range(num_steps):
        state, logits = decode(state, tokens, step)
        steps.append(summarize(logits))
        tokens = [int(np.argmax(logits[h])) for h in range(HEADS)] if mode == "greedy" else HEAD_INPUTS
        step += 1
    after = []
    if mode == "inputs":
        # The last decode's tokens were given as inputs and consumed: a one-token prefill continues from head 0 and
        # leaves its token pending, which the next decode feeds to every head.
        kv = {k: v[:, :1] for k, v in state.items()}
        state = {k: np.repeat(v, HEADS, axis=1) for k, v in kv.items()}
        tokens = [PROMPT[0]] * HEADS
        step += 1
        for i in range(AFTER_PREFILL_STEPS):
            state, logits = decode(state, tokens, step)
            after.append(summarize(logits))
            tokens = [int(np.argmax(logits[h])) for h in range(HEADS)]
            step += 1
    return {"steps": steps, "after_prefill": after}


def main():
    model_path, out = sys.argv[1], sys.argv[2]
    result = {"model": model_path.split("/")[-1], "prompt": PROMPT, "heads": HEADS, "head_inputs": HEAD_INPUTS, "cases": {}}
    for mode in ["greedy", "inputs"]:
        result["cases"][mode] = {"xnnpack": run(model_path, OpResolverType.AUTO, mode),
                                 "builtin": run(model_path, OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, mode)}
    with open(out, "w") as f:
        json.dump(result, f, indent=0)


if __name__ == "__main__":
    main()
