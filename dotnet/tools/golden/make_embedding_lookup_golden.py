"""Records golden data for EmbeddingLookupText: test_embedding.litertlm's tf_lite_embedder section run with the TFLite
interpreter of ai-edge-litert (builtin kernels) for a few tokens. (Upstream's engine in litert-lm-api fails to invoke
this embedder through YNNPack, so the interpreter is the reference.)

Usage: python make_embedding_lookup_golden.py <repo root> <output json>
"""
import json
import os
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

MODEL = "runtime/testdata/test_embedding.litertlm"
SECTION = (376832, 582772)  # tf_lite_embedder, as listed by tools/litertlm_peek
TOKENS = [0, 1, 2, 17, 50, 98, 99]  # the embedder holds 100 tokens


def main():
    root, out = sys.argv[1], sys.argv[2]
    data = open(os.path.join(root, MODEL), "rb").read()[slice(*SECTION)]
    it = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    cases = []
    for t in TOKENS:
        it.set_tensor(inp["index"], np.full(inp["shape"], t, dtype=inp["dtype"]))
        it.invoke()
        y = it.get_tensor(outp["index"])
        cases.append({"token": t, "output_shape": list(y.shape), "embedding": y.ravel().tolist()})
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "input_shape": [int(d) for d in inp["shape"]], "cases": cases}, f)
        f.write("\n")
    print(len(cases), "cases", inp["shape"], outp["shape"])


if __name__ == "__main__":
    main()
