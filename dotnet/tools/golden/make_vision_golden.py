"""Records golden data for the vision executor: the dummy vision models' encoder (and adapter) run with the TFLite
interpreter of ai-edge-litert (builtin kernels, no default delegates) on fixed and random patch inputs.

Usage: python make_vision_golden.py <repo root> <output json>
"""
import json
import os
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

MODELS = ["runtime/testdata/dummy_vision_with_adapter.litertlm", "runtime/testdata/dummy_vision_without_adapter.litertlm"]


def run(model_bytes, x):
    it = Interpreter(model_content=model_bytes, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    root, out = sys.argv[1], sys.argv[2]
    # Section offsets as listed by tools/litertlm_peek (the encoder is section 0, the adapter section 1).
    layout = {
        MODELS[0]: {"encoder": (16384, 18424), "adapter": (32768, 34780)},
        MODELS[1]: {"encoder": (16384, 18424)},
    }
    rng = np.random.default_rng(0)
    inputs = [np.ones((1, 10, 8), np.float32), np.full((1, 10, 8), 2.0, np.float32),
              rng.standard_normal((1, 10, 8)).astype(np.float32)]
    cases = []
    for model in MODELS:
        data = open(os.path.join(root, model), "rb").read()
        enc = data[slice(*layout[model]["encoder"])]
        ada = data[slice(*layout[model]["adapter"])] if "adapter" in layout[model] else None
        for x in inputs:
            y = run(enc, x)
            if ada is not None:
                y = run(ada, y)
            cases.append({"model": model, "input": x.ravel().tolist(), "output_shape": list(y.shape), "output": y.ravel().tolist()})
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
