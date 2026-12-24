#!/usr/bin/env python3
"""Records upstream LiteRT's compiled models of runtime/testdata/magic_test_*.tflite with the magic number configs that
MagicNumberConfigsHelper gives (the LiteRT environment options that CreateEnvironment passes on).

The ai-edge-litert wheel's Python API has no magic number options, so this drives its C API (libLiteRt.so) with
ctypes, like the LiteRT port's tools/golden/make_magic_number_golden.py: an environment with LiteRtMagicNumberConfigs,
a CPU CompiledModel (XNNPACK), the signature shapes after the replacement and the outputs of "decode" (empty KV
caches, a mask that attends to position 0): each head's top-20 logits and the new entries of the KV caches at
position 0.

  python3 make_magic_number_golden.py <litert-lm repo> <out dir>   # writes <out dir>/magic_numbers/*.json
"""
import ctypes
import json
import os
import sys

import numpy as np

import ai_edge_litert

LIB = ctypes.CDLL(os.path.join(os.path.dirname(ai_edge_litert.__file__), "libLiteRt.so"))
MAX_RANK = 8
DTYPES = {1: np.float32, 2: np.int32, 4: np.int64}


class Layout(ctypes.Structure):
  _fields_ = [("bits", ctypes.c_uint), ("dimensions", ctypes.c_int32 * MAX_RANK),
              ("strides", ctypes.c_uint32 * MAX_RANK)]


class RankedTensorType(ctypes.Structure):
  _fields_ = [("element_type", ctypes.c_int), ("layout", Layout)]


class Any(ctypes.Structure):
  _fields_ = [("type", ctypes.c_int), ("ptr_value", ctypes.c_void_p)]


class EnvOption(ctypes.Structure):
  _fields_ = [("tag", ctypes.c_int), ("value", Any)]


class MagicNumberConfig(ctypes.Structure):
  _fields_ = [("magic_number", ctypes.c_int64), ("target_number", ctypes.c_int64),
              ("signature_prefix", ctypes.c_char_p)]


def check(status, what):
  if status != 0:
    raise RuntimeError(f"{what} failed: {status}")


def aligned(nbytes):
  raw = np.zeros(nbytes + 128, np.uint8)
  offset = (-raw.ctypes.data) % 64
  return raw[offset:offset + max(nbytes, 1)]


def tensors(signature, outputs):
  count = ctypes.c_size_t()
  check((LIB.LiteRtGetNumSignatureOutputs if outputs else LIB.LiteRtGetNumSignatureInputs)(signature, ctypes.byref(count)), "num")
  result = []
  for i in range(count.value):
    name, tensor, t = ctypes.c_char_p(), ctypes.c_void_p(), RankedTensorType()
    check((LIB.LiteRtGetSignatureOutputName if outputs else LIB.LiteRtGetSignatureInputName)(signature, ctypes.c_size_t(i), ctypes.byref(name)), "name")
    check((LIB.LiteRtGetSignatureOutputTensorByIndex if outputs else LIB.LiteRtGetSignatureInputTensorByIndex)(signature, ctypes.c_size_t(i), ctypes.byref(tensor)), "tensor")
    check(LIB.LiteRtGetRankedTensorType(tensor, ctypes.byref(t)), "type")
    result.append((name.value.decode(), t, [t.layout.dimensions[d] for d in range(t.layout.bits & 0x7F)]))
  return result


def host_buffer(ttype, storage):
  buf = ctypes.c_void_p()
  check(LIB.LiteRtCreateTensorBufferFromHostMemory(ctypes.byref(ttype), ctypes.c_void_p(storage.ctypes.data),
                                                   ctypes.c_size_t(storage.nbytes), None, ctypes.byref(buf)), "buffer")
  return buf


def record(model_path, configs, out_path):
  class Configs(ctypes.Structure):
    _fields_ = [("num_configs", ctypes.c_int64), ("configs", MagicNumberConfig * len(configs))]
  c = Configs(len(configs))
  for i, (magic, target, prefix) in enumerate(configs):
    c.configs[i] = MagicNumberConfig(magic, target, prefix.encode() if prefix else None)
  option = EnvOption(16, Any(9, ctypes.addressof(c)))  # kLiteRtEnvOptionTagMagicNumberConfigs, kLiteRtAnyTypeVoidPtr
  env = ctypes.c_void_p()
  check(LIB.LiteRtCreateEnvironment(1, ctypes.byref(option), ctypes.byref(env)), "environment")
  # The wheel maps model files read-only; the in-place replacement needs writable memory.
  data = open(model_path, "rb").read()
  model_bytes = aligned(len(data))
  model_bytes[:] = np.frombuffer(data, np.uint8)
  model, options, compiled = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
  check(LIB.LiteRtCreateModelFromBuffer(env, ctypes.c_void_p(model_bytes.ctypes.data), ctypes.c_size_t(len(data)), ctypes.byref(model)), "model")
  check(LIB.LiteRtCreateOptions(ctypes.byref(options)), "options")
  check(LIB.LiteRtSetOptionsHardwareAccelerators(options, 1), "accelerators")  # CPU
  check(LIB.LiteRtCreateCompiledModel(env, model, options, ctypes.byref(compiled)), "compiled model")
  rng = np.random.default_rng(0)
  arrays = {}
  n = ctypes.c_size_t()
  check(LIB.LiteRtGetNumModelSignatures(model, ctypes.byref(n)), "signatures")
  for s in range(n.value):
    signature, key = ctypes.c_void_p(), ctypes.c_char_p()
    check(LIB.LiteRtGetModelSignature(model, ctypes.c_size_t(s), ctypes.byref(signature)), "signature")
    check(LIB.LiteRtGetSignatureKey(signature, ctypes.byref(key)), "key")
    key = key.value.decode()
    ins, outs = tensors(signature, False), tensors(signature, True)
    for name, _, shape in ins:
      arrays[f"shape_{key}_in_{name}"] = np.array(shape, np.int32)
    for name, _, shape in outs:
      arrays[f"shape_{key}_out_{name}"] = np.array(shape, np.int32)
    if key != "decode":
      continue
    in_buffers, out_buffers, kept = [], [], []
    for name, ttype, shape in ins:
      dtype = DTYPES[ttype.element_type]
      if name == "tokens":
        value = rng.integers(0, 16000, size=shape).astype(dtype)
      elif name == "input_pos":
        value = np.full(shape, 0, dtype)
      elif name == "mask":
        value = np.full(shape, -1e9, np.float32)
        value[..., 0] = 0
      else:
        value = np.zeros(shape, dtype)
      storage = aligned(value.nbytes)
      storage[:] = value.view(np.uint8).reshape(-1)
      arrays[f"input_{key}_{name}"] = value
      in_buffers.append(host_buffer(ttype, storage))
      kept.append(storage)
    results = []
    for name, ttype, shape in outs:
      dtype = DTYPES[ttype.element_type]
      storage = aligned(int(np.prod(shape)) * np.dtype(dtype).itemsize)
      out_buffers.append(host_buffer(ttype, storage))
      results.append((name, dtype, shape, storage))
    check(LIB.LiteRtRunCompiledModel(compiled, ctypes.c_size_t(s), ctypes.c_size_t(len(in_buffers)),
                                     (ctypes.c_void_p * len(in_buffers))(*in_buffers), ctypes.c_size_t(len(out_buffers)),
                                     (ctypes.c_void_p * len(out_buffers))(*out_buffers)), "run")
    for name, dtype, shape, storage in results:
      arrays[f"output_{key}_{name}"] = storage.view(dtype)[:int(np.prod(shape))].reshape(shape).copy()
  golden = {"configs": [[m, t, p] for m, t, p in configs],
            "shapes": {k[len("shape_"):]: v.tolist() for k, v in arrays.items() if k.startswith("shape_")},
            "tokens": arrays["input_decode_tokens"].reshape(-1).tolist()}
  logits = arrays["output_decode_logits"].reshape(-1, arrays["output_decode_logits"].shape[-1])
  golden["top_logits"] = [[[int(i), float(row[i])] for i in np.argsort(-row, kind="stable")[:20]] for row in logits]
  # kv_cache_k: [1, heads, context, dim]; kv_cache_v: [1, heads, dim, context].
  golden["kv_cache_k_0"] = arrays["output_decode_kv_cache_k_0"][0, :, 0, :].tolist()
  golden["kv_cache_v_0"] = arrays["output_decode_kv_cache_v_0"][0, :, :, 0].tolist()
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  with open(out_path, "w") as f:
    json.dump(golden, f, indent=1)
  del c, model_bytes
  print(out_path)


def main():
  repo, out = sys.argv[1], sys.argv[2]
  testdata = os.path.join(repo, "runtime", "testdata")
  # MagicNumberConfigsHelper for max_num_tokens 1280, prefill batch sizes {1024} (Both_ExplictSettings) and, for
  # magic_test_decode_batch, 3 output candidates (DecodeBatch_ExplictSettings).
  record(os.path.join(testdata, "magic_test_both.tflite"), [(8209, 1280, None), (4099, 1024, "prefill")],
         os.path.join(out, "magic_numbers", "magic_test_both_1280.json"))
  record(os.path.join(testdata, "magic_test_decode_batch.tflite"),
         [(8209, 1280, None), (11, 3, "decode"), (4099, 1024, "prefill")],
         os.path.join(out, "magic_numbers", "magic_test_decode_batch_1280.json"))


if __name__ == "__main__":
  main()
