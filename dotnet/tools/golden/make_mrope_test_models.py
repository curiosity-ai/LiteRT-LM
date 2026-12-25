"""Writes the models that runtime/executor/llm_litert_compiled_model_executor_mrope_test.cc builds in code:

  fake_mrope_lm.tflite                 BuildFakeMropeLmBuffer(): prefill_4 / decode signatures; embeddings [1, T, 1],
                                       input_pos [T], mrope_pos [3, T] i32, kv_cache_{k,v}_0 [1, 1, 32, 1]; ADD ops only
                                       (kv_out = kv + kv; decode: logits [1, 1, 4] = embeddings + embeddings)
  fake_dynamic_mrope_lm.tflite         BuildFakeDynamicMropeLmBuffer(): prefill / decode signatures with dynamic shapes
                                       (shape_signature -1): tokens [1, T], input_pos [T], mrope_pos [3, T] i32, mask
                                       [1, 1, T, -1], kv_cache_{k,v}_0 [1, 1, -1, 1]; every input feeds an ADD (decode:
                                       logits [1, 1, 4] = zero constant + itself). Like upstream's, its tensors have no
                                       has_rank, so LiteRT's model types are the static shapes (AsDynamicShape)
  fake_dynamic_mrope_lm_ranked.tflite  the same with has_rank: the model types have -1 for the dynamic dimensions, so the
                                       dynamic executor resizes the inputs and grows the KV cache (port-only test)
  windowed_cast_embedder_1.tflite      BuildWindowedCastEmbedderModelBuffer(1): CAST tokens [1, 1, 1] -> embeddings

Usage: python -I make_mrope_test_models.py <output dir>   (needs ai-edge-litert for the schema module)
"""
import os
import sys

import flatbuffers
from ai_edge_litert import schema_py_generated as s

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_windowed_cast_embedder_models import build as build_cast_embedder  # noqa: E402

PREFILL_LENGTH = 4
CONTEXT_SIZE = 32
VOCAB_SIZE = 4


def build_fake_mrope_lm():
    model = s.ModelT()
    model.version = 3
    opcode = s.OperatorCodeT()
    opcode.deprecatedBuiltinCode = s.BuiltinOperator.ADD
    opcode.builtinCode = s.BuiltinOperator.ADD
    opcode.version = 1
    model.operatorCodes = [opcode]
    model.buffers = [s.BufferT()]
    model.subgraphs = []
    model.signatureDefs = []
    names = ["embeddings", "input_pos", "mrope_pos", "kv_cache_k_0", "kv_cache_v_0"]
    for i, (sig_name, seq) in enumerate([(f"prefill_{PREFILL_LENGTH}", PREFILL_LENGTH), ("decode", 1)]):
        is_decode = sig_name == "decode"

        def tensor(dims, ttype, name):
            t = s.TensorT()
            t.shape = list(dims)
            t.type = ttype
            t.buffer = 0
            t.name = name
            return t

        kv = [1, 1, CONTEXT_SIZE, 1]
        sg = s.SubGraphT()
        sg.tensors = [tensor([1, seq, 1], s.TensorType.FLOAT32, "embeddings"),
                      tensor([seq], s.TensorType.INT32, "input_pos"),
                      tensor([3, seq], s.TensorType.INT32, "mrope_pos"),
                      tensor(kv, s.TensorType.FLOAT32, "kv_cache_k_0"),
                      tensor(kv, s.TensorType.FLOAT32, "kv_cache_v_0"),
                      tensor(kv, s.TensorType.FLOAT32, "kv_cache_k_0_out"),
                      tensor(kv, s.TensorType.FLOAT32, "kv_cache_v_0_out")]

        def add(lhs, rhs, out):
            op = s.OperatorT()
            op.opcodeIndex = 0
            op.inputs = [lhs, rhs]
            op.outputs = [out]
            op.builtinOptionsType = s.BuiltinOptions.AddOptions
            op.builtinOptions = s.AddOptionsT()
            return op

        sg.operators = [add(3, 3, 5), add(4, 4, 6)]
        outputs = [5, 6]
        out_maps = [("kv_cache_k_0", 5), ("kv_cache_v_0", 6)]
        if is_decode:
            sg.tensors.append(tensor([1, 1, VOCAB_SIZE], s.TensorType.FLOAT32, "logits"))
            sg.operators.append(add(0, 0, 7))
            outputs.append(7)
            out_maps.append(("logits", 7))
        sg.inputs = [0, 1, 2, 3, 4]
        sg.outputs = outputs
        sg.name = sig_name
        model.subgraphs.append(sg)

        def tmap(name, index):
            m = s.TensorMapT()
            m.name = name
            m.tensorIndex = index
            return m

        sig = s.SignatureDefT()
        sig.inputs = [tmap(names[k], k) for k in range(5)]
        sig.outputs = [tmap(n, k) for n, k in out_maps]
        sig.signatureKey = sig_name
        sig.subgraphIndex = i
        model.signatureDefs.append(sig)
    model.description = "fake_mrope_lm"
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def build_fake_dynamic_mrope_lm(has_rank=False):
    model = s.ModelT()
    model.version = 3
    opcode = s.OperatorCodeT()
    opcode.deprecatedBuiltinCode = s.BuiltinOperator.ADD
    opcode.builtinCode = s.BuiltinOperator.ADD
    opcode.version = 1
    model.operatorCodes = [opcode]
    zero_logits = s.BufferT()
    zero_logits.data = [0] * (VOCAB_SIZE * 4)
    model.buffers = [s.BufferT(), zero_logits]
    model.subgraphs = []
    model.signatureDefs = []
    names = ["tokens", "input_pos", "mrope_pos", "mask", "kv_cache_k_0", "kv_cache_v_0"]
    # Tensor indices of BuildFakeDynamicMropeLmBuffer().
    K_CACHE, V_CACHE, K_OUT, V_OUT, LOGITS_CONST, LOGITS = 4, 5, 6, 7, 12, 13
    for i, sig_name in enumerate(["prefill", "decode"]):
        is_decode = sig_name == "decode"
        seq_sig = 1 if is_decode else -1
        init_seq = 1 if is_decode else CONTEXT_SIZE

        def tensor(dims, sig_dims, ttype, name, buffer=0):
            t = s.TensorT()
            t.shape = list(dims)
            t.shapeSignature = list(sig_dims)
            t.hasRank = has_rank
            t.type = ttype
            t.buffer = buffer
            t.name = name
            return t

        i32, f32 = s.TensorType.INT32, s.TensorType.FLOAT32
        kv, kv_sig = [1, 1, CONTEXT_SIZE, 1], [1, 1, -1, 1]
        sg = s.SubGraphT()
        sg.tensors = [tensor([1, init_seq], [1, seq_sig], i32, "tokens"),
                      tensor([init_seq], [seq_sig], i32, "input_pos"),
                      tensor([3, init_seq], [3, seq_sig], i32, "mrope_pos"),
                      tensor([1, 1, init_seq, CONTEXT_SIZE], [1, 1, seq_sig, -1], f32, "mask"),
                      tensor(kv, kv_sig, f32, "kv_cache_k_0"),
                      tensor(kv, kv_sig, f32, "kv_cache_v_0"),
                      tensor(kv, kv_sig, f32, "kv_cache_k_0_out"),
                      tensor(kv, kv_sig, f32, "kv_cache_v_0_out"),
                      # Every dynamic input feeds an op, so that AllocateTensors() updates its size after a resize.
                      tensor([1, init_seq], [1, seq_sig], i32, "tokens_tmp"),
                      tensor([init_seq], [seq_sig], i32, "input_pos_tmp"),
                      tensor([3, init_seq], [3, seq_sig], i32, "mrope_pos_tmp"),
                      tensor([1, 1, init_seq, CONTEXT_SIZE], [1, 1, seq_sig, -1], f32, "mask_tmp")]

        def add(lhs, rhs, out):
            op = s.OperatorT()
            op.opcodeIndex = 0
            op.inputs = [lhs, rhs]
            op.outputs = [out]
            op.builtinOptionsType = s.BuiltinOptions.AddOptions
            op.builtinOptions = s.AddOptionsT()
            return op

        sg.operators = [add(0, 0, 8), add(1, 1, 9), add(2, 2, 10), add(3, 3, 11), add(K_CACHE, K_CACHE, K_OUT),
                        add(V_CACHE, V_CACHE, V_OUT)]
        outputs = [K_OUT, V_OUT]
        out_maps = [("kv_cache_k_0", K_OUT), ("kv_cache_v_0", V_OUT)]
        if is_decode:
            sg.tensors.append(tensor([1, 1, VOCAB_SIZE], [1, 1, VOCAB_SIZE], f32, "logits_const", buffer=1))
            sg.tensors.append(tensor([1, 1, VOCAB_SIZE], [1, 1, VOCAB_SIZE], f32, "logits"))
            sg.operators.append(add(LOGITS_CONST, LOGITS_CONST, LOGITS))
            outputs.append(LOGITS)
            out_maps.append(("logits", LOGITS))
        sg.inputs = [0, 1, 2, 3, K_CACHE, V_CACHE]
        sg.outputs = outputs
        sg.name = sig_name
        model.subgraphs.append(sg)

        def tmap(name, index):
            m = s.TensorMapT()
            m.name = name
            m.tensorIndex = index
            return m

        sig = s.SignatureDefT()
        sig.inputs = [tmap(names[k], k) for k in range(6)]
        sig.outputs = [tmap(n, k) for n, k in out_maps]
        sig.signatureKey = sig_name
        sig.subgraphIndex = i
        model.signatureDefs.append(sig)
    model.description = "fake_dynamic_mrope_lm"
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    models = {"fake_mrope_lm.tflite": build_fake_mrope_lm(), "fake_dynamic_mrope_lm.tflite": build_fake_dynamic_mrope_lm(),
              "fake_dynamic_mrope_lm_ranked.tflite": build_fake_dynamic_mrope_lm(has_rank=True),
              "windowed_cast_embedder_1.tflite": build_cast_embedder([1, 1, 1])}
    for name, data in models.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        print(name, len(data), "bytes")


if __name__ == "__main__":
    main()
