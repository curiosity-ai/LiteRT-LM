"""Writes the cast-embedder test models that runtime/components/embedding_lookup/windowed_cast_embedder_test_util.cc
builds in code (BuildWindowedCastEmbedderModelBuffer / BuildCastEmbedderModelBufferWithDims): one CAST op from the
input `tokens` to the float32 output `embeddings` of the same shape, under a single `serving_default` signature.

  windowed_cast_embedder_3.tflite          BuildWindowedCastEmbedderModelBuffer(3)            int32   [1, 1, 3]
  windowed_cast_embedder_3_float32.tflite  BuildWindowedCastEmbedderModelBuffer(3, FLOAT32)   float32 [1, 1, 3]
  cast_embedder_2x2.tflite                 BuildCastEmbedderModelBufferWithDims({2, 2})       int32   [2, 2]

Usage: python -I make_windowed_cast_embedder_models.py <output dir>   (needs ai-edge-litert for the schema module)
"""
import os
import sys

import flatbuffers
from ai_edge_litert import schema_py_generated as s


def build(dims, input_type=s.TensorType.INT32):
    model = s.ModelT()
    model.version = 3
    opcode = s.OperatorCodeT()
    # tflite::CreateOperatorCode(builder, BuiltinOperator_CAST) sets the (int8) deprecated_builtin_code; the builtin
    # code is set too so that readers that only look at one of them both see CAST.
    opcode.deprecatedBuiltinCode = s.BuiltinOperator.CAST
    opcode.builtinCode = s.BuiltinOperator.CAST
    opcode.version = 1
    model.operatorCodes = [opcode]
    model.buffers = [s.BufferT()]

    def tensor(name, ttype):
        t = s.TensorT()
        t.shape = list(dims)
        t.type = ttype
        t.buffer = 0
        t.name = name
        return t

    sg = s.SubGraphT()
    sg.tensors = [tensor("tokens", input_type), tensor("embeddings", s.TensorType.FLOAT32)]
    sg.inputs = [0]
    sg.outputs = [1]
    op = s.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    op.builtinOptionsType = s.BuiltinOptions.CastOptions
    opts = s.CastOptionsT()
    opts.inDataType = input_type
    opts.outDataType = s.TensorType.FLOAT32
    op.builtinOptions = opts
    sg.operators = [op]
    sg.name = "main"
    model.subgraphs = [sg]
    model.description = "windowed_cast_embedder"

    sig = s.SignatureDefT()
    tin = s.TensorMapT()
    tin.name = "tokens"
    tin.tensorIndex = 0
    tout = s.TensorMapT()
    tout.name = "embeddings"
    tout.tensorIndex = 1
    sig.inputs = [tin]
    sig.outputs = [tout]
    sig.signatureKey = "serving_default"
    sig.subgraphIndex = 0
    model.signatureDefs = [sig]

    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    models = {
        "windowed_cast_embedder_3.tflite": build([1, 1, 3]),
        "windowed_cast_embedder_3_float32.tflite": build([1, 1, 3], s.TensorType.FLOAT32),
        "cast_embedder_2x2.tflite": build([2, 2]),
    }
    for name, data in models.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        print(name, len(data), "bytes")


if __name__ == "__main__":
    main()
