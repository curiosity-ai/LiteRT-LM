"""Writes the externalized end-of-multimodal model that the upstream tests build in code
(ExternalizeEndOfMultiModalModel in runtime/components/embedding_lookup/embedding_lookup_end_of_multi_modal_test.cc, and
the same loop in embedding_lookup_manager_test.cc's CreateWithEndOfMultiModalExternalWeights and
litert_compiled_model_executor_utils_test.cc's InitializeEmbeddingLookupsEndOfMultiModalTest).

Every tensor of runtime/components/testdata/dummy_end_of_multi_modal_model.tflite with buffer data gets an
ExternalBuffer (ids from 1, group 1, 64-byte aligned offsets into the weights blob); group 0 is unnamed and group 1 is
"tflite_weights:tf_lite_embedder".

  dummy_end_of_multi_modal_model_ext.tflite   the externalized model
  dummy_end_of_multi_modal_model_ext.bin      its external weights (group 1)

Usage: python -I make_external_weight_models.py <repo root> <output dir>   (needs ai-edge-litert for the schema module)
"""
import os
import sys

import flatbuffers
from ai_edge_litert import schema_py_generated as s

GROUP_NAME = "tflite_weights:tf_lite_embedder"


def externalize(model_path, group_name):
    with open(model_path, "rb") as f:
        raw = f.read()
    m = s.ModelT.InitFromObj(s.Model.GetRootAsModel(raw, 0))
    weights = bytearray()
    next_id = 1
    m.externalBuffers = []
    for t in m.subgraphs[0].tensors:
        if t.buffer == 0 or m.buffers[t.buffer].data is None or len(m.buffers[t.buffer].data) == 0:
            continue
        data = bytes(m.buffers[t.buffer].data)
        aligned = (len(weights) + 63) & ~63
        weights.extend(b"\0" * (aligned - len(weights)))
        weights.extend(data)
        e = s.ExternalBufferT()
        e.id, e.group, e.offset, e.length = next_id, 1, aligned, len(data)
        next_id += 1
        m.externalBuffers.append(e)
        m.buffers[t.buffer].data = None
        t.buffer = 0
        t.externalBuffer = next_id - 1
    g0, g1 = s.ExternalBufferGroupT(), s.ExternalBufferGroupT()
    g0.name, g1.name = "", group_name
    m.externalBufferGroups = [g0, g1]
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output()), bytes(weights)


def main(root, out):
    model, weights = externalize(
        os.path.join(root, "runtime", "components", "testdata", "dummy_end_of_multi_modal_model.tflite"), GROUP_NAME)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "dummy_end_of_multi_modal_model_ext.tflite"), "wb") as f:
        f.write(model)
    with open(os.path.join(out, "dummy_end_of_multi_modal_model_ext.bin"), "wb") as f:
        f.write(weights)
    print(f"{len(model)} model bytes, {len(weights)} weight bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
