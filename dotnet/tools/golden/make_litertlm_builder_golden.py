#!/usr/bin/env python3
"""Records what upstream's LiteRT-LM builder (python/litert_lm_builder) writes for the recipes of
dotnet/tests/golden/litertlm_builder/cases.json, what its peek tool prints for them and for the repository's .litertlm
test files, and how Python protobuf's text format prints / parses the text protos in inputs/.

Run with a venv that has protobuf, flatbuffers and numpy (and protoc / flatc on PATH):
  python3 dotnet/tools/golden/make_litertlm_builder_golden.py <repo root>
Writes dotnet/tests/golden/litertlm_builder/builder_golden.json.
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_multimodal_test_model import prepare_builder  # noqa: E402

UUID_EPOCH = "1700000000"


def run_ops(litertlm_builder, root, recipe):
    if "toml" in recipe:
        return litertlm_builder.LitertLmFileBuilder.from_toml_str(recipe["toml"], root)
    b = litertlm_builder.LitertLmFileBuilder()
    for op in recipe["ops"]:
        kind = op["op"]
        p = lambda: os.path.join(root, op["path"])  # noqa: E731
        md = None
        if op.get("additional_metadata"):
            md = [litertlm_builder.Metadata(key=m["key"], value=m["value"], dtype=litertlm_builder.DType(m["dtype"]))
                  for m in op["additional_metadata"]]
        if kind == "system":
            b.add_system_metadata(litertlm_builder.Metadata(key=op["key"], value=op["value"],
                                                            dtype=litertlm_builder.DType(op["dtype"])))
        elif kind == "llm_metadata":
            kw = {k: op[k] for k in ("min_runtime_version", "supports_thinking", "supports_function_calling",
                                     "max_num_patches", "pooling_kernel_size") if k in op}
            if "jinja" in op:
                kw["jinja_prompt_template_path"] = os.path.join(root, op["jinja"])
            b.add_llm_metadata(p(), additional_metadata=md, **kw)
        elif kind in ("executor_metadata", "embedding_metadata", "speech2text_metadata", "text2speech_metadata",
                      "text2image_metadata", "any2any_metadata"):
            getattr(b, "add_" + kind)(p(), additional_metadata=md)
        elif kind == "tflite_model":
            b.add_tflite_model(p(), op["model_type"], backend_constraint=op.get("backend_constraint"),
                               prefer_activation_type=op.get("prefer_activation_type"), additional_metadata=md)
        elif kind == "tflite_weights":
            b.add_tflite_weights(p(), op["model_type"], additional_metadata=md)
        elif kind == "sp_tokenizer":
            b.add_sentencepiece_tokenizer(p(), model_type=op.get("model_type"), additional_metadata=md)
        elif kind == "hf_tokenizer":
            b.add_hf_tokenizer(p(), model_type=op.get("model_type"), additional_metadata=md)
        elif kind == "generic_binary_data":
            b.add_generic_binary_data(p(), additional_metadata=md)
        elif kind == "set_backend_constraint":
            b.set_backend_constraint(op["model_type"], op["backend_constraint"])
        else:
            raise ValueError(kind)
    return b


def read_dump(dump_dir):
    files = {}
    for name in sorted(os.listdir(dump_dir)):
        data = open(os.path.join(dump_dir, name), "rb").read()
        if name.endswith(".toml") or name.endswith(".pbtext"):
            files[name] = data.decode("utf-8")
        else:
            files[name] = "sha256:" + hashlib.sha256(data).hexdigest()
    return files


def main():
    root = os.path.abspath(sys.argv[1])
    golden_dir = os.path.join(root, "dotnet", "tests", "golden", "litertlm_builder")
    spec = json.load(open(os.path.join(golden_dir, "cases.json")))
    work = tempfile.mkdtemp()
    try:
        prepare_builder(root, work)
        from litert_lm_builder import litertlm_builder, litertlm_peek  # noqa: E402
        from google.protobuf import text_format  # noqa: E402
        import runtime.proto  # noqa: F401,E402
        from runtime.proto import (llm_metadata_pb2, executor_metadata_pb2, embedding_metadata_pb2,  # noqa: E402
                                   text2speech_metadata_pb2, any2any_metadata_pb2, any2any_model_type_pb2)  # noqa: F401
        out = {"cases": {}, "peek_files": {}, "text_format": {}}
        with mock.patch.dict(os.environ, {"SOURCE_DATE_EPOCH": UUID_EPOCH}):
            for name, recipe in spec["cases"].items():
                b = run_ops(litertlm_builder, root, recipe)
                path = os.path.join(work, name + ".litertlm")
                with open(path, "wb") as f:
                    b.build(f, weights_in_model_graph=True, validate_metadata=recipe.get("validate_metadata", False))
                data = open(path, "rb").read()
                header_end = int.from_bytes(data[24:32], "little")
                peek = io.StringIO()
                litertlm_peek.peek_litertlm_file(path, None, peek)
                dump_dir = os.path.join(work, name + "_dump")
                litertlm_peek.peek_litertlm_file(path, dump_dir, io.StringIO())
                out["cases"][name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                                      "header_hex": data[:header_end].hex(), "peek": peek.getvalue(),
                                      "dump": read_dump(dump_dir)}
        for rel in spec["peek_files"]:
            peek = io.StringIO()
            litertlm_peek.peek_litertlm_file(os.path.join(root, rel), None, peek)
            dump_dir = os.path.join(work, "peek_" + os.path.basename(rel))
            litertlm_peek.peek_litertlm_file(os.path.join(root, rel), dump_dir, io.StringIO())
            out["peek_files"][rel] = {"peek": peek.getvalue(), "dump": read_dump(dump_dir)}
        modules = {"LlmMetadata": llm_metadata_pb2, "ExecutorMetadata": executor_metadata_pb2,
                   "EmbeddingMetadata": embedding_metadata_pb2, "Text2SpeechMetadata": text2speech_metadata_pb2,
                   "Any2AnyMetadata": any2any_metadata_pb2}
        for entry in spec["text_format"]:
            file_name, type_name = entry.split(":")
            msg = getattr(modules[type_name], type_name)()
            text_format.Parse(open(os.path.join(golden_dir, "inputs", file_name), encoding="utf-8").read(), msg)
            out["text_format"][file_name] = {"type": type_name, "binary_hex": msg.SerializeToString().hex(),
                                             "text": text_format.MessageToString(msg)}
        dst = os.path.join(golden_dir, "builder_golden.json")
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(dst)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
