"""Records the log-mel spectrograms upstream's engine (litert-lm-api, CPU) computes, for the C# port's
EngineLogMelGoldenTests (tests/golden/multimodal_gemma4/engine_log_mel.json).

The engine does not expose its audio preprocessing, so this uses the log-mel probe models of
make_multimodal_gemma4_test_model.py (variants probe_usm, probe_gemma4, probe_generic; not committed): generic models
whose audio encoder / adapter pass each log-mel frame through as one audio token, with the model dimension equal to the
number of mel bins. The engine's debugger dumps the LLM's embeddings input, whose rows at positions 1..frames
(after <bos>; the probe template renders "<aud>.") are the engine's log-mel frames. Per audio config and file the
golden holds the number of frames, the SHA-256 of the frames (little-endian float32) and the first frame.

Usage (the litert-lm-api venv; run from a directory outside the repository, e.g. /tmp, with python -I):
  python -I make_engine_log_mel_golden.py <repo root> <output json> <probe_usm> <probe_gemma4> <probe_generic>
"""
import hashlib
import os
import shutil
import struct
import sys
import tempfile
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import litert_lm  # noqa: E402
from make_multimodal_golden import AUDIO_10S, SPEECH, WONDERFUL, f32, load_safetensors  # noqa: E402

FILES = [SPEECH, WONDERFUL, AUDIO_10S]


def engine_rows(model, audio_path):
    """{position: embeddings row} of every LLM run of a one-audio message."""
    cache = tempfile.mkdtemp(prefix="logmel_")
    try:
        engine = litert_lm.Engine(model, backend=litert_lm.Backend.CPU(), audio_backend=litert_lm.Backend.CPU(),
                                  max_num_tokens=1024, cache_dir=cache)
        conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1))
        conv.send_message({"role": "user", "content": [{"type": "audio", "path": audio_path}]}, max_output_tokens=1)
        rows = {}
        for p in conv.get_debug_artifacts().tensor_paths:
            p = str(p)
            if "_pre_embeddings_" not in p:
                continue
            shape, emb = load_safetensors(p)[1]["pre_embeddings"]
            pos = load_safetensors(p.replace("_pre_embeddings_", "_pre_input_pos_"))[1]["pre_input_pos"][1]
            width = shape[-1]
            for i, q in enumerate(pos):
                if i == 0 or q > 0:  # padding rows are at position 0
                    rows[q] = emb[i * width:(i + 1) * width]
        conv.close()
        del engine
        return rows
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main():
    root, output = os.path.abspath(sys.argv[1]), sys.argv[2]
    probes = dict(zip(["usm", "gemma4", "generic"], sys.argv[3:6]))
    litert_lm.ExperimentalFlags.enable_debugger = True
    cases = []
    for config, model in probes.items():
        for rel in FILES:
            rows = engine_rows(os.path.abspath(model), os.path.join(root, rel))
            positions = sorted(rows)
            assert positions == list(range(len(positions))), positions[:5]
            # Positions: <bos>, the frames, ".".
            frames = [rows[q] for q in positions[1:-1]]
            data = b"".join(struct.pack(f"<{len(r)}f", *r) for r in frames)
            cases.append({"config": config, "audio": rel, "frames": len(frames), "mel_bins": len(frames[0]),
                          "sha256": hashlib.sha256(data).hexdigest(), "first_frame": f32(frames[0])})
            print(config, rel, len(frames))
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"engine": "litert-lm-api " + getattr(litert_lm, "__version__", "0.21.0"), "cases": cases}, f,
                  indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
