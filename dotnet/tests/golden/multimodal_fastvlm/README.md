# FastVLM-style test model and engine goldens

`multimodal_fastvlm_test.litertlm` (462 KB) is a tiny text + image model with
`llm_model_type { fast_vlm { image_tensor_height: 64 image_tensor_width: 48 } }` that upstream's engine
(`litert-lm-api` 0.21.0, CPU) runs end to end: conversations use `FastVlmDataProcessor` (prompts split at
`<image_soft_token>`, images resized to the fixed tensor size with `StbImagePreprocessor`, no begin / end tokens).
`multimodal_fastvlm.json` holds the conversations the engine produced on it. Both are generated; do not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . fastvlm \
    dotnet/tests/golden/multimodal_fastvlm/multimodal_fastvlm_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo fastvlm /path/to/repo/dotnet/tests/golden/multimodal_fastvlm/multimodal_fastvlm.json
```

The LLM (KV cache 512) and embedders have the layout of the Gemma 3n-style model (`../multimodal/README.md`); there are
no audio sections (the engine runs with a vision backend only, `"engine": "vision"`).

| data type / `model_type` | content |
|---|---|
| `SP_Tokenizer` | SentencePiece BPE, 512 pieces; ids 4..6: `<\|im_start\|>`, `<\|im_end\|>`, `<image_soft_token>` |
| `tf_lite_vision_encoder` | `images` [1, 64, 48, 3] -> `features` [1, 12, 16] (16x16 average pool, tanh(@ W + b + pos)) |
| `tf_lite_vision_adapter` | `features` [1, 12, 16] -> `mm_embedding` [1, 12, 32] |

The template is the MiniCPM-V set's (`<image_soft_token>` per image). Cases: those of `../multimodal_minicpmv` without
the slicing ones, plus `apple.png` / `colored_rect_163_586_615_957.jpg` / two images with executor runs, a visual token
budget (ignored: the C API passes it to the Gemma 4 / Qwen 4 processors only) and an audio item
(`INVALID_ARGUMENT: Provided more audio than expected in the prompt.`).
