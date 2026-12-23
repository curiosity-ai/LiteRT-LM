# MiniCPM-V-style test model and engine goldens

`multimodal_minicpmv_test.litertlm` (585 KB) is a tiny text + image model with `llm_model_type { minicpmv4 {} }` that
upstream's engine (`litert-lm-api` 0.21.0, CPU) runs end to end: conversations use `MiniCpmVDataProcessor` (images
sliced into a thumbnail plus a grid of cells with Pillow's bicubic resize, 64 soft tokens per slice through a fused
vision encoder without an adapter). `multimodal_minicpmv.json` holds the conversations the engine produced on it; the
three `minicpmv_*.png` images are test inputs. All are generated; do not edit them by hand:

```bash
# Model and images: the TensorFlow venv of make_multimodal_test_model.py (with Pillow), protoc and flatc
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . minicpmv \
    dotnet/tests/golden/multimodal_minicpmv/multimodal_minicpmv_test.litertlm
# Goldens: the litert-lm-api venv, run from outside the repository
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo minicpmv /path/to/repo/dotnet/tests/golden/multimodal_minicpmv/multimodal_minicpmv.json
```

The LLM (`prefill_8` / `prefill_32` / `prefill_128` / `decode`) and embedders have the layout of the Gemma 3n-style model
(`../multimodal/README.md`) with a KV cache of 1024 entries (`max_num_tokens: 1024`): an image takes up to 10 slices.
There are no audio sections; the engine runs with a vision backend only (`"engine": "vision"` in the goldens).

## Sections

| data type / `model_type` | content |
|---|---|
| `LlmMetadataProto` | `start_token` 2, stop tokens 1 / `<\|im_end\|>`, `llm_model_type { minicpmv4 {} }`, a ChatML-style template |
| `SP_Tokenizer` | SentencePiece BPE, 512 pieces; ids 4..11: `<\|im_start\|>`, `<\|im_end\|>`, `<image_id>`, `</image_id>`, `<image>`, `</image>`, `<slice>`, `</slice>` |
| `tf_lite_prefill_decode`, `tf_lite_embedder`, `tf_lite_per_layer_embedder` | as in the Gemma 3n-style model |
| `tf_lite_vision_encoder` | one signature: `images` [1, 1088, 588] f32, `positions_xy` [1, 1088, 2] i32, `vit_positions` [1, 1088, 2] i32 -> `features` [1, 64, 32] |

The template renders an image item as `<image_soft_token>`. Encoder: per patch
`tanh(patch @ W + b + vit_x[vx] + vit_y[vy] + pos_x[x] + pos_y[y])` (padded patches, `vit_positions` -1, add nothing),
token t = the sum of patches 17t..17t+16 / 17, projected to the model dimension (32). Without an adapter and with a
`positions_xy` input, the vision executor's shrink factor is 1088 / 64 = 17, so every slice gives 64 rows.

## How the engine places the embeddings

`MiniCpmVDataProcessor` replaces the i-th `<image_soft_token>` with `<image_id>i</image_id><image>` | thumbnail (-1 x
64) | `</image>`, then per grid row `<slice>` | cell | `</slice>` per column, rows joined by `\n`. Slicing (scale
448, patch 14, at most 9 slices): `test_image_70.png` 336x480 -> thumbnail only (105 tokens with the prompt);
`minicpmv_600x500.png` -> 2x1 grid (3 slices); `minicpmv_400x900.png` -> 1x2 grid (two rows); `minicpmv_1400x500.png` ->
3x1; `apple.png` 1024x1024 -> 2x3 (7 slices, 502 tokens); `colored_rect_163_586_615_957.jpg` -> 7 slices.

## multimodal_minicpmv.json

The format of `../multimodal/README.md`. Cases: text, one image (thumbnail only, text first, blob, second turn, every
grid shape), two images, seeded sampling, an audio item (MiniCPM-V ignores it: the prompt has no marker for it) and
errors: missing image, not an image, no vision backend, and a context overflow (`995 tokens in the context + 487 input
tokens >= 1024 max number of tokens`).
