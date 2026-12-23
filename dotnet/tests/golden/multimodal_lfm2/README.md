# LFM2-VL-style vision test model and engine goldens

`multimodal_lfm2_test.litertlm` (0.5 MB) is a tiny text + image model with `llm_model_type { lfm2 { ... } }` that
upstream's engine (`litert-lm-api` 0.21.0, CPU) runs end to end: conversations use `Lfm2DataProcessor` (the prompt split
at `<image>`, each image as `<|image_start|>`, the image, `<|image_end|>`; images resized to the fixed
`image_tensor_height` x `image_tensor_width`, normalized as `(pixel * rescale_factor - mean) / std` and patchified
without `positions_xy`). `multimodal_lfm2.json` holds the conversations the engine produced on it. Both are generated; do
not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . lfm2 \
    dotnet/tests/golden/multimodal_lfm2/multimodal_lfm2_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo lfm2 /path/to/repo/dotnet/tests/golden/multimodal_lfm2/multimodal_lfm2.json
```

## Sections

| data type / `model_type` | content |
|---|---|
| `LlmMetadataProto` | stop tokens 1 / `<\|im_end\|>`, `max_num_tokens: 512`, `lfm2 { start / end of image tokens, patch_width: 16 patch_height: 16 max_num_patches: 24 pooling_kernel_size: 2 image_tensor_height: 64 image_tensor_width: 96 normalization_mean: [0.5, 0.4, 0.3] normalization_std: [0.25, 0.5, 0.75] normalization_rescale_factor: 0.00390625 }`, `models/lfm2/chat_template.jinja` verbatim |
| `SP_Tokenizer` | SentencePiece BPE, 512 pieces; ids 4..13: `<\|startoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<\|image_start\|>`, `<\|image_end\|>`, `<image>`, `<\|tool_call_start\|>`, `<\|tool_call_end\|>`, `<think>`, `</think>` |
| `tf_lite_prefill_decode` | the Gemma 3n-style LLM (`../multimodal/README.md`) |
| `tf_lite_embedder`, `tf_lite_per_layer_embedder` | as in the Gemma 3n-style model |
| `tf_lite_vision_encoder` | one signature, one input: `images` [1, 24, 768] -> `features` [1, 6, 32]; token t = mean over patches p = 4t..4t+3 of `tanh(patch @ W + b + pos[p])`, times W2 |

There is no adapter and no `positions_xy`: the vision executor's shrink factor is 24 / 6 = 4 (images over output rows),
and without a `mask` output an image's token count is ceil(patches / 4) = 6. Every image is resized to 64x96 (4 x 6
patches), so every image is 6 tokens.

## multimodal_lfm2.json

The format of `../multimodal/README.md`. Cases: the image-only set of the MiniCPM-V models (text, images, blob, second
turn, sampling, errors incl. an audio item and a missing vision backend) plus `apple.png`, the JPEG rectangle, the BMP
apple, two images, and a visual token budget (ignored: the C API passes it to the Gemma 4 and Qwen 4 processors only).
