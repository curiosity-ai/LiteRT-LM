# Gemma 4-style multimodal test model and engine goldens

`multimodal_gemma4_test.litertlm` (591 KB) is a tiny Gemma 4-style text + image + audio model that upstream's engine
(`litert-lm-api` 0.21.0, CPU) runs end to end: `llm_model_type { gemma4 }`, so conversations use
`Gemma4DataProcessor` (patchified images through a multi-signature ViT with `positions_xy`, the Gemma 4 audio config).
`multimodal_gemma4.json` holds the conversations the engine produced on it. Both are generated; do not edit them by hand:

```bash
# Model: the TensorFlow venv of make_multimodal_test_model.py, protoc and flatc
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . gemma4 \
    dotnet/tests/golden/multimodal_gemma4/multimodal_gemma4_test.litertlm
# Goldens: the litert-lm-api venv, run from outside the repository
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo gemma4 /path/to/repo/dotnet/tests/golden/multimodal_gemma4/multimodal_gemma4.json
```

Rebuilding gives the same TFLite sections (fixed seed). The LLM, embedders and audio models have the layout of the
Gemma 3n-style model (`../multimodal/README.md`) except where noted; the weights are random, the replies gibberish.

## Sections

| # | data type / `model_type` | offsets | content |
|---|---|---|---|
| 0 | `LlmMetadataProto` | 16384..25164 | see below |
| 1 | `SP_Tokenizer` | 32768..40550 | SentencePiece BPE, 512 pieces |
| 2 | `tf_lite_prefill_decode` | 49152..309520 | `prefill_8`, `prefill_32`, `prefill_128`, `decode`; KV cache 512 |
| 3 | `tf_lite_embedder` | 311296..378360 | |
| 4 | `tf_lite_per_layer_embedder` | 393216..427520 | |
| 5 | `tf_lite_vision_encoder` | 442368..522144 | signatures `vision_4`, `vision_16` |
| 6 | `tf_lite_vision_adapter` | 524288..527808 | signatures `vision_adapter_4`, `vision_adapter_16` |
| 7 | `tf_lite_audio_encoder_hw` | 540672..553348 | static audio encoder, 4 frames per token |
| 8 | `tf_lite_audio_adapter` | 557056..562096 | |
| 9 | `tf_lite_end_of_vision` | 573440..574204 | constant, embedding of the image end (`InputImageEnd`, -3) |
| 10 | `tf_lite_end_of_audio` | 589824..590588 | constant, embedding of the audio end (`InputAudioEnd`, -4) |

### LlmMetadata

```
start_token { token_ids { ids: 2 } }  stop_tokens { token_ids { ids: 1 } }  stop_tokens { token_ids { ids: 5 } }
stop_tokens { token_str: "<turn|>" }  max_num_tokens: 512
llm_model_type { gemma4 {
  start_of_image_token { token_str: "<|image>" }  end_of_image_token { token_str: "<image|>" }
  patch_width: 16  patch_height: 16  max_num_patches: 144          # pooling_kernel_size: default 3
  start_of_audio_token { token_str: "<|audio>" }  end_of_audio_token { token_str: "<audio|>" } } }
jinja_prompt_template: <models/gemma4/chat_template_e2b_e4b.jinja, verbatim>
```

Tokenizer ids 4..14: `<|turn>`, `<turn|>`, `<|image>`, `<image|>`, `<|audio>`, `<audio|>`, `<|image|>`, `<|audio|>`,
`<|think|>`, `<|channel>`, `<channel|>` (user defined); 15..270 are the byte pieces, then the BPE merges. The LLM's -30 bias keeps control, byte and special pieces out of the replies.

### Vision

`Gemma4DataProcessor` patchifies: `StbImagePreprocessor` decodes to RGB, resizes (keeping the aspect ratio, sides in
multiples of patch * pooling = 48 px) to at most `max_num_patches` 16x16 patches (or the visual token budget * 9), and
emits `images` [1, P, 768] (`v / 255`) and `positions_xy` [1, P, 2] (x, y) i32. `MaybeSelectVisionSignatures` sets the
engine's max vision tokens per image to 144 / 9 = 16 and selects both signatures.

| signature | inputs | output |
|---|---|---|
| `vision_4` | `images` [1, 36, 768], `positions_xy` [1, 36, 2] | `features` [1, 4, 16] |
| `vision_16` | `images` [1, 144, 768], `positions_xy` [1, 144, 2] | `features` [1, 16, 16] |
| `vision_adapter_4` / `vision_adapter_16` | `features` [1, T, 16] | `mm_embedding` [1, T, 32] |

The vision executor picks the shortest signature with at least P / 9 tokens (adapter paired by the `_4` / `_16`
suffix), pads the inputs (images with 0, positions with -1) and keeps ceil(P / 9) output rows (there is no `mask`
output). Encoder: per patch `tanh(patch @ W + b + pos_x[x] + pos_y[y])`, then the mean of each 3x3 block of patches,
found through `positions_xy` (token = (y / 3) * width / 3 + x / 3, width = max x + 1; padded positions add nothing).
Images: `apple.png` 1024x1024 -> 12x12 patches, 16 tokens; `colored_rect_163_586_615_957.jpg` 1131x1077 -> 9 rows x 12
columns, 12 tokens; `test_image_70.png` 336x480 -> 12 rows x 9 columns, 12 tokens; with a budget of 4: apple 6x6 (36
patches, 4 tokens), rect 3x6 (18 patches, 2 tokens, 2 of the 4 rows of `vision_4`); with a budget of 9: apple 9x9 (81
patches) through `vision_16`, 9 of its 16 rows.

### Audio

`AudioPreprocessorMiniAudio` with `CreateDefaultGemma4Config()` (16 kHz, frame 320, hop 160, FFT 512 center-padded,
128 mel bins 0..8000 Hz, log(mel + 1e-3), semicausal padding). `tf_lite_audio_encoder_hw`: `src_inputs` [1, 128, 128],
`mask` [1, 128] -> `features` [1, 32, 16], `mask_out` [1, 32] (4 frames per token, like Gemma 4's 40 ms tokens);
`tf_lite_audio_adapter`: `features`, `mask` [1, 32] -> `mm_embedding` [1, 32, 32]. `audio_sample.wav` (575 frames)
gives 144 tokens, `have_a_wonderful_day.wav` (24 kHz, 213 frames) 54, `test_audio_10s.wav` (1000 frames) 250.

## How the engine places the embeddings

`Gemma4DataProcessor` splits the prompt at `<|image|>` / `<|audio|>` (or `<start_of_image>` / `<start_of_audio>`):
text before + `<|image>` | image | image end | (no suffix), text before + `<|audio>` | audio | audio end. E.g.
`<|turn>user\n\n\n<|image|>\n\n<|audio|>What is this?<turn|>\n<|turn>model\n` (the template puts `\n\n` around
images) becomes `<bos><|turn>user\n\n\n<|image>` | -1 x 16 | -3 | `\n\n<|audio>` | -2 x 54 | -4 |
`What is this?<turn|>\n<|turn>model\n` (105 tokens). `-3` / `-4` take the `tf_lite_end_of_vision` /
`tf_lite_end_of_audio` embeddings.

## multimodal_gemma4.json

The format of `../multimodal/README.md`, plus `"visual_token_budget"` per case (the conversation's
`visual_token_budget`, which the C API turns into `Gemma4DataProcessorArguments`). `executor_runs` are recorded for
`text_three_turns`, `image_apple`, `image_rect`, `two_images`, `audio_speech`, `audio_wonderful`, `image_and_audio`,
`image_budget_4`, `image_budget_9`.

Cases: text, one image (three aspect ratios, text first, blob, second turn), two images, audio (16 kHz, 24 kHz, 10 s,
blob), image + audio in both orders, budgets 4 / 9 / 16, seeded sampling, and errors:

| case | error |
|---|---|
| `error_missing_image` | `NOT_FOUND: open() failed: <abs path>: No such file or directory` |
| `error_image_not_an_image` | `INVALID_ARGUMENT: Failed to decode image. Reason: unknown image type` |
| `error_audio_not_audio` | `UNKNOWN: ... Failed to initialize miniaudio decoder, error code: -10` |
| `error_image_without_vision_backend` / `error_audio_without_audio_backend` | `INVALID_ARGUMENT: Vision` / `Audio executor should not be null, ...` |
| `error_budget_zero` | `INVALID_ARGUMENT: Visual token budget must be positive.` (before the prompt is rendered) |
| `error_budget_above_max` | `INVALID_ARGUMENT: Visual token budget (20) cannot be larger than the engine's max vision tokens per image (16).` |
| `error_context_overflow` | turns 2 and 3: `RESOURCE_EXHAUSTED: ... 302 tokens in the context + 287 input tokens >= 512 max number of tokens.` |
