# Generic-model multimodal test model and engine goldens

`multimodal_generic_test.litertlm` (509 KB) is a tiny text + image + audio model with `llm_model_type { generic_model }`
that upstream's engine (`litert-lm-api` 0.21.0, CPU) runs end to end: the generic processor (`GenericDataProcessor`
with a `MultimodalConfig` from `CreateGenericDataProcessorConfig`) splits its prompts with custom placeholders, tokens,
prefixes / suffixes and a custom log-mel config. `multimodal_generic.json` holds the conversations the engine produced
on it. Both are generated; do not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . generic \
    dotnet/tests/golden/multimodal_generic/multimodal_generic_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo generic /path/to/repo/dotnet/tests/golden/multimodal_generic/multimodal_generic.json
```

The LLM (`prefill_8` / `prefill_32` / `prefill_128` / `decode`, KV cache 512), embedders and audio adapter have the
layout of the Gemma 3n-style model (`../multimodal/README.md`).

## Sections

| # | data type / `model_type` | offsets | content |
|---|---|---|---|
| 0 | `LlmMetadataProto` | 16384..17032 | see below |
| 1 | `SP_Tokenizer` | 32768..40532 | SentencePiece BPE, 512 pieces |
| 2 | `tf_lite_prefill_decode` | 49152..309520 | |
| 3 | `tf_lite_embedder` | 311296..378360 | |
| 4 | `tf_lite_per_layer_embedder` | 393216..427520 | |
| 5 | `tf_lite_vision_encoder` | 442368..444628 | `images` [1, 48, 32, 3] -> `features` [1, 6, 16] |
| 6 | `tf_lite_vision_adapter` | 458752..462428 | `features` [1, 6, 16] -> `mm_embedding` [1, 6, 32] |
| 7 | `tf_lite_audio_encoder_hw` | 475136..483716 | `src_inputs` [1, 64, 64], `mask` [1, 64] -> `features` [1, 8, 16], `mask_out` [1, 8] |
| 8 | `tf_lite_audio_adapter` | 491520..496560 | `features` [1, 8, 16], `mask` [1, 8] -> `mm_embedding` [1, 8, 32] |
| 9 | `tf_lite_end_of_vision` | 507904..508668 | constant, embedding of the image end (-3); no end-of-audio model |

### LlmMetadata

```
start_token { token_ids { ids: 2 } }  stop_tokens { token_ids { ids: 1 } }  stop_tokens { token_ids { ids: 7 } }
stop_tokens { token_str: "<|end|>" }  max_num_tokens: 512
llm_model_type { generic_model {
  image_enabled: true  audio_enabled: true
  delimiter_regex: "(<img>|<aud>)"  image_token_regex: "<img>"  audio_token_regex: "<aud>"
  image_tensor_height: 48  image_tensor_width: 32
  start_of_image_token { token_str: "<image_start>" }  end_of_image_token { token_str: "<image_end>" }
  image_prefix: "\n"  image_suffix: "\n"  add_image_end: true
  audio_sample_rate_hz: 16000  audio_num_channels: 1  audio_frame_length: 400  audio_hop_length: 160
  audio_fft_length: 512  audio_input_scale: 1.0  audio_pre_emphasis_factor: 0.0  audio_num_mel_bins: 64
  audio_mel_low_hz: 60.0  audio_mel_high_hz: 7600.0  audio_mel_floor: 1e-5  audio_normalize_mel: false
  audio_add_floor_to_mel_before_log: true  audio_semicausal_padding: false  audio_non_zero_hanning: false
  audio_periodic_hanning: true  audio_fft_padding_type: FFT_PADDING_TYPE_CENTER
  start_of_audio_token { token_str: "<audio_start>" }  audio_prefix: " "  add_audio_end: false } }
jinja_prompt_template: GENERIC_TEMPLATE of make_multimodal_gemma4_test_model.py
```

The template renders `<|role|>` + content (images as `<img>`, audio as `<aud>`) + `<|end|>\n` per message and
`<|assistant|>` as the generation prompt. Tokenizer ids 4..12: `<|user|>`, `<|assistant|>`, `<|system|>`, `<|end|>`,
`<image_start>`, `<image_end>`, `<audio_start>`, `<img>`, `<aud>`.

Images are resized to exactly 48x32 (height x width; `v / 255`, no patchify), so every image has 6 tokens (16x16
average pool). Audio: 8 log-mel frames per token,
`audio_sample.wav` (574 frames) -> 72 tokens, `have_a_wonderful_day.wav` (211) -> 27, `test_audio_10s.wav` (998) -> 125.
The engine's log-mel spectrograms of this config are checked bit for bit by `EngineLogMelGoldenTests`.

## How the engine places the embeddings

`<|user|><img><aud>What is this?<|end|>\n<|assistant|>` becomes `<bos><|user|>\n<image_start>` | -1 x 6 | -3 | `\n` |
` <audio_start>` | -2 x 27 | `What is this?<|end|>\n<|assistant|>`: text before + `image_prefix` + boi, the image, the
image end (`add_image_end`), `image_suffix`; text before + `audio_prefix` + boa, the audio, no audio end, no suffix.

## multimodal_generic.json

The format of `../multimodal_gemma4/README.md`. `executor_runs`: `text_three_turns`, `image_apple`, `image_rect`,
`two_images`, `audio_speech`, `audio_wonderful`, `image_and_audio`. Cases as for the Gemma 4-style model, without the
budget cases: `image_budget_ignored` sets `visual_token_budget` 1, which the C API passes to the Gemma 4 / Qwen 4
processors only, so it has no effect. (`image_70` happens to reply like `image_rect` / `image_blob`, the same image.) Errors: missing image, non-image, non-audio, no vision / audio backend, and `error_context_overflow`
(turns 2 and 3: `284 tokens in the context + 273 input tokens >= 512 max number of tokens.`).
