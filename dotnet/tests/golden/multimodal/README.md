# Multimodal test model and engine goldens

`multimodal_test.litertlm` (492 KB) is a tiny Gemma 3n-style text + image + audio model that upstream's engine
(`litert-lm-api` 0.21.0, CPU) runs end to end. `multimodal.json` holds the conversations upstream's engine produced
on it. Both are generated; do not edit them by hand:

```bash
# Model: TensorFlow venv + sentencepiece, protoc and flatc (see the script's docstring)
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_test_model.py . \
    dotnet/tests/golden/multimodal/multimodal_test.litertlm
# Goldens: the litert-lm-api venv, run from outside the repository
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_golden.py \
    /path/to/repo /path/to/repo/dotnet/tests/golden/multimodal/multimodal.json
```

Rebuilding the model gives the same TFLite sections (fixed seed); the SentencePiece section differs only in its
`trainer_spec.input` path, and the header in its `uuid` / `creation_timestamp`. Regenerate the goldens after a rebuild.
The weights are random, so the replies are gibberish, but they depend on the media: every image / audio case replies
differently.

## Sections

Weights stay inside each TFLite flatbuffer (no `TFLiteWeights` sections; built with `weights_in_model_graph=True`).
All tensors float32 unless noted. Section order and offsets as written by the builder (each section has a `sha256`
item; TFLite sections a `model_type` item):

| # | data type / `model_type` | offsets | content |
|---|---|---|---|
| 0 | `LlmMetadataProto` | 16384..18151 | see below |
| 1 | `SP_Tokenizer` | 32768..40685 | SentencePiece BPE, 512 pieces |
| 2 | `tf_lite_prefill_decode` | 49152..262908 | LLM, signatures `prefill_8`, `prefill_32`, `decode` |
| 3 | `tf_lite_embedder` | 278528..345592 | text embedder |
| 4 | `tf_lite_per_layer_embedder` | 360448..394752 | per-layer embedder |
| 5 | `tf_lite_vision_encoder` | 409600..412500 | |
| 6 | `tf_lite_vision_adapter` | 425984..429660 | |
| 7 | `tf_lite_audio_encoder_hw` | 442368..455044 | static (non-streaming) audio encoder |
| 8 | `tf_lite_audio_adapter` | 458752..463792 | |
| 9 | `tf_lite_end_of_vision` | 475136..475900 | constant, loaded but never used by Gemma 3n (see below) |
| 10 | `tf_lite_end_of_audio` | 491520..492284 | constant, embedding of the audio end token |

### LlmMetadata

```
start_token { token_ids { ids: 2 } }               # <bos>
stop_tokens { token_ids { ids: 1 } }               # <eos>
stop_tokens { token_ids { ids: 5 } }               # <end_of_turn>
stop_tokens { token_str: "<end_of_turn>" }
max_num_tokens: 256
llm_model_type { gemma3n {
  start_of_image_token { token_str: "<start_of_image>" }  end_of_image_token { token_str: "<end_of_image>" }
  image_tensor_height: 64  image_tensor_width: 64
  start_of_audio_token { token_str: "<start_of_audio>" }  end_of_audio_token { token_str: "<end_of_audio>" } } }
jinja_prompt_template: <runtime/components/testdata/google-gemma-3n-e2b-it.jinja, verbatim>
```

So the conversation uses `Gemma3DataProcessor` (gemma3n config: 64x64 images instead of 768x768).

### Tokenizer

SentencePiece BPE, `byte_fallback`, identity normalizer, no dummy prefix, extra whitespace kept. Ids:

| id | piece | kind |
|---|---|---|
| 0 | `<pad>` | control (the default embedding is this row) |
| 1 | `<eos>` | control |
| 2 | `<bos>` | control |
| 3 | `<unk>` | unknown |
| 4 | `<start_of_turn>` | user defined |
| 5 | `<end_of_turn>` | user defined |
| 6 | `<start_of_image>` | user defined |
| 7 | `<end_of_image>` | user defined |
| 8 | `<start_of_audio>` | user defined |
| 9 | `<end_of_audio>` | user defined |
| 10 | `<image_soft_token>` | user defined (never reaches the tokenizer: the processor splits the prompt there) |
| 11 | `<audio_soft_token>` | user defined (same) |
| 12..267 | `<0x00>`..`<0xFF>` | byte fallback; `"\n"` is `<0x0A>` = 22 (no newline piece) |
| 268..511 | BPE merges | e.g. `"user"` -> `u s er`, `"Hello"` -> `Hell o` |

The LLM adds a -30 bias to the logits of ids 0..267 (control, unknown, special and byte pieces), so replies never stop
early and never contain special tokens: every reply has exactly `max_output_tokens` = 10 tokens.

### LLM (`tf_lite_prefill_decode`)

Signatures `prefill_8` (T = 8), `prefill_32` (T = 32), `decode` (T = 1). Inputs (the executor binds them by name):

| name | shape | type |
|---|---|---|
| `embeddings` | [1, T, 32] | f32 |
| `per_layer_embeddings` | [1, T, 2, 8] | f32 |
| `input_pos` | [T] | i32 |
| `mask` | [1, 1, T, 256] | f32 (0 = attend, -0.7 * FLT_MAX = masked) |
| `kv_cache_k_0`, `kv_cache_v_0`, `kv_cache_k_1`, `kv_cache_v_1` | [1, 1, 256, 32] | f32 |

Outputs: the four `kv_cache_*` (same names and shapes, the updated caches; the executor runs them in place or ping-pong)
and, for `decode` only, `logits` [1, 1, 512]. There is no `tokens` input: every token goes through the embedders.
The KV cache has 256 entries, so `max_num_tokens` is 256. Padded prefill rows (position 0 after row 0) are not written
to the cache. Ops (subgraph of `decode`): ADD, BATCH_MATMUL, CAST, FULLY_CONNECTED, GATHER, LOGICAL_AND, MEAN, MUL,
ONE_HOT, REDUCE_MAX, RESHAPE, RSQRT, SOFTMAX, STRIDED_SLICE, SUB.

Architecture (for reference only; the C# side just runs the graph): `h = embeddings + pos_table[input_pos]`; two
layers of `h += ple[:, :, l] @ Wp`, RMS norm, single-head attention (head dim 32, score scale 0.5) over the cache,
`h += attn @ Wo`, RMS norm, ReLU MLP (64); final RMS norm, `logits = h @ Wout + bias`.

### Embedders

| section | signature | inputs | outputs |
|---|---|---|---|
| `tf_lite_embedder` | `serving_default` | `token_ids` [1, 1] i32 | `embeddings` [1, 1, 32] |
| `tf_lite_per_layer_embedder` | `serving_default` | `token_ids` [1, 1] i32 | `embeddings` [1, 1, 2, 8] |
| `tf_lite_end_of_vision` | `serving_default` | none | `embedding` [1, 1, 32] |
| `tf_lite_end_of_audio` | `serving_default` | none | `embedding` [1, 1, 32] |

Both token embedders cover all 512 ids (window size 1). The end-of-modality models have **no inputs and no ops**: the
output is a constant tensor of the flatbuffer (upstream logs "Tracked constant output tensor embedding with locked
address"); the LiteRT port must return the constant buffer as the output.

### Vision

| section | inputs | outputs |
|---|---|---|
| `tf_lite_vision_encoder` (`serving_default`) | `images` [1, 64, 64, 3] f32 | `features` [1, 16, 16] |
| `tf_lite_vision_adapter` (`serving_default`) | `features` [1, 16, 16] | `mm_embedding` [1, 16, 32] |

Single-tensor (non-patchified) path: `Gemma3DataProcessor` sets `ImagePreprocessParameter` target dimensions
[1, 64, 64, 3] from `image_tensor_height/width`, so `StbImagePreprocessor` decodes the image to RGB, resizes it to
exactly 64x64 with `ResizeSrgbUint8` (no aspect-ratio preservation), and converts to float `v / 255` (no mean / std).
The vision executor feeds that tensor to the encoder, the encoder outputs (by index) to the adapter, and the adapter
output is the image's embeddings: **16 image tokens per image**. Encoder: 16x16 average pool -> 4x4 patches,
`tanh(patch @ W + b + pos)`; adapter: a linear map to 32.

### Audio

| section | inputs | outputs |
|---|---|---|
| `tf_lite_audio_encoder_hw` (`serving_default`) | `mask` [1, 128] bool, `src_inputs` [1, 128, 128] f32 | `features` [1, 4, 16], `mask_out` [1, 4] bool |
| `tf_lite_audio_adapter` (`serving_default`) | `features` [1, 4, 16], `mask` [1, 4] bool | `mm_embedding` [1, 4, 32] |

`AudioPreprocessorMiniAudio` with `AudioPreprocessorConfig::CreateDefaultUsmConfig()` (16 kHz, frame 512, hop 160,
FFT 1024, 128 mel bins 125..7500 Hz, normalized mel; other sample rates resampled by miniaudio). Static encoder: no
`segment_mask` / `prev_mask` / `feature_states`, so `is_streaming_model` is false; sequence length 128 (the `mask`
size), output length 4 (the adapter output), so `audio_shrink_factor` = 32. The spectrogram is encoded in 128-frame
chunks (last chunk masked), and the audio's token count is ceil(frames / 32): `audio_sample.wav` (5.76 s, 573 frames)
gives 18 tokens, `have_a_wonderful_day.wav` (24 kHz, 2.13 s, 210 frames) 7, `test_audio_10s.wav` 32. `mask_out[i]`
is true when any of frames 32i..32i+31 is valid; the adapter zeroes invalid rows.

## How the engine places the embeddings

Rendered prompt of an image + audio message (`render_message_to_string`, no `<bos>`):
`<start_of_turn>user\n<image_soft_token><audio_soft_token>What is this?<end_of_turn>\n<start_of_turn>model\n`.
`Gemma3DataProcessor` splits it at `<image_soft_token>` / `<start_of_image>` and `<audio_soft_token>` /
`<start_of_audio>` (`ProcessMultimodalPrompt`): text before + `"\n\n" + boi` | image | `"\n\n"` (no image end:
`add_image_end = false`), and text before + `"\n\n" + boa` | audio | audio end | `"\n\n"` (`add_audio_end = true`).
The session prepends `<bos>` (id 2). Token ids handed to the executor (from the dumps in `multimodal.json`):

```
2 4 477 472 294 22 | 22 22 6 | -1 x16 | 22 22 | 22 22 8 | -2 x7 | -4 | 22 22 | What is this?<end_of_turn>\n<start_of_turn>model\n
<bos><start_of_turn>u s er \n | \n \n <start_of_image> | image | \n\n | \n\n<start_of_audio> | audio | audio end | \n\n | ...
```

`-1` = `ExecutorVisionData::kSpecialToken` (one per image embedding row, in order), `-2` = `ExecutorAudioData::
kSpecialToken` (one per valid audio token), `-4` = audio `kEndToken` (embedding from `tf_lite_end_of_audio`), `-3` =
vision `kEndToken` (Gemma 3n never emits it). The embedding lookup fills `embeddings` rows: text ids from
`tf_lite_embedder`, `-1` / `-2` rows from the vision / audio embeddings in order, `-3` / `-4` from the end-of-modality
models; `per_layer_embeddings` rows: text ids from `tf_lite_per_layer_embedder`, every negative id gets the default
(the per-layer embedding of token 0). Padded prefill rows hold the default embeddings (token 0), `input_pos` 0, and a
fully masked mask row. With the debugger dumps the C# port can check these tensors row by row.

Prefill work groups seen in the dumps: a first turn of 51 tokens runs `prefill_32` with 31 tokens (+1 pad),
`prefill_8` x 2 (8 + 8), `prefill_8` with 3 tokens (+5 pads), then the last prompt token is fed by the first `decode`
step; later turns start with the previous reply's last (unfed) token.

## multimodal.json

```
{"model": ..., "engine": "litert-lm-api 0.21.0", "cases": [
  {"name", "engine": "multimodal" | "text_only", "sampler": {top_k, top_p?, temperature?, seed?},
   "max_num_tokens": 256, "max_output_tokens": 10, "system": str | null,
   "turns": [{"message": {"role": "user", "content": str | [items]},
              "rendered": str, "reply": {"role": "assistant", "content": [...]}, "token_count": int,
              | "error": str, "token_count_after_error": int,
              "executor_runs": [...]?}]}]}
```

- Engines: `multimodal` = `Engine(model, backend=CPU, vision_backend=CPU, audio_backend=CPU, max_num_tokens=256)`;
  `text_only` = the same without vision / audio backends.
- Content items: `{"type": "text", "text"}`, `{"type": "image" | "audio", "path": <repo-relative path>}` or
  `{"type": ..., "blob": "@<repo-relative path>"}` (the engine got the file's base64 as `blob`).
- `executor_runs` (cases `text_three_turns`, `image_apple`, `two_images`, `audio_speech`, `audio_wonderful`,
  `image_and_audio`): every LLM signature run of the turn from the engine debugger's tensor dumps, in step order:
  `signature`, `step` (the executor step after the run), `input_pos`, `embeddings_shape` / `embeddings` and
  `per_layer_embeddings_shape` / `per_layer_embeddings` (flattened, all rows incl. padding; 9 significant digits,
  exact float32), `mask_attended_columns` (per query row the number of leading 0 columns; the rest are
  -0.7 * FLT_MAX), and for `decode` runs `top_logits` {`ids`, `values`} (top 16, ties by id) plus all 512 `logits`
  of the turn's first decode step. Logits are XNNPACK's (the engine's CPU path).

Cases: text (`text_three_turns`, `text_system`), one image (`image_apple`, `image_rect`, `image_70`,
`image_text_first`, `image_blob`, `image_second_turn`), two images, audio (`audio_speech`, `audio_wonderful` (24 kHz),
`audio_10s`, `audio_blob`), image + audio in both orders, seeded sampling (`sampled_image_top_k_seed_7`,
`sampled_audio_top_p_seed_42`, `sampled_text_top_k_seed_1`), and errors exactly as the engine reports them:

| case | error |
|---|---|
| `error_missing_image` | `NOT_FOUND: open() failed: <abs path>: No such file or directory` (path is machine-specific) |
| `error_image_not_an_image` (a WAV as image) | `INVALID_ARGUMENT: Failed to decode image. Reason: unknown image type` |
| `error_audio_not_audio` (a PNG as audio) | `UNKNOWN: ... Failed to initialize miniaudio decoder, error code: -10` |
| `error_context_overflow` | turn 2 and 3: `RESOURCE_EXHAUSTED: Not enough space left in the context window for the input: 163 tokens in the context + 114 input tokens >= 256 max number of tokens.` (the failed turns leave the token count at 163) |
| `error_image_without_vision_backend` | `INVALID_ARGUMENT: Vision executor should not be null, please TryLoadingVisionExecutor() first.` |
| `error_audio_without_audio_backend` | `INVALID_ARGUMENT: Audio executor should not be null, please TryLoadingAudioExecutor() first.` |

Error strings carry the Python binding's prefix (`litert_lm_conversation_send_message failed with status ...`);
compare the status code and the message after it. A failed preprocessing step leaves the token count unchanged.
