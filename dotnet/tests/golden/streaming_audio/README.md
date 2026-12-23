# Streaming-audio test model and engine goldens

`streaming_audio_test.litertlm` (541 KB) is a tiny text + audio model with `llm_model_type { generic_model }` (audio
only: `<aud>` placeholders, `<audio_start>` before and an audio end after each audio, the 64-bin log-mel config of
`../multimodal_generic`) and a **streaming** audio encoder. `streaming_audio.json` holds what upstream's engine
(`litert-lm-api` 0.21.0, CPU) produced on it. Both are generated; do not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . streaming \
    dotnet/tests/golden/streaming_audio/streaming_audio_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_streaming_audio_golden.py \
    /path/to/repo /path/to/repo/dotnet/tests/golden/streaming_audio/streaming_audio.json
```

## Sections

| data type / `model_type` | content |
|---|---|
| `tf_lite_prefill_decode`, `tf_lite_embedder`, `tf_lite_per_layer_embedder` | the Gemma 3n-style LLM (`../multimodal/README.md`), KV cache 1024 |
| `tf_lite_audio_encoder_hw` | `src_inputs` [1, 32, 64], `segment_mask` [1, 32] bool, `prev_state_0` [1, 16], `feature_state_0` [1, 8] -> `features` [1, 8, 16], `mask` [1, 8] bool, `prev_state_0`, `feature_state_0` |
| `tf_lite_audio_adapter` | `features`, `mask` -> `mm_embedding` [1, 8, 32] |
| `tf_lite_end_of_audio` | constant embedding of the audio end |

The encoder has a `prev_*` input, so the audio executor treats it as streaming: 32-frame windows, overlap 8 (the size of
`feature_state_0`), stride 24; the first chunk of a stream is preceded by 8 masked frames. Outputs named like inputs are
swapped into the inputs after each chunk, so `prev_state_0` is a recurrent state:
`features[k] = tanh(mean(frames 4k..4k+3) @ W + b + prev_state @ U)` for the valid tokens (k >= 2 and frame 4k
unmasked), `prev_state' = tanh(mean(valid features) @ V + prev_state / 2)`.

## streaming_audio.json

Every conversation of an engine with an audio backend has the audio modality on (the C API's
`EnableConfiguredModalities`), so its session gets its own streaming context; the state carries over between the turns
of a conversation (`audio_across_turns`: the same audio takes 92 tokens in the first turn and 89 in the third, without
the first-chunk padding), is switched with the LLM context between conversations (`two_conversations_interleaved`:
`b` replays `a`), is cloned with the conversation and starts fresh after the only session closed. A case is a list of
steps on named conversations: a message (format of `../multimodal/README.md`), `{"clone": [source, new]}` or
`{"close": name}`.

After `Conversation.clone()` the original session shares its processed context with the clone
(`SharedProcessedContext`): `clone_continues_the_stream` continues the clone, then the original, whose next prefill
reuses the tokens its clone processed meanwhile that match its input (its prefill runs start two positions later) and
separates it from the clone, then the clone again.
