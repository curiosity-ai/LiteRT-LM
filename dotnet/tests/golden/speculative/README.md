# Speculative decoding (MTP) test model and engine goldens

`speculative_test.litertlm` (0.7 MB) is a tiny text-only model with an MTP drafter section that upstream's engine
(`litert-lm-api` 0.21.0, CPU) runs with speculative decoding. `speculative.json` (26 KB) holds the conversations the engine
produced on it with speculative decoding on, off and adaptive, greedy and sampled, with and without lenience. Both are
generated; do not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_mtp_test_model.py . \
    dotnet/tests/golden/speculative/speculative_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_speculative_golden.py \
    /path/to/repo /path/to/repo/dotnet/tests/golden/speculative/speculative.json
rm -f /path/to/repo/dotnet/tests/golden/speculative/*.xnnpack_cache
```

## Sections

| data type / `model_type` | content |
|---|---|
| `LlmMetadataProto` | stop tokens 1, `<\|end\|>` and the two-token sequence `del` `del`, `max_num_tokens: 512`, `generic_model`, a generic chat template |
| `SP_Tokenizer` | SentencePiece BPE, 512 pieces |
| `tf_lite_prefill_decode` | the Gemma 3n-style test LLM (embedding inputs, per-layer embeddings, 2 layers, KV cache of 512): `prefill_{8,32,128}`, `decode` (also returns `activations` [1, 1, 32]), `verify` (W = 4) and `verify_2` (W = 2): the inputs of a prefill of W tokens, outputs `logits` [1, W, 512] and `activations` [1, W, 32] |
| `tf_lite_embedder`, `tf_lite_per_layer_embedder` | token and per-layer embeddings |
| `tf_lite_mtp_drafter` | one signature `mtp_drafter`: `activations` [1, 1, 64] (token embedding ++ base activation), `input_pos` [1], `mask` [1, 1, 1, 512], the base model's `kv_cache_{k,v}_{0,1}` (read only) -> `logits` [1, 1, 512], `projected_activations` [1, 1, 32] |

The drafter drafts 3 tokens per round (the verify width minus one). Its logits favour the token it was given plus an
attention read of the base model's layer-0 KV cache, so greedy rounds mostly reject the drafts; lenience accepts more.
The `del` `del` stop sequence can end a turn in the middle of a round.

## Cases

Each case lists the engine's and the session's `SpeculativeDecodingConfig` (the session inherits the engine's mode and
lenience when unset), the sampler, the output token limit, and per turn the message, the streamed chunks (a speculative
round emits all its tokens in one chunk), the reply, the finish reason, the token count and the turn's executor stats
(`mtp_rounds`, `mtp_num_draft_tokens`, `mtp_num_accepted_tokens`, `mtp_emitted_tokens`, `mtp_lenient_accepted_tokens`,
`plain_steps`, ...; latencies dropped). Greedy cases also record `plain_replies`, the replies with speculative decoding
off: greedy speculative decoding gives the tokens of plain decoding.

- `greedy_engine_on` / `_off`, `greedy_session_on`, `greedy_engine_on_session_off`: where the mode comes from.
- `greedy_adaptive` (`timing_dependent`: the gating policy reads wall-clock latencies, so only the replies are compared).
- `greedy_max_output_10`: rounds cut at the output limit.
- `greedy_lenience_0_5` (seed 11), `greedy_lenience_1`: lenient acceptance (the session's `DraftVerifierLenience` stream).
- `sampled_top_k_seed_3`, `sampled_top_p_seed_42`, `sampled_lenience_0_3_seed_5`, `sampled_off_seed_3`: speculative
  sampling (the draws of the `Sampling` and `DrafterLenience` streams must match upstream's exactly).
- `greedy_context_limit` (`max_num_tokens: 64`): the second turn finds the context full; upstream ends it with
  "Max number of tokens reached, the context window is full." (the Python binding ends the stream without chunks).

`SpeculativeGoldenTests` replays every case and compares chunks, replies, token counts, finish reasons and stats; the
C# port matches all of them exactly.
