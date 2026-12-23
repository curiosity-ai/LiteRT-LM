# Gemma 4 12B-style test model (merged patches, raw PCM audio) and engine goldens

`multimodal_gemma4_merged_test.litertlm` (1.0 MB) is the Gemma 4-style model of `../multimodal_gemma4` with the two
switches of the Gemma 4 12B layout, `merge_patches: true` and `skip_mel_spectrogram_extraction: true`, which upstream's
engine (`litert-lm-api` 0.21.0, CPU) runs end to end. `multimodal_gemma4_merged.json` holds the conversations the engine
produced on it. Both are generated; do not edit them by hand:

```bash
FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . gemma4_merged \
    dotnet/tests/golden/multimodal_gemma4_merged/multimodal_gemma4_merged_test.litertlm
cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_multimodal_gemma4_golden.py \
    /path/to/repo gemma4_merged /path/to/repo/dotnet/tests/golden/multimodal_gemma4_merged/multimodal_gemma4_merged.json
```

## Differences to the Gemma 4-style model

Metadata: `gemma4 { ... merge_patches: true skip_mel_spectrogram_extraction: true }` (other fields, tokenizer ids,
template, LLM and embedders as in `../multimodal_gemma4/README.md`; other random weights, seed 20261231).

Vision: with `merge_patches` the patchifier emits each 3x3 group of 16x16 patches as one row, `images` [1, T, 6912], and
`positions_xy` [1, T, 2] in merged-grid coordinates. The encoder's signatures `vision_4` / `vision_16` take T = 4 / 16
rows and give one token per row, `features` [1, T, 16] = `tanh(patch @ W + b + pos_x[x] + pos_y[y])` (padding rows,
position -1, are zero); the adapters `vision_adapter_4` / `vision_adapter_16` project to the model dimension. The
vision executor's shrink factor is 1.

Audio: `CreateDefaultGemma4Config(skip_mel_spectrogram_extraction = true)` frames the PCM samples into 640-sample frames
(hop 640, semicausal padding) without a spectrogram, `[1, F, 640]`. `tf_lite_audio_encoder_hw`: `src_inputs`
[1, 32, 640], `mask` [1, 32] -> `features` [1, 32, 16] (one token per frame), `mask_out` [1, 32]; `tf_lite_audio_adapter`
and `tf_lite_end_of_audio` / `tf_lite_end_of_vision` as before.

## multimodal_gemma4_merged.json

The format of `../multimodal/README.md`: the common Gemma 4 / generic cases (text, images, audio, image + audio,
sampling, errors) and the visual token budgets 4, 9 and 16. Executor runs are recorded for `image_apple`,
`audio_wonderful`, `image_and_audio` and `image_budget_4` only (to keep the file small).
