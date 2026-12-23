# Constrained decoding goldens

Generated files; do not edit by hand.

- `gemma4_like_sentencepiece.model`: Gemma 4-like SentencePiece BPE model for the port of `llg_fc_tool_calls_test.cc`
  (upstream's `gemma4_sentencepiece.model` is not in this checkout): Gemma 4's control tokens at the ids the test uses
  (`<eos>` 1, `<|tool_call>` 48, `<tool_call|>` 49, `<|tool_response>` 50, `<tool_response|>` 51, `<|"|>` 52,
  `<|channel>` 100, `<channel|>` 101, `<|turn>` 105, `<turn|>` 106).
  `python dotnet/tools/golden/make_gemma4_like_tokenizer.py dotnet/tests/golden/constrained_decoding/gemma4_like_sentencepiece.model`
  (needs `sentencepiece`; rebuilds differ only in the trainer spec's temporary input path).
- `gemma4_tools_test.litertlm` (591 KB): the `gemma4` test model of `../multimodal_gemma4` with Gemma 4's tool tokens
  (`<|tool>`, `<tool|>`, `<|tool_call>`, `<tool_call|>`, `<|tool_response>`, `<tool_response|>`, `<|"|>`, ids 15..21)
  and the thought channel (`<|channel>thought\n` / `<channel|>`) in its metadata:
  `FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . gemma4_tools dotnet/tests/golden/constrained_decoding/gemma4_tools_test.litertlm`
- `constrained_decoding.json`: replies (the engine's raw message JSON without `executor_stats`) and token counts, or the
  engine's errors, of conversations with response formats and tool choices on the test models (litert-lm-api 0.21.0):
  `cd /tmp && /path/to/lmvenv/bin/python -I /path/to/repo/dotnet/tools/golden/make_constrained_decoding_golden.py /path/to/repo /path/to/repo/dotnet/tests/golden/constrained_decoding/constrained_decoding.json`
