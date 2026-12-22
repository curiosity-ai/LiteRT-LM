# LiteRT-LM C# port — to-do

Phases follow the dependency order of the runtime. Check items as they land;
add discovered work. See `CLAUDE.md` for conventions.

## Phase 0 — scaffold

- [x] `dotnet/` solution, `Directory.Build.props`, `nuget.config` with a local package source
- [x] `pack-litert.sh`: build the C# LiteRT port (curiosity-ai/LiteRT) into `artifacts/packages`
- [x] `build.sh` (SDK install, pack, build, test)
- [x] Protos compiled in place from `runtime/proto` (Google.Protobuf + Grpc.Tools)
- [ ] CI on Azure DevOps (set up later; needs the LiteRT checkout or published packages)

## Phase 1 — container (schema/core)

- [x] Header schema reader generated from `litertlm_header_schema.fbs`
- [x] `ReadHeaderFromLiteRTLM` (path / stream / buffer) with `ReadHeaderOptions.verify` checks
- [x] Section readers: TFLite model (memory-mapped section, `FlatBufferModel.BuildFromFile(path, offset, length)`
      added to the LiteRT port), SP tokenizer, LlmMetadata, binary data, zlib HF tokenizer json, `ReadAny*`
- [x] Ported `litertlm_read_test.cc` (core cases)
- [ ] Remaining `litertlm_read_test.cc` cases (header move semantics are C++-only; model-builder round trips)
- [ ] `litertlm_writer` / `litertlm_builder` (packing tool) — low priority
- [ ] `TFLiteWeights` sections (external weights for a TFLite section)

## Phase 2 — tokenizers (runtime/components/tokenizer, support/tokenizer)

- [x] `Tokenizer` interface (`TextToTokenIds`, `TokenIdsToText`, `TokenToId`, `MergeTokenIds`, `TokenIdsToTexts`)
- [ ] `Tokenizer.TokenIdsToTensorBuffer` / `TensorBufferToTokenIds` (with the executor)
- [x] SentencePiece port (`Tokenizer/SentencePiece/`, from SentencePiece 0.2.3 + LiteRT-LM's `sentencepiece.patch`):
      unigram (Viterbi `EncodeOptimized`), BPE (libstdc++ heap order for ties), char, word; normalizer with the
      precompiled Darts charsmap; byte fallback; decoder. Token-for-token equal to the sentencepiece wheel and the
      engine on `sentencepiece.model` (unigram + NFKC), `gemma3_sentencepiece.model` (BPE, byte fallback,
      user-defined symbols) and `fake_gemma4.litertlm` (goldens: `tools/golden/make_tokenizer_golden.py`)
- [x] `SentencePieceTokenizer` + ported `sentencepiece_tokenizer_test.cc`
- [ ] SentencePiece NBest / sampling encodings, extra options (bos/eos/reverse) — not used by LiteRT-LM
- [ ] HuggingFace tokenizer (tokenizer.json: BPE / WordPiece / Unigram, pre-tokenizers, normalizers, decoders)
- [ ] `BufferedStreamingDetokenizer` (incomplete UTF-8 across tokens)
- [ ] Ported `tokenizer_test.cc`, `buffered_streaming_detokenizer_test.cc`, `huggingface_tokenizer_test.cc`
- Note: the engine's Python binding passes text as C strings, so engine goldens stop at the first NUL; the
  sentencepiece-wheel goldens cover NUL bytes

## Phase 3 — components

- [x] `SamplerParameters` util, `RandomState`, `sampling_uniforms`: libstdc++'s `minstd_rand0`
      (`std::default_random_engine`), `generate_canonical<double, 53>` and `mt19937_64` reproduced bit-exactly
      (reference values from g++ 13 in `SamplingTests`)
- [x] `sampling_cpu_util` (TopK, TopP, softmax with temperature) + `TopPSampler`; libstdc++ `std::sort` /
      heap algorithms reproduced (`Internal/StdAlgorithms.cs`) so ties resolve like upstream
- [ ] `sampler_factory` (CPU only for now; GPU / WebGPU / Metal top-k samplers later)
- [ ] k > 1024 top-k: upstream's `std::nth_element` order is implementation defined (port returns sorted ids)
- [ ] `scoring_cpu_util`
- [ ] `StopTokenDetector`
- [ ] `PromptTemplate` (jinja chat templates; upstream uses minja) and the noop template
- [ ] `ModelResources` (litert_lm, task, hf_dir, streaming)
- [ ] `EmbeddingLookup` (text embeddings from a TFLite embedder section)
- [ ] Constrained decoding (llguidance) — later
- [ ] LoRA manager — later

## Phase 4 — executor (runtime/executor)

- [x] `ProcessedTokens` + ported `llm_executor_processed_tokens_test.cc`
- [ ] `LlmExecutorSettings`, io types, `ExecutorStats`
- [x] `LlmLiteRtCompiledModelExecutor` (static, CPU, token inputs) on the C# `CompiledModel`: signature
      detection, prefill work groups, pending-token flow, causal masks, kInplace / kPingPong `LitertState`,
      greedy and sampled decode, `DecodeLogits`, `SetCurrentStep`, `Reset`; runs `fake_gemma4.litertlm`
- [ ] Executor: embeddings / per-layer embeddings, mRoPE, LoRA, local (sliding-window / ring-buffer) masks from
      `ExecutorMetadata`, several output heads, dynamic-shape (`LlmLiteRtCompiledModelExecutorDynamic`) models
- [ ] `CompiledModel.Run(name map)` allocates per call (LINQ); add a cached binding path for the decode loop
- [ ] Magic-number configs helper, model signature utils
- [ ] `FakeLlmExecutor` (used by engine/session tests)
- [x] Session goldens recorded from the engine (`tools/golden/make_session_golden.py` → `tests/golden/session/`):
      greedy, seeded top-k / top-p decode text, text scoring on `fake_gemma4.litertlm`
- [ ] Executor-level golden test against those (needs the session port)
- [ ] Speculative decoding (MTP drafter, verifier) — later
- [ ] Vision / audio executors — later

## Phase 5 — engine, session, conversation

- [ ] `EngineSettings` / `SessionConfig`, engine factory, `Engine.CreateSession`
- [ ] `Session`: `RunPrefill`, `RunDecode` (sync + streaming), `RunTextScoring`, cancellation
- [ ] Golden test: greedy decode text and tokens on `fake_gemma4.litertlm` vs `litert-lm-api` 0.21.0
- [ ] `Conversation` (messages, chat template, tool use parsing)
- [ ] `litert_lm_main`-style CLI and a benchmark (prefill / decode tokens per second vs upstream)

## Phase 6 — accelerators and modalities

- [ ] GPU executor via `LiteRT.Gpu` (needs a real GPU to validate)
- [ ] Vision and audio preprocessing + executors
- [ ] Embedding engine
