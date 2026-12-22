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

- [ ] `Tokenizer` interface (`TextToTokenIds`, `TokenIdsToText`, `TokenToId`, bos/eos, merged byte tokens)
- [ ] SentencePiece tokenizer (unigram + BPE, normalizer, byte fallback) — port or reuse, validated token-for-token
- [ ] HuggingFace tokenizer (tokenizer.json: BPE / WordPiece / Unigram, pre-tokenizers, normalizers, decoders)
- [ ] `BufferedStreamingDetokenizer` (incomplete UTF-8 across tokens)
- [ ] Ported tokenizer tests + golden tokenization vs `litert-lm-api` on the testdata models

## Phase 3 — components

- [ ] `SamplerParameters` util, `RandomState`, `sampling_uniforms`
- [ ] `sampling_cpu_util` (TopK, TopP, softmax with temperature) + `TopPCpuSampler`
- [ ] `scoring_cpu_util`
- [ ] `StopTokenDetector`
- [ ] `PromptTemplate` (jinja chat templates; upstream uses minja) and the noop template
- [ ] `ModelResources` (litert_lm, task, hf_dir, streaming)
- [ ] `EmbeddingLookup` (text embeddings from a TFLite embedder section)
- [ ] Constrained decoding (llguidance) — later
- [ ] LoRA manager — later

## Phase 4 — executor (runtime/executor)

- [ ] `LlmExecutorSettings`, io types, processed tokens, `ExecutorStats`
- [ ] `LlmLiteRtCompiledModelExecutor` on the C# `CompiledModel`: prefill / decode signatures,
      KV cache buffers (`llm_litert_compiled_model_cache_utils`), input/output buffer binding
- [ ] Magic-number configs helper, model signature utils
- [ ] `FakeLlmExecutor` (used by engine/session tests)
- [ ] Golden test: logits for a fixed prompt on `checksum_fake_lm*.tflite` / `fake_gemma4.litertlm`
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
