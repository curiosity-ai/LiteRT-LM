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
- [x] Remaining `litertlm_read_test.cc` cases (`LitertlmReadVerifiedHeaderTests`, one test per upstream case: the
      verified-header cases, ReadVerifiedHeaderAcceptsFilesOfTheModelBuilder on the three schema test files), plus round
      trips of files written by the writer and the builder ports through the section readers and `LitertLmLoader`. Not
      ported: HeaderBufferConstructorAndMove and the move checks of ReadVerifiedHeaderReturnsWhereTheHeaderEnds (C++ move
      semantics). Port bug found: `LitertlmHeader.Read(ReadOnlySpan<byte>)` threw ArgumentNullException on an empty span
- [x] `litertlm_writer` (`LiteRT.LM.Builder/LitertlmWriter.cs`, port of schema/core/litertlm_writer.{h,cc} and the
      CreateKeyValuePair templates of litertlm_header.h; `Util/ScopedFileIo.cs` ports runtime/util/scoped_file_io with
      `ScopedFile.OpenWritable`): all 23 litertlm_writer_test.cc cases and the 13 scoped_file_io_test.cc cases, plus
      byte-for-byte equality with upstream's writer on 7 cases (`tools/golden/litertlm_writer_golden`: the unmodified
      litertlm_writer.cc compiled with small absl / ScopedFile shims and flatbuffers 2.0.8). The header is built with
      Google.FlatBuffers in the field order of flatc's C++ Create functions (`LitertlmHeaderBuilder`)
- [x] `litertlm_builder` (python/litert_lm_builder: `LitertLmFileBuilder`, `LitertlmPeek`, `LitertlmCore`,
      `LitertlmBuilderCli`; tools `tools/litertlm_builder` and `tools/litertlm_peek`): sections from files, metadata
      protos in binary or text format (`TextFormat`: a port of Python protobuf's text_format printer and parser, Any
      expansion included), TF-free / prefixed / proto-enum model types with pending resolution, backend constraints,
      validate_metadata, TOML configurations (`Toml`, a TOML 1.0 reader standing in for tomllib), SHA-256 per section,
      the TFLiteWeights min_runtime_version bump, peek / unpack / pack. Ported: litertlm_builder_test.py (112 cases),
      litertlm_peek_test.py, litertlm_core_test.py, litertlm_builder_cli_test.py (in process). Goldens from upstream's
      builder (`tools/golden/make_litertlm_builder_golden.py`, recipes in `tests/golden/litertlm_builder/cases.json`):
      the port writes the same bytes on 8 recipes (SOURCE_DATE_EPOCH and a uuid fixed), prints the same peek output and
      unpacks the same files on them and on 4 repository .litertlm files, and its text format prints / parses 6 text
      protos like Python protobuf. Weight externalization (2026-12-24): `ExternalizeTfliteFlatbuffer`
      (externalize_tflite_flatbuffer.py: externalize, collect_external_weight_digests, redirect_external_weights) on
      the FlatBuffers C# object API of LiteRT's schema.fbs (`Generated/TfliteSchema.g.cs`, `tools/gen_tflite_schema.sh`
      with flatc 25.2.10; absent vectors unpack to null like Python's None), `_externalize_sections` /
      `_dedupe_external_weights` in `Build`, `DefaultWeightsInModelGraph` false as in OSS upstream;
      externalize_tflite_flatbuffer_test.py ported (23 of 25 tests, 29 cases; the 2 others test Python's numpy
      paths) and the builder / CLI cases that mocked the externalizer run it. Validated against upstream's Python externalizer on the repository's 56 .tflite files (threshold 256, and
      16 with MoE weights) and a 0.6B LLM: same weight blobs byte for byte, same models after a Python object-API
      repack (the C# object API lays out the FlatBuffer in another order, so model bytes differ); unpack + `pack` of 6
      .litertlm files, and a TOML whose embedder and decoder share payloads (deduplicated), give the same sections,
      summaries and dumped files as upstream's builder, and upstream's runtime (litert-lm-api 0.21.0) generates the same text from the
      port's externalized LLM file as from the original. Deviation: tokenizer.json is compressed with
      .NET's zlib (zlib-ng), whose deflate bytes differ from CPython's zlib (the section decompresses to the same JSON)
- [x] `TFLiteWeights` sections (external weights for a TFLite section): `ExecutorUtils.GetExternalWeightResources` /
      `SetExternalWeightOptions` / `GetExternalBufferGroupNames` (group `tflite_weights` = the model's own section,
      `tflite_weights:<model_type>` = another model's), handed to LiteRT's new `Options.SetExternalWeightScopedFile`
      (+ `SetWeightInMemoryMap`) by the LLM executor (prefill / decode, MTP drafter with its own options), vision,
      audio and embedding executors and `InitializeEmbeddingLookups(env, resources)` (`ExternalWeightConfig` for the
      text / per-layer embedders and end-of-multimodal models). The executors and the engine take the `ModelResources`
      (`resources:` parameter). Ported: the GetExternalWeightResources_* / SetExternalWeightOptions /
      InitializeEmbeddingLookupsEndOfMultiModalTest cases of litert_compiled_model_executor_utils_test
      (`ExecutorExternalWeightsTests`), the 3 Dynamic CreateExecutorTest_*ExternalWeights* cases (`ExecutorDynamicTests`;
      `ModelResourcesLitertLm` is no longer sealed for upstream's ExternalWeightsModelResources), the 3 embedding lookup
      cases (CreateWithExternalWeightScopedFile, CreateWithWeightInMemoryMap, CreateWithEndOfMultiModalExternalWeights;
      model from `tools/golden/make_external_weight_models.py`), a non-streaming counterpart of the embedding
      engine's external-weights case on test_embedding_external_weights.litertlm, and engine goldens on
      test_lm_tflite_weights.litertlm (prefill / decode, embedder and MTP drafter weights in TFLiteWeights sections,
      `tflite_weights:tf_lite_embedder` shared): 36 session cases (`make_session_golden.py`) and greedy decodes with
      speculative decoding off / on (`make_external_weights_speculative_golden.py`) match the engine exactly
      (`TfLiteWeightsSessionGoldenTests`; file-backed counterparts of engine_advanced_impl_test's streamed cases). Port note: `ScopedFile.Duplicate`
      reopens the path. Not ported: litert_util's `ModelHasExternalWeights` (only the Web's streaming upgrade
      uses it); test_lm_external_weights.litertlm names its group `weights.bin`, which
      upstream's GetExternalWeightResources skips too, so it is only covered by the section checks

## Phase 2 — tokenizers (runtime/components/tokenizer, support/tokenizer)

- [x] `Tokenizer` interface (`TextToTokenIds`, `TokenIdsToText`, `TokenToId`, `MergeTokenIds`, `TokenIdsToTexts`)
- [x] `Tokenizer.TokenIdsToTensorBuffer` / `TensorBufferToTokenIds` (in `Tokenizer.cs`, with tokenizer_test.cc's
      TextToTensorBuffer / TensorBufferToTokenIds cases in `TokenizerTests`; checked off 2026-12-24)
- [x] SentencePiece port (`Tokenizer/SentencePiece/`, from SentencePiece 0.2.3 + LiteRT-LM's `sentencepiece.patch`):
      unigram (Viterbi `EncodeOptimized`), BPE (libstdc++ heap order for ties), char, word; normalizer with the
      precompiled Darts charsmap; byte fallback; decoder. Token-for-token equal to the sentencepiece wheel and the
      engine on `sentencepiece.model` (unigram + NFKC), `gemma3_sentencepiece.model` (BPE, byte fallback,
      user-defined symbols) and `fake_gemma4.litertlm` (goldens: `tools/golden/make_tokenizer_golden.py`)
- [x] `SentencePieceTokenizer` + ported `sentencepiece_tokenizer_test.cc`
- [x] SentencePiece NBest / sampling encodings and extra options (2026-12-24), from sentencepiece 0.2.2 (the version
      upstream pins in WORKSPACE / cmake; the port's earlier files were read from 0.2.3, which matches 0.2.2 in what they
      port): `SetEncodeExtraOptions` / `SetDecodeExtraOptions` (bos, eos, reverse, unk / unk_piece, in order; also on
      empty input; an invalid option keeps the ones before it), `NBestEncode` / `NBestEncodeAsPieces` /
      `NBestEncodeWithScores`, `SampleEncode` / `SampleEncodeAsPieces` (nbest_size < 0: the lattice's
      forward-filtering backward-sampling, 0 / 1: the best, > 1: one of the n best by exp(alpha * score); BPE-dropout
      for BPE), `SampleEncodeAndScore` (with and without replacement, include_best), `CalculateEntropy`, `DecodePieces`,
      the unigram `Lattice` (`UnigramLattice.cs`: Viterbi, forward algorithm, entropy, A* / Gumbel n-best with
      libstdc++'s priority_queue order, Sample) and `SentencePieceRandom` (SetRandomGeneratorSeed). Goldens from the
      sentencepiece 0.2.2 wheel (`tools/golden/make_sentencepiece_sampling_golden.py`, `SentencePieceSamplingTests`):
      extra options, n-best ids / pieces / scores, entropies, BPE with alpha 0 / 1 exactly; sampled distributions
      against the exact ones (from the n-best enumeration) and the wheel's empirical frequencies; sample scores equal
      the wheel's for the same segmentation. Deviations: upstream's absl::BitGen is salted per process even when
      seeded (two wheel runs with the same seed differ), so sampled draws cannot match upstream; the port samples
      from System.Random, deterministic when seeded (a new seed resets the generators). The SentencePieceText /
      NBestSentencePieceText protos (surfaces, offsets), serialized-proto and parallel APIs are not ported
- [x] HuggingFace tokenizer (`Tokenizer/HuggingFaceTokenizer.cs`, `Tokenizer/HuggingFace/`): a port of what upstream
      uses of the Rust `tokenizers` crate 0.21.0 (through mlc-ai's tokenizers-cpp shim): added vocabulary (leftmost-
      longest matching, lstrip / rstrip / single_word / normalized, ids assigned like `add_tokens`), normalizers
      (NFC/NFD/NFKC/NFKD, Lowercase, Strip, StripAccents, Nmt, Replace, Prepend, ByteLevel, BertNormalizer, Precompiled,
      Sequence), pre-tokenizers (ByteLevel, Split, Digits, Metaspace, Whitespace, WhitespaceSplit, Punctuation,
      BertPreTokenizer, CharDelimiterSplit, UnicodeScripts, Sequence), models (BPE with byte_fallback / fuse_unk /
      ignore_merges / affixes / dropout, WordPiece,
      WordLevel, Unigram), decoders (ByteLevel, Metaspace, Replace, ByteFallback, Fuse, Strip, WordPiece, BPEDecoder,
      CTC, Sequence), truncation / padding. Goldens from the `tokenizers` 0.21.0 wheel on 11 tokenizers (the test
      tokenizer.json, the two `.litertlm` HF sections, and trained ones covering each component family;
      `tools/golden/make_hf_tokenizer_golden.py`), plus the ported `huggingface_tokenizer_test.cc`. `Engine.Create`
      reads `HF_Tokenizer_Zlib` sections; `test_lm_deepseek_metadata_tokenizer.litertlm` tokenizes and greedy-decodes
      like the engine (`HfEngineGoldenTests`)
- [x] HuggingFace tokenizer leftovers: the `Precompiled` normalizer (spm_precompiled's double-array charsmap, per
      grapheme cluster; T5 / ALBERT conversions of the repository's SentencePiece model as goldens, and the published
      t5-small / albert-base-v2 tokenizer.json files checked once against the wheel, not committed), the
      `UnicodeScripts` pre-tokenizer (`tools/gen_hf_unicode_scripts.py` generates the crate's script table), BPE dropout
      (`Random.Shared` draws, uncached like the crate; dropout 1.0 golden). Crate unit tests ported in
      `HfComponentsTests` plus a `components.json` golden (Precompiled.normalize_str / UnicodeScripts over a code
      point sweep). Not ported: precompiled.rs' expansion_followed_by_removal (alignment bookkeeping, which the port
      does not track)
- [ ] HuggingFace tokenizer: Oniguruma regexes run on .NET's engine (supplementary-plane characters are mapped to
      same-category BMP stand-ins; Unicode table versions may differ, as for grapheme clusters in `Precompiled`)
- [x] `BufferedStreamingDetokenizer` (incomplete UTF-8 across tokens)
- [x] Ported `tokenizer_test.cc` (`TokenizerTests`, with a delegate-based stand-in for the gmock tokenizer; the port
      gained `Tokenizer.TokenIdsToTensorBuffer` / `TensorBufferToTokenIds`), `buffered_streaming_detokenizer_test.cc`
      (`BufferedStreamingDetokenizerTests`, 10 of 12: the two `OrphanedContinuationByte*` cases need a lone 0x80 byte
      in the decoded text, which a .NET string cannot hold), `huggingface_tokenizer_test.cc` and
      `sentencepiece_tokenizer_test.cc` (one C# test per upstream case)
- Note: the engine's Python binding passes text as C strings, so engine goldens stop at the first NUL; the
  sentencepiece-wheel goldens cover NUL bytes

## Phase 3 — components

- [x] `SamplerParameters` util, `RandomState`, `sampling_uniforms`: `std::default_random_engine` is libc++'s
      `minstd_rand` (multiplier 48271), as in LiteRT-LM's released binaries (clang + libc++; the `litert-lm-api`
      wheel's seeded draws match it, not libstdc++'s `minstd_rand0`), with `generate_canonical<double, 53>` and
      `mt19937_64` reproduced bit-exactly (reference values in `SamplingTests`; libstdc++'s `minstd_rand0` kept too)
- [x] `sampling_cpu_util` (TopK, TopP, softmax with temperature) + `TopPSampler`; libstdc++ `std::sort` /
      heap algorithms reproduced (`Internal/StdAlgorithms.cs`) so ties resolve like upstream
- [x] libc++'s `std::sort`, `std::nth_element` and heap algorithms (`Internal/LibcxxAlgorithms.cs`, ported from
      LLVM 18's headers), used by the samplers: the released binaries are libc++ builds, and the two libraries order
      ties differently (they disagree on 37-68 of 88 tie-heavy cases). Checked against libc++ 18 on those cases
      (`tools/golden/libcxx_algorithms_golden.cc`, `LibcxxAlgorithmsTests`); the libstdc++ ports stay as a tested
      reference. Not covered: introsort's heap-sort fallback after the depth limit (needs adversarial input)
- [x] `sampler_factory` (`Components/SamplerFactory.cs`: `CreateSampler`, `UpdateOrRecreateSampler`; CPU only: a GPU
      request checks its environment / vocabulary size and falls back to the CPU sampler, as upstream does without a GPU
      sampler) and sampler_factory_test.cc's CPU / UpdateOrRecreateSampler cases (`SamplerFactoryTests`); `TopPSampler`
      exposes `ComputeExactLogProbs`
- [ ] GPU / WebGPU / Metal top-k samplers (top_k_*_sampler, their C API tests, sampler_factory_test's GPU cases,
      sampler_factory_failed_dlopen_test)
- [x] k > 1024 top-k: libstdc++ `std::nth_element` (introselect) reproduced; `Sort` / `NthElement` checked against
      g++ 13 results on tie-heavy inputs (`tools/golden/std_algorithms_golden.cc`)
- [x] `StopTokenDetector`
- [x] `scoring_cpu_util` (`ComputeLogLikelihood`); libstdc++ `nth_element` reproduced (k = vocab keeps id order)
- [x] `PromptTemplate` (`Components/PromptTemplate.cs`): upstream renders chat templates with the Rust minijinja 3.1.0
  crate (`runtime/components/rust/minijinja_template.rs`); the port is a C# minijinja (`Components/Jinja/`: lexer,
  parser, tree-walking interpreter, value model, builtin filters / tests / globals, `meta.rs` for undeclared
  variables) with upstream's environment (trim_blocks, lstrip_blocks, keep_trailing_newline, strftime_now,
  raise_exception, tojson, lstrip / rstrip, `none` test, `map.get`) and `EditTemplateForMinijinja`. Validated against
  `tools/golden/jinja_golden` (upstream's Rust environment built against minijinja 3.1.0): all 23 chat templates in
  the repository under 8 conversations each plus 86 feature snippets render identically, including error messages and
  undeclared variables (`tests/golden/jinja`); `prompt_template_test.cc` is ported and passes.
- [x] Jinja leftovers, ported from minijinja 3.1.0 with the features upstream compiles (json, preserve_order, serde +
  defaults; no urlencode, so `urlencode` stays an unknown filter like upstream): `groupby` (GroupTuple with
  grouper / list), `indent`, `format` (formatting.rs printf style, `JinjaFormat.cs`: exact Rust float / integer
  formatting with round half to even), `pprint` / `debug` (`{:#?}` with PadAdapter, debug() dumps the State like
  upstream, function type names as in crate `minijinja_template`), auto escaping (`JinjaAutoEscape`: the template
  name's default_auto_escape_callback, `{% autoescape %}`, write_escaped html / json with json.rs's writer
  `JinjaJson.cs`, safe captures of set / filter blocks, macros, call blocks, recursive loops and super(), markup
  concatenation for `~` / `+`, safety-aware join / replace / escape / format), multi-template tags over the
  environment's template store (`include` with choices / ignore missing, `import`, `from ... import`, `extends` with
  block stacks, `super()`, `self.block()`, required / scoped blocks; PromptTemplate's environment holds "template",
  which can include, import or extend itself). Validated by new goldens (`tools/golden/make_jinja_golden.py`, 99 new
  snippets) and by minijinja's own test_vm inputs (`tests/golden/jinja/minijinja_engine.json`: 196 of its 212
  `tests/inputs` with their refs/ templates rendered by upstream's environment; 16 skipped: strict undefined,
  line statements, test_vm's get_args / one_shot_iterator), plus tests/test_format_filter.rs (16 tests) and the
  indent / safety / groupby / format cases of tests/test_filters.rs (`JinjaFormatFilterTests`, `JinjaFilterTests`)
- [x] Port bugs the engine tests found and fixed: integers are now exact in i128::MIN..=u128::MAX (WideInt; was
  Int128), macros take closures like minijinja (enclosed values at definition, the frame's later stores; `caller`
  only for macros that reference it; `name` / `arguments` / `caller` attributes; arguments assigned last to first;
  duplicate argument and backticked unknown-kwarg errors), unpacking errors (`cannot unpack`, strings / none don't
  unpack), loop recursion over non-iterables, title / capitalize (final sigma, titlecase mappings), round (ties to
  even on the exact value, directed rounding, negative precisions), int / float string parsing (Rust's grammar,
  inf / nan), divisibleby by zero, the arity of tests, expression descriptions in call block errors
- [x] Noop prompt template (`prompt_template_noop.cc`: `PromptTemplate.CreateNoop`, Unimplemented Apply /
  GetUndeclaredVariables, unedited source) and prompt_template_noop_test.cc (`PromptTemplateNoopTests`; the move /
  moved-from steps have no counterpart)
- [x] Conversation's fallback for templates whose Apply is Unimplemented (conversation.cc's `ApplyFallbackPromptTemplate`:
  the session config's prompt templates, Gemma 3 / Gemma 4 turn markers for unset roles, image / audio markers) and
  conversation_lite_test.cc (`ConversationLiteTests`, the lite build's template as `PromptTemplate.CreateNoop`). Fixed on
  the way: `SessionConfig.LlmModelType` (GetLlmModelType, filled from the metadata by MaybeUpdateAndValidate), which the
  conversation's data processor config and the fallback read (the port read the metadata's). Not ported: the lite
  test's checks of the lite build variants (huggingface_tokenizer_noop, parser_utils_lite,
  model_data_processor_factory_lite): the port links the full build only
- [x] `ModelResources` (`Components/ModelResources*.cs`: the base class with the model type wire strings, litert_lm,
      task, hf_dir with `ModelResourcesRegistry`, streaming) over the ported `LitertLmLoader`,
      `ModelAssetBundleResources` (zip central directory read by the port), `ModelAssets`, `ScopedFile` /
      `MemoryMappedFile`, `DataStream` and `FileFormatUtil` (`Util/`), and `BuildLiteRtCompiledModelResources`. The
      engine loads its model through them (the registry first, then .litertlm / .task; .task bundles now run in the
      engine), owns them and disposes the models. Ported tests: model_resources_test, model_resources_litert_lm_test
      (not GetTFLiteModelDoesNotCreateEnvironment: LiteRT's log interception), model_resources_streaming_test,
      model_resources_hf_dir_test, litert_lm_loader_test (the log check becomes a check of the NotFound message),
      file_format_util_test. Port notes: .litertlm models are always file-backed in the engine (the LiteRT port's
      buffer-backed models copy); streaming's GetTFLiteModel test model has an empty subgraph (the LiteRT port's Model
      needs one); a file without LlmMetadata still runs with defaults. A real-model check (`RealModelResourcesLitertLm`,
      gated on `LITERT_LM_REAL_MODELS_DIR`) loads Qwen3 0.6B's resources mapped and file-backed
- [x] `EmbeddingLookup` (text embeddings from a TFLite embedder section): see `EmbeddingLookupText` /
      `EmbeddingLookupManager` under Phase 4
- [x] Constrained decoding (llguidance): see "LLGuidance (pure C#)" stage 3
- [x] LoRA (2026-12-24): `LoraData` (`Util/LoraData.cs`: LoRA .tflite files read from a path, a scoped file, memory-mapped
      per tensor, or a caller's buffer; `lora_rank` metadata), `lora_util` (`Util/LoraUtil.cs`:
      `MemoryMappedFileWithAutoAlignment`, `MmapBufferRef` / `BufferRef` / `OwningBufferRef`, `IsLoRAInputName` /
      `IsLoRABufferInputName`, the lora_param_tensor channel range; `MemoryMappedFile.GetOffsetAlignment`), `LoRA`
      (`Components/Lora.cs`: buffers per signature, shared across signatures whose buffer types allow it, zero-filled
      inputs missing from a partial LoRA, InvalidArgument for a LoRA matching none) and `LoraManager`. LiteRT API added
      for it (packages repacked 2026-12-24): `TensorBuffer.Duplicate` / `Get` / `Clear` (reference-counted handles),
      `CompiledModel.GetSignatureKeys` / `GetSignatureInputNames` / `GetSignatureOutputNames` /
      `GetInputBufferRequirements(signature key, input name)`, `FlatBufferModel.VerifyAndBuildFromBuffer(byte*, long)`
      (no copy). Ported tests: lora_util_test, lora_data_test (the 3 load types), lora_test, lora_manager_test (all
      cases; `LoraTests.cs`). The executor, audio executor and engine parts: see "Executor: LoRA" (Phase 4)
- [x] Streamed model loading (2026-12-24): `FileDataStream`, `LitertLmStreamingLoader` (+ `HeaderPreamble`,
      `SectionInfo`), `StreamedWeightsUploader` (`Util/`); `EngineSettings.ModelAssets` (a DataStream asset takes
      `EngineAdvancedImpl::CreateStreamingWeights`: sections read in offset order into `ModelResourcesStreaming`, the
      TFLiteWeights of the embedders / prefill-decode / MTP drafter (CPU) and of enabled vision / audio models read into
      host memory and handed to the compilations as in-memory weight maps; vision / audio settings without the model
      are cleared), `EmbeddingEngineImpl.CreateStreamingWeights` (also from `Create` for DataStream assets; the embedder
      lookups and the text encoder compile as soon as their weights are read), `CompileTextEncoder`'s weights stream,
      `Engine.GetLlmExecutorProperties`. No LiteRT change: upstream uploads streamed weights only on the Web
      (`Options::SetWebWeightUploader`, WebGPU); off the Web `StreamedWeightsUploader::SetOnOptions` does nothing and the
      CPU reads the weights into host memory (`SetWeightInMemoryMap`, already ported). Ported tests: data_stream_test,
      file_data_stream_test, streamed_weights_uploader_test, litert_lm_streaming_loader_test (`DataStreamTests`), the 11
      CreateStreamingWeights cases of embedding_engine_impl_test (`EmbeddingEngineStreamingTests`), the streamed cases of
      engine_advanced_impl_test (`StreamedEngineTests`; not EnableDebuggerDisabled: no debugger in the port), and the
      speculative goldens of test_lm_tflite_weights on a streamed engine. Port notes: the main model on a non-CPU backend
      (compiled by upstream while its weights stream) fails with Unimplemented, like the executor's other non-CPU paths;
      the section order is a stable sort

## Phase 4 — executor (runtime/executor)

- [x] `ProcessedTokens` + ported `llm_executor_processed_tokens_test.cc`
- [ ] `LlmExecutorSettings`, io types, `ExecutorStats`: `ExecutorStats` (with the executor's `GetExecutorStats` /
      `ResetExecutorStats`) and `BenchmarkInfo` / `BenchmarkTurnData` (`Engine/BenchmarkInfo.cs`, io_types_test.cc's
      BenchmarkInfo tests ported) are done. `ExecutorPrefillParams` is complete (2026-12-25: current step, which the
      locked executor uses like resource_manager.cc, cancel flag, maximum prefill length, progress counter recorded
      after each prefill work group / chunk by the CPU executor, the printer) and `ExecutorDecodeParams` prints;
      `RuntimeConfig.TokensPerDecode`; their io_types_test.cc cases ported (`ExecutorIoTypesTests`). Still open, all
      GPU / NPU / custom-backend: `LlmExecutorSettings`' backend config variant (GpuArtisanConfig, GpuConfig, NpuConfig,
      CustomBackendConfig, KvCacheType, the flattened CpuConfig fields) with its printers and llm_executor_settings_test.cc,
      `max_num_images`, `sampler_backend`, `NpuOptions`, the GPU / WebGPU `AdvancedSettings` fields, and
      ExecutorTextData / the vision and audio data printers and Duplicate (the port's ExecutorInputs holds token ids, not
      a TensorBuffer)
- [x] `CreateCompilationOptions` registers LiteRT's gated delta net custom ops (`gated_delta_update`, `gdn_tril_inv`;
      `GatedDeltaNetCustomOps.RegisterGatedDeltaNetCustomOps` in the LiteRT port, checked there against upstream's
      kernels) on the LLM executor's (and MTP drafter's) CPU options (`CompilationOptionsTests`, 2026-12-24)
- [x] With the LiteRT port now lowering `odml.rms_norm` / `odml.swiglu` composites like XNNPACK (default mode), the
      2e-2 near-tie allowance for the test_lm models is gone (2026-12-25): all 103 constrained decoding goldens give the
      engine's replies (the near-tie replay was no longer reached; `ConstrainedDecodingGoldenTests` now requires
      identical replies), and a test_lm session golden (`tests/golden/session/test_lm.json`, make_session_golden.py:
      24 greedy / seeded decodes, 12 text scorings) matches the engine with every text-scoring log-probability bit for
      bit (`SessionGoldenTests`, now checked to 1e-6 on fake_gemma4 too, also bit for bit). The remaining 2e-2 of
      `ExecutorGoldenTests` was exact mode against the wheel's builtin kernels, not the engine (now 0, see below).
- [x] `LlmLiteRtCompiledModelExecutor` (static, CPU, token inputs) on the C# `CompiledModel`: signature
      detection, prefill work groups, pending-token flow, causal masks, kInplace / kPingPong `LitertState`,
      greedy and sampled decode, `DecodeLogits`, `SetCurrentStep`, `Reset`; runs `fake_gemma4.litertlm`
- [x] Executor: embeddings / per-layer embeddings filled by the embedding lookups, multimodal prefills (see "Image /
      audio inputs in the engine")
- [x] Executor: 3D mRoPE (`mrope_pos` [3, T] inputs): `ComputeMropePositions`, the mRoPE runtime state (delta, per-step
      delta / position histories, pending position) through prefill chunks, decode, lazy rollback, `SetCurrentStep`,
      Save / Restore / Clone contexts and Reset. `ExecutorMropeTests`: upstream's static mRoPE executor test (its
      in-code models from `tools/golden/make_mrope_test_models.py`, `tests/golden/executor_mrope`) and the
      `ComputeMropePositions` utils tests pass; the Qwen 4 engine goldens match `mrope_pos` of every run
- [x] Executor: embeddings (and per-layer embeddings) from the inputs when there is no embedding lookup
      (`GetEmbeddingsFromInputs`, `GetPerLayerEmbeddingsFromInputs`, `PopulateLastTokenEmbedding` from the inputs,
      `DecodeLogits(inputs)` with vision / audio embeddings); `ExecutorVisionData` / `ExecutorAudioData` per-layer
      embeddings. No upstream test or engine path covers it (the engine always has an embedder); tested on the fake
      mRoPE LM (`ExecutorMropeTests`)
- [x] Executor: dynamic-shape models (`LlmLiteRtCompiledModelExecutorDynamic`, `LlmLiteRtCompiledModelExecutor.CreateDynamic`;
      the engine picks it with `IsDynamicModel`, `CreateForModel`): `LitertState` dynamic KV dims (`Resize`,
      `SyncShapes`, `ExpandBuffer`), prefill buffers resolved to the prefill length, chunked prefill
      (`PrefillChunkSize`), KV growth by `KvIncrementSize` on decode. The dynamic dimensions are the -1 of
      `CompiledModel.GetInputTensorType` (the model's type, like upstream; the dims_signature workaround is gone since
      LiteRT's types match upstream, packages repacked 2026-12-25). Ported tests: the
      dynamic-shape mRoPE test (`ExecutorMropeTests`, model `fake_dynamic_mrope_lm.tflite`) and the
      `LlmLiteRtCompiledModelExecutorDynamicTest`s on `test_lm_dynamic.litertlm` (`ExecutorDynamicTests`); engine goldens
      `tests/golden/session/test_lm_dynamic.json` (first decoded token of greedy / sampled decodes, text scoring) match.
      Dynamism from `ExecutorMetadata`: the state's dynamic dims come from the metadata's sequence axes
      (MetadataBasedCreate, see local masks). External weights: see TFLiteWeights
- [x] Executor: local (sliding-window / ring-buffer) masks from `ExecutorMetadata`: `ExecutorUtils.GetAttentionMaskParams`,
      `ShouldSkipGlobalCausalAttentionMask`, `FillAttentionMask` / `InitializeAndFillAttentionMask` with token ids (vision
      bidirectional), sliding windows and `RingBufferAttentionMaskMode` (FillRingBufferPrefill / DecodeAttentionMask); the
      executor reads the resources' `ExecutorMetadata` and fills the global and local masks (PrepareAttentionMasks; also
      the verifier's and the MTP draft proposer's masks), and builds its `LitertState` from the metadata's state buffers
      when there is metadata (`MetadataBasedCreate`: global / local KV caches, linear attention; local caches are not
      rewindable and are saved with the context like recurrent state). Ported: the mask cases of
      litert_compiled_model_executor_utils_test (`AttentionMaskUtilsTests`, not FillParallelDrafterAttentionMask: no
      parallel drafter) and the decode / prefill / rewind / restore cases of the checksum fake LM test on all its variants
      including the ring buffer (`ExecutorFakeLmTests`, upstream's FakeLmModelResources with FakeLmRingExecutorMetadata)
- [x] Executor: LoRA (2026-12-24): the LoRA inputs get no buffers of their own (the port's `IsLoRABufferInputName` was
      a "lora_" prefix check: query/key/value/post_w_prime_* inputs got decode buffers and lora_param_tensor stayed zero);
      every graph run (prefill, decode, verify) binds the current context's LoRA (`LoadLoRA` / `UseLoRA` on
      `LlmExecutor`, a `LoraManager` for the decode signature) or `BindZeroLoRABuffers` (zero weights, lora_param_tensor
      channel range, cached per signature); the LoRA id is in the processed context (`CreateNewProcessedContext(lora_id)`,
      cloned / saved / restored with it). The audio executor's `LoadLoRA` / `UseLoRA` (encoder LoraManager on
      "serving_default", UseLoRA(null) rebinds zero buffers and a new lora_param_tensor, Encode binds the LoRA's buffers);
      `AudioExecutorBase` has upstream's contexts / properties / LoRA virtuals and the engine takes any audio executor.
      Engine / session: `SessionConfig.ScopedLoraFile` / `AudioScopedLoraFile`, ResourceManager's LoRA ids
      (`AssignLoraId`, `GetScopedLoraKey` by file identity: statx / fstat / GetFileInformationByHandle through P/Invoke,
      `Engine/ScopedLoraKey.cs`; loads a new file, shares a seen one, retries after a failed load; a session without an
      audio LoRA turns the audio LoRA off); `LlmExecutorSettings.LoraRank`, `AudioExecutorSettings.LoraRank` /
      `SupportedLoraRanks` (unused on CPU). Port notes: upstream's open-source build strips the LLM executor's LoRA
      binding ("internal-only LoRA manager") and its resource manager fails a session LoRA ("Lora is not supported.");
      the litert-lm-api wheel applies it, and the port follows the wheel. Bound buffers are not duplicated per run.
      Ported tests: the TokenInputWithLoraParamTensor variant of FakeLmExecutorTest (all its decode / prefill / rewind /
      restore cases, `ExecutorFakeLmTests`) and of DoesNotVerifyDraftsWithoutSupport, FakeLmLoraParamTensorTest,
      audio's UseLoRANulloptRepopulatesLoRAParamTensor (and the UseLoRA(null) of StreamingEncoder_LoRAInputNotPartOf
      StreamingState), engine_settings_test's SetAndGetScopedLoraFile / SetAndGetAudioScopedLoraFile, execution_manager_test's
      RegisterNewSessionDeduplicatesAudioScopedLoraFiles / RegisterNewSessionRetriesAudioScopedLoraAfterLoadFailure
      (`SessionLoraTests`, with port additions for the LLM LoRA). Goldens vs the engine (`tools/golden/make_lora_golden.py`,
      `tests/golden/lora/test_lm_lora.json`, 29 cases on test_lm_lora.litertlm: greedy / seeded decodes and scoring with
      no / all-ones / all-twos LoRA, five interleaved sessions with different LoRAs, a clone of a LoRA session) match
      exactly (`LoraGoldenTests`). Not recorded: a LoRA whose tensor names match none of the model's inputs, which the
      wheel applies (test_gpu_lora_rank32_f16_all_ones.tflite's GPU names on test_lm_lora) where upstream's lora.cc fails;
      the engine-level `LoraRankConfig` of the Python binding (GPU only)
- [x] Executor: several output heads (2026-12-24): a decode signature whose logits have a batch > 1 gets the decode state
      (decode_state_, `LitertState` of the decode signature with one entry per head; MTP needs one head) and starts with
      output_heads = that batch; `PrepareFirstDecode` broadcasts the processed tokens (`BroadcastTokenCandidates`) and
      the batch-1 state (`LitertState.BroadcastAndCopyFrom`), the first prefill after a decode reduces them to candidate 0
      (`ReduceTokenCandidates`, `SelectAndCopyFrom`); decode takes one input token per head and writes the position of
      every head; prefill takes [1, n] or [heads, n] token ids (`ExecutorInputs.TokenIdsBatchSize`, first row);
      CloneState / RestoreState and the local / recurrent state copies follow the active state's batch size; Reset
      resets both states. Ported: CreateExecutorTest_WithMtpDrafter, MultipleOutput_Decode,
      MultipleOutput_DecodeLogits_EmptyInputs / _ValidInputs and the 8 LlmLiteRtCompiledModelExecutorLinearAttentionTest
      cases of llm_litert_compiled_model_executor_test (`ExecutorMultipleOutputTests`, magic_test_decode_batch /
      magic_test_none with upstream's TfLiteModelResources). Goldens: every head's logits against upstream's TFLite
      interpreter (`tools/golden/make_multi_head_golden.py`, XNNPACK to 1e-5 and builtin kernels bit for bit: greedy
      decodes, per-head input tokens, a prefill after them, which continues from head 0 one position past the last decode
      like upstream's executor), and a session with 11 candidates on the executor. Not ported: the
      SamplerInputHandlingResetTest cases (samplers that handle the decode input). No upstream engine golden: the
      testdata .litertlm models all decode one head, and litert-lm-api has no num_output_candidates
- [x] `CompiledModel.Run(name map)` allocated per call (LINQ): fixed in LiteRT (positional and name-keyed Run are
      allocation-free once warm, `CompiledModelTests.WarmRunDoesNotAllocate`); packages repacked 2026-12-23
- [x] Model signature utils (`Executor/ModelSignatureUtils.cs`: `SignatureInfo`, `GetAvailableSignatures`,
      `SelectSignaturesByCapacity`, `SelectText/VisionEncoder/VisionAdapterSignatures`, `GetSignatureInputLength`;
      the duplicates in `EngineVisionUtils` / `EmbeddingExecutorUtils` now use it) + ported
      `model_signature_utils_test.cc` (19 cases)
- [x] Magic-number configs helper (`Executor/MagicNumberConfigsHelper.cs`, with the `AdvancedSettings` fields it reads:
      prefill batch sizes, output candidates, context length expansion, verification) + ported
      `magic_number_configs_helper_test.cc` (all 31 cases, on runtime/testdata/magic_test_*.tflite and the in-code
      idx_block models)
- [x] Apply the magic-number configs / verifications (2026-12-24): the LiteRT port now has upstream's environment
      options and replaces the magic numbers when a model is compiled (magic_number_utils.cc, LiteRT commit c5f24b7);
      `MagicNumberConfigsHelper` returns LiteRT's `EnvironmentOptions.Option`s (`MagicNumberConfigs` /
      `MagicNumberVerifications`), and `Util/LiteRtUtil.cs` ports litert_util.cc's `CreateEnvironment` (engine: the
      magic number options of the prefill-decode model for CPU / GPU / an NPU model without TF_LITE_AUX unless
      `AdvancedSettings.ConfigureMagicNumbers` is off, and `AutoRegisterAccelerators`; embedding engine: the
      accelerators), which `Engine` (also when streaming) and `EmbeddingEngine` now create their environment with.
      `EngineSettings.AdvancedSettings` (passed to the executor too). The max_num_tokens the configs are computed for is
      upstream's after MaybeUpdateAndValidate (`ResolveMaxNumTokens`: settings, else metadata, else 4096). Tests:
      litert_util_test's magic number and accelerator cases (`LiteRtUtilTests`), the executor on the replaced
      magic_test_* models (verifications pass, KV cache / logits / prefill lengths have the targets), upstream's compiled
      model with the helper's configs (`tools/golden/make_magic_number_golden.py`: shapes of every signature and decode
      logits / KV entries of magic_test_both and magic_test_decode_batch), and upstream's engine on a .litertlm of
      magic_test_both (`tools/golden/make_magic_number_engine_golden.py`, `MagicNumberEngineGoldenTests`: same greedy
      text, KV cache of 1280 entries). None of the repository's .litertlm test models (nor Qwen3-0.6B) has magic
      numbers, so their engines are unchanged. Not ported (see LiteRtUtil.cs): the NPU options, the logger severity,
      GPU_ARTISAN / custom backends and the sampler backend of the accelerator mask
- [x] `FakeLlmExecutor` / `DiffusionLlmFakeLlmExecutor` (`tests/LiteRT.LM.Tests/FakeLlmExecutor.cs`; upstream's target is
      testonly) with fake_llm_executor_test.cc ported (`FakeLlmExecutorTests`). For it, the executor interface
      `LlmExecutor` (llm_executor_base.h: `Executor/LlmExecutor.cs`, with `ExecutorDecodeParams` / `ExecutorPrefillParams`
      / `LlmExecutorProperties` and opaque `ExecutorProcessedContext`s): the compiled model executor and
      `LockedLlmExecutor` implement it, the tasks, sessions and context handlers run on it, and
      `Engine.CreateForTesting` / `CreateSessionAdvanced` (SessionAdvanced::Create) build sessions over any executor
- [x] Exact-mode executor goldens bit for bit (2026-12-25): with the LiteRT port's exact mode now reproducing the
      wheel's x86 builtin kernels (Eigen's non-FMA GEMM / GEMV order for FULLY_CONNECTED, Eigen's tanh and erfc GELU,
      the NEON_2_SSE hybrid quantization), `ExecutorGoldenTests` (fake_gemma4 and test_lm, 5 prompts x 12 greedy steps)
      and `ExecutorMultipleOutputTests.MultiHeadDecodeMatchesUpstream` check exact mode's top-20 logits for equality
      (tolerance 0, was 5e-3 / 2e-2 / 5e-3) and require upstream's greedy token at every step (the near-tie escape
      is gone); they pass on the AVX-512, AVX2, AVX and SSE tiers. Default mode keeps 1e-5 (XNNPACK) on AVX-512, where
      the xnnpack recordings were made.
- [x] Default-mode executor goldens off AVX-512 (2026-12-25): test_lm case 0 and fake_gemma4 case 3 were up to 1.7e-2 /
      5.4e-3 off the AVX-512 XNNPACK recording on the AVX2 / AVX / SSE tiers. Not a port bug: op by op, the first
      difference is odml.rms_norm (equal inputs), whose rsum2 / rsqrt XNNPACK runs as avx_u32_acc4 / avx_rsqrt_u16 off
      AVX-512 (avx512f_u64_acc4 / avx512f_rsqrt_u32 on it; on x86 without AVX sse2_u16_acc4 / sse2_rsqrt_u8, which the
      port only reproduces since 2026-12-25, see below). The pinned XNNPACK kernels compiled for each ISA reproduce
      the port's output of that layer on each tier bit for bit; the one-ulp change moves a row's qd8 quantization in the
      following int4 FULLY_CONNECTED by whole steps. Off AVX-512 the test allows 5e-2 (greedy tokens still required);
      the other 18 cases stay within ~6e-7 there.
- [x] Engine / session goldens off AVX-512 (2026-12-25): the text goldens recorded from upstream's engine (XNNPACK on
      AVX-512) failed on the lower tiers (67 tests with DOTNET_EnableAVX512=0, 111 with DOTNET_EnableAVX2=0 /
      DOTNET_EnableAVX=0): the ISA-specific XNNPACK rounding above moves the logits (test models up to 0.033, the real
      model up to 2.2: there a one-ulp scaling of the KV cache alone moves the next logits by 0.3 to 0.9) and flips
      near-ties. `GoldenTextCheck` (one policy for SessionGoldenTests, TfLiteWeightsSessionGoldenTests,
      DynamicSessionGoldenTests, DecodingConstraintGoldenTests, ConstrainedDecodingGoldenTests, ConversationGoldenTests,
      MultiSessionGoldenTests, MultimodalGoldenTests, StreamingAudioGoldenTests, RealModelGoldenTests): exact on
      AVX-512; off it the port's sampled tokens (the executor's PostSamplingCallback, a port-only test hook) are
      replayed against upstream's text, and at the first token that leaves it a token that stays on it must be a
      near-tie in the port's logits (each logit moved by at most 0.03, 0.5 for the real model; for seeded sampling
      with the port's draw); later turns of that conversation and its token count are not compared. Measured largest
      required move: 0.0071 greedy / 0.0033 sampled (test models), 0.33 (real model). Numeric tolerances off AVX-512:
      multimodal / streaming-audio embedding rows 2e-5 (measured 7.3e-6; 0 on AVX-512), dynamic-model text scores 5e-3
      (measured 2.5e-3; 1e-3 on AVX-512). The full suite passes on all four tiers.
- [ ] Off AVX-512, DynamicSessionGoldenTests' decode errors only show upstream's out-of-range token, so the near-tie
      there is against that token or any in-vocabulary one (the error drops the text before it).
- [x] Real model vs XNNPACK's kernels on every tier (2026-12-25): every op of the real model's prefill (128 rows) and
      two decode steps was run in the LiteRT port (default mode, all tensors kept) and checked bit for bit against the
      pinned XNNPACK micro-kernels the tier's CPU gets (src/configs/*.c), compiled per ISA and fed the port's inputs of
      each node: FULLY_CONNECTED qd8-f32-qc8w (K = 1024 / 2048 / 3072; avx512skx / avx2 4x8c8 / sse41 4x4c8 with the
      f32-qs8 vcvt and rminmax of the tier), BATCH_MATMUL f32 (avx512f 7x32 / fma3 6x16 / avx 5x16 broadcast, sse 4x8
      load1), SOFTMAX (avx512f / avx2 / sse2 rr2_p5 raddstoreexpminusmax), LOGISTIC (avx512f lut32 scalef / avx2 rr1_p5 /
      avx rr2_p5 / sse41 lut64), COS / SIN (rational 5/4 avx512f / fma3 / avx / sse2), odml.rms_norm (rsum2 + rsqrt,
      C = 1024 / 128), ADD / MUL. On AVX-512 and AVX2 all of them matched already (the AVX2 tier's logits differ from
      AVX-512's by up to 1.0 in the top 16, by XNNPACK's own rounding: the first op whose equal inputs give different
      outputs is the first rms_norm, then COS / SIN on AVX / SSE). On the AVX / SSE tiers the port had departed from
      XNNPACK in LOGISTIC / SOFTMAX (builtin kernels there), rsum2 without AVX (AVX order) and, for FCs with a bias, the
      qd8 epilogue (fused; XNNPACK's sse41 kernels multiply and add); fixed in LiteRT (`Qd8.Epilogue`,
      `ReduceKernel.XnnRsumSse2`, `XnnUnary` avx / sse sigmoid and sse2 softmax), after which every op matches on all four
      tiers, and also every checked op of fake_gemma4 and test_lm (SUM / sum of squares, RSQRT, f32 FC; the int4 FC
      and GELU since, see below). Divergence gaps (largest required move, LITERT_LM_GOLDEN_GAP_LOG): real model 0.31 (AVX), 0.19 (SSE),
      0.13 (AVX2); test models 0.0071 greedy / 0.0033 sampled. The real-model margin stays 0.5 (1.6x the largest).
      Tests that compared exactly off AVX-512 and now meet XNNPACK's AVX / SSE rounding: ThinkingGoldenTests uses
      GoldenTextCheck; session text scores allow 3e-3 relative off AVX-512 (measured 0 on AVX2, 1.8e-5 AVX, 8.0e-4 SSE);
      GoldenTextCheck also accepts a port output that is a strict prefix of upstream's when one step is a near-tie with
      another on-text token (constrained json_answer on SSE: shorter whitespace tokens up to the 24-token limit).
- [x] fake_gemma4 / test_lm int4 FULLY_CONNECTED and GELU vs XNNPACK on every tier (2026-12-25): with the pinned
      XNNPACK built as a library and driven through its subgraph API (the tier emulated by masking the hardware
      config), every op of both models (prefill + 2 decode steps) is bit-exact on the AVX-512, AVX2, AVX and SSE tiers,
      including the per-channel int4 FULLY_CONNECTED (qd8 avx512amx on the Sapphire Rapids host, qdu8 avx2 / avx /
      ssse3 madd below; K = 144 / 256 / 512 / 864, decode and prefill rows), approximate GELU, SUB and MEAN. No port
      change was needed for these models; the LiteRT fixes found on the way (avx512f LOGISTIC for |x| > ~4e26,
      GELU / HARD_SWISH at x = ±0x00FFFFFF, ELU on AVX / SSE) do not reach their inputs: re-measured with
      LITERT_LM_GOLDEN_GAP_LOG, the AVX2 / AVX tier gap logs are identical to before and the SSE one only adds
      json_answer's 0.0039 (a case that failed instead of logging before the strict-prefix rule), so the margins stand.
      Since then the LiteRT port runs its XNNPACK-order float kernels with XNNPACK's FTZ + DAZ (MXCSR, also on its pool
      workers) and fixes XNNPACK's sse nr2 GEMM order, the delegate's infinite activation bounds and the sign of zero
      results; with that package the suite passes on all four tiers (6338 passed / 2 skipped each).
      Then (2026-12-26) the port's default mode also reproduces XNNPACK's MAX_POOL_2D (tap tree, NaN mask), 1x1 pools
      (copies), FULLY_CONNECTED with runtime weights (packed per run; DEQUANTIZE outputs once), float TRANSPOSE_CONV
      and SUM / MEAN / REDUCE_MAX / REDUCE_MIN over any axes; with that package the suite again passes on all four
      tiers (6338 passed / 2 skipped each).
      Later (2026-12-26) also XNNPACK's RESIZE_BILINEAR, float -> int8 / uint8 QUANTIZE, MAXIMUM / MINIMUM with a
      static scalar (a clamp) and its clamp merging (RELU-like nodes folded into the producing convolution, fully
      connected, transpose conv or pool); with that package the suite again passes on all four tiers (6338 passed / 2
      skipped each).
      Later (2026-12-26) the LiteRT port's Arm64 default mode took XNNPACK's aarch64 unary kernels (checked under
      qemu); x86 outputs are unchanged, and with that package the suite passes on the default tier (6338 / 2 skipped).
      Later (2026-12-26) the port's Arm64 default mode followed more of upstream's aarch64 kernels (softmax, the
      f32 GEMM orders, rsum, qd8 / qu8 epilogues, FPCR.FZ) and small AMX GEMMs / hybrid depthwise / int8 flat ops stay
      on one thread at T > 1; x86 outputs are unchanged, and with that package the suite passes on the default tier
      (6338 / 2 skipped).
      Later (2026-12-26) the port's Arm64 default mode followed KleidiAI's qp8 kernels for dynamic-range FULLY_CONNECTED
      (blockwise int4, per-channel int8 / int4 weights: the engine's quantized LLM layers on aarch64); x86 outputs are
      unchanged, and with that package the suite passes on the default tier (6338 / 2 skipped).
      Later (2026-12-27) the port's default mode ran dynamic-range (float x int8) BATCH_MATMUL like XNNPACK (qd8 on
      x86, KleidiAI qp8 on aarch64); the real LLM checked here has no such node (its BATCH_MATMULs are float x float),
      and with that package the suite passes on the default tier (6338 / 2 skipped).
      Later (2026-12-27) the port gained quantized RESIZE_BILINEAR (builtin integer kernels in exact mode, XNNPACK's
      s8 / u8 ibilinear in the default mode) and ran exact mode's hybrid BATCH_MATMUL on its int8 GEMM (bit-exact
      with the builtin kernel); the real LLM checked here has neither, and with that package the suite passes on the
      default tier (6338 / 2 skipped).
      Later (2026-12-27) the port's native blockwise int4 FULLY_CONNECTED panels prefetch their weights (4-8 row
      prefill 10-25% faster, same outputs); the real LLM checked here uses per-channel int8 weights (no blockwise int4
      layer), so its prefill is not affected, and with that package the suite passes on the default tier (6338 / 2
      skipped).
      Later (2026-12-27) the port gained the XNNPACK delegate flags (CpuOptions.SetXNNPackFlags) and, with upstream's
      default flags (QS8 | QU8), leaves a float FULLY_CONNECTED with runtime weights or bias to the builtin kernel; it
      also ported CompressQuantizationZeroPoints, a CompiledModel profiler (EnableProfiling) and Model.Metadata. The
      executors now set upstream's SetCpuOptions flags (defaults | DYNAMIC_FULLY_CONNECTED | ENABLE_LATEST_OPERATORS,
      `ExecutorUtils.SetCpuOptions`, test `CpuOptionsSetUpstreamsXnnPackFlags`), so such nodes stay on XNNPACK as
      upstream's engine runs them; with that package the suite passes on the default tier (6339 / 2 skipped).
- [x] Session goldens recorded from the engine (`tools/golden/make_session_golden.py` → `tests/golden/session/`):
      greedy, seeded top-k / top-p decode text, text scoring on `fake_gemma4.litertlm`
- [x] Executor golden vs upstream's TFLite interpreter (`tools/golden/make_executor_golden.py`, 5 prompts x 12
      greedy steps): with XNNPACK (the default) greedy tokens equal and top-20 logits within 1e-5; with the builtin
      kernels (exact mode, `LlmExecutorSettings.ExactRequantization`) bit for bit (was 5e-3 while the port's exact
      mode used FMA chains and .NET GELU; see "Exact-mode executor goldens bit for bit")
- [x] XNNPACK-compatible dynamic-range FULLY_CONNECTED (qd8 activations x qc4w / qc8w weights) and float SUM (rsum
      order) in the LiteRT port, the default there: fake_gemma4's logits match XNNPACK's to ~1e-7 (they differed by up
      to 2e-2 with the builtin hybrid kernels). EMBEDDING_LOOKUP needed no change (XNNPACK does not take it)
- [x] Speculative decoding: `LlmLiteRtMtpDrafter` (sequential MTP draft proposer, drafter lenience), `LlmLiteRtVerifier` /
      `LlmLiteRtDraftVerifier` (verify signature discovery, width selection, exact / sampled / lenient verification,
      constrained decoding over the drafts), `MtpGatingPolicy` + `SpeculativeDecodingController` (adaptive mode),
      `SpeculativeDecodingConfig` in engine / session / executor settings, the executor's speculative `Decode` and
      `VerifyDraft`, `DecodeConfig.DraftTokenIds` in the decode task, the MTP / draft-verification executor stats.
      Ported tests: llm_litert_verifier_test, llm_litert_mtp_drafter_test (incl. the chi-squared tests),
      mtp_gating_policy_test, speculative_decoding_controller_test, the draft-verification and FakeLmMtp tests of
      llm_litert_compiled_model_executor_checksum_fake_lm_test. Engine goldens (`tests/golden/speculative/`, 13 cases:
      on / off / adaptive, greedy / sampled, lenience, output and context limits) match exactly; greedy speculative
      decoding equals plain decoding. Not ported: GPU drafter options, graph-run callbacks, the multimodal draft checks
      (no sentinel tokens in the port's text prefill) (the ring-buffer and LoRA fake LMs: see local masks and LoRA)
- [x] Vision executor (`Executor/Vision`): `VisionLiteRtCompiledModelExecutor` with the single-tensor and map-based
      `Encode` (signature selection by patch count, mask / shrink-factor row counts, adapter feeding, grid sizes),
      `GetVisionEncoderVariants`, `GetVisionExecutorPropertiesFromModelResources`. The dummy vision models' outputs
      match the TFLite interpreter (`tools/golden/make_vision_golden.py`); upstream's executor tests that use them and
      `GetVisionEncoderVariantsTest` (models from `tools/golden/make_vision_signature_models.py`) are ported
- [x] Audio executor (`Executor/Audio`): static and streaming encoders, adapter, chunking with overlap / first-chunk
      padding, spectrogram buffering and Flush, streaming contexts, the LoRA parameter tensor, LoRA loading (LoadLoRA / UseLoRA).
      40 of the 47 upstream executor tests are ported and pass (the rest need GPU / NPU, run options or profiling)
- [x] `EmbeddingLookupText` (single-token and windowed embedders, default embedding padding); matches the TFLite
      interpreter on test_embedding's embedder. (Upstream's Python EmbeddingEngine fails on that model: its tokenizer
      produces ids beyond the 100-token embedder.)
- [x] `EmbeddingLookupManager`, `EmbeddingLookupMultiModal`, `EndOfMultiModalEmbedding`: upstream's 110
      embedding lookup tests are ported and pass (the windowed cast embedders are rebuilt by
      `tools/golden/make_windowed_cast_embedder_models.py`); the 3 external weight cases too (see TFLiteWeights
      sections, Phase 1): all 110 pass
- [x] `input_embeddings` prefill in the LLM executor (done with the embedding lookups above: prefill and decode fill
      `input_embeddings` from the text embedder; checked off 2026-12-24)
- [x] LoRA loading (`LoraManager`): see "Executor: LoRA"
- [x] External weight scoped files and in-memory weight maps in the LiteRT Options (LiteRT `Options.SetExternalWeightScopedFile`,
      `SetWeightInMemoryMap`; packages repacked 2026-12-24)
- [x] LiteRT's `Model` / `Signature` now match upstream (packages repacked 2026-12-25): signature inputs / outputs in
      the subgraph's order and -1 for the dynamic dimensions of ranked tensors. Adapted: `DynamicShapes.ResizeInputTensor`
      finds the input index among the model signature's names (CompiledModel::FindInputIndex; the interpreter runner's
      `InputNames` are now tflite's sorted names), and the text encoder's signature maps / expected input dimension
      read the model's types like upstream (the compiled-model workaround and its port notes are gone).
- [x] LiteRT's `CompiledModel` tensor types / layouts / resizes now match upstream (packages repacked 2026-12-25): its
      types are the model's (-1 for dynamic dimensions after a resize), `ResizeInputTensor` is strict and has by-name
      overloads, `Run` auto-resizes dynamic inputs to their buffers' layouts. Adapted: `DynamicShapes` and `LitertState`
      read `CompiledModel.GetInputTensorType` like state.cc / llm_litert_compiled_model_executor.cc (no dims_signature
      workaround), resize through `CompiledModel.ResizeInputTensor(signature, name, dims)`, and the ping-pong bank's
      buffers come from `CreateOutputBuffer` (create_and_init_buffer). The fake dynamic mRoPE LM, like upstream's
      in-code buffer, has no has_rank, so its model types are static; the port-only KV-growth test uses a ranked copy
      (`fake_dynamic_mrope_lm_ranked.tflite`, make_mrope_test_models.py).
- [x] LiteRT's `RuntimeOptions` with selected signatures (packages repacked 2026-12-25): wired like upstream.
      `LlmLiteRtCompiledModelExecutor.CreateCpuOptions` (CreateCompilationOptions, CPU) sets the compressed zero points,
      `DisableDelegateClustering` / `EnableProfiling` from the new `AdvancedSettings` fields of the same names and the
      settings' selected signatures; the MTP drafter compiles with the settings minus the selection
      (`DrafterSettings`, LlmLiteRtMtpDrafter::Create); the vision encoder / adapter and the text encoder pass their
      selected signatures (the old "compiles all signatures" port note is gone). Unselected signatures are no longer
      allocated, and LiteRT rejects them (LoRA already skipped them like upstream). An unknown or repeated key fails
      with LiteRT's `LiteRtException` (InvalidArgument). Tests: `ExecutorTests.CreateExecutorWithSelectedSignatures`
      (CreateExecutorTest_SelectedSignatures on test_lm.litertlm), `LlmLiteRtMtpDrafterTests.
      DrafterCompilesWithoutTheSelectedSignaturesOfTheBaseModel` (CreateFromModelResources_SelectedSignaturesOfTheBaseModel
      as a check of the drafter's options: the port looks for the verify signature before compiling).

## Phase 5 — engine, session, conversation

- [x] `SessionConfig` (`MaybeUpdateAndValidate`, `MergeSamplerParams`, `ValidateSamplerParams`), `Engine.Create`
      from a .litertlm (metadata, SentencePiece tokenizer, prefill/decode section), `Engine.CreateSession`
- [x] `Session`: `RunPrefill` (BOS + prompt templates), `RunDecode` (stop tokens, output budget, streaming
      callback, cancellation), `RunTextScoring`; tasks `Prefill` / `Decode` / `Score` (`Engine/Tasks.cs`),
      `StopTokenDetector`, `StopTokenStreamFilter`, `BufferedStreamingDetokenizer`, `ComputeLogLikelihood`
- [x] Golden: text scoring on `fake_gemma4.litertlm` vs `litert-lm-api` 0.21.0 (10 cases)
- [x] Golden: decode text vs the engine (15 cases: greedy, seeded top-k, top-p): 13 equal the engine's text; the
      other 2 (`DecodeMatchesUpstream` 1 and 20) diverge where the engine's token was a near-tie under the port's
      logits (checked by replaying the decode: the engine's choice must be reachable by logits within 5e-3)
- [x] Find the last float differences to the engine's CPU path (2026-12-25): none left on the test models. Text scoring
      (log-softmax of the engine's logits) is bit for bit the engine's on fake_gemma4 and test_lm, and Qwen3-0.6B's
      greedy conversations are identical (`RealModelGoldenTests`). What closed the gap: the LiteRT port's XNNPACK-order
      float kernels, its reduce_mean(x²) -> rsum2 rewrite and its native odml.rms_norm lowering (the engine's CPU path
      lowers the composites; the `ai-edge-litert` interpreter leaves them to the decomposition, which is why upstream's
      engine and that interpreter disagree on test_lm). Not covered: models with odml.scaled_dot_product_attention or
      FP16 odml.swiglu composites (lowered by the LiteRT port since 2026-12-25 and bit for bit the wheel's XNNPACK on
      its goldens, but no such LLM was tried; see below)
- [x] Default mode on test_lm: the port's logits used to differ from the XNNPACK interpreter's (ai-edge-litert 2.5.0,
      AUTO) by ~3e-3 at 2 tokens and up to 1.4e-2 at 90 tokens. With the LiteRT port's XNNPACK-order float kernels
      (bias-first FMA GEMM, XNNPACK's SIN / COS / RSQRT / GELU / SOFTMAX micro-kernels) they now match to ~5e-7 on all
      five executor prompts and 12 decode steps (`tests/golden/executor/test_lm.json`, `ExecutorGoldenTests`).
      Upstream's engine itself still differs from that interpreter on test_lm by more than 5e-3 on some prompts (its
      CPU path lowers the 8 `odml.rms_norm` composites, which the wheel leaves undelegated), so the conversation
      goldens keep a 2e-2 near-tie allowance for the test_lm models. Exact mode: the builtin kernels without FMA drifted
      from the port's FMA chains by up to 1e-2 over 12 steps (allowed 2e-2; bit for bit since 2026-12-25)
- [x] Prefill work groups: `SortedPrefillSignatureMap` is ordered longest first (`std::greater`); the port iterated
      shortest first and failed prompts that needed several signatures. Upstream's `GetOptimizedPrefillWorkGroups`
      tests are ported
- [x] Several sessions on one engine: `Engine.EnsureActive` ports the resource manager's context switching
      (`CloneContext` / `RestoreContext` with the KV state, processed tokens and runtime config); a closed session's
      context is dropped. Interleaved conversations match the engine (`tools/golden/make_multi_session_golden.py`)
- [x] Async API: `Conversation.SendMessageAsync` (upstream's callback form, plus a Task form) / `SendMessageStreamAsync`
      (IAsyncEnumerable) / `CancelProcess`, with the engine's work serialized by the execution manager; cancelling fails
      the turn with Cancelled ("Task cancelled") and removes it from the history
- [x] `Session.Clone` / `Conversation.Clone` (AddCloneSessionTask: context, config, session and random state; the
      clone's turns match the engine's) and task groups (`OptionalArgs.TaskGroupId`, `Conversation.CancelGroup`).
      Sampled multi-session turns that differ from the engine are checked to be single-conversation near-ties (the
      conversation's messages sent alone give the same reply in the port)
- [x] Decoding constraints (`Components/ConstrainedDecoding`): repetition / presence / frequency penalties,
  no-repeat n-grams and suppressed tokens with upstream's logit masks, composite constraint and host-side
  constrained decoder, through `DecodeConfig` / `OptionalArgs`. 72 engine goldens (`tools/golden/make_decoding_golden.py`)
  match; the seven test_lm-family replies that differ diverge at near-ties of the constrained logits (test_lm's
  known deviation)
- [x] Thinking budget constraint (`ThinkingBudgetConstraint.cs`, upstream's unit tests ported; conversations build it
      from the first channel like `CreateDecodeConfig`; goldens in `tests/golden/thinking`). The engine's Python API
      cannot set channels and fake_gemma4 defines none, so the forced end is checked against the unit tests and a
      port-only conversation test, not against the engine
- [x] LLGuidance constraints (`DecodeConfig.Constraint`, wrapped by the thinking budget constraint like Tasks::Decode)
- [x] External samplers: `SessionConfig.UseExternalSampler` / `SamplerBackend` (resolved by MaybeUpdateAndValidate from
      the sampler parameters, the metadata or the main backend), the session's sampler (RegisterNewSession, CPU only; a
      clone gets its own), Tasks::Decode's external path (DecodeLogits, constraints on the logits, uniforms from the
      session's random state, sampled scores and their per-candidate mean, PrefillLastSampledTokens at the end and on
      cancellation, no draft verification) from the session's last prefill token. Fixed on the way:
      `UpdateLastPrefillTokenId` after prefills, rewinds (SetCurrentStep) and context restores, from the executor's
      processed tokens (the port kept the last prefill token in its checkpoints, which upstream's don't have), 0 for an
      empty context. Ported: tasks_test's TasksCustomSamplingTest decode cases and the ExternalSampling draft case
      (`TasksTests`), session_advanced_test's *WithExternalSampler cases (`SessionAdvancedTests`), engine_settings_test's
      sampler backend cases (`SessionConfigSamplerBackendTests`); port additions on test_lm (`ExternalSamplerSessionTests`:
      a greedy external sampler matches the executor's sampling over two turns)
- [x] Ported `stop_token_detector_test.cc` (`StopTokenDetectorTests`), `buffered_streaming_detokenizer_test.cc`
      (`BufferedStreamingDetokenizerTests`)
- [x] Ported `tasks_test.cc` (`TasksTests`) and `session_advanced_test.cc` (`SessionAdvancedTests`) on the fake executor.
      Fixed on the way: Tasks::Decode works on a copy of the stop token detector (a reused detector ended the next
      decode at once), ignores stop tokens (no early stop, no rollback) for a fixed-length benchmark decode, tells
      each step the tokens it may emit (`MaxNumTokensToEmit`) and its cancellation, drops the output of a step that a
      cancellation interrupted, and streams the flushed texts of all candidates in one response (each went out as
      candidate 0); Tasks::Score scores several multi-token targets as output candidates (was Unimplemented);
      SessionAdvanced applies the session config's suppress tokens when the decode config sets none, keeps its state
      after a prefill that doesn't fit (ForgetPrefillIfInputDoesNotFit), lends its random state to prefills, and has
      `RewindToStep`. The TimeoutExecutionManager cases (the four *TimeoutCancelsAndAvoidsStackUseAfterFree, the three
      Destroy* waits) run on `ExecutionManager.TimeoutForTesting` (waits with a set status, held tasks, recorded waits /
      cancels / releases). Not ported: the fake engine cases (GetEnvironment,
      ClonedSessionPreservesEngine), PrefillPreprocessedContentsExecutionManagerUnavailable and
      DestroyWhenExecutionManagerExpiredDoesNotCrash (the port's sessions hold their engine)
- [x] Async session API (`Engine/ExecutionManager.cs`, port of ThreadedExecutionManager's task graph: task states,
      dependencies, following tasks, cancellation flags, Created / Queued / Processing / streamed / end-state callbacks,
      DependentTaskFailed / DependentTaskCancelled / MaxNumTokensReached propagation, WaitUntilDone / WaitUntilSessionDone
      (stall timeout) / WaitUntilAllDone, ReleaseSession): `Session.RunPrefillAsync`, `PrefillPreprocessedContents`,
      `RunDecodeAsync`, `RunTextScoringAsync`, `GenerateContentStream` / `GenerateContent`, `CancelProcess`,
      `WaitUntilDone`, `CloneAsync`, `TaskController` (`WaitUntilDone` / `Cancel`), `Engine.WaitUntilDone`,
      `StatusOr<T>` callbacks, `TaskState.DependentTaskCancelled`, `Responses.ExecutorStats` (the turn's executor stats
      from `GetCumulativeExecutorStats`). The synchronous API is the asynchronous one plus a wait, like upstream (tasks
      run on one serial pump: a thread-pool item, or the waiting thread when the pump is idle); checkpoints keep their
      task dependencies. Fixed on the way: Tasks::Decode returns only the end state when it streams (it returned the
      texts too) and streams a score per candidate. Ported: the async cases of session_advanced_test.cc
      (`SessionAdvancedTests`, cancellation without sleeps through a gated fake executor), CloneAsync cases on test_lm
      (`SessionCloneAsyncTests`; upstream has none)
- [x] Conversation maps a prefill that ends in another state than kDone to upstream's errors: a turn fails with
      `DependentTaskFailedError` ("Task failed with state: 7", port of `util/status_macros.h`'s payload-tagged Internal
      error, here `DependentTaskFailedException`) or Cancelled and is removed from the history, an appended turn with
      "Prefill failed with task state: …", a KV-cache refill as `GetRefillTerminalStatus`; the internal callback maps
      kDependentTaskCancelled to Cancelled and kDependentTaskFailed to `DependentTaskFailedError` (it threw
      FailedPrecondition). Tests: conversation_test's two `*DependentTaskFailedRemovesTurnFromHistory` cases on a
      session whose earlier prefill failed
- [x] Conversation on the async session API: SendMessageAsync is upstream's callback chain (RunPrefillAsync, whose
      callback saves the channel checkpoint and queues RunDecodeAsync with the internal callback, whose complete message
      callback commits the reply and queues the detached KV-cache refill; the end-of-turn message is held for the refill
      only with `WaitForChannelContentRefill`), task controllers per task group (`AddTaskController`, `CancelGroup`
      cancels them, the refill is in no group), `SendMessage` = SendMessageAsync + WaitUntilDone (CancelProcess when it
      fails), the history guarded by a lock and updated in the callbacks (the message at once, the reply when complete,
      a cancelled / unprefilled turn removed by its callbacks), `RunTextScoringAsync` adds its controller to the group,
      `Dispose` = ~Conversation (the session's wait, which runs the remaining tasks even from a callback; no deferral).
      The internal callback takes upstream's `StatusOr` responses and reports errors to the user callback (`failed`
      flag; later responses still processed). The Task / IAsyncEnumerable forms and their CancellationToken stay port
      additions: a token-cancelled turn is dropped from the session's task dependencies (`Session.RunPrefillAsync` /
      `RunDecodeAsync` with a token), so the conversation can be used again, while after CancelProcess / CancelGroup the
      next turn depends on the cancelled tasks like upstream. `Session.Clone` no longer takes the engine's gate.
      Port deviation: a wait for a session that is released while it waits ends (a conversation disposed in a callback of
      its synchronous SendMessage / SendMessageStream; upstream waits until the stall timeout). Ported:
      internal_callback_util_test's OnError; conversation_test's Gemma3Async / Gemma4Async (`AppendMessageGemma*Async`),
      CancelGroupWithRunTextScoringAsync, SendMessageAsyncWithChannelContentFilteringRefillError and the synchronous
      RunPrefillAsync failure of WaitForChannelContentRefillPropagatesRefillErrors (a tokenizer that fails the refill),
      the detached refill of WaitForChannelContentRefillDefersEndOfTurnUntilRefillDone, the ConversationAsyncLifecycleTest
      cases with upstream's callbacks. Changed to upstream's behaviour: the next turn after CancelGroup fails with
      Cancelled (`CancelGroupWithSendMessageAsync`, `ConversationAsyncTests.CancelGroupCancelsOnlyThatGroup`), a
      cancelled decode fails with "Task cancelled" (was the sync RunDecode's "Process cancelled."), a timed-out
      SendMessage's turn leaves the history when its late callback runs
- [x] Executor stats in the end-of-turn message: `ExecutorStats` brought up to upstream (`MetricValue` int64 / double
      variant, substats, optional `GetLatency` / `GetMetric`, `GetMetricAsInt64` / `GetMetricAsDouble`, empty module
      name by default, deep `Snapshot`, substats in `Subtract` matched by module name, `ToString` = `operator<<`,
      `AccumulateStat`, `ScopedLatency`); `Conversation/EndOfTurn.cs` ports end_of_turn.{h,cc}
      (`CreateEndOfTurnMessage(reason, stats)`, `ExecutorStatsToJson` / `ExecutorStatsFromJson` with upstream's
      messages, `GetExecutorStats`; doubles written like nlohmann so they read back as floats); the internal callback
      passes the terminal decode response's stats (the conversation's final `Responses` dropped them), appended turns
      null. Ported: executor_stats_test.cc (`ExecutorStatsTests`), end_of_turn_test.cc (`EndOfTurnTests`, incl.
      `runtime/testdata/end_of_turn.json`), internal_callback_util_test's OnDone / OnDoneWithExecutorStats
      (`InternalCallbackTests`), conversation_test's end-of-turn cases on the fake executor (`SessionAdvancedTests`);
      `SpeculativeGoldenTests` now compares the end-of-turn message's stats, like the golden. Not ported: the C API's
      `litert_lm_stream_chunk_get_executor_stats_json` (no C API in the port); vision / audio / embedding executors'
      `latency_stats_` (the port's executors record none yet)
- [x] Ported `internal_callback_util_test.cc` (`InternalCallbackTests`, all cases). Fixed on the way: nothing is sent after
      the first error (upstream's `failed` flag: later responses were still streamed); a turn cut off with
      `return_error_on_max_tokens_reached` failed with a plain ResourceExhausted instead of `ContextLimitReachedError`
      (`ExecutorUtils.IsContextLimitReachedError` added)
- [x] Ported `session_utils_test.cc` (`SessionUtilsTests`): `MaybeGetBosString`, `StringToProcessedInputText`,
      `ApplyPromptTemplates`, `PreprocessContents` moved from `Session` into `SessionUtils` (`Engine/SessionUtils.cs`,
      like upstream's free functions), `CalculateInputDataTokens` with an overload over the engine's getters for the
      test's MockEngine. Fixed on the way: ApplyPromptTemplates lacked upstream's RET_CHECKs on the content type (NA
      exactly when the session applies no prompt templates; kFirst on the first turn)
- [x] `Conversation` core (`Conversation/`): `ConversationConfig` (prompt template, channels and data processor
  config from the metadata), single-turn and full-history prompt rendering (`prompt_utils`), the streaming callback
  (`internal_callback_util`: text, channels, text-content blocks, tool-call fences), channel extraction and the
  KV-cache rewind / refill of channel content (session `SaveContext` / `RestoreContext` / checkpoints), end-of-turn
  messages, `RenderMessageIntoString`, `RenderPrefaceIntoString`, `CountTokens`. Generic data processor (text).
  Missing model types are inferred and default Jinja templates filled like `EngineSettings::MaybeUpdateAndValidate`.
  Validated against `litert-lm-api` conversations (`tests/golden/conversation`): rendered prompts, greedy replies and
  token counts per turn, including the context-limit error, on the generic and DeepSeek test models.
- [x] Gemma 3 / 3n and Gemma 4 data processors for text (conversation goldens on fake_gemma4 and
  test_lm_no_model_type match; one Gemma 3 reply diverges at a verified near-tie)
- [x] FunctionGemma, Qwen 3 / 2.5, Qwen 4 (regex tool calls), LFM2 and MiniCPM 5 data processors for text, with
  their metadata configs (and Gemma 4's tool settings from the metadata); their processor tests and the factory
  tests are ported
- [x] MiniCPM-V and FastVLM processors (`Conversation/VisionDataProcessors.cs`): MiniCPM-V-4 slicing
      (`Components/Preprocessor/MiniCpmVImagePreprocess.cs`, Pillow-exact bicubic `PilResize.cs`), the
      `<image_id>i</image_id><image>…</image><slice>…</slice>` layout, packed slices padded to 1088 patches for the fused
      encoder; FastVLM's fixed-size image prompts. Ported tests: pil_resize_test.cc, minicpmv_image_preprocess_test.cc,
      minicpmv_data_processor_test.cc, the factory's FastVLM test (`VisionDataProcessorTests`). Engine goldens:
      `tests/golden/multimodal_minicpmv` (18 cases: thumbnail-only, 2x1 / 1x2 / 3x1 / 2x3 grids, two images, errors,
      overflow) and `tests/golden/multimodal_fastvlm` (15 cases) all match, image rows bit-exact
- [x] Qwen 4 image and video prompts (`Conversation/Qwen4DataProcessor.cs`): merged 32x32 super-patches with Qwen's
      normalization, `images_t1` temporal frames, `Qwen4VideoInputExpander` (frame pairs, `<t seconds>` labels, video
      patch budget), and in `MultimodalProcessorHelper` the video items (`VideoInputExpander`, `LoadVideoFrames`,
      `PreprocessVideoFrames`, `CreateTemporalPairImage`, `AddRepeatedTemporalFrame`, raw base64 RGB frames). Ported:
      the video / temporal tests of qwen4_data_processor_test.cc and multimodal_processor_helper_test.cc
      (`VideoDataProcessorTests`). Engine goldens `tests/golden/multimodal_qwen4` (25 cases: images, budgets, videos of
      encoded / raw frames, video + image, video budget, errors) match, with 2D mRoPE positions
- [x] LFM2 image prompts (`Lfm2DataProcessor` in `Conversation/OtherDataProcessors.cs`): images split at `<image>` /
      `<|image_start|>`, resized to the fixed image tensor size, normalized with the configured mean / std / rescale
      factor and patchified without positions, between the begin / end of image tokens; all image fields of
      `CreateLfm2DataProcessorConfig`. Ported: lfm2_data_processor_test.cc's ToInputDataVector and the factory's LFM2 test
      (plus an image-prompt unit test). Engine goldens `tests/golden/multimodal_lfm2` (single-input encoder without an
      adapter, shrink factor from the images input; 16 cases) match bit for bit
- [x] Tool calls (`Components/ToolUse`): upstream's Rust fc / python / json parsers (ANTLR-style lexers with the
  same longest-match and error-recovery rules), `ParseTextAndToolCalls` and the regex syntax, Python and FC tool /
  value formatting; wired into the generic, Gemma 3 and Gemma 4 processors (`ResponseTextToMessage`,
  `MessageToTemplateInput`, `FormatTools`). 221 parser inputs match upstream's parsers built from `cmake/rust`
  (`tools/golden/tool_call_golden`); `parser_utils_test.cc` and the processors' tool tests are ported; conversation
  goldens with tools, tool-call history and tool-response turns (also under the Gemma 3n and Gemma 4 templates) match.
- [x] LLGuidance tool-call constraints (constrained decoding) and `CreateConstraint` per processor (Gemma 3: Python, Gemma 4 /
  FunctionGemma: FC; the others inherit Unimplemented and decode unconstrained)
- [x] Benchmark info: `EngineSettings.BenchmarkParams` (`GetMutableBenchmarkParams`), init phases in `Engine.Create`
  (tokenizer timed in line: the port doesn't load it in parallel), per-session copies (`Session.GetBenchmarkInfo` /
  `GetMutableBenchmarkInfo`, copied by `Clone`), prefill / decode / TextToTokenIds turns, `num_prefill_tokens` resizing,
  `num_decode_tokens` fixed-length decodes, executor stats and max tokens, vision / audio executor marks,
  `Conversation.GetBenchmarkInfo` with the "Init Conversation" phase and the benchmark special cases (no channel
  filtering, closing prefill of an appended turn as token ids). Not ported: profile summaries (no executor profiler)
- [x] Ported `conversation_test.cc` (`ConversationTests`; its end-of-turn and dependent-task cases are in
      `SessionAdvancedTests`, its benchmark cases in `BenchmarkInfoTests`). Upstream's MockSession cases run on an engine
      over `ScriptedLlmExecutor` (records the prefilled tokens, decodes scripted replies), its test_lm cases on test_lm
      (same replies as upstream); decode configs are checked through `Conversation.OnDecodeConfigForTesting`. Added on the
      way: `Conversation.WaitUntilDone`, `AccessHistory`, `RunTextScoring` / `RunTextScoringAsync` (on a clone of the
      session), `ConversationConfig.WaitForChannelContentRefill`. Fixed: the prefills of a turn follow upstream's
      RunPrefillAsync callbacks (`IsContextWindowFull`, `IgnoreEmptyInputError`, end states through the internal
      callback); `CancelProcess` / `CancelGroup` now cancel a running prefill (an appended message was prefilled and
      kept); a failed KV-cache refill after channel filtering is only logged unless
      `WaitForChannelContentRefill` (it failed the turn), like upstream's detached refill. Not ported: array messages
      (the port's messages are JsonObjects), the image cases (no vision executor on the fake engine), the mock-only refill
      events (callbacks inside RunPrefillAsync, kFailed, an empty refill input), GPU Artisan
- [x] Conversation lifetime: `Conversation : IDisposable` (`Dispose` / `Close` = `~Conversation`): waits for the turns in
      flight and the session (`CancelProcess` if that fails), or, after a wait that timed out (`wait_timed_out_`, also set
      by a timed-out preface prefill in `Create`), cancels without waiting again; then closes the session. Later
      turns fail with FailedPrecondition. `Session :
      IDisposable` (`Dispose` = `Close` = `~SessionAdvanced`, now with the active-tasks warning). Fixed: `Create` /
      `Clone` close the session when they fail (it leaked; `Session.Clone` also closes a clone whose wait or clone task
      failed), `Conversation.CancelProcess` also cancels the session's tasks (session_->CancelProcess(), e.g. a refill),
      a failed wait of a turn cancels and removes the turn (SendMessage's WaitUntilDone), `Conversation.WaitUntilDone`
      waits for queued turns, and the session's synchronous calls cancel on any failed wait (not only DeadlineExceeded).
      Ported: conversation_test.cc's WaitUntilDonePropagatesSessionError, SendMessageTimeout…, DestroyWhileDecodeInFlight…,
      DestroyCancelsWhenWaitUntilDoneFails, DestroyAfterWaitTimeout…, CreatePrefacePrefillTimeout… and the
      ConversationAsyncLifecycleTest Close* cases; session_advanced_test.cc's timeout / destructor cases (see above)
- [x] Benchmark (`tools/benchmark/benchmark.cs`, measured like upstream's `litert_lm.Benchmark`): on fake_gemma4
  with 4 threads (upstream's CPU default), runs interleaved with upstream's engine on this shared 4-core machine give
  prefill 14-18k vs 15-19k tok/s (96 tokens) and decode 606-696 vs 616-651 tok/s: on par within the noise. Decode
  is dominated by the 262144 x 144 int4 logits layer (~680 of ~800 us per step)
- [x] `litert_lm_main`-style CLI: `dotnet/tools/litert_lm_main/litert_lm_main.cs` (CPU only; enables benchmarking and
      prints the conversation's BenchmarkInfo like upstream). `litert_lm_advanced_main` options (sessions, multimodal
      input, benchmark params) are not ported

## Phase 6 — accelerators and modalities

- [ ] GPU executor via `LiteRT.Gpu` (needs a real GPU to validate)
- [x] Image preprocessing utilities (`Components/Preprocessor/ImagePreprocessorUtils.cs`): parameters, aspect-ratio
      sizing, patchify (incl. merged sub-patches), dry runs, Highway-matching pixel conversion, EXIF orientation;
      `image_preprocessor_utils_test.cc` and `pixel_convert_test.cc` are ported
- [x] stb_image_resize2 (`StbResize.cs`, the sRGB uint8 Catmull-Rom path `ResizeSrgbUint8` uses, RGBA included):
      byte-identical to a harness built from upstream's stb commit (`tools/golden/stb_harness.c`) on 104 cases
- [x] stb_image decoding (`StbImage*.cs`: JPEG baseline / progressive with the SSE2 IDCT, PNG with stb's zlib, BMP,
      GIF, TGA, PSD, PIC, HDR, PNM, format conversion, failure reasons): byte-identical to the harness on 149 images x
      desired channels 0..4. Inputs where stb returns uninitialised memory (e.g. truncated progressive JPEGs) give zeros
- [x] `StbImagePreprocessor` (decode, EXIF orientation, resize, normalize, patchify, dry runs, header-only sizing with
      a port of `stbi_info_from_memory`, checked against the harness on all goldens): all 26 upstream tests pass
- [x] Audio preprocessing (`AudioPreprocessorMiniAudio`, the runtime's default, with kissfft; `AudioPreprocessorPffft`;
      mel filterbanks, framing / streaming utils, miniaudio's WAV / FLAC decoding and linear resampler; by-pass
      preprocessor): all upstream tests ported and passing, and 42 goldens bit-exact against a harness that compiles
      upstream's sources with kissfft 131.1.0, pffft and miniaudio 0.11.22 (`tools/golden/audio_preprocessor`).
      MP3 / Wave64 / AIFF / ADPCM decoding are not ported (no upstream test uses them)
- [x] Image / audio inputs in the engine (embedding the encoder outputs in the prefill). Test model and engine
      goldens: `tests/golden/multimodal` (a tiny Gemma 3n-style model with embedder, per-layer embedder, vision
      encoder / adapter, static audio encoder / adapter and end-of-modality sections; `tools/golden/
      make_multimodal_test_model.py`, `make_multimodal_golden.py`, layout in the README there).
      Done: `InputData` (`InputText` / `InputImage` / `InputImageEnd` / `InputAudio` / `InputAudioEnd`,
      Engine/InputData.cs); `ExecutorInputs` + `CombineExecutorVisionData` / `CombineExecutorAudioData`; the executor's
      embedding path (models without a token input: `embeddings` / `per_layer_embeddings` filled by the embedding
      lookups, `LookupPendingTokenEmbeddings`, `FillInputBufferWithToken` with embeddings, `PopulateLastTokenEmbedding`,
      decode lookups, multimodal update / cleanup per prefill); `InitializeEmbeddingLookups` from the model's
      `tf_lite_embedder` / `tf_lite_per_layer_embedder` / `tf_lite_end_of_audio` / `tf_lite_end_of_vision` sections;
      `EngineSettings.VisionBackend` / `AudioBackend` (vision / audio executors, `AcquireVisionExecutor` /
      `AcquireAudioExecutor` errors), `ProcessAndCombineContents`, session `ApplyPromptTemplates` / `PreprocessContents`
      for media, `CalculateInputDataTokens` (Conversation.CountTokens); `ProcessMultimodalPrompt` / `LoadItemData` /
      `LoadMediaBytes` (Conversation/MultimodalProcessorHelper.cs) and the Gemma 3 / 3n processor's image / audio
      prompts with its config from `gemma3n` / `gemma3`. `MultimodalGoldenTests`: all 24 cases match (rendered prompts,
      replies, token counts, error codes and texts). The 6 `executor_runs` cases match input_pos, masks, per-layer
      embeddings and text / end-of-audio / padding embedding rows bit for bit; image / audio rows are within 1.5e-5
      of the engine's (diagnosed: XNNPACK's vision / audio encoder kernels); with the engine's image / audio rows put
      in, the logits are within 6e-7 of the step's logit scale.
- [x] Gemma 4 and generic-model media prompts. Test models + goldens: `tests/golden/multimodal_gemma4` (Gemma 4-style:
      patchified images through a two-signature ViT encoder `vision_4` / `vision_16` with `positions_xy` and paired
      adapter signatures, Gemma 4 audio config, end-of-image / end-of-audio models) and `tests/golden/multimodal_generic`
      (generic model: custom placeholders / tokens / prefixes / suffixes, fixed 48x32 images, a custom 64-bin log-mel
      config, `add_image_end`, no audio end) (`tools/golden/make_multimodal_gemma4_test_model.py`,
      `make_multimodal_gemma4_golden.py`, READMEs there). Done: `Gemma4DataProcessor` image / audio prompts (patchify
      config and media tokens from the `gemma4` metadata, visual token budgets), `GenericDataProcessor` multimodal mode
      (`MultimodalConfig` from `CreateGenericDataProcessorConfig`), `CloneState` (Gemma 3, generic), RE2's
      FindAndConsume semantics for a delimiter regex without a group, `MaybeSelectVisionSignatures` (engine max / min
      vision tokens per image, encoder / adapter signature selection; Engine/EngineVisionUtils.cs) and
      `ValidateVisualTokenBudgetForEngine`. `MultimodalGoldenTests`: all 29 Gemma 4 and 25 generic cases match
      (rendered prompts, replies, token counts, errors incl. the budget errors); executor runs bit-exact except image /
      audio rows (within 6.4e-6, XNNPACK encoder kernels). Ported tests: the media tests of
      gemma4_data_processor_test.cc / generic_data_processor_test.cc, the factory's Gemma 4 / generic multimodal tests,
      engine_vision_utils_test.cc (`MultimodalDataProcessorTests`).
- [x] Log-mel spectrograms bit-exact vs the engine (`EngineLogMelGoldenTests`, USM / Gemma 4 / generic configs, 16 and
      24 kHz audio; `tools/golden/make_engine_log_mel_golden.py` with pass-through probe models). Cause of the old
      difference (up to 1.8e-4 with the Gemma 4 config): upstream's shipped build evaluates the Hanning window's
      `cos(float)` as a correctly rounded `cosf` and `std::log(float)` as a correctly rounded `logf`; the GCC /
      libstdc++ / glibc harness of `AudioPreprocessorGoldenTests` uses the double `cos` and glibc's `logf`
      (`AudioPreprocessorConfig.LibstdcxxMath`, set by those tests).
      Remaining:
      - [x] bit-exact image / audio embeddings vs the engine: with the LiteRT port's XNNPACK-order AVERAGE_POOL_2D /
            FC / depthwise / TANH / GELU the rows match exactly on all three model sets (`MultimodalGoldenTests`,
            tolerance 0)
      - [x] Flaky test: `ConversationAsyncTests.CancellingAStreamFailsTheTurnAndKeepsTheHistory` ("No exception was
            thrown"). Cause: the stream used an unbounded channel, so the decoder could finish the whole reply before the
            consumer read its first chunk and cancelled. Fixed with a capacity-1 channel (upstream's callback is
            synchronous, so decoding waits for the consumer); abandoning a stream now cancels the turn
            (`AbandoningAStreamCancelsTheTurnAndFreesTheEngine`). Full suite passes under CPU load
      - [x] prefill / decode with embeddings from the inputs, per-layer embeddings of vision / audio data, mRoPE, video
            items, MiniCPM-V / FastVLM media prompts (see above and Phase 4)
      - [x] Streaming audio across turns: `SessionConfig.AudioModalityEnabled` / `VisionModalityEnabled` /
            `EnableAudioSessionAdvanced` (+ `EnableConfiguredModalities` of the C API), per-session audio contexts
            (created for streaming encoders, saved / restored when sessions switch, cloned with the session), the audio
            reset when the only audio session closes, the skipped empty prefill of a buffered streaming chunk,
            `AudioSessionAdvanced` (EncodeAudio, ResetAudio, FlushAudio, RunPrefill(audio data), ExtractAudioEmbeddings,
            FromSession). Ported: audio_session_advanced_test.cc on a real streaming model (`AudioSessionAdvancedTests`,
            plus per-session isolation / clone / release tests). Engine goldens `tests/golden/streaming_audio` (streaming
            encoder model; `tools/golden/make_streaming_audio_golden.py`, 8 cases with interleaved, cloned and closed
            conversations) match bit for bit
      - [x] Sessions sharing their processed context with their clones (`Engine/ContextHandler.cs`:
            `SharedProcessedContext`, `LockedLlmExecutor` with the prefix reuse of `RemoveMatchingTokens`,
            `MaybeTruncateProcessedTokens`, `CopyContextIfShared`, `SaveProcessedContextAndSeparateLoadedHandler`;
            `AcquireExecutorWithContextHandler` switches sharing sessions by runtime state only; released handlers are
            discarded unless a clone shares them; `SaveContext` keeps the recurrent state). Ported tests:
            `SharedContextFakeLmTest` (KV cache and recurrent fake LMs), the context-handler tests of
            resource_manager_test, `RemoveMatchingTokens` (`SharedProcessedContextTests`); the streaming-audio clone
            golden now continues the original too and matches (executor runs included). Not ported: the ring-buffer
            fake LM, `RestoreContext(LlmContext)` through a session
      - [x] Gemma 4's `merge_patches` (12B) and `skip_mel_spectrogram_extraction` paths against the engine: test model
            `tests/golden/multimodal_gemma4_merged` (merged 3x3 patch rows, 640-sample PCM audio frames; variant
            `gemma4_merged` of the generators), 26 cases match bit for bit (executor runs included)
- [x] Embedding engine (`Engine/EmbeddingEngine.cs`: `EmbeddingEngineImpl`, `EmbeddingOptions`, `EmbeddingResponse`,
      `SpecialTokens`; `Engine/EmbeddingEngineSettings.cs`; `Executor/Embedding/`: `EmbeddingExecutorSettings`,
      `EmbeddingExecutorBase`, `EmbeddingLiteRtCompiledModelExecutor` with batched text encoder signatures, input
      overflow truncate / chunk-and-average, cancellable `ComputeEmbeddingFromInputEmbeddings`, profiling, and the
      executor utils; `Executor/ExecutorSettingsBase.cs`). Special tokens (BOS / EOS, image / audio boundaries, end of
      vision / audio submodels), raw image (patchify) and audio preprocessing, lazy multimodal encoders with unload,
      text / vision signature selection by input length / vision tokens, output size and L2 normalization, batches in
      windows of 64 text requests. New interfaces for fakes: `VisionExecutorBase`, `AudioExecutorBase`,
      `ImagePreprocessor`. Ported tests: embedding_engine_settings_test (all), embedding_executor_settings_test (not the
      NPU / scoped cache file cases), embedding_litert_compiled_model_executor_utils_test (all),
      embedding_litert_compiled_model_executor_test (all but the Apple NPU case; 2 skipped: the LiteRT port's
      CompiledModel allocates every signature at creation, so broken batched signatures fail the compilation), and 105
      of embedding_engine_impl_test's 117 cases, plus its 11 CreateStreamingWeights cases (see streamed loading; the
      external-weights one also has a non-streaming counterpart, CreateWithExternalWeightsOnCpuMatchesInlineWeights).
      Not ported: the EmbeddingGemma v2 golden JSONs are used by no test in the repository and need
      the real model. Port notes: upstream's LITERT_ASSIGN_OR_RETURN status code conversion is reproduced
      (`LiteRtStatusMacros`); the engine owns the resources and environment it is given, like upstream

## Real model check (2026-12-23)

- [x] Qwen3-0.6B (`litert-community/Qwen3-0.6B`, `Qwen3-0.6B.litertlm`, 614 MB) runs end to end through
      `litert_lm_main` and conversations (thinking channel, multi-turn). Speed at 4 threads, alternating with
      upstream's engine (litert-lm-api 0.21.0, `Benchmark`, 64 prefill / 32 decode tokens) on an idle host: prefill
      87-94 tok/s vs 93-105, decode 13-15 vs 9.4-10.2 (an earlier 63 / 7 vs 65 / 7.5 was measured under load; the
      LiteRT port's attention matmul and masked softmax fixes are in its to-do.md, "Real LLM check").
- [x] Greedy multi-turn conversations (thinking channel included) are identical to upstream's engine, token counts
      too (`RealModelGoldenTests`, opt-in: set LITERT_LM_REAL_MODELS_DIR to a directory with Qwen3-0.6B.litertlm;
      goldens `tests/golden/real_models`, `tools/golden/make_real_model_golden.py`). Before, they diverged after 10-60
      tokens: the LiteRT port lacked XNNPACK's reduce_mean(sqr(x)) -> reduce_mean_squared rewrite (rsum2) used by
      the odml.rms_norm composites (LiteRT to-do.md, "Real LLM check").
- [x] Re-checked the goldens that allowed near-tie divergences (session decodes, conversations, constrained decoding,
      multimodal, thinking): with the LiteRT port's XNNPACK reduction rewrites every case now matches upstream exactly,
      so the near-tie replays are gone and those tests require identical replies. (Older notes above that mention
      near-ties describe the state before 2026-12-23.)
- [x] `litert_lm_main` printed decode tokens / speed from the conversation's token count, which left out tokens
      the history drops (Qwen3's thinking): it now prints the session's benchmark info like upstream.
- [ ] Not tried yet: a Gemma 3 / Gemma 3n model (gated on HuggingFace), multimodal models, models with
      odml.scaled_dot_product_attention / swiglu composites.

## LLGuidance (pure C#)

Port of the Rust constrained-decoding library upstream links (llguidance 1.9.1; versions from upstream's
`Cargo.lock`) to `src/LiteRT.LM.LLGuidance` (namespace `LiteRT.LM.LLGuidance`), no native library.

Stage 1 — foundation crates (done):
- [x] toktrie 1.9.1 (`TokTrie/`): `SimpleVob`, `bytes` helpers, `TokTrie` (compact trie, `AddBias` /
      `HasValidExtensions` walks with cancellation, greedy tokenization, `Filter`, EOS sets, debug printing),
      `IRecognizer` / `StackRecognizer` / `IFunctionalRecognizer`, `ITokenizerEnv` / `TokEnvWithTrie` /
      `ApproximateTokEnv`, `InferenceCapabilities` / `StepArg` / `Splice` / `Branch` (all of toktrie's API)
- [x] derivre 0.3.13 (`Derivre/`): hash-consed `ExprSet`, simplifier, derivatives, `NextByte`, relevance
      (emptiness / containment with fuel), byte compression, lazy-DFA `Regex`, `RegexBuilder` / `RegexAst`,
      `JsonQuote`, `MultipleOf` (`RemainderIs`), lookahead, search regexes, prefix trees, pretty printer
- [x] regex-syntax 0.8.9 replacement (`RegexSyntax/`): AST parser, HIR translator with smart constructors,
      interval sets, case folding, Unicode classes / properties / scripts from regex-syntax's own Unicode 16.0 tables
      (`tools/gen_llg_unicode_tables.py`, embedded compressed), UTF-8 sequences, errors with upstream's messages
- [x] Tests (`tests/LLGuidance/`): Rust unit tests of toktrie (svob, toktrie, recognizer, toktree, bytes) and derivre
      (basic, emptiness, fowler), goldens vs. the llguidance 1.9.1 wheel (`tools/golden/make_llguidance_golden.py`,
      `tests/golden/llguidance`: regex matches / errors / byte walks, token masks over a 557-token vocabulary,
      Unicode classes) and vs. derivre 0.3.13 itself (`tools/golden/derivre_golden`: identical `ExprSet` ids, sizes,
      printed forms, JSON quoting, search regexes, `next_byte`, DFA stats); randomized trie-walk / SimpleVob /
      .NET-regex / intersection tests

Stage 2 — llguidance 1.9.1 itself (done):
- [x] `earley/` (`Earley/`): grammar (+ optimizer, parametric grammars), lexerspec, regexvec, lexer, parser (Earley
      rows, grammar stack for nested grammars / `max_tokens`, hidden lexemes, captures, rollback, bias cache), slicer
      (`SlicedBiasComputer`, general / JSON slices), from_guidance, perf counters
- [x] root modules: `api` (TopLevelGrammar / GrammarWithLexer / limits, serde field names), `grammar_builder`,
      `hashcons`, `regex_rewrite`, `substring`, `output`, `logging`, `stop_controller`, `tokenizer_json`, `factory`,
      `cancellation`, `tokenparser`, `constraint`, `matcher` (`Matcher`: compute_mask, consume_token(s), rollback,
      is_accepting / is_stopped, compute_ff_tokens, errors, clone / deep clone)
- [x] `lark/` (`Lark/`): lexer, parser, ast, compiler, common (`%json`, `%regex`, `%llguidance`, special tokens,
      lazy / greedy lexemes, `max_tokens`, `stop` / `suffix`, `temperature`, nested `@sub` grammars, `%ignore`)
- [x] `json/` (`Json/`): schema IR (normalize / intersect / disjointness), compiler (x-guidance options), numeric
      (int / float ranges, multipleOf), formats (generated by `tools/golden/gen_llg_formats.py`), shared context;
      `Context.cs` replaces the `referencing` crate (drafts 4-2020-12, `$id` / `$anchor` / JSON pointers, URI
      resolution, referencing's error messages); `SerdeJson.cs` ports serde_json's parser (u64 / i64 / f64 numbers
      without float_roundtrip, preserve_order, recursion limit 128, error messages with `from_str` and `from_reader`
      line / column positions, the derived `RegexExt` deserializer)
- [x] `LlgConstraint.cs`: C#-idiomatic equivalent of the C API LiteRT-LM uses (`LlgTokenizer.Create` =
      llg_new_tokenizer_v2 with a tokenize delegate / tokenizer.json / extra EOS tokens; `LlgConstraintInit` =
      llg_constraint_init_set_defaults; `LlgConstraint.New{,Regex,Json,Lark,Any}`, `ComputeMask`, `CommitToken`,
      `Clone`, `IsStopped`, `Error`, `Temperature`, `FlushLogs`; sticky errors drop the constraint like `set_error`)
- [x] Tests: `matcher_cases.json.gz` (434 grammars incl. 131 extracted from the crate's tests/test_lark.rs and
      test_ll.rs, 200 error cases with exact messages, 1361 token walks / 7849 steps: masks, accepting, stopped,
      ff tokens, rollback) and `matcher_real_tok.json.gz` (49152-token BPE tokenizer.json from runtime testdata via
      LiteRT.LM's `HuggingFaceTokenizer`) vs. the 1.9.1 wheel (`tools/golden/make_llguidance_matcher_golden.py`);
      the stage-1 `token_masks.json` `llg` steps reproduced by the Matcher; inline Rust tests of regex_rewrite,
      substring and json/numeric; serde_json checks; randomized mask properties (masked tokens consumable, mask ⊆
      plain trie walk for regexes, rollback restores masks, clones agree); `LlgConstraint` facade tests
- [x] Perf (`JsonSchemaMaskPerformance`, `tools/golden/bench_llguidance_wheel.py`): JSON-schema walk over a 128000-token
      vocabulary (runtime testdata BPE + generated words), 23 masks: wheel 55-100 us/mask; C# 90-100 us/mask in a
      standalone warmed-up loop (300 walks), 200-350 us/mask inside the xUnit host (fewer warm-up walks)
- Deviations (each has a `// Port note:`): Rust HashMap iteration order is unspecified upstream (any order is used);
  panics become `InvalidOperationException` and are reported as `panic: ...` where upstream catches them (no
  `<backtrace>`); lexer / grammar tables are shared between clones (Rust `Arc`); the lark lexer DFA is built once and
  cloned per grammar; `json_validation.rs` (feature-gated `jsonschema` crate) and `ffi_par.rs` (rayon) are not ported
- [x] The crate's tests/test_json_*.rs (arrays, enum_const, objects, primitives, schema_combinations, string_format,
      x_guidance), test_raw_parser.rs, test_stop.rs and test_bias_cache.rs, case for case (`LlgCrate*Tests.cs`; rstest
      cases / values as xUnit InlineData, 1435 test cases), over a port of their helpers (`LlgTestUtils.cs`:
      llg_test_utils' acceptance helpers and the Phi-3.5-mini-instruct token env of toktrie_hf_tokenizers' ByteTokenizer,
      n_vocab 35000). The tokenizer.json is checked in (`tests/golden/llguidance/phi35_tokenizer.json.gz`, MIT); the
      env's token bytes and tokenizations match the 1.9.1 wheel's LLTokenizer (`phi35_tok_env.json`,
      `tools/golden/make_llguidance_crate_test_data.py`). Port note: test_raw_parser's Llama-3.1 factory runs over the
      Phi-3.5 env (no assertion depends on Llama's ids). Added for them: `Matcher.TestTriggerLexerError`
      (test_trigger_lexer_error)
- [x] cancellation.rs tests (`LlgCrateCancellationTests`, all 21): the crate's test-only checkpoints (trie, forced,
      agenda, skip, lexer / start_transition, hidden, hidden_recursive, slice, publication) are in the port behind
      `CancellationCheckpoints` (on only while a test has hooks installed); interrupted operations run on worker
      threads like the Rust tests
- [ ] Perf: per-node cost of the trie walk with the Earley recognizer (~18 ns/node in string lexemes) and
      derivative computation on cold lexer states are the remaining gaps to upstream

Stage 3 — integration (done):
- [x] `Components/ConstrainedDecoding/ConstraintProvider.cs`: constraint_provider{,_config}.h, llg_constraint_config.h
      (LlGuidanceConfig, AddStopTokensAsEosIds, LlgConstraintType, LlGuidanceConstraintArg), external_constraint_{config.h,
      provider}, constraint_provider_factory, tool_choice.h (+ the C API's ParseToolChoice as `ToolChoice.Parse`),
      tool_utils; `IConstraint` gains constraint.cc's default ComputeMask-from-ComputeBitmap; `FakeConstraint.cs`
- [x] `LlgConstraint.cs`: llg_constraint.{h,cc} (states own clones, mask_computed mirroring, sticky errors, EOS-only
      mask once stopped, ComputeBitmap) and llg_constraint_provider.cc (SentencePiece / GPT-2 byte-level token decoding,
      special tokens as 0xFF-prefixed, tokenization probes, TokenizesVerbatim fallback to approximate greedy,
      CreateLlgToolCallConstraintProvider)
- [x] `LlgToolCalls.cs`: llg_tool_call_utils, llg_fc_tool_calls, llg_python_tool_calls, llguidance_schema_utils (grammar
      strings byte-identical to upstream's; ported tests compare them / accept-reject the same texts)
- [x] Integration: `DecodeConfig.Constraint`, Tasks (user constraint wrapped by the thinking budget constraint),
      `ConversationConfig.EnableConstrainedDecoding` / `ConstraintProviderConfig`, `OptionalArgs.DecodingConstraint` /
      `ToolChoice`, CreateDecodeConfig (message constraint > tool choice constraint > preface tools' default
      constraint; prompt-opened channels hold the constraint back), Clone; `CreateConstraint` and
      `Create(..., tokenizer, stop tokens, enable_constrained_decoding)` for Gemma 3, Gemma 4 (GetFirstSpecialToken
      for the channel tokens, constraint_mode, allowed_function_names) and FunctionGemma (constraint_mode from the
      metadata)
- [x] Ported tests (`tests/ConstrainedDecoding/`): llg_constraint_test, llg_constraint_provider_test (incl. the Gemma 3
      SentencePiece, dummy-prefix SentencePiece and HuggingFace cases), llg_tool_call_utils_test,
      llguidance_schema_utils_test, llg_python_tool_calls_test (49 tests), llg_fc_tool_calls_test (55 tests),
      tool_utils_test, constraint_provider_factory_test, external_constraint_provider_test, constraint_test, the
      processors' CreateConstraint tests (gemma3 / lfm2 / factory); test bodies of the two big tool call tests were
      translated mechanically from upstream (expected strings identical)
- [x] Engine goldens (`tests/golden/constrained_decoding`, `tools/golden/make_constrained_decoding_golden.py`, 103 cases):
      response formats (regex, JSON schema, errors with llguidance's grammar excerpts) and tool choices on test_lm,
      fake_gemma4 (no tool call tokens: the engine's "unknown special token" errors), the DeepSeek and no-model-type
      test models and `gemma4_tools_test.litertlm` (new `gemma4_tools` variant of make_multimodal_gemma4_test_model.py:
      Gemma 4's tool tokens and thought channel; FC calls parsed into tool_calls, thinking, tool response turns),
      greedy and seeded; all match (two seeded test_lm replies via the near-tie replay with the constrained logits)
- [x] Perf (`ConstrainedDecodingPerformanceTests`, 128000-token vocabulary, JSON schema, host path): 134-470 us/token in
      the xUnit host on this shared machine (llguidance's compute_mask 90-300 us of it, the mask application ~45-57 us),
      ~149 KB allocated per token, nearly all llg_clone_constraint's state copy (upstream clones per token too) plus the
      new state's 16 KB mask buffer; the mask buffer is reused across ComputeMask calls of a state, stopped / all-allowed
      masks are shared, and runs of disallowed words are filled at once
- Deviations (`// Port note:`): upstream's gemma4_sentencepiece.model is not in this checkout, so llg_fc_tool_calls_test
  uses a small Gemma 4-like SentencePiece model (`tests/golden/constrained_decoding/gemma4_like_sentencepiece.model`,
  `tools/golden/make_gemma4_like_tokenizer.py`) with Gemma 4's control tokens at the ids the test needs; the
  litert-lm-api 0.21.0 wheel predates the byte-level BPE decoding of the provider (issue #3510: on byte-level
  vocabularies it can't emit spaces / newlines under a constraint), so the goldens run with the internal
  `LlgConstraintProvider.EmulateWithoutByteLevelBpe` hook and port tests check the fixed behavior; vocabularies with
  invalid UTF-8 pieces come through `ITokenBytesVocabulary` (the port's `GetTokens` returns .NET strings); tool
  descriptions are System.Text.Json nodes (nlohmann's `contains` / auto-vivification emulated)
- [x] litert_logit_mask_runner (2026-12-24, `Components/ConstrainedDecoding/LiteRtLogitMaskRunner.cs`): the host fast
      path, the staging buffers (incremental dirty-token resets, disallowed stamps, FP16 bans with weight 0 and -65504),
      the seven mask graph variants (bias / weight / sign-dependent, reciprocal or explicit weight_neg) written as TFLite
      flatbuffers (`MaskGraphWriter`, standing for LiteRT's tensor graph builder) and compiled lazily with LiteRT's
      CompiledModel, in place on the caller's buffer, the copy-back graph for GPU accelerators, and the host fallback for
      masks the graphs cannot express. `ConstrainedDecoder.Create(constraint, batch, env, accelerator, forceGraphOnHost)`
      and `ProcessLogits(TensorBuffer)` through the runner; `RepetitionPenaltyMask` (repetition_penalty_constraint.h),
      which the repetition penalty constraint now returns. Tests: all 37 cases of litert_logit_mask_runner_test.cc
      (`LiteRtLogitMaskRunnerTests`, graphs on LiteRT's CPU like upstream), and constrained_decoder_test's
      force_graph_on_host cases now run the graphs. FP16 graphs needed FLOAT16 SUB / DIV / RELU in the LiteRT port
      (XNNPACK's f16 path; LiteRT commit 50f0ec4). Port notes: upstream's GPU options for the mask graphs (external tensor
      patterns) have no LiteRT-port counterpart, and the GPU path is unvalidated (no GPU); `Tasks` still creates the
      decoder for the host (the C# executor exposes no environment), which on the CPU is the path upstream's kCpu runner
      takes for host-memory logits.
- [ ] Not ported: constraint_provider_factory_noop_test / llg_constraint_provider_noop (builds without llguidance). (The
      constraint cases of conversation_test.cc are now ported in `ConversationTests`.)
- [x] Also ported (`DecodingConstraintUnitTests.cs`): suppress_tokens_{config,constraint}_test,
      no_repeat_ngram_{config,constraint}_test (without the hash-collision cases: the port keys prefixes by their
      tokens), repetition_penalty_{config,constraint}_test (float logits; the masks have no tflite::half path); a
      randomized check of the optimized BitmapLogitMask.Apply against the per-bit reference
- [x] Unit tests of the earlier constraints (`LogitMaskTests.cs`, `CompositeConstraintTests.cs`,
      `ConstrainedDecoderTests.cs`): logit_mask_test, composite_constraint_test, constrained_decoder_test, all cases;
      the kFloat / kHalf param tests run with `System.Half` logits too (also those of suppress_tokens / repetition_penalty
      / no_repeat_ngram_constraint_test). Brought up to upstream for them: `MaskType` (`LogitMask.Type`), half
      `Apply` overloads, the uint32-word / bool-span BitmapLogitMask constructors, `SparseLogitMask.CreateBiases` /
      `CreateWeights`, `CompositeLogitMask` `Count` / `IsEmpty`, `CompositeConstraint.Create` (validation),
      `CompositeState`, `AddUnownedConstraint`, `ComputeBitmap` (with the Unimplemented-to-mask fallback),
      `ConstrainedDecoder.CreateForHost` and the TensorBuffer `ProcessLogits` / `UpdateState` (float32 and float16
      logits; the executor now masks float16 logits instead of failing). Port bug fixed: a negative vocabulary size made
      BitmapLogitMask.Apply throw (upstream disallows every logit). (The masking graphs are now ported: see
      litert_logit_mask_runner below.)
- [ ] Perf: avoid the per-token llg clone (a state pool or in-place commit when the old state is dropped). Measured
      (PerTokenOverhead128kVocabulary, 128000-token JSON walk): the clone is ~6 us and 36 KB of ~117 us and 148 KB per
      token, so it would need an API change (consuming ComputeNext) for ~5%; the rest of the allocation is the per-state
      mask buffer and llguidance's mask