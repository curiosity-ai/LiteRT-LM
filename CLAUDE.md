# CLAUDE.md — LiteRT-LM C# / .NET 11 port

This branch hosts a **faithful, high-performance C# port of LiteRT-LM** (the
on-device LLM runtime: `.litertlm` container, tokenizers, samplers, the
LiteRT `CompiledModel` executor with KV cache, `Engine` / `Session` /
`Conversation`) targeting **.NET 11**. The upstream C++ sources in this
repository are the specification; the port lives entirely under `dotnet/`.
The task backlog and phase plan are in [`to-do.md`](to-do.md) — keep it
current as work lands.

The model runtime underneath is the C# LiteRT port from
[curiosity-ai/LiteRT](https://github.com/curiosity-ai/LiteRT) (`dotnet/`,
branch `claude/loving-planck-ta0ya3` until merged). Its packages are not
published yet, so they are **built locally** into `dotnet/artifacts/packages`
and consumed as NuGet packages (`LiteRT`, `LiteRT.Runtime`, `LiteRT.Schema`,
`LiteRT.Gpu`, version `0.1.0-local.<timestamp>`, referenced as `0.1.0-*`).

## Goals (in priority order)

1. **Correctness / fidelity** — same tokens, same logits (within float
   tolerance) and, with the same seed, the same sampled text as upstream
   LiteRT-LM on CPU. Validate against the `litert-lm-api` Python wheel
   (upstream's native engine) and the upstream unit tests.
2. **Performance** — comparable to upstream on CPU: no per-token heap
   allocations in prefill/decode, KV cache updated in place, SIMD
   (`TensorPrimitives`, `Vector*`) in samplers and scoring.
3. **API parity** — `Engine`, `Session`, `Conversation`, `EngineSettings`,
   `SessionConfig`, `SamplerParameters` mirroring `runtime/engine/*.h` and
   `runtime/conversation/*.h`.
4. **GPU / NPU, multimodal (vision, audio), speculative decoding** — later.

## Layout

```
dotnet/
  LiteRT.LM.slnx               solution
  build.sh                     installs the SDK if needed, packs LiteRT locally, builds, runs tests
  pack-litert.sh               dotnet pack of ../../LiteRT/dotnet (LITERT_DOTNET overrides) -> artifacts/packages
  nuget.config                 local-litert source (LiteRT.*) + nuget.org (everything else)
  Directory.Build.props        net11.0, LangVersion preview, unsafe, nullable, warnings-as-errors, LiteRTVersion
  src/LiteRT.LM.Schema/        port of schema/core: .litertlm header reader (Generated/ is GENERATED)
  src/LiteRT.LM/               port of runtime/: protos (compiled in place from runtime/proto),
                               tokenizers, components, executor, engine, conversation
  src/LiteRT.LM.Builder/       port of schema/core/litertlm_writer and python/litert_lm_builder (builder,
                               peek / unpack, CLI; protobuf text format, TOML reader)
  tests/LiteRT.LM.Tests/       xUnit: ported upstream tests + golden tests vs litert-lm-api
  tools/gen_schema.py          litertlm_header_schema.fbs -> C# reader generator (from the LiteRT port)
  tools/gen_hf_unicode_scripts.py  tokenizers crate scripts.rs -> Tokenizer/HuggingFace/HfUnicodeScripts.g.cs
  tools/litertlm_builder/      port of litertlm_builder_cli.py (dotnet run tools/litertlm_builder/litertlm_builder.cs -- ...)
  tools/litertlm_peek/         port of litertlm_peek_main.py
```

Upstream ↔ port mapping:

| Upstream (C++)                                    | Port (C#)                                  |
|---------------------------------------------------|--------------------------------------------|
| `schema/core/litertlm_header_schema.fbs`          | `LiteRT.LM.Schema/Generated/LitertlmHeader.g.cs` |
| `schema/core/litertlm_{header,read}.{h,cc}`       | `LiteRT.LM.Schema/LitertlmHeader.cs`        |
| `schema/core/litertlm_writer.{h,cc}`             | `LiteRT.LM.Builder/LitertlmWriter.cs`       |
| `python/litert_lm_builder/*.py`                   | `LiteRT.LM.Builder/*.cs`                    |
| `runtime/proto/*.proto`                           | compiled by Grpc.Tools, namespace `Litert.Lm.Proto` |
| `runtime/components/*`                            | `LiteRT.LM/Components/*.cs`                 |
| `runtime/components/tokenizer/*`, `support/tokenizer/*` | `LiteRT.LM/Tokenizer/*.cs`            |
| `runtime/executor/*`                              | `LiteRT.LM/Executor/*.cs`                   |
| `runtime/engine/*`                                | `LiteRT.LM/Engine/*.cs`                     |
| `runtime/conversation/*`                          | `LiteRT.LM/Conversation/*.cs`               |

## Build & test

```bash
curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 11.0 --quality preview --install-dir $HOME/.dotnet
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet DOTNET_CLI_TELEMETRY_OPTOUT=1
git clone -b claude/loving-planck-ta0ya3 https://github.com/curiosity-ai/LiteRT ../LiteRT   # next to this repo
cd dotnet && ./build.sh        # packs LiteRT, builds, tests; SKIP_LITERT_PACK=1 reuses existing packages
```

After changing the LiteRT port, run `./pack-litert.sh` again: the new
timestamped version wins over the old one (`0.1.0-*` floats to the newest).
Prune `artifacts/packages` and `~/.nuget/packages/litert*` if it grows.

Golden data / reference runtime (upstream's native engine):

```bash
python3 -m venv /tmp/lmvenv && /tmp/lmvenv/bin/pip install litert-lm-api numpy
```

## Conventions

- **Port, don't redesign.** Follow upstream control flow and names. When
  deviating for .NET reasons, leave a `// Port note:` comment explaining why.
- Each ported file starts with a header naming the upstream file(s) it ports.
- `absl::Status` errors become exceptions (`LitertlmException` in the schema
  layer; `LiteRtLmException` with the upstream status code in the runtime).
  Keep upstream's error messages so ported tests can match them.
- Every component gets its upstream `*_test.cc` ported (same cases, same
  test data in `runtime/testdata`, `schema/testdata`, `support/tokenizer/testdata`).
- End-to-end paths get golden tests against `litert-lm-api` outputs (tokens,
  greedy decode, scores). Never edit golden outputs by hand.
- Where upstream's results depend on the C++ standard library (`std::default_random_engine`, sort / heap tie
  orders), follow libc++: LiteRT-LM's released binaries (and the `litert-lm-api` wheel the goldens come from)
  are built with clang and libc++.
- Chat templates: upstream renders them with the Rust minijinja 3.1.0 crate; the port's `Components/Jinja` follows
  that crate's semantics (not Python Jinja2). Goldens come from `tools/golden/make_jinja_golden.py`, which builds
  upstream's `minijinja_template.rs` environment with cargo (`tools/golden/jinja_golden`) and also renders
  minijinja 3.1.0's own test_vm inputs with it (`tests/golden/jinja/minijinja_engine.json`).
- The LiteRT port's default kernels reproduce XNNPACK (the engine's CPU path); its exact mode
  (`LlmExecutorSettings.ExactRequantization`) reproduces TFLite's builtin kernels instead.
- No per-token heap allocations on the prefill/decode hot path.
- Warnings are errors. Nullable enabled.
- Do not modify upstream C++ sources on this branch. Fixes needed in the
  LiteRT port go to the LiteRT repository, then `./pack-litert.sh`.
- Update `to-do.md` in the same commit as the work.
