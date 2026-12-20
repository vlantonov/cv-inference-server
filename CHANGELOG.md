# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Docker container build (minor, build/tooling).** A self-contained,
  **CPU-only** multi-stage [`Dockerfile`](Dockerfile) at the repo root. The
  `builder` stage (pinned `ubuntu:24.04`) installs only the CI toolchain
  (`cmake g++ make ca-certificates util-linux`), configures and builds the CPU
  Release, **runs the full `ctest` suite in-image** (a red suite aborts the image
  build), runs the deterministic MNIST smoke check (`predicted digit: 7`), then
  `cmake --install`s into `/opt/cv-inference-server`. The slim `runtime` stage
  (`ubuntu:24.04`) adds only `libstdc++6`, copies the install tree (`bin/` +
  `share/cv-inference-server/mnist/` assets), runs as a **non-root** system user
  (`cvis`, uid/gid 999), and defaults to `CMD ["cvis-server"]`. Verified locally:
  image builds in ~1m54s, in-image `ctest` → `100% tests passed … out of 46`,
  runtime image size ~78.9 MB, `docker run --rm <image> cvis-mnist-demo` →
  `predicted digit: 7`, default `cvis-server` boots the core pipeline
  (gRPC gated OFF) and drains gracefully on SIGTERM. `EXPOSE 50051 9090` is
  informational only — the CPU-only build does **not** bind those ports (gRPC /
  metrics HTTP stay gated). No new source / CMake / test changes.
- **`.dockerignore`** keeping the build context small (excludes `build/`,
  `build-*/`, `.git/`, `dist/`, `.deps/`, and local artifacts).
- **Docker build CI job (patch).** New `Docker` workflow
  ([`.github/workflows/docker.yml`](.github/workflows/docker.yml)) on push/PR to
  `main`: it runs `docker build` (so the in-image `ctest` suite gates the build),
  smoke-tests the MNIST demo on the slim runtime image, and prints the image size.
  Lean and free-tier safe — **no registry push, no secrets**. Design notes:
  [docs/ci-cd/cv-inference-server-pipeline.md](docs/ci-cd/cv-inference-server-pipeline.md).

### Notes

- **No registry publishing yet** — the Docker workflow only proves the image
  builds and runs; nothing is pushed.
- **GitLab Docker mirror intentionally deferred** — a GitLab equivalent would need
  a privileged `docker:dind` service, heavier than the repo's "plain apt packages"
  CI contract; it is deferred rather than half-wired.

## [0.3.0] — 2026-12-19

A real, dependency-free CV model now runs on the **default CPU build** and is
exercised in CI, turning the "serving pipeline" slice into an end-to-end CV demo
a reviewer can actually run — while preserving the honest, dependency-free CPU
promise and the gated/deferred buckets.

### Added

- **Real MNIST classifier backend (`MnistBackend`).** A genuine, dependency-free
  MNIST digit classifier: a 2-layer MLP (`input {N,1,28,28}` float32 normalised to
  `[0,1]` → `Dense(32)+ReLU → Dense(10)` → `logits {N,10}`), registered in the
  backend factory under the stable name **`"mnist"`** as an always-built builtin
  alongside `FakeBackend`. Weights are maintainer-trained offline (~96.7% MNIST
  **test** accuracy) and embedded as a committed C++ source — no runtime file IO
  and **no new mandatory dependency**. A capability demonstrator, not a
  production-grade classifier (FR-32–FR-38, design `docs/design/cv-model.md`).
- **`cvis-mnist-demo` example app.** A new always-built example (built when
  `CVIS_BUILD_EXAMPLES=ON`, default ON) that drives the **real**
  `DynamicBatcher → Scheduler → MnistBackend → demux` pipeline on a bundled 28×28
  PGM digit image and prints the predicted digit plus softmax probabilities, with a
  dependency-free PGM loader. Ten bundled samples
  `apps/mnist_demo/assets/digit_0.pgm` … `digit_9.pgm`, each classified correctly
  (FR-39/FR-40; `apps/mnist_demo/README.md`).
- **`"mnist"` in the server default config.** The always-built classifier is added
  to `cvis-server`'s default config, so the server serves it where gRPC is enabled.
- **`CVIS_BUILD_EXAMPLES` CMake option** (default ON) gating the example apps.
- **MNIST backend unit tests.** New `tests/test_mnist_backend.cpp`: golden argmax +
  logits within 1e-3, determinism, batching, input-contract rejection paths,
  per-request demux, pipeline integration, factory-by-name, and empty-batch. The
  suite is now **46 GoogleTest tests** (was 34).
- **Deterministic MNIST demo smoke check in CI.** CI runs `cvis-mnist-demo` and
  asserts `predicted digit: 7` for the bundled default image.
- **Offline weight regeneration tool.** `tools/train_mnist_mlp/` reproduces the
  embedded weights (and the ten sample PGMs) from public MNIST. It is a
  **build-time-only** developer tool — **not** a repo build dependency and **not**
  run in CI; only the maintainer's derived numeric weights are redistributed (R-4).

### Changed

- **Executables now emit to `build/bin/`** via `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, so
  the documented `./build/bin/cvis-*` run commands (server, bench, mnist-demo) are
  correct as written.

### Notes

- **FR-41 (gated real-ONNX CV showcase) is deferred** — the always-built
  `MnistBackend` covers the CPU-tested demo this iteration; the gated ONNX Runtime
  real-model path remains designed-but-deferred and, if added, stays OFF by default
  and excluded from CPU CI. The honest "what runs where" matrix is unchanged: the
  CV model lives in the ✅ CPU/CI-tested bucket; gRPC/ONNX/TensorRT stay gated.
- The demo model is deterministic within a documented tolerance (predicted class
  exact; logits within abs 1e-3) so the behaviour is CI-asserted (FR-37/NFR-17).

## [0.2.0] — 2026-11-28

### Added

- **Doxygen documentation setup (minor).** Opt-in `CVIS_BUILD_DOCS` CMake option
  (default OFF) adding a non-ALL `docs` target (`cmake/Docs.cmake`) that renders
  HTML-only API docs into the build tree (`build/docs/html/index.html`) from a
  CMake-substituted `docs/Doxyfile.in`. GraphViz `dot` and C4-PlantUML are enabled
  (SVG graphs). New Doxygen pages under `docs/doxygen/`: a `@mainpage`, per-module
  `@defgroup` declarations, and a **C4 Component View** (`c4_components.dox`)
  embedding a C4-PlantUML diagram of the real unidirectional `cvis_*` module
  dependencies (gated layers marked). Build locally with
  `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCVIS_BUILD_DOCS=ON &&
  cmake --build build --target docs` (needs `doxygen graphviz plantuml`). Design
  note: `docs/design/doxygen-c4.md`.
- **API doc comments (patch).** Doxygen comments added across the public headers of
  `cvis_core`, `cvis_backends`, `cvis_batching`, `cvis_scheduler`, `cvis_metrics`,
  `cvis_api`, and `cvis_runtime`, plus the `cvis-server` and `cvis-bench` mains —
  rendering nine module group pages.
- **Docs publishing via CI (patch).** Default-branch-only publishing of the
  rendered docs to **GitHub Pages** (`Docs` workflow, `.github/workflows/docs.yml`:
  build + deploy) **and** **GitLab Pages** (`pages` job + `pages` stage in
  `.gitlab-ci.yml`). Requires one-time repo enablement (GitHub *Settings → Pages →
  Source: GitHub Actions*; GitLab *Deploy → Pages*); see
  `docs/ci-cd/cv-inference-server-pipeline.md`.

## [0.1.0] — 2026-09-07

Initial implementation: a CPU vertical slice of a real-time CV model serving
system, with the GPU/accelerated layers designed and wired but gated OFF by
default.

### Added

- **Requirements & design docs.** SRS (`docs/requirements/SRS.md`) and the design
  specification with interface signatures and Mermaid data-flow
  (`docs/design/architecture.md`, `docs/design/interfaces.md`).
- **Core (`cvis_core`).** Value types — `Tensor`/`TensorView`, `DataType`, `Shape`,
  `InferRequest`/`InferResponse`, `Status`, and an `Expected` error channel.
  Move-only, RAII tensors; no I/O, no GPU.
- **Backends (`cvis_backends`).** `IInferenceBackend` abstraction with a
  factory; `FakeBackend` (echo) always built. `OnnxRuntimeBackend` (CPU EP always,
  CUDA EP under CUDA) and `TensorRtBackend` present but compiled only when their
  deps/flags are enabled; unknown/unavailable backends fail gracefully with a
  reason.
- **Dynamic batching (`cvis_batching`).** `DynamicBatcher` coalesces per model,
  flushes on **max batch size OR max-wait deadline**, demultiplexes results back to
  each correlation id, supports a disable (batch-of-one) path, and applies
  bounded-queue backpressure (`RESOURCE_EXHAUSTED`).
- **Scheduling (`cvis_scheduler`).** `Scheduler` with round-robin fairness
  (no starvation), bounded in-flight batches, worker pool, and error propagation.
- **Metrics (`cvis_metrics`).** `MetricsRegistry` (counters/gauges/histograms)
  with Prometheus text exposition; HTTP `/metrics` exposer gated behind
  prometheus-cpp.
- **gRPC API (`cvis_api`).** Unary `Infer` + streaming `StreamInfer` and
  health/readiness, marshalling proto ↔ core. Gated behind `CVIS_ENABLE_GRPC`
  (protobuf + gRPC). Management `LoadModel`/`UnloadModel` present in the proto
  contract but deferred (may return `UNIMPLEMENTED`) per FR-5 / OQ-6.
- **Runtime (`cvis_runtime`).** `Config` loader (full YAML + CLI11 when available,
  with a dependency-free argv/default fallback), `ModelRegistry`, and `ServerApp`
  lifecycle with startup model load and graceful `SIGINT`/`SIGTERM` shutdown.
- **Executables.** `cvis-server` (composition root) and `cvis-bench`.
- **Benchmark harness.** `cvis-bench` sweeps batch × concurrency and reports
  p50/p99/mean/max latency + throughput as JSON (stdout + file) and CSV, with
  hardware/reproducibility metadata. CPU path runs everywhere; `cuda`/`vulkan`
  cells are marked `unavailable` without the corresponding build flag + GPU host.
- **Quality.** 34 GoogleTest unit tests; clean AddressSanitizer/UBSan and
  ThreadSanitizer runs.
- **CI/CD & packaging.** GitHub Actions and GitLab CI pipelines (CPU Release
  build + full test suite, plus an ASan/TSan sanitizer matrix); CPack TGZ
  packaging and a release-on-tag workflow that builds, tests, packages, and
  attaches the tarball to the GitHub Release. Nothing has been published yet.

### Fixed

- **D-1 (sanitizer/CI stability).** Under sanitizers on high-ASLR-entropy kernels,
  build-time GoogleTest discovery aborted with
  "ThreadSanitizer: unexpected memory mapping". Fixed by deferring enumeration with
  `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` and running the sanitizer
  suite under `setarch -R` (ASLR disabled), making the sanitizer jobs reproducible
  without a build-time wrapper.

### Notes

- All GPU/Vulkan build options (`CVIS_ENABLE_CUDA`, `CVIS_ENABLE_TENSORRT`,
  `CVIS_ENABLE_VULKAN_BENCH`) default OFF; heavy serving deps (gRPC, ONNX Runtime,
  prometheus-cpp HTTP, YAML/CLI config) auto-gate OFF when absent so a bare CPU
  host yields a green build + tests.
- Deferred to later iterations: runtime model load/unload (FR-5 / OQ-6), automated
  GPU CI (R-1), the Vulkan benchmark compute path (OQ-1 / R-5), and empirical GPU
  latency baselining (NFR-1 / OQ-2).

[Unreleased]: https://github.com/vladiant/cv-inference-server/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/vladiant/cv-inference-server/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/vladiant/cv-inference-server/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/vladiant/cv-inference-server/releases/tag/v0.1.0
