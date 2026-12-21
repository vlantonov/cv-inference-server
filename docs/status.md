# Project status — cv-inference-server

- **Project:** `cv-inference-server`
- **Doc type:** Running project status (PM-facing ground truth)
- **CMake version:** 0.3.0 (release tag applied separately by the PM via the
  semver-version-publish skill)
- **Last updated:** 2026-12-20 (Documentation stage)

This is the concise, authoritative summary of *what is actually implemented and
validated* versus designed-but-gated versus deferred. It exists so the next
planning pass sees accurate ground truth. It is consistent with the code and the
gating reality as of this update.

---

## One-line summary

A **CPU vertical slice** has shipped: the dependency-free core (batching,
scheduling, fake backend, a **real MNIST digit-classifier backend**, metrics)
builds green and is fully tested on a bare CPU host; the gRPC / ONNX Runtime /
TensorRT / Vulkan layers are designed, wired, and auto/flag-gated OFF, validated
only where their deps or GPU hardware are present.

---

## Capability status by phase

| Phase | Scope | Status |
|---|---|---|
| **1–3** | Core value types, backend abstraction + `FakeBackend`, dynamic batching, fair scheduling, metrics registry + Prometheus text | ✅ **Implemented & tested** on CPU (46 GoogleTest tests, ASan + TSan clean, in CI). |
| **CV demo** | Real **MNIST digit classifier** (`MnistBackend`, dependency-free 2-layer MLP), `"mnist"` always-built builtin in the default config, and the `cvis-mnist-demo` example driving the real batcher→scheduler→backend→demux pipeline | ✅ **Implemented & CI-tested** on the default CPU build (golden-value/determinism/input-contract tests + a deterministic demo smoke check). Capability demonstrator (~96.7% MNIST test accuracy), not production-grade. No new mandatory dependency. FR-32–FR-40; **FR-41 (gated real-ONNX showcase) deferred**. |
| **4** | GPU/accelerated serving: gRPC transport, ONNX Runtime (CPU + CUDA EP), TensorRT backend, HTTP `/metrics`, YAML/CLI config | ⚙️ **Code present, gated.** Auto-gated by dependency detection or opt-in flags; compiled and exercised only where deps/GPU exist — **not** in CPU CI. |
| **5** | Benchmark harness | ✅ CPU path **runnable everywhere** (batch × concurrency sweep, p50/p99/mean/max + throughput, JSON + CSV, reproducibility metadata). ⚙️ CUDA cells GPU-only; Vulkan best-effort/stub. |
| **Docs** | Generated API documentation (Doxygen) | ✅ **Shipped.** Doxygen comments across all `cvis_*` headers + mains (nine module pages), `@mainpage`, and a **C4 Component View** diagram (C4-PlantUML). Opt-in `CVIS_BUILD_DOCS` / non-ALL `docs` target; published to GitHub + GitLab Pages on the default branch via CI (pending one-time Pages enablement). |
| **Packaging** | Container image (Docker) | ✅ **Shipped & CI-verified.** Self-contained, CPU-only, multi-stage `Dockerfile` (builder runs the full `ctest` suite + MNIST smoke in-image; slim non-root runtime image ~78.9 MB). Built on push/PR by the `Docker` workflow. **No registry publishing yet**; **GitLab Docker mirror deferred**. |

---

## Detailed status

### Implemented & CI-verified (CPU)
- `cvis_core`, `cvis_backends` (`FakeBackend` + `MnistBackend` + factory),
  `cvis_batching`, `cvis_scheduler`, `cvis_metrics`.
- **Real MNIST digit classifier** (`MnistBackend`): dependency-free 2-layer MLP,
  `{N,1,28,28}` float32 → `logits {N,10}`, embedded maintainer-trained weights
  (~96.7% MNIST test accuracy), registered as the always-built `"mnist"` builtin
  and added to the server default config. Deterministic within a documented
  tolerance (predicted class exact; logits within abs 1e-3). Capability
  demonstrator, not production-grade.
- `cvis-mnist-demo` example app: drives the real `DynamicBatcher → Scheduler →
  MnistBackend → demux` pipeline on bundled 28×28 PGM digits (ten samples, each
  classified correctly) and prints the predicted digit + softmax probabilities.
  Built with `CVIS_BUILD_EXAMPLES` (default ON); executables emit to `build/bin/`.
- Offline weight-regeneration tool `tools/train_mnist_mlp/` — build-time-only
  developer tool, **not** a repo build dependency and **not** in CI.
- `cvis-server` core pipeline boot (batcher + scheduler + registry) with a default
  `echo`/`fake` model and graceful shutdown.
- `cvis-bench` CPU sweep with JSON/CSV output.
- 46 GoogleTest unit tests (incl. `MnistBackend` golden-value/determinism/
  input-contract/pipeline tests); ASan/UBSan + TSan matrix; CPack TGZ packaging;
  release-on-tag workflow (nothing published yet).
- CI on GitHub Actions **and** GitLab CI (build+test + sanitizer matrix + a
  deterministic `cvis-mnist-demo` smoke check asserting `predicted digit: 7`).
- Generated API documentation: Doxygen (comments on all `cvis_*` headers + the
  `cvis-server`/`cvis-bench` mains) with GraphViz graphs and a **C4 Component View**
  diagram (C4-PlantUML). Opt-in `CVIS_BUILD_DOCS` builds the non-ALL `docs` target
  into `build/docs/html`. Published to GitHub Pages (`Docs` workflow) and GitLab
  Pages (`pages` job) on the default branch. Design note:
  `docs/design/doxygen-c4.md`.
- **Docker container build**: self-contained, CPU-only, multi-stage `Dockerfile`
  (repo root). The builder stage configures/builds the CPU Release, runs the full
  `ctest` suite **and** the deterministic MNIST smoke check in-image (a red suite
  aborts the build), then installs into `/opt/cv-inference-server`. The slim
  `runtime` stage adds only `libstdc++6`, copies the install tree (`bin/` +
  `share/cv-inference-server/mnist/`), and runs as a **non-root** user (`cvis`).
  Image ~78.9 MB. Built on push/PR to `main` by the `Docker` workflow
  (`.github/workflows/docker.yml`) — builds (tests run in-image) + MNIST runtime
  smoke, no registry push. `.dockerignore` keeps the build context small.
  **No registry publishing yet; GitLab Docker mirror deferred.**

### Present but gated / manually validated
- gRPC transport (`cvis_api`: unary + streaming, health/readiness) — `CVIS_ENABLE_GRPC`.
- ONNX Runtime backend — `CVIS_ENABLE_ONNXRUNTIME` (+ `CVIS_ENABLE_CUDA` for GPU EP).
- TensorRT backend — `CVIS_ENABLE_TENSORRT` (implies CUDA), GPU host only.
- Prometheus HTTP `/metrics` exposer — `CVIS_ENABLE_METRICS_HTTP`.
- Full YAML + CLI11 config — `CVIS_ENABLE_CONFIG_YAML`.
- Vulkan benchmark compute path — `CVIS_ENABLE_VULKAN_BENCH` (stub).

---

## Open follow-ups

| Item | Reference | Notes |
|---|---|---|
| Gated real-ONNX CV showcase (bundled pre-trained ONNX model behind the ONNX Runtime backend) | FR-41 | Deferred this iteration; the always-built `MnistBackend` covers the CPU-tested demo. If added, stays OFF by default and excluded from CPU CI. |
| Automated GPU CI (CUDA/TensorRT build + bench) | R-1 | Needs GPU runners; currently manual on GPU hosts. |
| Integration coverage for gRPC + ONNX Runtime when deps present | — | Current tests are unit-level against `FakeBackend`; add end-to-end tests once the gated layers are built in a deps-available job. |
| Runtime model load/unload management RPCs | FR-5 / OQ-6 | Deferred; startup-time load is the v1 requirement. Proto methods exist, may return `UNIMPLEMENTED`. |
| Vulkan benchmark compute path | OQ-1 / R-5 | Best-effort, benchmark-only; currently a gated stub. |
| Empirical GPU latency baselining | NFR-1 / OQ-2 | Fill in real p50/p99 numbers once run on GPU hardware. |
| Publish the Docker image to a registry | — | The `Docker` CI job only builds + smoke-tests the image; no registry push yet (no credentials/secrets wired). |
| GitLab Docker build mirror | — | Deferred: would need a privileged `docker:dind` service, heavier than the repo's plain-apt CI contract. |

---

## Documentation TODOs (fill in on hardware)
- **One-time Pages enablement (human action).** The docs-publishing CI is wired but
  dormant until the repo settings are flipped: GitHub *Settings → Pages → Source:
  GitHub Actions* and GitLab *Deploy → Pages*. Once live, record the published URL
  in the README Documentation section.
- GPU benchmark numbers (CUDA/TensorRT p50/p99/throughput) once run on a GPU host —
  currently the bench emits `unavailable` cells for those paths on CPU.
- End-to-end gRPC usage example (client snippet) once a deps-available build is
  exercised and captured.
