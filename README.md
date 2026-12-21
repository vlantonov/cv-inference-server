# cv-inference-server

A real-time computer-vision (CV) model serving system in modern C++20, built as a
portfolio project. It demonstrates the core building blocks of a low-latency
inference service: a pluggable backend abstraction, **dynamic request batching**
against a latency budget, **fair compute scheduling** with backpressure, an
observability surface (Prometheus metrics), and a reproducible **benchmark
harness** across compute paths.

> **What actually runs where.** The dependency-free core — value types, batching,
> scheduling, the echo backend, a **real MNIST digit-classifier backend**, and
> metrics — builds and is fully tested on a **bare CPU host with nothing but
> CMake + a C++20 compiler**. The heavier serving
> and acceleration layers (gRPC transport, ONNX Runtime / TensorRT backends,
> Prometheus HTTP exposer, YAML/CLI config, CUDA/Vulkan benchmark paths) are
> **auto-gated**: they compile in only when their dependencies (or opt-in build
> flags) are present, and are validated separately. This README is careful to say
> which is which — see [Feature status](#feature-status).

---

## Value proposition

Serving CV models in real time is not just "call the model" — it is coalescing
bursty concurrent requests into batches without blowing a latency budget,
dispatching those batches fairly across compute so no model starves, applying
backpressure instead of growing memory unbounded, and being able to *measure* all
of it reproducibly. `cv-inference-server` implements that pipeline as clean,
independently testable C++20 modules, with a design that degrades gracefully from
a GPU host all the way down to a CPU-only laptop.

---

## Feature status

The project is a **CPU vertical slice** of a larger design. Capabilities fall into
three honest buckets:

### ✅ Works on CPU-only / exercised in CI

| Capability | Notes |
|---|---|
| Core value types (`Tensor`, `TensorView`, `DataType`, `Shape`, `InferRequest`, `InferResponse`, `Status`, `Expected`) | RAII, move-only tensors; no I/O, no GPU. |
| `IInferenceBackend` abstraction + `FakeBackend` (echo) | Backend factory with graceful "unknown/unavailable backend" failures. |
| `MnistBackend` — real MNIST digit classifier | Dependency-free 2-layer MLP (`{N,1,28,28}` float32 → `logits {N,10}`); embedded, maintainer-trained weights (~96.7% test accuracy); always-built builtin registered under the stable name `"mnist"`. A capability demonstrator, not a production classifier. |
| `cvis-mnist-demo` example app | Drives the real `DynamicBatcher → Scheduler → MnistBackend → demux` pipeline on bundled 28×28 PGM digits and prints the predicted digit + softmax probabilities. Built with `CVIS_BUILD_EXAMPLES` (default ON). |
| `DynamicBatcher` | Coalesce by model; flush on **max batch size OR max-wait deadline**; correct demux by correlation id; disable path (batch-of-one); bounded queue → `RESOURCE_EXHAUSTED` backpressure. |
| `Scheduler` | Round-robin fairness (no starvation), bounded in-flight batches, error propagation. |
| `MetricsRegistry` | Counters / gauges / histograms; Prometheus **text exposition** rendering. |
| `cvis-bench` CPU path | Batch × concurrency sweep, p50/p99/mean/max + throughput, JSON + CSV with hardware/reproducibility metadata. |
| `cvis-server` core pipeline | Boots the batcher/scheduler/registry and holds ready models even when the gRPC transport is not compiled. |
| 46 GoogleTest unit tests, ASan + TSan clean | Sanitizer matrix runs in CI; includes the `MnistBackend` golden-value / determinism / input-contract tests and a deterministic demo smoke check. |

### ⚙️ Present but GPU-only / flag-gated / manually validated

These are compiled and wired into the design but are **OFF by default** and
validated only on appropriate hardware — not in CPU CI.

| Capability | Gate | Validation |
|---|---|---|
| gRPC transport (`cvis_api`: unary `Infer` + streaming `StreamInfer`, health/readiness) | Auto-`CVIS_ENABLE_GRPC` (needs protobuf + gRPC) | Manual, when deps present |
| ONNX Runtime backend (CPU EP always; CUDA EP under CUDA) | Auto-`CVIS_ENABLE_ONNXRUNTIME`; `CVIS_ENABLE_CUDA` | Manual / GPU host |
| TensorRT backend (ONNX→TRT + engine cache) | `CVIS_ENABLE_TENSORRT` (implies CUDA) | GPU host only |
| Prometheus **HTTP** `/metrics` exposer | Auto-`CVIS_ENABLE_METRICS_HTTP` (needs prometheus-cpp) | Manual, when deps present |
| Full YAML config + CLI11 overrides | Auto-`CVIS_ENABLE_CONFIG_YAML` (needs yaml-cpp + CLI11) | Manual, when deps present |
| `cvis-bench` CUDA / Vulkan cells | `CVIS_ENABLE_CUDA` / `CVIS_ENABLE_VULKAN_BENCH` | GPU host; cells report `unavailable` otherwise |

> On a bare CPU host, `cvis-server` prints that the gRPC transport is not compiled
> and keeps the core pipeline (batcher + scheduler + model registry) up. A minimal
> built-in argv scan still provides a default `echo`/`fake` model so the process
> runs end-to-end without any config dependency.

### 🚧 Deferred (designed, not implemented in this slice)

| Capability | Reference |
|---|---|
| Gated **real-ONNX CV showcase** (bundled pre-trained ONNX model behind the ONNX Runtime backend) | FR-41 — deferred this iteration; the always-built `MnistBackend` covers the CPU-tested demo. Remains gated OFF / excluded from CPU CI if/when added. |
| Runtime model **load/unload** management RPCs (`LoadModel`/`UnloadModel`) | FR-5 / OQ-6 — startup-time loading is the v1 requirement; management methods exist in the proto contract but may return `UNIMPLEMENTED`. |
| GPU CI (automated CUDA/TensorRT build+bench) | R-1 — requires GPU runners. |
| Vulkan benchmark compute path | OQ-1 / R-5 — best-effort, benchmark-only, currently a gated stub. |
| Empirical latency NFR baselining on GPU | NFR-1 / OQ-2 — numbers to be filled in on hardware. |

---

## Architecture

Layered C++20 modules with **unidirectional** dependencies (upper layers depend on
lower; `core` depends on nothing project-internal), which is what keeps `core`,
`batching`, `scheduler`, and `backends` independently unit-testable on a CPU-only
machine.

| Module (library) | Responsibility |
|---|---|
| `cvis_core` | Value types: tensors, shapes, dtypes, request/response, `Status`/`Expected`. No I/O, no gRPC, no CUDA. |
| `cvis_backends` | `IInferenceBackend` + `FakeBackend` (echo) and `MnistBackend` (real MNIST digit classifier) always built; `OnnxRuntimeBackend` / `TensorRtBackend` (gated). Factory-constructed. |
| `cvis_batching` | `DynamicBatcher`: coalesce by model, flush on size or deadline, demux, disable path, bounded-queue backpressure. |
| `cvis_scheduler` | `Scheduler`: round-robin fair dispatch, bounded in-flight batches, worker pool. |
| `cvis_metrics` | `MetricsRegistry` + Prometheus text rendering + (gated) HTTP exposer. |
| `cvis_api` | gRPC transport: unary + streaming inference, health/readiness. *(gated)* |
| `cvis_runtime` | Composition root: `Config` loader, `ModelRegistry`, `ServerApp` lifecycle. |
| `cvis-server` (exe) | Thin `main()` wiring `cvis_runtime`. |
| `cvis-bench` (exe) | Benchmark harness over `backends` (does not depend on `api`). |
| `cvis-mnist-demo` (exe) | Example app driving the real batcher→scheduler→`MnistBackend`→demux pipeline on a bundled PGM digit. Built with `CVIS_BUILD_EXAMPLES` (default ON). |

### Request lifecycle

```mermaid
flowchart TB
    subgraph client[Clients]
        C1[Unary client]
        C2[Streaming client]
    end
    subgraph api["api - gRPC (gated)"]
        SVC[InferenceService\nInfer / StreamInfer]
    end
    subgraph core[core]
        REQ[InferRequest\nTensor / TensorView]
    end
    subgraph batching[batching]
        BATCHER[DynamicBatcher\nflush on size OR deadline]
        Q[Bounded queue\nbackpressure]
    end
    subgraph scheduler[scheduler]
        SCH[Scheduler\nround-robin, bounded in-flight]
        WK[Worker pool]
    end
    subgraph backends[backends]
        IBE{{IInferenceBackend}}
        FAKE[FakeBackend]
        MNIST[MnistBackend\nMNIST classifier]
        ORT[OnnxRuntimeBackend\ngated]
        TRT[TensorRtBackend\ngated]
    end
    subgraph metrics[metrics]
        REG[MetricsRegistry]
        PROM[/metrics HTTP\ngated/]
    end

    C1 -->|Infer| SVC
    C2 -->|StreamInfer| SVC
    SVC --> REQ --> BATCHER --> Q
    Q --> SCH --> WK --> IBE
    IBE --> FAKE
    IBE --> MNIST
    IBE -.gated.-> ORT
    IBE -.gated.-> TRT
    WK -->|demux outputs| SVC
    BATCHER -.record.-> REG
    SCH -.record.-> REG
    REG --> PROM
```

The full design (with interface signatures, concurrency model, and rationale) is in
[docs/design/architecture.md](docs/design/architecture.md) and
[docs/design/interfaces.md](docs/design/interfaces.md); requirements are in
[docs/requirements/SRS.md](docs/requirements/SRS.md).

---

## Documentation

The public API is documented with **Doxygen** comments across every `cvis_*`
module header plus the `cvis-server` / `cvis-bench` mains, rendering nine module
group pages, a landing `@mainpage`, and a **C4 Component View** page whose diagram
is the real, unidirectional module dependency graph (gated layers marked). Graphs
are drawn with GraphViz `dot`; the C4 diagram uses C4-PlantUML. Output is HTML-only
into the build tree at `build/docs/html/index.html`.

Build it locally (opt-in; off by default):

```bash
sudo apt-get install -y doxygen graphviz plantuml
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCVIS_BUILD_DOCS=ON
cmake --build build --target docs
```

The `docs` target is **not** part of `ALL`, so a normal CPU build is unaffected;
when `doxygen` is absent the target is simply skipped.

On the default branch, CI publishes the rendered docs to **GitHub Pages** (the
`Docs` workflow in `.github/workflows/docs.yml`) **and** **GitLab Pages** (the
`pages` job/stage in `.gitlab-ci.yml`). Publishing requires one-time repo
enablement (GitHub *Settings → Pages → Source: GitHub Actions*; GitLab
*Deploy → Pages*). Published URL: _<maintainer to fill in once Pages is enabled>_.

Design rationale for the docs/C4 setup is in
[docs/design/doxygen-c4.md](docs/design/doxygen-c4.md); the CI pipeline is
described in [docs/ci-cd/cv-inference-server-pipeline.md](docs/ci-cd/cv-inference-server-pipeline.md).

---

## Build (CPU-only default)

Requires CMake ≥ 3.24 and a C++20 compiler (GCC/Clang). GoogleTest is fetched
automatically via `FetchContent`; **no package manager or GPU is needed** for the
default build.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

All heavy dependencies auto-gate OFF when absent, so this produces a green build
and a passing test suite on a bare CPU host.

### Build options

All GPU/Vulkan options default **OFF**; the dependency-detected options turn ON
only when their libraries are found (and hard-fail if you force them ON without the
dependency).

| Option | Default | Effect |
|---|---|---|
| `CVIS_ENABLE_CUDA` | OFF | ONNX Runtime CUDA execution provider path (requires CUDA ORT + GPU at runtime). |
| `CVIS_ENABLE_TENSORRT` | OFF | Build `TensorRtBackend` (ONNX→TRT + engine cache). **Implies** `CVIS_ENABLE_CUDA`. |
| `CVIS_ENABLE_VULKAN_BENCH` | OFF | Build the Vulkan **benchmark-only** compute path. Never affects serving. |
| `CVIS_ENABLE_SANITIZERS` | OFF | Enable ASan/UBSan or TSan (see [Testing](#testing--sanitizers)). |
| `CVIS_SANITIZER` | `address` | Sanitizer to use when enabled: `address` \| `thread`. |
| `CVIS_BUILD_TESTS` | ON | Build unit tests and register them with CTest. |
| `CVIS_BUILD_BENCH` | ON | Build the `cvis-bench` harness. |
| `CVIS_BUILD_EXAMPLES` | ON | Build the example apps (`cvis-mnist-demo`), each emitted to `build/bin/`. |
| `CVIS_BUILD_DOCS` | OFF | Build the Doxygen API docs via the non-ALL `docs` target (requires `doxygen`; `graphviz`/`plantuml` for the graphs and C4 diagram). |
| `CVIS_ENABLE_GRPC` | auto | gRPC transport; ON iff protobuf + gRPC are found. |
| `CVIS_ENABLE_ONNXRUNTIME` | auto | ONNX Runtime backend; ON iff `onnxruntime` is found. |
| `CVIS_ENABLE_METRICS_HTTP` | auto | `/metrics` HTTP exposer; ON iff prometheus-cpp is found. |
| `CVIS_ENABLE_CONFIG_YAML` | auto | Full YAML + CLI config; ON iff yaml-cpp + CLI11 are found. |

The CMake configure step prints a summary of which layers are enabled.

---

## Running

### MNIST digit classifier demo

`cvis-mnist-demo` is the headline CPU capability of this iteration: a real MNIST
digit classifier (`MnistBackend`, a dependency-free 2-layer MLP) driven through
the **actual serving pipeline** (`DynamicBatcher → Scheduler → MnistBackend →
demux`) on a bundled 28×28 PGM image. It runs on any bare CPU host — no gRPC, no
GPU, no heavy dependency.

```bash
# Zero-arg: classifies the bundled default image (assets/digit_7.pgm).
./build/bin/cvis-mnist-demo

# Or classify your own 28x28 PGM (ASCII P2 or binary P5, maxval <= 255):
./build/bin/cvis-mnist-demo --image apps/mnist_demo/assets/digit_3.pgm
```

Example output for the default image:

```text
loaded image: .../apps/mnist_demo/assets/digit_7.pgm
correlation_id: demo-0
predicted digit: 7
probabilities:
  0: ...
  1: ...
  ...
  7: ...  <= argmax
  ...
```

The input is normalised to `[0, 1]` (pixel / maxval) to honour the backend's
input contract; the output is the predicted digit plus the softmax probabilities
for all ten classes. Ten bundled samples (`apps/mnist_demo/assets/digit_0.pgm` …
`digit_9.pgm`) are each classified correctly. The model is a small capability
demonstrator (~96.7% MNIST test accuracy), not a production-grade classifier.
See [`apps/mnist_demo/README.md`](apps/mnist_demo/README.md) for details.

### Server

```bash
./build/bin/cvis-server
```

On a CPU-only build the server boots the core pipeline with a default `echo`
(`fake`) model, reports that the gRPC transport is not compiled, and (if the
prometheus-cpp HTTP exposer was built) serves `/metrics`. With the config layer
compiled in, the default config also registers the always-built `"mnist"`
classifier so `cvis-server` serves it where gRPC is enabled; `-c/--config
<file.yaml>` plus `--grpc-bind` / `--metrics-bind` / `--metrics-port` overrides
are available. Shutdown is graceful on `SIGINT`/`SIGTERM`.

### Benchmark

`cvis-bench` drives `IInferenceBackend` directly (bypassing gRPC) so it measures
compute, not transport. It sweeps a batch × concurrency grid, reports
p50/p99/mean/max latency and throughput, and prints JSON to stdout — optionally
writing JSON and CSV files with hardware/reproducibility metadata.

```bash
./build/bin/cvis-bench \
  --batch 1,4,8 \
  --concurrency 1,2,4 \
  --iterations 200 \
  --warmup 20 \
  --out results.json \
  --csv results.csv
```

The CPU path always runs. `cuda` and `vulkan` cells are emitted but marked
`"available": false` unless built with the corresponding flag **and** run on GPU
hardware.

---

## Container (Docker)

A self-contained, **CPU-only** [`Dockerfile`](Dockerfile) builds and runs the
server with nothing but Docker — no local toolchain, no GPU, no optional deps. It
is **multi-stage**: the `builder` stage (pinned `ubuntu:24.04`) configures and
builds the CPU Release, **runs the full `ctest` suite in-image** (a red suite
aborts the image build), runs the deterministic MNIST smoke check
(`predicted digit: 7`), then installs into `/opt/cv-inference-server`. The slim
`runtime` stage copies only the install tree (`bin/` + the bundled MNIST assets),
adds just `libstdc++6`, and runs as a **non-root** system user (`cvis`). The
resulting image is ~79 MB.

```bash
# Build the image (configures, builds, and runs the full test suite in-image).
docker build -t cv-inference-server .

# Run the MNIST digit-classifier demo on the bundled default image.
docker run --rm cv-inference-server cvis-mnist-demo

# Run the server (default CMD). gRPC is gated OFF in the CPU-only image, so this
# brings the core pipeline up and waits for SIGINT/SIGTERM for a graceful drain.
docker run --rm cv-inference-server
```

`EXPOSE 50051 9090` is declared for informational purposes only — the default
CPU-only build does **not** bind those ports; the gRPC transport and the metrics
HTTP exposer are compiled in only when their optional deps are present
(`CVIS_ENABLE_GRPC` / `CVIS_ENABLE_METRICS_HTTP`), matching the
[Feature status](#feature-status) gating. The image is **not** published to a
registry — the build is validated on push/PR by the `Docker` workflow
([`.github/workflows/docker.yml`](.github/workflows/docker.yml)), which builds the
image (tests run in-image) and smoke-tests the MNIST demo on the runtime image.
See [docs/ci-cd/cv-inference-server-pipeline.md](docs/ci-cd/cv-inference-server-pipeline.md)
for details.

---

## Testing & sanitizers

46 GoogleTest unit tests cover the core types, fake backend, the `MnistBackend`
classifier (golden argmax + logits within 1e-3, determinism, batching,
input-contract rejection, per-request demux, pipeline integration, factory-by-name,
empty-batch), the backend factory, metrics, scheduler, and dynamic batcher.

```bash
# Default CPU test run
ctest --test-dir build --output-on-failure

# ThreadSanitizer
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug \
  -DCVIS_ENABLE_SANITIZERS=ON -DCVIS_SANITIZER=thread
cmake --build build-tsan -j
setarch "$(uname -m)" -R ctest --test-dir build-tsan --output-on-failure

# AddressSanitizer + UBSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCVIS_ENABLE_SANITIZERS=ON -DCVIS_SANITIZER=address
cmake --build build-asan -j
setarch "$(uname -m)" -R ctest --test-dir build-asan --output-on-failure
```

> `setarch -R` disables ASLR for sanitizer runs; combined with
> `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` this keeps the sanitizer jobs
> reproducible on high-entropy kernels (see the CHANGELOG D-1 note).

CI runs the CPU Release build + test suite (including a deterministic
`cvis-mnist-demo` smoke check that asserts `predicted digit: 7` for the bundled
default image) and the ASan/TSan matrix on both GitHub Actions and GitLab CI.
Tagged releases build, test, package a CPack TGZ, and attach it to the GitHub
Release.

---

## License

Released under the [MIT License](LICENSE).
