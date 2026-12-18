# Design Specification — Demonstration CV Model (CPU, dependency-free)

- **Project:** `cv-inference-server`
- **Document type:** Design Document Specification (DDS) — iteration addendum
- **Traces to:** [`docs/requirements/SRS-cv-model.md`](../requirements/SRS-cv-model.md)
  (FR-32..FR-41, NFR-14..NFR-19, C-8/C-9, A-6..A-8, AC-9..AC-14, OQ-7..OQ-12, R-3..R-5)
- **Companion docs:** [architecture.md](architecture.md), [interfaces.md](interfaces.md)
- **Author role:** System Architect
- **Status:** Draft v0.1
- **Branch context:** `add_cv_demo`

> **Scope.** This design realises the PM-approved **option (b)**: a *genuine but
> small* CV model that runs with **zero heavy dependencies** on the default CPU
> build and is unit-tested in CPU CI. The gated real-ONNX showcase (**FR-41**) is
> **deferred** to a future iteration (see §12). This document reuses the existing
> `cvis::core` value types, the `IInferenceBackend`/`BackendFactory` abstraction,
> and the real `DynamicBatcher → Scheduler → backend → demux` pipeline unchanged;
> it adds exactly one always-built backend, its embedded weights, one example
> program, and tests. No public contract in `core`/`backends` changes (C-9).

---

## 0. Resolution of open questions (binding decisions)

| OQ | Decision |
|----|----------|
| **OQ-7** (task & model) | A **learned MNIST digit classifier** implemented as a tiny **2-layer MLP**: `input(1×28×28 = 784) → Dense(32) + ReLU → Dense(10) → logits`. A genuine learned neural network (not an echo, not mere linear regression), yet built from only three trivially-verifiable ops (dense/GEMV, ReLU, argmax/softmax) so the hand-rolled-correctness risk (R-3) is negligible. See §1. |
| **OQ-8** (latency) | Target **≤ 1 ms p99** for a single-image CPU inference (expected real cost ≈ 1–20 µs; ~25k MACs). Pins NFR-15. See §9. |
| **OQ-9** (assets) | Weights are **embedded in a committed C++ source** (`mnist_mlp_weights.cpp`) as `const float[]` arrays — no runtime file IO, no path resolution. ~**50.9k floats ≈ 204 KB** source payload, well under the "few MB" cap (NFR-19). Provenance: **maintainer-trained offline** on public MNIST via a documented regeneration script; the repo redistributes only the maintainer's derived numeric weights, never the dataset (R-4). See §3. |
| **OQ-10** (input ingestion) | Golden **unit tests** use an **embedded constant image** (hermetic, no file IO). The **example program** reads bundled **PGM (P2/P5)** images via a ~30-line dependency-free parser local to the demo app. Sample digit PGMs are **maintainer-authored/synthetic** (R-4-clean). See §5/§6. |
| **OQ-11** (FR-41 now or later) | **Defer FR-41.** Ship option (b) only. One-line forward note in §12. |
| **OQ-12** (demo surface) | **Combination:** (1) a new always-built example program **`cvis-mnist-demo`** that drives the *real* `DynamicBatcher → Scheduler → MnistBackend → demux` pipeline on a bundled image and prints the prediction (primary, always runnable on CPU — satisfies FR-39/FR-40); (2) the `"mnist"` model is added to the server's **default config** so `cvis-server` serves it where gRPC is enabled; (3) **optional** `cvis-bench` cell. See §5. |

---

## 1. Chosen model (OQ-7, FR-32/FR-33)

### 1.1 Topology

A compact feed-forward classifier over a single greyscale 28×28 image:

```
x  : float32[1,1,28,28]  (flattened to 784, row-major H then W)
h  = relu(W1 · x + b1)   W1: float32[32,784]  b1: float32[32]
y  =      W2 · h + b2    W2: float32[10,32]    b2: float32[10]   -> logits[10]
pred = argmax(y)         (softmax is monotonic; optional for probabilities)
```

| Layer | Params | Count |
|-------|--------|-------|
| Dense-1 `W1`,`b1` | 784·32 + 32 | 25 120 |
| Dense-2 `W2`,`b2` | 32·10 + 10  | 330 |
| **Total** | | **25 450 floats ≈ 101.8 KB** of weights (×4 B) |

> The 204 KB figure in §0 is the *source text* size of the embedded array
> initialisers; the raw weight payload is ~101.8 KB. Both are far below NFR-19's
> "few MB" cap.

### 1.2 Rationale & trade-offs

| Option considered | Verdict |
|-------------------|---------|
| **Hand-rolled CNN** (conv/pool/fc) | **Rejected for this iteration.** Most "recognisable" but highest R-3 risk: convolution, padding, pooling, and NCHW indexing are easy to get subtly wrong and hard to prove bit-correct across compilers. Disproportionate risk for a *pipeline* demo. |
| **2-layer MLP (chosen)** | **Chosen.** Unmistakably a *learned neural network* image classifier; ops reduce to two matrix-vector products + ReLU — each independently golden-testable (R-3 mitigated). ~97% MNIST accuracy (plenty for a demo; A-7). Tiny embed. |
| **Single-layer softmax regression** | **Documented fallback.** Even simpler/smaller (7 850 floats) and lowest risk, but it is "only" linear. Keep as the de-risking fallback if the MLP ever proves troublesome; the backend/contract/tests below are written so dropping the hidden layer is a localized change (weights + one op). |

**Determinism (FR-37):** inference is pure float32 with a **fixed, sequential
accumulation order** and **no internal threading**, so output is bit-stable
within a build. Across compilers/opt levels, FMA-contraction/reassociation may
perturb logits by < 1e-4; tests therefore assert the **predicted class exactly**
and **logits within abs tolerance 1e-3** (documented tolerance per FR-37). The
backend compiles its hot loop without relying on `-ffast-math` (project default).

---

## 2. Tensor contracts (FR-34 / FR-35)

Mapped onto `cvis::core::Tensor` / `InferRequest` / `InferResponse`
([interfaces.md §1](interfaces.md)).

### 2.1 Input (FR-34)

| Property | Value |
|----------|-------|
| Count | exactly **1** input tensor per `InferRequest` |
| Name | `"input"` (informational; see validation note) |
| `DataType` | `kFloat32` |
| Shape / layout | `{N, 1, 28, 28}` NCHW, row-major; `N ≥ 1` (usually 1). Dims 1..3 **must** equal `(1, 28, 28)` |
| Value domain | **pre-normalised** pixels in `[0, 1]` (= raw uint8 / 255.0). Documented pre-processing contract (NFR-18). |

**Validation (→ structured `Status`, FR-13/FR-34):** the backend rejects, with a
per-request `StatusCode::kInvalidArgument` response (see §4.3), any request whose
single input tensor is not `kFloat32`, not rank-4, or whose trailing dims ≠
`(1,28,28)`, or that has ≠1 input tensors. The tensor *name* is **not** a hard
gate (lenient: any name accepted) but `"input"` is documented as canonical.

### 2.2 Output (FR-35)

| Property | Value |
|----------|-------|
| Count | exactly **1** output tensor |
| Name | `"logits"` |
| `DataType` | `kFloat32` |
| Shape | `{N, 10}` — raw per-class logits (pre-softmax). `argmax` over the 10 gives the digit; softmax (optional, caller-side) gives probabilities. |
| Echoed fields | `InferResponse.model_id` and `InferResponse.correlation_id` copied from the request (FR-12/FR-14); `status = Ok` on success. |

Per-request demux (FR-18): `executeBatch` returns one `InferResponse` per input
request, **index-aligned**, exactly like `FakeBackend`.

---

## 3. Weights & asset strategy (OQ-9, FR-38, NFR-18/NFR-19, R-4)

### 3.1 Storage: embedded C++ source (chosen) vs committed binary (rejected)

| Option | Trade-off |
|--------|-----------|
| **Embedded `const float[]` in a committed `.cpp` (chosen)** | Self-contained; **no runtime file IO, no CWD-dependent path resolution, no CMake asset-copy step**; works identically in tests, example, and server; deterministic. Cost: a ~204 KB generated source and a slightly longer compile of one TU. Best fits the project's RAII/self-contained ethos. |
| Committed `.bin` loaded at runtime | Smaller/greppable diff, decouples weights from code. **Rejected:** introduces fragile path resolution (tests vs install vs CWD), a CMake copy/locate step, and a runtime failure mode — all friction for a 100 KB asset. |

**Layout:**
- `src/backends/src/mnist_mlp_weights.cpp` — defines the four arrays plus their
  element counts. Generated offline; committed verbatim.
- `src/backends/include/cvis/backends/mnist_weights.hpp` — declares:
  ```cpp
  namespace cvis::backends::mnist_weights {
  inline constexpr int kInputSize  = 784;
  inline constexpr int kHidden     = 32;
  inline constexpr int kNumClasses = 10;
  extern const float kW1[kHidden * kInputSize];   // row-major [hidden][input]
  extern const float kB1[kHidden];
  extern const float kW2[kNumClasses * kHidden];  // row-major [class][hidden]
  extern const float kB2[kNumClasses];
  }
  ```

### 3.2 Provenance, license, reproducibility (R-4, NFR-18, A-8)

- **Source of weights:** trained **offline by the maintainer** on the public
  MNIST training set; the repo contains **only the resulting float parameters**
  (a derived numeric artifact), never the dataset images. This is the cleanest
  provenance (SRS A-8).
- **Regeneration:** a documented, deterministic script (fixed RNG seed, pinned
  framework version) lives under `tools/train_mnist_mlp/` (script + `README`;
  **not** built by CMake, **no** repo build dependency). It (a) trains the MLP,
  (b) emits `mnist_mlp_weights.cpp` in the exact committed format. Document the
  expected test-set accuracy so another maintainer can reproduce (NFR-18).
- **License note (to add to the doc/README, AC-12):** weights are original work
  of this project (maintainer-generated); MNIST is used only as offline training
  input and is not redistributed. Sample demo images (§6) are
  maintainer-authored/synthetic to avoid any dataset redistribution question.

---

## 4. Backend class specification (FR-36)

New always-built backend mirroring `FakeBackend`'s structure and registration.

### 4.1 Files

| File | Purpose |
|------|---------|
| `src/backends/include/cvis/backends/mnist_backend.hpp` | `MnistBackend` declaration |
| `src/backends/include/cvis/backends/mnist_weights.hpp` | extern weight declarations (§3.1) |
| `src/backends/src/mnist_backend.cpp` | inference + validation |
| `src/backends/src/mnist_mlp_weights.cpp` | committed embedded weights |

### 4.2 Class interface (header sketch — no bodies)

```cpp
#pragma once
#include "cvis/backends/backend.hpp"

namespace cvis::backends {

/// Deterministic MNIST digit classifier (2-layer MLP), dependency-free, built
/// and tested on the default CPU path (FR-32/FR-33). Weights are embedded
/// (mnist_weights.hpp). Mirrors FakeBackend's shape/registration conventions.
class MnistBackend final : public IInferenceBackend {
public:
    MnistBackend() = default;

    core::Status load(const ModelConfig& cfg) override;             // sets metadata; no IO
    [[nodiscard]] const ModelMetadata& metadata() const noexcept override;
    core::Expected<std::vector<core::InferResponse>>
    executeBatch(std::span<const core::InferRequest* const> batch) override;

    [[nodiscard]] std::size_t batchCallCount() const noexcept { return batch_calls_; }

private:
    // Pure, deterministic, single-threaded forward pass for one image.
    // Writes kNumClasses logits. No allocation beyond the output tensor.
    static void classifyOne(std::span<const float> image /*784*/,
                            std::span<float> logits /*10*/) noexcept;

    ModelMetadata metadata_{};
    std::size_t batch_calls_ = 0;
};

} // namespace cvis::backends
```

### 4.3 Behaviour (pseudocode — no implementation)

```
load(cfg):
    metadata_.model_id     = cfg.model_id
    metadata_.backend      = "mnist"
    metadata_.input_names  = { "input" }
    metadata_.output_names = { "logits" }
    metadata_.ready        = true
    return Status::Ok()

executeBatch(batch):
    ++batch_calls_
    responses.reserve(batch.size())
    for req in batch:
        if req == nullptr:                       # mirrors FakeBackend
            return Status::Error(kInternal, "null request in batch")
        resp.model_id       = req->model_id
        resp.correlation_id = req->correlation_id      # preserve IDs (FR-12/14)

        # ---- validate input (FR-34 → per-request structured error) ----
        if req->inputs.size() != 1 or
           input.dtype != kFloat32 or
           input.shape.rank != 4 or
           input.shape[1,2,3] != (1,28,28) or
           input.shape[0] (= N) < 1:
            resp.status  = Status::Error(kInvalidArgument, "<precise reason>")
            resp.outputs = {}                    # no outputs on rejection
            responses.push_back(move(resp)); continue

        N = input.shape[0]
        out = Tensor("logits", kFloat32, {N, 10})
        for n in 0..N-1:
            classifyOne(image_n_view, logits_n_span)   # W1,b1,ReLU,W2,b2
        resp.outputs.push_back(move(out))
        resp.status = Status::Ok()
        responses.push_back(move(resp))
    return responses
```

**Error-handling choice (trade-off).** Per-request validation failures set that
response's `status = kInvalidArgument` and continue the loop, rather than
failing the whole batch via the top-level `Expected` error. *Why:* preserves the
**per-request demux** guarantee (FR-18) — one malformed request must not sink its
batch-mates — and keeps each promise fulfillable by the scheduler. The top-level
`Expected` error is reserved for an *invariant* breach (null pointer →
`kInternal`), exactly matching `FakeBackend`. This keeps the demux and streaming
semantics identical across backends.

**Ownership / threading.** No owned heap state beyond `metadata_`; weights are
static `const` (shared, read-only, thread-safe). `classifyOne` is `noexcept`,
allocation-free, single-threaded → no data races (NFR-16). The scheduler already
serialises `executeBatch` per backend instance (interfaces §2), so the instance
need not be internally reentrant.

### 4.4 Factory registration (FR-36)

In `src/backends/src/backend_factory.cpp`:
- add `#include "cvis/backends/mnist_backend.hpp"` (unconditional — no gate), and
- in `registerBuiltins()`, **before** the gated ONNX/TensorRT entries:
  ```cpp
  registerBackend("fake",  [] { return std::make_unique<FakeBackend>();  });
  registerBackend("mnist", [] { return std::make_unique<MnistBackend>(); });  // NEW, always
  ```

Stable backend name: **`"mnist"`**. Selectable at runtime via config (`backend:
mnist`) with no recompile (FR-7/FR-8). No change to `IInferenceBackend`,
`BackendFactory`, scheduler, batcher, or the gRPC contract (NFR-12/C-9).

---

## 5. Demo surface (OQ-12, FR-39 / FR-40)

### 5.1 Primary: `cvis-mnist-demo` example program (always built, CPU-only)

New app `apps/mnist_demo/` that demonstrates the **server's pipeline**, not a bare
function call (FR-40/AC-10). It wires the *real* components exactly as the server
does, minus gRPC (so it runs on any bare CPU host):

```
MetricsRegistry metrics;
Scheduler       scheduler({workers=1, max_in_flight=4}, metrics);
MnistBackend    backend; backend.load({model_id:"mnist", backend:"mnist"});
scheduler.registerModel("mnist", backend);
DynamicBatcher  batcher({enabled=true, max_batch_size=8, max_wait=5ms}, scheduler, metrics);

image   = loadPgmNormalized(path_or_bundled_default);   // §6, dependency-free
request = { model_id:"mnist", correlation_id:"demo-0", inputs:[ Tensor("input",kFloat32,{1,1,28,28}) ] };
future  = batcher.submit(move(request)).value();
resp    = future.get();                                  // demuxed per-request result
print predicted digit = argmax(resp.outputs[0]), plus softmax probabilities;
```

- Links **only** `cvis_core cvis_backends cvis_batching cvis_scheduler
  cvis_metrics` (never `cvis_api`) — matches `cvis_bench`'s dependency rule.
- CLI: `cvis-mnist-demo [--image path.pgm]`; with no flag it uses a **bundled
  sample** (resolved via a compiled-in asset dir macro, §7) so it runs
  zero-arg. Output is a human-readable prediction (AC-11).

### 5.2 Secondary: server default config

Add an `"mnist"` model to `runtime::defaultConfig()` (alongside the existing
`"echo"` fake) so `cvis-server` serves it where gRPC is enabled:

```cpp
backends::ModelConfig mnist;
mnist.model_id = "mnist";
mnist.backend  = "mnist";
cfg.models.push_back(std::move(mnist));
```

No new mandatory dependency; when gRPC is OFF the server still builds/loads the
model (readiness-visible) and the example program remains the runnable demo.

### 5.3 Optional: `cvis-bench` cell

Low priority: a `--model mnist` path in `cvis-bench` that benchmarks
`MnistBackend::executeBatch` instead of `FakeBackend`. Deferred/optional for this
iteration (does not block AC-9..AC-13); noted for completeness.

---

## 6. Input ingestion (OQ-10)

- **Tests:** an **embedded constant 28×28 image** (a `const` float array of a
  known digit) compiled into `test_mnist_backend.cpp`. Hermetic, no file IO, no
  asset-path dependency.
- **Example:** a ~30-line **dependency-free PGM reader** (`loadPgmNormalized`)
  local to `apps/mnist_demo/`, supporting binary `P5` and ASCII `P2`, 28×28,
  maxval ≤ 255; it divides pixels by 255.0 to honour the §2.1 value contract.
- **Bundled samples:** `apps/mnist_demo/assets/digit_*.pgm` (~800 B each),
  **maintainer-authored/synthetic** digits (R-4-clean), with the expected label
  documented in the app README.

Rejected alternative: bundling raw `.tensor` dumps — PGM is human-inspectable and
trivially parseable, giving a nicer, more honest demo for the same effort.

---

## 7. CMake wiring (C-8, NFR-14 — default CPU build stays green, no new dep)

### 7.1 `src/backends/CMakeLists.txt`

Append the two new sources to the **always-built** list (no gate):

```cmake
set(_cvis_backend_sources
    src/backend_factory.cpp
    src/fake_backend.cpp
    src/mnist_backend.cpp          # NEW
    src/mnist_mlp_weights.cpp      # NEW (embedded weights)
)
```

No new `target_link_libraries` / `find_package`: `cvis_backends` keeps depending
only on `cvis_core` (+ existing warnings/sanitizers). The embedded-weights TU is
large but header-free beyond `<cstddef>`.

### 7.2 New option + app

In `cmake/Options.cmake`:
```cmake
option(CVIS_BUILD_EXAMPLES "Build example/demo programs (cvis-mnist-demo)" ON)
```

In root `CMakeLists.txt`, after `apps/server`:
```cmake
if(CVIS_BUILD_EXAMPLES)
    add_subdirectory(apps/mnist_demo)
endif()
```
(Also add `CVIS_BUILD_EXAMPLES` to the configuration-summary block.)

`apps/mnist_demo/CMakeLists.txt`:
```cmake
find_package(Threads REQUIRED)
add_executable(cvis_mnist_demo main.cpp)
target_link_libraries(cvis_mnist_demo
    PRIVATE cvis_core cvis_backends cvis_batching cvis_scheduler cvis_metrics
            cvis_warnings cvis_sanitizers Threads::Threads)
# Locate bundled PGMs regardless of CWD without a copy step:
target_compile_definitions(cvis_mnist_demo
    PRIVATE CVIS_MNIST_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets")
set_target_properties(cvis_mnist_demo PROPERTIES OUTPUT_NAME cvis-mnist-demo)
install(TARGETS cvis_mnist_demo RUNTIME DESTINATION bin COMPONENT applications)
install(DIRECTORY assets/ DESTINATION share/cv-inference-server/mnist COMPONENT applications)
```
> Asset resolution order in `main`: `--image` flag → else `CVIS_MNIST_ASSET_DIR`
> default → (installed) `share/...` fallback. Keeps the zero-arg demo robust.

### 7.3 `tests/CMakeLists.txt`

Add one source to the existing `cvis_tests` target (which already links
`cvis_backends`, `cvis_batching`, `cvis_scheduler`, `cvis_metrics`):
```cmake
add_executable(cvis_tests
    test_core.cpp
    test_fake_backend.cpp
    test_mnist_backend.cpp     # NEW
    test_backend_factory.cpp
    ...)
```
No new link dependencies.

---

## 8. Test plan (NFR-17, AC-9/AC-10, R-3)

New `tests/test_mnist_backend.cpp` (GoogleTest, CTest), mirroring the
`test_fake_backend.cpp` helpers:

| Test | Asserts | FR/AC |
|------|---------|-------|
| `LoadPopulatesMetadata` | `backend=="mnist"`, `input_names=={"input"}`, `output_names=={"logits"}`, `ready` | FR-36 |
| `GoldenPredictionKnownDigit` | embedded normalized image → output name `"logits"`, shape `{1,10}`, **`argmax == expected label`** and **logits within abs tol 1e-3** vs a committed golden vector | FR-33/FR-37, AC-9, R-3 |
| `Determinism_TwiceIdentical` | same input run twice → **bitwise-identical** logits | FR-37 |
| `BatchedLeadingDim` | input `{2,1,28,28}` → output `{2,10}` | FR-34/FR-35 |
| `RejectsWrongDtype` | `kUInt8` input → response `status.code == kInvalidArgument`, no outputs | FR-13/FR-34 |
| `RejectsWrongShape` | rank-2, or `{1,1,27,28}` → `kInvalidArgument` | FR-13/FR-34 |
| `RejectsWrongInputCount` | 0 or 2 input tensors → `kInvalidArgument` | FR-34 |
| `PreservesCorrelationAndDemux` | 2 requests (`"a"`,`"b"`) → index-aligned outputs, ids preserved, valid-mixed-with-invalid handled per-request | FR-18, AC-10 |
| `NullRequestIsInternalError` | null ptr in batch → top-level `Expected` error `kInternal` | consistency w/ FakeBackend |
| `PipelineThroughScheduler` *(integration)* | submit via `DynamicBatcher`→`Scheduler`→`MnistBackend`, `future.get()` returns correct prediction with correlation id intact | FR-40, AC-10 |

Golden values (expected label + 10 logits) are committed as `constexpr` arrays in
the test, generated by the same offline script as the weights, so R-3 correctness
is pinned against an independent reference. All tests run under the existing
ASan/UBSan and TSan matrix (NFR-16/AC-13).

---

## 9. Latency & determinism (OQ-8/FR-37, NFR-15)

- **Work per image:** `784·32 + 32·10 ≈ 25.4k MACs` → ~50k flops. On a modern CPU
  this is **single-digit microseconds**; **target ≤ 1 ms p99** (NFR-15) with a
  very wide margin, and it does not materially slow the test suite.
- **Determinism:** fixed sequential accumulation, float32, no internal threads,
  no `-ffast-math` → bit-stable within a build; cross-build variance bounded by
  the documented 1e-3 tolerance (tests assert exact `argmax` + tolerant logits).

---

## 10. Requirements traceability

| Requirement | Satisfied by |
|-------------|--------------|
| FR-32 (CPU, no heavy dep) | §4/§7: `MnistBackend` + embedded weights, built in the always-on list; links only `cvis_core`. |
| FR-33 (meaningful, non-echo) | §1: learned MLP emits per-class logits. |
| FR-34 (input contract + reject) | §2.1, §4.3 validation → `kInvalidArgument`. |
| FR-35 (output contract, ids, demux) | §2.2, §4.3. |
| FR-36 (behind factory, stable name, no recompile) | §4.4 `"mnist"`. |
| FR-37 (deterministic) | §1.2, §9. |
| FR-38 (bundled assets, provenance) | §3. |
| FR-39 (observable invocation) | §5.1 `cvis-mnist-demo`. |
| FR-40 (real pipeline) | §5.1 wires `DynamicBatcher→Scheduler→backend→demux`; §8 integration test. |
| FR-41 (gated ONNX showcase) | **Deferred** — §12. |
| NFR-14 (green CPU build, no dep) | §7. |
| NFR-15 (latency) | §9. |
| NFR-16 (RAII/no races) | §4.3; ASan/TSan. |
| NFR-17 (unit tests) | §8. |
| NFR-18 (reproducible) | §3.2 regeneration script + documented pre/post-processing. |
| NFR-19 (small assets) | §1.1 ~102 KB weights, ~800 B images. |
| C-8/C-9 (no new dep, no contract change) | §7; reuses `core`/`backends` as-is. |
| AC-9..AC-13 | §8 (golden + error + pipeline), §7 (invariants), §3 (assets). |

---

## 11. Risks

| Risk | Mitigation |
|------|------------|
| **R-3** hand-rolled numerical error | Only 3 trivially-verifiable ops; golden logits + exact-argmax test; offline-reference parity; MLP chosen over CNN. Fallback to softmax-regression is a localized change (§1.2). |
| **R-4** asset licensing | Maintainer-trained weights (derived artifact) + maintainer/synthetic sample images; MNIST used only offline; license note in README/doc (§3.2). |
| **R-5** honest-matrix drift | Demo lives strictly in the always-tested CPU bucket; FR-41 stays deferred/gated. README/status "what runs where" to gain one CPU-bucket row only (no overstated claims). |
| Embedded-weights TU compile cost | One ~204 KB TU; negligible. If ever an issue, switch hidden size down or to the softmax fallback. |
| Cross-compiler logit drift | Documented 1e-3 tolerance + exact-argmax assertion; no `-ffast-math`. |

---

## 12. Deferred (future iteration) — FR-41

The gated ONNX-Runtime real-model showcase (**FR-41 / AC-14 / option (a)**) is
**out of scope here** and intentionally undesigned. It remains gated OFF and
excluded from CPU CI; a future addendum will bundle a real pre-trained ONNX
classifier behind `OnnxRuntimeBackend` without touching the default build.

---

## 13. Flags back to the Requirements Analyst

No missing requirement was uncovered that blocks implementation. Two minor
clarifications are **noted, not scope-expanded** (defaults chosen above; change
only if the analyst/PM objects):

1. **Input value domain** (normalised `[0,1]` floats, caller-side `/255`) is a
   design choice filling a gap the SRS left to the architect (NFR-18 "documented
   pre/post-processing"). Recorded in §2.1.
2. **Output is logits** (not softmax probabilities). Monotonic-equivalent for the
   prediction; the demo applies softmax for display. Recorded in §2.2.

---

*Design is ready for the C++ Developer agent to implement.*
