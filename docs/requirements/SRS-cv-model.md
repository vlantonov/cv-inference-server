# SRS Addendum — Demonstration CV Model

- **Project:** `cv-inference-server`
- **Document type:** SRS addendum (extends [`SRS.md`](SRS.md))
- **Status:** Draft v0.1
- **Author role:** Requirements Analyst
- **Date:** 2026-12-19
- **Branch context:** `add_cv_demo`

> **Why a separate addendum rather than editing `SRS.md`?**
> `SRS.md` is the stable, system-wide requirements baseline (FR-1…FR-31,
> NFR-1…NFR-13, etc.) that the architecture and current CPU slice were built
> against. The "add a real CV model" request is a single, self-contained
> iteration. Keeping it as a cross-referenced addendum (a) avoids renumbering or
> churning the frozen baseline, (b) keeps this iteration's requirements and
> traceability in one reviewable place, and (c) lets the PM accept/defer it as a
> unit. To preserve global uniqueness this document **continues** the baseline's
> numbering (FR-32+, NFR-14+, C-8+, A-6+, AC-9+, OQ-7+, R-3+) and never reuses an
> existing ID.

---

## 1. Overview

### 1.1 The request
The stakeholder asked to *"add an actual CV model to the project so it can be
used to demonstrate the server's capabilities."* Today the only always-built,
CI-tested backend is `FakeBackend`, a deterministic **echo** backend (it returns
the inputs). That proves the *pipeline* (batching, scheduling, demux, metrics)
but performs no real computer-vision computation, so a reviewer cannot see the
server *do* anything recognisably CV.

### 1.2 Restatement of intent
Give the server a **genuine CV model** that turns an image-like input into a
meaningful, task-appropriate prediction, wired through the real serving pipeline,
so the project can be demonstrated end-to-end — ideally in the default build a
reviewer will actually run.

### 1.3 The central tension (must be resolved by this document)
The project's core identity (README "Feature status", `docs/status.md`) is an
**honest CPU vertical slice**: the dependency-free core builds green and is fully
tested on a bare CPU host, while heavy backends (ONNX Runtime, TensorRT) are
**gated OFF** and validated only where their dependencies / GPU hardware exist —
**not** in CPU CI. "Add a real CV model" could mean:

- **(a) Bundle a real pre-trained ONNX model behind the gated ONNX Runtime
  backend.** *Pro:* uses a true production-grade model/runtime; aligns with the
  already-designed `OnnxRuntimeBackend`. *Con:* runs only where ONNX Runtime (and
  optionally CUDA) is present — i.e. **not in the default build and not in CPU
  CI**. A portfolio demo that only runs on absent hardware/deps demonstrates
  little to a casual reviewer, and adds a bundled binary asset + a heavy
  dependency to exercise it.
- **(b) Implement a genuine but small CV model that runs with zero heavy
  dependencies on the default CPU path.** *Pro:* actually demonstrable and
  **tested in CPU CI**, fully consistent with the honest-slice philosophy; no new
  mandatory dependency; deterministic enough to assert in a unit test. *Con:* the
  model is small/modest and (if hand-computed) requires correct, tested
  implementation of its CV operators; it is a demo, not a SOTA network.
- **(c) Both** — (b) as the default, demonstrable path and (a) as a gated
  "production backend" showcase where deps exist.

**Recommendation — primary: (b); stretch: (c).** The project's stated value is
the *serving pipeline*, not raw model accuracy, and its defining promise is a
green, dependency-free CPU build. A real-but-small CV model on the default CPU
path (option b) is the only option that is *actually demonstrated and
CI-verified* for every reviewer, so it best satisfies "demonstrate the server's
capabilities" while preserving the dependency-free-CI promise. Option (a) is
valuable but secondary: it should be captured as an **optional, still-gated**
requirement (FR-41) so the honest matrix in the README/status docs is unchanged.
The exact CV task is left as an open question (OQ-7) for the architect/PM, with a
recommended default below.

### 1.4 Recommended task (for OQ-7 framing, not a mandate)
A small **single-image classifier** (e.g. a compact MNIST/CIFAR-class CNN or an
even simpler learned linear/convolutional classifier) is the natural fit: it is
unmistakably "a CV model", has a clean tensor-in / scores-out contract that maps
directly onto the existing `InferRequest`/`InferResponse` types, is small enough
to bundle and run in microseconds–milliseconds on CPU, and is deterministic. A
classic-CV operator pipeline (e.g. Sobel edges + thresholding) is an acceptable
lower-effort alternative if "model" is interpreted loosely; the architect should
confirm which with the PM (OQ-7).

### 1.5 Relationship to existing requirements
This addendum **specialises** baseline requirements for the demo model rather
than replacing them: FR-1/FR-2 (model load + structured failure), FR-7/FR-8
(backend selectable behind the common `IInferenceBackend` abstraction),
FR-13 (structured error on shape/dtype mismatch), FR-18 (per-request demux),
FR-31 (CPU-path runnable with no GPU), and NFR-5/NFR-8/NFR-10 (RAII, CPU-only
fallback, testability) all apply unchanged.

---

## 2. Functional Requirements (FR)

Each requirement is independently testable. "Shall" = mandatory; "should" =
desirable.

- **FR-32:** The project shall provide a **genuine CV inference model** that is
  **built and tested on the default CPU build** using only CMake + a C++20
  compiler, with **no heavy third-party dependency** (no ONNX Runtime, CUDA,
  TensorRT, OpenCV, etc.) required to build, run, or test it.
- **FR-33:** The model shall perform a **well-defined CV task that produces a
  meaningful, task-appropriate output** (e.g. per-class scores/logits for image
  classification) — explicitly **not** an echo/identity of the input. The exact
  task is per OQ-7.
- **FR-34:** The model shall define and document an **input tensor contract**:
  tensor name(s), `DataType`, and shape/layout (an image-like NCHW/CHW tensor,
  consistent with the existing `cvis::core::Tensor` type). Inputs that violate
  the declared shape/dtype shall be rejected with a structured `Status` error
  (consistent with FR-13), not undefined behaviour or a crash.
- **FR-35:** The model shall define and document an **output tensor contract**:
  output tensor name(s), `DataType`, and shape (e.g. a 1-D score vector of length
  `num_classes`), returned as `cvis::core::InferResponse` with the originating
  `model_id` and `correlation_id` echoed (consistent with FR-12/FR-14) and
  correctly demuxed per request when run in a batch (consistent with FR-18).
- **FR-36:** The model shall be exposed as a backend selectable through the
  **existing backend abstraction** (`IInferenceBackend` + `BackendFactory`) by a
  stable name, registered as an always-available builtin, **without recompiling**
  to select it (consistent with FR-7/FR-8). Adding it shall not modify the gRPC
  API contract or the scheduler/batcher layers (consistent with NFR-12).
- **FR-37:** For a given input, the model shall produce a **deterministic,
  reproducible output** (bit-stable, or stable within a documented numerical
  tolerance) so that a CI unit test can assert a known input → expected output.
- **FR-38:** Any learned **model assets (weights/parameters)** shall be
  **bundled in-repo**, small, version-controlled, and loadable via a defined
  mechanism (embedded in source or a committed data file under a documented
  path). Their **provenance and license shall be documented** (see R-4). If the
  chosen task uses no learned weights (a classic-CV operator), this shall be
  stated explicitly and FR-38 is satisfied vacuously.
- **FR-39:** The project shall provide a **demonstrable invocation path** by
  which a user runs the demo via existing entry points (e.g. the default model in
  `cvis-server`, a `cvis-bench` cell, and/or a small example/demo program) and
  **observes a meaningful prediction** for a known input (e.g. a bundled sample
  input → an expected/plausible class). The invocation shall be documented in the
  README and/or a docs page.
- **FR-40:** The demonstration shall exercise the **real serving pipeline**
  (`DynamicBatcher` → `Scheduler` → backend → demux), not only a standalone
  function call, so that it genuinely demonstrates the *server's* capabilities
  (batching/scheduling/metrics around a real model).
- **FR-41 (optional / stretch — option (a)):** The **gated** ONNX Runtime
  backend *should* additionally be able to load a bundled real pre-trained ONNX
  CV model to showcase the production runtime where its dependencies (and
  optionally a GPU) are present. This path **shall remain gated OFF by default
  and excluded from CPU CI**, and the README/status "what runs where" matrix
  shall continue to label it as manually/GPU-validated. FR-41 shall not introduce
  any mandatory dependency into the default build.

---

## 3. Non-Functional Requirements (NFR)

- **NFR-14 (Build/CI invariant):** Adding the demo model **shall not break the
  CPU-only green build** and **shall add no mandatory heavy dependency**. After
  the change, the default `cmake … && cmake --build … && ctest` on a bare CPU
  host shall still succeed, and the auto-gated layers shall remain OFF when their
  deps are absent (consistent with NFR-7/NFR-8).
- **NFR-15 (Interactive latency):** A single CPU inference of the demo model
  should complete fast enough for an interactive demo (target to be set in OQ-8;
  suggested order-of-magnitude: ≤ a few milliseconds for a small classifier) and
  shall not materially slow the test suite.
- **NFR-16 (Resource safety):** All buffers/resources for the model shall be
  managed via RAII with no leaks or data races reported by the ASan/UBSan and
  TSan builds on the test suite (consistent with NFR-4/NFR-5).
- **NFR-17 (Testability):** The model shall be covered by automated unit tests
  (GoogleTest, via CTest) that assert at least one known input produces the
  expected output (within tolerance) and that malformed inputs yield a structured
  error, so the real-CV behaviour is CI-verified (consistent with NFR-10).
- **NFR-18 (Reproducibility):** Bundled assets plus documented provenance and a
  documented pre/post-processing contract shall make the demo's results
  reproducible by another maintainer (consistent with NFR-11).
- **NFR-19 (Repository weight):** Bundled model assets shall be kept small
  (target ≤ a few MB; exact cap per OQ-9) to preserve a lightweight clone; large
  binary assets are out of scope for this iteration.

---

## 4. Constraints & Assumptions

### 4.1 Constraints (extend `SRS.md` §5.1)
- **C-8:** The demo model's default path shall depend only on the toolchain
  already required by the CPU build (CMake ≥ 3.24, C++20 compiler, GoogleTest via
  `FetchContent`). No new mandatory external library may be introduced.
- **C-9:** The model shall integrate through the existing `IInferenceBackend`
  contract and `cvis::core` value types (`Tensor`, `InferRequest`,
  `InferResponse`, `Status`, `Expected`); it shall not alter those public
  contracts.

### 4.2 Assumptions (extend `SRS.md` §5.2)
- **A-6:** Reviewers evaluate the project primarily on the **default CPU build**;
  the demo must be visible there.
- **A-7:** Demonstrating the *serving pipeline around a real model* is the goal;
  **state-of-the-art accuracy is not** — a small/modest model is acceptable.
- **A-8:** Any bundled weights are either produced by the maintainer or sourced
  from a dataset/model whose license permits redistribution in this repo
  (pending R-4 / OQ-9).

---

## 5. Out of Scope (this iteration)

- Model **training / fine-tuning** pipelines inside this repo (bundled
  weights are produced/obtained offline; consistent with `SRS.md` §1.4).
- Achieving competitive or benchmark accuracy; the model is a capability
  demonstrator, not a production classifier.
- Large or many models, a model zoo, or dynamic download of model assets.
- Making the gated ONNX/TensorRT real-model path (FR-41) part of CPU CI or the
  default build.
- Image **decoding** of arbitrary formats (JPEG/PNG) if it would require a heavy
  dependency; sample inputs may be pre-converted to raw tensors unless a
  dependency-free decode path is chosen (see OQ-10).

---

## 6. Open Questions / Risks (for the System Architect)

- **OQ-7 (Task & model class):** Which CV task and model realises FR-32/FR-33 —
  (i) small learned image **classifier** (recommended; e.g. MNIST/CIFAR-scale
  CNN or simpler), (ii) a **classic-CV operator** pipeline (e.g. edge/blur/
  threshold) treated as the "model", or (iii) something else? Determines inputs,
  outputs, and asset needs.
- **OQ-8 (Latency target):** What concrete CPU single-inference latency target
  pins NFR-15 for the chosen model/input size?
- **OQ-9 (Assets — source, format, size, license):** If weights are needed, what
  is their provenance, on-disk/embedded format, size cap (NFR-19), and
  redistribution license (ties to R-4)? Embedded-in-source vs committed data file
  under a documented path?
- **OQ-10 (Input ingestion for the demo):** How does a user supply an image for
  the demo without a heavy image library — bundled raw tensors, a tiny
  dependency-free loader (e.g. PGM/PPM), or a synthetic generated input? Affects
  FR-39.
- **OQ-11 (Interaction with FR-41):** Should this iteration ship the gated real
  ONNX model (option (a)) now, or defer it and ship only the CPU demo (option
  (b))? PM decision; the recommendation is to ship (b) and treat (a) as optional.
- **OQ-12 (Demo surface):** Is the CPU demo exposed as the default `cvis-server`
  model, a new `cvis-bench` path, a dedicated example program, or a combination
  (FR-39/FR-40)?

- **R-3 (Correctness of a hand-rolled model):** If CV operators are implemented
  from scratch (to avoid dependencies), their numerical correctness must be
  tested against a reference; mitigate with FR-37/NFR-17 golden-value tests.
- **R-4 (Asset licensing):** Bundled weights/sample inputs must not infringe any
  dataset/model license; provenance and license must be documented before
  inclusion (A-8, OQ-9).
- **R-5 (Honest-matrix drift):** Introducing a real model risks blurring the
  carefully honest "what runs where" messaging. Mitigation: FR-32 keeps the demo
  in the always-tested CPU bucket and FR-41 keeps any heavy-backend model in the
  existing gated bucket; the README/status matrices shall be updated to reflect
  exactly which model runs where (no overstated claims).

---

## 7. Acceptance Criteria

- **AC-9 (Real CV behaviour, CPU-tested):** On the default CPU build, the demo
  model loads via the backend factory, accepts a declared image-like input, and
  returns a meaningful task output (not an echo); a CTest unit test asserts a
  known input → expected output within tolerance and that a malformed input
  yields a structured error. (FR-32–FR-37, NFR-17)
- **AC-10 (Pipeline demonstration):** The model is exercised through the
  `DynamicBatcher` → `Scheduler` → backend → demux path with correlation IDs
  correctly preserved, demonstrating the serving pipeline around a real model.
  (FR-36, FR-40, FR-18)
- **AC-11 (User-observable demo):** A documented command runs the demo via an
  existing entry point and shows a meaningful prediction for a known/bundled
  input. (FR-39)
- **AC-12 (Assets & reproducibility):** Any bundled assets are small,
  version-controlled, and have documented provenance/license, and the
  pre/post-processing contract is documented so results are reproducible.
  (FR-38, NFR-18, NFR-19)
- **AC-13 (Invariant preserved):** The default CPU build is still green, the test
  suite passes under CTest and the ASan/TSan matrix, no mandatory heavy
  dependency was added, and the gated layers remain OFF when their deps are
  absent. (NFR-14, NFR-16)
- **AC-14 (Optional, if FR-41 accepted):** With ONNX Runtime present, the gated
  backend loads the bundled real ONNX model and serves it; with deps absent the
  default build is unaffected and the "what runs where" matrix still labels this
  path as gated/manually validated. (FR-41)

---

*Requirements are ready for the System Architect agent to design against.*
