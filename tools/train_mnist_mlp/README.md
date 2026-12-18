# `train_mnist_mlp` — weight & asset regeneration tool

Deterministic maintainer tool that trains the `MnistBackend`'s 2-layer MLP and
regenerates every committed artefact that depends on it. It is **build-time
only**: it is *not* part of the CMake build and adds *no* repository build
dependency (design [`docs/design/cv-model.md`](../../docs/design/cv-model.md)
§3.2). The default CPU build needs only CMake + a C++20 compiler + GoogleTest.

## What it does

1. Downloads the public MNIST dataset (IDX files) from a reliable mirror into a
   temporary cache. MNIST is used **only** as offline training input and is
   **never** redistributed by this repository (R-4).
2. Trains the exact topology `input(784) → Dense(32) + ReLU → Dense(10)` in pure
   NumPy with a **fixed RNG seed** (`SEED = 20240517`).
3. Emits the committed artefacts, all mutually consistent and consistent with
   the hand-rolled C++ forward pass (fixed, sequential float32 accumulation):
   - `src/backends/src/mnist_mlp_weights.cpp` — embedded weights.
   - `tests/mnist_golden.hpp` — golden forward-pass fixture (image + label +
     reference logits) pinned by `tests/test_mnist_backend.cpp`.
   - `apps/mnist_demo/assets/digit_<d>.pgm` — bundled sample digits the trained
     model classifies correctly.

## Requirements

- Python 3.9+
- `numpy` (pinned for reproducibility; developed against NumPy 2.3.x)
- network access to the MNIST mirror

```bash
pip install numpy
python3 tools/train_mnist_mlp/train_mnist_mlp.py        # ~25 epochs, < 1 min on CPU
```

Optional flags: `--epochs N`, `--repo-root DIR`, `--cache DIR`.

## Reproducibility & accuracy

With the pinned seed and NumPy version the script reproduces the committed
weights and achieves **~96.7% MNIST test accuracy** (train ≈ 97.6%). The golden
logits are computed with the *same* sequential float32 accumulation order the
C++ backend uses, so `test_mnist_backend.cpp` can assert exact `argmax` and
logits within an absolute tolerance of `1e-3`.

## Provenance / license note (R-4, AC-12)

The committed weights are the maintainer's original trained parameters (a derived
numeric artefact). The sample PGM images are derived 28×28 exports of
correctly-classified MNIST **test** images — derived image artefacts, not the
dataset. The raw MNIST dataset is never checked into this repository.
