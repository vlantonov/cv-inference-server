#!/usr/bin/env python3
"""Deterministic trainer + code generator for the MnistBackend weights.

This script is a *build-time-only* maintainer tool. It is **not** part of the
CMake build and introduces **no** repository build dependency (see
``docs/design/cv-model.md`` §3.2). It:

  1. Downloads the public MNIST dataset (IDX files) from a reliable mirror.
     The dataset is used only as offline training input and is **never**
     redistributed by this repository (R-4).
  2. Trains the exact topology described by the design (§1.1):
         input(784) -> Dense(32) + ReLU -> Dense(10) -> logits
     in pure NumPy with a *fixed RNG seed* so the result is reproducible.
  3. Emits the committed artefacts, each consistent with the others and with
     the hand-rolled C++ forward pass (fixed, sequential float32 accumulation):
       * ``src/backends/src/mnist_mlp_weights.cpp`` — embedded weights.
       * ``tests/mnist_golden.hpp``                  — golden fixture for the
         forward-pass correctness test (image + label + 10 logits).
       * ``apps/mnist_demo/assets/digit_<d>.pgm``    — bundled sample digits
         the trained model classifies correctly.

Reproducibility: with the pinned seed and the NumPy version documented in the
README, re-running regenerates byte-identical artefacts.

Usage::

    python3 tools/train_mnist_mlp/train_mnist_mlp.py [--epochs N] [--repo-root DIR]
"""
from __future__ import annotations

import argparse
import gzip
import os
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility knobs (design §3.2: fixed RNG seed, pinned framework).
# --------------------------------------------------------------------------- #
SEED = 20240517
INPUT = 784
HIDDEN = 32
CLASSES = 10

MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(cache: Path, name: str) -> Path:
    dst = cache / name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    url = f"{MIRROR}/{name}"
    print(f"  downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic {magic}"
        buf = f.read(count * rows * cols)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(count, rows * cols)
    return arr.astype(np.float32) / np.float32(255.0)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic {magic}"
        buf = f.read(count)
    return np.frombuffer(buf, dtype=np.uint8).astype(np.int64)


def load_mnist(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    x_train = _read_idx_images(_download(cache, FILES["train_images"]))
    y_train = _read_idx_labels(_download(cache, FILES["train_labels"]))
    x_test = _read_idx_images(_download(cache, FILES["test_images"]))
    y_test = _read_idx_labels(_download(cache, FILES["test_labels"]))
    return x_train, y_train, x_test, y_test


# --------------------------------------------------------------------------- #
# Training (pure NumPy SGD; deterministic given SEED).
# --------------------------------------------------------------------------- #
def train(x_train, y_train, x_test, y_test, epochs: int):
    rng = np.random.default_rng(SEED)
    # He initialisation for the ReLU layer; small init for the output layer.
    W1 = (rng.standard_normal((HIDDEN, INPUT)) * np.sqrt(2.0 / INPUT)).astype(np.float64)
    b1 = np.zeros(HIDDEN, dtype=np.float64)
    W2 = (rng.standard_normal((CLASSES, HIDDEN)) * np.sqrt(2.0 / HIDDEN)).astype(np.float64)
    b2 = np.zeros(CLASSES, dtype=np.float64)

    n = x_train.shape[0]
    batch = 100
    base_lr = 0.2

    onehot = np.zeros((n, CLASSES), dtype=np.float64)
    onehot[np.arange(n), y_train] = 1.0

    for epoch in range(epochs):
        lr = base_lr * (0.85 ** epoch)  # gentle decay
        perm = rng.permutation(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb = x_train[idx].astype(np.float64)
            yb = onehot[idx]
            m = xb.shape[0]

            # forward
            z1 = xb @ W1.T + b1          # (m, HIDDEN)
            h = np.maximum(z1, 0.0)
            logits = h @ W2.T + b2       # (m, CLASSES)
            # stable softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)

            # backward (cross-entropy)
            dlogits = (probs - yb) / m
            dW2 = dlogits.T @ h
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2
            dz1 = dh * (z1 > 0.0)
            dW1 = dz1.T @ xb
            db1 = dz1.sum(axis=0)

            W2 -= lr * dW2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1

        acc = accuracy(W1, b1, W2, b2, x_test, y_test)
        print(f"  epoch {epoch + 1:2d}/{epochs}  lr={lr:.4f}  test_acc={acc * 100:.2f}%",
              file=sys.stderr)

    return (W1.astype(np.float32), b1.astype(np.float32),
            W2.astype(np.float32), b2.astype(np.float32))


def accuracy(W1, b1, W2, b2, x, y) -> float:
    h = np.maximum(x.astype(np.float64) @ W1.T + b1, 0.0)
    logits = h @ W2.T + b2
    return float((logits.argmax(axis=1) == y).mean())


# --------------------------------------------------------------------------- #
# Reference forward pass — bit-for-bit identical accumulation order to the C++
# MnistBackend::classifyOne (fixed, sequential, single-threaded, float32).
# --------------------------------------------------------------------------- #
def forward_ref(x784: np.ndarray, W1, b1, W2, b2) -> np.ndarray:
    x = x784.astype(np.float32)
    h = np.empty(HIDDEN, dtype=np.float32)
    for j in range(HIDDEN):
        acc = np.float32(b1[j])
        base = j * INPUT
        w1 = W1.reshape(-1)
        for i in range(INPUT):
            acc = np.float32(acc + np.float32(w1[base + i] * x[i]))
        h[j] = acc if acc > np.float32(0.0) else np.float32(0.0)
    y = np.empty(CLASSES, dtype=np.float32)
    w2 = W2.reshape(-1)
    for k in range(CLASSES):
        acc = np.float32(b2[k])
        base = k * HIDDEN
        for j in range(HIDDEN):
            acc = np.float32(acc + np.float32(w2[base + j] * h[j]))
        y[k] = acc
    return y


# --------------------------------------------------------------------------- #
# Code / asset generation.
# --------------------------------------------------------------------------- #
def _fmt(v: float) -> str:
    # 9 significant decimal digits round-trip float32 exactly. Ensure the token
    # is a valid C++ float literal (must contain '.', 'e'/'E', or inf/nan) before
    # appending the 'f' suffix — e.g. "0" -> "0.0f", "-16" -> "-16.0f".
    s = f"{np.float32(v):.9g}"
    if not any(ch in s for ch in ".eEnN"):  # nan/inf would contain n/N
        s += ".0"
    return s + "f"


def _emit_array(out, name, flat):
    out.append(f"const float {name}[] = {{")
    line = "    "
    for i, v in enumerate(flat):
        tok = _fmt(v) + ("," if i + 1 < len(flat) else "")
        if len(line) + len(tok) + 1 > 96:
            out.append(line)
            line = "    "
        line += tok + " "
    out.append(line.rstrip())
    out.append("};")
    out.append("")


def write_weights_cpp(path: Path, W1, b1, W2, b2):
    out = [
        "// GENERATED FILE — do not edit by hand.",
        "// Regenerate with: python3 tools/train_mnist_mlp/train_mnist_mlp.py",
        "//",
        "// Embedded MNIST 2-layer MLP weights (design docs/design/cv-model.md §3).",
        "// These are the maintainer's original trained parameters (a derived numeric",
        "// artefact); the MNIST dataset itself is never redistributed (R-4).",
        "//",
        "// Layout (row-major):",
        "//   kW1[kHidden * kInputSize]   = [hidden][input]",
        "//   kW2[kNumClasses * kHidden]  = [class][hidden]",
        "",
        '#include "cvis/backends/mnist_weights.hpp"',
        "",
        "namespace cvis::backends::mnist_weights {",
        "",
    ]
    _emit_array(out, "kW1", W1.reshape(-1))
    _emit_array(out, "kB1", b1.reshape(-1))
    _emit_array(out, "kW2", W2.reshape(-1))
    _emit_array(out, "kB2", b2.reshape(-1))
    out.append("} // namespace cvis::backends::mnist_weights")
    out.append("")
    path.write_text("\n".join(out))
    print(f"  wrote {path}", file=sys.stderr)


def write_golden_hpp(path: Path, image, label, logits):
    out = [
        "#pragma once",
        "",
        "// GENERATED FILE — do not edit by hand.",
        "// Regenerate with: python3 tools/train_mnist_mlp/train_mnist_mlp.py",
        "//",
        "// Golden forward-pass fixture for tests/test_mnist_backend.cpp (design §8).",
        "// A known MNIST test image (normalised to [0,1]), its expected label, and",
        "// the reference logits produced by the sequential float32 forward pass.",
        "// The test asserts exact argmax and abs-tolerance 1e-3 on the logits.",
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        "namespace cvis::test::mnist_golden {",
        "",
        f"inline constexpr int kExpectedLabel = {int(label)};",
        "",
        "// 28x28 greyscale image, row-major, pre-normalised to [0,1].",
        "inline constexpr std::array<float, 784> kImage = {{",
    ]
    line = "    "
    flat = image.reshape(-1)
    for i, v in enumerate(flat):
        tok = _fmt(v) + ("," if i + 1 < len(flat) else "")
        if len(line) + len(tok) + 1 > 96:
            out.append(line)
            line = "    "
        line += tok + " "
    out.append(line.rstrip())
    out.append("}};")
    out.append("")
    out.append("// Expected logits (sequential float32 reference).")
    out.append("inline constexpr std::array<float, 10> kLogits = {{")
    line = "    "
    for i, v in enumerate(logits):
        tok = _fmt(v) + ("," if i + 1 < len(logits) else "")
        line += tok + " "
    out.append(line.rstrip())
    out.append("}};")
    out.append("")
    out.append("} // namespace cvis::test::mnist_golden")
    out.append("")
    path.write_text("\n".join(out))
    print(f"  wrote {path}", file=sys.stderr)


def write_pgm(path: Path, image: np.ndarray):
    # ASCII P2, 28x28, maxval 255. image is float [0,1].
    px = np.clip(np.round(image.reshape(28, 28) * 255.0), 0, 255).astype(int)
    out = ["P2", "# maintainer-generated MNIST-derived sample digit", "28 28", "255"]
    for row in px:
        out.append(" ".join(str(int(v)) for v in row))
    path.write_text("\n".join(out) + "\n")


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--repo-root", type=Path,
                    default=Path(__file__).resolve().parents[2])
    ap.add_argument("--cache", type=Path, default=None,
                    help="MNIST download cache (default: a temp dir)")
    args = ap.parse_args()

    root = args.repo_root
    cache = args.cache or Path(tempfile.gettempdir()) / "cvis_mnist_cache"

    print("[1/4] loading MNIST", file=sys.stderr)
    x_train, y_train, x_test, y_test = load_mnist(cache)

    print(f"[2/4] training {INPUT}->{HIDDEN} ReLU ->{CLASSES} "
          f"(seed={SEED}, epochs={args.epochs})", file=sys.stderr)
    W1, b1, W2, b2 = train(x_train, y_train, x_test, y_test, args.epochs)

    train_acc = accuracy(W1, b1, W2, b2, x_train, y_train)
    test_acc = accuracy(W1, b1, W2, b2, x_test, y_test)
    print(f"[3/4] final train_acc={train_acc * 100:.2f}%  "
          f"test_acc={test_acc * 100:.2f}%", file=sys.stderr)

    # emit weights
    write_weights_cpp(root / "src/backends/src/mnist_mlp_weights.cpp",
                      W1, b1, W2, b2)

    # Pick confidently-correct test samples, one per class, for assets + golden.
    h = np.maximum(x_test.astype(np.float64) @ W1.T + b1, 0.0)
    logits_all = h @ W2.T + b2
    preds = logits_all.argmax(axis=1)
    # margin = top1 - top2 (confidence)
    sorted_logits = np.sort(logits_all, axis=1)
    margin = sorted_logits[:, -1] - sorted_logits[:, -2]

    assets = root / "apps/mnist_demo/assets"
    assets.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for d in range(10):
        mask = (preds == d) & (y_test == d)
        cand = np.where(mask)[0]
        # most confident correctly-classified example of this digit
        best = cand[np.argmax(margin[cand])]
        chosen[d] = int(best)
        write_pgm(assets / f"digit_{d}.pgm", x_test[best])
    print(f"  wrote {assets}/digit_0.pgm .. digit_9.pgm", file=sys.stderr)

    # Golden fixture: use the digit-7 sample (classic, documented default).
    golden_idx = chosen[7]
    golden_img = x_test[golden_idx]
    golden_logits = forward_ref(golden_img, W1, b1, W2, b2)
    golden_label = int(preds[golden_idx])
    assert golden_label == 7, "golden sample mis-selected"
    write_golden_hpp(root / "tests/mnist_golden.hpp",
                     golden_img, golden_label, golden_logits)

    print(f"[4/4] done. achieved test accuracy: {test_acc * 100:.2f}%",
          file=sys.stderr)
    print(f"  golden label={golden_label} logits argmax={int(golden_logits.argmax())}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
