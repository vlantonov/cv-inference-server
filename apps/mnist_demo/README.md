# `cvis-mnist-demo` — MNIST classifier pipeline demo

`cvis-mnist-demo` drives the **real** inference pipeline
(`DynamicBatcher → Scheduler → MnistBackend → demux`) on a bundled greyscale
digit image and prints the prediction. It wires the same CPU components as
`cvis-server`, minus gRPC, so it runs on any bare CPU host (design
[`docs/design/cv-model.md`](../../docs/design/cv-model.md) §5.1, FR-39/FR-40).

## Usage

```bash
# Zero-arg: classifies the bundled default image (assets/digit_7.pgm).
./build/bin/cvis-mnist-demo

# Classify your own 28x28 PGM (ASCII P2 or binary P5, maxval <= 255):
./build/bin/cvis-mnist-demo --image path/to/digit.pgm
```

The input is normalised to `[0, 1]` (pixel / maxval) to honour the backend's
input contract (design §2.1). Output is the predicted digit plus the softmax
probabilities for all ten classes.

## Bundled sample images (`assets/`)

| File | Expected label |
|------|----------------|
| `digit_0.pgm` | 0 |
| `digit_1.pgm` | 1 |
| `digit_2.pgm` | 2 |
| `digit_3.pgm` | 3 |
| `digit_4.pgm` | 4 |
| `digit_5.pgm` | 5 |
| `digit_6.pgm` | 6 |
| `digit_7.pgm` | 7 *(zero-arg default)* |
| `digit_8.pgm` | 8 |
| `digit_9.pgm` | 9 |

Each sample is the most-confidently-correctly-classified example of its digit
drawn from the public MNIST **test** set and exported as a 28×28 PGM — a derived
image artefact, not the dataset itself (R-4). They are regenerated together with
the model weights by `tools/train_mnist_mlp/` so the labels above always match
the committed weights. The trained model (seed-fixed 2-layer MLP, ~96.7% MNIST
test accuracy) classifies all ten bundled samples correctly.
