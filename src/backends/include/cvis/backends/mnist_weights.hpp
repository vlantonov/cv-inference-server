#pragma once

/**
 * @file mnist_weights.hpp
 * @brief Extern declarations for the embedded MNIST 2-layer MLP weights
 *        (design docs/design/cv-model.md §3.1).
 * @ingroup cvis_backends
 *
 * The weight arrays are defined in the committed, generated translation unit
 * `mnist_mlp_weights.cpp`. They are the maintainer's original trained
 * parameters (a derived numeric artefact); the MNIST dataset itself is never
 * redistributed (R-4). Regenerate with
 * `python3 tools/train_mnist_mlp/train_mnist_mlp.py`.
 */

namespace cvis::backends::mnist_weights {

inline constexpr int kInputSize = 784;   ///< 1x28x28 flattened (row-major H then W)
inline constexpr int kHidden = 32;       ///< Dense-1 width
inline constexpr int kNumClasses = 10;   ///< digit classes 0..9

extern const float kW1[kHidden * kInputSize];   ///< row-major [hidden][input]
extern const float kB1[kHidden];
extern const float kW2[kNumClasses * kHidden];  ///< row-major [class][hidden]
extern const float kB2[kNumClasses];

} // namespace cvis::backends::mnist_weights
