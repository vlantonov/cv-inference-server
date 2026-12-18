#pragma once

/**
 * @file mnist_backend.hpp
 * @brief Deterministic MNIST digit classifier backend (2-layer MLP).
 * @ingroup cvis_backends
 */

#include <cstddef>
#include <span>
#include <vector>

#include "cvis/backends/backend.hpp"

namespace cvis::backends {

/**
 * @brief Deterministic MNIST digit classifier (2-layer MLP), dependency-free,
 *        built and tested on the default CPU path (FR-32/FR-33).
 *
 * Topology (design §1.1): input(1x28x28 = 784) -> Dense(32) + ReLU ->
 * Dense(10) -> logits. Weights are embedded (mnist_weights.hpp); there is no
 * runtime file IO and no new mandatory dependency. The forward pass uses a
 * fixed, sequential, single-threaded float32 accumulation order so results are
 * bit-stable within a build (FR-37). Mirrors FakeBackend's shape/registration
 * conventions and the per-request demux contract (FR-18).
 * @ingroup cvis_backends
 */
class MnistBackend final : public IInferenceBackend {
public:
    MnistBackend() = default;

    /// @brief Populate metadata for the "mnist" model; performs no IO.
    core::Status load(const ModelConfig& cfg) override;
    [[nodiscard]] const ModelMetadata& metadata() const noexcept override;
    core::Expected<std::vector<core::InferResponse>>
    executeBatch(std::span<const core::InferRequest* const> batch) override;

    /// @brief Number of times executeBatch has been called (test observability).
    [[nodiscard]] std::size_t batchCallCount() const noexcept { return batch_calls_; }

private:
    /**
     * @brief Pure, deterministic, single-threaded forward pass for one image.
     * @param image  784 normalised [0,1] pixels (row-major H then W).
     * @param logits Output span of exactly kNumClasses raw logits.
     * @note Allocation-free beyond its small stack scratch; no internal threads.
     */
    static void classifyOne(std::span<const float> image,
                            std::span<float> logits) noexcept;

    ModelMetadata metadata_{};
    std::size_t batch_calls_ = 0;
};

} // namespace cvis::backends
