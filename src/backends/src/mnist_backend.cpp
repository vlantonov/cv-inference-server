#include "cvis/backends/mnist_backend.hpp"

#include <array>
#include <cstddef>
#include <cstring>

#include "cvis/backends/mnist_weights.hpp"

namespace cvis::backends {

namespace mw = mnist_weights;

namespace {

// Expected trailing dims of the NCHW input: channels=1, height=28, width=28.
constexpr std::int64_t kChannels = 1;
constexpr std::int64_t kHeight = 28;
constexpr std::int64_t kWidth = 28;

} // namespace

core::Status MnistBackend::load(const ModelConfig& cfg) {
    metadata_.model_id = cfg.model_id;
    metadata_.backend = "mnist";
    metadata_.input_names = {"input"};
    metadata_.output_names = {"logits"};
    metadata_.ready = true;
    return core::Status::Ok();
}

const ModelMetadata& MnistBackend::metadata() const noexcept { return metadata_; }

void MnistBackend::classifyOne(std::span<const float> image,
                               std::span<float> logits) noexcept {
    // Fixed, sequential, single-threaded float32 accumulation (FR-37): the
    // reference trainer uses the identical order so logits match within 1e-3.
    std::array<float, mw::kHidden> hidden{};
    for (int j = 0; j < mw::kHidden; ++j) {
        const float* w = &mw::kW1[static_cast<std::size_t>(j) * mw::kInputSize];
        float acc = mw::kB1[j];
        for (int i = 0; i < mw::kInputSize; ++i) {
            acc += w[i] * image[static_cast<std::size_t>(i)];
        }
        hidden[static_cast<std::size_t>(j)] = acc > 0.0f ? acc : 0.0f; // ReLU
    }
    for (int k = 0; k < mw::kNumClasses; ++k) {
        const float* w = &mw::kW2[static_cast<std::size_t>(k) * mw::kHidden];
        float acc = mw::kB2[k];
        for (int j = 0; j < mw::kHidden; ++j) {
            acc += w[j] * hidden[static_cast<std::size_t>(j)];
        }
        logits[static_cast<std::size_t>(k)] = acc;
    }
}

core::Expected<std::vector<core::InferResponse>>
MnistBackend::executeBatch(std::span<const core::InferRequest* const> batch) {
    ++batch_calls_;
    std::vector<core::InferResponse> responses;
    responses.reserve(batch.size());
    for (const core::InferRequest* req : batch) {
        if (req == nullptr) {
            // Invariant breach -> top-level failure, mirroring FakeBackend.
            return core::Status::Error(core::StatusCode::kInternal,
                                       "null request in batch");
        }
        core::InferResponse resp;
        resp.model_id = req->model_id;
        resp.correlation_id = req->correlation_id; // preserve IDs (FR-12/FR-14)

        // ---- validate input (FR-34 -> per-request structured error) ----
        if (req->inputs.size() != 1) {
            resp.status = core::Status::Error(
                core::StatusCode::kInvalidArgument,
                "mnist: expected exactly 1 input tensor, got " +
                    std::to_string(req->inputs.size()));
            responses.push_back(std::move(resp));
            continue;
        }
        const core::Tensor& input = req->inputs.front();
        if (input.dtype() != core::DataType::kFloat32) {
            resp.status = core::Status::Error(
                core::StatusCode::kInvalidArgument,
                "mnist: input must be float32");
            responses.push_back(std::move(resp));
            continue;
        }
        const core::Shape& shape = input.shape();
        if (shape.size() != 4 || shape[1] != kChannels || shape[2] != kHeight ||
            shape[3] != kWidth || shape[0] < 1) {
            resp.status = core::Status::Error(
                core::StatusCode::kInvalidArgument,
                "mnist: input shape must be {N,1,28,28} with N>=1");
            responses.push_back(std::move(resp));
            continue;
        }

        const std::int64_t n = shape[0];
        core::Tensor out("logits", core::DataType::kFloat32,
                         core::Shape{n, mw::kNumClasses});

        // Reinterpret the contiguous float32 buffers (vector<byte> storage is
        // suitably aligned for float). Per-image sequential forward pass.
        const std::span<const std::byte> in_bytes = input.bytes();
        const std::span<std::byte> out_bytes = out.bytes();
        const auto* in_floats = reinterpret_cast<const float*>(in_bytes.data());
        auto* out_floats = reinterpret_cast<float*>(out_bytes.data());
        for (std::int64_t img = 0; img < n; ++img) {
            classifyOne(
                std::span<const float>(in_floats + img * mw::kInputSize,
                                       mw::kInputSize),
                std::span<float>(out_floats + img * mw::kNumClasses,
                                 mw::kNumClasses));
        }

        resp.outputs.push_back(std::move(out));
        resp.status = core::Status::Ok();
        responses.push_back(std::move(resp));
    }
    return responses;
}

} // namespace cvis::backends
