#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <span>
#include <string>
#include <vector>

#include "cvis/backends/mnist_backend.hpp"
#include "cvis/batching/dynamic_batcher.hpp"
#include "cvis/core/core.hpp"
#include "cvis/metrics/metrics_registry.hpp"
#include "cvis/scheduler/scheduler.hpp"

#include "mnist_golden.hpp"

using namespace cvis;
using namespace std::chrono_literals;

namespace {

constexpr int kImageFloats = 784;
constexpr int kNumClasses = 10;

// Build a {N,1,28,28} float32 request from N copies of a 784-float image.
core::InferRequest makeImageRequest(std::string corr,
                                    std::span<const float> image,
                                    std::int64_t n = 1) {
    core::InferRequest req;
    req.model_id = "mnist";
    req.correlation_id = std::move(corr);
    core::Tensor t("input", core::DataType::kFloat32,
                   core::Shape{n, 1, 28, 28});
    auto* dst = reinterpret_cast<float*>(t.bytes().data());
    for (std::int64_t i = 0; i < n; ++i) {
        std::memcpy(dst + i * kImageFloats, image.data(),
                    image.size() * sizeof(float));
    }
    req.inputs.push_back(std::move(t));
    return req;
}

core::Expected<std::vector<core::InferResponse>>
execute(backends::MnistBackend& backend,
        const std::vector<core::InferRequest>& reqs) {
    std::vector<const core::InferRequest*> ptrs;
    ptrs.reserve(reqs.size());
    for (const auto& r : reqs) ptrs.push_back(&r);
    return backend.executeBatch({ptrs.data(), ptrs.size()});
}

backends::MnistBackend makeLoadedBackend() {
    backends::MnistBackend backend;
    backends::ModelConfig cfg;
    cfg.model_id = "mnist";
    cfg.backend = "mnist";
    backend.load(cfg);
    return backend;
}

std::array<float, kNumClasses> readLogits(const core::Tensor& t,
                                          std::int64_t row = 0) {
    std::array<float, kNumClasses> out{};
    std::memcpy(out.data(),
                reinterpret_cast<const float*>(t.bytes().data()) + row * kNumClasses,
                sizeof(out));
    return out;
}

int argmax(std::span<const float> v) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return static_cast<int>(best);
}

} // namespace

TEST(MnistBackend, LoadPopulatesMetadata) {
    backends::MnistBackend backend = makeLoadedBackend();
    const backends::ModelMetadata& meta = backend.metadata();
    EXPECT_EQ(meta.model_id, "mnist");
    EXPECT_EQ(meta.backend, "mnist");
    ASSERT_EQ(meta.input_names.size(), 1u);
    EXPECT_EQ(meta.input_names.front(), "input");
    ASSERT_EQ(meta.output_names.size(), 1u);
    EXPECT_EQ(meta.output_names.front(), "logits");
    EXPECT_TRUE(meta.ready);
}

// FR-33/FR-37, AC-9, R-3: pin forward-pass correctness against the offline
// reference (exact argmax + logits within abs tol 1e-3).
TEST(MnistBackend, GoldenPredictionKnownDigit) {
    namespace g = test::mnist_golden;
    backends::MnistBackend backend = makeLoadedBackend();

    std::vector<core::InferRequest> reqs;
    reqs.push_back(makeImageRequest("golden", g::kImage));
    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1u);

    const core::InferResponse& resp = result.value().front();
    ASSERT_TRUE(resp.status.ok());
    ASSERT_EQ(resp.outputs.size(), 1u);
    const core::Tensor& out = resp.outputs.front();
    EXPECT_EQ(out.name(), "logits");
    ASSERT_EQ(out.shape().size(), 2u);
    EXPECT_EQ(out.shape()[0], 1);
    EXPECT_EQ(out.shape()[1], kNumClasses);

    const std::array<float, kNumClasses> logits = readLogits(out);
    EXPECT_EQ(argmax(logits), g::kExpectedLabel);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        EXPECT_NEAR(logits[i], g::kLogits[i], 1e-3f) << "logit index " << i;
    }
}

// FR-37: identical input run twice yields bitwise-identical logits.
TEST(MnistBackend, DeterminismTwiceIdentical) {
    namespace g = test::mnist_golden;
    backends::MnistBackend backend = makeLoadedBackend();

    std::vector<core::InferRequest> a;
    a.push_back(makeImageRequest("a", g::kImage));
    std::vector<core::InferRequest> b;
    b.push_back(makeImageRequest("b", g::kImage));

    const auto ra = execute(backend, a);
    const auto rb = execute(backend, b);
    ASSERT_TRUE(ra.has_value() && rb.has_value());
    const auto la = readLogits(ra.value().front().outputs.front());
    const auto lb = readLogits(rb.value().front().outputs.front());
    EXPECT_EQ(std::memcmp(la.data(), lb.data(), sizeof(la)), 0);
}

// FR-34/FR-35: leading batch dim N is honoured; each row is classified.
TEST(MnistBackend, BatchedLeadingDim) {
    namespace g = test::mnist_golden;
    backends::MnistBackend backend = makeLoadedBackend();

    std::vector<core::InferRequest> reqs;
    reqs.push_back(makeImageRequest("batched", g::kImage, /*n=*/2));
    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    const core::Tensor& out = result.value().front().outputs.front();
    ASSERT_EQ(out.shape().size(), 2u);
    EXPECT_EQ(out.shape()[0], 2);
    EXPECT_EQ(out.shape()[1], kNumClasses);

    const auto row0 = readLogits(out, 0);
    const auto row1 = readLogits(out, 1);
    EXPECT_EQ(argmax(row0), g::kExpectedLabel);
    EXPECT_EQ(argmax(row1), g::kExpectedLabel);
    EXPECT_EQ(std::memcmp(row0.data(), row1.data(), sizeof(row0)), 0);
}

// FR-13/FR-34: wrong dtype -> per-request kInvalidArgument, no outputs.
TEST(MnistBackend, RejectsWrongDtype) {
    backends::MnistBackend backend = makeLoadedBackend();
    core::InferRequest req;
    req.model_id = "mnist";
    req.correlation_id = "bad";
    req.inputs.emplace_back("input", core::DataType::kUInt8,
                            core::Shape{1, 1, 28, 28});
    std::vector<core::InferRequest> reqs;
    reqs.push_back(std::move(req));

    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    const core::InferResponse& resp = result.value().front();
    EXPECT_EQ(resp.status.code, core::StatusCode::kInvalidArgument);
    EXPECT_TRUE(resp.outputs.empty());
}

// FR-13/FR-34: wrong rank or wrong trailing dims -> kInvalidArgument.
TEST(MnistBackend, RejectsWrongShape) {
    backends::MnistBackend backend = makeLoadedBackend();

    core::InferRequest rank2;
    rank2.model_id = "mnist";
    rank2.correlation_id = "r2";
    rank2.inputs.emplace_back("input", core::DataType::kFloat32,
                              core::Shape{1, 784});

    core::InferRequest wrong_hw;
    wrong_hw.model_id = "mnist";
    wrong_hw.correlation_id = "whw";
    wrong_hw.inputs.emplace_back("input", core::DataType::kFloat32,
                                 core::Shape{1, 1, 27, 28});

    std::vector<core::InferRequest> reqs;
    reqs.push_back(std::move(rank2));
    reqs.push_back(std::move(wrong_hw));

    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 2u);
    EXPECT_EQ(result.value()[0].status.code, core::StatusCode::kInvalidArgument);
    EXPECT_TRUE(result.value()[0].outputs.empty());
    EXPECT_EQ(result.value()[1].status.code, core::StatusCode::kInvalidArgument);
    EXPECT_TRUE(result.value()[1].outputs.empty());
}

// FR-34: exactly one input tensor is required (0 or 2 -> kInvalidArgument).
TEST(MnistBackend, RejectsWrongInputCount) {
    backends::MnistBackend backend = makeLoadedBackend();

    core::InferRequest none;
    none.model_id = "mnist";
    none.correlation_id = "none";

    core::InferRequest two;
    two.model_id = "mnist";
    two.correlation_id = "two";
    two.inputs.emplace_back("input", core::DataType::kFloat32,
                            core::Shape{1, 1, 28, 28});
    two.inputs.emplace_back("input2", core::DataType::kFloat32,
                            core::Shape{1, 1, 28, 28});

    std::vector<core::InferRequest> reqs;
    reqs.push_back(std::move(none));
    reqs.push_back(std::move(two));

    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 2u);
    EXPECT_EQ(result.value()[0].status.code, core::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.value()[1].status.code, core::StatusCode::kInvalidArgument);
}

// FR-18, AC-10: valid and invalid requests demux per-request, ids preserved.
TEST(MnistBackend, PreservesCorrelationAndDemux) {
    namespace g = test::mnist_golden;
    backends::MnistBackend backend = makeLoadedBackend();

    core::InferRequest good = makeImageRequest("a", g::kImage);
    core::InferRequest bad;
    bad.model_id = "mnist";
    bad.correlation_id = "b";
    bad.inputs.emplace_back("input", core::DataType::kUInt8,
                            core::Shape{1, 1, 28, 28}); // wrong dtype

    std::vector<core::InferRequest> reqs;
    reqs.push_back(std::move(good));
    reqs.push_back(std::move(bad));

    auto result = execute(backend, reqs);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 2u);
    EXPECT_EQ(result.value()[0].correlation_id, "a");
    EXPECT_TRUE(result.value()[0].status.ok());
    ASSERT_EQ(result.value()[0].outputs.size(), 1u);
    EXPECT_EQ(argmax(readLogits(result.value()[0].outputs.front())),
              g::kExpectedLabel);

    EXPECT_EQ(result.value()[1].correlation_id, "b");
    EXPECT_EQ(result.value()[1].status.code, core::StatusCode::kInvalidArgument);
    EXPECT_TRUE(result.value()[1].outputs.empty());
}

// Consistency with FakeBackend: a null pointer is an invariant breach.
TEST(MnistBackend, NullRequestIsInternalError) {
    backends::MnistBackend backend = makeLoadedBackend();
    std::vector<const core::InferRequest*> ptrs{nullptr};
    auto result = backend.executeBatch({ptrs.data(), ptrs.size()});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, core::StatusCode::kInternal);
}

// Edge case within the contract: an empty batch must yield an empty response
// vector (not an error, no crash) while still counting the call. Not covered by
// any existing case.
TEST(MnistBackend, EmptyBatchReturnsEmpty) {
    backends::MnistBackend backend = makeLoadedBackend();
    auto result = backend.executeBatch({});
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(result.value().empty());
    EXPECT_EQ(backend.batchCallCount(), 1u);
}

// FR-36, AC-9: the model is selectable through the BackendFactory by its
// stable name "mnist" (no recompile) and the factory-produced instance is a
// *working* classifier, not just a registered name. Independent of the direct
// MnistBackend construction used by the other tests.
TEST(MnistBackend, FactoryByNameProducesWorkingBackend) {
    namespace g = test::mnist_golden;
    backends::BackendFactory factory;
    factory.registerBuiltins();

    ASSERT_TRUE(factory.has("mnist"));
    auto created = factory.create("mnist");
    ASSERT_TRUE(created.has_value());
    ASSERT_NE(created.value(), nullptr);

    backends::IInferenceBackend& backend = *created.value();
    backends::ModelConfig cfg;
    cfg.model_id = "mnist";
    cfg.backend = "mnist";
    ASSERT_TRUE(backend.load(cfg).ok());
    EXPECT_EQ(backend.metadata().backend, "mnist");

    const core::InferRequest req = makeImageRequest("factory", g::kImage);
    const core::InferRequest* ptr = &req;
    auto result = backend.executeBatch({&ptr, 1});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1u);
    const core::InferResponse& resp = result.value().front();
    ASSERT_TRUE(resp.status.ok());
    ASSERT_EQ(resp.outputs.size(), 1u);
    EXPECT_EQ(argmax(readLogits(resp.outputs.front())), g::kExpectedLabel);
}

// FR-40, AC-10: drive the real DynamicBatcher -> Scheduler -> MnistBackend
// pipeline and verify the demuxed result + correlation id.
TEST(MnistBackend, PipelineThroughScheduler) {
    namespace g = test::mnist_golden;
    metrics::MetricsRegistry metrics;
    backends::MnistBackend backend = makeLoadedBackend();
    scheduler::Scheduler scheduler(
        scheduler::SchedulerConfig{/*workers=*/1, /*max_in_flight=*/4}, metrics);
    scheduler.registerModel("mnist", backend);

    batching::BatchingConfig bcfg;
    bcfg.enabled = true;
    bcfg.max_batch_size = 8;
    bcfg.max_wait = 5ms;
    batching::DynamicBatcher batcher(bcfg, scheduler, metrics);

    auto submitted = batcher.submit(makeImageRequest("pipe-0", g::kImage));
    ASSERT_TRUE(submitted.has_value());
    auto fut = std::move(submitted).value();
    ASSERT_EQ(fut.wait_for(5s), std::future_status::ready);
    const core::InferResponse resp = fut.get();

    EXPECT_EQ(resp.correlation_id, "pipe-0");
    ASSERT_TRUE(resp.status.ok());
    ASSERT_EQ(resp.outputs.size(), 1u);
    EXPECT_EQ(argmax(readLogits(resp.outputs.front())), g::kExpectedLabel);
}
