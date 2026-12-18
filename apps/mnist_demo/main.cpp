/**
 * @file main.cpp
 * @brief `cvis-mnist-demo` executable: drives the real inference pipeline
 *        (DynamicBatcher -> Scheduler -> MnistBackend -> demux) on a bundled
 *        MNIST digit image and prints the prediction (design §5.1, FR-39/FR-40).
 * @ingroup cvis_mnist_demo
 *
 * Wires the same CPU components as the server, minus gRPC, so it runs on any
 * bare CPU host. Input images are read with a tiny dependency-free PGM parser
 * (P2/P5, 28x28) and normalised to [0,1] to honour the backend's input
 * contract (design §2.1).
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "cvis/backends/mnist_backend.hpp"
#include "cvis/batching/dynamic_batcher.hpp"
#include "cvis/core/core.hpp"
#include "cvis/metrics/metrics_registry.hpp"
#include "cvis/scheduler/scheduler.hpp"

using namespace cvis;
using namespace std::chrono_literals;

namespace {

constexpr int kDim = 28;
constexpr int kPixels = kDim * kDim;

// --------------------------------------------------------------------------- //
// Dependency-free PGM loader (binary P5 and ASCII P2), 28x28, maxval <= 255.
// Returns the image normalised to [0,1], or an error message.
// --------------------------------------------------------------------------- //
std::optional<std::vector<float>> loadPgmNormalized(const std::string& path,
                                                    std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file: " + path;
        return std::nullopt;
    }

    const auto skipWs = [&f]() {
        int c = f.peek();
        while (c != EOF) {
            if (std::isspace(c)) {
                f.get();
            } else if (c == '#') { // comment to end of line
                std::string line;
                std::getline(f, line);
            } else {
                break;
            }
            c = f.peek();
        }
    };
    const auto readUint = [&f, &skipWs](long& out) -> bool {
        skipWs();
        if (!(f >> out)) return false;
        return true;
    };

    char m0 = 0, m1 = 0;
    f.get(m0);
    f.get(m1);
    if (m0 != 'P' || (m1 != '2' && m1 != '5')) {
        err = "not a P2/P5 PGM: " + path;
        return std::nullopt;
    }
    const bool binary = (m1 == '5');

    long width = 0, height = 0, maxval = 0;
    if (!readUint(width) || !readUint(height) || !readUint(maxval)) {
        err = "malformed PGM header: " + path;
        return std::nullopt;
    }
    if (width != kDim || height != kDim) {
        err = "expected 28x28 image, got " + std::to_string(width) + "x" +
              std::to_string(height);
        return std::nullopt;
    }
    if (maxval <= 0 || maxval > 255) {
        err = "unsupported PGM maxval (need 1..255): " + std::to_string(maxval);
        return std::nullopt;
    }

    std::vector<float> img;
    img.reserve(kPixels);
    if (binary) {
        f.get(); // exactly one whitespace char separates header from raster
        std::array<unsigned char, kPixels> raw{};
        f.read(reinterpret_cast<char*>(raw.data()), raw.size());
        if (f.gcount() != static_cast<std::streamsize>(raw.size())) {
            err = "truncated P5 raster: " + path;
            return std::nullopt;
        }
        for (unsigned char px : raw) {
            img.push_back(static_cast<float>(px) / static_cast<float>(maxval));
        }
    } else {
        for (int i = 0; i < kPixels; ++i) {
            long v = 0;
            if (!(f >> v)) {
                err = "truncated P2 raster: " + path;
                return std::nullopt;
            }
            img.push_back(static_cast<float>(v) / static_cast<float>(maxval));
        }
    }
    return img;
}

// Resolve the image path: --image flag, else bundled default via the compiled-in
// asset dir, else the installed share/ fallback (design §7.2).
std::string resolveImagePath(const std::string& flag) {
    if (!flag.empty()) return flag;

    namespace fs = std::filesystem;
#ifdef CVIS_MNIST_ASSET_DIR
    const fs::path src_default = fs::path(CVIS_MNIST_ASSET_DIR) / "digit_7.pgm";
    if (fs::exists(src_default)) return src_default.string();
#endif
    const fs::path installed = "../share/cv-inference-server/mnist/digit_7.pgm";
    if (fs::exists(installed)) return installed.string();
#ifdef CVIS_MNIST_ASSET_DIR
    return src_default.string(); // report the canonical default path in errors
#else
    return "digit_7.pgm";
#endif
}

const char* argValue(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    return nullptr;
}

std::array<float, 10> softmax(const std::array<float, 10>& logits) {
    const float m = *std::max_element(logits.begin(), logits.end());
    std::array<float, 10> out{};
    float sum = 0.0f;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = std::exp(logits[i] - m);
        sum += out[i];
    }
    for (float& v : out) v /= sum;
    return out;
}

} // namespace

/**
 * @brief Demo entrypoint: build the real pipeline, submit one image, and print
 *        the predicted digit plus softmax probabilities.
 * @param argc Argument count.
 * @param argv Argument vector (`--image path.pgm`).
 * @return 0 on a successful prediction; 1 on input/pipeline error.
 * @ingroup cvis_mnist_demo
 */
int main(int argc, char** argv) {
    const char* image_flag = argValue(argc, argv, "--image");
    const std::string path = resolveImagePath(image_flag ? image_flag : "");

    std::string err;
    const auto image = loadPgmNormalized(path, err);
    if (!image) {
        std::cerr << "error: " << err << "\n"
                  << "usage: cvis-mnist-demo [--image path.pgm]\n";
        return 1;
    }
    std::cout << "loaded image: " << path << "\n";

    // --- wire the real pipeline exactly as the server does (minus gRPC) ---
    metrics::MetricsRegistry metrics;
    scheduler::Scheduler scheduler(scheduler::SchedulerConfig{/*workers=*/1,
                                                              /*max_in_flight=*/4},
                                   metrics);
    backends::MnistBackend backend;
    backends::ModelConfig cfg;
    cfg.model_id = "mnist";
    cfg.backend = "mnist";
    backend.load(cfg);
    scheduler.registerModel("mnist", backend);

    batching::BatchingConfig bcfg;
    bcfg.enabled = true;
    bcfg.max_batch_size = 8;
    bcfg.max_wait = 5ms;
    batching::DynamicBatcher batcher(bcfg, scheduler, metrics);

    core::InferRequest req;
    req.model_id = "mnist";
    req.correlation_id = "demo-0";
    core::Tensor input("input", core::DataType::kFloat32,
                       core::Shape{1, 1, kDim, kDim});
    std::memcpy(input.bytes().data(), image->data(), image->size() * sizeof(float));
    req.inputs.push_back(std::move(input));

    auto submitted = batcher.submit(std::move(req));
    if (!submitted) {
        std::cerr << "error: submit failed: " << submitted.error().message << "\n";
        return 1;
    }
    const core::InferResponse resp = std::move(submitted).value().get();
    if (!resp.status.ok()) {
        std::cerr << "error: inference failed: " << resp.status.message << "\n";
        return 1;
    }
    if (resp.outputs.empty()) {
        std::cerr << "error: no output tensor returned\n";
        return 1;
    }

    std::array<float, 10> logits{};
    std::memcpy(logits.data(), resp.outputs.front().bytes().data(), sizeof(logits));
    const auto best = std::distance(
        logits.begin(), std::max_element(logits.begin(), logits.end()));
    const std::array<float, 10> probs = softmax(logits);

    std::cout << "correlation_id: " << resp.correlation_id << "\n";
    std::cout << "predicted digit: " << best << "\n";
    std::cout << "probabilities:\n";
    for (std::size_t d = 0; d < probs.size(); ++d) {
        std::cout << "  " << d << ": " << probs[d]
                  << (static_cast<long>(d) == best ? "  <= argmax" : "") << "\n";
    }
    return 0;
}
