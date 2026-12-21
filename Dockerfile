# syntax=docker/dockerfile:1
#
# Multi-stage Docker build for cv-inference-server (CPU-only, self-contained).
#
# Why this shape:
#   * The project's core contract is a green Release build + ctest on a bare CPU
#     machine -- every heavy/GPU dependency auto-gates OFF when absent and
#     GoogleTest is fetched via FetchContent (design §12, NFR-8). So the builder
#     stage needs nothing beyond the same toolchain CI uses:
#     `cmake g++ make ca-certificates util-linux` on ubuntu:24.04
#     (see .github/workflows/ci.yml and .gitlab-ci.yml `default.before_script`).
#   * The builder also runs `ctest` so a red test suite FAILS the image build --
#     we never ship an image whose tests don't pass.
#   * The runtime stage copies ONLY the installed artifacts (bin/ + the bundled
#     MNIST assets under share/) into a slim image that runs as a non-root user.
#
# Base image is pinned by tag (ubuntu:24.04) to match the CI toolchain and the
# C++ runtime (libc6/libstdc++6) the binaries link against; a matching runtime
# base avoids ABI surprises from mixing distros. Fully CPU-only and offline-
# friendly after the apt/FetchContent fetches at build time -- no GPU, no
# optional deps, no paid/cloud features.

# ---------------------------------------------------------------------------
# Stage 1: builder -- configure, build (Release), test, and stage the install.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS builder

# Deterministic, non-interactive apt. Same package set CI installs, nothing more:
#   cmake g++ make  -> toolchain (CMake >= 3.24, C++20, g++)
#   ca-certificates -> HTTPS for FetchContent (GoogleTest) at configure time
#   util-linux      -> kept to mirror CI's `default.before_script` toolchain
#                      (provides setarch, used by the sanitizer jobs, not here)
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        cmake \
        g++ \
        make \
        ca-certificates \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Copy the whole source tree (the .dockerignore keeps build/output dirs out so
# the context stays small and the in-image build starts from a clean slate).
COPY . .

# Keep FetchContent downloads outside the build tree, mirroring CI's
# FETCHCONTENT_BASE_DIR so a reconfigure doesn't re-download GoogleTest.
ENV FETCHCONTENT_BASE_DIR=/src/.deps

# Configure + build the plain CPU Release exactly as CI does.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --parallel

# Full test suite -- a red ctest here aborts the image build (we do NOT bypass
# a failing test stage to get a green image). This mirrors CI's plain `build-test`
# job, which runs ctest directly; only the sanitizer job needs `setarch -R`
# (ASLR off) for the instrumented binary (QA defect D-1), and that syscall is
# blocked by Docker's default build seccomp profile anyway. Test discovery is
# deferred to ctest via DISCOVERY_MODE PRE_TEST, so no build-time enumeration.
RUN ctest --test-dir build --output-on-failure

# Deterministic smoke check for the always-built MNIST example: it drives the
# real DynamicBatcher -> Scheduler -> MnistBackend pipeline on a bundled digit
# image with fixed weights, so it must recognise the known digit (7). Mirrors
# the build-test smoke check in the GitHub Actions / GitLab pipelines.
RUN ./build/bin/cvis-mnist-demo | tee /tmp/demo.out \
    && grep -q "predicted digit: 7" /tmp/demo.out

# Stage the install tree (bin/ + share/cv-inference-server/mnist/) into a prefix
# the runtime stage can copy wholesale. Uses the existing install(TARGETS ...)
# rules -- no CMake logic changes needed (design §5.1).
RUN cmake --install build --prefix /opt/cv-inference-server

# ---------------------------------------------------------------------------
# Stage 2: runtime -- slim image with only the installed artifacts, non-root.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime

# Only the C++ runtime library is needed at run time (libc6 is already in the
# base image). No build tools, no source, no test deps.
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user (never root). No shell/home is required.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin cvis

# Copy the staged install tree produced by the builder stage.
COPY --from=builder /opt/cv-inference-server /opt/cv-inference-server

# WORKDIR is the install bin/ dir on purpose: the MNIST demo resolves its
# bundled assets via the relative install fallback "../share/cv-inference-server/
# mnist/digit_7.pgm", which only resolves when CWD is <prefix>/bin.
WORKDIR /opt/cv-inference-server/bin

# Put the executables on PATH so `docker run <img> cvis-mnist-demo` just works.
ENV PATH="/opt/cv-inference-server/bin:${PATH}"

USER cvis

# Informational only: the default CPU-only build does NOT bind these -- gRPC
# (50051) and the metrics HTTP exposer (9090) are only active when their
# optional deps are compiled in (CVIS_ENABLE_GRPC / CVIS_ENABLE_METRICS_HTTP).
EXPOSE 50051 9090

# Minimal OCI metadata for the published image.
LABEL org.opencontainers.image.title="cv-inference-server" \
      org.opencontainers.image.description="CPU-only CV inference server (portfolio)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/vlantonov/cv-inference-server"

# Default: boot the server (gRPC gated OFF in the CPU build, so it brings the
# core pipeline up and waits for SIGINT/SIGTERM for a graceful drain).
# Run the demo instead with:  docker run --rm <image> cvis-mnist-demo
CMD ["cvis-server"]
