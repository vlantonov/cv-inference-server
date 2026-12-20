# cv-inference-server — CI/CD pipeline notes

How the Doxygen HTML documentation is built and published to **both** GitHub
Pages and GitLab Pages. The project is CPU-only and free-tier safe: the entire
docs toolchain is plain apt packages, and no source / CMake / Doxygen config is
changed to publish.

> Scope: this document covers the *docs publishing* jobs plus the **MNIST demo
> smoke check, packaging, and Docker image build** notes below. The build-test,
> sanitizer, and release pipelines are documented inline in their own files
> (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.gitlab-ci.yml`).

## MNIST demo smoke check (build-test stage)

The always-built `cvis-mnist-demo` example (built under `CVIS_BUILD_EXAMPLES=ON`,
default ON) and the `MnistBackend` it exercises are already compiled and the new
unit tests already run as part of the default CPU `build-test` job — they are in
the default build, so no extra configure flags are needed.

On top of that, the `build-test` job runs a tiny deterministic **smoke check**:

```sh
./build/bin/cvis-mnist-demo | tee demo.out
grep -q "predicted digit: 7" demo.out
```

The demo drives the real `DynamicBatcher -> Scheduler -> MnistBackend -> demux`
pipeline on the bundled `digit_7.pgm`. Weights and input are fixed, so the
prediction is deterministic; the job fails if the known digit (7) is not
recognised. This is cheap (<1 s, no extra dependencies) and catches a silently
broken example/backend wiring that unit tests alone might not surface
end-to-end. It is mirrored in both `.github/workflows/ci.yml` and
`.gitlab-ci.yml`.

> The offline weights-regeneration tool under `tools/train_mnist_mlp/` is
> build-time-only tooling (not a repo build dependency) and is intentionally
> **not** wired into CI.

## Packaging (CPack TGZ)

The release-on-tag workflow (`.github/workflows/release.yml`) packages a
versioned TGZ via `cpack -G TGZ --config build/CPackConfig.cmake`. The MNIST
demo ships coherently in that artifact:

- `bin/cvis-mnist-demo` — via `install(TARGETS cvis_mnist_demo RUNTIME
  DESTINATION bin COMPONENT applications)`.
- `share/cv-inference-server/mnist/*.pgm` — the bundled digit assets, via
  `install(DIRECTORY assets/ DESTINATION share/cv-inference-server/mnist
  COMPONENT applications)`.

The installed layout (`bin/` + `share/cv-inference-server/mnist/`) matches the
demo's runtime asset fallback (`../share/cv-inference-server/mnist/digit_7.pgm`
relative to the binary), so the packaged demo finds its default image. Build
binaries emit to `build/bin/`, but the install `DESTINATION`s are relative
(`bin`, `share/...`), so the `build/bin` output layout does not affect the
package. Reproduce a packaging dry run locally with:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cpack -G TGZ --config build/CPackConfig.cmake -B dist
tar tzf dist/cv-inference-server-*-Linux-*.tar.gz
```

## Docker image build

A self-contained, **CPU-only** multi-stage `Dockerfile` at the repo root builds
and runs the server with nothing but Docker — same contract as the rest of the
pipeline: plain apt packages, no GPU, no optional deps, no paid/cloud features.

**Why multi-stage.** The project's core contract is a green Release build +
`ctest` on a bare CPU host (every heavy/GPU dependency auto-gates OFF, GoogleTest
is fetched via FetchContent). So the `builder` stage (pinned `ubuntu:24.04`)
needs nothing beyond the CI toolchain — `cmake g++ make ca-certificates
util-linux`, exactly mirroring `default.before_script` in `.gitlab-ci.yml` and the
GitHub Actions setup. The builder:

1. configures + builds the plain CPU Release (`cmake -S . -B build
   -DCMAKE_BUILD_TYPE=Release` then `cmake --build`),
2. **runs the full `ctest` suite in-image** — a red suite *aborts the image
   build*, so we never ship an image whose tests don't pass (same discipline as
   the `build-test` job; test discovery is deferred via `DISCOVERY_MODE
   PRE_TEST`, and the sanitizer-only `setarch -R` is not needed here),
3. runs the deterministic MNIST smoke check (`predicted digit: 7`), and
4. `cmake --install`s into `/opt/cv-inference-server` using the existing
   `install(TARGETS ...)` rules — no CMake changes.

The `runtime` stage (also `ubuntu:24.04`, matched base to avoid libstdc++ ABI
surprises) copies **only** the install tree (`bin/` + the bundled
`share/cv-inference-server/mnist/` assets), adds just `libstdc++6`, and runs as a
**non-root** system user (`cvis`, uid/gid 999). `WORKDIR` is the install `bin/`
on purpose: the MNIST demo resolves its bundled image via the relative fallback
`../share/cv-inference-server/mnist/digit_7.pgm`, which only resolves when CWD is
`<prefix>/bin`. `EXPOSE 50051 9090` is **informational only** — the default
CPU-only build does *not* bind those ports (gRPC and the metrics HTTP exposer are
compiled in only under `CVIS_ENABLE_GRPC` / `CVIS_ENABLE_METRICS_HTTP`). The
resulting runtime image is ~78.9 MB. A `.dockerignore` keeps the build context
small (excludes `build/`, `build-*/`, `.git/`, `dist/`, `.deps/`, and local
artifacts), mirroring `.gitignore`'s build/output patterns.

### CI job — `.github/workflows/docker.yml`

A dedicated lean `Docker` workflow, triggered on push/PR to `main`, validates the
Dockerfile the way a developer would locally. It uses the Docker preinstalled on
the GitHub-hosted runner (no `setup-buildx`, no registry login, no secrets) and
does **not** push anywhere — it only proves the image builds and runs:

- **Build image** — `docker build` runs the multi-stage build, so the in-image
  `ctest` suite gates the step (a failing test aborts the build).
- **Runtime smoke** — `docker run --rm <image> cvis-mnist-demo` on the slim
  runtime image must print `predicted digit: 7`, proving the shipped artifacts
  actually work end-to-end.
- **Image size** — printed for visibility (portfolio signal).

**GitLab mirror deferred.** The rest of the pipeline is mirrored 1:1 in
`.gitlab-ci.yml`, but a GitLab Docker-build equivalent needs a privileged
`docker:dind` service, which is heavier than the "plain apt packages" contract
the other jobs keep. That mirror is intentionally deferred rather than
half-wired. There is also **no registry publishing yet** — the job stops at build
+ smoke.

### Reproduce locally

```sh
docker build --no-cache -t cv-inference-server:local .
docker run --rm cv-inference-server:local cvis-mnist-demo   # -> predicted digit: 7
docker run --rm cv-inference-server:local                   # cvis-server; gRPC gated OFF, waits for SIGINT/SIGTERM
docker images cv-inference-server:local --format '{{.Size}}'
```

## Docs toolchain

| Package    | Why                                                      |
|------------|----------------------------------------------------------|
| `doxygen`  | The documentation generator.                             |
| `graphviz` | Provides `dot` for Doxygen call / collaboration graphs.  |
| `plantuml` | Renders the C4 component diagram (pulls a JRE).          |

PlantUML's bundled C4 standard library resolves **offline**, so the diagram
needs no network access.

## Build commands (identical everywhere — CI and local)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCVIS_BUILD_DOCS=ON
cmake --build build --target docs
```

Output HTML lands in `build/docs/html/` (entry point `index.html`); the C4
component diagram is `build/docs/html/cvis_c4_component.svg`.

### Reproduce locally

```sh
sudo apt-get install -y doxygen graphviz plantuml
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCVIS_BUILD_DOCS=ON
cmake --build build --target docs
xdg-open build/docs/html/index.html
```

## GitHub Pages — `.github/workflows/docs.yml`

Dedicated `Docs` workflow (kept out of `ci.yml`), triggered on push to `main`
(path-filtered to docs/headers/CMake changes) and `workflow_dispatch`.

- **`build` job** — installs the docs toolchain, runs the two cmake commands,
  then uploads `build/docs/html` via `actions/upload-pages-artifact`.
- **`deploy` job** — publishes the artifact with `actions/deploy-pages` into the
  `github-pages` environment.
- Top-level `permissions` grant `pages: write`, `id-token: write`,
  `contents: read`; a `concurrency` group `pages` (with
  `cancel-in-progress: false`) serialises deployments per GitHub's documented
  pattern.

Enable once in the repo: **Settings → Pages → Build and deployment →
Source: GitHub Actions**.

## GitLab Pages — `pages` job in `.gitlab-ci.yml`

GitLab's Pages contract requires a job literally named **`pages`** that leaves
the published site in a **`public/`** artifact directory.

- Runs in a new `pages` stage, restricted to the default branch via
  `rules: - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH`.
- Its `before_script` extends the global one (`!reference [default,
  before_script]`, which installs cmake/g++) with the docs toolchain — it does
  not override it, so the existing build-test/sanitizer jobs are unaffected.
- Builds the docs, moves `build/docs/html` → `public/`, and declares
  `artifacts: paths: [public]`.
- No `.deps_cache`: the docs build has no FetchContent, so caching would add
  overhead for no benefit.

GitLab serves the site automatically once the `pages` job succeeds on the
default branch (see **Deploy → Pages** in the GitLab project).
