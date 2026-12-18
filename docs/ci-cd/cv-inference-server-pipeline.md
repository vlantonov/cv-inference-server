# cv-inference-server — CI/CD pipeline notes

How the Doxygen HTML documentation is built and published to **both** GitHub
Pages and GitLab Pages. The project is CPU-only and free-tier safe: the entire
docs toolchain is plain apt packages, and no source / CMake / Doxygen config is
changed to publish.

> Scope: this document covers the *docs publishing* jobs plus the **MNIST demo
> smoke check and packaging** notes below. The build-test, sanitizer, and
> release pipelines are documented inline in their own files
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
