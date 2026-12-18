# Pull Request

## What and why

<!-- What does this change do, and why is it needed? The diff shows the how. -->

## Linked issues

<!-- Use a closing keyword. Delete this section if there is no issue. -->
Closes #

## Type of change

<!-- Tick one. For a breaking change, describe the migration path under "Notes for reviewers". -->
- [ ] Bug fix (patch)
- [ ] New feature (minor)
- [ ] Breaking change (major)
- [ ] Refactor, no behavior change
- [ ] Documentation only
- [ ] Build, CI, or tooling

## How it was tested

<!-- Commands you ran and what you saw. Include new or updated GoogleTest cases. -->
```text
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Checklist

- [ ] CPU build and `ctest --test-dir build --output-on-failure` pass locally
- [ ] GoogleTest cases added or updated for the change
- [ ] ASan/TSan clean if touching concurrency (batcher, scheduler, worker pool)
- [ ] Docs updated where behavior or API changed (`README.md` / `docs/`)
- [ ] `CHANGELOG.md` updated under `[Unreleased]` with the SemVer impact noted

## Notes for reviewers

<!-- Optional: risky areas, tradeoffs, suggested review order, follow-up work. -->
