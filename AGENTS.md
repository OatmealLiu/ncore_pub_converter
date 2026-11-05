<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Repository Guidelines

## Project Structure & Module Organization

NCore provides multi-sensor data formats, sensor models, and public-dataset converters.

- `ncore/impl/`: implementations; public packages such as `ncore/data/v4/` re-export supported APIs.
- `tools/data_converter/<dataset>/`: converters, CLI entrypoints, README files, and integration tests. Follow `nuscenes/` or `kitti/` when adding a converter.
- `tools/ncore_vis/`: viewer; other `tools/` modules provide inspection and export commands.
- Tests sit beside implementation files as `*_test.py`; public API smoke tests use `test.py`. Fixtures include `ncore/impl/sensors/test_data/`.
- `docs/`: Sphinx documentation and static assets; `bazel/` and `deps/` contain build rules and dependency definitions.

## Build, Test, and Development Commands

Use Bazelisk with the version pinned in `.bazelversion`. See `CONTRIBUTING.md` for system dependencies and package credentials.

- `bazel build //...`: build all targets and run `ty` type checking.
- `bazel test //...`: run automatically selected tests, including GPU tests.
- `bazel test --config=no-gpu //...`: skip GPU-dependent tests.
- `bazel run //:format`: apply Ruff formatting, import sorting, lint fixes, and Buildifier.
- `bazel run //:format.check`: check formatting and lint violations.
- `bazel run //tools/data_converter/nuscenes:convert -- --help`: inspect converter options.
- `bazel run //docs:view_ncore`: build and serve documentation locally.

## Coding Style & Naming Conventions

Use four-space Python indentation, 120-character lines, `snake_case` functions/modules, and `PascalCase` classes. Follow `pyproject.toml` and neighboring code. Preserve each target's supported Python versions. Add new files and explicit dependencies to the appropriate `BUILD.bazel`. Include SPDX headers on new files.

## Testing Guidelines

Tests run through Bazel's `pytest_test` macro; name test functions `test_*`. Cover new and changed behavior. Run focused tests with `bazel test //ncore/impl/data/v4:pytest_components_3_11`.

Converter integration tests are tagged `manual` and excluded from `//...`. Invoke them explicitly with dataset paths:

```bash
bazel test //tools/data_converter/nuscenes:pytest_converter_3_11 --test_env=NUSCENES_DIR=/path/to/nuscenes
```

## Commit & Pull Request Guidelines

History follows Conventional Commits, including `feat(data): ...`, `perf(data): ...`, and `build: ...`. Validate with `bazel run //:cog -- check`. GPG-sign commits and maintain linear history through rebasing.

Keep PRs focused and draft until ready. Complete `.github/PULL_REQUEST_TEMPLATE.md`: explain the change and motivation, link relevant issues, add tests, and update documentation. Obtain review and passing CI before merging.

## Configuration Tips

Keep credentials in `~/.netrc` and local Bazel overrides in `.bazelrc.user`. Read `docs/data/conventions.rst` before changing coordinate frames, poses, or timestamps.
