# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

NVIDIA NCore: a multi-sensor (camera / lidar / radar) data platform for AV and robotics data. It defines the component-based **V4** data format, GPU-accelerated camera and lidar sensor models, and converters that turn public datasets into V4 stores. It ships to PyPI as `nvidia-ncore`, but that wheel contains only the `ncore` package. Converters and tools under `tools/` run only from a checkout, through Bazel.

## Build, test, lint

Everything goes through Bazel (use `bazelisk`; the version is pinned in `.bazelversion`). The first build fetches test data and docs archives from `maven.pkg.github.com`, so `~/.netrc` needs a GitHub PAT with `read:packages` (see `CONTRIBUTING.md`). Without it, the build fails with an error that looks unrelated.

```bash
bazel build //...                 # also runs the `ty` type checker as an aspect; violations fail the build
bazel test //...                  # GPU tests included
bazel test --config=no-gpu //...  # sets NCORE_NO_GPU_TESTS=1 to skip CUDA tests
bazel run //:format               # ruff format + isort + ruff check --fix, buildifier
bazel run //:format.check         # what CI runs
bazel run //:cog -- check         # validate conventional commit messages (CI enforces this)
bazel run //docs:view_ncore       # build and serve the Sphinx docs
```

**Single test:** the `pytest_test` macro (`bazel/pytest/defs.bzl`) creates one `py_test` per Python version, with the version appended to the target name. Run one version, and filter with `--test_arg`:

```bash
bazel test //ncore/impl/data/v4:pytest_components_3_11
bazel test //ncore/impl/data/v4:pytest_components_3_11 --test_arg=-k --test_arg=test_name
```

The default versions are 3.8, 3.11, 3.12 and 3.13, so new code must stay **Python 3.8 compatible** unless the target restricts `python_versions`.

The converter integration tests (`tools/data_converter/<dataset>:pytest_converter_*`) are tagged `manual`, so `//...` skips them. They need the raw dataset through an environment variable (`NUSCENES_DIR`, `KITTI_RAW_DIR`, `AV2_DIR`, …). Pass it with `--test_env=NUSCENES_DIR=/path`.

### Dependencies

- `MODULE.bazel.lock` is committed and `.bazelrc` sets `--lockfile_mode=error`. After you change `MODULE.bazel` or `deps/pip/requirements_*.txt`, run `bazel build //... --lockfile_mode=update --nobuild` and commit the updated lock file.
- Pip deps are declared in `deps/pip/requirements_*.in` and locked per Python version. Regenerate all lock files with `bazel run //deps/pip:update_all_requirements`. In BUILD files, refer to pip packages as `requirement("name")` from `@ncore_pip_deps`.
- Every new Python file needs a matching `py_library` / `py_binary` / `pytest_test` entry with explicit deps in the package's `BUILD.bazel`. Bazel does not discover imports.
- Local Bazel overrides go in `.bazelrc.user` (gitignored).

## Architecture

### Public API vs. implementation

- All real code lives in `ncore/impl/{common,data,data/v4,sensors,data_converter}`.
- The public packages `ncore.data`, `ncore.data.v4`, `ncore.sensors` and `ncore.data_converter` are thin `__init__.py` re-exports of selected `impl` symbols. Each has an import-smoke `test.py`.
- To make something public, add it to the re-export list in the `__init__.py` **and** to that package's BUILD deps. `//ncore:pylib` aggregates these packages into the wheel.

### Data layer (`ncore/impl/data`)

- **`stores.py`**: storage backends. `IndexedTarZarrStore` writes `.itar` files (an indexed tar of zarr data that supports range reads, including from remote `UPath`s). `ZarrStoreAdapter` wraps plain zarr directory stores.
- **`backend_zarr2.py` / `backend_zarr3.py`**: support for both on-disk zarr formats. Converters choose one with `--zarr-format`.
- **`types.py`**: format-independent types such as camera and lidar model parameters, `BBox3`, `FrameTimepoint` and `CuboidTrackObservation`.
- **`compat.py`**: reader protocols (`SequenceLoaderProtocol`, `CameraSensorProtocol`, …) that consumers code against.

### V4 format (`ncore/impl/data/v4/components.py`)

- A sequence is a set of **component groups**. `SequenceComponentGroupsWriter` and `SequenceComponentGroupsReader` manage them, and `SequenceMeta` describes the sequence.
- Each component type defines nested Writer and Reader classes. Examples are `PosesComponent`, `IntrinsicsComponent`, `MasksComponent`, `CameraSensorComponent`, `LidarSensorComponent`, `RadarSensorComponent`, `CuboidsComponent`, `PointCloudsComponent` and `CameraLabelsComponent`.
- Writers are created with `store_writer.register_component_writer(...)`.
- `v4/compat.py` contains `SequenceLoaderV4`, which adapts a V4 store to the protocols in `compat.py`.
- Coordinate frames, pose and timestamp conventions, and the sensor model definitions are documented in `docs/data/conventions.rst`, `formats.rst` and `sensor_models.rst`. Read these before writing converter or sensor code.

### Sensors (`ncore/impl/sensors`)

`camera.py`, `lidar.py`, `rectification.py`: torch-based camera and lidar intrinsic models that run on CPU and GPU, including rolling shutter. Tests run on both devices unless `NCORE_NO_GPU_TESTS` is set.

### Converters (`tools/data_converter/<dataset>/`)

All converters follow the same layout, so copy the closest existing one (for example `nuscenes/` or `kitti/`):

- **`converter.py`**:
  - A `*Config` dataclass that extends `FileBasedDataConverterConfig`.
  - A converter class that extends `FileBasedDataConverter` (both in `ncore/impl/data_converter/base.py`) and implements `get_sequence_ids`, `from_config` and `convert_sequence`.
  - A click subcommand, `@cli.command(name="<dataset>-v4")`, registered on the shared group in `tools/data_converter/cli.py`. That group holds the common options: `--root-dir`, `--output-dir`, `--zarr-format`, and the camera / lidar / radar selection flags.
- **`main.py`**: imports the subcommand, which registers it, then calls `cli()`.
- **`BUILD.bazel`**: `pylib_utils`, `pylib`, a `py_binary` named `convert`, an alias named after the dataset, and a manual `pytest_converter`.
- **`README.md`** and **`NOTICE`**, plus a page under `docs/conversions/<dataset>/`.

Run a converter with `bazel run //tools/data_converter/nuscenes:convert -- --root-dir … --output-dir … nuscenes-v4 …`. Global options come **before** the subcommand.

`tools/data_converter/structured_lidar_model.py` derives structured spinning-lidar models from motion-compensated point clouds, for datasets without per-point timestamps (used by nuScenes). Its README documents its accuracy tradeoffs.

`skills/ncore-data-conversion/` is an agent skill covering converter choice, adapting a converter, and the V4 invariants (`references/v4-invariants.md`). It is a good checklist when you write or review a converter.

### Other tools

- `tools/ncore_vis`: viser-based viewer for V4 stores.
- `tools/ncore_export_*`, `ncore_project_pc_to_img` and `ncore_sequence_meta`: inspection and export binaries in `tools/BUILD.bazel`.
- `tools/release`: release notes tooling.

## Conventions

- Every source file starts with the SPDX header:

  ```text
  # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  # SPDX-License-Identifier: Apache-2.0
  ```

  Most files also carry the full Apache boilerplate. Copy the header from a neighbouring file.
- Python line length is 120 (ruff).
- Commit messages follow Conventional Commits (`feat(data): …`, `fix: …`, `build: …`), and cocogitto checks them. History is linear and PRs are merged by rebase only, so do not create merge commits.
- The version lives in `.bazelrc` (`build --embed_label=…`). Only the `cog bump` release commit (`chore(version): vX.Y.Z`) changes it. Do not edit it by hand.
