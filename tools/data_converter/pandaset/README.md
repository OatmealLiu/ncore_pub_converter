<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PandaSet to NCore V4 Converter

Converts [PandaSet](https://pandaset.org) sequences to NCore V4 format. The converter reads the
PandaSet files (gzip-pickled pandas DataFrames and JSON) directly and does not depend on the
[pandaset-devkit](https://github.com/scaleapi/pandaset-devkit).

## Requirements

- PandaSet downloaded locally, organised as `{root}/{sequence}/{lidar,camera,annotations,meta}`
  (sequence folders `001` ... `158`, 103 in total)
- Python packages: `pandas`, `scipy` (both already NCore tool dependencies)

## Usage

```bash
bazel run //tools/data_converter/pandaset -- \
    --root-dir /path/to/pandaset \
    --output-dir /path/to/output \
    pandaset-v4 \
    --sequence-list $PWD/tools/data_converter/pandaset/valid_scenes.txt
```

### Convert a single sequence

```bash
bazel run //tools/data_converter/pandaset -- \
    --root-dir /path/to/pandaset \
    --output-dir /path/to/output \
    pandaset-v4 \
    --sequence-id 001
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Sequence folder(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one sequence id per line (`valid_scenes.txt` lists all 103) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--lidar-semseg/--no-lidar-semseg` | enabled | Store per-point lidar semantic classes (76 sequences have them) |
| `--drop-duplicate-cuboids/--keep-duplicate-cuboids` | drop | Drop the PandarGT-timed duplicate cuboid of objects annotated for both lidars |

Without `--sequence-id` / `--sequence-list`, every sequence folder that has ego poses and cuboid
annotations is converted. The output sequence id is the PandaSet folder name (e.g. `001`).

## Sensor Assumptions

- **Ego poses / rig**: `lidar/poses.json` is the *vehicle* pose (x right, y forward, z up, origin
  about 0.25 m above the road), not the Pandar64 pose as the devkit docstrings suggest. It is
  re-axed to the NCore rig frame (x forward, y left, z up) and sampled at the 10 Hz lidar frame
  timestamps. On sample sequences it de-skews the Pandar64 at least as well as camera-derived poses
  (elevation-ring sharpness) and, unlike them, is unaffected by PandaSet's camera timing defects.
- **Extrinsics**: the dataset download ships no static calibration, but the devkit does
  (`docs/static_extrinsic_calibration.yaml`, values reproduced in `utils.py`). Each entry maps
  Pandar64 points into a sensor frame; this direction was verified on the data (all six cameras then
  agree on the Pandar64 world pose to about 1-3 cm / 0.03 deg). Per sequence, the Pandar64 pose in the
  vehicle frame is anchored through the front camera (its world poses times its static
  calibration), which also absorbs a small per-sequence vehicle-heading bias (about +-0.3 deg). The
  PandarGT follows from its static calibration relative to the Pandar64. Camera extrinsics are
  estimated per camera from its own world poses so projections match PandaSet's camera poses.
- **Lidars**: `lidar_top` (Hesai Pandar64, 360 deg) and `lidar_front` (Hesai PandarGT) are stored
  separately (column `d`). PandaSet ships the points in world coordinates, motion-compensated per
  point (column `t`); each point is mapped back into its sensor frame at its own timestamp, so NCore
  stores raw per-point-time rays. Re-compensating the stored rays reproduces PandaSet's world points
  to well below 1 cm. No structured lidar model is stored (`model_element=None`). Intensity is
  `i / 255`. Where available, the per-point semantic class (`annotations/semseg`) is stored as frame
  generic data `semantic_class` (uint8, aligned with the stored rays) with the class names in the
  lidar component meta data (`semantic_classes`).
- **Cameras**: six 1920x1080 cameras. The images are already undistorted (the devkit projects with
  `K` only), so an ideal pinhole model is stored; the devkit's lens distortion coefficients are kept
  as provenance in the camera meta data (`pandaset_original_distortion_k1k2p1p2k3`). Global shutter is
  assumed. Some sequences repeat camera frames (a frame carries the same timestamp and image as the
  next one; all six cameras in `054`, the back camera in `052`, `058`, `062`, `139`); repeated frames
  are dropped.
- **Radar**: PandaSet has no radar.
- **Cuboids**: given per lidar frame in world coordinates (geometric centre, yaw only). PandaSet's
  `dimensions.x` is the width and `yaw = 0` faces +y, so NCore stores `dim = (dims.y, dims.x, dims.z)`
  and heading `yaw + pi/2`, relative to `world_global` at the lidar frame timestamp. `uuid` is the
  track id; the 27 PandaSet labels are kept, snake_cased (e.g. `pickup_truck`). Moving objects inside
  the overlap of the two lidars are annotated twice (`cuboids.sensor_id` 0 and 1); by default the
  PandarGT-timed one is dropped when its Pandar64-timed sibling exists in the same frame.

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the
PandaSet sequence world frame (local per sequence, approximately ENU). The raw GPS
(`meta/gps.json`: lat, long, height, xvel, yvel per lidar frame) is kept as poses generic data
(`gps_data`, `gps_timestamps_us`).

## Testing

```bash
bazel test //tools/data_converter/pandaset:pytest_utils_3_11
bazel test //tools/data_converter/pandaset:pytest_converter_3_11 \
    --test_env=PANDASET_DIR=/path/to/pandaset --test_env=PANDASET_SEQUENCE=001
```

The integration test checks, among others, that the stored rays re-compensate to PandaSet's world
points, that the camera extrinsics reproduce PandaSet's camera poses, and that near cars contain
lidar points.
