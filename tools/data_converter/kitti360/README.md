<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KITTI-360 to NCore V4 Converter

Converts [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) sequences to NCore V4 format. The
converter reads the KITTI-360 files directly and does not depend on the
[kitti360Scripts](https://github.com/autonomousvision/kitti360Scripts) devkit. (The in-tree
`tools/data_converter/kitti` converter targets KITTI *Raw*, whose layout differs.)

## Requirements

- KITTI-360 downloaded locally (the folder containing `calibration/`, `data_2d_raw/`, `data_3d_raw/`,
  `data_poses/` and `data_3d_bboxes/`)
- Python packages: `numpy`, `scipy` (already NCore dependencies)

## Usage

```bash
bazel run //tools/data_converter/kitti360 -- \
    --root-dir /path/to/KITTI-360 \
    --output-dir /path/to/output \
    kitti360-v4 \
    --sequence-list $PWD/tools/data_converter/kitti360/valid_scenes.txt
```

### Convert the first frames of a single sequence

```bash
bazel run //tools/data_converter/kitti360 -- \
    --root-dir /path/to/KITTI-360 \
    --output-dir /path/to/output \
    kitti360-v4 \
    --sequence-id 2013_05_28_drive_0003_sync --max-frames 300
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Sequence(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one sequence id per line (`valid_scenes.txt` lists the 9 sequences with boxes and poses) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--max-frames` | None | Convert at most this many frames, starting at the first posed frame |
| `--bbox-set` | train | `data_3d_bboxes` subset (`train_full` only adds non-detection classes) |
| `--static-box-radius-m` | 80 | Emit a static box for a frame only within this distance of the ego |
| `--oxts/--no-oxts` | enabled | Keep the raw OXTS rows as poses generic data |
| `--fisheye/--no-fisheye` | enabled | Convert the fisheyes `image_02` / `image_03` (fitted OpenCV fisheye model) |

Without `--sequence-id` / `--sequence-list`, every sequence with raw 2D / 3D data, poses and
`data_3d_bboxes/train/<seq>.xml` is converted (the 9 training sequences; the test sequences `0008` /
`0018` have neither boxes nor Velodyne data). The output sequence id is the KITTI-360 sequence name.
Sequences are long (1,031-14,056 frames at 10 Hz); a full sequence is converted into one NCore
sequence.

## Sensor Assumptions

- **Ego poses / rig**: `data_poses/<seq>/poses.txt` gives the GPS/IMU pose (x forward, y right,
  z down) in the KITTI-360 world for a subset of frames (frames without a refined pose are
  interpolated; frames outside the posed range are not converted). Pose times are the frames'
  Velodyne timestamps. The pose is re-axed to the NCore rig (x forward, y left, z up). Pose rows whose
  down axis is tilted by more than 30 deg are dropped (this removes the corrupt first row of
  `2013_05_28_drive_0004_sync`, about 73 deg off its successor). The raw OXTS rows of the converted
  frames are kept as poses generic data (`oxts_data`, `oxts_timestamps_us`, `oxts_frame_indices`).
- **Cameras**: the rectified perspective stereo pair `image_00` / `image_01` (`data_rect`, PNG,
  1408x376) as ideal pinhole cameras from `perspective.txt` (`P_rect_0x`). `calib_cam_to_pose.txt`
  refers to the *unrectified* cameras, so the rectified extrinsic is `calib_cam_to_pose @ inv(R_rect_0x)`.
  The resulting camera poses reproduce KITTI-360's own `cam0_to_world.txt` to below 1 mm. Global shutter,
  frame time from each camera's `timestamps.txt`.
- **Fisheyes** (converted by default, `--no-fisheye` to skip): `image_02` / `image_03` (`data_rgb`, 1400x1400) use the MEI
  unified model with mirror parameter xi > 2 (field of view above 180 deg). NCore has no MEI model, so
  an OpenCV fisheye (Kannala-Brandt) model is fitted to the radial MEI projection, as the official
  kitti360Scripts projection does it (radial terms only; the small tangential `p1`/`p2` are ignored there
  too), up to the image corners (113-117 deg off-axis). The fit deviates from the MEI projection by at
  most about 0.4 px; the MEI parameters and the residual are kept in the camera meta data.
- **Lidar**: the Velodyne HDL-64E (`lidar_top`), raw (not motion-compensated). The extrinsic is
  `calib_cam_to_pose(image_00) @ inv(calib_cam_to_velo)`. The Velodyne timestamp is the camera trigger
  time (within 1 ms of the camera timestamps), i.e. when the scanner faces forward, half-way through a
  clockwise revolution starting at the rear (as in KITTI Raw). Per-point times follow from the azimuth;
  each frame spans `[t - 50 ms, t + 50 ms]`. This timing was checked against alternatives (sweep
  start / end, counter-clockwise, already compensated) by the point-to-plane agreement of consecutive
  moving frames. No structured lidar model is stored (`model_element=None`); intensity is the KITTI
  reflectance, already in [0, 1]. The SICK push-broom lidar is not converted.
- **Radar**: KITTI-360 has no radar.
- **Cuboids**: `data_3d_bboxes/train/<seq>.xml` holds world-frame transforms of a unit cube. A polar
  decomposition splits them into rotation and extents (local x is the heading: it follows the motion of
  moving cars). A few boxes have a mirrored transform; flipping the box-local y axis restores a proper
  rotation without changing the box. Boxes are stored relative to `world_global` with full rotation.
  Dynamic objects carry one box per frame (at that frame's Velodyne timestamp); static objects carry
  one box for the whole sequence and are emitted for every converted frame inside their
  `[start_frame, end_frame]` window and within `--static-box-radius-m` of the ego. The track id is
  `label_id * 1000 + instance_id` (kitti360Scripts' global id). Only the 19 box-detection classes are
  kept (`car`, `truck`, `bus`, `person`, `rider`, `bicycle`, `pole`, `traffic_sign`, `lamp`, ...).

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the
KITTI-360 world frame.

## Testing

```bash
bazel test //tools/data_converter/kitti360:pytest_utils_3_11
bazel test //tools/data_converter/kitti360:pytest_converter_3_11 \
    --test_env=KITTI360_DIR=/path/to/KITTI-360 \
    --test_env=KITTI360_SEQUENCE=2013_05_28_drive_0003_sync --test_env=KITTI360_MAX_FRAMES=300
```

The integration test checks, among others, that the camera poses reproduce `cam0_to_world.txt`, the
stereo baseline, and that near dynamic and static boxes contain lidar points.
