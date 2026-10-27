<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Lyft Level 5 Perception to NCore V4 Converter

Converts scenes of the [Lyft Level 5](https://level-5.global/data/) perception dataset in its Kaggle
release ("3D Object Detection for Autonomous Vehicles") to NCore V4 format. The converter reads the
nuScenes-schema JSON tables and sensor files directly; the `lyft_dataset_sdk` devkit (kept for reference
in `nuscenes-devkit-for-lyft/`) is not required.

## Requirements

- The Kaggle layout under one root: `train_data/` (JSON tables), `train_images/`, `train_lidar/`
  (and `test_*` for the unannotated test split). The devkit layout (`images/`, `lidar/`) also works.
- Python packages: `pillow`, `scipy` (both already NCore dependencies)

## Usage

```bash
bazel run //tools/data_converter/lyft -- \
    --root-dir /path/to/lyft \
    --output-dir /path/to/output \
    lyft-v4 \
    --sequence-list $PWD/tools/data_converter/lyft/valid_scenes.txt
```

### Convert a single scene

```bash
bazel run //tools/data_converter/lyft -- \
    --root-dir /path/to/lyft \
    --output-dir /path/to/output \
    lyft-v4 \
    --sequence-id host-a101-lidar0-1241893239199111666-1241893264098084346
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--split` | train | Kaggle split prefix (`<split>_data`, `<split>_images`, `<split>_lidar`); only `train` has boxes |
| `--sequence-id` | all | Scene name(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one scene name per line (`valid_scenes.txt` lists the 180 train scenes) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--camera-time-correction/--no-camera-time-correction` | enabled | Apply the measured per-vehicle camera time offset (a101/a102: -40 ms, others 0; see below) |

The output sequence id is the Lyft scene name. The JSON tables of a split are loaded once per process
(about 10 s, several GB of RAM for `train_data`).

## Sensor Assumptions

- **Ego poses**: every `sample_data` row references its own `ego_pose`, which holds the ego pose at the
  `sample_data` timestamp (the `ego_pose.timestamp` field is the keyframe/lidar timestamp for camera
  rows and must not be used). The trajectory uses the rows of a scene (lidars and cameras, about 35
  poses per second), with the float microsecond timestamps rounded to integers, thinned to poses at
  least 2 ms apart (lidar poses first): rows of different sensors 0.01–1 ms apart carry ego poses that
  can differ by localization jitter (more than 5 cm for 9 pairs over the 180 train scenes, worst 31 cm),
  which would read as hundreds of m/s. Where one pose of such a pair is clearly off the smooth
  trajectory it is the camera's, and boxes are annotated in the lidar frame, so lidar poses are kept.
- **Lidars**: `lidar_top`, plus `lidar_front_left` / `lidar_front_right` on hosts a101 / a102 (mounted
  upside-down; their extrinsics account for it). Each file holds exactly one revolution, stored beam by
  beam; keyframes are 5 Hz, so every other revolution is missing. The points are **motion-compensated to
  the sweep timestamp**:
  - at the revolution seam of `lidar_top`, the first and last points of each beam (same azimuth, one
    revolution apart) agree to 0.08 m median, where raw data would differ by the ego motion (0.55 m
    median predicted);
  - points fall into the annotated boxes most often when the sweep timestamp is used as the reference
    time (other reference times score up to 19 % lower), and every raw-timing hypothesis scores 1-25 %
    lower, for all three lidars.

  Each point is therefore decompensated to its own time, derived from its position in the revolution
  (beam-major order, spin direction from the data) over the window `[ts - 100 ms, ts]`. The world
  geometry round-trips exactly (re-compensating the stored rays reproduces the source points). Points
  within a few degrees of the revolution seam may be assigned the opposite end of the window (the first
  valid return of each beam varies), which only shifts their raw-ray origin. Returns closer than 1 m are
  dropped. The source intensity is a constant 100 and the ring column a constant 1: intensity is stored
  as 100 / 255 with `intensity_valid: false` in the lidar meta data, and no structured lidar model is
  stored (`model_element=None`).
- **Cameras**: seven cameras (`camera_front`, `camera_front_zoomed`, `camera_front_left/right`,
  `camera_back`, `camera_back_left/right`), already rectified (no distortion is given), stored as ideal
  pinholes with global shutter; the resolution is read from the image. Repeated `CAM_BACK` frames (same
  timestamp) are dropped.
  - **Camera timestamp correction (per vehicle)**: lidar depth discontinuities (compensated to the sweep
    timestamp, which the annotations agree with) are projected into each image with the camera pose taken
    at the camera timestamp plus an offset swept over -80..+40 ms; the offset with the sharpest alignment to
    image edges is the camera's time offset. Surveyed over 82 train scenes (all 32 scenes of a101 / a102 and
    1-8 moving scenes of each of the other 10 vehicles, 10 moving keyframes x 7 cameras per scene):

    | vehicles | scenes | best offset (median, IQR over scene x camera) | significant vs 0 ms |
    |---|---|---|---|
    | a101 | 20 (2019-05-01..28) | -40.4 ms [-44.5, -38.0] | 79 % of scene x camera |
    | a102 | 12 (2019-05-09..24) | -40.3 ms [-42.8, -35.6] | 86 % |
    | a004 a005 a006 a007 a008 a009 a011 a012 a015 a017 | 50 (2019-01..03) | +0.7..+3.0 ms | 0-2 % |

    The a101 / a102 offset is the same in every scene (scene medians -39..-42 ms), constant within a scene
    (first vs second half within 4 ms) and over the recording dates, and seen on all cameras (side cameras
    -39..-46 ms; the front / back cameras, for which a time shift barely moves image points, -33..-44 ms, and
    the narrow `camera_front_zoomed` -18 / -33 ms).
    The other vehicles are well constrained at 0 ms (a 20 ms shift worsens the side-camera alignment by
    0.4-0.8 px). The camera frame timestamps of a101 / a102 are therefore shifted by -40 ms, the others not
    (table `CAMERA_TIME_CORRECTION_US` in `utils.py`; unmeasured vehicles such as the test-only a010 / a014
    get no correction). The original timestamp (`lyft_timestamp_us`) and the applied correction
    (`lyft_camera_time_correction_us`) are kept in the frame meta data, the correction also in the camera
    meta data. The lidar and the annotations are consistent with the trajectory as given and are not
    shifted. `--no-camera-time-correction` disables the correction.
- **Radar**: the Kaggle release has no radar.
- **Cuboids**: keyframe annotations in the global frame (geometric centre, `size = [w, l, h]`, yaw-only
  rotation), stored relative to `world_global` at the keyframe (lidar) timestamp with the instance token as
  track id and the 9 Lyft categories as class ids.

## Coordinate frames

The first ego pose is stored as the static `world -> world_global` pose, so `world_global` is the Lyft
global (map) frame.

## Testing

```bash
bazel test //tools/data_converter/lyft:pytest_utils_3_11
bazel test //tools/data_converter/lyft:pytest_converter_3_11 \
    --test_env=LYFT_DIR=/path/to/lyft --test_env=LYFT_SCENE=host-a101-lidar0-1241893239199111666-1241893264098084346
```

The integration test checks that the trajectory reproduces every `sample_data` ego pose, that camera
extrinsics reproduce the Lyft camera poses, that the stored rays re-compensate to the source points, and
that near cars contain lidar points.
