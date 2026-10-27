<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ONCE to NCore V4 Converter

Converts [ONCE](https://once-for-auto-driving.github.io) (One millioN sCenEs) sequences to NCore V4
format. The converter reads the ONCE files (`<seq>.json`, raw float32 lidar sweeps and JPEG images)
directly and does not depend on the ONCE devkit.

## Requirements

- ONCE downloaded locally and extracted, organised as `{root}/data/{sequence}/{<seq>.json,lidar_roof,cam01,...,cam09}`
- No extra Python packages (numpy / scipy only)

## Usage

```bash
bazel run //tools/data_converter/once -- \
    --root-dir /path/to/once \
    --output-dir /path/to/output \
    once-v4 \
    --sequence-list $PWD/tools/data_converter/once/valid_scenes.txt
```

### Convert a single sequence

```bash
bazel run //tools/data_converter/once -- \
    --root-dir /path/to/once \
    --output-dir /path/to/output \
    once-v4 \
    --sequence-id 000027
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | labeled | Sequence(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one sequence id per line (`valid_scenes.txt` lists the 10 train + val sequences) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--frame-id-phase` | middle | Position of `frame_id` inside the 100 ms lidar sweep (`start`, `middle`, `end`) |
| `--camera-timing` | lidar-phase | Camera exposure time: lidar-phase-locked trigger, or all cameras at `frame_id` |

Without `--sequence-id` / `--sequence-list`, every labeled (train + val) sequence present under
`{root}/data` is converted; the test split has no 3D boxes. The output sequence id is the ONCE
sequence id (e.g. `000027`).

## Sensor Assumptions

- **Timing**: ONCE releases frames at 2 Hz (3D boxes at 1 Hz) named by `frame_id`, an epoch time in
  milliseconds shared by the lidar sweep, all seven images and the ego pose. There are no per-sensor
  timestamps.
- **Ego poses / rig**: one lidar -> world pose per frame (`[qx, qy, qz, qw, tx, ty, tz]`) at
  `frame_id`. The lidar frame is x left, y backward, z up; the NCore rig is the same frame re-axed
  to x forward, y left, z up (`lidar_top -> rig` is a pure rotation). The world frame is
  sequence-local and odometry-like (not georeferenced, not gravity aligned; z drifts over long
  sequences). Long time gaps (up to 18.5 s, dropped frames) are not split: no sensor data lies inside
  them, and the pose is interpolated across them.
- **Lidar** (`lidar_top`, 40 beams, Pandar40P beam pattern): the sweep is raw (not motion compensated)
  and stored in firing order: 1800 blocks of 0.2 deg, clockwise seen from above, starting directly
  behind the vehicle (azimuth +90.94 deg in every frame). Per-point time = sweep start + firing block x
  55.56 us; the block comes from the point azimuth, smoothed over about one block of points to cancel
  the +-4.17 deg per-laser azimuth offsets. `frame_id` is the **middle** of the sweep (the beam facing
  forward): in turns, consecutive world clouds are most consistent with this choice in all six
  sequences tested (start / middle / end median nearest-neighbour distance, e.g. 0.094 / 0.078 / 0.100 m
  in `000092`). No structured lidar model is stored (`model_element=None`).
- **Intensity**: ONCE stores a calibrated reflectivity (percent; 132 / 196 / 242 for retro-reflectors)
  quantized from the sensor's 8-bit code through a fixed lookup table of 255 values, identical in all
  20 released sequences. NCore intensity = index in that table / 254, i.e. the native code mapped
  linearly to [0, 1] (lossless). The table is stored in the lidar component meta data
  (`intensity_lut`).
- **Cameras**: seven 1920x1020 raw (distorted) cameras stored with
  `OpenCVPinholeCameraModelParameters` (`k1, k2, p1, p2, k3`). Three cameras carry a small intrinsic
  skew (up to 0.69 px) that the model cannot represent; it is dropped and the original `K` is kept in
  the camera meta data. The cameras are triggered as the lidar beam passes their optical axis (measured
  in the raw-data analysis), so each camera's exposure time is the sweep start plus its trigger phase
  (front cameras at `frame_id`, the back camera at the sweep start, i.e. `frame_id - 50 ms`). Global
  shutter is assumed. Note: the calibrated distortion polynomial of the wide ONCE cameras (strong
  barrel, `k1` about -0.31) is one-to-one only up to about 880-930 px from the principal point; beyond
  that it folds back, so the outermost image columns (and the corners) have no valid projection under
  the ONCE calibration. NCore's OpenCV pinhole model marks exactly those projections as invalid.
- **Radar**: ONCE has no radar.
- **Cuboids**: `boxes_3d = [cx, cy, cz, l, w, h, yaw]` in the lidar frame (geometric centre, yaw only).
  The boxes were annotated on the raw sweep: more lidar points fall inside them for the raw sweep than
  for the sweep compensated to its start, middle or end (82k vs 68k / 76k / 70k points over 8 fast
  frames). Each box is therefore stored in the `rig` frame at the time the beam passed its centre
  (heading `yaw + pi/2` in the rig frame). ONCE has **no track ids**: every observation gets a unique
  id `<frame_id>_<index>`, so cuboids cannot be used for tracking. Classes: `car`, `truck`, `bus`,
  `pedestrian`, `cyclist`.

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the
sequence-local ONCE world frame.

## Testing

```bash
bazel test //tools/data_converter/once:pytest_utils_3_11
bazel test //tools/data_converter/once:pytest_converter_3_11 \
    --test_env=ONCE_DIR=/path/to/once --test_env=ONCE_SEQUENCE=000027
```

The integration test checks, among others, that the stored rays reproduce the raw sweep with
lookup-table-coded intensity, that the per-point times follow the firing order over one revolution,
that the camera extrinsics and distortion match the ONCE calibration, and that near boxes contain
lidar points.
