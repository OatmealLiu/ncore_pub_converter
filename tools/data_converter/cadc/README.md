<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CADC to NCore V4 Converter

Converts the labeled [CADC](http://cadcd.uwaterloo.ca/) (Canadian Adverse Driving Conditions) dataset to NCore V4
format. The converter reads the CADC files (PNG images, lidar `.bin`, NovAtel text records, calibration yaml and
`3d_ann.json`) directly and does not depend on the official devkit (vendored in `cadc_devkit/` for reference only).

## Requirements

- The labeled CADC release downloaded locally, organised as
  `{root}/{date}/{calib, {drive}/{3d_ann.json, labeled/{image_00..07, lidar_points, novatel}}}`
  (3 dates, 75 drives; `root` is the `cadcd/` folder created by the devkit's `download_cadcd.py`)
- Python packages: `pyyaml`, `numpy` (already NCore dependencies); no `utm`

## Usage

```bash
bazel run //tools/data_converter/cadc -- \
    --root-dir /path/to/cadcd \
    --output-dir /path/to/output \
    cadc-v4 \
    --sequence-list $PWD/tools/data_converter/cadc/valid_scenes.txt
```

### Convert a single drive

```bash
bazel run //tools/data_converter/cadc -- \
    --root-dir /path/to/cadcd \
    --output-dir /path/to/output \
    cadc-v4 \
    --sequence-id 2019_02_27_0033
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Drive(s) to convert as `<date>_<drive>` (repeatable) |
| `--sequence-list` | None | Text file with one sequence id per line (`valid_scenes.txt` lists all 75 drives) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--min-box-points` | 1 | Drop cuboids whose dataset-provided `points_count` is below this value (`0` keeps all) |

Without `--sequence-id` / `--sequence-list`, every drive with calibration, annotations, lidar and NovAtel data is
converted. One NCore sequence per drive; its id is `<date>_<drive>` (e.g. `2019_02_27_0033`).

## Sensor Assumptions

- **Frames**: the labeled release keeps every third 10 Hz lidar sweep (~3.3 Hz, 300 ms period), 50-100 frames per
  drive. Each frame has one lidar sweep, eight camera images and one NovAtel record, all sharing one timestamp
  (within 0.1-0.8 ms).
- **Rig**: CADC `base_link` (x forward, y left, z up), the vehicle frame of the calibration. `T_BASELINK_LIDAR`
  is a pure translation: the lidar sits 1.037 m forward of and 1.927 m above base_link.
- **Ego poses**: post-processed NovAtel INSPVAX records (lat, lon, MSL altitude + undulation, roll, pitch, azimuth).
  Positions are mapped through ECEF into a true-north local ENU frame anchored at the first fix; attitude follows the
  devkit (body x right, y forward, z up; yaw = -azimuth). The devkit itself mixes UTM grid coordinates with the
  true-north azimuth (~0.34 deg grid convergence at Waterloo), which this converter avoids.
  `rig -> world = T_ENU_IMU @ inv(T_LIDAR_GPSIMU) @ inv(T_BASELINK_LIDAR)`, re-anchored at the first frame. The raw
  NovAtel records are kept as poses generic data (`novatel_data`, `novatel_timestamps_us`, field names in meta data).
- **Lidar** (`lidar_top`, Velodyne VLP-32C): each file holds one sweep (1.00-1.09 revolutions) in firing order,
  clockwise, already motion-compensated to the frame timestamp (seam test: the start/end ground rings of a sweep
  jump by ~v x 0.1 s, as for a sweep compensated to one instant; the reference instant is the frame timestamp to
  within +-20 ms by lidar/camera edge alignment). Per-point times are derived from the clockwise azimuth progression
  with the scan facing forward at the frame timestamp (each sweep starts behind the car), and the points are
  de-skewed back to raw per-point-time rays. Re-compensating the stored rays reproduces the CADC points to < 1 mm.
  Intensity is already in [0, 1]. No structured lidar model is stored (`model_element=None`).
- **Cameras**: eight 1280x1024 PNG cameras (`camera_front` = `image_00` / `camera_F`, `camera_front_right` =
  `image_01` / `camera_FR`, `camera_right_front` = `image_02` / `camera_RF`, `camera_right_back` = `image_03` /
  `camera_RB`, `camera_back` = `image_04` / `camera_B`, `camera_left_back` = `image_05` / `camera_LB`,
  `camera_left_front` = `image_06` / `camera_LF`, `camera_front_left` = `image_07` / `camera_FL`). The labeled images
  are already undistorted (long edges are straighter in raw pixels than after re-applying the calibration's
  undistortion, and lidar overlays fit a plain pinhole better), so an ideal pinhole from `K` is stored (the small
  skew, <= 0.6 px, is dropped). The plumb_bob coefficients are kept as provenance in the camera meta data
  (`cadc_plumb_bob_distortion`; 4 values for `image_04`/`image_06`). Global shutter. Calibration is read per date
  (only `CAM00` moved on 2019_02_27).
- **Radar**: CADC has no radar.
- **Cuboids**: given per frame in the lidar frame (Scale AI format): `dimensions.x` is the width, `dimensions.y` the
  length along the heading, `yaw` about z, `position` the geometric centre (verified: point-in-box counts match the
  provided `points_count` exactly). Stored relative to `rig` at the frame timestamp with
  `dim = (dims.y, dims.x, dims.z)`. Track ids are `<sequence_id>_<uuid>` (some uuids recur in neighbouring
  drives). Labels are the 10 CADC classes, snake_cased (e.g. `garbage_containers_on_wheels`). 55% of CADC cuboids
  have `points_count == 0` (static objects annotated far beyond the lidar range or occluded); they are dropped by
  default (`--min-box-points 1`) and the number dropped is logged.

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the local ENU frame
at the first NovAtel fix of the drive; its geodetic origin is recorded in the sequence meta data
(`world_global_origin_lat_lon_ellipsoidal_height`).

## Testing

```bash
bazel test //tools/data_converter/cadc:pytest_utils_3_11
bazel test //tools/data_converter/cadc:pytest_converter_3_11 \
    --test_env=CADC_DIR=/path/to/cadcd --test_env=CADC_SEQUENCE=2019_02_27_0047
```

The integration test checks among others that the stored rays re-compensate to the CADC points, that near cars
contain lidar points, that the cuboid filter and track-id prefixing hold, and that camera extrinsics point where the
CADC calibration says.
