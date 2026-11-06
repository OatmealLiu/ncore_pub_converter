<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CADC to NCore V4 Converter

Converts the [CADC](http://cadcd.uwaterloo.ca/) (Canadian Adverse Driving Conditions) dataset to NCore V4
format. The production (v2) conversion converts the 3.3 Hz labelled release (`--frames labelled`,
`convert_args_ncorev2.txt`; user decision 2026-11-05, training and evaluation run at 3.3 Hz). The 10 Hz raw streams
inside each drive's label span (`--frames raw10hz`) remain an option that is not used for production and needs the
raw release. The converter reads the CADC files (PNG images, lidar `.bin`, NovAtel text records, calibration yaml and
`3d_ann.json`) directly and does not depend on the official devkit (vendored in `cadc_devkit/` for reference only).

## Requirements

- The labeled CADC release downloaded locally, organised as
  `{root}/{date}/{calib, {drive}/{3d_ann.json, labeled/{image_00..07, lidar_points, novatel}}}`
  (3 dates, 75 drives; `root` is the `cadcd/` folder created by the devkit's `download_cadcd.py`)
- (unused option) `--frames raw10hz` also needs the raw release next to it: `raw.zip` of every drive (devkit `download_cadcd.py`
  with `labeled = False`, about 500 GB) extracted to `{root}/{date}/{drive}/raw/{image_00..07, lidar_points_corrected,
  novatel_rtk, ...}` (folder name: `--raw-subdir`). Check it with `//tools/data_converter/cadc:inspect_raw`.
- Python packages: `pyyaml`, `numpy`, `pillow`, `torch` (already NCore dependencies); no `utm`, no OpenCV

## Usage

```bash
bazel run //tools/data_converter/cadc -- \
    --root-dir /path/to/cadcd \
    --output-dir /path/to/output \
    cadc-v4 \
    --sequence-list $PWD/tools/data_converter/cadc/valid_scenes.txt \
    $(cat tools/data_converter/cadc/convert_args_ncorev2.txt)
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
| `--frames` | labelled | `labelled`: the 3.3 Hz labelled release (production); `raw10hz` (unused option): the 10 Hz raw streams from the first to the last label instant |
| `--raw-subdir` | raw | Folder of the extracted `raw.zip` in a drive folder |
| `--raw-pose-source` | novatel_rtk | raw10hz poses: post-processed RTK records (100 Hz) or real-time INSPVAX (`novatel`, 20 Hz) |
| `--raw-lidar-source` | corrected | raw10hz sweeps: `lidar_points_corrected` (de-skewed by the converter) or `lidar_points` (stored as read) |
| `--raw-image-mode` | undistort | raw10hz images: undistorted into the labelled geometry (ideal pinhole with `K`) |
| `--png-compress-level` | 3 | PNG level of the undistorted raw images |
| `--max-label-frames` | None | Keep only the first N label instants (smoke tests; raw10hz keeps 3 (N - 1) + 1 frames) |
| `--rig-origin` | dataset | `dataset`: rig origin on the road (`rig_origin.json`); `source`: CADC `base_link` (old conversions) |
| `--rig-origin-offset-m X Y Z` | None | Explicit rig origin offset in `base_link` (overrides `rig_origin.json`) |
| `--vehicle-bbox` | none | Reserved; no vehicle box is written for CADC |

Without `--sequence-id` / `--sequence-list`, every drive with calibration, annotations, lidar and NovAtel data is
converted. One NCore sequence per drive; its id is `<date>_<drive>` (e.g. `2019_02_27_0033`).

## Sensor Assumptions

- **Frames**: the labeled release keeps every third 10 Hz lidar sweep (~3.3 Hz, 300 ms period), 50-100 frames per
  drive. Each frame has one lidar sweep, eight camera images and one NovAtel record, all sharing one timestamp
  (within 0.1-0.8 ms). `--frames raw10hz` converts every 10 Hz raw record from the first to the last label instant
  (3n - 2 frames for n labels); labelled frames are the raw records at equal timestamps (matched exactly, a miss
  raises). Every source frame is counted in the sensor's `frame_accounting` (window `label_window`: frames before
  the first and after the last label are `outside_window`), and frames record `cadc_frame_index` (source index) and
  `cadc_labelled_index` (-1 between labels). A sensor frame of a label instant is never dropped silently: a LiDAR
  window or camera timestamp that would be skipped while decoding (`non_monotonic_window`, `outside_interval`,
  `non_increasing_timestamp`) fails the drive (`LabelledFrameDropped`) instead of leaving its cuboids without data. The sequence meta records `cadc_frames`, `cadc_sources`,
  `cadc_label_period_us` and, in raw mode, `label_window` (policy `cadc_label_span`).
- **Rig**: CADC `base_link` (rear-axle centre, x forward, y left, z up; CADC paper Sec. IV), the vehicle frame of the
  calibration, moved straight down onto the road: the stored rig origin is `base_link + (0, 0, -h)` with the dataset
  constant `h` of `rig_origin.json` (measured with `//tools/data_converter:measure_rig_origin` over all 75 old
  conversions, `--group-key cadc_date`; one vehicle, one calibration): h = 0.32 m (median road z -0.322 m, IQR
  0.053 m; by date 2018_03_06 -0.310 m, 2018_03_07 -0.324 m, 2019_02_27 -0.324 m: within 0.014 m, so no date switch;
  the 2018 roads are bare, the 2019 roads snow-covered). The IQR misses the 0.04 m rule because of snow-road fit
  noise; the constant was accepted by the user on 2026-11-05.
- **Known validator FAILs**: `2019_02_27_0045` (road z +0.317 m after the constant) and `2019_02_27_0046` (+0.267 m)
  FAIL `rig_road_height` whatever constant is used: their road fits catch snowbanks (per-frame p10 -0.34 / -0.27 m
  matches the constant). `rig_origin.json` lists them under `known_validator_fails`; the converter writes the entry
  into their sequence meta (`known_validator_fails`), and the validator reports the check as `KNOWN_FAIL`, apart
  from real failures (exit code 0 if nothing else FAILs). It is recorded in the sequence meta `rig_origin`; extrinsics, the
  trajectory, `world -> world_global` and the `rig` cuboids are re-expressed in the moved frame, and every sensor and
  cuboid pose in `world_global` is unchanged. `T_BASELINK_LIDAR` is a pure translation: the lidar sits 1.037 m
  forward of and 1.927 m above base_link, so 1.927 + h above the stored rig origin.
- **Ego poses**: post-processed NovAtel INSPVAX records (lat, lon, MSL altitude + undulation, roll, pitch, azimuth).
  Positions are mapped through ECEF into a true-north local ENU frame anchored at the first fix; attitude follows the
  devkit (body x right, y forward, z up; yaw = -azimuth). The devkit itself mixes UTM grid coordinates with the
  true-north azimuth (~0.34 deg grid convergence at Waterloo), which this converter avoids.
  `base_link -> world = T_ENU_IMU @ inv(T_LIDAR_GPSIMU) @ inv(T_BASELINK_LIDAR)`, re-anchored at the first labelled
  record. The NovAtel records are kept as poses generic data (`novatel_data`, `novatel_timestamps_us`, field names
  in meta data). In raw mode the trajectory is the 100 Hz post-processed `novatel_rtk` stream (`novatel_rtk_data`),
  cut to the sequence interval, with the ENU origin at the record of the first labelled timestamp, so `world_global`
  is the same frame as in labelled mode; `pose_source_check` records the agreement with the labelled rows (> 0.10 m
  or 0.10 deg raises).
- **Lidar** (`lidar_top`, Velodyne VLP-32C): each file holds one sweep (1.00-1.09 revolutions) in firing order,
  clockwise, already motion-compensated to the frame timestamp (seam test: the start/end ground rings of a sweep
  jump by ~v x 0.1 s, as for a sweep compensated to one instant; the reference instant is the frame timestamp to
  within +-20 ms by lidar/camera edge alignment). Per-point times are derived from the clockwise azimuth progression
  with the scan passing the phase-lock angle (forward, lidar +x) at the frame timestamp and each sweep starting at the
  cut angle behind the car (CADC paper Sec. III-A.3; `per_point_time` "derived: ..."), and the points are
  de-skewed back to raw per-point-time rays. Re-compensating the stored rays reproduces the CADC points to < 1 mm.
  Intensity is already in [0, 1]. No structured lidar model is stored (`model_element=None`).
- **Cameras**: eight 1280x1024 PNG cameras (`camera_front` = `image_00` / `camera_F`, `camera_front_right` =
  `image_01` / `camera_FR`, `camera_right_front` = `image_02` / `camera_RF`, `camera_right_back` = `image_03` /
  `camera_RB`, `camera_back` = `image_04` / `camera_B`, `camera_left_back` = `image_05` / `camera_LB`,
  `camera_left_front` = `image_06` / `camera_LF`, `camera_front_left` = `image_07` / `camera_FL`). The labeled images
  are treated as undistorted, as the CADC paper states, and stored as an ideal pinhole from `K` (the small skew,
  <= 0.6 px, is dropped): the camera model `IdealPinhole(K)` was accepted by the user on 2026-11-05. The data do not
  confirm it: the LiDAR-edge check below finds no camera DISTORTED, but only 6 of 16 camera groups pass as
  UNDISTORTED, and the raw-identity check (CADC-V3) was not run because the raw release is not used. The plumb_bob coefficients are kept as provenance in the camera meta data
  (`cadc_plumb_bob_distortion`; 4 values for `image_04`/`image_06`). Global shutter. Calibration is read per date
  (only `CAM00` moved on 2019_02_27). The undistortion check `//tools/data_converter/cadc:check_undistortion
  lidar-edges` scans LiDAR depth edges in the image periphery against the calibration's distortion scaled by alpha
  (0 = undistorted, 1 = distorted) with a re-distorted positive control. No camera comes out DISTORTED: on the
  snowiest drive (2019_02_27_0070) all eight are UNDISTORTED (alpha -0.25 ... +0.15, control 0.70 ... 1.15); on the
  six low-snow drives of the spec (2018 and 2019 groups) every camera's alpha lies in -0.35 ... +0.40, 6 of 16
  camera-groups pass the strict UNDISTORTED ratio and 10 are INCONCLUSIVE (control alpha in 0.7 ... 1.3 for 15 of
  16). The decision and this evidence are kept in the camera meta `cadc_image_geometry`; `raw-identity` (labelled
  vs undistorted raw images) would be the definitive check but needs the raw release. In raw mode the raw (distorted RGB24) PNGs are undistorted by the converter with
  `Rectificator(OpenCV pinhole(K, D) -> ideal pinhole(K))` (bilinear) into exactly the labelled geometry and
  re-encoded as PNG (`cadc_image_source`, `cadc_png_compress_level`); `raw-identity` compares them with the labelled
  images.
- **Radar**: CADC has no radar.
- **Cuboids**: given per frame in the lidar frame (Scale AI format): `dimensions.x` is the width, `dimensions.y` the
  length along the heading, `yaw` about z, `position` the geometric centre (verified: point-in-box counts match the
  provided `points_count` exactly). Stored relative to `rig` at the frame timestamp with
  `dim = (dims.y, dims.x, dims.z)`. Track ids are `<sequence_id>_<uuid>` (some uuids recur in neighbouring
  drives). Labels are the 10 CADC classes, snake_cased (e.g. `garbage_containers_on_wheels`). 55% of CADC cuboids
  have `points_count == 0` (static objects annotated far beyond the lidar range or occluded); they are dropped by
  default (`--min-box-points 1`) and the number dropped is logged. In raw mode the labels stay at the 3.3 Hz label
  instants (no interpolation); label instants without a kept box are listed in `label_window.empty_label_instants_us`.
  `traffic_guidance_objects` is listed in the sequence meta `static_classes`.
- **Timestamps**: `timestamps.txt` holds local time strings (EST, UTC-5, on all three dates), parsed as if they were
  UTC (sequence meta `cadc_timestamps`); add 18000 s for true UTC.

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the local ENU frame
at the first NovAtel fix of the drive; its geodetic origin is recorded in the sequence meta data
(`world_global_origin_lat_lon_ellipsoidal_height`).

## Tools

```bash
# raw release inventory (streams, counts, rates, labelled <-> raw matches, RTK vs labelled poses); exit 1 on a failure
bazel run //tools/data_converter/cadc:inspect_raw -- --root-dir /path/to/cadcd \
    --sequence-list $PWD/tools/data_converter/cadc/valid_scenes.txt --json-out /tmp/cadc_raw_inventory.json
# undistortion check on converted sequences, and labelled vs undistorted raw images
bazel run //tools/data_converter/cadc:check_undistortion -- lidar-edges /path/to/converted/2019_02_27_0073 ... \
    --frames 50 --control --json-out /tmp/cadc_undistortion.json
bazel run //tools/data_converter/cadc:check_undistortion -- raw-identity --root-dir /path/to/cadcd \
    --sequence-id 2018_03_06_0001 --sequence-id 2019_02_27_0073 --sequence-id 2019_02_27_0033 --frames 10
```

## Testing

```bash
bazel test //tools/data_converter/cadc:pytest_utils_3_11 //tools/data_converter/cadc:pytest_check_undistortion_3_11
bazel test //tools/data_converter/cadc:pytest_converter_3_11 \
    --test_env=CADC_DIR=/path/to/cadcd --test_env=CADC_SEQUENCE=2019_02_27_0047 [--test_env=CADC_RAW=1]
```

The integration test checks among others that the stored rays re-compensate to the CADC points, that near cars
contain lidar points, that the cuboid filter and track-id prefixing hold, that camera extrinsics point where the
CADC calibration says, that the rig origin is on the road and `--rig-origin source` / `dataset` agree in
`world_global`, and, with `CADC_RAW=1`, that the 10 Hz conversion reproduces the labelled release at the label
instants (sweeps within 1 cm, images within 3 grey levels, the same cuboids). `CADC_MAX_LABEL_FRAMES` limits the
drive to its first label instants.
