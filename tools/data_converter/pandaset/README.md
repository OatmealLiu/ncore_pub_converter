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
- Python packages: `pandas`, `pillow`, `scipy` (all already NCore tool dependencies)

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
| `--camera-repeats` | auto | `auto`: one stored frame per distinct image, stale timestamps recovered from the trigger model; `legacy`: the old strictly-increasing timestamp rule |
| `--camera-image-compare` | md5 | How `auto` decides that two frames hold one image: equal JPEG bytes (`md5`) or near-equal pixels (`pixels`) |
| `--camera-sync-tolerance-us` | 2000 | Camera timestamps this close to the trigger grid count as on the grid |
| `--cuboid-time` | capture | Cuboid stamps: the median capture time of the box's own lidar returns, or the lidar frame time (`lidar-frame`, the old stamps) |
| `--rig-origin` | dataset | `dataset`: rig origin on the road (`rig_origin.json`); `source`: the PandaSet vehicle pose origin (old conversions) |
| `--rig-origin-offset-m X Y Z` | None | Explicit rig origin offset in the source rig frame (overrides `rig_origin.json`) |
| `--vehicle-bbox` | none | Reserved; no vehicle box is written for PandaSet |

`--camera-repeats legacy --rig-origin source --cuboid-time lidar-frame` reproduces the old (pre-2.0) conversion.

Without `--sequence-id` / `--sequence-list`, every sequence folder that has ego poses and cuboid
annotations is converted. The output sequence id is the PandaSet folder name (e.g. `001`).

## Sensor Assumptions

- **Ego poses / rig**: `lidar/poses.json` is the *vehicle* pose (x right, y forward, z up, origin
  about 0.3 m above the road), not the Pandar64 pose as the devkit docstrings suggest. It is
  re-axed to the NCore rig frame (x forward, y left, z up) and sampled at the 10 Hz lidar frame
  timestamps. On sample sequences it de-skews the Pandar64 at least as well as camera-derived poses
  (elevation-ring sharpness) and, unlike them, is unaffected by PandaSet's camera timing defects.
- **Rig frame**: the stored rig is that re-axed vehicle pose frame moved straight down onto the road
  (x, y and the axes kept). The offset is a dataset constant in `rig_origin.json` (0.31 m), measured with
  `//tools/data_converter:measure_rig_origin` over all 103 old conversions (road median -0.306 m, IQR 0.038 m;
  the PandaSet semseg road plane agrees within 7 mm), and recorded per sequence
  in the sequence meta `rig_origin` (with `T_rig_source`, the source frame and the method). Extrinsics,
  the trajectory and `world -> world_global` are re-expressed in the moved frame; every sensor and
  cuboid pose in `world_global` is unchanged. `--rig-origin source` keeps the vehicle pose origin.
- **Extrinsics**: the dataset download ships no static calibration, but the devkit does
  (`docs/static_extrinsic_calibration.yaml`, values reproduced in `utils.py`). Each entry maps
  Pandar64 points into a sensor frame; this direction was verified on the data (all six cameras then
  agree on the Pandar64 world pose to about 1-3 cm / 0.03 deg). Per sequence, the Pandar64 pose in the
  vehicle frame is anchored through the front camera (its world poses times its static
  calibration), which also absorbs a small per-sequence vehicle-heading bias (about +-0.3 deg). The
  PandarGT follows from its static calibration relative to the Pandar64. Camera extrinsics are
  estimated per camera from its own world poses so projections match PandaSet's camera poses. Only
  captures with a PandaSet timestamp on the trigger grid enter the fit, each with the pose of the
  frame of its own sweep (the copies of one image carry poses near its stamped time that drift by up to 13 cm
  on `054`, not the poses of their own slots, which would be metres apart); the fit spread is recorded as
  `pandaset_camera_frames.extrinsic_fit` and a warning is
  logged above 5 cm / 0.1 deg. On sequences whose cameras repeat frames this moves every extrinsic against
  the old (pre-2.0) conversion, which fitted copies with stale timestamps: on `054` by 1.5-1.7 cm and 0.04 deg,
  a correction (the fit spread is now <= 1 cm, against up to 11 cm before); `--camera-repeats legacy`
  reproduces the old extrinsics exactly.
- **Lidars**: `lidar_top` (Hesai Pandar64, 360 deg) and `lidar_front` (Hesai PandarGT) are stored
  separately (column `d`). PandaSet ships the points in world coordinates, motion-compensated per
  point (column `t`); each point is mapped back into its sensor frame at its own timestamp, so NCore
  stores raw per-point-time rays. Re-compensating the stored rays reproduces PandaSet's world points
  to well below 1 cm. No structured lidar model is stored (`model_element=None`). Intensity is
  `i / 255`. Where available, the per-point semantic class (`annotations/semseg`) is stored as frame
  generic data `semantic_class` (uint8, aligned with the stored rays) with the class names in the
  lidar component meta data (`semantic_classes`). The per-point times are measured
  (`per_point_time`). A frame whose window does not follow the previous one is skipped; PandaSet repeats a
  PandarGT sweep in the next frame (same points and times, coordinates re-compensated with the next pose;
  86 frames in 52 sequences, e.g. `054` frames 1 and 79), so such skips are `duplicate_window`, others
  `non_monotonic_window` or `outside_interval`. A repeat is recognised by its per-point times only (row count
  and SHA-1 of the sorted times): the re-compensated coordinates move by 4-8 cm, so a geometry check would miss it
  (approved deviation from PS-R9, round-1 review D5). Each lidar component records `frame_accounting` and
  `skipped_frames`.
- **Cameras**: six 1920x1080 cameras. The images are already undistorted (the devkit projects with
  `K` only), so an ideal pinhole model is stored; the devkit's lens distortion coefficients are kept
  as provenance in the camera meta data (`pandaset_original_distortion_k1k2p1p2k3`). Global shutter is
  assumed. Camera timestamps are locked to the Pandar64 sweep: a capture of sweep `k` is stamped
  `t_L[k] + o_cam` with a per-camera offset `o_cam` (-100 to -19 ms) estimated per sequence (the trigger
  model). Some sequences repeat camera frames: a missing capture is filled with a byte-identical copy of the
  next capture, timestamp included (all six cameras in `054`, 59 of 80 frames each; the back camera in
  `052`, `058`, `062`, `139`). The converter stores one frame per distinct image (`--camera-repeats auto`):
  copies are dropped as `duplicate_image`, and should distinct images share a timestamp, those that do not
  own it get the recovered time `t_L[i] + o_cam` (`timestamp_source` `recovered_trigger`, cross-checked
  against their own pose). Each camera records `frame_accounting` (kept + duplicates + lost = source frames)
  and `pandaset_camera_frames` (policy, trigger model, recovered frames, extrinsic fit); each frame records
  `pandaset_frame_index`, `pandaset_source_indices` and `timestamp_source`. The first image's size is
  checked (1920x1080).
- **Radar**: PandaSet has no radar.
- **Cuboids**: given per lidar frame in world coordinates (geometric centre, yaw only). PandaSet's
  `dimensions.x` is the width and `yaw = 0` faces +y, so NCore stores `dim = (dims.y, dims.x, dims.z)`
  and heading `yaw + pi/2`, relative to `world_global` at the box's capture time (below). `uuid` is the
  track id; the 27 PandaSet labels are kept, snake_cased (e.g. `pickup_truck`). Moving objects inside
  the overlap of the two lidars are annotated twice (`cuboids.sensor_id` 0 and 1); by default the
  PandarGT-timed one is dropped when its Pandar64-timed sibling exists in the same frame. The lidar
  returns inside a box were captured up to 100 ms before the frame time (median -55 ms, depending on the
  azimuth). `--cuboid-time capture` stamps each box at the median time of its own lidar's returns (else of
  an azimuth sector around it, else of the frame). This is the default: in the raw-data survey of all 103
  sequences, over 44,220 box pairs (the Pandar64 and the PandarGT box of one moving object in one frame), the
  along-track offset between the two boxes grows with speed x their capture-time difference with slope 0.92 (corr
  0.80, pooled; per sequence the median slope is 0.90, and 20 of the 95 sequences with at least 30 pairs lie outside
  0.7-1.3), so the boxes describe the objects at their capture time; `--cuboid-time lidar-frame` keeps the old
  frame stamps. In a frame whose PandarGT (or Pandar64) sweep repeats the previous frame's (every frame's sweeps
  are fingerprinted, with or without boxes), that lidar's boxes have no capture time of their own (the repeated
  points carry the previous frame's times), so in capture mode they are dropped: 152 boxes in 41 of the 103
  sequences (56 of the 86 repeated sweeps carry boxes of their lidar). Consecutive Pandar64 sweeps overlap by about
  3 ms at the seam, so a box on the seam is seen at the end of one sweep and the start of the next, and its second
  capture time can come out a fraction of a millisecond earlier; a box stamped at or before its track's previous
  box is dropped too: 10 boxes in 4 sequences (046, 048, 052, 062), all Pandar64-timed, 0.04-0.74 ms before the
  previous stamp. The validator's `cuboid_track_time` check requires every track's stamps to strictly increase.
  The cuboid component records `cuboid_time`: mode, fallback counts, capture - frame time, `dropped_repeated_sweep`
  and `dropped_not_after_previous` (boxes, and per frame only the frames that drop boxes; the latter also lists
  each drop's track, LiDAR and step from the previous stamp, which the converter logs too). Static classes (cones,
  pylons, signs, ...) are listed in the sequence meta `static_classes`.

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is the
PandaSet sequence world frame (local per sequence, approximately ENU). The raw GPS
(`meta/gps.json`: lat, long, height, xvel, yvel per lidar frame) is kept as poses generic data
(`gps_data`, `gps_timestamps_us`).

## Metadata

Sequence meta: `source_dataset`, `pandaset_sequence`, `world_global`, `converter` (name, version, git
state, options, time), `rig_origin` and `static_classes`. Validate with
`bazel run //tools/data_converter:validate_sequence -- <output> --require-metadata`; `054` warns
"sparse source" for its cameras (59 of 80 frames are copies).

## Raw-data survey

`//tools/data_converter/pandaset:survey` reads raw sequences (read-only) and writes the tables the
defaults rest on: camera repeats per camera and the repeat hypothesis (copies, stray copy, stale
timestamps), the cuboid sibling-pair timing test, PandarGT skipped frames and gaps, and the semseg road
plane against `measure_rig_origin`'s road height, plus `summary.json` with the decisions:

```bash
bazel run //tools/data_converter/pandaset:survey -- --root-dir /path/to/pandaset --out-dir /path/to/survey \
    --sequence-list $PWD/tools/data_converter/pandaset/valid_scenes.txt --workers 8 \
    [--com-road-json /path/to/measure_rig_origin.json]
```

## Testing

```bash
bazel test //tools/data_converter/pandaset:pytest_utils_3_11
bazel test //tools/data_converter/pandaset:pytest_converter_3_11 \
    --test_env=PANDASET_DIR=/path/to/pandaset --test_env=PANDASET_SEQUENCE=001
```

The integration test checks, among others, that the stored rays re-compensate to PandaSet's world
points, that the camera extrinsics reproduce PandaSet's camera poses, that near cars contain lidar
points, the camera and lidar frame accounting, cuboid capture times, that the rig origin is on the road,
and that `--rig-origin source` and `dataset` agree in `world_global`. Run it on `001` and `054`.
