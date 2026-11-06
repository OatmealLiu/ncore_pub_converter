<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CADC-clear to NCore V4 Converter

Converts CADC-clear, the clear-weather extension of [CADC](http://cadcd.uwaterloo.ca/) published by the WISE Lab as
Segments.ai datasets (CADC+, `wiselab/public-cadc-clear-train` and `-val`), to NCore V4 format. It is recorded with
the CADC vehicle, sensors and calibration on new drives (2018-02-22, 2018-03-05, 2018-03-21) and is converted the
same way as CADC (`../cadc/README.md`), into its own dataset folder (`ncoreV4_v2/cadc_clear`). The v2 conversion uses
the validation split only (15 drives, `valid_scenes.txt`): it is a validation set.

## Requirements

- A downloaded release: `{root}/{split}/{release hash}/{release.json, asset-map.json, download-info.json, assets/}`
  (the layout written by a Segments.ai download script that resolves every asset URL of `release.json` to
  `assets/<sha256(url)>.<ext>` and records the mapping in `asset-map.json`). `--root-dir` is the release folder or a
  folder above it that holds exactly one release (else pass `--split`).
- Python packages: `numpy`, `scipy`, `pillow` (already NCore dependencies); no Segments.ai SDK.

## Usage

```bash
bazel run //tools/data_converter/cadc_clear -- \
    --root-dir /path/to/cadc_raw/cadc_clear \
    --output-dir /path/to/output \
    cadc-clear-v4 \
    --sequence-list $PWD/tools/data_converter/cadc_clear/valid_scenes.txt
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Drive(s) to convert as `<date>_<drive>` (repeatable) |
| `--sequence-list` | None | Text file with one sequence id per line (`valid_scenes.txt`: the 15 validation drives) |
| `--split` | None | Split folder of the release (`val`, `train`) when `--root-dir` holds several |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--max-frames` | None | Keep only the first N frames (smoke tests) |
| `--rig-origin` | dataset | `dataset`: rig origin on the road (`rig_origin.json`); `source`: CADC `base_link` |
| `--rig-origin-offset-m X Y Z` | None | Explicit rig origin offset in `base_link` (overrides `rig_origin.json`) |

One NCore sequence per drive; its id is `<date>_<drive>` (e.g. `2018_03_05_0025`).

## The release

`release.json` (Segments.ai task type `pointcloud-cuboid-sequence`) holds one sample per drive (`<date>/<drive>`)
with its frames and the `ground-truth` label set. The validation split has 15 drives with 41-119 frames each, framed
every 100 ms (4 drives), 200 ms (7) or 300 ms (4); every frame carries labels (84,717 boxes, about 2,000 tracks;
label status `PRELABELED`). Boxes are keyframes (8-59 % per drive) or interpolated between keyframes, and each track
is marked `processed: corrected` or `unprocessed` (5,000 boxes in 13 drives). All assets of the val split were
present and non-empty when checked (13,104 files: 1,456 point clouds, 11,648 images).

The conventions were verified on the snowy CADC+ release (`wiselab/public-cadc-val`), whose 14 drives are original CADC
drives: its point clouds (56 of 56 checked) and images (448 of 448) are byte-identical to the CADC labelled release,
its timestamps equal CADC's, and its boxes are CADC's boxes with at least one LiDAR point.

## Sensor Assumptions

- **Frames**: every released frame is converted (sequence meta `cadc_frame_period_us`: the median step). Each frame
  has one LiDAR sweep, eight camera images and one ego pose at the frame timestamp (the CADC LiDAR timestamp; CADC's
  local EST strings parsed as UTC, as for CADC). A frame that would be dropped while decoding fails the drive
  (`LabelledFrameDropped`, as for CADC), since every frame carries labels.
- **Rig**: CADC `base_link` (rear-axle centre) moved straight down onto the road by the dataset constant of
  `rig_origin.json` (CADC's -0.32 m: one vehicle and one calibration). `T_BASELINK_LIDAR` is not in the release; it is
  CADC's (identical on all CADC dates).
- **Ego poses**: the CADC+ `ego_pose` of each frame is the LiDAR pose in the CADC+ world frame (verified: equal to
  CADC's NovAtel-derived LiDAR pose in attitude; 0.0000 deg). Its positions are UTM (zone 17) grid positions relative to
  the first fix, as in the CADC devkit: against the true-north ENU frame of the CADC converter they are rotated by the
  grid convergence (+0.29..+0.33 deg at Waterloo) and scaled by the UTM factor (0.9995-0.9997), with mm residuals
  (fitted on 13 moving snowy drives). With the attitudes true north, a static point mapped from two frames would land
  5.4 mm apart per metre driven, mostly sideways (0.2-0.55 m over 40-100 m in an accumulated map). The converter
  therefore turns the positions back to true north about the first fix before it builds the rig poses (round-3
  review R3-2a, `grid_to_true_north`): the horizontal offsets are rotated by -0.31 deg about z and divided by
  0.99957, the fitted means (residual <= 0.02 deg, 0.35 mm per metre); heights stay as released. No geodetic origin
  is released, so the per-drive values cannot be computed; the sequence meta records the correction
  (`cadc_plus_grid_correction`, `world_global`). `base_link -> world = T_world_lidar @ inv(T_BASELINK_LIDAR)` with the
  corrected positions, re-anchored at the first frame, with constant-velocity boundary poses. The released ego poses
  are kept as poses generic data (`cadc_plus_ego_poses`), and the boxes are moved into the rig frame with them
  (below).
- **LiDAR** (`lidar_top`): float32 x, y, z, intensity in the LiDAR frame, motion-compensated to the frame timestamp
  like the CADC labelled sweeps (the snowy CADC+ sweeps are the labelled files). Signed seam test (round-3 review
  R3-2b, 2026-11-06): on flat ground the steep rings of a raw sweep are continuous across the seam behind the car,
  while a sweep compensated to one time jumps by -v x 0.1 s there. The 14 moving clear drives jump by -v x 0.1 s
  (median ratio 1.04; `2018_02_22_0022` at 14.3 m/s: -1.30 m), as the snowy control does (pooled slope -0.070 s
  clear, -0.069 s snowy), so the clear sweeps are compensated. Per-point times and de-skew as for CADC
  (`per_point_time` "derived: ...").
- **Cameras**: the release PNGs (1280x1024) are passed through; intrinsics are `IdealPinhole(K)` with the release's
  `K` (CADC's `K` without skew; no distortion is released), CADC's camera model decision. Extrinsics are the release's
  `T_LIDAR_CAMxx` (verified equal to the CADC calibration within 2.4e-5) composed with `T_BASELINK_LIDAR`. Every image
  is stored at its frame timestamp (CADC cameras trigger 0.2-1.2 ms before the LiDAR timestamp; the release drops
  camera times). Camera ids as for CADC (`camera_front` = `camera_F` = `image_00`, ...).
- **Cuboids**: the release boxes are in the CADC+ world frame (`position` centre; `dimensions` x / y / z = length /
  width / height; `rotation` quaternion, else `yaw`). They are moved into the rig frame of their own frame with that
  frame's ego pose, which is exact for the LiDAR points they were labelled on, and stored relative to `rig` at the
  frame timestamp with their full rotation: 17 % of the clear boxes are deliberately tilted in the world frame (up
  to 11 deg), so the roll and pitch are kept. Track ids are `<sequence_id>_<track_id>`; classes are CADC's 10
  classes. Each box records its provenance in `source_version`
  (`<segments dataset>@<release>:<corrected|unprocessed>:<keyframe|interpolated>`); the sequence and cuboid meta
  `cadc_plus_labels` hold the counts (keyframe share, `processed`, unmapped classes).
- **Radar**: none.

## Testing

```bash
bazel test //tools/data_converter/cadc_clear:pytest_utils_3_11 //tools/data_converter/cadc_clear:pytest_converter_unit_3_11
```

`pytest_converter_unit` converts a synthetic release (moving ego, a road ring and two boxes, one tilted) end to end and
checks the sensors, extrinsics, poses, the rig-frame boxes and their provenance, the LiDAR round trip, the metadata,
the validator, and that duplicate timestamps or a calibration change within a drive raise.
