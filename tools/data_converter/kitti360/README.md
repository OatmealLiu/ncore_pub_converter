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
# plan only: segments TSV + dropped frames TSV, nothing converted
bazel run //tools/data_converter/kitti360 -- \
    --root-dir /path/to/KITTI-360 \
    --output-dir /path/to/output \
    kitti360-v4 \
    --sequence-list $PWD/tools/data_converter/kitti360/valid_scenes.txt --plan-only
# all segments of all drives (the ORD jobs run one process per segment ID of valid_segments.txt)
bazel run //tools/data_converter/kitti360 -- \
    --root-dir /path/to/KITTI-360 \
    --output-dir /path/to/output \
    kitti360-v4 \
    --sequence-list $PWD/tools/data_converter/kitti360/valid_scenes.txt
```

The 2.0 plan (`convert_args_ncorev2.txt`; `--plan-only` on the raw data of all 9 drives, 2026-11-05) has 338
segments of 10.4-29.8 s: 0000 55, 0002 57, 0003 5, 0004 42, 0005 33, 0006 47, 0007 14, 0009 70, 0010 15.
`valid_segments.txt` lists the 336 that are converted. `excluded_segments.txt` names the other 2 with their
measurement (round-3 review R3-1): drive 0002's box annotation ends inside `2013_05_28_drive_0002_sync_015818`
(static boxes in 68 of its 191 frames, no dynamic box), and `..._016009` holds no box at all. Re-plan and compare
the list when the planner or its arguments change.

### Convert one segment (or its first frames)

```bash
bazel run //tools/data_converter/kitti360 -- \
    --root-dir /path/to/KITTI-360 \
    --output-dir /path/to/output \
    kitti360-v4 \
    --sequence-id 2013_05_28_drive_0003_sync_000002 --max-frames 60
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Drive(s) (all their segments) or segment(s) `<drive>_<first frame:06d>` to convert (repeatable) |
| `--sequence-list` | None | Text file with one drive or segment id per line (`valid_scenes.txt`: the 9 drives; `valid_segments.txt`: the 336 segments that are converted) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--max-frames` | None | Convert at most this many frames of each segment (smoke tests) |
| `--segment-seconds` | 20 | Segment length (0: one segment per run; otherwise at least `--min-segment-seconds`) |
| `--min-segment-seconds` | 10 | Shorter tails merge into the previous segment; shorter runs are dropped |
| `--max-pose-gap-seconds` | 1.0 | Bridge pose gaps up to this length with explicit poses; split the drive at longer ones |
| `--gap-interpolation` | oxts-speed | Poses inside bridged gaps: timed by the OXTS speed along the chord, or `linear` in time |
| `--label-coverage` | auto | Keep frames inside the annotation windows (`auto`: `data_3d_semantics` static windows, else static-box windows), or `none` |
| `--velodyne-sweep-us` | 0 | Velodyne revolution; 0 = the drive's frame period (~104.6 ms), 100000 = the old 100 ms timing |
| `--segment-table` | None | Write the segment plan TSV (and `.dropped.tsv`) |
| `--plan-only` | off | Write the plan (default `<output>/kitti360_segments.tsv`) and convert nothing |
| `--rig-origin` | dataset | `dataset`: rig origin on the road (`rig_origin.json`); `source`: the OXTS frame (old conversions) |
| `--rig-origin-offset-m X Y Z` | None | Explicit rig origin offset in the OXTS frame |
| `--vehicle-bbox` | none | Reserved; no vehicle box is written for KITTI-360 |
| `--bbox-set` | train | `data_3d_bboxes` subset (`train_full` only adds non-detection classes) |
| `--static-box-radius-m` | 80 | Emit a static box for a frame only within this distance of the ego |
| `--oxts/--no-oxts` | enabled | Keep the raw OXTS rows as poses generic data |
| `--fisheye/--no-fisheye` | enabled | Convert the fisheyes `image_02` / `image_03` (fitted OpenCV fisheye model) |

Without `--sequence-id` / `--sequence-list`, every drive with raw 2D / 3D data, poses and
`data_3d_bboxes/train/<seq>.xml` is converted (the 9 training drives; the test drives `0008` /
`0018` have neither boxes nor Velodyne data).

## Segments

Drives are long (1,031-14,056 frames at 9.56 Hz), so each is cut into ~20 s segments, one NCore sequence each,
id `<drive>_<first frame:06d>` (e.g. `2013_05_28_drive_0003_sync_000002`). A frame is usable when its Velodyne
timestamp increases, it is posed or inside a bridged pose gap (consecutive posed frames at most
`--max-pose-gap-seconds` apart: KITTI-360 keeps a pose only every ~0.2 m, so slow driving leaves short gaps),
its scan and all camera images exist (with camera timestamps increasing and within 10 ms of the Velodyne timestamp,
the camera trigger time: a line offset in a `timestamps.txt` would otherwise shift every camera time; measured <= 3.4
ms on 8 drives, while drive 0009 exceeds 5 ms only on the first frame after a recording hole: up to 7.3 ms in
segments, and 13.6 ms at frame 10634, which lies outside every segment and is dropped as `missing_camera`;
`--plan-only` prints the maximum per camera), and
it lies inside the KITTI-360 annotation windows. Runs of usable
frames (a longer pose gap, i.e. more than 1 s between posed frames, ends a run) are cut into 20 s windows from the
run start; a tail below 10 s merges into the previous segment (so segments last 10-30 s) and a run below 10 s is
dropped. A sub-second recording hole between consecutive frames (e.g. drive 0009, frames 8842-8844: 203 and 208 ms
steps) stays inside its segment: the segment's `label_window` gap limits are max(1.5 P, its largest frame step), and
the holes are listed in `kitti360_segment.time_holes` (`[frame, next frame, step_us]`).
Segments and dropped frame ranges (with a reason: `before_first_pose`, `pose_gap`, `missing_lidar`,
`missing_camera:<id>`, `unlabelled`, `short_run`, ...) partition each drive (`--plan-only` writes both tables).
The metadata records the segment (`kitti360_segment`: frames, run, bridged gaps, cuts, plan parameters and
`plan_sha1`) and `label_window` (policy `kitti360_segments`); every sensor records `frame_accounting` (window
`segment`). `kitti360_segment.bridged_pose_gaps` lists every gap the segment's trajectory bridges, including one that
ends at the segment's first frame or starts at its last: the trajectory takes the nearest posed frame on each side
and is cut to the sequence interval, which reaches half a frame period beyond the first and last frames. So it can
list a gap more at each end than the plan row's `bridged_gaps`. A whole-drive request resumes (finished segments are
skipped) and writes `<output>/_done/<drive>.json`. Drive 0003 gives 5 segments (frames 2-193, 194-384, 385-575,
576-766, 767-1009).

## Sensor Assumptions

- **Ego poses / rig**: `data_poses/<seq>/poses.txt` gives the GPS/IMU pose (x forward, y right,
  z down) in the KITTI-360 world for a subset of frames. Pose times are the frames'
  Velodyne timestamps. The pose is re-axed to x forward, y left, z up; the stored rig is that OXTS frame moved
  straight down onto the road by the dataset constant of `rig_origin.json` (recorded in the sequence meta
  `rig_origin`; extrinsic z grows by the offset, sensor and box poses in `world_global` are unchanged; with -0.93 m
  the road lies at z +0.021 / +0.004 m on the first two segments of drive 0003, and at +0.019 / -0.016 m on segments
  `_008662` / `_008849` of drive 0009). Frames inside a bridged pose gap get explicit
  poses along the chord between the posed frames, timed by the OXTS speed (linear in time where an OXTS row is
  missing). Pose rows whose
  down axis is tilted by more than 30 deg are dropped (this removes the corrupt first row of
  `2013_05_28_drive_0004_sync`, about 73 deg off its successor). The raw OXTS rows of the segment's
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
  clockwise revolution starting at the rear (as in KITTI Raw). Every frame covers 360 deg and frames come
  every ~104.6 ms (9.56 Hz), so one revolution lasts the drive's frame period P: each frame spans
  `[t - P/2, t + P/2]` (`velodyne_sweep_us`; `kitti360_frame_timestamp_us` in the frame meta) and per-point times
  follow from the azimuth (`per_point_time` "derived: ..."). This timing was checked against alternatives (sweep
  start / end, counter-clockwise, already compensated) by the point-to-plane agreement of consecutive
  moving frames. No structured lidar model is stored (`model_element=None`); intensity is the KITTI
  reflectance, already in [0, 1]. The SICK push-broom lidar is not converted.
- **Radar**: KITTI-360 has no radar.
- **Cuboids**: `data_3d_bboxes/train/<seq>.xml` holds world-frame transforms of a unit cube. A polar
  decomposition splits them into rotation and extents (local x is the heading: it follows the motion of
  moving cars). A few boxes have a mirrored transform; flipping the box-local y axis restores a proper
  rotation without changing the box. Boxes are stored relative to `world_global` with full rotation.
  Dynamic objects carry one box per frame (at that frame's Velodyne timestamp); static objects carry
  one box for the whole drive and are emitted for every segment frame inside their
  `[start_frame, end_frame]` window and within `--static-box-radius-m` of the ego. The track id is
  `label_id * 1000 + instance_id` (kitti360Scripts' global id). Only the 19 box-detection classes are
  kept (`car`, `truck`, `bus`, `person`, `rider`, `bicycle`, `pole`, `traffic_sign`, `lamp`, ...).
  A track holds one box per timestamp: a box that repeats its track's box at the same frame (an object listed in
  two overlapping annotation windows) is dropped when both agree within 1 cm and 0.1 deg, and any other repeat
  raises. The boxes are stored in time order (a stable sort): the XML does not always list a dynamic object's boxes
  in frame order (876 tracks in 194 of the 338 segments, e.g. car 26699 of drive 0009 stepped back 3.1 s in segment
  `_008849`), and readers and the validator's `cuboid_track_time` check take the storage order as a track's order.
  The cuboid component records `kitti360_cuboids` (dynamic / static observations, repeated boxes dropped, tracks put
  in time order). A scan of all 338 segments with the converter's code (2026-11-06) found no object listed twice in
  any of the 9 drives (no box dropped) and, after the sort, no track stepping back or holding two boxes at one time.

## Coordinate frames

The first rig pose of a segment is stored as the static `world -> world_global` pose, so `world_global` is the
KITTI-360 world frame (track ids and `world_global` boxes are the same in every segment of a drive).

## Testing

```bash
bazel test //tools/data_converter/kitti360:pytest_utils_3_11
bazel test //tools/data_converter/kitti360:pytest_converter_3_11 \
    --test_env=KITTI360_DIR=/path/to/KITTI-360 \
    --test_env=KITTI360_SEQUENCE=2013_05_28_drive_0003_sync
```

The integration test converts the first two segments of the drive and checks, among others, that the camera
poses reproduce `cam0_to_world.txt`, the stereo baseline, that near dynamic and static boxes contain lidar points,
that the segments tile, the metadata, that the rig origin is on the road and that `--rig-origin source` and
`dataset` agree in `world_global`.
