<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TruckDrive to NCore V4 Converter

Converts [TruckDrive](https://torc-ai.github.io/TruckDrive) scenes (Torc Robotics, long-range highway
trucking) to NCore V4 format. The converter reads the per-scene zip archives directly (nothing is
extracted to disk) and does not depend on the TruckDrive devkit.

## Requirements

- TruckDrive downloaded locally (Hugging Face `Torc-Robotics/TruckDrive`), organised as
  `{root}/scene_<batch>_<n>/{calibrations,poses,lidar,camera,radar,annotations}.zip`
- No extra Python packages (stdlib `zipfile`, `numpy`, `scipy`)

## Usage

The 2.0 conversion (`ncoreV4_v2/truckdrive_cams11`) writes the 21-sensor set of the 103 scenes in
`ego_labelled_scenes.txt` (batches 28-44, every scene with both ego labels); its arguments are in
`convert_args_ncorev2.txt`:

```bash
bazel run //tools/data_converter/truckdrive -- \
    --root-dir /path/to/TruckDrive/TruckDrive \
    --output-dir /path/to/output \
    truckdrive-v4 \
    --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt \
    $(cat tools/data_converter/truckdrive/convert_args_ncorev2.txt)
```

Without `--sensor-set` every sensor found is written (the old layout), e.g. for the 645 scenes of
`valid_scenes.txt`.

### Convert a single scene

```bash
bazel run //tools/data_converter/truckdrive -- \
    --root-dir /path/to/TruckDrive/TruckDrive \
    --output-dir /path/to/output \
    truckdrive-v4 \
    --sequence-id scene_28_1
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Scene folder(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one scene id per line (`valid_scenes.txt`: the 645 sequentially labelled train/val scenes with clean poses and annotations and a labelled run of at least 10 s; `excluded_scenes.txt` lists the 894 others with the reason) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--aeva-time-mode` | snapshot | Aeva per-point timing, `snapshot` or `deskew` (see below) |
| `--aeva-time-shift-ms` | -30 | Assumed time-base shift of the Aeva `time_offset_ns` (deskew mode only) |
| `--aeva-extra-fields/--no-aeva-extra-fields` | enabled | Store raw Aeva per-point fields as frame generic data |
| `--class-taxonomy` | coarse | Cuboid class ids: the 9 coarse devkit classes or the fine-grained `class-id` (snake_cased) |
| `--keep-ego-vehicle/--drop-ego-vehicle` | drop | Keep the recording truck's own cab / trailer boxes (`ego_cab` / `ego_trailer`); required by the v2 sensor sets |
| `--max-pose-residual-m` | 0.5 | Trim end trajectory poses farther off the smooth trajectory; refuse scenes with such poses inside |
| `--trim-to-labels/--no-trim-to-labels` | enabled | Convert only the scene's longest run of consecutive label instants (see below) |
| `--min-labelled-seconds` | 10.0 | Scenes whose labelled run is shorter are refused (with `--trim-to-labels`) |
| `--sensor-set` | all | `all`: every sensor found; `cams11_aeva7_ouster3` (2.0): exactly the 11 cameras, 7 Aeva and 3 Ouster units; `cams11_aeva7`: without the Ousters (see below) |
| `--min-sensor-coverage` | 0.95 | With a v2 sensor set: share of its expected frames each written sensor must have in the clip |
| `--min-ego-label-share` | 0.95 | With a v2 sensor set: share of the label instants `ego_cab` and `ego_trailer` must each be labelled at |
| `--invalid-masks/--no-invalid-masks` | enabled | Store the black border caps of each camera as the mask `invalid` |
| `--mask-frames` / `--mask-black-max` / `--mask-dilate-px` | 16 / 10 / 4 | Frames sampled per camera, black threshold, dilation of the mask |
| `--template-dims-policy` | unknown_vehicle | Vehicle tracks with template-sized boxes: reclassify as `unknown_vehicle`, or `keep` |
| `--template-dims-table` | vendored | Template box sizes (`template_dims.tsv`; header only until reviewed, so nothing is reclassified) |
| `--rig-origin` | dataset | `dataset`: rig on the road below the TF `base_link`; `source`: the old `velodyne` rig |
| `--overwrite/--no-overwrite` | disabled | Replace a converted scene (otherwise scenes with a meta JSON are left alone) |

Without `--sequence-id` / `--sequence-list`, every scene folder with poses, annotations, lidar and camera
archives is converted (the official test scenes have no poses and are skipped). The output sequence id is
the scene folder name. TruckDrive timestamps are relative to the first sample of each scene; NCore
timestamps are `t_ns / 1000 + 1_000_000` (the offset is stored as `time_offset_us` in the sequence meta
data) so that boundary extrapolation stays non-negative.

## Sensor set, coverage and skipped scenes

`--sensor-set cams11_aeva7_ouster3` writes exactly 21 sensors, in this order: the 11 cameras common to the 11- and
15-camera batches (`camera_forward_center_medium`, `camera_forward_{left,right}_{narrow,wide}`,
`camera_rearward_{left,right}_bottom_medium`, `camera_sideward_{left,right}_{front,back}_wide`), the 7 Aeva units
and the 3 Ouster units (`lidar_ouster_forward_center`, `lidar_ouster_sideward_left`, `lidar_ouster_sideward_right`).
The 4 extra cameras of the 15-camera batches and the radars are not written (they are listed in
`truckdrive_dropped_sensors`), and the camera / lidar / radar selection flags are refused.

A scene is converted only if
- each of the 21 sensors covers at least `--min-sensor-coverage` (0.95) of the clip: frames written (cameras: whole
  rolling-shutter windows in the interval; Aeva units: frames with at least one return beyond 1 m; Ouster units: full
  sweeps, >= 20 ms of `rel_time`, inside the interval) over the frames expected at the sensor's period (cameras and
  Aeva: median frame spacing; Ouster: 100 ms) in the clip interval. Batches 2-18 record 3 ms Ouster packets instead
  of sweeps, so their scenes fail this rule;
- `ego_cab` and `ego_trailer` are each labelled at >= `--min-ego-label-share` (0.95) of the label instants: the
  depth / occupancy export removes the truck's own LiDAR returns with these boxes, and a fixed box cannot replace
  the trailer, which swings against the cab. This needs `--keep-ego-vehicle`.

Each sensor's coverage is stored in its component meta data (`coverage`); the camera coverages are also in the
sequence meta data (`truckdrive_camera_coverage`), the ego shares in `ego_tracks.<class>.instants_covered`.

Each scene is written to `<out>/.staging/<scene>`, checked (exactly the 21 sensors, coverage recomputed from
the store, both ego shares) and only then moved to `<out>/<scene>`. Every attempted scene gets a done marker
`<out>/_done/<scene>.json` listing what it produced, or, for a skipped scene, the reason (`sensor_coverage`,
`ego_labels_incomplete`, `bad_labels`, `ouster_time`, `sensor_set_mismatch`, `no_base_link`, `pose_residual`,
`short_labelled_run`) with the coverage of each sensor or the two ego shares; the run continues with the next scene
and ends with `<out>/skipped_scenes.tsv` and a summary by reason and failing sensor. A scene that already has a clip
goes through the same checks: without `--overwrite` the clip is kept only if it also passes the post-check, and a
clip of a scene that is skipped now (converted under older rules, or about to be replaced with `--overwrite`) is
removed (`removed_clip` in the marker), so no clip stays beside a skip marker.

`ego_labelled_scenes.txt` lists the 103 candidates: of the 219 old clips of batches 21-44 with all 11 cameras and 7
Aeva units, 69 have no trailer labels, 6 have trailer labels at only 0.5-5.5 % of their instants and 41 (batch 23)
no ego labels at all (scenes per batch: 28: 9, 35: 16, 36: 4, 37: 1, 38: 19, 40: 5, 41: 8, 42: 12, 44: 29). All
103 record cameras at 10 Hz; labels are 10 Hz in batches 28-40 and 5 Hz in 41, 42 and 44 (native rates kept).
`truckdrive-inventory` gives the final selection on the raw data. Scenes with a camera without frames, such as
`scene_35_33`, are skipped with `sensor_coverage`; scenes without trailer labels, such as `scene_35_6`, with
`ego_labels_incomplete`. On the 103 it selects 101: `scene_35_22` fails coverage (`lidar_ouster_sideward_right`
covers 0.224 of the clip) and `scene_41_3` is excluded for its labels (`bad_labels`, `EXCLUDED_SCENES` in `utils.py`:
8 vehicle tracks are labelled 6.5-7 m below the road with no LiDAR points, as in the old clip; user decision
2026-11-05). `--sensor-set all` converts excluded scenes. Scenes are also skipped by name when the per-clip Ouster
time-base check FAILs them (`ouster_time`, `OUSTER_TIME_SCENES`: `scene_28_9`, user decision 2026-11-06, below), so
100 scenes are converted.

The label-sanity rule of the inventory (a track within 50 m labelled more than 1.5 m below the road with no Aeva
return) catches `scene_41_3` (6 such tracks), but on 2026-11-06 it also flagged 18 of the 101 selected scenes (1-4
tracks each). It is reported, not applied (user decision 2026-11-06, round-2 review R2-M4 option 1): `EXCLUDED_SCENES`
names only `scene_41_3`. In batches 41-44 the truck often drives on an elevated road, and a local-ground check of the
flagged tracks (34 in 17 of the 18 scenes; it missed the 2 one-instant tracks of `scene_36_42`) finds 11 on the ground
the Aeva sees around them (a lower road, or terrain below the road plane, which is extrapolated from 4-15 m), 14 lying
3.9-8.7 m below the surface around them (consistent with vehicles under the deck the truck drives on, which LiDAR
alone cannot tell from a wrong label height) and 9 without returns around them. `scene_41_3` shows the same pattern
(4 tracks 4.8-7.9 m below the surface around them, 2 without returns around them) and stays excluded by the earlier
decision. The validator's `cuboid_floor_vs_road` judges every box against the ground around it in the full run.

Selection tools (see the module docstrings):

- `truckdrive-inventory` reads the raw zips only and writes, per candidate, the coverage of every sensor (the
  Ouster sweeps counted exactly as the converter writes them), the ego shares, the selection
  (`selected_scenes.txt`, `skipped_scenes.tsv`), the `base_link` anchors for the axle-height survey
  (`base_link_anchors.json`), ego-label and template-box statistics, and the label sanity (`label_sanity.tsv`,
  round-2 review R2-M4): per scene the tracks within 50 m of the rig whose box floor lies more than 1.5 m below the
  road under it (road plane of the Aeva snapshot of each label instant, `validate_sequence.estimate_road_plane`) and
  that hold no Aeva return (`sunken_tracks`, `sunken_track_ids`). The rule is reported, not applied (above): the
  summary lists the flagged scenes that are converted (`label_sanity.not_excluded`);
- `truckdrive-summary` merges the done markers and clips of a conversion root (`converted_scenes.tsv`,
  `skipped_scenes.tsv`; with `--expected-list`, the difference to the inventory) and counts the clips whose
  sensor list differs from their sensor set (`sensors_not_ok`, exit 1 if any); the ORD jobs run it at the end;
- `truckdrive-timing-check` measures the Aeva snapshot timing and the box time of converted clips from
  traffic-sign plates (old or new root); `--mode ouster` checks the Ouster per-point time base per clip, fail closed
  (below; `--inject-shift-ms UNIT=MS` is its positive control).

## Sensor Assumptions

Rigs differ between recording batches (8, 11 or 15 cameras, Ouster sweeps vs. packets, radar in about
40% of the scenes), so sensors are enumerated per scene from the archives and the per-scene TF tree.

- **Ego poses / rig**: `poses/gt_trajectory.txt` is the pose of `lidar_aeva_forward_center_wide` at the
  10 Hz Aeva timestamps (rows `sync_key t_sec x y z qx qy qz qw`; the one- or two-line headers vary and
  are skipped). The source rig is the FLU `velodyne` frame on the cab, the frame of the 3D boxes:
  `T_world_velodyne = T_world_aeva @ T_aeva_velodyne`. The stored rig is `velodyne` moved to the road below
  the TF `base_link` (plausibly the rear-axle centre): the translation is `base_link`'s x, y, z in
  `velodyne` minus the axle height of `rig_origin.json`, the `velodyne` axes are kept, and the offset is
  recorded per scene in the
  sequence meta `rig_origin` (with a hash of the chassis TF chain). Scenes without `base_link` are skipped
  (`no_base_link`). Extrinsics, the trajectory and the cuboids are re-expressed; sensor and box poses in
  `world_global` do not change. `--rig-origin source` keeps the old `velodyne` rig. The axle height
  (`base_link` above the road) is one constant, 0.56 m: measured with `measure_rig_origin --anchor-xy-json` on
  the old clips (7 Aeva + 3 Ouster road fits) of the 101 selected scenes, median 0.562 m, IQR 0.027 m, every batch
  within 0.025 m and no scene more than 0.103 m off. It misses the nominal 0.48 m (22.5-inch tyre): `base_link` is
  at (-2.177, 0, -2.528) m in `velodyne` in every batch, yet `velodyne` sits about 0.14 m higher above the road
  in batches 21-44 than in the (dropped) batches 5-12; accepted by the user. The first rig pose is
  the static `world -> world_global` pose, so `world_global` is the scene-local world frame (the Aeva frame
  at the start of the scene: not gravity aligned, no geo-reference).
- **Trajectory sanity**: each pose is compared with a quadratic fit (over time) of its 5 neighbours on
  either side. Clean trajectories stay below ~0.2 m (1,073 of the 1,539 sequential train/val scenes), but
  253 scenes start or end with 1–10 poses 0.5–5 m off, and 97 (all with a `refined_gt_trajectory`) have
  0.5–4 m glitches inside. End poses more than 0.5 m off are trimmed (`--max-pose-residual-m`; their
  sensor data and boxes fall outside the sequence interval and are skipped); scenes still above it inside
  are refused and listed in `excluded_scenes.txt`.
- **World consistency of the boxes**: in a converted scene, static boxes (traffic signs, road
  obstructions) placed in the world must stay at their track's position. Per-box deviations are typically
  5–14 cm (no dependence on speed, so the box timing is right), the per-scene 90th percentile ~0.6 m
  (far-range jitter). 54 scenes exceed 2 m (up to > 100 m): broken trajectories (static objects drift
  smoothly, e.g. a ~30° roll error in `scene_23_76`) or track ids reused for different signs (batch 44).
  They are listed in `excluded_scenes.txt` too.
- **Annotation quality**: of the remaining scenes, 631 more are excluded (`excluded_scenes.txt` gives the
  measurement) if static boxes within 50 m of the truck deviate from their track position by more than
  0.5 m at the 90th percentile (TruckDrive median 0.42 m, Argoverse 2 0.07 m), if any track jumps > 5 m
  at > 60 m/s between boxes < 0.5 s apart (a `Tracking_ID` reused for different objects; Argoverse 2 has
  none), or if fewer than 40 % of the boxes near the truck hold lidar points.
- **Labelled part**: sequential scenes label a fixed central window only (55 of ~80 samples at 5 Hz in
  batches 2-10, 75 of 100 in 11-14, 100 / 200 of ~130 / ~260 in 21-44; 64-77 % of the scene), and some
  scenes only a few samples (raw `annotations.zip` with 1-20 files; most of batches 36 and 40). By default
  only the longest run of consecutive label instants (no missing instant: gaps <= 1.5 label periods; label
  instants are annotation files with at least one kept 3D box) is converted. The sequence interval runs
  from 0.45 label periods before its first instant to max(0.45 periods, camera readout + 10 ms) after its
  last one (so the rolling-shutter frames of the last labelled sample are complete), and the poses are
  interpolated at its ends. Scenes whose run is shorter than `--min-labelled-seconds` (10 s) are refused;
  112 such scenes are listed in `excluded_scenes.txt`. `label_window` in the sequence meta data records
  the run and the full scene range, and `validate_sequence` checks the coverage (`label_coverage`). 645
  scenes remain in `valid_scenes.txt`.
- **Extrinsics**: static, from `calibrations.zip/calib_tf_tree_full.json` (ROS TF; each entry maps child
  points to the parent frame).
- **Cameras**: Leopard AR0820 cameras, 3848x2168 JPEG. The images are already undistorted (`D = 0`; a
  plain pinhole reproduces the released depth ground truth, also for the cameras labelled `equidistant`),
  so an ideal pinhole from the `CameraInfo` `K` is stored. Rolling shutter, top to bottom: the file
  timestamp is the start of the readout and the Aeva frame time (the dataset's reference, mid readout) is
  27.9 ms later in every batch checked, so the frame is `[ts, ts + 55.8 ms]`. Images are stored in their
  native orientation (the forward wide cameras are mounted rotated; the TF tree accounts for it). The
  provider's undistortion leaves black caps at the image borders (about 16 % of a wide, 5 % of a medium
  and 1 % of a narrow image). They are stored as the camera mask `invalid` (mode `L`, 255 = no image
  content): pixels black (max RGB <= 10) in all of 16 sampled frames that are connected to the image border
  along a row or column, dilated by 4 px. The masks are sensor constants (the same caps in every frame), not image
  data; their shares are recorded in the sequence meta `invalid_masks.shares`.
- **Aeva** (7 FMCW lidars): released as one joint cloud per frame in the forward-center frame, already
  ego-motion compensated to the file timestamp. It is split by `sensor_id` into one lidar per unit
  (`lidar_aeva_<position>`) in its own frame; ids 3-7 were verified by boresight, ids 1/2 follow the
  odd = left / even = right pattern of 3/4 and 5/6 (the two forward narrow units are 0.43 m apart). The
  absolute time base of the per-point `time_offset_ns` (1-100 ms) is not documented and could not be
  pinned down: matching moving objects against raw Ouster sweeps gives shifts between about -70 and
  +20 ms depending on scene and unit. By default the cloud is therefore stored as a **snapshot** at the
  file timestamp (all points at `ts`, frame `[ts, ts]`), which keeps the world geometry exact. That the
  cloud is compensated was verified with `truckdrive-timing-check` on 3 old clips of each of the 21 batches:
  the along-track position of the returns on traffic-sign plates does not move with their `time_offset`
  (batch medians |slope| <= 0.47 m/s at 10-33 m/s, plate thickness 0.25-0.49 m), so the snapshot is right;
  `--aeva-time-mode deskew` decompensates with `t = ts + time_offset + shift` instead. The lidar meta data
  records `per_point_time: "snapshot: cloud ego-motion compensated by the source to the file timestamp"` (with
  `--aeva-time-mode deskew`: `"assumed: t = ts + time_offset + aeva_time_shift_ms"`). Intensity is
  `log1p(reflectivity) / log1p(1e4)`
  (reflectivity is positive and heavy-tailed, median about 10-20); the raw `reflectivity`, signed
  `intensity`, `velocity`, world velocity `(vx, vy, vz)` and `time_offset` are kept per point as frame
  generic data (`aeva_*`). No structured model (`model_element=None`).
- **Ouster** (OS1-128 forward, OS0-128 sides): raw sweeps in the sensor frame with per-point time
  `file_ts + rel_time_ns`; only the front ~190 deg of each rotation is released. Returns closer than 1 m
  (truck self-hits) are dropped. Intensity is `reflectivity / 255`; `ring` and the raw intensity are kept
  as generic data. Batches 2-18 store 3 ms packets instead of sweeps; those files are skipped (with the v2
  sensor sets such scenes fail the coverage rule). The time base is checked per clip and fail closed with
  `truckdrive-timing-check --mode ouster` (round-2 review R2-M3) on the old clips (`velodyne` rig, no ego tracks):
  at up to 40 instants per clip (Aeva frames at >= 5 m/s; `--ouster-frames 0`: all of them) each unit's returns on
  vertical surfaces facing along track, selected by the unit's own sweep geometry (so the selection is the same at
  every shift) outside the truck and outside padded vehicle boxes, are shifted by delta = -200 ... +200 ms and scored
  against the vertical planes of the Aeva snapshot of the instant. The truck is the fixed `EGO_RIG_BOX_VELODYNE`
  (from the labelled ego tracks) and, with `--raw-root`, also the labelled ego cab / trailer boxes of the raw
  annotation file nearest the instant (within 250 ms, padded by 0.5 m), which follow a trailer swung out in a turn. A
  clip-unit needs 3 usable instants (>= 30 returns meeting a vertical plane); it FAILs if r(-100 ms) < r(0) or if its
  best delta (-150 ... +150 ms) lies outside +-20 ms with a contrast <= 0.8; a unit x batch cell passes with its best
  delta within +-10 ms, a contrast <= 0.8 and r(0) < r(-100 ms). A unit that is not measured FAILs its clip and its
  cell unless `OUSTER_CLIP_WAIVERS` / `OUSTER_BATCH_WAIVERS` name it (42 clip-units are named, no cell; below). Clips
  that FAIL are skipped (`ouster_time`), never shifted. Positive control (`--inject-shift-ms`): with -100 or
  +100 ms added to `sideward_left` in batches 28, 38 and 41, all six cells report the injected shift (+100 / +100 /
  +110 and -100 / -100 / -90 ms) and FAIL, and all 22 measured clips FAIL in both runs (the same with `--raw-root`).
  Without injection, with the fixed box only (2026-11-06, the 101 clips with every Aeva frame at >= 5 m/s as an
  instant), all 27 unit x batch cells PASS (best 0 ms; +10 ms for `sideward_left` in batches 41 and 44); 70 clips
  PASS, 3 FAIL and 28 are not measured in at least one unit. The FAILs are all `sideward_left`: `scene_28_9` and
  `scene_44_23` / `scene_44_48` (-30 / -40 ms; every usable instant has the trailer swung 30-45 deg, beyond the fixed
  box: self-returns). Fail closed, that is 31 clips, more than the 5 the action list lets the converter skip without
  the user. User decision 2026-11-06 (R2-M3 option 3, then 1): re-run with the labelled ego boxes (`--raw-root`,
  `_td_ego_all2_merged_20261106_061500`), waive the clip-units still not measured and skip the clips that still FAIL.
  The re-run drops 10,300-31,000 selected trailer returns (summed over the instants) from `sideward_left` in 7 clips
  of batches 41-44, and at most 98 in any other clip-unit, and changes only two clip-units: `sideward_left` of `scene_44_23` / `scene_44_48` now PASSes (flat curves, contrast 0.85 / 0.93,
  r(0) < r(-100 ms)); all 27 cells PASS as before. 70 clips PASS, `scene_28_9` FAILs (`sideward_left`: 30-94
  returns per instant, best -150 ms with contrast 0.987, r(-100 ms) 0.375 < r(0) 0.418; no trailer return to drop)
  and is skipped (`OUSTER_TIME_SCENES`), and 30 clips have units the check cannot measure (42 clip-units:
  `sideward_left` in 28 of them, where few vertical surfaces face along track on the left of the road; all units in
  5 clips of batch 44 that never reach 5 m/s; `forward_center` of the slow `scene_44_23` / `scene_44_48`), waived in
  `OUSTER_CLIP_WAIVERS` because their unit x batch cells are measured and PASS. 100 scenes are converted.
  The earlier `scene_28_1` evidence for -100 ms (3 of 3 samples) came from a median residual of mostly road returns
  against planes of any orientation, which is flat for the side units; at the same three instants the check finds
  0 ms wherever it measures `sideward_left`. The round-1 batch-level runs (2026-11-05: the 3 / 5 / all fastest clips
  per batch, runs 1-2 with unweighted clip curves, `sideward_left` without a cell in batch 35 in run 1 and in batch
  41 in runs 2-3) found 0 or +10 ms in every measured cell except `sideward_left` batch 38 in run 2 (+30 ms,
  contrast 0.845).
- **Radar** (Continental ARS540): one joint 20 Hz cloud in the `radar_conti542_forward_left_high` frame,
  split by `sensor_id` 1-8 into the eight calibrated radars (the split reproduces the native per-sensor
  range / azimuth / elevation exactly). Ids 9 and 10 have no extrinsic and are dropped. All detections of
  a file are at its timestamp; `radial_velocity_m_s` (`rangerate`), `rcs_dBsm`, `amplitude`,
  `detection_id` and the two velocity estimates are kept as generic data.
- **Cuboids**: `annotations.zip/bounding_boxes/<sync>_<camera_ts>.json` boxes are in the `velodyne`
  (rig) frame at the **Aeva timestamp of the `sync_key` minus 27.9 ms** (minus the scene's median
  file-name lag in batch 1). The boxes' own `velodyne2global` equals the trajectory pose at the Aeva time,
  but the geometry is earlier: at highway speed, static sign / obstruction boxes hold the Aeva points of
  their sync key best at −30…−40 ms (0–50 % of them at the Aeva time, 100 % at −30 ms in scenes of batches
  3, 4, 6, 8 and 10). This holds whether the file-name (camera) timestamps lag the Aeva by a steady ~28 ms
  (most batches) or by ~−1.5 ms (21 scenes of batches 6–10 whose cameras fire with the Aeva). In batch 1
  the file-name lags cycle through ~−6 / 11 / 27 ms and the boxes fit best at −10…−20 ms (−30 ms is
  worse), so the median file lag (~11 ms) is used there; per-frame file times would make boxes jitter. Geometric
  centre, `l`/`w`/`h`, yaw in radians; stored relative to `rig` at that timestamp. The track id is
  `<class-id>:<Tracking_ID>` (`Tracking_ID` is numbered per class, e.g. `Vehicle:1` and `TrafficSign:1`
  are different objects); batches without it (e.g. 23) use the `id` field when consecutive same-`id` boxes move
  plausibly, otherwise per-observation ids. Boxes without valid 3D (2D-only objects: `-1000` / `NaN`)
  or farther than 1 km are skipped, as are DontCare classes and, by default, the ego cab and trailer.
  Class ids are the 9 coarse devkit classes (`passenger_car`, `vehicle`, `semi_truck_cab`, ...) or, with
  `--class-taxonomy fine`, the fine-grained `class-id`. The box time was checked with
  `truckdrive-timing-check` on the same 63 clips: sign plates sit within -0.9 to +4.5 ms (batch medians; all
  clips +0.4 ms) of their box centre along track, so the 27.9 ms lag holds in every batch and
  `BOX_TIME_LAG_US_BY_BATCH` stays empty.
- **Ego tracks**: with `--keep-ego-vehicle` (part of the 2.0 arguments) the recording truck's own cab and
  trailer boxes become the tracks `ego_cab` and `ego_trailer` (class = track id), at most one box per
  annotation file each (the one nearest the class's median position; duplicates are counted in the cuboid
  meta data). They do not count as label instants for the labelled run, and the validator ignores them in
  its containment and drift checks.
- **Template-sized boxes**: some `Vehicle` tracks carry boxes with fixed default sizes. Tracks whose boxes
  mostly match an approved row of `template_dims.tsv` (within 5 mm) become `unknown_vehicle` (poses
  unchanged; `--template-dims-policy keep` disables it). The vendored table holds only its header until the
  candidate sizes from `truckdrive-inventory` are reviewed, so nothing is reclassified yet.

## Testing

```bash
bazel test //tools/data_converter/truckdrive:pytest_utils_3_11
bazel test //tools/data_converter/truckdrive:pytest_converter_unit_3_11
bazel test //tools/data_converter/truckdrive:pytest_checks_3_11
bazel test //tools/data_converter/truckdrive:pytest_converter_3_11 \
    --test_env=TRUCKDRIVE_DIR=/path/to/TruckDrive/TruckDrive --test_env=TRUCKDRIVE_SCENE=scene_28_1
```

`pytest_converter_unit` builds small synthetic scenes (TF tree, trajectory, zips) and covers the sensor set,
the coverage rule and skip markers (including `sensor_set_mismatch` and the post-check of the ego labels), staging,
existing (stale) clips, the rig origin from the TF tree, ego tracks, masks, the class taxonomies, the label runs and
the inventory / summary tools; it needs no data. `pytest_checks` tests the Ouster time-base check on a converted
synthetic scene whose plates the Aeva and Ouster units see consistently with the motion (the time base is found at
0 ms, an injected +-100 ms shift is reported and FAILs, a slow clip is not measured and FAILs closed).

The integration test converts the whole scene (`--no-trim-to-labels`) and checks that the rig trajectory
reproduces `gt_trajectory` @ TF, that the stored
Aeva rays map back to the source joint cloud, the camera rolling-shutter windows, the Ouster sweep
windows, the radar split (native polar coordinates) and that observed vehicles enclose their lidar
points. A second conversion with the defaults checks that the trimmed scene is labelled from start to end.

## License

TruckDrive is released under the Torc Robotics Non-Commercial License v1.0; converted data is Adapted
Material under that license. See `NOTICE` for the required attribution.
