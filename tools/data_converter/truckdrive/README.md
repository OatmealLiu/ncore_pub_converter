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

```bash
bazel run //tools/data_converter/truckdrive -- \
    --root-dir /path/to/TruckDrive/TruckDrive \
    --output-dir /path/to/output \
    truckdrive-v4 \
    --sequence-list $PWD/tools/data_converter/truckdrive/valid_scenes.txt
```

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
| `--keep-ego-vehicle/--drop-ego-vehicle` | drop | Keep the recording truck's own cab / trailer boxes (`ego_cab` / `ego_trailer`) |
| `--max-pose-residual-m` | 0.5 | Trim end trajectory poses farther off the smooth trajectory; refuse scenes with such poses inside |
| `--trim-to-labels/--no-trim-to-labels` | enabled | Convert only the scene's longest run of consecutive label instants (see below) |
| `--min-labelled-seconds` | 10.0 | Scenes whose labelled run is shorter are refused (with `--trim-to-labels`) |

Without `--sequence-id` / `--sequence-list`, every scene folder with poses, annotations, lidar and camera
archives is converted (the official test scenes have no poses and are skipped). The output sequence id is
the scene folder name. TruckDrive timestamps are relative to the first sample of each scene; NCore
timestamps are `t_ns / 1000 + 1_000_000` (the offset is stored as `time_offset_us` in the sequence meta
data) so that boundary extrapolation stays non-negative.

## Sensor Assumptions

Rigs differ between recording batches (8, 11 or 15 cameras, Ouster sweeps vs. packets, radar in about
40% of the scenes), so sensors are enumerated per scene from the archives and the per-scene TF tree.

- **Ego poses / rig**: `poses/gt_trajectory.txt` is the pose of `lidar_aeva_forward_center_wide` at the
  10 Hz Aeva timestamps (rows `sync_key t_sec x y z qx qy qz qw`; the one- or two-line headers vary and
  are skipped). The rig is the FLU `velodyne` frame on the cab, the frame of the 3D boxes:
  `T_world_rig = T_world_aeva @ T_aeva_velodyne`. The first rig pose is the static
  `world -> world_global` pose, so `world_global` is the scene-local world frame (the Aeva frame at the
  start of the scene: not gravity aligned, no geo-reference).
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
  native orientation (the forward wide cameras are mounted rotated; the TF tree accounts for it).
- **Aeva** (7 FMCW lidars): released as one joint cloud per frame in the forward-center frame, already
  ego-motion compensated to the file timestamp. It is split by `sensor_id` into one lidar per unit
  (`lidar_aeva_<position>`) in its own frame; ids 3-7 were verified by boresight, ids 1/2 follow the
  odd = left / even = right pattern of 3/4 and 5/6 (the two forward narrow units are 0.43 m apart). The
  absolute time base of the per-point `time_offset_ns` (1-100 ms) is not documented and could not be
  pinned down: matching moving objects against raw Ouster sweeps gives shifts between about -70 and
  +20 ms depending on scene and unit. By default the cloud is therefore stored as a **snapshot** at the
  file timestamp (all points at `ts`, frame `[ts, ts]`), which keeps the world geometry exact;
  `--aeva-time-mode deskew` decompensates with `t = ts + time_offset + shift` instead. The lidar meta data
  records `per_point_time: unknown` (or `assumed`). Intensity is `log1p(reflectivity) / log1p(1e4)`
  (reflectivity is positive and heavy-tailed, median about 10-20); the raw `reflectivity`, signed
  `intensity`, `velocity`, world velocity `(vx, vy, vz)` and `time_offset` are kept per point as frame
  generic data (`aeva_*`). No structured model (`model_element=None`).
- **Ouster** (OS1-128 forward, OS0-128 sides): raw sweeps in the sensor frame with per-point time
  `file_ts + rel_time_ns`; only the front ~190 deg of each rotation is released. Returns closer than 1 m
  (truck self-hits) are dropped. Intensity is `reflectivity / 255`; `ring` and the raw intensity are kept
  as generic data. Batches 2-18 store 3 ms packets instead of sweeps; those files are skipped (Aeva and
  cameras are still converted).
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
  `--class-taxonomy fine`, the fine-grained `class-id`.

## Testing

```bash
bazel test //tools/data_converter/truckdrive:pytest_utils_3_11
bazel test //tools/data_converter/truckdrive:pytest_converter_3_11 \
    --test_env=TRUCKDRIVE_DIR=/path/to/TruckDrive/TruckDrive --test_env=TRUCKDRIVE_SCENE=scene_35_34
```

The integration test converts the whole scene (`--no-trim-to-labels`) and checks that the rig trajectory
reproduces `gt_trajectory` @ TF, that the stored
Aeva rays map back to the source joint cloud, the camera rolling-shutter windows, the Ouster sweep
windows, the radar split (native polar coordinates) and that observed vehicles enclose their lidar
points. A second conversion with the defaults checks that the trimmed scene is labelled from start to end.

## License

TruckDrive is released under the Torc Robotics Non-Commercial License v1.0; converted data is Adapted
Material under that license. See `NOTICE` for the required attribution.
