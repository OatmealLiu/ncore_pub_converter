<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Data-conversion Entrypoint

This packages contains common and abstract functionality to implement NCore data-converters
in downstream repositories.

## Structured Lidar Model Extraction

`structured_lidar_model.py` provides generic utilities for deriving structured spinning
lidar models from point cloud data. It is designed for datasets that provide
motion-compensated point clouds without raw sensor timestamps (e.g., nuScenes).

The library supports:

- **Model creation**: From sensor spec (nominal model with uniform azimuths) or from
  empirical measurement of a decompensated reference frame. The empirical model is
  substantially more accurate -- see the expected-accuracy table below.
- **Resolution upsampling**: Interpolate column azimuths to 2x/4x resolution for
  sub-column alignment precision (~0.02 deg at 4x vs ~0.09 deg at native). This is
  required because mechanical spinning introduces per-frame azimuth drift -- the sensor
  does not fire at exactly the same angles each revolution. The upsampled model allows
  alignment to snap to the actual firing position rather than the nearest nominal column.
- **Per-frame alignment**: Iterative column alignment + motion decompensation,
  with optional fine-grained sub-column refinement.
- **Multi-frame optimization**: Median-based correction of column azimuths and
  row offsets across many frames.
- **Pre-computed timestamps**: When per-point timestamps are already available
  (e.g., from raw sensor data), the alignment step can use them directly instead
  of approximating from column indices.

### Usage

```python
from tools.data_converter.structured_lidar_model import (
    derive_nominal_hdl32e,
    upsample_model,
    align_frame,
    optimize_model,
)

# 1. Create model (HDL-32E example)
model = derive_nominal_hdl32e(spinning_frequency_hz=20.0, start_azimuth_rad=1.5)
model = upsample_model(model, resolution_factor=4)

# 2. Per-frame alignment
frame_data = align_frame(
    xyz_mc, ring_index, intensity,
    n_beams_per_column=32,
    model_params=model,
    motion_compensator=mc,
    sensor_id="lidar_top",
    frame_start_us=t0, frame_end_us=t1,
    model_resolution_factor=4,
)

# 3. With pre-computed timestamps (no column-index approximation needed)
frame_data = align_frame(
    ...,
    timestamps_us=per_point_timestamps,  # from raw sensor data
    model_resolution_factor=4,
)
```

### Expected Model Accuracy

Measured with `//tools:ncore_evaluate_lidar_model` across the nuScenes v1.0-mini
scenes plus a v1.0-trainval sample (HDL-32E, 4x resolution, 1 optimization pass).
The far-range mean (points > 20 m) and the median are the meaningful quality
indicators; the combined "all points" mean is dominated by close-range
motion-compensation artifacts and occasional glitch frames.

| Model source | Mean far-range error | Systematic azimuth bias |
|--------------|----------------------|-------------------------|
| `empirical` (default) | ~0.02 - 0.04 deg | < ~0.005 deg |
| `nominal` | ~0.02 - 0.6 deg | up to ~0.4 deg |

The empirical model reproduces the point cloud up to ~15x more accurately than
the spec-derived nominal model (and never worse), so it is the default. Use
`nominal` only when a data-independent model is required.

### HDL-32E Presets

The library includes constants and a factory for the Velodyne HDL-32E:
- 32 beams, 1085 columns/revolution, 50 ms scan duration
- Spec elevation angles (-30.67 to +10.67 deg, non-uniform)
- Analytical intra-column firing offsets (2 x 16-beam banks at 1.152 us pair interval)

### Testing

```bash
bazel test //tools/data_converter:pytest_structured_lidar_model_3_11
```

## Rig Origin and Conversion Metadata

The PandaSet, CADC, Argoverse 2, KITTI-360 and TruckDrive converters place the stored `rig` frame on the road
below the vehicle (x forward, y left, z up, z = 0 on the road): the source rig frame is moved by a pure
translation, recorded in each dataset's `rig_origin.json` (a measured dataset constant; for TruckDrive the road
below the TF `base_link` of each scene). `RigOriginPosesWriter` (`converter_utils.py`) re-expresses the sensor
extrinsics, the trajectory and the `world -> world_global` anchor, and `rig` / `world` cuboids follow, so every
sensor and box pose in `world_global` is unchanged. `--rig-origin source` keeps the source frame.

These converters also write, in the sequence meta data, `converter` (name, version, git commit / dirty state /
diff hash, options; from git, or from `BUILD_PROVENANCE.json` in a checkout without `.git`), `rig_origin`
(`T_rig_source`, `offset_m`, source frame, definition), `static_classes` and, where the sequence is trimmed to its
labels, `label_window`; per camera `frame_accounting` (`kept + duplicates + lost == in_window` source frames, with
the reasons) and per lidar `per_point_time` (`measured`, `assumed`, `snapshot`, ... with a note).

## Post-Conversion Validation

`validate_sequence.py` checks converted NCore V4 sequences independently of the source dataset. It opens each
sequence through `SequenceLoaderV4` (the consumer-facing API) and reports PASS / WARN / FAIL per check:

- **Format**: sequence interval; the `rig -> world` trajectory (strictly increasing time, rigid transforms,
  coverage of the sequence interval, plausible speed / yaw rate, rig z up); `world -> world_global`; a static
  `sensor -> rig` pose per sensor; frame windows inside the interval and strictly increasing; images decode to
  the intrinsic resolution; unit-norm rays, per-ray timestamps inside their frame, valid distances, intensity in
  [0, 1], structured-model elements in bounds; cuboids with existing reference frames, timestamps inside the
  interval and positive dimensions.
- **Geometry**: cuboids near the rig contain lidar points (all lidars combined, 0.5 m box margin; datasets
  annotate occluded objects, so a share above 40% passes and only a share below 15% fails; the recording
  vehicle's own `ego_*` boxes are not judged), and lidar points project into the cameras. Camera masks decode to
  the camera resolution, in mode `L` (0 / 255) or `1`.
- **Rig origin** (`rig_road_height`): a road plane fitted to the ground returns 4-15 m around the rig in 12 frames
  (capture-time points of all lidars) must pass through the rig origin: |z| above 0.15 m warns, above 0.25 m fails
  (with a plane in at least 5 frames); a road tilted more than 2.5 deg against rig z warns, and so does an unstable
  fit (per-frame road heights spread more than 0.30 m between p10 and p90, e.g. snowbanks caught by the fit).
- **Frames**: `camera_frames:<id>` checks the camera's `frame_accounting` against the store and fails when less
  than 95 % of the distinct in-window source frames were kept (warns on any loss, and when more than 5 % of the
  source frames are copies); `lidar_timing:<id>` compares the per-ray time spread with the declared
  `per_point_time` (constant per-ray times warn unless declared `snapshot`).
- **Labels**: `static_object_drift` (tracks of the declared `static_classes`, else sign / cone / pole ... class
  names, must stay in place in the world: a median drift above 1 m over at least 5 tracks fails; the same numbers
  for the boxes within 60 m of the rig are reported alongside);
  `cuboid_floor_vs_road` (the floors of vehicle boxes within 20 m sit on the ground around them: the 10th-percentile
  height of the LiDAR returns 0.3-1.5 m outside each box footprint at up to 12 sampled frames, or the rig's road plane
  when fewer than 10 boxes have such returns; within 0.15 m passes, beyond 0.30 m fails: cars parked above or below
  the road, e.g. on a raised verge, do not sit on the rig's road plane); `label_coverage` (a sequence trimmed to its labels, `label_window`, is labelled
  from start to end without gaps); `cuboid_track_time` (in the order the converter stored them, every track's
  stamps strictly increase: converters store observations in time order); `cuboid_track_motion` (independent of the
  storage order: consecutive boxes of a track less than 20 ms apart that moved more than 0.1 m, or implying more
  than 60 m/s, warn); track ids, box dimensions and heading against motion.
- **Metadata** (`metadata`): the converter provenance and `rig_origin` are present and consistent.
  `--require-metadata` turns missing provenance, `rig_origin`, `frame_accounting` or `per_point_time` into FAIL;
  the 2.0 conversions are validated with it.

```bash
# PATHS are sequence meta JSONs and/or output folders containing <seq>/<seq>.json
bazel run //tools/data_converter:validate_sequence -- /path/to/output/pandaset \
    --overlay-dir /tmp/overlays --json-out /tmp/validation.json
```

`--overlay-dir` writes one lidar-to-camera overlay per camera for a quick visual review. The process exits
non-zero if any check fails. A converter can declare validator failures it knows to be false for a sequence in the
sequence meta `known_validator_fails` (check name -> reason; CADC's two snowbank drives for `rig_road_height`): such a
FAIL is reported as `KNOWN_FAIL`, counted apart in the summary and does not set the exit code.

## Rig Origin Measurement and Conversion Comparison

`measure_rig_origin.py` measures the road height in the stored rig frame of converted sequences (the same road
plane as `rig_road_height`), per sequence, per group (a sequence meta key such as `truckdrive_batch`) and
overall, and applies the dataset-constant rule (n >= 10, IQR <= 0.04 m, within 0.05 m of `--nominal-m`). Run on
conversions in the source rig frame, its median is the offset of `rig_origin.json`; with `--anchor-xy-json` it
measures the height of an anchor point (TruckDrive's `base_link`) above the road.

```bash
bazel run //tools/data_converter:measure_rig_origin -- /path/to/old/pandaset --json-out road.json [--nominal-m 0.33]
```

`compare_sequences.py` compares two conversions of one sequence (e.g. before and after the re-origin), OLD vs NEW:
sequence and sensor ids, the sequence interval, per sensor the frames (matched by their END timestamps), the
`world_global` poses at every matched frame, the intrinsics / LiDAR model, the offset implied by the extrinsics
against the recorded `rig_origin` and the data of `--data-frames` (>= 1) sampled frames (image bytes; ray
directions, distances, points, per-ray times, intensities), and the cuboids (counts, classes, sizes, `world_global`
poses). Every difference is reported with its magnitude, and the tool exits 1 on any problem: beyond `--tol-m` /
`--tol-deg`, no common sensor or frame, a sensor without frames, lost or added frames or boxes. `--partial` takes a
NEW sequence that covers part of OLD (a KITTI-360 segment of an old whole-drive conversion); `--removed-sensor
PATTERN` (repeatable, fnmatch) names the OLD sensors NEW may lack; `--intended NAME` declares a change and relaxes
exactly that item: `capture_stamps` (boxes re-stamped to capture times, paired per track by pose within
`--cuboid-time-tol-us`), `sweep_period` (LiDAR windows moved by up to 5 ms), `bridged_gaps` / `pose_extension`
(poses inside NEW's declared bridged gaps / extrapolated spans within 2 cm / 0.1 deg; windows bounded to the
declared span plus the 60 ms camera lead), `deskew_rounding` (each ray within 1e-3 deg or 1e-4 m), `ego_tracks`
(NEW-only `ego_*` tracks) and `ouster_time_shift`.

```bash
bazel run //tools/data_converter:compare_sequences -- OLD/seq/seq.json NEW/seq/seq.json \
    [--intended capture_stamps] [--removed-sensor 'radar_*'] [--data-frames 10] [--json-out report.json]
```

## Smoke Test

`smoke_test.py` converts one known sequence per dataset (PandaSet, aiMotive, Lyft, ONCE, KITTI-360 (a 60-frame
segment), TruckDrive, CADC, CADC-clear, Argoverse 2) and validates the result. `--data-root` follows the raw-dataset
layout (`<root>/pandaset/001`, `<root>/kitti360/KITTI-360`, `<root>/TruckDrive/TruckDrive`, `<root>/cadc/cadcd`,
`<root>/cadc_raw/cadc_clear`, `<root>/argoverse/sensor`, ...), which is shared by the full raw copies and by small
local copies of the same sequences; datasets without an input folder are skipped. The re-origined datasets are
validated with `--require-metadata`, and cases with an args file run the production arguments. Further cases:
`pandaset_054` (sparse cameras); `cadc_2018` and `cadc_0078` (more CADC drives) and `cadc_raw10hz` (the unused 10 Hz
raw mode; skipped without the raw release); `cadc_clear_300ms` (a 3.3 Hz CADC-clear drive); `truckdrive` and
`truckdrive_44_6` (the 2.0 arguments: exactly 21 sensors, both ego labels; 10 Hz and 5 Hz labels); `truckdrive_skip`
and `truckdrive_skip_ego` (scenes that must be skipped with `sensor_coverage` / `ego_labels_incomplete`). The output
folder of a selected case must not hold earlier output (converters skip what exists, so stale output would be
validated again): use a new, empty `--output-dir`.

```bash
bazel run //tools/data_converter:smoke_test -- \
    --data-root /path/to/raw --output-dir /path/to/smoke_tests [--dataset pandaset ...] [--overlay-dir DIR]
```

Unit tests of the validator, the compare tool, the smoke harness and the shared converter helpers run without data
(`compare_sequences` is also exercised by each re-origined dataset's `test_pose_invariance_to_rig_origin`):

```bash
bazel test //tools/data_converter:pytest_validate_sequence_3_11 //tools/data_converter:pytest_converter_utils_3_11 \
    //tools/data_converter:pytest_compare_sequences_3_11 //tools/data_converter:pytest_smoke_test_3_11
```
