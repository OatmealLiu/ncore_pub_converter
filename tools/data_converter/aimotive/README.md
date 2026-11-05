<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# aiMotive Multimodal Dataset to NCore V4 Converter

Converts clips of the [aiMotive Multimodal Dataset](https://github.com/aimotive/aimotive_dataset) to
NCore V4 format. The converter reads the dataset files (JSON, JPEG and LAZ) directly and does not
depend on the [aimotive-dataset-loader](https://github.com/aimotive/aimotive_dataset) devkit.

## Requirements

- The aiMotive Multimodal Dataset downloaded locally, organised as
  `{root}/{split}/{category}/{clip}` (e.g. `train/highway/20210401-073402-00.18.00-00.18.15@Jarvis`;
  176 clips of ~15 s)
- Python packages: `laspy` and `lazrs` (LAZ decompression), `scipy`

## Usage

```bash
bazel run //tools/data_converter/aimotive -- \
    --root-dir /path/to/aimotive \
    --output-dir /path/to/output \
    aimotive-v4 \
    --sequence-list $PWD/tools/data_converter/aimotive/valid_scenes.txt
```

### Convert a single clip

```bash
bazel run //tools/data_converter/aimotive -- \
    --root-dir /path/to/aimotive \
    --output-dir /path/to/output \
    aimotive-v4 \
    --sequence-id "20210401-073402-00.18.00-00.18.15@Jarvis"
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--sequence-id` | all | Clip name(s) to convert (repeatable) |
| `--sequence-list` | None | Text file with one clip name per line (`valid_scenes.txt`: the 175 clips with a labelled run of at least 5 s; `excluded_scenes.txt` lists the other one with the reason) |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--trim-to-labels/--no-trim-to-labels` | enabled | Convert only the clip's longest run of consecutive labelled frames (see below) |
| `--min-labelled-seconds` | 5.0 | Clips whose labelled run is shorter are refused (with `--trim-to-labels`) |

Without `--sequence-id` / `--sequence-list`, every clip with ego poses and 3D boxes is converted. The
output sequence id is the clip folder name. Converting a clip takes about 30 s and ~3 GB of memory.

## Sensor Assumptions

- **Time**: all modalities share one host clock (ns). Camera frame ids (15 Hz) map to host time via
  `sensor/camera/sync_frame2host.json` (ids it lacks are extrapolated with the session frame period);
  lidar points carry their own host time (`gps_time`), boxes a `Timestamp`. Timestamps are stored in
  host-clock microseconds; for clips with `egomotion2.json` the host-to-unix offset is kept in the
  sequence meta data (`host_to_unix_offset_s`).
- **Ego poses / rig**: `sensor/gnssins/egomotion.json` holds the INS body -> ECEF pose per camera
  frame. Rotations are re-orthonormalized (the source rounds them to 1e-5). The rig is the aiMotive
  body frame (x forward, y left, z up, origin on the ground). Poses bracketing the clip data are used,
  so no extrapolation is needed in practice.
- **Extrinsics**: per clip `RT_body_from_sensor` from `sensor/calibration/calibration.json`
  (calibrations change between recording sessions, so they are always read per clip). Most clips lack
  the lidar RT; the lidar rotation is then built from `yaw_pitch_roll_deg` as
  `Rz(yaw) Ry(-pitch) Rx(-roll) Rz(-90 deg)`. This reproduces the RT exactly where both exist, and on a
  clip without RT the resulting sensor-frame elevation rings are sharp to ~0.01 deg. The source used is
  recorded in the lidar meta data (`extrinsic_source`: `rt` or `yaw_pitch_roll`).
- **Cameras**: the sensor set is taken from the folders present (the calibration lists more sensors):
  `camera_front_stereo_left` (`F_MIDLONGRANGECAM_CL`), `camera_front_stereo_right`
  (`F_MIDLONGRANGECAM_CR`, 81 clips), `camera_rear` (`B_MIDRANGECAM_C`), `camera_fisheye_left` /
  `camera_fisheye_right` (`M_FISHEYE_L/R`). The camera model is taken from each calibration entry:
  - `opencv_pinhole` -> `OpenCVPinholeCameraModelParameters` (`[k1, k2, p1, p2, k3]`).
  - `mei` (unified camera model; all side fisheyes and the rear camera of some sessions) has no NCore
    counterpart and is approximated by `OpenCVFisheyeCameraModelParameters`: with `f' = f / (1 + xi)`
    and the same principal point, the Kannala-Brandt `[k1..k4]` are fitted to the Mei radial profile.
    The fit range ends where the Mei profile stops increasing (about 104-106 deg for the side fisheyes;
    the published calibration is invalid beyond, so the outermost image columns cannot be modelled) or
    shortly past the image corner. Residuals are below 0.8 px (median ~0.1 px) for the side fisheyes
    and below 0.01 px for the rear camera; `max_angle` is set to the fit range. The original Mei
    parameters and the fit residuals are kept in the camera meta data.
  - Principal points are stored as given. Global shutter is assumed (no exposure / readout
    information); the frame time is the camera frame's sync time.
- **Lidar** (`lidar_top`, Hesai Pandar64): points are given in the body frame and are *not*
  motion-compensated. They come as one 100 ms window per 15 Hz camera frame, so consecutive windows
  overlap by ~33 ms with identical points. The windows of the clip's camera frame ids are merged into
  one de-duplicated stream (extra `frame_0000xxx.laz` files some clips contain are ignored), mapped
  into the sensor frame and cut into true ~10 Hz revolutions where the beam points backwards. The
  first and last revolutions are partial. No structured lidar model is stored
  (`model_element=None`); intensity is `intensity / 255`.
- **Radar** (`radar_front` / `radar_rear`, Smartmicro): spherical targets in the sensor frame (x along
  boresight). The radar has no own timestamp; each frame uses the camera frame time. Generic data:
  `radial_velocity_m_s`, `rcs` (as provided; linear scale, unit undocumented), `power_db`, `noise_db`.
  `F_LRR_C_FW4` (other firmware, 18 clips, every 6th frame) is not converted.
- **Cuboids**: in the body frame at the box `Timestamp` (stored relative to `rig` at that time).
  `Origin` is the geometric centre, `Extent X/Y/Z` are length / width / height, and the full
  orientation quaternion is kept (roll and pitch are non-zero). `ObjectId` is the track id; the 14
  aiMotive classes are kept, snake_cased (e.g. `other_object`). The box `Timestamp` lies inside the
  lidar window of the same frame (17 ms after its middle, `TimestampMiddle`). 2D boxes are not
  converted.
- **Labelled part**: the 3D labels cover a contiguous middle part of each clip (47-100 % of the camera
  frames, median 63 %; the first ~2 s and last ~3 s are unlabelled). By default only the longest run of
  consecutive labelled frames is converted: the sequence interval runs from just under half a frame
  (33 ms) before its first to just under half a frame after its last box instant, so every camera and
  radar frame of the converted clip has boxes at its time. The run is measured in box time: in some clips
  the box `Timestamp` is one camera frame (67 ms) before its file's frame time throughout. The lidar stream
  is cut at the interval (partial revolutions at both ends) and the poses are interpolated at its ends.
  Clips whose run is shorter than `--min-labelled-seconds` are refused; `label_window` in the sequence
  meta data records the run, the full clip range and the labelled frames without any object
  (`empty_label_instants_us`, e.g. a few frames of an empty highway), and `validate_sequence` checks the
  coverage (`label_coverage`).

## Coordinate frames

The first rig pose is stored as the static `world -> world_global` pose, so `world_global` is ECEF.

## Testing

```bash
bazel test //tools/data_converter/aimotive:pytest_utils_3_11
bazel test //tools/data_converter/aimotive:pytest_converter_3_11 \
    --test_env=AIMOTIVE_DIR=/path/to/aimotive \
    --test_env=AIMOTIVE_SEQUENCE=20210401-073402-00.18.00-00.18.15@Jarvis
```

The integration test checks, among others, that the poses reproduce the source ECEF egomotion, that
the stored lidar rays map back to the source points, and that near cuboids contain lidar points.
