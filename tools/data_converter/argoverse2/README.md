# Argoverse 2 to NCore V4 Converter

Converts [Argoverse 2](https://www.argoverse.org/av2.html) Sensor Dataset logs to
NCore V4 format.

The converter reads the Argoverse 2 on-disk Apache Feather files directly with
`pyarrow`, deliberately avoiding the heavy `av2` devkit (which pulls in torch,
kornia, numba, polars and PyAV). Quaternion handling uses `scipy` (already an
ncore dependency), so no extra dependency is introduced.

## Requirements

- Argoverse 2 Sensor Dataset downloaded locally, organised as
  `{root}/{split}/{log_id}/...`
- Python packages: `pyarrow` (plus `scipy`, already an ncore dependency)

## Usage

```bash
bazel run //tools/data_converter/argoverse2 -- \
    --root-dir /path/to/argoverse2/sensor \
    --output-dir /path/to/output \
    argoverse2-v4 \
    --split val
```

### Convert a single log

```bash
bazel run //tools/data_converter/argoverse2 -- \
    --root-dir /path/to/argoverse2/sensor \
    --output-dir /path/to/output \
    argoverse2-v4 \
    --split val \
    --log-id 02678d04-cc9f-3148-9f95-1ba66347dff9
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--split` | val | Split directory under `--root-dir` (train, val, test) |
| `--log-id` | None | Filter to a single log by ID |
| `--store-type` | itar | Output store format (itar or directory) |
| `--profile` | separate-sensors | Component group assignment profile |
| `--sequence-meta/--no-sequence-meta` | enabled | Generate sequence meta JSON |
| `--lidar-model-source` | empirical | `empirical`: VLP-32C structured model per unit; `none`: raw ray bundles only |
| `--rig-origin` | dataset | `dataset`: rig origin on the road (`rig_origin.json`); `source`: the AV2 egovehicle frame (old conversions) |
| `--rig-origin-offset-m X Y Z` | None | Explicit rig origin offset in the egovehicle frame (overrides `rig_origin.json`) |
| `--vehicle-bbox` | none | Reserved; no vehicle box is written for Argoverse 2 |

## Sensor Assumptions

- **Rig**: the AV2 egovehicle frame has its origin at the rear-axle centre at axle height (x forward, y left,
  z up). The stored rig is that frame moved straight down onto the road by the dataset constant of
  `rig_origin.json`, -0.31 m, recorded in the sequence meta `rig_origin`. It was measured with
  `//tools/data_converter:measure_rig_origin` on the old conversions of all 850 logs: road median -0.310 m (IQR
  0.059 m), per-city medians -0.297 m (WDC) to -0.328 m (PAO). With the constant the road lies at median |z| 0.029 m
  in the stored rig, 75 % of the logs within +-0.05 m, and 2 logs above +0.15 m, which WARN `rig_road_height`
  (`5f2b8881-3447-3905-99f8-def9d72aae42` +0.155 m, `380e5bf0-1c68-36a4-ac64-09a03b60bebf` +0.158 m; listed in
  `rig_origin.json`). Extrinsics, the trajectory, `world -> world_global` and the `rig` cuboids are
  re-expressed in the moved frame (a translation: extrinsic and cuboid z grow by the offset); every sensor and
  cuboid pose in `world_global` is unchanged. `--rig-origin source` keeps the egovehicle frame.
- **Ego poses**: `city_SE3_egovehicle` (dense, 2-10 ms apart). Where sensor data runs past the poses (the last
  sweep's points), the trajectory is extrapolated at constant velocity estimated over poses >= 100 ms apart and
  scaled with time; the spans are recorded as `argoverse2_pose_extrapolation_us` (a warning above 150 ms).
- **Cameras**: 9 cameras (7 ring + 2 stereo). Some logs (38 of the 850 annotated
  train / val logs) ship stereo images without stereo extrinsics in
  `egovehicle_SE3_sensor.feather`; their stereo cameras are skipped with a warning and listed with their JPEG
  counts in the sequence meta `argoverse2_cameras_without_extrinsics`.
  "All camera imagery is provided in an undistorted format" (AV2 User Guide; the official av2 devkit projects
  with the intrinsic matrix `K` only), so the stored model is an
  ideal (distortion-free) pinhole (`IdealPinholeCameraModelParameters`), and "the nine global shutter cameras are
  synchronized to the lidar" (`ShutterType.GLOBAL`). Each camera records `frame_accounting` (every JPEG kept). The `k1, k2, k3` coefficients in `intrinsics.feather`
  describe the original lens (for re-distorting into the raw frame) and must not be
  applied to the released images, so they are not used for projection -- but they
  are preserved per camera in the camera component `generic_meta_data` under
  `av2_original_distortion` so the original calibration is not lost.
- **Lidar**: two stacked Velodyne VLP-32C units (`up_lidar` / `down_lidar`, 10 Hz).
  The source sweep is egomotion-compensated to the sweep reference timestamp and
  expressed in the egovehicle frame. Real per-point timestamps are available via
  `offset_ns`. Each unit is stored separately with its own extrinsic. Points are
  mapped into each unit's sensor frame and decompensated using the real per-point
  timestamps so the stored directions are raw per-point-time measurements. Because
  the extrinsic is static, this is independent of whether AV2 applied ego-motion
  before or after the sensor transform. `per_point_time` is "measured: sweep timestamp + offset_ns".
  - A structured VLP-32C model is stored per unit as lidar intrinsics, with
    per-point `model_element` (row, column). AV2 provides no native firing-column
    index, so the firing pattern is reconstructed from `offset_ns` (firing columns --
    one VLP-32C revolution at 10 Hz) and `laser_number` (the beam, mapped to an
    elevation-sorted row). The geometry is derived per log from the *decompensated*
    reference sweep: elevations, the laser->row map, column timing, per-column
    azimuths, and per-row azimuth offsets (the 32 beams of a firing column span
    several degrees of azimuth, so the per-row offset is fit empirically rather than
    assumed). The two stacked units fire in opposite phase, so they spin oppositely
    in their own frames (one `cw`, one `ccw`); this is detected from the data. The
    column grid is upsampled 4x so the per-frame alignment is not column-quantized.
    Each sweep is re-aligned to the model by a per-frame affine column remap (a
    constant phase plus a linear term): the spin phase at a given `offset_ns` drifts
    ~1 deg between sweeps (the constant), and the spin rate drifts slightly within a
    sweep on some scenes (the linear term). A fixed mapping, or a phase-only shift,
    would leave some frames off by up to ~1 deg / ~0.25 deg respectively.
    Steep downward beams that only return at near range (no far data, e.g. the
    lowest laser at ~-25 deg) have their azimuth offset fit from near-range returns.
    Deriving from the decompensated cloud (not the ego-motion-smeared compensated
    one) plus these steps gives ~0.03-0.05 deg median far-range reconstruction across
    scenes, on par with native-column sensors. Pass `--lidar-model-source none` to
    store raw ray bundles only.
  - The `laser_number` to up/down unit split is not documented by AV2. The two
    units occupy the two laser-number halves (`< 32` and `>= 32`); the unit *label*
    is recovered from extrinsic geometry by per-beam elevation flatness (a laser
    ring traces a constant-elevation cone only in its own sensor frame, so the
    wrong extrinsic tilts the cone and inflates the per-ring elevation spread). The
    decision is made once per log and is stable with a wide (~2-10x) margin.
- **Radar**: AV2 has no radar.
- **Cuboid annotations**: native to the egovehicle frame at the sweep reference
  time, stored in the `rig` frame at that timestamp with no ego pose baked in. This
  keeps the egovehicle motion out of the stored coordinates so it stays swappable
  downstream (a V4 feature); the pose graph places the cuboids using the active ego
  trajectory. The full 3-DOF box orientation is preserved (the AV2 quaternion is
  converted to the BBox3 `xyz`-Euler convention, not reduced to yaw). `track_uuid`
  is used as track ID. The boxes are stored in time order (a stable sort by timestamp): readers and the
  validator's `cuboid_track_time` check take the storage order as a track's order. All 850 annotation files are
  already in time order, with no track holding two boxes at one timestamp (raw-data scan, 2026-11-06); such a pair
  would raise, since no order can separate it. Barriers, bollards, signs, stop signs and traffic cones are listed in
  the sequence meta `static_classes`.

## Coordinate frames

The first ego pose's `city_SE3_egovehicle` is stored as the static
`world -> world_global` pose, so `world_global` is the AV2 city frame (`world_global: "argoverse2:city_frame"`,
city code in `argoverse2_city`, from the vector map file name). All absolute
city coordinates remain recoverable for later alignment with the AV2 HD map (which
the converter does not export). As a QA value, the height of the egovehicle origin above the map's ground-height
raster over the log (`argoverse2_map_rig_height`; read with numpy and json, no av2 devkit) is recorded; it should
match the rig origin offset within a few cm (float16 raster).

## Testing

```bash
bazel test //tools/data_converter/argoverse2:pytest_utils_3_11
bazel test //tools/data_converter/argoverse2:pytest_converter_3_11 \
    --test_env=AV2_DIR=/path/to/argoverse2/sensor --test_env=AV2_SPLIT=val [--test_env=AV2_LOG=<log id>]
```

The integration test also checks that extrinsics and cuboids are the egovehicle values lowered by the offset,
that sensor poses in `world_global` equal the raw city poses, the rig origin on the road, the metadata, and that
`--rig-origin source` and `dataset` agree in `world_global`.
