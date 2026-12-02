<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# H10 top-LiDAR converter

Adds the top LiDAR to Hyperion 10 (H10) ClipGT clips that were converted to NCore V4 without LiDAR.

- **Input 1:** the camera-only conversion, `<ncore-root>/clipgt-<clip id>/` (e.g. `datasets/h10/1113_first_30`).
  It was written by the `h10_ncore` Maglev export (`lidar: false`).
- **Input 2:** the raw ClipGT clips, `<raw-root>/<clip id>/` (e.g. `datasets/h10/1113_first_30_clipgt`).
- **Output:** one new NCore V4 clip per input clip, `<output-dir>/clipgt-<clip id>/`, with the LiDAR
  `lidar_top_center` added.

Run it on the clips with good rig calibration, `h10_real_clips_good_num_16.txt`. The 7 clips in
`h10_real_clips_bad_num_7.txt` have bad rig calibration and are not converted.

## What is copied, what is added

Every component store of a sequence carries the same sequence meta data, so the meta data has to change to record the
LiDAR. Each clip is therefore rewritten as a whole.

- **Copied unchanged from the camera-only clip:**
  - the rig trajectory and `world -> world_global`;
  - the camera extrinsics, intrinsics and masks;
  - the cuboids (FusedObstacle autolabels) with their generic data;
  - every camera frame: the encoded JPEG bytes, timestamps and per-frame meta data.
- **Added:**
  - the `lidar_top_center` sensor: one frame per revolution;
  - its static extrinsics `lidar_top_center -> rig`;
  - its structured lidar model (`row-offset-spinning`);
  - the sequence meta keys `lidar_source`, `omitted_lidars`, `source_ncore_conversion` and `converter`.
    `scope` becomes `h10_all_cameras_lidar_top_center` and `omitted_sensor_types` becomes `["radar"]`.
- **Not converted:** the other nine LiDARs (Hesai ET30X roof, 4 Hesai FTX180 surround, 4 RoboSense EM4) and the radars.

The converter checks, per camera, that the source's camera extrinsics equal the release calibration's (to 1e-4).
That confirms the LiDAR extrinsics come from the same calibration.

## LiDAR source

**Recording:** `recordings/recorder-00/ssr/lidar_top_center.mcap`.

- It is an NDAS SSR MCAP file: one `raw` channel, read sequentially (`mcap_lidar.py`).
- Each message is a sensor UDP packet behind a 12-byte DriveWorks wrapper: size, then the host timestamp in µs.
- The channel's `dwCodecHeader` names the codec (`lidar/hesai/p128`) and holds the unit's `beamAngles`: 128
  elevations, then 128 azimuth offsets, as float32 degrees.

**Packets:** Hesai Pandar128E3X, UDP protocol 1.4, 861 bytes (`hesai_p128.py`).

- 128 lasers, 2 blocks, 4 mm distance unit.
- Flags: UDP sequence, IMU and functional safety.
- Dual return, Hesai return mode `0x3C` (first and strongest).
- 600 rpm, 3,600 firings per revolution (0.1° azimuth steps).

**Time:**

- The packet's own timestamp (tail date-time + µs) runs on the recording clock, the same clock as the camera and
  egomotion times. The host receive time trails it by ~0.9 ms (0.5–1.3 ms).
- Every ray of a firing gets the packet timestamp. The per-beam firing-time offsets inside a firing (< 28 µs) are not
  applied.

**Direction:** in the DriveWorks lidar frame (FLU), the frame of the rig calibration:

- azimuth = 180° − (packet azimuth + beam azimuth offset);
- elevation = beam elevation.

This convention was fitted on clip `0a9e768f`. Of the eight axis conventions (four 90° rotations, mirrored or not),
only this one fills the labelled boxes with LiDAR points: 2,762 and 4,081 points per box, against at most 631 for any
other. The ground lies at rig z ≈ 0.

**Extrinsics:** `lidar:top:center` of the clip's release calibration (`clipgt:l3-lidar-camera-aligned:v0`).

- R = R_nominal · R_correction, t = t_nominal + t_correction, all in degrees and metres (`rig.py`).
- Lidars are FLU already; cameras additionally get the DriveWorks camera → FLU rotation.

**Frames and rays:**

- **Frames:** one frame per revolution, starting where the packet azimuth wraps to 0°. Only firings inside the
  sequence interval are kept. The first and last frames are partial; partial revolutions shorter than
  `--min-spin-packets` (360 firings) are dropped.
- **Rays:** one ray per firing and beam, with two returns.
  - Return 0 is the first return (block 1).
  - Return 1 is the strongest return (block 2) where it differs from the first, else NaN. On clip `0a9e768f`, where
    the two differ, block 2 is the farther one in 99.996 % of rays.
  - A distance of 0 means no return (NaN).
  - Returns inside the ego-vehicle body box (rig `vehicle.body`, padded by 1.0 / 0.2 / 1.0 m in length / width /
    height) are set to NaN.
  - A ray is kept when its first return is valid. A second return alone, behind an ego-vehicle first return, is
    dropped with it.
  - Intensity = reflectivity / 255.
- **Model element:** each ray's `(row, column)`.
  - Rows are beams ordered by descending elevation.
  - Columns are the firing azimuth / 0.1°.
  - The structured model's column azimuths are the 0.1° grid shifted by the median offset of the measured firing
    azimuths from it.
  - The per-ray directions are the measured ones. `structured_model` in the LiDAR meta data records how far the
    firings deviate from the grid, and the report counts firings that share a column within one revolution.

## Run

```bash
bazel run //tools/data_converter/h10_data:convert -- \
    --ncore-root <datasets>/h10/1113_first_30 --raw-root <datasets>/h10/1113_first_30_clipgt \
    --output-dir <new root> --clip-list tools/data_converter/h10_data/h10_real_clips_good_num_16.txt
```

- Each clip is written into `<output-dir>/.staging/` and moved into place when complete.
- An existing output clip is never overwritten.
- `conversion_report.json` sits next to each clip. It holds the LiDAR statistics, the camera frame counts and the
  extrinsics check; `source_conversion_report.json` is the camera export's report.

**Tests:** `bazel test //tools/data_converter/h10_data:pytest_utils_3_11` (data-free).

## Limitations

- Only the top LiDAR is converted.
  - The ET30X recordings carry no beam table in their codec header.
  - The FTX180 headers carry only a short `rawACL` blob.
  - The EM4 packets are a compressed RoboSense format.
  - Each needs its own decoder and an axis-convention fit.
- Per-beam firing-time offsets are not applied (< 28 µs per firing).
- The camera data inherit the camera-only export's limitations (see `source_conversion_report.json`).
