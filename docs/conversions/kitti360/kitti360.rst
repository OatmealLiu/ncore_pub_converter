.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

KITTI-360 Dataset
=================

The NCore KITTI-360 tool converts `KITTI-360 <https://www.cvlibs.net/datasets/kitti-360/>`_ sequences
into NCore V4 format. It reads the KITTI-360 files directly and does not depend on the
`kitti360Scripts <https://github.com/autonomousvision/kitti360Scripts>`_ devkit.

.. _kitti360_data_conventions:

Conventions
-----------

KITTI-360 provides 9 annotated drives (1,031 to 14,056 frames at 9.56 Hz) with a perspective stereo
pair, two fisheye cameras, a Velodyne HDL-64E, a SICK push-broom lidar, GPS/IMU poses and world-frame 3D
boxes; it has no radar. Each drive is cut into ~20 s segments (10-30 s), one NCore sequence each, with ID
``<drive>_<first frame:06d>``: runs of frames that are posed (or inside a pose gap of at most 1 s, bridged with
explicit poses), have every sensor and lie inside the annotation windows. The plan (segments and dropped frames
with their reasons) is written by ``--plan-only`` and recorded in each segment's metadata. The 2.0 conversion
covers 336 of the 338 planned segments (``valid_segments.txt``): drive 0002's box annotation ends inside
``2013_05_28_drive_0002_sync_015818``, so it and ``..._016009`` are left out (``excluded_segments.txt``).

Ego Poses
^^^^^^^^^
``data_poses/<seq>/poses.txt`` gives the GPS/IMU pose (x forward, y right, z down) in the KITTI-360 world
for a subset of frames. It is re-axed to x forward, y left, z up and moved straight down onto the road by the
dataset constant of ``tools/data_converter/kitti360/rig_origin.json`` (recorded in the sequence meta
``rig_origin``). Frames inside a bridged pose gap get poses along the chord, timed by the OXTS speed. The first
rig pose of a segment is stored as the static ``world -> world_global`` pose, so ``world_global`` is the
KITTI-360 world frame. The raw OXTS rows of the segment are kept as poses generic data.

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_stereo_left** -- ``image_00``, rectified, 1408x376
    2. **camera_stereo_right** -- ``image_01``, rectified, 1408x376
    3. **camera_fisheye_left**, **camera_fisheye_right** -- ``image_02`` / ``image_03``, 1400x1400
       (skip with ``--no-fisheye``)

The rectified perspective cameras are stored as :class:`~ncore.data.IdealPinholeCameraModelParameters`
with global shutter; their extrinsics account for the rectification rotation. The fisheyes use the MEI
model (field of view above 180 deg), which NCore cannot represent; instead an OpenCV fisheye
model fitted to the radial MEI projection is stored (sub-pixel deviation up to the image corners).

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top** -- Velodyne HDL-64E, 9.56 Hz

The Velodyne scans are raw. The timestamp marks the forward-facing instant half-way through a
clockwise revolution that starts at the rear, so per-point times follow from the azimuth; one revolution lasts
the drive's frame period (~104.6 ms), and each frame spans that period around the timestamp. No structured
lidar model is stored.

Cuboids
^^^^^^^
World-frame boxes from ``data_3d_bboxes/train`` are stored relative to ``world_global`` with full
rotation. Dynamic objects have one box per frame; static objects have one box per drive that is
emitted for the segment frames inside its visibility window and near the ego. Only the 19 box-detection
classes are kept; track ids are the same in every segment of a drive. Every track holds one box per timestamp (a
box repeated at one frame by overlapping annotation windows is dropped when both agree within 1 cm and 0.1 deg;
any other repeat stops the conversion), and the boxes are stored in time order, since the XML does not always list
a dynamic object's boxes in frame order.

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/kitti360 -- \
        --root-dir /path/to/KITTI-360 \
        --output-dir /path/to/output \
        kitti360-v4 \
        --sequence-list $PWD/tools/data_converter/kitti360/valid_scenes.txt

See ``tools/data_converter/kitti360/README.md`` for all options.
