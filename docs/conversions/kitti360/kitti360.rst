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

KITTI-360 provides 9 annotated sequences (1,031 to 14,056 frames at 10 Hz) with a perspective stereo
pair, two fisheye cameras, a Velodyne HDL-64E, a SICK push-broom lidar, GPS/IMU poses and world-frame 3D
boxes; it has no radar. Each sequence is converted into one NCore sequence.

Ego Poses
^^^^^^^^^
``data_poses/<seq>/poses.txt`` gives the GPS/IMU pose (x forward, y right, z down) in the KITTI-360 world
for a subset of frames. It is re-axed to the NCore rig (x forward, y left, z up); frames outside the
posed range are not converted. The first rig pose is stored as the static ``world -> world_global``
pose, so ``world_global`` is the KITTI-360 world frame. The raw OXTS rows are kept as poses generic
data.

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
    1. **lidar_top** -- Velodyne HDL-64E, 10 Hz

The Velodyne scans are raw. The timestamp marks the forward-facing instant half-way through a
clockwise revolution that starts at the rear, so per-point times follow from the azimuth and each
frame spans 100 ms around the timestamp. No structured lidar model is stored.

Cuboids
^^^^^^^
World-frame boxes from ``data_3d_bboxes/train`` are stored relative to ``world_global`` with full
rotation. Dynamic objects have one box per frame; static objects have one box per sequence that is
emitted for the frames inside its visibility window and near the ego. Only the 19 box-detection
classes are kept.

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/kitti360 -- \
        --root-dir /path/to/KITTI-360 \
        --output-dir /path/to/output \
        kitti360-v4 \
        --sequence-list $PWD/tools/data_converter/kitti360/valid_scenes.txt

See ``tools/data_converter/kitti360/README.md`` for all options.
