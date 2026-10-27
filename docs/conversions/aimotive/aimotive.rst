.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

aiMotive Multimodal Dataset
===========================

The NCore aiMotive tool converts clips of the
`aiMotive Multimodal Dataset <https://github.com/aimotive/aimotive_dataset>`_ into NCore V4 format.
It reads the dataset files (JSON, JPEG and LAZ) directly and does not depend on the aiMotive devkit;
LAZ lidar files are read with ``laspy`` and ``lazrs``.

.. _aimotive_data_conventions:

Conventions
-----------

The dataset has 176 clips of about 15 s (train 151, val 25) recorded with four vehicles whose
calibration changes between sessions; it provides 4-5 cameras, one lidar, two radars, GNSS/INS ego
poses and tracked 3D boxes. All modalities share one host clock.

Ego Poses
^^^^^^^^^
The INS body -> ECEF pose is given per 15 Hz camera frame. The rig is the aiMotive body frame (x
forward, y left, z up); the first pose is stored as the static ``world -> world_global`` pose, so
``world_global`` is ECEF.

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_front_stereo_left** -- ``F_MIDLONGRANGECAM_CL``, 1280x704
    2. **camera_front_stereo_right** -- ``F_MIDLONGRANGECAM_CR``, 1280x704 (81 clips)
    3. **camera_rear** -- ``B_MIDRANGECAM_C``, 1920x1216
    4. **camera_fisheye_left**, **camera_fisheye_right** -- ``M_FISHEYE_L/R``, 1280x704

``opencv_pinhole`` cameras are stored as :class:`~ncore.data.OpenCVPinholeCameraModelParameters`.
``mei`` (unified model) cameras have no NCore counterpart and are approximated by
:class:`~ncore.data.OpenCVFisheyeCameraModelParameters` fitted to the Mei radial profile (sub-pixel
residuals), with ``max_angle`` limited to where the Mei calibration is valid. Global shutter is
assumed and the frame time is the camera frame's sync time.

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top** -- Hesai Pandar64, 64 beams, 10 Hz

The source points are in the body frame and not motion-compensated, delivered as overlapping 100 ms
windows per camera frame. The converter merges them into one de-duplicated stream, maps the points
into the sensor frame and cuts true ~10 Hz revolutions. When the calibration lacks the lidar RT, the
lidar rotation is built from ``yaw_pitch_roll_deg``; the source is recorded in the lidar meta data.

Radar Sensors
^^^^^^^^^^^^^
    1. **radar_front**, **radar_rear** -- Smartmicro, one frame per camera frame

Cuboids
^^^^^^^
Boxes are stored relative to ``rig`` at the box timestamp with their full orientation; ``ObjectId`` is
the track id and the 14 aiMotive classes are kept (snake_cased).

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/aimotive -- \
        --root-dir /path/to/aimotive \
        --output-dir /path/to/output \
        aimotive-v4 \
        --sequence-list $PWD/tools/data_converter/aimotive/valid_scenes.txt

See ``tools/data_converter/aimotive/README.md`` for all options.
