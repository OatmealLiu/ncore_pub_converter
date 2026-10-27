.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Lyft Level 5 Perception Dataset
===============================

The NCore Lyft tool converts scenes of the `Lyft Level 5 <https://level-5.global/data/>`_ perception
dataset (Kaggle "3D Object Detection for Autonomous Vehicles" release) into NCore V4 format. It reads the
nuScenes-schema JSON tables and the sensor files directly and does not depend on the Lyft devkit.

.. _lyft_data_conventions:

Conventions
-----------

The Kaggle release provides 180 annotated train scenes (and 218 unannotated test scenes) of 25 s with
seven cameras and one to three lidars, keyframes at 5 Hz; it has no radar.

Ego Poses
^^^^^^^^^
Every ``sample_data`` row carries the ego pose at its own timestamp; the trajectory uses the rows (lidars
and cameras), thinned to poses at least 2 ms apart with lidar poses taking precedence, because rows of
different sensors fractions of a millisecond apart can differ by localization jitter (more than 5 cm for 9
pairs over the 180 train scenes, worst 31 cm; where one pose is clearly off, it is the camera's). The
``ego_pose.timestamp`` field is not used: for camera rows it holds the keyframe timestamp. The first pose is the static ``world -> world_global`` anchor (the Lyft global frame).

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_front**, **camera_front_zoomed**
    2. **camera_front_left**, **camera_front_right**
    3. **camera_back**, **camera_back_left**, **camera_back_right**

The images are rectified, so intrinsics are stored as :class:`~ncore.data.IdealPinholeCameraModelParameters`
with global shutter. On hosts a101 / a102 the images match the trajectory 40 ms before their timestamps
(measured by projecting lidar depth edges into the images on all 32 scenes of these hosts: -40 ms in every
scene and on all cameras; the other ten vehicles measure 0 ms), so their camera frame timestamps are
shifted by -40 ms by default; the original timestamps and the applied correction are kept in the frame
meta data.

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top**
    2. **lidar_front_left**, **lidar_front_right** (hosts a101 / a102 only, mounted upside-down)

Each file holds one revolution, motion-compensated to the sweep timestamp (verified by the continuity of
the revolution seam and by the fit to the annotated boxes). Points are decompensated to per-point times
derived from their position in the revolution, so NCore stores raw per-point-time rays. The source
intensity is a constant and is flagged as invalid in the lidar meta data.

Cuboids
^^^^^^^
Keyframe annotations are stored relative to ``world_global`` at the keyframe timestamp with the instance
token as track id and the 9 Lyft categories as class ids.

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/lyft -- \
        --root-dir /path/to/lyft \
        --output-dir /path/to/output \
        lyft-v4 \
        --sequence-list $PWD/tools/data_converter/lyft/valid_scenes.txt

See ``tools/data_converter/lyft/README.md`` for all options.
