.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

ONCE Dataset
============

The NCore ONCE tool converts `ONCE <https://once-for-auto-driving.github.io>`_ (One millioN sCenEs)
sequences into NCore V4 format. It reads the ONCE files directly and does not depend on the ONCE
devkit.

.. _once_data_conventions:

Conventions
-----------

ONCE releases long sequences (8-21 min) at 2 Hz with one roof lidar and seven cameras; 3D boxes are
given at 1 Hz for the train and val splits (the test split has no boxes). There is no radar. All
sensors of a frame share ``frame_id``, an epoch time in milliseconds; there are no per-sensor
timestamps.

Ego Poses
^^^^^^^^^
ONCE gives one lidar pose per frame in a sequence-local, odometry-like world frame. The rig is the
lidar frame (x left, y backward, z up) re-axed to x forward, y left, z up. The rig pose at the start of a
clip is stored as the static ``world -> world_global`` pose.

LiDAR Sensor
^^^^^^^^^^^^
    1. **lidar_top** -- 40-beam spinning lidar (Pandar40P beam pattern), 10 Hz sweeps released at 2 Hz

The sweeps are raw (not motion compensated) and stored in firing order, so per-point times are derived
from the firing block (1800 blocks per 100 ms revolution, clockwise, starting directly behind the
vehicle). ``frame_id`` marks the middle of the sweep, as measured from the consistency of consecutive
clouds in turns. Intensity is ONCE's lookup-table-quantized reflectivity mapped back to the sensor's
8-bit code and scaled to [0, 1]. No structured lidar model is stored.

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_front** (``cam01``), **camera_front_narrow** (``cam03``)
    2. **camera_front_left** (``cam06``), **camera_front_right** (``cam07``)
    3. **camera_back_left** (``cam05``), **camera_back_right** (``cam08``), **camera_back** (``cam09``)

All images are 1920x1020 and distorted; intrinsics are stored as
:class:`~ncore.data.OpenCVPinholeCameraModelParameters`. The cameras are triggered as the lidar beam
passes their optical axis, so each camera's exposure time is the sweep start plus its trigger phase.
Global shutter is assumed.

Cuboids
^^^^^^^
The boxes were annotated on the raw sweep in the lidar frame, so each box is stored in the ``rig`` frame
at the time the beam passed its centre. ONCE has no track ids; every observation gets a unique id, so
the cuboids are suitable for detection but not for tracking.

Clips
^^^^^
The released frames have recording holes: steps of 1-15.5 s between consecutive frames without any data
(no sweep, image, pose or label). Sequences are split at holes of 5 s or more into clips
``<sequence>_<part:02d>`` (unsplit sequences keep their id), and each clip runs from its first to its last
labelled frame; clips with less than 10 s of labels are not converted. Every converted clip therefore has
2 Hz sensor data with 1 Hz labels from start to end and no hole of 5 s or more (shorter holes of one or a
few dropped frames remain). ``label_window`` in the sequence meta data records the labelled run, the hole
threshold and the full sequence range.

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/once -- \
        --root-dir /path/to/once \
        --output-dir /path/to/output \
        once-v4 \
        --sequence-list $PWD/tools/data_converter/once/valid_scenes.txt

See ``tools/data_converter/once/README.md`` for all options.
