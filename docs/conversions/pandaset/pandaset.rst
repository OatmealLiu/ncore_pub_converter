.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

PandaSet Dataset
================

The NCore PandaSet tool converts `PandaSet <https://pandaset.org>`_ sequences into NCore V4 format.
It reads the PandaSet files (gzip-pickled pandas DataFrames and JSON) directly and does not depend
on the `pandaset-devkit <https://github.com/scaleapi/pandaset-devkit>`_.

.. _pandaset_data_conventions:

Conventions
-----------

PandaSet provides 103 sequences of 8 s at 10 Hz with six cameras, two lidars and 3D cuboids on every
frame; it has no radar.

Ego Poses
^^^^^^^^^
``lidar/poses.json`` is the *vehicle* pose (x right, y forward, z up, origin about 0.3 m above the
road), not the Pandar64 pose. It is re-axed to the NCore rig (x forward, y left, z up) and moved
straight down onto the road: the offset is the dataset constant of
``tools/data_converter/pandaset/rig_origin.json`` (measured over all 103 sequences) and is recorded in
the sequence meta ``rig_origin``. The first rig pose is stored as the static
``world -> world_global`` pose, so ``world_global`` is the PandaSet sequence world frame; sensor and
cuboid poses in ``world_global`` do not depend on the rig origin. The raw GPS is kept as poses generic
data.

Extrinsics
^^^^^^^^^^
The static calibration comes from the devkit (``docs/static_extrinsic_calibration.yaml``); each entry
maps Pandar64 points into a sensor frame. Per sequence, the Pandar64 pose in the vehicle frame is
anchored through the front camera's world poses, and camera extrinsics are estimated from each
camera's own world poses, so projections agree with PandaSet's camera poses. Only captures with a
PandaSet timestamp on the camera's trigger grid enter that fit.

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_front** -- 1920x1080, narrow field of view
    2. **camera_front_left**, **camera_front_right**, **camera_left**, **camera_right**,
       **camera_back** -- 1920x1080, wide field of view

The released images are already undistorted, so intrinsics are stored as
:class:`~ncore.data.IdealPinholeCameraModelParameters` with global shutter. Camera timestamps are
locked to the Pandar64 sweep (a per-camera trigger offset of -100 to -19 ms). Some sequences fill a
missing capture with a byte-identical copy of the next one, timestamp included (all cameras of ``054``,
59 of 80 frames; the back camera of ``052``, ``058``, ``062``, ``139``). One frame is stored per distinct
image; copies are counted as duplicates in the camera's ``frame_accounting`` metadata, and distinct
images sharing a timestamp would get a time recovered from the trigger offset.

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top** -- Hesai Pandar64, 360 deg, 10 Hz
    2. **lidar_front** -- Hesai PandarGT, forward-facing

PandaSet ships both lidars' points in world coordinates, motion-compensated per point. Each point is
mapped back into its sensor frame at its own timestamp, so NCore stores raw per-point-time rays (no
structured model). The optional per-point semantic class is stored as frame generic data. PandaSet
repeats a PandarGT sweep in the next frame now and then; such frames are skipped and listed in the
lidar's ``frame_accounting`` and ``skipped_frames`` metadata.

Cuboids
^^^^^^^
Cuboids are stored relative to ``world_global`` with the PandaSet ``uuid`` as track id and the 27
native labels (snake_cased). PandaSet's width/length order and its ``yaw = 0`` facing +y are converted
to the NCore ``BBox3`` convention. The PandarGT-timed duplicate of objects annotated for both lidars is
dropped by default. Each box is stamped at the median capture time of its own lidar's returns (up to
100 ms before the frame time): over all 103 sequences (44,220 box pairs), the along-track offset between the
Pandar64 and the PandarGT box of the same moving object grows with speed times their capture-time difference
(slope 0.92), so the boxes describe the objects at their capture time. ``--cuboid-time lidar-frame``
keeps the old lidar frame stamps.

Two rules keep every track's stamps strictly increasing, as the validator's ``cuboid_track_time`` check
requires:

- **Repeated sweeps.** When a lidar's sweep repeats the previous frame's (same per-point times), that lidar's
  boxes in the frame have no capture time of their own and are dropped (152 boxes in 41 sequences).
- **Sweep seam.** A box stamped at or before its track's previous box is dropped: a box on the Pandar64 seam is
  seen at the end of one sweep and the start of the next, a fraction of a millisecond apart (10 boxes in 4
  sequences).

Both are counted in the cuboid component's ``cuboid_time`` metadata (``dropped_repeated_sweep``,
``dropped_not_after_previous``).

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/pandaset -- \
        --root-dir /path/to/pandaset \
        --output-dir /path/to/output \
        pandaset-v4 \
        --sequence-list $PWD/tools/data_converter/pandaset/valid_scenes.txt

See ``tools/data_converter/pandaset/README.md`` for all options.
