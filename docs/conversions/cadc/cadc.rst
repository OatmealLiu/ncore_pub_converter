.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

CADC Dataset
============

The NCore CADC tool converts the `Canadian Adverse Driving Conditions (CADC) <http://cadcd.uwaterloo.ca/>`_ dataset
into NCore V4 format. The production conversion uses the labelled release at ~3.3 Hz (``--frames labelled``,
``convert_args_ncorev2.txt``); the 10 Hz raw streams inside each drive's label span (``--frames raw10hz``) remain an
unused option that needs the raw release. It reads the CADC files (PNG images, lidar ``.bin``,
NovAtel text records, calibration yaml and ``3d_ann.json``) directly and does not depend on the official devkit.

.. _cadc_data_conventions:

Conventions
-----------

CADC provides 75 labeled winter drives (3 dates) of 50-100 frames at ~3.3 Hz (every third 10 Hz lidar sweep), each
frame with one lidar sweep, eight camera images, one NovAtel GPS/IMU record and 3D cuboids. The raw release holds the
10 Hz streams; ``--frames raw10hz`` converts them from the first to the last label instant, with the labels at their
3.3 Hz instants. One NCore sequence is created per drive, with id ``<date>_<drive>`` (e.g. ``2019_02_27_0033``).
CADC has no radar.

Ego Poses
^^^^^^^^^
Post-processed NovAtel records (latitude, longitude, altitude + undulation, roll, pitch, azimuth) are mapped through
ECEF into a true-north local ENU frame anchored at the first labelled fix of the drive (raw mode: the 100 Hz
post-processed RTK records). The rig is CADC's ``base_link`` (rear-axle centre, x forward, y left, z up) moved
straight down onto the road by the dataset constant of ``tools/data_converter/cadc/rig_origin.json``, recorded in the
sequence meta ``rig_origin`` (0.32 m below ``base_link``; drives 2019_02_27_0045 and 2019_02_27_0046 are known
``rig_road_height`` false failures, reported as ``KNOWN_FAIL``, because their road fits catch snowbanks). The first
labelled rig pose is stored as the static ``world -> world_global`` pose, so
``world_global`` is that local ENU frame. The NovAtel records are kept as poses generic data.

Camera Sensors
^^^^^^^^^^^^^^
    1. **camera_front**, **camera_front_right**, **camera_front_left** -- forward-looking, 1280x1024
    2. **camera_right_front**, **camera_right_back**, **camera_back**, **camera_left_back**,
       **camera_left_front** -- around the vehicle, 1280x1024

The labeled images are treated as undistorted, as the CADC paper states, and intrinsics are stored as
:class:`~ncore.data.IdealPinholeCameraModelParameters` with global shutter (decision of 2026-11-05). This is not
confirmed by the data: a LiDAR-edge check in the image periphery found no camera distorted (8/8 undistorted on drive
2019_02_27_0070, 6 of 16 camera groups undistorted and 10 inconclusive on six low-snow drives), and the raw-identity
check was not run because the raw release is not used; the calibration's plumb_bob
coefficients are kept as provenance in the camera meta data. In raw mode the distorted raw images are undistorted by
the converter into the same geometry. Calibration is read per recording date.

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top** -- Velodyne VLP-32C, 10 Hz (every third sweep labeled)

CADC sweeps are motion-compensated to the frame timestamp, the instant the scan passes the phase-lock angle
(forward). Per-point times are derived from the clockwise azimuth progression (the sweep starts at the cut angle
behind the car) and the points are de-skewed back to raw per-point-time rays (no structured model). Intensity is
already in [0, 1].

Cuboids
^^^^^^^
Cuboids are given per frame in the lidar frame and stored relative to ``rig`` at the frame timestamp. CADC's
``dimensions.x`` is the width and ``dimensions.y`` the length along the heading. Track ids are prefixed with the
sequence id; the 10 CADC labels are kept (snake_cased). Cuboids without lidar points (55% of CADC cuboids) are
dropped by default (``--min-box-points``).

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/cadc -- \
        --root-dir /path/to/cadcd \
        --output-dir /path/to/output \
        cadc-v4 \
        --sequence-list $PWD/tools/data_converter/cadc/valid_scenes.txt \
        --frames labelled

See ``tools/data_converter/cadc/README.md`` for all options.
