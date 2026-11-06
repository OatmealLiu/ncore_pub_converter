.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

CADC-clear Dataset
==================

The NCore CADC-clear tool converts CADC-clear, the clear-weather extension of the `Canadian Adverse Driving Conditions
(CADC) <http://cadcd.uwaterloo.ca/>`_ dataset published by the WISE Lab on Segments.ai (CADC+), into NCore V4 format.
It reads a downloaded release (``release.json``, ``asset-map.json`` and the asset files) directly. CADC-clear is
recorded with the CADC vehicle, sensors and calibration and is converted the same way as :doc:`../cadc/cadc`, into
its own dataset; the validation split (15 drives) is used for validation.

Conventions
-----------

One NCore sequence is created per drive (``<date>_<drive>``). Every released frame is converted; frames are 100, 200
or 300 ms apart depending on the drive, and every frame carries 3D cuboids.

Ego Poses
^^^^^^^^^
The release gives the LiDAR pose of each frame. Its attitude is CADC's NovAtel attitude (true north); its positions are
UTM grid positions relative to the first fix, as in the CADC devkit, which differ from a true-north ENU frame by the
grid convergence (about 0.3 deg) and the UTM scale. The converter turns the positions back to true north about the
first fix (rotation by -0.31 deg, division by 0.99957; residual at most 0.02 deg), so static points keep their place
over a drive, and records this as ``cadc_plus_grid_correction``. The boxes are moved into the rig frame with the
released pose of their frame. The rig is CADC's ``base_link`` moved down onto the road by 0.32 m.

Camera Sensors
^^^^^^^^^^^^^^
The eight CADC cameras (1280x1024) with :class:`~ncore.data.IdealPinholeCameraModelParameters` from the released
``K``, as for CADC; images are stored at the frame timestamp.

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_top** -- Velodyne VLP-32C; sweeps motion-compensated to the frame timestamp, de-skewed as for CADC.

Cuboids
^^^^^^^
World-frame boxes are moved into the rig frame of their frame with that frame's ego pose and stored relative to
``rig`` with their full rotation. Each box records whether it is a keyframe or interpolated, and whether its track
was corrected, in ``source_version``.

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/cadc_clear -- \
        --root-dir /path/to/cadc_raw/cadc_clear \
        --output-dir /path/to/output \
        cadc-clear-v4 \
        --sequence-list $PWD/tools/data_converter/cadc_clear/valid_scenes.txt

See ``tools/data_converter/cadc_clear/README.md`` for all options.
