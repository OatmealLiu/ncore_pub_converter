.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

TruckDrive Dataset
==================

The NCore TruckDrive tool converts `TruckDrive <https://torc-ai.github.io/TruckDrive>`_ scenes (Torc
Robotics, long-range highway trucking) into NCore V4 format. It reads the per-scene zip archives directly,
without extracting them, and does not depend on the TruckDrive devkit.

.. _truckdrive_data_conventions:

Conventions
-----------

TruckDrive scenes are 15-25 s long. Rigs differ between recording batches (8, 11 or 15 cameras, Ouster
sweeps or packets, radar in about 40% of the scenes), so sensors are enumerated per scene from the archives
and the per-scene ROS TF tree. Timestamps are relative to the first sample of a scene; NCore timestamps
add a 1 s offset (``time_offset_us`` in the sequence meta data).

Sensor Set
^^^^^^^^^^
The 2.0 conversion (``--sensor-set cams11_aeva7_ouster3``, arguments in ``convert_args_ncorev2.txt``) covers the
103 scenes of ``ego_labelled_scenes.txt`` (batches 28-44) and writes exactly 21 sensors in every scene: the 11
cameras common to the 11- and 15-camera batches, the 7 Aeva units and the 3 Ouster units. The other cameras and
the radars are not written. A scene is converted only if each of the 21 sensors has at least 95 % of the frames
expected at its period in the clip (Ouster: full sweeps at 100 ms; batches 2-18 record only 3 ms Ouster packets)
and if the truck's own cab and trailer (``ego_cab``, ``ego_trailer``) are each labelled at 95 % of the label
instants, since downstream exports remove the truck's LiDAR self-returns with these boxes. Of the 103 scenes,
``scene_35_22`` fails the coverage rule (its ``sideward_right`` Ouster covers 0.224 of the clip) and ``scene_41_3``
is excluded for its labels (vehicle boxes 6.5-7 m below the road, ``bad_labels``), which leaves 101 scenes.
``scene_28_9`` is skipped because its ``sideward_left`` Ouster fails the per-clip time-base check (``ouster_time``),
so 100 scenes are converted. The check excludes the truck's own cab and trailer by their labelled boxes at each
instant; units it cannot measure in a clip (few vertical surfaces facing along track, or a truck below 5 m/s) are
accepted because every unit passes per recording batch. The inventory's label-sanity rule (tracks labelled more
than 1.5 m below the road with no LiDAR return) is reported but not applied: on the elevated roads of batches 41-44
it mostly flags vehicles on a lower road or under the deck (decisions of 2026-11-06). Each scene is written to
a staging folder, checked and then moved into place. Every attempted scene gets a done marker
(``_done/<scene>.json``); skipped scenes are listed with their reason and the coverage of each sensor or the ego
shares in ``skipped_scenes.tsv``. Without ``--sensor-set`` every sensor found is written.

Ego Poses
^^^^^^^^^
``gt_trajectory.txt`` is the pose of the forward-center Aeva lidar at the 10 Hz Aeva timestamps. The source
rig is the FLU ``velodyne`` frame on the cab (the frame of the 3D boxes). The stored rig is moved to the road
below the TF ``base_link`` (plausibly the rear-axle centre), with the ``velodyne`` axes kept; the offset is
recorded per scene in the sequence meta ``rig_origin`` and ``--rig-origin source`` keeps the ``velodyne``
rig. The axle height (``base_link`` above the road) is one constant, 0.56 m, measured on the 101 converted scenes
(IQR 0.027 m, every batch within 0.025 m). The first rig pose is stored as the static ``world -> world_global`` pose, so ``world_global`` is the
scene-local world frame (not gravity aligned, no geo-reference).

The released trajectories contain glitches: 253 scenes start or end with 1-10 poses 0.5-5 m off the smooth
trajectory, and 97 have 0.5-4 m glitches inside. End poses more than 0.5 m off a local quadratic fit are
trimmed (with the sensor data and boxes outside the remaining interval); scenes with such poses inside are not
converted (``excluded_scenes.txt``). 54 more scenes are excluded because their static boxes (traffic signs, road
obstructions) do not stay in place in the world (90th percentile of their deviation from the track position
above 2 m, against ~0.6 m in a typical scene): broken trajectories or track ids reused for different objects.
Another 631 scenes are excluded for annotation quality: static boxes within 50 m of the truck deviating from their
track position by more than 0.5 m (90th percentile), any track id reused for a different object (a jump of more
than 5 m at over 60 m/s), or fewer than 40 % of the near boxes holding lidar points.

Labelled Part
^^^^^^^^^^^^^
Sequential scenes label a fixed central window only (64-77 % of the scene, e.g. 55 of ~80 samples at 5 Hz in
batches 2-10), and some just a few samples. Only the longest run of consecutive label instants is converted:
the sequence interval runs from 0.45 label periods before its first instant to max(0.45 periods, camera
readout + 10 ms) after its last one, and the poses are interpolated at its ends, so a converted scene is
labelled from start to end at its label rate (5 or 10 Hz). Scenes whose run is shorter than 10 s are not
converted (112 scenes). This leaves 645 of the 1,539 sequentially labelled train / val scenes;
``excluded_scenes.txt`` lists the others with the measurement. ``label_window`` in the sequence meta data
records the run and the full scene range.

Camera Sensors
^^^^^^^^^^^^^^
Leopard AR0820 cameras, 3848x2168. The images are already undistorted, so intrinsics are stored as
:class:`~ncore.data.IdealPinholeCameraModelParameters`. The cameras use a rolling shutter (top to bottom):
the file timestamp is the readout start and the dataset's reference time (the Aeva frame time) is 27.9 ms
later, so each frame spans ``[ts, ts + 55.8 ms]``. The black border caps left by the provider's undistortion
(about 16 % of a wide, 5 % of a medium and 1 % of a narrow image) are stored as the camera mask ``invalid``
(255 = no image content).

LiDAR Sensors
^^^^^^^^^^^^^
    1. **lidar_aeva_<position>** -- 7 Aeva FMCW lidars, 10 Hz
    2. **lidar_ouster_<position>** -- Ouster OS1-128 (forward) and OS0-128 (sides), 10 Hz

The Aeva lidars are released as one joint cloud per frame, already ego-motion compensated to the file
timestamp; the cloud is split per unit into each unit's own frame. The absolute time base of the per-point
time offsets is not documented and could not be determined reliably from the data, so by default the cloud
is stored as a snapshot at the file timestamp (world geometry exact; the returns on traffic-sign plates do
not move with their time offset, which confirms the compensation); an opt-in mode decompensates with an
assumed time shift. Raw per-point Aeva fields (reflectivity, velocity, time offset) are kept as frame generic
data. Ouster sweeps are raw, with per-point time = file timestamp + ``rel_time``. A per-clip check against the Aeva
snapshots on vertical structures facing along track (fail closed; an injected one-sweep shift is detected) finds no
unit a sweep off: every unit and batch has its best shift at 0 or +10 ms, so no shift is applied. Clips that fail
the per-clip check are skipped, not shifted.
Packet-mode batches are skipped.

Radar Sensors
^^^^^^^^^^^^^
The joint Continental ARS540 cloud (20 Hz) is split by sensor id into the eight calibrated radars; the two
radars without an extrinsic are dropped.

Cuboids
^^^^^^^
Boxes are stored in the ``rig`` frame at the Aeva timestamp of their ``sync_key`` minus 27.9 ms (minus the
scene's median annotation file-name lag, about 11 ms, in batch 1, whose file times cycle): although the
annotations carry the Aeva-time pose, at highway speed their geometry matches the lidar only that much
earlier. The track id is ``<class-id>:<Tracking_ID>`` (``Tracking_ID`` is numbered per class). 2D-only objects
and DontCare classes are skipped. The recording truck's own cab and trailer are skipped by default; the 2.0
conversion keeps them as the tracks ``ego_cab`` and ``ego_trailer`` (one box per sample each). Class ids are
the 9 coarse devkit classes or, optionally, the fine-grained ``class-id``. Vehicle tracks with template-sized
boxes can be reclassified as ``unknown_vehicle`` (``template_dims.tsv``, empty until reviewed).

Usage
-----

.. code-block:: bash

    bazel run //tools/data_converter/truckdrive -- \
        --root-dir /path/to/TruckDrive/TruckDrive \
        --output-dir /path/to/output \
        truckdrive-v4 \
        --sequence-list $PWD/tools/data_converter/truckdrive/ego_labelled_scenes.txt \
        $(cat tools/data_converter/truckdrive/convert_args_ncorev2.txt)

See ``tools/data_converter/truckdrive/README.md`` for all options. TruckDrive is released under the Torc
Robotics Non-Commercial License v1.0; see the converter's ``NOTICE`` for the required attribution.
