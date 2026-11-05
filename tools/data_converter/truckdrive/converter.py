# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TruckDrive to NCore V4 converter."""

from __future__ import annotations

import logging

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, MotionCompensator, PoseInterpolator, se3_inverse
from ncore.impl.data.types import (
    BBox3,
    CuboidTrackObservation,
    IdealPinholeCameraModelParameters,
    LabelSource,
    ShutterType,
)
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from ncore.impl.data_converter.base import FileBasedDataConverter, FileBasedDataConverterConfig
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    extend_pose_timeline,
    label_window_meta,
    longest_label_run,
    points_to_rays,
    restrict_pose_timeline,
    select_sequence_ids,
    unique_increasing,
    write_sequence_meta,
)
from tools.data_converter.truckdrive.utils import (
    AEVA_COL,
    AEVA_DIR,
    AEVA_N_COLUMNS,
    AEVA_REFERENCE_FRAME,
    AEVA_SENSOR_FRAMES,
    BBOX_DIR,
    CAMERA_DIR,
    CAMERA_READOUT_US,
    OUSTER_COL,
    OUSTER_DIR,
    OUSTER_N_COLUMNS,
    POSE_MAX_RESIDUAL_M,
    RADAR_COL,
    RADAR_DIR,
    RADAR_N_COLUMNS,
    RADAR_REFERENCE_FRAME,
    RADAR_SENSOR_FRAMES,
    RIG_FRAME,
    TIME_OFFSET_US,
    SceneArchive,
    TFTree,
    aeva_intensity,
    box_time_lag_us,
    box_to_bbox3_array,
    list_scenes,
    map_class,
    ncore_sensor_id,
    ns_to_us,
    parse_trajectory,
    read_points,
    trim_trajectory,
)


# Sensor data starts up to ~30 ms before the first trajectory pose (cameras, Ouster); pad the sequence
# interval and extrapolate the trajectory into the padding. Data further outside is skipped.
SEQUENCE_INTERVAL_MARGIN_US = 100_000

# Range filters (self returns of the truck)
AEVA_MIN_RANGE_M = 1.0
OUSTER_MIN_RANGE_M = 1.0
RADAR_MIN_RANGE_M = 0.1

# Ouster files that span less than this are 3 ms packets (batches 2-18), not sweeps
OUSTER_MIN_SWEEP_SPAN_NS = 20_000_000

# Track-id fallback: ``id`` is accepted as a track id if consecutive same-id boxes move plausibly
TRACK_ID_MAX_MEDIAN_SPEED_MPS = 15.0

# A scene is trimmed to its longest run of consecutive label instants; shorter runs are not converted
MIN_LABELLED_SECONDS = 10.0
# Sequence interval around the labelled run: just under half a label period before the first instant (the box
# time is the camera readout start), and after the last one at least the camera readout, so the rolling-shutter
# frames of the last labelled sample are complete
LABEL_MARGIN_PERIODS = 0.45
LABEL_MARGIN_AFTER_MIN_US = CAMERA_READOUT_US + 10_000


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class TruckDriveConverter4Config(FileBasedDataConverterConfig):
    """Configuration for TruckDrive to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Aeva per-point timing: "snapshot" stores the (already ego-motion compensated) cloud with every point at
    # the file timestamp; "deskew" decompensates with t = ts + time_offset + aeva_time_shift_ms.
    aeva_time_mode: Literal["snapshot", "deskew"] = "snapshot"
    aeva_time_shift_ms: float = -30.0
    aeva_extra_fields: bool = True
    class_taxonomy: Literal["coarse", "fine"] = "coarse"
    keep_ego_vehicle: bool = False
    # Trajectory sanity (see POSE_MAX_RESIDUAL_M): end poses farther off the smooth trajectory are trimmed, scenes
    # still farther off inside are refused
    max_pose_residual_m: float = POSE_MAX_RESIDUAL_M
    # Convert only the scene's longest run of consecutive label instants (refusing scenes whose run is shorter
    # than min_labelled_seconds), so the whole converted scene is labelled at its label rate
    trim_to_labels: bool = True
    min_labelled_seconds: float = MIN_LABELLED_SECONDS


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class TruckDriveConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting TruckDrive scenes to NCore V4.

    Frames, timing and sensors (verified on the data, see ``tmp_reports``/README for the evidence):

    - Rig / ego poses: ``gt_trajectory.txt`` is the pose of ``lidar_aeva_forward_center_wide`` at the Aeva
      frame timestamps (10 Hz) in a scene-local world frame (not gravity aligned, no geo-reference). The rig is
      the FLU ``velodyne`` frame on the cab (the frame of the 3D boxes):
      ``T_world_rig = T_world_aeva @ T_aeva_velodyne``. The first rig pose is the static
      ``world -> world_global`` anchor. Timestamps are scene-relative; ``TIME_OFFSET_US`` is added. End poses
      more than ``max_pose_residual_m`` off the smooth trajectory are trimmed, and scenes with such poses inside
      are refused (see ``POSE_MAX_RESIDUAL_M``).
    - Extrinsics: static, from the per-scene ROS TF tree (rigs vary between batches).
    - Cameras: 8, 11 or 15 Leopard cameras (3848x2168), images already undistorted -> ideal pinhole from the
      ``CameraInfo`` K. Rolling shutter (top to bottom), frame ``[ts, ts + CAMERA_READOUT_US]``: the file
      timestamp is the readout start and the Aeva frame time (mid readout) is 27.9 ms later.
    - Aeva (7 FMCW units): one joint cloud per frame in the forward-center frame, already ego-motion
      compensated to the file timestamp; split by ``sensor_id`` into one lidar per unit in its own frame. The
      absolute time base of ``time_offset_ns`` could not be verified, so by default the cloud is stored as a
      snapshot at the file timestamp (world geometry exact); ``--aeva-time-mode deskew`` decompensates with an
      assumed shift. Raw per-point fields (incl. ``time_offset_ns``) are kept as frame generic data.
    - Ouster (OS1/OS0-128): raw per-sensor sweeps with per-point time ``file_ts + rel_time``; packet-mode
      batches (3 ms packets) are skipped.
    - Radar (Conti ARS540): joint 20 Hz cloud split by ``sensor_id`` 1-8 into the sensor frames (ids 9/10 have
      no extrinsic and are dropped); all detections at the file timestamp.
    - Cuboids: in the ``velodyne`` (= rig) frame at the Aeva timestamp of the ``sync_key`` minus 27.9 ms (minus
      the median annotation file-name lag in batch 1; see ``box_time_lag_us``), geometric centre, yaw only. Track id = ``<class-id>:<Tracking_ID>``
      (``Tracking_ID`` is numbered per class), falling back to the ``id`` field when it is a stable track id.
    - Labelled part: sequential scenes label a central window only (e.g. 11 s of 16 s at 5 Hz), some just a few
      samples. By default (``trim_to_labels``) only the longest run of consecutive label instants (gap <= 1.5
      label periods) is converted: the interval runs from 0.45 label periods before its first instant to
      max(0.45 periods, camera readout + 10 ms) after its last one, and the poses are interpolated at its
      ends. Scenes whose run is shorter than ``min_labelled_seconds`` are refused. ``label_window`` in the
      sequence meta data records the run and the full scene range.
    """

    def __init__(self, config: TruckDriveConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.aeva_time_mode = config.aeva_time_mode
        self.aeva_time_shift_us = int(round(config.aeva_time_shift_ms * 1000))
        self.aeva_extra_fields = config.aeva_extra_fields
        self.class_taxonomy = config.class_taxonomy
        self.keep_ego_vehicle = config.keep_ego_vehicle
        self.max_pose_residual_m = config.max_pose_residual_m
        self.trim_to_labels = config.trim_to_labels
        self.min_labelled_seconds = config.min_labelled_seconds

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: TruckDriveConverter4Config) -> List[str]:
        """Scene folders with poses, boxes, lidar and cameras, optionally sub-selected."""
        root = UPath(config.root_dir)
        if config.sequence_ids or config.sequence_list:
            # avoid listing all ~3.8k scene folders' zips when an explicit selection is given
            available = sorted(p.name for p in root.iterdir() if p.is_dir())
        else:
            available = list_scenes(root)
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: TruckDriveConverter4Config) -> TruckDriveConverter4:
        return TruckDriveConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single TruckDrive scene to NCore V4 format."""
        archive = SceneArchive(self.root_dir / sequence_id)
        try:
            self._convert_scene(sequence_id, archive)
        finally:
            archive.close()

    def _convert_scene(self, sequence_id: str, archive: SceneArchive) -> None:
        self.logger.info(f"Converting TruckDrive scene {sequence_id}")

        tf = TFTree(archive.read_json("calibrations", "calib_tf_tree_full.json"))

        # --- Trajectory (aeva forward center -> world) -> rig trajectory ------------------
        poses_zip = archive.zip("poses")
        assert poses_zip is not None, f"{sequence_id}: no poses.zip"
        sync_keys, pose_t_ns, T_world_aeva = parse_trajectory(poses_zip.read("gt_trajectory.txt").decode())
        assert len(pose_t_ns) >= 2, f"{sequence_id}: fewer than two trajectory poses"
        # Trim end poses off the smooth trajectory (their sensor data and boxes fall outside the interval and are
        # skipped) and refuse scenes with pose glitches inside
        lo, hi, max_residual = trim_trajectory(
            (pose_t_ns - pose_t_ns[0]) / 1e9, T_world_aeva[:, :3, 3], self.max_pose_residual_m
        )
        if max_residual > self.max_pose_residual_m:
            raise ValueError(
                f"{sequence_id}: a trajectory pose is {max_residual:.2f} m off the smooth trajectory "
                f"(limit {self.max_pose_residual_m} m); scene not converted"
            )
        if lo or hi < len(pose_t_ns):
            self.logger.warning(
                f"Trimmed {lo} leading and {len(pose_t_ns) - hi} trailing trajectory poses "
                f"(> {self.max_pose_residual_m} m off the smooth trajectory)"
            )
            sync_keys, pose_t_ns, T_world_aeva = sync_keys[lo:hi], pose_t_ns[lo:hi], T_world_aeva[lo:hi]
        pose_ts_us = ns_to_us(pose_t_ns)
        aeva_ts_by_sync_key: Dict[int, int] = {int(k): int(t) for k, t in zip(sync_keys, pose_ts_us)}

        T_aeva_rig = tf.transform(RIG_FRAME, AEVA_REFERENCE_FRAME)  # rig -> aeva
        T_world_rig_scene = T_world_aeva @ T_aeva_rig
        pose_timestamps_us = pose_ts_us
        seq_start_us = int(pose_ts_us[0]) - SEQUENCE_INTERVAL_MARGIN_US
        seq_end_us = int(pose_ts_us[-1]) + SEQUENCE_INTERVAL_MARGIN_US

        # --- Boxes and the labelled run ----------------------------------------------------------
        box_frames = self._read_box_frames(archive, aeva_ts_by_sync_key)
        label_window: Optional[Dict[str, Any]] = None
        if self.trim_to_labels:
            run = longest_label_run([ts for ts, boxes in box_frames if boxes])
            if run is None or not run.reaches(self.min_labelled_seconds):
                labelled_s = run.duration_us / 1e6 if run is not None else 0.0
                raise ValueError(
                    f"{sequence_id}: longest run of labelled samples is {labelled_s:.2f} s, shorter than "
                    f"{self.min_labelled_seconds} s; scene not converted"
                )
            margin_before_us = int(LABEL_MARGIN_PERIODS * run.period_us)
            margin_after_us = max(margin_before_us, LABEL_MARGIN_AFTER_MIN_US)
            label_window = label_window_meta(
                run,
                seq_start_us,
                seq_end_us,
                max_label_gap_us=int(1.5 * run.period_us),
                min_labelled_s=self.min_labelled_seconds,
                policy="longest_run",
                margin_before_us=margin_before_us,
                margin_after_us=margin_after_us,
            )
            seq_start_us, seq_end_us = run.first_us - margin_before_us, run.last_us + margin_after_us
            T_world_rig_scene, pose_timestamps_us = restrict_pose_timeline(
                T_world_rig_scene, pose_ts_us, seq_start_us, seq_end_us
            )
            self.logger.info(
                f"Labelled run: {run.instants} instants at {1e6 / max(run.period_us, 1):.1f} Hz, "
                f"{run.duration_us / 1e6:.2f} s of {(label_window['source_interval_us'][1] - label_window['source_interval_us'][0]) / 1e6:.2f} s"
            )
        interval = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        T_world_world_global = T_world_rig_scene[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_world_rig_scene).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, pose_timestamps_us, seq_start_us, interval.end
        )

        # --- Sensors present in this scene -------------------------------------------------
        calibrations_zip = archive.zip("calibrations")
        calibration_files = set(calibrations_zip.namelist()) if calibrations_zip is not None else set()
        camera_names = [
            name
            for name in archive.subfolders("camera", f"{CAMERA_DIR}/")
            if f"camera_leopard_{name}" in tf and f"calib_camera_leopard_{name}.json" in calibration_files
        ]
        camera_ids = self.get_active_camera_ids([ncore_sensor_id(f"camera_leopard_{n}") for n in camera_names])

        aeva_ids = [ncore_sensor_id(f) for f in AEVA_SENSOR_FRAMES.values() if f in tf]
        ouster_names = [n for n in archive.subfolders("lidar", f"{OUSTER_DIR}/") if f"lidar_ouster_{n}" in tf]
        ouster_ids = [ncore_sensor_id(f"lidar_ouster_{n}") for n in ouster_names]
        lidar_ids = self.get_active_lidar_ids(aeva_ids + ouster_ids)

        radar_ids_all = (
            [ncore_sensor_id(f) for f in RADAR_SENSOR_FRAMES.values() if f in tf] if archive.zip("radar") else []
        )
        radar_ids = self.get_active_radar_ids(radar_ids_all)

        # --- Writers ---------------------------------------------------------------------
        component_groups = ComponentGroupAssignments.create(
            camera_ids=camera_ids,
            lidar_ids=lidar_ids,
            radar_ids=radar_ids,
            point_clouds_ids=[],
            camera_labels_ids=[],
            profile=self.component_group_profile,
        )
        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=self.output_dir / sequence_id,
            store_base_name=sequence_id,
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={
                "source_dataset": "truckdrive",
                "truckdrive_scene": sequence_id,
                "truckdrive_batch": int(sequence_id.split("_")[1]),
                "time_offset_us": TIME_OFFSET_US,  # timestamps_us = scene-relative ns / 1000 + time_offset_us
                "world_global": "truckdrive:scene_world",
                **({"label_window": label_window} if label_window is not None else {}),
            },
        )
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "truckdrive:calib_tf_tree_full",
                "egomotion_type": "truckdrive:gt_trajectory",
            },
        )
        intrinsics_writer = store_writer.register_component_writer(
            IntrinsicsComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.intrinsics_component_group,
        )
        masks_writer = store_writer.register_component_writer(
            MasksComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.masks_component_group,
        )
        poses_writer.store_dynamic_pose(
            source_frame_id="rig",
            target_frame_id="world",
            poses=T_rig_world,
            timestamps_us=pose_timestamps_us,
        )
        poses_writer.store_static_pose(
            source_frame_id="world",
            target_frame_id="world_global",
            pose=T_world_world_global,
        )

        # --- Sensors ---------------------------------------------------------------------
        self._decode_cameras(
            archive,
            tf,
            store_writer,
            poses_writer,
            intrinsics_writer,
            masks_writer,
            component_groups,
            camera_ids,
            interval,
        )

        aeva_active = [i for i in aeva_ids if i in lidar_ids]
        if aeva_active:
            self._decode_aeva(
                archive,
                tf,
                store_writer,
                poses_writer,
                component_groups,
                aeva_active,
                T_rig_world,
                pose_timestamps_us,
                interval,
            )

        for name, ouster_id in zip(ouster_names, ouster_ids):
            if ouster_id in lidar_ids:
                self._decode_ouster(
                    archive, tf, store_writer, poses_writer, component_groups, name, ouster_id, interval
                )

        if radar_ids:
            self._decode_radars(archive, tf, store_writer, poses_writer, component_groups, radar_ids, interval)

        self._decode_cuboids(box_frames, store_writer, component_groups, interval, T_rig_world, pose_timestamps_us)

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _frame_ok(frame_ts: Tuple[int, int], last: Optional[Tuple[int, int]], interval: HalfClosedInterval) -> bool:
        """Frame window inside the interval and strictly after the previous frame (start and end)."""
        if frame_ts[0] not in interval or frame_ts[1] not in interval:
            return False
        return last is None or (frame_ts[0] > last[0] and frame_ts[1] > last[1])

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        archive: SceneArchive,
        tf: TFTree,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        interval: HalfClosedInterval,
    ) -> None:
        """Undistorted rolling-shutter pinhole cameras with TF extrinsics.

        A camera without frames in the sequence interval is left out entirely (no pose, intrinsics or component).
        """
        for camera_id in camera_ids:
            name = camera_id[len("camera_") :]
            frame = f"camera_leopard_{name}"

            members = archive.members("camera", f"{CAMERA_DIR}/{name}/images/", ".jpg")
            ts_us = ns_to_us([m[0] for m in members]) if members else np.zeros(0, dtype=np.uint64)
            frames: List[Tuple[int, Tuple[int, int]]] = []
            last: Optional[Tuple[int, int]] = None
            skipped = 0
            for idx in unique_increasing(ts_us).tolist():
                frame_ts = (int(ts_us[idx]), int(ts_us[idx]) + CAMERA_READOUT_US)
                if not self._frame_ok(frame_ts, last, interval):
                    skipped += 1
                    continue
                frames.append((idx, frame_ts))
                last = frame_ts
            if skipped:
                self.logger.warning(f"{camera_id}: skipped {skipped} frames outside the trajectory coverage")
            if not frames:
                self.logger.warning(f"{camera_id}: no frames in the sequence interval, camera left out")
                continue

            calib = archive.read_json("calibrations", f"calib_camera_leopard_{name}.json")
            K = np.asarray(calib["K"], dtype=np.float64).reshape(3, 3)
            poses_writer.store_static_pose(
                source_frame_id=camera_id, target_frame_id="rig", pose=tf.transform(frame, RIG_FRAME).astype(np.float32)
            )
            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id,
                camera_model_parameters=IdealPinholeCameraModelParameters(
                    resolution=np.array([calib["width"], calib["height"]], dtype=np.uint64),
                    shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
                    external_distortion_parameters=None,
                    principal_point=np.array([K[0, 2], K[1, 2]], dtype=np.float32),
                    focal_length=np.array([K[0, 0], K[1, 1]], dtype=np.float32),
                ),
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={
                    "truckdrive_camera": frame,
                    "truckdrive_distortion_model": calib.get("distortion_model"),
                    "readout_us": CAMERA_READOUT_US,
                },
            )
            for idx, frame_ts in tqdm.tqdm(frames, desc=f"Process {camera_id}"):
                _, sync_key, member = members[idx]
                camera_writer.store_frame(
                    image_binary_data=archive.read("camera", member),
                    image_format="jpeg",
                    frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"sync_key": sync_key},
                )

    # -------------------------------------------------------------------------
    # Aeva
    # -------------------------------------------------------------------------

    def _decode_aeva(
        self,
        archive: SceneArchive,
        tf: TFTree,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        aeva_ids: List[str],
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        interval: HalfClosedInterval,
    ) -> None:
        """Split the joint Aeva cloud per unit into its own frame; snapshot or decompensate the timing."""
        sensor_id_of = {ncore_sensor_id(frame): sid for sid, frame in AEVA_SENSOR_FRAMES.items()}
        T_unit_from_ref: Dict[str, np.ndarray] = {}
        compensators: Dict[str, MotionCompensator] = {}
        for lidar_id in aeva_ids:
            T_lidar_rig = tf.transform(lidar_id, RIG_FRAME).astype(np.float32)
            poses_writer.store_static_pose(source_frame_id=lidar_id, target_frame_id="rig", pose=T_lidar_rig)
            T_unit_from_ref[lidar_id] = tf.transform(AEVA_REFERENCE_FRAME, lidar_id)
            compensators[lidar_id] = MotionCompensator.from_sensor_rig(
                sensor_id=lidar_id,
                T_sensor_rig=T_lidar_rig,
                T_rig_worlds=T_rig_world,
                T_rig_worlds_timestamps_us=pose_timestamps_us,
            )
        writers: Dict[str, LidarSensorComponent.Writer] = {}
        last: Dict[str, Tuple[int, int]] = {}
        meta = {
            "sensor_model": "Aeva Aeries II (FMCW)",
            "per_point_time": "unknown" if self.aeva_time_mode == "snapshot" else "assumed",
            "aeva_time_mode": self.aeva_time_mode,
            "aeva_time_shift_us": self.aeva_time_shift_us,
            "intensity": "log1p(reflectivity) / log1p(1e4), clipped",
        }

        members = archive.members("lidar", f"{AEVA_DIR}/", ".bin")
        for t_ns, sync_key, member in tqdm.tqdm(members, desc="Process aeva"):
            ts_us = int(ns_to_us(t_ns))
            if ts_us not in interval:
                continue
            cloud = read_points(archive.read("lidar", member), AEVA_N_COLUMNS, np.float64)
            sensor_column = cloud[:, AEVA_COL["sensor_id"]].astype(np.int64)
            for lidar_id in aeva_ids:
                mask = sensor_column == sensor_id_of[lidar_id]
                if not mask.any():
                    continue
                pts = cloud[mask]
                T = T_unit_from_ref[lidar_id]
                xyz = pts[:, :3] @ T[:3, :3].T + T[:3, 3]  # unit frame, compensated to ts

                offset_us = (pts[:, AEVA_COL["time_offset_ns"]] // 1000).astype(np.int64)
                if self.aeva_time_mode == "deskew":
                    point_ts = (ts_us + offset_us + self.aeva_time_shift_us).astype(np.uint64)
                    frame_ts = (min(int(point_ts.min()), ts_us), max(int(point_ts.max()), ts_us))
                    if not self._frame_ok(frame_ts, last.get(lidar_id), interval):
                        continue
                    xyz = compensators[lidar_id].motion_decompensate_points(
                        sensor_id=lidar_id,
                        xyz_reftime=xyz,
                        timestamp_us=point_ts,
                        frame_start_timestamp_us=frame_ts[0],
                        frame_end_timestamp_us=frame_ts[1],
                        reference_timestamp_us=ts_us,
                    )
                else:
                    point_ts = np.full(len(pts), ts_us, dtype=np.uint64)
                    frame_ts = (ts_us, ts_us)
                    if not self._frame_ok(frame_ts, last.get(lidar_id), interval):
                        continue

                direction, distance_m, keep = points_to_rays(xyz, AEVA_MIN_RANGE_M)
                if not keep.any():
                    continue
                pts = pts[keep]
                generic_data: Dict[str, np.ndarray] = {}
                if self.aeva_extra_fields:
                    generic_data = {
                        "aeva_reflectivity": pts[:, AEVA_COL["reflectivity"]].astype(np.float32),
                        "aeva_intensity": pts[:, AEVA_COL["intensity"]].astype(np.float32),
                        "aeva_velocity": pts[:, AEVA_COL["velocity"]].astype(np.float32),
                        "aeva_velocity_xyz": pts[:, AEVA_COL["vxyz"]].astype(np.float32),
                        "aeva_time_offset_us": offset_us[keep].astype(np.uint32),
                    }

                if lidar_id not in writers:
                    writers[lidar_id] = store_writer.register_component_writer(
                        LidarSensorComponent.Writer,
                        component_instance_name=lidar_id,
                        group_name=component_groups.lidar_component_groups.get(lidar_id),
                        generic_meta_data=meta,
                    )
                writers[lidar_id].store_frame(
                    direction=direction,
                    timestamp_us=point_ts[keep],
                    model_element=None,
                    distance_m=distance_m.reshape(1, -1),
                    intensity=aeva_intensity(pts[:, AEVA_COL["reflectivity"]]).reshape(1, -1),
                    frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                    generic_data=generic_data,
                    generic_meta_data={"sync_key": sync_key},
                )
                last[lidar_id] = frame_ts

    # -------------------------------------------------------------------------
    # Ouster
    # -------------------------------------------------------------------------

    def _decode_ouster(
        self,
        archive: SceneArchive,
        tf: TFTree,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        name: str,
        lidar_id: str,
        interval: HalfClosedInterval,
    ) -> None:
        """Raw Ouster sweeps (per-point time = file ts + rel_time); 3 ms packets are skipped."""
        members = archive.members("lidar", f"{OUSTER_DIR}/{name}/points/", ".bin")
        writer: Optional[LidarSensorComponent.Writer] = None
        last: Optional[Tuple[int, int]] = None
        packets = 0
        for t_ns, sync_key, member in tqdm.tqdm(members, desc=f"Process {lidar_id}"):
            pts = read_points(archive.read("lidar", member), OUSTER_N_COLUMNS, np.float32)
            if len(pts) == 0:
                continue
            rel_ns = pts[:, OUSTER_COL["rel_time_ns"]].astype(np.int64)
            if rel_ns.max() - rel_ns.min() < OUSTER_MIN_SWEEP_SPAN_NS:
                packets += 1
                continue
            direction, distance_m, keep = points_to_rays(pts[:, :3].astype(np.float64), OUSTER_MIN_RANGE_M)
            if not keep.any():
                continue
            point_ts = ns_to_us(t_ns + rel_ns[keep])
            frame_ts = (int(point_ts.min()), int(point_ts.max()))
            if not self._frame_ok(frame_ts, last, interval):
                continue
            if writer is None:
                poses_writer.store_static_pose(
                    source_frame_id=lidar_id,
                    target_frame_id="rig",
                    pose=tf.transform(lidar_id, RIG_FRAME).astype(np.float32),
                )
                writer = store_writer.register_component_writer(
                    LidarSensorComponent.Writer,
                    component_instance_name=lidar_id,
                    group_name=component_groups.lidar_component_groups.get(lidar_id),
                    generic_meta_data={
                        "sensor_model": "Ouster OS1-128" if "forward" in name else "Ouster OS0-128",
                        "intensity": "reflectivity / 255",
                    },
                )
            kept = pts[keep]
            writer.store_frame(
                direction=direction,
                timestamp_us=point_ts,
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=np.clip(kept[:, OUSTER_COL["reflectivity"]] / 255.0, 0.0, 1.0)
                .astype(np.float32)
                .reshape(1, -1),
                frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                generic_data={
                    "ouster_ring": kept[:, OUSTER_COL["ring"]].astype(np.uint8),
                    "ouster_intensity": kept[:, OUSTER_COL["intensity"]].astype(np.float32),
                },
                generic_meta_data={"sync_key": sync_key},
            )
            last = frame_ts
        if packets:
            self.logger.info(f"{lidar_id}: skipped {packets} packet-mode files (not full sweeps)")

    # -------------------------------------------------------------------------
    # Radar
    # -------------------------------------------------------------------------

    def _decode_radars(
        self,
        archive: SceneArchive,
        tf: TFTree,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        radar_ids: List[str],
        interval: HalfClosedInterval,
    ) -> None:
        """Split the joint radar cloud per sensor (ids 1-8) into the sensor frames.

        A radar is registered with its first frame, so one without detections in the sequence interval is left out.
        """
        sensor_id_of = {ncore_sensor_id(frame): sid for sid, frame in RADAR_SENSOR_FRAMES.items()}
        T_unit_from_ref = {
            radar_id: tf.transform(RADAR_REFERENCE_FRAME, RADAR_SENSOR_FRAMES[sensor_id_of[radar_id]])
            for radar_id in radar_ids
        }
        writers: Dict[str, RadarSensorComponent.Writer] = {}

        last: Dict[str, Tuple[int, int]] = {}
        for t_ns, sync_key, member in tqdm.tqdm(
            archive.members("radar", f"{RADAR_DIR}/", ".bin"), desc="Process radar"
        ):
            ts_us = int(ns_to_us(t_ns))
            if ts_us not in interval:
                continue
            cloud = read_points(archive.read("radar", member), RADAR_N_COLUMNS, np.float64)
            sensor_column = cloud[:, RADAR_COL["sensor_id"]].astype(np.int64)
            for radar_id in radar_ids:
                det = cloud[sensor_column == sensor_id_of[radar_id]]
                if not len(det):
                    continue
                T = T_unit_from_ref[radar_id]
                direction, distance_m, keep = points_to_rays(det[:, :3] @ T[:3, :3].T + T[:3, 3], RADAR_MIN_RANGE_M)
                frame_ts = (ts_us, ts_us)
                if not keep.any() or not self._frame_ok(frame_ts, last.get(radar_id), interval):
                    continue
                det = det[keep]
                if radar_id not in writers:
                    poses_writer.store_static_pose(
                        source_frame_id=radar_id,
                        target_frame_id="rig",
                        pose=tf.transform(RADAR_SENSOR_FRAMES[sensor_id_of[radar_id]], RIG_FRAME).astype(np.float32),
                    )
                    writers[radar_id] = store_writer.register_component_writer(
                        RadarSensorComponent.Writer,
                        component_instance_name=radar_id,
                        group_name=component_groups.radar_component_groups.get(radar_id),
                        generic_meta_data={"sensor_model": "Continental ARS540"},
                    )
                writers[radar_id].store_frame(
                    direction=direction,
                    timestamp_us=np.full(len(det), ts_us, dtype=np.uint64),
                    distance_m=distance_m.reshape(1, -1),
                    frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                    generic_data={
                        "radial_velocity_m_s": det[:, RADAR_COL["rangerate"]].astype(np.float32),
                        "rcs_dBsm": det[:, RADAR_COL["rcs"]].astype(np.float32),
                        "amplitude": det[:, RADAR_COL["amplitude"]].astype(np.float32),
                        "detection_id": det[:, RADAR_COL["detection_id"]].astype(np.int32),
                        "velocity_xyz": det[:, RADAR_COL["vxyz"]].astype(np.float32),
                        "velocity0_xyz": det[:, RADAR_COL["vxyz0"]].astype(np.float32),
                    },
                    generic_meta_data={"sync_key": sync_key},
                )
                last[radar_id] = frame_ts

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _read_box_frames(
        self, archive: SceneArchive, aeva_ts_by_sync_key: Dict[int, int]
    ) -> List[Tuple[int, List[Tuple[Dict, str, np.ndarray]]]]:
        """``(box time, kept boxes)`` per annotation file of a sync key with a trajectory pose, in time order.

        Boxes are in the rig (``velodyne``) frame at the Aeva timestamp of their sync key minus the scene's box time
        lag (``box_time_lag_us``: 27.9 ms, or the median annotation file-name lag where those lags are irregular, as
        in batch 1). Kept boxes: a mapped (not DontCare / ego) class and valid 3D. Annotations of sync keys without a
        trajectory pose are skipped.
        """
        frames: List[Tuple[int, List[Tuple[Dict, str, np.ndarray]]]] = []
        members = archive.members("annotations", f"{BBOX_DIR}/", ".json")
        posed = [m for m in members if m[1] in aeva_ts_by_sync_key]
        missing_pose = len(members) - len(posed)
        file_lags_us = [aeva_ts_by_sync_key[k] - int(ns_to_us(t)) for t, k, _ in posed]
        lag_us = box_time_lag_us(file_lags_us)
        if posed:
            self.logger.info(
                f"Boxes at the Aeva timestamp - {lag_us} us (annotation file-name lags "
                f"{np.percentile(file_lags_us, 5):.0f}..{np.percentile(file_lags_us, 95):.0f} us)"
            )
        for _, sync_key, member in posed:
            ts_us = aeva_ts_by_sync_key[sync_key] - lag_us
            raw: Any = archive.read_json("annotations", member)
            if isinstance(raw, dict):
                raw = list(raw.values())
            objects = cast(List[Dict[str, Any]], [o for o in raw if isinstance(o, dict)])
            boxes = []
            for obj in objects:
                class_id = map_class(str(obj.get("class-id", "")), self.class_taxonomy, self.keep_ego_vehicle)
                bbox = box_to_bbox3_array(obj) if class_id is not None else None
                if class_id is not None and bbox is not None:
                    boxes.append((obj, class_id, bbox))
            frames.append((ts_us, boxes))
        if missing_pose:
            self.logger.warning(f"Skipped {missing_pose} annotation files without a trajectory pose")
        return sorted(frames, key=lambda f: f[0])

    def _decode_cuboids(
        self,
        box_frames: List[Tuple[int, List[Tuple[Dict, str, np.ndarray]]]],
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        interval: HalfClosedInterval,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
    ) -> None:
        """Store the boxes of the annotation files inside the sequence interval (see ``_read_box_frames``)."""
        frames = [(ts_us, boxes) for ts_us, boxes in box_frames if ts_us in interval]
        outside = sum(len(boxes) for ts_us, boxes in box_frames if ts_us not in interval)
        if outside:
            # expected when the scene is trimmed to its labelled run
            log = self.logger.info if self.trim_to_labels else self.logger.warning
            log(f"Skipped {outside} boxes outside the sequence time range")

        use_id_as_track = self._id_is_stable_track(frames, T_rig_world, pose_timestamps_us)

        observations: List[CuboidTrackObservation] = []
        for ts_us, boxes in frames:
            for obj, class_id, bbox in boxes:
                if obj.get("Tracking_ID") is not None:
                    # Tracking_ID is numbered per raw class (the ``id`` field reads "<class-id>:<Tracking_ID>"),
                    # so it must be qualified by the class to identify one object
                    track_id = f"{obj.get('class-id')}:{obj['Tracking_ID']}"
                elif use_id_as_track:
                    track_id = str(obj.get("id"))
                else:
                    track_id = f"{ts_us}:{obj.get('id')}"
                observations.append(
                    CuboidTrackObservation(
                        track_id=track_id,
                        class_id=class_id,
                        timestamp_us=ts_us,
                        reference_frame_id="rig",
                        reference_frame_timestamp_us=ts_us,
                        bbox3=BBox3.from_array(bbox),
                        source=LabelSource.EXTERNAL,
                    )
                )

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(observations)
            self.logger.info(f"Stored {len(observations)} cuboid observations")
        else:
            self.logger.info("No cuboid annotations found")

    def _id_is_stable_track(
        self,
        frames: List[Tuple[int, List[Tuple[Dict, str, np.ndarray]]]],
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
    ) -> bool:
        """Whether the ``id`` field can stand in for ``Tracking_ID`` (boxes without it, e.g. batch 23).

        Consecutive same-``id`` boxes must move plausibly in the world frame; non-sequentially labelled batches
        re-use ``id`` for unrelated objects.
        """
        untracked = [
            (ts, obj, bbox) for ts, boxes in frames for obj, _, bbox in boxes if obj.get("Tracking_ID") is None
        ]
        if not untracked:
            return False
        interpolator = PoseInterpolator(T_rig_world.astype(np.float64), pose_timestamps_us)
        tracks: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)
        for ts, obj, bbox in untracked:
            T = interpolator.interpolate_to_timestamps(np.array([ts]), dtype=np.float64)[0]
            tracks[str(obj.get("id"))].append((ts, T[:3, :3] @ bbox[:3].astype(np.float64) + T[:3, 3]))
        speeds = []
        for observations in tracks.values():
            observations.sort(key=lambda o: o[0])
            for (t0, p0), (t1, p1) in zip(observations, observations[1:]):
                if t1 > t0:
                    speeds.append(np.linalg.norm(p1 - p0) / ((t1 - t0) * 1e-6))
        stable = bool(speeds) and float(np.median(speeds)) < TRACK_ID_MAX_MEDIAN_SPEED_MPS
        self.logger.info(
            f"Boxes without Tracking_ID: using {'`id`' if stable else 'per-observation ids'} as track id "
            f"(median implied speed {np.median(speeds) if speeds else float('nan'):.1f} m/s)"
        )
        return stable


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="truckdrive-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="TruckDrive scene folder name(s) to convert, e.g. scene_28_1 (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one scene id per line (e.g. tools/data_converter/truckdrive/valid_scenes.txt)",
)
@click.option(
    "--store-type",
    type=click.Choice(["itar", "directory"], case_sensitive=False),
    default="itar",
    show_default=True,
    help="Output store type",
)
@click.option(
    "component_group_profile",
    "--profile",
    type=click.Choice(["default", "separate-sensors", "separate-all"], case_sensitive=False),
    default="separate-sensors",
    show_default=True,
    help="Output profile for component group assignment",
)
@click.option(
    "store_sequence_meta",
    "--sequence-meta/--no-sequence-meta",
    default=True,
    help="Generate sequence meta-data JSON?",
)
@click.option(
    "--aeva-time-mode",
    type=click.Choice(["snapshot", "deskew"], case_sensitive=False),
    default="snapshot",
    show_default=True,
    help="Aeva per-point timing: 'snapshot' keeps the compensated cloud at the file timestamp (time base of "
    "time_offset_ns is unverified); 'deskew' decompensates with t = ts + time_offset + --aeva-time-shift-ms",
)
@click.option(
    "--aeva-time-shift-ms",
    type=float,
    default=-30.0,
    show_default=True,
    help="Assumed shift of the Aeva time_offset base relative to the file timestamp (deskew mode only; the "
    "median of per-scene estimates, which range from about -70 to +20 ms)",
)
@click.option(
    "aeva_extra_fields",
    "--aeva-extra-fields/--no-aeva-extra-fields",
    default=True,
    help="Store raw Aeva per-point fields (reflectivity, intensity, velocity, time offset) as frame generic data",
)
@click.option(
    "--class-taxonomy",
    type=click.Choice(["coarse", "fine"], case_sensitive=False),
    default="coarse",
    show_default=True,
    help="Cuboid class ids: the 9 coarse devkit classes or the snake_cased fine-grained class-id",
)
@click.option(
    "keep_ego_vehicle",
    "--keep-ego-vehicle/--drop-ego-vehicle",
    default=False,
    help="Keep the recording truck's own cab / trailer boxes (as ego_cab / ego_trailer)",
)
@click.option(
    "--max-pose-residual-m",
    type=float,
    default=POSE_MAX_RESIDUAL_M,
    show_default=True,
    help="Trim end trajectory poses farther than this off the smooth trajectory; refuse scenes with such poses inside",
)
@click.option(
    "trim_to_labels",
    "--trim-to-labels/--no-trim-to-labels",
    default=True,
    show_default=True,
    help="Convert only the longest run of consecutive labelled samples (shorter runs than "
    "--min-labelled-seconds are refused), so the converted sequence is labelled throughout",
)
@click.option(
    "--min-labelled-seconds",
    type=float,
    default=MIN_LABELLED_SECONDS,
    show_default=True,
    help="Minimum duration of the labelled run with --trim-to-labels",
)
@click.pass_context
def truckdrive_v4(ctx, sequence_ids, **kwargs):
    """TruckDrive conversion (V4 format)"""

    config = TruckDriveConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    TruckDriveConverter4.convert(config)
