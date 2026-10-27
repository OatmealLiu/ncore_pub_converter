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

"""KITTI-360 to NCore V4 converter."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, PoseInterpolator, se3_inverse
from ncore.impl.data.types import (
    BBox3,
    CameraModelParameters,
    CuboidTrackObservation,
    IdealPinholeCameraModelParameters,
    LabelSource,
    OpenCVFisheyeCameraModelParameters,
    ShutterType,
)
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from ncore.impl.data_converter.base import FileBasedDataConverter, FileBasedDataConverterConfig
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    extend_pose_timeline,
    points_to_rays,
    select_sequence_ids,
    write_sequence_meta,
)
from tools.data_converter.kitti360.utils import (
    CAMERA_MAP,
    FISHEYE_CAMERA_MAP,
    LIDAR_ID,
    OXTS_FIELD_NAMES,
    T_POSE_RIG,
    VELODYNE_SWEEP_US,
    box_to_bbox3_array,
    class_id_from_name,
    crop_trajectory,
    fit_opencv_fisheye_to_mei,
    list_frame_indices,
    list_sequences,
    plausible_pose_mask,
    read_boxes,
    read_calib_cam_to_pose,
    read_calib_cam_to_velo,
    read_mei_yaml,
    read_oxts_rows,
    read_perspective_calibration,
    read_poses,
    read_timestamps_us,
    read_velodyne_scan,
    velodyne_point_timestamps_us,
)


# Drop degenerate returns only (the nearest Velodyne returns are at ~1.8 m).
MIN_RANGE_M = 0.1


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class Kitti360Converter4Config(FileBasedDataConverterConfig):
    """Configuration for KITTI-360 to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Convert at most this many frames (from the first posed frame on); None converts the full sequence.
    max_frames: Optional[int] = None
    # Box set: "train" (detection classes are identical in "train_full", which only adds stuff classes).
    bbox_set: Literal["train", "train_full"] = "train"
    # Static boxes are emitted for frames inside their visibility window and within this ego distance.
    static_box_radius_m: float = 80.0
    # Keep the raw per-frame OXTS rows as poses generic data.
    store_oxts: bool = True
    # Convert the MEI fisheyes (image_02 / image_03) as OpenCV fisheye cameras (fitted model).
    fisheye: bool = True


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class Kitti360Converter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting KITTI-360 sequences to NCore V4.

    Frames and sensors (verified on the data):

    - Rig / ego poses: ``data_poses/<seq>/poses.txt`` gives the GPS/IMU pose (x forward, y right, z down)
      in the KITTI-360 world for a subset of frames, at the frame's Velodyne timestamp. It is re-axed to
      the NCore rig (x forward, y left, z up). Implausible pose rows (down axis tilted > 30 deg, e.g. the
      first row of ``2013_05_28_drive_0004_sync``) are dropped. Only frames inside the posed range are
      converted. The first rig pose is the static ``world -> world_global`` anchor, so ``world_global``
      is the KITTI-360 world frame.
    - Cameras: the two rectified perspective cameras (``image_00`` / ``image_01``, PNG) with ideal pinhole
      intrinsics from ``P_rect_0x``; the extrinsic of the *rectified* camera is
      ``calib_cam_to_pose @ inv(R_rect_0x)`` (py123d kitti360_parser.py:368-405). Global shutter, frame
      time from each camera's ``timestamps.txt``. The MEI fisheyes (``image_02`` / ``image_03``, mirror
      parameter xi > 2, i.e. > 180 deg field of view) have no NCore model; an OpenCV fisheye model fitted
      to their radial MEI projection is stored instead (sub-pixel up to the image corners).
    - Lidar: the Velodyne HDL-64E, raw (not motion-compensated), extrinsic
      ``calib_cam_to_pose(image_00) @ inv(calib_cam_to_velo)`` (py123d kitti360_helper.py:254-276).
      The timestamp is the camera trigger time when the scanner faces forward, half-way through a
      clockwise revolution starting at the rear; per-point times follow from the azimuth (as in the
      KITTI Raw converter). No structured model (``model_element=None``). Intensity is already in [0, 1].
    - Cuboids: world-frame boxes from ``data_3d_bboxes``, stored relative to ``world_global`` with full
      rotation. Dynamic objects carry one box per frame; static objects one box per sequence, emitted for
      every converted frame inside the object's ``[start_frame, end_frame]`` window and within
      ``static_box_radius_m`` of the ego. Only the 19 box-detection classes are kept.
    """

    def __init__(self, config: Kitti360Converter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.max_frames = config.max_frames
        self.bbox_set = config.bbox_set
        self.static_box_radius_m = config.static_box_radius_m
        self.store_oxts = config.store_oxts
        self.fisheye = config.fisheye

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: Kitti360Converter4Config) -> List[str]:
        """Sequences with raw 2D / 3D data, poses and 3D boxes, optionally sub-selected."""
        available = list_sequences(UPath(config.root_dir))
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: Kitti360Converter4Config) -> Kitti360Converter4:
        return Kitti360Converter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single KITTI-360 sequence to NCore V4 format."""
        root = self.root_dir
        self.logger.info(f"Converting KITTI-360 sequence {sequence_id}")

        # --- Frame timestamps + poses ----------------------------------------------------
        lidar_dir = root / "data_3d_raw" / sequence_id / "velodyne_points"
        frame_ts_us = read_timestamps_us(lidar_dir / "timestamps.txt")

        pose_frames, T_world_pose = read_poses(root / "data_poses" / sequence_id / "poses.txt")
        plausible = plausible_pose_mask(T_world_pose) & (pose_frames < len(frame_ts_us))
        if not plausible.all():
            self.logger.warning(
                f"Dropped {int((~plausible).sum())} implausible pose rows (frames {pose_frames[~plausible][:5]})"
            )
        pose_frames, T_world_pose = pose_frames[plausible], T_world_pose[plausible]
        pose_ts_us = frame_ts_us[pose_frames]
        increasing = np.concatenate([[True], np.diff(pose_ts_us) > 0])
        pose_frames, T_world_pose, pose_ts_us = (
            pose_frames[increasing],
            T_world_pose[increasing],
            pose_ts_us[increasing],
        )
        assert len(pose_frames) >= 2, "Need at least two valid poses"

        first_frame = int(pose_frames[0])
        last_frame = int(pose_frames[-1])
        if self.max_frames is not None:
            last_frame = min(last_frame, first_frame + self.max_frames - 1)

        def in_range(frames: List[int]) -> List[int]:
            return [f for f in frames if first_frame <= f <= last_frame]

        # --- Active sensors + their frames -----------------------------------------------
        all_cameras = {**CAMERA_MAP, **(FISHEYE_CAMERA_MAP if self.fisheye else {})}
        camera_ids = self.get_active_camera_ids(list(all_cameras))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])

        lidar_frames = in_range(list_frame_indices(lidar_dir / "data", ".bin")) if lidar_ids else []
        camera_frames: Dict[str, List[int]] = {}
        camera_ts_us: Dict[str, np.ndarray] = {}
        for camera_id in camera_ids:
            cam_dir = root / "data_2d_raw" / sequence_id / all_cameras[camera_id]
            image_subdir = "data_rect" if camera_id in CAMERA_MAP else "data_rgb"
            camera_frames[camera_id] = in_range(list_frame_indices(cam_dir / image_subdir, ".png"))
            camera_ts_us[camera_id] = read_timestamps_us(cam_dir / "timestamps.txt")

        # --- Sequence time interval -------------------------------------------------------
        half_sweep = VELODYNE_SWEEP_US // 2
        bounds: List[int] = []
        if lidar_frames:
            bounds += [int(frame_ts_us[lidar_frames[0]]) - half_sweep, int(frame_ts_us[lidar_frames[-1]]) + half_sweep]
        for camera_id, frames in camera_frames.items():
            if frames:
                bounds += [int(camera_ts_us[camera_id][frames[0]]), int(camera_ts_us[camera_id][frames[-1]])]
        assert bounds, f"No sensor frames within the posed range of {sequence_id}"
        seq_start_us, seq_end_us = min(bounds), max(bounds)
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Rig trajectory (re-anchored at the first rig pose) ----------------------------
        T_world_rig_k360, pose_timestamps_us = crop_trajectory(
            T_world_pose @ T_POSE_RIG, pose_ts_us.astype(np.uint64), seq_start_us, sequence_timestamp_interval_us.end
        )
        T_world_world_global = T_world_rig_k360[0].copy()
        T_world_global_world = se3_inverse(T_world_world_global)
        T_rig_world = (T_world_global_world @ T_world_rig_k360).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, pose_timestamps_us, seq_start_us, sequence_timestamp_interval_us.end
        )

        # --- Calibration --------------------------------------------------------------------
        calib_dir = root / "calibration"
        cam_to_pose = read_calib_cam_to_pose(calib_dir / "calib_cam_to_pose.txt")
        T_cam00_velo = read_calib_cam_to_velo(calib_dir / "calib_cam_to_velo.txt")
        perspective = read_perspective_calibration(calib_dir / "perspective.txt")
        T_rig_pose = se3_inverse(T_POSE_RIG)
        T_lidar_rig = (T_rig_pose @ cam_to_pose["image_00"] @ se3_inverse(T_cam00_velo)).astype(np.float32)

        # --- Writers ------------------------------------------------------------------------
        component_groups = ComponentGroupAssignments.create(
            camera_ids=camera_ids,
            lidar_ids=lidar_ids,
            radar_ids=[],
            point_clouds_ids=[],
            camera_labels_ids=[],
            profile=self.component_group_profile,
        )

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=self.output_dir / sequence_id,
            store_base_name=sequence_id,
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={
                "source_dataset": "kitti360",
                "kitti360_sequence": sequence_id,
                "kitti360_frame_range": [first_frame, last_frame],
                "world_global": "kitti360:world",
            },
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "kitti360:calibration",
                "egomotion_type": "kitti360:data_poses",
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
        if self.store_oxts:
            self._store_oxts(sequence_id, poses_writer, first_frame, last_frame)

        # --- Sensors ------------------------------------------------------------------------
        if lidar_ids:
            self._decode_lidar(
                lidar_dir=lidar_dir,
                frames=lidar_frames,
                frame_ts_us=frame_ts_us,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_lidar_rig=T_lidar_rig,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            sequence_id=sequence_id,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            camera_frames=camera_frames,
            camera_ts_us=camera_ts_us,
            cam_to_pose=cam_to_pose,
            perspective=perspective,
            calib_dir=calib_dir,
            T_rig_pose=T_rig_pose,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            sequence_id=sequence_id,
            store_writer=store_writer,
            component_groups=component_groups,
            frame_ts_us=frame_ts_us,
            first_frame=first_frame,
            last_frame=last_frame,
            T_rig_world=T_rig_world,
            pose_timestamps_us=pose_timestamps_us,
            T_world_global_world=T_world_global_world,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        # --- Finalize -----------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # OXTS
    # -------------------------------------------------------------------------

    def _store_oxts(self, sequence_id: str, poses_writer: PosesComponent.Writer, first: int, last: int) -> None:
        """Keep the raw 30-field OXTS rows of the converted frame range as poses generic data."""
        oxts_dir = self.root_dir / "data_poses" / sequence_id / "oxts"
        if not (oxts_dir / "timestamps.txt").exists():
            return
        oxts_ts_us = read_timestamps_us(oxts_dir / "timestamps.txt").astype(np.uint64)
        frames, rows = read_oxts_rows(oxts_dir / "data", list(range(first, min(last, len(oxts_ts_us) - 1) + 1)))
        if not len(frames):
            return
        poses_writer.set_generic_data(
            data={"oxts_data": rows, "oxts_timestamps_us": oxts_ts_us[frames], "oxts_frame_indices": frames},
            meta_data={"oxts_field_names": OXTS_FIELD_NAMES},
        )

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        lidar_dir: UPath,
        frames: List[int],
        frame_ts_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_lidar_rig: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the raw Velodyne sweeps with per-point times derived from the azimuth."""
        poses_writer.store_static_pose(source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_lidar_rig)
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={"sensor_model": "Velodyne HDL-64E"},
        )

        half_sweep = VELODYNE_SWEEP_US // 2
        last_start = last_end = -1
        for frame in tqdm.tqdm(frames, desc=f"Process {LIDAR_ID}"):
            t = int(frame_ts_us[frame])
            start_us, end_us = t - half_sweep, t + half_sweep
            if start_us <= last_start or end_us <= last_end:
                self.logger.warning(f"{LIDAR_ID} frame {frame}: non-increasing timestamp, skipped")
                continue
            if not (start_us in sequence_timestamp_interval_us and end_us in sequence_timestamp_interval_us):
                self.logger.warning(f"{LIDAR_ID} frame {frame}: outside the sequence interval, skipped")
                continue
            last_start, last_end = start_us, end_us

            points = read_velodyne_scan(lidar_dir / "data" / f"{frame:010d}.bin")
            point_ts_us = velodyne_point_timestamps_us(points, start_us, end_us)
            direction, distance_m, keep = points_to_rays(points[:, :3].astype(np.float64), MIN_RANGE_M)
            intensity = np.clip(points[keep, 3], 0.0, 1.0).astype(np.float32)

            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=point_ts_us[keep],
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity.reshape(1, -1),
                frame_timestamps_us=np.array([start_us, end_us], dtype=np.uint64),
                generic_data={},
                generic_meta_data={"kitti360_frame_index": frame},
            )

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        sequence_id: str,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        camera_frames: Dict[str, List[int]],
        camera_ts_us: Dict[str, np.ndarray],
        cam_to_pose: Dict[str, np.ndarray],
        perspective: Dict[str, np.ndarray],
        calib_dir: UPath,
        T_rig_pose: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the rectified perspective cameras (ideal pinhole) and the fisheyes (fitted OpenCV fisheye)."""
        for camera_id in camera_ids:
            model: CameraModelParameters
            if camera_id in CAMERA_MAP:
                camera_name = CAMERA_MAP[camera_id]
                image_subdir = "data_rect"
                idx = camera_name[-2:]
                R_rect = np.eye(4)
                R_rect[:3, :3] = perspective[f"R_rect_{idx}"]
                T_camera_pose = cam_to_pose[camera_name] @ se3_inverse(R_rect)
                P = perspective[f"P_rect_{idx}"]
                width, height = (int(round(v)) for v in perspective[f"S_rect_{idx}"].flatten())
                model = IdealPinholeCameraModelParameters(
                    resolution=np.array([width, height], dtype=np.uint64),
                    shutter_type=ShutterType.GLOBAL,
                    external_distortion_parameters=None,
                    principal_point=np.array([P[0, 2], P[1, 2]], dtype=np.float32),
                    focal_length=np.array([P[0, 0], P[1, 1]], dtype=np.float32),
                )
                meta: Dict = {"kitti360_camera": camera_name, "kitti360_image": image_subdir}
            else:
                camera_name = FISHEYE_CAMERA_MAP[camera_id]
                image_subdir = "data_rgb"
                T_camera_pose = cam_to_pose[camera_name]
                mei = read_mei_yaml(calib_dir / f"{camera_name}.yaml")
                fit = fit_opencv_fisheye_to_mei(mei)
                self.logger.info(
                    f"{camera_id}: OpenCV fisheye fit to MEI up to {np.degrees(fit.max_angle):.1f} deg, "
                    f"max radial residual {fit.max_residual_px:.2f} px"
                )
                model = OpenCVFisheyeCameraModelParameters(
                    resolution=np.array([mei.width, mei.height], dtype=np.uint64),
                    shutter_type=ShutterType.GLOBAL,
                    external_distortion_parameters=None,
                    principal_point=fit.principal_point,
                    focal_length=fit.focal_length,
                    radial_coeffs=fit.radial_coeffs,
                    max_angle=fit.max_angle,
                )
                meta = {
                    "kitti360_camera": camera_name,
                    "kitti360_image": image_subdir,
                    "kitti360_mei_calibration": {k: float(v) for k, v in vars(mei).items()},
                    "opencv_fisheye_fit_max_residual_px": fit.max_residual_px,
                }

            T_camera_rig = (T_rig_pose @ T_camera_pose).astype(np.float32)
            poses_writer.store_static_pose(source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig)
            intrinsics_writer.store_camera_intrinsics(camera_id=camera_id, camera_model_parameters=model)
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data=meta,
            )

            image_dir = self.root_dir / "data_2d_raw" / sequence_id / camera_name / image_subdir
            last_ts = -1
            for frame in tqdm.tqdm(camera_frames[camera_id], desc=f"Process {camera_id}"):
                ts = int(camera_ts_us[camera_id][frame])
                if ts <= last_ts or ts not in sequence_timestamp_interval_us:
                    self.logger.warning(f"{camera_id} frame {frame}: non-increasing / out-of-range timestamp, skipped")
                    continue
                last_ts = ts
                with (image_dir / f"{frame:010d}.png").open("rb") as f:
                    image_binary = f.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="png",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"kitti360_frame_index": frame},
                )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        sequence_id: str,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        frame_ts_us: np.ndarray,
        first_frame: int,
        last_frame: int,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        T_world_global_world: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store dynamic boxes per frame and static boxes for the frames near the ego in their window."""
        bbox_path = self.root_dir / "data_3d_bboxes" / self.bbox_set / f"{sequence_id}.xml"
        if not bbox_path.exists():
            self.logger.info(f"No 3D boxes at {bbox_path}")
            return
        boxes = read_boxes(bbox_path)

        # Frames whose timestamp lies in the sequence interval, and the ego position (KITTI-360 world) there
        frames = np.arange(first_frame, min(last_frame, len(frame_ts_us) - 1) + 1)
        frame_ts = frame_ts_us[frames]
        frames_ok = np.array([int(t) in sequence_timestamp_interval_us for t in frame_ts])
        frames, frame_ts = frames[frames_ok], frame_ts[frames_ok]
        frame_ts_of = dict(zip(frames.tolist(), frame_ts.tolist()))
        T_world_global_rig = se3_inverse(T_world_global_world) @ PoseInterpolator(
            T_rig_world.astype(np.float64), pose_timestamps_us
        ).interpolate_to_timestamps(frame_ts.astype(np.uint64), dtype=np.float64)
        ego_xy = T_world_global_rig[:, :2, 3]

        observations: List[CuboidTrackObservation] = []
        n_dynamic = n_static = 0
        for box in tqdm.tqdm(boxes, desc="Process cuboids"):
            bbox3 = BBox3.from_array(box_to_bbox3_array(box))
            if box.frame >= 0:
                ts_list = [frame_ts_of[box.frame]] if box.frame in frame_ts_of else []
                n_dynamic += len(ts_list)
            else:
                in_window = (frames >= box.start_frame) & (frames <= box.end_frame)
                near = np.linalg.norm(ego_xy - box.centroid[:2], axis=1) <= self.static_box_radius_m
                ts_list = frame_ts[in_window & near].tolist()
                n_static += len(ts_list)
            for ts in ts_list:
                observations.append(
                    CuboidTrackObservation(
                        track_id=str(box.global_id),
                        class_id=class_id_from_name(box.name),
                        timestamp_us=int(ts),
                        reference_frame_id="world_global",
                        reference_frame_timestamp_us=int(ts),
                        bbox3=bbox3,
                        source=LabelSource.EXTERNAL,
                    )
                )

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(observations)
        self.logger.info(f"Stored {n_dynamic} dynamic and {n_static} static cuboid observations")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="kitti360-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="KITTI-360 sequence(s) to convert, e.g. 2013_05_28_drive_0003_sync (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one sequence id per line (e.g. tools/data_converter/kitti360/valid_scenes.txt)",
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
    "--max-frames",
    type=click.IntRange(min=1),
    default=None,
    help="Convert at most this many frames (starting at the first posed frame); default: full sequence",
)
@click.option(
    "--bbox-set",
    type=click.Choice(["train", "train_full"]),
    default="train",
    show_default=True,
    help="data_3d_bboxes subset to read the boxes from",
)
@click.option(
    "--static-box-radius-m",
    type=click.FloatRange(min=0.0),
    default=80.0,
    show_default=True,
    help="Emit a static box for a frame only if it is within this distance of the ego",
)
@click.option(
    "store_oxts",
    "--oxts/--no-oxts",
    default=True,
    help="Keep the raw OXTS rows as poses generic data",
)
@click.option(
    "--fisheye/--no-fisheye",
    default=True,
    help="Convert the MEI fisheyes image_02 / image_03 as OpenCV fisheye cameras (fitted model)",
)
@click.pass_context
def kitti360_v4(ctx, sequence_ids, **kwargs):
    """KITTI-360 conversion (V4 format)"""

    config = Kitti360Converter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    Kitti360Converter4.convert(config)
