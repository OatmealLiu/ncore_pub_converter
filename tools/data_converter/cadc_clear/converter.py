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

"""CADC-clear (the clear-weather CADC+ release on Segments.ai) to NCore V4 converter."""

from __future__ import annotations

import functools
import logging

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, MotionCompensator, se3_inverse
from ncore.impl.data.types import BBox3, CuboidTrackObservation, LabelSource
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
from ncore.impl.data_converter.base import FileBasedDataConverter
from tools.data_converter.cadc.utils import (
    CAMERA_MAP,
    LIDAR_ID,
    LIDAR_PER_POINT_TIME,
    LIDAR_SENSOR_MODEL,
    STATIC_CLASSES,
    T_BASELINK_LIDAR_TRANSLATION_M,
    CameraCalibration,
    drop_decoded_frame,
    ideal_params_from_calib,
    read_lidar,
    sweep_point_times_us,
)
from tools.data_converter.cadc_clear.utils import (
    CAMERA_IDS,
    CATEGORY_MAP,
    EGO_POSE_FIELDS,
    GRID_CORRECTION_META,
    IMAGE_GEOMETRY_NOTE,
    LABEL_SET,
    TIMESTAMPS_NOTE,
    WORLD_GLOBAL_NOTE,
    Release,
    box_world_to_rig_array,
    ego_pose_row,
    extrinsics_to_T,
    find_release,
    frame_period_us,
    grid_to_true_north,
    image_size,
    label_statistics,
    load_release,
    pose_to_T,
    source_version,
)
from tools.data_converter.cli import cli, public_converter_options
from tools.data_converter.converter_utils import (
    RIG_FRAME_NOTE,
    FrameAccounting,
    PublicConverterConfig,
    RigOrigin,
    RigOriginPosesWriter,
    converter_provenance,
    extend_pose_timeline,
    load_rig_origin,
    points_to_rays,
    select_sequence_ids,
    sequence_meta_extras,
    write_sequence_meta,
)


# Per-point lidar times extend ~+-60 ms around the frame timestamp (as for CADC); pad the sequence interval and
# extrapolate the ego trajectory into the padding.
SEQUENCE_INTERVAL_MARGIN_US = 150_000

# Drop degenerate returns only (as for CADC)
MIN_RANGE_M = 0.1

RIG_ORIGIN_JSON = UPath(__file__).parent / "rig_origin.json"

# Camera intrinsics / extrinsics must not change within a drive (they are given per frame)
CALIBRATION_TOL = 1e-6


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class CadcClearConverter4Config(PublicConverterConfig):
    """Configuration for CADC-clear (CADC+ release) to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    # split folder of the downloaded release (train / val) when the root holds several
    split: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # keep only the first N frames (smoke tests)
    max_frames: Optional[int] = None


@functools.lru_cache(maxsize=2)
def _release(root_dir: str, split: Optional[str]) -> Release:
    """The release below ``root_dir``, parsed once per process (a converter instance is created per sequence)"""
    return load_release(find_release(UPath(root_dir), split))


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class CadcClearConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting CADC-clear drives (CADC+ release) to NCore V4.

    One NCore sequence per drive (``<date>_<drive>``, e.g. ``2018_03_05_0025``), every released frame (frames are
    labelled every 100, 200 or 300 ms depending on the drive), each with one LiDAR sweep, eight camera images, one
    ego pose and the cuboids of that instant. The data are the CADC sensors and calibration; the conversion follows
    the CADC converter's labelled mode:

    - Rig: CADC ``base_link`` (``T_BASELINK_LIDAR``, identical on all CADC dates) moved straight down onto the road by
      the dataset constant of ``rig_origin.json``.
    - Poses: the CADC+ ``ego_pose`` (LiDAR pose) of each frame, ``base_link -> world = T_world_lidar @
      inv(T_BASELINK_LIDAR)``, with the released UTM grid positions turned to true north about the first frame
      (``grid_to_true_north``; the attitudes are true north already), re-anchored at the first frame
      (``world_global``, see ``WORLD_GLOBAL_NOTE``); constant-velocity boundary poses cover the sequence margin. The
      released ego poses are kept as poses generic data.
    - LiDAR: the CADC labelled sweeps (motion-compensated to the frame timestamp) de-skewed back to raw per-point-time
      rays with per-point times derived as for CADC.
    - Cameras: the CADC+ PNGs passed through, ``IdealPinhole(K)`` (CADC's decision), extrinsics ``T_BASELINK_LIDAR @
      T_LIDAR_CAMxx`` from the release, all at the frame timestamp.
    - Cuboids: world-frame boxes moved into the rig frame of their frame with that frame's ego pose (exact for the
      points they were labelled on), full rotation, stored relative to ``rig`` at the frame timestamp; track ids
      ``<sequence>_<track_id>``; per-box provenance (``corrected`` / ``unprocessed``, keyframe / interpolated) in
      ``source_version``.

    A sensor frame of a label instant is never dropped silently (every frame carries labels): the drive fails instead.
    """

    def __init__(self, config: CadcClearConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.max_frames = config.max_frames
        self.rig_origin_mode = config.rig_origin
        self.rig_origin_offset = config.rig_origin_offset_m
        self.release = _release(str(config.root_dir), config.split)
        self.provenance = converter_provenance(config, converter_name="cadc-clear-v4")
        self.T_baselink_lidar = np.eye(4)
        self.T_baselink_lidar[:3, 3] = T_BASELINK_LIDAR_TRANSLATION_M

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: CadcClearConverter4Config) -> List[str]:
        """Drives of the release, optionally sub-selected"""
        available = sorted(_release(str(config.root_dir), config.split).samples())
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: CadcClearConverter4Config) -> CadcClearConverter4:
        return CadcClearConverter4(config)

    # -------------------------------------------------------------------------
    # Inputs
    # -------------------------------------------------------------------------

    def _calibrations(self, frames: List[Dict[str, Any]]) -> Dict[str, CameraCalibration]:
        """CADC camera name -> calibration (K, camera -> LiDAR, image size), checked constant over the drive"""
        out: Dict[str, CameraCalibration] = {}
        for k, frame in enumerate(frames):
            for image in frame["images"]:
                name = str(image["name"])
                if name not in CAMERA_IDS:
                    raise ValueError(f"unknown CADC+ camera {name!r}")
                K = np.asarray(image["intrinsics"]["intrinsic_matrix"], dtype=np.float64).reshape(3, 3)
                T = extrinsics_to_T(image["extrinsics"])
                if name not in out:
                    with self.release.asset(image["url"]).open("rb") as f:
                        width, height = image_size(f.read(32))
                    out[name] = CameraCalibration(
                        name=name, width=width, height=height, K=K, distortion=np.zeros(0), T_lidar_camera=T
                    )
                elif (
                    np.abs(K - out[name].K).max() > CALIBRATION_TOL
                    or np.abs(T - out[name].T_lidar_camera).max() > CALIBRATION_TOL
                ):
                    raise ValueError(f"{name}: calibration changes within the drive (frame {k})")
        missing = sorted(set(CAMERA_IDS) - set(out))
        if missing:
            raise ValueError(f"cameras missing in the release: {missing}")
        return out

    # -------------------------------------------------------------------------
    # Writer stage
    # -------------------------------------------------------------------------

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single CADC-clear drive to NCore V4 format."""
        samples = self.release.samples()
        if sequence_id not in samples:
            raise ValueError(f"{sequence_id} is not in the release {self.release.folder}")
        sample = samples[sequence_id]
        date, drive = sequence_id[:10], sequence_id[11:]
        self.logger.info(f"Converting CADC-clear drive {sequence_id}")

        frames: List[Dict[str, Any]] = list(sample["attributes"]["frames"])
        label_frames: List[Dict[str, Any]] = list(
            ((sample.get("labels") or {}).get(LABEL_SET) or {}).get("attributes", {}).get("frames") or []
        )
        if len(label_frames) != len(frames):
            raise ValueError(f"{len(label_frames)} label frames for {len(frames)} frames")
        ts_ns = [int(f["timestamp"]) for f in frames]
        for k, (frame_ns, label_frame) in enumerate(zip(ts_ns, label_frames)):
            if "timestamp" in label_frame and int(label_frame["timestamp"]) != frame_ns:
                raise ValueError(f"frame {k}: label timestamp {label_frame['timestamp']} != frame {frame_ns}")
        ts_us = np.array([(t + 500) // 1000 for t in ts_ns], dtype=np.int64)
        if len(ts_us) < 2 or np.any(np.diff(ts_us) <= 0):
            raise ValueError("need >= 2 frames with strictly increasing timestamps")
        n = len(frames) if self.max_frames is None else min(len(frames), self.max_frames)
        frames, label_frames, ts_us = frames[:n], label_frames[:n], ts_us[:n]

        camera_ids = self.get_active_camera_ids(list(CAMERA_MAP))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])
        calibrations = self._calibrations(frames)

        # rig (base_link) -> LiDAR -> CADC+ world (T_A_B maps B -> A). The released poses move the world boxes into
        # the rig frame (exact on their own frame's points); the rig poses use the positions turned from the UTM grid
        # to true north about the first frame (round-3 review R3-2a), so a static point keeps its place over the drive
        T_world_lidar = np.stack([pose_to_T(f["ego_pose"]) for f in frames])
        T_world_lidar_north = T_world_lidar.copy()
        T_world_lidar_north[:, :3, 3] = grid_to_true_north(T_world_lidar[:, :3, 3], T_world_lidar[0, :3, 3])
        T_world_rig = T_world_lidar_north @ se3_inverse(self.T_baselink_lidar)

        seq_start_us = int(ts_us[0]) - SEQUENCE_INTERVAL_MARGIN_US
        seq_end_us = int(ts_us[-1]) + SEQUENCE_INTERVAL_MARGIN_US
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # first frame = world_global anchor; constant-velocity boundary poses into the margin
        T_world_world_global = T_world_rig[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_world_rig).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, ts_us.astype(np.uint64), seq_start_us, sequence_timestamp_interval_us.end
        )

        rig_origin = load_rig_origin(
            RIG_ORIGIN_JSON, mode=self.rig_origin_mode, offset_override_m=self.rig_origin_offset
        )
        categories = self.release.categories
        stats = label_statistics(label_frames, categories)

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
                "source_dataset": "cadc_clear",
                "cadc_date": date,
                "cadc_drive": drive,
                "cadc_plus_release": self.release.provenance(),
                "cadc_plus_sample_uuid": str(sample.get("uuid")),
                "world_global": WORLD_GLOBAL_NOTE,
                "cadc_plus_grid_correction": GRID_CORRECTION_META,
                "cadc_frame_period_us": frame_period_us(ts_us),
                "cadc_timestamps": TIMESTAMPS_NOTE,
                "cadc_plus_labels": {
                    "label_status": str((sample["labels"][LABEL_SET] or {}).get("label_status")),
                    **{k: v for k, v in stats.items() if k != "unprocessed_track_ids"},
                },
                **sequence_meta_extras(
                    provenance=self.provenance, rig_origin=rig_origin, static_classes=STATIC_CLASSES
                ),
            },
        )

        poses_writer = store_writer.register_component_writer(
            RigOriginPosesWriter,
            "default",
            component_groups.poses_component_group,
            {
                "calibration_type": "cadc_plus:release_json (the CADC calibration)",
                "egomotion_type": "cadc_plus:ego_pose (LiDAR pose: NovAtel attitude; UTM grid positions turned to "
                "true north about the first frame, see cadc_plus_grid_correction)",
                "rig_frame": "cadc:base_link",
                "rig_frame_note": RIG_FRAME_NOTE,
            },
            rig_origin=rig_origin,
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
        ego = np.array([ego_pose_row(f["ego_pose"]) for f in frames], dtype=np.float64)
        poses_writer.set_generic_data(
            data={"cadc_plus_ego_poses": ego, "cadc_plus_ego_pose_timestamps_us": ts_us.astype(np.uint64)},
            meta_data={
                "cadc_plus_ego_pose_fields": list(EGO_POSE_FIELDS),
                "cadc_plus_ego_pose_frame": "LiDAR -> CADC+ world (T_world_lidar), as released (UTM grid positions)",
            },
        )

        if lidar_ids:
            self._decode_lidar(
                frames=frames,
                ts_us=ts_us,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_rig_world=T_rig_world,
                pose_timestamps_us=pose_timestamps_us,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )
        self._decode_cameras(
            frames=frames,
            ts_us=ts_us,
            calibrations=calibrations,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )
        self._decode_cuboids(
            sequence_id=sequence_id,
            label_frames=label_frames,
            ts_us=ts_us,
            T_world_lidar=T_world_lidar,
            stats=stats,
            store_writer=store_writer,
            component_groups=component_groups,
            rig_origin=rig_origin,
        )

        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        frames: List[Dict[str, Any]],
        ts_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """De-skew the frame-time-compensated sweeps back to raw per-point-time rays (as CADC's labelled mode)."""
        T_sensor_rig = self.T_baselink_lidar.astype(np.float32)
        poses_writer.store_static_pose(source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_sensor_rig)
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={"sensor_model": LIDAR_SENSOR_MODEL, "per_point_time": LIDAR_PER_POINT_TIME},
        )
        compensator = MotionCompensator.from_sensor_rig(
            sensor_id=LIDAR_ID,
            T_sensor_rig=T_sensor_rig,
            T_rig_worlds=T_rig_world,
            T_rig_worlds_timestamps_us=pose_timestamps_us,
        )

        accounting = FrameAccounting(source_frames=len(frames), kept=len(frames))
        last_frame_ts: Optional[Tuple[int, int]] = None
        for k, (frame, ref_ts) in enumerate(tqdm.tqdm(list(zip(frames, ts_us.tolist())), desc="Process lidar")):
            if frame["pcd"].get("type") != "binary-xyzi":
                raise ValueError(
                    f"lidar frame {k}: point cloud type {frame['pcd'].get('type')!r}, expected binary-xyzi"
                )
            points = read_lidar(self.release.asset(frame["pcd"]["url"]))
            if not len(points):
                raise ValueError(f"lidar frame {k}: empty point cloud")
            xyz = points[:, :3].astype(np.float64)
            point_ts = sweep_point_times_us(xyz, int(ref_ts))

            frame_ts = (min(int(point_ts.min()), int(ref_ts)), max(int(point_ts.max()), int(ref_ts)))
            inside = frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us
            if (
                last_frame_ts is not None and (frame_ts[0] <= last_frame_ts[0] or frame_ts[1] <= last_frame_ts[1])
            ) or not inside:
                reason = "non_monotonic_window" if inside else "outside_interval"
                drop_decoded_frame(accounting, reason, k, f"lidar frame {k}")  # every frame is a label instant
                continue
            last_frame_ts = frame_ts

            # points are expressed in the LiDAR frame at the frame timestamp -> raw per-point sensor frame
            xyz_raw = compensator.motion_decompensate_points(
                sensor_id=LIDAR_ID,
                xyz_reftime=xyz.astype(np.float32),
                timestamp_us=point_ts,
                frame_start_timestamp_us=frame_ts[0],
                frame_end_timestamp_us=frame_ts[1],
                reference_timestamp_us=int(ref_ts),
            )
            direction, distance_m, keep = points_to_rays(np.asarray(xyz_raw, dtype=np.float64), MIN_RANGE_M)
            intensity = np.clip(points[keep, 3], 0.0, 1.0).astype(np.float32)
            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=point_ts[keep],
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity.reshape(1, -1),
                frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                generic_data={},
                generic_meta_data={"cadc_plus_frame_index": k, "reference_timestamp_us": int(ref_ts)},
            )
        lidar_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        frames: List[Dict[str, Any]],
        ts_us: np.ndarray,
        calibrations: Dict[str, CameraCalibration],
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the eight cameras: the release PNGs passed through, ideal pinhole with K, at the frame timestamp."""
        for camera_id in camera_ids:
            index, name = CAMERA_MAP[camera_id]
            cam = calibrations[name]

            # camera -> LiDAR -> rig
            T_camera_rig = (self.T_baselink_lidar @ cam.T_lidar_camera).astype(np.float32)
            poses_writer.store_static_pose(source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig)
            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id, camera_model_parameters=ideal_params_from_calib(cam)
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})
            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={
                    "cadc_camera": f"image_{index}",
                    "cadc_camera_name": name,
                    "cadc_image_geometry": IMAGE_GEOMETRY_NOTE,
                    "cadc_image_source": "CADC+ release PNG (passthrough)",
                },
            )

            accounting = FrameAccounting(source_frames=len(frames), kept=len(frames))
            last_ts = -1
            for k, (frame, ts) in enumerate(tqdm.tqdm(list(zip(frames, ts_us.tolist())), desc=f"Process {camera_id}")):
                image = next(i for i in frame["images"] if i["name"] == name)
                with self.release.asset(image["url"]).open("rb") as f:
                    image_binary = f.read()
                if image_size(image_binary) != (cam.width, cam.height):
                    raise ValueError(f"{camera_id} frame {k}: image is {image_size(image_binary)}")
                if ts <= last_ts or ts not in sequence_timestamp_interval_us:
                    reason = "non_increasing_timestamp" if ts <= last_ts else "outside_interval"
                    drop_decoded_frame(accounting, reason, k, f"{camera_id} frame {k}")
                    continue
                last_ts = ts
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="png",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"cadc_plus_frame_index": k},
                )
            camera_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        sequence_id: str,
        label_frames: List[Dict[str, Any]],
        ts_us: np.ndarray,
        T_world_lidar: np.ndarray,
        stats: Dict[str, Any],
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        rig_origin: RigOrigin,
    ) -> None:
        """Store the per-frame cuboids relative to ``rig`` at the frame timestamp (moved out of the CADC+ world frame
        with that frame's ego pose)."""
        categories = self.release.categories
        release = self.release.provenance()
        observations: List[CuboidTrackObservation] = []
        unmapped: Dict[str, int] = {}
        for k, (label_frame, ts) in enumerate(zip(label_frames, ts_us.tolist())):
            for annotation in label_frame.get("annotations") or []:
                name = categories.get(int(annotation["category_id"]), str(annotation["category_id"]))
                class_id = CATEGORY_MAP.get(name)
                if class_id is None:
                    unmapped[name] = unmapped.get(name, 0) + 1
                    continue
                observations.append(
                    CuboidTrackObservation(
                        track_id=f"{sequence_id}_{int(annotation['track_id'])}",
                        class_id=class_id,
                        timestamp_us=int(ts),
                        reference_frame_id="rig",
                        reference_frame_timestamp_us=int(ts),
                        bbox3=BBox3.from_array(
                            box_world_to_rig_array(annotation, T_world_lidar[k], self.T_baselink_lidar)
                        ),
                        source=LabelSource.EXTERNAL,
                        source_version=source_version(release, annotation),
                    )
                )
        if unmapped:
            self.logger.warning(f"Skipped cuboids with unmapped categories: {unmapped}")
        # storage order = time order, so every track's stamps increase (validator cuboid_track_time)
        observations.sort(key=lambda o: o.timestamp_us)

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
                {
                    "cadc_plus_labels": {
                        **stats,
                        "box_frame": "CADC+ world boxes (centre, dims length/width/height, rotation) moved into the "
                        "rig frame of their frame with its ego pose",
                        "source_version": "<segments dataset>@<release>:<processed>:<keyframe|interpolated>",
                    }
                },
            ).store_observations(rig_origin.cuboid_observations(observations))
            self.logger.info(f"Stored {len(observations)} cuboid observations")
        else:
            self.logger.info("No cuboid annotations stored")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="cadc-clear-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="Drive(s) to convert as <date>_<drive>, e.g. 2018_03_05_0025 (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one sequence id per line (e.g. tools/data_converter/cadc_clear/valid_scenes.txt)",
)
@click.option(
    "--split",
    type=str,
    default=None,
    help="Split folder of the downloaded release (e.g. val) when --root-dir holds several",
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
    type=click.IntRange(min=2),
    default=None,
    help="Keep only the first N frames (smoke tests)",
)
@public_converter_options
@click.pass_context
def cadc_clear_v4(ctx, sequence_ids, **kwargs):
    """CADC-clear (CADC+ clear-weather release on Segments.ai) conversion (V4 format)"""

    config = CadcClearConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    CadcClearConverter4.convert(config)
