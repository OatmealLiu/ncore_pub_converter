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

"""Lyft Level 5 perception dataset (Kaggle release) to NCore V4 converter."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, MotionCompensator, se3_inverse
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
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from ncore.impl.data_converter.base import FileBasedDataConverter, FileBasedDataConverterConfig
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    extend_pose_timeline,
    points_to_rays,
    select_sequence_ids,
    unique_increasing,
    write_sequence_meta,
)
from tools.data_converter.lyft.utils import (
    CAMERA_MAP,
    LIDAR_MAP,
    LIDAR_SWEEP_DURATION_US,
    LYFT_CATEGORY_MAP,
    POSE_MIN_SPACING_US,
    LyftTables,
    camera_time_correction_us,
    image_resolution,
    list_scene_names,
    load_tables,
    lyft_box_to_bbox3_array,
    read_lidar_points,
    resolve_sensor_file,
    round_us,
    se3_from_translation_wxyz,
    sweep_fraction,
    thin_pose_samples,
)


# Drop invalid (zero-range) returns and self-hits of the vehicle body.
MIN_RANGE_M = 1.0


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class LyftConverter4Config(FileBasedDataConverterConfig):
    """Configuration for Lyft (perception, Kaggle release) to NCore V4 conversion."""

    split: str = "train"
    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Apply the measured per-vehicle camera timestamp correction (a101 / a102: -40 ms; see utils).
    camera_time_correction: bool = True


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class LyftConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting Lyft Level 5 perception scenes to NCore V4.

    Sensor assumptions (verified on the data, see README):

    - Ego poses: every ``sample_data`` row references its own ``ego_pose``, whose translation /
      rotation is the ego pose at the ``sample_data`` timestamp (the ``ego_pose.timestamp`` field is
      wrong for cameras). The trajectory uses the rows (lidars + cameras, ~35 poses/s) rounded to
      integer microseconds and thinned to ``POSE_MIN_SPACING_US`` (lidar poses first): rows of different
      sensors fractions of a ms apart carry poses differing by localization jitter. The first pose is the
      static ``world -> world_global`` anchor, so ``world_global`` is the Lyft global (map) frame.
    - Lidars: ``LIDAR_TOP`` (+ ``LIDAR_FRONT_LEFT/RIGHT`` on hosts a101 / a102, mounted upside-down).
      One revolution per keyframe (5 Hz, every other revolution is missing). The points are
      motion-compensated to the sweep timestamp (the per-beam seam of ``LIDAR_TOP`` is continuous where
      raw data would jump by the ego motion, and points fit the annotated boxes best with the sweep
      timestamp as reference). Each point is decompensated to its own time, derived from its position in
      the beam-major revolution over the window ``[ts - 100 ms, ts]``. Intensity is a constant 100 in the
      source (stored as 100 / 255, flagged ``intensity_valid: false``); the ring column is constant too, so
      no structured model is stored (``model_element=None``).
    - Cameras: seven pinhole cameras, no distortion given (images are rectified), global shutter assumed.
      Hosts a101 / a102 images match the trajectory 40 ms before their timestamps (survey of all 32 scenes of
      these hosts; the other vehicles measure 0 ms); the frame timestamps are corrected per vehicle
      (``--no-camera-time-correction`` disables this). Repeated
      ``CAM_BACK`` frames (same timestamp) are dropped.
    - Cuboids: keyframe annotations in the global frame (geometric centre, ``[w, l, h]`` size, yaw-only
      rotation), stored relative to ``world_global`` at the keyframe timestamp with the instance token as
      track id.
    """

    def __init__(self, config: LyftConverter4Config) -> None:
        super().__init__(config)

        self.split = config.split
        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.camera_time_correction = config.camera_time_correction

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _data_dir(root_dir: UPath, split: str) -> UPath:
        return root_dir / f"{split}_data"

    @staticmethod
    def get_sequence_ids(config: LyftConverter4Config) -> List[str]:
        """Scene names of the split, optionally sub-selected."""
        available = list_scene_names(LyftConverter4._data_dir(UPath(config.root_dir), config.split))
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: LyftConverter4Config) -> LyftConverter4:
        return LyftConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single Lyft scene (by name) to NCore V4 format."""
        tables = load_tables(str(self._data_dir(self.root_dir, self.split)))
        scene = tables.scene_by_name(sequence_id)
        vehicle = tables.logs[scene["log_token"]]["vehicle"] if scene["log_token"] in tables.logs else None
        self.logger.info(f"Converting Lyft scene {sequence_id} (vehicle {vehicle}, split {self.split})")

        samples = tables.scene_samples(scene)
        rows: List[Dict[str, Any]] = [sd for s in samples for sd in tables.sample_data_by_sample.get(s["token"], [])]
        rows_by_channel: Dict[str, List[Dict[str, Any]]] = {}
        for sd in rows:
            rows_by_channel.setdefault(tables.channel(sd), []).append(sd)
        for channel_rows in rows_by_channel.values():
            channel_rows.sort(key=lambda sd: sd["timestamp"])

        # --- Ego trajectory (sample_data rows at least POSE_MIN_SPACING_US apart, lidars first) ---------
        lidar_channels = list(LIDAR_MAP.values())
        pose_rows = sorted(rows, key=lambda sd: sd["timestamp"])
        pose_ts = [round_us(sd["timestamp"]) for sd in pose_rows]
        priorities = [
            lidar_channels.index(tables.channel(sd)) if tables.channel(sd) in lidar_channels else len(lidar_channels)
            for sd in pose_rows
        ]
        keep_poses = thin_pose_samples(pose_ts, priorities, POSE_MIN_SPACING_US)
        pose_timestamps_us = np.array([pose_ts[i] for i in keep_poses], dtype=np.uint64)
        T_ego_global = np.stack(
            [
                se3_from_translation_wxyz(
                    tables.ego_poses[pose_rows[i]["ego_pose_token"]]["translation"],
                    tables.ego_poses[pose_rows[i]["ego_pose_token"]]["rotation"],
                )
                for i in keep_poses
            ]
        )
        assert len(pose_timestamps_us) >= 2, "Need at least two ego poses"

        # --- Active sensors ----------------------------------------------------------
        camera_ids = self.get_active_camera_ids([c for c, ch in CAMERA_MAP.items() if ch in rows_by_channel])
        lidar_ids = self.get_active_lidar_ids([lid for lid, ch in LIDAR_MAP.items() if ch in rows_by_channel])

        camera_correction_us = camera_time_correction_us(vehicle) if self.camera_time_correction else 0
        if camera_correction_us:
            self.logger.info(f"Applying camera timestamp correction of {camera_correction_us} us (vehicle {vehicle})")

        # --- Frames and sequence time interval ---------------------------------------------
        camera_frames: Dict[str, List[Tuple[Dict[str, Any], int]]] = {}
        all_ts: List[int] = [int(pose_timestamps_us[0]), int(pose_timestamps_us[-1])]
        for camera_id in camera_ids:
            channel_rows = rows_by_channel[CAMERA_MAP[camera_id]]
            ts = np.array([round_us(sd["timestamp"]) for sd in channel_rows], dtype=np.int64)
            keep = unique_increasing(ts)
            if len(keep) < len(ts):
                self.logger.warning(f"{camera_id}: dropped {len(ts) - len(keep)} repeated camera frames")
            camera_frames[camera_id] = [(channel_rows[i], int(ts[i]) + camera_correction_us) for i in keep]
            all_ts += [camera_frames[camera_id][0][1], camera_frames[camera_id][-1][1]]
        for lidar_id in lidar_ids:
            channel_rows = rows_by_channel[LIDAR_MAP[lidar_id]]
            all_ts += [
                round_us(channel_rows[0]["timestamp"]) - LIDAR_SWEEP_DURATION_US,
                round_us(channel_rows[-1]["timestamp"]),
            ]
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(min(all_ts), max(all_ts))

        # --- Re-anchored poses ------------------------------------------------------------
        T_world_world_global = T_ego_global[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_ego_global).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, pose_timestamps_us, sequence_timestamp_interval_us.start, sequence_timestamp_interval_us.end
        )

        # --- Writers ---------------------------------------------------------------------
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
                "source_dataset": "lyft_perception",
                "lyft_split": self.split,
                "lyft_scene_name": sequence_id,
                "lyft_scene_token": scene["token"],
                "lyft_vehicle": vehicle,
            },
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "lyft:calibrated_sensor",
                "egomotion_type": "lyft:ego_pose_per_sample_data",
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
        for lidar_id in lidar_ids:
            self._decode_lidar(
                tables=tables,
                lidar_id=lidar_id,
                channel_rows=rows_by_channel[LIDAR_MAP[lidar_id]],
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_rig_world=T_rig_world,
                pose_timestamps_us=pose_timestamps_us,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        for camera_id in camera_ids:
            self._decode_camera(
                tables=tables,
                camera_id=camera_id,
                frames=camera_frames[camera_id],
                camera_correction_us=camera_correction_us,
                store_writer=store_writer,
                poses_writer=poses_writer,
                intrinsics_writer=intrinsics_writer,
                masks_writer=masks_writer,
                component_groups=component_groups,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cuboids(
            tables=tables,
            samples=samples,
            store_writer=store_writer,
            component_groups=component_groups,
        )

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _static_extrinsic(self, tables: LyftTables, channel_rows: List[Dict[str, Any]], sensor_id: str) -> np.ndarray:
        """Sensor -> ego extrinsic of a channel (the scene uses a single calibration per channel)."""
        tokens = {sd["calibrated_sensor_token"] for sd in channel_rows}
        if len(tokens) > 1:
            self.logger.warning(f"{sensor_id}: {len(tokens)} calibrations in the scene, using the first one")
        calibrated = tables.calibrated_sensors[channel_rows[0]["calibrated_sensor_token"]]
        return se3_from_translation_wxyz(calibrated["translation"], calibrated["rotation"])

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        tables: LyftTables,
        lidar_id: str,
        channel_rows: List[Dict[str, Any]],
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Decompensate the per-sweep (sweep-timestamp-referenced) point clouds to raw per-point rays."""
        T_lidar_rig = self._static_extrinsic(tables, channel_rows, lidar_id).astype(np.float32)
        poses_writer.store_static_pose(source_frame_id=lidar_id, target_frame_id="rig", pose=T_lidar_rig)

        motion_compensator = MotionCompensator.from_sensor_rig(
            sensor_id=lidar_id,
            T_sensor_rig=T_lidar_rig,
            T_rig_worlds=T_rig_world,
            T_rig_worlds_timestamps_us=pose_timestamps_us,
        )
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=lidar_id,
            group_name=component_groups.lidar_component_groups.get(lidar_id),
            generic_meta_data={
                "lyft_channel": LIDAR_MAP[lidar_id],
                # The source intensity is a constant (100) for every point; it carries no information.
                "intensity_valid": False,
            },
        )

        last_end_us = -1
        for sd in tqdm.tqdm(channel_rows, desc=f"Process {lidar_id}"):
            path = resolve_sensor_file(self.root_dir, self.split, sd["filename"])
            if not path.exists():
                self.logger.warning(f"{lidar_id}: missing file {path}, skipped")
                continue
            points = read_lidar_points(path)
            xyz = points[:, :3].astype(np.float64)
            in_range = np.linalg.norm(xyz, axis=1) > MIN_RANGE_M
            xyz = xyz[in_range]
            if not len(xyz):
                continue

            frame_end_us = round_us(sd["timestamp"])
            frame_start_us = frame_end_us - LIDAR_SWEEP_DURATION_US
            if frame_end_us <= last_end_us or frame_start_us not in sequence_timestamp_interval_us:
                self.logger.warning(f"{lidar_id}: frame {frame_end_us} out of order / range, skipped")
                continue

            # Per-point time from the position in the beam-major revolution, then decompensate from the
            # sweep timestamp (the compensation reference) to each point's own time.
            fraction, _ = sweep_fraction(xyz)
            # (computed in int64: np.clip on uint64 can yield the 'Q' dtype char, which zarr 3 rejects)
            offset_us = np.clip(
                np.round(fraction * LIDAR_SWEEP_DURATION_US).astype(np.int64), 0, LIDAR_SWEEP_DURATION_US
            )
            point_ts_us = (frame_start_us + offset_us).astype(np.uint64)
            xyz_raw = motion_compensator.motion_decompensate_points(
                sensor_id=lidar_id,
                xyz_reftime=xyz.astype(np.float32),
                timestamp_us=point_ts_us,
                frame_start_timestamp_us=frame_start_us,
                frame_end_timestamp_us=frame_end_us,
                reference_timestamp_us=frame_end_us,
            )

            # (the range filter was applied to the source points; only drop degenerate rays here)
            direction, distance_m, keep = points_to_rays(xyz_raw.astype(np.float64), 0.0)
            intensity = np.clip(points[in_range, 3][keep] / 255.0, 0.0, 1.0).astype(np.float32)

            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=point_ts_us[keep],
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity.reshape(1, -1),
                frame_timestamps_us=np.array([frame_start_us, frame_end_us], dtype=np.uint64),
                generic_data={},
                generic_meta_data={"lyft_sample_data_token": sd["token"]},
            )
            last_end_us = frame_end_us

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_camera(
        self,
        tables: LyftTables,
        camera_id: str,
        frames: List[Tuple[Dict[str, Any], int]],
        camera_correction_us: int,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store a rectified pinhole camera (global shutter)."""
        channel_rows = [sd for sd, _ in frames]
        T_camera_rig = self._static_extrinsic(tables, channel_rows, camera_id).astype(np.float32)
        poses_writer.store_static_pose(source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig)

        first_path = resolve_sensor_file(self.root_dir, self.split, channel_rows[0]["filename"])
        width, height = image_resolution(first_path)
        K = np.array(tables.calibrated_sensors[channel_rows[0]["calibrated_sensor_token"]]["camera_intrinsic"])
        intrinsics_writer.store_camera_intrinsics(
            camera_id=camera_id,
            camera_model_parameters=IdealPinholeCameraModelParameters(
                resolution=np.array([width, height], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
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
                "lyft_channel": CAMERA_MAP[camera_id],
                "lyft_camera_time_correction_us": camera_correction_us,
            },
        )

        for sd, frame_ts in tqdm.tqdm(frames, desc=f"Process {camera_id}"):
            if frame_ts not in sequence_timestamp_interval_us:
                continue
            path = resolve_sensor_file(self.root_dir, self.split, sd["filename"])
            if not path.exists():
                self.logger.warning(f"{camera_id}: missing file {path}, skipped")
                continue
            with path.open("rb") as f:
                image_binary = f.read()
            camera_writer.store_frame(
                image_binary_data=image_binary,
                image_format="jpeg",
                frame_timestamps_us=np.array([frame_ts, frame_ts], dtype=np.uint64),
                generic_data={},
                generic_meta_data={
                    "lyft_sample_data_token": sd["token"],
                    "lyft_timestamp_us": round_us(sd["timestamp"]),
                    "lyft_camera_time_correction_us": camera_correction_us,
                },
            )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        tables: LyftTables,
        samples: List[Dict[str, Any]],
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
    ) -> None:
        """Store the keyframe annotations (global frame) relative to ``world_global``."""
        observations: List[CuboidTrackObservation] = []
        unmapped: Dict[str, int] = {}
        for sample in samples:
            timestamp_us = round_us(sample["timestamp"])
            for ann in tables.annotations_by_sample.get(sample["token"], []):
                instance = tables.instances[ann["instance_token"]]
                category = tables.categories[instance["category_token"]]["name"]
                class_id = LYFT_CATEGORY_MAP.get(category)
                if class_id is None:
                    unmapped[category] = unmapped.get(category, 0) + 1
                    continue
                observations.append(
                    CuboidTrackObservation(
                        track_id=ann["instance_token"],
                        class_id=class_id,
                        timestamp_us=timestamp_us,
                        reference_frame_id="world_global",
                        reference_frame_timestamp_us=timestamp_us,
                        bbox3=BBox3.from_array(
                            lyft_box_to_bbox3_array(ann["translation"], ann["size"], ann["rotation"])
                        ),
                        source=LabelSource.EXTERNAL,
                    )
                )
        if unmapped:
            self.logger.warning(f"Skipped cuboids with unmapped categories: {unmapped}")

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(observations)
            self.logger.info(f"Stored {len(observations)} cuboid observations")
        else:
            self.logger.info("No cuboid annotations found (test split?)")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="lyft-v4")
@click.option(
    "--split",
    type=str,
    default="train",
    show_default=True,
    help="Kaggle split prefix under --root-dir (<split>_data, <split>_images, <split>_lidar); only train has boxes",
)
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="Scene name(s) to convert, e.g. host-a101-lidar0-... (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one scene name per line (e.g. tools/data_converter/lyft/valid_scenes.txt)",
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
    "camera_time_correction",
    "--camera-time-correction/--no-camera-time-correction",
    default=True,
    help="Apply the measured per-vehicle camera timestamp correction (a101/a102: -40 ms, others 0)",
)
@click.pass_context
def lyft_v4(ctx, sequence_ids, **kwargs):
    """Lyft Level 5 perception dataset (Kaggle release) conversion (V4 format)"""

    config = LyftConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    LyftConverter4.convert(config)
