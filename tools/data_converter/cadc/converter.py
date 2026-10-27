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

"""CADC (Canadian Adverse Driving Conditions) to NCore V4 converter."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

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
from tools.data_converter.cadc.utils import (
    CADC_CATEGORY_MAP,
    CAMERA_MAP,
    LIDAR_ID,
    LIDAR_SENSOR_MODEL,
    NOVATEL_FIELDS,
    Calibration,
    cadc_box_to_bbox3_array,
    list_sequences,
    novatel_to_T_enu_imu,
    read_annotations,
    read_calibration,
    read_lidar,
    read_novatel,
    read_timestamps_us,
    split_sequence_id,
    sweep_point_times_us,
)
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    extend_pose_timeline,
    points_to_rays,
    select_sequence_ids,
    write_sequence_meta,
)


# Per-point lidar times extend ~+-60 ms around the frame timestamp (100 ms sweep, forward-facing at the
# frame timestamp); pad the sequence interval and extrapolate the ego trajectory into the padding.
SEQUENCE_INTERVAL_MARGIN_US = 150_000

# Drop degenerate returns only (CADC has no zero-range points; the closest returns are ~3 m).
MIN_RANGE_M = 0.1


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class CadcConverter4Config(FileBasedDataConverterConfig):
    """Configuration for CADC to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Drop cuboids whose dataset-provided lidar point count is below this value (55% of CADC cuboids are
    # annotated far beyond the lidar range / fully occluded and contain no points).
    min_box_points: int = 1


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class CadcConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting labeled CADC drives to NCore V4.

    One NCore sequence per drive (``<date>_<drive>``, e.g. ``2019_02_27_0033``), 50-100 frames at ~3.3 Hz
    (every third 10 Hz lidar sweep), each with one lidar sweep, eight camera images and one NovAtel record.

    - Rig: CADC ``base_link`` (x forward, y left, z up), the vehicle frame of the calibration;
      ``T_BASELINK_LIDAR`` is a pure translation, so the lidar and cuboid frames only shift.
    - Poses: NovAtel INSPVAX records (post-processed) at the frame timestamps. Positions go through ECEF into a
      true-north local ENU frame anchored at the first fix (no ``utm`` dependency), attitude as in the devkit
      (body x right, y forward, z up). ``rig -> world = T_ENU_IMU @ inv(T_LIDAR_GPSIMU) @ inv(T_BASELINK_LIDAR)``,
      re-anchored at the first frame; ``world_global`` is that local ENU frame. Raw NovAtel records are kept as
      poses generic data.
    - Lidar (``lidar_top``, VLP-32C): each file holds one sweep in firing order (clockwise), already
      motion-compensated to the frame timestamp. Per-point times are derived from the azimuth progression
      (forward-facing at the frame timestamp) and the points are de-skewed back to raw per-point-time rays.
      Intensity is already in [0, 1]; no structured model (``model_element=None``).
    - Cameras: eight 1280x1024 PNG cameras sharing the frame timestamp. The released images are already
      undistorted, so an ideal pinhole from ``K`` is stored (skew dropped); the plumb_bob coefficients are kept as
      provenance. Global shutter. Per-date calibration (only ``CAM00`` moved on 2019_02_27).
    - Cuboids: lidar frame at the frame timestamp, stored relative to ``rig`` at that time; length is
      ``dimensions.y`` (box heading), width ``dimensions.x``, yaw about z. Track ids are ``<sequence>_<uuid>``
      (some uuids recur in neighbouring drives). Cuboids with fewer than ``min_box_points`` dataset-counted lidar
      points are dropped.
    """

    def __init__(self, config: CadcConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.min_box_points = config.min_box_points

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: CadcConverter4Config) -> List[str]:
        """Drives under the root (all with annotations and NovAtel poses), optionally sub-selected."""
        available = list_sequences(UPath(config.root_dir))
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: CadcConverter4Config) -> CadcConverter4:
        return CadcConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single CADC drive to NCore V4 format."""
        date, drive = split_sequence_id(sequence_id)
        drive_dir = self.root_dir / date / drive
        labeled = drive_dir / "labeled"
        self.logger.info(f"Converting CADC drive {sequence_id}")

        calib = read_calibration(self.root_dir / date / "calib")

        # --- Frame timestamps + NovAtel poses ------------------------------------------------
        lidar_ts_us = read_timestamps_us(labeled / "lidar_points" / "timestamps.txt")
        novatel_ts_us = read_timestamps_us(labeled / "novatel" / "timestamps.txt")
        n_frames = len(lidar_ts_us)
        assert n_frames >= 2 and len(novatel_ts_us) == n_frames, "Need >= 2 frames with one NovAtel record each"
        assert np.all(np.diff(novatel_ts_us.astype(np.int64)) > 0), "NovAtel timestamps not strictly increasing"
        novatel_rows = read_novatel(labeled / "novatel" / "data", n_frames)
        T_enu_imu, enu_origin = novatel_to_T_enu_imu(novatel_rows)

        # rig (base_link) -> lidar -> GPS/IMU -> ENU   (T_A_B maps B -> A)
        T_enu_rig = T_enu_imu @ se3_inverse(calib.T_lidar_gpsimu) @ se3_inverse(calib.T_baselink_lidar)

        # --- Active sensors ----------------------------------------------------------------------
        camera_ids = self.get_active_camera_ids(list(CAMERA_MAP))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])

        camera_ts_us: Dict[str, np.ndarray] = {}
        for camera_id in camera_ids:
            index, _ = CAMERA_MAP[camera_id]
            camera_ts_us[camera_id] = read_timestamps_us(labeled / f"image_{index}" / "timestamps.txt")

        # --- Sequence time interval ----------------------------------------------------------------
        seq_start_us = min(int(lidar_ts_us[0]), int(novatel_ts_us[0])) - SEQUENCE_INTERVAL_MARGIN_US
        seq_end_us = max(int(lidar_ts_us[-1]), int(novatel_ts_us[-1])) + SEQUENCE_INTERVAL_MARGIN_US
        for ts in camera_ts_us.values():
            seq_start_us = min(seq_start_us, int(ts.min()))
            seq_end_us = max(seq_end_us, int(ts.max()))
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Re-anchor poses (first rig pose = world_global anchor) -------------------------------
        T_world_world_global = T_enu_rig[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_enu_rig).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, novatel_ts_us, seq_start_us, sequence_timestamp_interval_us.end
        )

        # --- Writers ------------------------------------------------------------------------------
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
                "source_dataset": "cadc",
                "cadc_date": date,
                "cadc_drive": drive,
                "world_global": "cadc:local_enu_at_first_novatel_fix",
                "world_global_origin_lat_lon_ellipsoidal_height": list(enu_origin),
            },
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "cadc:calib_extrinsics_yaml",
                "egomotion_type": "cadc:novatel_inspvax_enu",
                "rig_frame": "cadc:base_link",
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
        poses_writer.set_generic_data(
            data={"novatel_data": novatel_rows, "novatel_timestamps_us": novatel_ts_us.astype(np.uint64)},
            meta_data={"novatel_field_names": NOVATEL_FIELDS},
        )

        # --- Sensors ------------------------------------------------------------------------------
        T_lidar_rig_f32 = calib.T_baselink_lidar.astype(np.float32)  # lidar -> rig
        if lidar_ids:
            self._decode_lidar(
                labeled=labeled,
                n_frames=n_frames,
                lidar_ts_us=lidar_ts_us,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_sensor_rig=T_lidar_rig_f32,
                T_rig_world=T_rig_world,
                pose_timestamps_us=pose_timestamps_us,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            labeled=labeled,
            calib=calib,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            camera_ts_us=camera_ts_us,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            sequence_id=sequence_id,
            drive_dir=drive_dir,
            lidar_ts_us=lidar_ts_us,
            calib=calib,
            store_writer=store_writer,
            component_groups=component_groups,
        )

        # --- Finalize -----------------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        labeled: UPath,
        n_frames: int,
        lidar_ts_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_sensor_rig: np.ndarray,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """De-skew the frame-time-compensated sweeps back to raw per-point-time rays."""
        poses_writer.store_static_pose(source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_sensor_rig)
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={
                "sensor_model": LIDAR_SENSOR_MODEL,
                "per_point_time": "derived: clockwise azimuth progression, forward-facing at the frame timestamp",
            },
        )
        compensator = MotionCompensator.from_sensor_rig(
            sensor_id=LIDAR_ID,
            T_sensor_rig=T_sensor_rig,
            T_rig_worlds=T_rig_world,
            T_rig_worlds_timestamps_us=pose_timestamps_us,
        )

        last_frame_ts: Optional[Tuple[int, int]] = None
        for frame in tqdm.tqdm(range(n_frames), desc="Process lidar"):
            points = read_lidar(labeled / "lidar_points" / "data" / f"{frame:010d}.bin")
            xyz = points[:, :3].astype(np.float64)
            ref_ts = int(lidar_ts_us[frame])
            point_ts = sweep_point_times_us(xyz, ref_ts)

            frame_ts = (min(int(point_ts.min()), ref_ts), max(int(point_ts.max()), ref_ts))
            if (
                last_frame_ts is not None and (frame_ts[0] <= last_frame_ts[0] or frame_ts[1] <= last_frame_ts[1])
            ) or not (frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us):
                self.logger.warning(f"lidar frame {frame}: non-monotonic / out-of-range window {frame_ts}, skipped")
                continue
            last_frame_ts = frame_ts

            # points are expressed in the lidar frame at the frame timestamp -> raw per-point sensor frame
            xyz_raw = compensator.motion_decompensate_points(
                sensor_id=LIDAR_ID,
                xyz_reftime=xyz.astype(np.float32),
                timestamp_us=point_ts,
                frame_start_timestamp_us=frame_ts[0],
                frame_end_timestamp_us=frame_ts[1],
                reference_timestamp_us=ref_ts,
            )
            direction, distance_m, keep = points_to_rays(xyz_raw.astype(np.float64), MIN_RANGE_M)
            intensity = np.clip(points[keep, 3], 0.0, 1.0).astype(np.float32)

            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=point_ts[keep],
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity.reshape(1, -1),
                frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                generic_data={},
                generic_meta_data={"cadc_frame_index": frame, "reference_timestamp_us": ref_ts},
            )

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        labeled: UPath,
        calib: Calibration,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        camera_ts_us: Dict[str, np.ndarray],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the eight undistorted pinhole cameras."""
        for camera_id in camera_ids:
            index, _ = CAMERA_MAP[camera_id]
            cam = calib.cameras[index]

            # camera -> lidar -> rig
            T_camera_rig = (calib.T_baselink_lidar @ cam.T_lidar_camera).astype(np.float32)
            poses_writer.store_static_pose(source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig)

            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id,
                camera_model_parameters=IdealPinholeCameraModelParameters(
                    resolution=np.array([cam.width, cam.height], dtype=np.uint64),
                    shutter_type=ShutterType.GLOBAL,
                    external_distortion_parameters=None,
                    principal_point=np.array([cam.K[0, 2], cam.K[1, 2]], dtype=np.float32),
                    focal_length=np.array([cam.K[0, 0], cam.K[1, 1]], dtype=np.float32),
                ),
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={
                    "cadc_camera": f"image_{index}",
                    "cadc_camera_name": cam.name,
                    "cadc_plumb_bob_distortion": [float(x) for x in cam.distortion],
                    "cadc_camera_matrix_skew": float(cam.K[0, 1]),
                },
            )

            image_dir = labeled / f"image_{index}" / "data"
            last_ts = -1
            for frame, ts in enumerate(tqdm.tqdm(camera_ts_us[camera_id].tolist(), desc=f"Process {camera_id}")):
                if ts <= last_ts or ts not in sequence_timestamp_interval_us:
                    self.logger.warning(f"{camera_id} frame {frame}: non-monotonic / out-of-range timestamp, skipped")
                    continue
                last_ts = ts
                with (image_dir / f"{frame:010d}.png").open("rb") as f:
                    image_binary = f.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="png",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"cadc_frame_index": frame},
                )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        sequence_id: str,
        drive_dir: UPath,
        lidar_ts_us: np.ndarray,
        calib: Calibration,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
    ) -> None:
        """Store the per-frame lidar-frame cuboids relative to ``rig`` at the frame timestamp."""
        annotations = read_annotations(drive_dir / "3d_ann.json")
        assert len(annotations) == len(lidar_ts_us), "3d_ann.json must have one entry per frame"

        observations: List[CuboidTrackObservation] = []
        dropped_points = 0
        unmapped: Dict[str, int] = {}
        for frame, (entry, ts) in enumerate(zip(annotations, lidar_ts_us.tolist())):
            for cuboid in entry["cuboids"]:
                if int(cuboid.get("points_count") or 0) < self.min_box_points:
                    dropped_points += 1
                    continue
                class_id = CADC_CATEGORY_MAP.get(cuboid["label"])
                if class_id is None:
                    unmapped[cuboid["label"]] = unmapped.get(cuboid["label"], 0) + 1
                    continue
                observations.append(
                    CuboidTrackObservation(
                        track_id=f"{sequence_id}_{cuboid['uuid']}",
                        class_id=class_id,
                        timestamp_us=int(ts),
                        reference_frame_id="rig",
                        reference_frame_timestamp_us=int(ts),
                        bbox3=BBox3.from_array(cadc_box_to_bbox3_array(cuboid, calib.T_baselink_lidar)),
                        source=LabelSource.EXTERNAL,
                    )
                )
        self.logger.info(f"Dropped {dropped_points} cuboids with fewer than {self.min_box_points} lidar points")
        if unmapped:
            self.logger.warning(f"Skipped cuboids with unmapped labels: {unmapped}")

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(observations)
            self.logger.info(f"Stored {len(observations)} cuboid observations")
        else:
            self.logger.info("No cuboid annotations stored")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="cadc-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="CADC drive(s) to convert as <date>_<drive>, e.g. 2019_02_27_0033 (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one sequence id per line (e.g. tools/data_converter/cadc/valid_scenes.txt)",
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
    "--min-box-points",
    type=click.IntRange(min=0),
    default=1,
    show_default=True,
    help="Drop cuboids whose dataset-provided lidar point count (points_count) is below this value (0 keeps all)",
)
@click.pass_context
def cadc_v4(ctx, sequence_ids, **kwargs):
    """CADC (Canadian Adverse Driving Conditions) conversion (V4 format)"""

    config = CadcConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    CadcConverter4.convert(config)
