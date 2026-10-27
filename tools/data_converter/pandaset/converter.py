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

"""PandaSet to NCore V4 converter."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, se3_inverse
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
    deskew_anchor_points,
    extend_pose_timeline,
    points_to_rays,
    select_sequence_ids,
    write_sequence_meta,
)
from tools.data_converter.pandaset.utils import (
    CAMERA_FROM_MAIN_LIDAR,
    CAMERA_MAP,
    CAMERA_ORIGINAL_DISTORTION,
    FRONT_GT_FROM_MAIN_LIDAR,
    IMAGE_RESOLUTION,
    LIDAR_MAP,
    LIDAR_SENSOR_MODELS,
    PANDASET_CATEGORY_MAP,
    T_POSE_RIG,
    CameraStream,
    estimate_T_pose_sensor,
    list_sequences,
    pandaset_box_to_bbox3_array,
    pose_from_json,
    read_camera_stream,
    read_json,
    read_pickle_gz,
    se3_from_xyz_qwxyz,
    seconds_to_us,
    select_cuboids,
)


# Sensor data extends ~100 ms before the first lidar frame timestamp (the Pandar64 sweep and the
# back camera) and up to ~50 ms after the last one (PandarGT scan lines); pad the sequence interval
# generously and extrapolate the ego trajectory into the padding.
SEQUENCE_INTERVAL_MARGIN_US = 150_000

# Drop degenerate returns only; the Pandar64 sees its own roof mount at ~0.6 m.
MIN_RANGE_M = 0.1


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class PandasetConverter4Config(FileBasedDataConverterConfig):
    """Configuration for PandaSet to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Store the per-point lidar semantic segmentation (76 of 103 sequences) as lidar frame generic data.
    lidar_semseg: bool = True
    # Drop the PandarGT-timed duplicate cuboid of objects that also carry a Pandar64-timed cuboid.
    drop_duplicate_cuboids: bool = True


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class PandasetConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting PandaSet sequences to NCore V4.

    Frames and sensors (verified on the data):

    - Rig / ego poses: ``lidar/poses.json`` is the vehicle pose (x right, y forward, z up) at the
      10 Hz lidar frame timestamps, despite the devkit calling it the lidar pose. It is re-axed to the
      NCore rig (x forward, y left, z up). The first rig pose is the static ``world -> world_global``
      anchor, so ``world_global`` is the PandaSet sequence world frame (local, roughly ENU).
    - Extrinsics: the devkit's static calibration maps Pandar64 points into each camera and into the
      PandarGT. Per sequence, the Pandar64 pose relative to the vehicle frame is anchored through the
      front camera (its world poses + its static calibration), which also absorbs PandaSet's small
      per-sequence vehicle-heading bias. Camera extrinsics are estimated per camera from its own world
      poses, so projections agree with PandaSet's camera poses.
    - Lidars: two sensors in one table (``d`` = 0 Pandar64, 1 PandarGT). Points are shipped in world
      coordinates, motion-compensated per point; each point is mapped back into its sensor frame at its
      own timestamp (raw ray geometry, as NCore expects). No structured model (``model_element=None``).
      Intensity is ``i / 255``. Optional per-point semantic classes go into frame generic data.
    - Cameras: six pinhole cameras, images already undistorted (devkit projects with K only), global
      shutter assumed; repeated frames (same timestamp as the next frame) are dropped.
    - Cuboids: per lidar frame in the world frame (geometric centre, yaw only), stored relative to
      ``world_global`` at the lidar frame timestamp. ``uuid`` is the track id.
    """

    def __init__(self, config: PandasetConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.lidar_semseg = config.lidar_semseg
        self.drop_duplicate_cuboids = config.drop_duplicate_cuboids

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: PandasetConverter4Config) -> List[str]:
        """Sequence folders under the root (all with poses and cuboids), optionally sub-selected."""
        available = list_sequences(UPath(config.root_dir))
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: PandasetConverter4Config) -> PandasetConverter4:
        return PandasetConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single PandaSet sequence to NCore V4 format."""
        seq_dir = self.root_dir / sequence_id
        self.logger.info(f"Converting PandaSet sequence {sequence_id}")

        # --- Vehicle trajectory (rig -> PandaSet world) ------------------------------
        lidar_frame_ts_us = seconds_to_us(read_json(seq_dir / "lidar" / "timestamps.json"))
        T_world_pose = np.stack([pose_from_json(e) for e in read_json(seq_dir / "lidar" / "poses.json")])
        assert len(T_world_pose) == len(lidar_frame_ts_us) >= 2, "Need >= 2 poses matching the lidar frames"
        assert np.all(np.diff(lidar_frame_ts_us.astype(np.int64)) > 0), "Lidar timestamps not strictly increasing"
        n_frames = len(lidar_frame_ts_us)

        # --- Active sensors --------------------------------------------------------------
        camera_ids = self.get_active_camera_ids(list(CAMERA_MAP))
        lidar_ids = self.get_active_lidar_ids(list(LIDAR_MAP))

        # --- Camera streams + extrinsics --------------------------------------------------
        # The front camera is always read: it anchors the lidar extrinsics.
        camera_streams: Dict[str, CameraStream] = {}
        T_pose_camera: Dict[str, np.ndarray] = {}
        for camera_id in sorted(set(camera_ids) | {"camera_front"}):
            stream = read_camera_stream(seq_dir, CAMERA_MAP[camera_id])
            if stream.dropped:
                self.logger.warning(f"{camera_id}: dropped {stream.dropped} repeated camera frames")
            T = estimate_T_pose_sensor(T_world_pose, lidar_frame_ts_us, stream.T_world_camera, stream.timestamps_us)
            assert T is not None, f"No {camera_id} frame within the trajectory time range"
            camera_streams[camera_id] = stream
            T_pose_camera[camera_id] = T

        T_rig_pose = se3_inverse(T_POSE_RIG)
        T_camera_rig = {cam: (T_rig_pose @ T_pose_camera[cam]).astype(np.float32) for cam in camera_ids}

        # main Pandar64 -> pose = (front camera -> pose) @ (main lidar -> front camera)
        T_front_from_main = se3_from_xyz_qwxyz(*CAMERA_FROM_MAIN_LIDAR[CAMERA_MAP["camera_front"]])
        T_lidar_top_rig = T_rig_pose @ T_pose_camera["camera_front"] @ T_front_from_main
        T_lidar_front_rig = T_lidar_top_rig @ se3_inverse(se3_from_xyz_qwxyz(*FRONT_GT_FROM_MAIN_LIDAR))
        T_lidar_rig = {
            "lidar_top": T_lidar_top_rig.astype(np.float32),
            "lidar_front": T_lidar_front_rig.astype(np.float32),
        }

        # --- Sequence time interval ------------------------------------------------------
        seq_start_us = int(lidar_frame_ts_us[0]) - SEQUENCE_INTERVAL_MARGIN_US
        seq_end_us = int(lidar_frame_ts_us[-1]) + SEQUENCE_INTERVAL_MARGIN_US
        for camera_id in camera_ids:
            ts = camera_streams[camera_id].timestamps_us
            seq_start_us = min(seq_start_us, int(ts[0]))
            seq_end_us = max(seq_end_us, int(ts[-1]))
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Re-anchor poses (first rig pose = world_global anchor) -------------------------
        T_world_rig_ps = T_world_pose @ T_POSE_RIG  # rig -> PandaSet world, float64
        T_world_world_global = T_world_rig_ps[0].copy()
        T_world_global_world = se3_inverse(T_world_world_global)
        T_rig_world = (T_world_global_world @ T_world_rig_ps).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, lidar_frame_ts_us, seq_start_us, sequence_timestamp_interval_us.end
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
                "source_dataset": "pandaset",
                "pandaset_sequence": sequence_id,
                "world_global": "pandaset:sequence_world",
            },
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "pandaset:devkit_static_extrinsic_calibration",
                "egomotion_type": "pandaset:lidar_poses_json",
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
        self._store_gps(seq_dir, poses_writer, lidar_frame_ts_us)

        # --- Sensors ---------------------------------------------------------------------
        if lidar_ids:
            self._decode_lidars(
                seq_dir=seq_dir,
                n_frames=n_frames,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                lidar_ids=lidar_ids,
                T_lidar_rig=T_lidar_rig,
                T_world_global_world=T_world_global_world,
                T_rig_world=T_rig_world,
                pose_timestamps_us=pose_timestamps_us,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            seq_dir=seq_dir,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            camera_streams=camera_streams,
            T_camera_rig=T_camera_rig,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            seq_dir=seq_dir,
            store_writer=store_writer,
            component_groups=component_groups,
            lidar_frame_ts_us=lidar_frame_ts_us,
        )

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # GPS
    # -------------------------------------------------------------------------

    def _store_gps(self, seq_dir: UPath, poses_writer: PosesComponent.Writer, lidar_frame_ts_us: np.ndarray) -> None:
        """Keep the raw per-frame GPS (lat/long/height + 2D velocity) as poses generic data."""
        gps_path = seq_dir / "meta" / "gps.json"
        if not gps_path.exists():
            return
        gps = read_json(gps_path)
        fields = ["lat", "long", "height", "xvel", "yvel"]
        data = np.array([[float(g[k]) for k in fields] for g in gps], dtype=np.float64)
        if len(data) != len(lidar_frame_ts_us):
            self.logger.warning(f"GPS has {len(data)} entries for {len(lidar_frame_ts_us)} lidar frames, skipping")
            return
        poses_writer.set_generic_data(
            data={"gps_data": data, "gps_timestamps_us": lidar_frame_ts_us.astype(np.uint64)},
            meta_data={"gps_field_names": fields},
        )

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidars(
        self,
        seq_dir: UPath,
        n_frames: int,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        lidar_ids: List[str],
        T_lidar_rig: Dict[str, np.ndarray],
        T_world_global_world: np.ndarray,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Map the world-frame, per-point compensated points back to raw per-point sensor rays."""
        semseg_dir = seq_dir / "annotations" / "semseg"
        semseg_classes: Optional[Dict[str, str]] = None
        if self.lidar_semseg and (semseg_dir / "classes.json").exists():
            semseg_classes = read_json(semseg_dir / "classes.json")

        lidar_writers: Dict[str, LidarSensorComponent.Writer] = {}
        for lidar_id in lidar_ids:
            poses_writer.store_static_pose(source_frame_id=lidar_id, target_frame_id="rig", pose=T_lidar_rig[lidar_id])
            meta: Dict = {"sensor_model": LIDAR_SENSOR_MODELS[lidar_id]}
            if semseg_classes is not None:
                meta["semantic_classes"] = semseg_classes
            lidar_writers[lidar_id] = store_writer.register_component_writer(
                LidarSensorComponent.Writer,
                component_instance_name=lidar_id,
                group_name=component_groups.lidar_component_groups.get(lidar_id),
                generic_meta_data=meta,
            )

        last_frame_ts: Dict[str, Tuple[int, int]] = {}
        for frame in tqdm.tqdm(range(n_frames), desc="Process lidar"):
            df = read_pickle_gz(seq_dir / "lidar" / f"{frame:02d}.pkl.gz")
            semseg = None
            if semseg_classes is not None and (semseg_dir / f"{frame:02d}.pkl.gz").exists():
                semseg_df = read_pickle_gz(semseg_dir / f"{frame:02d}.pkl.gz")
                assert len(semseg_df) == len(df), "Semseg rows must align with lidar rows"
                semseg = semseg_df["class"].to_numpy()

            xyz_ps = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
            xyz_world = xyz_ps @ T_world_global_world[:3, :3].T + T_world_global_world[:3, 3]
            ts_all_us = (np.rint(df["t"].to_numpy(dtype=np.float64) * 1e6)).astype(np.uint64)
            sensor_column = df["d"].to_numpy()

            for lidar_id in lidar_ids:
                mask = sensor_column == LIDAR_MAP[lidar_id]
                if not mask.any():
                    continue

                ts_us = ts_all_us[mask]
                xyz_sensor = deskew_anchor_points(
                    xyz_world[mask], ts_us, T_rig_world, pose_timestamps_us, T_lidar_rig[lidar_id]
                )
                direction, distance_m, keep = points_to_rays(xyz_sensor, MIN_RANGE_M)
                ts_us = ts_us[keep]
                frame_ts = (int(ts_us.min()), int(ts_us.max()))
                if frame_ts[1] <= frame_ts[0]:
                    frame_ts = (frame_ts[0], frame_ts[0] + 1)

                prev = last_frame_ts.get(lidar_id)
                if (prev is not None and (frame_ts[0] <= prev[0] or frame_ts[1] <= prev[1])) or not (
                    frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us
                ):
                    self.logger.warning(
                        f"{lidar_id} frame {frame}: non-monotonic / out-of-range window {frame_ts}, skipped"
                    )
                    continue
                last_frame_ts[lidar_id] = frame_ts

                intensity = np.clip(df["i"].to_numpy(dtype=np.float32)[mask][keep] / 255.0, 0.0, 1.0)
                generic_data: Dict[str, np.ndarray] = {}
                if semseg is not None:
                    generic_data["semantic_class"] = semseg[mask][keep].astype(np.uint8)

                lidar_writers[lidar_id].store_frame(
                    direction=direction,
                    timestamp_us=ts_us,
                    model_element=None,
                    distance_m=distance_m.reshape(1, -1),
                    intensity=intensity.reshape(1, -1),
                    frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                    generic_data=generic_data,
                    generic_meta_data={"pandaset_frame_index": frame},
                )

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        seq_dir: UPath,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        camera_streams: Dict[str, CameraStream],
        T_camera_rig: Dict[str, np.ndarray],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store undistorted pinhole cameras with per-sequence extrinsics."""
        for camera_id in camera_ids:
            camera_name = CAMERA_MAP[camera_id]
            cam_dir = seq_dir / "camera" / camera_name
            stream = camera_streams[camera_id]

            poses_writer.store_static_pose(
                source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig[camera_id]
            )

            K = read_json(cam_dir / "intrinsics.json")
            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id,
                camera_model_parameters=IdealPinholeCameraModelParameters(
                    resolution=np.array(IMAGE_RESOLUTION, dtype=np.uint64),
                    shutter_type=ShutterType.GLOBAL,
                    external_distortion_parameters=None,
                    principal_point=np.array([K["cx"], K["cy"]], dtype=np.float32),
                    focal_length=np.array([K["fx"], K["fy"]], dtype=np.float32),
                ),
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={
                    "pandaset_camera": camera_name,
                    "pandaset_original_distortion_k1k2p1p2k3": list(CAMERA_ORIGINAL_DISTORTION[camera_name]),
                },
            )

            for frame, ts in tqdm.tqdm(
                zip(stream.frame_indices.tolist(), stream.timestamps_us.tolist()),
                total=len(stream.frame_indices),
                desc=f"Process {camera_id}",
            ):
                if ts not in sequence_timestamp_interval_us:
                    continue
                with (cam_dir / f"{frame:02d}.jpg").open("rb") as f:
                    image_binary = f.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="jpeg",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"pandaset_frame_index": frame},
                )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        seq_dir: UPath,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        lidar_frame_ts_us: np.ndarray,
    ) -> None:
        """Store the per-frame world-frame cuboids relative to ``world_global``."""
        observations: List[CuboidTrackObservation] = []
        unmapped: Dict[str, int] = {}
        for frame, ts in enumerate(tqdm.tqdm(lidar_frame_ts_us.tolist(), desc="Process cuboids")):
            path = seq_dir / "annotations" / "cuboids" / f"{frame:02d}.pkl.gz"
            if not path.exists():
                continue
            df = select_cuboids(read_pickle_gz(path), self.drop_duplicate_cuboids)
            for row in df.to_dict("records"):
                class_id = PANDASET_CATEGORY_MAP.get(row["label"])
                if class_id is None:
                    unmapped[row["label"]] = unmapped.get(row["label"], 0) + 1
                    continue
                observations.append(
                    CuboidTrackObservation(
                        track_id=str(row["uuid"]),
                        class_id=class_id,
                        timestamp_us=int(ts),
                        reference_frame_id="world_global",
                        reference_frame_timestamp_us=int(ts),
                        bbox3=BBox3.from_array(pandaset_box_to_bbox3_array(row)),
                        source=LabelSource.EXTERNAL,
                    )
                )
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
            self.logger.info("No cuboid annotations found")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="pandaset-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="PandaSet sequence folder name(s) to convert, e.g. 001 (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one sequence id per line (e.g. tools/data_converter/pandaset/valid_scenes.txt)",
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
    "lidar_semseg",
    "--lidar-semseg/--no-lidar-semseg",
    default=True,
    help="Store per-point lidar semantic classes (where available) as lidar frame generic data",
)
@click.option(
    "drop_duplicate_cuboids",
    "--drop-duplicate-cuboids/--keep-duplicate-cuboids",
    default=True,
    help="Drop the PandarGT-timed duplicate cuboid of objects that also have a Pandar64-timed cuboid",
)
@click.pass_context
def pandaset_v4(ctx, sequence_ids, **kwargs):
    """PandaSet conversion (V4 format)"""

    config = PandasetConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    PandasetConverter4.convert(config)
