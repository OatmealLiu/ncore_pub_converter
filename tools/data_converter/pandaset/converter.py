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

import io
import logging

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import pandas as pd
import tqdm

from PIL import Image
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
from ncore.impl.data_converter.base import FileBasedDataConverter
from tools.data_converter.cli import cli, public_converter_options
from tools.data_converter.converter_utils import (
    RIG_FRAME_NOTE,
    FrameAccounting,
    PublicConverterConfig,
    RigOrigin,
    RigOriginPosesWriter,
    converter_provenance,
    deskew_anchor_points,
    extend_pose_timeline,
    load_rig_origin,
    points_to_rays,
    select_sequence_ids,
    sequence_meta_extras,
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
    STATIC_CLASSES,
    T_POSE_RIG,
    CameraCapture,
    CameraFrameRecord,
    TriggerModel,
    after_previous_stamp,
    assign_camera_captures,
    check_image_size,
    classify_lidar_skip,
    cuboid_capture_times_us,
    cuboid_lidar,
    estimate_T_pose_sensor_with_spread,
    estimate_trigger_model,
    list_sequences,
    pandargt_rows_fingerprint,
    pandaset_box_to_bbox3_array,
    pose_from_json,
    pose_implied_time_us,
    read_camera_frames,
    read_json,
    read_pickle_gz,
    recovered_time_inconsistent,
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

# Camera extrinsics need at least this many captures with a trustworthy time and pose
MIN_EXTRINSIC_CAPTURES = 5
EXTRINSIC_SPREAD_WARN_M = 0.05
EXTRINSIC_SPREAD_WARN_DEG = 0.1

RIG_ORIGIN_JSON = UPath(__file__).parent / "rig_origin.json"


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class PandasetConverter4Config(PublicConverterConfig):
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
    # Camera frames: "auto" stores one frame per distinct image and recovers stale timestamps; "legacy" keeps the
    # old strictly-increasing timestamp rule (no image compared).
    camera_repeats: Literal["auto", "legacy"] = "auto"
    # How "auto" decides that two frames hold one image: equal JPEG bytes, or near-equal decoded pixels
    camera_image_compare: Literal["md5", "pixels"] = "md5"
    # Camera timestamps within this of the trigger grid (Pandar64 frame time + per-camera offset) are on the grid
    camera_sync_tolerance_us: int = 2000
    # Cuboid stamps: "capture" = median capture time of the box's own LiDAR returns, "lidar-frame" = the frame time
    cuboid_time: Literal["capture", "lidar-frame"] = "capture"


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class PandasetConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting PandaSet sequences to NCore V4.

    Frames and sensors (verified on the data):

    - Rig / ego poses: ``lidar/poses.json`` is the vehicle pose (x right, y forward, z up) at the
      10 Hz lidar frame timestamps, despite the devkit calling it the lidar pose. It is re-axed to the
      NCore rig (x forward, y left, z up), the source rig frame of every internal computation. The
      stored rig is that frame moved onto the road by ``rig_origin.json`` (``RigOriginPosesWriter``
      re-expresses extrinsics, trajectory and anchor). The first rig pose is the static
      ``world -> world_global`` anchor, so ``world_global`` is the PandaSet sequence world frame (local,
      roughly ENU).
    - Extrinsics: the devkit's static calibration maps Pandar64 points into each camera and into the
      PandarGT. Per sequence, the Pandar64 pose relative to the vehicle frame is anchored through the
      front camera (its world poses + its static calibration), which also absorbs PandaSet's small
      per-sequence vehicle-heading bias. Camera extrinsics are estimated per camera from its own world
      poses (captures with a PandaSet timestamp on the trigger grid, the pose of their own sweep's
      frame), so projections agree with PandaSet's camera poses.
    - Lidars: two sensors in one table (``d`` = 0 Pandar64, 1 PandarGT). Points are shipped in world
      coordinates, motion-compensated per point; each point is mapped back into its sensor frame at its
      own timestamp (raw ray geometry, as NCore expects). No structured model (``model_element=None``).
      Intensity is ``i / 255``. Optional per-point semantic classes go into frame generic data.
      Frames whose window does not follow the previous one are skipped (PandarGT repeats:
      ``duplicate_window``) and accounted for in the component metadata.
    - Cameras: six pinhole cameras, images already undistorted (devkit projects with K only), global
      shutter assumed. One frame per distinct image (``assign_camera_captures``): copies that fill a
      missing capture are dropped, stale timestamps of distinct images are recovered from the
      per-camera trigger model; ``--camera-repeats legacy`` keeps the old strictly-increasing rule.
    - Cuboids: per lidar frame in the world frame (geometric centre, yaw only), stored relative to
      ``world_global`` at the median capture time of their own lidar's returns, or with
      ``--cuboid-time lidar-frame`` at the lidar frame timestamp. ``uuid`` is the track id.
    """

    def __init__(self, config: PandasetConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.lidar_semseg = config.lidar_semseg
        self.drop_duplicate_cuboids = config.drop_duplicate_cuboids
        self.camera_repeats = config.camera_repeats
        self.camera_image_compare = config.camera_image_compare
        self.camera_sync_tolerance_us = config.camera_sync_tolerance_us
        self.cuboid_time = config.cuboid_time
        self.rig_origin_mode = config.rig_origin
        self.rig_origin_offset = config.rig_origin_offset_m
        self.provenance = converter_provenance(config, converter_name="pandaset-v4")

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

        # --- Camera captures + extrinsics -------------------------------------------------
        # The front camera is always read: it anchors the lidar extrinsics. Captures outside the provisional
        # interval (the lidar frames +- the margin, widened by every camera timestamp) are dropped.
        camera_frames: Dict[str, List[CameraFrameRecord]] = {}
        for camera_id in sorted(set(camera_ids) | {"camera_front"}):
            camera_frames[camera_id] = read_camera_frames(seq_dir, CAMERA_MAP[camera_id], n_frames)
        all_camera_ts = [f.timestamp_us for frames in camera_frames.values() for f in frames]
        provisional = HalfClosedInterval.from_start_end(
            min(int(lidar_frame_ts_us[0]) - SEQUENCE_INTERVAL_MARGIN_US, min(all_camera_ts)),
            max(int(lidar_frame_ts_us[-1]) + SEQUENCE_INTERVAL_MARGIN_US, max(all_camera_ts)),
        )
        lidar_ts_int = lidar_frame_ts_us.astype(np.int64)
        captures: Dict[str, List[CameraCapture]] = {}
        accounting: Dict[str, FrameAccounting] = {}
        details: Dict[str, Dict[str, Any]] = {}
        T_pose_camera: Dict[str, np.ndarray] = {}
        for camera_id, frames in camera_frames.items():
            trigger = estimate_trigger_model(
                [f.timestamp_us for f in frames], lidar_ts_int, tolerance_us=self.camera_sync_tolerance_us
            )
            if not trigger.ok:
                self.logger.warning(f"{camera_id}: no trigger model ({trigger.to_meta()}); no times recovered")
            captures[camera_id], accounting[camera_id], details[camera_id] = assign_camera_captures(
                frames,
                lidar_ts_int,
                trigger,
                provisional,
                policy=self.camera_repeats,
                image_compare=self.camera_image_compare,
                load_gray=lambda i, c=camera_id: self._load_gray(seq_dir, c, i),
            )
            T_pose_camera[camera_id], details[camera_id]["extrinsic_fit"] = self._camera_extrinsic(
                camera_id, frames, captures[camera_id], trigger, T_world_pose, lidar_frame_ts_us
            )
            self._drop_inconsistent_recovered(
                camera_id, frames, captures, accounting[camera_id], T_world_pose, lidar_frame_ts_us, T_pose_camera
            )
            acc = accounting[camera_id]
            self.logger.info(
                f"{camera_id}: {acc.kept} of {acc.source_frames} frames kept ({acc.dropped}), "
                f"{details[camera_id].get('recovered_frames', 0)} recovered"
            )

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
            if captures[camera_id]:
                seq_start_us = min(seq_start_us, captures[camera_id][0].timestamp_us)
                seq_end_us = max(seq_end_us, captures[camera_id][-1].timestamp_us)
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Re-anchor poses (first rig pose = world_global anchor), source rig frame ---------
        T_world_rig_ps = T_world_pose @ T_POSE_RIG  # rig -> PandaSet world, float64
        T_world_world_global = T_world_rig_ps[0].copy()
        T_world_global_world = se3_inverse(T_world_world_global)
        T_rig_world = (T_world_global_world @ T_world_rig_ps).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, lidar_frame_ts_us, seq_start_us, sequence_timestamp_interval_us.end
        )

        # stored rig frame: the source rig frame moved onto the road (re-expressed by the poses writer)
        rig_origin = load_rig_origin(
            RIG_ORIGIN_JSON, mode=self.rig_origin_mode, offset_override_m=self.rig_origin_offset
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
                "calibration_type": "pandaset:devkit_static_extrinsic_calibration",
                "egomotion_type": "pandaset:lidar_poses_json",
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
            captures=captures,
            accounting=accounting,
            details=details,
            T_camera_rig=T_camera_rig,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            seq_dir=seq_dir,
            store_writer=store_writer,
            component_groups=component_groups,
            lidar_frame_ts_us=lidar_frame_ts_us,
            T_world_rig_ps=T_world_rig_ps,
            T_lidar_top_rig=T_lidar_top_rig,
            rig_origin=rig_origin,
        )

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Camera captures
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_gray(seq_dir: UPath, camera_id: str, index: int) -> np.ndarray:
        with (seq_dir / "camera" / CAMERA_MAP[camera_id] / f"{index:02d}.jpg").open("rb") as f:
            return np.asarray(Image.open(io.BytesIO(f.read())).convert("L"))

    def _camera_extrinsic(
        self,
        camera_id: str,
        frames: List[CameraFrameRecord],
        captures: List[CameraCapture],
        trigger: TriggerModel,
        T_world_pose: np.ndarray,
        lidar_frame_ts_us: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Static pose-frame <- camera transform from the captures with a trustworthy time (PandaSet's, on the trigger
        grid; any with the legacy policy) and pose; the fit spread is returned for the metadata."""
        t_L = lidar_frame_ts_us.astype(np.int64)

        def on_grid(c: CameraCapture) -> bool:
            if self.camera_repeats == "legacy" or not trigger.ok:
                return True
            s = trigger.sweep_of(c.timestamp_us, t_L)
            return abs(c.timestamp_us - (int(t_L[s]) + trigger.offset_us)) <= trigger.tolerance_us

        usable = [c for c in captures if c.timestamp_source == "pandaset" and c.pose_index is not None and on_grid(c)]
        if len(usable) < MIN_EXTRINSIC_CAPTURES:
            raise ValueError(
                f"{camera_id}: only {len(usable)} captures with a trustworthy time and pose "
                f"(need {MIN_EXTRINSIC_CAPTURES})"
            )
        result = estimate_T_pose_sensor_with_spread(
            T_world_pose,
            lidar_frame_ts_us,
            np.stack([frames[c.pose_index].T_world_camera for c in usable if c.pose_index is not None]),
            np.array([c.timestamp_us for c in usable], dtype=np.uint64),
        )
        if result is None:
            raise ValueError(f"No {camera_id} capture within the trajectory time range")
        T, spread_m, spread_deg = result
        if spread_m > EXTRINSIC_SPREAD_WARN_M or spread_deg > EXTRINSIC_SPREAD_WARN_DEG:
            self.logger.warning(f"{camera_id}: extrinsic fit spread {spread_m:.3f} m / {spread_deg:.3f} deg")
        return T, {"captures": len(usable), "translation_spread_m": spread_m, "rotation_spread_deg": spread_deg}

    def _drop_inconsistent_recovered(
        self,
        camera_id: str,
        frames: List[CameraFrameRecord],
        captures: Dict[str, List[CameraCapture]],
        accounting: FrameAccounting,
        T_world_pose: np.ndarray,
        lidar_frame_ts_us: np.ndarray,
        T_pose_camera: Dict[str, np.ndarray],
    ) -> None:
        """Drop recovered captures whose own poses.json entry places the camera at another time (uncertain_time).

        Skipped when the entry is as stale as the timestamp (equal to the pose of the frames that own it)."""
        kept: List[CameraCapture] = []
        for c in captures[camera_id]:
            if c.timestamp_source != "recovered_trigger":
                kept.append(c)
                continue
            frame = frames[c.source_indices[0]]
            owners = [
                f for f in frames if f.timestamp_us == frame.timestamp_us and f.source_index not in c.source_indices
            ]
            if owners and all(
                np.linalg.norm(o.T_world_camera[:3, 3] - frame.T_world_camera[:3, 3]) <= 0.01 for o in owners
            ):
                kept.append(c)
                continue
            implied = pose_implied_time_us(
                T_world_pose, lidar_frame_ts_us, T_pose_camera[camera_id], frame.T_world_camera[:3, 3], c.timestamp_us
            )
            if recovered_time_inconsistent(c.timestamp_us, implied):
                self.logger.warning(f"{camera_id} frame {frame.source_index}: recovered time contradicts its pose")
                accounting.kept -= 1
                accounting.drop("uncertain_time")
                continue
            kept.append(c)
        captures[camera_id] = kept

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
        lidar_accounting = {lidar_id: FrameAccounting(source_frames=n_frames) for lidar_id in lidar_ids}
        skipped: Dict[str, List[Dict[str, Any]]] = {lidar_id: [] for lidar_id in lidar_ids}
        last_fingerprint: Dict[str, Tuple[int, str]] = {}
        for lidar_id in lidar_ids:
            poses_writer.store_static_pose(source_frame_id=lidar_id, target_frame_id="rig", pose=T_lidar_rig[lidar_id])
            meta: Dict = {
                "sensor_model": LIDAR_SENSOR_MODELS[lidar_id],
                "per_point_time": "measured: per-point t of the PandaSet lidar table",
            }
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
                    lidar_accounting[lidar_id].drop("missing_file")
                    skipped[lidar_id].append({"pandaset_frame_index": frame, "reason": "missing_file"})
                    continue
                fingerprint = pandargt_rows_fingerprint(df[mask])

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
                inside = frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us
                if (prev is not None and (frame_ts[0] <= prev[0] or frame_ts[1] <= prev[1])) or not inside:
                    reason = classify_lidar_skip(fingerprint, last_fingerprint.get(lidar_id), inside)
                    lidar_accounting[lidar_id].drop(reason)
                    skipped[lidar_id].append({"pandaset_frame_index": frame, "reason": reason})
                    lost = "" if reason == "duplicate_window" else f", {int(keep.sum())} rays lost"
                    self.logger.warning(f"{lidar_id} frame {frame}: window {frame_ts} skipped ({reason}{lost})")
                    continue
                last_frame_ts[lidar_id] = frame_ts
                last_fingerprint[lidar_id] = fingerprint
                lidar_accounting[lidar_id].keep()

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
        for lidar_id, writer in lidar_writers.items():
            writer.set_generic_data(
                {},
                meta_data={
                    "frame_accounting": lidar_accounting[lidar_id].to_meta(),
                    "skipped_frames": skipped[lidar_id],
                },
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
        captures: Dict[str, List[CameraCapture]],
        accounting: Dict[str, FrameAccounting],
        details: Dict[str, Dict[str, Any]],
        T_camera_rig: Dict[str, np.ndarray],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store undistorted pinhole cameras with per-sequence extrinsics: one frame per capture."""
        for camera_id in camera_ids:
            camera_name = CAMERA_MAP[camera_id]
            cam_dir = seq_dir / "camera" / camera_name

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

            acc = accounting[camera_id]
            for i, capture in enumerate(tqdm.tqdm(captures[camera_id], desc=f"Process {camera_id}")):
                ts = capture.timestamp_us
                if ts not in sequence_timestamp_interval_us:
                    acc.kept -= 1
                    acc.drop("outside_interval")
                    continue
                frame = capture.source_indices[0]
                with (cam_dir / f"{frame:02d}.jpg").open("rb") as f:
                    image_binary = f.read()
                if i == 0:
                    check_image_size(image_binary, IMAGE_RESOLUTION, f"{camera_id} frame {frame}")
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="jpeg",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={
                        "pandaset_frame_index": frame,
                        "pandaset_source_indices": list(capture.source_indices),
                        "timestamp_source": capture.timestamp_source,
                    },
                )
            camera_writer.set_generic_data(
                {}, meta_data={"frame_accounting": acc.to_meta(), "pandaset_camera_frames": details[camera_id]}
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
        T_world_rig_ps: np.ndarray,
        T_lidar_top_rig: np.ndarray,
        rig_origin: RigOrigin,
    ) -> None:
        """Store the per-frame world-frame cuboids relative to ``world_global``, stamped at the lidar frame time or
        (``cuboid_time == "capture"``) at the capture time of their own lidar's returns.

        In capture mode, a frame whose sweep of a lidar repeats the previous frame's (same per-point-time
        fingerprint, the lidar decoder's ``duplicate_window``; every frame's sweeps are fingerprinted, with or without
        boxes) gives that lidar's boxes no capture time of their own: the repeated points carry the previous frame's
        times and were re-compensated with this frame's pose. Those boxes are dropped and counted per frame that drops
        any (``dropped_repeated_sweep``). A box whose capture time is not after its track's previous stamp (a box on
        the Pandar64 sweep seam seen at the end of one sweep and the start of the next) is dropped too and listed with
        its LiDAR and step (``dropped_not_after_previous``), so every track's stamps strictly increase."""
        observations: List[CuboidTrackObservation] = []
        unmapped: Dict[str, int] = {}
        sources: Counter = Counter()
        deltas_ms: List[float] = []
        dropped_repeated: Dict[str, int] = {}  # frame -> boxes dropped (frames that drop boxes only)
        dropped_not_after: Dict[str, int] = {}
        not_after_drops: List[Dict[str, Any]] = []  # frame, track, LiDAR, step to the track's previous stamp
        last_stamp: Dict[str, int] = {}  # track -> last kept capture stamp
        previous_fp: Dict[int, Tuple[int, Tuple[int, str]]] = {}  # sensor -> (frame, fingerprint)
        lidar_of = {d: lidar_id for lidar_id, d in LIDAR_MAP.items()}
        for frame, ts in enumerate(tqdm.tqdm(lidar_frame_ts_us.tolist(), desc="Process cuboids")):
            lidar_df: Optional[pd.DataFrame] = None
            repeated = set()
            if self.cuboid_time == "capture":
                # every frame's sweep fingerprints, before any frame is skipped: a sweep that repeats frame k-1's must
                # be recognised even when frame k-1 has no (mapped) boxes
                lidar_df = read_pickle_gz(seq_dir / "lidar" / f"{frame:02d}.pkl.gz")
                for d in (0, 1):
                    fp = pandargt_rows_fingerprint(lidar_df[lidar_df["d"] == d])
                    prev = previous_fp.get(d)
                    if fp[0] and prev is not None and prev[0] == frame - 1 and prev[1] == fp:
                        repeated.add(d)
                    previous_fp[d] = (frame, fp)
            path = seq_dir / "annotations" / "cuboids" / f"{frame:02d}.pkl.gz"
            if not path.exists():
                continue
            rows = []
            for row in select_cuboids(read_pickle_gz(path), self.drop_duplicate_cuboids).to_dict("records"):
                if PANDASET_CATEGORY_MAP.get(row["label"]) is None:
                    unmapped[row["label"]] = unmapped.get(row["label"], 0) + 1
                else:
                    rows.append(row)
            if not rows:
                continue
            if lidar_df is not None:  # capture mode
                kept = [r for r in rows if cuboid_lidar(r) not in repeated]
                if len(kept) < len(rows):
                    dropped_repeated[str(frame)] = len(rows) - len(kept)
                    self.logger.warning(
                        f"frame {frame}: {[lidar_of[d] for d in sorted(repeated)]} sweep repeats frame {frame - 1}'s, "
                        f"{len(rows) - len(kept)} of its boxes dropped"
                    )
                rows = kept
                if not rows:
                    continue
                lidar_xyz_world = (T_world_rig_ps[frame] @ np.asarray(T_lidar_top_rig, dtype=np.float64))[:3, 3]
                times, row_sources = cuboid_capture_times_us(lidar_df, pd.DataFrame(rows), lidar_xyz_world)
                steps: List[Optional[int]] = []
                keep = after_previous_stamp([str(r["uuid"]) for r in rows], times.tolist(), last_stamp, steps)
                if not all(keep):
                    dropped_not_after[str(frame)] = keep.count(False)
                    for r, step, k in zip(rows, steps, keep):
                        if k:
                            continue
                        lidar = lidar_of[cuboid_lidar(r)]
                        drop = {"frame": frame, "track": str(r["uuid"]), "lidar": lidar, "step_us": step}
                        not_after_drops.append(drop)
                        self.logger.warning(
                            f"frame {frame}: {drop['lidar']} box of track {drop['track']} stamped {step} us after its "
                            "previous box, dropped"
                        )
                    rows = [r for r, k in zip(rows, keep) if k]
                    times, row_sources = times[np.asarray(keep)], [s for s, k in zip(row_sources, keep) if k]
            else:
                times, row_sources = np.full(len(rows), int(ts), dtype=np.int64), ["lidar_frame"] * len(rows)
            sources.update(row_sources)
            for row, t in zip(rows, times.tolist()):
                deltas_ms.append((t - int(ts)) / 1e3)
                observations.append(
                    CuboidTrackObservation(
                        track_id=str(row["uuid"]),
                        class_id=PANDASET_CATEGORY_MAP[row["label"]],
                        timestamp_us=int(t),
                        reference_frame_id="world_global",
                        reference_frame_timestamp_us=int(t),
                        bbox3=BBox3.from_array(pandaset_box_to_bbox3_array(row)),
                        source=LabelSource.EXTERNAL,
                    )
                )
        if unmapped:
            self.logger.warning(f"Skipped cuboids with unmapped labels: {unmapped}")
        if dropped_repeated:
            self.logger.warning(
                f"Dropped {sum(dropped_repeated.values())} boxes of repeated lidar sweeps "
                f"(frames {sorted(int(k) for k in dropped_repeated)})"
            )
        if dropped_not_after:
            self.logger.warning(
                f"Dropped {sum(dropped_not_after.values())} boxes stamped at or before their track's previous box "
                f"(frames {sorted(int(k) for k in dropped_not_after)})"
            )

        if observations:
            d = np.array(deltas_ms)
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
                {
                    "cuboid_time": {
                        "mode": self.cuboid_time,
                        "sources": dict(sources),
                        "capture_minus_frame_ms": {
                            "median": float(np.median(d)),
                            "p5": float(np.percentile(d, 5)),
                            "p95": float(np.percentile(d, 95)),
                        },
                        "dropped_repeated_sweep": {
                            "boxes": int(sum(dropped_repeated.values())),
                            "frames": dropped_repeated,
                        },
                        "dropped_not_after_previous": {
                            "boxes": int(sum(dropped_not_after.values())),
                            "frames": dropped_not_after,
                            "drops": not_after_drops,
                        },
                    }
                },
            ).store_observations(rig_origin.cuboid_observations(observations))
            self.logger.info(f"Stored {len(observations)} cuboid observations ({dict(sources)})")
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
@click.option(
    "--camera-repeats",
    type=click.Choice(["auto", "legacy"]),
    default="auto",
    show_default=True,
    help="Camera frames: 'auto' stores one frame per distinct image and recovers stale timestamps; 'legacy' keeps "
    "only strictly increasing timestamps (the old rule)",
)
@click.option(
    "--camera-image-compare",
    type=click.Choice(["md5", "pixels"]),
    default="md5",
    show_default=True,
    help="How 'auto' finds identical images: equal JPEG bytes, or near-equal decoded pixels at one timestamp",
)
@click.option(
    "--camera-sync-tolerance-us",
    type=int,
    default=2000,
    show_default=True,
    help="Camera timestamps within this of the trigger grid (lidar frame time + camera offset) count as on the grid",
)
@click.option(
    "--cuboid-time",
    type=click.Choice(["capture", "lidar-frame"]),
    default="capture",
    show_default=True,
    help="Cuboid stamps: the median capture time of the box's own lidar returns, or the lidar frame time (old stamps)",
)
@public_converter_options
@click.pass_context
def pandaset_v4(ctx, sequence_ids, **kwargs):
    """PandaSet conversion (V4 format)"""

    config = PandasetConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    PandasetConverter4.convert(config)
