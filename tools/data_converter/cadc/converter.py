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

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, MotionCompensator, se3_inverse
from ncore.impl.data.types import (
    BBox3,
    CuboidTrackObservation,
    LabelSource,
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
from tools.data_converter.cadc.utils import (
    CADC_CATEGORY_MAP,
    CAMERA_MAP,
    IMAGE_GEOMETRY_NOTE,
    LABEL_PERIOD_US,
    LIDAR_ID,
    LIDAR_PER_POINT_TIME,
    LIDAR_SENSOR_MODEL,
    NOVATEL_FIELDS,
    STATIC_CLASSES,
    TIMESTAMPS_NOTE,
    CadcUndistorter,
    Calibration,
    cadc_box_to_bbox3_array,
    drop_decoded_frame,
    encode_png,
    list_sequences,
    match_timestamps,
    novatel_records_to_inspvax_layout,
    novatel_to_T_enu_imu,
    read_annotations,
    read_calibration,
    read_lidar,
    read_novatel,
    read_novatel_records,
    read_raw_stream,
    read_rgb,
    read_timestamps_us,
    select_label_span,
    split_sequence_id,
    stored_camera_params,
    sweep_point_times_us,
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
    label_window_meta,
    load_rig_origin,
    longest_label_run,
    points_to_rays,
    read_rig_origin_config,
    restrict_pose_timeline,
    select_sequence_ids,
    sequence_meta_extras,
    write_sequence_meta,
)


# Per-point lidar times extend ~+-60 ms around the frame timestamp (100 ms sweep, forward-facing at the
# frame timestamp); pad the sequence interval and extrapolate the ego trajectory into the padding.
SEQUENCE_INTERVAL_MARGIN_US = 150_000

# Drop degenerate returns only (CADC has no zero-range points; the closest returns are ~3 m).
MIN_RANGE_M = 0.1

RIG_ORIGIN_JSON = UPath(__file__).parent / "rig_origin.json"

# raw10hz: labelled <-> raw matching tolerances, RTK coverage, and the labelled-vs-RTK pose check
MATCH_TOL_SENSOR_US = 1
MATCH_TOL_POSE_US = 1_000
RTK_MAX_GAP_US = 50_000
POSE_CHECK_MAX_M = 0.10
POSE_CHECK_MAX_DEG = 0.10
MAX_LABEL_GAP_US = 450_000
MAX_DATA_GAP_US = 250_000


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class CadcConverter4Config(PublicConverterConfig):
    """Configuration for CADC to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Drop cuboids whose dataset-provided lidar point count is below this value (55% of CADC cuboids are
    # annotated far beyond the lidar range / fully occluded and contain no points).
    min_box_points: int = 1
    # "labelled": the 3.3 Hz labelled release; "raw10hz": the 10 Hz raw streams inside the label span
    frames: Literal["labelled", "raw10hz"] = "labelled"
    # raw10hz inputs: folder of the extracted raw.zip in the drive folder, pose / lidar sources, image handling
    raw_subdir: str = "raw"
    raw_pose_source: Literal["novatel_rtk", "novatel"] = "novatel_rtk"
    raw_lidar_source: Literal["corrected", "uncorrected"] = "corrected"
    raw_image_mode: Literal["undistort"] = "undistort"
    png_compress_level: int = 3
    # Keep only the first N label instants (smoke tests); raw10hz then keeps 3 (N - 1) + 1 frames
    max_label_frames: Optional[int] = None


# -----------------------------------------------------------------------------
# Inputs (labelled / raw 10 Hz)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class LidarFrameInput:
    path: UPath
    reference_ts_us: int
    source_index: int
    labelled_index: int  # -1 between labels


@dataclass(frozen=True)
class CameraFrameInput:
    path: UPath
    ts_us: int
    source_index: int
    labelled_index: int


@dataclass
class CadcInputs:
    """Everything the writer stage needs, independent of the frame mode"""

    frames_mode: str  # "labelled_3hz" | "raw_10hz"
    lidar: List[LidarFrameInput]
    lidar_accounting: FrameAccounting
    lidar_corrected: bool  # files motion-compensated to the reference time (de-skewed by the converter)
    cameras: Dict[str, List[CameraFrameInput]]
    camera_accounting: Dict[str, FrameAccounting]
    pose_rows: np.ndarray  # [M, 15] NOVATEL_FIELDS layout
    pose_ts_us: np.ndarray  # [M] strictly increasing
    pose_source_rows: np.ndarray  # [M, F] the records as read (poses generic data)
    pose_field_names: List[str]
    pose_generic_key: str  # "novatel_data" | "novatel_rtk_data" | ...
    anchor_index: int  # record of the first labelled NovAtel timestamp
    labelled_lidar_ts_us: np.ndarray  # [n] label instants
    annotations: List[Dict[str, Any]]  # 3d_ann.json entries of the label instants
    image_mode: str  # "passthrough" | "undistort"
    sources: Dict[str, str]
    pose_source_check: Optional[Dict[str, Any]] = None
    label_window: Optional[Dict[str, Any]] = field(default=None)


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class CadcConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting labeled CADC drives to NCore V4.

    One NCore sequence per drive (``<date>_<drive>``, e.g. ``2019_02_27_0033``). ``--frames labelled`` (the
    production mode, ``convert_args_ncorev2.txt``): 50-100 frames at ~3.3 Hz (every third 10 Hz lidar sweep), each
    with one lidar sweep, eight camera images and one NovAtel record. ``--frames raw10hz`` (an option, unused for
    production; needs the raw release): the 10 Hz raw streams from the first to the last label instant (raw records
    at the labelled timestamps), 100 Hz post-processed RTK poses, raw images undistorted by the converter into the
    labelled geometry; labels stay at the 3.3 Hz label instants. A sensor frame of a label instant is never dropped
    silently: the drive fails instead (``LabelledFrameDropped``).

    - Rig: CADC ``base_link`` (rear-axle centre, x forward, y left, z up; CADC paper Sec. IV) moved straight down
      onto the road by the dataset constant of ``rig_origin.json`` (``RigOriginPosesWriter`` re-expresses
      extrinsics, trajectory and anchor; cuboids follow). ``T_BASELINK_LIDAR`` is a pure translation. All
      internal computations stay in ``base_link``.
    - Poses: NovAtel records (labelled: the post-processed rows of the label instants; raw: ``novatel_rtk``).
      Positions go through ECEF into a true-north local ENU frame anchored at the first labelled fix (no ``utm``
      dependency), attitude as in the devkit (body x right, y forward, z up).
      ``base_link -> world = T_ENU_IMU @ inv(T_LIDAR_GPSIMU) @ inv(T_BASELINK_LIDAR)``, re-anchored at the first
      labelled record; ``world_global`` is that local ENU frame. The records are kept as poses generic data.
    - Lidar (``lidar_top``, VLP-32C): each file holds one sweep in firing order (clockwise), motion-compensated to
      the frame timestamp (phase-lock angle, forward). Per-point times are derived from the azimuth progression
      and the points are de-skewed back to raw per-point-time rays. Intensity is already in [0, 1]; no structured
      model (``model_element=None``).
    - Cameras: eight 1280x1024 PNG cameras sharing the frame timestamp. The labelled images are treated as
      undistorted (new camera matrix ``K``, CADC paper; accepted 2026-11-05, not confirmed by the data), so an ideal
      pinhole from ``K`` is stored (skew dropped); the plumb_bob coefficients are kept as provenance. Global shutter. Per-date calibration (only ``CAM00`` moved on
      2019_02_27).
    - Cuboids: lidar frame at the label instant (labelled LiDAR timestamp), stored relative to ``rig`` at that
      time; length is ``dimensions.y`` (box heading), width ``dimensions.x``, yaw about z. Track ids are
      ``<sequence>_<uuid>`` (some uuids recur in neighbouring drives). Cuboids with fewer than ``min_box_points``
      dataset-counted lidar points are dropped.
    """

    def __init__(self, config: CadcConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.min_box_points = config.min_box_points
        self.frames = config.frames
        self.raw_subdir = config.raw_subdir
        self.raw_pose_source = config.raw_pose_source
        self.raw_lidar_source = config.raw_lidar_source
        self.raw_image_mode = config.raw_image_mode
        self.png_compress_level = config.png_compress_level
        self.max_label_frames = config.max_label_frames
        self.rig_origin_mode = config.rig_origin
        self.rig_origin_offset = config.rig_origin_offset_m
        self.provenance = converter_provenance(config, converter_name="cadc-v4")

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: CadcConverter4Config) -> List[str]:
        """Drives under the root (all with annotations and NovAtel poses; raw10hz: and raw streams), optionally
        sub-selected."""
        available = list_sequences(UPath(config.root_dir), config.frames, config.raw_subdir)
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: CadcConverter4Config) -> CadcConverter4:
        return CadcConverter4(config)

    # -------------------------------------------------------------------------
    # Input stage
    # -------------------------------------------------------------------------

    def _label_count(self, n: int) -> int:
        return n if self.max_label_frames is None else min(n, self.max_label_frames)

    def _inputs_labelled(self, drive_dir: UPath, camera_ids: List[str]) -> CadcInputs:
        """Today's 3.3 Hz labelled release"""
        labeled = drive_dir / "labeled"
        lidar_ts_us = read_timestamps_us(labeled / "lidar_points" / "timestamps.txt")
        novatel_ts_us = read_timestamps_us(labeled / "novatel" / "timestamps.txt")
        assert len(lidar_ts_us) >= 2 and len(novatel_ts_us) == len(lidar_ts_us), (
            "Need >= 2 frames with one NovAtel record each"
        )
        assert np.all(np.diff(novatel_ts_us.astype(np.int64)) > 0), "NovAtel timestamps not strictly increasing"
        n = self._label_count(len(lidar_ts_us))
        novatel_rows = read_novatel(labeled / "novatel" / "data", n)

        lidar = [
            LidarFrameInput(labeled / "lidar_points" / "data" / f"{i:010d}.bin", int(lidar_ts_us[i]), i, i)
            for i in range(n)
        ]
        cameras: Dict[str, List[CameraFrameInput]] = {}
        camera_accounting: Dict[str, FrameAccounting] = {}
        for camera_id in camera_ids:
            index, _ = CAMERA_MAP[camera_id]
            ts = read_timestamps_us(labeled / f"image_{index}" / "timestamps.txt")
            m = min(len(ts), n) if self.max_label_frames is not None else len(ts)
            cameras[camera_id] = [
                CameraFrameInput(labeled / f"image_{index}" / "data" / f"{i:010d}.png", int(ts[i]), i, i)
                for i in range(m)
            ]
            camera_accounting[camera_id] = FrameAccounting(source_frames=m, kept=m)
        return CadcInputs(
            frames_mode="labelled_3hz",
            lidar=lidar,
            lidar_accounting=FrameAccounting(source_frames=n, kept=n),
            lidar_corrected=True,
            cameras=cameras,
            camera_accounting=camera_accounting,
            pose_rows=novatel_rows,
            pose_ts_us=novatel_ts_us[:n],
            pose_source_rows=novatel_rows,
            pose_field_names=list(NOVATEL_FIELDS),
            pose_generic_key="novatel_data",
            anchor_index=0,
            labelled_lidar_ts_us=lidar_ts_us[:n],
            annotations=self._annotations(drive_dir, n),
            image_mode="passthrough",
            sources={
                "lidar": "labeled/lidar_points",
                "cameras": "labeled/image_0X (undistorted by the dataset)",
                "poses": "labeled/novatel",
                "labels": "3d_ann.json",
            },
        )

    def _inputs_raw10hz(self, drive_dir: UPath, camera_ids: List[str]) -> CadcInputs:
        """The 10 Hz raw streams from the first to the last label instant"""
        labeled = drive_dir / "labeled"
        raw_dir = drive_dir / self.raw_subdir
        lab_lidar_ts = read_timestamps_us(labeled / "lidar_points" / "timestamps.txt")
        lab_novatel_ts = read_timestamps_us(labeled / "novatel" / "timestamps.txt")
        n = self._label_count(len(lab_lidar_ts))
        assert n >= 2 and len(lab_novatel_ts) >= n, "Need >= 2 label instants with one NovAtel record each"
        lab_lidar_ts, lab_novatel_ts = lab_lidar_ts[:n], lab_novatel_ts[:n]

        # LiDAR: raw records at the labelled timestamps, everything between the first and the last
        lidar_name = "lidar_points_corrected" if self.raw_lidar_source == "corrected" else "lidar_points"
        lidar_stream = read_raw_stream(raw_dir, lidar_name)
        lidar_matched = match_timestamps(lab_lidar_ts, lidar_stream.timestamps_us, MATCH_TOL_SENSOR_US)
        lidar_kept, lidar_accounting = select_label_span(lidar_stream, lidar_matched)
        labelled_of = {int(r): k for k, r in enumerate(lidar_matched.tolist())}
        lidar = [
            LidarFrameInput(lidar_stream.path(i), int(lidar_stream.timestamps_us[i]), i, labelled_of.get(i, -1))
            for i in lidar_kept
        ]

        cameras: Dict[str, List[CameraFrameInput]] = {}
        camera_accounting: Dict[str, FrameAccounting] = {}
        for camera_id in camera_ids:
            index, _ = CAMERA_MAP[camera_id]
            lab_ts = read_timestamps_us(labeled / f"image_{index}" / "timestamps.txt")[:n]
            stream = read_raw_stream(raw_dir, f"image_{index}")
            matched = match_timestamps(lab_ts, stream.timestamps_us, MATCH_TOL_SENSOR_US)
            kept, camera_accounting[camera_id] = select_label_span(stream, matched)
            cam_labelled = {int(r): k for k, r in enumerate(matched.tolist())}
            cameras[camera_id] = [
                CameraFrameInput(stream.path(i), int(stream.timestamps_us[i]), i, cam_labelled.get(i, -1)) for i in kept
            ]

        # Poses: every record of the pose stream (cut to the sequence interval by the writer stage)
        rows_raw, pose_ts, field_names = read_novatel_records(raw_dir / self.raw_pose_source)
        order = np.argsort(pose_ts.astype(np.int64), kind="stable")
        rows_raw, pose_ts = rows_raw[order], pose_ts[order]
        keep = np.r_[True, np.diff(pose_ts.astype(np.int64)) > 0]
        rows_raw, pose_ts = rows_raw[keep], pose_ts[keep]
        pose_rows = novatel_records_to_inspvax_layout(rows_raw, field_names)
        pose_matched = match_timestamps(lab_novatel_ts, pose_ts, MATCH_TOL_POSE_US)
        anchor_index = int(pose_matched[0])
        lab_rows = read_novatel(labeled / "novatel" / "data", n)
        pose_source_check = self._pose_source_check(lab_rows, pose_rows, pose_matched, anchor_index)

        source_start = int(lidar_stream.timestamps_us.min())
        source_end = int(lidar_stream.timestamps_us.max())
        annotations = self._annotations(drive_dir, n)
        run = longest_label_run(lab_lidar_ts.tolist())
        assert run is not None
        label_window = label_window_meta(
            run,
            source_start,
            source_end,
            max_label_gap_us=MAX_LABEL_GAP_US,
            min_labelled_s=0.0,
            policy="cadc_label_span",
            empty_label_instants_us=self._empty_label_instants(annotations, lab_lidar_ts),
            max_data_gap_us=MAX_DATA_GAP_US,
        )
        return CadcInputs(
            frames_mode="raw_10hz",
            lidar=lidar,
            lidar_accounting=lidar_accounting,
            lidar_corrected=self.raw_lidar_source == "corrected",
            cameras=cameras,
            camera_accounting=camera_accounting,
            pose_rows=pose_rows,
            pose_ts_us=pose_ts,
            pose_source_rows=rows_raw,
            pose_field_names=field_names,
            pose_generic_key=f"{self.raw_pose_source}_data",
            anchor_index=anchor_index,
            labelled_lidar_ts_us=lab_lidar_ts,
            annotations=annotations,
            image_mode=self.raw_image_mode,
            sources={
                "lidar": f"{self.raw_subdir}/{lidar_name}",
                "cameras": f"{self.raw_subdir}/image_0X undistorted by the converter",
                "poses": f"{self.raw_subdir}/{self.raw_pose_source}",
                "labels": "3d_ann.json",
            },
            pose_source_check=pose_source_check,
            label_window=label_window,
        )

    @staticmethod
    def _pose_source_check(
        lab_rows: np.ndarray, pose_rows: np.ndarray, matched: np.ndarray, anchor_index: int
    ) -> Dict[str, Any]:
        """ENU poses of the labelled rows vs the matched raw pose records (both with the ENU origin at the first
        labelled record); raises above POSE_CHECK_MAX_M / POSE_CHECK_MAX_DEG"""
        T_lab, _ = novatel_to_T_enu_imu(lab_rows, origin_index=0)
        T_raw, _ = novatel_to_T_enu_imu(pose_rows, origin_index=anchor_index)
        T_raw = T_raw[matched]
        dp = float(np.linalg.norm(T_lab[:, :3, 3] - T_raw[:, :3, 3], axis=1).max())
        R = np.einsum("nji,njk->nik", T_lab[:, :3, :3], T_raw[:, :3, :3])
        dr = float(np.degrees(Rotation.from_matrix(R).magnitude()).max())
        check = {"n": int(len(matched)), "max_position_m": round(dp, 6), "max_attitude_deg": round(dr, 6)}
        if dp > POSE_CHECK_MAX_M or dr > POSE_CHECK_MAX_DEG:
            raise ValueError(f"raw poses disagree with the labelled NovAtel rows: {check}")
        return check

    def _annotations(self, drive_dir: UPath, n: int) -> List[Dict[str, Any]]:
        annotations = read_annotations(drive_dir / "3d_ann.json")
        assert len(annotations) >= n, "3d_ann.json must have one entry per label instant"
        return annotations[:n]

    def _kept_cuboids(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            c
            for c in entry["cuboids"]
            if int(c.get("points_count") or 0) >= self.min_box_points and c["label"] in CADC_CATEGORY_MAP
        ]

    def _empty_label_instants(self, annotations: List[Dict[str, Any]], label_ts_us: np.ndarray) -> List[int]:
        return [int(t) for entry, t in zip(annotations, label_ts_us.tolist()) if not self._kept_cuboids(entry)]

    # -------------------------------------------------------------------------
    # Writer stage
    # -------------------------------------------------------------------------

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single CADC drive to NCore V4 format."""
        date, drive = split_sequence_id(sequence_id)
        drive_dir = self.root_dir / date / drive
        self.logger.info(f"Converting CADC drive {sequence_id} ({self.frames})")

        calib = read_calibration(self.root_dir / date / "calib")
        camera_ids = self.get_active_camera_ids(list(CAMERA_MAP))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])
        if self.frames == "raw10hz":
            inputs = self._inputs_raw10hz(drive_dir, camera_ids)
        else:
            inputs = self._inputs_labelled(drive_dir, camera_ids)

        # rig (base_link) -> lidar -> GPS/IMU -> ENU   (T_A_B maps B -> A); ENU origin at the anchor record
        T_enu_imu, enu_origin = novatel_to_T_enu_imu(inputs.pose_rows, origin_index=inputs.anchor_index)
        T_enu_rig = T_enu_imu @ se3_inverse(calib.T_lidar_gpsimu) @ se3_inverse(calib.T_baselink_lidar)

        # --- Sequence time interval ----------------------------------------------------------------
        lidar_ref = [f.reference_ts_us for f in inputs.lidar]
        camera_ts = [f.ts_us for frames in inputs.cameras.values() for f in frames]
        if inputs.frames_mode == "labelled_3hz":
            pose_ts = inputs.pose_ts_us.astype(np.int64)
            seq_start_us = min(lidar_ref[0], int(pose_ts[0])) - SEQUENCE_INTERVAL_MARGIN_US
            seq_end_us = max(lidar_ref[-1], int(pose_ts[-1])) + SEQUENCE_INTERVAL_MARGIN_US
            if camera_ts:
                seq_start_us, seq_end_us = min(seq_start_us, min(camera_ts)), max(seq_end_us, max(camera_ts))
        else:
            seq_start_us = min([lidar_ref[0]] + camera_ts) - SEQUENCE_INTERVAL_MARGIN_US
            seq_end_us = max([lidar_ref[-1]] + camera_ts) + SEQUENCE_INTERVAL_MARGIN_US
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Re-anchor poses (first labelled record = world_global anchor), base_link frame -----------
        T_world_world_global = T_enu_rig[inputs.anchor_index].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_enu_rig).astype(np.float32)
        pose_rows_out, pose_ts_out = inputs.pose_source_rows, inputs.pose_ts_us
        if inputs.frames_mode == "labelled_3hz":
            T_rig_world, pose_timestamps_us = extend_pose_timeline(
                T_rig_world, inputs.pose_ts_us, seq_start_us, sequence_timestamp_interval_us.end
            )
        else:
            ts = inputs.pose_ts_us.astype(np.int64)
            inside = (ts >= seq_start_us) & (ts <= sequence_timestamp_interval_us.end)
            if ts[0] > seq_start_us or ts[-1] < sequence_timestamp_interval_us.end:
                raise ValueError(f"{self.raw_pose_source} does not cover the sequence interval")
            covered = ts[
                (ts >= seq_start_us - RTK_MAX_GAP_US) & (ts <= sequence_timestamp_interval_us.end + RTK_MAX_GAP_US)
            ]
            if len(covered) < 2 or int(np.diff(covered).max()) > RTK_MAX_GAP_US:
                raise ValueError(f"{self.raw_pose_source} has a gap > {RTK_MAX_GAP_US} us in the sequence interval")
            T_rig_world, pose_timestamps_us = restrict_pose_timeline(
                T_rig_world, inputs.pose_ts_us, seq_start_us, sequence_timestamp_interval_us.end
            )
            pose_rows_out, pose_ts_out = inputs.pose_source_rows[inside], inputs.pose_ts_us[inside]

        # stored rig frame: base_link moved onto the road (re-expressed by the poses writer)
        rig_origin = load_rig_origin(
            RIG_ORIGIN_JSON, mode=self.rig_origin_mode, offset_override_m=self.rig_origin_offset
        )
        # validator FAILs known for this drive (rig_origin.json): reported as KNOWN_FAIL, apart from real failures
        known_fails = (read_rig_origin_config(RIG_ORIGIN_JSON)[0].get("known_validator_fails") or {}).get(sequence_id)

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
                "cadc_frames": inputs.frames_mode,
                "cadc_sources": inputs.sources,
                "cadc_label_period_us": LABEL_PERIOD_US,
                "cadc_timestamps": TIMESTAMPS_NOTE,
                **({"label_window": inputs.label_window} if inputs.label_window is not None else {}),
                **({"known_validator_fails": known_fails} if known_fails else {}),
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
                "calibration_type": "cadc:calib_extrinsics_yaml",
                "egomotion_type": f"cadc:{'novatel_inspvax' if inputs.frames_mode == 'labelled_3hz' else self.raw_pose_source}_enu",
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
        key = inputs.pose_generic_key
        name = key[: -len("_data")]
        pose_meta: Dict[str, Any] = {f"{name}_field_names": inputs.pose_field_names}
        if inputs.pose_source_check is not None:
            pose_meta["pose_source_check"] = inputs.pose_source_check
        poses_writer.set_generic_data(
            data={key: pose_rows_out, f"{name}_timestamps_us": pose_ts_out.astype(np.uint64)},
            meta_data=pose_meta,
        )

        # --- Sensors ------------------------------------------------------------------------------
        T_lidar_rig_f32 = calib.T_baselink_lidar.astype(np.float32)  # lidar -> rig (base_link)
        if lidar_ids:
            self._decode_lidar(
                inputs=inputs,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_sensor_rig=T_lidar_rig_f32,
                T_rig_world=T_rig_world,
                pose_timestamps_us=pose_timestamps_us,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            inputs=inputs,
            calib=calib,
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
            inputs=inputs,
            calib=calib,
            store_writer=store_writer,
            component_groups=component_groups,
            rig_origin=rig_origin,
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
        inputs: CadcInputs,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_sensor_rig: np.ndarray,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """De-skew the frame-time-compensated sweeps back to raw per-point-time rays (uncorrected raw sweeps are
        stored as read)."""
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

        accounting = inputs.lidar_accounting
        last_frame_ts: Optional[Tuple[int, int]] = None
        for f in tqdm.tqdm(inputs.lidar, desc="Process lidar"):
            points = read_lidar(f.path)
            xyz = points[:, :3].astype(np.float64)
            ref_ts = f.reference_ts_us
            point_ts = sweep_point_times_us(xyz, ref_ts)

            frame_ts = (min(int(point_ts.min()), ref_ts), max(int(point_ts.max()), ref_ts))
            inside = frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us
            if (
                last_frame_ts is not None and (frame_ts[0] <= last_frame_ts[0] or frame_ts[1] <= last_frame_ts[1])
            ) or not inside:
                reason = "non_monotonic_window" if inside else "outside_interval"
                self.logger.warning(f"lidar frame {f.source_index}: window {frame_ts} skipped ({reason})")
                drop_decoded_frame(accounting, reason, f.labelled_index, f"lidar frame {f.source_index}")
                continue
            last_frame_ts = frame_ts

            if inputs.lidar_corrected:
                # points are expressed in the lidar frame at the frame timestamp -> raw per-point sensor frame
                xyz_raw = compensator.motion_decompensate_points(
                    sensor_id=LIDAR_ID,
                    xyz_reftime=xyz.astype(np.float32),
                    timestamp_us=point_ts,
                    frame_start_timestamp_us=frame_ts[0],
                    frame_end_timestamp_us=frame_ts[1],
                    reference_timestamp_us=ref_ts,
                )
            else:
                xyz_raw = xyz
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
                generic_meta_data={
                    "cadc_frame_index": f.source_index,
                    "cadc_labelled_index": f.labelled_index,
                    "reference_timestamp_us": ref_ts,
                },
            )
        lidar_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        inputs: CadcInputs,
        calib: Calibration,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the eight cameras: labelled PNGs passed through, or raw PNGs undistorted into the labelled
        geometry (ideal pinhole with K)."""
        for camera_id in camera_ids:
            index, _ = CAMERA_MAP[camera_id]
            cam = calib.cameras[index]

            # camera -> lidar -> rig
            T_camera_rig = (calib.T_baselink_lidar @ cam.T_lidar_camera).astype(np.float32)
            poses_writer.store_static_pose(source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig)

            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id, camera_model_parameters=stored_camera_params(cam, camera_id, inputs.image_mode)
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            meta: Dict[str, Any] = {
                "cadc_camera": f"image_{index}",
                "cadc_camera_name": cam.name,
                "cadc_plumb_bob_distortion": [float(x) for x in cam.distortion],
                "cadc_camera_matrix_skew": float(cam.K[0, 1]),
                "cadc_image_geometry": IMAGE_GEOMETRY_NOTE,
                "cadc_image_source": (
                    "labeled PNG (passthrough)"
                    if inputs.image_mode == "passthrough"
                    else "raw PNG undistorted by the converter (OpenCV pinhole(K, D) -> ideal pinhole(K), bilinear)"
                ),
            }
            undistorter: Optional[CadcUndistorter] = None
            if inputs.image_mode == "undistort":
                undistorter = CadcUndistorter(cam)
                meta["cadc_png_compress_level"] = self.png_compress_level
            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data=meta,
            )

            accounting = inputs.camera_accounting[camera_id]
            last_ts = -1
            for f in tqdm.tqdm(inputs.cameras[camera_id], desc=f"Process {camera_id}"):
                ts = f.ts_us
                if ts <= last_ts or ts not in sequence_timestamp_interval_us:
                    reason = "non_increasing_timestamp" if ts <= last_ts else "outside_interval"
                    self.logger.warning(f"{camera_id} frame {f.source_index}: skipped ({reason})")
                    drop_decoded_frame(accounting, reason, f.labelled_index, f"{camera_id} frame {f.source_index}")
                    continue
                last_ts = ts
                if undistorter is not None:
                    image_binary = encode_png(undistorter.apply(read_rgb(f.path)), self.png_compress_level)
                else:
                    with f.path.open("rb") as fp:
                        image_binary = fp.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="png",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"cadc_frame_index": f.source_index, "cadc_labelled_index": f.labelled_index},
                )
            camera_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        sequence_id: str,
        inputs: CadcInputs,
        calib: Calibration,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        rig_origin: RigOrigin,
    ) -> None:
        """Store the per-instant lidar-frame cuboids relative to ``rig`` at the label instant."""
        observations: List[CuboidTrackObservation] = []
        dropped_points = 0
        unmapped: Dict[str, int] = {}
        for entry, ts in zip(inputs.annotations, inputs.labelled_lidar_ts_us.tolist()):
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
        # storage order = time order, so every track's stamps increase (validator cuboid_track_time)
        observations.sort(key=lambda o: o.timestamp_us)

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(rig_origin.cuboid_observations(observations))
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
@click.option(
    "--frames",
    type=click.Choice(["labelled", "raw10hz"]),
    default="labelled",
    show_default=True,
    help="'labelled': the 3.3 Hz labelled release; 'raw10hz': the 10 Hz raw streams inside the label span",
)
@click.option(
    "--raw-subdir", type=str, default="raw", show_default=True, help="Folder of the extracted raw.zip in a drive"
)
@click.option(
    "--raw-pose-source",
    type=click.Choice(["novatel_rtk", "novatel"]),
    default="novatel_rtk",
    show_default=True,
    help="raw10hz poses: post-processed RTK records (100 Hz) or real-time INSPVAX (20 Hz)",
)
@click.option(
    "--raw-lidar-source",
    type=click.Choice(["corrected", "uncorrected"]),
    default="corrected",
    show_default=True,
    help="raw10hz sweeps: lidar_points_corrected (de-skewed by the converter) or lidar_points (stored as read)",
)
@click.option(
    "--raw-image-mode",
    type=click.Choice(["undistort"]),
    default="undistort",
    show_default=True,
    help="raw10hz images: undistorted into the labelled geometry (ideal pinhole with K)",
)
@click.option(
    "--png-compress-level",
    type=click.IntRange(0, 9),
    default=3,
    show_default=True,
    help="PNG compression level of the undistorted raw images",
)
@click.option(
    "--max-label-frames",
    type=click.IntRange(min=2),
    default=None,
    help="Keep only the first N label instants (smoke tests)",
)
@public_converter_options
@click.pass_context
def cadc_v4(ctx, sequence_ids, **kwargs):
    """CADC (Canadian Adverse Driving Conditions) conversion (V4 format)"""

    config = CadcConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    CadcConverter4.convert(config)
