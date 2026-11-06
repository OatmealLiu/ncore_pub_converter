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

"""KITTI-360 to NCore V4 converter: each drive is cut into ~20 s segments, one NCore sequence each."""

from __future__ import annotations

import functools
import json
import logging
import shutil

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import click
import numpy as np
import tqdm

from scipy.spatial.transform import Rotation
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
from ncore.impl.data_converter.base import BaseDataConverterConfig, FileBasedDataConverter
from tools.data_converter.cli import cli, public_converter_options
from tools.data_converter.converter_utils import (
    RIG_FRAME_NOTE,
    FrameAccounting,
    LabelRun,
    PublicConverterConfig,
    RigOriginPosesWriter,
    converter_provenance,
    label_window_meta,
    load_rig_origin,
    points_to_rays,
    read_sequence_list,
    restrict_pose_timeline,
    sequence_meta_extras,
    write_sequence_meta,
)
from tools.data_converter.kitti360.utils import (
    CAMERA_MAP,
    FISHEYE_CAMERA_MAP,
    LIDAR_ID,
    OXTS_FIELD_NAMES,
    STATIC_CLASSES,
    T_POSE_RIG,
    DriveFrames,
    DroppedRange,
    Kitti360Box,
    Kitti360Segment,
    SegmentPlanParams,
    box_to_bbox3_array,
    class_id_from_name,
    fit_opencv_fisheye_to_mei,
    gap_fill_poses,
    list_frame_indices,
    list_sequences,
    parse_segment_id,
    plan_drive_segments,
    plan_sha1,
    read_boxes,
    read_calib_cam_to_pose,
    read_calib_cam_to_velo,
    read_drive_frames,
    read_mei_yaml,
    read_oxts_rows,
    read_perspective_calibration,
    read_poses,
    read_timestamps_us,
    read_velodyne_scan,
    segment_time_limits,
    static_box_frames,
    valid_pose_rows,
    velodyne_point_timestamps_us,
    write_segment_table,
)


# Drop degenerate returns only (the nearest Velodyne returns are at ~1.8 m).
MIN_RANGE_M = 0.1

# Boxes of one track at one timestamp collapse into one observation only when they agree within these
REPEATED_BOX_MAX_OFFSET_M = 0.01
REPEATED_BOX_MAX_ANGLE_DEG = 0.1

RIG_ORIGIN_JSON = UPath(__file__).parent / "rig_origin.json"

# KITTI-360 folder and image subfolder per camera
CAMERA_DIRS: Dict[str, Tuple[str, str]] = {
    **{camera_id: (folder, "data_rect") for camera_id, folder in CAMERA_MAP.items()},
    **{camera_id: (folder, "data_rgb") for camera_id, folder in FISHEYE_CAMERA_MAP.items()},
}

# OXTS columns of the forward and left velocity (gap timing)
OXTS_VF, OXTS_VL = OXTS_FIELD_NAMES.index("vf"), OXTS_FIELD_NAMES.index("vl")


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class Kitti360Converter4Config(PublicConverterConfig):
    """Configuration for KITTI-360 to NCore V4 conversion."""

    # Drive IDs (all segments of the drive) or segment IDs (<drive>_<first frame:06d>)
    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Convert at most this many frames of each selected segment (smoke tests); None converts the full segment.
    max_frames: Optional[int] = None
    # Box set: "train" (detection classes are identical in "train_full", which only adds stuff classes).
    bbox_set: Literal["train", "train_full"] = "train"
    # Static boxes are emitted for frames inside their visibility window and within this ego distance.
    static_box_radius_m: float = 80.0
    # Keep the raw per-frame OXTS rows as poses generic data.
    store_oxts: bool = True
    # Convert the MEI fisheyes (image_02 / image_03) as OpenCV fisheye cameras (fitted model).
    fisheye: bool = True
    # Segmentation: segment length (0: one segment per run), shortest segment / run, longest bridged pose gap
    segment_seconds: float = 20.0
    min_segment_seconds: float = 10.0
    max_pose_gap_seconds: float = 1.0
    # Poses inside bridged gaps: timed by the OXTS speed along the chord, or linear in time
    gap_interpolation: Literal["oxts-speed", "linear"] = "oxts-speed"
    # Frames kept: inside the KITTI-360 annotation windows (semantic windows, else static-box windows) or all
    label_coverage: Literal["auto", "semantic-windows", "static-boxes", "none"] = "auto"
    # Velodyne sweep duration: 0 = the drive's frame period (~104.6 ms); 100000 reproduces the old timing
    velodyne_sweep_us: int = 0
    # Write the segment plan (segments TSV + dropped TSV); with plan_only, write it and convert nothing
    segment_table: Optional[str] = None
    plan_only: bool = False


# -----------------------------------------------------------------------------
# Drive plans (cached per process: the base class builds a converter per sequence)
# -----------------------------------------------------------------------------


@dataclass
class DrivePlan:
    frames: DriveFrames
    segments: List[Kitti360Segment]
    dropped: List[DroppedRange]
    period_us: int
    sha1: str
    params: SegmentPlanParams
    by_id: Dict[str, Kitti360Segment] = field(default_factory=dict)


@dataclass
class SegmentContext:
    """What a segment's conversion derives before writing anything: plan row, frames, sensors, interval, poses"""

    drive: str
    plan: DrivePlan
    seg: Kitti360Segment
    frames: np.ndarray  # segment frame indices (cut to max_frames)
    sweep_us: int
    camera_ids: List[str]
    lidar_ids: List[str]
    camera_ts_us: Dict[str, np.ndarray]
    interval: HalfClosedInterval
    T_world_world_global: np.ndarray  # first rig pose (KITTI-360 world, float64): the world -> world_global anchor
    T_world_global_world: np.ndarray
    T_rig_world: np.ndarray  # [N, 4, 4] float32 rig -> world (relative to the anchor), source rig frame
    pose_timestamps_us: np.ndarray
    gap_meta: List[List[Any]]  # bridged gaps [a, b, t_b - t_a, method]


def segment_label_window(
    frame_ts_us: np.ndarray, f0: int, f1: int, period_us: int, min_segment_us: int, empty_instants_us: List[int]
) -> Tuple[Dict[str, Any], List[List[int]]]:
    """Sequence meta ``label_window`` of the segment frames f0..f1 (every frame is an annotation instant) and the
    segment's recording holes: a sub-second hole stays inside its segment, widens the label and data gap limits to
    the largest frame step and is listed (``segment_time_limits``)."""
    run = LabelRun(
        first_us=int(frame_ts_us[f0]), last_us=int(frame_ts_us[f1]), instants=f1 - f0 + 1, period_us=period_us
    )
    gap_limit_us, time_holes = segment_time_limits(frame_ts_us, f0, f1, period_us)
    window = label_window_meta(
        run,
        int(frame_ts_us[0]),
        int(frame_ts_us[-1]),
        max_label_gap_us=gap_limit_us,
        min_labelled_s=min_segment_us / 1e6,
        policy="kitti360_segments",
        empty_label_instants_us=empty_instants_us,
        max_data_gap_us=gap_limit_us,
    )
    return window, time_holes


def box_difference(a: BBox3, b: BBox3) -> Tuple[float, float]:
    """(largest centre or extent difference in m, rotation angle between the boxes in deg)"""
    va, vb = a.to_array().astype(np.float64), b.to_array().astype(np.float64)
    offset_m = max(float(np.linalg.norm(va[:3] - vb[:3])), float(np.abs(va[3:6] - vb[3:6]).max()))
    angle = (Rotation.from_euler("xyz", va[6:9]).inv() * Rotation.from_euler("xyz", vb[6:9])).magnitude()
    return offset_m, float(np.degrees(angle))


def merge_repeated_observations(
    observations: Sequence[CuboidTrackObservation],
    max_offset_m: float = REPEATED_BOX_MAX_OFFSET_M,
    max_angle_deg: float = REPEATED_BOX_MAX_ANGLE_DEG,
) -> Tuple[List[CuboidTrackObservation], Dict[str, Any]]:
    """One observation per (track, timestamp), in input order.

    A box that repeats an earlier box of its track at the same timestamp (an object listed in two overlapping
    annotation windows) is dropped when both agree within ``max_offset_m`` (centre and extents) and
    ``max_angle_deg``; any other repeat raises ``ValueError``: two different boxes of one object at one instant
    cannot both be stored (``cuboid_track_ids`` and ``cuboid_track_time`` FAIL on equal stamps) and neither can be
    preferred. Returns the kept observations and the counts for the cuboid meta."""
    first: Dict[Tuple[str, int], CuboidTrackObservation] = {}
    kept: List[CuboidTrackObservation] = []
    dropped = 0
    worst = [0.0, 0.0]  # offset m, angle deg of the dropped repeats
    conflicts: List[str] = []
    for o in observations:
        key = (o.track_id, int(o.timestamp_us))
        if key not in first:
            first[key] = o
            kept.append(o)
            continue
        offset_m, angle_deg = box_difference(first[key].bbox3, o.bbox3)
        if offset_m <= max_offset_m and angle_deg <= max_angle_deg:
            dropped += 1
            worst = [max(worst[0], offset_m), max(worst[1], angle_deg)]
        else:
            conflicts.append(f"track {key[0]} at {key[1]} us: {offset_m:.3f} m / {angle_deg:.2f} deg apart")
    if conflicts:
        raise ValueError(
            f"{len(conflicts)} boxes repeat their track's timestamp with a different box (tolerance {max_offset_m} m "
            f"/ {max_angle_deg} deg): {conflicts[:5]}"
        )
    return kept, {
        "repeated_boxes_dropped": dropped,
        "repeat_tolerance": {"max_offset_m": max_offset_m, "max_angle_deg": max_angle_deg},
        "max_repeat_offset_m": worst[0],
        "max_repeat_angle_deg": worst[1],
    }


def tracks_out_of_time_order(observations: Sequence[CuboidTrackObservation]) -> List[str]:
    """Tracks whose observations step back in time in the given order"""
    last: Dict[str, int] = {}
    out: Dict[str, None] = {}
    for o in observations:
        if o.track_id in last and int(o.timestamp_us) < last[o.track_id]:
            out[o.track_id] = None
        last[o.track_id] = max(int(o.timestamp_us), last.get(o.track_id, int(o.timestamp_us)))
    return list(out)


def _camera_dirs(config: Kitti360Converter4Config) -> Dict[str, Tuple[str, str]]:
    """Active cameras of the config (``--no-cameras`` / ``--camera-ids`` / ``--no-fisheye``)"""
    candidates = {c: d for c, d in CAMERA_DIRS.items() if config.fisheye or c in CAMERA_MAP}
    if config.no_cameras:
        return {}
    if config.camera_ids:
        return {c: d for c, d in candidates.items() if c in config.camera_ids}
    return candidates


def _plan_params(config: Kitti360Converter4Config) -> SegmentPlanParams:
    return SegmentPlanParams(
        segment_us=int(round(config.segment_seconds * 1e6)),
        min_segment_us=int(round(config.min_segment_seconds * 1e6)),
        max_pose_gap_us=int(round(config.max_pose_gap_seconds * 1e6)),
    )


@functools.lru_cache(maxsize=16)
def _cached_plan(
    root_dir: str,
    drive: str,
    cameras: Tuple[Tuple[str, str, str], ...],
    label_coverage: str,
    bbox_set: str,
    params: SegmentPlanParams,
) -> DrivePlan:
    frames = read_drive_frames(UPath(root_dir), drive, {c: (f, s) for c, f, s in cameras}, label_coverage, bbox_set)
    segments, dropped, period = plan_drive_segments(frames, params)
    plan = DrivePlan(frames, segments, dropped, period, plan_sha1(segments), params)
    plan.by_id = {s.segment_id: s for s in segments}
    return plan


def drive_plan(config: Kitti360Converter4Config, drive: str) -> DrivePlan:
    cameras = tuple(sorted((c, f, s) for c, (f, s) in _camera_dirs(config).items()))
    return _cached_plan(
        str(config.root_dir), drive, cameras, config.label_coverage, config.bbox_set, _plan_params(config)
    )


def resolve_requests(config: Kitti360Converter4Config) -> List[Tuple[str, List[str], bool]]:
    """(drive, segment IDs, requested as a whole drive) in request order"""
    available = list_sequences(UPath(config.root_dir))
    if config.sequence_ids:
        requested = list(config.sequence_ids)
    elif config.sequence_list:
        requested = read_sequence_list(config.sequence_list)
    else:
        requested = list(available)
    out: List[Tuple[str, List[str], bool]] = []
    for value in requested:
        drive, first = parse_segment_id(value)
        if drive not in available:
            raise ValueError(f"KITTI-360 drive {drive} not available under {config.root_dir}")
        plan = drive_plan(config, drive)
        if first is None:
            if not plan.segments:
                logging.getLogger(__name__).warning(f"{drive}: no segment in the plan")
            out.append((drive, [s.segment_id for s in plan.segments], True))
        elif value in plan.by_id:
            out.append((drive, [value], False))
        else:
            raise ValueError(f"{value} is not a segment of {drive}; segments: {list(plan.by_id)[:5]}")
    return out


def write_plan(config: Kitti360Converter4Config, drives: List[str], path: UPath) -> None:
    """Segment table of the drives (``--segment-table`` / ``--plan-only``) and a per-drive summary"""
    segments: List[Kitti360Segment] = []
    dropped: List[DroppedRange] = []
    frame_ts: Dict[str, np.ndarray] = {}
    plans = [drive_plan(config, d) for d in drives]
    for plan in plans:
        segments += plan.segments
        dropped += plan.dropped
        frame_ts[plan.frames.drive] = plan.frames.frame_ts_us
    params = _plan_params(config)
    header: Dict[str, object] = {
        "segment_s": params.segment_us / 1e6,
        "min_segment_s": params.min_segment_us / 1e6,
        "max_pose_gap_s": params.max_pose_gap_us / 1e6,
        "label_coverage": config.label_coverage,
        "gap_interpolation": config.gap_interpolation,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_segment_table(path, segments, dropped, header, frame_ts)
    for plan in plans:
        reasons: Dict[str, int] = {}
        for d in plan.dropped:
            reasons[d.reason] = reasons.get(d.reason, 0) + d.last_frame - d.first_frame + 1
        gaps = {g for s in plan.segments for g in s.bridged_gaps}
        sync = ", ".join(f"{c} {dt / 1e3:.1f}" for c, dt in sorted(plan.frames.camera_max_dt_us.items()))
        click.echo(
            f"{plan.frames.drive}: {len(plan.frames.frame_ts_us)} frames, "
            f"{sum(s.last_frame - s.first_frame + 1 for s in plan.segments)} in {len(plan.segments)} segments, "
            f"period {plan.period_us} us, coverage {plan.frames.coverage_source}, bridged gaps {len(gaps)} "
            f"(longest {max((g[2] for g in gaps), default=0) / 1e3:.0f} ms), dropped {reasons}; "
            f"max |camera - Velodyne time| ms: {sync}"
        )
    # scans the plan uses that are empty or not a multiple of 16 bytes
    for plan in plans:
        velodyne = UPath(config.root_dir) / "data_3d_raw" / plan.frames.drive / "velodyne_points" / "data"
        for s in plan.segments:
            for f in range(s.first_frame, s.last_frame + 1):
                size = (velodyne / f"{f:010d}.bin").stat().st_size
                if size == 0 or size % 16:
                    click.echo(f"WARNING {plan.frames.drive} frame {f}: scan of {size} bytes")
    click.echo(f"plan written to {path}")


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class Kitti360Converter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting KITTI-360 drives to NCore V4, one sequence per ~20 s segment.

    Segments (``plan_drive_segments``): the frames of a drive that are posed (or inside a bridged pose gap of at
    most ``max_pose_gap_seconds``), have their scan and every camera image, and lie inside the KITTI-360
    annotation windows form runs; each run is cut into ``segment_seconds`` windows (a short tail merges into the
    previous segment, a run shorter than ``min_segment_seconds`` is dropped). Segment ID
    ``<drive>_<first frame:06d>``; the metadata (``kitti360_segment``, ``label_window``) records the plan.

    Frames and sensors (verified on the data):

    - Rig / ego poses: ``data_poses/<seq>/poses.txt`` gives the GPS/IMU (OXTS) pose (x forward, y right, z down)
      in the KITTI-360 world for a subset of frames, at the frame's Velodyne timestamp, re-axed to x forward,
      y left, z up: the source rig frame of every internal computation. The stored rig is that frame moved
      straight down onto the road by ``rig_origin.json`` (``RigOriginPosesWriter``). Implausible pose rows (down
      axis tilted > 30 deg, e.g. the first row of ``2013_05_28_drive_0004_sync``) are dropped. Frames inside a
      bridged pose gap get explicit poses, timed by the OXTS speed along the chord between the posed frames. The
      first rig pose of the segment is the static ``world -> world_global`` anchor, so ``world_global`` is the
      KITTI-360 world frame.
    - Cameras: the two rectified perspective cameras (``image_00`` / ``image_01``, PNG) with ideal pinhole
      intrinsics from ``P_rect_0x``; the extrinsic of the *rectified* camera is
      ``calib_cam_to_pose @ inv(R_rect_0x)`` (py123d kitti360_parser.py:368-405). Global shutter, frame
      time from each camera's ``timestamps.txt``. The MEI fisheyes (``image_02`` / ``image_03``, mirror
      parameter xi > 2, i.e. > 180 deg field of view) have no NCore model; an OpenCV fisheye model fitted
      to their radial MEI projection is stored instead (sub-pixel up to the image corners).
    - Lidar: the Velodyne HDL-64E, raw (not motion-compensated), extrinsic
      ``calib_cam_to_pose(image_00) @ inv(calib_cam_to_velo)`` (py123d kitti360_helper.py:254-276).
      The timestamp is the camera trigger time when the scanner faces forward, half-way through a
      clockwise revolution starting at the rear; one revolution lasts the drive's frame period (~104.6 ms, 9.56
      Hz), and per-point times follow from the azimuth. No structured model (``model_element=None``). Intensity
      is already in [0, 1].
    - Cuboids: world-frame boxes from ``data_3d_bboxes``, stored relative to ``world_global`` with full
      rotation. Dynamic objects carry one box per frame; static objects one box per drive, emitted for
      every segment frame inside the object's ``[start_frame, end_frame]`` window and within
      ``static_box_radius_m`` of the ego. Only the 19 box-detection classes are kept; track ids are the
      KITTI-360 global ids, the same in every segment of a drive.
    """

    def __init__(self, config: Kitti360Converter4Config) -> None:
        super().__init__(config)

        self.config = config
        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.max_frames = config.max_frames
        self.bbox_set = config.bbox_set
        self.static_box_radius_m = config.static_box_radius_m
        self.store_oxts = config.store_oxts
        self.fisheye = config.fisheye
        self.gap_interpolation = config.gap_interpolation
        self.velodyne_sweep_us = config.velodyne_sweep_us
        self.rig_origin_mode = config.rig_origin
        self.rig_origin_offset = config.rig_origin_offset_m
        self.provenance = converter_provenance(config, converter_name="kitti360-v4")

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: Kitti360Converter4Config) -> List[str]:
        """Segment IDs of the requested drives / segments (drives in request order, segments in time order)."""
        return [sid for _, segment_ids, _ in resolve_requests(config) for sid in segment_ids]

    @staticmethod
    def from_config(config: Kitti360Converter4Config) -> Kitti360Converter4:
        return Kitti360Converter4(config)

    @classmethod
    def convert(cls, config: BaseDataConverterConfig) -> None:
        """Plan the requested drives, then convert their segments. A drive request resumes: segments whose meta
        exists are skipped, partial segment folders removed, and ``<output>/_done/<drive>.json`` is written."""
        config = cast(Kitti360Converter4Config, config)
        logger = logging.getLogger(__name__)
        requests = resolve_requests(config)
        drives = list(dict.fromkeys(drive for drive, _, _ in requests))
        if config.plan_only or config.segment_table:
            table = UPath(config.segment_table or (UPath(config.output_dir) / "kitti360_segments.tsv"))
            write_plan(config, drives, table)
            if config.plan_only:
                return
        output_dir = UPath(config.output_dir)
        for drive, segment_ids, whole_drive in requests:
            for sid in segment_ids:
                folder = output_dir / sid
                if whole_drive and (folder / f"{sid}.json").exists():
                    logger.info(f"{sid}: already converted, skipped")
                    continue
                if whole_drive and folder.exists():
                    shutil.rmtree(str(folder))
                cls.from_config(config).convert_sequence(sid)
            if whole_drive:
                plan = drive_plan(config, drive)
                done = output_dir / "_done"
                done.mkdir(parents=True, exist_ok=True)
                (done / f"{drive}.json").write_text(
                    json.dumps(
                        {
                            "segments": segment_ids,
                            "dropped": [[d.first_frame, d.last_frame, d.reason] for d in plan.dropped],
                            "plan_sha1": plan.sha1,
                        },
                        indent=1,
                    )
                )
        logger.info(f"Finished converting {sum(len(s) for _, s, _ in requests)} segments in {config.output_dir}")

    # -------------------------------------------------------------------------
    # Segment conversion
    # -------------------------------------------------------------------------

    def _segment_context(self, sequence_id: str) -> SegmentContext:
        """The segment's plan row, frames, active sensors, interval and trajectory (reads no sensor data)"""
        drive, _ = parse_segment_id(sequence_id)
        plan = drive_plan(self.config, drive)
        if sequence_id not in plan.by_id:
            raise ValueError(f"{sequence_id} is not a segment of {drive}; segments: {list(plan.by_id)[:5]}")
        seg = plan.by_id[sequence_id]

        frames = np.arange(seg.first_frame, seg.last_frame + 1)
        if self.max_frames is not None:
            frames = frames[: self.max_frames]
        f0, f1 = int(frames[0]), int(frames[-1])
        frame_ts_us = plan.frames.frame_ts_us
        sweep_us = self.velodyne_sweep_us if self.velodyne_sweep_us > 0 else plan.period_us

        # --- Active sensors + segment frames -----------------------------------------------
        all_cameras = {**CAMERA_MAP, **(FISHEYE_CAMERA_MAP if self.fisheye else {})}
        camera_ids = self.get_active_camera_ids(list(all_cameras))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])
        camera_ts_us: Dict[str, np.ndarray] = {}
        for camera_id in camera_ids:
            camera_ts_us[camera_id] = read_timestamps_us(
                self.root_dir / "data_2d_raw" / drive / all_cameras[camera_id] / "timestamps.txt"
            )

        # --- Sequence interval: LiDAR windows of one frame period + camera times -----------
        windows = [
            (int(frame_ts_us[f]) - sweep_us // 2, int(frame_ts_us[f]) - sweep_us // 2 + sweep_us) for f in frames
        ]
        bounds = [windows[0][0], windows[-1][1]] if lidar_ids else []
        for camera_id in camera_ids:
            bounds += [int(camera_ts_us[camera_id][f0]), int(camera_ts_us[camera_id][f1])]
        if not bounds:
            bounds = [int(frame_ts_us[f0]), int(frame_ts_us[f1]) + 1]
        interval = HalfClosedInterval.from_start_end(min(bounds), max(bounds))

        # --- Segment trajectory in the source rig frame (KITTI-360 world) --------------------
        T_world_rig_k360, pose_timestamps_us, gap_meta = self._segment_trajectory(drive, plan, f0, f1, interval)
        T_world_world_global = T_world_rig_k360[0].copy()
        T_world_global_world = se3_inverse(T_world_world_global)
        return SegmentContext(
            drive=drive,
            plan=plan,
            seg=seg,
            frames=frames,
            sweep_us=sweep_us,
            camera_ids=camera_ids,
            lidar_ids=lidar_ids,
            camera_ts_us=camera_ts_us,
            interval=interval,
            T_world_world_global=T_world_world_global,
            T_world_global_world=T_world_global_world,
            T_rig_world=(T_world_global_world @ T_world_rig_k360).astype(np.float32),
            pose_timestamps_us=pose_timestamps_us,
            gap_meta=gap_meta,
        )

    def segment_cuboids(self, sequence_id: str) -> Tuple[List[CuboidTrackObservation], List[int], Dict[str, Any]]:
        """The segment's cuboid observations as ``convert_sequence`` stores them (before the rig origin moves
        ``rig``-referenced boxes; KITTI-360 boxes are in ``world_global``), its label instants without a box and the
        cuboid meta. Reads the plan, poses and boxes only (scans of all segments)."""
        ctx = self._segment_context(sequence_id)
        return self._cuboid_observations(
            ctx.drive,
            ctx.frames,
            ctx.plan.frames.frame_ts_us,
            ctx.T_rig_world,
            ctx.pose_timestamps_us,
            ctx.T_world_global_world,
        )

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert one segment (``<drive>_<first frame:06d>``) to NCore V4 format."""
        ctx = self._segment_context(sequence_id)
        drive, plan, seg, frames = ctx.drive, ctx.plan, ctx.seg, ctx.frames
        root = self.root_dir
        self.logger.info(f"Converting KITTI-360 segment {sequence_id} (frames {seg.first_frame}..{seg.last_frame})")
        f0, f1 = int(frames[0]), int(frames[-1])
        frame_ts_us = plan.frames.frame_ts_us
        sweep_us = ctx.sweep_us
        camera_ids, lidar_ids, camera_ts_us = ctx.camera_ids, ctx.lidar_ids, ctx.camera_ts_us
        lidar_dir = root / "data_3d_raw" / drive / "velodyne_points"
        sequence_timestamp_interval_us = ctx.interval
        T_world_world_global, T_world_global_world = ctx.T_world_world_global, ctx.T_world_global_world
        T_rig_world, pose_timestamps_us, gap_meta = ctx.T_rig_world, ctx.pose_timestamps_us, ctx.gap_meta

        # --- Calibration --------------------------------------------------------------------
        calib_dir = root / "calibration"
        cam_to_pose = read_calib_cam_to_pose(calib_dir / "calib_cam_to_pose.txt")
        T_cam00_velo = read_calib_cam_to_velo(calib_dir / "calib_cam_to_velo.txt")
        perspective = read_perspective_calibration(calib_dir / "perspective.txt")
        T_rig_pose = se3_inverse(T_POSE_RIG)
        T_lidar_rig = (T_rig_pose @ cam_to_pose["image_00"] @ se3_inverse(T_cam00_velo)).astype(np.float32)

        # --- Cuboids (before the writer: empty label instants go into the sequence meta) ----
        observations, empty_instants, cuboid_meta = self._cuboid_observations(
            drive, frames, frame_ts_us, T_rig_world, pose_timestamps_us, T_world_global_world
        )

        # stored rig frame: the OXTS frame moved onto the road (re-expressed by the poses writer)
        rig_origin = load_rig_origin(
            RIG_ORIGIN_JSON, mode=self.rig_origin_mode, offset_override_m=self.rig_origin_offset
        )

        # --- Writers ------------------------------------------------------------------------
        component_groups = ComponentGroupAssignments.create(
            camera_ids=camera_ids,
            lidar_ids=lidar_ids,
            radar_ids=[],
            point_clouds_ids=[],
            camera_labels_ids=[],
            profile=self.component_group_profile,
        )
        # sub-second recording holes stay inside a segment: they widen its gap limits and are listed
        label_window, time_holes = segment_label_window(
            frame_ts_us, f0, f1, plan.period_us, plan.params.min_segment_us, empty_instants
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
                "kitti360_sequence": drive,
                "kitti360_frame_range": [f0, f1],
                "world_global": "kitti360:world",
                "kitti360_segment": {
                    **self._segment_meta(plan, seg, f0, f1, sweep_us, camera_ids, gap_meta),
                    "time_holes": time_holes,
                },
                "label_window": label_window,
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
                "calibration_type": "kitti360:calibration",
                "egomotion_type": "kitti360:data_poses",
                "rig_frame": "kitti360:oxts",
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
        if self.store_oxts:
            self._store_oxts(drive, poses_writer, f0, f1)

        # --- Sensors ------------------------------------------------------------------------
        if lidar_ids:
            self._decode_lidar(
                lidar_dir=lidar_dir,
                frames=frames.tolist(),
                frame_ts_us=frame_ts_us,
                sweep_us=sweep_us,
                source_frames=int(plan.frames.lidar.sum()),
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                T_lidar_rig=T_lidar_rig,
            )

        self._decode_cameras(
            sequence_id=drive,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            camera_frames={c: frames.tolist() for c in camera_ids},
            camera_ts_us=camera_ts_us,
            cam_to_pose=cam_to_pose,
            perspective=perspective,
            calib_dir=calib_dir,
            T_rig_pose=T_rig_pose,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
                {"kitti360_cuboids": cuboid_meta},
            ).store_observations(rig_origin.cuboid_observations(observations))

        # --- Finalize -----------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    def _segment_trajectory(
        self, drive: str, plan: DrivePlan, f0: int, f1: int, interval: HalfClosedInterval
    ) -> Tuple[np.ndarray, np.ndarray, List[List[Any]]]:
        """Rig -> KITTI-360 world poses of a segment (float64): the posed frames in [f0, f1] and the nearest posed
        frame before / after inside the same pose span, explicit poses inside bridged gaps, cut to the interval.
        Returns (poses, timestamps, bridged gaps [a, b, t_b - t_a, method])."""
        ts = plan.frames.frame_ts_us
        pose_frames, T_world_pose = read_poses(self.root_dir / "data_poses" / drive / "poses.txt")
        pose_frames, T_world_pose = valid_pose_rows(pose_frames, T_world_pose, ts)
        T_world_rig = T_world_pose @ T_POSE_RIG
        t_posed = ts[pose_frames]
        split = np.diff(t_posed) > plan.params.max_pose_gap_us  # split[i]: between posed i and i + 1
        lo = int(np.searchsorted(pose_frames, f0))  # first posed frame >= f0
        hi = int(np.searchsorted(pose_frames, f1, side="right")) - 1  # last posed frame <= f1
        if lo > 0 and (lo >= len(pose_frames) or not split[lo - 1]):
            lo -= 1
        if hi < len(pose_frames) - 1 and (hi < 0 or not split[hi]):
            hi += 1
        picked = np.arange(lo, hi + 1)
        samples_t: List[int] = [int(t_posed[i]) for i in picked]
        samples_T: List[np.ndarray] = [T_world_rig[i] for i in picked]
        gaps: List[List[Any]] = []
        oxts_dir = self.root_dir / "data_poses" / drive / "oxts" / "data"
        for i, j in zip(picked[:-1], picked[1:]):
            a, b = int(pose_frames[i]), int(pose_frames[j])
            if b - a <= 1:
                continue
            inner = np.arange(a + 1, b)
            speeds = None
            if self.gap_interpolation == "oxts-speed":
                rows_frames, rows = read_oxts_rows(oxts_dir, list(range(a, b + 1)))
                if len(rows_frames) == b - a + 1:
                    speeds = np.hypot(rows[:, OXTS_VF], rows[:, OXTS_VL])
            T_gap, method = gap_fill_poses(T_world_rig[i], T_world_rig[j], ts[inner], int(ts[a]), int(ts[b]), speeds)
            samples_t += [int(t) for t in ts[inner]]
            samples_T += list(T_gap)
            gaps.append([a, b, int(ts[b] - ts[a]), method])
        order = np.argsort(samples_t)
        T = np.stack(samples_T)[order]
        t = np.asarray(samples_t, dtype=np.uint64)[order]
        if len(t) < 2:
            raise ValueError(f"{drive} [{f0}, {f1}]: fewer than 2 poses in the pose span")
        T_out, ts_out = restrict_pose_timeline(T, t, interval.start, interval.end)
        return T_out, ts_out, gaps

    def _segment_meta(
        self,
        plan: DrivePlan,
        seg: Kitti360Segment,
        f0: int,
        f1: int,
        sweep_us: int,
        camera_ids: List[str],
        gaps: List[List[Any]],
    ) -> Dict[str, Any]:
        ts = plan.frames.frame_ts_us
        return {
            "segment_id": seg.segment_id,
            "drive": seg.drive,
            "run": seg.run,
            "index_in_run": seg.index_in_run,
            "segments_in_run": seg.segments_in_run,
            "first_frame": f0,
            "last_frame": f1,
            "frames": f1 - f0 + 1,
            "first_frame_ts_us": int(ts[f0]),
            "last_frame_ts_us": int(ts[f1]),
            "duration_s": round((int(ts[f1]) - int(ts[f0]) + plan.period_us) / 1e6, 3),
            "max_frames": self.max_frames,
            "bridged_pose_gaps": gaps,
            "cut_before": seg.cut_before,
            "cut_after": seg.cut_after,
            "plan": {
                "segment_s": plan.params.segment_us / 1e6,
                "min_segment_s": plan.params.min_segment_us / 1e6,
                "max_pose_gap_s": plan.params.max_pose_gap_us / 1e6,
                "label_coverage": plan.frames.coverage_source,
                "frame_period_us": plan.period_us,
                "velodyne_sweep_us": sweep_us,
                "gap_interpolation": self.gap_interpolation,
                "cameras": sorted(plan.frames.cameras),
                "plan_sha1": plan.sha1,
            },
        }

    # -------------------------------------------------------------------------
    # OXTS
    # -------------------------------------------------------------------------

    def _store_oxts(self, drive: str, poses_writer: PosesComponent.Writer, first: int, last: int) -> None:
        """Keep the raw 30-field OXTS rows of the segment's frames as poses generic data."""
        oxts_dir = self.root_dir / "data_poses" / drive / "oxts"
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
        sweep_us: int,
        source_frames: int,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        T_lidar_rig: np.ndarray,
    ) -> None:
        """Store the raw Velodyne sweeps; one revolution of ``sweep_us`` centred on the frame time, per-point times
        from the azimuth."""
        poses_writer.store_static_pose(source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_lidar_rig)
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={
                "sensor_model": "Velodyne HDL-64E",
                "per_point_time": (
                    f"derived: clockwise azimuth progression over one revolution of {sweep_us} us, scanner forward at "
                    "the frame timestamp"
                ),
                "velodyne_sweep_us": sweep_us,
            },
        )
        accounting = FrameAccounting(source_frames=source_frames, window="segment")
        accounting.drop("outside_window", source_frames - len(frames))
        for frame in tqdm.tqdm(frames, desc=f"Process {LIDAR_ID}"):
            t = int(frame_ts_us[frame])
            start_us = t - sweep_us // 2
            end_us = start_us + sweep_us
            points = read_velodyne_scan(lidar_dir / "data" / f"{frame:010d}.bin")
            if not len(points):
                raise ValueError(f"{LIDAR_ID} frame {frame}: empty scan {lidar_dir / 'data' / f'{frame:010d}.bin'}")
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
                generic_meta_data={"kitti360_frame_index": frame, "kitti360_frame_timestamp_us": t},
            )
            accounting.keep()
        lidar_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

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
            source_frames = len(list_frame_indices(image_dir, ".png"))
            accounting = FrameAccounting(source_frames=source_frames, window="segment")
            accounting.drop("outside_window", source_frames - len(camera_frames[camera_id]))
            last_ts = -1
            for frame in tqdm.tqdm(camera_frames[camera_id], desc=f"Process {camera_id}"):
                ts = int(camera_ts_us[camera_id][frame])
                if ts <= last_ts or ts not in sequence_timestamp_interval_us:
                    raise ValueError(f"{camera_id} frame {frame}: non-increasing / out-of-range timestamp {ts}")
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
                accounting.keep()
            camera_writer.set_generic_data({}, meta_data={"frame_accounting": accounting.to_meta()})

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _cuboid_observations(
        self,
        drive: str,
        frames: np.ndarray,
        frame_ts_us: np.ndarray,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        T_world_global_world: np.ndarray,
    ) -> Tuple[List[CuboidTrackObservation], List[int], Dict[str, Any]]:
        """Dynamic boxes at their frame and static boxes at the segment frames inside their window near the ego,
        relative to world_global, one per (track, timestamp) and in time order; also the segment frame times without
        any box and the cuboid meta (``kitti360_cuboids``: observation counts, repeated boxes dropped, tracks whose
        XML order was not their time order)."""
        bbox_path = self.root_dir / "data_3d_bboxes" / self.bbox_set / f"{drive}.xml"
        frame_ts = frame_ts_us[frames]
        if not bbox_path.exists():
            self.logger.info(f"No 3D boxes at {bbox_path}")
            return [], [int(t) for t in frame_ts], {}
        boxes: List[Kitti360Box] = _cached_boxes(str(bbox_path))
        frame_ts_of = dict(zip(frames.tolist(), frame_ts.tolist()))
        T_world_global_rig = se3_inverse(T_world_global_world) @ PoseInterpolator(
            T_rig_world.astype(np.float64), pose_timestamps_us
        ).interpolate_to_timestamps(frame_ts.astype(np.uint64), dtype=np.float64)
        ego_xy = T_world_global_rig[:, :2, 3]

        observations: List[CuboidTrackObservation] = []
        n_dynamic = n_static = 0
        for box in boxes:
            bbox3 = BBox3.from_array(box_to_bbox3_array(box))
            if box.frame >= 0:
                ts_list = [frame_ts_of[box.frame]] if box.frame in frame_ts_of else []
                n_dynamic += len(ts_list)
            else:
                ts_list = [
                    frame_ts_of[int(f)] for f in static_box_frames(box, frames, ego_xy, self.static_box_radius_m)
                ]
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
        # one box per (track, timestamp): an object listed in two overlapping annotation windows would repeat its box
        # at the overlap frames (no object is listed twice in the 9 drives; a repeat that differs raises)
        observations, meta = merge_repeated_observations(observations)
        # time order (stable): boxes are emitted in XML order, and a dynamic object's boxes are not always listed in
        # frame order (876 tracks in 194 of the 338 segments, e.g. car 26699 of drive 0009 stepped back 3.1 s in
        # segment 008849); storage order is the track order that readers and cuboid_track_time use
        reordered = tracks_out_of_time_order(observations)
        observations.sort(key=lambda o: o.timestamp_us)
        labelled = {o.timestamp_us for o in observations}
        empty = [int(t) for t in frame_ts if int(t) not in labelled]
        self.logger.info(
            f"{n_dynamic} dynamic and {n_static} static cuboid observations, {meta['repeated_boxes_dropped']} repeated "
            f"boxes dropped, {len(reordered)} tracks put in time order, {len(empty)} empty frames"
        )
        meta = {
            "dynamic_observations": n_dynamic,
            "static_observations": n_static,
            **meta,
            "tracks_reordered_by_time": len(reordered),
        }
        return observations, empty, meta


@functools.lru_cache(maxsize=4)
def _cached_boxes(path: str) -> List[Kitti360Box]:
    return read_boxes(UPath(path))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="kitti360-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="KITTI-360 drive(s) (all their segments) or segment(s) <drive>_<first frame:06d> to convert, e.g. "
    "2013_05_28_drive_0003_sync or 2013_05_28_drive_0003_sync_000002 (multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one drive or segment id per line (e.g. tools/data_converter/kitti360/valid_segments.txt)",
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
    help="Convert at most this many frames of each segment (smoke tests); default: the full segment",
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
@click.option(
    "--segment-seconds",
    type=click.FloatRange(min=0.0),
    default=20.0,
    show_default=True,
    help="Segment length; 0 = one segment per run",
)
@click.option(
    "--min-segment-seconds",
    type=click.FloatRange(min=0.0),
    default=10.0,
    show_default=True,
    help="Shortest segment: shorter tails merge into the previous segment, shorter runs are dropped",
)
@click.option(
    "--max-pose-gap-seconds",
    type=click.FloatRange(min=0.0),
    default=1.0,
    show_default=True,
    help="Bridge pose gaps up to this length (explicit poses), split the drive at longer ones",
)
@click.option(
    "--gap-interpolation",
    type=click.Choice(["oxts-speed", "linear"]),
    default="oxts-speed",
    show_default=True,
    help="Poses inside bridged gaps: timed by the OXTS speed along the chord, or linear in time",
)
@click.option(
    "--label-coverage",
    type=click.Choice(["auto", "semantic-windows", "static-boxes", "none"]),
    default="auto",
    show_default=True,
    help="Keep frames inside the annotation windows (auto: semantic windows, else static-box windows); none: all",
)
@click.option(
    "--velodyne-sweep-us",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Velodyne revolution duration; 0 = the drive's frame period (~104.6 ms), 100000 = the old timing",
)
@click.option("--segment-table", type=str, default=None, help="Write the segment plan TSV (and .dropped.tsv) here")
@click.option("--plan-only", is_flag=True, default=False, help="Write the segment plan and convert nothing")
@public_converter_options
@click.pass_context
def kitti360_v4(ctx, sequence_ids, **kwargs):
    """KITTI-360 conversion (V4 format)"""

    config = Kitti360Converter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    Kitti360Converter4.convert(config)
