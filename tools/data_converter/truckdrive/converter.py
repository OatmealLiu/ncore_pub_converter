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

import dataclasses
import hashlib
import logging
import shutil

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, cast

import click
import numpy as np
import tqdm

from PIL import Image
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
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from ncore.impl.data_converter.base import BaseDataConverterConfig, FileBasedDataConverter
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
    longest_label_run,
    points_to_rays,
    read_rig_origin_config,
    restrict_pose_timeline,
    select_sequence_ids,
    sequence_meta_extras,
    write_sequence_meta,
)
from tools.data_converter.truckdrive.utils import (
    AEVA7,
    AEVA_COL,
    AEVA_DIR,
    AEVA_MIN_RANGE_M,
    AEVA_N_COLUMNS,
    AEVA_REFERENCE_FRAME,
    AEVA_SENSOR_FRAMES,
    AEVA_SNAPSHOT_VERIFICATION,
    BBOX_DIR,
    CAMERA_DIR,
    CAMERA_READOUT_US,
    CAMS11,
    DEFAULT_MIN_SENSOR_COVERAGE,
    DONE_DIR,
    EGO_CLASSES,
    KNOWN_CAMERA_PERIODS_US,
    LABEL_MAPPING,
    MASK_BLACK_MAX,
    MASK_DILATE_PX,
    MASK_EXPECTED_SHARE,
    MASK_FRAMES,
    MASK_NAME_INVALID,
    MIN_EGO_LABEL_SHARE,
    OUSTER_COL,
    OUSTER_DIR,
    OUSTER_N_COLUMNS,
    OUSTER_SWEEP_PERIOD_US,
    POSE_MAX_RESIDUAL_M,
    RADAR_COL,
    RADAR_DIR,
    RADAR_N_COLUMNS,
    RADAR_REFERENCE_FRAME,
    RADAR_SENSOR_FRAMES,
    RIG_FRAME,
    SENSOR_SETS,
    STAGING_DIR,
    STATIC_CLASSES,
    TIME_OFFSET_US,
    UNKNOWN_VEHICLE_CLASS,
    VEHICLE_COARSE_ID,
    BoxFrames,
    SceneArchive,
    SceneSkipped,
    SensorCoverage,
    SensorSelection,
    TFTree,
    aeva_intensity,
    aeva_unit_frames,
    black_border_mask,
    box_time_lag_for_scene,
    box_to_bbox3_array,
    camera_frames_in_interval,
    camera_kind,
    dedupe_ego_boxes,
    expected_frames,
    list_scenes,
    load_template_dims,
    map_class,
    mask_image,
    matches_template,
    ncore_sensor_id,
    nominal_period_us,
    ns_to_us,
    ouster_time_shift_us,
    ouster_unit_coverage,
    parse_trajectory,
    read_points,
    rig_origin_for_scene,
    scene_exclusion,
    select_sensors,
    trim_trajectory,
    write_done_marker,
    write_skipped_tsv,
)


# Sensor data starts up to ~30 ms before the first trajectory pose (cameras, Ouster); pad the sequence
# interval and extrapolate the trajectory into the padding. Data further outside is skipped.
SEQUENCE_INTERVAL_MARGIN_US = 100_000

# Range filters (self returns of the truck)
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

PACKAGE_DIR = UPath(__file__).parent
RIG_ORIGIN_JSON = PACKAGE_DIR / "rig_origin.json"
TEMPLATE_DIMS_TSV = PACKAGE_DIR / "template_dims.tsv"

AEVA_PER_POINT_TIME = {
    "snapshot": "snapshot: cloud ego-motion compensated by the source to the file timestamp",
    "deskew": "assumed: t = ts + time_offset + aeva_time_shift_ms",
}


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class TruckDriveConverter4Config(PublicConverterConfig):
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
    # still farther off inside are skipped
    max_pose_residual_m: float = POSE_MAX_RESIDUAL_M
    # Convert only the scene's longest run of consecutive label instants (skipping scenes whose run is shorter
    # than min_labelled_seconds), so the whole converted scene is labelled at its label rate
    trim_to_labels: bool = True
    min_labelled_seconds: float = MIN_LABELLED_SECONDS
    # Sensor set: "all" writes every sensor found; "cams11_aeva7_ouster3" (2.0 production) writes exactly the 11
    # cameras, 7 Aeva and 3 Ouster units ("cams11_aeva7": no Ouster), and only scenes where each covers at least
    # min_sensor_coverage of the clip
    sensor_set: Literal["all", "cams11_aeva7", "cams11_aeva7_ouster3"] = "all"
    min_sensor_coverage: float = DEFAULT_MIN_SENSOR_COVERAGE
    # With a v2 sensor set: ego_cab and ego_trailer must each be labelled at this share of the label instants
    # (None: MIN_EGO_LABEL_SHARE; no effect with sensor_set "all"); needs keep_ego_vehicle
    min_ego_label_share: Optional[float] = None
    # Invalid-pixel masks: the black border caps of the provider's undistortion
    invalid_masks: bool = True
    mask_frames: int = MASK_FRAMES
    mask_black_max: int = MASK_BLACK_MAX
    mask_dilate_px: int = MASK_DILATE_PX
    # Vehicle tracks with template-sized boxes (approved rows of template_dims.tsv)
    template_dims_policy: Literal["keep", "unknown_vehicle"] = "unknown_vehicle"
    template_dims_table: Optional[str] = None
    # Replace an existing converted scene
    overwrite: bool = False

    def __post_init__(self) -> None:
        super(TruckDriveConverter4Config, self).__post_init__()
        if self.sensor_set != "all" and (
            self.camera_ids or self.lidar_ids or self.radar_ids or self.no_cameras or self.no_lidars
        ):
            raise ValueError(f"--sensor-set {self.sensor_set} fixes the sensors; drop the camera / lidar selection")
        if not 0.0 <= self.min_sensor_coverage <= 1.0:
            raise ValueError(f"--min-sensor-coverage {self.min_sensor_coverage} outside [0, 1]")
        if self.sensor_set != "all" and not self.keep_ego_vehicle:
            raise ValueError(
                f"--sensor-set {self.sensor_set} requires --keep-ego-vehicle (both ego labels are required)"
            )
        if self.min_ego_label_share is not None and not 0.0 <= self.min_ego_label_share <= 1.0:
            raise ValueError(f"--min-ego-label-share {self.min_ego_label_share} outside [0, 1]")


# -----------------------------------------------------------------------------
# Scene plan (shared with the inventory)
# -----------------------------------------------------------------------------


@dataclass
class ScenePlan:
    """Everything decided before any sensor is read: trajectory, labelled run, interval, boxes (velodyne frame)"""

    scene: str
    batch: int
    tf: TFTree
    pose_ts_us: np.ndarray  # trajectory pose times (trimmed)
    T_world_rig_scene: np.ndarray  # [N, 4, 4] float64, restricted to the interval when trimmed to labels
    pose_timestamps_us: np.ndarray
    interval: HalfClosedInterval
    label_window: Optional[Dict[str, Any]]
    box_frames: BoxFrames
    aeva_ts_by_sync_key: Dict[int, int]
    box_time_lag_us: int
    box_lag_source: str
    notes: Dict[str, Any] = field(default_factory=dict)


def read_box_frames(
    archive: SceneArchive,
    aeva_ts_by_sync_key: Dict[int, int],
    batch: int,
    taxonomy: str,
    keep_ego: bool,
    logger: logging.Logger,
) -> Tuple[BoxFrames, int, str]:
    """``(box time, kept boxes)`` per annotation file of a sync key with a trajectory pose, in time order, plus the
    box time lag and its source.

    Boxes are in the ``velodyne`` frame at the Aeva timestamp of their sync key minus the scene's box time lag
    (``box_time_lag_for_scene``: the batch table, 27.9 ms, or the median annotation file-name lag where those lags
    are irregular, as in batch 1). Kept boxes: a mapped (not DontCare) class and valid 3D. Annotations of sync keys
    without a trajectory pose are skipped.
    """
    frames: BoxFrames = []
    members = archive.members("annotations", f"{BBOX_DIR}/", ".json")
    posed = [m for m in members if m[1] in aeva_ts_by_sync_key]
    missing_pose = len(members) - len(posed)
    file_lags_us = [aeva_ts_by_sync_key[k] - int(ns_to_us(t)) for t, k, _ in posed]
    lag_us, lag_source = box_time_lag_for_scene(file_lags_us, batch)
    if posed:
        logger.info(
            f"Boxes at the Aeva timestamp - {lag_us} us ({lag_source}; annotation file-name lags "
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
            class_id = map_class(str(obj.get("class-id", "")), taxonomy, keep_ego)
            bbox = box_to_bbox3_array(obj) if class_id is not None else None
            if class_id is not None and bbox is not None:
                boxes.append((obj, class_id, bbox))
        frames.append((ts_us, boxes))
    if missing_pose:
        logger.warning(f"Skipped {missing_pose} annotation files without a trajectory pose")
    return sorted(frames, key=lambda f: f[0]), lag_us, lag_source


def plan_scene(
    archive: SceneArchive,
    scene: str,
    *,
    taxonomy: str = "coarse",
    keep_ego: bool = False,
    max_pose_residual_m: float = POSE_MAX_RESIDUAL_M,
    trim_to_labels: bool = True,
    min_labelled_seconds: float = MIN_LABELLED_SECONDS,
    logger: Optional[logging.Logger] = None,
) -> ScenePlan:
    """Trajectory parse and trimming, boxes, the labelled run (ego boxes ignored), the interval and
    ``label_window``, all in the ``velodyne`` frame. Raises ``SceneSkipped`` (``pose_residual``,
    ``short_labelled_run``)."""
    log = logger or logging.getLogger(__name__)
    batch = int(scene.split("_")[1])
    tf = TFTree(archive.read_json("calibrations", "calib_tf_tree_full.json"))

    poses_zip = archive.zip("poses")
    assert poses_zip is not None, f"{scene}: no poses.zip"
    sync_keys, pose_t_ns, T_world_aeva = parse_trajectory(poses_zip.read("gt_trajectory.txt").decode())
    assert len(pose_t_ns) >= 2, f"{scene}: fewer than two trajectory poses"
    # Trim end poses off the smooth trajectory and skip scenes with pose glitches inside
    lo, hi, max_residual = trim_trajectory(
        (pose_t_ns - pose_t_ns[0]) / 1e9, T_world_aeva[:, :3, 3], max_pose_residual_m
    )
    if max_residual > max_pose_residual_m:
        raise SceneSkipped(
            scene,
            "pose_residual",
            details=f"a trajectory pose is {max_residual:.2f} m off the smooth trajectory (limit {max_pose_residual_m} m)",
        )
    if lo or hi < len(pose_t_ns):
        log.warning(
            f"Trimmed {lo} leading and {len(pose_t_ns) - hi} trailing trajectory poses "
            f"(> {max_pose_residual_m} m off the smooth trajectory)"
        )
        sync_keys, pose_t_ns, T_world_aeva = sync_keys[lo:hi], pose_t_ns[lo:hi], T_world_aeva[lo:hi]
    pose_ts_us = ns_to_us(pose_t_ns)
    aeva_ts_by_sync_key: Dict[int, int] = {int(k): int(t) for k, t in zip(sync_keys, pose_ts_us)}

    T_world_rig_scene = T_world_aeva @ tf.transform(RIG_FRAME, AEVA_REFERENCE_FRAME)
    pose_timestamps_us = pose_ts_us
    seq_start_us = int(pose_ts_us[0]) - SEQUENCE_INTERVAL_MARGIN_US
    seq_end_us = int(pose_ts_us[-1]) + SEQUENCE_INTERVAL_MARGIN_US

    box_frames, lag_us, lag_source = read_box_frames(archive, aeva_ts_by_sync_key, batch, taxonomy, keep_ego, log)
    label_window: Optional[Dict[str, Any]] = None
    if trim_to_labels:
        # label instants: annotation files with a kept non-ego box (the interval does not depend on the ego flag)
        instants = [ts for ts, boxes in box_frames if any(c not in EGO_CLASSES for _, c, _ in boxes)]
        run = longest_label_run(instants)
        if run is None or not run.reaches(min_labelled_seconds):
            labelled_s = run.duration_us / 1e6 if run is not None else 0.0
            raise SceneSkipped(
                scene,
                "short_labelled_run",
                details=f"longest run of labelled samples is {labelled_s:.2f} s, shorter than {min_labelled_seconds} s",
            )
        margin_before_us = int(LABEL_MARGIN_PERIODS * run.period_us)
        margin_after_us = max(margin_before_us, LABEL_MARGIN_AFTER_MIN_US)
        label_window = label_window_meta(
            run,
            seq_start_us,
            seq_end_us,
            max_label_gap_us=int(1.5 * run.period_us),
            min_labelled_s=min_labelled_seconds,
            policy="longest_run",
            margin_before_us=margin_before_us,
            margin_after_us=margin_after_us,
        )
        seq_start_us, seq_end_us = run.first_us - margin_before_us, run.last_us + margin_after_us
        T_world_rig_scene, pose_timestamps_us = restrict_pose_timeline(
            T_world_rig_scene, pose_ts_us, seq_start_us, seq_end_us
        )
        log.info(
            f"Labelled run: {run.instants} instants at {1e6 / max(run.period_us, 1):.1f} Hz, "
            f"{run.duration_us / 1e6:.2f} s of {(label_window['source_interval_us'][1] - label_window['source_interval_us'][0]) / 1e6:.2f} s"
        )
    interval = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)
    return ScenePlan(
        scene=scene,
        batch=batch,
        tf=tf,
        pose_ts_us=pose_ts_us,
        T_world_rig_scene=T_world_rig_scene,
        pose_timestamps_us=pose_timestamps_us,
        interval=interval,
        label_window=label_window,
        box_frames=box_frames,
        aeva_ts_by_sync_key=aeva_ts_by_sync_key,
        box_time_lag_us=lag_us,
        box_lag_source=lag_source,
    )


# -----------------------------------------------------------------------------
# Sensor selection and coverage (shared with the inventory)
# -----------------------------------------------------------------------------


@dataclass
class SceneSensors:
    """Sensors found in a scene and the selection to write"""

    selection: SensorSelection
    camera_period_us: int
    aeva_period_us: int
    aeva_expected: int
    aeva_files_in_interval: int
    camera_names: Dict[str, str]  # camera id -> Leopard name (written cameras)
    ouster: Dict[str, str]  # Ouster id -> folder name (written Ouster)
    radars: List[str]  # radar ids (written)
    ouster_expected: int = 0  # frames expected per Ouster unit at OUSTER_SWEEP_PERIOD_US


def found_sensors(archive: SceneArchive, tf: TFTree) -> Tuple[List[str], Dict[str, str], Dict[str, str], List[str]]:
    """(every sensor id in the source, camera id -> name, Ouster id -> name, radar ids)"""
    camera_names = {ncore_sensor_id(f"camera_leopard_{n}"): n for n in archive.subfolders("camera", f"{CAMERA_DIR}/")}
    aeva = [ncore_sensor_id(f) for f in AEVA_SENSOR_FRAMES.values() if f in tf]
    ouster = {ncore_sensor_id(f"lidar_ouster_{n}"): n for n in archive.subfolders("lidar", f"{OUSTER_DIR}/")}
    radars = [ncore_sensor_id(f) for f in RADAR_SENSOR_FRAMES.values() if f in tf] if archive.zip("radar") else []
    return list(camera_names) + aeva + list(ouster) + radars, camera_names, ouster, radars


def scene_sensors(
    archive: SceneArchive,
    plan: ScenePlan,
    sensor_set: str,
    threshold: float,
    *,
    exact_aeva: bool,
    logger: Optional[logging.Logger] = None,
) -> SceneSensors:
    """Sensors to write and their coverage of the interval (TD-R3). With ``cams11_aeva7`` the camera coverage is
    exact; the Aeva units' is exact with ``exact_aeva`` (the inventory) and otherwise only an upper bound from the
    file listing (the converter, which measures it after writing)."""
    log = logger or logging.getLogger(__name__)
    tf, interval = plan.tf, plan.interval
    found, camera_names, ouster_names, radars = found_sensors(archive, tf)
    calibrations_zip = archive.zip("calibrations")
    calibration_files = set(calibrations_zip.namelist()) if calibrations_zip is not None else set()

    names = CAMS11 if sensor_set != "all" else tuple(camera_names.values())
    camera_ts: Dict[str, np.ndarray] = {}
    camera_reason: Dict[str, str] = {}
    for name in names:
        camera_id = ncore_sensor_id(f"camera_leopard_{name}")
        if f"camera_leopard_{name}" not in tf:
            camera_reason[camera_id] = "no_tf"
        elif f"calib_camera_leopard_{name}.json" not in calibration_files:
            camera_reason[camera_id] = "no_calib"
        members = archive.members("camera", f"{CAMERA_DIR}/{name}/images/", ".jpg")
        if not members:
            camera_reason.setdefault(camera_id, "no_images")
        camera_ts[camera_id] = ns_to_us([m[0] for m in members]).astype(np.int64) if members else np.zeros(0, np.int64)
    camera_period = nominal_period_us(list(camera_ts.values()))
    if camera_period and not any(abs(camera_period - p) <= 0.1 * p for p in KNOWN_CAMERA_PERIODS_US):
        log.warning(f"{plan.scene}: camera period {camera_period} us is not 66.7 / 100 / 200 ms")
    camera_expected = expected_frames(interval, camera_period, CAMERA_READOUT_US)
    cameras: Dict[str, SensorCoverage] = {}
    for camera_id, ts in camera_ts.items():
        if camera_id in camera_reason:
            cameras[camera_id] = SensorCoverage(camera_id, 0, camera_expected, camera_period, camera_reason[camera_id])
            continue
        frames, _ = camera_frames_in_interval(ts, interval)
        cameras[camera_id] = SensorCoverage(camera_id, len(frames), camera_expected, camera_period)

    counts, files_in_interval, aeva_period = aeva_unit_frames(archive, tf, interval, exact=exact_aeva)
    aeva_expected = expected_frames(interval, aeva_period)
    aeva: Dict[str, SensorCoverage] = {}
    upper_bound_fails = aeva_expected > 0 and files_in_interval / aeva_expected < threshold
    for unit in AEVA7:
        if unit not in tf:
            aeva[unit] = SensorCoverage(unit, 0, aeva_expected, aeva_period, "no_tf")
        elif exact_aeva:
            kept = counts.get(unit) or 0
            aeva[unit] = SensorCoverage(unit, kept, aeva_expected, aeva_period, "" if kept else "no_returns")
        elif upper_bound_fails:
            aeva[unit] = SensorCoverage(unit, files_in_interval, aeva_expected, aeva_period)
        else:
            aeva[unit] = SensorCoverage(unit, None, aeva_expected, aeva_period, "not_measured")

    if sensor_set == "all":
        written_cameras = [c for c, cov in cameras.items() if not cov.reason]
        written_aeva = [u for u in AEVA7 if u in tf]
        written_ouster = {i: n for i, n in ouster_names.items() if f"lidar_ouster_{n}" in tf}
        selection = select_sensors(
            {c: cameras[c] for c in written_cameras},
            {u: aeva[u] for u in written_aeva},
            written_cameras + written_aeva + list(written_ouster) + radars,
            "all",
            0.0,
        )
        return SceneSensors(
            selection, camera_period, aeva_period, aeva_expected, files_in_interval,
            {c: camera_names[c] for c in written_cameras}, written_ouster, radars,
        )  # fmt: skip
    wanted = SENSOR_SETS[sensor_set] or ()
    ouster: Dict[str, SensorCoverage] = {}
    for unit in (u for u in wanted if u.startswith("lidar_ouster_")):
        name = unit[len("lidar_ouster_") :]
        listing = archive.members("lidar", f"{OUSTER_DIR}/{name}/points/", ".bin")
        cov = ouster_unit_coverage(unit, ns_to_us([m[0] for m in listing]).tolist() if listing else [],
                                   interval, unit in tf)  # fmt: skip
        if exact_aeva and not cov.reason:  # the inventory counts the full sweeps the converter will write
            kept = len(ouster_sweep_windows(archive, name, interval, ouster_time_shift_us(unit, plan.batch)))
            cov = SensorCoverage(unit, kept, cov.expected, cov.period_us, "" if kept else "no_sweeps")
        ouster[unit] = cov
    selection = select_sensors(cameras, aeva, found, sensor_set, threshold, ouster)
    return SceneSensors(
        selection,
        camera_period,
        aeva_period,
        aeva_expected,
        files_in_interval,
        {c: c[len("camera_") :] for c in selection.cameras},
        {u: u[len("lidar_ouster_") :] for u in selection.ouster},
        [],
        expected_frames(interval, OUSTER_SWEEP_PERIOD_US),
    )


def ouster_sweep_windows(
    archive: SceneArchive, name: str, interval: HalfClosedInterval, shift_us: int = 0
) -> List[Tuple[int, int]]:
    """Windows of the full sweeps of an Ouster unit the converter writes: span >= OUSTER_MIN_SWEEP_SPAN_NS (3 ms
    packets are not sweeps), returns beyond OUSTER_MIN_RANGE_M, window inside the interval, start and end after the
    previous written sweep's"""
    out: List[Tuple[int, int]] = []
    for t_ns, _, member in archive.members("lidar", f"{OUSTER_DIR}/{name}/points/", ".bin"):
        if int(ns_to_us(t_ns)) not in interval and int(ns_to_us(t_ns + 200_000_000)) not in interval:
            continue  # the sweep cannot overlap the interval (rel_time < 200 ms)
        pts = read_points(archive.read("lidar", member), OUSTER_N_COLUMNS, np.float32)
        if not len(pts):
            continue
        rel_ns = pts[:, OUSTER_COL["rel_time_ns"]].astype(np.int64)
        if rel_ns.max() - rel_ns.min() < OUSTER_MIN_SWEEP_SPAN_NS:
            continue
        keep = np.linalg.norm(pts[:, :3].astype(np.float64), axis=1) > OUSTER_MIN_RANGE_M
        if not keep.any():
            continue
        ts = ns_to_us(t_ns + rel_ns[keep] + 1000 * shift_us)
        window = (int(ts.min()), int(ts.max()))
        if window[0] not in interval or window[1] not in interval:
            continue
        if out and (window[0] <= out[-1][0] or window[1] <= out[-1][1]):
            continue
        out.append(window)
    return out


def ego_label_shares(plan: "ScenePlan") -> Dict[str, float]:
    """Per ego class: the share of the label instants in the interval (annotation files with a non-ego box) that
    hold a box of the class; the plan must be made with keep_ego"""
    frames = [(ts, boxes) for ts, boxes in plan.box_frames if ts in plan.interval]
    instants = {ts for ts, boxes in frames if any(c not in EGO_CLASSES for _, c, _ in boxes)}
    out: Dict[str, float] = {}
    for cls in sorted(EGO_CLASSES):
        covered = {ts for ts, boxes in frames if any(c == cls for _, c, _ in boxes)}
        out[cls] = round(len(covered & instants) / len(instants), 4) if instants else 0.0
    return out


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class TruckDriveConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting TruckDrive scenes to NCore V4.

    Frames, timing and sensors (verified on the data, see ``tmp_reports``/README for the evidence):

    - Rig / ego poses: ``gt_trajectory.txt`` is the pose of ``lidar_aeva_forward_center_wide`` at the Aeva
      frame timestamps (10 Hz) in a scene-local world frame (not gravity aligned, no geo-reference). Internally
      the rig is the FLU ``velodyne`` frame on the cab (the frame of the 3D boxes):
      ``T_world_velodyne = T_world_aeva @ T_aeva_velodyne``. The stored rig is ``velodyne`` moved to the road below
      the TF ``base_link`` (rear axle): ``base_link`` x, y, z minus the axle height of ``rig_origin.json``,
      ``velodyne`` axes kept (``RigOriginPosesWriter`` re-expresses extrinsics, trajectory and anchor; cuboids
      follow). The first rig pose is the static ``world -> world_global`` anchor. Timestamps are scene-relative;
      ``TIME_OFFSET_US`` is added. End poses more than ``max_pose_residual_m`` off the smooth trajectory are
      trimmed, and scenes with such poses inside are skipped (see ``POSE_MAX_RESIDUAL_M``).
    - Sensor set: ``--sensor-set cams11_aeva7_ouster3`` (2.0) writes exactly the 11 cameras of ``CAMS11``, the 7 Aeva
      and the 3 Ouster units (``cams11_aeva7``: no Ouster), and only scenes in which each covers at least
      ``min_sensor_coverage`` of the clip (frames written against the frames expected at the sensor's period; Ouster:
      full sweeps at 100 ms) and in which ``ego_cab`` and ``ego_trailer`` each cover ``min_ego_label_share`` of the
      label instants. Other scenes are skipped with a done marker and a row in ``skipped_scenes.tsv``; clips are
      written to ``.staging`` and moved into place only after a post-check.
    - Extrinsics: static, from the per-scene ROS TF tree (rigs vary between batches).
    - Cameras: 8, 11 or 15 Leopard cameras (3848x2168), images already undistorted -> ideal pinhole from the
      ``CameraInfo`` K. Rolling shutter (top to bottom), frame ``[ts, ts + CAMERA_READOUT_US]``: the file
      timestamp is the readout start and the Aeva frame time (mid readout) is 27.9 ms later. The black border caps
      left by the provider's undistortion are stored as the camera mask ``invalid`` (255 = no image content).
    - Aeva (7 FMCW units): one joint cloud per frame in the forward-center frame, ego-motion compensated by the
      source to the file timestamp (verified, ``AEVA_SNAPSHOT_VERIFICATION``); split by ``sensor_id`` into one
      lidar per unit in its own frame and stored as a snapshot at the file timestamp; ``--aeva-time-mode deskew``
      decompensates with an assumed shift. Raw per-point fields (incl. ``time_offset_ns``) are kept as frame
      generic data.
    - Ouster (OS1/OS0-128): raw per-sensor sweeps with per-point time ``file_ts + rel_time`` (plus a unit's
      ``OUSTER_TIME_SHIFT_US``, none needed: ``truckdrive-timing-check --mode ouster``); packet-mode batches (3 ms
      packets) are skipped. Not written with ``cams11_aeva7``.
    - Radar (Conti ARS540): joint 20 Hz cloud split by ``sensor_id`` 1-8 into the sensor frames (ids 9/10 have
      no extrinsic and are dropped); all detections at the file timestamp. Not written with the v2 sensor sets.
    - Cuboids: in the ``velodyne`` frame at the Aeva timestamp of the ``sync_key`` minus the box time lag (27.9 ms;
      the batch table or the median annotation file-name lag where those lags are irregular), geometric centre,
      yaw only. Track id = ``<class-id>:<Tracking_ID>`` (``Tracking_ID`` is numbered per class), falling back to
      the ``id`` field when it is a stable track id. With ``--keep-ego-vehicle`` the recording truck's cab and
      trailer become the tracks ``ego_cab`` / ``ego_trailer`` (one box per annotation file each). Vehicle tracks
      with template-sized boxes become ``unknown_vehicle`` (``template_dims.tsv``).
    - Labelled part: by default (``trim_to_labels``) only the longest run of consecutive label instants (gap <=
      1.5 label periods; ego boxes do not count) is converted: the interval runs from 0.45 label periods before its
      first instant to max(0.45 periods, camera readout + 10 ms) after its last one. Scenes whose run is shorter
      than ``min_labelled_seconds`` are skipped. ``label_window`` records the run and the full scene range.
    """

    def __init__(self, config: TruckDriveConverter4Config) -> None:
        super().__init__(config)

        self.config = config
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
        self.sensor_set = config.sensor_set
        self.min_sensor_coverage = config.min_sensor_coverage
        self.min_ego_label_share = (
            None
            if config.sensor_set == "all"
            else (MIN_EGO_LABEL_SHARE if config.min_ego_label_share is None else config.min_ego_label_share)
        )
        self.invalid_masks = config.invalid_masks
        self.mask_frames = config.mask_frames
        self.mask_black_max = config.mask_black_max
        self.mask_dilate_px = config.mask_dilate_px
        self.template_dims_policy = config.template_dims_policy
        self.template_dims_path = UPath(config.template_dims_table) if config.template_dims_table else TEMPLATE_DIMS_TSV
        self.overwrite = config.overwrite
        self.rig_origin_mode = config.rig_origin
        self.rig_origin_offset = config.rig_origin_offset_m
        self.provenance = converter_provenance(config, converter_name="truckdrive-v4")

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

    @classmethod
    def convert(cls, config: BaseDataConverterConfig) -> None:
        """Convert every requested scene; skipped scenes get a done marker and the run continues. Ends with
        ``skipped_scenes.tsv`` and a summary."""
        config = cast(TruckDriveConverter4Config, config)
        logger = logging.getLogger(__name__)
        out = UPath(config.output_dir)
        counts: Counter = Counter()
        skips: List[SceneSkipped] = []
        for sid in cls.get_sequence_ids(config):
            converter = cls.from_config(config)
            try:
                counts[converter.convert_scene(sid)] += 1
            except SceneSkipped as skip:
                logger.warning(str(skip))
                write_done_marker(out, sid, produced=[], skip=skip, extra=converter.marker_extra())
                skips.append(skip)
                counts["skipped"] += 1
        write_skipped_tsv(out)
        reasons = Counter(s.reason for s in skips)
        failing = Counter(sensor for s in skips for sensor in s.missing("camera_") + s.missing("lidar_"))
        logger.info(
            f"TruckDrive run: {dict(counts)}; skipped by reason {dict(reasons)}; failing sensors {dict(failing)}"
        )
        for s in skips:
            values = [c.value for c in s.coverage.values() if c.value is not None]
            logger.info(f"  skipped {s.scene}: {s.reason}, min coverage {min(values) if values else 'na'}")

    def marker_extra(self, selection: Optional[SensorSelection] = None) -> Dict[str, Any]:
        extra: Dict[str, Any] = {
            "converter": {k: self.provenance.get(k) for k in ("name", "version", "git_commit")},
            "sensor_set": self.sensor_set,
        }
        if selection is not None:
            extra["coverage"] = {k: c.to_meta() for k, c in selection.coverage.items()}
            extra["dropped_sensors"] = list(selection.dropped)
        return extra

    # -------------------------------------------------------------------------
    # One scene
    # -------------------------------------------------------------------------

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert one scene (``SceneSkipped`` for a scene that is deliberately not converted)."""
        self.convert_scene(sequence_id)

    def convert_scene(self, sequence_id: str) -> str:
        """Convert one scene into ``.staging``, check it, move it into place: "converted" | "already_converted".
        Raises ``SceneSkipped`` for a scene that is deliberately not converted.

        Every check runs first, also for a scene that already has a clip: without ``--overwrite`` an existing clip
        is kept only if it passes the post-check too. A clip of a scene that is skipped now (converted under older
        rules, or about to be replaced with ``--overwrite``) is removed, so no clip stays beside a skip marker."""
        final = self.output_dir / sequence_id
        existing = (final / f"{sequence_id}.json").exists()
        staging = self.output_dir / STAGING_DIR / sequence_id
        archive = SceneArchive(self.root_dir / sequence_id)
        try:
            excluded = scene_exclusion(sequence_id) if self.sensor_set != "all" else None
            if excluded is not None:  # bad_labels / ouster_time: by name, with the evidence
                raise SceneSkipped(sequence_id, excluded[0], details=excluded[1])
            keep_existing = existing and not self.overwrite
            self.logger.info(f"{'Checking' if keep_existing else 'Converting'} TruckDrive scene {sequence_id}")
            plan = plan_scene(
                archive,
                sequence_id,
                taxonomy=self.class_taxonomy,
                keep_ego=self.keep_ego_vehicle,
                max_pose_residual_m=self.max_pose_residual_m,
                trim_to_labels=self.trim_to_labels,
                min_labelled_seconds=self.min_labelled_seconds,
                logger=self.logger,
            )
            sensors = scene_sensors(
                archive, plan, self.sensor_set, self.min_sensor_coverage, exact_aeva=False, logger=self.logger
            )
            if self.sensor_set == "all":
                sensors = self._restrict_to_active(sensors)
            if self.sensor_set != "all" and not sensors.selection.complete:
                raise SceneSkipped(
                    sequence_id,
                    "sensor_coverage",
                    coverage=sensors.selection.coverage,
                    threshold=self.min_sensor_coverage,
                )
            self._check_ego_labels(sequence_id, ego_label_shares(plan), "pre_check")
            if keep_existing:
                selection = self._post_check(final / f"{sequence_id}.json", sensors)  # the current rules hold for it
                self.logger.info(f"{sequence_id}: already converted")
                if not (self.output_dir / DONE_DIR / f"{sequence_id}.json").exists():  # e.g. a crash after the rename
                    write_done_marker(self.output_dir, sequence_id, [sequence_id], None, self.marker_extra(selection))
                return "already_converted"
            rig_origin = self._rig_origin(sequence_id, plan)
            masks = self._invalid_masks(archive, plan, sensors) if self.invalid_masks else {}
            _remove_tree(staging)
            self._write_scene(staging, sequence_id, archive, plan, sensors, rig_origin, masks)
            selection = self._post_check(staging / f"{sequence_id}.json", sensors)
            if final.exists():  # --overwrite, or a folder without its meta JSON (a killed attempt)
                _remove_tree(final)
            final.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(final)
            write_done_marker(self.output_dir, sequence_id, [sequence_id], None, self.marker_extra(selection))
            return "converted"
        except SceneSkipped as skip:
            _remove_tree(staging)
            if final.exists():  # a stale clip must not stay beside the skip marker
                self.logger.warning(f"{sequence_id}: skipped ({skip.reason}); removing its existing clip")
                _remove_tree(final)
                skip.removed_clip = True
            raise
        except BaseException:
            _remove_tree(staging)
            raise
        finally:
            archive.close()

    def _restrict_to_active(self, sensors: SceneSensors) -> SceneSensors:
        """``--sensor-set all``: honour --camera-id / --lidar-id / --radar-id / --no-* (the v2 sets refuse them)"""
        sel = sensors.selection
        cameras = self.get_active_camera_ids(list(sel.cameras))
        lidars = set(self.get_active_lidar_ids(list(sel.aeva) + list(sensors.ouster)))
        radars = self.get_active_radar_ids(list(sensors.radars))
        aeva = [u for u in sel.aeva if u in lidars]
        ouster = {u: n for u, n in sensors.ouster.items() if u in lidars}
        written = set(cameras) | set(aeva) | set(ouster) | set(radars)
        selection = SensorSelection(
            tuple(s for s in sel.sensors if s in written), tuple(cameras), tuple(aeva),
            tuple(sel.dropped) + tuple(s for s in sel.sensors if s not in written), sel.coverage, sel.threshold,
            tuple(ouster),
        )  # fmt: skip
        return dataclasses.replace(
            sensors,
            selection=selection,
            camera_names={c: n for c, n in sensors.camera_names.items() if c in cameras},
            ouster=ouster,
            radars=list(radars),
        )

    def _check_ego_labels(self, sequence_id: str, shares: Mapping[str, float], stage: str) -> None:
        """M4: with a v2 sensor set, ego_cab and ego_trailer must each cover min_ego_label_share of the instants"""
        if self.min_ego_label_share is None:
            return
        low = {
            cls: shares.get(cls, 0.0) for cls in sorted(EGO_CLASSES) if shares.get(cls, 0.0) < self.min_ego_label_share
        }
        if low:
            raise SceneSkipped(
                sequence_id,
                "ego_labels_incomplete",
                threshold=self.min_ego_label_share,
                details={f"{cls}_share": shares.get(cls, 0.0) for cls in sorted(EGO_CLASSES)},
                stage=stage,
            )

    def _rig_origin(self, sequence_id: str, plan: ScenePlan) -> RigOrigin:
        """COM-R7: the road below ``base_link`` (axle height from ``rig_origin.json``), or the source frame"""
        if self.rig_origin_mode == "source":
            return RigOrigin.identity(source_frame="truckdrive:velodyne", definition="TruckDrive velodyne frame")
        if self.rig_origin_offset is not None:
            return RigOrigin.from_offset(
                tuple(float(v) for v in self.rig_origin_offset),
                source_frame="truckdrive:velodyne",
                definition="explicit offset in the velodyne frame (--rig-origin-offset-m)",
                method="explicit",
            )
        config, sha256 = read_rig_origin_config(RIG_ORIGIN_JSON)
        try:
            return rig_origin_for_scene(plan.tf, plan.batch, config, sha256)
        except KeyError as e:
            raise SceneSkipped(sequence_id, "no_base_link", details=str(e)) from e

    def _invalid_masks(self, archive: SceneArchive, plan: ScenePlan, sensors: SceneSensors) -> Dict[str, Any]:
        """Per camera: the ``invalid`` mask image and its share, from ``mask_frames`` evenly spaced frames"""
        out: Dict[str, Any] = {}
        for camera_id, name in sensors.camera_names.items():
            members = archive.members("camera", f"{CAMERA_DIR}/{name}/images/", ".jpg")
            ts = ns_to_us([m[0] for m in members]).astype(np.int64) if members else np.zeros(0, np.int64)
            frames, _ = camera_frames_in_interval(ts, plan.interval)
            if not frames:
                continue
            picked = np.unique(np.linspace(0, len(frames) - 1, min(self.mask_frames, len(frames))).round().astype(int))
            stack = []
            for k in picked.tolist():
                idx = frames[k][0]
                image = Image.open(_bytes_io(archive.read("camera", members[idx][2])))
                stack.append(np.asarray(image.convert("RGB")).max(axis=2))
            mask = black_border_mask(np.stack(stack), self.mask_black_max, self.mask_dilate_px)
            share = float(mask.mean())
            band = MASK_EXPECTED_SHARE.get(camera_kind(name)) if name.endswith(("wide", "medium", "narrow")) else None
            in_band = band is None or band[0] <= share <= band[1]
            if not in_band:
                self.logger.warning(f"{camera_id}: invalid-pixel share {share:.4f} outside {band}")
            out[camera_id] = {"image": mask_image(mask), "share": share, "in_band": in_band}
        return out

    def _write_scene(
        self,
        output_dir: UPath,
        sequence_id: str,
        archive: SceneArchive,
        plan: ScenePlan,
        sensors: SceneSensors,
        rig_origin: RigOrigin,
        masks: Dict[str, Any],
    ) -> None:
        tf, interval = plan.tf, plan.interval
        sel = sensors.selection
        T_world_world_global = plan.T_world_rig_scene[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ plan.T_world_rig_scene).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, plan.pose_timestamps_us, int(interval.start), interval.end
        )

        camera_ids = list(sel.cameras)
        aeva_ids = list(sel.aeva)
        ouster_ids = list(sensors.ouster)
        radar_ids = list(sensors.radars)

        # cuboids first: their metadata (ego tracks, template dims) belongs to the sequence meta
        observations, cuboid_meta = self._cuboid_observations(plan, T_rig_world, pose_timestamps_us)

        meta: Dict[str, Any] = {
            "source_dataset": "truckdrive",
            "truckdrive_scene": sequence_id,
            "truckdrive_batch": plan.batch,
            "time_offset_us": TIME_OFFSET_US,  # timestamps_us = scene-relative ns / 1000 + time_offset_us
            "world_global": "truckdrive:scene_world",
            "truckdrive_sensor_set": self.sensor_set,
            "truckdrive_dropped_sensors": list(sel.dropped),
            "box_time_lag_us": plan.box_time_lag_us,
            "box_time_lag_source": plan.box_lag_source,
            **cuboid_meta,
            **({"label_window": plan.label_window} if plan.label_window is not None else {}),
            **sequence_meta_extras(provenance=self.provenance, rig_origin=rig_origin, static_classes=STATIC_CLASSES),
        }
        if self.sensor_set != "all":
            meta.update(
                {
                    "truckdrive_min_sensor_coverage": self.min_sensor_coverage,
                    "truckdrive_camera_coverage": {c: sel.coverage[c].value for c in camera_ids},
                    "truckdrive_aeva_expected_frames": sensors.aeva_expected,
                    "truckdrive_aeva_period_us": sensors.aeva_period_us,
                    "truckdrive_camera_period_us": sensors.camera_period_us,
                }
            )
        if self.invalid_masks:
            meta["invalid_masks"] = {
                "name": MASK_NAME_INVALID,
                "black_max": self.mask_black_max,
                "frames": self.mask_frames,
                "dilate_px": self.mask_dilate_px,
                "shares": {c: round(m["share"], 5) for c, m in masks.items()},
                "out_of_band": sorted(c for c, m in masks.items() if not m["in_band"]),
            }

        component_groups = ComponentGroupAssignments.create(
            camera_ids=camera_ids,
            lidar_ids=aeva_ids + ouster_ids,
            radar_ids=radar_ids,
            point_clouds_ids=[],
            camera_labels_ids=[],
            profile=self.component_group_profile,
        )
        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=output_dir,
            store_base_name=sequence_id,
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data=meta,
        )
        poses_writer = store_writer.register_component_writer(
            RigOriginPosesWriter,
            "default",
            component_groups.poses_component_group,
            {
                "calibration_type": "truckdrive:calib_tf_tree_full",
                "egomotion_type": "truckdrive:gt_trajectory",
                "rig_frame": "truckdrive:velodyne",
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

        self._decode_cameras(
            archive,
            tf,
            store_writer,
            poses_writer,
            intrinsics_writer,
            masks_writer,
            component_groups,
            sensors,
            masks,
            interval,
        )
        if aeva_ids:
            self._decode_aeva(
                archive,
                tf,
                store_writer,
                poses_writer,
                component_groups,
                aeva_ids,
                sensors,
                T_rig_world,
                pose_timestamps_us,
                interval,
            )
        for ouster_id, name in sensors.ouster.items():
            self._decode_ouster(
                archive, tf, store_writer, poses_writer, component_groups, name, ouster_id, interval, plan.batch,
                sensors.ouster_expected,
            )  # fmt: skip
        if radar_ids:
            self._decode_radars(archive, tf, store_writer, poses_writer, component_groups, radar_ids, interval)

        if observations:
            store_writer.register_component_writer(
                CuboidsComponent.Writer,
                "default",
                component_groups.cuboid_track_observations_component_group,
            ).store_observations(rig_origin.cuboid_observations(observations))
            self.logger.info(f"Stored {len(observations)} cuboid observations")

        ncore_4_paths = store_writer.finalize()
        write_sequence_meta(ncore_4_paths, output_dir, self.logger)

    def _post_check(self, meta_path: UPath, sensors: SceneSensors) -> SensorSelection:
        """The written clip holds exactly the selected sensors, each covering the threshold; returns the selection
        with the measured coverage. Raises ``SceneSkipped`` (stage ``post_check``)."""
        reader = SequenceComponentGroupsReader([meta_path])
        cameras = reader.open_component_readers(CameraSensorComponent.Reader)
        lidars = reader.open_component_readers(LidarSensorComponent.Reader)
        radars = reader.open_component_readers(RadarSensorComponent.Reader)
        sel = sensors.selection
        written = set(cameras) | set(lidars) | set(radars)
        coverage = dict(sel.coverage)
        for camera_id in sel.cameras:
            c = coverage.get(camera_id)
            count = cameras[camera_id].frames_count if camera_id in cameras else 0
            coverage[camera_id] = SensorCoverage(
                camera_id, count, c.expected if c else 0, c.period_us if c else 0, "" if count else "no_images"
            )
        for unit in sel.aeva:
            count = lidars[unit].frames_count if unit in lidars else 0
            coverage[unit] = SensorCoverage(
                unit, count, sensors.aeva_expected, sensors.aeva_period_us, "" if count else "no_returns"
            )
        for unit in sel.ouster:  # full sweeps written (the >= 20 ms span rule) at the 100 ms period
            count = lidars[unit].frames_count if unit in lidars else 0
            coverage[unit] = SensorCoverage(
                unit, count, sensors.ouster_expected, OUSTER_SWEEP_PERIOD_US, "" if count else "no_sweeps"
            )
        measured = SensorSelection(sel.sensors, sel.cameras, sel.aeva, sel.dropped, coverage, sel.threshold, sel.ouster)
        if self.sensor_set == "all":
            return measured
        if not measured.complete:
            raise SceneSkipped(
                meta_path.parent.name,
                "sensor_coverage",
                coverage=coverage,
                threshold=self.min_sensor_coverage,
                stage="post_check",
            )
        if written != set(sel.sensors):  # a bug guard: every selected sensor covers the clip
            raise SceneSkipped(
                meta_path.parent.name,
                "sensor_set_mismatch",
                details={"written": sorted(written), "expected": list(sel.sensors)},
                stage="post_check",
            )
        ego_tracks = cast(Dict[str, Any], dict(reader.generic_meta_data).get("ego_tracks") or {})
        self._check_ego_labels(
            meta_path.parent.name,
            {cls: float((ego_tracks.get(cls) or {}).get("instants_covered", 0.0)) for cls in EGO_CLASSES},
            "post_check",
        )
        return measured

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
        sensors: SceneSensors,
        masks: Dict[str, Any],
        interval: HalfClosedInterval,
    ) -> None:
        """Undistorted rolling-shutter pinhole cameras with TF extrinsics and the ``invalid`` mask.

        A camera without frames in the sequence interval is left out entirely (no pose, intrinsics or component).
        """
        for camera_id, name in sensors.camera_names.items():
            frame = f"camera_leopard_{name}"
            members = archive.members("camera", f"{CAMERA_DIR}/{name}/images/", ".jpg")
            ts_us = ns_to_us([m[0] for m in members]).astype(np.int64) if members else np.zeros(0, dtype=np.int64)
            frames, accounting = camera_frames_in_interval(ts_us, interval)
            if accounting.dropped.get("non_increasing_timestamp") or accounting.dropped.get("repeated_timestamp"):
                self.logger.warning(f"{camera_id}: frame drops {accounting.dropped}")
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
            mask = masks.get(camera_id)
            masks_writer.store_camera_masks(
                camera_id=camera_id, mask_images={MASK_NAME_INVALID: mask["image"]} if mask else {}
            )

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
            meta: Dict[str, Any] = {"frame_accounting": accounting.to_meta()}
            coverage = sensors.selection.coverage.get(camera_id)
            if coverage is not None and self.sensor_set != "all":
                written = SensorCoverage(camera_id, len(frames), coverage.expected, coverage.period_us)
                meta["coverage"] = written.to_meta(self.min_sensor_coverage)
            camera_writer.set_generic_data({}, meta_data=meta)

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
        sensors: SceneSensors,
        T_rig_world: np.ndarray,
        pose_timestamps_us: np.ndarray,
        interval: HalfClosedInterval,
    ) -> None:
        """Split the joint Aeva cloud per unit into its own frame; snapshot or decompensate the timing."""
        sensor_id_of = {ncore_sensor_id(frame): sid for sid, frame in AEVA_SENSOR_FRAMES.items()}
        aeva_ids = [u for u in aeva_ids if u in tf]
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
        stored: Counter = Counter()
        last: Dict[str, Tuple[int, int]] = {}
        meta = {
            "sensor_model": "Aeva Aeries II (FMCW)",
            "per_point_time": AEVA_PER_POINT_TIME[self.aeva_time_mode],
            "aeva_time_mode": self.aeva_time_mode,
            "aeva_time_shift_us": self.aeva_time_shift_us,
            "aeva_snapshot_verification": AEVA_SNAPSHOT_VERIFICATION,
            "intensity": "log1p(reflectivity) / log1p(1e4), clipped",
        }

        members = archive.members("lidar", f"{AEVA_DIR}/", ".bin")
        in_interval = 0
        for t_ns, sync_key, member in tqdm.tqdm(members, desc="Process aeva"):
            ts_us = int(ns_to_us(t_ns))
            if ts_us not in interval:
                continue
            in_interval += 1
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
                stored[lidar_id] += 1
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
        for lidar_id, writer in writers.items():
            kept = int(stored[lidar_id])
            accounting = FrameAccounting(source_frames=in_interval, kept=kept)
            accounting.drop("missing_file", in_interval - kept)  # joint frames without a return of this unit
            extra: Dict[str, Any] = {"frame_accounting": accounting.to_meta()}
            if self.sensor_set != "all":
                extra["coverage"] = SensorCoverage(
                    lidar_id, kept, sensors.aeva_expected, sensors.aeva_period_us
                ).to_meta(self.min_sensor_coverage)
            writer.set_generic_data({}, meta_data=extra)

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
        batch: int,
        expected: int = 0,
    ) -> None:
        """Raw Ouster sweeps (per-point time = file ts + rel_time, plus the unit's OUSTER_TIME_SHIFT_US if any); 3 ms
        packets are skipped."""
        members = archive.members("lidar", f"{OUSTER_DIR}/{name}/points/", ".bin")
        shift_us = ouster_time_shift_us(lidar_id, batch)
        per_point_time = "measured: file timestamp + rel_time" + (
            f" {shift_us:+d} us (time base shift, truckdrive-timing-check --mode ouster)" if shift_us else ""
        )
        writer: Optional[LidarSensorComponent.Writer] = None
        last: Optional[Tuple[int, int]] = None
        packets = 0
        writer_frames = 0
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
            point_ts = ns_to_us(t_ns + rel_ns[keep] + 1000 * shift_us)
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
                        "per_point_time": per_point_time,
                        "time_shift_us": shift_us,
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
            writer_frames += 1
        if packets:
            self.logger.info(f"{lidar_id}: skipped {packets} packet-mode files (not full sweeps)")
        if writer is not None and self.sensor_set != "all":
            written = writer_frames
            writer.set_generic_data(
                {},
                meta_data={
                    "coverage": SensorCoverage(lidar_id, written, expected, OUSTER_SWEEP_PERIOD_US).to_meta(
                        self.min_sensor_coverage
                    ),
                    "packets_skipped": packets,
                },
            )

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

    def _cuboid_observations(
        self, plan: ScenePlan, T_rig_world: np.ndarray, pose_timestamps_us: np.ndarray
    ) -> Tuple[List[CuboidTrackObservation], Dict[str, Any]]:
        """Observations of the annotation files inside the interval (``velodyne`` frame) and the sequence meta keys
        about them (``ego_track_classes``, ``ego_tracks``, ``template_dims``)."""
        interval = plan.interval
        frames = [(ts_us, boxes) for ts_us, boxes in plan.box_frames if ts_us in interval]
        outside = sum(len(boxes) for ts_us, boxes in plan.box_frames if ts_us not in interval)
        if outside:
            # expected when the scene is trimmed to its labelled run
            log = self.logger.info if self.trim_to_labels else self.logger.warning
            log(f"Skipped {outside} boxes outside the sequence time range")
        frames, ego_dropped = dedupe_ego_boxes(frames)
        non_ego = [(ts, [b for b in boxes if b[1] not in EGO_CLASSES]) for ts, boxes in frames]
        use_id_as_track = self._id_is_stable_track(non_ego, T_rig_world, pose_timestamps_us)

        rows: List[Tuple[str, str, int, np.ndarray, str]] = []  # (track id, class id, ts, bbox, raw class)
        for ts_us, boxes in frames:
            for obj, class_id, bbox in boxes:
                if class_id in EGO_CLASSES:
                    track_id = class_id
                elif obj.get("Tracking_ID") is not None:
                    # Tracking_ID is numbered per raw class (the ``id`` field reads "<class-id>:<Tracking_ID>"),
                    # so it must be qualified by the class to identify one object
                    track_id = f"{obj.get('class-id')}:{obj['Tracking_ID']}"
                elif use_id_as_track:
                    track_id = str(obj.get("id"))
                else:
                    track_id = f"{ts_us}:{obj.get('id')}"
                rows.append((track_id, class_id, ts_us, bbox, str(obj.get("class-id", ""))))

        # whole vehicle tracks with mostly template-sized boxes become unknown_vehicle
        reclassified: List[str] = []
        table = load_template_dims(self.template_dims_path)
        if self.template_dims_policy == "unknown_vehicle" and table:
            per_track: Dict[str, List[bool]] = defaultdict(list)
            for track_id, class_id, _, bbox, raw_class in rows:
                # coarse class "vehicle" (6) in either taxonomy; never the ego classes
                if class_id not in EGO_CLASSES and LABEL_MAPPING.get(raw_class) == VEHICLE_COARSE_ID:
                    per_track[track_id].append(matches_template(raw_class, bbox[3:6].tolist(), table))
            reclassified = sorted(t for t, flags in per_track.items() if np.mean(flags) >= 0.5)
            rows = [(t, UNKNOWN_VEHICLE_CLASS if t in reclassified else c, ts, b, r) for t, c, ts, b, r in rows]

        observations = [
            CuboidTrackObservation(
                track_id=track_id,
                class_id=class_id,
                timestamp_us=ts_us,
                reference_frame_id="rig",
                reference_frame_timestamp_us=ts_us,
                bbox3=BBox3.from_array(bbox),
                source=LabelSource.EXTERNAL,
            )
            for track_id, class_id, ts_us, bbox, _ in rows
        ]
        meta: Dict[str, Any] = {
            "template_dims": {
                "policy": self.template_dims_policy,
                "table_rows": sum(len(v) for v in table.values()),
                "table_sha256": hashlib.sha256(self.template_dims_path.read_bytes()).hexdigest()
                if self.template_dims_path.exists()
                else None,
                "reclassified_tracks": len(reclassified),
            }
        }
        if self.keep_ego_vehicle:
            instants = {ts for ts, boxes in non_ego if boxes}
            ego_tracks: Dict[str, Any] = {}
            for ego in sorted(EGO_CLASSES):
                ts_ego = {ts for track_id, _, ts, _, _ in rows if track_id == ego}
                ego_tracks[ego] = {
                    "observations": len(ts_ego),
                    "instants_covered": round(len(ts_ego & instants) / len(instants), 4) if instants else 0.0,
                    "duplicates_dropped": int(ego_dropped.get(ego, 0)),
                }
            meta["ego_track_classes"] = sorted(EGO_CLASSES)
            meta["ego_tracks"] = ego_tracks
        return observations, meta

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


def _remove_tree(path: UPath) -> None:
    if path.exists():
        shutil.rmtree(str(path))


def _bytes_io(data: bytes):
    import io

    return io.BytesIO(data)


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
    help="Trim end trajectory poses farther than this off the smooth trajectory; skip scenes with such poses inside",
)
@click.option(
    "trim_to_labels",
    "--trim-to-labels/--no-trim-to-labels",
    default=True,
    show_default=True,
    help="Convert only the longest run of consecutive labelled samples (scenes with shorter runs than "
    "--min-labelled-seconds are skipped), so the converted sequence is labelled throughout",
)
@click.option(
    "--min-labelled-seconds",
    type=float,
    default=MIN_LABELLED_SECONDS,
    show_default=True,
    help="Minimum duration of the labelled run with --trim-to-labels",
)
@click.option(
    "--sensor-set",
    type=click.Choice(["all", "cams11_aeva7", "cams11_aeva7_ouster3"]),
    default="all",
    show_default=True,
    help="'all': every sensor found; 'cams11_aeva7_ouster3' (2.0): exactly the 21 sensors, 11 cameras + 7 Aeva + "
    "3 Ouster units, in scenes where each covers --min-sensor-coverage of the clip (others are skipped and recorded); "
    "'cams11_aeva7': the same without the Ousters (18 sensors)",
)
@click.option(
    "--min-sensor-coverage",
    type=click.FloatRange(0.0, 1.0),
    default=DEFAULT_MIN_SENSOR_COVERAGE,
    show_default=True,
    help="Coverage each sensor of the set must reach (frames written / frames expected at its period)",
)
@click.option(
    "invalid_masks",
    "--invalid-masks/--no-invalid-masks",
    default=True,
    help="Store the black border caps of each camera as the mask 'invalid' (255 = no image content)",
)
@click.option("--mask-frames", type=int, default=MASK_FRAMES, show_default=True, help="Frames sampled per camera")
@click.option("--mask-black-max", type=int, default=MASK_BLACK_MAX, show_default=True, help="Black threshold")
@click.option("--mask-dilate-px", type=int, default=MASK_DILATE_PX, show_default=True, help="Mask dilation [px]")
@click.option(
    "--template-dims-policy",
    type=click.Choice(["keep", "unknown_vehicle"]),
    default="unknown_vehicle",
    show_default=True,
    help="Vehicle tracks with mostly template-sized boxes (template_dims.tsv): keep or reclassify",
)
@click.option("--template-dims-table", type=str, default=None, help="Template dims TSV (default: vendored)")
@click.option(
    "--min-ego-label-share",
    type=float,
    default=None,
    help=f"With a v2 sensor set: share of the label instants ego_cab and ego_trailer must each be labelled at "
    f"(default {MIN_EGO_LABEL_SHARE}); scenes below are skipped (ego_labels_incomplete)",
)
@click.option("overwrite", "--overwrite/--no-overwrite", default=False, help="Replace an existing converted scene")
@public_converter_options
@click.pass_context
def truckdrive_v4(ctx, sequence_ids, **kwargs):
    """TruckDrive conversion (V4 format)"""

    config = TruckDriveConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    TruckDriveConverter4.convert(config)
