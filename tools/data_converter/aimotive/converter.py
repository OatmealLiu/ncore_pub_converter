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

"""aiMotive Multimodal Dataset to NCore V4 converter."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import click
import numpy as np
import tqdm

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, se3_inverse
from ncore.impl.data.types import (
    BBox3,
    CameraModelParameters,
    CuboidTrackObservation,
    LabelSource,
    OpenCVFisheyeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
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
from tools.data_converter.aimotive.utils import (
    CAMERA_MAP,
    LIDAR_ID,
    LIDAR_LABEL,
    RADAR_MAP,
    FrameClock,
    LidarStream,
    assign_revolutions,
    box_to_bbox3_array,
    class_id_from_object_type,
    find_clips,
    fit_kannala_brandt_to_mei,
    is_valid_clip,
    list_frame_files,
    merge_lidar_windows,
    ns_to_us,
    radar_targets_to_arrays,
    read_ego_poses,
    read_json,
    read_laz_window,
    sensor_to_body,
)
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    extend_pose_timeline,
    label_window_meta,
    longest_label_run,
    points_to_rays,
    restrict_pose_timeline,
    select_sequence_ids,
    write_sequence_meta,
)


# Drop degenerate returns only (the source has a few exactly-zero points; real returns start at ~0.5 m)
MIN_RANGE_M = 0.1

# Minimum number of points for a (partial) lidar revolution at the clip boundaries to be stored
MIN_POINTS_PER_REVOLUTION = 1000

# A clip is trimmed to its longest run of consecutive labelled camera frames; shorter runs are not converted
MIN_LABELLED_SECONDS = 5.0


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class AimotiveConverter4Config(FileBasedDataConverterConfig):
    """Configuration for aiMotive Multimodal Dataset to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Convert only the clip's longest run of consecutive labelled frames (refusing clips whose run is shorter than
    # min_labelled_seconds), so every camera frame of a converted clip is labelled
    trim_to_labels: bool = True
    min_labelled_seconds: float = MIN_LABELLED_SECONDS


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class AimotiveConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting aiMotive Multimodal Dataset clips to NCore V4.

    Frames and sensors (verified on the data):

    - Time: all modalities share one host clock (ns). Camera frame ids (15 Hz) map to host time via
      ``sync_frame2host.json``; lidar points carry their own host time (``gps_time``), boxes a
      ``Timestamp``. Radar has no own time and uses the camera frame time.
    - Rig / ego poses: ``egomotion.json`` holds the INS body -> ECEF pose per camera frame (body: x
      forward, y left, z up, origin on the ground). Rotations are re-orthonormalized (the source rounds
      them to 1e-5). The rig is the body frame; the first pose is the ``world -> world_global`` anchor, so
      ``world_global`` is ECEF.
    - Extrinsics: per clip ``RT_body_from_sensor`` (calibrations change between sessions). Most clips
      lack the lidar RT; then the lidar rotation is built from ``yaw_pitch_roll_deg`` (the convention
      reproduces the RT exactly where both exist). The source is recorded in the lidar meta data.
    - Cameras: ``opencv_pinhole`` cameras map to the OpenCV pinhole model. ``mei`` (unified) cameras,
      which NCore has no model for, are approximated by an OpenCV fisheye (Kannala-Brandt) model fitted
      to the Mei radial profile (sub-pixel; see the camera meta data for residuals and the original
      parameters). Global shutter is assumed (no exposure / readout information).
    - Lidar (Hesai Pandar64): points are given in the body frame, *not* motion-compensated, as one 100 ms
      window per 15 Hz camera frame (consecutive windows overlap by ~33 ms). The windows are merged into
      one de-duplicated stream, mapped into the sensor frame and cut into true 10 Hz revolutions behind
      the vehicle. No structured model (``model_element=None``); intensity is ``i / 255``.
    - Radar (two Smartmicro): spherical targets in the sensor frame, one frame per camera frame.
    - Cuboids: in the body frame at the box ``Timestamp`` (stored relative to ``rig``), geometric centre,
      length / width / height, full rotation; ``ObjectId`` is the track id.
    - Labelled part: the 3D labels cover a contiguous middle part of each clip's camera frames (median 63 %).
      By default (``trim_to_labels``) only the longest run of consecutive labelled frames (in box time; a few
      clips' box Timestamps are one camera frame early throughout) is converted: the sequence interval runs
      from just under half a frame before its first to just under half a frame after its last box instant, so
      every stored camera frame has boxes at its time; the lidar stream is cut at the interval
      (partial revolutions at both ends) and the poses are interpolated at its ends. Clips whose run is
      shorter than ``min_labelled_seconds`` are refused. ``label_window`` in the sequence meta data records
      the run, the full clip range and the labelled frames without any object (``empty_label_instants_us``).
    """

    def __init__(self, config: AimotiveConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.trim_to_labels = config.trim_to_labels
        self.min_labelled_seconds = config.min_labelled_seconds

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: AimotiveConverter4Config) -> List[str]:
        """Clip names under ``<root>/<split>/<category>/`` with ego poses and 3D boxes, optionally sub-selected."""
        clips = find_clips(UPath(config.root_dir))
        available = [name for name, clip_dir in clips.items() if is_valid_clip(clip_dir)]
        return select_sequence_ids(available, config.sequence_ids, config.sequence_list, logging.getLogger(__name__))

    @staticmethod
    def from_config(config: AimotiveConverter4Config) -> AimotiveConverter4:
        return AimotiveConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single aiMotive clip to NCore V4 format."""
        clips = find_clips(self.root_dir)
        assert sequence_id in clips, f"Clip {sequence_id} not found under {self.root_dir}"
        clip_dir = clips[sequence_id]
        split, category = clip_dir.parent.parent.name, clip_dir.parent.name
        self.logger.info(f"Converting aiMotive clip {sequence_id} ({split}/{category})")

        calibration: Dict[str, Any] = read_json(clip_dir / "sensor" / "calibration" / "calibration.json")
        clock = FrameClock(read_json(clip_dir / "sensor" / "camera" / "sync_frame2host.json"))

        # --- Active sensors (driven by the folders present; the calibration lists more) ----
        camera_files = {
            cam_id: files
            for cam_id, label in CAMERA_MAP.items()
            if (files := list_frame_files(clip_dir / "sensor" / "camera" / label)) and label in calibration
        }
        radar_files = {
            radar_id: files
            for radar_id, label in RADAR_MAP.items()
            if (files := list_frame_files(clip_dir / "sensor" / "radar" / label)) and label in calibration
        }
        camera_ids = self.get_active_camera_ids(sorted(camera_files))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])
        radar_ids = self.get_active_radar_ids(sorted(radar_files))

        # Clip frame ids: the camera frames (lidar windows / radar / labels share the ids)
        clip_frame_ids = sorted(set().union(*(set(files) for files in camera_files.values())))
        assert clip_frame_ids, "No camera frames found"

        # --- Lidar stream (needed for the sequence interval) --------------------------
        T_lidar_body, lidar_extrinsic_source = sensor_to_body(calibration[LIDAR_LABEL])
        lidar_stream: Optional[LidarStream] = None
        if lidar_ids:
            lidar_stream = self._read_lidar_stream(clip_dir, clip_frame_ids)

        # --- Cuboids (needed for the sequence interval) --------------------------------
        box_frames = self._read_boxes(clip_dir)

        # --- Sequence time interval ---------------------------------------------------------
        data_ts_ns = [clock(fid) for fid in clip_frame_ids]
        if lidar_stream is not None and len(lidar_stream.timestamp_ns):
            data_ts_ns += [int(lidar_stream.timestamp_ns[0]), int(lidar_stream.timestamp_ns[-1])]
        data_ts_ns += [t for _, t, _ in box_frames]
        data_start_ns, data_end_ns = min(data_ts_ns), max(data_ts_ns)

        # --- Labelled run (in box time: a few clips' box Timestamps are one camera frame early) -------
        label_window: Optional[Dict[str, Any]] = None
        if self.trim_to_labels:
            run = longest_label_run([t // 1000 for _, t, _ in box_frames])
            if run is None or not run.reaches(self.min_labelled_seconds):
                labelled_s = run.duration_us / 1e6 if run is not None else 0.0
                raise ValueError(
                    f"{sequence_id}: longest run of labelled frames is {labelled_s:.2f} s, shorter than "
                    f"{self.min_labelled_seconds} s; clip not converted"
                )
            # just under half a camera frame around the box instants: the camera / radar frame at each instant is
            # in, the unlabelled neighbouring frames are out
            margin_us = clock.period_ns // 2000 - 1
            label_window = label_window_meta(
                run,
                data_start_ns // 1000,
                data_end_ns // 1000,
                max_label_gap_us=int(1.5 * run.period_us),
                min_labelled_s=self.min_labelled_seconds,
                policy="longest_run",
                labelled_frame_ids=[
                    min(fid for fid, t, _ in box_frames if run.first_us <= t // 1000 <= run.last_us),
                    max(fid for fid, t, _ in box_frames if run.first_us <= t // 1000 <= run.last_us),
                ],
                # labelled frames without any object (no cuboid observation marks them as labelled)
                empty_label_instants_us=[
                    t // 1000
                    for _, t, objects in box_frames
                    if not objects and run.first_us <= t // 1000 <= run.last_us
                ],
            )
            data_start_ns, data_end_ns = (run.first_us - margin_us) * 1000, (run.last_us + margin_us) * 1000
            self.logger.info(
                f"Labelled run: {run.instants} frames, {run.duration_us / 1e6:.2f} s "
                f"(clip {label_window['source_interval_us']}, {len(box_frames)} labelled frames in total)"
            )

        # --- Ego poses (body -> ECEF at camera frame times) -----------------------------
        # Use the poses bracketing the data by up to one frame on each side, so the stored trajectory
        # starts / ends exactly at the sequence interval without extrapolation where poses exist.
        ego_poses = read_ego_poses(read_json(clip_dir / "sensor" / "gnssins" / "egomotion.json"))
        pose_items = sorted(
            (clock(fid), T)
            for fid, T in ego_poses.items()
            if data_start_ns - clock.period_ns <= clock(fid) <= data_end_ns + clock.period_ns
        )
        pose_ts_ns = np.array([t for t, _ in pose_items], dtype=np.int64)
        keep = np.concatenate([[True], np.diff(ns_to_us(pose_ts_ns).astype(np.int64)) > 0])
        pose_ts_ns = pose_ts_ns[keep]
        T_ecef_body = np.stack([T for (_, T), k in zip(pose_items, keep) if k])
        assert len(T_ecef_body) >= 2, f"Need >= 2 ego poses around the clip, found {len(T_ecef_body)}"

        if label_window is None:
            seq_start_us = int(min(data_start_ns, int(pose_ts_ns[0])) // 1000)
            seq_end_us = int(max(data_end_ns, int(pose_ts_ns[-1])) // 1000)
            pose_timestamps_us = ns_to_us(pose_ts_ns)
        else:
            # trimmed: the interval is the labelled run; the poses are cut to it (interpolated at its ends)
            seq_start_us, seq_end_us = data_start_ns // 1000, data_end_ns // 1000
            T_ecef_body, pose_timestamps_us = restrict_pose_timeline(
                T_ecef_body, ns_to_us(pose_ts_ns), seq_start_us, seq_end_us
            )
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Re-anchor poses (first body pose = world_global anchor, ECEF) ------------------
        T_world_world_global = T_ecef_body[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_ecef_body).astype(np.float32)
        T_rig_world, pose_timestamps_us = extend_pose_timeline(
            T_rig_world, pose_timestamps_us, seq_start_us, sequence_timestamp_interval_us.end
        )

        # --- Writers ---------------------------------------------------------------------
        component_groups = ComponentGroupAssignments.create(
            camera_ids=camera_ids,
            lidar_ids=lidar_ids,
            radar_ids=radar_ids,
            point_clouds_ids=[],
            camera_labels_ids=[],
            profile=self.component_group_profile,
        )

        store_meta: Dict[str, Any] = {
            "source_dataset": "aimotive",
            "aimotive_clip": sequence_id,
            "aimotive_split": split,
            "aimotive_category": category,
            "aimotive_car": sequence_id.rsplit("@", 1)[-1],
            "world_global": "ecef",
            "time_base": "aimotive:host_clock",
        }
        unix_offset_s = self._host_to_unix_offset_s(clip_dir)
        if unix_offset_s is not None:
            store_meta["host_to_unix_offset_s"] = unix_offset_s
        if label_window is not None:
            store_meta["label_window"] = label_window

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=self.output_dir / sequence_id,
            store_base_name=sequence_id,
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data=store_meta,
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "aimotive:calibration_json",
                "egomotion_type": "aimotive:egomotion_RT_ECEF_body",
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
        if lidar_stream is not None:
            self._decode_lidar(
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                lidar_stream=lidar_stream,
                T_lidar_body=T_lidar_body,
                lidar_extrinsic_source=lidar_extrinsic_source,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            camera_files=camera_files,
            calibration=calibration,
            clock=clock,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_radars(
            store_writer=store_writer,
            poses_writer=poses_writer,
            component_groups=component_groups,
            radar_ids=radar_ids,
            radar_files=radar_files,
            calibration=calibration,
            clock=clock,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            store_writer=store_writer,
            component_groups=component_groups,
            box_frames=box_frames,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _host_to_unix_offset_s(self, clip_dir: UPath) -> Optional[float]:
        """``time - time_host`` from ``egomotion2.json`` (only present for some clips)."""
        path = clip_dir / "sensor" / "gnssins" / "egomotion2.json"
        if not path.exists():
            return None
        entries = read_json(path)
        offsets = [
            float(e["time"]) - float(e["time_host"]) for e in entries.values() if "time" in e and "time_host" in e
        ]
        return float(np.median(offsets)) if offsets else None

    def _read_lidar_stream(self, clip_dir: UPath, clip_frame_ids: List[int]) -> LidarStream:
        """Merge the per-camera-frame lidar windows into one de-duplicated point stream.

        Only windows of clip camera frame ids are read; a few clips also contain duplicate full
        revolutions named ``frame_0000000.laz`` ... which are ignored this way.
        """
        lidar_files = list_frame_files(clip_dir / "dynamic" / "raw-revolutions")
        frame_ids = [fid for fid in clip_frame_ids if fid in lidar_files]
        windows = [read_laz_window(lidar_files[fid]) for fid in tqdm.tqdm(frame_ids, desc="Read lidar windows")]
        stream = merge_lidar_windows(windows)
        self.logger.info(
            f"Lidar: {len(frame_ids)} windows, {stream.raw_point_count} points -> {len(stream.timestamp_ns)} unique"
        )
        return stream

    def _read_boxes(self, clip_dir: UPath) -> List[Tuple[int, int, List[Dict[str, Any]]]]:
        """(frame id, Timestamp [host ns], objects) per 3D box file, in frame id order."""
        frames: List[Tuple[int, int, List[Dict[str, Any]]]] = []
        for frame_id, path in sorted(list_frame_files(clip_dir / "dynamic" / "box" / "3d_body").items()):
            data = read_json(path)
            # Timestamp is stored as an int or as a string
            frames.append((frame_id, int(data["Timestamp"]), list(data.get("CapturedObjects", []))))
        return frames

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        lidar_stream: LidarStream,
        T_lidar_body: np.ndarray,
        lidar_extrinsic_source: str,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the raw lidar stream as true revolutions in the sensor frame."""
        poses_writer.store_static_pose(
            source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_lidar_body.astype(np.float32)
        )
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={
                "sensor_model": "Hesai Pandar64",
                "aimotive_sensor": LIDAR_LABEL,
                "extrinsic_source": lidar_extrinsic_source,
            },
        )

        # Points inside the sequence interval only: a trimmed clip keeps the partial revolutions at its ends
        t_us = ns_to_us(lidar_stream.timestamp_ns)
        inside = (t_us >= sequence_timestamp_interval_us.start) & (t_us < sequence_timestamp_interval_us.stop)
        timestamp_ns, intensity_raw = lidar_stream.timestamp_ns[inside], lidar_stream.intensity[inside]

        T_body_lidar = se3_inverse(T_lidar_body)
        xyz_sensor = lidar_stream.xyz_body[inside] @ T_body_lidar[:3, :3].T + T_body_lidar[:3, 3]

        # Cut revolutions where the beam points backwards (body -x), so the seam is behind the vehicle
        back = T_body_lidar[:3, :3] @ np.array([-1.0, 0.0, 0.0])
        revolution = assign_revolutions(xyz_sensor, timestamp_ns, float(np.arctan2(back[1], back[0])))

        boundaries = np.flatnonzero(np.diff(revolution)) + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [len(revolution)]])
        last: Optional[Tuple[int, int]] = None
        stored = 0
        for start, end in tqdm.tqdm(list(zip(starts.tolist(), ends.tolist())), desc="Process lidar"):
            if end - start < MIN_POINTS_PER_REVOLUTION:
                continue
            direction, distance_m, keep = points_to_rays(xyz_sensor[start:end], MIN_RANGE_M)
            timestamp_us = ns_to_us(timestamp_ns[start:end][keep])
            frame_ts = (int(timestamp_us.min()), int(timestamp_us.max()))
            if (last is not None and (frame_ts[0] <= last[0] or frame_ts[1] <= last[1])) or not (
                frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us
            ):
                self.logger.warning(f"{LIDAR_ID}: non-monotonic / out-of-range revolution {frame_ts}, skipped")
                continue
            last = frame_ts
            intensity = np.clip(intensity_raw[start:end][keep].astype(np.float32) / 255.0, 0.0, 1.0)
            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=timestamp_us,
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity.reshape(1, -1),
                frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                generic_data={},
                generic_meta_data={},
            )
            stored += 1
        self.logger.info(f"Stored {stored} lidar revolutions")

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _camera_model(self, camera_id: str, cal: Dict[str, Any]) -> Tuple[CameraModelParameters, Dict[str, Any]]:
        """NCore camera model parameters + provenance meta data for an aiMotive camera calibration."""
        resolution = np.array(cal["image_resolution_px"], dtype=np.uint64)
        distortion = [float(d) for d in cal.get("distortion_coeffs", [0.0] * 5)]
        distortion += [0.0] * (5 - len(distortion))
        original = {
            "model": cal["model"],
            "focal_length_px": [float(v) for v in cal["focal_length_px"]],
            "principal_point_px": [float(v) for v in cal["principal_point_px"]],
            "distortion_coeffs_k1k2p1p2k3": distortion,
        }
        if cal["model"] == "opencv_pinhole":
            k1, k2, p1, p2, k3 = distortion[:5]
            params: CameraModelParameters = OpenCVPinholeCameraModelParameters(
                resolution=resolution,
                shutter_type=ShutterType.GLOBAL,
                external_distortion_parameters=None,
                principal_point=np.array(cal["principal_point_px"], dtype=np.float32),
                focal_length=np.array(cal["focal_length_px"], dtype=np.float32),
                radial_coeffs=np.array([k1, k2, k3, 0.0, 0.0, 0.0], dtype=np.float32),
                tangential_coeffs=np.array([p1, p2], dtype=np.float32),
                thin_prism_coeffs=np.zeros(4, dtype=np.float32),
            )
            return params, {"aimotive_calibration": original}

        assert cal["model"] == "mei", f"{camera_id}: unsupported camera model {cal['model']}"
        assert abs(distortion[2]) < 1e-9 and abs(distortion[3]) < 1e-9, f"{camera_id}: tangential Mei terms unsupported"
        fit = fit_kannala_brandt_to_mei(
            cal["focal_length_px"],
            cal["principal_point_px"],
            float(cal["xi"]),
            distortion,
            tuple(cal["image_resolution_px"]),
        )
        max_angle = OpenCVFisheyeCameraModelParameters.compute_max_angle(
            resolution, fit.focal_length, fit.principal_point, fit.radial_coeffs
        )
        max_angle = float(min(max_angle, fit.fit_max_angle))
        params = OpenCVFisheyeCameraModelParameters(
            resolution=resolution,
            shutter_type=ShutterType.GLOBAL,
            external_distortion_parameters=None,
            principal_point=fit.principal_point,
            focal_length=fit.focal_length,
            radial_coeffs=fit.radial_coeffs,
            max_angle=max_angle,
        )
        original["xi"] = float(cal["xi"])
        self.logger.info(
            f"{camera_id}: Mei -> OpenCV fisheye fit up to {np.degrees(fit.fit_max_angle):.1f} deg, residual "
            f"max {fit.max_residual_px:.3f} px / median {fit.median_residual_px:.4f} px"
        )
        return params, {
            "aimotive_calibration": original,
            "mei_to_opencv_fisheye_fit": {
                "fit_max_angle_rad": fit.fit_max_angle,
                "max_residual_px": fit.max_residual_px,
                "median_residual_px": fit.median_residual_px,
            },
        }

    def _decode_cameras(
        self,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        camera_files: Dict[str, Dict[int, UPath]],
        calibration: Dict[str, Any],
        clock: FrameClock,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store all camera frames at their sync (host) time."""
        for camera_id in camera_ids:
            label = CAMERA_MAP[camera_id]
            cal = calibration[label]
            T_camera_body, _ = sensor_to_body(cal)
            poses_writer.store_static_pose(
                source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_body.astype(np.float32)
            )

            params, provenance = self._camera_model(camera_id, cal)
            intrinsics_writer.store_camera_intrinsics(camera_id=camera_id, camera_model_parameters=params)
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={"aimotive_sensor": label, **provenance},
            )

            for frame_id, path in tqdm.tqdm(sorted(camera_files[camera_id].items()), desc=f"Process {camera_id}"):
                ts = int(ns_to_us(clock(frame_id)))
                if ts not in sequence_timestamp_interval_us:
                    continue
                with path.open("rb") as f:
                    image_binary = f.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="jpeg",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"aimotive_frame_id": frame_id},
                )

    # -------------------------------------------------------------------------
    # Radar
    # -------------------------------------------------------------------------

    def _decode_radars(
        self,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        radar_ids: List[str],
        radar_files: Dict[str, Dict[int, UPath]],
        calibration: Dict[str, Any],
        clock: FrameClock,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store radar targets per camera frame (the radar has no own timestamp)."""
        for radar_id in radar_ids:
            label = RADAR_MAP[radar_id]
            T_radar_body, _ = sensor_to_body(calibration[label])
            poses_writer.store_static_pose(
                source_frame_id=radar_id, target_frame_id="rig", pose=T_radar_body.astype(np.float32)
            )
            radar_writer = store_writer.register_component_writer(
                RadarSensorComponent.Writer,
                component_instance_name=radar_id,
                group_name=component_groups.radar_component_groups.get(radar_id),
                generic_meta_data={
                    "sensor_model": "Smartmicro radar",
                    "aimotive_sensor": label,
                    "timestamp_source": "camera_frame_sync_time",
                    "rcs_unit": "unknown (linear scale, as provided)",
                },
            )
            for frame_id, path in tqdm.tqdm(sorted(radar_files[radar_id].items()), desc=f"Process {radar_id}"):
                ts = int(ns_to_us(clock(frame_id)))
                if ts not in sequence_timestamp_interval_us:
                    continue
                data = read_json(path)
                arrays = radar_targets_to_arrays(list(data.get("targets", [])))
                n = len(arrays["distance_m"])
                radar_writer.store_frame(
                    direction=arrays["direction"],
                    timestamp_us=np.full(n, ts, dtype=np.uint64),
                    distance_m=arrays["distance_m"].reshape(1, -1),
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={k: arrays[k] for k in ("radial_velocity_m_s", "rcs", "power_db", "noise_db")},
                    # the radar cycle counter is not always set (e.g. "?"); keep it verbatim
                    generic_meta_data={"aimotive_frame_id": frame_id, "aimotive_cycle_id": str(data.get("id", ""))},
                )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
        box_frames: List[Tuple[int, int, List[Dict[str, Any]]]],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the body-frame boxes relative to ``rig`` at the box timestamp."""
        observations: List[CuboidTrackObservation] = []
        outside = 0
        for _, timestamp_ns, objects in box_frames:
            ts = int(timestamp_ns // 1000)
            if ts not in sequence_timestamp_interval_us:
                outside += len(objects)
                continue
            for obj in objects:
                observations.append(
                    CuboidTrackObservation(
                        track_id=str(obj["ObjectId"]),
                        class_id=class_id_from_object_type(str(obj["ObjectType"])),
                        timestamp_us=ts,
                        reference_frame_id="rig",
                        reference_frame_timestamp_us=ts,
                        bbox3=BBox3.from_array(box_to_bbox3_array(obj)),
                        source=LabelSource.EXTERNAL,
                    )
                )
        if outside:
            # expected when the clip is trimmed to its labelled run (labels of other runs)
            log = self.logger.info if self.trim_to_labels else self.logger.warning
            log(f"Skipped {outside} cuboids outside the sequence time range")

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


@cli.command(name="aimotive-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="aiMotive clip name(s) to convert, e.g. 20210401-073402-00.18.00-00.18.15@Jarvis "
    "(multiple value option; all if not specified)",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one clip name per line (e.g. tools/data_converter/aimotive/valid_scenes.txt)",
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
    "trim_to_labels",
    "--trim-to-labels/--no-trim-to-labels",
    default=True,
    show_default=True,
    help="Convert only the longest run of consecutive labelled camera frames (shorter runs than "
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
def aimotive_v4(ctx, sequence_ids, **kwargs):
    """aiMotive Multimodal Dataset conversion (V4 format)"""

    config = AimotiveConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    AimotiveConverter4.convert(config)
