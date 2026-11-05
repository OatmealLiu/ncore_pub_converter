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

"""ONCE to NCore V4 converter."""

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
    CuboidTrackObservation,
    LabelSource,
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
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments
from ncore.impl.data_converter.base import FileBasedDataConverter, FileBasedDataConverterConfig
from tools.data_converter.cli import cli
from tools.data_converter.converter_utils import (
    LabelRun,
    label_runs,
    label_window_meta,
    points_to_rays,
    read_sequence_list,
    restrict_pose_timeline,
    write_sequence_meta,
)
from tools.data_converter.once.utils import (
    CAMERA_MAP,
    HOLE_MIN_US,
    IMAGE_RESOLUTION,
    INTENSITY_LUT,
    LABELED_SEQUENCES,
    LIDAR_FOLDER,
    LIDAR_ID,
    ONCE_CATEGORY_MAP,
    SPLIT_OF_SEQUENCE,
    SWEEP_DURATION_US,
    T_LIDAR_RIG,
    azimuth_sweep_offset_us,
    camera_trigger_offset_us,
    intensity_from_reflectivity,
    list_sequences,
    once_box_to_rig_bbox3_array,
    parse_part_sequence_id,
    part_sequence_id,
    pose_to_matrix,
    read_lidar_bin,
    read_sequence_json,
    sequence_dir,
    split_at_holes,
    sweep_offsets_us,
)


# Drop degenerate returns only (the sensor's minimum range is ~0.4 m).
MIN_RANGE_M = 0.1

# Position of ``frame_id`` inside the 100 ms lidar sweep -> offset from the sweep start [us].
FRAME_ID_SWEEP_OFFSET_US: Dict[str, int] = {"start": 0, "middle": SWEEP_DURATION_US // 2, "end": SWEEP_DURATION_US}

# Parts of a sequence (between recording holes) whose labelled run is shorter are not converted
MIN_LABELLED_SECONDS = 10.0


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class OnceConverter4Config(FileBasedDataConverterConfig):
    """Configuration for ONCE to NCore V4 conversion."""

    sequence_ids: Optional[Tuple[str, ...]] = None
    sequence_list: Optional[str] = None
    store_type: Literal["itar", "directory"] = "itar"
    component_group_profile: Literal["default", "separate-sensors", "separate-all"] = "separate-sensors"
    store_sequence_meta: bool = True
    # Where ``frame_id`` (the pose / file timestamp) lies inside the 100 ms lidar sweep. "middle" (the
    # beam facing forward) gives the most consistent consecutive world clouds in turns (6 sequences).
    frame_id_phase: Literal["start", "middle", "end"] = "middle"
    # Camera exposure time: "lidar-phase" = triggered as the lidar beam passes the camera's optical axis
    # (measured), "frame-id" = all cameras at ``frame_id``.
    camera_timing: Literal["lidar-phase", "frame-id"] = "lidar-phase"
    # Sequences are split at recording holes of at least this many seconds (0: never split) into clips
    # ``<sequence>_<part:02d>``; with trim_to_labels each clip runs from its first to its last labelled frame,
    # and clips whose labelled run is shorter than min_labelled_seconds are not converted
    split_at_holes_seconds: float = HOLE_MIN_US / 1e6
    trim_to_labels: bool = True
    min_labelled_seconds: float = MIN_LABELLED_SECONDS


@dataclass(frozen=True)
class OnceClip:
    """One converted unit of a ONCE sequence: frames ``[start, stop)`` of its time-sorted frames."""

    clip_id: str
    sequence_id: str
    part: Optional[int]  # part index when the sequence is split at recording holes
    part_bounds: Tuple[int, int]  # frame range of the whole part (the clip's pose neighbours stay inside it)
    start: int
    stop: int
    run: Optional[LabelRun]  # the labelled frames of the part (None if it has none)


def once_clips(frames: List[Dict], sequence_id: str, hole_min_us: int, trim_to_labels: bool) -> List[OnceClip]:
    """All clips of a sequence (frames sorted by ``frame_id``), in time order, regardless of their length.

    The sequence is split at recording holes of at least ``hole_min_us`` (0: not split); a split sequence's clips are
    named ``<sequence>_<part:02d>`` after all its parts. With ``trim_to_labels`` a clip runs from its part's first
    to its last labelled frame (labels are on every second 2 Hz frame).
    """
    ts = np.array([int(f["frame_id"]) * 1000 for f in frames], dtype=np.int64)
    labelled = np.array([bool(f.get("annos")) for f in frames], dtype=bool)
    runs = label_runs(ts[labelled])
    period_us = runs[0].period_us if runs else 0
    parts = split_at_holes(ts, hole_min_us) if hole_min_us > 0 else [(0, len(frames))]
    clips: List[OnceClip] = []
    for k, (a, b) in enumerate(parts):
        idx = np.flatnonzero(labelled[a:b]) + a
        run = LabelRun(int(ts[idx[0]]), int(ts[idx[-1]]), len(idx), period_us) if len(idx) else None
        start, stop = (int(idx[0]), int(idx[-1]) + 1) if trim_to_labels and len(idx) else (a, b)
        split = len(parts) > 1
        clip_id = part_sequence_id(sequence_id, k) if split else sequence_id
        clips.append(OnceClip(clip_id, sequence_id, k if split else None, (a, b), start, stop, run))
    return clips


# -----------------------------------------------------------------------------
# Converter
# -----------------------------------------------------------------------------


class OnceConverter4(FileBasedDataConverter):
    """Dataset preprocessing class for converting ONCE sequences to NCore V4.

    Frames and sensors (verified on the data, see ``tools/data_converter/once/README.md``):

    - Rig / ego poses: ONCE gives one lidar -> world pose per 2 Hz frame at ``frame_id`` (epoch ms). The
      rig is the lidar frame re-axed to x forward, y left, z up (the lidar frame is x left, y backward).
      The first rig pose is the static ``world -> world_global`` anchor; ``world_global`` is the
      sequence-local ONCE world frame (odometry-like, not georeferenced, not gravity aligned).
    - Lidar: one 40-beam spinning lidar, raw (not motion compensated), stored in firing order. Per-point
      time = sweep start + firing-block index x 55.56 us (1800 blocks / 100 ms, clockwise). ``frame_id``
      marks the middle of the sweep (the beam facing forward), measured from cross-frame consistency.
      Intensity is recovered from ONCE's reflectivity lookup table as the native 8-bit code / 254. No
      structured model is stored (``model_element=None``).
    - Cameras: seven 1920x1020 raw (distorted) cameras with OpenCV 5-coefficient distortion; the small
      calibration skew of three cameras is dropped (logged). The cameras are triggered as the lidar beam
      passes their optical axis, so each camera's time is the sweep start plus its trigger phase. Global
      shutter is assumed.
    - Cuboids (train / val, 1 Hz): ``[cx, cy, cz, l, w, h, yaw]`` in the lidar frame; stored in the rig
      frame at the time the beam passed the object's centre (the boxes were annotated on the raw sweep).
      ONCE has no track ids, so every observation gets a unique ``<frame_id>_<index>`` id.
    - Clips: the released frames have recording holes of up to ~15 s (no data at all). Sequences are split at
      holes of at least ``split_at_holes_seconds`` into clips ``<sequence>_<part:02d>`` (unsplit sequences keep
      their id); by default (``trim_to_labels``) each clip runs from its first to its last labelled frame, and
      clips whose labelled run is shorter than ``min_labelled_seconds`` are not converted. ``label_window`` in
      the sequence meta data records the run, the hole threshold and the full sequence range.
    """

    def __init__(self, config: OnceConverter4Config) -> None:
        super().__init__(config)

        self.component_group_profile = config.component_group_profile
        self.store_type = config.store_type
        self.store_sequence_meta = config.store_sequence_meta
        self.frame_id_phase = config.frame_id_phase
        self.camera_timing = config.camera_timing
        self.hole_min_us = int(round(config.split_at_holes_seconds * 1e6))
        self.trim_to_labels = config.trim_to_labels
        self.min_labelled_seconds = config.min_labelled_seconds

        self.logger = logging.getLogger(__name__)

    @staticmethod
    def get_sequence_ids(config: OnceConverter4Config) -> List[str]:
        """Clip ids (see ``once_clips``) of the labeled (train + val) sequences by default.

        Without a selection, clips whose labelled run is shorter than ``min_labelled_seconds`` are left out. A
        selection (``sequence_ids`` / ``sequence_list``) may name clip ids, or sequence ids for all their clips that
        are long enough.
        """
        logger = logging.getLogger(__name__)
        root = UPath(config.root_dir)
        available = set(list_sequences(root))
        requested: Optional[List[str]] = None
        if config.sequence_ids:
            requested = list(config.sequence_ids)
        elif config.sequence_list:
            requested = read_sequence_list(config.sequence_list)
        hole_min_us = int(round(config.split_at_holes_seconds * 1e6))

        clips_of: Dict[str, List[OnceClip]] = {}

        def clips(sequence_id: str) -> List[OnceClip]:
            if sequence_id not in clips_of:
                frames = sorted(read_sequence_json(root, sequence_id)["frames"], key=lambda f: int(f["frame_id"]))
                clips_of[sequence_id] = once_clips(frames, sequence_id, hole_min_us, config.trim_to_labels)
            return clips_of[sequence_id]

        def long_enough(clip: OnceClip) -> bool:
            return not config.trim_to_labels or (clip.run is not None and clip.run.reaches(config.min_labelled_seconds))

        selected: List[str] = []
        for clip_id in requested if requested is not None else sorted(available & set(LABELED_SEQUENCES)):
            sequence_id, _ = parse_part_sequence_id(clip_id)
            if sequence_id not in available:
                raise ValueError(f"ONCE sequence {sequence_id} (requested {clip_id}) not found under {root}/data")
            ids = [c.clip_id for c in clips(sequence_id)]
            if requested is not None and clip_id in ids:
                selected.append(clip_id)
            elif clip_id == sequence_id:
                kept = [c.clip_id for c in clips(sequence_id) if long_enough(c)]
                if len(kept) < len(ids):
                    logger.info(
                        f"{sequence_id}: {len(ids) - len(kept)} of {len(ids)} clips have too short labelled runs"
                    )
                selected.extend(kept)
            else:
                raise ValueError(f"{clip_id}: no such clip of ONCE sequence {sequence_id} (clips: {ids})")
        logger.info(f"Selected {len(selected)} clips of {len(clips_of)} sequences")
        return selected

    @staticmethod
    def from_config(config: OnceConverter4Config) -> OnceConverter4:
        return OnceConverter4(config)

    def convert_sequence(self, sequence_id: str) -> None:
        """Convert a single ONCE clip (a sequence, or a part of one split at recording holes) to NCore V4 format."""
        once_sequence, _ = parse_part_sequence_id(sequence_id)
        seq_dir = sequence_dir(self.root_dir, once_sequence)
        split_name = SPLIT_OF_SEQUENCE.get(once_sequence, "unknown")
        self.logger.info(f"Converting ONCE clip {sequence_id} ({split_name})")

        seq_json = read_sequence_json(self.root_dir, once_sequence)
        all_frames = sorted(seq_json["frames"], key=lambda f: int(f["frame_id"]))
        clips = {c.clip_id: c for c in once_clips(all_frames, once_sequence, self.hole_min_us, self.trim_to_labels)}
        if sequence_id not in clips:
            raise ValueError(f"{sequence_id}: no such clip of ONCE sequence {once_sequence} (clips: {sorted(clips)})")
        clip = clips[sequence_id]
        label_window: Optional[Dict[str, Any]] = None
        if self.trim_to_labels:
            if clip.run is None or not clip.run.reaches(self.min_labelled_seconds):
                labelled_s = clip.run.duration_us / 1e6 if clip.run is not None else 0.0
                raise ValueError(
                    f"{sequence_id}: labelled run is {labelled_s:.2f} s, shorter than {self.min_labelled_seconds} s; "
                    "clip not converted"
                )
            labelled_ts = [int(f["frame_id"]) * 1000 for f in all_frames[clip.start : clip.stop] if f.get("annos")]
            label_window = label_window_meta(
                clip.run,
                int(all_frames[0]["frame_id"]) * 1000,
                int(all_frames[-1]["frame_id"]) * 1000,
                # labels on every second frame; small holes (one / a few dropped frames) stay inside a clip
                max_label_gap_us=self.hole_min_us + clip.run.period_us
                if self.hole_min_us > 0
                else int(np.max(np.diff(labelled_ts), initial=0)),
                min_labelled_s=self.min_labelled_seconds,
                policy="split_at_holes",
                hole_min_us=self.hole_min_us,
                part=clip.part,
                **({"max_data_gap_us": self.hole_min_us} if self.hole_min_us > 0 else {}),
            )
        frames = all_frames[clip.start : clip.stop]
        self.logger.info(
            f"Frames {clip.start}..{clip.stop - 1} of {len(all_frames)} "
            f"({clip.run.instants if clip.run is not None else 0} labelled)"
        )
        frame_ids = [str(f["frame_id"]) for f in frames]
        frame_ts_us = np.array([int(f) * 1000 for f in frame_ids], dtype=np.uint64)
        assert len(frames) >= 2 and np.all(np.diff(frame_ts_us.astype(np.int64)) > 0), "Need >= 2 increasing frames"
        sweep_start_us = frame_ts_us - np.uint64(FRAME_ID_SWEEP_OFFSET_US[self.frame_id_phase])

        # --- Active sensors + calibration ------------------------------------------------
        camera_ids = self.get_active_camera_ids(list(CAMERA_MAP))
        lidar_ids = self.get_active_lidar_ids([LIDAR_ID])

        calib = seq_json["calib"]
        T_camera_rig: Dict[str, np.ndarray] = {}
        camera_offset_us: Dict[str, int] = {}
        for camera_id in camera_ids:
            T_camera_lidar = np.asarray(calib[CAMERA_MAP[camera_id]]["cam_to_velo"], dtype=np.float64)
            T_camera_rig[camera_id] = T_LIDAR_RIG @ T_camera_lidar
            if self.camera_timing == "lidar-phase":
                camera_offset_us[camera_id] = int(round(camera_trigger_offset_us(T_camera_lidar[:3, 2])))
            else:
                camera_offset_us[camera_id] = FRAME_ID_SWEEP_OFFSET_US[self.frame_id_phase]

        # --- Sequence time interval ------------------------------------------------------
        seq_start_us = int(min(sweep_start_us[0], frame_ts_us[0]))
        seq_end_us = int(max(sweep_start_us[-1] + np.uint64(SWEEP_DURATION_US), frame_ts_us[-1]))
        for offset in camera_offset_us.values():
            seq_start_us = min(seq_start_us, int(sweep_start_us[0]) + offset)
            seq_end_us = max(seq_end_us, int(sweep_start_us[-1]) + offset)
        sequence_timestamp_interval_us = HalfClosedInterval.from_start_end(seq_start_us, seq_end_us)

        # --- Poses (rig -> sequence world, cut to the interval, re-anchored to its start) ---------
        # the frames next to the clip (inside its part, never across a hole) bracket the interval ends
        lo, hi = max(clip.part_bounds[0], clip.start - 1), min(clip.part_bounds[1], clip.stop + 1)
        pose_frames = all_frames[lo:hi]
        T_world_lidar = np.stack([pose_to_matrix(f["pose"]) for f in pose_frames]).astype(np.float64)
        T_world_rig_once, pose_timestamps_us = restrict_pose_timeline(
            T_world_lidar @ se3_inverse(T_LIDAR_RIG),
            np.array([int(f["frame_id"]) * 1000 for f in pose_frames], dtype=np.uint64),
            seq_start_us,
            sequence_timestamp_interval_us.end,
        )
        T_world_world_global = T_world_rig_once[0].copy()
        T_rig_world = (se3_inverse(T_world_world_global) @ T_world_rig_once).astype(np.float32)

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
                "source_dataset": "once",
                "once_sequence": once_sequence,
                "once_split": split_name,
                "once_frame_ids": [frame_ids[0], frame_ids[-1]],
                **({"once_part": clip.part} if clip.part is not None else {}),
                **({"label_window": label_window} if label_window is not None else {}),
                "once_meta_info": seq_json.get("meta_info", {}),
                "world_global": "once:sequence_world",
                "frame_id_sweep_phase": self.frame_id_phase,
            },
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            component_instance_name="default",
            group_name=component_groups.poses_component_group,
            generic_meta_data={
                "calibration_type": "once:cam_to_velo",
                "egomotion_type": "once:frame_pose",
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
        if lidar_ids:
            self._decode_lidar(
                seq_dir=seq_dir,
                frame_ids=frame_ids,
                sweep_start_us=sweep_start_us,
                store_writer=store_writer,
                poses_writer=poses_writer,
                component_groups=component_groups,
                sequence_timestamp_interval_us=sequence_timestamp_interval_us,
            )

        self._decode_cameras(
            seq_dir=seq_dir,
            calib=calib,
            frame_ids=frame_ids,
            sweep_start_us=sweep_start_us,
            store_writer=store_writer,
            poses_writer=poses_writer,
            intrinsics_writer=intrinsics_writer,
            masks_writer=masks_writer,
            component_groups=component_groups,
            camera_ids=camera_ids,
            T_camera_rig=T_camera_rig,
            camera_offset_us=camera_offset_us,
            sequence_timestamp_interval_us=sequence_timestamp_interval_us,
        )

        self._decode_cuboids(
            frames=frames,
            sweep_start_us=sweep_start_us,
            store_writer=store_writer,
            component_groups=component_groups,
        )

        # --- Finalize --------------------------------------------------------------------
        ncore_4_paths = store_writer.finalize()
        if self.store_sequence_meta:
            write_sequence_meta(ncore_4_paths, self.output_dir / sequence_id, self.logger)

    # -------------------------------------------------------------------------
    # Lidar
    # -------------------------------------------------------------------------

    def _decode_lidar(
        self,
        seq_dir: UPath,
        frame_ids: List[str],
        sweep_start_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        component_groups: ComponentGroupAssignments,
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the raw sweeps with firing-order per-point timestamps."""
        poses_writer.store_static_pose(source_frame_id=LIDAR_ID, target_frame_id="rig", pose=T_LIDAR_RIG)
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            component_instance_name=LIDAR_ID,
            group_name=component_groups.lidar_component_groups.get(LIDAR_ID),
            generic_meta_data={
                "sensor_model": "40-beam spinning lidar (Hesai Pandar40P beam pattern, inferred)",
                "intensity_mapping": "once reflectivity -> index into intensity_lut / 254",
                "intensity_lut": INTENSITY_LUT.tolist(),
            },
        )

        last_frame_ts: Optional[Tuple[int, int]] = None
        for frame_id, start_us in tqdm.tqdm(
            zip(frame_ids, sweep_start_us.tolist()), total=len(frame_ids), desc="Process lidar"
        ):
            path = seq_dir / LIDAR_FOLDER / f"{frame_id}.bin"
            if not path.exists():
                self.logger.warning(f"Missing lidar sweep {path}")
                continue
            points = read_lidar_bin(path)
            point_ts_us = (int(start_us) + sweep_offsets_us(points[:, :3])).astype(np.uint64)

            direction, distance_m, keep = points_to_rays(points[:, :3].astype(np.float64), MIN_RANGE_M)
            point_ts_us = point_ts_us[keep]
            frame_ts = (int(point_ts_us.min()), int(point_ts_us.max()))

            if (
                last_frame_ts is not None and (frame_ts[0] <= last_frame_ts[0] or frame_ts[1] <= last_frame_ts[1])
            ) or not (frame_ts[0] in sequence_timestamp_interval_us and frame_ts[1] in sequence_timestamp_interval_us):
                self.logger.warning(f"Lidar frame {frame_id}: non-monotonic / out-of-range window {frame_ts}, skipped")
                continue
            last_frame_ts = frame_ts

            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=point_ts_us,
                model_element=None,
                distance_m=distance_m.reshape(1, -1),
                intensity=intensity_from_reflectivity(points[keep, 3]).reshape(1, -1),
                frame_timestamps_us=np.array(frame_ts, dtype=np.uint64),
                generic_data={},
                generic_meta_data={"once_frame_id": frame_id},
            )

    # -------------------------------------------------------------------------
    # Cameras
    # -------------------------------------------------------------------------

    def _decode_cameras(
        self,
        seq_dir: UPath,
        calib: Dict,
        frame_ids: List[str],
        sweep_start_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        poses_writer: PosesComponent.Writer,
        intrinsics_writer: IntrinsicsComponent.Writer,
        masks_writer: MasksComponent.Writer,
        component_groups: ComponentGroupAssignments,
        camera_ids: List[str],
        T_camera_rig: Dict[str, np.ndarray],
        camera_offset_us: Dict[str, int],
        sequence_timestamp_interval_us: HalfClosedInterval,
    ) -> None:
        """Store the raw (distorted) images with OpenCV pinhole intrinsics."""
        for camera_id in camera_ids:
            once_cam = CAMERA_MAP[camera_id]
            K = np.asarray(calib[once_cam]["cam_intrinsic"], dtype=np.float64)
            k1, k2, p1, p2, k3 = (float(v) for v in calib[once_cam]["distortion"])
            if abs(K[0, 1]) > 0:
                self.logger.info(f"{camera_id}: dropping intrinsic skew {K[0, 1]:.3f} px (not representable)")

            poses_writer.store_static_pose(
                source_frame_id=camera_id, target_frame_id="rig", pose=T_camera_rig[camera_id].astype(np.float32)
            )
            intrinsics_writer.store_camera_intrinsics(
                camera_id=camera_id,
                camera_model_parameters=OpenCVPinholeCameraModelParameters(
                    resolution=np.array(IMAGE_RESOLUTION, dtype=np.uint64),
                    shutter_type=ShutterType.GLOBAL,
                    external_distortion_parameters=None,
                    principal_point=np.array([K[0, 2], K[1, 2]], dtype=np.float32),
                    focal_length=np.array([K[0, 0], K[1, 1]], dtype=np.float32),
                    radial_coeffs=np.array([k1, k2, k3, 0.0, 0.0, 0.0], dtype=np.float32),
                    tangential_coeffs=np.array([p1, p2], dtype=np.float32),
                    thin_prism_coeffs=np.zeros(4, dtype=np.float32),
                ),
            )
            masks_writer.store_camera_masks(camera_id=camera_id, mask_images={})

            camera_writer = store_writer.register_component_writer(
                CameraSensorComponent.Writer,
                component_instance_name=camera_id,
                group_name=component_groups.camera_component_groups.get(camera_id),
                generic_meta_data={
                    "once_camera": once_cam,
                    "once_cam_intrinsic": K.tolist(),
                    "camera_timing": self.camera_timing,
                    "sweep_start_offset_us": camera_offset_us[camera_id],
                },
            )

            for frame_id, start_us in tqdm.tqdm(
                zip(frame_ids, sweep_start_us.tolist()), total=len(frame_ids), desc=f"Process {camera_id}"
            ):
                ts = int(start_us) + camera_offset_us[camera_id]
                path = seq_dir / once_cam / f"{frame_id}.jpg"
                if ts not in sequence_timestamp_interval_us or not path.exists():
                    continue
                with path.open("rb") as f:
                    image_binary = f.read()
                camera_writer.store_frame(
                    image_binary_data=image_binary,
                    image_format="jpeg",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={"once_frame_id": frame_id},
                )

    # -------------------------------------------------------------------------
    # Cuboids
    # -------------------------------------------------------------------------

    def _decode_cuboids(
        self,
        frames: List[Dict],
        sweep_start_us: np.ndarray,
        store_writer: SequenceComponentGroupsWriter,
        component_groups: ComponentGroupAssignments,
    ) -> None:
        """Store the per-frame lidar-frame boxes in the rig frame at the time the beam passed them."""
        observations: List[CuboidTrackObservation] = []
        unmapped: Dict[str, int] = {}
        for frame, start_us in zip(frames, sweep_start_us.tolist()):
            annos = frame.get("annos")
            if not annos:
                continue
            for i, (name, box) in enumerate(zip(annos["names"], annos["boxes_3d"])):
                class_id = ONCE_CATEGORY_MAP.get(name)
                if class_id is None:
                    unmapped[name] = unmapped.get(name, 0) + 1
                    continue
                ts = int(start_us) + int(round(azimuth_sweep_offset_us(np.asarray(box[:3], dtype=np.float64))))
                observations.append(
                    CuboidTrackObservation(
                        track_id=f"{frame['frame_id']}_{i}",
                        class_id=class_id,
                        timestamp_us=ts,
                        reference_frame_id="rig",
                        reference_frame_timestamp_us=ts,
                        bbox3=BBox3.from_array(once_box_to_rig_bbox3_array(box)),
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
            self.logger.info("No cuboid annotations found (test split)")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


@cli.command(name="once-v4")
@click.option(
    "sequence_ids",
    "--sequence-id",
    multiple=True,
    type=str,
    help="ONCE clip id(s) to convert, e.g. 000076_02 (a part of a sequence split at recording holes) or 000112 "
    "(an unsplit sequence, or all clips of a split one); multiple value option; all labeled if not specified",
)
@click.option(
    "--sequence-list",
    type=str,
    default=None,
    help="Text file with one sequence id per line (e.g. tools/data_converter/once/valid_scenes.txt)",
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
    "frame_id_phase",
    "--frame-id-phase",
    type=click.Choice(["start", "middle", "end"], case_sensitive=False),
    default="middle",
    show_default=True,
    help="Position of ONCE's frame_id (pose / file timestamp) inside the 100 ms lidar sweep",
)
@click.option(
    "camera_timing",
    "--camera-timing",
    type=click.Choice(["lidar-phase", "frame-id"], case_sensitive=False),
    default="lidar-phase",
    show_default=True,
    help="Camera exposure time: triggered as the lidar beam passes the optical axis, or at frame_id",
)
@click.option(
    "--split-at-holes-seconds",
    type=float,
    default=HOLE_MIN_US / 1e6,
    show_default=True,
    help="Split sequences at recording holes (frames without data in between) of at least this long into clips "
    "<sequence>_<part>; 0 disables splitting",
)
@click.option(
    "trim_to_labels",
    "--trim-to-labels/--no-trim-to-labels",
    default=True,
    show_default=True,
    help="Run each clip from its first to its last labelled frame (clips with shorter labelled runs than "
    "--min-labelled-seconds are not converted)",
)
@click.option(
    "--min-labelled-seconds",
    type=float,
    default=MIN_LABELLED_SECONDS,
    show_default=True,
    help="Minimum duration of a clip's labelled run with --trim-to-labels",
)
@click.pass_context
def once_v4(ctx, sequence_ids, **kwargs):
    """ONCE conversion (V4 format)"""

    config = OnceConverter4Config(
        **{**vars(ctx.obj), **kwargs}, sequence_ids=tuple(sequence_ids) if sequence_ids else None
    )

    OnceConverter4.convert(config)
