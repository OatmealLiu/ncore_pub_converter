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

"""H10 (Hyperion 10) ClipGT clips to NCore V4 with the top LiDAR.

Each clip's camera-only NCore conversion is rewritten into a new folder: its poses, camera intrinsics, masks, cuboids
and every camera frame (the encoded JPEG bytes) are copied unchanged, and the Hesai P128 ``lidar_top_center`` is
added, decoded from the raw clip's recording with the extrinsics of the same release calibration the camera
extrinsics came from. A clip is rewritten as a whole because every component store of a sequence carries the same
sequence meta data, which now records the LiDAR."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import shutil

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.types import RowOffsetStructuredSpinningLidarModelParameters
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from tools.data_converter.converter_utils import converter_provenance, json_safe, write_sequence_meta
from tools.data_converter.h10_data import hesai_p128
from tools.data_converter.h10_data import rig as h10_rig
from tools.data_converter.h10_data.mcap_lidar import SsrLidarRecording


LIDAR_ID = "lidar_top_center"
LIDAR_RIG_NAME = "lidar:top:center"
LIDAR_CODEC = "lidar/hesai/p128"
CONVERTER_NAME = "h10_lidar_top_center"
CONVERTER_VERSION = "1.0.0"
# camera extrinsics of the source conversion must equal the release calibration's (float32 rounding of the source)
CAMERA_EXTRINSICS_TOLERANCE = 1e-4
LOGGER = logging.getLogger("h10_lidar")


@dataclasses.dataclass
class H10LidarConfig:
    ncore_root: str  # camera-only NCore conversion: <ncore_root>/clipgt-<clip id>/
    raw_root: str  # raw ClipGT clips: <raw_root>/<clip id>/
    output_dir: str  # new NCore root: <output_dir>/clipgt-<clip id>/
    clip_names: List[str]
    min_spin_packets: int = 360  # partial revolutions at the clip ends need at least this many firings (36 deg)
    ego_box_padding_m: Tuple[float, float, float] = (1.0, 0.2, 1.0)  # added to the body box length / width / height
    max_clock_offset_us: int = 20_000  # host receive time minus packet time: 99th percentile limit
    store_type: str = "itar"


def _md5(path: UPath) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lidar_model(
    calibration: hesai_p128.P128Calibration,
    packet_azimuth_deg: np.ndarray,
    columns: int,
    spin_hz: float,
) -> Tuple[Optional[RowOffsetStructuredSpinningLidarModelParameters], Dict[str, Any]]:
    """Structured model of the P128 (rows: beams by descending elevation; columns: the firings of one revolution on
    the nominal azimuth grid, shifted by the median offset of the measured firing azimuths from it) and how far the
    firings deviate from that grid; no model if two beams share an elevation"""
    rows = calibration.rows_by_elevation
    if rows is None:
        return None, {"status": "no model: beams share an elevation"}
    step = 360.0 / columns
    residual = packet_azimuth_deg - np.round(packet_azimuth_deg / step) * step
    offset = float(np.median(residual))
    info = {
        "status": "ok",
        "column_step_deg": step,
        "grid_offset_deg": offset,
        "firing_deviation_from_grid_deg_p99": float(np.percentile(np.abs(residual - offset), 99)),
        "firing_deviation_from_grid_deg_max": float(np.abs(residual - offset).max()),
    }
    order = np.argsort(rows)  # beam of each row
    column_azimuth_deg = hesai_p128.AZIMUTH_ZERO_DEG + hesai_p128.AZIMUTH_SIGN * (np.arange(columns) * step + offset)
    column_azimuth_rad = np.deg2rad((column_azimuth_deg + 180.0) % 360.0 - 180.0)
    column_azimuth_rad[column_azimuth_rad <= -np.pi] += 2 * np.pi
    model = RowOffsetStructuredSpinningLidarModelParameters(
        spinning_frequency_hz=float(spin_hz),
        spinning_direction="cw" if hesai_p128.AZIMUTH_SIGN < 0 else "ccw",
        n_rows=len(order),
        n_columns=columns,
        row_elevations_rad=np.deg2rad(calibration.elevation_deg[order]).astype(np.float32),
        column_azimuths_rad=column_azimuth_rad.astype(np.float32),
        row_azimuth_offsets_rad=np.deg2rad(hesai_p128.AZIMUTH_SIGN * calibration.azimuth_offset_deg[order]).astype(
            np.float32
        ),
    )
    return model, info


def _copy_component_generic(src, dst) -> None:
    data = {name: src.get_generic_data(name) for name in src.get_generic_data_names()}
    dst.set_generic_data(data, meta_data=dict(src.generic_meta_data))


def convert_clip(config: H10LidarConfig, clip_name: str) -> Dict[str, Any]:
    """Rewrite one clip with the LiDAR added; returns the clip's report"""
    clip_id = clip_name[len("clipgt-") :] if clip_name.startswith("clipgt-") else clip_name
    sequence_id = f"clipgt-{clip_id}"
    source_dir = UPath(config.ncore_root) / sequence_id
    raw_dir = UPath(config.raw_root) / clip_id
    output = UPath(config.output_dir) / sequence_id
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    # written into a staging folder (removed first if a killed run left one) and moved into place when complete
    staging = UPath(config.output_dir) / ".staging" / sequence_id
    if staging.exists():
        shutil.rmtree(str(staging))
    staging.mkdir(parents=True)

    # ---- source NCore clip (camera-only conversion)
    source_paths = sorted(source_dir.glob("*.itar"))
    if not source_paths:
        raise FileNotFoundError(f"no component stores in {source_dir}")
    source = SequenceComponentGroupsReader(source_paths)
    if source.sequence_id != sequence_id:
        raise ValueError(f"{source_dir}: sequence id {source.sequence_id} != {sequence_id}")
    interval: HalfClosedInterval = source.sequence_timestamp_interval_us
    source_meta = dict(source.generic_meta_data)
    if LIDAR_ID in source.open_component_readers(LidarSensorComponent.Reader):
        raise ValueError(f"{source_dir} already has {LIDAR_ID}")

    # ---- release calibration: the same rig as the source's camera extrinsics, checked camera by camera
    rig, calibration_source = h10_rig.release_rig(raw_dir)
    sensors = h10_rig.rig_sensors(rig)
    if source_meta.get("camera_intrinsics_source") not in (None, calibration_source):
        raise ValueError(
            f"release calibration {calibration_source} != source {source_meta['camera_intrinsics_source']}"
        )
    poses = source.open_component_readers(PosesComponent.Reader)["default"]
    cameras = source.open_component_readers(CameraSensorComponent.Reader)
    extrinsics_error = 0.0
    for camera_id in cameras:
        expected = h10_rig.sensor_to_rig(sensors[camera_id.replace("_", ":")])
        extrinsics_error = max(
            extrinsics_error, float(np.abs(poses.get_static_pose(camera_id, "rig") - expected).max())
        )
    if extrinsics_error > CAMERA_EXTRINSICS_TOLERANCE:
        raise ValueError(f"source camera extrinsics differ from the release calibration by {extrinsics_error:.2e}")
    lidar_sensor = sensors[LIDAR_RIG_NAME]
    T_lidar_rig = h10_rig.sensor_to_rig(lidar_sensor)

    # ---- raw P128 recording
    recording = SsrLidarRecording(raw_dir / "recordings" / h10_rig.sensor_parameters(lidar_sensor)["file"])
    if recording.topic != LIDAR_RIG_NAME or recording.codec != LIDAR_CODEC:
        raise ValueError(f"{recording.path}: topic {recording.topic} / codec {recording.codec}, expected {LIDAR_CODEC}")
    codec_header = recording.codec_header
    calibration = hesai_p128.P128Calibration.from_codec_header(codec_header)
    lidar_config = codec_header["data"]["lidar"]["config"]
    margin_us = 300_000  # read past both ends so the revolutions that cross them are found whole
    host_us, packets = [], []
    for t, p in recording.packets(interval.start - margin_us, interval.stop + margin_us):
        host_us.append(t)
        packets.append(p)
    if not packets:
        raise ValueError(f"{recording.path}: no packets in the clip window")
    decoded = hesai_p128.decode_packets(packets)
    del packets
    host_us_arr = np.asarray(host_us, dtype=np.int64)
    lag_us = host_us_arr - decoded.timestamp_us
    if not (0 <= np.median(lag_us) and np.percentile(np.abs(lag_us), 99) <= config.max_clock_offset_us):
        raise ValueError(
            f"P128 packet clock does not match the recording clock: host - packet median {np.median(lag_us):.0f} us, "
            f"p99 |.| {np.percentile(np.abs(lag_us), 99):.0f} us"
        )
    if np.any(np.diff(decoded.timestamp_us) < 0):
        raise ValueError("P128 packet timestamps go backwards")
    if decoded.blocks != 2 or decoded.lasers != 128:
        raise ValueError(f"expected 128 lasers in 2 blocks (dual return), got {decoded.lasers} / {decoded.blocks}")
    return_modes = Counter(int(m) for m in decoded.return_mode)
    motor_rpm = Counter(int(m) for m in decoded.motor_rpm)

    columns = int(round(360.0 / float(lidar_config["horizontalResolution"])))
    spin_hz = float(lidar_config["spinFrequency"])
    in_window = (decoded.timestamp_us >= interval.start) & (decoded.timestamp_us < interval.stop)
    model, model_info = _lidar_model(calibration, decoded.azimuth_deg[in_window, 0], columns, spin_hz)
    rows = calibration.rows_by_elevation

    # ego-vehicle body box (padded), in the rig frame
    box_centre, box_dims = h10_rig.vehicle_box(rig)
    half = (box_dims + np.asarray(config.ego_box_padding_m)) / 2

    # ---- new sequence: source meta data plus the LiDAR
    meta = dict(source_meta)
    other_lidars = sorted(n for n in sensors if n.startswith("lidar:") and n != LIDAR_RIG_NAME)
    meta.update(
        scope="h10_all_cameras_lidar_top_center",
        omitted_sensor_types=["radar"],
        omitted_lidars=other_lidars,
        converter=converter_provenance(config, converter_name=CONVERTER_NAME, version=CONVERTER_VERSION),
        source_ncore_conversion={
            "path": str(source_dir),
            "sequence_meta_md5": _md5(source_dir / f"{sequence_id}.json"),
            "copied_unchanged": ["poses", "camera intrinsics", "camera masks", "cuboids", "camera frames"],
        },
        lidar_source={
            "lidar_id": LIDAR_ID,
            "rig_sensor": LIDAR_RIG_NAME,
            "recording": str(recording.path.relative_to(raw_dir)),
            "codec": LIDAR_CODEC,
            "serial_number": codec_header["data"].get("serialNumber"),
            "firmware": str(codec_header["data"].get("fwVersionString", "")).strip(),
            "extrinsics_source": calibration_source,
        },
    )
    writer = SequenceComponentGroupsWriter(
        staging,
        sequence_id,
        sequence_id,
        interval,
        meta,
        store_type=config.store_type,  # type: ignore[arg-type]
    )

    # poses (unchanged) + the LiDAR's static extrinsics
    pose_writer = writer.register_component_writer(
        PosesComponent.Writer, "default", "default", generic_meta_data=dict(poses.generic_meta_data)
    )
    for (src, dst), (trajectory, timestamps) in poses.get_dynamic_poses():
        pose_writer.store_dynamic_pose(src, dst, trajectory, timestamps)
    for (src, dst), pose in poses.get_static_poses():
        pose_writer.store_static_pose(src, dst, pose)
    pose_writer.store_static_pose(LIDAR_ID, "rig", T_lidar_rig)

    # intrinsics, masks, cuboids (unchanged) + the LiDAR's structured model
    intrinsics = source.open_component_readers(IntrinsicsComponent.Reader)["default"]
    intrinsics_writer = writer.register_component_writer(
        IntrinsicsComponent.Writer, "default", "default", generic_meta_data=dict(intrinsics.generic_meta_data)
    )
    for camera_id in cameras:
        intrinsics_writer.store_camera_intrinsics(camera_id, intrinsics.get_camera_model_parameters(camera_id))
    if model is not None:
        intrinsics_writer.store_lidar_intrinsics(LIDAR_ID, model)
    masks = source.open_component_readers(MasksComponent.Reader)["default"]
    masks_writer = writer.register_component_writer(
        MasksComponent.Writer, "default", "default", generic_meta_data=dict(masks.generic_meta_data)
    )
    for camera_id in cameras:
        masks_writer.store_camera_masks(camera_id, dict(masks.get_camera_mask_images(camera_id)))
    cuboids = source.open_component_readers(CuboidsComponent.Reader)["default"]
    cuboids_writer = writer.register_component_writer(CuboidsComponent.Writer, "default", "default")
    _copy_component_generic(cuboids, cuboids_writer)
    observations = list(cuboids.get_observations())
    cuboids_writer.store_observations(observations)

    # camera frames (encoded bytes unchanged)
    camera_frames = {}
    for camera_id, camera in cameras.items():
        camera_writer = writer.register_component_writer(CameraSensorComponent.Writer, camera_id, camera_id)
        _copy_component_generic(camera, camera_writer)
        for timestamp in camera.frames_timestamps_us[:, 1].tolist():  # frame ids: end-of-frame times
            image = camera.get_frame_data(timestamp)
            camera_writer.store_frame(
                image.get_encoded_image_data(),
                image.get_encoded_image_format(),
                camera.get_frame_timestamps_us(timestamp),
                generic_data={
                    n: camera.get_frame_generic_data(timestamp, n)
                    for n in camera.get_frame_generic_data_names(timestamp)
                },
                generic_meta_data=dict(camera.get_frame_generic_meta_data(timestamp)),
            )
        camera_frames[camera_id] = int(camera.frames_count)

    # ---- LiDAR: one frame per revolution
    lidar_writer = writer.register_component_writer(LidarSensorComponent.Writer, LIDAR_ID, LIDAR_ID)
    starts = hesai_p128.spin_starts(decoded.azimuth_deg[:, 0])
    bounds = list(zip(starts, starts[1:] + [len(decoded.timestamp_us)]))
    stats: Counter = Counter()
    first_ray, frame_rays = [], []
    for spin, (a, b) in enumerate(bounds):
        keep = np.flatnonzero(in_window[a:b]) + a
        if len(keep) == 0:
            continue
        partial = len(keep) < b - a or a == 0 or b == len(decoded.timestamp_us)
        if len(keep) < config.min_spin_packets:
            stats["spins_dropped_short"] += 1
            continue
        azimuth = decoded.azimuth_deg[keep, 0]
        distance = decoded.distance_m[keep].transpose(1, 0, 2).reshape(2, -1).astype(np.float32)  # [R, P * L]
        reflectivity = decoded.reflectivity[keep].transpose(1, 0, 2).reshape(2, -1)
        direction = hesai_p128.directions(azimuth, calibration).reshape(-1, 3)
        timestamp = np.repeat(decoded.timestamp_us[keep], decoded.lasers).astype(np.uint64)
        distance[distance <= 0] = np.nan
        # the second block repeats the first when the first return is also the strongest one
        duplicate = (distance[1] == distance[0]) & (reflectivity[1] == reflectivity[0])
        stats["returns_duplicate"] += int(duplicate.sum())
        distance[1, duplicate] = np.nan
        both = np.isfinite(distance[0]) & np.isfinite(distance[1])
        stats["both_returns"] += int(both.sum())
        stats["second_farther"] += int((distance[1, both] > distance[0, both]).sum())
        # returns on the ego vehicle (rig-frame point inside the padded body box)
        for r in range(2):
            valid = np.isfinite(distance[r])
            xyz_rig = (direction[valid] * distance[r, valid, None]) @ T_lidar_rig[:3, :3].T + T_lidar_rig[:3, 3]
            ego = np.all(np.abs(xyz_rig - box_centre) <= half, axis=1)
            stats["returns_ego_vehicle"] += int(ego.sum())
            distance[r, np.flatnonzero(valid)[ego]] = np.nan
        # a ray is kept when its first return is valid (a second return alone, behind an ego-vehicle first return, is not)
        ray_valid = np.isfinite(distance[0])
        stats["rays_no_return"] += int((~np.isfinite(distance).any(axis=0)).sum())
        stats["rays_dropped_first_return_on_ego_vehicle"] += int((~ray_valid & np.isfinite(distance[1])).sum())
        if not ray_valid.any():
            stats["spins_dropped_empty"] += 1
            continue
        intensity = np.where(np.isfinite(distance), reflectivity / np.float32(255.0), np.nan).astype(np.float32)
        model_element = None
        if model is not None and rows is not None:
            # firings step by one column within a revolution, but the sub-column phase of the azimuths changes from
            # one revolution to the next: map each revolution with its own phase (the most common remainder)
            centi_deg = np.round(azimuth * 100).astype(np.int64)
            step = int(round(36000 / columns))
            phase = int(np.bincount(centi_deg % step, minlength=step).argmax())
            column = ((centi_deg - phase + step // 2) // step) % columns
            stats["firings_sharing_a_column"] += int(len(column) - len(np.unique(column)))
            model_element = np.stack([np.tile(rows, len(keep)), np.repeat(column, decoded.lasers)], axis=1).astype(
                np.uint16
            )[ray_valid]
        frame_timestamps = np.array([timestamp[ray_valid].min(), timestamp[ray_valid].max()], dtype=np.uint64)
        lidar_writer.store_frame(
            direction=direction[ray_valid].astype(np.float32),
            timestamp_us=timestamp[ray_valid],
            model_element=model_element,
            distance_m=distance[:, ray_valid],
            intensity=intensity[:, ray_valid],
            frame_timestamps_us=frame_timestamps,
            generic_data={},
            generic_meta_data={
                "revolution_index": spin,
                "firings": int(len(keep)),
                "partial_revolution": bool(partial),
                "first_udp_sequence": None if decoded.udp_sequence is None else int(decoded.udp_sequence[keep[0]]),
            },
        )
        stats["spins_kept"] += 1
        stats["spins_partial"] += int(partial)
        stats["rays"] += int(ray_valid.sum())
        stats["returns"] += int(np.isfinite(distance[:, ray_valid]).sum())
        first_ray.append(int(frame_timestamps[0]))
        frame_rays.append(int(ray_valid.sum()))
    if stats["spins_kept"] == 0:
        raise ValueError("no LiDAR revolution in the clip window")
    lag_in_window = lag_us[in_window]
    lidar_meta = {
        "sensor": "Hesai Pandar128E3X (P128)",
        "codec": LIDAR_CODEC,
        "serial_number": codec_header["data"].get("serialNumber"),
        "firmware": str(codec_header["data"].get("fwVersionString", "")).strip(),
        "frame": "one revolution per frame, starting at the sensor's 0 deg azimuth; the first and last can be partial",
        "return_semantics": "return 0 = first return (block 1); return 1 = strongest return (block 2) where it "
        "differs from the first, else NaN; Hesai dual-return mode 'first + strongest' (packet return mode "
        f"{sorted(return_modes)}); rays are kept when their first return is valid",
        "per_point_time": "measured: the firing's packet timestamp (P128 tail, same clock as the recording); the "
        "per-beam firing-time offsets within a firing (< 28 us) are not applied",
        "direction": "DriveWorks lidar frame (FLU): azimuth = 180 deg - (packet azimuth + beam azimuth offset), "
        "elevation = beam elevation, beam angles from the recording's codec header (beamAngles)",
        "ego_vehicle_filter": {
            "box_centre_rig_m": box_centre.tolist(),
            "box_dims_m": box_dims.tolist(),
            "padding_m": list(config.ego_box_padding_m),
        },
        "intensity": "reflectivity / 255",
        "structured_model": model_info,
        "motor_rpm": dict(motor_rpm),
        "host_minus_packet_time_us": {
            "median": float(np.median(lag_in_window)),
            "p99": float(np.percentile(lag_in_window, 99)),
        },
    }
    lidar_writer.set_generic_data({}, meta_data=json_safe(lidar_meta))

    paths = writer.finalize()
    write_sequence_meta(paths, staging, LOGGER)
    report = {
        "sequence_id": sequence_id,
        "interval_us": [interval.start, interval.stop],
        "camera_frames": camera_frames,
        "cuboid_observations": len(observations),
        "camera_extrinsics_max_abs_diff_to_release": extrinsics_error,
        "lidar": {
            **{k: int(v) for k, v in stats.items()},
            "packets_in_window": int(in_window.sum()),
            "frame_period_ms_median": float(np.median(np.diff(first_ray)) / 1e3) if len(first_ray) > 1 else None,
            "rays_per_frame_median": int(np.median(frame_rays)),
            **lidar_meta,
        },
        "T_lidar_rig": T_lidar_rig.tolist(),
        "component_stores": [str(p.name) for p in paths],
    }
    (staging / "conversion_report.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")
    source_report = source_dir / "conversion_report.json"
    if source_report.exists():
        (staging / "source_conversion_report.json").write_text(source_report.read_text())
    staging.rename(output)
    return report


def read_clip_names(path: Optional[str], names: Sequence[str]) -> List[str]:
    out = list(names)
    if path:
        out += [
            line.strip() for line in UPath(path).read_text().splitlines() if line.strip() and not line.startswith("#")
        ]
    if not out:
        raise click.UsageError("no clips: pass --clip-list and/or --clip")
    return list(dict.fromkeys(out))


@click.command()
@click.option("--ncore-root", required=True, help="Camera-only NCore conversion (holds clipgt-<clip id>/)")
@click.option("--raw-root", required=True, help="Raw ClipGT clips (holds <clip id>/)")
@click.option("--output-dir", required=True, help="New NCore root (clipgt-<clip id>/ must not exist yet)")
@click.option("--clip-list", default=None, help="Text file with one clip name (clipgt-<id> or <id>) per line")
@click.option("--clip", "clips", multiple=True, help="Clip name (repeatable)")
@click.option("--min-spin-packets", default=360, show_default=True, type=int, help="Shortest partial revolution kept")
@click.option(
    "--ego-box-padding-m",
    nargs=3,
    type=float,
    default=(1.0, 0.2, 1.0),
    show_default=True,
    help="Padding added to the ego body box (length, width, height) for the ego-return filter",
)
@click.option("--store-type", type=click.Choice(["itar", "directory"]), default="itar", show_default=True)
@click.option("--log-level", default="INFO", show_default=True)
def main(
    ncore_root, raw_root, output_dir, clip_list, clips, min_spin_packets, ego_box_padding_m, store_type, log_level
):
    """Rewrite H10 camera-only NCore clips with the top LiDAR (Hesai P128) added."""
    logging.basicConfig(level=log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = H10LidarConfig(
        ncore_root=ncore_root,
        raw_root=raw_root,
        output_dir=output_dir,
        clip_names=read_clip_names(clip_list, clips),
        min_spin_packets=min_spin_packets,
        ego_box_padding_m=tuple(ego_box_padding_m),
        store_type=store_type,
    )
    failed = []
    for name in config.clip_names:
        try:
            report = convert_clip(config, name)
            lidar = report["lidar"]
            LOGGER.info(
                f"{name}: {lidar['spins_kept']} LiDAR frames ({lidar.get('spins_partial', 0)} partial), "
                f"{lidar['rays']} rays, {lidar['returns']} returns; cameras {report['camera_frames']}"
            )
        except Exception:  # noqa: BLE001 -- report every clip, fail at the end
            LOGGER.exception(f"{name}: failed")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} clip(s) failed: {failed}")
