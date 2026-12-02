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

"""Data-free tests of the H10 top-LiDAR converter: MCAP reader, P128 packet decoder and axis convention, rig maths."""

from __future__ import annotations

import base64
import datetime
import json
import struct
import tempfile

import numpy as np
import pytest

from scipy.spatial.transform import Rotation
from upath import UPath

from tools.data_converter.h10_data import hesai_p128, rig
from tools.data_converter.h10_data.converter import _lidar_model
from tools.data_converter.h10_data.mcap_lidar import MAGIC, SsrLidarRecording


def _calibration(elevation=None, offset=None) -> hesai_p128.P128Calibration:
    elevation = np.linspace(14.0, -25.0, 128) if elevation is None else elevation
    offset = np.where(np.arange(128) % 2 == 0, 1.5, -1.5) if offset is None else offset
    header = {"data": {"beamAngles": base64.b64encode(np.r_[elevation, offset].astype("<f4").tobytes()).decode()}}
    return hesai_p128.P128Calibration.from_codec_header(header)


def _packet(azimuth_deg: float, when: datetime.datetime, distances_mm=(0, 0), reflectivity=(10, 20), seq=7) -> bytes:
    """One P128 protocol-1.4 packet: 128 lasers, 2 blocks, 4 mm distance unit, flags UDP sequence + IMU + safety"""
    flags = hesai_p128.FLAG_UDP_SEQUENCE | hesai_p128.FLAG_IMU | hesai_p128.FLAG_FUNCTIONAL_SAFETY
    out = bytes([0xEE, 0xFF, 1, 4, 0, 0, 128, 2, 1, 4, 2, flags])
    for b in range(2):
        out += struct.pack("<H", int(round(azimuth_deg * 100)))
        out += b"".join(struct.pack("<HB", distances_mm[b] // 4, reflectivity[b]) for _ in range(128))
    out += bytes(4) + bytes(17)  # body CRC, functional safety
    tail = bytes(9) + struct.pack("<H", 0) + bytes([0, 0x3C]) + struct.pack("<H", 600)
    tail += bytes([when.year - 1900, when.month, when.day, when.hour, when.minute, when.second])
    tail += struct.pack("<I", when.microsecond) + bytes(1)
    out += tail + struct.pack("<I", seq) + bytes(22) + bytes(4)  # UDP sequence, IMU, tail CRC
    assert len(out) == hesai_p128.packet_size(128, 2, flags) == 861
    return out


def test_days_from_civil_matches_datetime():
    dates = [
        datetime.date(1970, 1, 1),
        datetime.date(1970, 1, 29),
        datetime.date(2000, 2, 29),
        datetime.date(2026, 12, 2),
    ]
    expected = [(d - datetime.date(1970, 1, 1)).days for d in dates]
    got = hesai_p128.days_from_civil(
        np.array([d.year for d in dates]), np.array([d.month for d in dates]), np.array([d.day for d in dates])
    )
    assert got.tolist() == expected


def test_decode_packets_fields_and_time():
    when = datetime.datetime(1970, 1, 29, 3, 23, 11, 704173, tzinfo=datetime.timezone.utc)
    decoded = hesai_p128.decode_packets([_packet(15.01, when, (10_000, 20_000)), _packet(15.11, when, (8, 0), seq=8)])
    assert decoded.lasers == 128 and decoded.blocks == 2 and decoded.flags == 0x07
    np.testing.assert_allclose(decoded.azimuth_deg[:, 0], [15.01, 15.11])
    np.testing.assert_allclose(decoded.distance_m[0, :, 0], [10.0, 20.0])
    np.testing.assert_allclose(decoded.distance_m[1, :, 5], [0.008, 0.0])
    assert decoded.reflectivity[0, 1, 0] == 20
    assert decoded.timestamp_us.tolist() == [int(when.timestamp() * 1e6)] * 2
    assert decoded.udp_sequence is not None and decoded.udp_sequence.tolist() == [7, 8]
    assert decoded.return_mode.tolist() == [0x3C, 0x3C]
    assert decoded.motor_rpm.tolist() == [600, 600]


def test_decode_packets_rejects_other_layouts():
    when = datetime.datetime(1970, 1, 29, tzinfo=datetime.timezone.utc)
    good = _packet(0.0, when)
    with pytest.raises(ValueError, match="pre-header"):
        hesai_p128.decode_packets([b"\xee\xff\x01\x03" + good[4:]])
    with pytest.raises(ValueError, match="sizes"):
        hesai_p128.decode_packets([good, good[:-1]])


def test_spin_starts_at_azimuth_wrap():
    assert hesai_p128.spin_starts(np.array([359.7, 359.8, 359.9, 0.0, 0.1, 359.9, 0.05])) == [0, 3, 6]


def test_direction_convention():
    calibration = _calibration(offset=np.zeros(128))
    d = hesai_p128.directions(np.array([0.0, 90.0]), calibration)
    level = int(np.argmin(np.abs(calibration.elevation_deg)))
    elevation = np.deg2rad(calibration.elevation_deg[level])
    # packet azimuth 0 looks along -x, packet azimuth 90 along +y (FLU), as fitted on H10 clips
    np.testing.assert_allclose(d[0, level], [-np.cos(elevation), 0.0, np.sin(elevation)], atol=1e-7)
    np.testing.assert_allclose(d[1, level], [0.0, np.cos(elevation), np.sin(elevation)], atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(d, axis=-1), 1.0)


def test_calibration_rows_and_model():
    calibration = _calibration()
    rows = calibration.rows_by_elevation
    assert rows is not None and rows.tolist() == list(range(128))
    assert _calibration(elevation=np.r_[np.linspace(14, -25, 127), -25.0]).rows_by_elevation is None
    azimuth = (np.arange(7200) * 0.1 + 0.01) % 360.0
    model, info = _lidar_model(calibration, azimuth, 3600, 10.0)
    assert model is not None
    assert info["status"] == "ok" and abs(info["grid_offset_deg"] - 0.01) < 1e-9
    assert info["firing_deviation_from_grid_deg_max"] < 1e-9
    assert model.n_rows == 128 and model.n_columns == 3600 and model.spinning_direction == "cw"
    # the model's direction of (row, column) equals the decoder's ray direction
    column = 1234
    az = model.column_azimuths_rad[column] + model.row_azimuth_offsets_rad[rows[3]]
    el = model.row_elevations_rad[rows[3]]
    expected = hesai_p128.directions(np.array([column * 0.1 + 0.01]), calibration)[0, 3]
    np.testing.assert_allclose([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], expected, atol=1e-6)
    _, info = _lidar_model(calibration, azimuth + np.where(np.arange(7200) % 2 == 0, 0.0, 0.04), 3600, 10.0)
    assert info["firing_deviation_from_grid_deg_max"] > 0.03  # every other firing 0.04 deg off the grid
    no_model, info = _lidar_model(_calibration(elevation=np.r_[np.linspace(14, -25, 127), -25.0]), azimuth, 3600, 10.0)
    assert no_model is None and info["status"] != "ok"


def test_sensor_to_rig_composes_nominal_and_correction():
    sensor = {
        "name": "lidar:top:center",
        "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [0.0, 0.0, 90.0], "t": [1.0, 0.0, 2.0]},
        "correction_sensor_R_FLU": {"roll-pitch-yaw": [1.0, 0.0, 0.0]},
        "correction_rig_T": [0.0, 0.0, 0.5],
    }
    T = rig.sensor_to_rig(sensor)
    expected = Rotation.from_euler("xyz", [0, 0, 90], degrees=True) * Rotation.from_euler(
        "xyz", [1, 0, 0], degrees=True
    )
    np.testing.assert_allclose(T[:3, :3], expected.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [1.0, 0.0, 2.5])
    camera = dict(sensor, name="camera:front:wide:120fov", correction_sensor_R_FLU={"roll-pitch-yaw": [0, 0, 0]})
    T_camera = rig.sensor_to_rig(camera)
    # the camera's optical axis (+z) points along the nominal FLU x axis rotated by the yaw: +y of the rig
    np.testing.assert_allclose(T_camera[:3, :3] @ [0, 0, 1], [0, 1, 0], atol=1e-12)


def test_vehicle_box():
    body = {"boundingBoxPosition": [-1.2, 0.0, 0.0], "length": 5.0, "width": 2.0, "height": 1.5}
    centre, dims = rig.vehicle_box({"rig": {"vehicle": {"value": {"body": body}}}})
    np.testing.assert_allclose(centre, [1.3, 0.0, 0.75])
    np.testing.assert_allclose(dims, [5.0, 2.0, 1.5])


def _record(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<I", len(raw)) + raw


def test_mcap_reader_window_and_codec_header():
    header = {"codec": "lidar/hesai/p128", "data": {"serialNumber": "P128X"}}
    metadata = _s("dwCodecHeader") + _s(json.dumps(header))
    channel = struct.pack("<HH", 30001, 0) + _s("lidar:top:center") + _s("raw") + struct.pack("<I", len(metadata))
    content = MAGIC + _record(1, _s("ndas_ssr_mcap_v1") + _s("test")) + _record(4, channel + metadata)
    host_times = [100, 200, 300, 400, 5_000_000]
    for i, t in enumerate(host_times):
        packet = bytes([i]) * 5
        payload = struct.pack("<IQ", len(packet), t) + packet
        content += _record(5, struct.pack("<HIQQ", 30001, i, t * 1000, t * 1000) + payload)
    with tempfile.TemporaryDirectory() as tmp:
        path = UPath(tmp) / "lidar.mcap"
        path.write_bytes(content)
        recording = SsrLidarRecording(path)
        assert recording.topic == "lidar:top:center" and recording.codec == "lidar/hesai/p128"
        assert recording.profile == "ndas_ssr_mcap_v1"
        got = list(recording.packets(200, 400, max_disorder_us=1000))
        assert [t for t, _ in got] == [200, 300] and got[0][1] == bytes([1]) * 5
