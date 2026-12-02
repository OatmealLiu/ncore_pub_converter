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

"""Reader for the raw lidar recordings of H10 clips: NDAS SSR MCAP files (profile ``ndas_ssr_mcap_v1``).

Each file holds one channel with ``raw`` message encoding; its metadata ``dwCodecHeader`` is the DriveWorks codec
header (JSON: codec name, sensor configuration, and for the Hesai P128 the unit's beam-angle table). Every message is
one sensor UDP packet wrapped as ``[uint32 packet size][uint64 host timestamp, us][packet bytes]``. The files are
written as a stream: records are not chunked, and the summary section / footer may be missing, so the file is read
sequentially from the start."""

from __future__ import annotations

import json
import struct

from typing import Any, BinaryIO, Dict, Iterator, Optional, Tuple

from upath import UPath


MAGIC = b"\x89MCAP0\r\n"
OP_HEADER, OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK = 1, 3, 4, 5, 6
WRAPPER = struct.Struct("<IQ")  # packet size, host timestamp [us]


def _string(buf: bytes, offset: int) -> Tuple[str, int]:
    (n,) = struct.unpack_from("<I", buf, offset)
    return buf[offset + 4 : offset + 4 + n].decode("utf-8", "replace"), offset + 4 + n


class SsrLidarRecording:
    """One lidar MCAP recording: its channel topic and codec header, and its packets in a host-time window."""

    def __init__(self, path: UPath, read_buffer_bytes: int = 16 << 20) -> None:
        self.path = path
        self._read_buffer_bytes = read_buffer_bytes
        self.profile = ""
        self.topic: Optional[str] = None
        self.message_encoding: Optional[str] = None
        self.channel_metadata: Dict[str, str] = {}
        with self._open() as f:
            if f.read(8) != MAGIC:
                raise ValueError(f"{path}: not an MCAP file")
            for op, record in self._records(f):
                if op == OP_HEADER:
                    self.profile, _ = _string(record, 0)
                elif op == OP_CHANNEL:
                    self.topic, o = _string(record, 4)  # after the channel id and schema id (uint16 each)
                    self.message_encoding, o = _string(record, o)
                    (n,) = struct.unpack_from("<I", record, o)
                    o += 4
                    end = o + n
                    while o < end:
                        key, o = _string(record, o)
                        value, o = _string(record, o)
                        self.channel_metadata[key] = value
                    break
                elif op in (OP_MESSAGE, OP_CHUNK):
                    break
        if self.topic is None:
            raise ValueError(f"{path}: no channel record before the first message")
        if self.message_encoding != "raw":
            raise ValueError(f"{path}: unsupported message encoding {self.message_encoding!r}")

    def _open(self) -> BinaryIO:
        return self.path.open("rb", buffering=self._read_buffer_bytes)

    @staticmethod
    def _records(f: BinaryIO) -> Iterator[Tuple[int, bytes]]:
        while True:
            head = f.read(9)
            if len(head) < 9:
                return
            op = head[0]
            (n,) = struct.unpack_from("<Q", head, 1)
            record = f.read(n)
            if len(record) < n:
                return  # a recording cut while being written ends with a partial record
            yield op, record

    @property
    def codec_header(self) -> Dict[str, Any]:
        return json.loads(self.channel_metadata["dwCodecHeader"])

    @property
    def codec(self) -> str:
        return str(self.codec_header["codec"])

    def packets(self, start_us: int, stop_us: int, max_disorder_us: int = 2_000_000) -> Iterator[Tuple[int, bytes]]:
        """``(host timestamp [us], packet)`` of every message with ``start_us <= host time < stop_us``. Reading stops
        once a message is ``max_disorder_us`` past the window (messages are in host-time order up to jitter)."""
        with self._open() as f:
            f.seek(8)
            for op, record in self._records(f):
                if op == OP_CHUNK:
                    raise ValueError(f"{self.path}: chunked (compressed) MCAP records are not supported")
                if op != OP_MESSAGE:
                    continue
                payload = memoryview(record)[22:]  # channel id, sequence, log time, publish time
                size, host_us = WRAPPER.unpack_from(payload, 0)
                if size != len(payload) - WRAPPER.size:
                    raise ValueError(f"{self.path}: packet size {size} != payload {len(payload) - WRAPPER.size}")
                if host_us >= stop_us + max_disorder_us:
                    return
                if start_us <= host_us < stop_us:
                    yield host_us, bytes(payload[WRAPPER.size :])
