"""Binary WebSocket framing and control message definitions.

Fixed 12-byte little-endian header:
    uint8  msg_type       (B)
    uint32 turn_id        (I)
    uint32 chunk_id       (I)
    uint16 sample_rate_hz (H)
    uint8  flags          (B)
Followed by raw 16-bit signed little-endian mono PCM payload.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

HEADER_STRUCT = struct.Struct("<BIIHB")
HEADER_SIZE = HEADER_STRUCT.size  # 12 bytes


class BinaryMsgType(IntEnum):
    MIC_AUDIO = 1
    TTS_AUDIO = 2


class FrameFlags(IntEnum):
    NONE = 0
    END_OF_CHUNK = 1
    END_OF_TURN = 2


@dataclass(frozen=True, slots=True)
class BinaryAudioFrame:
    msg_type: int
    turn_id: int
    chunk_id: int
    sample_rate_hz: int
    flags: int
    pcm_bytes: bytes

    def pack(self) -> bytes:
        header = HEADER_STRUCT.pack(
            self.msg_type,
            self.turn_id,
            self.chunk_id,
            self.sample_rate_hz,
            self.flags,
        )
        return header + self.pcm_bytes

    @classmethod
    def unpack(cls, data: bytes) -> BinaryAudioFrame:
        if len(data) < HEADER_SIZE:
            raise ValueError(f"Frame too short: {len(data)} < {HEADER_SIZE}")
        msg_type, turn_id, chunk_id, sample_rate_hz, flags = HEADER_STRUCT.unpack_from(data, 0)
        return cls(
            msg_type=msg_type,
            turn_id=turn_id,
            chunk_id=chunk_id,
            sample_rate_hz=sample_rate_hz,
            flags=flags,
            pcm_bytes=data[HEADER_SIZE:],
        )
