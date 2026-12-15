"""Supernova satellite frame protocol.

Byte-compatible with Supernova's ``interfaces/speaker_remote_interface.py`` and both satellite
clients (supernova_satellite_linux, supernova-satellite-m5atomecho). Every frame is a 4-byte
ASCII tag, a little-endian uint32 payload length, then the payload. Audio both ways is raw
int16 mono PCM at 16 kHz.

Satellite -> server: HELO WAKE OPEN MIC1 AUD0 INT0 BYE0 STOP
Server -> satellite: CALL TTS0 BEEP THNK RDY0 CLOS, and HUSH to speakers whose HELO lists the
``echo_cancelling`` feature
"""

from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass, field

FRAME_HDR = struct.Struct("<4sI")
SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # int16

# Upper bound on an inbound payload. The largest legitimate inbound frame is an AUD0 chunk
# (a few KB); anything far larger is a corrupt stream or a hostile peer.
MAX_INBOUND_PAYLOAD = 1 << 20

# Satellite -> server
HELO, WAKE, OPEN, MIC1, AUD0, INT0, BYE0, STOP = (
    b"HELO", b"WAKE", b"OPEN", b"MIC1", b"AUD0", b"INT0", b"BYE0", b"STOP")
# Server -> satellite
CALL, TTS0, BEEP, THNK, RDY0, CLOS = b"CALL", b"TTS0", b"BEEP", b"THNK", b"RDY0", b"CLOS"
# Stop playing now, dropping anything already received (someone talked over the reply). Sent only
# to speakers that report ``echo_cancelling``, so older firmware never sees it.
HUSH = b"HUSH"

# Supernova sends TTS0 in 8192-sample chunks.
TTS_CHUNK_BYTES = 8192 * SAMPLE_WIDTH


class ProtocolError(Exception):
    """The peer sent something that cannot be a valid frame."""


def pack_frame(tag: bytes, payload: bytes = b"") -> bytes:
    if len(tag) != 4:
        raise ValueError(f"frame tag must be 4 bytes, got {tag!r}")
    return FRAME_HDR.pack(tag, len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader,
                     max_payload: int = MAX_INBOUND_PAYLOAD) -> tuple[bytes, bytes]:
    """Read one frame. Raises ``asyncio.IncompleteReadError`` on a clean disconnect."""
    header = await reader.readexactly(FRAME_HDR.size)
    tag, length = FRAME_HDR.unpack(header)
    if length > max_payload:
        raise ProtocolError(f"{tag!r} payload of {length} bytes exceeds {max_payload}")
    payload = await reader.readexactly(length) if length else b""
    return tag, payload


@dataclass(frozen=True)
class Hello:
    endpoint_id: str
    name: str
    token: str = ""
    features: dict = field(default_factory=dict)


def parse_helo(payload: bytes) -> Hello:
    """HELO is JSON ``{"id", "name"}`` from current clients; older ones send a bare id string.
    An optional ``token`` key is accepted for setups that turn on a shared secret, and an optional
    ``features`` object says what the speaker's hardware can do, e.g. ``{"echo_cancelling": true}``."""
    text = payload.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        endpoint_id = str(data.get("id") or "unknown").strip() or "unknown"
        features = data.get("features")
        return Hello(endpoint_id, str(data.get("name") or endpoint_id), str(data.get("token") or ""),
                     dict(features) if isinstance(features, dict) else {})
    return Hello(text or "unknown", text or "unknown")


def chunk_pcm(pcm: bytes, chunk_bytes: int = TTS_CHUNK_BYTES):
    """Split PCM into TTS0-sized chunks on sample boundaries."""
    chunk_bytes -= chunk_bytes % SAMPLE_WIDTH
    for i in range(0, len(pcm), chunk_bytes):
        yield pcm[i:i + chunk_bytes]
