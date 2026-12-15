"""Phone lines through Asterisk: each configured line is an endpoint, just like a speaker.

Asterisk's REST interface (ARI) hands calls to this module. Dialling the agent's extension runs
``Stasis(<app>)`` in the dialplan; the call arrives here as a ``StasisStart`` event, and is joined in
a bridge to an ``externalMedia`` channel that streams its audio both ways over RTP on localhost, as
G.711 mu-law: what the phone line carries anyway, and the one format every Asterisk takes back (18
sends 16 kHz linear audio but drops it on the way in). It's converted to and from the server's 16 kHz
here, with a proper low-pass filter so speech recognition gets clean audio.

A line talks to the speaker server through the same frames a speaker sends over TCP, so turns,
barge-in, hang-ups, voice ID and announcements behave exactly as they do on the speakers:

    call answered (or our outbound call picked up)  -> WAKE (or OPEN with the announcement token)
    RTP from Asterisk                               -> AUD0, always (the phone has no mic button)
    TTS0 / HUSH                                     -> played out as RTP, paced / dropped
    RDY0, once everything queued has been played    -> MIC1
    CLOS                                            -> hang up, once the last words have played
    CALL (an announcement)                          -> ring the line; it plays when answered
    caller hangs up                                 -> BYE0
    the transfer digit (DTMF)                       -> BYE0, and the call goes back to the dialplan

There are no beeps (THNK and BEEP are ignored). Phones handle line echo themselves, so talking
over a reply interrupts it (the ``echo_cancelling`` feature), unless that's switched off.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import logging
import random
import struct
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from . import protocol as P

logger = logging.getLogger(__name__)

PT_ULAW = 0
WIRE_RATE = 8000
PACKET_MS = 20
PACKET_BYTES = P.SAMPLE_RATE * PACKET_MS // 1000 * P.SAMPLE_WIDTH  # 640 bytes of 16 kHz PCM per packet
OUTBOUND_ARG = "hermes-outbound"
CLOSE_TAIL_S = 0.4  # after the last words leave, before hanging up (jitter buffers, the line)
MAX_HANGUP_WAIT_S = 60.0
GAP_S = 0.1  # no audio from the call for this long counts as this much silence


@dataclass(frozen=True)
class Line:
    line_id: str  # the endpoint id: the chat id, the send_message target
    number: str  # the extension Asterisk knows it by (PJSIP/<number>), and its caller ID
    name: str


@dataclass
class PhoneSettings:
    enabled: bool = False
    ari_url: str = "http://127.0.0.1:8088"
    ari_user: str = "supernova"
    ari_password: str = ""
    app: str = "supernova"  # the name in the dialplan's Stasis(...)
    rtp_host: str = "127.0.0.1"  # where Asterisk sends the call audio: this machine, as Asterisk sees it
    greeting: str = "Hello."
    silence_s: float = 1.0  # people pause longer on the phone than at a speaker
    echo_cancelling: bool = True  # talking over a reply interrupts it
    # The agent's voice on the line. Piper's speech peaks at full scale, about 10 dB hotter than a
    # caller's; -9 dB brings it to an ordinary phone level, so the earpiece isn't loud and less of it
    # echoes back into the mouthpiece to set off a barge-in.
    speech_gain_db: float = -9.0
    lines: tuple = ()  # Line
    answer_unknown: bool = False  # answer numbers that aren't a line, as the first line
    ring_timeout_s: int = 30
    transfer_digit: str = "0"  # "" = off
    transfer_to: tuple = ("internal", "transfer", 1)  # dialplan context, extension, priority


def _truthy(value, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def settings_from_extra(extra: dict, secret=None) -> PhoneSettings:
    """``platforms.supernova_intercom.extra.phone``. ``secret(name)`` reads the profile's secrets
    (the ARI password belongs in .env as SUPERNOVA_PHONE_ARI_PASSWORD, not in config.yaml)."""
    cfg = extra.get("phone") if isinstance(extra, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {"enabled": cfg} if isinstance(cfg, bool) else {}
    secret = secret or (lambda name: "")
    defaults = PhoneSettings()
    enabled = _truthy(cfg.get("enabled", secret("SUPERNOVA_PHONE_ENABLED")), False)
    ari = cfg.get("ari") if isinstance(cfg.get("ari"), dict) else {}
    url = str(ari.get("url") or secret("SUPERNOVA_PHONE_ARI_URL") or defaults.ari_url).rstrip("/")
    if "://" not in url:
        url = "http://" + url
    lines = []
    raw = cfg.get("lines") or {}
    if isinstance(raw, dict):
        for line_id, spec in raw.items():
            spec = spec if isinstance(spec, dict) else {"number": spec}
            number = str(spec.get("number") or "").strip()
            if not number:
                logger.warning("Supernova phone: line %r has no number; skipped", line_id)
                continue
            lines.append(Line(str(line_id).strip(), number, str(spec.get("name") or line_id)))
    transfer = cfg.get("transfer_to") or defaults.transfer_to
    if isinstance(transfer, str):
        transfer = transfer.split(",")
    transfer = tuple(transfer) + defaults.transfer_to[len(transfer):]

    def _num(key, default, kind=float):
        try:
            return kind(cfg.get(key, default))
        except (TypeError, ValueError):
            return default

    return PhoneSettings(
        enabled=enabled,
        ari_url=url,
        ari_user=str(ari.get("user") or secret("SUPERNOVA_PHONE_ARI_USER") or defaults.ari_user),
        ari_password=str(secret("SUPERNOVA_PHONE_ARI_PASSWORD") or ari.get("password") or ""),
        app=str(cfg.get("app") or defaults.app),
        rtp_host=str(cfg.get("rtp_host") or defaults.rtp_host),
        greeting=str(cfg.get("greeting", defaults.greeting)),
        silence_s=_num("silence_s", defaults.silence_s),
        echo_cancelling=_truthy(cfg.get("echo_cancelling"), True),
        speech_gain_db=_num("speech_gain_db", defaults.speech_gain_db),
        lines=tuple(lines),
        answer_unknown=_truthy(cfg.get("answer_unknown"), False),
        ring_timeout_s=_num("ring_timeout_s", defaults.ring_timeout_s, int),
        transfer_digit=str(cfg.get("transfer_digit", defaults.transfer_digit) or ""),
        transfer_to=(str(transfer[0]), str(transfer[1]), int(transfer[2])),
    )


# ── RTP ──────────────────────────────────────────────────────────────────────────────────────────

def parse_rtp(packet: bytes) -> Optional[tuple[int, bytes]]:
    """(payload type, payload) of an RTP packet, or None if it isn't one."""
    if len(packet) < 12 or packet[0] >> 6 != 2:
        return None
    first = packet[0]
    offset = 12 + 4 * (first & 0x0F)
    if first & 0x10:  # header extension
        if len(packet) < offset + 4:
            return None
        offset += 4 + 4 * struct.unpack_from("!H", packet, offset + 2)[0]
    end = len(packet)
    if first & 0x20 and end > offset:  # padding
        end -= packet[-1]
    if end < offset:
        return None
    return packet[1] & 0x7F, packet[offset:end]


# ── G.711 mu-law (audioop is gone from Python 3.13) ──────────────────────────────────────────────

_ULAW_BIAS, _ULAW_CLIP = 0x84, 32635


def _ulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    exponent, mantissa = (u >> 4) & 0x07, u & 0x0F
    magnitude = (((mantissa << 3) + _ULAW_BIAS) << exponent) - _ULAW_BIAS
    return np.where(u & 0x80, -magnitude, magnitude).astype(np.int16)


_ULAW_DECODE = _ulaw_table()


def ulaw_decode(data: bytes) -> np.ndarray:
    return _ULAW_DECODE[np.frombuffer(data, np.uint8)]


def apply_gain(samples: np.ndarray, gain_db: float) -> np.ndarray:
    """int16 samples made louder or quieter by *gain_db* (clipped, never wrapped)."""
    if not gain_db:
        return samples
    scaled = samples.astype(np.float32) * (10 ** (gain_db / 20))
    return np.clip(np.round(scaled), -32768, 32767).astype(np.int16)


def ulaw_encode(samples: np.ndarray) -> bytes:
    s = samples.astype(np.int32)
    sign = np.where(s < 0, 0x80, 0)
    s = np.minimum(np.abs(s), _ULAW_CLIP) + _ULAW_BIAS
    exponent = np.clip(np.floor(np.log2(s)).astype(np.int32) - 7, 0, 7)
    mantissa = (s >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes()


# ── 8 kHz <-> 16 kHz ─────────────────────────────────────────────────────────────────────────────

def _lowpass(taps: int = 63, cutoff: float = 0.23) -> np.ndarray:
    """Windowed-sinc low-pass at ``cutoff`` x the 16 kHz rate (3.7 kHz): just under the phone band's edge."""
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(taps, 8.0)
    return (h / h.sum()).astype(np.float32)


_LOWPASS = _lowpass()


class Halfband:
    """Streaming 2x up- or down-sampler (8 kHz <-> 16 kHz) with the filter state kept between chunks."""

    def __init__(self, up: bool):
        self.up = up
        self._tail = np.zeros(len(_LOWPASS) - 1, np.float32)

    def _filter(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate((self._tail, x))
        self._tail = buf[-(len(_LOWPASS) - 1):]
        return np.convolve(buf, _LOWPASS, mode="valid")

    def process(self, samples: np.ndarray) -> np.ndarray:
        """int16 in, int16 out. Down-sampling expects an even number of samples per call."""
        x = samples.astype(np.float32)
        if self.up:
            stuffed = np.zeros(len(x) * 2, np.float32)
            stuffed[::2] = x * 2
            y = self._filter(stuffed)
        else:
            y = self._filter(x)[::2]
        return np.clip(np.round(y), -32768, 32767).astype(np.int16)


class _RtpOut:
    def __init__(self):
        self.seq = random.randrange(1 << 16)
        self.ts = random.randrange(1 << 32)
        self.ssrc = random.randrange(1 << 32)

    def packet(self, pt: int, payload: bytes) -> bytes:
        self.seq = (self.seq + 1) & 0xFFFF
        self.ts = (self.ts + len(payload)) & 0xFFFFFFFF  # one byte per 8 kHz sample
        return struct.pack("!BBHII", 0x80, pt & 0x7F, self.seq, self.ts, self.ssrc) + payload


class _RtpIn(asyncio.DatagramProtocol):
    def __init__(self, call: "Call"):
        self.call = call

    def datagram_received(self, data: bytes, addr) -> None:
        parsed = parse_rtp(data)
        if parsed is None:
            return
        pt, payload = parsed
        call = self.call
        if pt != PT_ULAW or not payload:
            return  # comfort noise, DTMF events and the like
        if call.remote is None:
            call.remote = addr
        call.inbox.append(call.upsample.process(ulaw_decode(payload)).tobytes())
        call.inbox_ready.set()


# ── calls and lines ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Call:
    channel_id: str
    line: "PhoneLine"
    outbound: bool = False
    token: str = ""  # announcement token (outbound calls)
    bridge_id: str = ""
    media_id: str = ""
    transport: Any = None
    remote: Any = None  # where Asterisk wants our RTP
    rtp: _RtpOut = field(default_factory=_RtpOut)
    upsample: Halfband = field(default_factory=lambda: Halfband(up=True))
    downsample: Halfband = field(default_factory=lambda: Halfband(up=False))
    inbox: collections.deque = field(default_factory=collections.deque)
    inbox_ready: asyncio.Event = field(default_factory=asyncio.Event)
    tasks: list = field(default_factory=list)
    ended: bool = False
    hanging_up: bool = False


class PhoneLine:
    """One line: the endpoint's link (what the server sends it) and its current call."""

    def __init__(self, gateway: "PhoneGateway", line: Line):
        self.gateway, self.line = gateway, line
        self.ep = None  # server.Endpoint while Asterisk is connected
        self.call: Optional[Call] = None
        self.dialing: str = ""  # channel id of an outbound call that hasn't been answered yet
        self.out = bytearray()  # speech waiting to be played
        self.want_mic = False  # RDY0 seen: send MIC1 once the speech has been played
        self.pending_tokens: collections.deque = collections.deque()  # announcements waiting to ring
        self.lock = asyncio.Lock()  # one inbound frame at a time, like a TCP connection

    @property
    def busy(self) -> bool:
        return self.call is not None or bool(self.dialing)

    # Link (server -> line)
    async def send(self, tag: bytes, payload: bytes) -> None:
        if tag == P.TTS0:
            if self.call is not None:
                self.out += payload
        elif tag == P.HUSH:
            self.out.clear()
        elif tag == P.RDY0:
            self.want_mic = True
        elif tag == P.CLOS:
            self.want_mic = False
            call = self.call
            if call is not None and not call.hanging_up:
                call.hanging_up = True
                self.gateway.spawn(self._hang_up_after_playback(call))
        elif tag == P.CALL:
            self.pending_tokens.append(payload.decode("utf-8", "replace"))
            self.gateway.spawn(self.gateway.ring_next(self))
        # THNK, BEEP: a phone has nothing to show and no beeps

    def close(self) -> None:
        pass

    async def frame(self, tag: bytes, payload: bytes = b"") -> None:
        """Line -> server."""
        ep = self.ep
        if ep is None:
            return
        async with self.lock:
            await self.gateway.server.receive(ep, tag, payload)

    async def _hang_up_after_playback(self, call: Call) -> None:
        deadline = time.monotonic() + MAX_HANGUP_WAIT_S
        while self.call is call and self.out and time.monotonic() < deadline:
            await asyncio.sleep(PACKET_MS / 1000)
        await asyncio.sleep(CLOSE_TAIL_S)
        if self.call is call:
            logger.info("phone line %s: hanging up", self.line.line_id)
            await self.gateway.end_call(call, hang_up=True)


class AriError(Exception):
    pass


class PhoneGateway:
    """Keeps a connection to Asterisk's ARI, registers the lines while it's up, and runs the calls."""

    def __init__(self, server, settings: PhoneSettings, session_factory=None):
        self.server, self.settings = server, settings
        self.lines = {line.line_id: PhoneLine(self, line) for line in settings.lines}
        self._by_number = {line.number: self.lines[line.line_id] for line in settings.lines}
        self._calls: dict[str, Call] = {}  # channel id -> call
        self._dialing: dict[str, tuple[PhoneLine, str]] = {}  # channel id -> (line, announcement token)
        self._session_factory = session_factory
        self._http = None
        self._task: Optional[asyncio.Task] = None
        self._tasks: set = set()
        self._releases: set = set()  # calls' Asterisk-side cleanup, which must finish even on shutdown
        self.connected = asyncio.Event()

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        import aiohttp

        login = f"{self.settings.ari_user}:{self.settings.ari_password}".encode()
        headers = {"Authorization": "Basic " + base64.b64encode(login).decode()}
        self._http = (self._session_factory or aiohttp.ClientSession)(headers=headers)
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(BaseException):
                await self._task
            self._task = None
        for call in list(self._calls.values()):
            with contextlib.suppress(Exception):
                await self.end_call(call, hang_up=True)
        if self._releases:
            await asyncio.wait(list(self._releases), timeout=5)
        await self._unregister_lines()
        for task in list(self._tasks):
            task.cancel()
        if self._http is not None:
            with contextlib.suppress(Exception):
                await self._http.close()
            self._http = None

    async def _run(self) -> None:
        import aiohttp

        ws_url = self.settings.ari_url.replace("http", "ws", 1) + "/ari/events"
        params = {"app": self.settings.app, "subscribeAll": "false"}
        delay, warned = 2.0, False
        while True:
            try:
                async with self._http.ws_connect(ws_url, params=params, heartbeat=30) as ws:
                    logger.info("Supernova phone: connected to Asterisk at %s (app %r)", self.settings.ari_url,
                                self.settings.app)
                    delay, warned = 2.0, False
                    await self._register_lines()
                    self.connected.set()
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                await self._on_event(msg.json())
                            except Exception:
                                logger.warning("Supernova phone: event failed", exc_info=True)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                logger.warning("Supernova phone: Asterisk connection closed; reconnecting")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not warned:
                    logger.warning("Supernova phone: can't reach Asterisk ARI at %s (%s); retrying",
                                   self.settings.ari_url, exc)
                    warned = True
            self.connected.clear()
            for call in list(self._calls.values()):
                await self.end_call(call, hang_up=False)
            await self._unregister_lines()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)

    async def _register_lines(self) -> None:
        for pl in self.lines.values():
            if pl.ep is None:
                hello = P.Hello(pl.line.line_id, pl.line.name,
                                features={"echo_cancelling": self.settings.echo_cancelling})
                pl.ep = await self.server.attach(hello, pl, f"asterisk:{pl.line.number}", kind="phone",
                                                 greeting=self.settings.greeting,
                                                 silence_s=self.settings.silence_s)

    async def _unregister_lines(self) -> None:
        for pl in self.lines.values():
            ep, pl.ep = pl.ep, None
            pl.dialing, pl.out, pl.want_mic = "", bytearray(), False
            if ep is not None:
                with contextlib.suppress(Exception):
                    await self.server.detach(ep)

    # ── ARI ──────────────────────────────────────────────────────────────────

    async def ari(self, method: str, path: str, **params) -> Any:
        params = {k: str(v) for k, v in params.items() if v is not None}
        async with self._http.request(method, f"{self.settings.ari_url}/ari{path}", params=params) as r:
            if r.status >= 400:
                raise AriError(f"{method} {path}: HTTP {r.status} {(await r.text())[:200]}")
            if r.content_type == "application/json":
                return await r.json()
            return None

    # ── events ───────────────────────────────────────────────────────────────

    async def _on_event(self, event: dict) -> None:
        etype = event.get("type")
        channel = event.get("channel") or {}
        channel_id = channel.get("id", "")
        if etype == "StasisStart":
            if str(channel.get("name", "")).startswith("UnicastRTP/"):
                return  # our own media channel
            dialed = self._dialing.pop(channel_id, None)
            if dialed is not None:
                line, token = dialed
                line.dialing = ""
                logger.info("phone line %s: answered", line.line.line_id)
                self.spawn(self._start_call(line, channel_id, outbound=True, token=token))
            else:
                await self._incoming(channel)
        elif etype in ("StasisEnd", "ChannelHangupRequest", "ChannelDestroyed"):
            call = self._calls.get(channel_id)
            if call is not None:
                if not call.hanging_up:
                    logger.info("phone line %s: the caller hung up", call.line.line.line_id)
                await self.end_call(call, hang_up=False)
            dialed = self._dialing.pop(channel_id, None) if etype == "ChannelDestroyed" else None
            if dialed is not None:
                line, token = dialed
                line.dialing = ""
                text = self._announcement_text(line, token)
                logger.warning("phone line %s: nobody answered (%s); the announcement wasn't delivered: %r",
                               line.line.line_id, event.get("cause_txt") or "no answer", text)
                self.spawn(self.ring_next(line))
        elif etype == "ChannelDtmfReceived":
            call = self._calls.get(channel_id)
            digit = str(event.get("digit") or "")
            if call is not None and digit and digit == self.settings.transfer_digit:
                await self._transfer(call)

    def _announcement_text(self, line: PhoneLine, token: str) -> str:
        ep = line.ep
        return ep._announce_slots.pop(token, token) if ep is not None else token

    async def _incoming(self, channel: dict) -> None:
        channel_id = channel.get("id", "")
        caller = (channel.get("caller") or {}).get("number", "") or ""
        if not caller and "/" in str(channel.get("name", "")):
            caller = str(channel["name"]).split("/", 1)[1].rsplit("-", 1)[0]
        line = self._by_number.get(str(caller))
        if line is None and self.settings.answer_unknown and self.lines:
            line = next(iter(self.lines.values()))
        if line is None:
            logger.warning("Supernova phone: call from %r, which isn't one of the lines; hanging up", caller)
            with contextlib.suppress(Exception):
                await self.ari("DELETE", f"/channels/{channel_id}")
            return
        if line.busy or line.ep is None:
            logger.info("phone line %s: busy; turning away a call", line.line.line_id)
            with contextlib.suppress(Exception):
                await self.ari("DELETE", f"/channels/{channel_id}", reason="busy")
            return
        logger.info("phone line %s: incoming call from %s", line.line.line_id, caller)
        await self._start_call(line, channel_id, outbound=False)

    async def ring_next(self, line: PhoneLine) -> None:
        """Ring the line for the next waiting announcement, if it's free."""
        if line.busy or line.ep is None or not line.pending_tokens or self._http is None:
            return
        token = line.pending_tokens.popleft()
        channel_id = f"hermes-{uuid.uuid4().hex}"
        line.dialing = channel_id
        self._dialing[channel_id] = (line, token)
        logger.info("phone line %s: ringing %s for an announcement", line.line.line_id, line.line.number)
        try:
            await self.ari("POST", "/channels", endpoint=f"PJSIP/{line.line.number}", app=self.settings.app,
                           appArgs=OUTBOUND_ARG, channelId=channel_id, timeout=self.settings.ring_timeout_s,
                           callerId=f"{line.ep.name if line.ep else 'Hermes'} <{line.line.number}>")
        except Exception as exc:
            self._dialing.pop(channel_id, None)
            line.dialing = ""
            logger.warning("phone line %s: couldn't place the call (%s); the announcement wasn't "
                           "delivered: %r", line.line.line_id, exc, self._announcement_text(line, token))
            self.spawn(self.ring_next(line))

    async def _start_call(self, line: PhoneLine, channel_id: str, *, outbound: bool, token: str = "") -> None:
        call = Call(channel_id, line, outbound=outbound, token=token)
        line.call, line.out, line.want_mic = call, bytearray(), False
        self._calls[channel_id] = call
        loop = asyncio.get_running_loop()
        try:
            call.transport, _ = await loop.create_datagram_endpoint(lambda: _RtpIn(call),
                                                                    local_addr=(self.settings.rtp_host, 0))
            port = call.transport.get_extra_info("sockname")[1]
            media = await self.ari("POST", "/channels/externalMedia", app=self.settings.app,
                                   external_host=f"{self.settings.rtp_host}:{port}", format="ulaw",
                                   encapsulation="rtp", transport="udp", connection_type="client",
                                   direction="both")
            call.media_id = media["id"]
            variables = media.get("channelvars") or {}
            if variables.get("UNICASTRTP_LOCAL_PORT"):
                call.remote = (variables.get("UNICASTRTP_LOCAL_ADDRESS") or self.settings.rtp_host,
                               int(variables["UNICASTRTP_LOCAL_PORT"]))
            bridge = await self.ari("POST", "/bridges", type="mixing")
            call.bridge_id = bridge["id"]
            await self.ari("POST", f"/bridges/{call.bridge_id}/addChannel",
                           channel=f"{channel_id},{call.media_id}")
            if not outbound:
                await self.ari("POST", f"/channels/{channel_id}/answer")
        except Exception:
            logger.warning("phone line %s: couldn't connect the call's audio", line.line.line_id, exc_info=True)
            await self.end_call(call, hang_up=True)
            return
        if call.ended:
            return
        call.tasks = [self.spawn(self._send_loop(call)), self.spawn(self._receive_loop(call))]
        await line.frame(P.OPEN if token else P.WAKE, token.encode())

    async def end_call(self, call: Call, *, hang_up: bool, then: Optional[tuple] = None) -> None:
        """Tear the call down; ``hang_up`` ends the caller's channel too, ``then`` sends it on to a
        dialplan (context, extension, priority) instead."""
        if call.ended:
            return
        call.ended = True
        line = call.line
        self._calls.pop(call.channel_id, None)
        if line.call is call:
            line.call, line.out, line.want_mic = None, bytearray(), False
        for task in call.tasks:
            if task is not asyncio.current_task():
                task.cancel()
        if call.transport is not None:
            call.transport.close()
        # Asterisk's side first, in its own task: a cancelled caller (shutdown, a dropped event
        # connection) must not leave the media channel and bridge behind in Asterisk.
        release = asyncio.get_running_loop().create_task(self._release(call, hang_up, then))
        self._releases.add(release)
        release.add_done_callback(self._releases.discard)
        if line.ep is not None and line.ep.session_active:
            await line.frame(P.BYE0)
        await asyncio.shield(release)
        self.spawn(self.ring_next(line))

    async def _release(self, call: Call, hang_up: bool, then: Optional[tuple]) -> None:
        if self._http is None:
            return
        line = call.line
        with contextlib.suppress(Exception):
            if call.bridge_id:
                await self.ari("DELETE", f"/bridges/{call.bridge_id}")
        with contextlib.suppress(Exception):
            if call.media_id:
                await self.ari("DELETE", f"/channels/{call.media_id}")
        if then is not None:
            context, extension, priority = then
            try:
                await self.ari("POST", f"/channels/{call.channel_id}/continue", context=context,
                               extension=extension, priority=priority)
            except Exception as exc:
                logger.warning("phone line %s: transfer failed (%s); hanging up", line.line.line_id, exc)
                hang_up = True
        if hang_up:
            with contextlib.suppress(Exception):
                await self.ari("DELETE", f"/channels/{call.channel_id}")

    async def _transfer(self, call: Call) -> None:
        logger.info("phone line %s: transfer digit; handing the call back to the dialplan",
                    call.line.line.line_id)
        await self.end_call(call, hang_up=False, then=self.settings.transfer_to)

    # ── audio ────────────────────────────────────────────────────────────────

    async def _receive_loop(self, call: Call) -> None:
        """The caller's audio to the server. A gap in the packets is silence: a phone with silence
        suppression, or Asterisk passing nothing on while the far end is quiet, must still end an
        utterance."""
        line = call.line
        while not call.ended:
            try:
                await asyncio.wait_for(call.inbox_ready.wait(), GAP_S)
            except asyncio.TimeoutError:
                await line.frame(P.AUD0, bytes(int(P.SAMPLE_RATE * GAP_S) * P.SAMPLE_WIDTH))
                continue
            call.inbox_ready.clear()
            if not call.inbox:
                continue
            pcm = b"".join(call.inbox)
            call.inbox.clear()
            await line.frame(P.AUD0, pcm)

    async def _send_loop(self, call: Call) -> None:
        """Play queued speech as 20 ms RTP packets, in real time; report MIC1 once it has all played."""
        line = call.line
        step = PACKET_MS / 1000
        next_at = time.monotonic()
        while not call.ended:
            now = time.monotonic()
            if next_at > now:
                await asyncio.sleep(next_at - now)
            elif now - next_at > 0.2:
                next_at = now  # fell behind (a stall): don't burst to catch up
            next_at += step
            if line.out:
                chunk = bytes(line.out[:PACKET_BYTES])
                del line.out[:PACKET_BYTES]
                chunk += b"\0" * (PACKET_BYTES - len(chunk))
                if call.remote is not None and call.transport is not None:
                    pcm = call.downsample.process(np.frombuffer(chunk, "<i2"))
                    wire = ulaw_encode(apply_gain(pcm, self.settings.speech_gain_db))
                    call.transport.sendto(call.rtp.packet(PT_ULAW, wire), call.remote)
            elif line.want_mic:
                line.want_mic = False
                await line.frame(P.MIC1)
