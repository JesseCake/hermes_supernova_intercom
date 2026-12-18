"""The intercom server: endpoint registry, turn-taking and frame I/O, and the speakers' TCP port.

Endpoints are speakers (TCP, below) and phone lines (``phone.py``), which feed the same frames
through ``attach``/``receive``: everything here treats them alike.

This module knows nothing about Hermes. It owns the protocol state machine that Supernova's
``SpeakerRemoteInterface`` implemented, and calls out to an ``IntercomHooks`` object for the
parts that belong to the agent: speech synthesis, transcription, dispatching a turn and
cancelling one. ``adapter.py`` provides the Hermes implementation; tests provide fakes.

Per-endpoint lifecycle (unchanged from Supernova, so existing speakers work as they are):

    HELO            -> registered, idle
    WAKE            -> new session: greeting (or announcement, or a voice enrolment), then RDY0
    MIC1            -> mic open: audio gate opens, idle timer armed
    AUD0 + silence  -> THNK, transcribe, dispatch the turn
    turn finished   -> RDY0 (or CLOS if the agent ended the conversation)
    INT0            -> drop queued speech, cancel the turn (a button, or the speaker's own detection)
    AUD0 over reply -> echo-cancelling speakers only: someone talking over the reply is a barge-in;
                       HUSH, cancel the turn, and their words start the next one
    BYE0            -> drop queued speech, cancel the turn, CLOS
    idle timeout    -> CLOS
    TCP disconnect  -> unregistered

All outbound frames for an endpoint go through one ordered queue drained by a writer task.
Producers never wait on the socket, so a slow speaker (the Atom Echo reads at playback speed)
can't stall the agent, and a barge-in can discard speech that hasn't been sent yet.

Voice ID (optional ``voice`` object, see ``voiceid.VoiceService``): each utterance is identified
while it is transcribed, and ``Endpoint.person`` says who spoke (sticky within a conversation). A
wake that claims a pending ``hermes intercom enroll`` request becomes an enrolment session instead:
the speaker asks the person to talk, collects their audio (nothing goes to the agent), saves their
voiceprints and closes.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import ipaddress
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol

import numpy as np

from . import protocol as P
from .audio import pcm_to_float
from .endpointing import BargeDetector, Endpointer

logger = logging.getLogger(__name__)

ANNOUNCE_PREFIX = "hermes-announce:"
_HALLUCINATION = re.compile(r"[\s.…!?,-]*")


@dataclass
class ServerSettings:
    host: str = "0.0.0.0"
    port: int = 10400
    greeting: str = "I'm here"
    vad_threshold: float = 0.5
    silence_s: float = 0.7
    max_utterance_s: float = 30.0
    idle_timeout_s: float = 30.0
    close_phrase: str = "finish conversation"
    slow_notice_s: float = 6.0  # speak slow_notice if the reply hasn't started by then (0 = off)
    slow_notice: str = "Just a moment."
    keepalive_s: float = 40.0  # then repeat keepalive_notice this often (the Pi client gives up after 60 s)
    keepalive_notice: str = "Still working on it."
    allowed_networks: tuple = ()  # ip_network objects; empty = allow any source address
    shared_token: str = ""  # when set, HELO must carry {"token": ...}
    vad_engine: str = "silero"
    vad_model_path: str = ""
    # Talking over a reply interrupts it, on speakers whose HELO reports echo cancellation. True for
    # all of those, False for none, or a tuple of speaker ids. Others still interrupt with INT0.
    voice_barge_in: Any = True
    barge_threshold: float = 0.8  # VAD probability every 100 ms frame must reach
    barge_min_s: float = 0.3  # of unbroken speech before the reply stops


class IntercomHooks(Protocol):
    async def synthesize(self, text: str) -> bytes: ...
    async def transcribe(self, audio: np.ndarray) -> str: ...
    async def on_utterance(self, ep: "Endpoint", text: str, turn_token: str) -> None: ...
    async def on_interrupt(self, ep: "Endpoint") -> None: ...
    async def on_registry_change(self, ep: "Endpoint", online: bool) -> None: ...


@dataclass
class _Enrolment:
    request: Any            # enrol.EnrolRequest
    utterances: list = field(default_factory=list)
    speech_s: float = 0.0
    finished: bool = False


@dataclass
class _Out:
    tag: bytes
    payload: bytes = b""
    audio: bool = False


class Link(Protocol):
    """Where an endpoint's outbound frames go: a speaker's TCP connection, or a phone call."""
    async def send(self, tag: bytes, payload: bytes) -> None: ...
    def close(self) -> None: ...


class TcpLink:
    """A speaker's TCP connection."""

    def __init__(self, writer: asyncio.StreamWriter):
        self.writer = writer

    async def send(self, tag: bytes, payload: bytes) -> None:
        self.writer.write(P.pack_frame(tag, payload))
        await self.writer.drain()

    def close(self) -> None:
        self.writer.close()


@dataclass
class Endpoint:
    endpoint_id: str
    name: str
    addr: Any
    link: Link
    endpointer: Endpointer
    kind: str = "speaker"  # or "phone": a line through Asterisk (phone.py)
    greeting: Optional[str] = None  # instead of ServerSettings.greeting
    features: dict = field(default_factory=dict)  # from HELO, e.g. {"echo_cancelling": True}
    barge: Optional[BargeDetector] = None  # set when talking over a reply can interrupt it
    barged: bool = False  # the words that cut in are being recorded as the next utterance
    cut_in: bool = False  # the next message interrupted a reply (tagged for the agent)
    session_seq: int = 0
    thread_id: str = ""  # identifies the current wake-to-CLOS conversation; unique across restarts
    session_active: bool = False
    listening: bool = False  # audio gate: open between MIC1 and the end of an utterance
    turn_token: Optional[str] = None
    turn_audio: bool = False  # any speech was queued for the current turn
    playing: bool = False  # the speaker may still be playing speech: barge-in is armed
    playing_greeting: bool = False  # ...and it's the greeting (or announcement), not a reply
    had_turn: bool = False  # this conversation has had a turn (later speech outside one is a reply)
    turn_count: int = 0  # turns this conversation has started (the first carries its context tag)
    play_until: float = 0.0  # monotonic time the speaker should finish playing what it was sent
    turn_cues: set = field(default_factory=set)  # tool cues already said this turn
    last_filler_at: float = 0.0  # monotonic time of the last cue/notice, so they don't pile up
    turn_interrupted: bool = False  # barge-in during the current turn: drop the rest of its speech
    turn_texts: list = field(default_factory=list)  # reply text seen without audio (fallback)
    end_requested: bool = False
    closing_turn: bool = False  # the user's message only closed the conversation ("thanks, that's all")
    announcement: str = ""  # what the current session opened with, if it was an announcement
    pending_announcements: collections.deque = field(default_factory=collections.deque)
    person: Any = None  # voiceid.Match of whoever spoke the current turn, or None when unknown
    speaker_track: Any = None  # voiceid.SpeakerTrack for the current conversation
    enrolment: Optional[_Enrolment] = None
    _out: collections.deque = field(default_factory=collections.deque)
    _out_ready: asyncio.Event = field(default_factory=asyncio.Event)
    _writer_task: Optional[asyncio.Task] = None
    _idle_task: Optional[asyncio.Task] = None
    _tasks: set = field(default_factory=set)
    _announce_seq: int = 0
    _announce_slots: dict = field(default_factory=dict)



class IntercomServer:
    def __init__(self, hooks: IntercomHooks, settings: ServerSettings, vad_factory=None, voice=None):
        self.hooks, self.settings = hooks, settings
        self._vad_factory = vad_factory
        self.voice = voice  # voiceid.VoiceService, or None for no voice ID
        self._endpoints: dict[str, Endpoint] = {}
        self._server: Optional[asyncio.base_events.Server] = None
        self._conn_tasks: set = set()

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_conn, self.settings.host, self.settings.port)
        addrs = ", ".join(str(s.getsockname()) for s in self._server.sockets)
        logger.info("Supernova intercom: speakers connect on %s", addrs)

    @property
    def port(self) -> int:
        return self._server.sockets[0].getsockname()[1] if self._server else self.settings.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for ep in list(self._endpoints.values()):
            with contextlib.suppress(Exception):
                ep.link.close()
        for task in list(self._conn_tasks):
            task.cancel()
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 5)
        self._server = None
        self._endpoints.clear()

    # ── registry ─────────────────────────────────────────────────────────────

    def endpoints(self) -> list[Endpoint]:
        return list(self._endpoints.values())

    def get(self, endpoint_id: str) -> Optional[Endpoint]:
        return self._endpoints.get(endpoint_id)

    def endpoints(self) -> list[Endpoint]:
        return list(self._endpoints.values())

    def find_by_thread(self, endpoint_id: str, thread_id: Optional[str]) -> Optional[Endpoint]:
        ep = self._endpoints.get(endpoint_id)
        if ep is None or not thread_id or thread_id != ep.thread_id:
            return None
        return ep

    # ── outbound ─────────────────────────────────────────────────────────────

    def send(self, ep: Endpoint, tag: bytes, payload: bytes = b"", *, audio: bool = False) -> None:
        ep._out.append(_Out(tag, payload, audio))
        ep._out_ready.set()

    def queue_speech(self, ep: Endpoint, pcm: bytes, *, is_reply: bool = True) -> None:
        """Queue speech. ``is_reply=False`` for filler ("Just a moment") that must not count as
        the turn's reply."""
        if not pcm:
            return
        if ep.turn_token is not None:
            if ep.turn_interrupted:
                return
            if is_reply:
                ep.turn_audio = True
            self._arm_barge(ep, greeting=False)
        elif ep.session_active and ep.enrolment is None:
            # The greeting (or announcement) too, for anyone who starts talking straight away; and
            # a reply spoken from text after its turn ended. Not voice enrolment's prompts.
            self._arm_barge(ep, greeting=not ep.had_turn)
        for chunk in P.chunk_pcm(pcm):
            self.send(ep, P.TTS0, chunk, audio=True)

    @staticmethod
    def _arm_barge(ep: Endpoint, greeting: bool) -> None:
        if ep.barge is None or ep.barged:
            return
        if not ep.playing:
            ep.barge.reset()  # fresh VAD state for listening over this speech
        ep.playing, ep.playing_greeting = True, greeting

    def drop_queued_speech(self, ep: Endpoint) -> None:
        kept = [o for o in ep._out if not o.audio]
        ep._out.clear()
        ep._out.extend(kept)

    async def _writer_loop(self, ep: Endpoint) -> None:
        try:
            while True:
                await ep._out_ready.wait()
                while ep._out:
                    item = ep._out.popleft()
                    await ep.link.send(item.tag, item.payload)
                    if item.audio:  # the speaker plays it as it arrives, after what it already has
                        ep.play_until = (max(time.monotonic(), ep.play_until)
                                         + len(item.payload) / (P.SAMPLE_RATE * P.SAMPLE_WIDTH))
                ep._out_ready.clear()
        except (ConnectionError, asyncio.CancelledError):
            pass
        except Exception:
            logger.warning("%s: writer failed", ep.endpoint_id, exc_info=True)

    async def flush(self, ep: Endpoint, timeout: float = 5.0) -> None:
        """Wait until everything queued so far has been handed to the socket (tests, shutdown)."""
        deadline = time.monotonic() + timeout
        while ep._out and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    async def speak(self, ep: Endpoint, text: str, *, is_reply: bool = True) -> bool:
        """Synthesize and queue ``text``. False if synthesis failed or produced nothing."""
        text = (text or "").strip()
        if not text:
            return False
        try:
            pcm = await self.hooks.synthesize(text)
        except Exception:
            logger.warning("%s: speech synthesis failed", ep.endpoint_id, exc_info=True)
            return False
        self.queue_speech(ep, pcm, is_reply=is_reply)
        return bool(pcm)

    # ── sessions ─────────────────────────────────────────────────────────────

    def _spawn(self, ep: Endpoint, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        ep._tasks.add(task)
        task.add_done_callback(ep._tasks.discard)
        return task

    async def _open_session(self, ep: Endpoint, wake_payload: str) -> None:
        self._cancel_idle(ep)
        ep.session_seq += 1
        ep.thread_id = f"wake-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        ep.session_active, ep.listening, ep.end_requested = True, False, False
        ep.turn_token, ep.turn_audio, ep.turn_texts = None, False, []
        ep.endpointer.reset()
        ep.barged = ep.playing = ep.cut_in = ep.had_turn = False
        ep.turn_count = 0
        ep.person, ep.enrolment = None, None
        ep.speaker_track = self.voice.new_track() if self.voice is not None else None
        text = self.settings.greeting if ep.greeting is None else ep.greeting
        ep.announcement = ""
        opened = getattr(self.hooks, "on_session_opened", None)
        if opened is not None:
            try:
                opened(ep)
            except Exception:
                logger.debug("%s: session-opened hook failed", ep.endpoint_id, exc_info=True)
        if not wake_payload and self.voice is not None and ep.kind != "phone":
            # (Not phone calls: narrowband phone audio makes poor voiceprints for the speakers.)
            request = None
            try:
                request = await asyncio.to_thread(self.voice.claim_enrolment, ep.endpoint_id, ep.name)
            except Exception:
                logger.warning("%s: could not check for a voice enrolment", ep.endpoint_id,
                               exc_info=True)
            if request is not None:
                ep.enrolment = _Enrolment(request)
                text = self.voice.enrol_intro(request)
                self.voice.report(request, "recording", speech_s=0.0, target_s=self.voice.enrol_target_s,
                                  speaker=ep.name or ep.endpoint_id)
                logger.info("%s: voice enrolment for %s", ep.endpoint_id, request.name)
        if wake_payload:
            # Our own CALL comes back as a short token; anything else is announcement text from a
            # sender that put it straight into CALL (Supernova did; the Atom Echo truncates to 256 B).
            text = ep._announce_slots.pop(wake_payload, None)
            if text is None:
                text = wake_payload
            ep.announcement = text
        seq = ep.session_seq
        await self.speak(ep, text)
        if ep.session_active and ep.session_seq == seq:
            self.send(ep, P.RDY0)

    async def close_session(self, ep: Endpoint) -> None:
        self._cancel_idle(ep)
        self._log_listening(ep)
        self._abandon_enrolment(ep, "the speaker closed before enough speech was recorded")
        was_active = ep.session_active
        ep.session_active, ep.listening = False, False
        ep.turn_token, ep.end_requested = None, False
        ep.endpointer.reset()
        ep.barged = ep.playing = False
        if was_active:
            self.send(ep, P.CLOS)
            closed = getattr(self.hooks, "on_session_closed", None)
            if closed is not None:
                try:
                    closed(ep)
                except Exception:
                    logger.debug("%s: session-closed hook failed", ep.endpoint_id, exc_info=True)
        self._deliver_next_announcement(ep)

    def _arm_idle(self, ep: Endpoint) -> None:
        self._cancel_idle(ep)
        if self.settings.idle_timeout_s <= 0:
            return
        seq = ep.session_seq

        async def _idle():
            await asyncio.sleep(self.settings.idle_timeout_s)
            if ep.session_active and ep.session_seq == seq and ep.turn_token is None:
                logger.info("%s: idle timeout, closing session", ep.endpoint_id)
                await self.close_session(ep)

        ep._idle_task = self._spawn(ep, _idle())

    @staticmethod
    def _cancel_idle(ep: Endpoint) -> None:
        if ep._idle_task is not None and not ep._idle_task.done():
            ep._idle_task.cancel()
        ep._idle_task = None

    # ── turns ────────────────────────────────────────────────────────────────

    async def _utterance(self, ep: Endpoint, audio: np.ndarray) -> None:
        seq = ep.session_seq
        if ep.enrolment is not None:
            await self._enrol_utterance(ep, audio, seq)
            return
        started = time.monotonic()
        identify, id_s = None, []
        if self.voice is not None and ep.speaker_track is not None:
            voice = self.voice

            def _identify():
                t = time.monotonic()
                try:
                    return voice.identify(audio)
                finally:
                    id_s.append(time.monotonic() - t)
            identify = asyncio.ensure_future(asyncio.to_thread(_identify))
        try:
            text = (await self.hooks.transcribe(audio) or "").strip()
        except Exception:
            logger.warning("%s: transcription failed", ep.endpoint_id, exc_info=True)
            text = ""
        stt_s = time.monotonic() - started
        if identify is not None:
            await self._note_speaker(ep, identify)
        total_s = time.monotonic() - started
        logger.info("%s: heard %.1f s of audio in %.2f s (speech-to-text %.2f s%s)", ep.endpoint_id,
                    audio.size / P.SAMPLE_RATE, total_s, stt_s,
                    f", voice ID {id_s[0]:.2f} s, waited {total_s - stt_s:.2f} s for it" if id_s else "")
        if not ep.session_active or ep.session_seq != seq:
            return
        if not text or _HALLUCINATION.fullmatch(text):
            self.send(ep, P.RDY0)  # nothing usable heard: listen again
            return
        logger.debug("%s heard: %r", ep.endpoint_id, text)
        if self.settings.close_phrase and self.settings.close_phrase in text.lower():
            await self.close_session(ep)
            return
        token = uuid.uuid4().hex
        ep.turn_token, ep.turn_audio, ep.turn_texts, ep.turn_interrupted = token, False, [], False
        ep.turn_cues, ep.had_turn = set(), True
        ep.turn_count += 1
        if self.settings.slow_notice_s > 0:
            self._spawn(ep, self._slow_notices(ep, token))
        try:
            await self.hooks.on_utterance(ep, text, token)
        except Exception:
            logger.warning("%s: dispatch failed", ep.endpoint_id, exc_info=True)
            await self.turn_finished(ep, token)

    async def _note_speaker(self, ep: Endpoint, identify: "asyncio.Future") -> None:
        """Who spoke this utterance (``ep.person``), sticky across short or unclear ones."""
        try:
            found, candidate, seconds = await identify
        except Exception:
            logger.warning("%s: voice ID failed", ep.endpoint_id, exc_info=True)
            return
        before = ep.person
        ep.person = ep.speaker_track.update(found, seconds)
        if found is not None:
            logger.info("%s: speaker %s (score %.2f, +%.2f, %.1fs)%s", ep.endpoint_id,
                        found.person_id, found.score, found.margin, seconds,
                        "" if ep.person is found else f"; keeping {ep.person.person_id}")
        elif candidate is not None:
            logger.info("%s: speaker unclear (best %s %.2f, +%.2f, %.1fs); %s", ep.endpoint_id,
                        candidate.person_id, candidate.score, candidate.margin, seconds,
                        f"keeping {before.person_id}" if before is not None else "unknown")

    # ── voice enrolment ──────────────────────────────────────────────────────

    async def _enrol_utterance(self, ep: Endpoint, audio: np.ndarray, seq: int) -> None:
        enrolment, voice = ep.enrolment, self.voice
        req = enrolment.request
        if await asyncio.to_thread(voice.cancelled, req):
            await self._finish_enrolment(ep, seq, failed="cancelled from the command line")
            return
        seconds = await asyncio.to_thread(voice.speech_seconds, audio)
        if seconds >= 0.5:
            enrolment.utterances.append(audio)
            enrolment.speech_s += seconds
        voice.report(req, "recording", speech_s=round(enrolment.speech_s, 1), target_s=voice.enrol_target_s,
                     speaker=ep.name or ep.endpoint_id)
        if enrolment.speech_s >= voice.enrol_target_s:
            await self._finish_enrolment(ep, seq)
            return
        if not ep.session_active or ep.session_seq != seq:
            return
        await self.speak(ep, voice.enrol_prompt(enrolment.speech_s))
        if ep.session_active and ep.session_seq == seq:
            self.send(ep, P.RDY0)

    async def _finish_enrolment(self, ep: Endpoint, seq: int, failed: str = "") -> None:
        enrolment, voice = ep.enrolment, self.voice
        req = enrolment.request
        enrolment.finished = True
        if failed:
            voice.report(req, "failed", error=failed)
            await self.speak(ep, "Okay, I've stopped learning your voice.")
        else:
            try:
                result = await asyncio.to_thread(voice.finish_enrolment, req, enrolment.utterances,
                                                 ep.endpoint_id)
            except Exception as exc:
                logger.warning("%s: voice enrolment failed", ep.endpoint_id, exc_info=True)
                voice.report(req, "failed", error=f"could not save the voiceprints: {exc}")
                await self.speak(ep, "Sorry, something went wrong saving your voice.")
            else:
                voice.report(req, result.state, **result.info)
                logger.info("%s: voice enrolment for %s %s (%s)", ep.endpoint_id, req.name,
                            result.state, result.info)
                await self.speak(ep, result.spoken)
        if ep.session_active and ep.session_seq == seq:
            await self.close_session(ep)

    def _abandon_enrolment(self, ep: Endpoint, reason: str) -> None:
        enrolment = ep.enrolment
        if enrolment is not None and not enrolment.finished:
            enrolment.finished = True
            with contextlib.suppress(Exception):
                self.voice.report(enrolment.request, "failed", error=reason)
        ep.enrolment = None

    async def _slow_notices(self, ep: Endpoint, token: str) -> None:
        """Supernova's slow-response notice: say something while the agent is still silent, and
        keep talking now and then so a long tool run doesn't look like a dropped connection."""
        await asyncio.sleep(self.settings.slow_notice_s)
        text = self.settings.slow_notice
        while ep.turn_token == token and not ep.turn_audio and not ep.turn_interrupted:
            # A tool cue just now already told the user we're busy: wait out the gap again.
            quiet_for = time.monotonic() - ep.last_filler_at
            if quiet_for < self.settings.slow_notice_s:
                await asyncio.sleep(self.settings.slow_notice_s - quiet_for)
                continue
            ep.last_filler_at = time.monotonic()
            await self.speak(ep, text, is_reply=False)
            if self.settings.keepalive_s <= 0:
                return
            await asyncio.sleep(self.settings.keepalive_s)
            text = self.settings.keepalive_notice

    async def say_cue(self, ep: Endpoint, text: str, token: Optional[str]) -> None:
        """A short "busy" cue for a running tool; skipped once the reply has started or the turn
        has moved on (it must never talk over the answer)."""
        if ep.turn_token != token or ep.turn_audio or ep.turn_interrupted:
            return
        ep.last_filler_at = time.monotonic()
        logger.info("%s: tool cue %r", ep.endpoint_id, text)
        await self.speak(ep, text, is_reply=False)

    async def turn_finished(self, ep: Endpoint, turn_token: Optional[str]) -> None:
        """The agent is done with a turn: speak any reply text that got no audio, then reopen
        the mic (RDY0), or end the session if the agent asked to."""
        if turn_token is None or ep.turn_token != turn_token:
            return
        texts, had_audio = ep.turn_texts, ep.turn_audio or ep.turn_interrupted
        ep.turn_token, ep.turn_texts = None, []
        if not ep.session_active:
            return
        if texts and not had_audio:
            await self.speak(ep, " ".join(texts))
        if ep.end_requested:
            if ep.playing and ep.barge is not None:
                # Keep listening while the goodbye plays: talking over it cancels the hang-up.
                self._spawn(ep, self._close_after_playback(ep, ep.session_seq))
            else:
                await self.close_session(ep)
        else:
            self.send(ep, P.RDY0)

    async def _close_after_playback(self, ep: Endpoint, seq: int) -> None:
        while True:
            wait = ep.play_until + 0.5 - time.monotonic()
            if wait <= 0:
                break
            await asyncio.sleep(wait)
        if ep.session_active and ep.session_seq == seq and ep.end_requested and ep.turn_token is None:
            await self.close_session(ep)

    def note_reply_text(self, ep: Endpoint, text: str) -> None:
        """Reply text for the current turn; spoken at turn end only if no audio was produced."""
        if ep.turn_token is not None and text and text.strip():
            ep.turn_texts.append(text.strip())

    async def _interrupt(self, ep: Endpoint) -> None:
        self.drop_queued_speech(ep)
        if ep.turn_token is not None:
            ep.turn_interrupted = True  # no more speech, and no text fallback, for this turn
            with contextlib.suppress(Exception):
                await self.hooks.on_interrupt(ep)

    @staticmethod
    def _log_listening(ep: Endpoint) -> None:
        if ep.playing and ep.barge is not None:
            logger.info("%s: listened over the reply: %s", ep.endpoint_id, ep.barge.summary())

    def _voice_barge_allowed(self, ep: Endpoint) -> bool:
        setting = self.settings.voice_barge_in
        if not ep.features.get("echo_cancelling") or not setting:
            return False
        return setting is True or ep.endpoint_id in setting

    async def _voice_barge_in(self, ep: Endpoint, heard: np.ndarray) -> None:
        """Someone talked over the reply: silence the speaker, cancel the turn, and record what
        they're saying as the next utterance, from just before they started."""
        logger.info("%s: barge-in by voice%s", ep.endpoint_id,
                    " over the greeting" if ep.playing_greeting else "")
        ep.cut_in = not ep.playing_greeting  # talking over "I'm here" interrupts nothing
        ep.playing = ep.end_requested = False  # and no hang-up after it
        self.drop_queued_speech(ep)
        ep._out.appendleft(_Out(P.HUSH))  # ahead of anything still queued
        ep._out_ready.set()
        if ep.turn_token is not None:
            await self._interrupt(ep)
        else:  # the agent had finished; the speaker was still playing its reply
            with contextlib.suppress(Exception):
                await self.hooks.on_interrupt(ep)
        ep.endpointer.begin(heard)
        ep.barged = True
        self._cancel_idle(ep)

    def _feed_barged(self, ep: Endpoint, audio: np.ndarray) -> None:
        """The words that cut in, until they end. The turn they interrupted may still be winding
        down; once they're complete they start the next turn either way."""
        utterance = ep.endpointer.feed(audio)
        if utterance is not None:
            ep.barged = False
            # Detach the interrupted turn, so its late finish can't reopen the mic over this one.
            ep.turn_token, ep.turn_texts = None, []
            self._end_listening(ep, utterance)
        elif not ep.endpointer.recording:  # too short to be words after all
            ep.barged = False
            if ep.listening:
                self._arm_idle(ep)

    # ── announcements (server-initiated, Supernova's CALL) ───────────────────

    def announce(self, endpoint_id: str, text: str) -> bool:
        """Speak ``text`` on a speaker. Idle: sent now via CALL. In a session: queued until it
        ends. False when the speaker isn't connected."""
        ep = self._endpoints.get(endpoint_id)
        if ep is None:
            return False
        ep.pending_announcements.append(text)
        if not ep.session_active:
            self._deliver_next_announcement(ep)
        return True

    def _deliver_next_announcement(self, ep: Endpoint) -> None:
        if ep.session_active or not ep.pending_announcements:
            return
        text = ep.pending_announcements.popleft()
        ep._announce_seq += 1
        token = f"{ANNOUNCE_PREFIX}{ep._announce_seq}"
        ep._announce_slots[token] = text
        # Keep at most a few unanswered slots (a speaker that ignored CALL never echoes it).
        while len(ep._announce_slots) > 8:
            ep._announce_slots.pop(next(iter(ep._announce_slots)))
        self.send(ep, P.CALL, token.encode())

    # ── connection handling ─────────────────────────────────────────────────

    def _address_allowed(self, addr) -> bool:
        nets = self.settings.allowed_networks
        if not nets:
            return True
        try:
            ip = ipaddress.ip_address(addr[0])
        except (TypeError, ValueError, IndexError):
            return False
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return any(ip in net for net in nets)

    def _make_endpointer(self, silence_s: Optional[float] = None) -> Endpointer:
        if self._vad_factory is not None:
            vad = self._vad_factory()
        else:
            from .vad import make_vad
            vad = make_vad(self.settings.vad_engine, self.settings.vad_model_path or None)
        return Endpointer(vad, self.settings.vad_threshold,
                          self.settings.silence_s if silence_s is None else silence_s,
                          self.settings.max_utterance_s)

    async def attach(self, hello: P.Hello, link: Link, addr: Any, *, kind: str = "speaker",
                     greeting: Optional[str] = None, silence_s: Optional[float] = None) -> Endpoint:
        """Register an endpoint (replacing one with the same id): a speaker that sent HELO, or a
        phone line. Its outbound frames go to ``link``; feed its inbound ones to ``receive``."""
        endpointer = await asyncio.to_thread(self._make_endpointer, silence_s)
        ep = Endpoint(hello.endpoint_id, hello.name, addr, link, endpointer, kind=kind, greeting=greeting,
                      features=hello.features)
        if self._voice_barge_allowed(ep):
            ep.barge = BargeDetector(endpointer.vad, self.settings.barge_threshold, self.settings.barge_min_s)
        ep._writer_task = self._spawn(ep, self._writer_loop(ep))
        old = self._endpoints.get(ep.endpoint_id)
        self._endpoints[ep.endpoint_id] = ep
        if old is not None:
            logger.info("%s reconnected; dropping the old connection", ep.endpoint_id)
            with contextlib.suppress(Exception):
                old.link.close()
        logger.info("%s %s (%s) registered from %s%s", "phone line" if kind == "phone" else "speaker",
                    ep.endpoint_id, ep.name, addr,
                    "; talking over a reply interrupts it" if ep.barge is not None else "")
        with contextlib.suppress(Exception):
            await self.hooks.on_registry_change(ep, True)
        self._deliver_next_announcement(ep)
        return ep

    async def receive(self, ep: Endpoint, tag: bytes, payload: bytes = b"") -> None:
        """An inbound frame from the endpoint."""
        await self._on_frame(ep, tag, payload)

    async def detach(self, ep: Endpoint) -> None:
        """The endpoint went away (disconnected, or its phone line's Asterisk connection dropped)."""
        await self._teardown(ep)

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._conn_tasks.add(task)
        addr = writer.get_extra_info("peername")
        ep: Optional[Endpoint] = None
        try:
            if not self._address_allowed(addr):
                logger.warning("speaker connection from %s refused (not in allowed_networks)", addr)
                return
            tag, payload = await asyncio.wait_for(P.read_frame(reader), timeout=30)
            if tag != P.HELO:
                logger.warning("speaker %s: first frame was %r, expected HELO", addr, tag)
                return
            hello = P.parse_helo(payload)
            if self.settings.shared_token and hello.token != self.settings.shared_token:
                logger.warning("speaker %s (%s): bad or missing token", addr, hello.endpoint_id)
                return
            ep = await self.attach(hello, TcpLink(writer), addr)
            while True:
                tag, payload = await P.read_frame(reader)
                await self._on_frame(ep, tag, payload)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
            pass
        except P.ProtocolError as exc:
            logger.warning("speaker %s: protocol error: %s", addr, exc)
        except asyncio.CancelledError:
            pass
        finally:
            self._conn_tasks.discard(task)
            if ep is not None:
                await self._teardown(ep)
            with contextlib.suppress(Exception):
                writer.close()

    async def _teardown(self, ep: Endpoint) -> None:
        self._abandon_enrolment(ep, "the speaker disconnected")
        if ep.turn_token is not None:
            with contextlib.suppress(Exception):
                await self.hooks.on_interrupt(ep)
        ep.session_active = False
        for t in list(ep._tasks):
            t.cancel()
        if self._endpoints.get(ep.endpoint_id) is ep:
            del self._endpoints[ep.endpoint_id]
            logger.info("%s %s disconnected", "phone line" if ep.kind == "phone" else "speaker",
                        ep.endpoint_id)
            with contextlib.suppress(Exception):
                await self.hooks.on_registry_change(ep, False)

    async def _on_frame(self, ep: Endpoint, tag: bytes, payload: bytes) -> None:
        if tag == P.AUD0:
            if not ep.session_active:
                return
            if ep.barged:
                self._feed_barged(ep, pcm_to_float(payload))
                return
            if ep.playing and ep.barge is not None:
                # Echo-cancelling speakers keep their mic on while they talk: listen for barge-in,
                # until the speaker says it has finished playing (MIC1), which is usually well
                # after the agent finished the turn.
                if not ep.turn_interrupted or ep.turn_token is None:
                    heard = ep.barge.feed(pcm_to_float(payload))
                    if heard is not None:
                        await self._voice_barge_in(ep, heard)
                        self._feed_barged(ep, ep.barge.take_rest())
                return
            if ep.turn_token is not None or not ep.listening:
                return  # backlog from a finished listening window, or a turn without speech yet
            was_recording = ep.endpointer.recording
            utterance = ep.endpointer.feed(pcm_to_float(payload))
            if ep.endpointer.recording and not was_recording:
                self._cancel_idle(ep)  # voice onset
            if utterance is not None:
                self._end_listening(ep, utterance)
        elif tag in (P.WAKE, P.OPEN):
            if ep.turn_token is not None:
                await self._interrupt(ep)
            text = payload.decode("utf-8", errors="replace").strip() if payload else ""
            self._spawn(ep, self._open_session(ep, text))
        elif tag == P.MIC1:
            if ep.playing:  # the speaker has finished playing the reply
                self._log_listening(ep)
                ep.playing = False
            if ep.session_active and ep.turn_token is None:
                ep.listening = True
                if not ep.barged:  # else the words that cut in are already being recorded
                    ep.endpointer.reset()
                    self._arm_idle(ep)
        elif tag == P.STOP:
            if ep.listening:
                utterance = ep.endpointer.finish()
                if utterance is not None:
                    self._end_listening(ep, utterance)
        elif tag == P.INT0:
            logger.info("%s: barge-in", ep.endpoint_id)
            ep.cut_in = ep.cut_in or (ep.playing and not ep.playing_greeting) or ep.turn_token is not None
            await self._interrupt(ep)
        elif tag == P.BYE0:
            logger.info("%s: hang-up", ep.endpoint_id)
            await self._interrupt(ep)
            await self.close_session(ep)
        elif tag == P.HELO:
            pass  # re-registration on the same connection: nothing to do
        else:
            logger.debug("%s: ignoring frame %r", ep.endpoint_id, tag)

    def _end_listening(self, ep: Endpoint, utterance: np.ndarray) -> None:
        ep.listening = ep.playing = False
        self._cancel_idle(ep)
        self.send(ep, P.THNK)  # immediately, so the speaker stops streaming and shows thinking
        self._spawn(ep, self._utterance(ep, utterance))


def parse_networks(values: Iterable[str]) -> tuple:
    nets = []
    for value in values:
        value = str(value).strip()
        if value:
            nets.append(ipaddress.ip_network(value, strict=False))
    return tuple(nets)
