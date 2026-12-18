"""Hermes platform adapter for the Supernova intercom: speakers and phone lines.

Each endpoint is a chat: ``chat_id`` = a speaker's HELO ``id``, or a phone line's id. Every wake starts a new conversation
(a ``thread_id`` per wake), so each wake word is a fresh Hermes session, as it was in Supernova.
A spoken turn reaches Hermes as a ``VOICE`` message; the reply comes back as speech through
Hermes' auto-TTS: streamed sentence by sentence when a streaming TTS provider is configured
(see ``tts_stream.py``), else as one file once the reply is complete.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import os
import re
import sys
import tempfile
import wave
from typing import Any, Optional

import numpy as np

from gateway.config import Platform
from gateway.platforms._shared import coerce_port, extra_or_secret
from gateway.platforms.base import AudioFormat, BasePlatformAdapter, SendResult, StreamingTTSHandle
from gateway.platforms.event import MessageEvent, MessageType

from . import tools as intercom_tools
from .audio import StreamResampler, decode_file_to_pcm, float_to_pcm
from .protocol import SAMPLE_RATE
from .spoken import compose_message, spoken_text, unwrap_cron
from .server import Endpoint, IntercomServer, ServerSettings, parse_networks

SOURCE_NAME = "Supernova intercom"  # the same for every endpoint: see on_utterance

logger = logging.getLogger(__name__)

PLATFORM_NAME = intercom_tools.PLATFORM
DEFAULT_NETWORKS = "127.0.0.0/8,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,::1/128,fc00::/7,fe80::/10"

PLATFORM_HINT = (
    "YOU ARE IN VOICE MODE on a smart speaker or a phone call. Everything you write is read aloud. Reply in one or "
    "two short spoken sentences: no markdown, lists, emoji, code or URLs; say numbers and times the "
    "way a person would. When asked the time, give it to the exact minute from the newest message's "
    "time stamp; don't round it.\n\n"
    "The speaker (or call) stays open until you call the end_conversation tool. When the user is done "
    "(thanks, that's all, goodbye) or their request is finished, write a short reply and call "
    "end_conversation in the same turn. For example:\n"
    "- User: \"Thanks, that's all.\" You: \"You're welcome!\" and call end_conversation.\n"
    "- User: \"Turn off the lights.\" You: \"Done, they're off.\" and call end_conversation.\n"
    "If you need an answer from the user, end with a question and leave the speaker open. Only the "
    "tool call hangs up: anything you write about hanging up is read aloud.\n\n"
    "A message may start with [Identified by voice: Name]: the speaker recognised that person by "
    "their voice. Without it you don't know who is speaking, so don't guess a name.\n\n"
    "A conversation's first message says how it started. [Phone call on the Office Desk line]: you're "
    "on the phone, and end_conversation hangs up the call. [You announced on the speaker: \"...\"] or "
    "[You phoned them to say: \"...\"]: you said that unprompted (a reminder or a message), and they're "
    "replying to it.\n\n"
    "To call someone back or remind them later (\"call me back in five minutes\"): if you have the "
    "call_back tool, use it (it rings this phone line or speaks on this speaker at that exact second). "
    "Otherwise, or when the reminder has to look something up when it happens, schedule a cron job "
    "and leave its delivery as it is: its reply is spoken here. Write a cron job's prompt as just the "
    "words to say, e.g. \"Reply with exactly: Hi Jesse, here's the call back you asked for.\" Don't "
    "ask it to make a call or find a phone: answering is all it does.\n\n"
    "Each message starts with a time stamp in square brackets: the day, date and time it was said. "
    "The newest one is now: answer the time or date from it, don't look it up.\n\n"
    "A message with [Interrupted your reply to say:] means the person talked over you while you "
    "were speaking, and you were stopped: they didn't hear the rest of that reply. Answer what "
    "they said now. Don't carry on with the old reply, and repeat it only if they ask.\n\n"
    "Never read any of these tags aloud.")


_MD = re.compile(r"[*_`#>~]|\[([^\]]*)\]\([^)]*\)")


def _plain(text: str) -> str:
    # Reasoning first: the markdown pass would break the tags it is recognised by.
    return _MD.sub(lambda m: m.group(1) or "", spoken_text(text or "")).strip()


def _now() -> datetime.datetime:
    """Now in Hermes' configured time zone (the one its system prompt's date uses), else this machine's."""
    try:
        from hermes_time import now
        return now()
    except Exception:
        return datetime.datetime.now().astimezone()


def _llama_cache_fn(name: str):
    """A function the llama-cache plugin offers other plugins (``reload_last_start``,
    ``ensure_start``) if Hermes loaded it, else None. Found by what it offers, not by name, so this
    plugin doesn't depend on it."""
    for module in list(sys.modules.values()):
        fn = getattr(module, name, None)
        if callable(fn) and getattr(module, "__name__", "").endswith(".cache") and hasattr(module, "CACHE"):
            return fn
    return None


def _float(extra, key, env, default):
    try:
        return float(extra_or_secret(extra, key, env, default))
    except (TypeError, ValueError):
        return float(default)


def _voice_barge_in(value):
    """True (every speaker that reports echo cancellation), False, or a tuple of speaker ids."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("", "true", "yes", "on", "1", "all"):
            return True
        if word in ("false", "no", "off", "0", "none"):
            return False
        value = value.split(",")
    if isinstance(value, (list, tuple)):
        return tuple(str(v).strip() for v in value if str(v).strip())
    return bool(value)


def _enabled(value, default: bool = True) -> bool:
    """``speakers: false``, ``speakers: {enabled: false}``, "off"..."""
    if isinstance(value, dict):
        value = value.get("enabled", default)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def phone_settings(config):
    from gateway.platforms._shared import get_scoped_secret

    from .phone import settings_from_extra
    return settings_from_extra(getattr(config, "extra", None) or {},
                               lambda name: str(get_scoped_secret(name, "") or ""))


def settings_from_config(config) -> tuple[ServerSettings, float]:
    extra = getattr(config, "extra", None) or {}
    networks = extra_or_secret(extra, "allowed_networks", "SUPERNOVA_INTERCOM_ALLOWED_NETWORKS",
                               DEFAULT_NETWORKS)
    if isinstance(networks, str):
        networks = [n for n in networks.split(",") if n.strip()]
    if any(str(n).strip() in ("*", "any", "0.0.0.0/0") for n in networks):
        networks = []
    settings = ServerSettings(
        host=str(extra_or_secret(extra, "host", "SUPERNOVA_INTERCOM_HOST", "0.0.0.0")),
        port=coerce_port(extra_or_secret(extra, "port", "SUPERNOVA_INTERCOM_PORT", 10400), 10400),
        greeting=str(extra_or_secret(extra, "greeting", "SUPERNOVA_INTERCOM_GREETING", "I'm here")),
        vad_threshold=_float(extra, "vad_threshold", "SUPERNOVA_INTERCOM_VAD_THRESHOLD", 0.5),
        silence_s=_float(extra, "silence_s", "SUPERNOVA_INTERCOM_SILENCE_S", 0.7),
        max_utterance_s=_float(extra, "max_utterance_s", "SUPERNOVA_INTERCOM_MAX_UTTERANCE_S", 30.0),
        idle_timeout_s=_float(extra, "idle_timeout_s", "SUPERNOVA_INTERCOM_IDLE_TIMEOUT_S", 30.0),
        slow_notice_s=_float(extra, "slow_notice_s", "SUPERNOVA_INTERCOM_SLOW_NOTICE_S", 6.0),
        slow_notice=str(extra_or_secret(extra, "slow_notice", "SUPERNOVA_INTERCOM_SLOW_NOTICE", "Just a moment.")),
        keepalive_s=_float(extra, "keepalive_s", "SUPERNOVA_INTERCOM_KEEPALIVE_S", 40.0),
        keepalive_notice=str(extra_or_secret(extra, "keepalive_notice", "SUPERNOVA_INTERCOM_KEEPALIVE_NOTICE",
                                             "Still working on it.")),
        close_phrase=str(extra_or_secret(extra, "close_phrase", "SUPERNOVA_INTERCOM_CLOSE_PHRASE",
                                         "finish conversation")).lower().strip(),
        allowed_networks=parse_networks(networks),
        shared_token=str(extra_or_secret(extra, "token", "SUPERNOVA_INTERCOM_TOKEN", "")),
        vad_engine=str(extra_or_secret(extra, "vad_engine", "SUPERNOVA_INTERCOM_VAD_ENGINE", "silero")),
        vad_model_path=str(extra_or_secret(extra, "vad_model_path", "SUPERNOVA_INTERCOM_VAD_MODEL", "")),
        voice_barge_in=_voice_barge_in(extra_or_secret(extra, "voice_barge_in",
                                                       "SUPERNOVA_INTERCOM_VOICE_BARGE_IN", True)),
        barge_threshold=_float(extra, "barge_threshold", "SUPERNOVA_INTERCOM_BARGE_THRESHOLD", 0.8),
        barge_min_s=_float(extra, "barge_min_s", "SUPERNOVA_INTERCOM_BARGE_MIN_S", 0.3),
    )
    turn_timeout = _float(extra, "turn_timeout_s", "SUPERNOVA_INTERCOM_TURN_TIMEOUT_S", 180.0)
    return settings, turn_timeout


class _IntercomStream(StreamingTTSHandle):
    def __init__(self, chat_id: str, audio_format: AudioFormat, turn_token: Optional[str]):
        super().__init__(chat_id=chat_id, audio_format=audio_format)
        self.turn_token = turn_token
        self.resampler = StreamResampler(audio_format.sample_rate, SAMPLE_RATE,
                                         audio_format.channels, audio_format.sample_width)


class SupernovaIntercomAdapter(BasePlatformAdapter):
    """Runs the speaker TCP server inside the Hermes gateway."""

    def __init__(self, config, **kwargs):
        super().__init__(config=config, platform=Platform(PLATFORM_NAME))
        self.settings, self.turn_timeout_s = settings_from_config(config)
        self.server = IntercomServer(self, self.settings)
        extra = getattr(config, "extra", None) or {}
        self.speakers_enabled = _enabled(extra_or_secret(extra, "speakers", "SUPERNOVA_INTERCOM_SPEAKERS", True))
        self.phone_settings = phone_settings(config)
        self.phone = None  # phone.PhoneGateway when phone lines are on
        self._locked = False
        from .cues import build_cues
        from .stt import settings_from_extra
        self._cues = build_cues(getattr(config, "extra", None) or {})
        self.stt = settings_from_extra(getattr(config, "extra", None) or {})
        self._parakeet = None  # stt.Parakeet once it has loaded; Whisper until then
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._session_keys: dict[str, str] = {}  # endpoint_id -> Hermes session key of its live turn
        self._watchdogs: dict[str, asyncio.Task] = {}
        self._phrase_cache: dict[str, bytes] = {}
        intercom_tools.ADAPTERS.add(self)

    @property
    def name(self) -> str:
        return "Supernova intercom"

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if self.speakers_enabled:
            if not self._acquire_platform_lock(PLATFORM_NAME, f"{self.settings.host}:{self.settings.port}",
                                               f"speaker port {self.settings.port}"):
                return False
            self._locked = True
            try:
                await self.server.start()
            except OSError as exc:
                logger.error("Supernova intercom: cannot listen on %s:%s: %s",
                             self.settings.host, self.settings.port, exc)
                with contextlib.suppress(Exception):
                    self._release_platform_lock()
                self._locked = False
                self._set_fatal_error("bind_failed", str(exc), retryable=True)
                return False
        else:
            logger.info("Supernova intercom: speakers are off (no speaker port is open)")
        self._loop = asyncio.get_running_loop()
        self.server.voice = self._make_voice()
        self._start_parakeet()
        if self.phone_settings.enabled:
            from .phone import PhoneGateway
            if not self.phone_settings.lines:
                logger.warning("Supernova phone: on, but no lines are configured (phone.lines)")
            self.phone = PhoneGateway(self.server, self.phone_settings)
            await self.phone.start()
        elif not self.speakers_enabled:
            logger.warning("Supernova intercom: both speakers and phone lines are off")
        self._mark_connected()
        self._wire_plugin_handlers(None)
        self._warm_greeting()
        return True

    def _make_voice(self):
        """Voice ID (``platforms.supernova_intercom.extra.voice_id``), or None when it's switched
        off or its package isn't installed. Resolved here, inside the profile's scope, so the
        voiceprints live in this profile's home: the same place ``<profile> intercom enroll`` uses."""
        extra = getattr(self.config, "extra", None) or {}
        cfg = extra.get("voice_id")
        cfg = cfg if isinstance(cfg, dict) else {"enabled": cfg} if isinstance(cfg, bool) else {}
        if cfg.get("enabled") is False:
            return None
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            logger.warning("Supernova intercom: voice ID is off (the sherpa-onnx package isn't installed)")
            return None
        from hermes_constants import get_hermes_home

        from . import voiceid
        try:
            service = voiceid.VoiceService(
                get_hermes_home() / "supernova_intercom",
                model_path=cfg.get("model_path") or None,
                threshold=float(cfg.get("threshold", voiceid.DEFAULT_THRESHOLD)),
                margin=float(cfg.get("margin", voiceid.DEFAULT_MARGIN)),
                enrol_target_s=float(cfg.get("enrol_seconds", voiceid.ENROL_TARGET_S)))
        except Exception:
            logger.warning("Supernova intercom: voice ID could not start", exc_info=True)
            return None
        people = service.voice.people()
        logger.info("Supernova intercom: voice ID on, %s (%s)",
                    ", ".join(p.name for p in people) or "nobody enrolled yet", service.base)

        def _warm():
            try:
                service.warm()
            except Exception:
                logger.warning("Supernova intercom: voice ID model failed to load", exc_info=True)
        asyncio.get_running_loop().run_in_executor(None, _warm)
        return service

    def _start_parakeet(self) -> None:
        """Load Parakeet (downloading it the first time) in the background. Until it's ready, or if it
        can't load, the speakers use Hermes' Whisper, so a missing model never stops them."""
        if self.stt.engine != "parakeet":
            logger.info("Supernova intercom: speech-to-text is Hermes' Whisper%s",
                        f" (listening for {', '.join(self.stt.words)})" if self.stt.words else "")
            return
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            logger.warning("Supernova intercom: Parakeet needs the sherpa-onnx package; using Whisper")
            return
        from .stt import Parakeet
        engine = Parakeet(self.stt)

        def _load():
            try:
                engine.load()
                self._parakeet = engine
            except Exception:
                logger.warning("Supernova intercom: Parakeet could not load; using Whisper", exc_info=True)
        asyncio.get_running_loop().run_in_executor(None, _load)

    async def disconnect(self) -> None:
        self._mark_disconnected()
        for task in self._watchdogs.values():
            task.cancel()
        self._watchdogs.clear()
        if self.phone is not None:
            await self.phone.stop()
            self.phone = None
        await self.server.stop()
        if self._locked:
            self._locked = False
            with contextlib.suppress(Exception):
                self._release_platform_lock()

    def _fixed_phrases(self) -> set[str]:
        s = self.settings
        return {p for p in (s.greeting, s.slow_notice, s.keepalive_notice) if p} | self._fixed_phrases_extra()

    def _warm_greeting(self) -> None:
        async def _warm():
            for phrase in self._fixed_phrases():
                with contextlib.suppress(Exception):
                    await self._synthesize_cached(phrase)
        asyncio.get_running_loop().create_task(_warm())

    # ── speech in / out (IntercomHooks) ─────────────────────────────────────

    async def _synthesize_cached(self, text: str) -> bytes:
        if text not in self._phrase_cache:
            from .tts_stream import synthesize_to_pcm
            self._phrase_cache[text] = await asyncio.to_thread(synthesize_to_pcm, _plain(text))
        return self._phrase_cache[text]

    async def synthesize(self, text: str) -> bytes:
        if text in self._fixed_phrases():
            return await self._synthesize_cached(text)
        from .tts_stream import synthesize_to_pcm
        return await asyncio.to_thread(synthesize_to_pcm, _plain(text))

    async def transcribe(self, audio: np.ndarray) -> str:
        parakeet = self._parakeet
        if parakeet is not None:
            try:
                return await asyncio.to_thread(parakeet.transcribe, audio)
            except Exception:
                logger.warning("Supernova intercom: Parakeet failed on this utterance; trying Whisper",
                               exc_info=True)
        return await self._transcribe_whisper(audio)

    async def _transcribe_whisper(self, audio: np.ndarray) -> str:
        from speech.transcription.transcriber import transcribe_audio

        from .stt import clear_whisper_prompt, set_whisper_prompt, whisper_prompt

        fd, path = tempfile.mkstemp(prefix="intercom-utt-", suffix=".wav")
        os.close(fd)
        try:
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(float_to_pcm(audio))
            set_whisper_prompt(path, whisper_prompt(self.stt.words))
            result = await asyncio.to_thread(transcribe_audio, path, None, "gateway")
        finally:
            clear_whisper_prompt(path)
            with contextlib.suppress(OSError):
                os.unlink(path)
        if not result.get("success"):
            logger.warning("Supernova intercom: transcription failed: %s", result.get("error"))
            return ""
        return str(result.get("transcript") or "")

    async def on_utterance(self, ep: Endpoint, text: str, turn_token: str) -> None:
        # The speaker stays the session's user (routing and the allowed-users list key on it). Who
        # voice ID recognised travels only as the [Identified by voice: Name] tag in the text: Hermes refuses
        # adapter metadata on native messages (all but WhatsApp's), so a turn_author can't be set.
        # One display name for every endpoint: Hermes writes it into the system prompt ("DM with ..."),
        # so per-endpoint names gave each speaker and phone line its own prompt start, which the
        # llama-cache plugin can't share. The endpoint's own name reaches the agent in the first
        # message's tag instead, and list_channels keeps it as the send_message target name.
        source = self.build_source(chat_id=ep.endpoint_id, chat_name=SOURCE_NAME, chat_type="dm",
                                   user_id=ep.endpoint_id, user_name=SOURCE_NAME, thread_id=ep.thread_id)
        from .guard import is_closing
        ep.closing_turn = is_closing(text)
        # Everything about the turn travels in the message itself, never in Hermes' channel_prompt:
        # that goes into the system prompt, and would give each line and announcement its own prompt
        # start, so the llama-cache plugin could never reuse one.
        person = getattr(ep, "person", None)
        text = compose_message(text, _now(), person=person.name if person is not None else "", kind=ep.kind,
                               line_name=ep.name, announcement=ep.announcement,
                               first_turn=ep.turn_count == 1, cut_in=ep.cut_in)
        ep.cut_in = False
        event = MessageEvent(text=text, message_type=MessageType.VOICE, source=source,
                             message_id=turn_token, timestamp=datetime.datetime.now())
        from gateway.platforms.helpers import sender_may_see_activity
        if not sender_may_see_activity(self, event):
            # The gateway would drop it without finishing the turn; tell the person instead of hanging.
            logger.warning("Supernova intercom: %s is not an allowed user (set "
                           "SUPERNOVA_INTERCOM_ALLOWED_USERS or SUPERNOVA_INTERCOM_ALLOW_ALL_USERS)",
                           ep.endpoint_id)
            await self.server.speak(ep, "This speaker isn't allowed to talk to me yet.")
            ep.end_requested = True
            await self.server.turn_finished(ep, turn_token)
            return
        self._session_keys[ep.endpoint_id] = self._event_session_key(event)
        self._arm_watchdog(ep, turn_token)
        await self.handle_message(event)

    async def on_interrupt(self, ep: Endpoint) -> None:
        with contextlib.suppress(Exception):
            from speech.synthesis.streaming import mark_speech_interrupted
            mark_speech_interrupted()  # the next turn tells the model it was cut off
        session_key = self._session_keys.get(ep.endpoint_id)
        if session_key:
            await self.interrupt_session_activity(session_key, ep.endpoint_id)

    async def on_registry_change(self, ep: Endpoint, online: bool) -> None:
        if not online:
            self._session_keys.pop(ep.endpoint_id, None)

    def on_session_opened(self, ep: Endpoint) -> None:
        """A call was picked up or a speaker woke. With the llama-cache plugin loaded, make sure the
        voice agent's prompt start is in its slot now, while the greeting plays and the person
        talks, so their first sentence doesn't wait for a load. Nothing is loaded when the slot
        already holds it; skipped when another speaker is mid-conversation on the shared slot."""
        if any(other.session_active for other in self.server.endpoints() if other is not ep):
            return
        ensure = _llama_cache_fn("ensure_start")
        if ensure is not None:
            ensure(PLATFORM_NAME)

    def on_session_closed(self, ep: Endpoint) -> None:
        """A conversation ended. With the llama-cache plugin loaded and no other speaker mid-conversation
        (they share the voice slot), have it load the voice agent's saved prompt start back into the
        slot now, so the next wake continues straight from it."""
        if any(other.session_active for other in self.server.endpoints() if other is not ep):
            return
        reload_last_start = _llama_cache_fn("reload_last_start")
        if reload_last_start is not None:
            reload_last_start(PLATFORM_NAME)

    def _arm_watchdog(self, ep: Endpoint, turn_token: str) -> None:
        """Never leave a speaker stuck in THINKING if a turn ends without the completion hook."""
        old = self._watchdogs.pop(ep.endpoint_id, None)
        if old is not None:
            old.cancel()

        async def _watch():
            await asyncio.sleep(self.turn_timeout_s)
            if ep.turn_token == turn_token:
                logger.warning("Supernova intercom: turn on %s timed out", ep.endpoint_id)
                self.server.drop_queued_speech(ep)
                await self.server.speak(ep, "Sorry, that took too long.", is_reply=False)
                ep.turn_interrupted = True  # whatever the agent says later is dropped
                await self.on_interrupt(ep)
                await self.server.turn_finished(ep, turn_token)

        self._watchdogs[ep.endpoint_id] = asyncio.get_running_loop().create_task(_watch())

    def said_anything(self, chat_id: str) -> bool:
        """Whether this turn's reply has started: spoken audio, or reply text waiting to be spoken.
        Tool cues don't count."""
        ep = self.server.get(chat_id)
        return ep is not None and (ep.turn_audio or bool(ep.turn_texts))

    def request_end(self, chat_id: str) -> bool:
        """``end_conversation`` tool: hang up once the current reply has been spoken."""
        ep = self.server.get(chat_id)
        if ep is None or not ep.session_active:
            return False
        ep.end_requested = True
        return True

    def tool_cue(self, chat_id: str, tool_name: str) -> bool:
        """``on_tool_start`` (any thread): say this tool's short cue once per turn. True if this
        adapter owns the speaker."""
        ep = self.server.get(chat_id)
        if ep is None or self._loop is None:
            return False
        if self._cues is None or ep.turn_token is None:
            return True
        from .cues import cue_for
        phrase = cue_for(self._cues, tool_name).strip()
        if not phrase or phrase in ep.turn_cues:
            return True
        ep.turn_cues.add(phrase)
        token = ep.turn_token
        asyncio.run_coroutine_threadsafe(self.server.say_cue(ep, phrase, token), self._loop)
        return True

    def _fixed_phrases_extra(self) -> set[str]:
        if self._cues is None:
            return set()
        from .cues import all_phrases
        return all_phrases(self._cues)

    def user_closed(self, chat_id: str) -> bool:
        """The current turn's message only closed the conversation ("thanks, that's all")."""
        ep = self.server.get(chat_id)
        return ep is not None and ep.session_active and ep.closing_turn

    def cancel_end(self, chat_id: str) -> bool:
        """Undo ``request_end`` for the current turn (the reply ended with a question)."""
        ep = self.server.get(chat_id)
        if ep is None or not ep.end_requested:
            return False
        ep.end_requested = False
        return True

    # ── turn completion ─────────────────────────────────────────────────────

    async def on_processing_complete(self, event: MessageEvent, outcome) -> None:
        ep = self.server.find_by_thread(event.source.chat_id, event.source.thread_id)
        if ep is None:
            return
        watchdog = self._watchdogs.pop(ep.endpoint_id, None)
        if watchdog is not None:
            watchdog.cancel()
        await self.server.turn_finished(ep, event.message_id)

    # ── outbound ────────────────────────────────────────────────────────────

    def _should_auto_tts_for_chat(self, chat_id: str) -> bool:
        return True  # a speaker has no screen: every reply is spoken

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        ep = self.server.get(chat_id)
        if ep is None:
            return SendResult(success=False, error=f"Speaker or phone line {chat_id!r} is not connected")
        thread_id = (metadata or {}).get("thread_id")
        # A cron job's output (job_id) is always an announcement, even though it carries the thread
        # of the conversation that scheduled it: that conversation is long over by then.
        if thread_id and not (metadata or {}).get("job_id"):
            # Text belonging to a conversation: the reply itself (spoken by auto-TTS; kept as a
            # fallback in case no audio is produced), or late text for a conversation that ended.
            current = self.server.find_by_thread(chat_id, thread_id)
            if current is not None:
                self.server.note_reply_text(current, _plain(content))
            return SendResult(success=True, message_id=thread_id)
        # No conversation: a notification (cron job, send_message). Announce it on the speaker,
        # without the header and footer Hermes wraps a cron job's reply in.
        text = _plain(unwrap_cron(content) if (metadata or {}).get("job_id") else content)
        if not text:
            return SendResult(success=True)
        self.server.announce(chat_id, text)
        return SendResult(success=True, message_id=f"announce-{datetime.datetime.now().timestamp()}")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """THNK is sent once when the user stops talking; repeating it would re-beep the Pi client."""

    async def list_channels(self) -> list[dict[str, Any]]:
        """The connected speakers and phone lines, by name, for send_message's target list."""
        return [{"id": ep.endpoint_id, "name": ep.name, "type": "dm"} for ep in self.server.endpoints()]

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        ep = self.server.get(chat_id)
        return {"name": ep.name if ep else chat_id, "type": "dm", "chat_id": chat_id}

    def prepare_tts_text(self, text: str) -> str:
        """The gateway speaks each reply itself (auto-TTS) and hands the speaker only the audio, so the
        text filter that ``send`` applies has to run here too: Hermes' "returned only a silence marker"
        notice after a hang-up, reasoning and text-form hang-ups are never read out. "" means nothing
        to say, which the gateway skips quietly."""
        cleaned = spoken_text(text or "")
        return super().prepare_tts_text(cleaned) if cleaned else ""

    async def play_tts(self, chat_id: str, audio_path: str, **kwargs) -> SendResult:
        ep = self.server.get(chat_id)
        if ep is None:
            return SendResult(success=False, error="Speaker not connected")
        try:
            pcm = await asyncio.to_thread(decode_file_to_pcm, audio_path)
        except Exception as exc:
            return SendResult(success=False, error=str(exc))
        if ep.session_active:
            self.server.queue_speech(ep, pcm)
        return SendResult(success=True)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None, **kwargs) -> SendResult:
        return await self.play_tts(chat_id, audio_path)

    # ── streaming TTS (sentence-by-sentence speech while the reply generates) ──

    def supports_streaming_tts(self, chat_id: str, audio_format: AudioFormat) -> bool:
        return self.server.get(chat_id) is not None

    async def begin_streaming_tts(self, chat_id: str, audio_format: AudioFormat,
                                  metadata: Optional[dict[str, Any]] = None) -> Optional[StreamingTTSHandle]:
        ep = self.server.get(chat_id)
        if ep is None or not ep.session_active:
            return None
        return _IntercomStream(chat_id, audio_format, ep.turn_token)

    async def write_streaming_tts(self, handle: StreamingTTSHandle, chunk: bytes) -> None:
        if handle.aborted:
            return
        ep = self.server.get(handle.chat_id)
        if ep is None or not ep.session_active or ep.turn_token != getattr(handle, "turn_token", None):
            handle.aborted = True  # barge-in, hang-up or a new turn: drop the rest of this reply
            return
        pcm = handle.resampler.feed(chunk)
        if pcm:
            self.server.queue_speech(ep, pcm)
            handle.audible = True

    async def finish_streaming_tts(self, handle: StreamingTTSHandle, *, interrupted: bool = False) -> None:
        if interrupted:
            ep = self.server.get(handle.chat_id)
            if ep is not None:
                self.server.drop_queued_speech(ep)

    async def abort_streaming_tts(self, handle: StreamingTTSHandle, error: Optional[str] = None) -> None:
        handle.aborted = True
