"""Voice barge-in: on an echo-cancelling speaker, talking over a reply stops it and starts the next turn."""

import asyncio
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
P = importlib.import_module(f"{PLUGIN.name}.protocol")
endpointing = importlib.import_module(f"{PLUGIN.name}.endpointing")
server_mod = importlib.import_module(f"{PLUGIN.name}.server")

FRAME = endpointing.VAD_FRAME_SAMPLES  # 100 ms


def loud_vad(frame):
    """Speech wherever the audio is loud."""
    return 1.0 if float(np.abs(frame).mean()) > 0.1 else 0.0


def pcm(level: float, frames: int = 1) -> bytes:
    return (np.full(FRAME * frames, level, np.float32) * 32767).astype(np.int16).tobytes()


SPEECH, QUIET = 0.5, 0.0


# ── protocol and detector ────────────────────────────────────────────────────

def test_helo_features():
    hello = P.parse_helo(json.dumps({"id": "kitchen", "name": "Kitchen",
                                     "features": {"echo_cancelling": True}}).encode())
    assert hello.features == {"echo_cancelling": True}
    assert P.parse_helo(b'{"id": "lounge"}').features == {}
    assert P.parse_helo(b'{"id": "lounge", "features": ["x"]}').features == {}
    assert P.parse_helo(b"atom").features == {}


def _f(level, frames=1):
    return np.full(FRAME * frames, level, np.float32)


def test_detector_needs_unbroken_speech():
    det = endpointing.BargeDetector(loud_vad, threshold=0.8, min_s=0.3)
    assert det.feed(_f(QUIET, 15)) is None
    assert det.feed(_f(SPEECH, 2)) is None
    assert det.feed(_f(QUIET)) is None  # a cough: the run starts again
    assert det.feed(_f(SPEECH, 2)) is None
    heard = det.feed(_f(SPEECH))
    assert heard is not None
    # a second of lead-in plus the three speech frames, ending with the speech
    assert len(heard) == 16000 + 3 * FRAME
    assert heard[-3 * FRAME:].min() == pytest.approx(SPEECH)


def test_detector_keeps_leftover_audio():
    det = endpointing.BargeDetector(loud_vad, threshold=0.8, min_s=0.3)
    heard = det.feed(np.concatenate((_f(SPEECH, 3), np.full(400, SPEECH, np.float32))))
    assert len(heard) == 3 * FRAME
    assert len(det.take_rest()) == 400 and len(det.take_rest()) == 0


# ── end to end over TCP ──────────────────────────────────────────────────────

class Hooks:
    def __init__(self):
        self.server = None
        self.utterances = []  # (audio, token)
        self.interrupts = 0

    async def synthesize(self, text):
        return b"\x01\x00" * 1600

    async def transcribe(self, audio):
        return f"heard {len(audio)}"

    async def on_utterance(self, ep, text, token):
        self.utterances.append((text, token))
        await self.server.speak(ep, "A long reply.")  # and the turn keeps going

    async def on_interrupt(self, ep):
        self.interrupts += 1

    async def on_registry_change(self, ep, online):
        pass


class Speaker:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.frames = []

    async def send(self, tag, payload=b""):
        self.writer.write(P.pack_frame(tag, payload))
        await self.writer.drain()

    async def until(self, tag, timeout=2.0):
        async def _read():
            while True:
                t, _ = await P.read_frame(self.reader)
                self.frames.append(t)
                if t == tag:
                    return
        await asyncio.wait_for(_read(), timeout)

    async def quiet_for(self, seconds=0.3):
        """Frames received in the next ``seconds``."""
        got = []
        try:
            while True:
                t, _ = await asyncio.wait_for(P.read_frame(self.reader), seconds)
                got.append(t)
        except asyncio.TimeoutError:
            return got


async def _setup(features=None, **settings):
    hooks = Hooks()
    srv = server_mod.SatelliteServer(
        hooks, server_mod.ServerSettings(host="127.0.0.1", port=0, slow_notice_s=0, idle_timeout_s=0,
                                         silence_s=0.3, **settings),
        vad_factory=lambda: loud_vad)
    hooks.server = srv
    await srv.start()
    reader, writer = await asyncio.open_connection("127.0.0.1", srv.port)
    spk = Speaker(reader, writer)
    hello = {"id": "kitchen", "name": "Kitchen"}
    if features is not None:
        hello["features"] = features
    await spk.send(P.HELO, json.dumps(hello).encode())
    await spk.send(P.WAKE)
    await spk.until(P.RDY0)
    await spk.send(P.MIC1)
    await spk.send(P.AUD0, pcm(SPEECH, 5) + pcm(QUIET, 5))
    await spk.until(P.TTS0)  # the reply has started
    return srv, hooks, spk


async def _teardown(srv, spk):
    spk.writer.close()
    await srv.stop()


def test_talking_over_the_reply_interrupts_it_and_starts_the_next_turn():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        first_token = hooks.utterances[0][1]
        assert ep.barge is not None
        await spk.send(P.AUD0, pcm(QUIET, 3) + pcm(SPEECH, 2))  # not yet
        assert P.HUSH not in await spk.quiet_for(0.2)
        await spk.send(P.AUD0, pcm(SPEECH, 1))
        await spk.until(P.HUSH)
        assert hooks.interrupts == 1 and ep.barged
        # The interrupted turn finishing late must not reopen the mic mid-sentence...
        await spk.send(P.AUD0, pcm(SPEECH, 3))
        await srv.turn_finished(ep, first_token)
        await spk.until(P.RDY0)
        await spk.send(P.MIC1)  # ...and the speaker's MIC1 must not throw the words away
        await spk.send(P.AUD0, pcm(SPEECH, 2) + pcm(QUIET, 5))
        await spk.until(P.THNK)
        await spk.until(P.TTS0)
        assert len(hooks.utterances) == 2 and ep.cut_in  # the adapter tags the message
        # the 3 quiet frames before it (all the lead-in there was), the 3 that triggered it, 3 + 2
        # more, and the 0.4 s of silence that ended it: nothing the person said was lost
        assert hooks.utterances[1][0] == f"heard {15 * FRAME}"
        assert not ep.barged
        await _teardown(srv, spk)
    asyncio.run(run())


def test_words_ending_before_the_old_turn_detach_it():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        first_token = hooks.utterances[0][1]
        await spk.send(P.AUD0, pcm(SPEECH, 4))
        await spk.until(P.HUSH)
        await spk.send(P.AUD0, pcm(QUIET, 5))
        await spk.until(P.THNK)
        await spk.until(P.TTS0)
        assert len(hooks.utterances) == 2
        await srv.turn_finished(ep, first_token)  # late: ignored
        assert P.RDY0 not in await spk.quiet_for(0.2)
        assert ep.turn_token == hooks.utterances[1][1]
        await _teardown(srv, spk)
    asyncio.run(run())


@pytest.mark.parametrize("features,setting", [
    (None, True),                          # older speaker: button only
    ({"echo_cancelling": False}, True),
    ({"echo_cancelling": True}, False),    # turned off in config
    ({"echo_cancelling": True}, ("lounge",)),
])
def test_no_voice_barge_in(features, setting):
    async def run():
        srv, hooks, spk = await _setup(features, voice_barge_in=setting)
        assert srv.get("kitchen").barge is None
        await spk.send(P.AUD0, pcm(SPEECH, 10))
        assert P.HUSH not in await spk.quiet_for(0.3)
        assert hooks.interrupts == 0
        await spk.send(P.INT0)  # the button still works
        await asyncio.sleep(0.1)
        assert hooks.interrupts == 1 and srv.get("kitchen").cut_in
        await _teardown(srv, spk)
    asyncio.run(run())


def test_listed_speaker_gets_voice_barge_in():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True}, voice_barge_in=("kitchen",))
        await spk.send(P.AUD0, pcm(SPEECH, 3))
        await spk.until(P.HUSH)
        await _teardown(srv, spk)
    asyncio.run(run())


def test_noise_that_triggers_it_goes_back_to_listening():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")

        async def nothing(audio):
            return ""
        hooks.transcribe = nothing
        await spk.send(P.AUD0, pcm(SPEECH, 3) + pcm(QUIET, 5))
        await spk.until(P.HUSH)
        await spk.until(P.THNK)
        await spk.until(P.RDY0)  # nothing usable: listen again
        assert not ep.barged and ep.turn_token is None and len(hooks.utterances) == 1
        await _teardown(srv, spk)
    asyncio.run(run())


def test_barge_in_after_the_agent_finished_while_the_speaker_still_plays():
    """The usual case: speech is made faster than it plays, so the turn ends long before the speaker
    stops talking. Listening carries on until the speaker's MIC1 says playback is done."""
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        await srv.turn_finished(ep, hooks.utterances[0][1])
        await spk.until(P.RDY0)  # the speaker is still playing the reply
        await spk.send(P.AUD0, pcm(SPEECH, 3))
        await spk.until(P.HUSH)
        assert hooks.interrupts == 1 and ep.barged
        await spk.send(P.MIC1)  # playback flushed, so it goes straight to listening
        await spk.send(P.AUD0, pcm(SPEECH, 2) + pcm(QUIET, 5))
        await spk.until(P.THNK)
        await spk.until(P.TTS0)
        assert len(hooks.utterances) == 2 and not ep.barged
        await _teardown(srv, spk)
    asyncio.run(run())


def test_listening_over_the_reply_stops_at_mic1():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        await srv.turn_finished(ep, hooks.utterances[0][1])
        await spk.until(P.RDY0)
        await spk.send(P.AUD0, pcm(SPEECH, 2))  # not enough
        await spk.send(P.MIC1)  # the reply finished playing
        await asyncio.sleep(0.05)
        assert not ep.playing and ep.listening
        await spk.send(P.AUD0, pcm(SPEECH, 4) + pcm(QUIET, 5))  # an ordinary next turn
        await spk.until(P.THNK)
        assert P.HUSH not in spk.frames and hooks.interrupts == 0
        await _teardown(srv, spk)
    asyncio.run(run())


def test_summary_reports_what_it_heard():
    det = endpointing.BargeDetector(lambda f: 0.6, threshold=0.8, min_s=0.3)
    det.feed(_f(SPEECH, 10))
    assert det.summary() == ("1.0 s of mic audio, peak speech 0.60, longest run 0 ms at 0.80 "
                             "(needs 300 ms)")


def test_talking_over_the_goodbye_cancels_the_hang_up():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        ep.end_requested = True  # the agent hung up with this reply
        await srv.turn_finished(ep, hooks.utterances[0][1])
        assert P.CLOS not in await spk.quiet_for(0.1)  # not while the goodbye is still playing
        await spk.send(P.AUD0, pcm(SPEECH, 3))
        await spk.until(P.HUSH)
        await spk.send(P.AUD0, pcm(SPEECH, 2) + pcm(QUIET, 5))
        await spk.until(P.THNK)
        await spk.until(P.TTS0)
        assert len(hooks.utterances) == 2 and ep.session_active
        assert P.CLOS not in await spk.quiet_for(1.0)
        await _teardown(srv, spk)
    asyncio.run(run())


def test_the_hang_up_waits_for_the_goodbye_to_play():
    async def run():
        srv, hooks, spk = await _setup({"echo_cancelling": True})
        ep = srv.get("kitchen")
        ep.end_requested = True
        ep.play_until += 0.4  # a longer goodbye
        await srv.turn_finished(ep, hooks.utterances[0][1])
        assert P.CLOS not in await spk.quiet_for(0.5)
        await spk.until(P.CLOS)
        assert not ep.session_active
        await _teardown(srv, spk)
    asyncio.run(run())


def test_speakers_without_voice_barge_in_hang_up_at_once():
    async def run():
        srv, hooks, spk = await _setup(None)
        ep = srv.get("kitchen")
        ep.end_requested = True
        await srv.turn_finished(ep, hooks.utterances[0][1])
        await spk.until(P.CLOS, timeout=0.2)
        await _teardown(srv, spk)
    asyncio.run(run())


def test_talking_over_the_greeting_becomes_the_first_message():
    async def run():
        hooks = Hooks()
        srv = server_mod.SatelliteServer(
            hooks, server_mod.ServerSettings(host="127.0.0.1", port=0, slow_notice_s=0, idle_timeout_s=0,
                                             silence_s=0.3),
            vad_factory=lambda: loud_vad)
        hooks.server = srv
        await srv.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", srv.port)
        spk = Speaker(reader, writer)
        await spk.send(P.HELO, json.dumps({"id": "kitchen", "features": {"echo_cancelling": True}}).encode())
        await spk.send(P.WAKE)
        await spk.until(P.TTS0)  # "I'm here", and they're already talking
        await spk.send(P.AUD0, pcm(SPEECH, 3))
        await spk.until(P.HUSH)
        ep = srv.get("kitchen")
        assert ep.barged and not ep.cut_in  # nothing was interrupted but a hello
        if P.RDY0 not in spk.frames:  # usually already sent: the greeting is queued in one go
            await spk.until(P.RDY0)
        await spk.send(P.MIC1)
        await spk.send(P.AUD0, pcm(SPEECH, 2) + pcm(QUIET, 5))
        await spk.until(P.THNK)
        await spk.until(P.TTS0)
        assert len(hooks.utterances) == 1 and hooks.interrupts == 1
        await _teardown(srv, spk)
    asyncio.run(run())


def test_greeting_not_listened_over_without_echo_cancelling():
    async def run():
        hooks = Hooks()
        srv = server_mod.SatelliteServer(
            hooks, server_mod.ServerSettings(host="127.0.0.1", port=0, slow_notice_s=0, idle_timeout_s=0),
            vad_factory=lambda: loud_vad)
        hooks.server = srv
        await srv.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", srv.port)
        spk = Speaker(reader, writer)
        await spk.send(P.HELO, b'{"id": "kitchen"}')
        await spk.send(P.WAKE)
        await spk.until(P.RDY0)
        await spk.send(P.AUD0, pcm(SPEECH, 5))
        assert P.HUSH not in await spk.quiet_for(0.2)
        assert not srv.get("kitchen").playing
        await _teardown(srv, spk)
    asyncio.run(run())
