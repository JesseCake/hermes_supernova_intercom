"""Voice ID tests. Unit tests need only numpy; the end-to-end test also needs sherpa-onnx, a model and
real recordings, given by environment variables (it is skipped without them):

    VOICEID_TEST_AUDIO=~/recordings          <person>_<n>.wav files, two or more people, 2+ files each
    VOICEID_TEST_MODEL=~/models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
    VOICEID_TEST_VAD=~/.cache/whisper-live/silero_vad.onnx   (optional: real Silero instead of energy VAD)

Run from the folder that contains the plugin:  python -m pytest <plugin dir>/tests
"""

from __future__ import annotations

import asyncio
import collections
import importlib
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
pkg = importlib.import_module(PLUGIN.name)
voiceid = importlib.import_module(f"{PLUGIN.name}.voiceid")
enrol = importlib.import_module(f"{PLUGIN.name}.enrol")
server_mod = importlib.import_module(f"{PLUGIN.name}.server")
P = importlib.import_module(f"{PLUGIN.name}.protocol")

SR = 16000


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


# ── unit tests ────────────────────────────────────────────────────────────────


def test_person_id():
    assert voiceid.person_id_for("Jesse") == "jesse"
    assert voiceid.person_id_for(" Mary  Jane ") == "mary-jane"
    with pytest.raises(ValueError):
        voiceid.person_id_for("!!")


def test_store_round_trip_and_change_detection(tmp_path):
    store = voiceid.VoiceStore(tmp_path)
    a = voiceid.Person("jesse", "Jesse", "campplus", [unit([1, 0, 0]), unit([1, 0.1, 0])])
    store.save(a, sources=[{"source": "enrol"}] * 2)
    got = store.get("jesse")
    assert got.name == "Jesse" and len(got.prints) == 2 and np.allclose(got.prints[0], [1, 0, 0])
    # another process (the CLI) rewrites the file: the cached copy is refreshed
    time.sleep(0.01)
    store2 = voiceid.VoiceStore(tmp_path)
    store2.save(voiceid.Person("jesse", "Jesse", "campplus", [unit([0, 1, 0])]))
    os.utime(tmp_path / "jesse.json", (time.time() + 5, time.time() + 5))
    assert len(store.get("jesse").prints) == 1
    assert store.remove("jesse") and store.get("jesse") is None


def test_best_match_needs_threshold_and_margin():
    jesse = voiceid.Person("jesse", "Jesse", "m", [unit([1, 0, 0])] * 3)
    dean = voiceid.Person("dean", "Dean", "m", [unit([0, 1, 0])] * 3)
    found, cand = voiceid.best_match(unit([1, 0.2, 0]), [jesse, dean], 0.35, 0.08)
    assert found.person_id == "jesse" and found.margin > 0.5
    found, cand = voiceid.best_match(unit([1, 1, 0]), [jesse, dean], 0.35, 0.08)
    assert found is None and cand is not None          # equally close to both: unknown
    found, _ = voiceid.best_match(unit([0, 0, 1]), [jesse, dean], 0.35, 0.08)
    assert found is None                               # a stranger


def test_speaker_track_is_sticky():
    j = voiceid.Match("jesse", "Jesse", 0.6, 0.3)
    d_weak = voiceid.Match("dean", "Dean", 0.4, 0.1)
    d_strong = voiceid.Match("dean", "Dean", 0.65, 0.3)
    t = voiceid.SpeakerTrack()
    assert t.update(None, 1.0) is None
    assert t.update(j, 2.0) is j
    assert t.update(None, 0.5) is j                    # unclear: still Jesse
    assert t.update(d_weak, 2.0) is j                  # weak evidence for someone else: keep
    assert t.update(d_strong, 0.8) is j                # strong but too short: keep
    assert t.update(d_strong, 2.0) is d_strong         # strong and long enough: switch


def test_enrol_handoff(tmp_path):
    req = enrol.post_request(tmp_path, "Jesse", "jesse", speaker="kitchen", wait_s=60)
    assert enrol.claim(tmp_path, "studio", "Studio Speaker") is None      # another speaker
    got = enrol.claim(tmp_path, "kitchen-1", "Kitchen")
    assert got is not None and got.id == req.id and got.name == "Jesse"
    assert enrol.claim(tmp_path, "kitchen-1", "Kitchen") is None         # claimed only once
    enrol.report(tmp_path, req.id, "recording", speech_s=3.0)
    assert enrol.read_status(tmp_path, req.id)["speech_s"] == 3.0
    assert not enrol.cancelled(tmp_path, req.id)
    enrol.cancel(tmp_path, req.id)
    assert enrol.cancelled(tmp_path, req.id)
    enrol.cleanup(tmp_path, req.id)
    assert not list(tmp_path.glob(f"{req.id}*"))


def test_enrol_request_expires(tmp_path):
    enrol.post_request(tmp_path, "Jesse", "jesse", wait_s=-1)
    assert enrol.claim(tmp_path, "kitchen", "Kitchen") is None
    assert not (tmp_path / "request.json").exists()


def test_speech_seconds_ignores_silence():
    t = np.arange(SR * 2) / SR
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([np.zeros(SR, np.float32), tone, np.zeros(SR, np.float32)])
    assert 1.7 <= voiceid.speech_seconds(audio) <= 2.3


# ── end to end through the real server, over TCP ───────────────────────────────

AUDIO_DIR = os.environ.get("VOICEID_TEST_AUDIO")
MODEL = os.environ.get("VOICEID_TEST_MODEL")
needs_data = pytest.mark.skipif(not (AUDIO_DIR and MODEL), reason="set VOICEID_TEST_AUDIO and VOICEID_TEST_MODEL")


def load(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def recordings():
    files = collections.defaultdict(list)
    for f in sorted(Path(AUDIO_DIR).expanduser().glob("*_*.wav")):
        files[f.stem.split("_", 1)[0].lower()].append(f)
    return {p: fs for p, fs in files.items() if len(fs) >= 2}


class Hooks:
    def __init__(self):
        self.turns = []  # (text, person id or None)
        self.spoken = []

    async def synthesize(self, text):
        self.spoken.append(text)
        return np.zeros(160, np.int16).tobytes()

    async def transcribe(self, audio):
        return "hello there"

    async def on_utterance(self, ep, text, token):
        self.turns.append((text, ep.person.person_id if ep.person else None))
        await self.server.turn_finished(ep, token)

    async def on_interrupt(self, ep):
        pass

    async def on_registry_change(self, ep, online):
        pass


class FakeSpeaker:
    """Speaks the speaker side of the protocol: wake, then stream utterances as AUD0 when the
    server says RDY0, with silence after each so the server's VAD ends the utterance."""

    def __init__(self, port, sat_id, name):
        self.port, self.id, self.name = port, sat_id, name

    async def __aenter__(self):
        self.r, self.w = await asyncio.open_connection("127.0.0.1", self.port)
        self.send(P.HELO, json.dumps({"id": self.id, "name": self.name}).encode())
        await asyncio.sleep(0.3)
        return self

    async def __aexit__(self, *exc):
        self.w.close()

    def send(self, tag, payload=b""):
        self.w.write(P.pack_frame(tag, payload))

    async def expect(self, *tags, timeout=30.0):
        """Read frames until one of ``tags`` arrives; returns it."""
        deadline = time.monotonic() + timeout
        while True:
            tag, _ = await asyncio.wait_for(P.read_frame(self.r), max(0.1, deadline - time.monotonic()))
            if tag in tags:
                return tag

    async def say(self, audio):
        """One utterance (call after RDY0): open the mic, stream speech then silence, wait for THNK."""
        self.send(P.MIC1)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        pcm += np.zeros(int(SR * 1.5), np.int16).tobytes()
        for i in range(0, len(pcm), 3200):
            self.send(P.AUD0, pcm[i:i + 3200])
        await self.w.drain()
        await self.expect(P.THNK)


def chunks(x, seconds):
    n = int(seconds * SR)
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n)]


@needs_data
def test_enrol_then_identify_over_tcp(tmp_path):
    asyncio.run(_enrol_then_identify(tmp_path))


async def _enrol_then_identify(tmp_path):
    vad_path = os.environ.get("VOICEID_TEST_VAD")
    vadmod = importlib.import_module(f"{PLUGIN.name}.vad")
    vad_factory = (lambda: vadmod.SileroVAD(vad_path)) if vad_path else (lambda: vadmod.EnergyVAD())
    people = recordings()
    assert len(people) >= 2, "need two people"
    service = voiceid.VoiceService(tmp_path / "supernova_intercom", model_path=MODEL)
    hooks = Hooks()
    settings = server_mod.ServerSettings(host="127.0.0.1", port=0, idle_timeout_s=20, slow_notice_s=0,
                                         max_utterance_s=12)
    srv = server_mod.IntercomServer(hooks, settings, vad_factory=vad_factory, voice=service)
    hooks.server = srv
    await srv.start()
    try:
        # enrol everyone from their FIRST recording, through the "kitchen" speaker
        for person, files in people.items():
            name = person.capitalize()
            req = enrol.post_request(service.enrol_dir, name, person, wait_s=30)
            async with FakeSpeaker(srv.port, "kitchen", "Kitchen") as sat:
                sat.send(P.WAKE)
                audio = load(files[0])
                pieces = chunks(audio, 6.0)
                tag = await sat.expect(P.RDY0, P.CLOS)
                while tag == P.RDY0:
                    if not pieces:
                        # the recording ran out before the target amount of speech: finish with what we have
                        service.enrol_target_s = 1.0
                        pieces = [audio[: SR * 3]]
                    await sat.say(pieces.pop(0))
                    tag = await sat.expect(P.RDY0, P.CLOS)
            st = enrol.read_status(service.enrol_dir, req.id)
            assert st["state"] == "done", st
            print(f"enrolled {name}: {st}")
            service.enrol_target_s = voiceid.ENROL_TARGET_S
        assert {p.id for p in service.voice.people()} == set(people)
        assert not hooks.turns, "enrolment audio must never reach the agent"

        # identify: a fresh wake per person, utterances from their OTHER recordings ("other speakers")
        results = collections.Counter()
        for person, files in people.items():
            async with FakeSpeaker(srv.port, "studio", "Studio") as sat:
                sat.send(P.WAKE)
                for f in files[1:]:
                    for piece in chunks(load(f), 2.0)[:4]:
                        before = len(hooks.turns)
                        await sat.expect(P.RDY0)
                        await sat.say(piece)
                        await asyncio.sleep(0.1)
                        for _ in range(100):
                            if len(hooks.turns) > before:
                                break
                            await asyncio.sleep(0.05)
                        got = hooks.turns[-1][1]
                        results["right" if got == person else "unknown" if got is None else "WRONG"] += 1
                sat.send(P.BYE0)
        print(f"identification over TCP: {dict(results)}")
        assert results["WRONG"] == 0
        assert results["right"] >= 0.9 * sum(results.values())
    finally:
        await srv.stop()
