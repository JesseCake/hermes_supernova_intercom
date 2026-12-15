"""Who is speaking: voiceprints recorded through the speakers, matched with a speaker-embedding model.

Knows nothing about Hermes: give it a directory and it keeps one JSON file per person there.

How a match is made:
  * every utterance becomes one embedding (a fixed-length vector describing the voice);
  * each enrolled person has several voiceprints (embeddings from their enrolment recording); a
    person's score is the mean of their best few cosine similarities, which is steadier than the
    single best one;
  * the top person wins only if their score clears ``threshold`` AND beats the runner-up by
    ``margin``; otherwise the speaker is unknown;
  * within one conversation the answer is sticky (``SpeakerTrack``): a short or unclear utterance
    ("yes", "thanks") keeps whoever was identified before, and switching to someone else needs a
    clear match on a longer utterance.

The model runs on CPU through sherpa-onnx, which is downloaded (once, checksum-verified) into
``~/.cache/hermes-supernova-intercom/`` like the Silero VAD model.
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CACHE_DIR = Path("~/.cache/hermes-supernova-intercom").expanduser()
_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"


@dataclass(frozen=True)
class ModelSpec:
    file: str
    sha256: str

    @property
    def url(self) -> str:
        return _RELEASE + self.file


# Chosen by scripts/eval_voiceid.py on real speaker recordings (see README, "Voice ID").
MODELS = {
    "campplus": ModelSpec("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
                          "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"),
}
DEFAULT_MODEL = "campplus"

# Tunable through platforms.supernova_intercom.extra.voice_id; defaults from scripts/eval_voiceid.py on
# two people recorded through three speakers: 97% of 0.8-3 s clips identified, the rest left unknown,
# none given to the wrong person, no stranger accepted (strangers scored at most 0.29).
DEFAULT_THRESHOLD = 0.35   # a person's score must reach this...
DEFAULT_MARGIN = 0.08      # ...and beat the next person by this much
SWITCH_THRESHOLD = 0.50    # mid-conversation, switching to someone else needs this...
MIN_SWITCH_S = 1.2         # ...on an utterance at least this long
MIN_IDENTIFY_S = 0.6       # shorter than this: don't even try, keep whoever it was
TOP_K = 3                  # a person's score: mean of their best TOP_K voiceprint matches

ENROL_CHUNK_S = 3.0        # enrolment audio is cut into chunks of this length...
ENROL_HOP_S = 1.5          # ...overlapping by half; each chunk becomes one voiceprint
ENROL_TARGET_S = 20.0      # speech needed to finish an enrolment
MAX_PRINTS = 60


def person_id_for(name: str) -> str:
    """Stable id for a display name: ``"Jesse"`` -> ``"jesse"``, ``"Mary Jane"`` -> ``"mary-jane"``."""
    pid = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not pid:
        raise ValueError(f"{name!r} has no letters or digits to make an id from")
    return pid


def speech_seconds(audio: np.ndarray, frame_s: float = 0.03) -> float:
    """Rough seconds of voice in ``audio``: frames well above the utterance's noise floor."""
    n = int(frame_s * SAMPLE_RATE)
    if audio.size < n:
        return 0.0
    frames = audio[: audio.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    floor = float(np.percentile(rms, 20))
    loud = rms > max(0.004, floor * 3, float(np.percentile(rms, 95)) * 0.1)
    return float(loud.sum()) * frame_s


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _encode(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode("ascii")


def _decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").astype(np.float32)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


# ── model ───────────────────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_model(name: str = DEFAULT_MODEL, path: Optional[str] = None) -> Path:
    """The model file, downloading and verifying it on first use. ``path`` overrides (no checks)."""
    if path:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"voice ID model not found: {p}")
        return p
    spec = MODELS.get(name)
    if spec is None:
        raise ValueError(f"unknown voice ID model {name!r} (known: {', '.join(MODELS)})")
    target = CACHE_DIR / spec.file
    if target.is_file() and (not spec.sha256 or _sha256(target) == spec.sha256):
        return target
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("downloading voice ID model %s", spec.url)
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, prefix=".download-", suffix=".onnx")
    os.close(fd)
    try:
        with urllib.request.urlopen(spec.url, timeout=120) as resp, open(tmp, "wb") as out:
            while block := resp.read(1 << 20):
                out.write(block)
        got = _sha256(Path(tmp))
        if spec.sha256 and got != spec.sha256:
            raise RuntimeError(f"voice ID model checksum mismatch for {spec.file}: got {got}")
        os.replace(tmp, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
    return target


class Embedder:
    """sherpa-onnx speaker embedding extractor. Thread-safe; loads the model on first use."""

    def __init__(self, model: str = DEFAULT_MODEL, model_path: Optional[str] = None, threads: int = 2):
        self.model, self._model_path, self._threads = model, model_path, threads
        self._ex = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._ex is None:
                import sherpa_onnx

                cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(ensure_model(self.model, self._model_path)), num_threads=self._threads,
                    provider="cpu")
                if not cfg.validate():
                    raise RuntimeError("invalid voice ID model configuration")
                self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        self.load()
        with self._lock:
            stream = self._ex.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(audio, dtype=np.float32))
            stream.input_finished()
            return _unit(self._ex.compute(stream))


# ── voiceprint store ────────────────────────────────────────────────────────────


@dataclass
class Person:
    id: str
    name: str
    model: str
    prints: list = field(default_factory=list)   # unit vectors (np.ndarray)
    meta: dict = field(default_factory=dict)      # created, updated, sources


class VoiceStore:
    """One ``<person id>.json`` per person in ``directory``; safe to read while another process writes."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self._cache: dict[str, tuple[float, Person]] = {}
        self._lock = threading.Lock()

    def _path(self, pid: str) -> Path:
        return self.dir / f"{pid}.json"

    def people(self) -> list[Person]:
        """Every enrolled person, re-reading only files that changed (enrolment from the CLI side)."""
        out = []
        with self._lock:
            seen = set()
            for path in sorted(self.dir.glob("*.json")) if self.dir.is_dir() else []:
                pid = path.stem
                seen.add(pid)
                try:
                    mtime = path.stat().st_mtime
                    cached = self._cache.get(pid)
                    if cached is None or cached[0] != mtime:
                        cached = (mtime, self._read(path))
                        self._cache[pid] = cached
                    out.append(cached[1])
                except (OSError, ValueError, KeyError):
                    logger.warning("unreadable voiceprint file %s", path, exc_info=True)
            for gone in set(self._cache) - seen:
                del self._cache[gone]
        return out

    @staticmethod
    def _read(path: Path) -> Person:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Person(id=data["id"], name=data["name"], model=data["model"],
                      prints=[_unit(_decode(p["vec"])) for p in data.get("prints", [])],
                      meta={k: v for k, v in data.items() if k not in ("id", "name", "model", "prints")})

    def get(self, pid: str) -> Optional[Person]:
        return next((p for p in self.people() if p.id == pid), None)

    def save(self, person: Person, *, sources: Optional[list[dict]] = None) -> Path:
        """Write ``person`` atomically. ``sources`` (one dict per print) is kept alongside the vectors."""
        self.dir.mkdir(parents=True, exist_ok=True)
        prints = person.prints[-MAX_PRINTS:]
        srcs = (sources or [{}] * len(person.prints))[-MAX_PRINTS:]
        data = {"id": person.id, "name": person.name, "model": person.model, **person.meta,
                "updated": _now(),
                "prints": [{"vec": _encode(v), **s} for v, s in zip(prints, srcs)]}
        data.setdefault("created", data["updated"])
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=f".{person.id}-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, self._path(person.id))
        return self._path(person.id)

    def remove(self, pid: str) -> bool:
        try:
            self._path(pid).unlink()
            return True
        except FileNotFoundError:
            return False


# ── matching ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Match:
    person_id: str
    name: str
    score: float
    margin: float   # over the runner-up (score itself when only one person is enrolled)


def score_people(embedding: np.ndarray, people: list[Person], top_k: int = TOP_K) -> list[tuple[Person, float]]:
    """``(person, score)`` best first; a person's score is the mean of their ``top_k`` best matches."""
    scored = []
    for p in people:
        if not p.prints:
            continue
        sims = np.sort(np.stack(p.prints) @ embedding)[::-1]
        scored.append((p, float(np.mean(sims[:top_k]))))
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def best_match(embedding: np.ndarray, people: list[Person], threshold: float = DEFAULT_THRESHOLD,
               margin: float = DEFAULT_MARGIN) -> tuple[Optional[Match], Optional[Match]]:
    """``(accepted match or None, top candidate whatever its score)``."""
    scored = score_people(embedding, people)
    if not scored:
        return None, None
    (top, s1), s2 = scored[0], (scored[1][1] if len(scored) > 1 else 0.0)
    cand = Match(top.id, top.name, s1, s1 - s2)
    return (cand if s1 >= threshold and s1 - s2 >= margin else None), cand


@dataclass
class SpeakerTrack:
    """Who is speaking in one conversation; sticky across short or unclear utterances."""
    current: Optional[Match] = None

    def update(self, found: Optional[Match], seconds: float) -> Optional[Match]:
        if found is None:
            return self.current                       # unclear: keep whoever it was
        if self.current is None or found.person_id == self.current.person_id:
            self.current = found
        elif found.score >= SWITCH_THRESHOLD and seconds >= MIN_SWITCH_S:
            self.current = found                      # clearly someone else now
        return self.current


class VoiceID:
    """Identification and enrolment over one voiceprint directory."""

    def __init__(self, directory: Path, *, model: str = DEFAULT_MODEL, model_path: Optional[str] = None,
                 threshold: float = DEFAULT_THRESHOLD, margin: float = DEFAULT_MARGIN):
        self.store = VoiceStore(directory)
        self.embed = Embedder(model, model_path)
        self.model, self.threshold, self.margin = model, threshold, margin

    def people(self) -> list[Person]:
        usable = [p for p in self.store.people() if p.model == self.model]
        return usable

    def identify(self, audio: np.ndarray) -> tuple[Optional[Match], Optional[Match], float]:
        """``(match or None, top candidate, seconds of speech)`` for one utterance."""
        seconds = speech_seconds(audio)
        people = self.people()
        if not people or seconds < MIN_IDENTIFY_S:
            return None, None, seconds
        found, cand = best_match(self.embed(audio), people, self.threshold, self.margin)
        return found, cand, seconds

    def enrol_prints(self, utterances: list[np.ndarray]) -> list[np.ndarray]:
        """Voiceprints from enrolment audio: overlapping chunks of each utterance (and the whole of
        any utterance too short to chunk)."""
        n, hop = int(ENROL_CHUNK_S * SAMPLE_RATE), int(ENROL_HOP_S * SAMPLE_RATE)
        prints = []
        for audio in utterances:
            if speech_seconds(audio) < 1.0:
                continue
            if audio.size < n:
                prints.append(self.embed(audio))
                continue
            for i in range(0, audio.size - n + 1, hop):
                chunk = audio[i:i + n]
                if speech_seconds(chunk) >= ENROL_CHUNK_S * 0.4:
                    prints.append(self.embed(chunk))
        return prints

    def check_enrolment(self, pid: str, prints: list[np.ndarray]) -> list[str]:
        """Problems worth telling the user about (empty when the recording looks fine)."""
        problems = []
        if len(prints) < 4:
            problems.append("not enough clear speech was recorded")
            return problems
        m = np.stack(prints)
        sims = m @ m.T
        consistency = float((sims.sum() - len(prints)) / (len(prints) * (len(prints) - 1)))
        if consistency < 0.5:
            problems.append(f"the recording doesn't sound like one voice throughout "
                            f"(consistency {consistency:.2f}); was someone else talking?")
        centroid = _unit(m.mean(axis=0))
        for other, score in score_people(centroid, [p for p in self.people() if p.id != pid]):
            if score >= self.threshold + self.margin:
                problems.append(f"this voice is close to {other.name}'s (score {score:.2f}); "
                                f"the two may get mixed up")
        return problems

    def save_person(self, pid: str, name: str, prints: list[np.ndarray], *, endpoint: str = "",
                    replace: bool = True) -> Person:
        existing = self.store.get(pid)
        sources = [{"source": "enrol", "at": _now(), "endpoint": endpoint}] * len(prints)
        if existing is not None and not replace and existing.model == self.model:
            old = self._raw_sources(pid)
            person = Person(pid, name, self.model, existing.prints + prints, existing.meta)
            self.store.save(person, sources=old + sources)
            return person
        person = Person(pid, name, self.model, list(prints), {"created": _now()})
        self.store.save(person, sources=sources)
        return person

    def _raw_sources(self, pid: str) -> list[dict]:
        try:
            data = json.loads(self.store._path(pid).read_text(encoding="utf-8"))
            return [{k: v for k, v in p.items() if k != "vec"} for p in data.get("prints", [])]
        except (OSError, ValueError):
            return []


# ── what the speaker server uses ─────────────────────────────────────────────


@dataclass
class EnrolResult:
    state: str        # "done" or "failed"
    info: dict        # reported to the CLI
    spoken: str       # said on the speaker


class VoiceService:
    """Voice ID plus the enrolment hand-off, for ``server.IntercomServer(voice=...)``.

    ``base`` is the profile's ``supernova_intercom`` folder: voiceprints in ``voices/``, enrolment
    requests in ``enrol/``.
    """

    def __init__(self, base: Path, *, model: str = DEFAULT_MODEL, model_path: Optional[str] = None,
                 threshold: float = DEFAULT_THRESHOLD, margin: float = DEFAULT_MARGIN,
                 enrol_target_s: float = ENROL_TARGET_S):
        from . import enrol as _enrol

        self._enrol = _enrol
        self.base = Path(base)
        self.enrol_dir = self.base / "enrol"  # = enrol.enrol_dir(profile home), as the CLI uses
        self.voice = VoiceID(self.base / "voices", model=model, model_path=model_path,
                             threshold=threshold, margin=margin)
        self.enrol_target_s = enrol_target_s

    # identification
    def new_track(self) -> SpeakerTrack:
        return SpeakerTrack()

    def identify(self, audio: np.ndarray):
        return self.voice.identify(audio)

    def warm(self) -> None:
        """At start-up, in the background: fetch the model if it isn't cached yet (so the first
        enrolment doesn't wait for a download), and load it if anyone is enrolled."""
        ensure_model(self.voice.embed.model, self.voice.embed._model_path)
        if self.voice.people():
            self.voice.embed.load()

    # enrolment
    def claim_enrolment(self, endpoint_id: str, endpoint_name: str):
        return self._enrol.claim(self.enrol_dir, endpoint_id, endpoint_name)

    def report(self, request, state: str, **info) -> None:
        self._enrol.report(self.enrol_dir, request.id, state, **info)

    def cancelled(self, request) -> bool:
        return self._enrol.cancelled(self.enrol_dir, request.id)

    @staticmethod
    def speech_seconds(audio: np.ndarray) -> float:
        return speech_seconds(audio)

    def enrol_intro(self, request) -> str:
        return (f"Hi {request.name}. Let's learn your voice. Talk to me naturally for about "
                f"{int(round(self.enrol_target_s))} seconds. Tell me about your day, or read something "
                f"out loud. I'll tell you when that's enough.")

    def enrol_prompt(self, speech_s: float) -> str:
        return "Nearly there, just a little more." if speech_s >= self.enrol_target_s * 0.6 \
            else "Got it. Keep going."

    def finish_enrolment(self, request, utterances: list, endpoint_id: str) -> EnrolResult:
        prints = self.voice.enrol_prints(utterances)
        problems = self.voice.check_enrolment(request.person_id, prints)
        if len(prints) < 4:
            return EnrolResult("failed", {"error": "; ".join(problems) or "not enough clear speech"},
                               "Sorry, I didn't get enough clear speech. Let's try again later.")
        person = self.voice.save_person(request.person_id, request.name, prints, endpoint=endpoint_id,
                                        replace=request.replace)
        info = {"prints": len(prints), "total_prints": len(person.prints), "warnings": problems}
        return EnrolResult("done", info,
                           f"Thanks, {request.name}. I'll recognise your voice from now on.")
