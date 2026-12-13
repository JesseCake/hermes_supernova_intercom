"""Speech-to-text for the speakers: NVIDIA Parakeet (sherpa-onnx) or Hermes' own Whisper.

Parakeet TDT 110M transcribes a short command in about 0.1 s on a Jetson Orin NX CPU, where Whisper
base.en takes about 1.1 s (Whisper always encodes a 30 s window; Parakeet only what was said). On
real satellite recordings the two were about as accurate (see README, "Speech-to-text").

Configured under ``platforms.supernova_satellite.extra.stt``::

    stt:
      engine: parakeet          # or whisper (Hermes' stt.local settings)
      words: [Dean, Chudney]    # names and words to listen for; used by either engine
      words_boost: 1.5          # Parakeet only: how hard to push towards them

The words list biases Parakeet's beam search towards those spellings (its "hotwords"); for Whisper
it becomes the transcription prompt. Boosts much above 2 make Parakeet hear the words everywhere.

The model is downloaded on first use (or by ``satellite setup``) into
``~/.cache/hermes-supernova-satellite/`` and checked against pinned checksums. Parakeet is
NVIDIA's, under CC-BY-4.0.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tarfile
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CACHE_DIR = Path("~/.cache/hermes-supernova-satellite").expanduser()

ENGINES = ("parakeet", "whisper")
DEFAULT_ENGINE = "parakeet"
DEFAULT_BOOST = 1.5
MAX_BOOST = 4.0

PARAKEET_NAME = "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
PARAKEET_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                f"{PARAKEET_NAME}.tar.bz2")
PARAKEET_SHA256 = "f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b"
PARAKEET_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")

# The word-piece vocabulary the words list is spelled with. sherpa-onnx's conversion leaves it out,
# so it comes from NVIDIA's own model package, whose first members are the tokenizer files: reading
# stops there, a few hundred KB into the 459 MB download.
VOCAB_URL = "https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo"
VOCAB_MEMBER_SUFFIX = "_tokenizer.vocab"
VOCAB_SHA256 = "1bb9b52a1d2c3a6c6a4d6e9256a3152b78e0f1f4cdd32f235e9597436313e552"
VOCAB_FILE = "bpe.vocab"


# ── settings ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SttSettings:
    engine: str = DEFAULT_ENGINE
    words: tuple[str, ...] = ()
    words_boost: float = DEFAULT_BOOST
    threads: int = 4


def settings_from_extra(extra: dict) -> SttSettings:
    """``platforms.supernova_satellite.extra.stt``. Anything unusable falls back to the default,
    with a warning, rather than stopping the speakers."""
    cfg = extra.get("stt") if isinstance(extra, dict) else None
    if isinstance(cfg, str):
        cfg = {"engine": cfg}
    if not isinstance(cfg, dict):
        return SttSettings()
    engine = str(cfg.get("engine") or DEFAULT_ENGINE).strip().lower()
    if engine not in ENGINES:
        logger.warning("Supernova satellites: unknown stt.engine %r (use %s); using %s",
                       engine, " or ".join(ENGINES), DEFAULT_ENGINE)
        engine = DEFAULT_ENGINE
    raw = cfg.get("words") or ()
    if isinstance(raw, str):
        raw = raw.split(",")
    words: list[str] = []
    for w in raw if isinstance(raw, (list, tuple)) else ():
        w = " ".join(str(w).split())
        if w and w.lower() not in (x.lower() for x in words):
            words.append(w)
    try:
        boost = float(cfg.get("words_boost", DEFAULT_BOOST))
    except (TypeError, ValueError):
        boost = DEFAULT_BOOST
    boost = min(max(boost, 0.0), MAX_BOOST)
    try:
        threads = max(1, int(cfg.get("threads", 4)))
    except (TypeError, ValueError):
        threads = 4
    return SttSettings(engine=engine, words=tuple(words), words_boost=boost, threads=threads)


def whisper_prompt(words: tuple[str, ...]) -> str:
    """The words list as a Whisper prompt: Whisper favours spellings it has just "seen"."""
    return ", ".join(words) + "." if words else ""


# ── model files ──────────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_dir() -> Path:
    return CACHE_DIR / PARAKEET_NAME


def model_ready() -> bool:
    d = model_dir()
    return all((d / f).is_file() for f in PARAKEET_FILES) and (d / VOCAB_FILE).is_file()


def _download(url: str, dest: Path, sha256: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".download-")
    os.close(fd)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            while block := resp.read(1 << 20):
                out.write(block)
        got = _sha256(Path(tmp))
        if got != sha256:
            raise RuntimeError(f"checksum mismatch for {url}: got {got}")
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def _fetch_vocab(dest: Path) -> None:
    with urllib.request.urlopen(VOCAB_URL, timeout=120) as resp, \
            tarfile.open(fileobj=resp, mode="r|") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(VOCAB_MEMBER_SUFFIX) and member.size < 1 << 20:
                data = tar.extractfile(member).read()
                break
            if member.size > 1 << 20:  # reached the weights: the tokenizer files come before them
                raise RuntimeError("tokenizer vocabulary not found in NVIDIA's model package")
        else:
            raise RuntimeError("tokenizer vocabulary not found in NVIDIA's model package")
    got = hashlib.sha256(data).hexdigest()
    if got != VOCAB_SHA256:
        raise RuntimeError(f"checksum mismatch for the Parakeet vocabulary: got {got}")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def ensure_model() -> Path:
    """The Parakeet model folder, downloading (about 110 MB) and verifying it on first use."""
    d = model_dir()
    if model_ready():
        return d
    d.mkdir(parents=True, exist_ok=True)
    if not all((d / f).is_file() for f in PARAKEET_FILES):
        logger.info("downloading the Parakeet speech-to-text model (about 110 MB)")
        archive = CACHE_DIR / f"{PARAKEET_NAME}.tar.bz2"
        _download(PARAKEET_URL, archive, PARAKEET_SHA256)
        try:
            with tarfile.open(archive, "r:bz2") as tar:
                for member in tar.getmembers():
                    name = Path(member.name).name
                    if member.isfile() and name in PARAKEET_FILES:  # only the known files, flattened
                        src = tar.extractfile(member)
                        tmp = d / f".{name}.tmp"
                        with open(tmp, "wb") as out:
                            while block := src.read(1 << 20):
                                out.write(block)
                        os.replace(tmp, d / name)
        finally:
            with contextlib.suppress(FileNotFoundError):
                archive.unlink()
    if not (d / VOCAB_FILE).is_file():
        _fetch_vocab(d / VOCAB_FILE)
    if not model_ready():
        raise RuntimeError(f"the Parakeet model in {d} is incomplete")
    return d


# ── Parakeet ─────────────────────────────────────────────────────────────────


class Parakeet:
    """sherpa-onnx offline recogniser. Loads on first use; one decode at a time."""

    def __init__(self, settings: SttSettings):
        self.settings = settings
        self._rec: Any = None
        self._lock = threading.Lock()

    def _hotwords_file(self, d: Path) -> Optional[str]:
        words = self.settings.words
        if not words or self.settings.words_boost <= 0:
            return None
        body = "\n".join(words) + "\n"
        path = CACHE_DIR / f"hotwords-{hashlib.sha256(body.encode()).hexdigest()[:12]}.txt"
        if not path.is_file():
            path.write_text(body, encoding="utf-8")
        return str(path)

    def load(self) -> None:
        with self._lock:
            if self._rec is not None:
                return
            import sherpa_onnx

            d = ensure_model()
            kw: dict[str, Any] = {}
            hot = self._hotwords_file(d)
            if hot:
                kw = {"decoding_method": "modified_beam_search", "hotwords_file": hot,
                      "hotwords_score": self.settings.words_boost, "modeling_unit": "bpe",
                      "bpe_vocab": str(d / VOCAB_FILE)}
            self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
                joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
                model_type="nemo_transducer", num_threads=self.settings.threads, **kw)
            logger.info("Supernova satellites: Parakeet speech-to-text ready%s",
                        f" (listening for {', '.join(self.settings.words)})" if hot else "")

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()
        with self._lock:
            stream = self._rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.asarray(audio, dtype=np.float32))
            self._rec.decode_stream(stream)
            return stream.result.text.strip()


# ── Whisper words (pre_transcription hook) ───────────────────────────────────

# Utterance files the speakers hand to Hermes' Whisper -> prompt for that file. The hook is global
# (every transcription in the gateway passes through it), so it only touches files listed here.
_WHISPER_PROMPTS: dict[str, str] = {}
_PROMPTS_LOCK = threading.Lock()


def set_whisper_prompt(path: str, prompt: str) -> None:
    if prompt:
        with _PROMPTS_LOCK:
            _WHISPER_PROMPTS[path] = prompt


def clear_whisper_prompt(path: str) -> None:
    with _PROMPTS_LOCK:
        _WHISPER_PROMPTS.pop(path, None)


def pre_transcription(file_path: str = "", prompt: Optional[str] = None, **_: Any) -> Optional[dict]:
    """``pre_transcription`` hook: give a speaker utterance the words list as its Whisper prompt.
    Hermes may transcribe a converted copy, so the original's name is matched too."""
    with _PROMPTS_LOCK:
        mine = _WHISPER_PROMPTS.get(file_path)
        if mine is None:
            stem = Path(file_path).stem
            mine = next((p for f, p in _WHISPER_PROMPTS.items() if Path(f).stem == stem), None)
    if not mine:
        return None
    return {"prompt": f"{prompt} {mine}" if prompt else mine}
