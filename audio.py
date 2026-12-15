"""Audio helpers: format conversion to the speakers' 16 kHz mono int16 wire format."""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import wave
from typing import Optional

import numpy as np

from .protocol import SAMPLE_RATE

logger = logging.getLogger(__name__)


def pcm_to_float(pcm: bytes) -> np.ndarray:
    """int16 little-endian bytes -> float32 in [-1, 1]."""
    usable = len(pcm) - (len(pcm) % 2)
    return np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _to_mono_float(pcm: bytes, channels: int, sample_width: int) -> np.ndarray:
    if sample_width == 2:
        usable = len(pcm) - (len(pcm) % (2 * channels))
        audio = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        usable = len(pcm) - (len(pcm) % (4 * channels))
        audio = np.frombuffer(pcm[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
    elif sample_width == 1:  # unsigned 8-bit
        usable = len(pcm) - (len(pcm) % channels)
        audio = (np.frombuffer(pcm[:usable], dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sample_width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


class StreamResampler:
    """Stateful linear resampler for PCM arriving in arbitrary chunks.

    Keeps the fractional read position and the previous chunk's last sample, so chunk
    boundaries don't click. Linear interpolation is plenty for speech going to a small speaker.
    """

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE, channels: int = 1,
                 sample_width: int = 2):
        self.src_rate, self.dst_rate = int(src_rate), int(dst_rate)
        self.channels, self.sample_width = int(channels), int(sample_width)
        self._step = self.src_rate / self.dst_rate
        self._pos = 0.0  # next output sample's position, in source samples, relative to _prev
        self._prev: Optional[float] = None
        self._carry = b""  # partial frame bytes from the previous chunk

    def feed(self, pcm: bytes) -> bytes:
        frame = self.channels * self.sample_width
        pcm = self._carry + pcm
        cut = len(pcm) - (len(pcm) % frame)
        pcm, self._carry = pcm[:cut], pcm[cut:]
        if not pcm:
            return b""
        audio = _to_mono_float(pcm, self.channels, self.sample_width)
        if self.src_rate == self.dst_rate:
            return float_to_pcm(audio)
        # Prepend the previous chunk's last sample so interpolation spans the boundary.
        if self._prev is None:
            src = audio
        else:
            src = np.concatenate(([self._prev], audio))
        if len(src) < 2:
            self._prev = float(src[-1])
            return b""
        last = len(src) - 1
        positions = np.arange(self._pos, last, self._step)
        out = np.interp(positions, np.arange(len(src)), src) if len(positions) else np.zeros(0, np.float32)
        # Carry the position into the next chunk, where index 0 will be this chunk's last sample.
        self._pos = (positions[-1] + self._step - last) if len(positions) else self._pos - last
        self._prev = float(src[-1])
        return float_to_pcm(out.astype(np.float32))


def resample_pcm(pcm: bytes, src_rate: int, channels: int = 1, sample_width: int = 2) -> bytes:
    """One-shot conversion of a whole buffer to 16 kHz mono int16."""
    return StreamResampler(src_rate, SAMPLE_RATE, channels, sample_width).feed(pcm)


def _decode_wav(path: str) -> Optional[bytes]:
    try:
        with wave.open(path, "rb") as wf:
            if wf.getcomptype() != "NONE":
                return None
            frames = wf.readframes(wf.getnframes())
            return resample_pcm(frames, wf.getframerate(), wf.getnchannels(), wf.getsampwidth())
    except (wave.Error, EOFError, OSError):
        return None


def decode_file_to_pcm(path: str, timeout: float = 60.0) -> bytes:
    """Decode any audio file Hermes TTS can produce (wav, mp3, ogg/opus, flac) to wire PCM.

    Uses ffmpeg when present (Hermes already depends on it for voice); plain PCM WAV is handled
    without it.
    """
    if path.lower().endswith(".wav"):
        pcm = _decode_wav(path)
        if pcm is not None:
            return pcm
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            from speech.transcription.audio import _find_ffmpeg_binary  # Hermes' own lookup
            ffmpeg = _find_ffmpeg_binary()
        except Exception:
            ffmpeg = None
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg is needed to decode {path!r} for the speaker")
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-i", path,
         "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        capture_output=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed decoding audio: {proc.stderr.decode(errors='replace')[:300]}")
    return proc.stdout


def pcm_to_wav_bytes(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()

