"""Voice activity detection: Silero VAD (v4 ONNX, numpy only), with an energy fallback.

Ported from Supernova's ``interfaces/vad.py``. Silero keeps LSTM state between calls, so each
speaker listening window gets a fresh detector (``reset()``).
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from .protocol import SAMPLE_RATE

logger = logging.getLogger(__name__)

SILERO_URL = "https://github.com/snakers4/silero-vad/raw/v4.0/files/silero_vad.onnx"
# Supernova's cache path: reused when present so a Jetson that ran Supernova needs no download.
_SUPERNOVA_CACHE = Path("~/.cache/whisper-live/silero_vad.onnx").expanduser()
_OWN_CACHE = Path("~/.cache/hermes-supernova-intercom/silero_vad_v4.onnx").expanduser()


def _ensure_model(model_path: Optional[str]) -> Path:
    if model_path:
        path = Path(model_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Silero VAD model not found at {path}")
        return path
    for candidate in (_OWN_CACHE, _SUPERNOVA_CACHE):
        if candidate.exists():
            return candidate
    _OWN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _OWN_CACHE.with_suffix(".part")
    logger.info("Downloading Silero VAD model to %s", _OWN_CACHE)
    with urllib.request.urlopen(SILERO_URL, timeout=60) as resp, open(tmp, "wb") as out:
        out.write(resp.read())
    os.replace(tmp, _OWN_CACHE)
    return _OWN_CACHE


class SileroVAD:
    """Stateful Silero v4 ONNX wrapper. ``__call__`` returns the speech probability of a chunk."""

    def __init__(self, model_path: Optional[str] = None):
        import onnxruntime  # faster-whisper already pulls this in on a Hermes install

        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(_ensure_model(model_path)), providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        x = chunk.reshape(1, -1).astype(np.float32)
        out, self._h, self._c = self._session.run(None, {
            "input": x, "h": self._h, "c": self._c, "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        return float(out[0, 0])


class EnergyVAD:
    """RMS threshold detector, used when onnxruntime or the Silero model is unavailable.
    Returns a pseudo-probability so it can share the Silero threshold logic."""

    def __init__(self, rms_threshold: float = 0.02):
        self.rms_threshold = rms_threshold

    def reset(self) -> None:
        pass

    def __call__(self, chunk: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) if chunk.size else 0.0
        return min(1.0, 0.5 * rms / self.rms_threshold)


def make_vad(engine: str = "silero", model_path: Optional[str] = None):
    """Build a detector; ``engine`` is ``silero`` (falls back to energy on failure) or ``energy``."""
    if engine == "energy":
        return EnergyVAD()
    try:
        return SileroVAD(model_path)
    except Exception as exc:  # missing onnxruntime, no network for the first download, bad file
        logger.warning("Silero VAD unavailable (%s); falling back to energy VAD", exc)
        return EnergyVAD()
