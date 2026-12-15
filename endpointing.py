"""Utterance endpointing: turns a stream of mic audio into finished utterances.

Same behaviour as Supernova's ``BaseVoiceInterface._process_audio_chunk``: audio is fed to VAD
in 100 ms frames; on voice onset the last second of audio is prepended so the start of the
utterance is never clipped; brief pauses are kept; once silence exceeds ``silence_s`` the
utterance is complete.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .protocol import SAMPLE_RATE

VAD_FRAME_SAMPLES = 1600  # 100 ms at 16 kHz
LOOKBACK_S = 1.0
MIN_UTTERANCE_S = 0.2


class Endpointer:
    def __init__(self, vad: Callable[[np.ndarray], float], threshold: float = 0.5,
                 silence_s: float = 0.7, max_utterance_s: float = 30.0):
        self.vad, self.threshold = vad, threshold
        self.silence_s, self.max_utterance_s = silence_s, max_utterance_s
        self.reset()

    def reset(self) -> None:
        """Forget all audio and VAD state (start of a new listening window)."""
        self._pending = np.zeros(0, np.float32)
        self._lookback = np.zeros(0, np.float32)
        self._frames: list[np.ndarray] = []
        self._samples = 0
        self._silence = 0
        self.recording = False
        reset = getattr(self.vad, "reset", None)
        if callable(reset):
            reset()

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """Feed float32 mono 16 kHz audio. Returns the utterance once it ends, else None."""
        self._pending = np.concatenate((self._pending, chunk.astype(np.float32, copy=False)))
        while len(self._pending) >= VAD_FRAME_SAMPLES:
            frame = self._pending[:VAD_FRAME_SAMPLES]
            self._pending = self._pending[VAD_FRAME_SAMPLES:]
            done = self._step(frame)
            if done is not None:
                return done
        return None

    def _step(self, frame: np.ndarray) -> Optional[np.ndarray]:
        voiced = self.vad(frame) >= self.threshold
        if voiced:
            if not self.recording:
                self.recording = True
                if self._lookback.size:
                    self._append(self._lookback)
            self._silence = 0
            self._append(frame)
        elif self.recording:
            self._append(frame)
            self._silence += len(frame)
            if self._silence / SAMPLE_RATE > self.silence_s:
                return self.finish()
        if self.recording and self._samples / SAMPLE_RATE >= self.max_utterance_s:
            return self.finish()
        self._lookback = np.concatenate((self._lookback, frame))[-int(LOOKBACK_S * SAMPLE_RATE):]
        return None

    def _append(self, audio: np.ndarray) -> None:
        self._frames.append(audio)
        self._samples += len(audio)

    def begin(self, audio: np.ndarray) -> None:
        """Start an utterance with ``audio`` already in it (the words that cut into a reply), keeping
        the VAD's state, since the stream carries straight on."""
        self._pending = np.zeros(0, np.float32)
        self._lookback = np.zeros(0, np.float32)
        self._frames, self._samples, self._silence = [], 0, 0
        self.recording = True
        self._append(audio.astype(np.float32, copy=False))

    def finish(self) -> Optional[np.ndarray]:
        """End the utterance now (silence timeout or a STOP frame). None if it was too short."""
        if not self.recording:
            return None
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.float32)
        self.reset()
        return audio if audio.size >= MIN_UTTERANCE_S * SAMPLE_RATE else None


class BargeDetector:
    """Listens to the mic while the speaker is talking, for someone talking over it.

    Only for speakers with echo cancellation, whose mic hears the room rather than their own
    playback. Stricter than the endpointer: ``min_s`` of unbroken speech, each 100 ms frame at or
    above ``threshold``, so a cough, a clatter or leftover echo doesn't stop the reply. Shares the
    endpointer's VAD, which sits idle during a turn.
    """

    def __init__(self, vad: Callable[[np.ndarray], float], threshold: float = 0.8, min_s: float = 0.3):
        self.vad, self.threshold = vad, threshold
        self.min_frames = max(1, round(min_s * SAMPLE_RATE / VAD_FRAME_SAMPLES))
        self.reset()

    def reset(self) -> None:
        self._pending = np.zeros(0, np.float32)
        self._lookback = np.zeros(0, np.float32)
        self._run = 0
        self._frames_heard, self._peak, self._best_run = 0, 0.0, 0
        reset = getattr(self.vad, "reset", None)
        if callable(reset):
            reset()

    def summary(self) -> str:
        """What it heard since the last reset, for tuning the threshold and minimum."""
        return (f"{self._frames_heard * VAD_FRAME_SAMPLES / SAMPLE_RATE:.1f} s of mic audio, peak speech "
                f"{self._peak:.2f}, longest run {self._best_run * 100} ms at {self.threshold:.2f} "
                f"(needs {self.min_frames * 100} ms)")

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """Feed float32 mono 16 kHz audio. Once someone is talking over the reply, returns the audio
        so far (up to a second before they started, plus the speech), to begin their next turn; the
        rest of ``chunk`` is then in ``take_rest()``."""
        self._pending = np.concatenate((self._pending, chunk.astype(np.float32, copy=False)))
        while len(self._pending) >= VAD_FRAME_SAMPLES:
            frame = self._pending[:VAD_FRAME_SAMPLES]
            self._pending = self._pending[VAD_FRAME_SAMPLES:]
            prob = self.vad(frame)
            self._run = self._run + 1 if prob >= self.threshold else 0
            self._frames_heard += 1
            self._peak, self._best_run = max(self._peak, prob), max(self._best_run, self._run)
            keep = int(LOOKBACK_S * SAMPLE_RATE) + self._run * VAD_FRAME_SAMPLES
            self._lookback = np.concatenate((self._lookback, frame))[-keep:]
            if self._run >= self.min_frames:
                heard, self._lookback, self._run = self._lookback, np.zeros(0, np.float32), 0
                return heard
        return None

    def take_rest(self) -> np.ndarray:
        """Audio fed after the barge-in was heard, for the endpointer to carry on with."""
        rest, self._pending = self._pending, np.zeros(0, np.float32)
        return rest
