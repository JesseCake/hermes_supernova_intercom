"""Sentence-at-a-time TTS for providers with no streaming API (Piper, KittenTTS, NeuTTS, ...).

Hermes' gateway only streams speech while the reply is still generating when the TTS provider
streams PCM itself; the local providers don't, so a voice reply would wait for the whole answer.
Supernova spoke each sentence as soon as it arrived. This provider restores that: Hermes' streaming
consumer cuts the reply into sentences and calls ``stream()`` per sentence; we synthesize the
sentence with the user's configured TTS provider (``tts.provider``, unchanged) and yield 16 kHz PCM.

Enable it for the voice agent only:

    tts:
      provider: piper          # your voice, as before
      streaming:
        provider: intercom_sentences
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Iterator, Optional

from agent.tts_provider import TTSProvider

from .audio import decode_file_to_pcm
from .protocol import SAMPLE_RATE

PROVIDER_NAME = "intercom_sentences"


def synthesize_to_pcm(text: str) -> bytes:
    """Speak ``text`` with Hermes' configured TTS provider and return 16 kHz mono int16 PCM."""
    from tools.tts_tool import _get_provider, _load_tts_config, text_to_speech_tool

    from .spoken import spoken_text

    text = spoken_text(text)
    if not text:
        return b""  # a sentence that was only reasoning: say nothing
    if _get_provider(_load_tts_config()).lower().strip() == PROVIDER_NAME:
        raise RuntimeError(f"tts.provider must be a real voice; set {PROVIDER_NAME} under tts.streaming.provider")
    fd, path = tempfile.mkstemp(prefix="intercom-tts-", suffix=".wav")
    os.close(fd)
    produced: list[str] = []
    try:
        result = json.loads(text_to_speech_tool(text=text, output_path=path))
        if not result.get("success"):
            raise RuntimeError(f"TTS failed: {result.get('error') or 'unknown error'}")
        produced = [p for p in (result.get("file_paths") or [result.get("file_path") or path]) if p]
        return b"".join(decode_file_to_pcm(p) for p in produced if os.path.isfile(p))
    finally:
        for p in {path, *produced}:
            try:
                os.unlink(p)
            except OSError:
                pass


class SentencePCMProvider(TTSProvider):
    streams_pcm = True
    stream_sample_rate = SAMPLE_RATE

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return "Intercom sentence streaming"

    def synthesize(self, text: str, output_path: str, *, voice: Optional[str] = None,
                   model: Optional[str] = None, speed: Optional[float] = None,
                   format: str = "wav", **extra: Any) -> str:
        from .audio import pcm_to_wav_bytes

        if not output_path.lower().endswith(".wav"):
            output_path = os.path.splitext(output_path)[0] + ".wav"
        with open(output_path, "wb") as f:
            f.write(pcm_to_wav_bytes(synthesize_to_pcm(text)))
        return output_path

    def stream(self, text: str, *, voice: Optional[str] = None, model: Optional[str] = None,
               format: str = "pcm", **extra: Any) -> Iterator[bytes]:
        pcm = synthesize_to_pcm(text)
        if pcm:
            yield pcm
