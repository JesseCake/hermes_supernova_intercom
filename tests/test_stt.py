"""Speech-to-text settings, the Whisper words prompt, and (when the model is there) Parakeet itself."""

import importlib
import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
stt = importlib.import_module(f"{PLUGIN.name}.stt")


def test_defaults():
    s = stt.settings_from_extra({})
    assert s.engine == "parakeet" and s.words == () and s.words_boost == stt.DEFAULT_BOOST


@pytest.mark.parametrize("cfg, engine", [
    ({"stt": "whisper"}, "whisper"),
    ({"stt": {"engine": "Whisper"}}, "whisper"),
    ({"stt": {"engine": "parakeet"}}, "parakeet"),
    ({"stt": {"engine": "nonsense"}}, "parakeet"),
    ({"stt": None}, "parakeet"),
])
def test_engine(cfg, engine):
    assert stt.settings_from_extra(cfg).engine == engine


def test_words_list_or_string_tidied_and_deduped():
    s = stt.settings_from_extra({"stt": {"words": ["Dean", " Chudney ", "dean", "Flinders   Street", ""]}})
    assert s.words == ("Dean", "Chudney", "Flinders Street")
    assert stt.settings_from_extra({"stt": {"words": "Dean, Chudney"}}).words == ("Dean", "Chudney")


@pytest.mark.parametrize("boost, want", [(1.5, 1.5), (99, stt.MAX_BOOST), (-1, 0.0), ("x", stt.DEFAULT_BOOST)])
def test_boost_clamped(boost, want):
    assert stt.settings_from_extra({"stt": {"words_boost": boost}}).words_boost == want


def test_whisper_prompt():
    assert stt.whisper_prompt(("Dean", "Chudney")) == "Dean, Chudney."
    assert stt.whisper_prompt(()) == ""


def test_pre_transcription_only_touches_speaker_files():
    path = "/tmp/satellite-utt-abc123.wav"
    stt.set_whisper_prompt(path, "Dean, Chudney.")
    try:
        assert stt.pre_transcription(file_path=path) == {"prompt": "Dean, Chudney."}
        # Hermes may hand Whisper a converted copy with the same name
        assert stt.pre_transcription(file_path="/tmp/x/satellite-utt-abc123.wav") == {"prompt": "Dean, Chudney."}
        assert stt.pre_transcription(file_path=path, prompt="Household chat.") == \
            {"prompt": "Household chat. Dean, Chudney."}
        assert stt.pre_transcription(file_path="/tmp/telegram-voice.ogg") is None
    finally:
        stt.clear_whisper_prompt(path)
    assert stt.pre_transcription(file_path=path) is None


def test_no_words_no_prompt():
    stt.set_whisper_prompt("/tmp/satellite-utt-empty.wav", "")
    assert stt.pre_transcription(file_path="/tmp/satellite-utt-empty.wav") is None


def test_hotwords_file(tmp_path, monkeypatch):
    monkeypatch.setattr(stt, "CACHE_DIR", tmp_path)
    p = stt.Parakeet(stt.SttSettings(words=("Dean", "Chudney")))
    f = p._hotwords_file(tmp_path)
    assert Path(f).read_text() == "Dean\nChudney\n"
    assert stt.Parakeet(stt.SttSettings())._hotwords_file(tmp_path) is None
    assert stt.Parakeet(stt.SttSettings(words=("Dean",), words_boost=0))._hotwords_file(tmp_path) is None


def _sample():
    """Real speaker recording if there is one on this machine, else sherpa-onnx's test clip."""
    for p in (Path("~/supernova/debug_audio/remote_20260320_172128_505985.wav").expanduser(),
              stt.model_dir() / "test_wavs" / "0.wav"):
        if p.is_file():
            return p
    return None


@pytest.mark.skipif(not stt.model_ready() or importlib.util.find_spec("sherpa_onnx") is None,
                    reason="Parakeet model or sherpa-onnx not installed")
@pytest.mark.parametrize("words", [(), ("Dean", "Chudney")])
def test_parakeet_transcribes(words):
    clip = _sample()
    if clip is None:
        pytest.skip("no sample audio")
    with wave.open(str(clip)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        sr = w.getframerate()
    if sr != 16000:
        a = np.interp(np.linspace(0, len(a) - 1, int(len(a) * 16000 / sr)), np.arange(len(a)), a)
    text = stt.Parakeet(stt.SttSettings(words=words)).transcribe(a.astype(np.float32))
    assert len(text.split()) >= 3
    assert "Dean" not in text and "Chudney" not in text  # the boost doesn't invent the words
