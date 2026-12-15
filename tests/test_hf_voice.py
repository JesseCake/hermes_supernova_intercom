"""Piper voices named by Hugging Face repo are recognised, picked and downloaded once."""

import importlib
import io
import json
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
hf = importlib.import_module(f"{PLUGIN.name}.hf_voice")

REPO = "campwill/HAL-9000-Piper-TTS"


@pytest.mark.parametrize("spec,expected", [
    (f"https://huggingface.co/{REPO}", hf.HfVoice(REPO)),
    (f"https://huggingface.co/{REPO}/", hf.HfVoice(REPO)),
    (f"https://huggingface.co/{REPO}/tree/main", hf.HfVoice(REPO)),
    (f"https://huggingface.co/{REPO}/blob/main/hal.onnx", hf.HfVoice(REPO, "hal.onnx")),
    (f"https://huggingface.co/{REPO}/blob/v2/voices/hal.onnx.json", hf.HfVoice(REPO, "voices/hal.onnx", "v2")),
    (f"hf:{REPO}", hf.HfVoice(REPO)),
    (REPO, hf.HfVoice(REPO)),
    (f"{REPO}/hal.onnx", hf.HfVoice(REPO, "hal.onnx")),
    (f"{REPO}@abc123", hf.HfVoice(REPO, None, "abc123")),
])
def test_parse(spec, expected):
    assert hf.parse(spec) == expected


@pytest.mark.parametrize("spec", ["en_US-lessac-medium", "~/voices/me.onnx", "/abs/me.onnx",
                                  "https://example.com/a/b", "a/b/c"])
def test_not_hugging_face(spec):
    assert hf.parse(spec) is None


def test_existing_local_path_wins(tmp_path, monkeypatch):
    (tmp_path / "owner").mkdir()
    (tmp_path / "owner" / "repo").mkdir()
    monkeypatch.chdir(tmp_path)
    assert hf.parse("owner/repo") is None
    assert hf.parse("hf:owner/repo") == hf.HfVoice("owner/repo")


class FakeHub:
    def __init__(self, files):
        self.files, self.urls = files, []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.urls.append(url)
        if "/api/models/" in url:
            body = json.dumps({"sha": "5ad905a1f42cb333", "siblings": [{"rfilename": f} for f in self.files]})
            return io.BytesIO(body.encode())
        name = url.rsplit("/", 1)[1]
        return io.BytesIO(self.files[name])


def test_fetch_downloads_the_pair_once_pinned_to_the_commit(tmp_path):
    hub = FakeHub({"hal.onnx": b"ONNX" * 100, "hal.onnx.json": b'{"audio": {"sample_rate": 22050}}',
                   "README.md": b"", "model_sample.wav": b""})
    path = hf.fetch(hf.HfVoice(REPO), cache=tmp_path, opener=hub, say=lambda _: None)
    assert path == tmp_path / "campwill--HAL-9000-Piper-TTS" / "5ad905a1f42c" / "hal.onnx"
    assert path.read_bytes() == b"ONNX" * 100 and path.with_name("hal.onnx.json").is_file()
    assert any("/resolve/5ad905a1f42cb333/hal.onnx" in u for u in hub.urls)
    downloads = len(hub.urls)
    hf.fetch(hf.HfVoice(REPO), cache=tmp_path, opener=hub, say=lambda _: None)
    assert len(hub.urls) == downloads + 1  # only the API call: nothing downloaded again


def test_several_voices_need_one_named(tmp_path):
    hub = FakeHub({"a.onnx": b"x", "a.onnx.json": b"{}", "b.onnx": b"y", "b.onnx.json": b"{}"})
    with pytest.raises(hf.VoiceError, match="several voices"):
        hf.fetch(hf.HfVoice(REPO), cache=tmp_path, opener=hub, say=lambda _: None)
    assert hf.fetch(hf.HfVoice(REPO, "b.onnx"), cache=tmp_path, opener=hub, say=lambda _: None).name == "b.onnx"


def test_repo_without_a_voice(tmp_path):
    hub = FakeHub({"model.onnx": b"x", "README.md": b""})  # no .onnx.json: not a Piper voice
    with pytest.raises(hf.VoiceError, match="no Piper voice"):
        hf.fetch(hf.HfVoice(REPO), cache=tmp_path, opener=hub, say=lambda _: None)
