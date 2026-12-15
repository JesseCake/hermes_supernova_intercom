"""Piper voices from Hugging Face: ``voice intercom setup --voice campwill/HAL-9000-Piper-TTS``.

Accepted forms (a ``/file.onnx`` picks one voice in a repo that has several, ``@rev`` a branch, tag or
commit):

- ``https://huggingface.co/campwill/HAL-9000-Piper-TTS`` (also ``/tree/<rev>`` and ``/blob/<rev>/<file>``
  links copied from the site)
- ``hf:campwill/HAL-9000-Piper-TTS``
- ``campwill/HAL-9000-Piper-TTS``, when no such local path exists

The voice (``.onnx``) and its config (``.onnx.json``) are downloaded once into
``~/.cache/hermes-supernova-intercom/voices/<owner>--<repo>/<commit>/`` and Piper is pointed at that
copy, pinned to the commit it came from, so a later change to the repo never changes the voice under you.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

CACHE_DIR = Path("~/.cache/hermes-supernova-intercom/voices").expanduser()
HF = "https://huggingface.co"

_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_REPO = rf"(?P<repo>{_NAME}/{_NAME})"
_URL = re.compile(rf"^https?://(?:www\.)?huggingface\.co/{_REPO}"
                  rf"(?:/(?:tree|blob|resolve)/(?P<rev>[^/]+)(?:/(?P<file>.+\.onnx)(?:\.json)?)?)?/?(?:[?#].*)?$")
_SHORT = re.compile(rf"^(?:hf:)?{_REPO}(?:/(?P<file>[^@]+\.onnx))?(?:@(?P<rev>[^/]+))?$")


class VoiceError(Exception):
    """A readable reason the voice can't be fetched."""


@dataclass(frozen=True)
class HfVoice:
    repo: str
    file: Optional[str] = None
    revision: str = "main"


def parse(spec: str) -> Optional[HfVoice]:
    """The Hugging Face voice *spec* names, or None when it isn't one. A bare ``owner/repo`` that is
    also a local path is treated as the path."""
    spec = (spec or "").strip()
    m = _URL.match(spec)
    if m is None:
        m = _SHORT.match(spec)
        if m is None:
            return None
        if not spec.startswith("hf:") and Path(spec).expanduser().exists():
            return None
    file = m.group("file")
    return HfVoice(m.group("repo"), urllib.parse.unquote(file) if file else None,
                   urllib.parse.unquote(m.group("rev") or "main"))


def _get(url: str, opener: Callable = urllib.request.urlopen):
    try:
        return opener(urllib.request.Request(url, headers={"User-Agent": "hermes-supernova-intercom"}), timeout=120)
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code in (401, 403, 404):
            raise VoiceError(f"Hugging Face says {code} for {url}: is the repo name right, and is it public?") from exc
        raise VoiceError(f"couldn't reach Hugging Face ({exc})") from exc


def _pick(voice: HfVoice, files: list[str]) -> str:
    voices = sorted(f for f in files if f.endswith(".onnx") and f + ".json" in files)
    if voice.file:
        if voice.file not in voices:
            raise VoiceError(f"{voice.repo} has no {voice.file} with its {voice.file}.json beside it"
                             + (f"; it has: {', '.join(voices)}" if voices else ""))
        return voice.file
    if not voices:
        raise VoiceError(f"{voice.repo} has no Piper voice (an .onnx file with its .onnx.json beside it)")
    if len(voices) > 1:
        raise VoiceError(f"{voice.repo} has several voices; add one to the name, e.g. "
                         f"{voice.repo}/{voices[0]}. They are: {', '.join(voices)}")
    return voices[0]


def fetch(voice: HfVoice, *, cache: Path = CACHE_DIR, opener: Callable = urllib.request.urlopen,
          say: Callable[[str], None] = print) -> Path:
    """Download *voice* (once) and return the local ``.onnx`` path."""
    api = f"{HF}/api/models/{voice.repo}/revision/{urllib.parse.quote(voice.revision, safe='')}"
    with _get(api, opener) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    commit = str(info.get("sha") or voice.revision)
    files = [s.get("rfilename", "") for s in info.get("siblings") or []]
    name = _pick(voice, files)
    folder = cache / voice.repo.replace("/", "--") / commit[:12]
    onnx = folder / name
    for part in (name + ".json", name):
        dest = folder / part
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HF}/{voice.repo}/resolve/{commit}/{urllib.parse.quote(part)}"
        say(f"  downloading {voice.repo}/{part} ...")
        tmp = dest.with_name(dest.name + ".part")
        with _get(url, opener) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        if tmp.stat().st_size == 0:
            tmp.unlink()
            raise VoiceError(f"{part} downloaded empty")
        os.replace(tmp, dest)
    try:
        json.loads((folder / (name + ".json")).read_text())
    except ValueError as exc:
        raise VoiceError(f"{name}.json isn't valid JSON, so it isn't a Piper voice config") from exc
    return onnx
