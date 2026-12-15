"""Hand-off between ``hermes intercom enroll`` (its own process) and the gateway that owns the speakers.

Files in ``<profile home>/supernova_intercom/enrol/``, each written atomically:

    request.json        the CLI asks: enrol NAME on the next wake (of SPEAKER, if given) before EXPIRES
    <id>.status.json    the gateway reports: waiting -> recording (seconds so far) -> done | failed
    <id>.cancel         the CLI gave up (Ctrl-C or timeout); the gateway stops and says so

The gateway claims a request by renaming it, so two speakers waking at once can't both take it.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class EnrolRequest:
    id: str
    name: str
    person_id: str
    speaker: str = ""      # speaker id or name; "" = whichever wakes first
    replace: bool = True   # False: add to an existing person's voiceprints
    expires: float = 0.0   # time.time() deadline for a wake to claim it

    def matches(self, endpoint_id: str, endpoint_name: str) -> bool:
        want = self.speaker.strip().lower()
        return not want or want in (endpoint_id.lower(), (endpoint_name or "").lower())


def enrol_dir(home: Path) -> Path:
    return Path(home) / "supernova_intercom" / "enrol"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ── CLI side ──────────────────────────────────────────────────────────────────


def post_request(directory: Path, name: str, person_id: str, *, speaker: str = "", replace: bool = True,
                 wait_s: float = 120.0) -> EnrolRequest:
    req = EnrolRequest(uuid.uuid4().hex[:12], name, person_id, speaker, replace, time.time() + wait_s)
    _write_json(Path(directory) / "request.json", asdict(req))
    _write_json(Path(directory) / f"{req.id}.status.json", {"state": "waiting"})
    return req


def read_status(directory: Path, req_id: str) -> dict:
    return _read_json(Path(directory) / f"{req_id}.status.json") or {"state": "waiting"}


def cancel(directory: Path, req_id: str) -> None:
    """Withdraw an unclaimed request, or tell the gateway to stop one in progress."""
    d = Path(directory)
    current = _read_json(d / "request.json")
    if current and current.get("id") == req_id:
        with contextlib.suppress(FileNotFoundError):
            (d / "request.json").unlink()
    (d / f"{req_id}.cancel").touch()


def cleanup(directory: Path, req_id: str) -> None:
    for name in (f"{req_id}.status.json", f"{req_id}.cancel", f"{req_id}.claimed.json"):
        with contextlib.suppress(FileNotFoundError):
            (Path(directory) / name).unlink()


# ── gateway side ──────────────────────────────────────────────────────────────


def claim(directory: Path, endpoint_id: str, endpoint_name: str) -> Optional[EnrolRequest]:
    """The pending request for this speaker, taken so no other speaker can claim it; None if
    there is none, it's for another speaker, or it expired (an expired one is removed)."""
    d = Path(directory)
    path = d / "request.json"
    data = _read_json(path)
    if not data:
        return None
    try:
        req = EnrolRequest(**{k: data[k] for k in EnrolRequest.__dataclass_fields__ if k in data})
    except TypeError:
        return None
    if req.expires and time.time() > req.expires:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return None
    if not req.matches(endpoint_id, endpoint_name):
        return None
    try:
        os.rename(path, d / f"{req.id}.claimed.json")  # atomic: only one waker wins
    except FileNotFoundError:
        return None
    return req


def report(directory: Path, req_id: str, state: str, **info) -> None:
    _write_json(Path(directory) / f"{req_id}.status.json", {"state": state, **info})


def cancelled(directory: Path, req_id: str) -> bool:
    return (Path(directory) / f"{req_id}.cancel").exists()
