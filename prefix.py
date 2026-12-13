"""LLM request middleware for the voice agent: keep the prompt prefix identical across sessions.

Every wake word (and every new chat with the voice agent in the web UI or any other platform) starts a
new Hermes session, and Hermes rebuilds the system prompt for it. The end of
that prompt is volatile: the memory and user-profile notes (which change whenever a memory is saved,
including by the background review after a conversation), the skills index, the profile line and
the date. On llama-server with a hybrid or recurrent model (Qwen3.5/3.6 35B-A3B and friends) the
slot's cache can only be rolled back to a checkpoint, and checkpoints sit at the start of user
messages. So one changed byte anywhere in the system prompt (or in the tool list rendered next to
it) means the whole prompt, tools included, is processed again: 20-30K tokens, close to a minute on
a Jetson.

Here the volatile tail is moved out of the system message into a context block of its own: a user
message just before the conversation's first one. The system message and tools then stay
byte-identical across wakes, and so does the block (until the date or the skills change), so the
slot resumes from the checkpoint after it and only the new conversation is processed. Tools are also
sorted by name so their order can't vary. The model sees the same text.

The block used to be glued to the front of the first user message instead. Measured on the voice
model, that cost every new session about 500 tokens of reprocessing (1.3-1.8 s to the first word,
against 0.4-0.6 s as its own message): the checkpoint sits at the start of a message, so a block
inside the first message was reprocessed along with what was said.

Plugin middleware is registered per profile, so this applies to every request the voice agent makes,
whatever platform the chat came from, and never to other profiles.

Changes to the stable part are logged, so a remaining full reprocess can be traced to its cause.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

CONTEXT_OPEN = "<session_context>"
CONTEXT_CLOSE = "</session_context>"

# Paragraph starts of Hermes' volatile prompt tier (agent/system_prompt.py), in tier order.
_SEP = "═" * 46
VOLATILE_MARKERS = (
    "## Skills\n",
    f"{_SEP}\nMEMORY (",
    f"{_SEP}\nUSER PROFILE (",
    "Active Hermes profile:",
    "Conversation started:",
    "Timezone:",
    "# Hermes runtime environment",
)

_last: dict[str, str] = {}


def split_volatile(system: str) -> tuple[str, str]:
    """``(stable, volatile)``: the volatile tail starts at the first marker that begins a paragraph."""
    cut = -1
    for marker in VOLATILE_MARKERS:
        i = system.find("\n\n" + marker)
        if i >= 0 and (cut < 0 or i < cut):
            cut = i
    if system.startswith(VOLATILE_MARKERS):
        cut = 0
    if cut < 0:
        return system, ""
    return system[:cut].rstrip(), system[cut:].strip()


def _hash(value: Any) -> str:
    raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _note_changes(system: str, tools: Any) -> None:
    now = {"system prompt": _hash(system), "tool list": _hash(tools)}
    changed = [k for k, v in now.items() if _last.get(k) not in (None, v)]
    if changed:
        logger.info("voice prompt prefix changed (%s): llama-server will process the whole prompt again",
                    " and ".join(changed))
    _last.update(now)


def context_message(context: str) -> dict:
    """The volatile tail as its own message, placed before the conversation's first user message."""
    return {"role": "user", "content": f"{CONTEXT_OPEN}\n{context}\n{CONTEXT_CLOSE}"}


def stabilize_prefix(request: Optional[dict] = None, **_: Any) -> Optional[dict]:
    if not isinstance(request, dict):
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system" or not isinstance(first.get("content"), str):
        return None
    new = dict(request)
    tools = request.get("tools")
    if isinstance(tools, list):
        new["tools"] = sorted(tools, key=lambda t: str(((t or {}).get("function") or {}).get("name") or ""))
    stable, volatile = split_volatile(first["content"])
    msgs = list(messages)
    if volatile:
        u = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
        if u is not None:
            msgs[0] = {**first, "content": stable}
            msgs.insert(u, context_message(volatile))
            new["messages"] = msgs
        else:
            stable = first["content"]
    _note_changes(stable, new.get("tools"))
    return {"request": new, "source": "supernova-satellite", "reason": "byte-stable prompt prefix"}
