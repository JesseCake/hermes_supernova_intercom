"""Short spoken cues while tools run ("Searching.", "Adding that."), instead of silence or the tool's
wordy output. Hermes calls the ``on_tool_start`` hook for every tool, and each cue is said at most once
per turn. The phrase for a tool is, first match wins:

1. ``platforms.supernova_intercom.extra.tool_cues`` in config.yaml, by tool name then toolset name
   ("" silences one; ``tool_cues: false`` turns them all off);
2. the tool's own plugin: any loaded plugin may define a module-level ``SPOKEN_CUES = {tool: phrase}``
   (plain data, read only from here, so it changes nothing for Hermes or other platforms);
3. ``DEFAULT_CUES`` below, by tool name then toolset name;
4. ``FALLBACK_CUE``, unless the tool is in ``SILENT_TOOLS``. Set ``"*"`` in ``tool_cues`` to change
   the fallback, or ``"*": ""`` to keep unknown tools quiet.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

FALLBACK_CUE = "Working."
FALLBACK_KEY = "*"

# Tools that never get a cue, not even the fallback: the hang-up itself, a question for the user (the
# question is what they should hear), the agent's own planning notes, and speech.
SILENT_TOOLS = frozenset({"end_conversation", "clarify", "todo", "text_to_speech"})
SILENT_TOOLSETS = frozenset({"tts", "todo", "clarify", "supernova_intercom"})

# Built-in Hermes tools. Tool names win over toolsets.
DEFAULT_CUES: dict[str, str] = {
    # toolsets
    "web": "Searching.",
    "x_search": "Searching.",
    "browser": "Checking online.",
    "session_search": "Checking my notes.",
    "memory": "Checking my notes.",
    "cronjob": "Setting that up.",
    "image_gen": "Making that now.",
    "video_gen": "Making that now.",
    "vision": "Having a look.",
    # terminal, file, code_execution, delegation... say the fallback, "Working."
    # tools
    "web_extract": "Reading that page.",
}

_PLUGIN_RESCAN_S = 30.0
_plugin_cues: dict[str, str] = {}
_plugin_scanned_at: Optional[float] = None


def build_cues(extra: dict) -> Optional[dict[str, str]]:
    """The config's cue table (``tool_cues``); None when cues are switched off."""
    setting = extra.get("tool_cues", True)
    if setting is False or str(setting).strip().lower() in ("false", "off", "no", "0"):
        return None
    if isinstance(setting, dict):
        return {str(k): str(v or "") for k, v in setting.items()}
    return {}


def plugin_cues(refresh: bool = False) -> dict[str, str]:
    """Every ``SPOKEN_CUES`` table in the loaded modules, merged. Read straight from each module's
    namespace, so a module's lazy ``__getattr__`` is never triggered. Rescanned at most every 30s."""
    global _plugin_cues, _plugin_scanned_at
    now = time.monotonic()
    if _plugin_scanned_at is not None and not (refresh and now - _plugin_scanned_at > _PLUGIN_RESCAN_S):
        return _plugin_cues
    found: dict[str, str] = {}
    for module in list(sys.modules.values()):
        try:
            table = vars(module).get("SPOKEN_CUES")
        except TypeError:
            continue
        if isinstance(table, dict):
            found.update({str(k): str(v) for k, v in table.items() if isinstance(v, str)})
    _plugin_cues, _plugin_scanned_at = found, now
    return found


def toolset_of(tool_name: str) -> str:
    try:
        from tools.registry import registry

        entry = registry.get_entry(tool_name)
        return str(getattr(entry, "toolset", "") or "") if entry is not None else ""
    except Exception:
        return ""


def cue_for(config: dict[str, str], tool_name: str) -> str:
    """The phrase for a tool; "" means stay quiet."""
    toolset = toolset_of(tool_name)
    for key in (tool_name, toolset):
        if key and key in config:
            return config[key]
    if tool_name in SILENT_TOOLS or toolset in SILENT_TOOLSETS:
        return ""
    found = plugin_cues()
    if tool_name not in found:
        found = plugin_cues(refresh=True)  # a plugin loaded since the last look
    if tool_name in found:
        return found[tool_name]
    for key in (tool_name, toolset):
        if key and key in DEFAULT_CUES:
            return DEFAULT_CUES[key]
    return config.get(FALLBACK_KEY, FALLBACK_CUE)


def all_phrases(config: dict[str, str]) -> set[str]:
    """Every phrase a cue can be, so the speaker can synthesize them once and reuse the audio."""
    phrases = set(DEFAULT_CUES.values()) | set(plugin_cues().values()) | set(config.values())
    phrases.add(config.get(FALLBACK_KEY, FALLBACK_CUE))
    return {p.strip() for p in phrases if p and p.strip()}


def on_tool_start(tool_name: str = "", **_: Any) -> None:
    """``on_tool_start`` observer (agent thread): hand the cue to the speaker's adapter."""
    try:
        from gateway.session_context import get_session_env

        from .tools import ADAPTERS, PLATFORM

        if get_session_env("HERMES_SESSION_PLATFORM", "") != PLATFORM:
            return
        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
        for adapter in list(ADAPTERS):
            if adapter.tool_cue(chat_id, tool_name):
                return
    except Exception:
        logger.debug("tool cue failed", exc_info=True)
