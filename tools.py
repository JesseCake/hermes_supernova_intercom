"""``end_conversation``: lets the model hang up a satellite session (Supernova's hangup tool)."""

from __future__ import annotations

import json
import logging
import weakref
from typing import Any, Optional

logger = logging.getLogger(__name__)

PLATFORM = "supernova_satellite"
TOOLSET = "supernova_satellite"

# Live adapters in this process; the tool finds the satellite through them.
ADAPTERS: "weakref.WeakSet[Any]" = weakref.WeakSet()

_DESCRIPTION = (
    "Hang up the smart speaker once your reply has been spoken. Call it in the same turn as your "
    "reply when the user is done (thanks, that's all, goodbye) or their request is finished. Not "
    "when your reply asks the user something. No arguments.")


def end_conversation(args: dict | None = None, **_: Any) -> str:
    """No arguments; anything the model sends anyway is ignored."""
    from gateway.session_context import get_session_env

    platform = get_session_env("HERMES_SESSION_PLATFORM", "")
    chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    if platform != PLATFORM or not chat_id:
        return json.dumps({"success": False, "error": "Only available in a smart speaker conversation."})
    for adapter in list(ADAPTERS):
        if adapter.request_end(chat_id):
            if not _said_anything(adapter, chat_id):
                # Hung up without a word (small models do): the final message is the reply, spoken
                # before the speaker closes.
                return json.dumps({"success": True,
                                   "note": "The speaker will hang up after your reply, but you haven't said "
                                           "anything to the user yet this turn. Reply now with your answer, "
                                           "or a short goodbye if they were only finishing. Plain spoken words."})
            # Hermes asks the model for one more message after every tool call. The reply written
            # before this call has already been spoken, so that message must be the silence marker,
            # or the user hears (and the chat log shows) the answer twice.
            return json.dumps({"success": True,
                               "note": "Hung up. Your reply has already been spoken to the user and the "
                                       "speaker is closing. End your turn now by replying with exactly "
                                       "NO_REPLY. Do not repeat, rephrase or add anything."})
    return json.dumps({"success": False, "error": "That speaker is no longer connected."})


def _said_anything(adapter: Any, chat_id: str, wait_s: float = 1.0) -> bool:
    """Whether the reply has started. Text written just before the call may still be turning into
    speech, so give it a moment."""
    import time

    deadline = time.monotonic() + wait_s
    while True:
        if adapter.said_anything(chat_id):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def hangup_written_as_text(response_text: str = "", platform: str = "", **_: Any) -> Optional[str]:
    """``transform_llm_output``: hang up when the model meant to but didn't call the tool.

    - It wrote the call as text (``...<end_conversation>``, ``[Call ended]``): hang up, and return
      the reply without it, since the rewrite is what Hermes stores and later turns would copy it.
    - The user only closed the conversation ("thanks, that's all") and the reply asks nothing back:
      small models say goodbye and stop without the call. Hang up after the reply is spoken.

    A reply that ends with a question never hangs up: the user needs to answer it.
    """
    from .guard import SILENCE, ends_with_question
    from .spoken import has_text_hangup, strip_text_hangup

    if str(platform or "") != PLATFORM:
        return None
    written = has_text_hangup(response_text or "")
    cleaned = strip_text_hangup(response_text) if written else (response_text or "")
    if cleaned.strip() == SILENCE or ends_with_question(cleaned):
        return (cleaned or "Goodbye.") if written else None
    from gateway.session_context import get_session_env

    chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    adapters = list(ADAPTERS)
    if written:
        if chat_id and any(adapter.request_end(chat_id) for adapter in adapters):
            logger.info("satellite %s: end_conversation written as text; hanging up", chat_id)
        else:
            logger.warning("end_conversation written as text, but no live speaker session to hang up")
        return cleaned or "Goodbye."
    if chat_id and any(adapter.user_closed(chat_id) and adapter.request_end(chat_id) for adapter in adapters):
        logger.info("satellite %s: the user closed and the reply asks nothing; hanging up after it", chat_id)
    return None


def register_tools(ctx) -> None:
    ctx.register_tool(
        name="end_conversation", toolset=TOOLSET, handler=end_conversation,
        description=_DESCRIPTION, emoji="\U0001f4de",
        schema={"name": "end_conversation", "description": _DESCRIPTION,
                "parameters": {"type": "object", "properties": {}, "required": [],
                               "additionalProperties": False}},
        default_platforms=(PLATFORM,))
