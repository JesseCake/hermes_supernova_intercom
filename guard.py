"""LLM request middleware for speaker sessions: make the hang-up deterministic.

Hermes gives the model one more completion after every tool call. After ``end_conversation`` that
completion has nothing useful to say (the reply before the call has already been spoken), but small
local models tend to re-answer, so the user hears everything twice. Here that follow-up request is
rewritten so it can only produce Hermes' silence marker ``NO_REPLY``: tool calls are switched off
(``tool_choice: none``, tools kept so the cached prompt prefix is unchanged) and, on
llama.cpp-compatible servers, a grammar pins the output.

It also enforces "a reply that ends with a question never hangs up": if the text written before the
``end_conversation`` call ends with ``?``, the hang-up is cancelled so the user can answer.
"""

from __future__ import annotations

import json
import re
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

PLATFORM = "supernova_satellite"
SILENCE = "NO_REPLY"
_GRAMMAR = f'root ::= "{SILENCE}"'
# Hosted APIs reject unknown body fields such as ``grammar``; everything else (llama-server,
# llama-swap, LM Studio, vLLM...) accepts or ignores it.
_HOSTED = ("api.openai.com", "openrouter.ai", "anthropic.com", "googleapis.com", "x.ai", "mistral.ai",
           "groq.com", "deepseek.com", "together", "fireworks", "nousresearch.com")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def hangup_call(messages: list) -> Optional[tuple[dict, dict]]:
    """``(assistant message, tool result)`` when the conversation's newest step is a successful
    ``end_conversation`` call, else None."""
    if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "tool":
        return None
    # Walk back over this round's tool results to the assistant message that made the calls.
    i = len(messages) - 1
    results = {}
    while i >= 0 and isinstance(messages[i], dict) and messages[i].get("role") == "tool":
        results[messages[i].get("tool_call_id")] = messages[i]
        i -= 1
    if i < 0 or not isinstance(messages[i], dict) or messages[i].get("role") != "assistant":
        return None
    assistant = messages[i]
    for call in assistant.get("tool_calls") or []:
        fn = (call or {}).get("function") or {}
        if fn.get("name") != "end_conversation":
            continue
        result = results.get(call.get("id"))
        if result is None:
            continue
        try:
            ok = bool(json.loads(_text(result.get("content"))).get("success"))
        except (ValueError, AttributeError):
            ok = False
        if ok:
            return assistant, result
    return None


def ends_with_question(text: str) -> bool:
    from .spoken import spoken_text

    return spoken_text(text).rstrip(" \"'”’)").endswith("?")


def silence_after_hangup(request: Optional[dict] = None, platform: str = "", base_url: str = "",
                         **_: Any) -> Optional[dict]:
    if str(platform or "") != PLATFORM or not isinstance(request, dict):
        return None
    found = hangup_call(request.get("messages") or [])
    if found is None:
        return None
    assistant, _result = found
    if ends_with_question(_text(assistant.get("content"))):
        _cancel_hangup()
    new = dict(request)
    # Keep ``tools``: they are part of the rendered prompt, and dropping them would change the prompt
    # prefix and throw away the slot's warm KV cache. ``tool_choice: none`` forbids calling them, and
    # llama-server accepts a grammar alongside tools only in that mode.
    new["tool_choice"] = "none"
    new.pop("parallel_tool_calls", None)
    new["max_tokens"] = 8
    if not any(h in (base_url or "").lower() for h in _HOSTED):
        extra = dict(new.get("extra_body") or {})
        extra["grammar"] = _GRAMMAR
        new["extra_body"] = extra
    return {"request": new, "source": "supernova-satellite", "reason": "silent turn after hang-up"}


def _cancel_hangup() -> None:
    """The reply asked the user something: keep the speaker open for the answer."""
    try:
        from gateway.session_context import get_session_env

        from .tools import ADAPTERS

        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
        for adapter in list(ADAPTERS):
            if adapter.cancel_end(chat_id):
                logger.info("satellite %s: reply ended with a question; keeping the speaker open", chat_id)
                return
    except Exception:
        logger.debug("could not cancel hang-up", exc_info=True)


# ── closings ───────────────────────────────────────────────────────────────────
# A message that only closes the conversation ("thanks, that's all", "no that's okay, goodbye").
# When the agent answers one without hanging up and without asking anything, the plugin hangs up.
_CLOSING = re.compile(
    r"\b(?:thanks|thank you|thankyou|cheers|ta|bye|goodbye|good bye|bye bye|goodnight|good night|"
    r"see you|see ya|talk (?:to you )?(?:soon|later)|that'?s all|that is all|that'?ll be all|that'?s it|"
    r"that'?s everything|that'?s the end|nothing else|all good|all done|we'?re done|i'?m done|"
    r"no worries|i'?m good|that'?ll do|(?:i )?don'?t need anything else|nothing more|hang up|end (?:the )?(?:call|conversation)|finish (?:the )?conversation)\b")
# Words that can sit around a closing without asking for anything.
_FILLER = frozenset("""
    a all alright and appreciate appreciated awesome be brilliant call cheers conversation cool
    done end everything excellent fab fantastic fine for good great have heaps help helpful i i'm
    it it's just legend lot lovely mate much nice no nope now ok okay perfect please really right
    so sorted super sweet test that that's the then thing this to too very was wonderful yeah yep
    yes you your day night morning evening wow cold
    """.split())
_REQUEST = re.compile(
    r"\b(?:can|could|would|will|what|when|where|how|why|who|which|whats|tell|turn|set|add|remind|"
    r"play|check|find|show|open|send|start|stop|also|another|more|but|wait|actually|tomorrow)\b")


def is_closing(text: str) -> bool:
    """True when *text* (what the user said, without tags) only closes the conversation."""
    from .spoken import spoken_text

    said = spoken_text(text or "").lower().replace("’", "'")
    if not said or "?" in said:
        return False
    words = re.sub(r"[^a-z' ]+", " ", said)
    if not _CLOSING.search(words) or _REQUEST.search(words):
        return False
    rest = _CLOSING.sub(" ", words).split()
    return len([w for w in rest if w.strip("'") not in _FILLER]) <= 1
