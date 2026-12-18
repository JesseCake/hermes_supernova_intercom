"""Text that must never be read aloud: model reasoning in any form it can reach the speaker.

Hermes already strips paired ``<think>`` blocks from streamed sentences; this is the speaker's own
last line of defence for every path (streamed sentences, the final reply text, announcements):
paired and unclosed reasoning tags, an orphan close tag (reasoning that started inside the prompt
template, so only ``</think>`` reaches the output), and a ``/reasoning show`` 💭 block.
"""

from __future__ import annotations

import datetime
import re

_NAMES = ("think", "thinking", "reasoning", "thought", "REASONING_SCRATCHPAD",
          "思考", "反思", "推理", "推敲", "mm:think")
_ALT = "|".join(re.escape(n) for n in _NAMES)
_PAIRED = re.compile(rf"<({_ALT})(?:\s[^>]*)?>.*?</\1\s*>", re.DOTALL | re.IGNORECASE)
_UNCLOSED = re.compile(rf"<(?:{_ALT})(?:\s[^>]*)?>.*\Z", re.DOTALL | re.IGNORECASE)
_ORPHAN_CLOSE = re.compile(rf"\A.*</(?:{_ALT})\s*>", re.DOTALL | re.IGNORECASE)
# show_reasoning styles: "💭 **Reasoning:**" then a ``` fence, "> " quote lines or "-# " subtext lines.
_REASONING_FENCE = re.compile(r"💭[^\n]*\n\s*```.*?```", re.DOTALL)
_REASONING_LINES = re.compile(r"💭[^\n]*(?:\n[ \t]*(?:>|-#)[^\n]*)*")


# Hermes' intentional-silence markers (gateway/response_filters.py): never read aloud, whether alone
# or trailing a reply on their own line.
_SILENCE = re.compile(r"(?:^|\n)\W*(?:\[SILENT\]|SILENT|NO[_ ]REPLY)\W*\Z", re.IGNORECASE)

# Hermes' stand-in when it refuses a silent reply on a direct message ("⚠️ The model returned only a
# silence marker ..."). On a speaker the silence was the hang-up working: never read the notice out.
_SILENCE_NOTICE_EN = "The model returned only a silence marker"


def _silence_notice() -> str:
    try:
        from gateway.run_turn import _unexpected_silence_reply
        return _unexpected_silence_reply().lstrip("⚠️ \ufe0f").strip()
    except Exception:
        return _SILENCE_NOTICE_EN


def is_silence_notice(text: str) -> bool:
    said = (text or "").lstrip("⚠️ \ufe0f").strip()
    return bool(said) and (said.startswith(_SILENCE_NOTICE_EN) or said == _silence_notice())

# The hang-up written as text instead of a real tool call (small/heavily quantised models sometimes
# emit the call in a form llama-server's parser doesn't recognise): ``<end_conversation>``,
# ``<end_conversation/>``, ``<tool_call>{"name": "end_conversation"...}</tool_call>``,
# ``<function=end_conversation></function>``, ``end_conversation()``, ``[end_conversation]``,
# ``(end_conversation)``, the bare name alone on a line, and a stage direction in brackets or
# asterisks: ``[Call ended — voice session closed]``, ``*hangs up*``, ``(ending the call)``.
_HANGUP_TEXT = re.compile(
    r"<tool_call>(?:(?!</tool_call>).)*?end_conversation.*?(?:</tool_call>|\Z)"
    r"|<function=end_conversation>(?:\s*</function>)?"
    r"|</?\s*end_conversation\s*/?>"
    r"|[\[(*]\s*end_conversation\s*[\])*]"
    r"|`?\bend_conversation\s*\(\s*(?:\{\s*\})?\s*\)`?"
    r"|^[ \t]*`?end_conversation`?[ \t.]*$"
    r"|[\[(*]\s*(?:the\s+|voice\s+)?(?:call|conversation|session)\s+(?:ended|closed|terminated)\b"
    r"(?:\s*[—–:;,.\-]\s*[^\[\]()*\n]{0,40})?\s*[\])*]"
    r"|[\[(*]\s*(?:hangs?|hanging|hung)\s+up(?:\s+the\s+(?:call|phone))?\b"
    r"(?:\s*[—–:;,.\-]\s*[^\[\]()*\n]{0,40})?\s*[\])*]"
    r"|[\[(*]\s*(?:ending|ends|closing|end)\s+(?:the\s+)?(?:call|conversation|session)\b"
    r"(?:\s*[—–:;,.\-]\s*[^\[\]()*\n]{0,40})?\s*[\])*]",
    re.DOTALL | re.IGNORECASE | re.MULTILINE)


# The voice-ID tag the plugin puts in front of a recognised person's message, if the model echoes it.
# "[Speaker: Name]" is the older form.
_SPEAKER_TAG = re.compile(r"\[\s*(?:Speaker|Identified by voice)\s*:[^\]\n]{0,60}\]\s*", re.IGNORECASE)
# A system-style note the model makes up ("[System: Empty message content sanitised to satisfy
# protocol]", seen 2026-12-13): never meant for the listener.
_SYSTEM_NOTE = re.compile(r"\[\s*(?:system|note to self|internal)\s*:[^\]\n]{0,200}\]\s*", re.IGNORECASE)
# The time tag on each spoken message ("[Sunday 13 December 2026, 12:38 pm AEDT]"), if the model echoes it.
_TIME_TAG = re.compile(r"\[\s*[A-Z][a-z]+day \d{1,2} [A-Z][a-z]+ \d{4}, \d{1,2}:\d\d [ap]m(?: [^\]\n]{1,10})?\s*\]\s*",
                       re.IGNORECASE)


# Put after the time tag when the person talked over the reply to say this.
INTERRUPT_TAG = "[Interrupted your reply to say:] "
# A full stop with no space before the next sentence ("eighteenth.The"): Piper reads it as "dot".
# Only a lower-case letter then a capital, so "e.g.", "U.S." and numbers like "3.5" are left alone.
_RUN_ON = re.compile(r"(?<=[a-z])\.(?=[A-Z])")
_INTERRUPT_TAG = re.compile(r"\[\s*Interrupted your reply[^\]\n]{0,30}\]\s*", re.IGNORECASE)


# How the conversation started, on its first message only. In the message rather than the system prompt
# (Hermes' channel_prompt), so every speaker, phone line and announcement shares one prompt start.
SPEAKER_TAG = "[Identified by voice: {name}] "
PHONE_TAG = "[Phone call on the {name} line] "
PLACE_TAG = "[Via the {name}] "
ANNOUNCED_TAG = '[You announced on the speaker: "{text}"] '
PHONED_TAG = '[You phoned them to say: "{text}"] '
_CONTEXT_TAG = re.compile(r'\[\s*(?:Phone call on the [^\]\n]{0,80} line|Via the [^\]\n]{1,80}'
                          r'|You (?:announced on the speaker|phoned them to say):\s*"[^\n]{0,2000}?")\s*\]\s*',
                          re.IGNORECASE)


def _speaker_place(name: str) -> str:
    """ "Kitchen" -> "Kitchen speaker"; "Studio Speaker" stays as it is."""
    name = name.strip() or "house"
    return name if name.lower().endswith("speaker") else f"{name} speaker"


# Hermes' wrapper around a cron job's delivered output (cron.wrap_response, on by default): a header
# naming the job, then the reply, then how to stop the job. Fine in a chat, nonsense read aloud.
_CRON_WRAP = re.compile(r"\ACronjob Response: [^\n]*\n\(job_id: [^)\n]*\)\n-+\n\n(?P<body>.*?)"
                        r"(?:\n\nTo stop or manage this job, send me a new message \(e\.g\. \"stop reminder "
                        r"[^\n]*\"\)\.)?\s*\Z", re.DOTALL)


def unwrap_cron(text: str) -> str:
    """A cron job's reply without Hermes' delivery header and footer; other text as it is."""
    m = _CRON_WRAP.match(text or "")
    return m.group("body").strip() if m else text


def compose_message(text: str, now: datetime.datetime, *, person: str = "", kind: str = "speaker",
                    line_name: str = "", announcement: str = "", first_turn: bool = False,
                    cut_in: bool = False) -> str:
    """The message the agent gets: [voice] [how it started] [time] [interrupted] words.

    The voice tag stays first (supernova-memory and gym-tracker read it there). Where the conversation
    is (which speaker, which phone line) and how it started (a reply to an announcement) go on its
    first message only."""
    parts = []
    if person:
        parts.append(SPEAKER_TAG.format(name=person))
    if first_turn:
        if kind == "phone":
            parts.append(PHONE_TAG.format(name=line_name))
        else:
            parts.append(PLACE_TAG.format(name=_speaker_place(line_name)))
        if announcement:
            parts.append((PHONED_TAG if kind == "phone" else ANNOUNCED_TAG).format(text=announcement))
    parts.append(time_tag(now))
    if cut_in:
        parts.append(INTERRUPT_TAG)
    return "".join(parts) + text


def time_tag(now: datetime.datetime) -> str:
    """The tag stamped on each spoken message: when it was said, in 12-hour time with its zone.

    12-hour with am/pm is the form a small model reads back correctly ("12:38" from a tool came out
    as "ten thirty-eight PM"); noon is 12:00 pm, midnight 12:00 am.
    """
    hour = now.hour % 12 or 12
    zone = now.tzname() or ""
    zone = f" {zone}" if zone and zone[0] not in "+-" else ""  # "+11" says less than no zone at all
    return (f"[{now:%A} {now.day} {now:%B %Y}, {hour}:{now:%M} {'am' if now.hour < 12 else 'pm'}{zone}] ")


def has_text_hangup(text: str) -> bool:
    """True when *text* contains the ``end_conversation`` call written out as text."""
    return bool(text) and _HANGUP_TEXT.search(text) is not None


def strip_text_hangup(text: str) -> str:
    """*text* without any text-form ``end_conversation`` call."""
    if not text:
        return text
    return re.sub(r"[ \t]{2,}", " ", _HANGUP_TEXT.sub(" ", text)).strip()


def spoken_text(text: str) -> str:
    """*text* with every reasoning block removed; "" when nothing speakable is left."""
    if not text or is_silence_notice(text):
        return ""
    text = _PAIRED.sub(" ", text)
    text = _ORPHAN_CLOSE.sub(" ", text)  # everything before a close tag with no open was reasoning
    text = _UNCLOSED.sub(" ", text)
    text = _REASONING_FENCE.sub(" ", text)
    text = _REASONING_LINES.sub(" ", text)
    text = _HANGUP_TEXT.sub(" ", text)
    text = _SPEAKER_TAG.sub("", text)
    text = _TIME_TAG.sub("", text)
    text = _INTERRUPT_TAG.sub("", text)
    text = _CONTEXT_TAG.sub("", text)
    text = _SYSTEM_NOTE.sub("", text)
    text = _SILENCE.sub("", text.strip())
    text = _RUN_ON.sub(". ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
