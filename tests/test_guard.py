"""Closings: the user's message only ends the conversation, so the plugin hangs up after the reply."""

import importlib
import sys
import types
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
guard = importlib.import_module(f"{PLUGIN.name}.guard")
tools = importlib.import_module(f"{PLUGIN.name}.tools")


@pytest.mark.parametrize("text", [  # all said to the speakers, 11-13 December 2026
    "Thank you, that's all.", "Thank you", "Okay, thank you", "Goodbye.", "Good bye", "You too, bye.",
    "No, that's okay. Thank you.", "No, that's it for now, thank you.", "Cheers now. Thank you.",
    "That's perfect, thank you so much. That's the end of the test. Goodbye.",
    "That's all thanks, I don't need anything else.", "Finish the conversation.", "Hang up now",
])
def test_closings(text):
    assert guard.is_closing(text)


@pytest.mark.parametrize("text", [
    "What time is it please?", "Thanks, and what about tomorrow?", "Thanks. Can you turn off the lights?",
    "Thank you, also add milk to the shopping list.", "Yeah, go on", "Great. This seems to be working very quickly now.",
    "Whoa, is it", "Good morning", "Thanks, but that's not right.", "Please turn on the fairy lights.", "",
])
def test_not_closings(text):
    assert not guard.is_closing(text)


class _Adapter:
    def __init__(self, closed):
        self.closed, self.ended = closed, False

    def user_closed(self, chat_id):
        return self.closed

    def request_end(self, chat_id):
        self.ended = True
        return True


@pytest.fixture
def adapter(monkeypatch):
    def make(closed):
        a = _Adapter(closed)
        monkeypatch.setattr(tools, "ADAPTERS", [a])
        ctx = types.ModuleType("gateway.session_context")
        ctx.get_session_env = lambda name, default="": "kitchen" if name == "HERMES_SESSION_CHAT_ID" else default
        monkeypatch.setitem(sys.modules, "gateway", types.ModuleType("gateway"))
        monkeypatch.setitem(sys.modules, "gateway.session_context", ctx)
        return a
    return make


def test_goodbye_without_the_call_hangs_up(adapter):
    a = adapter(closed=True)
    assert tools.hangup_written_as_text("You're welcome, have a great evening.", "supernova_satellite") is None
    assert a.ended


def test_a_question_keeps_the_speaker_open(adapter):
    a = adapter(closed=True)
    tools.hangup_written_as_text("You're welcome. Anything else?", "supernova_satellite")
    assert not a.ended


def test_a_request_keeps_the_speaker_open(adapter):
    a = adapter(closed=False)
    tools.hangup_written_as_text("The lights are off.", "supernova_satellite")
    assert not a.ended


def test_silence_after_a_real_hangup_is_left_alone(adapter):
    a = adapter(closed=True)
    assert tools.hangup_written_as_text("NO_REPLY", "supernova_satellite") is None
    assert not a.ended


def test_written_hangup_still_caught(adapter):
    a = adapter(closed=False)
    assert tools.hangup_written_as_text("Bye! [Call ended]", "supernova_satellite") == "Bye!"
    assert a.ended


def test_other_platforms_untouched(adapter):
    a = adapter(closed=True)
    assert tools.hangup_written_as_text("Bye!", "telegram") is None
    assert not a.ended
