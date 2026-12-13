"""The hang-up written as text is caught (and never spoken); talking about hanging up is not."""

import importlib
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
spoken = importlib.import_module(f"{PLUGIN.name}.spoken")


@pytest.mark.parametrize("text, left", [
    ("(end_conversation)", ""),                                  # seen 2026-12-13
    ("Bye Dean.\n\n(end_conversation)", "Bye Dean."),            # seen 2026-12-12
    ("You're welcome.<end_conversation>", "You're welcome."),
    ("Goodbye. [end_conversation]", "Goodbye."),
    ("Goodbye. end_conversation()", "Goodbye."),
    ("Goodbye.\nend_conversation", "Goodbye."),
    ("Goodbye.\n*end_conversation*", "Goodbye."),
    ('Bye.<tool_call>{"name": "end_conversation"}</tool_call>', "Bye."),
])
def test_text_hangup_caught(text, left):
    assert spoken.has_text_hangup(text)
    assert spoken.strip_text_hangup(text) == left
    assert spoken.spoken_text(text) == left


@pytest.mark.parametrize("text", [
    "I'll end the conversation now.",
    "The end_conversation tool hangs up the speaker.",
    "Ending the conversation (as you asked).",
])
def test_prose_left_alone(text):
    assert not spoken.has_text_hangup(text)
