"""Which phrase a tool gets: config, then the tool's plugin, then the built-ins, then "Working."."""

import importlib
import sys
import types
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
cues = importlib.import_module(f"{PLUGIN.name}.cues")

TOOLSETS = {"lists_add": "named_lists", "web_search": "web", "terminal": "terminal",
            "todo_list": "todo", "text_to_speech": "tts", "end_conversation": "supernova_intercom",
            "web_extract": "web", "ha_call_service": "homeassistant"}


@pytest.fixture(autouse=True)
def fake_world(monkeypatch):
    monkeypatch.setattr(cues, "toolset_of", lambda name: TOOLSETS.get(name, ""))
    plugin = types.ModuleType("fake_lists_plugin")
    plugin.SPOKEN_CUES = {"lists_add": "Adding that.", "web_search": "Plugin search."}
    broken = types.ModuleType("fake_broken_plugin")
    broken.SPOKEN_CUES = ["not", "a", "dict"]
    monkeypatch.setitem(sys.modules, "fake_lists_plugin", plugin)
    monkeypatch.setitem(sys.modules, "fake_broken_plugin", broken)
    monkeypatch.setattr(cues, "_plugin_scanned_at", None)
    yield


def test_plugin_phrase():
    assert cues.cue_for({}, "lists_add") == "Adding that."


def test_plugin_phrase_beats_builtin():
    assert cues.cue_for({}, "web_search") == "Plugin search."


def test_builtin_by_tool_then_toolset():
    assert cues.cue_for({}, "web_extract") == "Reading that page."


def test_unknown_tools_say_working():
    assert cues.cue_for({}, "terminal") == "Working."
    assert cues.cue_for({}, "ha_call_service") == "Working."
    assert cues.cue_for({}, "never_heard_of_it") == "Working."


@pytest.mark.parametrize("tool", ["end_conversation", "clarify", "todo_list", "text_to_speech"])
def test_silent_tools(tool):
    assert cues.cue_for({}, tool) == ""


def test_config_wins_by_tool_and_toolset():
    assert cues.cue_for({"lists_add": "Righto."}, "lists_add") == "Righto."
    assert cues.cue_for({"named_lists": "On the list."}, "lists_add") == "On the list."
    assert cues.cue_for({"lists_add": ""}, "lists_add") == ""          # silenced
    assert cues.cue_for({"todo": "Planning."}, "todo_list") == "Planning."  # config can un-silence


def test_fallback_can_change_or_be_silenced():
    assert cues.cue_for({"*": "One sec."}, "terminal") == "One sec."
    assert cues.cue_for({"*": ""}, "terminal") == ""


def test_off_and_on():
    assert cues.build_cues({"tool_cues": False}) is None
    assert cues.build_cues({}) == {}
    assert cues.build_cues({"tool_cues": {"ptv": "Trains."}}) == {"ptv": "Trains."}


def test_late_plugin_is_found(monkeypatch):
    assert cues.cue_for({}, "recipes_add") == "Working."
    late = types.ModuleType("fake_late_plugin")
    late.SPOKEN_CUES = {"recipes_add": "Saving that recipe."}
    monkeypatch.setitem(sys.modules, "fake_late_plugin", late)
    monkeypatch.setattr(cues, "_plugin_scanned_at", cues._plugin_scanned_at - 60)
    assert cues.cue_for({}, "recipes_add") == "Saving that recipe."


def test_all_phrases_for_prerendering():
    phrases = cues.all_phrases({"ptv": "Trains.", "lists_add": ""})
    assert {"Adding that.", "Working.", "Searching.", "Trains."} <= phrases
    assert "" not in phrases
