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
    ("Glad to hear it. Have a great day! [Call ended — voice session closed]",  # seen 2026-12-13
     "Glad to hear it. Have a great day!"),
    ("Bye! *hangs up*", "Bye!"),
    ("See you. (Ending the call.)", "See you."),
    ("[Conversation ended]", ""),
])
def test_text_hangup_caught(text, left):
    assert spoken.has_text_hangup(text)
    assert spoken.strip_text_hangup(text) == left
    assert spoken.spoken_text(text) == left


@pytest.mark.parametrize("text", [
    "I'll end the conversation now.",
    "The end_conversation tool hangs up the speaker.",
    "Ending the conversation (as you asked).",
    "I can book you a taxi (the call ends when you arrive).",
    "Your booking (call closed at five) is set.",
    "She said (she hung up on me) it was fine.",
])
def test_prose_left_alone(text):
    assert not spoken.has_text_hangup(text)


# ── time tag ──────────────────────────────────────────────────────────────────

import datetime as _dt
from zoneinfo import ZoneInfo as _Zone

time_tag, spoken_text = spoken.time_tag, spoken.spoken_text

_MELB = _Zone("Australia/Melbourne")


def test_time_tag_twelve_hour_with_zone():
    assert time_tag(_dt.datetime(2026, 12, 13, 12, 38, tzinfo=_MELB)) == "[Sunday 13 December 2026, 12:38 pm AEDT] "
    assert time_tag(_dt.datetime(2026, 12, 13, 22, 5, tzinfo=_MELB)) == "[Sunday 13 December 2026, 10:05 pm AEDT] "


def test_time_tag_noon_and_midnight():
    assert "12:00 pm" in time_tag(_dt.datetime(2026, 12, 13, 12, 0, tzinfo=_MELB))
    assert "12:00 am" in time_tag(_dt.datetime(2026, 12, 13, 0, 0, tzinfo=_MELB))
    assert "11:59 am" in time_tag(_dt.datetime(2026, 12, 13, 11, 59, tzinfo=_MELB))


def test_time_tag_zone_follows_daylight_saving():
    assert time_tag(_dt.datetime(2026, 6, 1, 9, 7, tzinfo=_MELB)) == "[Monday 1 June 2026, 9:07 am AEST] "


def test_time_tag_leaves_out_a_bare_offset():
    offset = _dt.timezone(_dt.timedelta(hours=11))  # tzname() "UTC+11:00"
    assert time_tag(_dt.datetime(2026, 12, 13, 9, 7, tzinfo=offset)).startswith("[Sunday 13 December 2026, 9:07 am")
    unnamed = _Zone("Etc/GMT-11")  # tzname() "+11"
    assert time_tag(_dt.datetime(2026, 12, 13, 9, 7, tzinfo=unnamed)) == "[Sunday 13 December 2026, 9:07 am] "


def test_echoed_tags_are_not_spoken():
    tag = time_tag(_dt.datetime(2026, 12, 13, 12, 38, tzinfo=_MELB))
    assert spoken_text(tag + "It's twelve thirty-eight.") == "It's twelve thirty-eight."
    assert spoken_text("[Identified by voice: Jesse] " + tag + "Hi Jesse.") == "Hi Jesse."
    assert spoken_text("[Sunday 13 December 2026, 9:07 am] Morning.") == "Morning."
    # Ordinary bracketed words survive.
    assert spoken_text("It's [roughly] noon.") == "It's [roughly] noon."


def test_made_up_system_notes_are_not_spoken():
    assert spoken_text("[System: Empty message content sanitised to satisfy protocol]") == ""  # seen 2026-12-13
    assert spoken_text("[system: tool call follows] Checking now.") == "Checking now."
    assert spoken_text("The system is fine [mostly].") == "The system is fine [mostly]."


@pytest.mark.parametrize("text", [
    "⚠️ The model returned only a silence marker for a message that needed a reply. Try again or rephrase.",
    "The model returned only a silence marker for a message that needed a reply. Try again or rephrase.",
])
def test_hermes_silence_notice_is_never_spoken(text):
    assert spoken.spoken_text(text) == ""


def test_ordinary_reply_mentioning_silence_is_spoken():
    assert spoken.spoken_text("The model of the heater is silent.") == "The model of the heater is silent."


def test_interrupt_tag_never_spoken():
    assert spoken_text("[Interrupted your reply to say:] Sure, stopping.") == "Sure, stopping."
    assert spoken.INTERRUPT_TAG == "[Interrupted your reply to say:] "


_AT = _dt.datetime(2026, 12, 15, 17, 45, tzinfo=_MELB)
_WHEN = "[Tuesday 15 December 2026, 5:45 pm AEDT] "


def test_first_speaker_message_says_where():
    assert (spoken.compose_message("lights off", _AT, person="Jesse", line_name="Kitchen", first_turn=True)
            == "[Identified by voice: Jesse] [Via the Kitchen speaker] " + _WHEN + "lights off")
    assert spoken.compose_message("hi", _AT, line_name="Studio Speaker", first_turn=True).startswith(
        "[Via the Studio Speaker] ")


def test_first_phone_message_says_which_line_and_what_was_phoned():
    msg = spoken.compose_message("thanks", _AT, kind="phone", line_name="Office Desk",
                                 announcement="Dinner's ready.", first_turn=True)
    assert msg == '[Phone call on the Office Desk line] [You phoned them to say: "Dinner\'s ready."] ' + _WHEN + "thanks"


def test_reply_to_a_speaker_announcement():
    msg = spoken.compose_message("which bin?", _AT, line_name="Kitchen", announcement="Bins tonight.",
                                 first_turn=True)
    assert '[You announced on the speaker: "Bins tonight."] ' in msg


def test_later_messages_carry_only_voice_time_and_interruption():
    msg = spoken.compose_message("stop", _AT, person="Dean", kind="phone", line_name="Office Desk",
                                 announcement="Dinner's ready.", cut_in=True)
    assert msg == "[Identified by voice: Dean] " + _WHEN + "[Interrupted your reply to say:] stop"


@pytest.mark.parametrize("tag", [
    "[Phone call on the Office Desk line] ", "[Via the Kitchen speaker] ",
    '[You announced on the speaker: "Bins tonight."] ', '[You phoned them to say: "Dinner\'s ready."] ',
])
def test_context_tags_never_spoken(tag):
    assert spoken_text(tag + "Sure.") == "Sure."


_WRAPPED = ('Cronjob Response: Reply with exactly: Here is your test call back fr\n(job_id: 793be58ed3df)\n'
            '-------------\n\nHere is your test call back.\n\nTo stop or manage this job, send me a new message '
            '(e.g. "stop reminder Reply with exactly: Here is your test call back fr").')


def test_cron_wrapper_is_removed():
    assert spoken.unwrap_cron(_WRAPPED) == "Here is your test call back."


def test_cron_reply_over_several_paragraphs_is_kept_whole():
    wrapped = _WRAPPED.replace("Here is your test call back.", "Bins tonight.\n\nAnd the recycling.")
    assert spoken.unwrap_cron(wrapped) == "Bins tonight.\n\nAnd the recycling."


def test_text_without_the_wrapper_is_untouched():
    assert spoken.unwrap_cron("Dinner's ready.") == "Dinner's ready."


def test_run_on_sentence_gets_a_space():
    assert spoken_text("December the eighteenth.The time is noon.") == "December the eighteenth. The time is noon."
    assert spoken_text("About 3.5 degrees, e.g. in the U.S. today.") == "About 3.5 degrees, e.g. in the U.S. today."
