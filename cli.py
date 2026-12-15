"""``hermes intercom ...``: one-command setup for the voice agent behind the Supernova intercom.

Run it under the profile that will talk to the speakers, e.g. ``voice intercom setup --voice
~/voices/me.onnx``. It writes the profile's config.yaml / .env through Hermes's own config writer,
the same files ``hermes config set`` writes.

``voice intercom enroll Jesse`` teaches voice ID a person's voice: the next wake of a speaker
becomes an enrolment session (the speaker asks them to talk for ~20 s), run by the gateway, which
owns the speakers; this command waits and shows progress. ``voices`` lists who is enrolled and
``forget`` removes someone.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PLATFORM_KEY = "platforms.supernova_intercom"


def register_cli(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="intercom_command", required=False)
    p = subs.add_parser("setup", help="Configure this profile as the voice agent for the speakers",
                        description="Asks for each choice with a default (Enter accepts it). Any option "
                                    "given on the command line is not asked; -y asks nothing.")
    p.add_argument("--voice", default=None,
                   help="Piper voice: a path to your .onnx (its .onnx.json beside it), a Hugging Face "
                        "repo (owner/repo or its huggingface.co link; downloaded once) or a voice name. "
                        "Omit to keep the current TTS settings.")
    p.add_argument("--allow", default=None, metavar="IDS",
                   help="Only these speaker ids (comma separated). Default: every speaker on the LAN.")
    p.add_argument("--port", type=int, default=None, help="Listen port (default 10400)")
    p.add_argument("--stt", choices=("parakeet", "whisper"), default=None,
                   help="Speech-to-text engine: parakeet (fast, downloads about 110 MB) or Hermes' "
                        "whisper (default parakeet)")
    p.add_argument("--words", default=None, metavar="WORDS",
                   help="Names and words for speech-to-text to listen for, comma separated "
                        "(e.g. \"Dean,Chudney\"). Change later with: intercom words")
    p.add_argument("--whisper-model", default=None,
                   help="faster-whisper model, used by the whisper engine and as Parakeet's fallback "
                        "(default base.en)")
    p.add_argument("--keep-thinking", action="store_true", default=None,
                   help="Leave the model's reasoning setting alone (default: turn thinking off)")
    p.add_argument("--no-cuda", action="store_true", help="Run Piper on the CPU")
    p.add_argument("--slot", type=int, default=None,
                   help="llama-server slot for this agent (sends id_slot; default 1)")
    p.add_argument("--main-slot", type=int, default=None,
                   help="llama-server slot for the main (default) agent, so it never uses the voice "
                        "slot (default 0)")
    p.add_argument("--aux-slot", type=int, default=None,
                   help="llama-server slot for this agent's background calls (memory lookups, reviews, "
                        "titles...), so they never evict the voice slot (default: the main agent's slot)")
    p.add_argument("--no-slot", action="store_true", help="Don't pin llama-server slots")
    p.add_argument("-y", "--yes", action="store_true", help="Ask nothing; use flags and defaults")
    w = subs.add_parser("words", help="List, add or remove the names and words speech-to-text listens for",
                        description="Names and words the speakers' speech-to-text should listen for "
                                    "(people, pets, streets). Restart the gateway to apply changes.")
    w.add_argument("action", nargs="?", choices=("list", "add", "remove"), default="list")
    w.add_argument("words", nargs="*", help="Words or phrases (quote phrases with spaces)")
    subs.add_parser("disable", help="Stop this profile listening for speakers")
    sp = subs.add_parser("speakers", help="Turn the speakers (their TCP port) on or off; phone lines are separate")
    sp.add_argument("state", choices=("on", "off"))
    ph = subs.add_parser("phone", help="Phone lines through Asterisk: setup, test, off")
    phs = ph.add_subparsers(dest="phone_command", required=False)
    ps = phs.add_parser("setup", help="Connect this profile to Asterisk and add phone lines",
                        description="Asks for each choice with a default (Enter accepts it). Options given "
                                    "on the command line are not asked; -y asks nothing.")
    ps.add_argument("--ari-url", default=None, help="Asterisk's ARI (default http://127.0.0.1:8088)")
    ps.add_argument("--ari-user", default=None, help="The ARI user from ari.conf (default supernova)")
    ps.add_argument("--line", action="append", default=None, metavar="ID=NUMBER[:NAME]",
                    help="A phone line: its id (the chat id), extension number and name, e.g. "
                         "hall=100:Hall phone. Repeat for more lines.")
    ps.add_argument("-y", "--yes", action="store_true", help="Ask nothing; use flags and defaults "
                                                             "(the password from SUPERNOVA_PHONE_ARI_PASSWORD)")
    phs.add_parser("test", help="Check the connection to Asterisk and the lines")
    phs.add_parser("off", help="Stop answering phone calls")
    e = subs.add_parser("enroll", aliases=["enrol"], help="Teach voice ID someone's voice through a speaker",
                        description="Then wake a speaker (any, or --speaker) and talk naturally for about "
                                    "20 seconds when it asks. The gateway must be running.")
    e.add_argument("name", help="The person's name, as the agent should call them (e.g. Jesse)")
    e.add_argument("--speaker", default="", help="Only this speaker (its id or name); default: any")
    e.add_argument("--add", action="store_true",
                   help="Add to this person's existing voiceprints instead of replacing them "
                        "(e.g. to cover another room's speaker)")
    e.add_argument("--wait", type=int, default=120, help="Seconds to wait for a wake (default 120)")
    subs.add_parser("voices", help="List the people voice ID knows")
    f = subs.add_parser("forget", help="Remove someone's voiceprints")
    f.add_argument("name")
    parser.set_defaults(func=dispatch)


def dispatch(args: argparse.Namespace) -> int:
    cmd = getattr(args, "intercom_command", None)
    if cmd == "setup":
        return setup(args)
    if cmd == "disable":
        _set(f"{PLATFORM_KEY}.enabled", False)
        print("Intercom off (speakers and phone lines). Restart the gateway to apply.")
        return 0
    if cmd in ("enroll", "enrol"):
        return enroll(args)
    if cmd == "voices":
        return voices(args)
    if cmd == "forget":
        return forget(args)
    if cmd == "words":
        return words(args)
    if cmd == "speakers":
        _set(f"{PLATFORM_KEY}.extra.speakers", args.state == "on")
        if args.state == "on":
            _set(f"{PLATFORM_KEY}.enabled", True)
        print(f"Speakers {args.state}. Restart the gateway to apply.")
        return 0
    if cmd == "phone":
        from . import phone_cli
        return phone_cli.dispatch(args)
    print("usage: hermes intercom {setup,disable,speakers,phone,enroll,voices,forget,words}  (see --help)")
    return 1


# ── voice ID ─────────────────────────────────────────────────────────────────


def _intercom_dir() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "supernova_intercom"


def _voice_id_ready(cfg: dict) -> str:
    """Why enrolment can't work in this profile, or "" if it can."""
    plat = ((cfg.get("platforms") or {}).get("supernova_intercom") or {})
    if not plat.get("enabled") and not (plat.get("extra") or {}).get("enabled"):
        return ("this profile doesn't serve the speakers (run it under the voice profile, e.g. "
                "`voice intercom enroll ...`, or run `intercom setup` first)")
    vid = (plat.get("extra") or {}).get("voice_id")
    if vid is False or (isinstance(vid, dict) and vid.get("enabled") is False):
        return "voice ID is switched off (platforms.supernova_intercom.extra.voice_id.enabled: false)"
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return "the sherpa-onnx package isn't installed in Hermes yet (restart the gateway, or reinstall the plugin)"
    return ""


def enroll(args: argparse.Namespace) -> int:
    import time

    from hermes_constants import get_hermes_home

    from . import enrol
    from .voiceid import person_id_for

    problem = _voice_id_ready(_read_yaml(get_hermes_home() / "config.yaml"))
    if problem:
        print(f"Can't enroll: {problem}.")
        return 1
    name = args.name.strip()
    try:
        pid = person_id_for(name)
    except ValueError as exc:
        print(f"Can't enroll: {exc}.")
        return 1
    d = enrol.enrol_dir(get_hermes_home())
    req = enrol.post_request(d, name, pid, speaker=args.speaker, replace=not args.add, wait_s=args.wait)
    where = f"the {args.speaker} speaker" if args.speaker else "any speaker"
    print(f"Wake {where} in the next {args.wait} seconds. It will ask {name} to talk for a while: "
          f"talk naturally until it says that's enough.  (Ctrl-C to cancel)")
    last, deadline = None, time.time() + args.wait
    try:
        while True:
            status = enrol.read_status(d, req.id)
            state = status.get("state")
            if state == "waiting" and time.time() > deadline:
                enrol.cancel(d, req.id)
                print("No speaker woke in time. Nothing changed.")
                return 1
            if state == "recording":
                line = (f"  Recording on {status.get('speaker', 'the speaker')}: "
                        f"{status.get('speech_s', 0):.0f}/{status.get('target_s', 20):.0f} s of speech")
                if line != last:
                    print(line, flush=True)
                    last = line
                deadline = time.time() + 120  # the gateway ends a stalled session itself
            elif state == "done":
                print(f"✓ {name} enrolled ({status.get('prints')} voiceprints"
                      f"{', ' + str(status.get('total_prints')) + ' in total' if args.add else ''}).")
                for w in status.get("warnings") or []:
                    print(f"  ! {w}")
                print("  Voice ID uses it from the next utterance; no restart needed.")
                return 0
            elif state == "failed":
                print(f"✗ Enrolment failed: {status.get('error', 'unknown error')}. Nothing changed.")
                return 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        enrol.cancel(d, req.id)
        print("\nCancelled.")
        return 130
    finally:
        if enrol.read_status(d, req.id).get("state") in ("done", "failed"):
            enrol.cleanup(d, req.id)


def voices(args: argparse.Namespace) -> int:
    from .voiceid import VoiceStore

    people = VoiceStore(_intercom_dir() / "voices").people()
    if not people:
        print("Nobody is enrolled yet. Add someone with:  <profile> intercom enroll NAME")
        return 0
    for p in people:
        print(f"  {p.name:20s} id={p.id:16s} {len(p.prints):3d} voiceprints  "
              f"updated {str(p.meta.get('updated', '?'))[:16]}")
    return 0


def forget(args: argparse.Namespace) -> int:
    from .voiceid import VoiceStore, person_id_for

    store = VoiceStore(_intercom_dir() / "voices")
    try:
        pid = person_id_for(args.name)
    except ValueError:
        pid = args.name
    if store.remove(pid):
        print(f"✓ Forgot {args.name}'s voice.")
        return 0
    print(f"Nobody called {args.name!r} is enrolled (see: intercom voices).")
    return 1


def _set(key: str, value) -> None:
    """Typed write (``"none"`` stays a string, unlike ``hermes config set``'s auto-coercion)."""
    if key.isupper():
        from hermes_cli.config_env_routing import save_env_setting

        save_env_setting(key, str(value))
        print(f"✓ {key}={value}  (.env)")
        return
    from hermes_cli.config_backend import write_config_key
    from hermes_constants import get_hermes_home

    write_config_key(get_hermes_home() / "config.yaml", key, value)
    print(f"✓ {key}: {value}")


def _fetch_parakeet() -> None:
    from . import stt

    if stt.model_ready():
        print(f"✓ Parakeet model ready ({stt.model_dir()})")
        return
    print("  Downloading the Parakeet speech-to-text model (about 110 MB)...")
    try:
        print(f"✓ Parakeet model ready ({stt.ensure_model()})")
    except Exception as exc:
        print(f"⚠ Couldn't download Parakeet ({exc}). The speakers use Whisper until it's there; the "
              "gateway retries on each start.")


def _stt_cfg_words() -> list[str]:
    from hermes_constants import get_hermes_home

    cfg = _read_yaml(get_hermes_home() / "config.yaml")
    stt_cfg = ((((cfg.get("platforms") or {}).get(PLATFORM_KEY.split(".")[-1]) or {})
                .get("extra") or {}).get("stt") or {})
    words = stt_cfg.get("words") if isinstance(stt_cfg, dict) else None
    return [str(w) for w in words] if isinstance(words, list) else []


def words(args: argparse.Namespace) -> int:
    current = _stt_cfg_words()
    if args.action == "list":
        print("\n".join(current) if current else "No words yet. Add some: intercom words add Dean Chudney")
        return 0
    if not args.words:
        print(f"Which words? e.g. intercom words {args.action} Chudney \"Flinders Street\"")
        return 1
    if args.action == "add":
        have = {w.lower() for w in current}
        new = current + [w.strip() for w in args.words if w.strip() and w.strip().lower() not in have]
    else:
        drop = {w.strip().lower() for w in args.words}
        new = [w for w in current if w.lower() not in drop]
    if new == current:
        print("No change.")
        return 0
    _set(f"{PLATFORM_KEY}.extra.stt.words", new)
    print("Restart the gateway to apply:  hermes gateway restart")
    return 0


def _resolve_voice(voice: str) -> str | None:
    """An existing .onnx path (absolute, ~ expanded), a Hugging Face voice (downloaded once, its local
    path returned) or a bare voice name; None if a path is wrong or the download failed."""
    from . import hf_voice

    hf = hf_voice.parse(voice)
    if hf is not None:
        try:
            path = hf_voice.fetch(hf)
        except hf_voice.VoiceError as exc:
            print(f"✗ {exc}")
            return None
        print(f"✓ Piper voice from Hugging Face: {hf.repo} ({path.name}), saved in {path.parent}")
        return str(path)
    looks_like_path = os.sep in voice or voice.startswith("~") or voice.endswith(".onnx")
    if not looks_like_path:
        return voice
    path = Path(voice).expanduser().resolve()
    if path.suffix != ".onnx":
        print(f"✗ {path} is not an .onnx file.")
        return None
    if not path.is_file():
        print(f"✗ {path} does not exist.")
        return None
    if not path.with_name(path.name + ".json").is_file():
        print(f"⚠ {path.name}.json is not next to the voice; Piper needs it. Continuing anyway.")
    return str(path)


def _ask(question: str, default: str = "") -> str:
    shown = f" [{default}]" if default else ""
    try:
        answer = input(f"{question}{shown}: ").strip()
    except EOFError:
        answer = ""
    return answer or default


def _yes(question: str, default: bool = True) -> bool:
    answer = _ask(question + (" (Y/n)" if default else " (y/N)"), "").lower()
    return default if not answer else answer.startswith("y")


def _read_yaml(path: Path) -> dict:
    """A profile's raw config.yaml through Hermes's own config backend ({} if absent/unreadable)."""
    try:
        from hermes_cli.config_backend import read_config_doc_readonly

        data = read_config_doc_readonly(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _base_url(cfg: dict) -> str:
    """The agent's model endpoint: ``model.base_url``, else the named custom provider it points at."""
    model = cfg.get("model")
    if not isinstance(model, dict):
        return ""
    url = str(model.get("base_url") or "").strip()
    provider = str(model.get("provider") or "").strip()
    if url or not provider.lower().startswith("custom:"):
        return url
    name = provider.split(":", 1)[1].strip().lower()
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if isinstance(entry, dict) and name in (str(key).lower(), str(entry.get("name") or "").lower()):
                return str(entry.get("base_url") or "").strip()
    for entry in cfg.get("custom_providers") or []:
        if isinstance(entry, dict) and str(entry.get("name") or "").lower() == name:
            return str(entry.get("base_url") or "").strip()
    return ""


def _norm_url(url: str) -> str:
    return (url or "").strip().rstrip("/").lower()


def _find_voices(home: Path) -> list[str]:
    """.onnx voices in the places people keep them: this profile, the default home, Piper's cache."""
    from hermes_constants import get_default_hermes_root

    roots = {home, get_default_hermes_root()}
    dirs = [r / sub for r in roots for sub in ("piper-voices", "voices", "cache/piper-voices")]
    found = sorted({str(p.resolve()) for d in dirs if d.is_dir() for p in d.glob("*.onnx")})
    return found


def _choose_voice(home: Path, current: str) -> str | None:
    voices = _find_voices(home)
    print("\nPiper voice for the speakers:")
    options = list(voices)
    for i, v in enumerate(options, 1):
        print(f"  {i}) {v}")
    keep = len(options) + 1
    print(f"  {keep}) keep current{f' ({current})' if current else ''}")
    print("  or type a path to an .onnx file, or a Hugging Face repo (owner/repo or its link)")
    default = "1" if voices else str(keep)
    while True:
        answer = _ask("Choice", default)
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer == str(keep):
            return None
        if answer.isdigit():
            print(f"  Pick 1-{keep}, or type a path.")
            continue
        resolved = _resolve_voice(answer)
        if resolved:
            return resolved


def _slot_provider_key(cfg: dict, url: str, fallback: str) -> str:
    """Reuse a ``providers:`` entry already pointing at *url* (e.g. one written by hand)."""
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if isinstance(entry, dict) and _norm_url(entry.get("base_url")) == _norm_url(url):
                return str(key)
    return fallback


def _pin_slot(config_path: Path, slot: int, label: str) -> bool:
    """Send ``id_slot`` with every request this config's agent makes to its llama-server."""
    from hermes_cli.config_backend import write_config_key

    cfg = _read_yaml(config_path)
    url = _base_url(cfg)
    if not url:
        print(f"⚠ {label}: no model.base_url in {config_path}; set the model first, then rerun to pin a slot.")
        return False
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    named = str(model.get("provider") or "")
    named = named.split(":", 1)[1].strip() if named.lower().startswith("custom:") else ""
    providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    key = next((k for k in providers if str(k).lower() == named.lower()), "") if named else ""
    if not key and named and any(isinstance(e, dict) and str(e.get("name") or "").lower() == named.lower()
                                 for e in cfg.get("custom_providers") or []):
        print(f"⚠ {label}: its provider '{named}' is under custom_providers; add "
              f"extra_body: {{id_slot: {slot}, cache_prompt: true}} to that entry by hand.")
        return False
    key = key or _slot_provider_key(cfg, url, "llama-server-slot")
    existing = ((cfg.get("providers") or {}).get(key) or {}) if isinstance(cfg.get("providers"), dict) else {}
    extra_body = dict(existing.get("extra_body") or {}) if isinstance(existing, dict) else {}
    extra_body.update({"id_slot": slot, "cache_prompt": True})
    write_config_key(config_path, f"providers.{key}.base_url", url)
    write_config_key(config_path, f"providers.{key}.extra_body", extra_body)
    print(f"✓ {label}: llama-server slot {slot} ({url}, providers.{key})")
    return True


# Background tasks that must stay on the voice slot: ``voice_chat`` IS the voice turn's own route.
_AUX_KEEP = {"voice_chat"}


def _aux_tasks() -> list[str]:
    """Hermes' auxiliary (background) LLM tasks that take ``extra_body``."""
    try:
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        aux = DEFAULT_CONFIG.get("auxiliary") or {}
        return [k for k, v in aux.items() if isinstance(v, dict) and "extra_body" in v and k not in _AUX_KEEP]
    except Exception:
        return ["compression", "title_generation", "memory_query_rewrite", "background_review", "curator",
                "approval", "mcp", "vision", "tts_audio_tags"]


def _pin_aux_slot(config_path: Path, slot: int) -> None:
    """Background calls inherit the voice slot's ``id_slot`` and evict its warm cache; send them
    to another slot. A task-level ``extra_body`` overrides the provider's."""
    from hermes_cli.config_backend import write_config_keys

    tasks = _aux_tasks()
    write_config_keys(config_path, {f"auxiliary.{t}.extra_body.id_slot": slot for t in tasks})
    print(f"✓ background calls ({len(tasks)} tasks: memory lookups, reviews, compression...): slot {slot}")


def setup(args: argparse.Namespace) -> int:
    from hermes_constants import get_default_hermes_root, get_hermes_home

    home = get_hermes_home()
    is_default = home.resolve() == get_default_hermes_root().resolve()
    cfg = _read_yaml(home / "config.yaml")
    interactive = not args.yes and sys.stdin.isatty() and sys.stdout.isatty()

    # ── choices ──────────────────────────────────────────────────────────────
    voice = None
    if args.voice:
        voice = _resolve_voice(args.voice)
        if voice is None:
            return 1
    elif interactive:
        current = str(((cfg.get("tts") or {}).get("piper") or {}).get("voice") or "")
        voice = _choose_voice(home, current)

    allow = args.allow
    if allow is None and interactive:
        answer = _ask("\nWhich speakers may talk to it? Enter = every speaker on the LAN, or list ids "
                      "(e.g. kitchen,lounge)", "")
        allow = answer or None

    keep_thinking = bool(args.keep_thinking)
    if args.keep_thinking is None and interactive:
        keep_thinking = not _yes("Turn thinking off for fast replies?", True)

    current_stt = ((((cfg.get("platforms") or {}).get(PLATFORM_KEY.split(".")[-1]) or {})
                    .get("extra") or {}).get("stt") or {})
    current_stt = current_stt if isinstance(current_stt, dict) else {}
    engine = args.stt
    if engine is None and interactive:
        answer = _ask("Speech-to-text: parakeet (fast, about 0.1 s) or whisper (about 1 s)",
                      str(current_stt.get("engine") or "parakeet")).strip().lower()
        engine = answer if answer in ("parakeet", "whisper") else "parakeet"
    engine = engine or str(current_stt.get("engine") or "parakeet")
    words = None
    if args.words is not None:
        words = [x.strip() for x in args.words.split(",") if x.strip()]
    elif interactive:
        have = ", ".join(current_stt.get("words") or [])
        answer = _ask("Names and words to listen for, comma separated (people, pets, streets; "
                      "Enter = keep)", have)
        words = [x.strip() for x in answer.split(",") if x.strip()]
    whisper = args.whisper_model or (_ask("Whisper model (the whisper engine, and Parakeet's fallback)",
                                          "base.en") if interactive else "base.en")
    port = args.port
    if port is None and interactive:
        answer = _ask("Listen port", "10400")
        port = int(answer) if answer.isdigit() and answer != "10400" else None

    slot, main_slot, aux_slot = None, None, None
    if not args.no_slot:
        url = _base_url(cfg)
        if args.slot is not None:
            slot = args.slot
        elif interactive and url:
            answer = _ask(f"\nllama-server slot for voice at {url} (n = don't pin)", "1")
            slot = int(answer) if answer.isdigit() else None
        if slot is not None and not is_default:
            if args.main_slot is not None:
                main_slot = args.main_slot
            elif interactive:
                answer = _ask("Slot for your main agent, so it never uses the voice slot (n = leave it)",
                              "0" if slot != 0 else "1")
                main_slot = int(answer) if answer.isdigit() else None
        if main_slot is not None and main_slot == slot:
            print("⚠ The main agent can't share the voice slot; leaving the main agent unpinned.")
            main_slot = None
        if slot is not None:
            default_aux = main_slot if main_slot is not None else (0 if slot != 0 else 1)
            if args.aux_slot is not None:
                aux_slot = args.aux_slot
            elif interactive:
                answer = _ask("Slot for this agent's background calls (memory lookups, reviews; "
                              "n = leave them on the voice slot)", str(default_aux))
                aux_slot = int(answer) if answer.isdigit() else None
            else:
                aux_slot = default_aux
            if aux_slot == slot:
                print("⚠ Background calls on the voice slot would evict its cache; leaving them as they are.")
                aux_slot = None

    if interactive and not _yes("\nWrite these settings?", True):
        print("Nothing changed.")
        return 1
    print()

    # ── writes ───────────────────────────────────────────────────────────────
    _set(f"{PLATFORM_KEY}.enabled", True)
    if port:
        _set(f"{PLATFORM_KEY}.extra.port", port)
    if allow:
        _set("SUPERNOVA_INTERCOM_ALLOWED_USERS", allow.replace(" ", ""))
        _set("SUPERNOVA_INTERCOM_ALLOW_ALL_USERS", "false")
    else:
        # The listener already refuses addresses outside the LAN (allowed_networks).
        _set("SUPERNOVA_INTERCOM_ALLOW_ALL_USERS", "true")

    if not keep_thinking:
        _set("agent.reasoning_effort", "none")
    _set("stt.provider", "local")
    _set("stt.local.model", whisper)
    _set(f"{PLATFORM_KEY}.extra.stt.engine", engine)
    if words is not None:
        _set(f"{PLATFORM_KEY}.extra.stt.words", words)
    if engine == "parakeet":
        _fetch_parakeet()
    if voice:
        _set("tts.provider", "piper")
        _set("tts.piper.voice", voice)
        _set("tts.piper.use_cuda", not args.no_cuda)
    _set("tts.streaming.provider", "intercom_sentences")
    # Plugin tools sit behind tool_search by default; the model should see end_conversation directly.
    _set("tools.tool_search.enabled", "off")
    # Keep the llama-server KV cache warm across wakes: without redaction the per-wake thread id lands
    # in the system prompt (a new prefix every wake), and model-written chat titles are a separate
    # small request that would evict a pinned slot.
    _set("privacy.redact_pii", True)
    _set("auxiliary.title_generation.model_upgrade_enabled", False)
    if slot is not None:
        _pin_slot(home / "config.yaml", slot, "voice agent")
    if main_slot is not None:
        _pin_slot(get_default_hermes_root() / "config.yaml", main_slot, "main agent")
    if aux_slot is not None:
        _pin_aux_slot(home / "config.yaml", aux_slot)
    if slot is not None:
        print("  llama-server needs --parallel with enough slots, and -c large enough that each slot "
              "gets 64K or more (-c is split between slots).")

    print()
    print("Intercom voice agent configured. Apply it with:  <profile> gateway stop && <profile> gateway "
          "start\n(if this profile isn't served by the gateway yet:  hermes gateway migrate)")
    if main_slot is not None:
        print("The main agent picks up its slot on:  hermes gateway restart")
    if voice:
        try:
            import piper  # noqa: F401
        except ImportError:
            print("Piper isn't installed in Hermes yet: run  <profile> tools  → Voice & TTS → Piper.")
    return 0
