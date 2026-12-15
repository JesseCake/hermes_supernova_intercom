"""``hermes satellite phone ...``: connect a profile to Asterisk so phone lines reach the agent.

``setup`` writes ``platforms.supernova_satellite.extra.phone`` (and the ARI password to .env), then
runs ``test``, which checks Asterisk's ARI from this machine: the login, and whether each line's
phone is registered. Asterisk's own config
(ari.conf, http.conf, the dialplan) needs root, so it's printed for you rather than written.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import getpass
import os

from .cli import PLATFORM_KEY, _ask, _read_yaml, _set, _yes

PHONE_KEY = f"{PLATFORM_KEY}.extra.phone"

ASTERISK_SNIPPETS = """\
Asterisk needs (as root; then `asterisk -rx "core reload"`):

  /etc/asterisk/http.conf        [general]
                                 enabled = yes
                                 bindaddr = 127.0.0.1
                                 bindport = 8088

  /etc/asterisk/ari.conf         [general]
                                 enabled = yes
                                 [{user}]
                                 type = user
                                 read_only = no
                                 password = <the ARI password>

  /etc/asterisk/extensions.conf  ; in the context your phones dial from:
                                 exten => 900,1,NoOp(Hermes)
                                  same => n,Answer()
                                  same => n,Stasis({app})
                                  same => n,Hangup()
"""


def dispatch(args: argparse.Namespace) -> int:
    cmd = getattr(args, "phone_command", None)
    if cmd == "setup":
        return setup(args)
    if cmd == "test":
        return test()
    if cmd == "off":
        _set(f"{PHONE_KEY}.enabled", False)
        print("Phone lines off. Restart the gateway to apply.")
        return 0
    print("usage: hermes satellite phone {setup,test,off}  (see --help)")
    return 1


def _secret(name: str) -> str:
    try:
        from gateway.platforms._shared import get_scoped_secret

        value = get_scoped_secret(name, "")
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get(name, "")


def _config() -> dict:
    from hermes_constants import get_hermes_home

    return _read_yaml(get_hermes_home() / "config.yaml")


def _settings():
    from .phone import settings_from_extra

    plat = (_config().get("platforms") or {}).get("supernova_satellite") or {}
    return settings_from_extra(plat.get("extra") or {}, _secret)


def _parse_line(spec: str) -> tuple[str, str, str]:
    """``hall=100:Hall phone`` -> (hall, 100, Hall phone)."""
    line_id, _, rest = spec.partition("=")
    number, _, name = rest.partition(":")
    if not line_id.strip() or not number.strip():
        raise ValueError(f"expected ID=NUMBER[:NAME], got {spec!r}")
    return line_id.strip(), number.strip(), (name.strip() or line_id.strip())


def setup(args: argparse.Namespace) -> int:
    quiet = args.yes
    current = _settings()
    url = args.ari_url or (current.ari_url if quiet else _ask("Asterisk ARI address", current.ari_url))
    user = args.ari_user or (current.ari_user if quiet else _ask("ARI user (from ari.conf)", current.ari_user))
    if not quiet:
        password = getpass.getpass("ARI password (Enter keeps the current one): ")
        if password:
            from hermes_cli.config_env_routing import save_env_setting

            save_env_setting("SUPERNOVA_PHONE_ARI_PASSWORD", password)
            print("✓ SUPERNOVA_PHONE_ARI_PASSWORD saved  (.env)")
    lines = []
    if args.line:
        try:
            lines = [_parse_line(spec) for spec in args.line]
        except ValueError as exc:
            print(f"✗ {exc}")
            return 1
    elif not quiet:
        existing = {line.line_id: line for line in current.lines}
        for line in current.lines:
            if _yes(f"Keep the line {line.line_id} ({line.name}, extension {line.number})?"):
                lines.append((line.line_id, line.number, line.name))
        while _yes("Add a phone line?", default=not lines):
            number = _ask("  Its extension number (the phone's SIP account, e.g. 100)")
            if not number:
                break
            name = _ask("  What to call it", "Phone")
            default_id = name.lower().replace(" ", "_") or f"phone_{number}"
            line_id = _ask("  Its id (the chat id for send_message)", default_id)
            if line_id in existing:
                print(f"  (replacing {line_id})")
            lines.append((line_id, number, name))
    else:
        lines = [(line.line_id, line.number, line.name) for line in current.lines]
    if not lines:
        print("✗ No phone lines: add one with --line ID=NUMBER[:NAME].")
        return 1

    _set(f"{PLATFORM_KEY}.enabled", True)
    _set(f"{PHONE_KEY}.enabled", True)
    _set(f"{PHONE_KEY}.ari", {"url": url, "user": user})
    _set(f"{PHONE_KEY}.lines", {line_id: {"number": number, "name": name} for line_id, number, name in lines})
    _allow(line_id for line_id, _, _ in lines)
    if not quiet and _yes("Turn the speakers off (only phone lines; no satellite port)?", default=False):
        _set(f"{PLATFORM_KEY}.extra.speakers", False)
    print()
    status = test()
    print("\nRestart the gateway to apply: hermes gateway restart")
    return status


def _allow(line_ids) -> None:
    """Phone lines are chats like the speakers: make sure the allowed-users list lets them in."""
    if _secret("SUPERNOVA_SATELLITE_ALLOW_ALL_USERS").strip().lower() in {"1", "true", "yes", "on"}:
        return
    allowed = [a for a in _secret("SUPERNOVA_SATELLITE_ALLOWED_USERS").replace(" ", "").split(",") if a]
    added = [i for i in line_ids if i not in allowed]
    if added:
        _set("SUPERNOVA_SATELLITE_ALLOWED_USERS", ",".join(allowed + added))


def test() -> int:
    settings = _settings()
    if not settings.lines:
        print("No phone lines are configured (satellite phone setup).")
    try:
        return asyncio.run(_check(settings))
    except KeyboardInterrupt:
        return 1


async def _check(settings) -> int:
    import aiohttp

    login = f"{settings.ari_user}:{settings.ari_password}".encode()
    headers = {"Authorization": "Basic " + base64.b64encode(login).decode()}
    ok = True
    try:
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as http:
            async def get(path):
                async with http.get(f"{settings.ari_url}/ari{path}") as r:
                    return r.status, (await r.json() if r.content_type == "application/json" else None)

            status, info = await get("/asterisk/info")
            if status == 401:
                print(f"✗ Asterisk refused the ARI login for {settings.ari_user!r}: check ari.conf and "
                      "SUPERNOVA_PHONE_ARI_PASSWORD")
                print("\n" + ASTERISK_SNIPPETS.format(user=settings.ari_user, app=settings.app))
                return 1
            if status >= 400:
                print(f"✗ ARI answered HTTP {status} at {settings.ari_url}")
                return 1
            version = ((info or {}).get("system") or {}).get("version", "?")
            print(f"✓ Asterisk {version} at {settings.ari_url}, logged in as {settings.ari_user}")
            for line in settings.lines:
                status, ep = await get(f"/endpoints/PJSIP/{line.number}")
                state = (ep or {}).get("state") if status < 400 else None
                if state == "online":
                    print(f"✓ Line {line.line_id} ({line.name}): extension {line.number} is registered")
                elif state:
                    print(f"⚠ Line {line.line_id} ({line.name}): extension {line.number} is {state} "
                          "(is the phone or adapter plugged in?)")
                else:
                    ok = False
                    print(f"✗ Line {line.line_id} ({line.name}): Asterisk has no PJSIP endpoint "
                          f"{line.number!r} (pjsip.conf)")
    except aiohttp.ClientError as exc:
        print(f"✗ Can't reach Asterisk's ARI at {settings.ari_url}: {exc}")
        print("\n" + ASTERISK_SNIPPETS.format(user=settings.ari_user, app=settings.app))
        return 1
    print(f"\nCalls reach the agent when the dialplan runs Stasis({settings.app}), e.g. on 900:")
    print(f"  exten => 900,1,NoOp(Hermes)\n   same => n,Answer()\n   same => n,Stasis({settings.app})\n"
          "   same => n,Hangup()")
    return 0 if ok else 1
