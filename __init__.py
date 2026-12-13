"""Hermes platform plugin for Supernova voice satellites (smart speakers).

Kept import-light: Hermes imports this package during plugin discovery, so the adapter and its
dependencies load only inside ``register()``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

__all__ = ["register"]


def check_requirements() -> bool:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def validate_config(config) -> bool:
    return True  # every setting has a default


def is_connected(config) -> bool:
    """Enabled by ``platforms.supernova_satellite.enabled: true`` or SUPERNOVA_SATELLITE_ENABLED."""
    if getattr(config, "enabled", False) or (getattr(config, "extra", None) or {}).get("enabled"):
        return True
    from gateway.platforms._shared import get_scoped_secret

    return str(get_scoped_secret("SUPERNOVA_SATELLITE_ENABLED", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _env_enablement() -> dict | None:
    from gateway.platforms._shared import get_scoped_secret, seed_extra_from_env

    if str(get_scoped_secret("SUPERNOVA_SATELLITE_ENABLED", "") or "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    return seed_extra_from_env((("SUPERNOVA_SATELLITE_HOST", "host", None),
                                ("SUPERNOVA_SATELLITE_PORT", "port", int)),
                               home_env="SUPERNOVA_SATELLITE_HOME_CHANNEL")


def parse_target_ref(ref: str):
    """``hermes send -t supernova_satellite:<satellite id>``: the id is the HELO id, used verbatim."""
    ref = (ref or "").strip()
    if not ref or any(c.isspace() for c in ref):
        return None
    return ref, None


def register(ctx) -> None:
    try:
        from . import cli
        ctx.register_cli_command(name="satellite", help="Set up this profile to talk to Supernova speakers",
                                 setup_fn=cli.register_cli, handler_fn=cli.dispatch)
    except Exception:
        logger.warning("Supernova satellites: failed to register the satellite command", exc_info=True)
    try:
        from .tools import register_tools
        register_tools(ctx)
    except Exception:
        logger.warning("Supernova satellites: failed to register end_conversation", exc_info=True)
    try:
        from .tools import hangup_written_as_text
        ctx.register_hook("transform_llm_output", hangup_written_as_text)
    except Exception:
        logger.warning("Supernova satellites: failed to register the text hang-up fallback", exc_info=True)
    try:
        from .stt import pre_transcription
        ctx.register_hook("pre_transcription", pre_transcription)
    except Exception:
        logger.warning("Supernova satellites: failed to register the Whisper words prompt", exc_info=True)
    try:
        from .cues import on_tool_start
        ctx.register_hook("on_tool_start", on_tool_start)
    except Exception:
        logger.warning("Supernova satellites: failed to register tool cues", exc_info=True)
    try:
        from .guard import silence_after_hangup
        ctx.register_middleware("llm_request", silence_after_hangup)
    except Exception:
        logger.warning("Supernova satellites: failed to register the hang-up guard", exc_info=True)
    try:
        from .prefix import stabilize_prefix
        ctx.register_middleware("llm_request", stabilize_prefix)
    except Exception:
        logger.warning("Supernova satellites: failed to register the prompt-prefix keeper", exc_info=True)
    try:
        from .tts_stream import SentencePCMProvider
        ctx.register_tts_provider(SentencePCMProvider())
    except Exception:
        logger.warning("Supernova satellites: failed to register sentence TTS streaming", exc_info=True)
    from .adapter import PLATFORM_HINT, SupernovaSatelliteAdapter
    ctx.register_platform(
        name="supernova_satellite", label="Supernova satellites",
        adapter_factory=lambda cfg: SupernovaSatelliteAdapter(cfg),
        check_fn=check_requirements, validate_config=validate_config, is_connected=is_connected,
        required_env=[], install_hint="pip install numpy onnxruntime",
        env_enablement_fn=_env_enablement, parse_target_ref_fn=parse_target_ref,
        cron_deliver_env_var="SUPERNOVA_SATELLITE_HOME_CHANNEL",
        allowed_users_env="SUPERNOVA_SATELLITE_ALLOWED_USERS",
        allow_all_env="SUPERNOVA_SATELLITE_ALLOW_ALL_USERS",
        display_tier="minimal",  # no tool-progress chatter: it would be read aloud
        display_overrides={"show_reasoning": False},  # reasoning is never spoken
        emoji="\U0001f50a", pii_safe=True, allow_update_command=False,
        platform_hint=PLATFORM_HINT)
