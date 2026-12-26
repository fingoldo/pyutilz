"""Minimal configuration for LLM providers.

Reads API keys from environment variables, and from a ``.env`` file only when one is named
explicitly (``get_llm_settings(env_file=...)`` or ``PYUTILZ_LLM_ENV_FILE``) -- never from whatever
``.env`` happens to sit in the process's current working directory.
Callers can also inject their own settings object into the factory.
"""

import functools
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Optional, Union

from pyutilz.core.env_number import env_number
from pyutilz.llm._unset import UNSET_ENV_FILE, _Unset

if TYPE_CHECKING:
    # Static alias only: the runtime class is built lazily by _llm_settings_class() (see __getattr__ below).
    LLMSettings = Any

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _llm_settings_class() -> type:
    """Build the ``LLMSettings`` pydantic class on first use, so importing this module needs no pydantic (see ``__getattr__``)."""
    from pydantic import SecretStr
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class LLMSettings(BaseSettings):
        """LLM provider settings loaded from environment variables."""

        # No default env_file: see get_llm_settings() for why a bare relative ".env" (resolved against
        # whatever directory the process happens to be in) is not a safe place to read API keys from.
        # Callers who want one pass it explicitly, or set PYUTILZ_LLM_ENV_FILE.
        model_config = SettingsConfigDict(
            env_file=None,
            env_file_encoding="utf-8-sig",  # reads plain UTF-8 too; with "utf-8" the mark that Windows editors put first hid the key in the first line
            extra="ignore",
        )

        anthropic_api_key: Optional[SecretStr] = None
        gemini_api_key: Optional[SecretStr] = None
        deepseek_api_key: Optional[SecretStr] = None
        xai_api_key: Optional[SecretStr] = None
        openai_api_key: Optional[SecretStr] = None
        openrouter_api_key: Optional[SecretStr] = None

    return LLMSettings


def __getattr__(name: str) -> Any:
    """Resolve ``LLMSettings`` lazily: the pydantic-settings class is built on first access, not at import."""
    if name == "LLMSettings":
        return _llm_settings_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Regression fix (2026-07-21 audit round 2, LOW): a plain ``@lru_cache`` cached the *one*
# ``LLMSettings()`` instance for the entire process lifetime -- an API-key rotation (a new
# ``.env`` value or environment variable) never took effect without a full process restart.
# A short TTL removes the "stuck forever" failure mode while still avoiding a
# ``LLMSettings()``/``.env`` re-read on every single call (this is looked up once per
# ``get_llm_provider()`` call, including cache HITS -- see factory.py).
_SETTINGS_TTL_SECONDS = env_number("PYUTILZ_LLM_SETTINGS_TTL_SECONDS", 60.0)
_settings_lock = threading.Lock()
_cached_settings: Optional["LLMSettings"] = None
_cached_settings_at: float = float("-inf")
# Sentinel distinguishing "caller said nothing" (consult PYUTILZ_LLM_ENV_FILE) from an explicit
# ``env_file=None`` (environment variables only) -- None is a meaningful value here, so it cannot
# double as the default. An enum member, not a string: a string sentinel compared with `is` matched only while
# CPython happened to intern it, so a caller passing a built "<unset>" path was read as a path and a literal one as unset.
_UNSET_ENV_FILE = UNSET_ENV_FILE
_cached_env_file: Union[str, _Unset, None] = _UNSET_ENV_FILE


def get_llm_settings(env_file: Union[str, _Unset, None] = _UNSET_ENV_FILE) -> "LLMSettings":
    """Get the LLM settings instance, refreshed at most once per ``_SETTINGS_TTL_SECONDS``
    (default 60s, override via ``PYUTILZ_LLM_SETTINGS_TTL_SECONDS``).

    ``env_file`` selects where API keys may be read from besides the process environment:

    * omitted (the default) -- the ``.env`` named by ``PYUTILZ_LLM_ENV_FILE`` if that variable is
      set, else no ``.env`` at all;
    * an explicit path -- read that file;
    * ``None`` -- environment variables only.

    Historically this was a bare relative ``".env"``, which pydantic-settings resolves against the
    process's CURRENT WORKING DIRECTORY at instantiation time. Running a pyutilz-based tool from a
    directory the user does not control (a cloned third-party repo, a shared scratch dir, an
    extracted archive) silently adopted that directory's ``.env`` for any key not already set in the
    real environment -- every subsequent LLM call billed to, and its prompts sent under, a key chosen
    by whoever wrote the file, with no log line naming it. An explicit, operator-chosen anchor
    replaces the implicit cwd one, and the path actually read is logged at INFO.

    Call :func:`clear_llm_settings_cache` to force an immediate reload (e.g. right after an
    operator-initiated API-key rotation) instead of waiting out the TTL. A call with an ``env_file``
    different from the cached one bypasses the TTL and reloads.
    """
    if env_file is _UNSET_ENV_FILE:
        raw_env_file = os.environ.get("PYUTILZ_LLM_ENV_FILE", "").strip()
        env_file = raw_env_file if raw_env_file else None
    global _cached_settings, _cached_settings_at, _cached_env_file
    now = time.monotonic()
    with _settings_lock:
        if _cached_settings is not None and _cached_env_file == env_file and (now - _cached_settings_at) < _SETTINGS_TTL_SECONDS:
            return _cached_settings
        if env_file is not None and os.path.isfile(env_file):
            logger.info("LLM settings: reading .env from %s", os.path.abspath(env_file))
        _cached_env_file = env_file
        # _env_file overrides model_config's env_file for this instantiation; pydantic-settings
        # ignores a non-existent path, and process env vars keep precedence over it either way.
        # The ignore below: `_env_file` is pydantic-settings' documented per-instantiation
        # override of model_config's env_file, but BaseSettings.__init__ is typed with only the
        # model's own fields, so mypy sees it as an unexpected keyword.
        _cached_settings = _llm_settings_class()(_env_file=env_file)  # type: ignore[call-arg]
        _cached_settings_at = now
        return _cached_settings


def clean_api_key(provider: str, api_key: str) -> str:
    """``api_key`` without the white space around it: a key read from a file or a console often ends in a line break.

    No HTTP header can hold one, nor any control character, nor a letter beyond ASCII. With such a key every request would fail like a broken connection
    and be repeated for hours, and some clients show the key in their error.

    Args:
        provider: The name of the provider, for the error text.
        api_key: The key as it was read.

    Returns:
        The key without surrounding white space.

    Raises:
        ValueError: there is one inside of the key. The text does not show the key.
    """
    key = api_key.strip()
    if not (key.isascii() and key.isprintable()):
        raise ValueError(
            f"The {provider} API key holds a line break, another control character or a letter that is not ASCII, such as a typographic quote. "
            "No HTTP header can carry that; the key was probably copied over two lines or together with other text."
        )
    return key


def resolve_api_key(provider: str, variable: str, api_key: Optional[str], stored: Any) -> str:
    """The key for ``provider``: ``api_key`` when the caller gave one, else ``stored``, the ``SecretStr`` that the settings hold, or None.

    Args:
        provider: The name of the provider.
        variable: The environment variable named in the error text.
        api_key: The caller's key, or None.
        stored: The key from the settings, or None.

    Returns:
        The cleaned key.

    Raises:
        ValueError: there is no key, and the text says where one is looked for; or the key cannot be one, see :func:`clean_api_key`.
    """
    key = "" if api_key is None else clean_api_key(provider, api_key)
    if not key and stored is not None:
        key = clean_api_key(provider, str(stored.get_secret_value()))
    if not key:
        raise ValueError(
            f"{provider} API key not provided: pass api_key=, set {variable} in the environment, "
            f"or name a .env file that holds it in PYUTILZ_LLM_ENV_FILE{_about_env_file(variable)}."
        )
    return key


def _about_env_file(variable: str) -> str:
    """Why the file in ``PYUTILZ_LLM_ENV_FILE`` gave no key, for the end of a sentence; "" when the variable is not set."""
    named = os.environ.get("PYUTILZ_LLM_ENV_FILE", "").strip()
    if not named:
        return ""
    return f" (it names {named}, which {f'holds no {variable}' if os.path.isfile(named) else 'does not exist'})"


def clear_llm_settings_cache() -> None:
    """Force the next :func:`get_llm_settings` call to re-read environment variables/``.env``.

    Use after rotating an API key so the new value takes effect immediately rather than waiting
    out ``_SETTINGS_TTL_SECONDS``.
    """
    global _cached_settings, _cached_settings_at, _cached_env_file
    with _settings_lock:
        _cached_settings = None
        _cached_settings_at = float("-inf")
        _cached_env_file = _UNSET_ENV_FILE
