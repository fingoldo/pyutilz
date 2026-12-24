"""Thread-safe, hot-reloadable TOML configuration.

Watches a TOML file via mtime comparison (no background thread).
On each ``get()`` call, checks whether the file has changed and reloads
if necessary.  Thread-safe via a single ``threading.Lock``.

Usage::

    from pyutilz.system.config import TomlLiveConfig

    cfg = TomlLiveConfig("config.toml")
    value = cfg.get("section", "key", default=42, type_=int)

Features:
- Mtime-based debounced reload (configurable interval, default 5s)
- Type-casting with fallback chain: TOML value -> *default* -> *defaults* dict
- Lists and dicts returned as-is (no casting)
- Parse errors keep previous config (never crashes a running pipeline)
- File deletion keeps previous config + logs warning
- Change logging (every key that changed)
- Pure stdlib + tomllib (no pydantic dependency)
"""

from __future__ import annotations

import logging
import math
import threading
import time

try:
    import tomllib  # stdlib since Python 3.11 (PEP 680)
except ImportError:  # Python 3.8-3.10: declared as a conditional core dependency (see pyproject.toml)
    import tomli as tomllib  # type: ignore[no-redef]
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

#: What a string may say where a flag is wanted.
_BOOL_WORDS = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False}


class TomlLiveConfig:
    """Thread-safe, hot-reloadable TOML config with mtime-based refresh.

    Parameters
    ----------
    path : Path or str
        Path to the TOML file.
    check_interval : float
        Minimum seconds between mtime checks (default 5.0).
    defaults : dict or None
        Flat ``{section: {key: value}}`` dict used as last-resort fallback
        when a key is missing from both the file and the *default* argument.
    logger : logging.Logger or None
        Logger for warnings and change notifications.  Falls back to the
        module-level logger if not provided.
    """

    def __init__(
        self,
        path: Path | str,
        check_interval: float = 5.0,
        defaults: dict[str, dict[str, Any]] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._path = Path(path)
        self._check_interval = check_interval
        self._defaults: dict[str, dict[str, Any]] = defaults or {}
        self._log = logger or _log
        # RLock, not Lock: `_reload()` runs under `_maybe_reload()`'s lock (line ~128), and a
        # subclass overriding `_reload()` to assign through the public `data` setter (the
        # documented, thread-safe way to replace data, see that setter's docstring) would
        # otherwise deadlock re-acquiring a plain Lock already held by the same thread.
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._mtime: float = 0.0
        self._last_check: float = 0.0
        self._reload()

    def __getstate__(self) -> dict:
        """Drop the unpicklable ``threading.Lock`` (a fresh one is created in ``__setstate__``) --
        flagged by ``py_ci_shared.code_audit.unpicklable_resource_state``; this config object isn't
        on any current pickling path, but the guard is cheap and matches the repo-wide convention."""
        state = self.__dict__.copy()
        state["_lock"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state and re-create the ``threading.RLock`` dropped by ``__getstate__``."""
        self.__dict__.update(state)
        self._lock = threading.RLock()

    # ── Internal reload logic ──────────────────────────────────────────

    def _reload(self) -> None:
        """Read and parse the TOML file.

        On parse error or missing file, keeps previous data and logs a
        warning so that a typo never crashes a running pipeline.
        """
        # Stat BEFORE reading: an edit landing between the read and the stat would otherwise be
        # recorded as already seen and never reloaded (audit C-01). Recording the pre-read mtime
        # means any later write carries a newer mtime and triggers the next reload.
        pre_mtime: float | None
        try:
            pre_mtime = self._path.stat().st_mtime
        except OSError:
            pre_mtime = None
        try:
            raw = self._path.read_bytes()
            new_data = tomllib.loads(raw.decode("utf-8-sig"))  # Windows PowerShell 5.1 writes a byte order mark
        except FileNotFoundError:
            if self._data:
                self._log.warning(
                    "Config file %s not found -- keeping previous values", self._path,
                )
            else:
                # First load with no file -- start with empty config (defaults used).
                self._mtime = 0.0
            return
        except OSError as exc:
            # Any other OS-level failure (on Windows most commonly PermissionError / WinError 32
            # while an editor still holds the file open mid-save -- exactly when the mtime just
            # changed and a reload fires) must keep the previous config rather than crash the
            # running pipeline this class exists to protect.
            self._log.warning(
                "Config file %s unreadable (keeping previous values): %s", self._path, exc,
            )
            return
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            self._log.warning(
                "Config parse error (keeping previous values): %s: %s", self._path, exc,
            )
            if pre_mtime is not None:
                self._mtime = pre_mtime
            return

        with self._lock:
            self._data = new_data
        if pre_mtime is not None:
            self._mtime = pre_mtime

    def _maybe_reload(self) -> None:
        """Check mtime and reload if the file changed (debounced)."""
        now = time.monotonic()
        if now - self._last_check < self._check_interval:
            return
        with self._lock:
            if now - self._last_check < self._check_interval:
                return  # double-check after lock
            self._last_check = now
            try:
                mt = self._path.stat().st_mtime
            except OSError as exc:
                if self._data:
                    self._log.warning(
                        "Config file %s unstattable (%s) -- keeping previous values",
                        self._path, exc,
                    )
                return
            if mt != self._mtime:
                self._log.info("Config file changed, reloading: %s", self._path)
                old_data = self._data
                self._reload()
                self._log_changes(old_data, self._data)

    # ── Public API ─────────────────────────────────────────────────────

    def get(
        self,
        section: str,
        key: str,
        default: Any = None,
        type_: type = int,
    ) -> Any:
        """Return a config value, falling back to *default* then *defaults*.

        Lists and dicts are returned as-is (no casting).
        If the TOML value cannot be cast to *type_*, logs a warning and
        returns the fallback instead of crashing.
        """
        self._maybe_reload()
        # Read the reference under the lock (audit C-08); the section dict itself is only read below.
        with self._lock:
            section_data = self._data.get(section)
        if section_data is not None and not isinstance(section_data, dict):
            # `limits = 5` or `[[limits]]` where `[limits]` was meant
            self._log.warning("config [%s] is %s and not a table; its keys are taken as missing", section, type(section_data).__name__)
            section_data = None
        val = section_data.get(key) if section_data is not None else None
        if val is not None:
            if isinstance(val, (list, dict)):
                return val
            # Skip the type cast when the value already has the right type --
            # TOML parses floats/ints/bools natively so type_() is usually a
            # no-op coercion that still costs a Python function call.
            # bool is a subclass of int in Python, so `isinstance(True, int)` is True -- without
            # excluding it explicitly, the default type_=int would let a TOML bool alias past the
            # cast entirely (isinstance(val, type_) short-circuits), returning a bool where an int
            # was requested.
            bool_int_alias = isinstance(val, bool) and type_ is not bool
            if bool_int_alias or (type_ is not type(val) and not isinstance(val, type_)):
                if type_ is int and isinstance(val, float) and math.isfinite(val) and val != int(val):
                    # A successful-but-lossy cast used to be completely silent: timeout_sec = 0.5
                    # read with the type_=int default became 0, i.e. no timeout at all.
                    self._log.warning(
                        "config [%s].%s: float %r truncated to int %d by type_=int; pass type_=float to keep precision",
                        section, key, val, int(val),
                    )
                try:
                    if type_ is bool and isinstance(val, str):
                        return _BOOL_WORDS[val.strip().lower()]  # bool("false") is True
                    return type_(val)
                except (TypeError, ValueError, OverflowError, KeyError) as exc:
                    # Regression fix: when the caller passed no `default` and `self._defaults`
                    # has no matching entry, this used to fall back to a hardcoded `0` --
                    # regardless of `type_` (even for type_=str/float) and regardless of what
                    # `0` actually means for THIS setting. A single bad value in a hot-reloaded
                    # TOML file (this class's whole purpose) could silently turn e.g.
                    # max_retries=0 (retry loop body never executes) or
                    # min_free_gb_threshold=0 (a disk-space safety check that always passes)
                    # into a semantically-arbitrary number, with only a warning log easy to miss.
                    # `None` forces the caller's own downstream logic to explicitly handle "no
                    # valid value" instead of silently proceeding with a number that looks legitimate.
                    fallback = default if default is not None else (self._defaults.get(section) or {}).get(key)
                    self._log.warning(
                        "config [%s].%s: bad value %r (%s), using %s",
                        section, key, val, exc, fallback,
                    )
                    return fallback
            return val
        if default is not None:
            return default
        section_defaults = self._defaults.get(section)
        return section_defaults.get(key) if section_defaults is not None else None

    def get_section(self, section: str) -> dict[str, Any]:
        """Return the entire section dict (triggers reload check once).

        Faster than N individual ``get()`` calls when reading several keys
        from the same section -- ``_maybe_reload()`` is called only once and
        the section dict is looked up only once.  Returns an empty dict if
        the section is missing.
        """
        self._maybe_reload()
        with self._lock:
            # `in` rather than `or`, so a legitimately-empty [section] in the file is honoured
            # instead of silently falling through to the defaults, and a COPY, so a caller's
            # local override cannot rewrite the running config (or, worse, the shared defaults).
            if isinstance(self._data.get(section), dict):
                return dict(self._data[section])
            return dict(self._defaults.get(section) or {})

    @property
    def data(self) -> dict[str, Any]:
        """Return a shallow copy of the full config dict (triggers lazy reload check).

        A copy, not the live dict: handing out the internal object let any caller rewrite the
        running config in place, bypassing the lock the setter takes.
        """
        self._maybe_reload()
        with self._lock:
            return dict(self._data)

    @data.setter
    def data(self, value: dict[str, Any]) -> None:
        """Replace config data programmatically (e.g. after validation).

        Regression fix: this used to bypass ``self._lock``, breaking the class's own documented
        "Thread-safe via a single threading.Lock" contract -- a background mtime-triggered
        reload (``_reload()``, always called under the lock from ``_maybe_reload()``) racing this
        setter on another thread was a plain lost-update: whichever assignment landed last won
        non-deterministically, with no error and no way for either caller to know it lost.
        """
        with self._lock:
            # Store a copy (audit C-08): keeping the caller's dict by reference let later
            # mutations by the caller change the running config with no lock.
            self._data = dict(value)

    # ── Change logging ─────────────────────────────────────────────────

    def _log_changes(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        """Log every parameter that changed between two config snapshots."""
        all_sections = set(old) | set(new)
        for section in sorted(all_sections):
            old_sec = old.get(section, {})
            new_sec = new.get(section, {})
            if not isinstance(old_sec, dict) or not isinstance(new_sec, dict):
                if old_sec != new_sec:
                    self._log.info("[config] [%s] changed: %r -> %r", section, old_sec, new_sec)
                continue
            all_keys = set(old_sec) | set(new_sec)
            for key in sorted(all_keys):
                old_val = old_sec.get(key)
                new_val = new_sec.get(key)
                if old_val != new_val:
                    self._log.info(
                        "[config] [%s].%s changed: %r -> %r",
                        section, key, old_val, new_val,
                    )
