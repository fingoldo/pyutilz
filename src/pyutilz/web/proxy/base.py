"""Base proxy abstractions: ProxyProvider ABC and PortHealthTracker.

ProxyProvider defines the interface all proxy providers must implement.
PortHealthTracker provides thread-safe port banning for sticky-session proxies
(where each port maps to a different exit IP for some TTL).
"""

from __future__ import annotations

import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

_log = logging.getLogger(__name__)

__all__ = ["ProxyProvider", "PortHealthTracker", "ProxyConfig"]


@dataclass
class ProxyConfig:
    """Credential + endpoint configuration for a proxy provider."""

    user: str
    password: str = field(repr=False)  # a config that ends up in a log line or a traceback must not take the password along
    host: str
    base_port: int
    port_range: int = 500
    protocol: str = "http"


class _PortStats:
    """Per-port request outcomes within a sliding window."""

    __slots__ = ("outcomes",)

    def __init__(self) -> None:
        # Deque of (monotonic_time, is_error: bool), oldest first, so trim() can pop stale entries from the left.
        self.outcomes: Deque[tuple] = deque()

    def record(self, now: float, is_error: bool) -> None:
        """Append an outcome ``(now, is_error)`` to the sliding-window history."""
        self.outcomes.append((now, is_error))

    def trim(self, cutoff: float) -> None:
        """Drop outcomes recorded at or before ``cutoff``, keeping only entries within the window.

        Outcomes are appended in time order, so the stale ones are a prefix: popping from the left costs
        O(removed) instead of rebuilding the whole list on every call (this runs under the pool-wide lock).
        """
        outcomes = self.outcomes
        while outcomes and outcomes[0][0] <= cutoff:
            outcomes.popleft()

    @property
    def total(self) -> int:
        """Number of outcomes currently in the window."""
        return len(self.outcomes)

    @property
    def errors(self) -> int:
        """Number of error outcomes currently in the window."""
        return sum(1 for _, e in self.outcomes if e)

    @property
    def error_rate(self) -> float:
        """Fraction of outcomes in the window that were errors (0.0 if the window is empty)."""
        n = len(self.outcomes)
        return self.errors / n if n > 0 else 0.0


class PortHealthTracker:
    """Thread-safe tracker that bans ports whose error rate is statistically anomalous.

    Designed for sticky-session proxies (Decodo, Oxylabs, etc.) where each port
    offset maps to a different exit IP.

    **Ban logic**: all ports experience some baseline error rate.  A port is
    banned only when:

    1. It has at least *min_requests* outcomes in the sliding window, AND
    2. Its error rate is >= *ban_rate_multiplier* times the average error rate
       across all ports that also have >= *min_requests* outcomes.

    This avoids banning ports during normal background noise and only targets
    genuine outliers.

    Parameters
    ----------
    window : float
        Sliding window (seconds) for tracking outcomes.
    min_requests : int
        Minimum requests per port before it participates in comparison.
    ban_rate_multiplier : float
        A port is banned when ``port_error_rate >= avg_error_rate * multiplier``.
    ban_duration : float
        How long (seconds) a banned port stays excluded.
    min_errors : int
        Minimum number of errors a port must have before it can be banned.
        Prevents banning ports with a single fluke error even when the rate
        multiplier triggers.
    absolute_ban_rate : float
        Absolute error-rate threshold (0..1) that triggers a ban even when
        there are fewer than 2 qualified peers. The peer-comparison path
        cannot fire at startup or after a ban wipe -- every port is fresh or
        unqualified -- so a lone port with 100% errors would otherwise spin
        forever. **Default is 0.0 (disabled)** -- preserves the pre-wave-7
        behaviour for existing callers. Opt in by passing a positive value
        (e.g. 0.5 = ban a lone port at ≥50% error rate).
    """

    def __init__(
        self,
        window: float = 600.0,
        min_requests: int = 30,
        ban_rate_multiplier: float = 2.0,
        ban_duration: float = 900.0,
        min_errors: int = 2,
        absolute_ban_rate: float = 0.0,
    ) -> None:
        self._lock = threading.Lock()
        self._ports: Dict[int, _PortStats] = {}
        self._banned: Dict[int, float] = {}  # port_offset -> ban expiry (monotonic)
        self.window = window
        self.min_requests = min_requests
        self.ban_rate_multiplier = ban_rate_multiplier
        self.ban_duration = ban_duration
        self.min_errors = min_errors
        self.absolute_ban_rate = absolute_ban_rate

    def __getstate__(self) -> dict:
        """Drop the unpicklable ``threading.Lock`` (a fresh one is created in ``__setstate__``) --
        flagged by ``py_ci_shared.code_audit.unpicklable_resource_state``; this tracker isn't on any
        current pickling path, but the guard is cheap and matches the repo-wide convention."""
        state = self.__dict__.copy()
        state["_lock"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state and re-create the ``threading.Lock`` dropped by ``__getstate__``."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def _trim_all(self, now: float) -> None:
        """Remove stale outcomes outside the window (caller must hold _lock)."""
        cutoff = now - self.window
        empty = []
        for port, ps in self._ports.items():
            ps.trim(cutoff)
            if ps.total == 0:
                empty.append(port)
        for port in empty:
            del self._ports[port]

    def _maybe_ban(self, port_offset: int, now: float) -> None:
        """Check if *port_offset* should be banned relative to peers (caller holds _lock)."""
        ps = self._ports.get(port_offset)
        if ps is None or ps.total < self.min_requests or ps.errors < self.min_errors:
            return

        # Compute average error rate across all ports with enough data
        qualified: List[_PortStats] = [p for p in self._ports.values() if p.total >= self.min_requests]
        if len(qualified) < 2:
            # Peer-baseline path needs ≥2 qualified ports. Without a fallback,
            # a lone bad port at 100% error rate would never ban -- common at
            # startup (only one port seen requests) or after ban churn (peers
            # wiped). Absolute-rate fallback: if this port is clearly broken
            # on its own merits, ban it.
            if self.absolute_ban_rate > 0 and ps.error_rate >= self.absolute_ban_rate:
                self._banned[port_offset] = now + self.ban_duration
                self._ports.pop(port_offset, None)
                _log.warning(
                    "[PROXY] Port %d banned for %.0fs: absolute error rate %.1f%% >= threshold %.1f%% "
                    "(no peer baseline -- only %d qualified port(s))",
                    port_offset, self.ban_duration,
                    ps.error_rate * 100, self.absolute_ban_rate * 100, len(qualified),
                )
            return

        total_errors = sum(p.errors for p in qualified)
        total_reqs = sum(p.total for p in qualified)
        avg_rate = total_errors / total_reqs if total_reqs > 0 else 0.0

        if avg_rate <= 0:
            # No errors anywhere -- nothing to ban
            return

        port_rate = ps.error_rate
        if port_rate >= avg_rate * self.ban_rate_multiplier:
            self._banned[port_offset] = now + self.ban_duration
            # Clear this port's history so it starts fresh after ban
            self._ports.pop(port_offset, None)
            _log.warning(
                "[PROXY] Port %d banned for %.0fs: error rate %.1f%% vs avg %.1f%% "
                "(%.1fx, threshold %.1fx, %d ports compared)",
                port_offset, self.ban_duration,
                port_rate * 100, avg_rate * 100,
                port_rate / avg_rate, self.ban_rate_multiplier,
                len(qualified),
            )

    def report_error(self, port_offset: int) -> None:
        """Record a connection error for *port_offset*."""
        now = time.monotonic()
        with self._lock:
            self._trim_all(now)
            self._record_unlocked(port_offset, now, is_error=True)
            self._maybe_ban(port_offset, now)

    def report_success(self, port_offset: int) -> None:
        """Record a successful request for *port_offset*."""
        now = time.monotonic()
        with self._lock:
            # Trim here too: a pool that mostly succeeds otherwise retained one sample per
            # request per port for the process lifetime, since only report_error ever trimmed.
            self._trim_all(now)
            self._record_unlocked(port_offset, now, is_error=False)

    def _record_unlocked(self, port_offset: int, now: float, *, is_error: bool) -> None:
        """Record one request outcome for *port_offset* (caller must hold ``_lock``).

        2026-08-02 near-duplicate-function-body finding: report_error/report_success
        independently duplicated this setdefault-then-record step.
        """
        ps = self._ports.setdefault(port_offset, _PortStats())
        ps.record(now, is_error=is_error)

    def is_banned(self, port_offset: int) -> bool:
        """Check if *port_offset* is currently banned."""
        with self._lock:
            return self._is_banned_unlocked(port_offset)

    def _is_banned_unlocked(self, port_offset: int) -> bool:
        """Check ban status (caller must hold ``_lock``)."""
        expiry = self._banned.get(port_offset)
        if expiry is None:
            return False
        if time.monotonic() >= expiry:
            del self._banned[port_offset]
            return False
        return True

    def pick_port(self, port_range: int) -> int:
        """Pick a random non-banned port offset in ``[1, port_range]``; a range of 0 has no offsets to pick from, so it gives 0, the base port itself.

        Falls back to any port (logged) if no unbanned candidate is found after 10 tries.
        """
        # port_range=0 is how a single fixed proxy without a rotation range is written (mirrored by web.py's is_rotating_proxy() for the OTHER
        # proxy subsystem in this package, which recognizes a fixed min==max port the same way). The callers add the offset to the base port, so
        # anything but 0 would connect to the port after the configured one.
        if port_range <= 1:
            return max(port_range, 0)
        with self._lock:
            if not self._banned:
                return random.randint(1, port_range)  # nosec B311 - non-cryptographic random selection of a sticky-session proxy port offset for load spreading, not a security control
            for _ in range(10):
                candidate = random.randint(1, port_range)  # nosec B311 - same non-cryptographic port-offset selection, retried against the ban list
                if not self._is_banned_unlocked(candidate):
                    return candidate
            # Expire stale bans
            expired = [p for p, exp in self._banned.items() if time.monotonic() >= exp]
            for p in expired:
                del self._banned[p]
            # Regression fix: this fallback (give up after 10 random tries against the ban list,
            # return an unchecked random port) previously only LOGGED when >=90% of the pool was
            # banned, even though the exact same unchecked-fallback behavior fires below that
            # threshold too -- silently handing back a port already known to be misbehaving with
            # no log signal at all in the common case (e.g. 50% banned, 10 unlucky random draws).
            ban_ratio = len(self._banned) / port_range
            if ban_ratio >= 0.9:
                _log.warning(
                    "[PROXY] %d/%d ports banned -- using random (possibly-banned) port anyway",
                    len(self._banned), port_range,
                )
            else:
                _log.debug(
                    "[PROXY] gave up after 10 random draws against %d/%d banned ports -- using random (possibly-banned) port anyway",
                    len(self._banned), port_range,
                )
            return random.randint(1, port_range)  # nosec B311 - fallback random port pick after exhausting the unbanned-candidate search budget; still just load-spreading, not security-sensitive

    def stats(self) -> Dict[str, Any]:
        """Return current health stats (for debugging / metrics)."""
        now = time.monotonic()
        with self._lock:
            self._trim_all(now)
            qualified = {p: ps for p, ps in self._ports.items() if ps.total >= self.min_requests}
            total_errors = sum(ps.errors for ps in qualified.values())
            total_reqs = sum(ps.total for ps in qualified.values())
            avg_rate = total_errors / total_reqs if total_reqs > 0 else 0.0
            banned = [port for port, expiry in self._banned.items() if now < expiry]  # a ban that ran out stays in the dict until somebody asks for its port
            return {
                "banned_count": len(banned),
                "banned_ports": banned[:20],
                "tracked_ports": len(self._ports),
                "qualified_ports": len(qualified),
                "avg_error_rate": round(avg_rate, 4),
            }

    def reset(self) -> None:
        """Clear all tracking data."""
        with self._lock:
            self._ports.clear()
            self._banned.clear()


class ProxyProvider(ABC):
    """Abstract base class for proxy providers.

    Subclasses implement :meth:`proxy_url` and optionally override
    :meth:`verify` and provider-specific configuration.
    """

    def __init__(self, config: ProxyConfig, *, health_tracker: Optional[PortHealthTracker] = None) -> None:
        self.config = config
        self.health = health_tracker if health_tracker is not None else PortHealthTracker()

    @abstractmethod
    def proxy_url(self, port_offset: Optional[int] = None) -> str:
        """Return a full proxy URL (``protocol://user:pass@host:port``)."""

    def proxies(self, port_offset: Optional[int] = None) -> Dict[str, str]:
        """Return ``{http, https}`` dict for the ``requests`` library."""
        url = self.proxy_url(port_offset)
        return {"http": url, "https": url}

    def pick_port(self) -> int:
        """Pick a healthy port offset via the health tracker."""
        return self.health.pick_port(self.config.port_range)

    def report_error(self, port_offset: int) -> None:
        """Record a connection error for ``port_offset`` in the health tracker."""
        self.health.report_error(port_offset)

    def report_success(self, port_offset: int) -> None:
        """Record a successful request for ``port_offset`` in the health tracker."""
        self.health.report_success(port_offset)

    @property
    def name(self) -> str:
        """Provider name, defaulting to the concrete subclass's class name."""
        return self.__class__.__name__
