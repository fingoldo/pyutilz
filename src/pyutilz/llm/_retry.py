"""Shared retry configuration for LLM providers.

All providers use retry on network/transient errors so that long-running
pipeline batches survive temporary outages, rate-limit windows, and billing
pauses without operator intervention.

By default retries up to ``MAX_RETRY_ATTEMPTS`` times (configurable via the
``PYUTILZ_LLM_MAX_RETRIES`` environment variable, 0 = infinite), within a total
per-call deadline (``PYUTILZ_LLM_MAX_CALL_SECONDS``, default 7200, 0 = none) and a cap on
consecutive read timeouts (``PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS``, default 3, 0 = none).
"""

from __future__ import annotations  # PEP 604 in a runtime-evaluated annotation below; the floor is 3.8

import functools
import inspect
import logging
import time
import types
from typing import Any, Callable, TypeVar, cast

from pyutilz.core.env_number import env_int, env_number
from pyutilz.core.retry_after import retry_after_seconds
from pyutilz.llm._client_errors import raise_provider_error, section, status_of

logger = logging.getLogger(__name__)

#: How often one call is tried; 0 means without a limit. A negative number is refused: as a cap it would end the call after its FIRST attempt, the exact
#: opposite of the "0 = infinite" scale.
_DEFAULT_MAX_RETRY_ATTEMPTS = 50
MAX_RETRY_ATTEMPTS: int = env_int("PYUTILZ_LLM_MAX_RETRIES", _DEFAULT_MAX_RETRY_ATTEMPTS)


def log_retry(retry_state: Any) -> None:
    """Log a warning before each retry sleep, escalating severity."""
    exc = retry_state.outcome.exception()
    wait = retry_state.next_action.sleep if retry_state.next_action else 0
    attempt = retry_state.attempt_number
    level = logging.WARNING if attempt < 10 else logging.ERROR
    logger.log(
        level,
        "LLM call attempt %d failed (%s: %s), retrying in %.0fs...",
        attempt,
        type(exc).__name__,
        str(exc)[:200],
        wait,
    )


# Shared wait strategy: roughly doubling backoff (attempts 1-9 with multiplier=2/min=5/max=300
# actually produce 5, 5, 8, 16, 32, 64, 128, 256, 300 -- the first two attempts both floor at 5s
# before the doubling pattern becomes visible, not a clean 5/10/20/... sequence), capped at 300s
# (5 min), plus random jitter to avoid thundering herd.
@functools.lru_cache(maxsize=1)
def retry_wait() -> Any:
    """The shared wait strategy, built on first use so tenacity is imported lazily (the llm modules import without it)."""
    from tenacity import wait_exponential, wait_random

    return wait_exponential(multiplier=2, min=5, max=300) + wait_random(0, 5)


# ── Billing pauses get a grace window, not the full schedule ────────────────────────────────────
#
# HTTP 402 is retryable on purpose: a balance that runs out mid-batch is often topped up within
# minutes, and dropping the batch would be worse than pausing it. The tail is what was wrong.
#
# Measured on a live run against an empty OpenRouter balance: the shared policy retried a 402 fifty
# times with waits of 5, 10, 20, 40, 80, 160 and then 300s each -- about 3.8 HOURS of wall clock for
# one call. A consumer with five concurrent workers wedges all five for most of a working day, on a
# condition no amount of waiting resolves. The first six attempts already span five minutes; if the
# balance was going to be restored, it was restored long before attempt seven.
#
# A window in ELAPSED TIME rather than an attempt count, because "wait five minutes for a top-up" is
# the actual intent: it stays true if anyone retunes the backoff curve, while an attempt count
# silently changes meaning the moment the waits change.
BILLING_GRACE_SECONDS: float = env_number("PYUTILZ_LLM_BILLING_GRACE_SECONDS", 300.0)


# ── A total deadline per call, and a cap on back-to-back read timeouts ─────────────────────────────
#
# Without these the only elapsed-time stop was the 402 grace: 50 attempts, each allowed up to 3,000 s by the
# derived timeout, with up to 300 s of backoff between them, put the worst case for ONE call near 46 hours.
#
# The deadline is checked only BETWEEN attempts, never during one, so a long legitimate stream is never cut: an
# attempt that started before the deadline runs to its own timeout, and the deadline only refuses to start
# another. It is sized to let two full-length derived-timeout attempts (2 x 3,000 s) plus backoff fit.
_DEFAULT_MAX_CALL_SECONDS = 7200.0
_DEFAULT_MAX_CONSECUTIVE_TIMEOUTS = 3

#: Seconds after the first attempt started past which no further attempt is started. 0 disables the deadline.
MAX_CALL_SECONDS: float = env_number("PYUTILZ_LLM_MAX_CALL_SECONDS", _DEFAULT_MAX_CALL_SECONDS)
#: Consecutive read timeouts after which a call gives up. A silent route that times out at the derived ceiling
#: will do it again, and each such attempt may be billed upstream while it generated. 0 disables the cap.
MAX_CONSECUTIVE_TIMEOUTS: int = env_int("PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS", _DEFAULT_MAX_CONSECUTIVE_TIMEOUTS)

#: Exception class names that mean "the attempt waited for the model and gave up", across httpx and the SDKs.
_READ_TIMEOUT_NAMES = frozenset({"ReadTimeout", "APITimeoutError", "DeadlineExceeded", "TimeoutError"})
#: Those from before the model has the request. An SDK has one class for all timeouts, and the one of its HTTP client is the cause of that.
_EARLIER_TIMEOUT_NAMES = frozenset({"ConnectTimeout", "PoolTimeout", "WriteTimeout"})


def _is_read_timeout(exc: BaseException | None) -> bool:
    """True for a read-side timeout (httpx ``ReadTimeout``, SDK timeout errors, builtin ``TimeoutError``).

    Matched by class name through the MRO rather than by import: this module is imported by every provider, including ones with no HTTP client at all.
    A ``ConnectTimeout`` is not one: it fails fast and says nothing about a route that has gone silent.
    """
    if exc is None or type(exc.__cause__).__name__ in _EARLIER_TIMEOUT_NAMES:
        return False
    return any(cls.__name__ in _READ_TIMEOUT_NAMES for cls in type(exc).__mro__)


def _is_billing_pause(exc: BaseException | None) -> bool:
    """True for an HTTP 402 from any provider."""
    return exc is not None and status_of(exc) == 402


def parse_retry_after(resp: Any) -> float | None:
    """Seconds that a reply asks to wait, from ``retry-after-ms`` or else ``Retry-After``; None when it names no usable number.

    Providers (Anthropic, OpenAI, Gemini) send it with a 429, and waiting that long is cheaper than running into the limit again. The form with a date
    counts as none, and the usual backoff applies: a wait until a date is wrong by as much as the two clocks differ.
    """
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    for keys, per_second in ((("retry-after-ms", "x-retry-after-ms"), 1000.0), (("retry-after", "x-retry-after"), 1.0)):
        for key in keys:
            value = retry_after_seconds(headers.get(key))
            if value is not None:
                return value / per_second
    return None


def requested_pause(exc: BaseException | None) -> float | None:
    """The pause that the reply behind ``exc`` asks for: in its headers, see :func:`parse_retry_after`, or in its body, as Google does."""
    in_headers = parse_retry_after(getattr(exc, "response", None))
    return _pause_in_body(getattr(exc, "details", None)) if in_headers is None else in_headers


def _pause_in_body(body: Any) -> float | None:
    """Seconds from the ``retryDelay`` that Google puts into the body of a 429, such as ``"13s"``; None when there is none.

    It stands in one of the ``details`` of the error, a ``google.rpc.RetryInfo``: "Clients should wait at least this long between retrying the same request"
    (https://github.com/googleapis/googleapis/blob/master/google/rpc/error_details.proto).
    """
    details = section(body, "error").get("details")
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and "retryDelay" in detail:
            return retry_after_seconds(str(detail["retryDelay"]).rstrip("s"))
    return None


def wait_honoring_retry_after(base_wait: Any) -> Any:
    """A tenacity wait: ``base_wait``'s delay, or the server's ``Retry-After`` when that is longer. It only ever lengthens the backoff.

    A pause that would last beyond the deadline of the call is never slept: ``_stop_policy`` ends the call before that.
    """

    def _wait(retry_state: Any) -> float:
        """The base backoff, raised to the server's Retry-After when it asked for longer."""
        delay = float(base_wait(retry_state))
        outcome = getattr(retry_state, "outcome", None)
        hint = requested_pause(outcome.exception()) if outcome is not None and outcome.failed else None
        return delay if hint is None else max(delay, hint)

    return _wait


def _waits_for_top_up(exc: BaseException | None) -> bool:
    """True when the caller has asked to wait for a top-up however long it takes; ``DeepSeekProvider`` marks the reply for that."""
    return getattr(getattr(exc, "response", None), "wait_for_top_up", False) is True


def _is_told_not_to_repeat(exc: BaseException | None) -> bool:
    """Whether the server says in ``x-should-retry`` that the request is not to be sent again. The SDKs of Anthropic and OpenAI obey that header, too."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers or str(headers.get("x-should-retry")).lower() != "false":
        return False
    logger.info("Not repeating the call after %s: the server asks not to (x-should-retry: false)", type(exc).__name__)
    return True


def _stop_policy(retry_state: Any) -> bool:
    """The shared attempt cap, plus a total deadline, a consecutive-timeout cap, a billing-pause cut-off and the wish of the server."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if _waits_for_top_up(exc):
        return False
    if _is_told_not_to_repeat(exc) or _over_the_deadline(retry_state, exc):
        return True
    return _over_a_cap(retry_state, exc)


def _next_pause(retry_state: Any, exc: BaseException | None) -> float:
    """Seconds until the next attempt: the planned pause, or the one that the server asks for."""
    planned = getattr(retry_state, "upcoming_sleep", None)
    if planned is None:
        # tenacity before 8.3 plans the pause after this decision, so it is worked out here. Only the random part of the real one can differ.
        wait = getattr(getattr(retry_state, "retry_object", None), "wait", None)
        planned = wait(retry_state) if callable(wait) else 0.0
    requested = requested_pause(exc)
    return max(float(planned), 0.0 if requested is None else requested)


def _over_the_deadline(retry_state: Any, exc: BaseException | None) -> bool:
    """Whether the next attempt would start after the deadline of the call, or the grace for an empty account has passed.

    A method that takes ``until`` as a keyword, a moment of ``time.monotonic()``, has a deadline of its caller in it.
    """
    elapsed = retry_state.seconds_since_start or 0.0
    pause = _next_pause(retry_state, exc)
    until = (getattr(retry_state, "kwargs", None) or {}).get("until")
    if until is not None and time.monotonic() + pause > until:
        return True
    if MAX_CALL_SECONDS and elapsed + pause >= MAX_CALL_SECONDS:
        logger.error(
            "Giving up after %.0fs across %d attempt(s): the call deadline is %.0fs (PYUTILZ_LLM_MAX_CALL_SECONDS, 0 = none), "
            "and the next attempt would start in %.0fs.",
            elapsed, retry_state.attempt_number, MAX_CALL_SECONDS, pause,
        )
        return True
    if _is_billing_pause(exc) and elapsed >= BILLING_GRACE_SECONDS:
        logger.error(
            "Giving up after %.0fs of HTTP 402 (account out of credits). "
            "Retrying further cannot help: top up the balance and re-run. "
            "Set PYUTILZ_LLM_BILLING_GRACE_SECONDS to change the wait.",
            elapsed,
        )
        return True
    return False


def _over_a_cap(retry_state: Any, exc: BaseException | None) -> bool:
    """Whether the call has had its read timeouts in a row, or all its attempts. The settings are read here, so a changed one holds at once."""
    # The streak lives on the RetryCallState, which tenacity creates per call, so it never leaks between calls.
    streak = getattr(retry_state, "_pyutilz_timeout_streak", 0)
    streak = streak + 1 if _is_read_timeout(exc) else 0
    retry_state._pyutilz_timeout_streak = streak
    if MAX_CONSECUTIVE_TIMEOUTS and streak >= MAX_CONSECUTIVE_TIMEOUTS:
        logger.error(
            "Giving up after %d consecutive read timeouts: the route is not answering within the timeout "
            "(PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS, 0 = no cap).",
            streak,
        )
        return True
    return MAX_RETRY_ATTEMPTS != 0 and int(retry_state.attempt_number) >= MAX_RETRY_ATTEMPTS


_STOP = _stop_policy


class _Failed:
    """How an attempt ended, in the form in which tenacity keeps it."""

    failed = True

    def __init__(self, error: BaseException) -> None:
        self._error = error

    def exception(self) -> BaseException:
        """The error that ended the attempt."""
        return self._error


class ManualAttempts:
    """The attempts of one call in a loop that tenacity cannot wrap, an async generator for one.

    It has the fields of tenacity's ``RetryCallState`` that the policy above reads, so a stream gives up under the same rules as any other call.
    """

    def __init__(self) -> None:
        self.attempt_number = 0
        self.outcome: _Failed | None = None
        self.upcoming_sleep = 0.0
        self._started = time.monotonic()

    @property
    def seconds_since_start(self) -> float:
        """Seconds since this call began."""
        return time.monotonic() - self._started

    def give_up_after(self, error: BaseException, pause: float) -> bool:
        """Whether the policy ends the call, now that the present attempt has failed with ``error`` and the next one would start after ``pause`` seconds."""
        self.outcome = _Failed(error)
        self.upcoming_sleep = pause
        return _STOP(self)


def infinite_retry_kwargs() -> dict[str, Any]:
    """Common tenacity kwargs for retry on transient errors. Each provider supplies its own ``retry=`` predicate."""
    return dict(wait=wait_honoring_retry_after(retry_wait()), stop=_STOP, before_sleep=log_retry, reraise=True)


def retry_if(predicate: Callable[[BaseException], bool]) -> Callable[[], dict[str, Any]]:
    """A policy for :func:`lazy_retry`: the pauses and limits above, for the failures of which ``predicate`` says that they may pass."""

    def policy() -> dict[str, Any]:
        """The arguments of ``tenacity.retry``, built on the first call."""
        from tenacity import retry_if_exception

        return {"retry": retry_if_exception(predicate), **infinite_retry_kwargs()}

    return policy


_F = TypeVar("_F", bound=Callable[..., Any])


class _LazyRetry:
    """A method whose tenacity policy is built on first use, keeping tenacity's ``.retry`` / ``__wrapped__`` surface.

    An error of the HTTP client or of a vendor's SDK that ends the call leaves it as an ``LLMProviderError`` as well, see ``_client_errors``.
    """

    def __init__(self, fn: Callable[..., Any], factory: Callable[[], dict[str, Any]]) -> None:
        self.__wrapped__ = fn
        self.__name__ = getattr(fn, "__name__", "retrying")
        self.__doc__ = fn.__doc__
        self._factory = factory
        self._built: Any = None

    def _policy(self) -> Any:
        """Build the tenacity-wrapped function on first use and reuse it afterwards."""
        if self._built is None:
            from tenacity import retry

            self._built = retry(**self._factory())(self.__wrapped__)  # type: ignore[call-overload]  # tenacity's retry() overloads don't resolve through a **dict unpack
        return self._built

    @property
    def retry(self) -> Any:
        """tenacity's ``Retrying`` object (stop/wait are read and assigned through it, as on a plain tenacity wrapper)."""
        return self._policy().retry

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.__wrapped__):
            return self._awaited(*args, **kwargs)
        try:
            return self._policy()(*args, **kwargs)
        except Exception as exc:
            raise_provider_error(exc)

    async def _awaited(self, *args: Any, **kwargs: Any) -> Any:
        """The call of an asynchronous method."""
        try:
            return await self._policy()(*args, **kwargs)
        except Exception as exc:
            raise_provider_error(exc)

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        """Return the descriptor on class access and a bound method on instance access."""
        if obj is None:
            return self
        return types.MethodType(self, obj)


def lazy_retry(factory: Callable[[], dict[str, Any]]) -> Callable[[_F], _F]:
    """Tenacity ``@retry`` whose policy comes from ``factory()`` on the first call, not at decoration time.

    Decoration-time construction imports tenacity (and any SDK the policy names) at class definition, which makes the
    module unimportable without the optional extra. The policy is built once and cached; retry behaviour is unchanged.
    No attempt but the first starts after ``until``, if the function takes that keyword, a moment of ``time.monotonic()``.
    """

    def decorate(fn: _F) -> _F:
        """Wrap fn in a lazily-built tenacity policy."""
        return cast(_F, _LazyRetry(fn, factory))

    return decorate


def __getattr__(name: str) -> Any:
    """Back-compat names ``RETRY_WAIT`` and ``INFINITE_RETRY_KWARGS``, resolved lazily (importing them builds tenacity objects)."""
    if name == "RETRY_WAIT":
        return retry_wait()
    if name == "INFINITE_RETRY_KWARGS":
        return infinite_retry_kwargs()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
