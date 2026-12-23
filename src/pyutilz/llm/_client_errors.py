"""Errors of HTTP clients and vendor SDKs as :class:`LLMProviderError`.

A call that fails for good ends with what the client raised last: an ``httpx.ReadTimeout``, an ``anthropic.InternalServerError``. Neither was an
``LLMProviderError``, so ``except LLMProviderError``, the documented catch-all, did not catch an ordinary outage. The error that leaves a provider is both
now: an ``LLMProviderError``, and an instance of the class that the client raised, with the same name, text and attributes. Handlers of either kind catch it.
"""

from __future__ import annotations

import asyncio
import functools
import sys
from typing import Any, NoReturn

from pyutilz.llm.exceptions import LLMProviderError

__all__ = ["as_provider_error", "is_bad_address", "is_transport_error", "raise_provider_error", "status_of"]

#: The HTTP clients that have a ``TransportError``. The SDK of Anthropic is built on ``httpx2`` from 1.0 on, that of Google can use either.
_HTTPX = ("httpx", "httpx2")
#: Top-level packages whose exceptions tell about a request to a provider.
_CLIENT_PACKAGES = frozenset({*_HTTPX, "httpcore", "httpcore2", "aiohttp", "anthropic", "google", "openai"})
#: What the standard library raises for a connection that fails or takes too long; asyncio has a timeout class of its own before Python 3.11.
_CONNECTION_ERRORS = (ConnectionError, TimeoutError, asyncio.TimeoutError)


def as_provider_error(exc: Exception) -> Exception:
    """``exc`` as an ``LLMProviderError`` that is still an instance of its own class; ``exc`` itself when it is one already, or no error of a client.

    Besides the attributes of ``exc`` the answer has ``original`` (``exc``), ``message``, and ``details``: a dict with the ``status_code`` of the reply, if any.
    An SDK may use the last two names itself, for something else or for None. That of Google has the body of the reply in ``details``, which stays there. That
    of Anthropic has an object, which only ``original.details`` still is.
    """
    cls: type = type(exc)
    if isinstance(exc, LLMProviderError) or not _is_client_error(cls):
        return exc
    error = _restored(_joint_class(cls), exc.args, exc.__dict__)
    status, theirs, message = status_of(exc), exc.__dict__.get("details"), exc.__dict__.get("message")
    error.__dict__["original"] = exc
    error.__dict__["message"] = message if isinstance(message, str) else str(exc)
    error.__dict__["details"] = {**(theirs if isinstance(theirs, dict) else {}), **({} if status is None else {"status_code": status})}
    error.__cause__ = exc.__cause__
    return error.with_traceback(exc.__traceback__)


def raise_provider_error(exc: Exception) -> NoReturn:
    """Raise ``exc`` in the form of :func:`as_provider_error`, with its own traceback and cause. For the end of an ``except`` block."""
    error = as_provider_error(exc)
    if error is exc:
        raise exc
    # Not "from exc": a log would then show the same error twice. It stays at hand as ``error.original``.
    raise error from exc.__cause__


def _is_client_error(cls: type) -> bool:
    """Whether ``cls`` is a connection error, or comes from an HTTP client or the SDK of a vendor."""
    return issubclass(cls, _CONNECTION_ERRORS) or any(base.__module__.partition(".")[0] in _CLIENT_PACKAGES for base in cls.__mro__)


def status_of(exc: BaseException) -> int | None:
    """The HTTP status of the reply behind ``exc``: httpx keeps it on the response, the SDK of Anthropic on the error, that of Google as ``code``."""
    candidates = (getattr(getattr(exc, "response", None), "status_code", None), getattr(exc, "status_code", None), getattr(exc, "code", None))
    return next((value for value in candidates if isinstance(value, int) and not isinstance(value, bool)), None)


def is_bad_address(exc: BaseException | None) -> bool:
    """Whether ``exc`` says that an address is no http(s) address. It stays one, however often it is tried."""
    return type(exc).__name__ == "UnsupportedProtocol"


def is_transport_error(exc: BaseException) -> bool:
    """Whether ``exc`` tells of a connection that failed, so that the next one may work.

    The classes come from the clients that are loaded: whatever raised ``exc`` has loaded its own, and the other one need not be installed.
    """
    # A client that another thread is importing at this moment has not got its classes yet.
    kinds = [getattr(sys.modules.get(client), "TransportError", None) for client in _HTTPX]
    return isinstance(exc, tuple(kind for kind in kinds if kind is not None)) and not is_bad_address(exc)


@functools.lru_cache(maxsize=None)  # one entry per class of a client that was ever raised
def _joint_class(cls: type) -> type:
    """The class that is an ``LLMProviderError`` and a ``cls``. It keeps the name of ``cls``, which logs show and some callers compare."""
    names = {
        "__module__": cls.__module__,
        "__qualname__": cls.__qualname__,
        "__doc__": f"{cls.__name__} of {cls.__module__.partition('.')[0]}, raised by a provider: also an LLMProviderError.",
        "__reduce__": _reduce,
    }
    return type(cls.__name__, (LLMProviderError, cls), names)


def _reduce(error: Any) -> tuple[Any, ...]:
    """The parts that pickle needs. The joint class cannot be imported by name, so the error is taken apart and built again, with what it was given since."""
    return _rebuilt, (type(error.original), error.original.args, error.original.__dict__), {"details": error.details}


def _rebuilt(cls: type, args: tuple[Any, ...], state: dict[str, Any]) -> Exception:
    """The error that :func:`_reduce` took apart."""
    return as_provider_error(_restored(cls, args, state))


def _restored(cls: type, args: tuple[Any, ...], state: dict[str, Any]) -> Exception:
    """An exception from its arguments and attributes, without its ``__init__``, whose parameters differ from class to class."""
    exc: Exception = cls.__new__(cls, *args)
    if isinstance(exc, OSError):
        OSError.__init__(exc, *args)  # ``errno`` and its neighbours are no part of ``__dict__``
    exc.args = args
    exc.__dict__.update(state)
    return exc
