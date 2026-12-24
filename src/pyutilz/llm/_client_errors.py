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
from pyutilz.text.secrets_scrub import log_excerpt

__all__ = [
    "as_provider_error",
    "is_transport_error",
    "is_unsendable",
    "may_have_been_served",
    "raise_provider_error",
    "raise_with_text",
    "section",
    "status_of",
]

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
    of Anthropic has an object, which only ``original.details`` still is. The text is that of ``exc``; for a redirect it also says where that points to.
    """
    cls: type = type(exc)
    if isinstance(exc, LLMProviderError) or not _is_client_error(cls):
        return exc
    error = _restored(_joint_class(cls), exc.args, exc.__dict__)
    status, theirs, message = status_of(exc), exc.__dict__.get("details"), exc.__dict__.get("message")
    error.__dict__["original"] = exc
    error.__dict__["message"] = message if isinstance(message, str) else str(exc)
    goal = _goal_of_redirect(exc, status)
    if goal and goal not in str(exc):
        error.args = (f"{exc} (a redirect to {goal}, which is not followed)",)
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


def raise_with_text(exc: Exception, text: str, details: dict[str, Any]) -> NoReturn:
    """Raise ``exc`` as :func:`raise_provider_error` does, but with ``text`` in the place of its own, and with ``details`` beside those that it has.

    For an error that needs an explanation: a handler for the class that the client raised still gets it. What is no error of a client becomes the cause of
    an ``LLMProviderError``.
    """
    error = as_provider_error(exc)
    if not isinstance(error, LLMProviderError):
        raise LLMProviderError(text, details=details) from exc
    goal = _goal_of_redirect(exc, status_of(exc))
    if goal and goal not in text:  # the new text takes the place of the one that named it
        text = f"{text} (a redirect to {goal}, which is not followed)"
    error.args = (text,)
    error.message = text
    error.details.update(details)
    raise error from error.__cause__


def _is_client_error(cls: type) -> bool:
    """Whether ``cls`` is a connection error, or comes from an HTTP client or the SDK of a vendor."""
    return issubclass(cls, _CONNECTION_ERRORS) or any(base.__module__.partition(".")[0] in _CLIENT_PACKAGES for base in cls.__mro__)


def status_of(exc: BaseException) -> int | None:
    """The HTTP status of the reply behind ``exc``: httpx keeps it on the response, the SDK of Anthropic on the error, that of Google as ``code``."""
    candidates = (getattr(getattr(exc, "response", None), "status_code", None), getattr(exc, "status_code", None), getattr(exc, "code", None))
    return next((value for value in candidates if isinstance(value, int) and not isinstance(value, bool)), None)


def _goal_of_redirect(exc: Exception, status: int | None) -> str:
    """Where the redirect behind ``exc`` points to; "" for any other error.

    No provider follows one, because the prompt and mostly the key too would go along. Whoever has set the address needs the new one, and the SDKs do not name it.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if status is None or not 300 <= status < 400 or not headers:
        return ""
    return log_excerpt(str(headers.get("location") or ""), 200)


def section(value: Any, name: str) -> dict[str, Any]:
    """The object ``name`` in ``value``, or an empty one. Where a vendor documents an object, a gateway in between may write a text or a list."""
    found = value.get(name) if isinstance(value, dict) else None
    return found if isinstance(found, dict) else {}


def is_unsendable(exc: BaseException | None) -> bool:
    """Whether ``exc`` says that a request cannot go out as it is, however often it is tried.

    Its address is no http(s) address, or one of its headers cannot be written, which is what a key with a line break in it leads to.
    """
    name = type(exc).__name__
    return name == "UnsupportedProtocol" or (name == "LocalProtocolError" and "Illegal header" in str(exc))


def is_transport_error(exc: BaseException) -> bool:
    """Whether ``exc`` tells of a connection that failed, so that the next one may work.

    The classes come from the clients that are loaded: whatever raised ``exc`` has loaded its own, and the other one need not be installed.
    """
    # A client that another thread is importing at this moment has not got its classes yet.
    kinds = [getattr(sys.modules.get(client), "TransportError", None) for client in _HTTPX]
    return isinstance(exc, tuple(kind for kind in kinds if kind is not None)) and not is_unsendable(exc)


#: What an HTTP client raises when a request had left, or was leaving, and its answer did not come, or not in one piece.
_LOST_ANSWERS = frozenset({"ReadTimeout", "WriteTimeout", "ReadError", "WriteError", "RemoteProtocolError", "DecodingError"})


def may_have_been_served(exc: BaseException) -> bool:
    """Whether the server may have done the work of the request that ``exc`` ended, and may charge for it.

    A connection that was never made, or never free, brought it nothing to do. When the caller gave up (a cancelled task, Ctrl+C), nobody can say how far
    the request had come.
    """
    return not isinstance(exc, Exception) or any(cls.__name__ in _LOST_ANSWERS for cls in type(exc).__mro__)


@functools.lru_cache(maxsize=256)  # one entry per class of a client that was raised; far more than the SDKs have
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
    given_since = {"args": error.args, "message": error.message, "details": error.details}
    return _rebuilt, (type(error.original), error.original.args, error.original.__dict__), given_since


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
