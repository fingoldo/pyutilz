"""What kind of function a decorator was given. A wrapper made for a plain call does nothing for the others: the call returns at once, before any work."""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable


def _inner(func: Callable[..., Any]) -> Callable[..., Any]:
    """The function behind ``partial`` objects, which Python before 3.10 does not look into."""
    while isinstance(func, functools.partial):
        func = func.func
    return func


def is_coroutine_function(func: Callable[..., Any]) -> bool:
    """Whether a call of ``func`` gives a coroutine."""
    return inspect.iscoroutinefunction(_inner(func))


def refuse_generator(func: Callable[..., Any], decorator: str) -> None:
    """Raise ``TypeError`` for a generator function: its errors and its duration appear while it is consumed, which ``decorator`` does not see."""
    inner = _inner(func)
    if inspect.isgeneratorfunction(inner) or inspect.isasyncgenfunction(inner):
        raise TypeError(f"{decorator} cannot wrap the generator function {name_of(func)}: decorate the code that consumes it")


def name_of(func: Callable[..., Any]) -> str:
    """The name for a log message; a ``partial`` or an object with ``__call__`` has no ``__name__``."""
    name = getattr(func, "__name__", None)
    return name if name else repr(func)
