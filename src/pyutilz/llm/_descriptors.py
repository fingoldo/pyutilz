"""Descriptors that keep a shared, factory-cached provider safe across tasks, threads and event loops.

``PerCallAttr`` (per-call state isolated per asyncio Task), ``LazySemaphore`` (one concurrency semaphore per
event loop) and ``PerLoopHTTPClient`` (one HTTP or SDK client per event loop). Split out of ``base.py`` for
the 1,000-line module limit; ``base`` re-exports the names, so ``from pyutilz.llm.base import PerCallAttr``
keeps working.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
import weakref
from typing import Any, AsyncGenerator, Callable, Coroutine

logger = logging.getLogger(__name__)


class PerCallAttr:
    """Descriptor for a provider's "last successful call" state (e.g. ``last_tool_calls``,
    ``_last_usage``), backed by a private ``contextvars.ContextVar`` per (instance, attribute).

    Regression fix (2026-07-21 audit round 2, HIGH): these used to be plain instance attributes,
    written unconditionally at the end of every ``generate()`` call. ``generate_batch()`` fires
    N concurrent ``self.generate()`` calls on ONE shared, cached provider instance (see
    ``llm.factory.get_llm_provider``'s whole reason for existing) via ``asyncio.create_task`` --
    a write from one in-flight task was visible to every other task reading the same plain
    attribute, so a caller reading e.g. ``provider.last_tool_calls`` right after a batch item is
    yielded could silently get a DIFFERENT request's data (verified with a standalone repro:
    ``generate_batch()`` yielded ``id='req-0'`` while ``provider.last_tool_calls`` already
    reflected ``id='req-2'``).

    ``asyncio.create_task()`` gives each Task its own COPY of the current context, so a
    ``contextvars.ContextVar`` set inside one task is invisible to every other task -- this
    closes the cross-task race. A direct (non-batched) ``await provider.generate(...)`` keeps
    working exactly as before: no task boundary is crossed, so the write and the caller's
    immediately-following read share the same context.

    Does NOT fix (by design -- this is the correct, intentional behavior): the outer caller of
    ``generate_batch()`` runs in yet another context than any individual request task, so it can
    no longer read a completed batch item's metadata off the provider instance at all -- it must
    come from the yielded dict instead (see ``generate_batch``'s ``usage``/``tool_calls``/etc.
    keys), which is exactly the fix the audit's own report recommended.
    """

    def __init__(self, default_factory: Callable[[], Any]) -> None:
        self._default_factory = default_factory
        self._name = "_unnamed"
        # One ContextVar per DESCRIPTOR (i.e. per class attribute), created here rather than
        # lazily per (instance, attribute) on first touch. Two independent bugs are closed by
        # that single change:
        #  * the lazy per-instance creation was a check-then-act with no lock, so two threads
        #    first touching the same attribute on one shared (factory-cached) provider could each
        #    build a DISTINCT ContextVar; the loser wrote to a var no longer reachable and its own
        #    next read fell through to the default -- indistinguishable from "the model returned
        #    nothing" (2026-09-03 audit F10, reproduced in 287 of 3000 threaded trials).
        #  * CPython documents ContextVars as objects to create at module/class scope and never
        #    inside a function, because live Context objects keep strong references to them. One
        #    var per instance meant a service constructing a provider per request (the
        #    unhashable-kwargs path in llm.factory bypasses the LRU) minted vars nothing could
        #    reclaim (F41). The count is now bounded by the number of declared class attributes.
        # The var's VALUE is a per-instance mapping keyed by id(), validated through a weakref so
        # a recycled id can never surface a dead instance's state. It is replaced copy-on-write on
        # every set, never mutated in place, so a value set inside an asyncio Task stays invisible
        # to every other Task -- the whole point of this descriptor.
        self._var: contextvars.ContextVar[dict[int, Any]] = contextvars.ContextVar("PerCallAttr._unnamed")

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name
        self._var = contextvars.ContextVar(f"{owner.__name__}.{name}")

    def default(self) -> Any:
        """Return a freshly built default value for this attribute (used by ``_reset_per_call_state``)."""
        return self._default_factory()

    def is_set(self, instance: Any) -> bool:
        """Whether a call of ``instance`` has written this attribute in the context of the reader; without one it reads as its default."""
        entry = self._var.get({}).get(id(instance))
        return entry is not None and entry[0]() is instance

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        if self.is_set(instance):
            return self._var.get()[id(instance)][1]
        return self._default_factory()

    def __set__(self, instance: Any, value: Any) -> None:
        try:
            ref = weakref.ref(instance)
        except TypeError:
            # A strong-reference fallback used to live here. It pinned the instance, and its last value, in the
            # context's store for as long as the context lived: the per-request leak this descriptor exists to
            # avoid. A type that declares __slots__ must list "__weakref__" to carry per-call state.
            raise TypeError(f"PerCallAttr {self._name!r} needs weak references to {type(instance).__name__}; add '__weakref__' to its __slots__") from None
        # The copy that copy-on-write needs anyway is also where dead instances are dropped. Without the filter every
        # short-lived provider left its last usage/tool calls/citations behind for the life of the context, and each
        # set copied all of them, so N short-lived instances cost O(N^2) in total.
        store = {key: entry for key, entry in self._var.get({}).items() if entry[0]() is not None}
        store[id(instance)] = (ref, value)
        self._var.set(store)


def _running_loop() -> asyncio.AbstractEventLoop | None:
    """The running event loop, or None outside one."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError as exc:
        logger.debug("_running_loop: no running event loop: %s: %s", type(exc).__name__, exc)
        return None


class _NoLoop:
    """Weak-referenceable stand-in key for "no loop is running"."""


_NO_LOOP = _NoLoop()


def _loop_key() -> Any:
    """The running event loop, or ``_NO_LOOP`` outside one."""
    loop = _running_loop()
    return _NO_LOOP if loop is None else loop


#: Guards the maps from event loop to value below: threads that share a provider run a loop each. Reentrant, because dropping a value can run
#: the finalizer of any other object in the same thread.
_PER_LOOP_LOCK = threading.RLock()


def _values_per_loop(instance: Any, key: str) -> weakref.WeakKeyDictionary[Any, Any]:
    """What ``instance`` keeps under ``key`` for each event loop, without the loops that are closed. The caller holds the lock.

    The weak keys alone do not let go of a finished loop: a value refers to its loop, a client as long as it has a connection, and a
    semaphore once somebody had to wait for it.
    """
    values: weakref.WeakKeyDictionary[Any, Any] = instance.__dict__.setdefault(key, weakref.WeakKeyDictionary())
    for loop in list(values):
        if loop is not _NO_LOOP and loop.is_closed():
            del values[loop]
    return values


class LazySemaphore:
    """Descriptor for a provider's concurrency-limiting ``asyncio.Semaphore``: one per event loop, built lazily.

    Lazy because on Python 3.9 ``asyncio.Semaphore.__init__`` binds ``asyncio.get_event_loop()`` eagerly, and a
    provider is normally constructed with no loop running (``llm.factory.get_llm_provider``, a sync test, import
    time), which raised ``RuntimeError: There is no current event loop`` on 3.9 only.

    Per LOOP because the factory caches providers process-wide while a script, notebook or test suite may call
    ``asyncio.run`` many times. A single semaphore bound to the first loop raised ``RuntimeError: ... is bound to a
    different event loop`` on the second one, and only under contention, so it looked flaky. The semaphore of a closed
    loop goes when the next loop asks for one.

    An explicitly assigned semaphore (``provider.semaphore = asyncio.Semaphore(1)``) is the caller's choice and is
    returned as-is on every loop.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name
        self._per_loop_key = f"_{name}_per_loop"

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        explicit = instance.__dict__.get(self._name)
        if explicit is not None:
            return explicit
        key = _loop_key()
        with _PER_LOOP_LOCK:
            per_loop = _values_per_loop(instance, self._per_loop_key)
            value = per_loop.get(key)
            if value is None:
                # Stored, so every later __get__ on this loop returns this same object.
                value = per_loop[key] = asyncio.Semaphore(instance._max_concurrent)
        return value

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self._name] = value


#: How long closing a client on the loop of another thread may take.
_CLOSE_SECONDS = 10.0


async def _aclose(client: Any) -> None:
    """Close an ``httpx.AsyncClient`` that is still open."""
    if not getattr(client, "is_closed", False):
        await client.aclose()


async def _open_until_the_loop_ends(client: Any, close: Callable[[Any], Coroutine[Any, Any, None]]) -> AsyncGenerator[None, None]:
    """Closes ``client`` when the event loop on which it was started ends: ``asyncio.run`` lets a loop finish the generators that are still open.

    It must not refer to the provider: when a provider goes away while the loop runs, so does this generator, and the loop then finishes it too.
    """
    try:
        yield
    finally:
        try:
            await close(client)
        except Exception as exc:
            logger.debug("Closing a client at the end of its event loop failed: %s: %s", type(exc).__name__, exc)


class PerLoopHTTPClient:
    """Descriptor for the HTTP or SDK client of a provider: each event loop gets one of its own, which is closed when the loop ends.

    The factory caches providers process-wide, and the connections in the pool of a client belong to the loop that opened them: after one
    ``asyncio.run`` returned, the next reused connections of a closed loop. Every client comes from the method ``build`` of the instance,
    so all of them have what its constructor and the environment say (headers, limits, proxies, certificates).

    Outside a loop the attribute is a client that no loop has used yet, and the first loop that asks takes it over. A constructor reads the
    attribute once, so that a setting that makes no client is reported there and not by the first request.

    A client that somebody assigns is that caller's choice: every loop gets it as it is. ``None`` brings back the ones made here.

    Args:
        build: name of the method that makes a client.
        close: closes one; the default does it for an ``httpx.AsyncClient``.
    """

    def __init__(self, build: str = "_new_client", close: Callable[[Any], Coroutine[Any, Any, None]] = _aclose) -> None:
        self._build = build
        self._close = close

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name
        self._per_loop_key = f"_{name}_per_loop"

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        assigned = instance.__dict__.get(self._name)
        if assigned is not None:
            return assigned
        key = _loop_key()
        with _PER_LOOP_LOCK:
            clients = _values_per_loop(instance, self._per_loop_key)
            held = clients.get(key)
            unused = clients.pop(_NO_LOOP, None) if held is None else None
        if held is not None:
            return held[0]
        # Not under the lock: another thread need not wait for the client of this one, and nobody else makes one for this loop.
        client = getattr(instance, self._build)() if unused is None else unused[0]
        guard = None
        if key is not _NO_LOOP:
            guard = _open_until_the_loop_ends(client, self._close)
            with contextlib.suppress(StopIteration):
                guard.__anext__().send(None)  # runs it up to its yield, which is how the loop gets to know it
        with _PER_LOOP_LOCK:
            _values_per_loop(instance, self._per_loop_key)[key] = (client, guard)
        return client

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self._name] = value
        instance.__dict__.pop(self._per_loop_key, None)

    def clients(self, instance: Any) -> dict[Any, Any]:
        """Every client that ``instance`` holds now, by its event loop; one that was assigned, or that no loop has used, has another key."""
        with _PER_LOOP_LOCK:
            held = {loop: client for loop, (client, _guard) in _values_per_loop(instance, self._per_loop_key).items()}
        assigned = instance.__dict__.get(self._name)
        return held if assigned is None else {_NO_LOOP: assigned}

    async def aclose(self, instance: Any) -> None:
        """Close every client that ``instance`` holds, each on its own loop while that one runs.

        An error of another loop's client is logged. That of the client which the caller itself would use is raised, after the others are closed.
        """
        clients = self.clients(instance)
        here = asyncio.get_running_loop()
        own = clients.pop(here if here in clients else _NO_LOOP, None)
        for loop, client in clients.items():
            await self._close_elsewhere(client, loop)
        if own is not None:
            await self._close(own)

    async def _close_elsewhere(self, client: Any, loop: Any) -> None:
        """Close the client of another event loop: there while it runs in its thread, else here."""
        try:
            if loop is not _NO_LOOP and loop.is_running():
                closing = asyncio.run_coroutine_threadsafe(self._close(client), loop)
                await asyncio.wait_for(asyncio.wrap_future(closing), _CLOSE_SECONDS)
            else:
                await self._close(client)
        except Exception as exc:
            logger.debug("Closing the client of another event loop failed: %s: %s", type(exc).__name__, exc)


async def close_clients(owner: Any) -> None:
    """Close every client that ``owner`` holds in a :class:`PerLoopHTTPClient`."""
    for cls in type(owner).__mro__:
        for value in vars(cls).values():
            if isinstance(value, PerLoopHTTPClient):
                await value.aclose(owner)
