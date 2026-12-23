"""Support for the tests of the heartbeat redelivery in ``pyutilz.system.monitoring``."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Thread  # the class itself: some tests replace threading.Thread, and are still running when the block ends
from types import ModuleType
from typing import Any, Iterator, List


@contextmanager
def no_retry_thread_left(monitoring: ModuleType) -> Iterator[None]:
    """Stop the module's own retrier, and every one that is made inside the block, when the block ends.

    A retrier resends from a daemon thread for as long as something is pending. A thread that outlives its test calls the ``_attempt``
    which a later test has patched in, and uses up the answers that were meant for that test.
    """
    made: List[Any] = [monitoring._RETRIER]
    plain_init = monitoring._HeartbeatRetrier.__init__

    def recording_init(self: Any) -> None:
        plain_init(self)
        made.append(self)

    monitoring._HeartbeatRetrier.__init__ = recording_init
    try:
        yield
    finally:
        monitoring._HeartbeatRetrier.__init__ = plain_init
        # Read before clear(): a thread that ends takes itself out of its retrier.
        threads: List[Thread] = [retrier._thread for retrier in made if isinstance(retrier._thread, Thread)]
        for retrier in made:
            retrier.clear()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads), "a heartbeat retry thread still runs after its test"
