"""What polars reads from the environment when it is loaded. Apart from ``polarslib``, because importing that one loads polars."""

import os

__all__ = ["set_allocator_defaults"]


def set_allocator_defaults() -> None:
    """Let the allocator of polars give freed memory back to the system at once, unless the user has settings of their own.

    By default it keeps the memory for a second, and a process that frees and allocates big frames in turn grows. polars appends the variable to its own
    defaults, so it has to be there before the import.
    """
    os.environ.setdefault("_RJEM_MALLOC_CONF", "muzzy_decay_ms:0")
