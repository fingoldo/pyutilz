"""The message for a package that only an extra installs, asked for before the first use of it."""

from __future__ import annotations

from typing import Any


def require(module: Any, package: str, extra: str) -> None:
    """Raise ``ImportError`` when the optional import of ``package`` left ``module`` as None."""
    if module is None:
        raise ImportError(f'{package} is not installed: pip install "pyutilz[{extra}]"')
