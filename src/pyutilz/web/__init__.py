"""PyUtilz web subpackage.

The state of the scraping helpers (``timeout``, ``proxies``, ``was_blocked`` and the like) belongs to :mod:`pyutilz.web.web`, where the helpers change it.
Under the same names here it is looked up and set over there each time: ``pyutilz.web.timeout = 60`` takes effect, and ``pyutilz.web.was_blocked`` is
the present value.
"""

import importlib
import sys
from types import ModuleType
from typing import Any, List

from .browser import ensure_session_is_valid, find_element_by_tag_name, init
from .graphql import beautify_gql_query, text_to_graphql

# Re-export all from web.web for backward compatibility
from .web import *
from .web import _STATE_NAMES

# Explicit submodule imports so every name __all__ promises is actually bound
# on the package (relying on the from-import-* submodule fallback for these
# is fragile under static analysis and lazy-import edge cases).
from . import browser, graphql, proxy, web, url_guard, exceptions

# Same rationale as pyutilz.database: the domain's typed errors are part of its public surface,
# so they resolve on the package itself rather than only under an undocumented submodule path.
from .exceptions import NoFreeProxyError, OutcomeUnknownError, ProxyCheckError, ProxyConfigurationError, ProxyFetchError, UnsafeURLError, WebError

# cached_client is NOT eagerly imported here (unlike its siblings above): it pulls in
# pyutilz.core.serialization -> pyutilz.system.system, a heavier transitive chain that broke
# `import pyutilz.web.web` under the [web]-only optional-dep isolation test (parent-package
# __init__.py always runs before any leaf submodule import). _WebPackage imports it when somebody asks for it.
__all__ = [
    "browser",
    "web",
    "graphql",
    "proxy",
    "url_guard",
    "cached_client",
    "exceptions",
    "WebError",
    "NoFreeProxyError",
    "OutcomeUnknownError",
    "ProxyCheckError",
    "ProxyConfigurationError",
    "ProxyFetchError",
    "UnsafeURLError",
    "ensure_session_is_valid",
    "find_element_by_tag_name",
    "init",
    "beautify_gql_query",
    "text_to_graphql",
]


class _WebPackage(ModuleType):
    """The type of this package. It passes the state names on to :mod:`pyutilz.web.web`; copies of them would keep the values of the first import.

    A module-level ``__getattr__`` can only answer reads, so an assignment such as ``pyutilz.web.timeout = 60`` needs a type of its own.
    """

    def __getattr__(self, name: str) -> Any:
        """The value of a state name, or the submodule ``cached_client``; for names that the package itself does not have."""
        if name in _STATE_NAMES:
            return getattr(web, name)
        if name == "cached_client":
            return importlib.import_module(f"{__name__}.{name}")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set a state name where it is used, any other name here."""
        if name in _STATE_NAMES:
            setattr(web, name, value)
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Delete a name where :meth:`__setattr__` puts it; ``mock.patch`` does so before it restores the old value."""
        if name in _STATE_NAMES:
            delattr(web, name)
        else:
            super().__delattr__(name)

    def __dir__(self) -> List[str]:
        """All names that can be read, the ones that :meth:`__getattr__` answers for included."""
        return sorted({*super().__dir__(), *_STATE_NAMES, *__all__})


for _name in _STATE_NAMES:
    globals().pop(_name, None)  # the copies that the star import has made
del _name
sys.modules[__name__].__class__ = _WebPackage
