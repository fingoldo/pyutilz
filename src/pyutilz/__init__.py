"""PyUtilz - Comprehensive Python utilities."""

from .version import __version__

import importlib.abc
import importlib.util
import os
import sys
import types
from importlib import import_module

# Every directory under src/pyutilz/ that is a real subpackage. Kept as its own tuple (rather than
# only inside __all__) because __getattr__ below resolves against it: the two used to be
# hand-duplicated 9-name literals and both silently omitted the shipped `stats` and `performance`
# subpackages, so `pyutilz.stats` raised AttributeError while `from pyutilz import stats` worked.
_SUBPACKAGES = ("core", "data", "database", "web", "cloud", "text", "system", "dev", "llm", "stats", "performance")

__all__ = ["__version__", *_SUBPACKAGES]

# Module aliases for backward compatibility
# NOTE: Don't create aliases for names that conflict with subpackages (system, web, cloud)
_MODULE_ALIASES = {
    "pythonlib": "pyutilz.core.pythonlib",
    "serialization": "pyutilz.core.serialization",
    "image": "pyutilz.core.image",
    "openai": "pyutilz.llm.openai_tokens",
    "filemaker": "pyutilz.core.filemaker",
    "matrix": "pyutilz.core.matrix",
    "pandaslib": "pyutilz.data.pandaslib",
    "polarslib": "pyutilz.data.polarslib",
    "numpylib": "pyutilz.data.numpylib",
    "numbalib": "pyutilz.data.numbalib",
    "db": "pyutilz.database.db",
    "redislib": "pyutilz.database.redislib",
    "deltalakes": "pyutilz.database.deltalakes",
    "browser": "pyutilz.web.browser",
    "graphql": "pyutilz.web.graphql",
    "strings": "pyutilz.text.strings",
    "string": "pyutilz.text.strings",
    "tokenizers": "pyutilz.text.tokenizers",
    "similarity": "pyutilz.text.similarity",
    "parallel": "pyutilz.system.parallel",
    "monitoring": "pyutilz.system.monitoring",
    "distributed": "pyutilz.system.distributed",
    "logginglib": "pyutilz.dev.logginglib",
    "logging": "pyutilz.dev.logginglib",
    "benchmarking": "pyutilz.dev.benchmarking",
    "dashlib": "pyutilz.dev.dashlib",
    "notebook_init": "pyutilz.dev.notebook_init",
}

def _create_lazy_module(real_module_name, proxy_fullname):
    """Create a lazy-loading proxy module registered under ``proxy_fullname``.

    ``proxy_fullname`` MUST be the fully-qualified alias key (``pyutilz.<alias>``), not the
    bare leaf name. On first attribute access the proxy replaces ITSELF in ``sys.modules``
    with the resolved real module -- and it must do so under its OWN fully-qualified key. A
    bare leaf ``__name__`` (e.g. ``tokenizers``) would instead write ``sys.modules['tokenizers']``,
    globally shadowing an unrelated top-level package of the same name (the real HuggingFace
    ``tokenizers`` -- which broke ``transformers`` / SHAP TreeExplainer with
    ``cannot import name 'Encoding' from 'pyutilz.text.tokenizers'``).
    """
    def __getattr__(name):
        # Skip dunder attributes to avoid triggering imports from IPython autoreload,
        # inspect.getmodule, hasattr(module, '__file__'), etc.
        if name.startswith("__") and name.endswith("__") and name != "__all__":
            raise AttributeError(name)
        real_mod = import_module(real_module_name)
        sys.modules[proxy_fullname] = real_mod
        if name == "__all__" and not hasattr(real_mod, "__all__"):  # a star import asks; without an answer it binds nothing
            return [public for public in dir(real_mod) if not public.startswith("_")]
        return getattr(real_mod, name)

    proxy_mod = types.ModuleType(proxy_fullname)
    folder = os.path.join(os.path.dirname(__file__), *real_module_name.split(".")[1:])
    if os.path.isdir(folder):  # a package: without a path its submodules could not be imported through the alias
        proxy_mod.__path__ = [folder]
    proxy_mod.__getattr__ = __getattr__  # type: ignore[method-assign]  # PEP 562 lazy-module-proxy pattern: instance-level __getattr__ on a ModuleType is the intended mechanism
    return proxy_mod

class _AliasSubmodules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """``import pyutilz.<alias>.<sub>`` gives the module under its real name: imported under the alias it would run a second time, with its own state."""

    def find_spec(self, fullname, path=None, target=None):  # unused-ok: the finder protocol passes path and target
        parts = fullname.split(".")
        if len(parts) < 3 or parts[0] != "pyutilz" or parts[1] not in _MODULE_ALIASES:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        _, alias, rest = spec.name.split(".", 2)
        module = import_module(f"{_MODULE_ALIASES[alias]}.{rest}")
        spec.loader_state = module.__spec__  # the import system is about to put the alias spec in its place
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state


sys.meta_path.insert(0, _AliasSubmodules())

# Register lazy proxy modules
for alias, real_name in _MODULE_ALIASES.items():
    alias_fullname = f"pyutilz.{alias}"
    if alias_fullname not in sys.modules:
        proxy = _create_lazy_module(real_name, alias_fullname)
        sys.modules[alias_fullname] = proxy

def __getattr__(name):
    """Lazy import for package-level attributes."""
    if name in _SUBPACKAGES:
        return import_module(f".{name}", __name__)
    if name in _MODULE_ALIASES:
        return import_module(_MODULE_ALIASES[name])
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
