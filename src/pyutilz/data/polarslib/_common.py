"""Shared-imports hub for pyutilz.data.polarslib submodules: re-exports common third-party/stdlib names and constants.

``polars`` is needed while the package is imported, so without it the import fails here, with the name of the extra to install.
"""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

# Pin the logger name to the historical flat-module path so log records keep
# the same channel after the split into a subpackage.
logger = logging.getLogger("pyutilz.data.polarslib")

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports -- this module is a shared-imports hub: most names below are unused HERE but re-exported for
# ``columns.py`` / ``aggregations.py`` / ``binning.py`` / ``frames.py`` / ``__init__.py`` to import explicitly from
# ``._common`` (see their ``from ._common import (...)`` blocks), so each import is a deliberate re-export, not dead code.
# ----------------------------------------------------------------------------------------------------------------------------

# Set jemalloc config early
import os  # noqa: F401
from pyutilz.data._polars_env import set_allocator_defaults

set_allocator_defaults()  # prevents memory leak in polars
from typing import Any, Dict, Iterable, Literal, Optional, Tuple, TypeVar  # noqa: F401

pl: Any
cs: Any
try:
    import polars as pl  # type: ignore[no-redef]
    import polars.selectors as cs  # type: ignore[no-redef]  # noqa: F401
except ImportError as exc:  # optional extra 'polars': absent in a core-only install
    raise ImportError(f"pyutilz.data.polarslib needs the 'polars' extra (pip install \"pyutilz[polars]\"): {exc}", name=exc.name) from exc
import numpy as np  # noqa: F401


import textwrap  # noqa: F401
from collections import Counter  # noqa: F401
from pyutilz.system.system import clean_ram  # noqa: F401
from pyutilz.core.pythonlib import is_cuda_available, check_cpu_flag  # noqa: F401

# ----------------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------------

POLARS_DEFAULT_NUMAGGS: list = (
    "first last min max mean std arg_max arg_min skew kurtosis entropy n_unique".split()
)  # replace by approx_n_unique? # median excluded
POLARS_DEFAULT_QUANTILES: list = [0.1, 0.25, 0.5, 0.75, 0.9]


# ----------------------------------------------------------------------------------------------------------------------------
# Polars forward-compat shims
# ----------------------------------------------------------------------------------------------------------------------------

# Polars is heading for two behaviour flips in 2.0, and warns on the way there. The declared floor
# is polars>=1.0, so neither the keyword nor the new `how=` value can be passed unconditionally --
# these probe once at import and keep TODAY's semantics on every supported version.

import inspect as _inspect

_EXPLODE_TAKES_EMPTY_AS_NULL = "empty_as_null" in _inspect.signature(pl.LazyFrame.explode).parameters


def explode_keeping_empty_as_null(frame: Any, *columns: Any) -> Any:
    """Explodes `columns`, pinning the pre-2.0 default where the installed polars lets us say so.

    Polars 2.0 flips `empty_as_null` to False; stating it explicitly is what silences the
    deprecation warning without changing what the call does today.
    """
    if _EXPLODE_TAKES_EMPTY_AS_NULL:
        return frame.explode(*columns, empty_as_null=True)
    return frame.explode(*columns)


def list_as_struct(name: str, fields: Iterable[str]) -> Any:
    """The column ``name``, which holds lists, as a struct with these ``fields``, for ``unnest``. Where a list is shorter, the last fields are null.

    Not ``list.to_struct``: older releases take the number of fields from the first list they meet, and the plan of a lazy frame does not know them, so
    columns got lost or could not be used in a later step.
    """
    return pl.struct([pl.col(name).list.get(i, null_on_oob=True).alias(field) for i, field in enumerate(fields)]).alias(name)


def concat_horizontal_ragged(frames: Any, **kwargs: Any) -> Any:
    """Concatenates horizontally, allowing the frames to differ in height.

    `how="horizontal"` currently pads the shorter frames and warns that a future release will
    demand equal heights; `how="horizontal_extend"` is the name for the padding behaviour, and
    only exists on newer polars.
    """
    try:
        # `type: ignore[arg-type]` and not a cast: the literal is deliberately outside the
        # accepted set of the INSTALLED polars (1.41.2), because this call is a probe for a
        # newer one. The try/except below is the runtime half of the same forward-compatibility
        # shim, so the checker is right about today and the code is right about tomorrow. The
        # ignore is scoped to this one argument; widening it would hide a real signature change.
        return pl.concat(frames, how="horizontal_extend", **kwargs)  # type: ignore[arg-type]
    except (ValueError, TypeError) as exc:
        logger.warning("concat_horizontal_ragged: horizontal_extend failed, retrying with plain horizontal concat: %s: %s", type(exc).__name__, exc)
        return pl.concat(frames, how="horizontal", **kwargs)
