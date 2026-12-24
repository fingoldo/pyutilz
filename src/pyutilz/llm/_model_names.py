"""What the model tables of the providers share: which row answers for a model id, and what is said about a model that its vendor switches off."""

from __future__ import annotations

import logging
import re
from collections.abc import Collection
from datetime import date, datetime, timezone

from pyutilz.core._log_throttle import ONCE, log_throttle

logger = logging.getLogger(__name__)


def known_model(model: str, names: Collection[str], same_model: re.Pattern[str]) -> str | None:
    """The one of ``names`` that ``model`` is: the same id, or one with endings that do not make it another model, such as a date. None for any other id.

    ``same_model`` matches one such ending at the end of an id.
    """
    name = model
    while name not in names:
        name, endings = same_model.subn("", name)
        if not endings:
            return None
    return name


def nearest_model(model: str, names: Collection[str], shape: re.Pattern[str]) -> str | None:
    """The one of ``names`` that ``model``, which is none of them, probably resembles most. None when nothing is like it.

    That is the model whose id ``model`` continues, unless this one is of another size. Prices go by size: ``gpt-5.5-mini`` is taken for the newest ``-mini``
    although its id continues the one of ``gpt-5.5``, and ``gpt-7`` for the newest flagship.

    ``shape`` matches the beginning of an id. Its three groups are the two numbers of the version and the size; each of them can be missing.
    """

    def size(name: str) -> str | None:
        """What the id says about the size, an empty text for a flagship without such a word, None for an id of another shape."""
        named = shape.match(name)
        return None if named is None else named[3] or ""

    def version(name: str) -> tuple[int, int]:
        """The two numbers of the version, 0 for one that is missing."""
        named = shape.match(name)
        return (0, 0) if named is None else (int(named[1] or 0), int(named[2] or 0))

    continued = max((name for name in names if model.startswith(f"{name}-")), key=len, default=None)
    wanted = size(model)
    if wanted is None or (continued is not None and size(continued) == wanted):
        return continued
    return max((name for name in names if size(name) == wanted), key=version, default=continued)


def today() -> date:
    """The day in UTC. It decides which of the announced prices apply, and whether a model is switched off already."""
    return datetime.now(timezone.utc).date()


def announce_shutdown(vendor: str, model: str, last_day: date | None) -> None:
    """Say once per process that ``vendor`` switches ``model`` off on ``last_day``, or that it has done so. None: no such day is known."""
    if last_day is None or not log_throttle(f"{vendor}.shutdown:{model}", ONCE):
        return
    if last_day <= today():
        logger.warning("%s switched %r off on %s. Name another model.", vendor, model, last_day)
    else:
        logger.warning("%s switches %r off on %s. Name another model before that day.", vendor, model, last_day)
