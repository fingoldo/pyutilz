"""Approximate token counting with tiktoken.

Falls back to len(text) // 4 if tiktoken is unavailable. NOT exact for non-OpenAI models (Claude
in particular has its own BPE that diverges from any tiktoken encoding for a meaningful fraction
of typical text -- see AnthropicProvider.count_tokens(), which calls Anthropic's real
messages.count_tokens API instead of this module for that reason).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any, Optional

from pyutilz.core.env_number import env_int
from pyutilz.core._log_throttle import ONCE, log_throttle

logger = logging.getLogger(__name__)

tiktoken: Any
try:
    import tiktoken  # type: ignore[no-redef]
except Exception as e:  # a broken installation of tiktoken costs the exact counts, not the import of the LLM modules
    tiktoken = None
    logger.warning("tiktoken cannot be imported (%s: %s): tokens are estimated as len(text) // 4", type(e).__name__, e)

#: Counts a text without a model, and one for a model whose encoding is not known or not to be had.
_DEFAULT_ENCODING_NAME = "cl100k_base"

#: Seconds after which an encoding that could not be loaded is asked for again. tiktoken fetches its files over the network on their first use and keeps them
#: on disk, so a failure usually passes; asking again on every count would add the wait for a dead network to each of them.
_RETRY_AFTER_S = 300.0

# Bounded LRU, not a plain unbounded dict: a long-running process resolving encodings for many
# distinct model-name strings over its lifetime (e.g. OpenRouter's 200+ catalogue entries) would
# otherwise grow this cache forever with no eviction. Unlike a lock cache, evicting a cached
# Encoding is always safe: the next call for that model just re-resolves it via tiktoken.
# Each value is the encoding (None: the count is an estimate) and the time.monotonic() up to which it counts.
_encoding_cache: OrderedDict[Optional[str], tuple[Any, float]] = OrderedDict()
_ENCODING_CACHE_MAX_SIZE = env_int("PYUTILZ_TOKEN_ENCODING_CACHE_MAX_SIZE", 256)
# count_tokens is reached from fit_max_tokens_to_context on every generate() and from _health's
# ThreadPoolExecutor, so the OrderedDict below is mutated from arbitrary threads: without this
# lock a concurrent popitem() at the cap can raise KeyError between the len() check and the pop,
# surfacing as a spurious failure inside a token-budget computation.
_encoding_cache_lock = threading.Lock()

#: The time that tiktoken takes for one unbroken run of a kind of character grows with the square of its length (100,000 spaces: 6 s), and at about a million
#: its Rust code panics with an exception that is no ``Exception``. So a longer run is counted in parts of this length, each cut adding one token at most.
_LONG_RUN = re.compile(r"\s{2000}|\S{2000}")


def _load(model: Optional[str]) -> tuple[Any, bool]:
    """The encoding for ``model`` (None: the default one) and whether it is the last word, False after a failure that may pass.

    Any exception can come out of a load, since it may be a download: a DNS, proxy or CDN problem, or a defect of the interpreter that the request meets
    (the recursion in ``SSLContext.verify_mode`` of Python 3.8). None of them may break a token budget.
    """
    try:
        return tiktoken.get_encoding(_DEFAULT_ENCODING_NAME) if model is None else tiktoken.encoding_for_model(model), True
    except Exception as e:
        default = None if model is None else _encoding_for_model(None)
        if model is not None and isinstance(e, KeyError):  # tiktoken does not know the name, and asking again will not change that
            return default, default is not None
        if log_throttle(f"llm.token_counter.{'default' if model is None else 'model'}", ONCE):
            logger.warning(
                "tiktoken cannot load the encoding for %s (%s: %s). Tokens are %s until it can; the next attempt comes in %.0f s.",
                _DEFAULT_ENCODING_NAME if model is None else model, type(e).__name__, e,
                "estimated as len(text) // 4" if default is None else f"counted with {_DEFAULT_ENCODING_NAME}", _RETRY_AFTER_S,
            )
        return default, False


def _encoding_for_model(model: Optional[str]) -> Any:
    """Resolve the correct tiktoken encoding for ``model`` (e.g. gpt-4o/o1 -> o200k_base, not
    cl100k_base -- verified against the installed tiktoken package), falling back to cl100k_base
    for unrecognized/legacy model names, and to None where not even that one can be loaded. Cached per
    model name, bounded LRU (see ``_ENCODING_CACHE_MAX_SIZE``); a failed load is cached for ``_RETRY_AFTER_S``."""
    with _encoding_cache_lock:
        encoding, good_until = _encoding_cache.get(model, (None, -math.inf))
        if time.monotonic() < good_until:
            _encoding_cache.move_to_end(model)
            return encoding
    # Resolved OUTSIDE the lock: encoding_for_model() can hit the network on a first-time
    # download, which must not serialize every other thread's cache hit. A duplicate resolve in
    # a race is harmless (the second write simply replaces an equivalent object).
    encoding, settled = _load(model)
    with _encoding_cache_lock:
        known = _encoding_cache.get(model)
        if known is None or known[1] < math.inf:  # a settled answer of another thread stays
            _encoding_cache[model] = encoding, math.inf if settled else time.monotonic() + _RETRY_AFTER_S
        _encoding_cache.move_to_end(model)
        if len(_encoding_cache) > _ENCODING_CACHE_MAX_SIZE:
            _encoding_cache.popitem(last=False)
    return encoding


def _parts(text: str) -> Iterator[str]:
    """``text``, cut inside every run that is too long for tiktoken; a text without one stays whole."""
    start = 0
    for run in _LONG_RUN.finditer(text):
        yield text[start : run.end()]
        start = run.end()
    yield text[start:]


def count_with(encoding: Any, text: str) -> int:
    """How many tokens of ``encoding`` the text has. A special token such as ``<|endoftext|>`` counts as the text it is, since a prompt may quote one."""
    return sum(len(encoding.encode_ordinary(part)) for part in _parts(text))


def count_tokens(text: str, model: Optional[str] = None) -> int:
    """Count tokens in text using tiktoken, resolving the encoding for ``model`` when given
    (e.g. gpt-4o/o1 -> o200k_base) rather than always using cl100k_base.

    Falls back to len(text) // 4 if tiktoken is not available. This is an APPROXIMATION for any
    model tiktoken doesn't have a mapping for (notably Claude models -- diverges from Claude's
    real BPE for a meaningful fraction of typical text); it is not labeled "accurate" for that
    reason. Callers needing exact Claude counts should use a real Anthropic client's
    messages.count_tokens API instead (see AnthropicProvider.count_tokens()).
    """
    encoding = None if tiktoken is None else _encoding_for_model(model)
    return len(text) // 4 if encoding is None else count_with(encoding, text)
