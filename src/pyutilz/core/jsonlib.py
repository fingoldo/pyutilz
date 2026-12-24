"""JSON helpers: the single JSON surface for pyutilz modules (stdlib ``json`` is used only here).

Three backends, the first that imports wins: orjson, then msgspec, then the stdlib ``json`` module. The packaging
installs orjson on Python below 3.13 and msgspec from 3.13 on (orjson ships no free-threaded wheel, and a dependency
marker cannot tell a free-threaded build apart). An orjson that is installed by hand on any version is used too.

For plain JSON data all three give the same output: compact separators, ``indent`` is always 2 spaces, non-ASCII is not escaped, NaN/Infinity serialize as
``null`` and sorted keys are in the order of their text. They differ for types that JSON does not have (datetime, UUID, dataclass, enum), which a ``default``
function has to turn into plain data where the output matters. Decoding accepts bytes or str; ``NaN``/``Infinity`` literals are rejected.
"""

import json as _json
import math
from typing import Any, Callable, Optional, Type, Union

__all__ = ["BACKEND", "JSONDecodeError", "loads", "dumps", "dumps_bytes"]

_orjson: Any = None
try:
    import orjson as _orjson_module

    _orjson = _orjson_module
except ImportError:
    pass

_msgspec: Any = None
if _orjson is None:
    try:
        import msgspec as _msgspec_module

        _msgspec = _msgspec_module
    except ImportError:
        pass

BACKEND: str = "orjson" if _orjson is not None else ("msgspec" if _msgspec is not None else "stdlib")
if _orjson is not None:
    JSONDecodeError: Type[ValueError] = _orjson.JSONDecodeError
elif _msgspec is not None:
    JSONDecodeError = _msgspec.DecodeError  # a ValueError subclass, so callers catching ValueError keep working
else:
    JSONDecodeError = _json.JSONDecodeError


def _reject_constant(name: str) -> Any:
    """``json.loads`` hook that refuses NaN, Infinity and -Infinity, as orjson does."""
    raise _json.JSONDecodeError(f"{name} is not valid JSON", name, 0)


def _without_non_finite(obj: Any) -> Any:
    """A copy of ``obj`` with NaN and infinities replaced by None (what orjson and msgspec do natively)."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _without_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_without_non_finite(v) for v in obj]
    return obj


def _key_text(key: Any) -> str:
    """A mapping key as it is written, which is what orjson sorts by."""
    if isinstance(key, str):
        return key
    return _json.dumps(key)


def _sorted_mappings(obj: Any) -> Any:
    """A copy of ``obj`` whose mappings are in the order of their written keys (msgspec has no sort option, the stdlib sorts numbers as numbers)."""
    if isinstance(obj, dict):
        return {k: _sorted_mappings(obj[k]) for k in sorted(obj, key=_key_text)}
    if isinstance(obj, (list, tuple)):
        return [_sorted_mappings(v) for v in obj]
    return obj


def _has_non_str_keys(obj: Any) -> bool:
    """Whether a mapping somewhere in ``obj`` has a key that is not a string."""
    if isinstance(obj, dict):
        return any(not isinstance(k, str) or _has_non_str_keys(v) for k, v in obj.items())
    return isinstance(obj, (list, tuple)) and any(_has_non_str_keys(v) for v in obj)


def _stdlib_dumps(obj: Any, default: Optional[Callable[[Any], Any]], sort_keys: bool, indent: bool) -> str:
    """Serialize with the stdlib ``json`` module, in the output form of the other backends."""
    if sort_keys and _has_non_str_keys(obj):
        obj, sort_keys = _sorted_mappings(obj), False
    kwargs: dict[str, Any] = {
        "default": default,
        "sort_keys": sort_keys,
        "ensure_ascii": False,
        "allow_nan": False,
        "separators": (",", ":"),
    }
    if indent:
        kwargs["indent"] = 2
        kwargs["separators"] = (",", ": ")
    # allow_nan=False refuses NaN/Infinity, so they are replaced with null up front, as the other backends do natively.
    return _json.dumps(_without_non_finite(obj), **kwargs)


def loads(data: Union[bytes, bytearray, memoryview, str]) -> Any:
    """Parse JSON from bytes or str; raises :class:`JSONDecodeError` (a ``ValueError``) on malformed input.

    Integers keep their exact value at any size: a text with 20 or more digits in a row is parsed by the stdlib, because orjson turns an integer above 2**64 into a float.
    """
    if _has_long_digit_run(data):
        return _stdlib_loads(data)
    if _orjson is not None:
        return _orjson.loads(data)
    if _msgspec is not None:
        return _msgspec.json.decode(bytes(data) if isinstance(data, (bytearray, memoryview)) else data)
    return _stdlib_loads(data)


# every digit becomes "0", so that one substring search finds a run of them
_DIGITS_TO_ZERO = bytes.maketrans(b"123456789", b"000000000")
_DIGITS_TO_ZERO_TEXT = str.maketrans("123456789", "000000000")
_LONG_RUN = 20


def _has_long_digit_run(data: Union[bytes, bytearray, memoryview, str]) -> bool:
    """Whether ``data`` has as many digits in a row as an integer beyond 64 bits."""
    if isinstance(data, str):
        return "0" * _LONG_RUN in data.translate(_DIGITS_TO_ZERO_TEXT)
    return b"0" * _LONG_RUN in bytes(data).translate(_DIGITS_TO_ZERO)


def _stdlib_loads(data: Union[bytes, bytearray, memoryview, str]) -> Any:
    """``loads`` with the stdlib ``json`` module; its errors are the :class:`JSONDecodeError` of the selected backend."""
    if isinstance(data, memoryview):
        data = data.tobytes()
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    try:
        return _json.loads(data, parse_constant=_reject_constant)
    except _json.JSONDecodeError as e:
        if JSONDecodeError is _json.JSONDecodeError:
            raise
        raise _backend_error(e) from e


def _backend_error(error: "_json.JSONDecodeError") -> ValueError:
    """``error`` as the exception class of the selected backend, which is what callers catch."""
    if _orjson is not None:
        return JSONDecodeError(error.msg, error.doc, error.pos)  # type: ignore[call-arg]  # orjson's class is a subclass of the stdlib one
    return JSONDecodeError(str(error))


def dumps_bytes(
    obj: Any,
    *,
    indent: bool = False,
    sort_keys: bool = False,
    non_str_keys: bool = False,
    default: Optional[Callable[[Any], Any]] = None,
) -> bytes:
    """Serialize ``obj`` to UTF-8 JSON bytes. ``indent`` selects 2-space indentation, ``non_str_keys`` coerces int/float keys."""
    if _orjson is not None:
        option = 0
        if indent:
            option |= _orjson.OPT_INDENT_2
        if sort_keys:
            option |= _orjson.OPT_SORT_KEYS
        if non_str_keys:
            option |= _orjson.OPT_NON_STR_KEYS
        try:
            dumped: bytes = _orjson.dumps(obj, default=default, option=option)
        except TypeError as e:
            if "64-bit" not in str(e):
                raise
            # An integer beyond 64 bits, which ``loads`` returns exactly: the stdlib writes it, as msgspec does.
            return _stdlib_dumps(obj, default, sort_keys, indent).encode("utf-8")
        return dumped
    if _msgspec is not None:
        # msgspec coerces int/float/bool/None mapping keys to strings, as the stdlib does; ``non_str_keys`` is implied.
        body = _sorted_mappings(obj) if sort_keys else obj
        encoded: bytes = _msgspec.json.encode(body, enc_hook=default)
        return bytes(_msgspec.json.format(encoded, indent=2)) if indent else encoded
    # The stdlib coerces int/float/bool/None mapping keys whatever ``non_str_keys`` says, where orjson refuses them without it.
    return _stdlib_dumps(obj, default, sort_keys, indent).encode("utf-8")


def dumps(
    obj: Any,
    *,
    indent: bool = False,
    sort_keys: bool = False,
    non_str_keys: bool = False,
    default: Optional[Callable[[Any], Any]] = None,
) -> str:
    """Serialize ``obj`` to a JSON str (see :func:`dumps_bytes` for the options)."""
    return dumps_bytes(obj, indent=indent, sort_keys=sort_keys, non_str_keys=non_str_keys, default=default).decode("utf-8")
