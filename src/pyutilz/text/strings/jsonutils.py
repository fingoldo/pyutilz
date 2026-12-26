"""Helpers for working with JSON-like dicts/lists: serialization, attribute filtering, and extraction."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

from ._logproxy import logger

from collections import deque
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Optional, Sequence, Set, Tuple, Union, overload
import datetime
import enum
import inspect
import math
import numbers
import os
import re
import uuid

from pyutilz.core import jsonlib

# The six characters orjson emits for a real NUL inside a string. Postgres rejects a NUL in
# json/jsonb text, so its presence (or, conservatively, that of a legitimately-escaped backslash
# sequence that merely LOOKS like one) is what forces the slow normalize-the-object path.
_ESCAPED_NUL = "\\u0000"
# A lone UTF-16 surrogate is not valid Unicode: orjson refuses it and postgres rejects its escape.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")

# Values that are one thing and no collection of attributes. Those of a date or of a path are dates and paths again, without an end.
_SINGLE_VALUES = (
    numbers.Number,
    bytes,
    bytearray,
    memoryview,
    datetime.date,
    datetime.time,
    datetime.timedelta,
    datetime.tzinfo,
    uuid.UUID,
    enum.Enum,
    os.PathLike,
)
_SEQUENCES = (list, tuple, set, frozenset, deque)
# Stands for an object at a place inside itself.
_ENCLOSES_ITSELF = object()


def json_serial(obj: Any) -> str:
    """JSON serializer for objects not serializable by default json code. Sample: json.dumps(oProduct,default=json_serial)"""

    if isinstance(obj, datetime.date):  # a datetime is one too
        return obj.isoformat()
    raise TypeError("Type %s not serializable" % type(obj))


def sub_elem(parent: Any, tag: str, text: Optional[str] = None, attribs: Optional[dict] = None) -> object:
    """Create and append a new XML SubElement under ``parent`` with the given tag, text, and attributes."""
    if attribs is None:
        attribs = {}
    from xml.etree.ElementTree import SubElement  # nosec B405 - only used to CREATE/write new XML elements below (sub_elem builds output, never parses external/untrusted XML), so no XXE parsing risk

    new_elem = SubElement(parent, tag, **attribs)
    if text:
        new_elem.text = text
    return new_elem


def _within_recursion_limit(recursion_level: int, max_recursion_level: Optional[int]) -> bool:
    """Return True while the nesting depth has not exceeded ``max_recursion_level`` (None means unlimited)."""
    return max_recursion_level is None or max_recursion_level >= recursion_level


def _field_names(obj: Any) -> Optional[tuple]:
    """The names of the fields of a named tuple or of a row of a database, or None for an object without such a list."""
    names = getattr(obj, "_fields", None)
    return names if isinstance(names, tuple) else None


class _Jsonizer:
    """One run of :func:`jsonize_atrtributes` over an object and all that it holds."""

    def __init__(self, exclude: Sequence, strip: Optional[bool], skip_functions: Optional[bool], first_level: int, max_level: Optional[int]) -> None:
        self.exclude = exclude
        self.strip = strip
        self.skip_functions = skip_functions
        self.first_level = first_level
        self.max_level = max_level
        self.enclosing: Set[int] = set()
        # The objects that are described already, by id and level. The object is kept as well: the id of one that is gone can be given to the next one.
        self.described: Dict[Tuple[int, int], Tuple[Any, dict]] = {}

    def value(self, obj: Any, level: int) -> Any:
        """``obj`` as a text, a dict or a list, or as it is when it has no parts of its own or lies too deep."""
        if isinstance(obj, str):
            return obj.strip() if self.strip else obj
        if obj is None or isinstance(obj, _SINGLE_VALUES) or hasattr(type(obj), "__array__"):
            return obj
        if not _within_recursion_limit(level, self.max_level):
            return obj
        if id(obj) in self.enclosing:
            return _ENCLOSES_ITSELF
        self.enclosing.add(id(obj))
        try:
            return self._parts(obj, level)
        finally:
            self.enclosing.discard(id(obj))

    def _parts(self, obj: Any, level: int) -> Any:
        """The entries, the elements or the attributes of ``obj``, without a reference back to something that encloses it."""
        if isinstance(obj, Mapping):
            entries = {key: self.value(entry, level + 1) for key, entry in obj.items()}
            return {key: entry for key, entry in entries.items() if entry is not _ENCLOSES_ITSELF}
        if isinstance(obj, _SEQUENCES) and _field_names(obj) is None:
            elements = [self.value(element, level + 1) for element in obj]
            return [element for element in elements if element is not _ENCLOSES_ITSELF]
        key = (id(obj), 0 if self.max_level is None else level)
        if key not in self.described:
            self.described[key] = (obj, self._attributes(obj, level))
        return self.described[key][1]

    def _attributes(self, obj: Any, level: int) -> dict:
        """The public (non-underscore) attributes of ``obj``, skipping failures."""
        res: dict = {}
        names = _field_names(obj)
        for attr in dir(obj) if names is None else names:
            if attr in self.exclude or attr.startswith("_"):
                continue
            try:
                val = getattr(obj, attr)
                if self.skip_functions and inspect.isroutine(val):
                    continue
                val = self.value(val, level + 1)
            except RecursionError:
                # Every object on this way leads to yet another one. To go on with the next attribute at each level would try all the branches of a tree
                # without an end, so the whole attribute of the outermost object is given up.
                if level > self.first_level:
                    raise
                logger.warning("Attribute %r of %s leads from object to object without an end and is left out", attr, type(obj).__name__)  # audit-exempt: unthrottled_hot_loop_log -- one line per item of one call
                continue
            except Exception as e:
                # debug, not exception/warning: this runs once per attribute name returned by
                # dir(obj), recursively over the whole object graph -- an object with a large or
                # deeply-nested attribute surface (or one whose properties routinely raise, e.g. a
                # lazy/proxy object) would otherwise emit one full traceback PER attribute, per
                # nesting level, flooding the log for what is normal, expected, per-attribute
                # skip-and-continue behavior (see the `continue` right below).
                logger.debug("Failed to jsonize attribute %r of %r: %s", attr, obj, e)
                continue
            if val is not _ENCLOSES_ITSELF:
                res[attr] = val
        return res


def jsonize_atrtributes(
    obj: Any,
    exclude: Optional[list] = None,
    strip: Optional[bool] = True,
    skip_functions: Optional[bool] = True,
    recursion_level: Optional[int] = 0,
    max_recursion_level: Optional[int] = None,
) -> Any:
    """
    Puts all of the object's properties (except starting with an underscore) into a dictionary

    Mappings, sequences, sets and objects inside are converted in the same way; sequences and sets become lists. A value without parts of its own
    (None, a number, a date, an enum member, bytes, a path, an array) stays as it is: how to write it is up to the serializer, as in
    ``json.dumps(..., default=json_serial)``. So does everything that lies deeper than ``max_recursion_level``.

    An object that is met at several places is described once, and all these places hold the same dict. A reference back to an object that
    encloses the present one is left out.

    ``obj`` itself may be a mapping, a sequence or a single value too, and comes back as a dict, a list or that value; None gives an empty dict.
    """
    level = 0 if recursion_level is None else recursion_level
    if obj is None and level == 0:
        return {}
    return _Jsonizer(exclude or [], strip, skip_functions, level, max_recursion_level).value(obj, level)


def remove_json_attributes(json_obj: Optional[dict], attributes: Sequence) -> None:
    """Delete the given ``attributes`` (if present) from ``json_obj`` in place."""
    if json_obj is None:
        return
    for attr in attributes:
        json_obj.pop(attr, None)


def leave_json_attributes(json_obj: Optional[dict], attributes: Sequence) -> None:
    """Delete every key of ``json_obj`` NOT in ``attributes``, in place (inverse of remove_json_attributes)."""
    if json_obj is None:
        return
    for attr in list(json_obj.keys()):
        if attr not in attributes:
            del json_obj[attr]


@overload
def extract_json_attribute(json_obj: list, attribute: Union[str, list]) -> list:
    """A list gives a list."""


@overload
def extract_json_attribute(json_obj: Optional[dict], attribute: Union[str, list]) -> dict:
    """A dict gives a dict, and None an empty one."""


def extract_json_attribute(json_obj: Optional[Union[dict, list]], attribute: Union[str, list]) -> Union[dict, list]:
    """
    Extracts (if possible) ONE attribute from a dict of dicts and lists. An entry or element that has no such attribute is kept as it is.

    >>> extract_json_attribute( {'category': {'uid': '531770282580668418', 'prefLabel': 'Web, Mobile & Software Dev'}, 'subcategories': [{'uid': '531770282589057031', 'prefLabel': 'QA & Testing'}], 'oservice': {'uid': '1313512633755545600', 'prefLabel': 'Manual Testing'}},'prefLabel')
    {'category': 'Web, Mobile & Software Dev', 'subcategories': ['QA & Testing'], 'oservice': 'Manual Testing'}

    >>> extract_json_attribute({'category': {'uid': '531770282580668422', 'prefLabel': 'Sales & Marketing'}, 'subcategories': [{'uid': '531770282597445634', 'prefLabel': 'Lead Generation'}], 'oservice': {'uid': '1017484851352698936', 'prefLabel': 'Lead Generation'}},'prefLabel')
    {'category': 'Sales & Marketing', 'subcategories': ['Lead Generation'], 'oservice': 'Lead Generation'}

    >>> extract_json_attribute([{'parentSkillUid': None,
    ... 'freeText': None,
    ... 'skillType': 3,
    ... 'uid': '1052162208894341126',
    ... 'highlighted': False,
    ... 'prettyName': 'Music Video'},
    ... {'parentSkillUid': None,
    ... 'freeText': None,
    ... 'skillType': 3,
    ... 'uid': '1031626793248342016',
    ... 'highlighted': False,
    ... 'prettyName': 'Videography'},
    ... {'parentSkillUid': None,
    ... 'freeText': None,
    ... 'skillType': 3,
    ... 'uid': '1031626793223176192',
    ... 'highlighted': False,
    ... 'prettyName': 'Video Editing'}],'prettyName')
    ['Music Video', 'Videography', 'Video Editing']

    """
    if isinstance(attribute, str):
        attribute = [attribute]
    if isinstance(json_obj, list):
        return _extract_from_list(json_obj, attribute)
    if isinstance(json_obj, dict):
        return _extract_from_dict(json_obj, attribute)
    return {}


def _entry(elem: Any, name: Any) -> Tuple[bool, Any]:
    """Return ``(True, elem[name])``, or ``(False, None)`` when ``elem`` has no entry of that name."""
    try:
        return (True, elem[name]) if name in elem else (False, None)
    except TypeError:  # best-effort: a text that contains the name, a list that holds it and a number have no entries with names
        return False, None


def _first_present_attribute(elem: Any, attribute: list) -> Tuple[bool, Any]:
    """Return ``(True, value)`` for the first non-null attribute of ``elem`` in priority order, else ``(False, None)``."""
    for next_attribute in attribute:
        found, value = _entry(elem, next_attribute)
        if found and value is not None:
            return True, value
    return False, None


def _extract_from_list(json_obj: list, attribute: list) -> list:
    """Replace each list element by its first present attribute, keeping the element when none is present."""
    elems: list = []
    for elem in json_obj:
        found, value = _first_present_attribute(elem, attribute)
        elems.append(value if found else elem)
    return elems


def _extract_from_dict(json_obj: dict, attribute: list) -> dict:
    """Map each dict value to its extracted attribute (dicts), its recursed value (lists) or itself (everything else)."""
    elems: dict = {}
    for key, item in json_obj.items():
        if isinstance(item, dict):
            found, value = _first_present_attribute(item, attribute)
            elems[key] = value if found else item
        elif isinstance(item, list):
            elems[key] = _extract_from_list(item, attribute)
        else:
            elems[key] = item
    return elems


def remove_json_empty_attributes(json_obj: dict, attributes: Sequence) -> None:
    """Delete each of ``attributes`` from ``json_obj`` in place when its value has length 0 (e.g. empty list/str/dict)."""
    for attr in attributes:
        if attr in json_obj:  # unlocked-read-ok: the object is the caller's own, not shared state
            try:
                if len(json_obj[attr]) == 0:
                    del json_obj[attr]
            except Exception as e:  # nosec B110 - best-effort emptiness check; attr's value may be a non-sized type (int/bool/None) with no len(), which is expected and simply means "don't remove it"
                logger.debug("Attribute %s has no len(), skipping empty-check: %s", attr, e)


def remove_json_defaults(
    json_obj: dict, attr_values: Optional[Dict[str, Any]] = None, warn_if_not_default: Optional[bool] = False, obj_id: Optional[str] = ""
) -> None:
    """Delete each attribute in ``json_obj`` whose current value equals its default in ``attr_values``, in place.

    When ``warn_if_not_default`` is set, logs a warning for attributes present but not equal to their default
    (instead of deleting them).
    """
    if json_obj is None or attr_values is None:
        return
    for attr, default_value in attr_values.items():
        if attr in json_obj:
            if json_obj.get(attr) == default_value:
                del json_obj[attr]
            else:
                if warn_if_not_default:
                    logger.warning("%s field not equals %s in object %s %s" % (attr, default_value, str(json_obj)[:20], obj_id))  # audit-exempt: unthrottled_hot_loop_log -- verbose-style diagnostic under the warn_if_not_default caller opt-in


def _normalize_for_pg_json(obj: Any) -> Any:
    """Recursively replace NaN/Infinity/-Infinity floats with None and strip NUL from strings.

    orjson silently serializes them as JSON ``null``; stdlib ``json.dumps`` instead emits the
    non-standard tokens ``NaN``/``Infinity``/``-Infinity``, which postgres's strict json/jsonb
    parser rejects at INSERT time. Applying this canonical policy (always -> None) BEFORE
    dispatching to either backend means ``json_pg_dumps`` behaves identically regardless of
    whether orjson happens to be installed, instead of silently diverging by environment.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        # Strip real NUL characters HERE, on the object. Doing it on the serialized text instead
        # could not tell a postgres-hostile NUL escape from a value that legitimately contains the
        # six literal characters backslash-u-0-0-0-0 -- a code snippet, regex or Windows path --
        # and mangled such a value into unparseable JSON.
        if "\x00" in obj:
            obj = obj.replace("\x00", "")
        # Lone surrogates become U+FFFD; otherwise the serializer raises on the whole document.
        return _LONE_SURROGATE.sub("�", obj)
    if isinstance(obj, dict):
        return {(_normalize_for_pg_json(k) if isinstance(k, str) else k): _normalize_for_pg_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_pg_json(v) for v in obj]
    return obj


# Kept as the historical name of the above (it only handled floats when it was introduced).
_normalize_nonfinite_floats = _normalize_for_pg_json


class _PreSerializedJson:
    """A psycopg2 ``Json`` adapter whose JSON text is already built.

    ``psycopg2.extras.Json`` serializes ``self.adapted`` at adapt time, so handing it a parsed dict
    means the document is serialized, parsed and serialized AGAIN -- three full passes for one
    INSERT. This subclass carries the finished text and returns it verbatim from ``dumps``, while
    ``adapted`` stays available (parsed LAZILY, once, on first access) for the callers and tests
    that inspect the normalized object.
    """

    _MISSING = object()

    def __init__(self, raw: str):
        self._raw = raw
        self._adapted: Any = self._MISSING
        self._conn: Any = None

    @property
    def adapted(self) -> Any:
        """The normalized python object, parsed from the serialized text on first access."""
        if self._adapted is self._MISSING:
            self._adapted = jsonlib.loads(self._raw)
        return self._adapted

    def dumps(self, obj: Any = None) -> str:  # unused-ok: psycopg2 Json adapter interface: psycopg2 calls dumps(obj), but this adapter wraps text that was already serialised, so
        """Return the pre-built JSON text (``obj`` is ignored -- it is what ``adapted`` parses FROM)."""
        return self._raw

    def __conform__(self, proto: Any) -> Any:
        """psycopg2 adaptation hook: this object is its own ``ISQLQuote`` adapter."""
        from psycopg2.extensions import ISQLQuote

        if proto is ISQLQuote:
            return self
        return None

    def prepare(self, conn: Any) -> None:
        """Remember the connection so the quoted literal is encoded with its client encoding."""
        self._conn = conn

    def getquoted(self) -> bytes:
        """The JSON text as a quoted SQL literal."""
        from psycopg2.extensions import QuotedString

        qs = QuotedString(self._raw)
        if self._conn is not None:
            qs.prepare(self._conn)
        else:
            # The default is Latin-1: it cannot hold other alphabets, and libpq spoils its bytes once a UTF-8 connection has been open in the process.
            qs.encoding = "utf8"
        return qs.getquoted()  # type: ignore[no-any-return]  # psycopg2 ships no stubs, so QuotedString.getquoted() is Any

    def __str__(self) -> str:
        """The quoted literal as text. Bytes that are no UTF-8, from a connection with another encoding, show as replacement characters."""
        return self.getquoted().decode("utf-8", "replace")


def json_pg_dumps(obj: object, sort_keys: bool = False) -> object:
    """Serialize ``obj`` to a psycopg2 ``Json``-compatible wrapper for insertion into a jsonb column.

    Uses orjson. NUL characters (which postgres rejects inside jsonb text) and NaN/Infinity/-Infinity floats
    are normalized out, and a value containing the literal text ``\\u0000`` survives intact.

    The orjson branch does NOT pre-walk the document. orjson already emits ``null`` for NaN/Inf
    natively -- exactly the policy :func:`_normalize_for_pg_json` enforces -- and NUL is the only
    remaining reason to rebuild the object, so we serialize FIRST and rebuild only when the finished
    text actually contains an escaped-NUL sequence. That inverts the cost: the walk (a full
    pure-python copy of every dict and list, measured 2.98 ms of a 7.4 ms call on a 500-row nested
    payload, plus a second copy of the document in memory) now runs only for the rare NUL-bearing
    document instead of every row. A string that legitimately contains the six characters
    ``\\u0000`` also trips the check -- a false positive costs the slow path, never correctness.

    The serialized text is handed to the adapter as-is (see :class:`_PreSerializedJson`) instead of
    being re-parsed and then re-serialized a third time at adapt time.
    """
    raw: Optional[str]
    try:
        raw = jsonlib.dumps_bytes(obj, default=json_serial, sort_keys=sort_keys).decode("utf-8")
    except (TypeError, UnicodeError):
        # orjson refuses shapes the normalizer flattens for it (tuples -> lists, most notably), non-str dict keys and
        # lone surrogates (the stdlib backend fails at the utf-8 encode instead): the normalizer handles them.
        raw = None
    if raw is not None and _ESCAPED_NUL not in raw:
        return _PreSerializedJson(raw)
    return _PreSerializedJson(jsonlib.dumps(_normalize_for_pg_json(obj), default=json_serial, sort_keys=sort_keys, non_str_keys=True))


def get_jsonlist_property(
    data: Iterable, property_name: str, return_indices: Optional[bool] = False, verbose: Optional[bool] = False
) -> Union[Any, list, tuple]:
    """
    >>> get_jsonlist_property([dict(id=4,name='John'),dict(id=12,name='Jane')],'id')
    [4, 12]

    For dict ``data``, there is no positional-index concept (a dict lookup has no "position"),
    so when ``return_indices=True`` the indices slot is ``None`` rather than an empty/positional list.
    """
    res = []
    indices = []

    if isinstance(data, dict):
        value = data.get(property_name)
        if return_indices:
            return value, None
        return value

    for i, elem in enumerate(data):
        found, value = _entry(elem, property_name)
        if found:
            res.append(value)
            indices.append(i)
        else:
            if verbose:
                logger.warning(f"No {property_name} field for element {elem}")  # audit-exempt: unthrottled_hot_loop_log -- per element missing the property, only under the verbose caller opt-in

    if return_indices:
        return res, indices
    else:
        return res


def get_jsonlist_properties(data: list, property_names: list, verbose: Optional[bool] = False, return_indices: Optional[bool] = True) -> Union[list, tuple]:
    """
    >>> get_jsonlist_property([dict(id=4,name='John'),dict(id=12,name='Jane')],'id')
    [4, 12]

    Note: unlike the singular ``get_jsonlist_property`` (which defaults ``return_indices=False`` and
    returns a bare list), this function defaults ``return_indices=True`` and returns the ``(list,
    indices)`` tuple form for backward compatibility — existing callers unpack the result positionally
    as ``result, indices = get_jsonlist_properties(...)`` and would silently break if the default here
    were flipped to match the singular function's contract.
    """
    res = []
    indices = []
    for i, elem in enumerate(data):
        new_elem = {}
        for property_name in property_names:
            found, value = _entry(elem, property_name)
            if found:
                new_elem[property_name] = value
            else:
                if verbose:
                    logger.warning(f"No {property_name} field for element {elem}")  # audit-exempt: unthrottled_hot_loop_log -- per element missing the property, only under the verbose caller opt-in
        if new_elem:
            res.append(new_elem)
            indices.append(i)
    if return_indices:
        return res, indices
    return res
