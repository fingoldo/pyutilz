"""The answers of the decisions API as typed objects, one class for each family of question types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple, Union

from pyutilz.core.env_number import finite_float

#: ``(start, end)`` in characters of the state's text; ``end`` is not part of the span.
Span = Tuple[int, int]


@dataclass(frozen=True)
class DecisionAnswer:
    """One parsed answer.

    ``value`` is ``bool`` for noul (``p_true >= 0.5``), the chosen label for choice, and the most probable
    0-based level index for score. A score without ``probabilities`` does not say which level that is: its ``value``
    is then ``expected_score``, the mean, rounded to the nearest index (a half to the even one).
    For multi_choice it is the list of chosen labels, for box ``(left, top, right, bottom)``, see ``BoxAnswer``, and for
    a question that extracts a value, that value, see ``ExtractedAnswer``.
    ``probabilities`` is keyed by label for choice and multi_choice, by ``"true"``/``"false"``
    for noul (derived from ``p_true``) and by level index as a string for score; it is empty when the provider
    returned none. ``confidence`` is what the model reported, a measure of how concentrated the distribution is,
    not of correctness; None when it reported none.
    """

    type: str
    value: Any
    probabilities: Dict[str, float]
    confidence: Optional[float] = None
    p_true: Optional[float] = None
    expected_score: Optional[float] = None
    legend: Dict[str, str] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BoxAnswer(DecisionAnswer):
    """Where the target is, as fractions of the width and the height of the picture, from its top left corner."""

    left: float = 0.0
    top: float = 0.0
    right: float = 0.0
    bottom: float = 0.0

    def pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """``(left, top, right, bottom)`` in a picture of this size, in the order that ``PIL.Image.crop`` takes."""
        return round(self.left * width), round(self.top * height), round(self.right * width), round(self.bottom * height)


@dataclass(frozen=True)
class ExtractedAnswer(DecisionAnswer):
    """A value that was read out of the state or an asset.

    ``value`` is a text, a number, a date or time as ISO text, or a list of them. None is an answer too: the model found nothing for the question, with the
    probability ``p_null``, and ``guess`` is what it would have said. ``span`` and ``spans`` point into the text of the state. ``source`` is ``image`` or
    ``document`` for what was read from an asset, with ``spell_confidence`` for the spelling. A field that the provider left out is None.
    """

    guess: Any = None
    p_null: Optional[float] = None
    span: Optional[Span] = None
    spans: Optional[List[Optional[Span]]] = None
    confidences: Optional[List[Optional[float]]] = None
    source: Optional[str] = None
    spell_confidence: Optional[float] = None
    unit: Optional[str] = None


@dataclass(frozen=True)
class EstimateAnswer(ExtractedAnswer):
    """An estimate or a forecast with its distribution. Numbers, or ISO dates where the bounds were dates; ``steps`` are those of a forecast."""

    mean: Union[float, str, None] = None
    median: Union[float, str, None] = None
    p10: Union[float, str, None] = None
    p90: Union[float, str, None] = None
    p_below: Optional[float] = None
    p_above: Optional[float] = None
    quantiles: Any = None
    steps: Optional[List[Any]] = None


def _opt_float(v: Any) -> Optional[float]:
    """A number as float; None for a missing or non-numeric value, ``nan`` and ``inf``."""
    return finite_float(v) if isinstance(v, (int, float)) else None


def _float_map(obj: Any) -> Dict[str, float]:
    """A ``{key: number}`` object as ``{str: float}``; anything else gives an empty dict."""
    if not isinstance(obj, Mapping):
        return {}
    numbers = {str(k): _opt_float(v) for k, v in obj.items()}
    return {k: number for k, number in numbers.items() if number is not None}


def _span(obj: Any) -> Optional[Span]:
    """A pair of offsets; None for anything that is none."""
    if isinstance(obj, list) and len(obj) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in obj) and 0 <= obj[0] <= obj[1]:
        return obj[0], obj[1]
    return None


def _is_date(value: Any) -> bool:
    """Whether ``value`` is a date as ``YYYY-MM-DD``."""
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError):  # best-effort: "not a date" is the answer here; the caller warns
        return False
    return True


def _fits_kind(value: Any, kind: str) -> bool:
    """Whether one value is of the kind that was asked for."""
    if kind in ("number", "duration"):
        return _opt_float(value) is not None
    if kind == "date":
        return _is_date(value)
    if kind in ("estimate", "forecast"):
        return _opt_float(value) is not None or _is_date(value)
    return isinstance(value, str)


def _bound(value: Any) -> Union[float, str, None]:
    """A number or an ISO date of a distribution; None for anything else."""
    return value if _is_date(value) else _opt_float(value)


def parse_box(item: Mapping[str, Any]) -> Optional[BoxAnswer]:
    """A ``box`` answer; None when an edge is missing, outside the picture or on the wrong side of the opposite one."""
    box = item.get("box")
    box = box if isinstance(box, Mapping) else {}
    left, top, right, bottom = (_opt_float(box.get(edge)) for edge in ("left", "top", "right", "bottom"))
    if left is None or top is None or right is None or bottom is None or not (0 <= left <= right <= 1 and 0 <= top <= bottom <= 1):
        return None
    conf = _opt_float(item.get("confidence"))
    return BoxAnswer("box", (left, top, right, bottom), {}, conf, raw=dict(item), left=left, top=top, right=right, bottom=bottom)


def parse_multi_choice(item: Mapping[str, Any]) -> Optional[DecisionAnswer]:
    """A ``multi_choice`` answer; an empty list says that no option applies. None when there is no list of labels."""
    choices = item.get("choices")
    if not isinstance(choices, list) or not all(isinstance(c, str) for c in choices):
        return None
    return DecisionAnswer("multi_choice", list(choices), _float_map(item.get("probabilities")), _opt_float(item.get("confidence")), raw=dict(item))


def parse_extracted(atype: str, item: Mapping[str, Any]) -> Optional[ExtractedAnswer]:
    """An ``extract_*`` or ``multi_extract_*`` answer; None when it has no ``value``, or one of another kind than its type says."""
    many, kind = atype.startswith("multi_"), atype.rsplit("_", 1)[-1]
    if "value" not in item:
        return None
    value = item["value"]
    if value is not None and not (isinstance(value, list) and all(_fits_kind(v, kind) for v in value) if many else _fits_kind(value, kind)):
        return None
    spans, confidences, source, unit = item.get("spans"), item.get("confidences"), item.get("source"), item.get("unit")
    shared: Dict[str, Any] = {
        "type": atype,
        "value": value,
        "probabilities": {},
        "confidence": _opt_float(item.get("confidence")),
        "raw": dict(item),
        "guess": item.get("guess"),
        "p_null": _opt_float(item.get("p_null")),
        "span": _span(item.get("span")),
        "spans": [_span(s) for s in spans] if isinstance(spans, list) else None,
        "confidences": [_opt_float(c) for c in confidences] if isinstance(confidences, list) else None,
        "source": source if isinstance(source, str) else None,
        "spell_confidence": _opt_float(item.get("spell_confidence")),
        "unit": unit if isinstance(unit, str) else None,
    }
    if kind not in ("estimate", "forecast"):
        return ExtractedAnswer(**shared)
    steps = item.get("steps")
    return EstimateAnswer(
        **shared,
        mean=_bound(item.get("mean")),
        median=_bound(item.get("median")),
        p10=_bound(item.get("p10")),
        p90=_bound(item.get("p90")),
        p_below=_opt_float(item.get("p_below")),
        p_above=_opt_float(item.get("p_above")),
        quantiles=item.get("quantiles"),
        steps=steps if isinstance(steps, list) else None,
    )
