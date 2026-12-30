"""The question types of the decisions API: judgments (noul, choice, score, box, multi_choice) and values (extract, estimate, forecast)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Optional, Union

from pyutilz.core.env_number import finite_float

MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10
MAX_HORIZON = 64
#: What ``ExtractQuestion`` reads, and which of it can come as a list.
EXTRACT_KINDS = ("text", "number", "date", "time", "datetime", "duration")
LIST_KINDS = ("text", "number", "date")
DURATION_UNITS = ("seconds", "minutes", "hours", "days", "weeks", "months", "years")
INTERVALS = ("step", "minute", "hour", "day", "week", "month", "quarter", "year")


@dataclass(frozen=True)
class NoulQuestion:
    """A yes/no question. ``true`` and ``false`` describe when each answer applies; without both of them ``instructions`` is the statement to judge."""

    instructions: str
    true: Optional[str] = None
    false: Optional[str] = None

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after checking that no field is empty."""
        if self.true is None and self.false is None and self.instructions.strip():
            return {"type": "noul", "instructions": self.instructions}
        if not self.instructions.strip() or not (self.true or "").strip() or not (self.false or "").strip():
            raise ValueError("noul question needs non-empty instructions, true and false criteria")
        return {"type": "noul", "instructions": self.instructions, "criteria": {"true": self.true, "false": self.false}}


def _options(criteria: Mapping[str, Optional[str]], kind: str) -> Dict[str, Optional[str]]:
    """The options of a choice in wire form; one without a description goes as null."""
    if any(not str(k).strip() for k in criteria):
        raise ValueError(f"{kind} option labels must be non-empty")
    return {str(k): None if v is None else str(v) for k, v in criteria.items()}


@dataclass(frozen=True)
class ChoiceQuestion:
    """A multiple-choice question: ``criteria`` maps each option label to its description, or to None (2 to 255 options)."""

    instructions: str
    criteria: Mapping[str, Optional[str]]

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the option-count and label checks."""
        n = len(self.criteria)
        if not 2 <= n <= MAX_CHOICE_OPTIONS:
            raise ValueError(f"choice question needs 2..{MAX_CHOICE_OPTIONS} options, got {n}")
        if not self.instructions.strip():
            raise ValueError("choice question needs non-empty instructions")
        return {"type": "choice", "instructions": self.instructions, "criteria": _options(self.criteria, "choice")}


@dataclass(frozen=True)
class MultiChoiceQuestion:
    """Which of the options apply, possibly none: ``criteria`` as in ``ChoiceQuestion``, with at least one option. Only the Ant Digital models serve it."""

    instructions: str
    criteria: Mapping[str, Optional[str]]

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the checks of the options."""
        if not self.criteria:
            raise ValueError("multi_choice question needs at least one option")
        if not self.instructions.strip():
            raise ValueError("multi_choice question needs non-empty instructions")
        return {"type": "multi_choice", "instructions": self.instructions, "criteria": _options(self.criteria, "multi_choice")}


@dataclass(frozen=True)
class ScoreQuestion:
    """An ordered-score question: ``levels`` runs from lowest to highest (2 to 10 levels)."""

    instructions: str
    levels: Sequence[str]

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the level-count check."""
        if isinstance(self.levels, str):
            raise TypeError("score levels must be a sequence of strings, not one string")
        n = len(self.levels)
        if not 2 <= n <= MAX_SCORE_LEVELS:
            raise ValueError(f"score question needs 2..{MAX_SCORE_LEVELS} levels, got {n}")
        if not self.instructions.strip():
            raise ValueError("score question needs non-empty instructions")
        return {"type": "score", "instructions": self.instructions, "criteria": [str(x) for x in self.levels]}


@dataclass(frozen=True)
class BoxQuestion:
    """Where in a picture is the target? ``instructions`` describes the target, not a command, and names its picture. Only TypeSafe Jev serves it, from 1.14 on.

    A box comes back for a target that is not in the picture too: ask a ``NoulQuestion`` beside it whether it is there.
    """

    instructions: str

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question."""
        if not self.instructions.strip():
            raise ValueError("box question needs non-empty instructions")
        return {"type": "box", "instructions": self.instructions}


def _value_payload(qtype: str, instructions: str, criteria: Mapping[str, Any]) -> Dict[str, Any]:
    """The wire form of a value question: what is not set is left out, because the models refuse keys that they do not know."""
    payload: Dict[str, Any] = {"type": qtype}
    if instructions.strip():
        payload["instructions"] = instructions
    given = {k: v for k, v in criteria.items() if v is not None}
    if given:
        payload["criteria"] = given
    return payload


@dataclass(frozen=True)
class ExtractQuestion:
    """A value to read out of the state or an asset: ``extract_<kind>``, or ``multi_extract_<kind>`` for a list of them with ``many=True``.

    Which settings a model takes differs, and it refuses the others: ``unit`` is a label for Cloudflare Clairic, and the unit of the answer for a duration.

    Args:
        kind: ``text``, ``number``, ``date``, ``time``, ``datetime`` or ``duration``; a list has texts, numbers or dates.
        instructions: what the value is; the id of the question says it when they are empty.
        many: whether to read every value there is.
        unit: the unit; for a duration ``seconds`` to ``years``.
        integer: whether a number or duration is whole.
        decimals: how many decimal places a number or duration keeps, 0 to 6.
        null_threshold: the probability of "there is none" above which the answer is None; 0.5 when not given.
    """

    kind: str
    instructions: str = ""
    many: bool = False
    unit: Optional[str] = None
    integer: Optional[bool] = None
    decimals: Optional[int] = None
    null_threshold: Optional[float] = None

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the checks of the settings."""
        kinds = LIST_KINDS if self.many else EXTRACT_KINDS
        if self.kind not in kinds:
            raise ValueError(f"{'a list' if self.many else 'a value'} is of kind {', '.join(kinds)}, got {self.kind!r}")
        if (self.integer is not None or self.decimals is not None) and self.kind not in ("number", "duration"):
            raise ValueError(f"integer and decimals are for numbers and durations, not for {self.kind}")
        if self.decimals is not None and not 0 <= self.decimals <= 6:
            raise ValueError(f"decimals must be 0..6, got {self.decimals}")
        if self.kind == "duration" and self.unit is not None and self.unit not in DURATION_UNITS:
            raise ValueError(f"the unit of a duration is one of {', '.join(DURATION_UNITS)}, got {self.unit!r}")
        if self.null_threshold is not None and not 0 <= self.null_threshold <= 1:
            raise ValueError(f"null_threshold must be 0..1, got {self.null_threshold}")
        qtype = f"{'multi_extract' if self.many else 'extract'}_{self.kind}"
        settings = {"unit": self.unit, "integer": self.integer, "decimals": self.decimals, "null_threshold": self.null_threshold}
        return _value_payload(qtype, self.instructions, settings)


#: A bound of an estimate: a number, or a date as ``YYYY-MM-DD``.
Bound = Union[int, float, str]


def _check_range(minimum: Bound, maximum: Bound, step: Union[int, float, str, None], scale: Optional[str]) -> None:
    """Raise ``ValueError`` for bounds that are not two numbers or two dates in order, and for an unknown step or scale."""
    dates = isinstance(minimum, str) and isinstance(maximum, str)
    low, high = (date.fromisoformat(str(x)).toordinal() if dates else finite_float(None if isinstance(x, str) else x) for x in (minimum, maximum))
    if low is None or high is None:
        raise ValueError(f"minimum and maximum must be two numbers or two ISO dates, got {minimum!r} and {maximum!r}")
    if low >= high:
        raise ValueError(f"minimum must be below maximum, got {minimum!r} and {maximum!r}")
    if isinstance(step, str) and step not in ("month", "year"):
        raise ValueError(f"step is a positive number, 'month' or 'year', got {step!r}")
    if step is not None and not isinstance(step, str) and not (finite_float(step) or 0) > 0:
        raise ValueError(f"step is a positive number, 'month' or 'year', got {step!r}")
    if scale not in (None, "linear", "log"):
        raise ValueError(f"scale is 'linear' or 'log', got {scale!r}")


@dataclass(frozen=True)
class EstimateQuestion:
    """A number or date between ``minimum`` and ``maximum`` with its distribution, for what the state implies and does not print.

    A printed number is read by ``ExtractQuestion``: on 2026-12-30 an estimate missed about half of the printed counts by a few units.
    """

    minimum: Bound
    maximum: Bound
    instructions: str = ""
    step: Union[int, float, str, None] = None
    scale: Optional[str] = None
    unit: Optional[str] = None

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the checks of the range."""
        _check_range(self.minimum, self.maximum, self.step, self.scale)
        settings = {"min": self.minimum, "max": self.maximum, "step": self.step, "scale": self.scale, "unit": self.unit}
        return _value_payload("extract_estimate", self.instructions, settings)


@dataclass(frozen=True)
class ForecastQuestion:
    """An estimate for each of the next ``horizon`` steps (1 to 64), one ``interval`` apart: ``step``, ``minute``, ``hour``, ``day`` ... ``year``."""

    minimum: Bound
    maximum: Bound
    horizon: int
    interval: str
    instructions: str = ""
    step: Union[int, float, str, None] = None
    scale: Optional[str] = None
    unit: Optional[str] = None

    def to_payload(self) -> Dict[str, Any]:
        """The wire form of the question, after the checks of the range and the steps."""
        _check_range(self.minimum, self.maximum, self.step, self.scale)
        if not 1 <= self.horizon <= MAX_HORIZON:
            raise ValueError(f"horizon must be 1..{MAX_HORIZON}, got {self.horizon}")
        if self.interval not in INTERVALS:
            raise ValueError(f"interval is one of {', '.join(INTERVALS)}, got {self.interval!r}")
        settings = {"min": self.minimum, "max": self.maximum, "step": self.step, "scale": self.scale, "unit": self.unit, "horizon": self.horizon}
        return _value_payload("extract_forecast", self.instructions, {**settings, "interval": self.interval})


JUDGMENTS = (NoulQuestion, ChoiceQuestion, ScoreQuestion, BoxQuestion, MultiChoiceQuestion)
VALUE_QUESTIONS = (ExtractQuestion, EstimateQuestion, ForecastQuestion)
Question = Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, BoxQuestion, MultiChoiceQuestion, ExtractQuestion, EstimateQuestion, ForecastQuestion]
