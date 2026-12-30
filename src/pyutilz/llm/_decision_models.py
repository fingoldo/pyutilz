"""The models of the decisions API, with what they read, which family of questions they answer and what they cost."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pyutilz.llm._openai_compat_http import read_count
from pyutilz.llm._pricing import listed_price_per_1m

JUDGMENT_ENDPOINT = "/api/v1/decisions"
VALUE_ENDPOINT = "/api/alpha/extractions"
#: The two queries of ``/models`` that together name every model: the filter by output does not find all models that extract values.
MODEL_QUERIES: Tuple[Dict[str, str], ...] = ({"output_modalities": "decisions"}, {"endpoints": VALUE_ENDPOINT})


@dataclass(frozen=True)
class DecisionModel:
    """One model of the list.

    ``judges`` says that it answers noul, choice and the like, ``extracts`` that it answers ``extract_*``. Which types of the family it takes, and whether it
    reads pictures for both, the list does not tell: a request with another type fails with ``OpenRouterDecisionsError.accepted_question_types``.
    The prices are USD per million tokens, None where the list has none.
    """

    id: str
    name: str
    input_modalities: Tuple[str, ...]
    context_length: int
    judges: bool
    extracts: bool
    input_per_1m: Optional[float]
    output_per_1m: Optional[float]
    image_token_per_1m: Optional[float]
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


def _model_of(entry: Mapping[str, Any]) -> DecisionModel:
    """One entry of ``/models``."""
    architecture, pricing, endpoints = entry.get("architecture"), entry.get("pricing"), entry.get("endpoints")
    architecture = architecture if isinstance(architecture, Mapping) else {}
    pricing = pricing if isinstance(pricing, Mapping) else {}
    endpoints = endpoints if isinstance(endpoints, list) else []
    return DecisionModel(
        id=str(entry["id"]),
        name=str(entry.get("name") or ""),
        input_modalities=tuple(str(m) for m in architecture.get("input_modalities") or ()),
        context_length=read_count(entry.get("context_length")),
        judges=JUDGMENT_ENDPOINT in endpoints,
        extracts=VALUE_ENDPOINT in endpoints,
        input_per_1m=listed_price_per_1m(pricing.get("prompt")),
        output_per_1m=listed_price_per_1m(pricing.get("completion")),
        image_token_per_1m=listed_price_per_1m(pricing.get("image_token")),
        raw=dict(entry),
    )


def merge_models(
    bodies: List[Dict[str, Any]], *, reads: Optional[str] = None, judges: Optional[bool] = None, extracts: Optional[bool] = None
) -> List[DecisionModel]:
    """The models of several answers of ``/models``, each once and in the order of the list, without those that a filter leaves out."""
    found: Dict[str, DecisionModel] = {}
    for body in bodies:
        for entry in body.get("data") or []:
            if isinstance(entry, Mapping) and entry.get("id"):
                model = _model_of(entry)
                found.setdefault(model.id, model)
    return [
        model
        for model in found.values()
        if (reads is None or reads in model.input_modalities)
        and (judges is None or model.judges == judges)
        and (extracts is None or model.extracts == extracts)
    ]
