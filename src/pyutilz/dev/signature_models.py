"""Typed, strict pydantic models generated from a callable's signature, plus a drift check that keeps a committed copy honest.

The problem this solves: a configuration object that forwards ``dict`` bags (``mrmr_kwargs={...}``) to a constructor with
hundreds of parameters only finds a typo, a wrong type or an out-of-range value when the estimator is finally built - often
deep inside a long run. Rewriting every parameter by hand into a typed config fixes that but duplicates the signature, and the
two drift the moment a parameter is added. Generating the model from the signature removes the duplication; a drift check
(``signature_drift``) turns "the signature moved on" into a failing test instead of a silent gap.

Three entry points:

* :func:`model_from_signature` builds the model at runtime: one field per parameter (name, annotation, default taken from the
  signature, required when the parameter has no default), ``extra="forbid"`` so an unknown key raises at instantiation, and
  ``frozen=True``. ``overrides`` tightens chosen fields (``Literal`` sets, ``Field(gt=0)``) without touching the target.
* :func:`render_model_source` writes the same model as Python source, for a module that is committed and imported cheaply
  (the generated file does not import the target, so building a config never pays the target's import cost).
* :func:`signature_drift` compares a model with the current signature and lists every difference (new/removed parameter,
  changed default, changed annotation, required <-> optional) so a meta-test can assert the list is empty.

Command line (regenerate a committed module)::

    python -m pyutilz.dev.signature_models pkg.module:Class -o pkg/_class_config.py --name ClassConfig --exclude estimator

``--check`` instead of writing exits with 1 when the file is not what would be written. The generated file holds this command.

Annotations are resolved with ``typing.get_type_hints`` and written the way Python prints them: a target that uses ``int | None`` gives a file for
Python 3.10 and later, one that uses ``Optional[int]`` a file for every version.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import importlib
import inspect
import logging
import math
import re
import sys
import types
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Type, cast

from pyutilz.core.atomic_write import replace_content
from pyutilz.dev._same_value import same_value
from pyutilz.dev._source_file import must_compile

if TYPE_CHECKING:  # pydantic is an optional extra; runtime imports are lazy, inside the functions that build a model
    from pydantic import BaseModel

__all__ = ["model_from_signature", "render_model_source", "signature_drift", "signature_parameters", "SignatureParameter", "main"]

_SKIP_KINDS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


logger = logging.getLogger(__name__)


class SignatureParameter:
    """One parameter of the target signature: its name, resolved annotation (``Any`` when absent) and default (``inspect.Parameter.empty`` when required).

    Stores the parameter facts; ``annotated`` records whether the source declared an annotation at all.

    Args:
        name: parameter name as it appears in the signature.
        annotation: resolved annotation (``Any`` when absent).
        default: default value (``inspect.Parameter.empty`` when required).
        annotated: whether the source declared an annotation at all.
    """

    __slots__ = ("annotated", "annotation", "default", "name")

    def __init__(self, name: str, annotation: Any, default: Any, annotated: bool) -> None:
        self.name = name
        self.annotation = annotation
        self.default = default
        self.annotated = annotated

    @property
    def required(self) -> bool:
        """True when the signature gives the parameter no default."""
        return self.default is inspect.Parameter.empty


def _callable_of(target: Callable[..., Any]) -> Callable[..., Any]:
    """The function whose signature describes the arguments: a class's ``__init__``, otherwise the callable itself."""
    return target.__init__ if inspect.isclass(target) else target  # type: ignore[misc]


def _resolved(annotation: Any, fn: Callable[..., Any]) -> Any:
    """``annotation`` with a leftover text or ``ForwardRef`` evaluated in the function's globals.

    ``typing.get_type_hints`` evaluates a string once; an annotation written as a quoted string under
    ``from __future__ import annotations`` (``"typing.Literal['a']"``) is a string of a string, which 3.9+ resolves
    recursively and 3.8 returns as a ``ForwardRef``. An unresolvable one stays as it was.
    """
    if _is_unresolved(annotation):

        try:
            return _evaluated(annotation, getattr(fn, "__globals__", {}))
        except Exception as exc:
            logger.debug("_resolved: annotation cannot be resolved, kept as written: %s: %s", type(exc).__name__, exc)
            return annotation
    return annotation


def _is_unresolved(annotation: Any) -> bool:
    """Whether an annotation is still a text: the name in it exists only for the type checker, or nowhere."""
    return isinstance(annotation, (str, typing.ForwardRef))


def _evaluated(annotation: Any, names: Dict[str, Any]) -> Any:
    """What the annotation (a text or a ``ForwardRef``) means with these names; raises whatever evaluating it raises."""

    def holder() -> None:
        """Carries the annotation so ``get_type_hints`` evaluates it the way it evaluates a parameter's."""

    holder.__annotations__ = {"value": annotation}
    return typing.get_type_hints(holder, names)["value"]


def _known_names(params: Iterable[SignatureParameter], **given: Iterable[str]) -> None:
    """Raise ValueError when a name in one of the ``given`` collections is no parameter: the limit or the exclusion would be lost without a sign."""
    known = {p.name for p in params}
    for what, names in given.items():
        for name in names:
            if name not in known | {"self", "cls"}:
                close = difflib.get_close_matches(name, sorted(known), n=1)
                raise ValueError(f"{name!r} in {what} is not a parameter of the target{f'; the closest one is {close[0]!r}' if close else ''}")


def signature_parameters(target: Callable[..., Any], *, exclude: Iterable[str] = ()) -> List[SignatureParameter]:
    """Parameters of ``target`` (a class or a function) in declaration order, without ``self``/``cls``, ``*args``/``**kwargs`` or ``exclude``.

    Annotations are resolved with ``typing.get_type_hints`` so string annotations (``from __future__ import annotations``)
    become real types; one that cannot be resolved (a name imported under ``TYPE_CHECKING``) is kept as written, and a parameter without any
    annotation is typed ``Any``.
    """
    fn = _callable_of(target)
    skip = set(exclude) | {"self", "cls"}
    try:
        hints = typing.get_type_hints(fn)
    except Exception as exc:  # one annotation that cannot be resolved must not take the others along: below each is tried by itself  # audit-exempt: log_only_except -- the failure is logged and the fallback is the documented answer
        logger.warning("the annotations of %r cannot be resolved together: %s: %s", target, type(exc).__name__, exc)
        hints = {}
    out: List[SignatureParameter] = []
    for name, param in inspect.signature(fn).parameters.items():
        if name in skip or param.kind in _SKIP_KINDS:
            continue
        raw = _resolved(hints.get(name, param.annotation), fn)
        annotated = raw is not inspect.Parameter.empty
        out.append(SignatureParameter(name, raw if annotated else Any, param.default, annotated))
    return out


def _field_definitions(params: Sequence[SignatureParameter], overrides: Mapping[str, Any], unannotated: str) -> Dict[str, Tuple[Any, Any]]:
    """``create_model`` field definitions: an override wins over the signature annotation; defaults come from the signature."""
    definitions: Dict[str, Tuple[Any, Any]] = {}
    for p in params:
        if not p.annotated and p.name not in overrides and unannotated == "error":
            raise TypeError(f"parameter {p.name!r} has no annotation; annotate it or pass an override")
        ann: Any = Any if _is_unresolved(p.annotation) else p.annotation
        default: Any = ... if p.required else p.default
        if p.name in overrides:
            override = overrides[p.name]
            if isinstance(override, tuple):
                from pydantic import Field

                ann, extra = override
                default = Field(... if p.required else p.default, **extra) if isinstance(extra, dict) else extra
            else:
                ann = override
        definitions[p.name] = (ann, default)
    return definitions


def model_from_signature(
    target: Callable[..., Any],
    *,
    name: Optional[str] = None,
    exclude: Iterable[str] = (),
    overrides: Optional[Mapping[str, Any]] = None,
    base: Optional[Type[BaseModel]] = None,
    frozen: bool = True,
    unannotated: str = "any",
) -> Type[BaseModel]:
    """Build a strict pydantic model with one field per parameter of ``target``.

    ``extra="forbid"``: a key the signature does not have raises at instantiation. ``arbitrary_types_allowed`` lets a parameter be
    annotated with an estimator or any other non-pydantic class. ``overrides`` maps a parameter name to a replacement annotation, or
    to ``(annotation, {"gt": 0, ...})`` to attach ``Field`` constraints. ``unannotated="error"`` refuses a parameter with no annotation
    instead of typing it ``Any``; one whose annotation names what exists only for the type checker is typed ``Any`` as well. The
    resulting class records ``__signature_source__`` and ``__signature_overrides__`` for the drift check.

    ``base`` gives the model methods, validators and fields of its own; its configuration holds except for the three settings above, so
    the model is strict (and ``frozen`` as asked) with a base as well. Raises ValueError when a name in ``overrides`` or ``exclude`` is no
    parameter of ``target``: after a rename the limit would be gone without a sign.
    """
    from pydantic import BaseModel, ConfigDict, create_model

    overrides = dict(overrides or {})
    exclude = list(exclude)
    every = signature_parameters(target)
    _known_names(every, overrides=overrides, exclude=exclude)
    config = ConfigDict(extra="forbid", frozen=frozen, arbitrary_types_allowed=True)
    fields = _field_definitions([p for p in every if p.name not in exclude], overrides, unannotated)
    # pydantic takes either a base or a configuration, so with a base the configuration comes with a class in between
    kwargs: Dict[str, Any] = {"__config__": config} if base is None else {"__base__": types.new_class("_Strict", (base,), dict(config))}
    model = create_model(name if name is not None else f"{getattr(target, '__name__', 'Signature')}Params", **kwargs, **fields)  # type: ignore[call-overload]
    model.__signature_source__ = f"{getattr(target, '__module__', '?')}:{getattr(target, '__qualname__', '?')}"  # type: ignore[attr-defined]
    model.__signature_overrides__ = tuple(sorted(overrides))  # type: ignore[attr-defined]
    inherited = base.model_fields if base is not None else {}
    model.__signature_base_fields__ = tuple(field for field in inherited if field not in fields)  # type: ignore[attr-defined]
    return cast(Type[BaseModel], model)


def signature_drift(
    model: Type[BaseModel],
    target: Callable[..., Any],
    *,
    exclude: Iterable[str] = (),
    check_annotations: bool = True,
) -> List[str]:
    """Differences between ``model`` and the current signature of ``target``; an empty list means they agree.

    Reported: a parameter missing from the model, a field the signature no longer has, a changed default, a parameter that became
    required or optional, and (unless ``check_annotations=False``) a changed annotation. A field the model deliberately tightened
    (listed in ``model.__signature_overrides__``) is exempt from the annotation comparison, but its default is still checked. An
    override and a name in ``exclude`` that no longer belong to any parameter are reported as well.
    """
    every = {p.name: p for p in signature_parameters(target)}
    exclude = set(exclude) - {"self", "cls"}
    params = {name: p for name, p in every.items() if name not in exclude}
    own_of_base = set(getattr(model, "__signature_base_fields__", ()))
    fields = {name: field for name, field in model.model_fields.items() if name not in own_of_base}
    skip_default = set(getattr(model, "__signature_skip_default__", ()))
    exempt = set(getattr(model, "__signature_overrides__", ())) | skip_default
    problems: List[str] = []
    problems.extend(f"parameter {name!r} is in the signature but not in {model.__name__}" for name in params if name not in fields)
    problems.extend(f"field {name!r} of {model.__name__} is no longer a parameter" for name in fields if name not in params)
    overridden = getattr(model, "__signature_overrides__", ())
    problems.extend(f"the override of {name!r} limits nothing: it is no longer a parameter" for name in overridden if name not in every)
    problems.extend(f"the excluded name {name!r} is no longer a parameter" for name in sorted(exclude) if name not in every)
    for name, p in params.items():
        field = fields.get(name)
        if field is None:
            continue
        if p.required != field.is_required():
            problems.append(f"{name!r}: required in the signature={p.required}, in the model={field.is_required()}")
        elif not p.required and name not in skip_default and not same_value(p.default, field.get_default(call_default_factory=True)):
            problems.append(f"{name!r}: default {p.default!r} in the signature, {field.get_default(call_default_factory=True)!r} in the model")
        annotation = Any if _is_unresolved(p.annotation) else p.annotation
        if check_annotations and name not in exempt and p.annotated and field.annotation != annotation:
            problems.append(f"{name!r}: annotation {p.annotation!r} in the signature, {field.annotation!r} in the model")
    return problems


_TYPING_NAMES = frozenset(typing.__all__)


def _annotation_source(annotation: Any, imports: Set[str], allowed_modules: Optional[Sequence[str]] = None) -> str:
    """Python source for ``annotation``; names it needs are added to ``imports`` (``typing`` names and ``import pkg`` modules).

    ``typing`` constructs and builtins render as written; a class renders as its dotted path with the module imported. Anything
    that means nothing with these imports (a local class, a lambda, a type variable) degrades to ``Any`` so the generated file always imports. With
    ``allowed_modules`` an annotation that names a class from any other module also degrades to ``Any``: importing such a module
    from the generated file would drag the target's package (and its import cost) in, which a lightweight config must not do.
    """
    if annotation is None or annotation is type(None):
        return "None"
    untyped = annotation is Any or annotation is inspect.Parameter.empty or _is_unresolved(annotation)
    text, needed = ("Any", {"typing.Any"}) if untyped else _spelled(annotation, allowed_modules)
    if not _means_something(text, needed):
        text, needed = "Any", {"typing.Any"}
    imports.update(needed)
    return text


def _spelled(annotation: Any, allowed_modules: Optional[Sequence[str]]) -> Tuple[str, Set[str]]:
    """The annotation as Python prints it, without the prefix ``typing.``, and what has to be imported for it."""
    text = typing._type_repr(annotation) if hasattr(typing, "_type_repr") else repr(annotation)  # type: ignore[attr-defined]
    text = re.sub(r"(?<![\w.])typing\.", "", text)  # not the end of `numpy._typing.`
    text = re.sub(r"(?<![\w.])NoneType\b", "None", text)
    needed: Set[str] = set()
    for token in _names_in(text):
        if "." in token:
            module = _module_in(token)
            allowed = allowed_modules is None or any(f"{module}.".startswith(f"{prefix}.") for prefix in allowed_modules)
            if not allowed or module == "__main__":  # the script that runs now is another one when the generated file is imported
                return "Any", {"typing.Any"}
            needed.add(f"module:{module}")
        elif token in _TYPING_NAMES:
            needed.add(f"typing.{token}")
    return text, needed


def _names_in(text: str) -> Set[str]:
    """The plain and dotted names in the source of an annotation; a Literal's string values are not among them."""
    scan = re.sub(r"'[^']*'|\"[^\"]*\"", "", text)
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", scan))


def _module_in(dotted: str) -> str:
    """The module in the path of a class, which may stand inside other classes: ``pkg.mod`` in ``pkg.mod.Outer.Inner``."""
    module = dotted.rpartition(".")[0]
    while module and module not in sys.modules:
        module = module.rpartition(".")[0]
    return module or dotted.rpartition(".")[0]


def _means_something(text: str, needed: Iterable[str]) -> bool:
    """Whether the annotation can be evaluated with these imports, which is what pydantic does with it in the generated module."""
    names: Dict[str, Any] = {}
    try:
        for item in needed:
            if item.startswith("module:"):
                names[item[7:].split(".")[0]] = importlib.import_module(item[7:].split(".")[0])
                importlib.import_module(item[7:])
            else:
                names[item[7:]] = getattr(typing, item[7:])
        _evaluated(text, names)
    except Exception as exc:
        logger.warning("the annotation %s has no source form and is written as Any: %s: %s", text, type(exc).__name__, exc)
        return False
    return True


def _default_source(value: Any) -> Optional[str]:
    """Python source that gives an equal default of the same type, the same text in every process; None when there is none (a dtype, an enum member)."""
    if type(value).__module__ == "numpy" and hasattr(value, "item") and getattr(value, "shape", None) == ():
        value = value.item()  # a numpy number
    if type(value) is float and not math.isfinite(value):
        return f'float("{value!r}")'
    if type(value) is dict:  # exact-type-ok: the source must give the same type, a subclass would come back as its base
        pairs = [(_default_source(key), _default_source(item)) for key, item in value.items()]
        return "{" + ", ".join(f"{key}: {item}" for key, item in pairs) + "}" if all(key and item for key, item in pairs) else None
    if type(value) in (list, tuple, set, frozenset):  # exact-type-ok: the source must give the same type, a subclass would come back as its base
        return _collection_source(value)
    text = repr(value)
    with contextlib.suppress(ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        if repr(ast.literal_eval(text)) == text:
            return text
    return None


def _collection_source(value: Any) -> Optional[str]:
    """The source of a list, tuple, set or frozenset. The elements of a set are sorted by their text: their own order differs from process to process."""
    parts = [_default_source(item) for item in value]
    if not all(parts):
        return None
    if type(value) is list:  # exact-type-ok: the source must give the same type, a subclass would come back as its base
        return f"[{', '.join(map(str, parts))}]"
    if type(value) is tuple:  # exact-type-ok: the source must give the same type, a subclass would come back as its base
        return f"({', '.join(map(str, parts))}{',' if len(parts) == 1 else ''})"
    inner = "{" + ", ".join(sorted(map(str, parts))) + "}" if parts else ""
    return (
        f"frozenset({inner})" if type(value) is frozenset else inner or "set()"  # exact-type-ok: the source must give the same type, a subclass would come back as its base
    )


def render_model_source(
    target: Callable[..., Any],
    class_name: str,
    *,
    exclude: Iterable[str] = (),
    overrides: Optional[Mapping[str, Any]] = None,
    docstring: Optional[str] = None,
    regenerate_hint: Optional[str] = None,
    allowed_modules: Optional[Sequence[str]] = None,
) -> str:
    """Source of a module that defines ``class_name`` as a strict pydantic model mirroring ``target``'s signature.

    ``allowed_modules`` (module-name prefixes, e.g. ``("collections", "numpy")``) keeps the generated file import-light: an annotation
    naming a class from any other module is written as ``Any``. ``overrides`` values are source strings (``'Literal["a", "b"]'`` or
    ``'Field(0.9, gt=0, le=1)'``) written verbatim: a string that starts with ``Field(`` replaces the default, anything else replaces the
    annotation. The module does not import ``target``. Raises ValueError when a name in ``overrides`` or ``exclude`` is no parameter of
    ``target``, and when the module would not compile.
    """
    overrides = dict(overrides or {})
    exclude = list(exclude)
    every = signature_parameters(target)
    _known_names(every, overrides=overrides, exclude=exclude)
    imports: Set[str] = {"pydantic.BaseModel", "pydantic.ConfigDict"}
    lines: List[str] = []
    skip_default: List[str] = []
    for p in every:
        if p.name in exclude:
            continue
        ann = _annotation_source(p.annotation, imports, allowed_modules)
        text = None if p.required else _default_source(p.default)
        default = "" if p.required else f" = {text}"
        if not p.required and text is None:
            # A default that has no source form (a numpy dtype, an enum member) cannot be written into the module; the field accepts anything
            # and defaults to None, and the drift check leaves it out of the default/annotation comparison.
            imports.add("typing.Any")
            ann = "Any"
            skip_default.append(p.name)
        elif isinstance(p.default, (list, dict, set)):
            imports.add("pydantic.Field")
            default = f" = Field(default_factory=lambda: {text})"
        if p.name in overrides:
            text = overrides[p.name]
            if str(text).startswith("Field("):
                imports.add("pydantic.Field")
                default = f" = {text}"
            else:
                ann = str(text)
        lines.append(f"    {p.name}: {ann}{default}")
    imports.update(f"typing.{name}" for value in overrides.values() for name in _names_in(str(value)) & _TYPING_NAMES if name[0].isupper())
    typing_names = sorted(i.split(".", 1)[1] for i in imports if i.startswith("typing."))
    pydantic_names = sorted(i.split(".", 1)[1] for i in imports if i.startswith("pydantic."))
    modules = sorted(i.split(":", 1)[1] for i in imports if i.startswith("module:"))
    source_ref = f"{getattr(target, '__module__', '?')}:{getattr(target, '__qualname__', '?')}"
    left_out = f" --exclude {' '.join(exclude)}" if exclude else ""
    hint = regenerate_hint if regenerate_hint is not None else f"python -m pyutilz.dev.signature_models {source_ref} --name {class_name}{left_out}"
    out = [
        f'"""{docstring if docstring is not None else f"Strict parameters of `{source_ref}`."}',
        "",
        "GENERATED from the signature; do not edit by hand. A meta-test compares it with the live signature",
        f"(`pyutilz.dev.signature_models.signature_drift`). Regenerate: `{hint}`.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
    ]
    if typing_names:
        out.append(f"from typing import {', '.join(typing_names)}")
    out.extend(f"import {m}" for m in modules)
    out.append(f"from pydantic import {', '.join(pydantic_names)}")
    out.extend(
        [
            "",
            "",
            f"class {class_name}(BaseModel):",
            f'    """Parameters of `{source_ref}`; an unknown name or a wrong type raises when this is instantiated."""',
            "",
            '    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)',
            f"    __signature_overrides__ = {tuple(sorted(overrides))!r}",
            f"    __signature_skip_default__ = {tuple(skip_default)!r}",
            "",
            *(lines if lines else ["    pass"]),
            "",
        ]
    )
    source = "\n".join(out)
    must_compile(source, f"the module with {class_name}")
    return source


def _load_target(spec: str) -> Callable[..., Any]:
    """Resolve ``package.module:Qualified.Name`` to the object it names."""
    module_name, _, qual = spec.partition(":")
    if not qual:
        raise SystemExit(f"target must look like 'package.module:Name', got {spec!r}")
    obj: Any = importlib.import_module(module_name)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj  # type: ignore[no-any-return]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: print or write the generated model module for ``package.module:Name``."""
    parser = argparse.ArgumentParser(prog="python -m pyutilz.dev.signature_models", description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("target", help="package.module:Name of the class or function whose signature to mirror")
    parser.add_argument("--name", default=None, help="name of the generated class (default: <Target>Config)")
    parser.add_argument("--exclude", nargs="*", default=[], help="parameters to leave out of the model")
    parser.add_argument("-o", "--out", default=None, help="write to this file instead of stdout")
    parser.add_argument("--check", action="store_true", help="with -o: exit 1 if the file on disk differs from what would be generated")
    args = parser.parse_args(argv)
    if args.check and args.out is None:
        parser.error("--check compares a file on disk, so it needs -o")
    target = _load_target(args.target)
    name = args.name if args.name is not None else f"{getattr(target, '__name__', 'Target')}Config"
    if args.out is None:
        sys.stdout.write(render_model_source(target, name, exclude=args.exclude))
        return 0
    path = Path(args.out)
    current = path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.exists() else ""
    hint = _command(args.target, name, args.exclude, path)
    if args.check:
        noted = re.search(r"Regenerate: `(.*)`\.$", current, re.MULTILINE)  # whoever checks may stand in another folder than who wrote the file
        if current != render_model_source(target, name, exclude=args.exclude, regenerate_hint=noted.group(1) if noted else hint):
            sys.stdout.write(f"{path} is out of date; regenerate it without --check\n")
            return 1
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)  # audit-exempt: uncached_constant_cost_probe -- command line entry, runs once
    replace_content(path, render_model_source(target, name, exclude=args.exclude, regenerate_hint=hint).encode("utf-8"))
    return 0


def _command(target: str, name: str, exclude: Sequence[str], path: Path) -> str:
    """The command that writes the file again, for its docstring. The path is shown from the current folder: an absolute one means nothing elsewhere."""
    with contextlib.suppress(ValueError):
        path = path.resolve().relative_to(Path.cwd().resolve())
    shown = path.name if path.is_absolute() else path.as_posix()
    left_out = f" --exclude {' '.join(exclude)}" if exclude else ""
    return f"python -m pyutilz.dev.signature_models {target} -o {shown} --name {name}{left_out}"


if __name__ == "__main__":
    raise SystemExit(main())
