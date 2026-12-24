"""``pyutilz.dev.signature_models``: strict models generated from a signature, their rendered source, and the drift check."""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
import textwrap
import types
import typing
from typing import Any, Callable, Dict, List, Optional, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from pyutilz.dev.signature_models import _default_source, main, model_from_signature, render_model_source, signature_drift, signature_parameters


class _Selector:
    """A stand-in estimator with an annotated, a defaulted and an unannotated parameter."""

    def __init__(self, n_features: int, alpha: float = 0.5, mode: str = "fast", names: Optional[List[str]] = None, extra_opts: Dict[str, int] = {}, loose=None, **kwargs: Any) -> None:  # noqa: B006
        """Keep the arguments; only the signature matters here."""


def test_the_model_mirrors_names_defaults_and_requiredness():
    """One field per parameter; a parameter without a default is required; *args/**kwargs and self are not fields."""
    model = model_from_signature(_Selector, name="SelectorConfig")
    assert list(model.model_fields) == ["n_features", "alpha", "mode", "names", "extra_opts", "loose"]
    assert model.model_fields["n_features"].is_required()
    cfg = model(n_features=3)
    assert (cfg.alpha, cfg.mode, cfg.names, cfg.extra_opts, cfg.loose) == (0.5, "fast", None, {}, None)


def test_an_unknown_parameter_raises_at_instantiation():
    """The point of the exercise: a typo is an error now, not a swallowed key."""
    model = model_from_signature(_Selector)
    with pytest.raises(ValidationError, match="not_a_param"):
        model(n_features=3, not_a_param=0.1)


def test_a_wrong_type_raises_at_instantiation():
    """Annotations are enforced, so a string where a float belongs fails immediately."""
    model = model_from_signature(_Selector)
    with pytest.raises(ValidationError):
        model(n_features=3, alpha="high")


def test_the_model_is_frozen():
    """A validated config cannot be mutated into an invalid one afterwards."""
    cfg = model_from_signature(_Selector)(n_features=3)
    with pytest.raises(ValidationError):
        cfg.alpha = 0.9


def test_overrides_tighten_a_field_without_touching_the_target():
    """A Literal override rejects other strings; a constrained override rejects an out-of-range number; the default is kept."""
    from typing import Literal

    model = model_from_signature(_Selector, overrides={"mode": Literal["fast", "slow"], "alpha": (float, {"gt": 0, "le": 1})})
    assert model(n_features=1).mode == "fast"
    with pytest.raises(ValidationError):
        model(n_features=1, mode="medium")
    with pytest.raises(ValidationError):
        model(n_features=1, alpha=1.5)


def test_exclude_leaves_a_parameter_out_and_extra_is_then_rejected():
    """An excluded parameter (one the caller must not set) is rejected like any unknown key."""
    model = model_from_signature(_Selector, exclude=["n_features"])
    assert "n_features" not in model.model_fields
    with pytest.raises(ValidationError):
        model(n_features=3)


def test_unannotated_error_mode_refuses_an_unannotated_parameter():
    """Strict callers can insist that every parameter carries an annotation."""
    with pytest.raises(TypeError, match="loose"):
        model_from_signature(_Selector, unannotated="error")


def test_drift_is_empty_when_nothing_changed_and_names_every_difference_when_it_did():
    """A model built from an older signature reports the added parameter, the changed default and the removed one."""

    def old(a: int, b: float = 1.0, gone: str = "x") -> None:
        """Previous signature."""

    def new(a: int, b: float = 2.0, added: bool = False) -> None:
        """Current signature."""

    model = model_from_signature(old)
    assert signature_drift(model, old) == []
    problems = signature_drift(model, new)
    assert any("'added'" in p and "not in" in p for p in problems)
    assert any("'gone'" in p and "no longer" in p for p in problems)
    assert any("'b'" in p and "default" in p for p in problems)


def test_drift_catches_a_parameter_that_became_required_and_a_changed_annotation():
    """Required-ness and annotation changes are drift too; an overridden field is exempt from the annotation check only."""

    def old(a: int = 1, b: int = 2) -> None:
        """Previous signature."""

    def new(a: int, b: str = 2) -> None:  # type: ignore[assignment]
        """Current signature."""

    model = model_from_signature(old)
    problems = signature_drift(model, new)
    assert any("'a'" in p and "required" in p for p in problems)
    assert any("'b'" in p and "annotation" in p for p in problems)
    tightened = model_from_signature(old, overrides={"b": (int, {"ge": 0})})
    assert not any("annotation" in p for p in signature_drift(tightened, new))


def test_rendered_source_imports_and_behaves_like_the_runtime_model(tmp_path, monkeypatch):
    """The committed form: render, import without the target, get the same fields, and see no drift against the target."""
    source = render_model_source(_Selector, "SelectorConfig", overrides={"mode": 'Literal["fast", "slow"]', "alpha": "Field(0.5, gt=0, le=1)"})
    path = tmp_path / "selector_config.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("selector_config_generated", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "selector_config_generated", module)
    spec.loader.exec_module(module)
    model = module.SelectorConfig
    assert list(model.model_fields) == [p.name for p in signature_parameters(_Selector)]
    assert model(n_features=2).mode == "fast"
    with pytest.raises(ValidationError):
        model(n_features=2, mode="medium")
    with pytest.raises(ValidationError):
        model(n_features=2, nope=1)
    assert signature_drift(model, _Selector) == []


def test_cli_writes_and_checks_the_generated_file(tmp_path, capsys):
    """``-o`` writes the module; ``--check`` passes on an identical file and fails once the file is stale."""
    out = tmp_path / "gen.py"
    target = f"{__name__}:_Selector"
    assert main([target, "--name", "SelectorConfig", "-o", str(out)]) == 0
    spec = importlib.util.spec_from_file_location("generated_selector_config", out)
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    assert isinstance(getattr(generated, "SelectorConfig", None), type), "the written file must define SelectorConfig"
    assert main([target, "--name", "SelectorConfig", "-o", str(out), "--check"]) == 0
    out.write_text(out.read_text(encoding="utf-8") + "\n# stale\n", encoding="utf-8")
    assert main([target, "--name", "SelectorConfig", "-o", str(out), "--check"]) == 1
    assert "out of date" in capsys.readouterr().out


class _Color(__import__("enum").Enum):
    """An enum used as an annotation and a default (no source form for the default)."""

    RED = "red"


class _Heavy:
    """A target whose parameters have a non-literal default and an enum annotation."""

    def __init__(self, dtype: type = __import__("numpy").int32, color: _Color = _Color.RED, mode: "typing.Literal['a.b', 'c']" = "c") -> None:
        """Keep the arguments; only the signature matters here."""


def test_a_default_without_a_source_form_is_rendered_as_any_and_left_out_of_the_drift_check(tmp_path, monkeypatch):
    """dtype/enum defaults cannot be written into a module: the field accepts anything, defaults to None and is not reported as drift."""
    path = tmp_path / "heavy_config.py"
    path.write_text(render_model_source(_Heavy, "HeavyConfig"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("heavy_config_generated", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "heavy_config_generated", module)
    spec.loader.exec_module(module)
    assert module.HeavyConfig().dtype is None
    assert module.HeavyConfig(dtype=int).dtype is int
    assert signature_drift(module.HeavyConfig, _Heavy) == []
    with pytest.raises(ValidationError):
        module.HeavyConfig(mode="z")


class _Elsewhere:
    """A class from a module the generated file must not import."""


def _target_with_foreign_annotation(a: _Elsewhere, b: int = 1) -> None:
    """A target with one annotation naming a foreign class."""


def test_allowed_modules_degrades_a_foreign_class_annotation_to_any():
    """With ``allowed_modules`` the generated file never imports the target's package just to spell an annotation."""
    source = render_model_source(_target_with_foreign_annotation, "ForeignConfig", allowed_modules=("collections",))
    assert "a: Any" in source
    assert "import tests.test_dev_signature_models" not in source and "import test_dev_signature_models" not in source
    unrestricted = render_model_source(_target_with_foreign_annotation, "ForeignConfig")
    assert "a: tests.test_dev_signature_models._Elsewhere" in unrestricted and "import tests.test_dev_signature_models" in unrestricted


def test_typing_names_used_only_in_an_override_are_imported():
    """An override that spells ``Union[...]`` needs ``Union`` imported even when no signature annotation used it."""
    source = render_model_source(_Selector, "SelectorConfig", overrides={"alpha": 'Union[float, Literal["auto"]]'})
    assert "Union" in source.split("from pydantic")[0] and "Literal" in source.split("from pydantic")[0]


def _run(source: str, monkeypatch: pytest.MonkeyPatch, name: str = "generated_config") -> types.ModuleType:
    """The generated source as a module."""
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def _with_default(value: Any) -> Callable[..., None]:
    """A function whose parameter ``x`` has this default."""

    def target(x=value) -> None:
        """Only the signature matters."""

    return target


class TestDefaultsInTheSource:
    @pytest.mark.parametrize(
        "value",
        [
            [1, "a"],
            [],
            {"a": {"b": [None]}},
            {1: {2, 3}},
            {"b", "a"},
            set(),
            frozenset({2, 1}),
            frozenset(),
            (1,),
            (),
            ((1, 2.5), "x"),
            b"x",
            -1.5,
            float("inf"),
            2 + 1j,
        ],
        ids=lambda value: type(value).__name__,  # not its text: that of a set differs from process to process
    )
    def test_the_generated_default_is_the_same_value(self, value: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        target = _with_default(value)
        model = _run(render_model_source(target, "Config"), monkeypatch).Config
        assert (type(model().x), model().x) == (type(value), value)
        assert signature_drift(model, target) == []

    def test_nan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        target = _with_default(float("nan"))
        model = _run(render_model_source(target, "Config"), monkeypatch).Config
        assert math.isnan(model().x)
        assert signature_drift(model, target) == []

    @pytest.mark.parametrize(
        "value",
        [{"m": _Color.RED}, [int], ({_Color.RED},), ..., object()],
        ids=["enum_in_a_dict", "class_in_a_list", "enum_deeper", "ellipsis", "object"],
    )
    def test_a_value_without_a_source_form_becomes_none(self, value: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Written as its ``repr`` it would make a module that does not compile."""
        target = _with_default(value)
        model = _run(render_model_source(target, "Config"), monkeypatch).Config
        assert model().x is None and model(x=3).x == 3
        assert signature_drift(model, target) == []

    def test_equal_sets_have_one_text(self) -> None:
        """The order of a set depends on how it was filled and on the hash seed of the process; ``--check`` compares texts."""
        one, two = {0, 8}, {8, 0}
        assert list(one) != list(two), "the two sets do not differ in their order, so nothing is tested"
        assert _default_source(one) == _default_source(two) == "{0, 8}"


class _Outer:
    class Inner:
        """A class inside another one."""


T = TypeVar("T")


class TestAnnotationsInTheSource:
    def test_a_class_inside_a_class_and_a_type_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The first one is found through its module, the second one means nothing outside a generic function."""

        def target(a: _Outer.Inner, b: T, c: None = None) -> None:
            """Only the signature matters."""

        source = render_model_source(target, "Config")
        assert f"    a: {__name__}._Outer.Inner\n    b: Any\n    c: None = None\n" in source
        model = _run(source, monkeypatch).Config
        inner = _Outer.Inner()
        assert model(a=inner, b=1).a is inner
        with pytest.raises(ValidationError):
            model(a=1, b=1)

    def test_the_array_types_of_numpy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        npt = pytest.importorskip("numpy.typing")

        def target(x: npt.ArrayLike, y: Optional[npt.NDArray] = None) -> None:
            """Only the signature matters."""

        target.__annotations__ = {"x": npt.ArrayLike, "y": Optional[npt.NDArray]}
        assert _run(render_model_source(target, "Config"), monkeypatch).Config(x=[1, 2]).y is None

    def test_a_name_for_the_type_checker_only_costs_one_annotation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``a`` accepts anything, and the annotations of the others hold."""
        source = """\
            from __future__ import annotations
            from typing import TYPE_CHECKING, Optional

            if TYPE_CHECKING:
                from decimal import Decimal


            def target(a: Decimal, b: int = 1, c: Optional[Decimal] = None) -> None: ...
            """
        target = _run(textwrap.dedent(source), monkeypatch, "typed_target").target
        for model in (model_from_signature(target), _run(render_model_source(target, "Config"), monkeypatch).Config):
            assert model(a="anything").a == "anything"
            with pytest.raises(ValidationError):
                model(a=1, b="x")
            assert signature_drift(model, target) == []


class TestNamesThatAreNoParameter:
    def fit(self, alpha: float = 0.5, k: int = 1) -> None:
        """The target."""

    @pytest.mark.parametrize("build", [model_from_signature, functools.partial(render_model_source, class_name="Config")], ids=["model", "source"])
    @pytest.mark.parametrize("option", [{"overrides": {"alhpa": "float"}}, {"exclude": ["alhpa"]}], ids=["overrides", "exclude"])  # codespell:ignore alhpa
    def test_a_misspelled_name_is_refused_with_the_right_one(self, build: Callable[..., Any], option: Dict[str, Any]) -> None:
        with pytest.raises(ValueError, match=f"'alhpa' in {next(iter(option))} is not a parameter of the target; the closest one is 'alpha'"):  # codespell:ignore alhpa
            build(self.fit, **option)

    def test_the_drift_check_reports_a_limit_that_a_rename_has_removed(self) -> None:
        model = model_from_signature(self.fit, overrides={"alpha": (float, {"gt": 0})})

        def renamed(alpha_min: float = 0.5, k: int = 1) -> None:
            """The target after the rename."""

        problems = signature_drift(model, renamed, exclude=["gone"])
        assert "the override of 'alpha' limits nothing: it is no longer a parameter" in problems
        assert "the excluded name 'gone' is no longer a parameter" in problems
        assert not any("limits nothing" in problem for problem in signature_drift(model, self.fit))


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        (float("nan"), float("nan"), True),
        (1, True, False),
        (False, 0, False),
        (1, 1.0, True),
        ([1], [True], False),
        ({"a": float("nan")}, {"a": float("nan")}, True),
    ],
)
def test_what_counts_as_a_changed_default(before: Any, after: Any, same: bool) -> None:
    problems = signature_drift(model_from_signature(_with_default(before)), _with_default(after))
    assert [("default" in problem) for problem in problems] == ([] if same else [True])


class _Base(BaseModel):
    note: str = "n"

    def hello(self) -> str:
        """A method for every configuration."""
        return "hello " + self.note


@pytest.mark.parametrize("frozen", [True, False])
def test_a_model_with_a_base_is_as_strict_as_one_without(frozen: bool) -> None:
    def target(alpha: float = 0.5) -> None:
        """Only the signature matters."""

    model = model_from_signature(target, base=_Base, frozen=frozen)
    config = model(note="x")
    assert (config.hello(), config.alpha) == ("hello x", 0.5)  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="zzz"):
        model(zzz=2)
    if frozen:
        with pytest.raises(ValidationError):
            config.alpha = 3.0  # type: ignore[attr-defined]
    else:
        config.alpha = 3.0  # type: ignore[attr-defined]
    assert signature_drift(model, target) == []


class TestTheCommandLine:
    TARGET = f"{__name__}:_Selector"

    def test_a_check_without_a_file_is_an_error(self, capsys: pytest.CaptureFixture) -> None:
        with pytest.raises(SystemExit) as stopped:
            main([self.TARGET, "--check"])
        assert stopped.value.code == 2
        assert "needs -o" in capsys.readouterr().err

    def test_the_file_names_the_whole_command(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Whoever follows the hint gets the same model again; whoever checks may stand in another folder."""
        monkeypatch.chdir(tmp_path)
        args = [self.TARGET, "-o", "configs/gen.py", "--name", "Config", "--exclude", "loose", "names"]
        assert main(args) == 0
        out = tmp_path / "configs" / "gen.py"
        text = out.read_text(encoding="utf-8")
        assert f"`python -m pyutilz.dev.signature_models {' '.join(args)}`" in text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
        assert str(tmp_path) not in text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
        monkeypatch.chdir(tmp_path / "configs")
        assert main([self.TARGET, "-o", "gen.py", "--name", "Config", "--exclude", "loose", "names", "--check"]) == 0
        assert main([self.TARGET, "-o", "gen.py", "--name", "Config", "--exclude", "loose", "--check"]) == 1
        assert out.read_text(encoding="utf-8") == text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
