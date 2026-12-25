"""Behaviour of public helpers that no test named."""

import sys
from types import SimpleNamespace

import pytest

from pyutilz.llm import _reasoning
from pyutilz.llm._retry import _STOP, infinite_retry_kwargs, log_retry


def test_no_reasoning_is_zero_tokens_and_text_is_counted_by_the_tokeniser(monkeypatch):
    from pyutilz.llm import token_counter

    monkeypatch.setattr(token_counter, "count_tokens", lambda text, **kwargs: len(text.split()))
    assert _reasoning.estimate_tokens(None) == 0
    assert _reasoning.estimate_tokens("") == 0
    assert _reasoning.estimate_tokens("three small words") == 3


def test_the_retry_arguments_reraise_the_last_failure_after_the_shared_limit():
    kwargs = infinite_retry_kwargs()
    assert set(kwargs) == {"wait", "stop", "before_sleep", "reraise"}
    assert kwargs["reraise"] is True
    assert kwargs["stop"] is _STOP
    assert kwargs["before_sleep"] is log_retry


def test_a_block_of_imports_says_where_each_name_comes_from(tmp_path):
    from pyutilz.dev.block_extract import import_lines

    module = tmp_path / "mod.py"
    module.write_text("import os\nfrom collections import OrderedDict as Ordered\n\n\ndef own():\n    pass\n", encoding="utf-8")
    assert import_lines(module, "pkg.mod", ["os", "Ordered", "own"]) == [
        "import os",
        "from collections import OrderedDict as Ordered",
        "from pkg.mod import own",
    ]


def test_an_exploded_empty_list_stays_as_a_null_row():
    pl = pytest.importorskip("polars")
    from pyutilz.data.polarslib._common import explode_keeping_empty_as_null

    frame = pl.DataFrame({"a": [[1, 2], []]})
    assert explode_keeping_empty_as_null(frame, "a")["a"].to_list() == [1, 2, None]


def test_frames_of_different_heights_are_joined_side_by_side_with_nulls():
    pl = pytest.importorskip("polars")
    from pyutilz.data.polarslib._common import concat_horizontal_ragged

    joined = concat_horizontal_ragged([pl.DataFrame({"a": [1, 2]}), pl.DataFrame({"b": [3]})])
    assert joined.to_dict(as_series=False) == {"a": [1, 2], "b": [3, None]}


def test_latex_wraps_the_text():
    pytest.importorskip("IPython")
    pytest.importorskip("pandas")
    from pyutilz.data.pandaslib._common import latex

    assert latex("$x^2$").data == "$x^2$"


@pytest.mark.parametrize("current, expected", [(2, 2), (None, 0)])
def test_the_launch_device_is_the_current_one_or_zero(monkeypatch, current, expected):
    from pyutilz.performance import gpu_hw_launch

    monkeypatch.setattr(gpu_hw_launch, "_cupy_device_id", lambda: current)
    assert gpu_hw_launch.launch_device_id() == expected


def test_the_runtime_bindings_of_an_imported_cupy_are_used(monkeypatch):
    from pyutilz.system.gpu_dispatch import cuda_runtime_api

    runtime = object()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    assert cuda_runtime_api() is runtime
