"""Line separators inside JSON, times before 1970, package names, one string for many, partial benchmark failures."""

import datetime
import sys
import types

import pytest

from pyutilz.core.pythonlib import datetimes, packages
from pyutilz.dev import notebook_init, persistence_sweep
from pyutilz.performance.kernel_tuning import benchmark
from pyutilz.web import url_guard


def test_a_line_separator_inside_a_string_does_not_split_a_record(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"note": "a\u2028b"}\n{"note": "c"}\n', encoding="utf-8")
    assert len(persistence_sweep.jsonl_records(path)) == 2


def test_an_explicit_file_passes_the_suffix_filter(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"x")
    assert persistence_sweep.written_files([tmp_path / "data.bin"]) == []


def test_a_time_before_1970_is_rounded_down():
    assert datetimes.datetime_to_unix_ts(datetime.datetime(1969, 12, 31, 23, 59, 58, 500000)) == -2


@pytest.mark.parametrize("package", ["pillow", "numpy>=1.20", "PyYAML"])
def test_an_installed_package_is_not_installed_again(monkeypatch, package):
    calls = []
    monkeypatch.setattr(packages, "_install_each", lambda pkgs: calls.append(pkgs) or [])
    monkeypatch.setattr(packages, "_package_present", lambda name: name in ("PIL", "numpy", "yaml"))
    packages.ensure_installed(package, sep=",")
    assert not calls


def test_one_scheme_given_as_a_string_is_not_split_into_letters():
    with pytest.raises(url_guard.UnsafeURLError):
        url_guard.require_http_url("http://internal/x", allowed_schemes="https")


def test_a_backend_that_fails_on_some_threads_is_excluded():
    calls = []

    def backend():
        calls.append(1)
        if len(calls) > 3:
            raise MemoryError("out of memory")

    assert benchmark.time_backend(backend, lambda: (), n_iters=2, concurrency=4, warmup=False, hw_idle_max_wait=0.0) == float("inf")


def test_main_injects_into_its_caller(monkeypatch):
    for name in ("setup_polars_config", "setup_jupyter_display", "load_jupyter_extensions_minimal"):
        monkeypatch.setattr(notebook_init, name, lambda: None)
    monkeypatch.setattr(notebook_init, "import_common_packages", lambda: {"injected_marker": sys})
    caller = types.ModuleType("caller").__dict__
    caller["main"] = notebook_init.main
    exec("main()", caller)  # nosec B102
    assert caller["injected_marker"] is sys


def test_a_single_provider_name_is_not_taken_letter_by_letter_in_any_knob():
    from pyutilz.llm.openrouter_provider import OpenRouterProvider

    provider = OpenRouterProvider(
        api_key="k",  # pragma: allowlist secret
        provider_order="azure",
        provider_only="azure",
        provider_quantizations="int8",
        models_fallback="vendor/model",
        transforms="middle-out",
    )
    assert provider._provider_field["order"] == ["azure"]
    assert provider._provider_field["only"] == ["azure"]
    assert provider._provider_field["quantizations"] == ["int8"]
    assert list(provider._models_fallback) == ["vendor/model"]
    assert list(provider._transforms) == ["middle-out"]


def test_a_query_given_as_a_sentence_is_split_into_words():
    from pyutilz.text.similarity import SentenceSimilarityIndex

    index = SentenceSimilarityIndex([["replace", "the", "brake", "pads"], ["paint", "the", "fence"]])
    assert index.query("replace the brake pads") == index.query(["replace", "the", "brake", "pads"])


def test_browser_init_keeps_one_cookie_name_whole(monkeypatch):
    from pyutilz.web import browser

    monkeypatch.setattr(browser, "required_cookies", ())
    browser.init(required_cookies="session")
    assert browser.required_cookies == ("session",)
