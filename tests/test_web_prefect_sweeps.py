"""Redirects with credentials, missing packages, unanswered Prefect queries, and sweep outputs."""

import collections
import functools
import types

import numpy as np
import pytest

from pyutilz.dev import benchmarking
from pyutilz.system.scheduling import prefect
from pyutilz.web import web
from pyutilz.web.web import downloads


def _response(status, target=None, method="GET"):
    following = None if target is None else types.SimpleNamespace(url=target, headers={}, method=method, body=None)
    return types.SimpleNamespace(status_code=status, next=following, cookies={})


def test_a_key_is_not_sent_on_to_another_host():
    pytest.importorskip("requests")
    seen = []

    class Sender:
        def get(self, url, **kwargs):
            seen.append((url, kwargs["headers"]))
            return _response(200)

    downloads.follow_redirects(Sender(), _response(302, "https://other.example/x"), "https://api.example/x", {"X-Api-Key": "k", "Accept": "a"}, None, 5)
    assert seen == [("https://other.example/x", {"Accept": "a"})]


@pytest.mark.parametrize("call", [lambda: web.get_url("https://a.example"), lambda: web.download_to_file("https://a.example", "f")])
def test_a_missing_package_is_an_import_error(monkeypatch, call):
    monkeypatch.setattr(web, "requests", None)
    with pytest.raises(ImportError, match=r"pyutilz\[web\]"):
        call()


def test_without_a_client_nothing_is_taken_for_idle(monkeypatch):
    monkeypatch.setattr(prefect, "client", None)
    with pytest.raises(prefect.PrefectUnavailableError):
        prefect.wait_for_absense_of_tasks()


def test_a_failed_query_does_not_open_the_gate(monkeypatch):
    answers = [ConnectionError("down"), [{"id": "f"}], []]

    def ask(**kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(prefect, "get_running_flows", ask)
    monkeypatch.setattr(prefect, "sleep", lambda s: None)
    assert prefect.wait_for_absense_of_tasks() is True
    assert not answers


def test_named_tuples_and_imaginary_parts_survive():
    pair = collections.namedtuple("Pair", "a b")(1, 2)
    assert benchmarking._to_host(pair) == pair == benchmarking._tree_to_host(pair)
    assert not np.array_equal(benchmarking._output_vector(np.array([1j])), benchmarking._output_vector(np.array([-1j])))


def test_a_partial_is_benchmarked_verbosely():
    calls = [functools.partial(int, "1")]
    assert benchmarking.benchmark_algos_by_runtime(calls, verbose=2)[0] == calls


@pytest.mark.parametrize("name", ["get_connection", "get_connection_from_pool"])
def test_a_missing_database_package_is_an_import_error(monkeypatch, name):
    from pyutilz.database import psycopg2_pool

    monkeypatch.setattr(psycopg2_pool, "psycopg2", None)
    with pytest.raises(ImportError, match=r"pyutilz\[database\]"):
        getattr(psycopg2_pool, name)("dbname=x")
