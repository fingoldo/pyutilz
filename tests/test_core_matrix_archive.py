"""Sparse shapes and array classes, sidecar reading, and the records of archived calls."""

import asyncio
import hashlib
import pickle

import numpy as np
import pytest

from pyutilz.core import matrix, safe_pickle
from pyutilz.dev import attempt_archive as aa


def test_a_given_shape_keeps_the_empty_rows_and_columns():
    builder = matrix.CsrRowColConstructor()
    builder.add_element(1.0, 0, 0)
    assert builder.build_matrix(np.float64, shape=(4, 4)).shape == (4, 4)
    rows = matrix.CsrIndPtrConstructor()
    rows.add_element(1.0, 0)
    assert rows.build_matrix(np.float64, shape=(1, 4)).shape == (1, 4)


def test_an_index_outside_the_shape_is_refused():
    rows = matrix.CsrIndPtrConstructor()
    rows.add_element(1.0, 7)
    with pytest.raises(ValueError):
        rows.build_matrix(np.float64, shape=(1, 4))


def test_the_array_classes_are_measured():
    sp = pytest.importorskip("scipy.sparse")
    assert matrix.get_sparse_memory_usage(sp.csr_array(np.eye(3))) > 0


def test_an_escaped_sha256sum_line_verifies(tmp_path):
    path = tmp_path / "v.pkl"
    path.write_bytes(pickle.dumps(1))
    (tmp_path / "v.pkl.sha256").write_text("\\" + hashlib.sha256(path.read_bytes()).hexdigest() + "  v.pkl\n", encoding="utf-8")
    assert safe_pickle.safe_load(str(path)) == 1


def test_a_read_error_is_not_a_mismatch(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(safe_pickle, "open", refuse, raising=False)
    with pytest.raises(OSError, match="Too many open files"):
        safe_pickle.safe_load(str(tmp_path / "v.pkl"))


class _Sink:
    def __init__(self):
        self.records = []

    async def record(self, attempt):
        self.records.append(attempt)


class _Store:
    async def put(self, text):
        await asyncio.sleep(0)
        return "digest"


class _Provider:
    closed = False

    async def generate(self, prompt):
        return prompt

    async def generate_stream(self, prompt):
        try:
            yield "a"
            yield "b"
        finally:
            self.closed = True


def test_concurrent_calls_get_their_own_numbers():
    sink = _Sink()
    provider = aa.archive_provider(_Provider(), _Store(), sink)

    async def main():
        await asyncio.gather(*(provider.generate(str(i)) for i in range(3)))

    asyncio.run(main())
    assert sorted(r.attempt_number for r in sink.records) == [1, 2, 3]


def test_a_stream_stopped_early_is_closed_first_and_not_an_error():
    sink = _Sink()
    provider = aa.archive_provider(_Provider(), _Store(), sink)

    async def main():
        stream = provider.generate_stream("p")
        await stream.__anext__()
        await stream.aclose()
        return provider.closed

    assert asyncio.run(main())
    assert [(r.outcome, r.error) for r in sink.records] == [("stopped", None)]


def test_a_lone_surrogate_loses_neither_the_record_nor_the_call(tmp_path):
    sink = aa.JsonlAttemptSink(tmp_path / "log.jsonl")
    provider = aa.archive_provider(_Provider(), aa.DirectoryContentStore(tmp_path / "texts"), sink)
    assert asyncio.run(provider.generate("bad \ud800")) == "bad \ud800"
    assert (sink.written, sink.dropped) == (1, 0)
