"""What goes to the shared store of tunings, and who has to wait for it."""

import threading

import pytest

from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning import remote as ktr


class _Client:
    """A stand-in for the boto3 client: one object per key, and a failure on demand."""

    def __init__(self):
        self.objects = {}
        self.failure = None

    def get_object(self, Bucket, Key):
        if self.failure is not None:
            error, self.failure = self.failure, None
            raise error
        if Key not in self.objects:
            error = RuntimeError("no such key")
            error.response = {"Error": {"Code": "NoSuchKey"}}
            raise error
        data = self.objects[Key]

        class _Body:
            def read(self):
                return data

        return {"Body": _Body()}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body


def _backend(client):
    backend = ktr.S3Backend(bucket="b")
    backend._client = client
    return backend


def test_a_missing_key_is_none_and_any_other_failure_raises():
    client = _Client()
    backend = _backend(client)
    assert backend.read("fp") is None
    client.failure = TimeoutError("read timed out")
    with pytest.raises(TimeoutError):
        backend.read("fp")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    return ktc.KernelTuningCache()


def test_a_failed_merge_read_leaves_the_kernels_of_other_machines(cache):
    client = _Client()
    cache._remote = _backend(client)
    cache._ensure_loaded()
    cache._remote.write(ktc.hw_fingerprint(), {"schema_version": ktc.SCHEMA_VERSION, "kernels": {"peer": {"regions": [{"backend": "p"}]}}})
    before = dict(client.objects)
    client.failure = TimeoutError("read timed out")
    cache.update("mine", axes=["dtype"], regions=[{"backend": "b"}])
    assert client.objects == before


def test_a_slow_store_does_not_hold_the_cache_lock(cache):
    started, release = threading.Event(), threading.Event()

    class _Slow:
        def read(self, fingerprint):
            return None

        def write(self, fingerprint, payload):
            started.set()
            release.wait(30)
            return True

    cache._ensure_loaded()
    cache._remote = _Slow()
    writer = threading.Thread(target=cache.update, args=("k",), kwargs={"axes": ["dtype"], "regions": [{"backend": "b"}]})
    writer.start()
    try:
        assert started.wait(30)
        assert cache._lock.acquire(timeout=5)
        cache._lock.release()
    finally:
        release.set()
        writer.join(30)
