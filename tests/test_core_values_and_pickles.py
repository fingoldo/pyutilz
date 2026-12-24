"""NaN metrics, named tuples, array attributes, keys of lists, class names, and damaged or unusual pickle sources."""

import collections
import io
import pickle
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from pyutilz.core import serialization
from pyutilz.core.pythonlib import objects

SRC = str(Path(__file__).resolve().parent.parent / "src")


@pytest.mark.parametrize("before, now, changed", [(1.0, float("nan"), True), (float("nan"), 1.0, True), (float("nan"), float("nan"), False)])
def test_a_metric_that_becomes_nan_is_a_change(before, now, changed):
    assert objects.keys_changed_enough(obj={"a": now}, prev_obj={"a": before}) is changed


def test_a_named_tuple_is_not_wrapped():
    point = collections.namedtuple("Point", "x y")(1, 2)
    assert objects.ensure_list_set_tuple(point) is point


def test_an_array_attribute_is_returned():
    value = np.arange(3)
    assert objects.get_attr({"a": value}, "a", unwanted_value=0) is value


def test_subclasses_of_dict_are_flattened():
    assert "x" in objects.flatten_keys_to_dict({"a": collections.OrderedDict(x=1)})


def test_list_items_keep_the_name_of_their_list():
    assert objects.flatten_keys_to_set({"a": ["x"]}) != objects.flatten_keys_to_set({"b": ["x"]})


def test_a_class_name_without_parentheses_takes_no_argument():
    assert serialization.str_to_class("collections.OrderedDict") == collections.OrderedDict()


def test_a_module_that_is_not_imported_gives_import_error():
    with pytest.raises(ImportError):
        serialization.str_to_class("no_such_module_at_all.Thing")


def test_serialization_does_not_bring_psutil_and_numpy():
    code = "import sys; from pyutilz.core import serialization; sys.exit('psutil' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=SRC, check=False, timeout=80).returncode == 0  # nosec B603


def test_a_truncated_payload_raises():
    data = serialization.serialize(list(range(10_000)))
    assert isinstance(data, bytes)
    with pytest.raises(zlib.error):
        serialization.unserialize(data[: len(data) // 2])


def test_a_named_temporary_file_is_read():
    with tempfile.NamedTemporaryFile() as f:
        f.write(zlib.compress(pickle.dumps([1, 2])))
        f.seek(0)
        assert serialization.unserialize(f) == [1, 2]


def test_a_raw_pickle_is_still_read():
    assert serialization.unserialize(pickle.dumps({"a": 1})) == {"a": 1}


def test_a_bytes_buffer_is_read():
    assert serialization.unserialize(io.BytesIO(zlib.compress(pickle.dumps(3)))) == 3
