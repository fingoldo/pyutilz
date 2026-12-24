"""Saving and loading objects by name, file names that fit a file system, and the helpers beside them."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from pyutilz.core.pythonlib import (
    HashableDict,
    ObjectsDumper,
    ObjectsLoader,
    ensure_valid_filename,
    get_human_readable_set_size,
    get_partitioned_filepath,
    load_file,
)
from pyutilz.core.safe_pickle import PickleVerificationError


def test_an_array_is_saved_and_an_empty_value_is_not(tmp_path):
    container = {"arr": np.arange(3), "none": None, "empty": [], "zero": np.array(0)}
    assert ObjectsDumper().process_objects(None, container=container, path=str(tmp_path), verbose=False) == 2


def test_what_the_dumper_saved_both_loaders_read(tmp_path):
    ObjectsDumper().process_objects("answer", container={"answer": {"a": 1}}, path=str(tmp_path))
    assert load_file(str(tmp_path / "answer.pckl")) == {"a": 1}
    loaded: dict = {}
    assert ObjectsLoader().process_objects("answer", container=loaded, path=str(tmp_path)) == 1
    assert loaded == {"answer": {"a": 1}}


def test_a_changed_file_is_not_loaded(tmp_path):
    ObjectsDumper().process_objects("answer", container={"answer": [1]}, path=str(tmp_path))
    with open(tmp_path / "answer.pckl", "ab") as handle:
        handle.write(b"x")
    with pytest.raises(PickleVerificationError):
        ObjectsLoader().process_objects("answer", container={}, path=str(tmp_path))


@pytest.mark.parametrize("names", ["", None])
def test_no_names_mean_all_of_them(tmp_path, names):
    assert ObjectsDumper().process_objects(names, container={"a": 1, "b": 2}, path=str(tmp_path)) == 2


def test_a_double_separator_names_nothing(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    assert ObjectsDumper().process_objects("a  b", container={"a": 1, "b": 2}, path=str(tmp_path)) == 2
    assert "Skipped" not in caplog.text


@pytest.mark.parametrize("ending", ["joblib", "bin"])
def test_an_argument_that_cannot_be_used_is_refused(tmp_path, ending):
    path = tmp_path / f"m.{ending}"
    path.write_bytes(b"x")
    with pytest.raises(TypeError, match="mmap_mode"):
        load_file(str(path), allow_unverified=True, mmap_mode="r")


def test_no_folders_give_no_separator():
    assert get_partitioned_filepath("abc", depth=0) == ""


@pytest.mark.parametrize("size, text", [(999, "999"), (999_949, "999.9K"), (999_999, "1.0M"), (999_999_999, "1.0B"), (100_500, "100.5K")])
def test_a_size_that_rounds_up_takes_the_next_unit(size, text):
    assert get_human_readable_set_size(size) == text


@pytest.mark.parametrize("name", ["я" * 255, "a" * 300 + ".csv", "я" * 200 + ".parquet"])
def test_a_long_name_fits_in_bytes_and_keeps_its_extension(name):
    cut = ensure_valid_filename(name)
    assert len(cut.encode("utf-8")) <= 255
    assert cut.endswith(name[name.rfind(".") :] if "." in name else "я")


def test_equal_dicts_hash_alike():
    assert hash(HashableDict({1: "a", 2.5: "b"})) == hash(HashableDict({1.0: "a", 2.5: "b"}))
