"""Every option of the listed functions has an effect: it changes the answer, raises or is warned about.

A parameter that is read on another path, or into a value that is then dropped, is invisible to the static rule for unread parameters. The table
is compared with the signature, so a new option cannot be left out. A function is added here when it is touched, if its answer can be compared
without a server.
"""

from __future__ import annotations

import pickle
from typing import Any

import pytest

option_effects = pytest.importorskip("py_ci_shared.option_effects")
Variant = option_effects.Variant
assert_option_effects = option_effects.assert_option_effects


def test_build_upsert_query():
    from pyutilz.database.db.upsert import build_upsert_query

    history = {"history_table_name": "h", "history_fields": ["a"], "timestamp_check_fields": ["checked_at"]}
    base = {"fields_names": ["id", "a", "seen_at"], "table_name": "t"}
    assert_option_effects(
        build_upsert_query,
        base,
        {
            "conflict_fields": ["a"],
            "fields_types": {"a": "int"},
            "skip_fields": ["a"],
            "timestamp_check_fields": ["checked_at"],
            "timestamp_update_fields": Variant(["updated_at"], base={"on_conflict_update_fields": ["a"]}),
            "on_conflict_update_fields": ["a"],
            "on_conflict_update_values": Variant({"a": "1"}, base={"raw_sql": True}),
            "custom_onconflict": Variant("DO NOTHING", base={"raw_sql": True}),
            "returning_fields": ["id"],
            "history_table_name": Variant("h", base={"history_fields": ["a"]}),
            "history_fields": Variant(["a"], base={"history_table_name": "h"}),
            "history_fields_aliases": Variant({"a": "b"}, base=history),
            "hash_fields": Variant(["id"], base=history),
            "default_timestamp": Variant("clock_timestamp()", base={"timestamp_check_fields": ["checked_at"]}),
            "raw_sql": Variant(True, base={"custom_onconflict": "DO NOTHING"}),
        },
    )


def test_load_file(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    from pyutilz.core.pythonlib.filesystem import load_file

    monkeypatch.delenv("PYUTILZ_ALLOW_UNVERIFIED_PICKLE", raising=False)
    path = tmp_path / "x.pckl"
    path.write_bytes(pickle.dumps([1, 2]))  # no sidecar
    # a compression is only understood by the pandas reader
    assert_option_effects(load_file, {"fpath": str(path), "compression": None}, {"allow_unverified": True, "unpickle_to_pd": Variant(False, base={"allow_unverified": True})})


def _target(a: int, b: str = "x", c=None):
    return a, b, c


def test_model_from_signature():
    pytest.importorskip("pydantic")
    from pydantic import BaseModel

    from pyutilz.dev.signature_models import model_from_signature

    class Base(BaseModel):
        extra_field: int = 1

    def shape(model: Any) -> Any:
        fields = {name: (str(field.annotation), repr(field.default)) for name, field in model.model_fields.items()}
        return model.__name__, fields, model.model_config.get("frozen")

    assert_option_effects(
        model_from_signature,
        {"target": _target},
        {"name": "Other", "exclude": ["b"], "overrides": {"a": float}, "base": Base, "frozen": False, "unannotated": "error"},
        answer=shape,
    )


def test_block_size_for(monkeypatch):
    from pyutilz.performance import gpu_hw_launch

    device = {
        "warp": 32,
        "max_threads_per_block": 1024,
        "max_threads_per_sm": 2048,
        "max_blocks_per_sm": 32,
        "regs_per_sm": 65536,
        "shared_per_sm": 102400,
        "shared_per_block": 49152,
        "cc_major": 8,
        "cc_minor": 9,
    }
    monkeypatch.setattr(gpu_hw_launch, "device_props", lambda: device)
    monkeypatch.setattr(gpu_hw_launch, "_kernel_resources", lambda kernel: (40, 0))
    assert_option_effects(
        gpu_hw_launch.block_size_for,
        {"kernel": object()},
        {
            "dyn_smem": 40000,
            "min_active_blocks": 20,
            "max_width": 64,
            "work_items": 40,
            "pow2": Variant(True, base={"preferred": 96}),
            "preferred": 512,
        },
        not_tested={"default": "the answer without device information, tried below"},
    )
    monkeypatch.setattr(gpu_hw_launch, "device_props", lambda: None)
    assert gpu_hw_launch.block_size_for(object(), default=128) == 128
