"""Behaviour of ``pyutilz.database.db.regjobs``: each helper sends its statement through the facade with the job name
and the column it touches (heartbeats stamp ``last_ping_at`` and ``last_result``, finalize stamps ``finished_at`` and
``result``), dict results are wrapped in the jsonb adapter while scalars pass through, and the table name defaults to
``regular_jobs``. The facade's ``safe_execute`` is replaced by a recorder, so no Postgres server is needed."""

from __future__ import annotations

import pytest

import pyutilz.database.db as facade
from pyutilz.database.db import regjobs
from pyutilz.database.db._common import Json


@pytest.fixture
def executed(monkeypatch):
    calls: list[tuple[object, object]] = []

    def record(query, params=None, *args, **kwargs):
        calls.append((query, params))
        return "done"

    monkeypatch.setattr(facade, "safe_execute", record)
    return calls


class TestCreateTable:
    def test_the_default_table_name_is_regular_jobs(self, executed):
        regjobs.regjobs_create_table()
        assert len(executed) == 1
        assert "regular_jobs" in repr(executed[0][0])

    def test_a_custom_table_name_is_used_for_the_table(self, executed):
        regjobs.regjobs_create_table("my_jobs")
        assert "my_jobs" in repr(executed[0][0])


class TestPoll:
    def test_the_job_and_the_claimant_are_passed_as_parameters(self, executed):
        assert regjobs.regjobs_poll("nightly", "node-7") == "done"
        assert executed[0][1] == {"job_name": "nightly", "taken_by": "node-7"}

    def test_the_claim_locks_the_row_and_stamps_the_start(self, executed):
        regjobs.regjobs_poll("nightly", "node-7")
        text = repr(executed[0][0])
        assert "for update skip locked" in text
        assert "taken_by" in text and "started_at" in text

    def test_the_claim_is_the_first_ping(self, executed):
        """Without it the job looked abandoned until its first heartbeat, so the next poll gave it to a second node."""
        regjobs.regjobs_poll("nightly", "node-7")
        text = repr(executed[0][0])
        assert "set taken_by=%(taken_by)s,started_at=now() at time zone 'utc',last_ping_at=now() at time zone 'utc'" in text

    def test_the_timeout_counts_from_the_start_when_the_last_ping_is_older(self, executed):
        """It is the ping of the run before, or there is none."""
        regjobs.regjobs_poll("nightly", "node-7")
        assert "greatest(last_ping_at,started_at)<(now() at time zone 'utc'-ping_timeout_minutes * interval '1 minute')" in repr(executed[0][0])


class TestOwnership:
    @pytest.mark.parametrize("report", [regjobs.regjobs_progress, regjobs.regjobs_finalize])
    def test_a_node_can_report_only_for_a_job_it_still_owns(self, executed, report):
        """A node that lost its claim could finish the run of the node that has taken over."""
        report("nightly", {}, taken_by="node-7")
        query, params = executed[0]
        assert " and taken_by=%(taken_by)s" in repr(query)
        assert params["taken_by"] == "node-7"

    @pytest.mark.parametrize("report", [regjobs.regjobs_progress, regjobs.regjobs_finalize])
    def test_without_a_name_the_owner_is_not_compared(self, executed, report):
        report("nightly", {})
        query, params = executed[0]
        assert "taken_by" not in repr(query)
        assert set(params) == {"job_name", "result"}

    @pytest.mark.parametrize("report", [regjobs.regjobs_progress, regjobs.regjobs_finalize])
    def test_the_caller_learns_whether_the_job_was_updated(self, executed, report):
        report("nightly", {})
        assert "returning name" in repr(executed[0][0])


class TestProgress:
    def test_a_heartbeat_stamps_the_ping_and_stores_the_interim_result(self, executed):
        regjobs.regjobs_progress("nightly", {"done": 3})
        query, params = executed[0]
        assert "last_ping_at" in repr(query)
        assert "last_result" in repr(query)
        assert params["job_name"] == "nightly"
        assert isinstance(params["result"], Json)

    def test_a_scalar_result_is_passed_through_unwrapped(self, executed):
        regjobs.regjobs_progress("nightly", "running")
        assert executed[0][1]["result"] == "running"


class TestFinalize:
    def test_finalize_stamps_the_finish_and_stores_the_final_result(self, executed):
        regjobs.regjobs_finalize("nightly", {"rows": 10})
        query, params = executed[0]
        assert "finished_at" in repr(query)
        assert "result" in repr(query)
        assert isinstance(params["result"], Json)
        assert params["job_name"] == "nightly"

    def test_a_list_result_is_wrapped_as_jsonb_too(self, executed):
        regjobs.regjobs_finalize("nightly", [1, 2])
        assert isinstance(executed[0][1]["result"], Json)

    def test_a_custom_table_is_threaded_through(self, executed):
        regjobs.regjobs_finalize("nightly", {}, table_name="other_jobs")
        assert "other_jobs" in repr(executed[0][0])


class TestDefaultsAndColumns:
    @pytest.mark.parametrize(
        "call",
        [
            lambda: regjobs.regjobs_poll("nightly", "node-7"),
            lambda: regjobs.regjobs_progress("nightly", {}),
            lambda: regjobs.regjobs_finalize("nightly", {}),
        ],
    )
    def test_each_helper_defaults_to_the_regular_jobs_table(self, executed, call):
        call()
        assert "Identifier('regular_jobs')" in repr(executed[0][0])

    def test_finalize_writes_the_result_column_by_its_name(self, executed):
        regjobs.regjobs_finalize("nightly", {})
        assert "Identifier('result')" in repr(executed[0][0])

    def test_the_poll_interval_is_measured_in_minutes_from_the_last_finish(self, executed):
        regjobs.regjobs_poll("nightly", "node-7")
        assert repr(executed[0][0]).count("-interval_minutes * interval") == 3


class TestUpdateShapeContract:
    def test_the_column_arguments_are_keyword_only(self, executed):
        with pytest.raises(TypeError):
            regjobs._regjobs_update("nightly", {}, "regular_jobs", "finished_at", "result")

    def test_the_column_arguments_are_taken_by_keyword(self, executed):
        regjobs._regjobs_update("nightly", {}, "regular_jobs", ts_column="finished_at", result_column="result")
        assert "Identifier('finished_at')" in repr(executed[0][0])
