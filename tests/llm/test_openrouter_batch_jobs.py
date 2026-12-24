"""What becomes of a batch job at OpenRouter when something goes wrong: a submit without an answer, a poll that fails, a result that is no good.

The rules of the server that count here are those of its documentation (https://openrouter.ai/docs/guides/features/batch-api, read on 2026-12-24): the listing
names a model by its permanent name, is read in pages, and leaves out both of its time bounds.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from pyutilz.llm import openrouter_batch
from pyutilz.llm.exceptions import LLMProviderError
from pyutilz.llm.openrouter_batch import (
    BatchRequest,
    BatchResult,
    OpenRouterBatchClient,
    OpenRouterBatchError,
    load_job_state,
    parse_result_item,
    parse_results,
)

httpx = pytest.importorskip("httpx")

MODEL = "vendor/model"
#: The name of the same model in the listing.
PERMANENT = "vendor/model-20261007"
REQUESTS = [BatchRequest(custom_id, {"messages": [{"role": "user", "content": custom_id}]}) for custom_id in ("q-1", "q-2")]
BEGIN = 1_790_000_000
MINUTE = 60.0


def _answered(custom_id: str, content: Any = "ok", finish_reason: Any = "stop", choice: dict[str, Any] | None = None, **body: Any) -> dict[str, Any]:
    """The entry of a finished batch for one request."""
    first = {"index": 0, "message": {"content": content}, "finish_reason": finish_reason, **(choice or {})}
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": {"choices": [first], "usage": {"cost": 0.5}, **body}}, "error": None}


def _completed(*custom_ids: str, text: str = "ok", **fields: Any) -> dict[str, Any]:
    """A finished batch with an answer to each of these requests."""
    return {"id": "batch", "status": "completed", "results": [_answered(custom_id, text) for custom_id in custom_ids or ("q-1", "q-2")], **fields}


def _listed(name: str, at: float = 1, count: int = 2, model: Any = PERMANENT, **fields: Any) -> dict[str, Any]:
    """A batch in the listing, created ``at`` seconds after the interrupted submit."""
    counts = {"total": count, "completed": 0, "failed": 0}
    return {"id": name, "status": "validating", "model": model, "created_at": int(BEGIN + at), "request_counts": counts, "results": None, **fields}


class Vendor:
    """OpenRouter as far as batches go, with a clock that only the pauses of the client move.

    ``submits``, ``polls`` and ``looks`` hold what a POST, a GET of a batch and a GET of the listing get: the next one, and the last one again and again. An
    entry is a JSON body, a triple of status, body and headers, or an error that is raised. Without entries a submit is accepted, and the listing shows
    ``batches``, each from the moment on that ``shown_from`` has for it.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = float(BEGIN)
        self.pauses: list[float] = []
        self.asked: list[str] = []
        self.queries: list[dict[str, str]] = []
        self.submits: list[Any] = []
        self.polls: list[Any] = [_completed()]
        self.looks: list[Any] = []
        self.batches: list[dict[str, Any]] = []
        self.shown_from: dict[str, float] = {}
        monkeypatch.setattr("time.time", lambda: self.now)
        monkeypatch.setattr("random.uniform", lambda _low, _high: 1.0)

    def _sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds

    def client(self) -> OpenRouterBatchClient:
        return OpenRouterBatchClient("key", transport=httpx.MockTransport(self), sleep=self._sleep, clock=lambda: self.now)

    def run(self, state: Path, requests: list[BatchRequest] = REQUESTS, **options: Any) -> dict[str, BatchResult]:
        return self.client().run(MODEL, requests, state_path=state, **options)

    def interrupted(self, state: Path, error: Any = None) -> None:
        """A submit that ends with ``error``, by default without an answer."""
        self.submits = [httpx.ReadTimeout("nobody answers") if error is None else error]
        with pytest.raises(OpenRouterBatchError):
            self.run(state)
        self.submits = []
        self.asked.clear()
        self.queries.clear()

    def count(self, request: str) -> int:
        """How many times ``request`` was made, such as ``POST /batches``."""
        return self.asked.count(request)

    def __call__(self, request: Any) -> Any:
        path = request.url.path[len("/api/v1") :]
        self.asked.append(f"{request.method} {path}")
        if request.method == "POST":
            accepted = (202, {"id": f"batch-{self.count('POST /batches')}", "status": "validating"}, {})
            return _reply(_next(self.submits) if self.submits else accepted)
        if path.startswith("/model/"):
            return httpx.Response(200, json={"data": {"id": MODEL, "canonical_slug": PERMANENT}})
        if path == "/batches":
            self.queries.append(dict(request.url.params))
            return _reply(_next(self.looks)) if self.looks else self._page(request.url.params)
        return _reply(_next(self.polls))

    def _page(self, query: Any) -> Any:
        first, last = float(query["created_after"]), float(query["created_before"])
        found = [batch for batch in self.batches if self.now >= self.shown_from.get(batch["id"], 0)]
        found = [batch for batch in found if not isinstance(batch.get("created_at"), int) or first < batch["created_at"] < last]
        begin = [batch["id"] for batch in found].index(query["after"]) + 1 if "after" in query else 0
        page = found[begin : begin + int(query["limit"])]
        more = begin + len(page) < len(found)
        return httpx.Response(200, json={"object": "list", "data": page, "has_more": more, "last_id": page[-1]["id"] if page else None})


def _next(entries: list[Any]) -> Any:
    return entries.pop(0) if len(entries) > 1 else entries[0]


def _reply(entry: Any) -> Any:
    if isinstance(entry, Exception):
        raise entry
    status, body, headers = entry if isinstance(entry, tuple) else (200, entry, {})
    return httpx.Response(status, headers=headers, **({"text": body} if isinstance(body, str) else {"json": body}))


@pytest.fixture
def vendor(monkeypatch: pytest.MonkeyPatch) -> Vendor:
    return Vendor(monkeypatch)


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "job.json"


class TestTheBatchOfASubmitThatGotNoAnswer:
    @pytest.mark.parametrize("listed_as", [MODEL, f"{MODEL}:batch", PERMANENT, f"{PERMANENT}:batch"])
    def test_is_found_by_every_name_of_its_model(self, vendor, state, listed_as):
        """The listing has the permanent name. Compared with the name of the request it never matched, and every rerun paid for the batch again."""
        vendor.interrupted(state)
        vendor.batches = [_listed("somebody-elses", model="vendor/another-20260101"), _listed("mine", model=listed_as)]
        assert vendor.run(state)["q-1"].text == "ok"
        assert (vendor.count("POST /batches"), vendor.count("GET /batches/mine")) == (0, 1)
        assert vendor.count(f"GET /model/{MODEL}") == 1

    def test_is_found_behind_many_newer_ones(self, vendor, state):
        """Only the hundred newest were looked at."""
        vendor.interrupted(state)
        vendor.batches = [*(_listed(f"newer-{number}", at=500, model="vendor/another") for number in range(250)), _listed("mine")]
        vendor.run(state)
        assert (vendor.count("POST /batches"), vendor.count("GET /batches/mine")) == (0, 1)
        assert [query.get("after") for query in vendor.queries] == [None, "newer-99", "newer-199"]

    def test_is_looked_for_in_the_minutes_around_the_submit(self, vendor, state):
        vendor.interrupted(state)
        vendor.batches = [_listed("too-late", at=901), _listed("last-moment", at=900, count=7), _listed("first-moment", at=-120), _listed("too-early", at=-121)]
        vendor.run(state)
        assert vendor.count("GET /batches/first-moment") == 1
        assert vendor.queries[0] == {"limit": "100", "created_after": str(BEGIN - 121), "created_before": str(BEGIN + 901)}

    def test_is_waited_for_while_the_listing_may_lack_it(self, vendor, state, caplog):
        """An accepted batch takes a moment to be listed. A rerun that began at once did not see it and paid twice."""
        vendor.interrupted(state)
        vendor.batches, vendor.shown_from = [_listed("mine")], {"mine": BEGIN + 3 * MINUTE}
        vendor.run(state)
        assert (vendor.count("POST /batches"), vendor.count("GET /batches/mine")) == (0, 1)
        assert vendor.pauses[:3] == [MINUTE] * 3
        assert "the list is read again for up to 900 s before a new submit" in caplog.text

    def test_that_never_shows_up_is_submitted_after_a_quarter_of_an_hour(self, vendor, state):
        vendor.interrupted(state)
        vendor.run(state)
        assert (vendor.count("POST /batches"), sum(vendor.pauses)) == (1, 15 * MINUTE)

    def test_is_not_waited_for_when_its_time_has_passed(self, vendor, state):
        vendor.interrupted(state)
        vendor.now += 3600
        vendor.run(state)
        assert (vendor.count("POST /batches"), vendor.pauses) == (1, [])

    def test_is_found_although_one_look_fails(self, vendor, state):
        vendor.interrupted(state)
        nothing = {"data": [], "has_more": False}
        vendor.looks = [nothing, (503, "away", {}), httpx.ConnectError("no route"), {"data": [_listed("mine")], "has_more": False}]
        vendor.run(state)
        assert (vendor.count("POST /batches"), vendor.count("GET /batches/mine")) == (0, 1)

    @pytest.mark.parametrize("created_at", [None, "soon", {}], ids=repr)
    def test_without_a_readable_time_is_a_case_for_a_person(self, vendor, state, created_at):
        """It was taken for somebody else's, and the requests were submitted again."""
        vendor.interrupted(state)
        vendor.batches = [_listed("mine", created_at=created_at)]
        with pytest.raises(OpenRouterBatchError, match="it may have been created: check the dashboard"):
            vendor.run(state)
        assert vendor.count("POST /batches") == 0

    @pytest.mark.parametrize(
        "page",
        [
            (503, "away", {}),
            httpx.ConnectError("no route"),
            {"data": "nope"},
            {"message": "moved"},
            {"data": [_listed("a", model=None)]},
            {"data": [], "has_more": True},
            (200, "<html>Maintenance</html>", {}),
        ],
        ids=["503", "no connection", "text", "no list", "no model", "no next page", "a page"],
    )
    def test_is_not_sought_in_a_listing_that_cannot_be_read(self, vendor, state, page):
        vendor.interrupted(state)
        vendor.looks = [page]
        with pytest.raises(OpenRouterBatchError, match="the batch list cannot be read"):
            vendor.run(state)
        assert vendor.count("POST /batches") == 0

    def test_is_not_guessed_when_the_marker_has_no_time(self, vendor, state):
        vendor.interrupted(state)
        marker = {name: value for name, value in (load_job_state(state) or {}).items() if name != "submitting_at"}
        state.write_text(json.dumps(marker), encoding="utf-8")
        with pytest.raises(OpenRouterBatchError, match="its marker does not say when"):
            vendor.run(state)
        assert vendor.asked == []


class TestABatchOfAnotherJob:
    """The listing says of which model a batch is and how large, but not which requests it holds."""

    def test_is_given_back_when_its_answers_show_it(self, vendor, state, caplog):
        """The caller got "missing from batch results" for every request, on this run and on every later one."""
        vendor.interrupted(state)
        vendor.now += 3600
        vendor.batches = [_listed("somebody-elses")]
        vendor.polls = [_completed("x-1", "x-2"), _completed(text="mine")]
        found = vendor.run(state)
        assert [found[request.custom_id].text for request in REQUESTS] == ["mine", "mine"]
        assert (vendor.count("GET /batches/somebody-elses"), vendor.count("POST /batches")) == (1, 1)
        assert "batch somebody-elses, adopted for an interrupted submit, answers requests of another job (x-1, ...)" in caplog.text

    def test_does_not_hide_the_own_one(self, vendor, state):
        vendor.interrupted(state)
        vendor.batches, vendor.shown_from = [_listed("mine"), _listed("somebody-elses")], {"mine": BEGIN + 1}
        vendor.polls = [_completed("x-1", "x-2"), _completed(text="mine")]
        vendor.now += 0.5
        client = vendor.client()
        assert client.recover_submit(MODEL, REQUESTS, load_job_state(state) or {}) == "somebody-elses"
        vendor.now += 1
        marker = {**(load_job_state(state) or {}), "foreign_batch_ids": ["somebody-elses"]}
        assert client.recover_submit(MODEL, REQUESTS, marker) == "mine"

    def test_is_not_adopted_a_second_time(self, vendor, state):
        """The marker remembers it: the listing shows it for as long as the own batch is looked for."""
        vendor.interrupted(state)
        vendor.batches = [_listed("somebody-elses")]
        vendor.polls = [_completed("x-1", "x-2")]
        vendor.submits = [(503, "away", {})]
        with pytest.raises(OpenRouterBatchError, match="submit: HTTP 503"):
            vendor.run(state)
        assert vendor.count("GET /batches/somebody-elses") == 1

    def test_is_not_suspected_in_a_batch_that_we_submitted(self, vendor, state):
        """Its id came with the answer to our own submit. An id that is not ours is then an oddity of the server, and no reason to pay again."""
        vendor.polls = [_completed("q-1", "x-9")]
        found = vendor.run(state)
        assert (found["q-1"].text, found["q-2"].ok, vendor.count("POST /batches")) == ("ok", False, 1)


class TestASubmitThatCreatedNothing:
    @pytest.mark.parametrize(
        "error",
        [httpx.ConnectError("refused"), httpx.ConnectTimeout("slow"), httpx.PoolTimeout("busy"), httpx.ProxyError("407"), httpx.UnsupportedProtocol("ftp://")],
        ids=lambda error: type(error).__name__,
    )
    def test_because_it_never_left_leaves_no_marker(self, vendor, state, error):
        """The rerun looked for a batch that cannot exist, and refused to go on without the listing."""
        vendor.interrupted(state, error)
        assert not state.exists()
        vendor.looks = [(503, "away", {})]
        assert vendor.run(state)["q-1"].text == "ok"
        assert vendor.pauses == []

    @pytest.mark.parametrize("status", [302, 400, 401, 402, 403, 404, 413, 422, 429])
    def test_because_it_was_refused_leaves_none_either(self, vendor, state, status):
        vendor.interrupted(state, (status, {"error": {"message": "no"}}, {}))
        assert not state.exists()

    @pytest.mark.parametrize(
        "error",
        [httpx.ReadTimeout("slow"), httpx.WriteError("cut"), httpx.RemoteProtocolError("cut"), (500, "", {}), (502, "", {}), (200, "<html>", {})],
        ids=repr,
    )
    def test_but_may_have_created_a_batch_keeps_it(self, vendor, state, error):
        vendor.interrupted(state, error)
        assert (load_job_state(state) or {})["status"] == "submitting"

    @pytest.mark.skipif(tuple(int(part) for part in httpx.__version__.split(".")[:2]) < (0, 28), reason="httpx before 0.28 writes NaN into its JSON")
    def test_because_its_body_is_no_json_never_had_one(self, vendor, state):
        """The marker of a request that cannot be written made the next run wait for its batch."""
        with pytest.raises(ValueError, match="JSON"):
            vendor.run(state, [BatchRequest("q-1", {"messages": [], "temperature": float("nan")})])
        assert not state.exists() and vendor.asked == []


class TestTheWait:
    @pytest.mark.parametrize(
        "poll",
        [
            (200, "<html>Maintenance</html>", {}),
            (200, "", {}),
            [],
            {"error": {"message": "try later"}},
            {"id": "batch", "status": None},
            (429, "slow down", {}),
            (503, "away", {}),
            (520, "", {}),
            httpx.ReadTimeout("slow"),
            httpx.ConnectError("no route"),
        ],
        ids=["a page", "nothing", "a list", "an error with status 200", "no status", "429", "503", "520", "ReadTimeout", "ConnectError"],
    )
    def test_outlives_a_poll_that_fails(self, vendor, state, poll):
        """The batch goes on at OpenRouter. A maintenance page with status 200 ended the run with a JSONDecodeError."""
        vendor.polls = [poll, poll, _completed()]
        assert vendor.run(state)["q-1"].text == "ok"
        assert vendor.count("GET /batches/batch-1") == 3

    @pytest.mark.parametrize("status", [302, 400, 401, 402, 403, 410])
    def test_ends_at_once_with_what_no_poll_can_change(self, vendor, state, status):
        """With a revoked key it polled 321 times in 26 hours, and then reported a slow batch."""
        vendor.polls = [(status, {"error": {"message": "the reason"}}, {"location": "https://login.example/"})]
        with pytest.raises(OpenRouterBatchError, match="a redirect to https://login" if status == 302 else "the reason") as caught:
            vendor.run(state)
        assert (vendor.count("GET /batches/batch-1"), caught.value.details["status_code"]) == (1, status)
        assert (load_job_state(state) or {})["batch_id"] == "batch-1", "somebody who adds credits can collect the batch"

    @pytest.mark.parametrize(("polls", "asked"), [([404, 404], 2), ([404, 503, 404, 404], 4)], ids=["twice in a row", "with an outage between"])
    def test_gives_a_new_batch_a_second_chance(self, vendor, polls, asked):
        """The server that is asked first may not know it yet."""
        vendor.polls = [(status, "", {}) for status in polls]
        with pytest.raises(OpenRouterBatchError, match="HTTP 404"):
            vendor.client().wait("new")
        assert vendor.count("GET /batches/new") == asked
        vendor.polls = [(404, "", {}), _completed()]
        assert vendor.client().wait("new")["status"] == "completed"

    @pytest.mark.parametrize(("asked_for", "pause"), [("200", 200.0), ("5", 10.0), ("86400", 300.0), ("soon", 10.0)])
    def test_is_as_long_as_the_server_asks_within_the_longest_pause(self, vendor, asked_for, pause):
        vendor.polls = [(503, "away", {"retry-after": asked_for}), _completed()]
        vendor.client().wait("batch", initial_interval_s=10.0, max_interval_s=300.0)
        assert vendor.pauses == [pause]

    def test_that_runs_out_says_what_failed_last(self, vendor):
        """The message named a slow batch, and nothing of the outage."""
        vendor.polls = [(503, {"error": {"message": "all servers are away"}}, {})]
        with pytest.raises(OpenRouterBatchError, match=r"not finished after 100s \(deadline 100s\); the last poll failed: .*503.*all servers are away"):
            vendor.client().wait("batch", deadline_s=100.0)

    def test_warns_once_per_outage(self, vendor, caplog):
        vendor.polls = [(503, "", {}), (503, "", {}), {"id": "batch", "status": "in_progress"}, (503, "", {}), _completed()]
        vendor.client().wait("batch")
        assert [record.levelno for record in caplog.records if "poll of batch" in record.message] == [logging.WARNING, logging.WARNING]


class TestACompletedBatchWithoutResults:
    def test_is_asked_again_until_they_are_there(self, vendor, state):
        """They are written after the status. The first null was read as "the batch has no answer to any request"."""
        vendor.polls = [{"id": "batch", "status": "in_progress"}] * 4 + [_completed(results=None)] * 2 + [_completed()]
        assert vendor.run(state)["q-1"].text == "ok"
        assert vendor.pauses == [10.0, 15.0, 22.5, 33.75, 10.0, 15.0], "the moments between the status and the results are asked about in short pauses"

    def test_is_given_up_after_a_quarter_of_an_hour(self, vendor, state):
        vendor.polls = [_completed(results=None)]
        with pytest.raises(OpenRouterBatchError, match=r"is completed, but has no results .* another run can collect them"):
            vendor.run(state)
        assert 15 * MINUTE <= sum(vendor.pauses) < 25 * MINUTE
        assert (load_job_state(state) or {})["batch_id"] == "batch-1"

    @pytest.mark.parametrize(
        "batch",
        [{"status": "completed"}, _completed(results=None, output={"uri": "s3://mine"}), {"status": "failed", "results": None}],
        ids=["no field", "elsewhere", "failed"],
    )
    def test_that_will_never_have_any_is_not(self, vendor, batch):
        vendor.polls = [batch]
        assert vendor.client().wait("batch") == batch
        assert vendor.pauses == []


class TestAResult:
    @pytest.mark.parametrize("finish_reason", ["stop", "length"])
    @pytest.mark.parametrize("content", [None, "", "  \n", []], ids=repr)
    def test_without_a_text_is_not_ok(self, content, finish_reason):
        """An empty text counted as an answer."""
        result = parse_result_item(_answered("q", content, finish_reason))
        assert (result.ok, result.error) == (False, f"empty content (finish_reason={finish_reason})")

    @pytest.mark.parametrize("finish_reason", ["error", "content_filter", "insufficient_system_resource", "aborted"])
    def test_that_broke_off_is_not_ok_and_keeps_its_text(self, finish_reason):
        result = parse_result_item(_answered("q", "The first ha", finish_reason))
        assert (result.ok, result.text, result.error) == (False, "The first ha", f"the answer broke off (finish_reason={finish_reason})")

    @pytest.mark.parametrize("place", ["choice", "body"])
    def test_with_an_error_beside_it_is_not_ok(self, place):
        error = {"error": {"code": 502, "message": "the upstream has crashed"}}
        item = _answered("q", "The first ha", choice=error) if place == "choice" else _answered("q", "The first ha", **error)
        result = parse_result_item(item)
        assert (result.ok, result.text) == (False, "The first ha")
        assert "the upstream has crashed" in str(result.error)

    def test_that_is_a_refusal_says_so(self):
        result = parse_result_item(_answered("q", choice={"message": {"content": None, "refusal": "I cannot help."}}))
        assert (result.ok, result.error) == (False, "refused: I cannot help.")

    @pytest.mark.parametrize("cost", ["n/a", None, "nan", [], True], ids=repr)
    def test_with_an_unreadable_cost_is_an_answer_all_the_same(self, cost):
        result = parse_result_item(_answered("q", usage={"cost": cost, "prompt_tokens": "many", "completion_tokens": 7}))
        assert (result.ok, result.cost_usd, result.prompt_tokens, result.completion_tokens) == (True, None, 0, 7)

    @pytest.mark.parametrize(
        "item",
        [
            {"response": {"status_code": 200, "body": {"choices": [None]}}},
            {"response": {"status_code": "200 OK", "body": {"choices": "x"}}},
            {"response": {"status_code": 200, "body": {"choices": [{"message": "hello"}]}}},
            {"response": {"status_code": 200, "body": "<html>"}},
            {"response": {"status_code": 200, "body": {"usage": []}}},
            {"response": "x"},
            {"response": None, "error": None},
            {"error": ["refused"]},
        ],
        ids=lambda item: json.dumps(item)[:60],
    )
    def test_that_is_odd_does_not_take_the_others_with_it(self, item):
        """Ten thousand answers that are paid for could not be collected, on this run and on every later one."""
        found = parse_results({"status": "completed", "results": [{"custom_id": "odd", **item}, _answered("good")]}, ["odd", "good"])
        assert (found["good"].ok, found["odd"].ok) == (True, False)
        assert found["odd"].error and found["odd"].raw["custom_id"] == "odd"

    @pytest.mark.parametrize("results", ["nope", [None, "x", _answered("good")]], ids=["text", "entries that are none"])
    def test_that_is_no_object_is_left_out_with_a_warning(self, caplog, results):
        found = parse_results({"id": "batch", "status": "completed", "results": results}, ["q", "good"])
        assert found["q"].error == "missing from batch results (batch status=completed)"
        assert found["good"].ok is isinstance(results, list)
        assert "batch batch: part of its results is no result object and is left out" in caplog.text

    def test_that_cannot_be_read_for_any_other_reason_is_reported(self, monkeypatch, caplog):
        def fails(_message: Any) -> None:
            raise RuntimeError("out of order")

        monkeypatch.setattr(openrouter_batch._reasoning, "from_message", fails)
        result = parse_result_item(_answered("q"))
        assert (result.ok, result.error) == (False, "unreadable result: RuntimeError: out of order")
        assert "the result of request q cannot be read" in caplog.text


def test_the_name_of_one_provider_is_one_name(vendor, state):
    """Written as a plain text it became a list of its letters."""
    sent = openrouter_batch.build_submit_payload(MODEL, REQUESTS, provider_only="DeepInfra")
    assert sent["provider"] == {"only": ["DeepInfra"]}
    assert vendor.run(state, provider_only="DeepInfra")["q-1"].ok


@pytest.mark.parametrize("call", [lambda client: client.get("batch"), lambda client: client.list_batches()], ids=["get", "list_batches"])
def test_a_connection_that_fails_is_an_error_of_the_provider(vendor, call):
    """``except LLMProviderError``, the documented catch-all, let it through."""
    vendor.polls = vendor.looks = [httpx.ConnectError("no route")]
    with pytest.raises(LLMProviderError) as caught:
        call(vendor.client())
    assert isinstance(caught.value, httpx.ConnectError)
