"""Files, value questions, boxes, refusals and the model list of the decisions client, against a server that is played by a function."""

from __future__ import annotations

import asyncio
import base64
import struct
from typing import Any

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm.openrouter_decisions import (
    BoxAnswer,
    BoxQuestion,
    ChoiceQuestion,
    EstimateAnswer,
    EstimateQuestion,
    ExtractedAnswer,
    ExtractQuestion,
    ForecastQuestion,
    MultiChoiceQuestion,
    NoulQuestion,
    OpenRouterDecisionsClient,
    OpenRouterDecisionsError,
    audio_part,
    build_payload,
    file_part,
    image_part,
    parse_response,
    video_part,
)

httpx = pytest.importorskip("httpx")

JEV = "typesafe/jev-1.16"
CLAIRIC = "cloudflare/clairic"
SURE = NoulQuestion("Is it?")
NUMBER = ExtractQuestion("number", "the total")


def _png(width: int = 300, height: int = 300) -> bytes:
    """The head of a PNG file of this size; nothing here looks at the pixels."""
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", width, height)


def _jpeg(width: int, height: int) -> bytes:
    """The head of a JPEG file: an APP0 segment, then the start of frame with the size."""
    return b"\xff\xd8\xff\xe0\x00\x04ab\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + b"\x03"


def _answered(question: Any, item: Any) -> Any:
    """The result for one question whose answer on the wire is ``item``."""
    return parse_response({"answers": {"q": item}, "usage": {}}, {"q": question})


def _client(*replies: Any, seen: Any = None) -> OpenRouterDecisionsClient:
    """A client whose server gives the replies one after the other."""
    left = list(replies)

    def answer(request: Any) -> Any:
        if seen is not None:
            seen.append(request)
        status, body = left.pop(0)
        return httpx.Response(status, json=body)

    async def later(request: Any) -> Any:
        return answer(request)

    return OpenRouterDecisionsClient(
        "key", transport=httpx.MockTransport(answer), async_transport=httpx.MockTransport(later), retry_wait=lambda _state: 0.0, max_attempts=2
    )


class TestParts:
    def test_a_picture_goes_as_a_data_address_beside_the_text(self) -> None:
        state = build_payload(JEV, ["Table:", image_part(_png(), detail="high")], {"q": SURE})["state"]
        address = "data:image/png;base64," + base64.b64encode(_png()).decode()
        assert state == ["Table:", {"type": "image_url", "image_url": {"url": address, "detail": "high"}}]

    def test_a_file_is_read_and_its_type_is_told_by_its_content(self, tmp_path: Any) -> None:
        path = tmp_path / "scan.png"
        path.write_bytes(_jpeg(400, 300))
        assert image_part(path).media_type == "image/jpeg"

    def test_document_audio_and_video_have_their_own_shapes(self) -> None:
        pdf, wav, film = file_part(b"%PDF-1.7", filename="a.pdf"), audio_part(b"RIFF", audio_format="wav"), video_part("https://example.org/film.mp4")
        sent = build_payload("google/gemini-decision-2", [pdf, wav, film], {"q": SURE})["state"]
        assert sent[0] == {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0xLjc=", "filename": "a.pdf"}}
        assert sent[1] == {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
        assert sent[2] == {"type": "video_url", "video_url": {"url": "https://example.org/film.mp4"}}

    def test_the_bytes_are_not_in_the_text_form(self) -> None:
        assert "PNG" not in repr(image_part(_png()))

    @pytest.mark.parametrize(
        ("make", "message"),
        [
            (lambda: image_part(b"text"), "not a PNG"),
            (lambda: image_part(b""), "empty"),
            (lambda: image_part("http://example.org/a.png"), "https://"),
            (lambda: image_part(_png(), detail="huge"), "detail"),
            (lambda: file_part(b"abc"), "media_type is needed"),
            (lambda: audio_part(b"abc"), "audio_format"),
            (lambda: video_part(b"abc"), "media_type of a video"),
        ],
    )
    def test_a_source_that_is_no_such_file_is_refused(self, make: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            make()


class TestLimits:
    @pytest.mark.parametrize(
        ("model", "parts", "message"),
        [
            (JEV, [image_part(_png(200, 900))], "200x900"),
            (JEV, [image_part(_jpeg(1600, 900))], "1600x900"),
            (JEV, [image_part(_png(260, 260))], "78400"),
            (JEV, [image_part(b"RIFF\x00\x00\x00\x00WEBP")], "image/webp"),
            (JEV, [image_part("https://example.org/a.png")], "does not fetch"),
            ("microsoft/microsoft-decision-1.1", [image_part(_png())] * 9, "at most 8"),
            ("liquid/d1.3", [image_part(_png())] * 9, "at most 8"),
            ("liquid/d1.2", [image_part(_png(3200, 3300))], "patches"),
            ("cloudflare/clef", [image_part(_png())] * 5, "at most 4"),
            ("heygen/heygen-decision-1", [image_part(_png() + bytes(5 * 1024 * 1024))], "at most 5242880"),
            ("cloudflare/clef-omni", [audio_part(bytes([1]) * (6 * 1024 * 1024), audio_format="wav")] * 3, "together"),
        ],
    )
    def test_what_the_documentation_rules_out_is_refused_before_a_call(self, model: str, parts: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            build_payload(model, parts, {"q": SURE})

    def test_the_limits_themselves_are_allowed(self) -> None:
        assert build_payload(JEV, [image_part(_png(256, 1568)), image_part(_jpeg(1568, 1568))], {"q": SURE})
        assert build_payload("liquid/d1.3", [image_part(_png())] * 8, {"q": SURE})

    def test_an_alias_and_a_variant_have_the_limits_of_the_model(self) -> None:
        with pytest.raises(ValueError, match="at most 8"):
            build_payload("~liquid/d1-latest:free", [image_part(_png())] * 9, {"q": SURE}, allow_moving_alias=True)

    def test_only_some_models_read_a_picture_inside_an_object(self) -> None:
        state = {"door": {"photo": image_part(_png())}}
        assert build_payload(JEV, state, {"q": SURE})["state"]["door"]["photo"]["type"] == "image_url"
        with pytest.raises(ValueError, match="not inside an object"):
            build_payload("liquid/d1.3", state, {"q": SURE})


class TestAssets:
    def test_an_asset_that_a_question_names_is_sent_once(self) -> None:
        payload = build_payload(JEV, "Two photos.", {"q": NoulQuestion("Is photo-1 sharp?")}, assets={"photo-1": image_part(_jpeg(400, 300))})
        assert payload["assets"]["photo-1"]["type"] == "image" and payload["assets"]["photo-1"]["format"] == "jpg"
        assert base64.b64decode(payload["assets"]["photo-1"]["data_base64"]) == _jpeg(400, 300)

    def test_an_asset_that_nobody_names_is_refused(self) -> None:
        with pytest.raises(ValueError, match="named nowhere"):
            build_payload(JEV, {"photo-1": "a name of a field does not count"}, {"q": SURE}, assets={"photo-1": image_part(_png())})

    @pytest.mark.parametrize("state", [None, "", "  "])
    def test_value_questions_read_files_without_a_state(self, state: Any) -> None:
        payload = build_payload(CLAIRIC, state, {"q": NUMBER}, assets={"a": image_part(_png())})
        assert "state" not in payload and list(payload["assets"]) == ["a"]

    def test_a_judgment_needs_a_state_all_the_same(self) -> None:
        with pytest.raises(ValueError, match="state must not be empty"):
            build_payload(JEV, None, {"q": SURE}, assets={"a": image_part(_png())})

    def test_value_questions_do_not_read_pictures_in_the_state(self) -> None:
        with pytest.raises(ValueError, match="as assets"):
            build_payload(CLAIRIC, [image_part(_png())], {"q": NUMBER})

    def test_plain_data_with_a_type_is_no_file(self) -> None:
        assert build_payload(CLAIRIC, {"type": "file", "total": 3}, {"q": NUMBER})["state"] == {"type": "file", "total": 3}

    def test_a_pdf_is_an_asset_for_value_questions_only(self) -> None:
        pdf = {"doc": file_part(b"%PDF-1.7")}
        assert build_payload("scaledown/extract", None, {"q": ExtractQuestion("text")}, assets=pdf)["assets"]["doc"]["type"] == "document"
        with pytest.raises(ValueError, match="PNG and JPEG assets only"):
            build_payload("google/gemini-decision-2", ["doc"], {"q": SURE}, assets=pdf)

    def test_an_address_is_no_asset(self) -> None:
        with pytest.raises(ValueError, match="asset 'a': an asset needs the file itself"):
            build_payload(CLAIRIC, None, {"q": NUMBER}, assets={"a": image_part("https://example.org/a.png")})


class TestQuestions:
    @pytest.mark.parametrize(
        ("question", "wire"),
        [
            (SURE, {"type": "noul", "instructions": "Is it?"}),
            (ChoiceQuestion("Which?", {"a": None, "b": "bee"}), {"type": "choice", "instructions": "Which?", "criteria": {"a": None, "b": "bee"}}),
            (MultiChoiceQuestion("Which?", {"a": "x"}), {"type": "multi_choice", "instructions": "Which?", "criteria": {"a": "x"}}),
            (ExtractQuestion("text"), {"type": "extract_text"}),
            (
                ExtractQuestion("number", "the total", unit="USD", integer=False, decimals=0),
                {"type": "extract_number", "instructions": "the total", "criteria": {"unit": "USD", "integer": False, "decimals": 0}},
            ),
            (ExtractQuestion("date", many=True), {"type": "multi_extract_date"}),
            (EstimateQuestion(0, 120, step=1), {"type": "extract_estimate", "criteria": {"min": 0, "max": 120, "step": 1}}),
            (ForecastQuestion(0, 9, 3, "day"), {"type": "extract_forecast", "criteria": {"min": 0, "max": 9, "horizon": 3, "interval": "day"}}),
        ],
    )
    def test_the_wire_form(self, question: Any, wire: Any) -> None:
        assert build_payload("m", "s", {"q": question})["questions"]["q"] == wire

    @pytest.mark.parametrize(
        ("question", "message"),
        [
            (NoulQuestion("i", "yes"), "noul question needs"),
            (MultiChoiceQuestion("i", {}), "at least one option"),
            (BoxQuestion(" "), "box question needs non-empty"),
            (ExtractQuestion("colour"), "a value is of kind"),
            (ExtractQuestion("time", many=True), "a list is of kind"),
            (ExtractQuestion("text", integer=True), "not for text"),
            (ExtractQuestion("number", decimals=7), "0..6"),
            (ExtractQuestion("duration", unit="fortnights"), "unit of a duration"),
            (ExtractQuestion("text", null_threshold=2), "null_threshold"),
            (EstimateQuestion(5, 5), "below maximum"),
            (EstimateQuestion(0, "2026-01-01"), "two numbers or two ISO dates"),
            (EstimateQuestion(0, 5, step=0), "step is"),
            (EstimateQuestion(0, 5, scale="cubic"), "scale is"),
            (ForecastQuestion(0, 5, 65, "day"), "1..64"),
            (ForecastQuestion(0, 5, 2, "decade"), "interval is"),
        ],
    )
    def test_settings_that_the_api_refuses_cost_no_call(self, question: Any, message: str) -> None:
        with pytest.raises(ValueError, match=f"question 'q': .*{message}"):
            build_payload("m", "s", {"q": question})

    def test_a_box_question_needs_a_picture(self) -> None:
        with pytest.raises(ValueError, match="needs a picture"):
            build_payload(JEV, "s", {"q": BoxQuestion("the dent")})

    def test_the_day_and_the_routing_go_along(self) -> None:
        provider = {"options": {"cloudflare": {"return_state_text": True}}}
        payload = build_payload(CLAIRIC, "s", {"q": NUMBER}, reference_date="2026-12-31", provider=provider)
        assert payload["reference_date"] == "2026-12-31" and payload["provider"] == provider
        with pytest.raises(ValueError, match="isoformat"):
            build_payload(CLAIRIC, "s", {"q": NUMBER}, reference_date="31.12.2026")


class TestAnswers:
    def test_noul_carries_its_confidence(self) -> None:
        assert _answered(SURE, {"type": "noul", "noul": 0.1, "confidence": 0.9}).answers["q"].confidence == 0.9

    def test_a_box_is_in_fractions_and_in_pixels(self) -> None:
        item = {"type": "box", "box": {"top": 0.4, "bottom": 0.6, "left": 0.1, "right": 0.5}, "confidence": 0.94}
        answer = _answered(BoxQuestion("the dent"), item).answers["q"]
        assert isinstance(answer, BoxAnswer) and answer.value == (0.1, 0.4, 0.5, 0.6) and answer.pixels(200, 100) == (20, 40, 100, 60)

    @pytest.mark.parametrize("box", [None, {"top": 0.1}, {"top": 0.6, "bottom": 0.4, "left": 0, "right": 1}, {"top": 0, "bottom": 1.2, "left": 0, "right": 1}])
    def test_a_box_that_is_none_counts_as_missing(self, box: Any) -> None:
        assert _answered(BoxQuestion("the dent"), {"type": "box", "box": box}).missing == ["q"]

    def test_multi_choice_gives_all_that_apply_and_maybe_none(self) -> None:
        question = MultiChoiceQuestion("Which?", {"a": "x", "b": "y"})
        assert _answered(question, {"type": "multi_choice", "choices": ["a", "b"], "probabilities": {"a": 1, "b": 0.9}}).answers["q"].value == ["a", "b"]
        assert _answered(question, {"type": "multi_choice", "choices": []}).answers["q"].value == []
        assert _answered(question, {"type": "multi_choice", "choices": ["c"]}).missing == ["q"]

    def test_a_number_comes_with_its_span_and_probabilities(self) -> None:
        item = {"type": "extract_number", "value": 1080, "span": [83, 88], "p_null": 0.01, "confidence": 0.9, "source": "image"}
        answer = _answered(NUMBER, item).answers["q"]
        assert isinstance(answer, ExtractedAnswer)
        assert (answer.value, answer.span, answer.p_null, answer.confidence, answer.source) == (1080, (83, 88), 0.01, 0.9, "image")

    def test_nothing_found_is_an_answer_with_a_guess(self) -> None:
        result = _answered(NUMBER, {"type": "extract_number", "value": None, "guess": 7, "p_null": 0.8})
        assert result.missing == [] and result.answers["q"].value is None and result.answers["q"].guess == 7

    def test_a_list_has_a_span_for_each_item(self) -> None:
        item = {"type": "multi_extract_text", "value": ["a", "b"], "spans": [[0, 1], None], "confidences": [0.9, None]}
        answer = _answered(ExtractQuestion("text", many=True), item).answers["q"]
        assert (answer.value, answer.spans, answer.confidences) == (["a", "b"], [(0, 1), None], [0.9, None])

    @pytest.mark.parametrize(
        ("question", "item"),
        [
            (NUMBER, {"type": "extract_number"}),
            (NUMBER, {"type": "extract_number", "value": "12"}),
            (NUMBER, {"type": "extract_number", "value": True}),
            (NUMBER, {"type": "extract_text", "value": "12"}),
            (ExtractQuestion("date"), {"type": "extract_date", "value": "yesterday"}),
            (ExtractQuestion("number", many=True), {"type": "multi_extract_number", "value": [1, "2"]}),
            (ExtractQuestion("text", many=True), {"type": "multi_extract_text", "value": "a"}),
        ],
    )
    def test_a_value_of_another_kind_counts_as_missing(self, question: Any, item: Any) -> None:
        assert _answered(question, item).missing == ["q"]

    def test_an_estimate_has_its_distribution(self) -> None:
        item = {"type": "extract_estimate", "value": 54, "mean": 54.2, "median": 56, "p10": 51, "p90": 58, "p_below": 0.01, "p_above": 0.02}
        answer = _answered(EstimateQuestion(0, 120), item).answers["q"]
        assert isinstance(answer, EstimateAnswer)
        assert (answer.mean, answer.median, answer.p10, answer.p90, answer.p_below, answer.p_above) == (54.2, 56.0, 51.0, 58.0, 0.01, 0.02)

    def test_a_forecast_of_dates_keeps_its_steps(self) -> None:
        item = {"type": "extract_forecast", "value": "2026-02-01", "median": "2026-02-02", "steps": [{"value": "2026-02-01"}]}
        answer = _answered(ForecastQuestion("2026-01-01", "2026-12-31", 1, "month"), item).answers["q"]
        assert (answer.median, answer.steps) == ("2026-02-02", [{"value": "2026-02-01"}])

    @pytest.mark.parametrize(
        "question", [SURE, ChoiceQuestion("i", {"a": "", "b": ""}), MultiChoiceQuestion("i", {"a": ""}), BoxQuestion("i"), NUMBER, EstimateQuestion(0, 1)]
    )
    def test_a_refusal_is_told_from_an_answer_that_is_not_there(self, question: Any) -> None:
        result = parse_response({"answers": {"q": {"type": "refusal"}}, "usage": {}}, {"q": question, "gone": SURE})
        assert result.missing == ["q", "gone"] and result.refused == ["q"]

    def test_a_state_that_was_cut_off_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        result = parse_response({"answers": {}, "usage": {}, "truncated": True, "state_text": "abc"}, {"q": NUMBER})
        assert result.truncated is True and result.state_text == "abc" and "only the beginning" in caplog.text


REFUSED = {
    "error": {
        "code": 400,
        "message": "Perplexity does not accept multi_extract_number questions",
        "metadata": {"accepted_question_types": ["noul", "extract_text"]},
    }
}


@pytest.mark.parametrize("way", ["decide", "adecide"])
def test_a_type_that_the_model_cannot_serve_names_those_it_can(way: str) -> None:
    seen: list[Any] = []
    client, questions = _client((400, REFUSED), seen=seen), {"q": ExtractQuestion("number", many=True)}
    with pytest.raises(OpenRouterDecisionsError) as info:
        client.decide("s", questions) if way == "decide" else asyncio.run(client.adecide("s", questions))
    assert info.value.accepted_question_types == ["noul", "extract_text"] and len(seen) == 1


def test_another_error_names_no_types() -> None:
    assert OpenRouterDecisionsError("m", raw={"error": {"message": "x"}}).accepted_question_types == []
    assert OpenRouterDecisionsError("m", raw="page").accepted_question_types == []


def test_a_call_sends_the_files() -> None:
    seen: list[Any] = []
    client = _client((200, {"answers": {"q": {"type": "extract_number", "value": 12}}, "usage": {"cost": 0.5}}), seen=seen)
    result = client.decide(None, {"q": NUMBER}, model=CLAIRIC, assets={"table": image_part(_png())})
    assert result.answers["q"].value == 12 and client.total_cost_usd == 0.5
    assert jsonlib.loads(seen[0].content)["assets"]["table"]["format"] == "png"


def _listed(name: str, endpoints: Any, inputs: Any) -> dict[str, Any]:
    pricing = {"prompt": "0.00000002", "completion": "0"}
    return {"id": name, "name": name, "context_length": 10, "architecture": {"input_modalities": inputs}, "pricing": pricing, "endpoints": endpoints}


@pytest.mark.parametrize("way", ["list_models", "alist_models"])
def test_the_models_of_both_lists_come_once_with_inputs_and_prices(way: str) -> None:
    both, judge = _listed("v/both", ["/api/v1/decisions", "/api/alpha/extractions"], ["text", "image"]), _listed("v/judge", ["/api/v1/decisions"], ["text"])
    reader = _listed("v/reader", ["/api/alpha/extractions"], ["text", "file"])
    seen: list[Any] = []
    client = _client((503, {}), (200, {"data": [both, judge]}), (200, {"data": [both, reader]}), seen=seen)
    models = client.list_models() if way == "list_models" else asyncio.run(client.alist_models())
    assert [(m.id, m.judges, m.extracts) for m in models] == [("v/both", True, True), ("v/judge", True, False), ("v/reader", False, True)]
    assert models[0].input_modalities == ("text", "image") and models[0].input_per_1m == pytest.approx(0.02) and models[0].output_per_1m == 0
    assert [dict(r.url.params) for r in seen[1:]] == [{"output_modalities": "decisions"}, {"endpoints": "/api/alpha/extractions"}]


def test_the_list_can_be_narrowed() -> None:
    entries = [_listed("v/a", ["/api/v1/decisions"], ["text", "image"]), _listed("v/b", ["/api/alpha/extractions"], ["text"])]
    replies = [(200, {"data": entries})] * 2
    assert [m.id for m in _client(*replies).list_models(reads="image")] == ["v/a"]
    assert [m.id for m in _client(*replies).list_models(extracts=True)] == ["v/b"]
    assert [m.id for m in _client(*replies).list_models(judges=False)] == ["v/b"]
