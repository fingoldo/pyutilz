"""One table of images for every way to send them: as a chat message, as an Anthropic block, as a Gemini part, and as a file for the Claude Code CLI.

An image that an API does not take is left out with a warning, because the API refuses the whole request for it.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

import pytest

from pyutilz.llm._messages import build_anthropic_content, build_chat_messages, build_gemini_parts, images_on_disk

PIXELS = b"\x89PNG\r\n\x1a\n\xfb\xff\xfe not really an image"
CODED = base64.b64encode(PIXELS).decode()
SVG = "<svg xmlns='http://www.w3.org/2000/svg' width='1'/>"
WEB = "https://pictures.example/a.png"


def _chat(images: list[str]) -> list[Any]:
    """What is sent: the address of every image, a ``data:`` URI taken apart."""
    content = build_chat_messages("Describe it.", images=images)[-1]["content"]
    addresses = [] if isinstance(content, str) else [part["image_url"]["url"] for part in content[1:]]
    return [
        (address[5:].partition(";base64,")[0], base64.b64decode(address.partition(",")[2], validate=True)) if address.startswith("data:") else address
        for address in addresses
    ]


def _anthropic(images: list[str]) -> list[Any]:
    content = build_anthropic_content("Describe it.", images)
    sources = [] if isinstance(content, str) else [block["source"] for block in content[1:]]
    return [source["url"] if source["type"] == "url" else (source["media_type"], base64.b64decode(source["data"], validate=True)) for source in sources]


def _gemini(images: list[str]) -> list[Any]:
    pytest.importorskip("google.genai")
    parts = build_gemini_parts("Describe it.", images)
    return [] if isinstance(parts, str) else [(part.inline_data.mime_type, part.inline_data.data) for part in parts[1:]]


def _files(images: list[str]) -> list[Any]:
    with images_on_disk(images) as (_prompt, paths):
        return [(path.suffix, path.read_bytes()) for path in paths]


SENDERS = {"chat": _chat, "anthropic": _anthropic, "gemini": _gemini, "files": _files}

JPEG = {"chat": ("image/jpeg", PIXELS), "anthropic": ("image/jpeg", PIXELS), "gemini": ("image/jpeg", PIXELS), "files": (".jpg", PIXELS)}
PNG = {"chat": ("image/png", PIXELS), "anthropic": ("image/png", PIXELS), "gemini": ("image/png", PIXELS), "files": (".png", PIXELS)}

#: name -> (the image, what each sender makes of it); a sender that is not named leaves it out
IMAGES: dict[str, tuple[str, dict[str, Any]]] = {
    "png": (f"data:image/png;base64,{CODED}", PNG),
    "jpeg": (f"data:image/jpeg;base64,{CODED}", JPEG),
    "the misspelling image/jpg": (f"data:image/jpg;base64,{CODED}", JPEG),
    "capitals": (f"Data:Image/PNG;Base64,{CODED}", PNG),
    "a parameter before base64": (f"data:image/png;name=a.png;base64,{CODED}", PNG),
    "base64 in lines": (f"data:image/png;base64,{CODED[:20]}\r\n{CODED[20:]}\n", PNG),
    "base64 without padding": (f"data:image/png;base64,{CODED.rstrip('=')}", PNG),
    "percent-encoded base64": (f"data:image/png;base64,{CODED.replace('+', '%2B').replace('/', '%2F').replace('=', '%3D')}", PNG),
    "gif": (
        f"data:image/gif;base64,{CODED}",
        {"chat": ("image/gif", PIXELS), "anthropic": ("image/gif", PIXELS), "files": (".gif", PIXELS)},
    ),
    "heic": (f"data:image/heic;base64,{CODED}", {"chat": ("image/heic", PIXELS), "gemini": ("image/heic", PIXELS), "files": (".heic", PIXELS)}),
    "bmp": (f"data:image/bmp;base64,{CODED}", {"chat": ("image/bmp", PIXELS), "files": (".bmp", PIXELS)}),
    "svg written out": (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='1'/%3E",
        {"chat": ("image/svg+xml", SVG.encode()), "files": (".svg", SVG.encode())},
    ),
    "on the web": (WEB, {"chat": WEB, "anthropic": WEB}),
    "text that is called base64": (f"data:image/png;base64,{SVG}", {}),
    "base64 cut short": ("data:image/png;base64,iVBORw0KG", {}),
    "no content": ("data:image/png;base64,", {}),
    "no comma": ("data:image/png;base64", {}),
    "no type": (f"data:;base64,{CODED}", {}),
}


@pytest.mark.parametrize("name", list(IMAGES))
@pytest.mark.parametrize("sender", list(SENDERS))
def test_an_image_is_sent_right_or_left_out(sender: str, name: str, caplog: pytest.LogCaptureFixture) -> None:
    image, expected = IMAGES[name]
    good, good_everywhere = IMAGES["png"]
    with caplog.at_level(logging.WARNING):
        sent = SENDERS[sender]([image, good])
    assert sent == [*([expected[sender]] if sender in expected else []), good_everywhere[sender]]
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == (sender not in expected)
    assert all("1 of 2 image(s) not sent -- " in message for message in warnings)


@pytest.mark.parametrize("sender", ["chat", "anthropic", "gemini"])
def test_without_any_image_left_the_message_is_plain_text(sender: str) -> None:
    broken = [IMAGES["no content"][0]]
    build = {"chat": lambda: build_chat_messages("Hi", images=broken)[-1]["content"], "anthropic": lambda: build_anthropic_content("Hi", broken)}
    if sender == "gemini":
        pytest.importorskip("google.genai")
        build["gemini"] = lambda: build_gemini_parts("Hi", broken)
    assert build[sender]() == "Hi"


def test_a_canonical_uri_is_sent_as_it_is() -> None:
    """The body of a request must not change between two calls, or the cached prefix of the prompt is lost."""
    uri = IMAGES["png"][0]
    assert build_chat_messages("Hi", images=[uri])[-1]["content"][1] == {"type": "image_url", "image_url": {"url": uri}}


def test_the_reason_names_the_type_and_nothing_long(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        build_anthropic_content("Hi", [f"data:image/bmp;base64,{CODED}", "data:image/" + "x" * 500 + "\nfake log line;base64,AAAA"])
    assert "'image/bmp'" in caplog.text
    assert "x" * 50 not in caplog.text and "fake log line" not in caplog.text
