"""Pictures, documents, audio and video for the decisions client, and the limits that the documentation sets for each provider.

One ``MediaPart`` serves both ways in which a file reaches a model: as an item of ``state``, for judgments, or as an entry of ``assets``, which a question names
by its key and which is the only way for the ``extract_*`` questions.

The limits are those of https://openrouter.ai/docs/guides/community/multimodal-decisions and https://openrouter.ai/docs/guides/community/extractions, read on
2026-12-30. They are checked before a request is sent, where they can be told from the file itself: the length of a clip in seconds is left to the server.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union

MIB = 1024 * 1024
#: What an asset is called on the wire, by media type.
ASSET_FORMATS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "application/pdf": "pdf"}
#: The audio formats that the API names.
AUDIO_FORMATS = frozenset({"wav", "mp3", "mpeg", "m4a", "mp4", "aac", "aiff", "aif", "flac", "ogg", "opus", "webm"})
#: The media types of documents and videos, by the ending of the file name. Pictures are recognised by their first bytes.
_TYPES_BY_ENDING = {
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xls": "application/vnd.ms-excel",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".ppt": "application/vnd.ms-powerpoint",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".ods": "application/vnd.oasis.opendocument.spreadsheet",
    ".odp": "application/vnd.oasis.opendocument.presentation",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
}
#: The parts of the wire that carry media, by their ``type``.
WIRE_KINDS = {"image_url": "image", "file": "file", "input_audio": "audio", "video_url": "video"}

#: Bytes, the path of a file, or the ``https://`` address of one.
MediaSource = Union[bytes, str, "os.PathLike[str]"]


@dataclass(frozen=True)
class MediaPart:
    """A picture, document, audio clip or video, made by ``image_part``, ``file_part``, ``audio_part`` or ``video_part``.

    ``media_type`` is a type such as ``image/png``, for audio the bare format such as ``wav``. Either ``data`` or ``url`` is set.
    """

    kind: str
    media_type: str
    data: Optional[bytes] = field(default=None, repr=False)
    url: str = ""
    detail: Optional[str] = None
    filename: Optional[str] = None

    @property
    def encoded(self) -> str:
        """The file in base64, empty for an address."""
        return "" if self.data is None else base64.b64encode(self.data).decode("ascii")

    def to_payload(self) -> Dict[str, Any]:
        """The part as an item of ``state``."""
        if self.kind == "audio":
            return {"type": "input_audio", "input_audio": {"data": self.url or self.encoded, "format": self.media_type}}
        address = self.url or f"data:{self.media_type};base64,{self.encoded}"
        if self.kind == "file":
            return {"type": "file", "file": {"file_data": address, **({"filename": self.filename} if self.filename else {})}}
        if self.kind == "video":
            return {"type": "video_url", "video_url": {"url": address}}
        return {"type": "image_url", "image_url": {"url": address, **({"detail": self.detail} if self.detail else {})}}

    def to_asset(self) -> Dict[str, Any]:
        """The part as an entry of ``assets``: PNG, JPEG, WebP or PDF, and always the file itself."""
        if self.data is None:
            raise ValueError("an asset needs the file itself, not its address")
        if self.media_type not in ASSET_FORMATS:
            raise ValueError(f"an asset is a PNG, JPEG, WebP or PDF file, not {self.media_type}")
        return {"type": "document" if self.kind == "file" else "image", "format": ASSET_FORMATS[self.media_type], "data_base64": self.encoded}


def _read_source(source: MediaSource) -> Tuple[Optional[bytes], str, str]:
    """``(data, url, name)`` of a source. The name is that of the file, empty for bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif isinstance(source, str) and source.startswith("https://"):
        return None, source, source.split("?", 1)[0].rsplit("/", 1)[-1]
    elif isinstance(source, str) and source.startswith(("http://", "data:")):
        raise ValueError("a media source is bytes, the path of a file or an https:// address")
    else:
        path = Path(source)
        data = path.read_bytes()
        if data:
            return data, "", path.name
    if not data:
        raise ValueError("the media source is empty")
    return data, "", ""


def _picture_type(data: bytes) -> Optional[str]:
    """The media type of a picture by its first bytes; None for anything else."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return None


def picture_size(data: bytes) -> Optional[Tuple[int, int]]:
    """``(width, height)`` in pixels out of the header of a PNG or JPEG file; None for another format or a broken header."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if not data.startswith(b"\xff\xd8"):
        return None
    at = 2
    while at + 9 <= len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # a fill byte
            at += 1
        elif marker == 0x01 or 0xD0 <= marker <= 0xD8:  # a marker without a length
            at += 2
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # a start of frame
            return int.from_bytes(data[at + 7 : at + 9], "big"), int.from_bytes(data[at + 5 : at + 7], "big")
        else:
            at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return None


def image_part(source: MediaSource, *, detail: Optional[str] = None) -> MediaPart:
    """A picture for ``state`` or ``assets``.

    Args:
        source: the bytes, a path, or an ``https://`` address, which only the Gemini and HeyGen models fetch.
        detail: ``auto``, ``low`` or ``high``; most models ignore it.
    """
    if detail not in (None, "auto", "low", "high"):
        raise ValueError(f"detail is 'auto', 'low' or 'high', got {detail!r}")
    data, url, name = _read_source(source)
    media_type = "image/*" if data is None else _picture_type(data)
    if media_type is None:
        raise ValueError(f"not a PNG, JPEG, WebP, GIF or TIFF picture: {name or 'bytes'}")
    return MediaPart("image", media_type, data, url, detail=detail)


def file_part(source: MediaSource, *, media_type: Optional[str] = None, filename: Optional[str] = None) -> MediaPart:
    """A PDF or office document for ``state``, or a PDF for ``assets``.

    Args:
        source: the bytes, a path, or an ``https://`` address.
        media_type: needed for bytes that are no PDF; otherwise the ending of the name tells it.
        filename: sent along; the name of the file by default.
    """
    data, url, name = _read_source(source)
    found = media_type
    if not found:
        found = "application/pdf" if data is not None and data.startswith(b"%PDF") else _TYPES_BY_ENDING.get(Path(name).suffix.lower())
    if found is None:
        raise ValueError(f"media_type is needed for a document of unknown type: {name or 'bytes'}")
    return MediaPart("file", found, data, url, filename=filename or name or None)


def audio_part(source: MediaSource, *, audio_format: Optional[str] = None) -> MediaPart:
    """An audio clip for ``state``.

    Args:
        source: the bytes, a path, or an ``https://`` address, which only the HeyGen models fetch.
        audio_format: such as ``wav`` or ``mp3``; the ending of the name by default.
    """
    data, url, name = _read_source(source)
    found = (audio_format or Path(name).suffix[1:]).lower()
    if found not in AUDIO_FORMATS:
        raise ValueError(f"audio_format must be one of {', '.join(sorted(AUDIO_FORMATS))}, got {found!r}")
    return MediaPart("audio", found, data, url)


def video_part(source: MediaSource, *, media_type: Optional[str] = None) -> MediaPart:
    """A video for ``state``.

    Args:
        source: the bytes, a path, or an ``https://`` address, which only the Gemini and HeyGen models fetch.
        media_type: such as ``video/mp4``; the ending of the name tells it by default.
    """
    data, url, name = _read_source(source)
    found = media_type if media_type else _TYPES_BY_ENDING.get(Path(name).suffix.lower(), "")
    if not found.startswith("video/"):
        raise ValueError(f"media_type of a video is needed, such as 'video/mp4': {name or 'bytes'}")
    return MediaPart("video", found, data, url)


_COMMON_PICTURES = frozenset({"image/png", "image/jpeg", "image/webp"})
_PNG_JPEG = frozenset({"image/png", "image/jpeg"})


@dataclass(frozen=True)
class MediaLimits:
    """What a provider takes. None means that the documentation names no limit.

    ``max_count`` holds the largest number per request by kind, ``max_bytes`` the largest decoded file by kind, and ``max_body`` the size of the
    request, for which the files in base64 are counted. ``picture_types`` is None where every picture is taken. ``nested`` says that pictures may stand deep inside ``state``.
    """

    picture_types: Optional[FrozenSet[str]] = _COMMON_PICTURES
    max_count: Mapping[str, int] = field(default_factory=dict)
    max_bytes: Mapping[str, int] = field(default_factory=dict)
    max_picture_bytes_together: Optional[int] = None
    max_clip_bytes_together: Optional[int] = None
    max_body: Optional[int] = None
    side: Tuple[int, Optional[int]] = (1, None)
    pixels: Tuple[int, Optional[int]] = (1, None)
    max_patches: Optional[int] = None
    fetches: bool = False
    nested: bool = False


_LIQUID = MediaLimits(max_count={"image": 8})
_LIQUID_SIZED = replace(_LIQUID, max_body=4_500_000, max_patches=10_000)
_CLEF = MediaLimits(max_count={"image": 4})
#: The limits by model, and by vendor for the models that are not named. A model of any other vendor has those of ``MediaLimits()``.
MEDIA_LIMITS: Dict[str, MediaLimits] = {
    "typesafe": MediaLimits(_PNG_JPEG, max_bytes={"image": 16 * MIB}, max_body=32 * MIB, side=(256, 1568), pixels=(78_400, 2_458_624), nested=True),
    "microsoft": MediaLimits(_PNG_JPEG, max_count={"image": 8}, side=(280, 1568), nested=True),
    "google": MediaLimits(None, fetches=True),
    "heygen": MediaLimits(
        None,
        max_count={"image": 100, "video": 10, "audio": 10},
        max_bytes={"image": 5 * MIB, "video": 16 * MIB, "audio": 16 * MIB},
        max_body=32 * MIB,
        fetches=True,
    ),
    "cloudflare/clef": _CLEF,
    "cloudflare/clef-flash": _CLEF,
    "cloudflare/clef-omni": MediaLimits(
        max_count={"image": 4, "audio": 4, "video": 2}, max_bytes={"audio": 8 * MIB, "video": 16 * MIB}, max_clip_bytes_together=16 * MIB
    ),
    "cloudflare/clairic": MediaLimits(max_count={"image": 4, "file": 0}, max_bytes={"image": 4 * MIB}, max_picture_bytes_together=8 * MIB, max_body=16 * MIB),
    "liquid": _LIQUID,
    "liquid/d1": _LIQUID_SIZED,
    "liquid/d1-ultra": _LIQUID_SIZED,
    "liquid/d1.2": _LIQUID_SIZED,
    "inception": MediaLimits(max_count={"image": 16}),
    "baseten": MediaLimits(max_count={"image": 16}),
    "morph": MediaLimits(max_count={"image": 16}),
    "subquadratic": MediaLimits(max_count={"image": 16}),
    "makora": MediaLimits(max_count={"image": 8}),
    "openai/gpt-6-luna-decisions": MediaLimits(max_count={"image": 128}),
    "scaledown": MediaLimits(_PNG_JPEG | {"image/tiff"}, max_count={"image": 1, "file": 1}),
    "scaledown/extract": MediaLimits(_PNG_JPEG, max_count={"image": 1, "file": 1}),
}


def media_limits(model: str) -> MediaLimits:
    """The limits for ``model``: its own, those of its vendor, or the general ones. A leading ``~`` and a variant such as ``:free`` make no difference."""
    name = model.lstrip("~").split(":", 1)[0]
    for key in (name, name.split("/", 1)[0]):
        if key in MEDIA_LIMITS:
            return MEDIA_LIMITS[key]
    return MediaLimits()


def _refuse_picture(part: MediaPart, limits: MediaLimits) -> Optional[str]:
    """Why the model does not take this picture; None when nothing speaks against it."""
    if part.data is None:
        return None
    if limits.picture_types is not None and part.media_type not in limits.picture_types:
        return f"a picture of type {part.media_type}; it takes {', '.join(sorted(limits.picture_types))}"
    size = picture_size(part.data)
    if size is None:
        return None
    (shortest, longest), (fewest, most) = limits.side, limits.pixels
    if min(size) < shortest or (longest is not None and max(size) > longest):
        return f"a picture of {size[0]}x{size[1]} pixels; a side has {shortest} to {longest or 'any number of'} pixels"
    if size[0] * size[1] < fewest or (most is not None and size[0] * size[1] > most):
        return f"a picture of {size[0]}x{size[1]} pixels; it takes {fewest} to {most} pixels in all"
    return None


def _refuse_size(parts: Sequence[MediaPart], limits: MediaLimits) -> Optional[str]:
    """Why the parts are too many or too large together; None when they are not."""
    for kind, most in limits.max_count.items():
        found = sum(part.kind == kind for part in parts)
        if found > most:
            return f"{found} parts of kind {kind}; at most {most} fit in a request"
    for part in parts:
        largest = limits.max_bytes.get(part.kind)
        if largest is not None and len(part.data or b"") > largest:
            return f"a part of kind {part.kind} with {len(part.data or b'')} bytes; at most {largest} are allowed"
    together = {
        "pictures": (("image",), limits.max_picture_bytes_together),
        "audio and video": (("audio", "video"), limits.max_clip_bytes_together),
    }
    for name, (kinds, bound) in together.items():
        total = sum(len(part.data or b"") for part in parts if part.kind in kinds)
        if bound is not None and total > bound:
            return f"{name} with {total} bytes together; at most {bound} are allowed"
    body = sum(4 * ((len(part.data or b"") + 2) // 3) for part in parts)
    if limits.max_body is not None and body > limits.max_body:
        return f"files with {body} bytes in base64; a request has at most {limits.max_body}"
    sizes = [size for size in (picture_size(part.data) for part in parts if part.kind == "image" and part.data) if size is not None]
    patches = sum(((width + 31) // 32) * ((height + 31) // 32) for width, height in sizes)
    if limits.max_patches is not None and patches > limits.max_patches:
        return f"pictures with {patches} patches of 32x32 pixels; at most {limits.max_patches} are allowed"
    return None


def check_media(model: str, parts: Sequence[MediaPart]) -> None:
    """Raise ``ValueError`` when ``model`` is documented not to take these files, so that no request is spent on them."""
    limits = media_limits(model)
    why: Optional[str] = None
    if not limits.fetches and any(part.url for part in parts):
        why = "an address; it does not fetch files, send the file itself"
    for part in parts:
        if why is None and part.kind == "image":
            why = _refuse_picture(part, limits)
    if why is None:
        why = _refuse_size(parts, limits)
    if why is not None:
        raise ValueError(f"{model} does not take {why}")


def wire_media(value: Any, found: List[Tuple[MediaPart, int]], depth: int = 0) -> Any:
    """``value`` with every ``MediaPart`` in its wire form. Each is added to ``found`` with its depth: 0 for ``state`` itself, 1 for an item of it."""
    if isinstance(value, MediaPart):
        found.append((value, depth))
        return value.to_payload()
    if isinstance(value, Mapping):
        # A field of an object is never at the top, whatever the depth of the object.
        return {k: wire_media(v, found, max(depth, 1) + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire_media(v, found, depth + 1) for v in value]
    return value


def _is_media(value: Mapping[Any, Any]) -> bool:
    """Whether an object is a media part of the wire: its ``type`` is one of them and names the field with the payload."""
    kind = value.get("type")
    return isinstance(kind, str) and kind in WIRE_KINDS and kind in value


def holds_media(value: Any) -> bool:
    """Whether the wire form of a ``state`` has a media part anywhere, one that the caller wrote by hand included."""
    if isinstance(value, Mapping):
        return _is_media(value) or any(map(holds_media, value.values()))
    return isinstance(value, list) and any(map(holds_media, value))


def strings_in(value: Any) -> Iterator[str]:
    """Every string in a wire form but for the names of fields and what is inside a media part: the places where the key of an asset counts."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        if not _is_media(value):
            for item in value.values():
                yield from strings_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings_in(item)


def wire_assets(assets: Mapping[str, MediaPart], texts: Sequence[str], *, judgments_only: bool, unnamed_ok: bool) -> Dict[str, Any]:
    """The wire form of ``assets``.

    Args:
        assets: the files by the key that a text names them with.
        texts: the strings of the state and the questions; each key has to stand in one of them.
        judgments_only: whether no question extracts a value; judgments read PNG and JPEG only.
        unnamed_ok: whether no text has to name the files, as in a request without a state in which every question extracts a value.
    """
    wire: Dict[str, Any] = {}
    for key, part in assets.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"asset keys must be non-empty strings, got {key!r}")
        if not isinstance(part, MediaPart):
            raise TypeError(f"asset {key!r}: expected a part made by image_part or file_part, got {type(part).__name__}")
        if not unnamed_ok and not any(key in text for text in texts):
            raise ValueError(f"asset {key!r} is named nowhere in the state or the questions")
        try:
            wire[key] = part.to_asset()
        except ValueError as exc:
            raise ValueError(f"asset {key!r}: {exc}") from exc
        if judgments_only and part.media_type not in _PNG_JPEG:
            raise ValueError(f"asset {key!r}: judgments read PNG and JPEG assets only, not {part.media_type}")
    return wire
