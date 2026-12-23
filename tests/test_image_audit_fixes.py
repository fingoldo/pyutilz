"""Regression tests for the 2026-09-02 audit -- pyutilz.core.image findings (real Pillow)."""

from __future__ import annotations

import io
import logging
import threading

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageFile  # import placed after module-level setup on purpose (E402 is not in this repo's rule set, so the directive that used to sit here suppressed nothing)

from pyutilz.core import image as image_module
from pyutilz.core.image import get_image_properties  # import placed after module-level setup on purpose (E402 is not in this repo's rule set, so the directive that used to sit here suppressed nothing)


def _jpeg_bytes(exif: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    if exif is None:
        img.save(buf, format="JPEG")
    else:
        img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_get_image_properties_restores_the_global_truncated_flag(tmp_path):
    """Reading metadata must not permanently reconfigure Pillow for the whole process."""
    path = _write(tmp_path, "plain.jpg", _jpeg_bytes())
    for initial in (False, True):
        ImageFile.LOAD_TRUNCATED_IMAGES = initial
        get_image_properties(path)
        assert ImageFile.LOAD_TRUNCATED_IMAGES is initial
    ImageFile.LOAD_TRUNCATED_IMAGES = False


def test_get_image_properties_restores_the_flag_on_an_unopenable_path(tmp_path):
    path = _write(tmp_path, "broken.jpg", b"not an image")
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    assert get_image_properties(path) == (None, None)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


def test_get_image_properties_allow_truncated_is_opt_in(tmp_path):
    path = _write(tmp_path, "plain.jpg", _jpeg_bytes())
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    get_image_properties(path, allow_truncated=True)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


def test_get_image_properties_survives_a_utf8_decodable_exif_blob(tmp_path):
    """The info["exif"] fallback used to call .copy() on a value already turned into a str."""
    path = _write(tmp_path, "exif.jpg", _jpeg_bytes(exif=b"Exif\x00\x00"))
    image_bytes, props = get_image_properties(path)
    assert image_bytes is not None
    assert props is not None
    assert "exif" not in props.get("info", {})


def test_a_missing_file_leaves_the_switch_of_pillow_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    with pytest.raises(FileNotFoundError):
        get_image_properties(str(tmp_path / "missing.png"), allow_truncated=True)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


class _HeldImage:
    """An opened image whose pixels are ready only when the test says so."""

    size = (1, 1)
    info: dict = {}

    def __init__(self):
        self.reading, self.ready = threading.Event(), threading.Event()
        self.switch_at_the_end = None

    def getexif(self):
        return {}

    def tobytes(self):
        self.reading.set()
        assert self.ready.wait(30), "the test did not let this image go on"
        self.switch_at_the_end = ImageFile.LOAD_TRUNCATED_IMAGES
        return b"\0"


def test_overlapping_calls_put_the_switch_of_pillow_back(monkeypatch):
    """Each call saved the switch for itself, so the second one saved what the first had set, and left it on for the whole process."""
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    first, second = _HeldImage(), _HeldImage()
    threads = [threading.Thread(target=get_image_properties, args=(img,), kwargs={"allow_truncated": True}) for img in (first, second)]
    for img, thread in zip((first, second), threads):
        thread.start()
        assert img.reading.wait(30)
    for img, thread in zip((first, second), threads):
        img.ready.set()
        thread.join(30)
    assert (first.switch_at_the_end, second.switch_at_the_end) == (True, True)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False
    assert image_module._images_being_read == 0


def test_a_strict_call_beside_a_tolerant_one_does_not_make_it_strict(monkeypatch):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    tolerant = _HeldImage()
    thread = threading.Thread(target=get_image_properties, args=(tolerant,), kwargs={"allow_truncated": True})
    thread.start()
    assert tolerant.reading.wait(30)
    get_image_properties(Image.new("RGB", (1, 1)))
    tolerant.ready.set()
    thread.join(30)
    assert tolerant.switch_at_the_end is True
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


def _picture_with_profile(profile: bytes) -> bytes:
    """A JPEG with an EXIF block, a resolution and this colour profile."""
    exif = Image.Exif()
    exif[0x010F] = "Acme"
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(buf, format="JPEG", exif=exif.tobytes(), dpi=(72, 72), icc_profile=profile)
    return buf.getvalue()


def test_an_opened_image_keeps_its_info():
    """The entry "exif" was deleted from the caller's image, and its bytes were turned into text."""
    with Image.open(io.BytesIO(_picture_with_profile(b"profile"))) as img:
        img.info["nested"] = {"raw": b"abc"}
        before = {**img.info, "nested": dict(img.info["nested"])}
        _, props = get_image_properties(img)
        assert img.info == before
    assert props["info"]["nested"] == {"raw": "abc"}
    assert props["exif"]["Make"] == "Acme"


def test_bytes_that_are_no_text_are_logged_with_their_size_only(tmp_path, caplog):
    path = _write(tmp_path, "profile.jpg", _picture_with_profile(b"\xff\xfe" * 1500))
    with caplog.at_level(logging.WARNING, logger="pyutilz.core.image"):
        _, props = get_image_properties(path)
    assert [r.getMessage() for r in caplog.records] == ["Error when decoding byte property icc_profile: 3000 bytes are not UTF-8 text"]
    assert "icc_profile" not in props["info"]
