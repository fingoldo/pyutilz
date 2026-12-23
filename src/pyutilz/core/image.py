"""Image metadata utilities: EXIF/info extraction and JSON-safe normalization of Pillow-derived values."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


from contextlib import contextmanager
from os.path import getsize

from sys import getsizeof
import threading

from pyutilz.text.strings import remove_json_defaults

from typing import Any, Iterator, Optional, Tuple

try:
    import PIL.Image  # module-level PIL binding; the handle-closing tests stub and inspect it
except ImportError:  # optional extra 'system': absent in a core-only install
    PIL = None  # type: ignore[assignment]

try:
    from PIL.ExifTags import TAGS  # public re-export of Pillow's EXIF tag table, part of the module surface
except ImportError:  # optional extra 'system': absent in a core-only install
    TAGS = None  # type: ignore[assignment]

_truncated_lock = threading.Lock()
_images_being_read = 0  # calls of get_image_properties that run right now
_truncated_before = False  # Pillow's own setting from before the first of them


@contextmanager
def _truncated_images(allowed: bool) -> Iterator[None]:
    """Set Pillow's switch for truncated images while the block runs, and put it back on every way out.

    Pillow has one switch for the whole process. Blocks that overlap in several threads share it: it is on while one of them allows truncated images,
    and the last one puts back what was there before the first.
    """
    global _images_being_read, _truncated_before
    from PIL import ImageFile

    with _truncated_lock:
        if _images_being_read == 0:
            _truncated_before = ImageFile.LOAD_TRUNCATED_IMAGES
            ImageFile.LOAD_TRUNCATED_IMAGES = allowed
        elif allowed:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
        _images_being_read += 1
    try:
        yield
    finally:
        with _truncated_lock:
            _images_being_read -= 1
            if _images_being_read == 0:
                ImageFile.LOAD_TRUNCATED_IMAGES = _truncated_before


def ensure_bytes_converted(obj: dict) -> dict:
    """Ensure image information (as per Pillow) is converted from bytes to strings."""
    from PIL.TiffImagePlugin import IFDRational

    for field, value in obj.copy().items():
        if isinstance(value, bytes):
            try:
                obj[field] = value.decode("UTF-8")
            except Exception:
                # Only the size: a colour profile has several kilobytes, and an EXIF block may hold the place where the picture was taken.
                logger.warning("Error when decoding byte property %s: %s bytes are not UTF-8 text", field, len(value))  # audit-exempt: unthrottled_hot_loop_log -- per undecodable byte field of one image, bounded by the field count
                del obj[field]
        elif isinstance(value, dict):
            ensure_bytes_converted(value)
        elif isinstance(value, (tuple, IFDRational)):
            obj[field] = str(value)
    return obj


def _decode_exif(exifdata: Any, skip_unknown_exif_tags: bool, orig_img: Any) -> dict:
    """Map exif tag ids to readable names and decode bytes/rational values into a JSON-friendly dict."""
    from PIL.ExifTags import TAGS
    from PIL.TiffImagePlugin import IFDRational

    decoded_exif = {}
    for tag_id, tag_value in exifdata.items():
        if isinstance(tag_value, (tuple, IFDRational)):
            tag_value = str(tag_value)
        # get the tag name, instead of human unreadable tag id
        tag = TAGS.get(tag_id)
        if not tag:
            if not skip_unknown_exif_tags:
                decoded_exif[tag_id] = tag_value
            continue
        exifdata.get(tag_id)
        # decode bytes
        if isinstance(tag_value, bytes):
            try:
                tag_value = tag_value.decode("UTF-8")
            except Exception:
                logger.warning(  # audit-exempt: unthrottled_hot_loop_log -- per undecodable tag of one image, bounded by the tag count
                    "Error when decoding byte property %s: %s bytes are not UTF-8 text in image %s",
                    tag,
                    len(tag_value),
                    orig_img if isinstance(orig_img, str) else "",
                )
                continue
        decoded_exif[tag] = tag_value
    return decoded_exif


def _copy_dicts(info: dict) -> dict:
    """``info`` in dicts of its own, the nested ones too. The other values are shared."""
    return {key: _copy_dicts(value) if isinstance(value, dict) else value for key, value in info.items()}


def _normalize_info(info: dict, decoded_exif: dict) -> dict:
    """Clean Pillow's ``info`` mapping in place, moving its embedded exif into ``decoded_exif`` when that is empty."""
    # Captured BEFORE normalization: ensure_bytes_converted either decodes this value to
    # str or deletes the key, so the fallback below could never see the original mapping.
    raw_exif: Any = info.get("exif")
    ensure_bytes_converted(info)

    remove_json_defaults(info, {"jfif": 257, "jfif_version": "(1, 1)", "jfif_density": "(1, 1)"}, warn_if_not_default=False)

    if "exif" in info:
        if not decoded_exif and hasattr(raw_exif, "copy") and not isinstance(raw_exif, (bytes, str)):
            decoded_exif = raw_exif.copy()
        del info["exif"]
    return decoded_exif


def _build_image_response(width: int, height: int, image_bytes: bytes, filesize: Optional[int], decoded_exif: dict, info: dict) -> dict:
    """Assemble the JSON-serializable metadata dict returned alongside the raw image bytes."""
    res: dict
    if width == 0 and height == 0:
        res = {"height": height, "width": width, "size": 0}
    else:
        res = {"height": height, "width": width, "size": getsizeof(image_bytes)}

    if filesize is not None:
        res["filesize"] = filesize

    if decoded_exif:
        res["exif"] = decoded_exif

    if info:
        res["info"] = info
    return res


def _read_properties(img: Any, skip_unknown_exif_tags: bool, filesize: Optional[int], orig_img: Any) -> Tuple[bytes, dict]:
    """The pixels and the metadata of an opened image, which is not changed."""
    try:
        exifdata = img.getexif()
    except Exception as e:
        logger.exception(e)
        exifdata = {}

    decoded_exif = _decode_exif(exifdata, skip_unknown_exif_tags, orig_img)

    width, height = img.size

    info = _copy_dicts(img.info)
    if info:
        decoded_exif = _normalize_info(info, decoded_exif)

    image_bytes = img.tobytes()
    return image_bytes, _build_image_response(width, height, image_bytes, filesize, decoded_exif, info)


def get_image_properties(
    img: Any,  # path (str) or an already-opened PIL image
    skip_unknown_exif_tags: bool = True,
    filesize: Optional[int] = None,
    allow_truncated: bool = False,
    skip_empty_exif: Optional[bool] = None,
) -> Tuple[Optional[bytes], Optional[dict]]:
    """
    For an image, uising PIL, read dimensions, info, exif data into a JSON-serializable dict.

    ``skip_unknown_exif_tags`` (default True) drops exif entries whose tag id Pillow's ``TAGS``
    table cannot name. It has nothing to do with EMPTY exif -- its former name, ``skip_empty_exif``,
    described behaviour the function never had; turning it off injects raw integer keys and
    undecoded ``bytes`` values into a dict this function promises is JSON-serializable, so
    ``json.dumps`` then raises "keys must be str...". ``skip_empty_exif`` remains accepted as a
    deprecated alias.

    ``filesize`` is honoured when supplied by the caller (only looked up from disk when it was not),
    and a genuine 0 is reported rather than dropped.

    ``allow_truncated`` tolerates a truncated image for the duration of THIS call only. Pillow's
    ``ImageFile.LOAD_TRUNCATED_IMAGES`` is a process-global that changes decoding for every other
    PIL user in the process, so it is restored on exit rather than left flipped on. While such a call
    runs, other threads that decode an image tolerate a truncated one too.

    An image that you pass opened is left as it is, and open. Without Pillow the call raises ``ImportError``.
    """
    if PIL is None:
        raise ImportError('get_image_properties needs Pillow: pip install "pyutilz[system]"', name="PIL")

    if skip_empty_exif is not None:
        logger.warning("get_image_properties: `skip_empty_exif` is a deprecated alias of `skip_unknown_exif_tags`; please rename the argument.")
        skip_unknown_exif_tags = skip_empty_exif

    if not isinstance(img, str):
        with _truncated_images(allow_truncated):
            return _read_properties(img, skip_unknown_exif_tags, filesize, img)

    if filesize is None:
        filesize = getsize(img)
    with _truncated_images(allow_truncated):  # also while the file is opened: the PNG reader looks at the switch there
        try:
            opened = PIL.Image.open(img)  # audit-exempt: resource_handle_safety -- closed in the finally below
        except Exception as e:
            logger.exception(e)
            return None, None
        try:
            return _read_properties(opened, skip_unknown_exif_tags, filesize, img)
        finally:
            opened.close()
