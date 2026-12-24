"""Everything related to persisting objects into memory or disk."""

# ----------------------------------------------------------------------------------------------------------------------------
# Everything related to persisting objects into memory or disk!
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
logger=logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, List, Optional, Union

import sys
import io
import errno
import pickle, zlib, os  # nosec B403 - pickle.dumps/loads here operate on caller-provided in-process objects/paths for serialize()/unserialize(); untrusted-path loading is additionally gated via the optional verify_sidecar path (see pyutilz.core.safe_pickle)
from pyutilz.core.atomic_write import atomic_write_bytes, replace_content  # noqa: F401 -- atomic_write_bytes: its historic path
from pyutilz.core.safe_pickle import PickleVerificationError


def str_to_class(classname: str) -> Any:
    """Instantiates a class given its fully-qualified dotted name, optionally with an inline constructor argument.

    `classname` may include a trailing `(...)` segment (e.g. "module.sub.ClassName(some_arg)"), whose
    contents (including the parentheses) are passed as the single positional argument to the class's
    constructor. Without that segment the constructor is called with no argument. If `classname` has no module prefix, the class is looked up in this
    module's namespace. The module has to be imported already, or ``ImportError`` is raised: a name never makes code be imported.
    """
    pos1 = classname.find("(")
    init_data: Optional[str] = None
    if pos1 >= 0:
        pos2 = classname.find(")", pos1)
        if pos2 >= 0:
            # Both are indexes OF the bracket characters, so the closing one must be included to
            # honour the documented "including the parentheses" contract -- an end-exclusive
            # slice handed the constructor an unbalanced "(arg".
            init_data = classname[pos1 : pos2 + 1]
            classname = classname[:pos1]
    opts = classname.split(".")
    if len(opts) > 1:
        the_module = ".".join(opts[:-1])
        the_class = opts[-1]
        if the_module not in sys.modules:
            raise ImportError(f"str_to_class: the module {the_module!r} is not imported; import it first")
        factory = getattr(sys.modules[the_module], the_class)
    else:
        factory = getattr(sys.modules[__name__], classname)
    return factory() if init_data is None else factory(init_data)


def serialize(obj: Any, fname: Optional[Union[str, io.IOBase]] = None, compression: Optional[int] = 9) -> Union[bool, bytes, None]:
    """
    If fname is passed, data will be persisted onto disk and success code will be returned; a write that fails leaves an older file as it was.
    Otherwise, serialized representation of the obj in memory will be returned.

    ``fname`` may be a path or ANY writable file object (duck-typed on ``.write``), which includes
    ``tempfile.NamedTemporaryFile`` -- not an ``io.IOBase`` subclass, so it used to be rejected.

    Args:
        obj: The object to pickle.
        fname: Destination path or writable file object. None returns the bytes instead.
        compression: zlib compression level (-1..9), or None to store the raw pickle.

    Returns:
        True after writing to ``fname``; the serialized bytes when ``fname`` is None.

    Raises:
        TypeError: ``fname`` is neither a path nor a writable file object.
        Exception: re-raised after logging when serialization/writing fails -- matching
            ``unserialize``'s contract instead of returning a bare ``None`` a caller would happily
            store.
    """
    if fname is not None and not isinstance(fname, str) and not hasattr(fname, "write"):
        # Dispatched BEFORE the try: raised inside it, this TypeError was swallowed by the blanket
        # handler and reported as a plain None -- the caller believed a file had been written.
        raise TypeError(f"Unsupported fname type for serialize: {type(fname)}")
    if compression is not None:
        # API-misuse guard on the caller's zlib level, raised rather than asserted so ``python -O`` keeps it (as in unserialize()).
        if not isinstance(compression, int):
            raise TypeError(f"compression must be an int, got {type(compression).__name__}")
        if not -1 <= compression <= 9:
            raise ValueError(f"compression must be in -1..9 (zlib's accepted levels), got {compression}")
    try:
        data = pickle.dumps(obj)
        if compression is not None:
            data = zlib.compress(data, compression)
        if fname is not None:
            if isinstance(fname, str):
                # Bug: this passed fname (the FILE path) to ensure_dir_exists, which os.makedirs()'d
                # a DIRECTORY at that exact path whenever it didn't already exist -- the subsequent
                # open(fname, "wb") then failed with PermissionError (can't open a directory for
                # writing). Every existing caller/test happened to pre-create fname via
                # tempfile.mkstemp() first, so os.path.exists(fname) was already True and the buggy
                # makedirs() call never fired. Pass the DIRECTORY (dirname), and only when non-empty
                # (a bare relative filename with no directory component needs no makedirs at all).
                dirname = os.path.dirname(fname)
                if dirname:
                    from pyutilz.system import system  # here: it brings psutil and numpy, which pickling does not need

                    system.ensure_dir_exists(dirname)
                replace_content(fname, data)
                # Written after the payload is closed, so the digest matches the bytes on disk (audit finding X-03):
                # unserialize() verifies this sidecar by default, so a file written here round-trips without opt-outs.
                from pyutilz.core.safe_pickle import write_sidecar

                write_sidecar(fname)
            else:
                fname.write(data)
            return True
        else:
            return data
    except Exception as e:
        logger.exception("serialize failed (fname=%r, type=%s): %s", fname, type(obj).__name__, e)
        raise


# A zlib stream declares nothing about its output size, so `zlib.decompress` sizes the allocation
# from data the caller may not have authored (a cache entry, a message-queue payload, a file from
# elsewhere): a few-KB "zip bomb" expands to gigabytes before pickle.loads is ever reached. Same
# shape of cap as web/cached_client's MAX_RETRY_AFTER_SECONDS on a remote-controlled quantity.
# 4 GiB is deliberately generous -- this module is routinely used on large model/dataframe dumps,
# so the default must bite only on the pathological case; pass `max_output_bytes=None` to opt out.
DEFAULT_MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
_DECOMPRESS_CHUNK_BYTES = 16 * 1024 * 1024


def _decompress_capped(data: bytes, max_output_bytes: Optional[int]) -> bytes:
    """zlib-decompress ``data``, raising ``ValueError`` once the output would exceed ``max_output_bytes``.

    Incremental (``decompressobj().decompress(..., max_length=...)``) rather than one-shot, so the
    ceiling is enforced BEFORE the memory is committed -- checking a size after ``zlib.decompress``
    returned would already have allocated it. ``None`` restores the unbounded one-shot behaviour.
    """
    if max_output_bytes is None:
        return zlib.decompress(data)
    decompressor = zlib.decompressobj()
    chunks: List[bytes] = []
    produced = 0
    pending = data
    while True:
        chunk = decompressor.decompress(pending, _DECOMPRESS_CHUNK_BYTES)
        pending = decompressor.unconsumed_tail
        produced += len(chunk)
        if produced > max_output_bytes:
            raise ValueError(
                f"unserialize: decompressed payload exceeds max_output_bytes={max_output_bytes}; "
                "refusing to continue (pass max_output_bytes=None to accept an unbounded expansion)"
            )
        chunks.append(chunk)
        if not pending and (decompressor.eof or not chunk):
            break
    if not decompressor.eof:
        raise zlib.error("incomplete or truncated stream")
    return b"".join(chunks)


def _resolve_serialized_source(obj: Any, verify_sidecar: bool) -> Any:
    """Turn a file path or file-like object into its raw bytes; anything else is returned unchanged."""
    if isinstance(obj, str):
        if not os.path.isfile(obj):
            # None is a perfectly valid unpickled value, so it cannot double as the
            # error signal: a missing file must be distinguishable from a successful
            # round-trip of None.
            logger.error("File %s not found", obj)
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), obj)
        # Read ONCE and verify those same bytes: verifying the path and then opening it again would let a file replaced in
        # between (os.replace by another process) reach pickle unverified.
        with open(obj, "rb") as f:
            payload = f.read()
        if verify_sidecar:
            from pyutilz.core.safe_pickle import _verify_sidecar

            if not _verify_sidecar(obj, payload=payload):
                raise PickleVerificationError(
                    f"unserialize: refusing to unpickle {obj!r}; sha256 sidecar missing or mismatch. "
                    "Run pyutilz.core.safe_pickle.write_sidecar(path) on a trusted copy, or call "
                    "unserialize(..., verify_sidecar=False) to accept the historical unverified behaviour."
                )
        return payload
    if callable(getattr(obj, "read", None)):  # NamedTemporaryFile is no io.IOBase, and serialize() writes to one
        return obj.read()
    return obj


def _unpickle_payload(obj: bytes, compression: Optional[int], max_output_bytes: Optional[int]) -> Any:
    """Decompress (bounded, falling back to raw bytes when not zlib data) and unpickle ``obj``."""
    data = obj
    if compression is not None:
        try:
            data = _decompress_capped(obj, max_output_bytes)
        except zlib.error as damage:
            # zlib raises "incorrect header check" for uncompressed input, so try the bytes as a raw pickle. When they are none, the data is damaged.
            try:
                value = pickle.loads(obj)  # deserialize-ok: the same bytes as below  # nosec B301
            except Exception:
                raise damage
            logger.warning("Data seems to be not compressed; reading as raw pickle")
            return value
    return pickle.loads(data)  # deserialize-ok: in-memory bytes are the caller's own data; file paths are sidecar-checked unless verify_sidecar=False (the default is True), and file-like input is never checked  # nosec B301 - file paths are verified by default (see unserialize's verify_sidecar)


def unserialize(obj: Union[str, bytes, io.IOBase], compression: Optional[int] = 9, verify_sidecar: bool = True, max_output_bytes: Optional[int] = DEFAULT_MAX_DECOMPRESSED_BYTES) -> Any:
    """
    If fname is passed, data will be read from disk.
    Otherwise, obj will be read from memory directl.
    Unpacked data will be returned.

    ``verify_sidecar`` (default True, audit finding X-03): when ``obj`` is a file path, a matching ``<path>.sha256``
    sidecar (see :mod:`pyutilz.core.safe_pickle`) is required before unpickling. ``serialize(obj, path)`` writes that
    sidecar, so its files round-trip unchanged. A file written before this default, or by another tool, has no sidecar:
    pass ``verify_sidecar=False`` for such a trusted file, after checking it yourself. Unlike
    every other failure mode in this function, a missing/mismatched sidecar is raised to the
    caller as :class:`pyutilz.core.safe_pickle.PickleVerificationError` without being logged here,
    so callers can distinguish "tampered/corrupt" from "file not found" or any other I/O error.
    Write the sidecar for a trusted file with ``pyutilz.core.safe_pickle.write_sidecar(path)``.
    Has no effect when ``obj`` is already bytes/a file-like object (there's no "path" to check a
    sidecar against; that in-memory data was already produced within the same process/caller).

    ``max_output_bytes`` (default :data:`DEFAULT_MAX_DECOMPRESSED_BYTES`) bounds how much data the
    compressed payload may expand to, raising ``ValueError`` instead of letting a zlib bomb allocate
    without limit; pass ``None`` for the historical unbounded behaviour.

    Raises ``FileNotFoundError`` for a missing path, ``TypeError`` for an unsupported input type,
    and propagates any deserialization/I/O error. A ``None`` return therefore means exactly one
    thing: the stored object itself was ``None``.
    """
    if compression is not None:
        # API-misuse guard mirroring serialize()'s compression arg check; zlib accepts levels -1..9.
        if not isinstance(compression, int):
            raise TypeError(f"compression must be an int, got {type(compression).__name__}")
        if not -1 <= compression <= 9:
            raise ValueError(f"compression must be in -1..9 (zlib's accepted levels), got {compression}")
    try:
        obj = _resolve_serialized_source(obj, verify_sidecar)
        if isinstance(obj, bytes):
            return _unpickle_payload(obj, compression, max_output_bytes)
        else:
            raise TypeError(f"unserialize: unexpected input data type {type(obj)}; expected str path, bytes or a file-like object")
    except PickleVerificationError:
        # Deliberately NOT swallowed into the blanket handler below: a tamper/corruption signal
        # from an opted-in sidecar check must stay distinguishable from "file not found" or any
        # other I/O error, so callers can `except PickleVerificationError` specifically.
        raise
    except Exception as e:
        # Genuine deserialization/I/O failures are re-raised rather than folded into a None
        # return, which a caller cannot tell apart from a legitimately-unpickled None.
        logger.exception(e)
        raise
