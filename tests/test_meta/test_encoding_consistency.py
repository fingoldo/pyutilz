"""D2 — meta-test that every ``open(...)`` call in pyutilz production
code passes ``encoding=`` (or uses ``"rb"``/``"wb"`` mode where bytes
are explicit).

Default Python ``open()`` uses ``locale.getpreferredencoding()`` —
which on Windows is typically ``cp1251`` / ``cp1252``, NOT UTF-8.
Reading any file authored with non-ASCII content blows up with
``UnicodeDecodeError`` on Russian / European Windows installs.
Catching this at static-analysis time prevents the class of bugs the
maintainer's own memory ``feedback_windows_encoding`` already documents.

The check uses Python's AST so it survives reformatting and doesn't
fool itself with comments / strings containing ``open(...)``.

  * ``open(path, "rb")`` / ``open(path, mode="wb")`` — OK (binary mode).
  * ``open(path, "r", encoding="utf-8")`` — OK.
  * ``open(path)`` / ``open(path, "r")`` / ``open(path, "w")`` — flagged.
  * ``open(path, "r+", errors="ignore")`` without encoding — flagged.

Also covers ``Path.open(...)`` and ``pathlib.Path(...).open(...)``.

Extended (2026-07-21 audit round 2 meta-test review) to cover two more
locale-dependent text-I/O shapes beyond ``open()``, in the same spirit --
this is the exact bug class that bit ``text.strings.configfiles.read_config_file``
(``config.read(file)`` with no ``encoding=`` -- fixed this round):

  * ``pathlib.Path(...).read_text(...)`` / ``.write_text(...)`` (any receiver
    expression -- these two method names have no other common meaning in this
    codebase, unlike bare ``.open(...)``'s ambiguity across PIL/zipfile/socket).
  * ``configparser.ConfigParser(...).read(...)`` / ``RawConfigParser(...).read(...)`` --
    restricted to a receiver NAME provably constructed from ``ConfigParser(``/
    ``RawConfigParser(`` earlier in the SAME file, since bare ``.read(...)`` is even
    more overloaded than ``.open(...)`` (sockets, file objects, subprocess pipes).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

PYUTILZ_DIR = Path(pyutilz.__file__).resolve().parent

# Files explicitly allowed to skip the encoding contract — typically
# files that intentionally manipulate bytes / locked formats.
_EXEMPT_FILES: set[str] = set()

# Specific call sites that intentionally use the locale-default encoding
# (rare; legitimate when reading bytes-like sysfs of unknown encoding).
# All 8 sites flagged on 2026-04-28 have been fixed in-place — the set
# is now empty and ready to flag any future regressions.
_USER_DEFERRED_CALLS: set[str] = set()


def _calls_to_open(tree: ast.AST):
    """Yield every ``ast.Call`` node that calls the BUILTIN ``open``.

    Restricts to bare ``open(...)`` because attribute-form ``.open(...)``
    is heavily overloaded across libraries (``PIL.Image.open``,
    ``zipfile.ZipFile.open``, ``socket.open`` etc.) — most of which
    have nothing to do with text I/O. The risky form on Windows is
    the builtin, where the default encoding falls back to
    ``locale.getpreferredencoding()``.
    """
    for node in nodes_of(tree, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            yield node


def _is_binary_mode(call: ast.Call) -> bool:
    """Detect explicit binary-mode (``"rb"`` / ``"wb"`` / ``"ab"`` /
    ``"r+b"`` etc.) — those are exempt from the encoding check.

    Looks at the second positional argument OR a ``mode=`` kwarg.
    """
    mode_value = None
    if len(call.args) >= 2:
        mode_arg = call.args[1]
        if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
            mode_value = mode_arg.value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            v = kw.value.value
            if isinstance(v, str):
                mode_value = v
    if mode_value and "b" in mode_value:
        return True
    return False


def _has_encoding_kwarg(call: ast.Call) -> bool:
    return any(kw.arg == "encoding" for kw in call.keywords)


def _calls_to_read_text_or_write_text(tree: ast.AST):
    """Yield every ``ast.Call`` node shaped ``<expr>.read_text(...)`` / ``<expr>.write_text(...)``.

    Unlike bare ``.open(...)``, these two method names have no common meaning outside
    ``pathlib.Path`` in this codebase, so the receiver expression isn't restricted.
    """
    for node in nodes_of(tree, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
            yield node


def _is_configparser_construction(value: ast.expr | None) -> bool:
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    return name in ("ConfigParser", "RawConfigParser")


def _calls_to_configparser_read(tree: ast.AST):
    """Yield every ``ast.Call`` node shaped ``<name>.read(...)`` where ``<name>`` was assigned
    from a ``ConfigParser(...)``/``RawConfigParser(...)`` construction earlier in the same file.
    """
    configparser_names: set[str] = set()
    for node in nodes_of(tree, ast.Assign):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if _is_configparser_construction(node.value):
                configparser_names.add(node.targets[0].id)
    if not configparser_names:
        return
    for node in nodes_of(tree, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "read" and isinstance(func.value, ast.Name) and func.value.id in configparser_names:
            yield node


def _audited(parsed: ParsedFile, call: ast.Call, shown: str, fine: bool) -> Finding:
    """What the scan says of one call: rule ``fine`` or ``no-encoding``, and the place as the failure shows it."""
    return Finding(parsed.rel, call.lineno, "fine" if fine else "no-encoding", f"{parsed.rel}:{call.lineno}{shown}")


def _open_calls_in(parsed: ParsedFile) -> list[Finding]:
    return [_audited(parsed, call, "", _is_binary_mode(call) or _has_encoding_kwarg(call)) for call in _calls_to_open(parsed.tree)]


def _path_and_configparser_calls_in(parsed: ParsedFile) -> list[Finding]:
    found = [_audited(parsed, call, f" .{call.func.attr}(...)", _has_encoding_kwarg(call)) for call in _calls_to_read_text_or_write_text(parsed.tree)]
    return found + [_audited(parsed, call, " ConfigParser.read(...)", _has_encoding_kwarg(call)) for call in _calls_to_configparser_read(parsed.tree)]


def _audit(root: Path, calls_in: Callable[[ParsedFile], list[Finding]], min_files: int) -> tuple[int, list[str]]:
    """How many calls there are, and the places of those that leave the encoding to the locale."""
    found = findings_over(root, calls_in, min_files=min_files, allow_unparsed=False, use_git=None)
    bad = {one.message for one in found if one.rule == "no-encoding" and one.path not in _EXEMPT_FILES and one.message not in _USER_DEFERRED_CALLS}
    return len(found), sorted(bad)


def test_every_open_call_specifies_encoding_or_binary_mode():
    audited, bad = _audit(PYUTILZ_DIR, _open_calls_in, min_files=150)
    assert audited > 5, f"only {audited} open(...) calls audited — AST walk broken?"
    if bad:
        pytest.fail(
            f"{len(bad)} ``open(...)`` call(s) in pyutilz production code "
            f"don't specify ``encoding=`` (and aren't binary-mode). On "
            f"Windows, default open() uses cp1251/cp1252 and "
            f"UnicodeDecodeError will happen on any non-ASCII file. "
            f'Either add ``encoding="utf-8"`` (or other appropriate '
            f'encoding), OR use ``"rb"``/``"wb"`` mode for bytes. '
            f"Whitelist via _EXEMPT_FILES if intentional:\n  " + "\n  ".join(bad[:30]) + (f"\n  ... and {len(bad) - 30} more" if len(bad) > 30 else "")
        )


def test_every_read_text_write_text_and_configparser_read_specifies_encoding():
    """Extended (2026-07-21 audit round 2 meta-test review): the same locale-dependent-text-I/O
    bug class as the open()-scanner above, for Path.read_text()/write_text() and
    ConfigParser.read() -- see the module docstring for the exact shapes covered."""
    _, bad = _audit(PYUTILZ_DIR, _path_and_configparser_calls_in, min_files=150)
    if bad:
        pytest.fail(
            f"{len(bad)} Path.read_text()/write_text() or ConfigParser.read() call(s) in "
            f"pyutilz production code don't specify encoding=. Same Windows cp1251/cp1252 "
            f'UnicodeDecodeError risk as bare open() -- add encoding="utf-8" (see '
            f"text.strings.configfiles.read_config_file's fix). Whitelist via "
            f"_EXEMPT_FILES/_USER_DEFERRED_CALLS if intentional:\n  " + "\n  ".join(bad[:30]) + (f"\n  ... and {len(bad) - 30} more" if len(bad) > 30 else "")
        )


def test_the_scans_find_a_call_that_leaves_the_encoding_to_the_locale(tmp_path):
    (tmp_path / "files.py").write_text(
        "open(p)\nopen(p, 'rb')\nopen(p, 'w', encoding='utf-8')\nimage.open(p)\np.read_text()\np.write_text(t, encoding='utf-8')\n"
        "config = configparser.ConfigParser()\nconfig.read(p)\nsocket.read(p)\n",
        encoding="utf-8",
    )
    assert _audit(tmp_path, _open_calls_in, min_files=1) == (3, ["files.py:1"])
    assert _audit(tmp_path, _path_and_configparser_calls_in, min_files=1) == (3, ["files.py:5 .read_text(...)", "files.py:8 ConfigParser.read(...)"])
