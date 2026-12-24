"""A Python source file as the tools of this package read and rewrite it.

Three things go wrong when each tool does that by itself:

* the parser counts lines by their line ends only; ``str.splitlines`` also breaks at a form feed, at U+0085 and at U+2028, so the line numbers of the one do
  not fit the lines of the other;
* the line ends, the byte order mark and the declared encoding of the file have to be there again afterwards, or the diff shows every line as changed;
* a file that is emptied before it is written is lost when the write fails, and a tool that writes two files can leave one of them half done.
"""

from __future__ import annotations

import contextlib
import difflib
import io
import logging
import os
import re
import tokenize
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple, Union

from pyutilz.core.atomic_write import replace_content

logger = logging.getLogger(__name__)

_LINE_END = re.compile(r"\r\n|\r|\n")
#: A comment that means something only in the first two lines of a file: the interpreter to start and the encoding.
FIRST_LINES = re.compile(r"#!|[ \t\f]*#.*?coding[:=]")

Position = Tuple[int, int]  # line, counted from 1, and character in it, counted from 0, as in tokens


class SourceFile:
    """The text of one Python file with ``\\n`` line ends, and what it takes to write it back the way it was.

    Args:
        path: the file.
        text: its text, every line end written as ``\\n``.
        encoding: the encoding that the file declares, ``utf-8-sig`` when it begins with a byte order mark.
        ends: the line ends of the file in their order.
    """

    __slots__ = ("encoding", "ends", "path", "text")

    def __init__(self, path: Path, text: str, encoding: str = "utf-8", ends: Sequence[str] = ()) -> None:
        self.path = path
        self.text = text
        self.encoding = encoding
        self.ends = ends

    @classmethod
    def read(cls, path: Union[str, Path]) -> "SourceFile":
        """The file at ``path``. Raises what the parser raises for bytes that do not fit the declared encoding: SyntaxError or UnicodeDecodeError."""
        data = Path(path).read_bytes()
        encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0]
        raw = data.decode(encoding)
        return cls(Path(path), _LINE_END.sub("\n", raw), encoding, _LINE_END.findall(raw))

    @property
    def newline(self) -> str:
        """The line end that most lines of the file have, ``\\n`` for a file without any."""
        return Counter(self.ends).most_common(1)[0][0] if self.ends else "\n"

    def encoded(self, text: str) -> bytes:
        """The bytes of this file with the content ``text``: a line that was there before keeps its line end, a new one gets the usual one of the file."""
        if len(set(self.ends)) > 1:
            text = self._with_own_ends(text)
        elif self.newline != "\n":
            text = text.replace("\n", self.newline)
        return text.encode(self.encoding)

    def _with_own_ends(self, text: str) -> str:
        """``text`` with the line ends of a file that mixes them."""
        old, new = self.text.split("\n"), text.split("\n")
        ends = [self.newline] * (len(new) - 1) + [""]
        for block in difflib.SequenceMatcher(None, old, new).get_matching_blocks():
            for k in range(block.size):
                if block.a + k < len(self.ends) and block.b + k < len(new) - 1:
                    ends[block.b + k] = self.ends[block.a + k]
        return "".join(line + end for line, end in zip(new, ends))

    def write(self, text: str) -> None:
        """Replace the content of the file in one step."""
        replace_content(self.path, self.encoded(text))


def tokens_of(text: str) -> List[tokenize.TokenInfo]:
    """The tokens of a text whose lines end in ``\\n``."""
    return list(tokenize.generate_tokens(io.StringIO(text).readline))


def string_lines(text: str) -> Set[int]:
    """The numbers of the lines that begin inside a string literal: what stands at their start is part of the value and no indentation."""
    out: Set[int] = set()
    begun: List[int] = []  # from Python 3.12 on an f-string is several tokens, and another one can stand inside it
    for tok in tokens_of(text):
        kind = tokenize.tok_name[tok.type]
        if kind == "STRING":
            out.update(range(tok.start[0] + 1, tok.end[0] + 1))
        elif kind.endswith("STRING_START"):
            begun.append(tok.start[0])
        elif kind.endswith("STRING_END"):
            out.update(range(begun.pop() + 1, tok.end[0] + 1))
    return out


def shifted(text: str, old: str, new: str, inside: Set[int]) -> str:
    """``text`` with the indentation ``old`` replaced by ``new``; the lines numbered in ``inside`` (see :func:`string_lines`) stay as they are."""
    out: List[str] = []
    for n, line in enumerate(text.split("\n"), 1):
        if n in inside:
            out.append(line)
        elif not line.strip():
            out.append("")
        else:  # a comment or a continued line may stand further to the left than the code
            out.append(new + (line[len(old) :] if line.startswith(old) else line.lstrip()))
    return "\n".join(out)


def char_col(line: str, col: int) -> int:
    """The character of ``line`` at the column that the parser gives, which counts the bytes of UTF-8."""
    return len(line.encode("utf-8")[:col].decode("utf-8"))


def edited(text: str, edits: Iterable[Tuple[Position, Position, str]]) -> str:
    """``text`` with what stands between two positions replaced, for each ``(from, to, new text)``."""
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    for (row, col), (last_row, last_col), new in sorted(edits, reverse=True):
        text = text[: starts[row - 1] + col] + new + text[starts[last_row - 1] + last_col :]
    return text


def must_compile(text: str, path: Union[str, Path]) -> None:
    """Raise ValueError when ``text``, which a tool is about to write to ``path``, is not a Python module."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an invalid escape sequence in the moved code was there before
        try:
            compile(text, str(path), "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"nothing was written: the new content of {path} would not compile ({exc})") from exc


def create_file(path: Path, data: bytes) -> None:
    """Write a file that must not be there yet; raises FileExistsError when it is, also when it appeared a moment ago."""
    with open(path, "xb") as fh:
        try:
            fh.write(data)
        except BaseException:
            fh.close()
            with contextlib.suppress(OSError):
                os.remove(path)
            raise


def write_two(target: Path, target_data: bytes, source: Path, source_data: bytes) -> None:
    """Write both files of a move, the one that receives the code first. When the second write fails, the first file is put back as it was."""
    before = target.read_bytes() if target.exists() else None
    if before is None:
        create_file(target, target_data)
    else:
        replace_content(target, target_data)
    try:
        replace_content(source, source_data)
    except BaseException:
        try:
            if before is None:
                os.remove(target)
            else:
                replace_content(target, before)
        except OSError as e:
            logger.error("%s cannot be put back after the write of %s failed, the moved code is now in both: %s", target, source, e)
        raise
