"""Rejoin comment and docstring prose that was hard-wrapped short (at 70-80 columns) so each line is filled up to the project's line length.

black and ruff format never rewrap the text of a comment or a docstring, so short-wrapped prose stays short-wrapped forever; this tool does only that rewrap.

What it touches: runs of full-line ``#`` comments at one indentation, and the paragraphs of a module / class / function docstring. A paragraph ends at an empty line, at
an indentation change and at any line that does not read as prose (a list item, a doctest, a section underline, a ``name : type`` field, a directive such as ``noqa`` or
``type:``, commented-out code, an aligned table, a line ending in a backslash); such lines are kept as they are. Lines are filled greedily up to ``--width`` (default
160), words joined by one space; ``--measure line`` (the default) counts the whole line, ``--measure text`` only the text after the indentation and the ``# `` marker.

Safety: a file is written only when, after the rewrap, (1) every token other than comments and blank-line tokens is unchanged, (2) the words of all comments, in order,
are unchanged, and (3) the AST is equal once each docstring's whitespace is normalised. Otherwise the file is left alone and reported. A file is read in the encoding
that it declares and keeps it, with its byte order mark and its line ends.

CLI: ``python -m pyutilz.dev.reflow_prose [--check] [--width N] [--measure line|text] PATH...`` (directories are walked for ``*.py``). ``--check`` writes nothing and exits 1 when a file would change.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
import warnings
from pathlib import Path

from pyutilz.dev._pruned_walk import iter_files_pruned
from pyutilz.dev._source_file import FIRST_LINES, SourceFile

__all__ = ["reflow_source", "main"]

_DIRECTIVE = re.compile(r"\b(noqa|type:|pragma|fmt:|pylint:|isort:|mypy:|pyright:|ruff:|nosec|nocover|-\*-)", re.IGNORECASE)
_LIST_ITEM = re.compile(r"^(?:[-*+•]\s|\d+[.)]\s|\([a-z0-9]{1,3}\)\s|[a-z][.)]\s)")
_UNDERLINE = re.compile(r"^([-=~^*#+`])\1{2,}\s*$")
_FIELD = re.compile(r"^[\w*.,\[\] ]+ : \S")  # numpy-style "name : type"
# a Google-style docstring item "name: text" / "name (type): text" / "**kwargs: text": joined into one row, the items of an Args section read as one argument
_GOOGLE_ITEM = re.compile(r"^\*{0,2}[A-Za-z_]\w*(?: ?\([^)]*\))?:(?:\s|$)")
_MARKER_WORD = re.compile(r"^(?:[-*+\u2022]|\d+[.)]|\([a-z0-9]{1,3}\)|>>>|\.\.)$")
_RST = re.compile(r"^(\.\. |:\w+:|>>>|\.\.\. )")
# a shell command line: the tool word with a flag or a path after it, so prose that names a tool ("nsys on the search", "pytest fixtures") stays prose
_COMMAND = re.compile(
    r"^(\$ \S|\$env:\w+=|(python3?|py)(\.exe)? (-[mcXuOWBE]\b|\S+\.py\b)|pip3? (install|uninstall) |pytest (-|\S+\.py\b|\S+/)|nsys (profile|stats|export|launch) "
    r"|ncu -|(git|uv|conda) (add|commit|diff|log|checkout|clone|push|pull|run|install|create|activate) |[A-Z_][A-Z0-9_]*=\S*\s+(python|pytest|\S+\.py\b))"
)
# a labelled note ("Intentional float64: ...", "FIX: ...", "bench-attempt-rejected (2026-12-11, ...): ...") starts its own paragraph: a gate that looks for the label next to the code
# it marks, and the reader, lose it when it is joined into the prose above
_LABEL = re.compile(r"^(?:[A-Z][\w-]*|[a-z]+(?:-[a-z]+)+)(?: [\w-]+){0,2}(?: \([^()]{0,80}\))?: \S")
_HYPHEN_END = re.compile(r"[A-Za-z]-$")  # a word broken at its hyphen across two lines ("honest-" / "diagnostics")
_HYPHEN_SPACE = re.compile(r"(?<=[A-Za-z])- (?=[A-Za-z])")
_NOT_A_WORD_TAIL = frozenset(("and", "or", "nor", "to", "than", "vs", "versus"))  # "pre- and post-processing" keeps its space


def _words(texts: "list[str]") -> "list[str]":
    """The words of consecutive lines, a word broken at its hyphen at a line end glued back to its tail (``James-Stein-`` + ``style``)."""
    words: list = []
    for t in texts:
        ws = t.split()
        if words and ws and _HYPHEN_END.search(words[-1]) and ws[0][:1].isalpha() and ws[0].lower().rstrip(".,;:)") not in _NOT_A_WORD_TAIL:
            words[-1] += ws.pop(0)
        words.extend(ws)
    return words


def _normalised(text: str) -> str:
    """``text`` with whitespace runs collapsed and a hyphen-space between letters closed, the form the safety check compares."""
    return _HYPHEN_SPACE.sub("-", " ".join(text.split()))


def _is_prose(text: str) -> bool:
    """Whether one line of comment / docstring text (indentation and ``#`` removed) may be joined with its neighbours."""
    if not text or not text.strip():
        return False
    t = text.strip()
    if _DIRECTIVE.search(t) or _LIST_ITEM.match(t) or _UNDERLINE.match(t) or _FIELD.match(t) or _RST.match(t) or _COMMAND.match(t):
        return False
    if t.endswith(("\\", ":")) or "  " in t or "\t" in t or "|" in t:
        return False
    return not _is_code(t)


def _doc_prose(text: str) -> bool:
    """Whether one docstring row may be joined with its neighbours: prose that is not a Google-style item."""
    return _is_prose(text) and _GOOGLE_ITEM.match(text.strip()) is None


def _closes_paragraph(text: str) -> bool:
    """Whether a line that is not prose only because it ends in a colon continues the paragraph above and ends it (``warm, best of 30):`` after a broken
    sentence); a capitalised one (``Args:``, ``Returns:``) is a header and stays on its own line."""
    t = text.strip()
    return len(t) > 1 and t.endswith(":") and t[0].islower() and _is_prose(t[:-1])


def _bare_prose(text: str) -> bool:
    """Whether a comment written without the space after ``#`` (``#lookup_table holds ...``) is ordinary prose rather than a marker such as ``#!``, ``#%%``, ``#:``
    or ``#region``; such prose is rejoined and gets the space back."""
    return bool(text) and (text[0].isalnum() or text[0] in "`'\"(") and not re.match(r"(end)?region\b", text, re.IGNORECASE)


def _is_code(t: str) -> bool:
    """Whether a line reads as commented-out code: it parses as a Python statement that is more than a bare name or constant (prose almost never parses)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # prose such as "1x faster" raises SyntaxWarning (invalid decimal literal) while it is parsed
            tree = ast.parse(t)
    except (SyntaxError, ValueError):  # audit-exempt: non_neutral_except_fallback -- a line that does not parse is the answer, not a substitute
        return False
    if len(tree.body) != 1:
        return True
    node = tree.body[0]
    return not (isinstance(node, ast.Expr) and isinstance(node.value, (ast.Name, ast.Constant)))


def _fill(words: "list[str]", first_prefix: str, prefix: str, width: int, text_only: bool = False) -> "list[str]":
    """Greedy fill of ``words`` into lines of at most ``width`` characters, the first line starting with ``first_prefix`` and the others with ``prefix`` (a word longer than a line gets a line of its own).

    With ``text_only`` the width counts the text after the prefix (the indentation, the ``#`` marker or the opening quotes are not counted)."""
    lines: list = []
    cur = first_prefix
    has = False
    for w in words:
        limit = width + (len(prefix if lines else first_prefix) if text_only else 0)
        if has and len(cur) + 1 + len(w) > limit:
            # a line must not start with a list marker: carry the word before it down too
            if _MARKER_WORD.match(w) and " " in cur[len(prefix if lines else first_prefix) :]:
                head, last = cur.rsplit(" ", 1)
                lines.append(head)
                cur = prefix + last + " " + w
            else:
                lines.append(cur)
                cur = prefix + w
        else:
            cur = cur + (" " if has else "") + w
        has = True
    lines.append(cur)
    return lines


def _item_marker_width(text: str) -> "int | None":
    """The width of the list marker and its space when ``text`` is a list item (``- ``, ``1. ``, ``(a) ``) whose own text is prose; ``None`` otherwise."""
    m = _LIST_ITEM.match(text)
    if m is None:
        return None
    rest = text[m.end() :]
    return m.end() if rest and not rest[0].isspace() and _is_prose(rest) else None


def _comment_item(lines: "list[str]", comment_rows: "set[int]", i: int, indent: str, w: int, width: int, text_only: bool) -> "tuple[int, list]":
    """``(end, rows)`` of the list item opening at comment row ``i``: the item and its continuation rows hung under its text (``#   more``) filled as one block."""
    hang = " " * w
    para = [re.match(r"^\s*# (.*?)\s*$", lines[i]).group(1)]  # type: ignore[union-attr]
    j = i + 1
    while j < len(lines) and j in comment_rows:
        m2 = re.match(r"^(\s*)# (.*?)\s*$", lines[j])
        if m2 is None or m2.group(1) != indent or not m2.group(2).startswith(hang):
            break
        rest = m2.group(2)[w:]
        if not rest or rest[0].isspace() or not _is_prose(rest):
            break
        para.append(rest)
        j += 1
    if len(para) > 1:
        filled = _fill(_words(para), indent + "# ", indent + "# " + hang, width, text_only)
        if len(filled) < len(para):
            return j, filled
    return j, lines[i:j]


def _reflow_comment_runs(lines: "list[str]", comment_rows: "set[int]", width: int, text_only: bool = False) -> "list[str]":
    """Rejoin the prose paragraphs of runs of full-line comments (``comment_rows`` are the 0-based rows that hold only a comment)."""
    out: list = []
    i = 0
    n = len(lines)
    while i < n:
        if i not in comment_rows:
            out.append(lines[i])
            i += 1
            continue
        m = re.match(r"^(\s*)#( ?)(.*?)\s*$", lines[i])
        w = _item_marker_width(m.group(3)) if m is not None and m.group(2) else None
        if w is not None:
            i, rows = _comment_item(lines, comment_rows, i, m.group(1), w, width, text_only)  # type: ignore[union-attr]
            out.extend(rows)
            continue
        # an indented line (text starting with a space) is a list continuation, formula or table row
        if m is None or not ((m.group(2) or _bare_prose(m.group(3))) and _is_prose(m.group(3))) or m.group(3).startswith((" ", "\t")):
            out.append(lines[i])
            i += 1
            continue
        indent = m.group(1)
        para = [m.group(3)]
        j = i + 1
        while j < n and j in comment_rows:
            m2 = re.match(r"^(\s*)#( ?)(.*?)\s*$", lines[j])
            if m2 is None or m2.group(1) != indent or not (m2.group(2) or _bare_prose(m2.group(3))) or m2.group(3).startswith(" ") or _LABEL.match(m2.group(3)):
                break
            if not _is_prose(m2.group(3)):
                if _closes_paragraph(m2.group(3)):
                    para.append(m2.group(3))
                    j += 1
                break
            para.append(m2.group(3))
            j += 1
        if len(para) > 1:
            filled = _fill(_words(para), indent + "# ", indent + "# ", width, text_only)
            out.extend(filled if len(filled) < len(para) else lines[i:j])
        else:
            out.append(lines[i])
        i = j
    return out


def _docstring_spans(tree: ast.AST) -> "list[tuple[int, int]]":
    """``(first row, last row)`` (0-based, inclusive) of every module / class / function docstring that spans several lines."""
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                if first.end_lineno is not None and first.end_lineno > first.lineno:
                    spans.append((first.lineno - 1, first.end_lineno - 1))
    return spans


def _docstring_items(rows: "list[str]") -> "tuple[list, str] | None":
    """``(items, quote)`` of a docstring's source rows: ``items[k]`` is ``(prefix, text)`` (the opening indentation and quotes for the first row, the indentation for the others), the
    closing quotes staying glued to the text of the last row; ``None`` for a docstring this tool does not handle (one-line, or quotes it cannot pair)."""
    m = re.match(r'^(\s*)([rRuU]?)("""|\'\'\')(.*)$', rows[0])
    if m is None:
        return None
    quote = m.group(3)
    if rows[0].count(quote) > 1 or quote not in rows[-1]:
        return None
    items = [(m.group(1) + m.group(2) + quote, m.group(4))]
    for row in rows[1:]:
        text = row.lstrip()
        items.append((row[: len(row) - len(text)], text))
    return items, quote


def _core(items: list, k: int, quote: str) -> str:
    """The text of item ``k`` without the closing quotes (they end the last row)."""
    txt: str = items[k][1]
    return txt[: -len(quote)] if k == len(items) - 1 and txt.endswith(quote) else txt


def _underlined(items: list, k: int) -> bool:
    """Whether the row after item ``k`` underlines it (a numpy / reST section header)."""
    return k + 1 < len(items) and bool(_UNDERLINE.match(items[k + 1][1].strip() or "x"))


def _docstring_paragraph(items: list, k: int, quote: str) -> "tuple[int, list, str | None]":
    """``(end, texts, continuation indentation)`` of the prose paragraph starting at item ``k``: it runs while the rows are prose at one indentation and stops before a header."""
    # the body indentation: the opening row's own for the summary paragraph, so a deeper hanging row never joins it on one pass and not on the next
    opening: str = items[0][0]
    pre = items[k][0] if k > 0 else opening[: len(opening) - len(opening.lstrip())]
    para = [items[k][1]]
    cont_indent = None
    j = k + 1
    while j < len(items):
        p2, t2 = items[j]
        core2 = _core(items, j, quote)
        if not core2.strip() or _underlined(items, j):
            break
        closing = not _doc_prose(core2)
        if closing and not _closes_paragraph(core2):
            break
        if cont_indent is None:
            if p2 != pre:
                break
            cont_indent = p2
        elif p2 != cont_indent:
            break
        para.append(t2)
        j += 1
        if closing or t2.endswith(quote):
            break
    return j, para, cont_indent


def _docstring_item(items: list, rows: "list[str]", k: int, quote: str, w: int, width: int, text_only: bool) -> "tuple[int, list]":
    """``(end, rows)`` of the list item at docstring item ``k``: the item and its continuation rows hung under its text filled as one block."""
    hang = items[k][0] + " " * w
    para = [items[k][1]]
    j = k + 1
    while j < len(items) and not para[-1].endswith(quote):
        core = _core(items, j, quote)
        if items[j][0] != hang or not core.strip() or not _doc_prose(core) or _underlined(items, j):
            break
        para.append(items[j][1])
        j += 1
    if len(para) > 1:
        filled = _fill(_words(para), items[k][0], hang, width, text_only)
        if len(filled) < len(para):
            return j, filled
    return j, rows[k:j]


def _starts_hold(core: str) -> bool:
    """Whether a kept non-prose docstring row makes the deeper rows under it its continuation (a command synopsis, wrapped code): not a ``name : type`` field, a
    header ending in a colon or an underline, whose deeper rows are a description to reflow; a row ending in ``::`` opens a reST literal block and holds."""
    t = core.strip()
    if t.endswith("::"):
        return True
    if not t or t.endswith(":"):
        return False
    return _FIELD.match(t) is None and _GOOGLE_ITEM.match(t) is None and _UNDERLINE.match(t) is None


def _reflow_docstring(rows: "list[str]", width: int, text_only: bool = False) -> "list[str]":
    """Rejoin the prose paragraphs of one docstring given as its source rows (the opening quotes on the first row, the closing ones on the last)."""
    parsed = _docstring_items(rows)
    if parsed is None:
        return rows
    items, quote = parsed
    out: list = []
    k = 0
    hold = None  # indentation of a kept non-prose row (a command line, code): the deeper rows under it continue it and are kept too
    while k < len(items):
        core = _core(items, k, quote)
        if hold is not None and core.strip():
            if len(items[k][0]) > hold:
                out.append(rows[k])
                k += 1
                continue
            hold = None
        w = _item_marker_width(core) if k > 0 else None
        if w is not None:
            k, item_rows = _docstring_item(items, rows, k, quote, w, width, text_only)
            out.extend(item_rows)
            continue
        if not _doc_prose(core) or _underlined(items, k):
            out.append(rows[k])
            if k > 0 and _starts_hold(core):
                hold = len(items[k][0])
            k += 1
            continue
        j, para, cont_indent = _docstring_paragraph(items, k, quote)
        if len(para) > 1 and cont_indent is not None:
            filled = _fill(_words(para), items[k][0], cont_indent, width, text_only)
            out.extend(filled if len(filled) < len(para) else rows[k:j])
        else:
            out.extend(rows[k:j])
        if _core(items, j - 1, quote).rstrip().endswith("::"):
            # a reST literal block follows: its deeper rows are code or commands, kept row for row
            hold = len(items[k][0]) if k > 0 else len(items[0][0]) - len(items[0][0].lstrip())
        k = j
    return _black_closing(out, quote, width)


def _black_closing(out: "list[str]", quote: str, width: int) -> "list[str]":
    """The docstring rows with the closing quotes where black puts them (``width`` is the line length): a lone text row and its quotes on the next row are joined
    whatever the length, and in a docstring of several rows quotes glued to a last row that runs past the width go onto a row of their own; so black never
    moves them after a rewrap."""
    first, last = out[0], out[-1].rstrip()
    opening = re.match(r"\s*[rRuU]?" + re.escape(quote), first)
    text = first[opening.end() :].strip() if opening else ""
    if len(out) == 2 and last.strip() == quote and text.strip() and not text.rstrip().endswith(('"', "'", "\\")):
        return [first.rstrip() + quote]
    if len(out) > 1 and last.endswith(quote) and last.strip() != quote and len(last) > width:
        indent = first[: len(first) - len(first.lstrip())]
        return [*out[:-1], last[: -len(quote)].rstrip(), indent + quote]
    return out


def _signature(source: str) -> "tuple":
    """What the rewrap must keep: the code tokens, the comment words and the AST with docstring whitespace normalised."""
    toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    code = [
        (t.type, t.string)
        for t in toks
        if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
        and not (t.type == tokenize.STRING and t.string.lstrip("rRuUbB").startswith(('"""', "'''")))
    ]
    words = _normalised(" ".join(t.string.lstrip("#") for t in toks if t.type == tokenize.COMMENT)).split()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = _normalised(node.value)
    return code, words, ast.dump(tree)


def reflow_source(source: str, width: int = 160, measure: str = "line", refusals: "list[str] | None" = None) -> str:
    """The source with its short-wrapped comment and docstring prose rejoined; the input itself when it does not parse or a safety check fails, the reason
    then appended to ``refusals`` when a list is given.

    ``measure="line"`` holds every rewrapped line to ``width`` characters; ``measure="text"`` holds the text of each line to ``width``, not counting the indentation and
    the ``# `` marker of a comment or the indentation (and the opening quotes) of a docstring line."""
    new, refused = _reflow(source, width, measure)
    if refused and refusals is not None:
        refusals.append(refused)
    return new


def _reflow(source: str, width: int, measure: str) -> "tuple[str, str | None]":
    """``(rewrapped source, None)``, or ``(source, why it was left alone)`` when it does not parse or the safety check fails."""
    if measure not in ("line", "text"):
        raise ValueError(f"measure must be 'line' or 'text', not {measure!r}")
    text_only = measure == "text"
    try:
        tree = ast.parse(source)
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (SyntaxError, tokenize.TokenError):
        return source, "the source does not parse"
    lines = source.split("\n")
    code_rows = {
        t.start[0] - 1 for t in toks if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    }
    for t in toks:  # a multi-line string token occupies all its rows
        if t.type == tokenize.STRING:
            code_rows.update(range(t.start[0] - 1, t.end[0]))
    comment_rows = {t.start[0] - 1 for t in toks if t.type == tokenize.COMMENT} - code_rows
    comment_rows = {r for r in comment_rows if r > 1 or not FIRST_LINES.match(lines[r])}
    spans = sorted(_docstring_spans(tree))
    out: list = []
    row = 0
    for a, b in spans:
        out.extend(_reflow_comment_runs(lines[row:a], {r - row for r in comment_rows if row <= r < a}, width, text_only))
        out.extend(_reflow_docstring(lines[a : b + 1], width, text_only))
        row = b + 1
    out.extend(_reflow_comment_runs(lines[row:], {r - row for r in comment_rows if r >= row}, width, text_only))
    return _checked(source, "\n".join(out))


def _checked(source: str, new: str) -> "tuple[str, str | None]":
    """``(new, None)`` when the rewrap keeps the code, the comment words and the AST; ``(source, reason)`` when it does not."""
    if new == source:
        return source, None
    try:
        if _signature(new) != _signature(source):
            return source, "the rewrap changed the code, the comment words or a docstring"
        compile(new, "<reflow>", "exec")
    except (SyntaxError, tokenize.TokenError, ValueError) as exc:
        return source, f"the rewrapped source does not compile ({type(exc).__name__})"
    return new, None


def main(argv: "list[str] | None" = None) -> int:
    """Rewrap the files named (directories walked for ``*.py``); with ``--check`` report the files that would change and exit 1."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument(
        "--measure",
        choices=("line", "text"),
        default="line",
        help="line: the whole line fits --width; text: the text after the indentation and the comment marker does",
    )
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    files: list = []
    for p in map(Path, args.paths):
        files.extend(iter_files_pruned(p, (".py",)) if p.is_dir() else [p])
    results = [_reflow_file(f, args.width, args.measure, args.check) for f in files]
    changed, left = results.count("changed"), results.count("left alone")
    sys.stderr.write(f"{changed} file(s) {'would change' if args.check else 'changed'}{f', {left} left alone' if left else ''}\n")
    return 1 if (args.check and changed) else 0


def _reflow_file(path: Path, width: int, measure: str, check: bool) -> str:
    """Rewrap one file (with ``check`` only say that it would change); returns ``"changed"``, ``"left alone"`` for a file that is refused, or ``"same"``."""
    refusals: "list[str]" = []
    try:
        source = SourceFile.read(path)
        new = reflow_source(source.text, width, measure, refusals)
    except (SyntaxError, UnicodeDecodeError) as exc:
        refusals.append(f"it cannot be decoded: {exc}")
    if refusals:
        sys.stderr.write(f"left alone {path}: {refusals[0]}\n")
        return "left alone"
    if new == source.text:
        return "same"
    if not check:
        source.write(new)
    sys.stdout.write(f"{'would reflow' if check else 'reflowed'} {path}\n")
    return "changed"


if __name__ == "__main__":
    sys.exit(main())
