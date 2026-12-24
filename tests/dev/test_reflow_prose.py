"""``pyutilz.dev.reflow_prose``: short-wrapped comment and docstring prose is rejoined up to the line length, and nothing that is not prose moves."""

from __future__ import annotations

import textwrap

import pytest

from pyutilz.dev.reflow_prose import main, reflow_source


def _src(s: str) -> str:
    """Dedented source text."""
    return textwrap.dedent(s).lstrip("\n")


def test_a_short_wrapped_comment_block_is_filled_to_the_width():
    """Ten short ``#`` lines become two lines of at most 160 characters with the same words, a prose line holding ``=`` included."""
    src = _src(
        """
        def f():
            # Use int64 for the
            # per-class counter ``freqs`` and the remap ``lookup_table``,
            # decoupled from the caller-supplied ``dtype`` (which sizes the
            # per-sample class-id workspace). Pre-fix when ``dtype=np.int8``,
            # a single 200-sample bin overflowed to -56 silently (live
            # repro: freqs_norm = [-0.28] instead of [1.0]); under default
            # ``dtype=np.int32`` the same defect lurked at any joint
            # holding > 2**31 samples.
            return 1
        """
    )
    out = reflow_source(src)
    comment = [ln for ln in out.splitlines() if ln.strip().startswith("#")]
    assert len(comment) == 3
    assert all(len(ln) <= 160 for ln in comment)
    words = lambda s: " ".join(ln.strip().lstrip("#") for ln in s.splitlines() if ln.strip().startswith("#")).split()  # noqa: E731
    assert words(out) == words(src)
    assert reflow_source(out) == out, "a second pass changes nothing"


def test_a_docstring_paragraph_is_rejoined_and_its_numpy_sections_keep_their_shape():
    """Prose paragraphs join; the section header and underline, the ``name : type`` field lines and the blank lines stay where they were."""
    src = _src(
        '''
        def f(x):
            """Short summary that was wrapped
            much too early by an old habit.

            Parameters
            ----------
            x : int
                The value, wrapped
                short as well.

            Returns
            -------
            int
            """
            return x
        '''
    )
    out = reflow_source(src)
    assert '    """Short summary that was wrapped much too early by an old habit.' in out
    assert "    Parameters\n    ----------\n    x : int\n        The value, wrapped short as well.\n" in out
    assert "    Returns\n    -------\n    int\n" in out


def test_lists_doctests_directives_and_commented_out_code_are_left_alone():
    """List items, a doctest, a ``noqa`` line and a commented-out statement are not joined with their neighbours."""
    src = _src(
        '''
        def f():
            """Steps:

            - first item that is short
            - second item

            >>> f()
            1
            """
            # x = compute(a, b)
            # y = x + 1
            # noqa block marker that must stay: noqa
            # plain prose line
            return 1
        '''
    )
    out = reflow_source(src)
    assert "    - first item that is short\n    - second item\n" in out
    assert "    >>> f()\n    1\n" in out
    assert "    # x = compute(a, b)\n    # y = x + 1\n" in out


def test_a_line_never_starts_with_a_list_marker_after_the_fill():
    """A ``-`` that falls at a line start would read as a list item on the next pass, so the word before it moves down with it."""
    src = "# abcdefghi\n# abcdefghi abcdefghi\n# abcdefg - rest of it\nx = 1\n"
    assert reflow_source(src, width=40) == "# abcdefghi abcdefghi abcdefghi\n# abcdefg - rest of it\nx = 1\n"


def test_unparseable_source_is_returned_unchanged():
    """A file that does not parse is not touched."""
    src = "def f(:\n    # short\n    # wrapped\n    pass\n"
    assert reflow_source(src) == src


def test_main_keeps_crlf_line_endings_and_check_mode_writes_nothing(tmp_path):
    """``--check`` reports and exits 1 without writing; a real run rewrites the file and keeps its CRLF endings."""
    f = tmp_path / "m.py"
    body = "# one short\r\n# wrapped comment\r\nx = 1\r\n"
    f.write_bytes(body.encode())
    assert main(["--check", str(f)]) == 1
    assert f.read_bytes() == body.encode()
    assert main([str(f)]) == 0
    assert f.read_bytes() == b"# one short wrapped comment\r\nx = 1\r\n"  # audit-exempt: source_text_assertion -- the written file is the tool's output


def test_a_comment_without_the_space_after_the_hash_joins_its_paragraph_and_markers_stay():
    """``#lookup_table ...`` is prose missing its space: it is rejoined with the lines after it (gaining the space); ``#region``, ``#!`` and ``#%%`` are markers and stay."""
    src = _src(
        """
        def f():
            #lookup_table holds remap targets up to ``expected_nclasses``
            # which can exceed ``dtype``'s range for deep joints; int64
            # eliminates the silent overflow there too.
            pass
        #region helpers
        #!not prose either
        #%% cell
        """
    )
    out = reflow_source(src)
    assert "    # lookup_table holds remap targets up to ``expected_nclasses`` which can exceed ``dtype``'s range for deep joints; int64 eliminates" in out
    assert "#region helpers\n#!not prose either\n#%% cell\n" in out
    assert reflow_source(out) == out


def test_measure_text_holds_the_comment_text_to_the_width_whatever_the_indentation():
    """With ``measure="text"`` the indentation and the ``# `` marker do not count: 160 characters of text after them fit on one line, at any depth."""
    text = "x" * 60 + " " + "y" * 60 + " " + "z" * 38  # 160 characters
    head, tail = text.split(" ", 1)
    src = "def f():\n    if a:\n        # " + head + "\n        # " + tail + "\n        pass\n"
    one = reflow_source(src, measure="text")
    assert "        # " + text + "\n" in one
    assert reflow_source(one, measure="text") == one
    two = reflow_source(src)  # the whole line is held to 160: the 8 spaces and "# " push the last word down
    assert len([ln for ln in two.splitlines() if ln.strip().startswith("#")]) == 2


def test_a_deeper_hanging_row_under_the_summary_is_kept_on_its_own_and_a_second_pass_changes_nothing():
    """The summary paragraph joins only rows at the docstring's body indentation; a deeper hanging row (a wrapped formula) starts its own block. Joining it on one
    pass but not on the next would make the tool rewrite the file again on every run."""
    src = _src('''
        def f():
            """Frozen recipe for one triplet cross-basis column
            ``basis_i(X[a]) *
              basis_j(X[b]) *
              basis_k(X[c])``.
            """
            return 1
        ''')
    for measure in ("line", "text"):
        one = reflow_source(src, measure=measure)
        assert reflow_source(one, measure=measure) == one
        assert '    """Frozen recipe for one triplet cross-basis column ``basis_i(X[a]) *\n' in one
        assert "      basis_j(X[b]) * basis_k(X[c])``.\n" in one


def test_a_word_broken_at_its_hyphen_is_glued_back_but_a_suspended_prefix_keeps_its_space():
    """``honest-`` at a line end and ``diagnostics`` on the next line become ``honest-diagnostics``, not ``honest- diagnostics``; ``pre-`` followed by ``and`` is a
    suspended prefix (``pre- and post-processing``) and keeps its space."""
    src = _src('''
        def f():
            """Used in the honest-
            diagnostics loop of the James-Stein-
            style shrinkage, for pre-
            and post-processing."""
            # the honest-
            # diagnostics loop
            return 1
        ''')
    out = reflow_source(src)
    assert "Used in the honest-diagnostics loop of the James-Stein-style shrinkage, for pre- and post-processing." in out
    assert "# the honest-diagnostics loop\n" in out
    assert reflow_source(out) == out


def test_a_list_item_and_its_hanging_continuation_are_filled_as_one_block():
    """A list item's first line is filled together with its continuation rows hung under its text, in a docstring and in a comment; the next item stays its own block."""
    src = _src('''
        def f():
            """Guards.

            1. **First** the wrapper converts
               the columns to strings, then
               crashes.
            2. **Second** one line.
            """
            # - a comment item that wraps
            #   onto a hung line
            # - the next item
            return 1
        ''')
    out = reflow_source(src)
    assert "    1. **First** the wrapper converts the columns to strings, then crashes.\n    2. **Second** one line.\n" in out
    assert "    # - a comment item that wraps onto a hung line\n    # - the next item\n" in out
    assert reflow_source(out) == out
    narrow = reflow_source(src, width=40)
    assert "    1. **First** the wrapper converts\n       the columns to strings, then\n       crashes.\n" in narrow  # the hang is kept when it wraps


def test_main_reports_a_file_it_leaves_alone(tmp_path, capsys):
    """A file that does not parse is named on stderr with the reason, not skipped silently."""
    bad = tmp_path / "bad.py"
    bad.write_text("def f(:\n    # one\n    # two\n", encoding="utf-8")
    assert main([str(bad)]) == 0
    assert f"left alone {bad}: the source does not parse" in capsys.readouterr().err


def test_rows_hung_under_a_command_line_are_kept_but_a_field_description_still_reflows():
    """Rows indented under a non-prose row (a command synopsis wrapped onto option lines) continue it and stay as they are; the description under a numpy field
    and under a ``Usage:`` header line is not held."""
    src = _src('''
        def f(x):
            """Profile the scene.

            Usage:
              PYTHONPATH=src python scene.py [--rows N] [--est logreg|lgbm]
                    [--cv K] [--max-refits M]
                    [--no-sampler]

            Parameters
            ----------
            x : int
                The rows to
                profile.
            """
            return x
        ''')
    out = reflow_source(src)
    assert "  PYTHONPATH=src python scene.py [--rows N] [--est logreg|lgbm]\n            [--cv K] [--max-refits M]\n            [--no-sampler]\n" in out
    assert "        The rows to profile.\n" in out
    assert reflow_source(out) == out


def test_a_lowercase_line_ending_in_a_colon_closes_the_paragraph_but_a_header_stays():
    """``warm, best of 30):`` after a broken sentence is the end of the paragraph and joins it; ``Args:`` is a header and keeps its own line."""
    src = _src('''
        def f(x):
            """Measured here (same-process A/B,
            warm, best of 30):

              n=1000  1.2x

            Does a thing.
            Args:
                x: the input
            """
            # the timings were taken
            # warm, best of 30:
            return x
        ''')
    out = reflow_source(src)
    assert '    """Measured here (same-process A/B, warm, best of 30):\n' in out
    assert "    Does a thing.\n    Args:\n" in out
    assert "    # the timings were taken warm, best of 30:\n" in out
    assert reflow_source(out) == out


def test_the_rows_of_a_literal_block_after_a_double_colon_are_kept_row_for_row():
    """A ``Usage::`` paragraph opens a reST literal block: the two command lines under it stay on their own rows, and the prose after the block reflows again."""
    src = _src('''
        def f(x):
            """Run the benchmark.

            Usage::

                python -m pkg.bench --reps 5
                python -m pkg.bench --fast

            The run takes
            a minute.
            """
            return x
        ''')
    out = reflow_source(src)
    assert "        python -m pkg.bench --reps 5\n        python -m pkg.bench --fast\n" in out
    assert "    The run takes a minute.\n" in out
    assert reflow_source(out) == out


def test_command_lines_under_a_plain_header_stay_on_their_rows_but_prose_naming_a_tool_reflows():
    """``pip install`` / ``python x.py`` / ``PYTHONPATH=src pytest`` rows are commands and keep their rows; a sentence that starts with a tool's name is prose."""
    src = _src('''
        def f(x):
            """Run the benchmark.

            Run:
                pip install torchao
                python bench.py --fast
                PYTHONPATH=src pytest tests/x.py -q

            nsys on the search shows
            the sort dominating.
            """
            # pytest fixtures that a test never
            # references in its body.
            return x
        ''')
    out = reflow_source(src)
    assert "        pip install torchao\n        python bench.py --fast\n        PYTHONPATH=src pytest tests/x.py -q\n" in out
    assert "    nsys on the search shows the sort dominating.\n" in out
    assert "    # pytest fixtures that a test never references in its body.\n" in out
    assert reflow_source(out) == out


def test_the_closing_quotes_land_where_black_puts_them():
    """A docstring rejoined to one text row takes its closing quotes onto that row when the line fits; quotes glued to a last row that runs past the width move
    onto a row of their own (black's two docstring rules, so black never changes a rewrapped file)."""
    src = _src('''
        def f(x):
            """Short summary that was wrapped
            over two rows.
            """
            return x


        class C:
            def g(self):
                """Summary.

                aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa
                aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaaaa"""
                return 1
        ''')
    out = reflow_source(src, width=160, measure="text")
    assert '    """Short summary that was wrapped over two rows."""\n' in out
    closing_rows = [r for r in out.split("\n") if r.rstrip().endswith('"""')]
    assert closing_rows and max(len(r) for r in closing_rows) <= 160, closing_rows
    assert '        """\n        return 1' in out
    assert reflow_source(out, width=160, measure="text") == out
    long_one = "    " + '"""' + "w " * 79 + "end.\n    " + '"""'
    assert reflow_source(f"def h():\n{long_one}\n    return 0\n", width=160, measure="text").split("\n")[1].endswith('end."""')
    raw = reflow_source(
        'def r():\n    r"""A raw docstring with ``\\\\?\\`` in it that was wrapped\n    over two rows.\n    """\n    return 0\n', width=160, measure="text"
    )
    assert raw.split("\n")[1].endswith('over two rows."""'), raw
    black = pytest.importorskip("black")
    assert black.format_str(out, mode=black.Mode(line_length=160)) == out


def test_google_style_items_keep_their_rows_and_their_descriptions_still_reflow():
    """Each ``name: text`` row of an ``Args:`` section stays on its own row (joined, the section reads as one argument to pydoclint); the description rows hung
    under an item are rejoined among themselves."""
    src = _src('''
        def f(x, y, **kwargs):
            """Do a thing.

            Args:
                x: the first input
                y (int): the second
                    input that was
                    wrapped short.
                **kwargs: passed on.
            """
            return x
        ''')
    out = reflow_source(src)
    assert "        x: the first input\n        y (int): the second\n            input that was wrapped short.\n        **kwargs: passed on.\n" in out
    assert reflow_source(out) == out


def test_a_labelled_note_starts_its_own_paragraph_and_keeps_its_row_above_the_code():
    """A comment row that opens with a label (``Intentional float64:``, ``FIX:``, a hyphenated ``bench-attempt-rejected (...):``) is not joined into the prose above it:
    a gate looks for the label on the row just above the code it marks. Its own continuation rows still join it; a lowercase ``word:`` mid-sentence is no label."""
    src = _src('''
        def f():
            # The terms are built from seven temporaries of the
            # accumulator's size.
            # Intentional float64: kernel dtype contract (signatures are
            # float64 by design).
            x = 1
            # A sentence that
            # continues.
            # bench-attempt-rejected (2026-12-11, 1000 cols): a mask form
            # was slower.
            # the gate: a lowercase continuation
            # joins.
            return x
        ''')
    out = reflow_source(src)
    assert "    # The terms are built from seven temporaries of the accumulator's size.\n    # Intentional float64: kernel dtype contract (signatures are float64 by design).\n    x = 1\n" in out
    assert "    # A sentence that continues.\n    # bench-attempt-rejected (2026-12-11, 1000 cols): a mask form was slower. the gate: a lowercase continuation joins.\n" in out
    assert reflow_source(out) == out


WRAPPED = "# one\n# two three\n# four\nX = 1\n"


class TestTheFileAsItIs:
    """The bytes that the tool leaves behind: encoding, byte order mark and line ends are those of the file."""

    @pytest.mark.parametrize(
        ("head", "encoding"),
        [(b"\xef\xbb\xbf", "utf-8"), (b"# -*- coding: cp1251 -*-\n\n", "cp1251"), (b"#!/usr/bin/env python\n# coding: koi8-r\n\n", "koi8-r")],
        ids=["byte_order_mark", "cookie", "cookie_in_the_second_line"],
    )
    def test_another_encoding_is_read_and_written_again(self, head: bytes, encoding: str, tmp_path, capsys) -> None:
        path = tmp_path / "m.py"
        path.write_bytes(head + "# \u043e\u0434\u0438\u043d\n# \u0434\u0432\u0430\n# \u0442\u0440\u0438\nX = 1\n".encode(encoding))

        assert main([str(path)]) == 0

        assert path.read_bytes() == head + "# \u043e\u0434\u0438\u043d \u0434\u0432\u0430 \u0442\u0440\u0438\nX = 1\n".encode(encoding)
        assert "1 file(s) changed\n" in capsys.readouterr().err

    def test_the_line_with_the_encoding_is_no_prose(self) -> None:
        """Joined to the comment below it, it would still be found; joined to one above it in the second line it would not."""
        source = "# A module of the old kind.\n# -*- coding: utf-8 -*-\n# one\n# two\nX = 1\n"
        assert reflow_source(source) == "# A module of the old kind.\n# -*- coding: utf-8 -*-\n# one two\nX = 1\n"

    def test_a_file_that_cannot_be_decoded_is_named_and_counted(self, tmp_path, capsys) -> None:
        bad, good = tmp_path / "a.py", tmp_path / "b.py"
        bad.write_bytes("# \u043e\u0434\u0438\u043d\nX = 1\n".encode("cp1251"))
        good.write_text(WRAPPED, encoding="utf-8")

        assert main([str(tmp_path)]) == 0

        err = capsys.readouterr().err
        assert f"left alone {bad}: it cannot be decoded" in err
        assert "1 file(s) changed, 1 left alone\n" in err
        assert bad.read_bytes() == "# \u043e\u0434\u0438\u043d\nX = 1\n".encode("cp1251")

    def test_one_line_with_another_end_keeps_it(self, tmp_path) -> None:
        path = tmp_path / "m.py"
        path.write_bytes(b"A = 1\r\n" + WRAPPED.encode() + b"B = 2\n")

        main([str(path)])

        assert path.read_bytes() == b"A = 1\r\n# one two three four\nX = 1\nB = 2\n"  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
