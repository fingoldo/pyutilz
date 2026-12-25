# Domain audit: src/pyutilz/dev (report id DEV)

## Summary

Scope: src/pyutilz/dev/ (benchmarking, block_extract, logginglib, freevar_analysis, attempt_archive, reflow_prose, dashlib, signature_models, persistence_sweep, notebook_init, ci_log_analyzer, blast_radius, carve_by_name, plus _pruned_walk.py and __init__.py). Read every file in full.

Prior dispositions read first: CLAUDE.md, and the 2026-09-02 and 2026-09-03 domain reports (07-domain-core-dev-system.md) for dev/. Where the current code of a prior item was checked (for example the notebook_init magic and polars handling, the freevar split byte check, the benchmarking equivalence gate and the dashlib session-key fix), it is still fixed and is not re-raised. Findings below are new; none regresses a COMPLETED item.

Reproduced with scratch scripts under D:/Temp/AppData/Local/Temp/claude/s/422006088583/scratchpad/DEV/ (observed output quoted per finding). Several modules were loaded by file path to avoid the heavy pyutilz package import; this does not change the code under test.

Checked and found clean by the auditor: _pruned_walk.py, the safety net in reflow_prose.py (_checked / _signature), the throttle helpers in logginglib.py. The auditor also listed ci_log_analyzer.py, carve_by_name.py and the redaction helpers as clean; verification found defects there (DEV-25, DEV-26, DEV-27, DEV-28).

Counts by severity: P0 0, P1 13, P2 28, P3 14. Total 55 findings (20 by the auditor, 35 added by the verifier).

Verification pass: all 20 auditor findings were checked against the code and are CONFIRMED, none refuted; DEV-10 was lowered from P2 to P3. The items the auditor left unreproduced (DEV-16 to DEV-20) were reproduced. DEV-21 to DEV-55 were added; the verifier read every file of src/pyutilz/dev in full. Confirmed by reading only: DEV-10.

## Findings

### DEV-1 (P1) create_tabs renders the body of a role-restricted first tab for a user the tab excludes - src/pyutilz/dev/dashlib.py:463
- **Disposition**: RESOLVED - fixed in d4062f1: only a tab that the user may see is drawn (tests/test_dashlib_survivors.py::TestCreateTabsFlow::test_only_a_tab_that_the_user_may_see_is_drawn)
- **Verification**: CONFIRMED - called `create_tabs` with a dict session and a guest user: the content callback was asked for `['tabadmin']`. A second path needs no restricted first tab: with a session that already holds `tabadmin` (role revoked, or another user on the same browser session) and the public tab listed first, the callback was again asked for `tabadmin`. The suggested fix (validate the session value on every call) covers both, seeding alone does not.
- **Problem**: When the session has no entry yet, the active tab is seeded from the first tab in the list before any role filter runs: `session[varName] = prefix + (tabsList[0][1] or tabsList[0][0])`. The role filter in `_build_tab_entries` only decides which headers are shown. The body is then drawn for the active tab regardless of visibility: `content_div = html.Div(draw_tab_content_function(active_tab), ...)` at dashlib.py:383. So a restricted first tab is rendered for every user the filter excludes. The active id is also never checked against the visible tabs at line 465 (`active_tab = session[varName]`).
- **Failure scenario**: tabs `[("Admin", "admin", "admin"), ("Public", "public", "guest,admin")]`, user role "guest", empty session. Observed with flask session stubbed by a dict and the user stubbed as role guest: `session: {'tabsmainActiveTab': 'tabadmin'}` and `content callback asked for: ['tabadmin']`, and the rendered body is `CONTENT_FOR_tabadmin`. The header for Admin is hidden, but the Admin body is produced.
- **Suggested fix**: Seed the session from the first tab the current user may see (apply the same role predicate before seeding), and validate the session value against the visible tab ids on every call, falling back to the first visible tab when it is not among them. A regression test should use a guest user with a restricted first tab and assert that the content callback is never called with the restricted id.

### DEV-2 (P1) Blast-radius snapshots silently collapse rows whose key columns are not unique, so a sibling overwrite passes the check - src/pyutilz/dev/blast_radius.py:71
- **Disposition**: RESOLVED - fixed in d4062f1: a snapshot raises when two rows have the same key (tests/test_dev_blast_radius.py::TestAKeyThatDoesNotTellTheRowsApart)
- **Verification**: CONFIRMED - reproduced: with two rows sharing key `s=1` and the first one rewritten to BAD, `diff_snapshots` returned `[]`. Lines 62 and 71 both build a plain dict comprehension over the key tuple with no length check, and `diff_snapshots` only walks dict keys, so a collapsed row cannot be reported. Raising on duplicates breaks no documented use: both docstrings describe the key as the row identity.
- **Problem**: `records_snapshot` builds `{tuple(r.get(k) for k in keys): dict(r) for r in records}`, and `sql_snapshot` does the same at blast_radius.py:62 (`out[table] = {tuple(row[c] for c in key_columns): dict(row) for row in rows}`). When the declared key is not unique, later rows overwrite earlier ones in the dict, so the earlier row disappears from the snapshot entirely. The diff then cannot see a change to it. This is the exact sibling-row class the module exists to catch.
- **Failure scenario**: verdicts `[{"sense": 1, "lemma": "a", "verdict": None}, {"sense": 1, "lemma": "b", "verdict": "x"}]`, keyed on `sense`. After a write that sets lemma "a" to "yes" and lemma "b" to "BAD", observed: `rows kept before: 1 after: 1` and `PASSED: sibling overwrite not detected` from `assert_only_target_changed(..., targets={"verdicts": [(1,)]}, allowed_columns={"verdicts": ["verdict"]})`. The check passes although a sibling row was rewritten.
- **Suggested fix**: Detect duplicate keys while building the snapshot and raise (or record a snapshot-level problem), since a key that is not unique makes the check vacuous. Alternatively key on a tuple of all columns for rows that collide. A regression test should feed two rows with the same key and assert that the snapshot or the assertion fails loudly.

### DEV-3 (P1) block_extract does not record names bound by match/case patterns, so a capture read after the block is silently not returned - src/pyutilz/dev/block_extract.py:66
- **Disposition**: RESOLVED - fixed in d4062f1: the data flow is read from a control flow graph of the function now (pyutilz.dev._name_flow), and patterns bind their names there (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names_with_a_match_statement)
- **Verification**: CONFIRMED - reproduced: `inputs ['v', 'y'] outputs ['y'] problems []`, `x` is captured by the pattern and read after the block. The visitors must be plain methods named after the node classes (never referenced on 3.8 and 3.9), so no version guard is needed.
- **Problem**: `_Events` handles `Name` nodes, but `ast.MatchAs` and `ast.MatchStar` (and `MatchMapping` rest) carry their capture name as a plain string attribute, not as an `ast.Name`. `_Events` falls through to `generic_visit` and never records a store for them. `name_events` therefore omits the binding, so `plan_extraction` does not list the captured name as an output of a block that contains the `match`. The planner reports no problem.
- **Failure scenario**: core_m.py with `def fn(v): y = None; match v: case [x, z]: y = x + z; return y, x` and the block at lines 3-5. Observed `inputs ['v', 'y'] outputs ['y'] problems []`. `x` is read after the block but is not an output, so applying the plan leaves the caller with `NameError` on `x`. The plan is accepted silently.
- **Suggested fix**: Add `visit_MatchAs`, `visit_MatchStar` and `visit_MatchMapping` to `_Events` that record a store for the capture name (and the mapping rest name), guarded for Python versions without `ast.Match`. Make `plan_extraction` refuse a block containing a `match` whose captures are read after it, if full support is not added. A regression test should plan the sample above and assert that `x` is an output.

### DEV-4 (P1) analyze_range misses an augmented assignment to an external name when the range is mid-statement - src/pyutilz/dev/freevar_analysis.py:181
- **Disposition**: RESOLVED - fixed in d4062f1: x += v is recorded as a read and a binding (tests/test_dev_module_moves.py::TestARangeInTheMiddleOfAStatement::test_an_augmented_assignment_reads_its_target)
- **Verification**: CONFIRMED - reproduced: range 3-3 gives `free_names=['i'], needs_incoming_value=[]`, range 2-3 reports `total`.
- **Problem**: In the line-range walk, `visit_AugAssign = _visit_assignment` records the target of `x += v` as a store only (the AST gives the target ctx Store). Its read of the old value is never recorded. For a name bound outside the range, the single store makes `_classify_occurrences` treat it as "assigned in range, first use is a store": it is neither reported as free nor as needing an incoming value. The whole-statement path (`_report_from_events`, via `name_events`) gets this right, so the two paths disagree.
- **Failure scenario**: core_b.py with `def f(total, xs): for i in xs: total += i; return total`. Range 3-3 (the `+=` line, mid-statement because the `for` header is outside it) gives `FreeVarReport(free_names=['i'], needs_incoming_value=[])`. `total` is missing from both lists, so an extracted helper built from this signature has no `total` parameter and raises `UnboundLocalError`. The same range analysed as whole statements (2-3) correctly reports `total` as needing an incoming value, which shows the disagreement.
- **Suggested fix**: In `_visit_assignment`, when the node is `AugAssign` and the target is a `Name`, record a load before the store (as `block_extract._Events.visit_AugAssign` does). A regression test should assert that range 3-3 of the sample reports `total` in `needs_incoming_value`, and that the two paths agree on the same range.

### DEV-5 (P1) State mode rewrites comprehension and lambda bindings to attribute targets, corrupting shared state or emitting a SyntaxError - src/pyutilz/dev/block_extract.py:689
- **Disposition**: RESOLVED - fixed in d4062f1: only uses of the variable itself are rewritten, and the result has to be the old tree with these nodes replaced (tests/test_dev_block_extract_plans.py::TestVariablesOnAnObject::test_only_the_variable_itself_is_renamed)
- **Verification**: CONFIRMED - reproduced: `_to_state` returned `'st.vals = [st.i * 2 for st.i in range(3)]\n'`. The existing state-mode test covers only attributes and keyword names.
- **Problem**: `_to_state` renames every token equal to a state name, using `_name_token_positions`. That helper skips only attribute names and call keyword names. It does not skip comprehension targets, lambda parameters or nested def parameters, so these are rewritten to attribute targets. The rewritten helper is either invalid or writes into the shared state object on every iteration.
- **Failure scenario**: observed `_to_state("vals = [i * 2 for i in range(3)]\n", {"i","vals"}, "st")` returns `'st.vals = [st.i * 2 for st.i in range(3)]\n'`. The comprehension now assigns `st.i` on every element, so the shared state attribute `i` is clobbered and left at its last value. `_to_state("f = lambda i: i + 1\n", {"i"}, "st")` returns `'f = lambda st.i: st.i + 1\n'`, which is a SyntaxError in the generated helper. A state name that is also a comprehension variable (`i`, `x`, `k` are common) is the realistic trigger.
- **Suggested fix**: Exclude names bound inside nested scopes and comprehensions (use `name_events`-style scope analysis, or refuse the state rewrite when a state name is also bound inside a comprehension, lambda or nested def in the block). A regression test should feed the two samples above and assert that the state object's attributes are unchanged and that the helper compiles.

### DEV-6 (P2) AttemptArchive assigns duplicate attempt numbers when calls run concurrently - src/pyutilz/dev/attempt_archive.py:444
- **Disposition**: RESOLVED - fixed in 3453402: the attempt number is taken before the first await; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - reproduced with three gathered `generate` calls and a store that awaits: recorded attempt numbers `3, 3, 3`.
- **Problem**: `_Archiver.keep` increments `self.attempts` at line 434 and then awaits (`store.put`, the reasoning `store.put`, and `_upstream_timings`) before building the record with `attempt_number=self.attempts` at line 444. Another concurrent call increments the same counter during those awaits, so the number read at line 444 is the latest value, not this call's own.
- **Failure scenario**: archive_provider on a fake provider with an async store that sleeps, three concurrent `generate` calls through asyncio.gather. Observed `attempt numbers: [3, 3, 3]`. The attempt log has three rows with the same attempt number, so ordering and "retry k" lookups are wrong. Any concurrent callers of one archived provider hit this (the repro uses asyncio.gather over generate).
- **Suggested fix**: Capture `n = self.attempts` immediately after the increment (before any await) and use `n` for `attempt_number`. A regression test should run three concurrent calls through a store that awaits and assert the attempt numbers are 1, 2, 3 in some order with no duplicates.

### DEV-7 (P2) DirectoryContentStore.put raises on a lone surrogate, so a successful generation is lost to the caller - src/pyutilz/dev/attempt_archive.py:166
- **Disposition**: RESOLVED - fixed in 3453402: a text with a lone surrogate is not stored and the call succeeds; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - reproduced end to end: `archive_provider(...).generate()` raised `UnicodeEncodeError` although the provider had returned its text. The fix must also cover `CallableContentStore.put` (line 211), which computes `sha256_text(text)` outside its try block, and the sink (see DEV-50).
- **Problem**: `put` computes `digest = sha256_text(text)` outside its try block, and the write uses `fh.write(text.encode("utf-8"))` inside a try that catches only `OSError`. `UnicodeEncodeError` (a ValueError) therefore escapes. The module contract says a store failure yields `None`, and `keep` does not catch store exceptions, so `_archived_generate` raises after the provider had already returned its text (attempt_archive.py:541).
- **Failure scenario**: `DirectoryContentStore(tmp).put("bad \ud800 surrogate")` observed: `put raised: UnicodeEncodeError 'utf-8' codec can't encode character '\ud800' in position 4: surrogates not allowed`. A provider answer containing a lone surrogate (possible after JSON decoding) makes the archived `generate` call raise, although the generation succeeded and was billed.
- **Suggested fix**: Catch `UnicodeEncodeError` (or `ValueError`) in `put` alongside `OSError`, log it, and return `None`, as the contract says; or encode with `errors="surrogatepass"` for the file and digest. A regression test should store a lone-surrogate text and assert that `put` returns `None` and that the archived call still returns its result.

### DEV-8 (P2) JSONL readers split records on Unicode line separators inside JSON strings and fail with JSONDecodeError - src/pyutilz/dev/persistence_sweep.py:157
- **Disposition**: RESOLVED - fixed in ebfa25b: both readers split on the line feed only; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - reproduced on both readers: `JsonlAttemptSink.read` raised `JSONDecodeError 'unexpected end of data: line 1 column 398'` on a record holding U+2028, `jsonl_records` raised at column 9. The same `splitlines` is in `file_sentinel_locations` (persistence_sweep.py:137), where the broken halves are silently skipped, so a sentinel that is JSON-escaped on such a line is reported as not persisted. Fix all three.
- **Problem**: `jsonl_records` uses `p.read_text(encoding="utf-8").splitlines()`. `str.splitlines` also breaks on U+2028, U+2029, U+0085 and the \x1c-\x1e separators. `json.dumps(..., ensure_ascii=False)` writes U+2028 raw inside a string, so one record is cut in two and the first half fails to parse. The same pattern appears in `JsonlAttemptSink.read` at attempt_archive.py:253 (`self.path.read_text(encoding="utf-8").splitlines()`), which I checked by reading only.
- **Failure scenario**: a file written as `{"id": 1, "note": "a\u2028b"}` (ensure_ascii=False) followed by `{"id": 2, "note": "plain"}`. Observed `jsonl_records raised: JSONDecodeError unexpected end of data: line 1 column 21 (char 20)`. The sentinel sweep that calls it then fails, and attempt_archive read-back fails the same way.
- **Suggested fix**: Split on "\n" only (`text.split("\n")` with blank-line skipping) in both readers. A regression test should write a record containing U+2028 and assert that both `jsonl_records` and `JsonlAttemptSink.read` return it.

### DEV-9 (P2) render_model_source emits an unparseable module when a list, dict or set default holds a non-literal element - src/pyutilz/dev/signature_models.py:297
- **Disposition**: RESOLVED - fixed in d4062f1: a default is written element by element, and one without a source form becomes Any and None wherever it stands (tests/test_dev_signature_models.py::TestDefaultsInTheSource)
- **Verification**: CONFIRMED - reproduced: compiling the rendered source of `def f(m={'m': Mode.A})` gives `SyntaxError: invalid syntax (g, line 20)`. Fix note: on Python 3.8 `ast.literal_eval('set()')` raises, so an empty-set default must be special-cased or it degrades to Any/None after the suggested change.
- **Problem**: For a list, dict or set default, the code at lines 295-297 unconditionally replaces the field with `default = f" = Field(default_factory=lambda: {p.default!r})"`, even when `_is_literal_default` already said the value has no source form (and the earlier branch has already set the annotation to Any and the default to None). The repr of an element with no literal form (an enum member, a class, an object) is written into the module as code.
- **Failure scenario**: a function `target(x=1, modes={"m": Mode.A}, levels=[object.__class__], tag="t")` with an Enum `Mode`. Observed in the generated source: `modes: Any = Field(default_factory=lambda: {'m': <Mode.A: 1>})` and `levels: Any = Field(default_factory=lambda: [<class 'type'>])`, and `compile()` reports `SyntaxError: invalid syntax (<gen>, line 21)`. The generated config module cannot be imported at all.
- **Suggested fix**: Apply the list/dict/set `default_factory` branch only when `_is_literal_default(p.default)` holds; otherwise keep the Any/None treatment and add the name to the skip-default list. A regression test should render a function with an Enum-valued dict default and assert that the output compiles.

### DEV-10 (P3) notebook_init.main() reports injection into the global namespace but writes into the module's own globals - src/pyutilz/dev/notebook_init.py:202
- **Disposition**: RESOLVED - fixed in ebfa25b: main() writes into the namespace of its caller; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - by reading. Severity lowered from P2 to P3: the comment above `main` states its purpose is `%run -m`, and there IPython executes the module in a namespace that it then merges into the user namespace, so the documented path works (the 2026-07-21 audit examined the same line and left it for that reason). Only `from pyutilz.dev.notebook_init import main; main()` injects into the wrong namespace while printing success.
- **Problem**: `init_notebook` takes the caller frame as `_this_frame.f_back` (lines 198-199) and updates its globals. When it is invoked from `main()` (line 219, `init_notebook(include_imports=True, inject_globals=True)`), the frame found is `main`'s frame, whose globals are the notebook_init module namespace. The user's notebook namespace is never updated, yet the function prints "Packages injected into global namespace" and reports success.
- **Failure scenario**: a notebook cell calls `from pyutilz.dev.notebook_init import main; main()`. Observed with the import step stubbed: stdout shows `[*] Packages injected into global namespace`; `"pd" in globals()` in the cell is `False`, and `"pd" in vars(nb)` is `True`. The packages the user expects are missing with no error.
- **Suggested fix**: Have `main()` obtain the caller's frame itself (two frames up from `main`) and pass the target namespace into `init_notebook`, or make `main()` not offer inject_globals. A regression test should call `main` from a fake caller frame and assert the caller's globals gain the packages.

### DEV-11 (P2) split_out_module moves unnamed top-level bindings such as tuple unpacking without re-exporting them - src/pyutilz/dev/freevar_analysis.py:492
- **Disposition**: RESOLVED - fixed in d4062f1: every name that a moved statement binds is given back (tests/test_dev_module_moves.py::TestWhatTravels::test_every_name_of_an_unpacking_is_given_back)
- **Verification**: CONFIRMED - reproduced by applying a split: after moving `A, B = 1, 2` a function left in the source that reads B raises `NameError: name 'B' is not defined`. See DEV-23 for the wider class (names bound inside `try` or `if`).
- **Problem**: `moved_names = list(_top_level_bodies(moved_src))` contains only names bound by a def, a class, or a single-name assignment (`_top_level_bodies` skips other statements). Every other statement in the moved range, including `A, B = 1, 2`, travels with the move, but its bindings are not added to the re-export block (line 541 uses `moved_names` only). The source then loses `A` and `B`, and existing `from source import B` imports break. No check covers this: the drift check compares only named bodies, and the module-level read check looks only at names the moved code reads.
- **Failure scenario**: core_a.py with `def f(total, xs): ...` (lines 1-4), then `A, B = 1, 2` (line 5), then `def g(): return A` (lines 6-7). `split_out_module("core_a2.py", "core_a_tgt.py", "f", "g", apply=False)` returns `['f', 'g']` with no refusal. The moved range carries `A, B = 1, 2` and g reads A, yet neither A nor B is in the re-export set, and the left-behind check does not see them (the tuple target is not in the module-level binding set). Applied, `from core_a2 import B` fails after the split.
- **Suggested fix**: Collect every name bound by statements in the moved range (tuple and starred targets included) and add them to the re-export block, or refuse the move when a non-definition statement binds a name that the source still needs. A regression test should split a range containing a tuple assignment and assert that the re-export block names both bound names.

### DEV-12 (P3) Verbose sweep logs print a fractional axis value as its truncated integer - src/pyutilz/dev/benchmarking.py:320
- **Disposition**: RESOLVED - fixed in b5c9e08: axis values are logged as they are; test tests/test_web_prefect_sweeps.py
- **Verification**: CONFIRMED - reproduced: sizes 0.25 and 0.5 are both logged as `sweep dens=0 -> a`; the divergence line prints `dens=0` too. A third site is the failed-warmup message at line 360.
- **Problem**: The verbose progress lines in `sweep_backend_crossover` (line 320: `logger.info("sweep %s=%d -> %s (%.3f ms)", ...)`) and in `_gate_size_survivors` (line 356, `%d` on `size`) use `%d`. `%d` truncates a float silently, so the log names a different size than the one measured. The grid path was fixed for the region values (F56) but not for these log lines.
- **Failure scenario**: `sweep_backend_crossover({"a": f}, [0.25, 0.5], ..., verbose=1)` logs `sweep dens=0 -> a` twice, for sizes 0.25 and 0.5.
- **Suggested fix**: Use `%s` (or `%r`) for `size` in both lines. A regression test should capture the log for a fractional size and assert the value is printed as 0.25.

### DEV-13 (P3) benchmark_algos_by_runtime with verbose 2 fails on any callable without __name__ - src/pyutilz/dev/benchmarking.py:151
- **Disposition**: RESOLVED - fixed in b5c9e08: algorithms are named through name_of; test tests/test_web_prefect_sweeps.py
- **Verification**: CONFIRMED - reproduced: `AttributeError 'functools.partial' object has no attribute '__name__'`. Correction to the text: a lambda does have `__name__`; partials and callable instances do not.
- **Problem**: The verbose report builds `mes_parts.append(f"{algo.__name__}: {min_duration:.3f} sec.")`. A `functools.partial`, a bound callable instance or a lambda stored in a list has no reliable `__name__`, so the function raises after all timings are measured, when the caller asked only for a log line.
- **Failure scenario**: `benchmark_algos_by_runtime([functools.partial(g, 1)], verbose=2)` observed: `AttributeError 'functools.partial' object has no attribute '__name__'`.
- **Suggested fix**: Use `getattr(algo, "__name__", None) or repr(algo)` (or the list index). A regression test should pass a partial with verbose=2 and assert that it returns the sorted results.

### DEV-14 (P3) apply_extraction rewrites a CRLF target file entirely with LF line endings - src/pyutilz/dev/block_extract.py:743
- **Disposition**: RESOLVED - fixed in d4062f1: each file is written with its own line ends (tests/test_dev_block_extract_plans.py::TestTheFiles::test_each_file_keeps_its_own_line_ends)
- **Verification**: CONFIRMED - reproduced: a CRLF target holds 0 CRLF and 20 LF lines after a second extraction into it.
- **Problem**: The target file is read with `read_text` (universal newlines) and written back with `_write(..., newline="\n")`. The source file keeps its own line endings (`nl` is detected for it at line 714), but the target does not, so every line of a CRLF target becomes LF. The change then shows as a whole-file diff.
- **Failure scenario**: a CRLF stages.py (4 CRLF lines) receives a helper. Observed after apply_extraction: target `CRLF: 0 bare LF: 11`; the source still has CRLF.
- **Suggested fix**: Detect the target's newline style from its raw bytes (as lines 713-714 do for the source) and write the helper and managed imports with that newline. A regression test should apply an extraction into a CRLF target and assert that the target keeps CRLF throughout.

### DEV-15 (P3) apply_extraction into an existing target without the managed-import markers fails with an opaque ValueError - src/pyutilz/dev/block_extract.py:739
- **Disposition**: RESOLVED - fixed in d4062f1: the error names the file and the two lines (tests/test_dev_block_extract_plans.py::TestTheFiles::test_a_target_without_the_marker_lines_is_named_with_them)
- **Verification**: CONFIRMED - reproduced: `ValueError 'substring not found'` on an existing target that holds only a docstring.
- **Problem**: The managed-import markers are only written when the target is created. When the target already exists without them, `tgt.index(begin)` raises a bare `ValueError: substring not found`, which does not name the file or the missing marker. The failure happens before any write, so nothing is corrupted.
- **Failure scenario**: an existing stages.py with only a docstring: `ValueError: substring not found` from block_extract.py:739.
- **Suggested fix**: Check for the markers before indexing and raise a ValueError that names the target path and the expected marker lines, or insert the markers when they are missing. A regression test should apply an extraction into a target without markers and assert the message names the file.

### DEV-16 (P3) reflow_prose silently skips a non-UTF-8 file and does not report it - src/pyutilz/dev/reflow_prose.py:456
- **Disposition**: RESOLVED - fixed in d4062f1: the file is read in the encoding that it declares; one that cannot be decoded is named and counted (tests/dev/test_reflow_prose.py::TestTheFileAsItIs::test_another_encoding_is_read_and_written_again, tests/dev/test_reflow_prose.py::TestTheFileAsItIs::test_a_file_that_cannot_be_decoded_is_named_and_counted)
- **Verification**: CONFIRMED - reproduced: a cp1251 file with a coding cookie prints only `0 file(s) changed`, exit code 0. `tokenize.detect_encoding` would let the tool process such a file instead of only reporting it.
- **Problem**: In `main`, `text = raw.decode("utf-8")` is wrapped in `except UnicodeDecodeError: continue` with no message. The file is neither rewrapped nor listed in the "left alone" stderr output, and the final count does not mention it. A Python source with a legacy `# -*- coding: cp1251 -*-` header is therefore silently not checked. Not reproduced; by reading.
- **Failure scenario**: a cp1251 source file under the walked directory reports nothing and is not counted in the summary line.
- **Suggested fix**: Write a `left alone <file>: not UTF-8` line to stderr and count skipped files in the summary. A regression test should feed a cp1251 file and assert that the warning is written.

### DEV-17 (P3) written_files applies no suffix filter to a single file passed explicitly - src/pyutilz/dev/persistence_sweep.py:98
- **Disposition**: RESOLVED - fixed in ebfa25b: the suffix list applies to a single file too; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - reproduced: `written_files([dm2/data.bin])` returned the .bin path.
- **Problem**: The docstring says "Every file with one of suffixes under each root (a directory or a single file)". The code is `if path.is_file(): out.append(path)`, so a single file is always included whatever its suffix, while directories are filtered. Not reproduced; by reading.
- **Failure scenario**: `written_files(["store/data.bin"])` returns the .bin file although ".bin" is not in the suffix list.
- **Suggested fix**: Apply the suffix test to single files too, or document that explicit files bypass the filter. A regression test should pass a single file with an unlisted suffix and assert the chosen behaviour.

### DEV-18 (P3) Top-level body comparison splits lines with str.splitlines while the AST counts them differently - src/pyutilz/dev/freevar_analysis.py:364
- **Disposition**: RESOLVED - fixed in d4062f1: lines are counted by line feeds only (tests/test_dev_module_moves.py::TestTheFiles::test_line_ends_and_a_form_feed)
- **Verification**: CONFIRMED - reproduced: a module with a form feed between definitions is refused with `1 body/bodies changed during the move (f)`. The same `splitlines` in block_extract silently moves the wrong lines, see DEV-31.
- **Problem**: `_top_level_bodies` takes `lines = src.splitlines()` and slices bodies by AST line numbers. `splitlines` also breaks on form feeds, U+2028 and similar characters, which the Python tokenizer does not treat as newlines. `split_out_module` builds its moved text with `flat.split("\n")` (line 481), so the two line numberings disagree on such a file. The result is a false "body changed during the move" refusal, or a wrong comparison window. Not reproduced; by reading. This is the same defect class as 2026-09-03 F61 in code_audit/_base.py.
- **Failure scenario**: a module with a form feed line between two definitions causes the byte-identity check to compare shifted windows and refuse a valid split.
- **Suggested fix**: Use `src.split("\n")` in `_top_level_bodies`, matching the line numbering the AST and `split_out_module` use. A regression test should split a module containing a form feed and assert that the split succeeds.

### DEV-19 (P3) A bare annotation `x: int` is recorded as a binding, so block_extract may return a name that is never assigned - src/pyutilz/dev/block_extract.py:89
- **Disposition**: RESOLVED - fixed in d4062f1: a bare annotation binds nothing (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names)
- **Verification**: CONFIRMED - the defect is real, the scenario given is not a regression (there the original code raises too). Working scenario, observed: `x = 5; x: int; y = x + 1; return y` with the last two statements before the return extracted plans `inputs [] outputs ['y'] problems []`; the annotation counts as the first store of x, so x is not passed and the helper raises `UnboundLocalError: cannot access local variable 'x'`. The regression test should use this sample.
- **Problem**: `_assign` visits the target of an `AnnAssign` even when `node.value is None`. A bare annotation does not bind the name at runtime, but `name_events` records a store, so the name can be planned as an output. The helper then does `return x` and raises `UnboundLocalError`. Not reproduced; by reading.
- **Failure scenario**: a block containing only `x: int` with `x` read after the block, and no other binding, is planned as returning `x`.
- **Suggested fix**: Skip the target visit for `AnnAssign` nodes whose value is None (the name is declared, not bound), keeping the annotation visit. A regression test should plan a block with a bare annotation and assert that the name is not an output.

### DEV-20 (P3) A consumer that stops a streamed archive early is recorded as an error attempt - src/pyutilz/dev/attempt_archive.py:566
- **Disposition**: RESOLVED - fixed in 3453402: a stream stopped by its consumer is recorded as stopped, without an error; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - reproduced: `async for c in g: break` then `aclose()` records `(1, 'truncated', 'GeneratorExit: ')`. The same applies to a cancelled call (`CancelledError` on a buffered generate). A fix needs a new member in OUTCOMES, and readers that filter on `truncated` must be checked.
- **Problem**: `_archived_stream` catches `BaseException` at line 566 and stores it as `failure`. When the consumer breaks out of `async for` and the generator is closed, `GeneratorExit` is recorded through `_Archiver.keep`, which produces outcome "truncated" (text present) or "error" (no text) with error text "GeneratorExit: ". A normal early stop becomes a failed attempt in the log. Not reproduced; by reading.
- **Failure scenario**: a caller takes the first chunk and breaks; the attempt is logged with outcome "truncated" and error "GeneratorExit: ".
- **Suggested fix**: Treat `GeneratorExit` (and a clean consumer stop) as an accepted-partial outcome, or record it with its own outcome instead of an error. A regression test should break out of a stream after one chunk and assert the recorded outcome is not "error".

### DEV-21 (P1) block_extract does not return a loop-carried value that only the block itself reads - src/pyutilz/dev/block_extract.py:486
- **Disposition**: RESOLVED - fixed in d4062f1: the data flow is read from a control flow graph of the function now (pyutilz.dev._name_flow), so the next pass of the loop is a later reader (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names)
- **Verification**: CONFIRMED - planned `inputs ['count', 'log'] outputs [] problems []`; the function returned `[1, 2, 3]` before and `[1, 1, 1]` after. (found by the verifier)
- **Problem**: For a block inside a loop, `after` is `outside`, that is the events outside the block only: `read_after = {n for _, k, n in after if k == "load"}`. The next iteration of the block is also a later reader of what the block binds, but its reads are block events and are not counted. A counter or running total that lives only in the block is an input and is never an output.
- **Failure scenario**: `count = 0; for x in xs: count += 1; log.append(count)` with the two body lines extracted. The helper receives count = 0 on every iteration. No problem is reported and nothing raises; the refactored function returns wrong numbers.
- **Suggested fix**: When `in_loop`, add to `read_after` the names the block needs on entry (loads that precede the block's own store, that is `plan.inputs`). Regression test: extract the sample and compare the results before and after.

### DEV-22 (P1) A multi-line string literal inside the moved block has its contents changed - src/pyutilz/dev/block_extract.py:717
- **Disposition**: RESOLVED - fixed in d4062f1: lines that begin inside a string stay as they are, and the statements of the helper are compared with those of the block (tests/test_dev_block_extract_plans.py::TestTheTextOfTheHelper::test_a_text_over_several_lines_keeps_its_value)
- **Verification**: CONFIRMED - a triple-quoted value was `'one\n              two\n                 three'` before and `'one\n      two\n         three'` after the extraction. With string content at column 0 the result is `IndentationError: unexpected indent`. (found by the verifier)
- **Problem**: The block is moved with `body = textwrap.dedent(text)` and `textwrap.indent(body, "    ")` (line 732). Both work on physical lines, so the continuation lines of a triple-quoted string are re-indented with the code. If one of them starts at column 0, dedent removes nothing and the helper is not valid Python.
- **Failure scenario**: A block that holds a SQL text, a prompt template or an expected-output literal. The string value changes silently.
- **Suggested fix**: Take the token positions of multi-line strings (as reflow_prose does) and shift only lines that do not start inside a string, or refuse the block. After writing, compare the AST of the moved statements with the original. Regression test: a block with an indented triple-quoted string keeps its value.

### DEV-23 (P1) split_out_module neither carries nor refuses names bound inside a top-level try or if - src/pyutilz/dev/freevar_analysis.py:397
- **Disposition**: RESOLVED - fixed in d4062f1: an import guard is copied, anything else that a branch binds is refused with its name (tests/test_dev_module_moves.py::TestWhatTravels::test_an_import_guard_comes_along_and_stays, tests/test_dev_module_moves.py::test_the_reason_of_a_refusal)
- **Verification**: CONFIRMED - moved a function that uses `fastjson`, bound by a top-level `try: import ... except ImportError: ... = None`; the split was accepted and the call raised `NameError: name 'fastjson' is not defined`. (found by the verifier)
- **Problem**: `_module_level_bindings` looks at direct children of the module only (`for node in tree.body`: named defs, Assign with Name targets, AnnAssign), and `import_spans` takes only direct Import and ImportFrom nodes. An optional-dependency guard, a `TYPE_CHECKING` block or a version switch binds names that are invisible to both. The docstring of the generated module says the range "was checked to read no module-level name left behind", which is then false.
- **Failure scenario**: Split any module that has the usual optional import guard. The new module imports cleanly and fails on the first call of the moved function.
- **Suggested fix**: Collect module-level stores with the scope-aware `name_events(tree.body)` instead of three node types, and treat each such name as left behind (refuse or back-import). This also fixes the tuple case of DEV-11 on the reading side. Regression test: a module with an optional import guard is refused, or the split module runs.

### DEV-24 (P1) split_out_module splits rebindable module state from its readers without refusing - src/pyutilz/dev/freevar_analysis.py:516
- **Disposition**: RESOLVED - fixed in d4062f1: state behind global moves with everybody who uses it or not at all (tests/test_dev_module_moves.py::test_the_reason_of_a_refusal)
- **Verification**: CONFIRMED - (a) moved `def bump(): global _N; _N += 1` while `_N` stayed: accepted, call raises `NameError: name '_N' is not defined`; (b) moved `_N` and `bump` while `get()` stayed: `bump(); get()` returned 0, it returned 1 before. (found by the verifier)
- **Problem**: The left-behind check asks only which names the range reads (`report.all_dependency_names()`), and `global _N` followed by an augmented assignment is recorded as a store. In the other direction, a moved name is re-exported by value (`from .target import (_N as _N)`), so a rebind in the new module is invisible to code that stayed in the source.
- **Failure scenario**: A module-level cache flag, counter or lazily created client with a setter and a getter split across the two files. Case (b) is silent.
- **Suggested fix**: Refuse the move when a moved function declares a `global` whose name stays behind, and when a moved name is declared `global` by any function in either half that ends up on the other side. Regression test: both layouts are refused with the name in the message.

### DEV-25 (P1) carve_by_name copies the module header into the sibling, so module state exists twice - src/pyutilz/dev/carve_by_name.py:89
- **Disposition**: RESOLVED - fixed in d4062f1: only imports and the logger are repeated; everything else exists once (tests/test_dev_module_moves.py::TestWhatTravels::test_one_registry_for_both_modules, tests/test_dev_module_moves.py::test_the_reason_of_a_refusal)
- **Verification**: CONFIRMED - carved `bump` out of a module with `_N = 0` above the first def and `get()` left in place; after `bump()`, `get()` returned 0 (1 before the carve). (found by the verifier)
- **Problem**: `header = "\n".join(lines[doc_end : first_def - 1])` copies everything between the docstring and the first definition, not only the imports. Assignments there (counters, registries, caches, locks, `logger`) are executed again in the sibling and also stay in the source. A dependency found by `_loaded_names` in that area is moved and copied. The module docstring names "exactly one place to land" for a moved name as a design goal, which this breaks.
- **Failure scenario**: A registry or cache dict declared above the first function, written by carved functions and read by the ones that stay: the two halves use different objects, with no error.
- **Suggested fix**: Copy only import statements (and `if TYPE_CHECKING` or import guards) from the header. A header assignment that the moved code reads must move with it and be imported back, or the carve must be refused when a function rebinds it through `global`. Regression test: a header-level dict filled by a carved function is visible to a function that stayed.

### DEV-26 (P1) The CI log analyzer drops failures whose test id contains a space or whose line is coloured - src/pyutilz/dev/ci_log_analyzer.py:35
- **Disposition**: RESOLVED - fixed in d4062f1: the id is read to its end and colours are taken away first (tests/test_dev_ci_log_analyzer.py::TestFailureParsing::test_every_way_to_name_a_test_is_understood)
- **Verification**: CONFIRMED - `_FAILED_RE.match` returned None for a pytest FAILED line whose parametrised id contains a space (`[a b]`) and for the same line with ANSI colour codes; the plain id matched. (found by the verifier)
- **Problem**: The pattern is `^(?P<kind>FAILED|ERROR)\s+(?P<nodeid>\S+)(?:\s*-\s*(?P<reason>.*))?$`. A parametrized id built from a string with a space is not one `\S+` run, and the `$` then rejects the whole line. Colour codes (pytest `--color=yes`, FORCE_COLOR) precede the word FAILED. The unmatched line is not counted anywhere.
- **Failure scenario**: A run whose only failing test is parametrized with a phrase is rendered as `=== Failures (0 distinct) ===` and `(none)`, although the job failed. The reader concludes that no test failed.
- **Suggested fix**: Strip ANSI sequences before matching and take the node id lazily up to ` - ` or the end of the line (`(?P<nodeid>\S+?(?:\[.*?\])?)(?:\s+-\s+(?P<reason>.*))?$`, with care for `] - ` inside the id). Require `::` or `.py` in the id so that ordinary `ERROR something` lines do not become failures. Regression test: both lines above produce an entry.

### DEV-27 (P1) initialize_function_log stores the caller's parameters without redaction - src/pyutilz/dev/logginglib.py:207
- **Disposition**: RESOLVED - initialize_function_log redacts the parameters it reads from the frame and moves the session variables. tests/dev/test_logginglib_calls.py::TestInitializeFunctionLog.
- **Verification**: CONFIRMED - called from `fn(user, password)`: `parameters` is `{'user': 'bob', 'password': 'hunter2secret'}`. (found by the verifier) <!-- pragma: allowlist secret -->
- **Problem**: `results_log["parameters"] = params` writes the raw caller locals. The decorator path `logged` passes the same data through `_redact_parameters` (line 437) because, as its comment says, any credential argument was otherwise written verbatim to the log table. The function-call variant of the same feature ends in the same `finalize_function_log`, which inserts the row in the database or prints it. 2026-09-03 F04 fixed only the decorator.
- **Failure scenario**: A function with a `password=`, `token=` or DSN argument that calls `initialize_function_log()` and later `finalize_function_log(log, db_path=...)` persists the secret in clear text.
- **Suggested fix**: Apply `_redact_parameters` here as well and drop the session variables the way `_fill_call_header` does. Regression test: the sample above must not contain the password in `repr(log)`.

### DEV-28 (P1) logged() records a positional credential in the clear because positional arguments are keyed by index - src/pyutilz/dev/logginglib.py:423
- **Disposition**: RESOLVED - Positional arguments keep their index as the key, and the signature gives the name for the redaction. TestCredentialsByNameOfTheParameter.
- **Verification**: CONFIRMED - `login("bob", "hunter2secret")` is logged as `{0: 'bob', 1: 'hunter2secret'}`; the keyword call gives `{'password': 'hu***et'}`. (found by the verifier) <!-- pragma: allowlist secret -->
- **Problem**: `_call_params` builds `{i: val for i, val in enumerate(args)}`, and `_redact_parameters` applies the name rule only when `isinstance(key, str)`. The parameter name is known to the decorator (`inspect.signature(func)`) but is not used, so the result depends on the call style.
- **Failure scenario**: Any decorated function called as `connect(host, user, password)` writes the password to the log table. A password has no recognisable shape, so the content scrubber does not catch it.
- **Suggested fix**: Bind the arguments with `inspect.signature(func).bind_partial(*args, **kwargs)` and log them under their names (falling back to the index on a binding error). If the integer keys must stay for existing rows, use the names only for the redaction decision. Regression test: a positional password is masked.

### DEV-29 (P2) block_extract misses a walrus target bound inside a comprehension - src/pyutilz/dev/block_extract.py:176
- **Disposition**: RESOLVED - fixed in d4062f1: a walrus in a comprehension binds in the function (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names)
- **Verification**: CONFIRMED - `ok = any((hit := x) > 3 for x in xs)` planned with outputs `['ok']`; the function returned `(True, 5)` before and `(True, None)` after. (found by the verifier)
- **Problem**: `_comprehension` sends the element, conditions and later iterables through `_free_of`, which keeps only the loads that are not bound inside. A `:=` target in a comprehension binds in the enclosing function, but is treated as local to the comprehension.
- **Failure scenario**: The `any((match := ...) for ...)` idiom inside a block, with `match` read after it: a wrong value when the name was initialised before the block, NameError otherwise.
- **Suggested fix**: In `_comprehension`, record a store in the outer event list for every NamedExpr found in the comprehension parts (not below a nested lambda). Regression test: the sample keeps its result.

### DEV-30 (P2) A module-level name that shadows a builtin is neither imported into the helper nor refused - src/pyutilz/dev/block_extract.py:578
- **Disposition**: RESOLVED - fixed in d4062f1: a name of the module is looked up before the built-in ones, in both tools (tests/test_dev_block_extract_plans.py::TestTheTextOfTheHelper::test_a_name_of_the_module_that_is_also_a_builtin_comes_from_the_module, tests/test_dev_module_moves.py::test_the_reason_of_a_refusal)
- **Verification**: CONFIRMED - with a module-level `def round(x): return 'mine'` the block returned `'mine'` before and `2` after. The same exclusion in `split_out_module` (freevar_analysis.py:518) let a function that reads a module-level `print` move without it. (found by the verifier)
- **Problem**: `plan.module_names` filters with `not hasattr(builtins, n)`, and the left-behind check does the same. A name that the module itself binds is not the builtin, whatever it is called.
- **Failure scenario**: Modules that define or import their own `open`, `round`, `print`, `input` or `compile` (for example `from io import open`). The moved code silently calls the builtin.
- **Suggested fix**: Drop the builtins condition: both expressions already require the name to be in the module's own bindings. Regression test: the sample keeps its result.

### DEV-31 (P2) apply_extraction moves the wrong lines when the file contains a form feed or another Unicode line separator - src/pyutilz/dev/block_extract.py:715
- **Disposition**: RESOLVED - fixed in d4062f1: lines are counted as the parser counts them (tests/test_dev_block_extract_plans.py::TestTheTextOfTheHelper::test_the_block_below_a_form_feed_is_the_one_that_was_planned)
- **Verification**: CONFIRMED - with a form feed above the function the plan named `b = a + 1`, the tool moved `a = 1`, and the rewritten function raised NameError. (found by the verifier)
- **Problem**: `lines = src.splitlines(keepends=True)` also splits on `\f`, `\v`, `\x1c` to `\x1e`, U+0085, U+2028 and U+2029, while the plan's line numbers come from the AST. Every line after such a character is shifted. `_elif_ids` (line 563), `rename_in_function` (line 644) and `_to_state` (line 687) use the same call. In freevar_analysis the effect is a refusal (DEV-18), here the source file is rewritten wrongly.
- **Failure scenario**: Any source with a page-break character, which is common in older GNU-style modules, or a U+2028 inside a string.
- **Suggested fix**: Use one helper that splits on `\n` only (`src.split("\n")` with the terminator put back) in all four places. Regression test: extract a block below a form feed.

### DEV-32 (P2) A closure defined before the block silently keeps the old value of a name the block rebinds - src/pyutilz/dev/block_extract.py:486
- **Disposition**: RESOLVED - fixed in d4062f1: refused with the name (tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_the_reason)
- **Verification**: CONFIRMED - result 2 before and 1 after, `problems []`. (found by the verifier)
- **Problem**: A nested function's free reads are recorded at the line of its `def`. When the closure is defined before the block and called after it, `read_after` holds no read of the rebound name, so the name is not returned and the closure sees the outer, stale variable.
- **Failure scenario**: `n = 1; get = lambda: n`, then the block `n = 2; print(n)`, then `return get()`.
- **Suggested fix**: Collect names read by closures anywhere in the function and treat them as read after the block (rename_in_function already refuses on closures and can share the helper). Regression test: the sample returns 2 or is refused.

### DEV-33 (P2) Control flow that cannot live in a helper is accepted and written as a SyntaxError - src/pyutilz/dev/block_extract.py:299
- **Disposition**: RESOLVED - fixed in d4062f1: all four are refused, and both files are compiled before anything is written (tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_the_reason)
- **Verification**: CONFIRMED - four accepted plans (`problems []`) gave helpers that do not compile: a range ending in `continue` ('continue' not properly in loop), `for ... else: break`, a block with `async for` ('async for' outside async function), and a nested def with `nonlocal total` (no binding for nonlocal 'total' found). (found by the verifier)
- **Problem**: `_control_problems` tests the children of each statement; for the statements themselves only `ast.Return` is checked, so a top-level Break or Continue passes. `in_loop` is also set for the `orelse` of a loop, where break refers to the outer loop. AsyncFor and AsyncWith are not in the refused types although Await is. A nested scope is skipped as a whole, so its `nonlocal` is not seen, while `visit_Global` states that such a block "is refused elsewhere".
- **Failure scenario**: All four shapes are ordinary code. Both files are already written when the error shows up on import.
- **Suggested fix**: Check the statement itself as well as its children, walk `orelse` with the outer flag, refuse AsyncFor and AsyncWith, and refuse a nested `nonlocal` whose name is bound in the enclosing function. As a general net, compile the new source and target text before any write. Regression test: one refusal per shape.

### DEV-34 (P2) A range that starts on a blank line or ends on an unterminated last line leaves a broken file on disk - src/pyutilz/dev/block_extract.py:744
- **Disposition**: RESOLVED - fixed in d4062f1: the call takes the indentation of the first statement, and a missing last line end is added (tests/test_dev_block_extract_plans.py::TestTheTextOfTheHelper::test_a_range_that_begins_with_an_empty_line, tests/test_dev_block_extract_plans.py::TestTheTextOfTheHelper::test_a_last_line_without_a_line_end)
- **Verification**: CONFIRMED - start on a blank line: the call is written at column 0 and the source raises IndentationError; block on a last line without a newline: the helper contains `n += 1    return n` (SyntaxError). (found by the verifier)
- **Problem**: The indent of the call is taken from the first line of the range (`first = lines[plan.start - 1]`), but `_find_block` accepts ranges that start on comment or blank lines. `helper_src` appends the return statement directly after the body and assumes that it ends with a newline.
- **Failure scenario**: A range selected with its leading blank line, or a function at the end of a file without a final newline.
- **Suggested fix**: Take the indent from the first planned statement and add the missing newline to the body. Parse both results before writing. Regression test: both ranges give importable files.

### DEV-35 (P2) `del name` in the block is not treated as needing the name - src/pyutilz/dev/block_extract.py:199
- **Disposition**: RESOLVED - fixed in d4062f1: the name is an input, and refused when somebody reads it later (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names, tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_the_reason)
- **Verification**: CONFIRMED - a block with `del big`, where big is bound before it, planned without big as an input; the helper raised UnboundLocalError. (found by the verifier)
- **Problem**: `visit_Delete` records a store only. Deleting a name requires it to be bound, and in a helper it deletes only the parameter, never the caller's variable, so the memory the caller wanted to free stays referenced.
- **Failure scenario**: The usual `del frame` between two stages of a long function.
- **Suggested fix**: Refuse a block that deletes a name bound outside it (or record a load and then a store, and document that the caller keeps its reference). Regression test: the sample is refused or runs.

### DEV-36 (P2) Planning any block after a match statement crashes with AttributeError - src/pyutilz/dev/block_extract.py:268
- **Disposition**: RESOLVED - fixed in d4062f1: fixed with DEV-3; a range after a match and one inside a case are planned (tests/test_dev_block_extract_plans.py::TestWhatGoesInAndOut::test_the_names_with_a_match_statement)
- **Verification**: CONFIRMED - `AttributeError: 'match_case' object has no attribute 'lineno'` on Python 3.11. (found by the verifier)
- **Problem**: `owned = node is fn or (node.lineno <= start and end <= node.end_lineno)` is evaluated for every node with a statement body. `ast.match_case` has a body but no position attributes.
- **Failure scenario**: A function with a `match` in front of or around the requested range.
- **Suggested fix**: Use the position of the first and last statement of the body when the node has none. Regression test: plan a range after a match and one inside a case.

### DEV-37 (P2) State mode leaves names inside f-strings unrewritten on Python 3.11 and older - src/pyutilz/dev/block_extract.py:663
- **Disposition**: RESOLVED - fixed in d4062f1: replaced from Python 3.12 on, refused before (tests/test_dev_block_extract_plans.py::TestVariablesOnAnObject::test_a_name_in_an_f_string_is_replaced_or_refused)
- **Verification**: CONFIRMED - with `total` as a state name the helper holds `msg = f'{total}'` while `total` is not a parameter, so it raises NameError (Python 3.11.x). (found by the verifier)
- **Problem**: `_name_token_positions` works on tokens. Before Python 3.12 an f-string is one STRING token, so the names in it are not seen. `rename_in_function` checks for this and refuses; `_to_state` does not.
- **Failure scenario**: Any block with an f-string over a state variable, on 3.8 to 3.11, which is most of the supported range.
- **Suggested fix**: Refuse, as `rename_in_function` does, when a state name is loaded inside a JoinedStr of the block, or rewrite through the AST positions. Regression test: an f-string over a state name is refused or rewritten.

### DEV-38 (P2) Methods that use private attributes or zero-argument super() break when moved to a module-level helper - src/pyutilz/dev/block_extract.py:732
- **Disposition**: RESOLVED - fixed in d4062f1: both are refused (tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_the_reason)
- **Verification**: CONFIRMED - a block with `self.__c` gave `AttributeError: 'A' object has no attribute '__c'`; a block with `super().m()` gave `RuntimeError: super(): no arguments`. Both plans reported `problems []`. (found by the verifier)
- **Problem**: The helper is always a module-level function. Name mangling and the implicit `__class__` cell exist only inside a class body, and the planner checks neither.
- **Failure scenario**: Extracting from a method of a class with double-underscore attributes.
- **Suggested fix**: Report a problem when the enclosing scope is a class and the block holds an identifier that starts with two underscores and does not end with them, or a bare `super()` or `__class__`. Regression test: both are refused.

### DEV-39 (P2) apply_extraction does not check that the file still matches the plan or that the helper name is free - src/pyutilz/dev/block_extract.py:712
- **Disposition**: RESOLVED - fixed in d4062f1: the plan holds the text that it was made for, and a taken name is refused (tests/test_dev_block_extract_plans.py::TestTheFiles::test_a_plan_of_an_older_text_is_refused, tests/test_dev_block_extract_plans.py::TestTheFiles::test_a_helper_name_that_is_taken_is_refused)
- **Verification**: CONFIRMED - with two plans made up front, the second one moved `e = d + 1` instead of its own statement after the first extraction had shifted the lines; two extractions with the same helper name gave a target where the second def shadows the first (`f()` returned 2, it was 1). (found by the verifier)
- **Problem**: The plan carries line numbers only. `apply_extraction` reads the file again and cuts `lines[plan.start - 1 : plan.end]` without comparing it to what was analysed. It appends `def {helper}` without looking for an existing definition in the target.
- **Failure scenario**: Planning all stages of a long function and applying them in a loop, the natural way to use the two functions.
- **Suggested fix**: Store a hash (or the text) of the planned lines in ExtractionPlan and raise when it differs; raise when the target already binds the helper name. Regression test: both cases raise before any write.

### DEV-40 (P2) split_out_module overwrites an existing target file - src/pyutilz/dev/freevar_analysis.py:552
- **Disposition**: RESOLVED - fixed in d4062f1: FileExistsError, and nothing is written (tests/test_dev_module_moves.py::TestTheFiles::test_an_existing_target_is_left_alone)
- **Verification**: CONFIRMED - an existing target holding other code was replaced, its content was lost and nothing was reported. (found by the verifier)
- **Problem**: `with open(target, "w", ...)` runs without an existence check. The sibling tool carve_by_name refuses in the same situation (`already exists; refusing to overwrite it`).
- **Failure scenario**: A second split with the name of a module that already exists destroys that module; uncommitted work in it cannot be recovered.
- **Suggested fix**: Raise FileExistsError when the target exists, before any write. Regression test: an existing target is left untouched.

### DEV-41 (P2) split_out_module removes an import located in the moved range from the source - src/pyutilz/dev/freevar_analysis.py:492
- **Disposition**: RESOLVED - fixed in d4062f1: an import in the range stays in the source and is repeated in the new module once (tests/test_dev_module_moves.py::TestWhatTravels::test_an_import_in_the_range_stays_in_the_source_too)
- **Verification**: CONFIRMED - with `import math` between two moved functions, a function that stayed raised `NameError: name 'math' is not defined`. (found by the verifier)
- **Problem**: The moved range is cut out as text. Imports in it are copied to the new module, but `moved_names` and the re-export hold only defs, classes and single-name assignments, so the source loses the import. The new module also gets the import twice.
- **Failure scenario**: A module with a late import (to avoid a cycle, or below a section comment) inside the moved range.
- **Suggested fix**: Keep import statements of the range in the source, or refuse. Regression test: the remaining function still runs.

### DEV-42 (P2) carve_by_name produces modules that fail for late imports, tuple assignments and early module-level calls - src/pyutilz/dev/carve_by_name.py:40
- **Disposition**: RESOLVED - fixed in d4062f1: both tools use one engine now (pyutilz.dev._module_move) (tests/test_dev_module_moves.py::TestWhatTravels::test_modules_of_ordinary_shape)
- **Verification**: CONFIRMED - import below the first def used by a carved function: NameError 'math'; carved function reading `A` from `A, B = 1, 2`: NameError 'A'; `X = _h()` placed above the first remaining def: NameError while importing the source; all functions carved: `ValueError: min() arg is an empty sequence`. (found by the verifier)
- **Problem**: `_top_level_definitions` knows only defs and single-name assignments, and names it does not know are ignored without a message. The import block goes directly before the first remaining definition (line 100), which can be below a module-level statement that uses a moved name. The same `min()` has no default.
- **Failure scenario**: Modules of ordinary shape. Only parsing is checked (`ast.parse`), so the tool reports success.
- **Suggested fix**: After collecting the moved set, compute the module-level names read by the moved code that are not moved, not imported by the header and not builtins, and refuse with the list. Insert the import block above the first statement that uses a moved name. Regression test: one case per shape.

### DEV-43 (P2) The generated config module cannot be imported when an annotation comes from numpy.typing - src/pyutilz/dev/signature_models.py:235
- **Disposition**: RESOLVED - fixed in d4062f1: the prefix is taken away only where it is the module, and an annotation that means nothing with the imports of the file is written as Any (tests/test_dev_signature_models.py::TestAnnotationsInTheSource)
- **Verification**: CONFIRMED - for `x: npt.ArrayLike` the rendered source contains `import numpy.__array_like` and `import numpy.__nested_sequence` and executing it raises `ModuleNotFoundError: No module named 'numpy.__array_like'`. (found by the verifier)
- **Problem**: `text.replace("typing.", "")` is not anchored, so `numpy._typing._array_like` becomes `numpy.__array_like`. The import list is then built from the damaged names. The docstring promises that "the generated file always imports".
- **Failure scenario**: Any function annotated with `npt.ArrayLike` or `npt.NDArray` and rendered without `allowed_modules`.
- **Suggested fix**: Use `re.sub(r"(?<![\w.])typing\.", "", text)`, and import the rendered module in a test. Regression test: render a function with `npt.ArrayLike` and execute the source.

### DEV-44 (P2) signature_models --check without -o reports success without checking anything - src/pyutilz/dev/signature_models.py:368
- **Disposition**: RESOLVED - fixed in d4062f1: it is an error of the command line, and the file names the whole command (tests/test_dev_signature_models.py::TestTheCommandLine)
- **Verification**: CONFIRMED - `main(["json:dumps", "--check"])` returned 0 and printed the generated source. (found by the verifier)
- **Problem**: The `args.out is None` branch returns 0 before `args.check` is looked at. The help text says "with -o", but the parser does not enforce it.
- **Failure scenario**: A CI step written as `python -m pyutilz.dev.signature_models pkg:Cls --check` is always green, whatever the state of the file.
- **Suggested fix**: Call `parser.error("--check needs -o")`. The regenerate hint at line 312 also omits `--exclude` and `-o`, so following it rewrites a different model. Regression test: the call exits with a non-zero code.

### DEV-45 (P2) model_from_signature with a base silently drops frozen and extra=forbid - src/pyutilz/dev/signature_models.py:169
- **Disposition**: RESOLVED - fixed in d4062f1: the settings come with a class between the base and the model (tests/test_dev_signature_models.py::test_a_model_with_a_base_is_as_strict_as_one_without)
- **Verification**: CONFIRMED - with `base=Base` (a plain BaseModel) the model accepted `zzz=2` and an attribute assignment; its `model_config` is empty. (found by the verifier)
- **Problem**: `{"__config__": config} if base is None else {"__base__": base}`: pydantic does not accept both, so the config is discarded, including the caller's explicit `frozen` argument. The docstring promises strictness without this exception.
- **Failure scenario**: A caller adds a shared base with helper methods; from then on a misspelled parameter name is accepted silently, which is what the module exists to prevent.
- **Suggested fix**: Create an intermediate class `type("_Strict", (base,), {"model_config": config})` and pass it as the base. Regression test: an unknown key raises with a base.

### DEV-46 (P2) Backends that return a namedtuple are dropped from every sweep - src/pyutilz/dev/benchmarking.py:396
- **Disposition**: RESOLVED - fixed in b5c9e08: named tuples are rebuilt item by item; test tests/test_web_prefect_sweeps.py
- **Verification**: CONFIRMED - `_to_host(NT(1, 2))` raised `TypeError: NT.__new__() missing 1 required positional argument: 'b'`; line 742 has the same expression. (found by the verifier)
- **Problem**: `type(x)(_to_host(v) for v in x)` calls the constructor with one generator. A namedtuple needs separate arguments. The sweep treats the exception as a failed variant, so with verbose=0 the caller sees only missing regions.
- **Failure scenario**: A kernel that returns a namedtuple result under `sweep_backend_grid`: all its cells are skipped and no tuning is stored.
- **Suggested fix**: Use `type(x)(*items)` when the type has `_fields`, in both functions. Regression test: a namedtuple passes through both helpers.

### DEV-47 (P2) The equivalence gate ignores the imaginary part of complex outputs - src/pyutilz/dev/benchmarking.py:180
- **Disposition**: RESOLVED - fixed in b5c9e08: complex outputs are compared in both parts; test tests/test_web_prefect_sweeps.py
- **Verification**: CONFIRMED - `_output_vector(np.array([1+2j]))` returned `[1.]`; a sweep of a reference giving `1+2j` and a variant giving `1-9j` logged no divergence and reported `max_abs_diff 0.0`. (found by the verifier)
- **Problem**: `np.asarray(x, dtype=np.float64)` discards the imaginary part with only a ComplexWarning, so a variant that differs only there passes and can win.
- **Failure scenario**: FFT or spectral kernels: a wrong sign or a conjugated result is selected as the fastest backend.
- **Suggested fix**: When the array is complex, view it as pairs of floats (`np.ascontiguousarray(a.astype(np.complex128)).view(np.float64)`) in both branches. Regression test: the sample variant is rejected.

### DEV-48 (P2) diff_snapshots misses a type change and reports an unchanged NaN - src/pyutilz/dev/blast_radius.py:113
- **Disposition**: RESOLVED - fixed in d4062f1: one comparison for both tools (pyutilz.dev._same_value) (tests/test_dev_blast_radius.py::TestWhatCountsAsAnotherValue)
- **Verification**: CONFIRMED - `0` to `False` gave `[]`; an untouched NaN gave `Change(t 1 changed {'a': (nan, nan)})`. (found by the verifier)
- **Problem**: The comparison is `a.get(c) != b.get(c)`. In Python `0 == False` and `1 == True == 1.0`, so a write that turns a number into a boolean in a JSON store is invisible; `records_holding` in persistence_sweep separates these on purpose. NaN differs from itself, so every row with a NaN is a violation. A column that is absent and one that is None are equal too.
- **Failure scenario**: A write path that stores True over a count of 1 in a neighbouring row passes the check. A table with a NaN score fails it every time.
- **Suggested fix**: Compare with a helper: both NaN counts as equal, a bool against a non-bool counts as different, and an absent key uses a sentinel. Regression test: one case for each.

### DEV-49 (P2) logged() on an async function records a zero duration and no error - src/pyutilz/dev/logginglib.py:492
- **Disposition**: RESOLVED - An async def function gets an async wrapper that covers the whole run, its error and a cancellation. TestCoroutines.
- **Verification**: CONFIRMED - a decorated coroutine that sleeps 0.2 s was logged with duration 0.0. (found by the verifier)
- **Problem**: `value = func(*args, **kwargs)` only creates the coroutine. The log is finalized in the `finally` before it has run, so timing, results and exceptions are missing from the row. There is no warning.
- **Failure scenario**: Any `@logged()` on an `async def`: the table shows success and 0 seconds for a call that failed after a minute.
- **Suggested fix**: Add an async wrapper chosen by `inspect.iscoroutinefunction(func)`, or raise TypeError at decoration. Regression test: an async function that sleeps and raises is logged with its duration and error.

### DEV-50 (P2) JsonlAttemptSink.record raises although it promises that it never does, and the loss is not counted - src/pyutilz/dev/attempt_archive.py:238
- **Disposition**: RESOLVED - fixed in 3453402: serialisation is inside the guard and surrogates are replaced; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - a record with a lone surrogate raised `TypeError: str is not valid UTF-8: surrogates not allowed` out of `record`; `dropped` stayed 0. (found by the verifier)
- **Problem**: `line = jsonlib.dumps(...)` stands before the `try`, and the `except` covers OSError only. The class docstring says "Never raises; a failed write is logged and counted". The archiver catches the exception, so the provider call survives, but the record is gone and `dropped` is wrong.
- **Failure scenario**: A run summary that reports `written` and `dropped` shows no loss while attempts are missing. A direct caller of the sink gets the exception.
- **Suggested fix**: Move the serialisation into the try block and catch (OSError, TypeError, ValueError); for surrogates, retry with `text.encode("utf-8", "replace")` so that the metadata of a billed call is kept. Regression test: the record is counted as dropped or is written.

### DEV-51 (P2) RedisHandler.emit lets a formatting error escape into the application - src/pyutilz/dev/logginglib.py:534
- **Disposition**: RESOLVED - The record is formatted inside the try block; the list is cut to LOG_SIZE entries and LOG_SIZE=None never cuts it. TestRedisHandler.
- **Verification**: CONFIRMED - `logger.info("%d rows", None)` with the handler attached raised TypeError into the caller; `msg = self.format(record)` stands before the `try` whose except calls `self.handleError(record)`. (found by the verifier)
- **Problem**: The standard handlers format inside the try block, so a bad logging call prints a traceback and the program continues. Here the TypeError from `record.getMessage()` propagates out of `logger.info(...)`. In the same method `ltrim(self.LOG_DEST, 0, self.LOG_SIZE)` keeps LOG_SIZE + 1 entries, because the end index is inclusive.
- **Failure scenario**: `logger.info("%d rows", None)` raises in production code once this handler is attached.
- **Suggested fix**: Move the format call into the try block and trim to `LOG_SIZE - 1`. Regression test: a record with bad arguments does not raise, with a stub client.

### DEV-52 (P3) Reusing an activity name in log_activity keeps the first duration and a finish time before the start - src/pyutilz/dev/logginglib.py:308
- **Disposition**: RESOLVED - A repeated activity gets a new start and finish, the total duration and a number of runs. TestActivitiesRunTwice.
- **Verification**: CONFIRMED - activity 'load' run for 0.05 s, then again for 0.1 s: the stored duration is 0.052 and `finished_at` is earlier than `started_at`. (found by the verifier)
- **Problem**: The second call only overwrites `started_at`. `_close_opened_activities` skips entries that already have `finished_at`, so the second run is never closed.
- **Failure scenario**: A loop that logs the activities 'load' and 'process' for each batch records only the first batch.
- **Suggested fix**: Reset the entry on restart and accumulate the total, or store a list of runs. Regression test: two runs with the same name give a finish after the last start.

### DEV-53 (P3) A space after the separator in a tab's role list hides the tab from that role - src/pyutilz/dev/dashlib.py:343
- **Disposition**: RESOLVED - fixed in d4062f1: fixed with DEV-1; the same test has a role after a space
- **Verification**: CONFIRMED - roles `"guest, admin"` and a user with role admin: `create_tabs` returned None. (found by the verifier)
- **Problem**: `tabUsers.split(roles_separator)` keeps the space, so `user.role in tabUsers` compares "admin" with " admin". It fails closed, so nothing leaks.
- **Failure scenario**: `("Admin", "admin", "guest, admin")` renders nothing for an administrator, with only a DEBUG line.
- **Suggested fix**: Strip each role after splitting. Regression test: the sample tab is rendered.

### DEV-54 (P3) reflow_prose leaves every file with a UTF-8 byte order mark alone and blames the parser - src/pyutilz/dev/reflow_prose.py:456
- **Disposition**: RESOLVED - fixed in d4062f1: the mark is taken away for the parser and written again (tests/dev/test_reflow_prose.py::TestTheFileAsItIs::test_another_encoding_is_read_and_written_again)
- **Verification**: CONFIRMED - a valid module with a BOM and one overlong comment printed `left alone dm\bom.py: the source does not parse`, 0 files changed. (found by the verifier)
- **Problem**: `raw.decode("utf-8")` keeps U+FEFF as the first character, and parsing a str that starts with it is a SyntaxError.
- **Failure scenario**: Files saved by some Windows editors are never reflowed, and `--check` passes for them.
- **Suggested fix**: Decode with utf-8-sig and write the BOM back when it was present. Regression test: a BOM file is reflowed and keeps its BOM.

### DEV-55 (P3) Set defaults are rendered in hash order, so --check fails at random - src/pyutilz/dev/signature_models.py:297
- **Disposition**: RESOLVED - fixed in d4062f1: the elements are sorted by their text (tests/test_dev_signature_models.py::TestDefaultsInTheSource::test_equal_sets_have_one_text)
- **Verification**: CONFIRMED - `s={"a", "b"}` was rendered as `{'b', 'a'}` in one process; the order of a set of strings depends on PYTHONHASHSEED. (found by the verifier)
- **Problem**: The default is written with `{p.default!r}`. The check compares the text exactly (`current != source`), so the same signature gives different text in different processes.
- **Failure scenario**: A CI gate on the generated file fails in some runs with "is out of date" although nothing changed.
- **Suggested fix**: Render sets from their sorted element reprs, with `set()` for an empty set. Regression test: render with two values of PYTHONHASHSEED in subprocesses and compare.

## Found while the findings were being fixed

### DEV-56 (P2) One annotation that exists only for the type checker makes the whole model unusable - src/pyutilz/dev/signature_models.py:115

- **Disposition**: RESOLVED - fixed in d4062f1: each annotation is resolved by itself, and one that cannot be is typed Any (tests/test_dev_signature_models.py::TestAnnotationsInTheSource::test_a_name_for_the_type_checker_only_costs_one_annotation)
- **Verification**: CONFIRMED - reproduced on f74def9: a function with a parameter annotated by a name from an if TYPE_CHECKING block gives a model whose first use raises PydanticUserError, not fully defined. (added by the main session while fixing)
- **Problem**: typing.get_type_hints resolves all annotations or none. When it fails, every annotation stays a text, and pydantic looks the names up in a module where they are not.
- **Failure scenario**: A constructor of some hundred parameters gets one more, typed with a class that is imported for the type checker only: no configuration can be built any more.
- **Fix**: Each annotation is tried by itself, and the one that cannot be resolved is typed Any. Regression test: the others still hold.

### DEV-57 (P2) The generated config module cannot be used when an annotation names a class inside a class, or a type variable - src/pyutilz/dev/signature_models.py:246

- **Disposition**: RESOLVED - fixed in d4062f1: the module of the class is looked up, and what has no source form is written as Any (tests/test_dev_signature_models.py::TestAnnotationsInTheSource::test_a_class_inside_a_class_and_a_type_variable)
- **Verification**: CONFIRMED - reproduced on f74def9: the source for a: Outer.Inner holds import target_mod.Outer, which raises ModuleNotFoundError, and the one for b: T holds b: ~T, which raises TypeError. (added by the main session while fixing)
- **Problem**: Everything before the last dot is taken for a module, and the text form of a type variable is written as it is.
- **Failure scenario**: Any target with such an annotation. The docstring promises that the generated file always imports.
- **Fix**: The module is the longest part of the path that is a loaded module, and what cannot be evaluated with the imports of the file is written as Any. Regression test: both are rendered and used.

### DEV-58 (P2) An extraction into the source file itself loses the helper - src/pyutilz/dev/block_extract.py:749

- **Disposition**: RESOLVED - fixed in d4062f1: refused (tests/test_dev_block_extract_plans.py::TestTheFiles::test_the_source_file_cannot_be_the_target)
- **Verification**: CONFIRMED - reproduced on f74def9 with a module that has the two marker lines. (added by the main session while fixing)
- **Problem**: The target is written first, with the helper, and then the source is written from the text that was read before.
- **Failure scenario**: target_path is the module itself, as somebody does who only wants a shorter function: the call and an import of the helper from its own module are there, the statements are nowhere.
- **Fix**: Refused before anything is written. Regression test: the file is as it was.

### DEV-59 (P3) The comments above a carved function stay behind and stand above the next one - src/pyutilz/dev/carve_by_name.py:92

- **Disposition**: RESOLVED - fixed in d4062f1: the comment lines directly above a statement move with it (tests/test_dev_module_moves.py::TestWhatTravels::test_the_comments_above_a_carved_function)
- **Verification**: CONFIRMED - reproduced on f74def9. (added by the main session while fixing)
- **Problem**: The lines of a definition begin at its first decorator, so what is written above it is no part of it.
- **Failure scenario**: A comment that says why a function is shaped as it is explains another function afterwards.
- **Fix**: The comment lines directly above a statement move with it. Regression test: the comment is in the new module only.

### DEV-60 (P3) State mode turns the names in a class body into attributes of the state object - src/pyutilz/dev/block_extract.py:689

- **Disposition**: RESOLVED - fixed in d4062f1: such a class body is left alone, and a name that the module or the built-in names have too is refused (tests/test_dev_moved_code.py::test_a_block_does_the_same_with_the_variables_on_an_object, tests/test_dev_block_extract_plans.py::TestVariablesOnAnObject::test_what_cannot_live_on_the_object)
- **Verification**: CONFIRMED - reproduced on f74def9: _to_state gives st.x = st.x for the class body x = x. (added by the main session while fixing)
- **Problem**: Every token with a state name is replaced. A class body binds names of its own, and it reads the module's name of the same spelling, not that of the function.
- **Failure scenario**: A class in the moved block with a field that is called like a state name: the field is missing, and the state has another value.
- **Fix**: Only uses of the variable are rewritten. A name that the module or the built-in names have too is refused, because the rest of the function would read that one. Regression tests for both.

### DEV-61 (P3) A split writes the absolute path of the source file into the new module - src/pyutilz/dev/freevar_analysis.py:529

- **Disposition**: RESOLVED - fixed in d4062f1: the name of the file is enough (tests/test_dev_module_moves.py::TestWhatTravels)
- **Verification**: CONFIRMED - reproduced on f74def9: the docstring begins with the full path when the tool is called with one. (added by the main session while fixing)
- **Problem**: The header has the path as it was given.
- **Failure scenario**: The name of a user and the folders of a machine get into a committed file.
- **Fix**: The name of the file is enough.

### DEV-62 (P3) The tools that move code cannot read a module with a declared encoding or a byte order mark - src/pyutilz/dev/block_extract.py:552

- **Disposition**: RESOLVED - fixed in d4062f1: all four tools read and write files through pyutilz.dev._source_file (tests/test_dev_block_extract_plans.py::TestTheFiles::test_the_source_keeps_its_encoding)
- **Verification**: CONFIRMED - reproduced on f74def9: a cp1251 source raises UnicodeDecodeError in plan_extraction. DEV-16 and DEV-54 are the same for reflow_prose. (added by the main session while fixing)
- **Problem**: The files are read with read_text(encoding="utf-8").
- **Failure scenario**: A module of an older project cannot be split.
- **Fix**: One class reads and writes all of them, with the encoding, the mark and the line ends of the file. Regression test: both kinds keep their first bytes.

### DEV-63 (P3) A range that begins at else: or ends behind the function is planned without a problem - src/pyutilz/dev/block_extract.py:268

- **Disposition**: RESOLVED - fixed in d4062f1: such a range is refused with its lines (tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_the_reason, tests/test_dev_block_extract_plans.py::TestWhatIsRefused::test_a_range_past_the_end_of_the_function)
- **Verification**: CONFIRMED - reproduced on f74def9: both plans have no problem, and apply_extraction then ends with IndentationError or SyntaxError about line 1 of <unknown>. (added by the main session while fixing)
- **Problem**: The statements are chosen by their lines, and nobody looks at what else stands on the lines of the range.
- **Failure scenario**: One is off by a line and gets an error that says nothing about the range.
- **Fix**: Besides whole statements only blank lines and comments may stand in the range. Regression test: both are refused with their lines.

### DEV-64 (P3) The CI log analyzer does not say why gh failed - src/pyutilz/dev/ci_log_analyzer.py:176

- **Disposition**: RESOLVED - fixed in d4062f1: what gh said is part of the message, and the command ends with one line and exit code 1 (tests/test_dev_ci_log_analyzer.py)
- **Verification**: CONFIRMED - by reading: stderr is captured and dropped, so the report has 'tests (3.8) (job id 1)' without a reason, and a user who is not logged in sees a traceback that ends in 'returned non-zero exit status 4'. (added by the main session while fixing)
- **Problem**: Only the exit code of CalledProcessError is shown.
- **Failure scenario**: The logs of a run have expired after GitHub's retention time: the report looks as if the network had failed.
- **Fix**: What gh said is part of the message, and the command ends with one line and exit code 1. Regression tests: both.
