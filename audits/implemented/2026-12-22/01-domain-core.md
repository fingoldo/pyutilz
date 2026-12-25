# CORE domain audit: src/pyutilz/core (2026-12-22, commit 10d19e9)

## Summary

Read in full (every line): src/pyutilz/core/__init__.py, array_summary.py, disk_cache.py, env_flag.py, filemaker.py, image.py, jsonlib.py, matrix.py, openai.py, safe_pickle.py, serialization.py, pythonlib/__init__.py, pythonlib/_common.py, pythonlib/datetimes.py, pythonlib/filesystem.py, pythonlib/hardware.py, pythonlib/numerics.py, pythonlib/objects.py, pythonlib/packages.py, pythonlib/stackutils.py. Nothing was skimmed. Total about 3950 lines.

Read CLAUDE.md first. Checked every candidate against audits/implemented (2026-09-02, 2026-09-03, 2026-10-15, 2026-11-05 trackers). Items F09, F26, F48, F54, F116 and F12 of the 2026-09-02 and 2026-09-03 core audits were re-checked against the current code. F12 (image.py LOAD_TRUNCATED_IMAGES) and F48 (get_partitioned_filepath) are marked fixed there but are only partly fixed; they are reported below as CORE-2 and CORE-7. F54 (filemaker init) is reported as CORE-10. Dispositioned items that still hold were not re-raised.

Reproduced with scratch scripts run under D:/ProgramData/anaconda3/python.exe (3.11, pyutilz from this checkout, scipy 1.16.3, Pillow 10.2.0): CORE-1 (shape, by building the matrix), CORE-2, CORE-3, CORE-4, CORE-5, CORE-6, CORE-7 (return value), CORE-8, CORE-9 (helper result), CORE-11, CORE-12, CORE-13. The scripts are in D:/Temp/AppData/Local/Temp/claude/s/422006088583/scratchpad/CORE/repro1.py and repro2.py. All other findings are "not reproduced, by reading" and say so in their text.

Checked and clean on reading (no finding): env_flag.py; jsonlib.py (three backends agree on the documented output, NaN rejection and key sorting); the safe_pickle verification path (read-once, verify the same bytes, per-path lock, fail-closed default); the serialize/unserialize size cap and zlib fallback; array_summary.py (empty-array guard, NaN propagation, numpy fallback); the disk_cache hashing (leaf tree, length tags, int and float encoding, frozenset ordering); numerics.py thousands-separator handling; datetimes.py (naive-UTC contract, imitate_delay logic); hardware.py; the pythonlib __init__ lazy surface. lookup_in_stack's truthiness test is documented ("truthy value") and was not reported. get_parent_func_args does capture keyword-only parameters (inspect.getargvalues includes them; verified by running it), so it was not reported.

Counts by severity after verification: P0 0, P1 1, P2 10, P3 25. Total 36 (CORE-1 to CORE-20 from the auditor, CORE-21 to CORE-36 added by the verifier).

#### Verification pass

A second agent re-read every file of the scope except the pythonlib/__init__.py facade, and re-ran the auditor's scenarios with its own scripts (v1.py, v2.py, v3.py in the CORE scratch folder, w4.py in the DATA one). Result for the 20 auditor findings: 19 confirmed, 1 plausible (CORE-19, race not run), 0 refuted. Severity lowered: CORE-1 to P2; CORE-5, CORE-6 and CORE-10 to P3. Suggested fixes corrected where a "Corrected fix (verifier)" line is present. The "clean" verdict above does not hold for jsonlib.py (CORE-25), disk_cache hashing (CORE-21, 22, 23, 36), datetimes.py (CORE-34), the zlib path (CORE-26) and the sidecar parser (CORE-27). Not covered: the msgspec backend (not installed), a real cross-process DiskCache race, callers in downstream projects, and the test suite, which was not run.

## Findings

### CORE-1 (P2) CsrRowColConstructor and CsrIndPtrConstructor infer the matrix shape from the largest index, so trailing empty rows and columns are silently dropped - src/pyutilz/core/matrix.py:103
- **Disposition**: RESOLVED - fixed in 3453402: both sparse builders take a shape and refuse an index outside it; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - reproduced: the row/col constructor returned shape (2, 2) for a 4-row matrix, and the indptr constructor returned (3, 1). Severity lowered from P1 to P2: only trailing empties are lost and interior rows keep their position, so "silently misaligned rows" is overstated. The indptr constructor keeps every row and loses only trailing columns. This is scipy's own inference and the package has no internal caller.
- **Problem**: `build_matrix` passes only `(data, (rows, cols))` to scipy with no `shape=`, so scipy takes the shape as (max row + 1, max col + 1). The same holds for `CsrIndPtrConstructor.build_matrix` at src/pyutilz/core/matrix.py:63, which passes `(data, indices, indptr)` without a column count. The public API has no way to pass the true shape (both `build_matrix` signatures take only `dtype` and `clear_source`). Rows or columns that carry no non-zero value at the end of the matrix disappear.
- **Failure scenario**: Reproduced. Add non-zeros at (0,0) and (1,1) to CsrRowColConstructor for a 4-row feature matrix whose last two rows are empty, then call `build_matrix(np.float64)`. The result has shape (2, 2), not (4, 4). Any caller that pairs the matrix with a label vector of length 4 gets a row-count mismatch at best, or silently misaligned rows at worst, because nothing in the API reports the lost rows. CsrIndPtrConstructor reproduced the same way: three rows added with one column used gives shape (3, 2) with the column count set by the largest index, so columns that are empty at the end are lost.
- **Suggested fix**: Add an optional `shape: Optional[tuple[int, int]] = None` argument to both `build_matrix` methods (or to the constructors) and pass it to `csr_matrix(..., shape=shape)`. Raise ValueError when an index is outside the given shape. Keep the inferred behaviour only when `shape` is None and document it as lossy. Regression test to add (new, not existing): test_csr_builders_keep_trailing_empty_rows_when_shape_given, asserting shape (4, 4) for the case above.

### CORE-2 (P2) image.py flips the process-global LOAD_TRUNCATED_IMAGES before a getsize() call that is outside the try/finally, so a missing path leaves Pillow's global flipped - src/pyutilz/core/image.py:159
- **Disposition**: RESOLVED - fixed in 9a4049b: the size is read before the switch is touched, and one context manager puts Pillow's switch back on every way out, also when calls overlap in threads (tests/test_image_audit_fixes.py::test_a_missing_file_leaves_the_switch_of_pillow_alone, tests/test_image_audit_fixes.py::test_overlapping_calls_put_the_switch_of_pillow_back)
- **Verification**: CONFIRMED - reproduced: flag False before, FileNotFoundError raised, flag True after.
- **Problem**: Line 159 sets `ImageFile.LOAD_TRUNCATED_IMAGES = allow_truncated`. Line 168 `filesize = getsize(img)` runs next, before the `try:` at line 177, and the `finally` that restores the flag is only inside that try. An OSError from getsize skips the restore. The F12 fix therefore does not cover this exit path, and the disposition text is wrong for it.
- **Failure scenario**: Reproduced. With Pillow 10.2.0: `ImageFile.LOAD_TRUNCATED_IMAGES` is False. `get_image_properties("<missing path>.png", allow_truncated=True)` raises FileNotFoundError. Afterwards `ImageFile.LOAD_TRUNCATED_IMAGES` is True, so every later PIL decode in the process tolerates truncated files, which is the behaviour F12 was raised to remove.
- **Suggested fix**: Move the `getsize(img)` call (and the `PIL.Image.open` attempt) inside the try whose finally restores the flag, or set the flag only after the file-size lookup. Regression test to add: test_get_image_properties_restores_truncated_flag_on_missing_path, asserting the flag value is unchanged after the FileNotFoundError.

### CORE-3 (P2) DiskCache.get() lets unpickling errors other than the listed ones escape, and the entry is never removed, so a stale entry raises on every get - src/pyutilz/core/disk_cache.py:494
- **Disposition**: RESOLVED - any error while the object is made is a counted miss with a warning. One deliberate difference: the entry stays on disk, because its bytes are intact and a process that has the class can still load it; the next put replaces it. Test: tests/core/test_disk_cache_files.py::TestAnEntryThatCannotBeLoadedHere.
- **Verification**: CONFIRMED - reproduced: ModuleNotFoundError on two successive get calls, misses stayed 0, k.pkl and its sidecar were still on disk.
- **Problem**: `_read_locked` calls `safe_load(str(path))` at line 484 and catches only PickleVerificationError, `(pickle.UnpicklingError, EOFError, OSError)` at line 494 and the first clause. The sidecar check passes for a payload written by an older code version, so `pickle.loads` runs and raises the class-lookup error (ModuleNotFoundError, AttributeError, ImportError) for a class that was renamed or moved. Those are not caught, so the entry is not dropped and the miss is not counted. The module docstring says a cache miss is silent.
- **Failure scenario**: Reproduced. `c.put("k1", obj)` where obj is an instance of a class in a module that is later deleted, then `c.get("k1", "MISS")` gives `ModuleNotFoundError: No module named 'stalemod_x'` on every call. The caller that expected a miss and recompute crashes, and the stale file stays on disk until the cache is cleared by hand.
- **Suggested fix**: Catch `Exception` on the unpickle step inside `_read_locked` (after the verification step, which must keep its own handler), log it, call `_drop_corrupt_entry`, count a miss and return the default. Regression test to add: test_get_drops_entry_whose_class_no_longer_imports.

### CORE-4 (P2) ObjectsDumper._process_object tests the value with a bare truth test, so a numpy array or DataFrame raises ValueError - src/pyutilz/core/pythonlib/filesystem.py:228
- **Disposition**: RESOLVED - fixed in 63cf0b8: None and empty are asked for by length (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - reproduced: ValueError "The truth value of an array with more than one element is ambiguous".
- **Problem**: Lines 227-228 read `obj = container.get(obj_name)` and then `if obj:`. For an ndarray, a pandas or polars object, or any object with an ambiguous `__bool__`, Python raises. The docstring says the object is dumped "if the object is truthy", so the intent is a truth test, but a truth test on array-like values is always an error and not a skip.
- **Failure scenario**: Reproduced. `ObjectsDumper().process_objects(["arr"], container={"arr": np.arange(3)}, path=d, verbose=False)` raises `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()`. The same code with a scalar 0 is silently not dumped and counted as skipped. Dumping a model or frame dictionary, the main use of this class, fails.
- **Suggested fix**: Test for None and for emptiness explicitly, for example `if obj is not None and (not hasattr(obj, "__len__") or len(obj) > 0)`, or use a documented predicate argument. Keep the scalar 0 behaviour documented or change it deliberately. Regression test to add: test_objects_dumper_accepts_numpy_array_value.
- **Corrected fix (verifier)**: Use the same rule as ObjectsLoader in the same file (None, or an empty Sized value, is skipped) so the two classes agree.

### CORE-5 (P3) str_to_class passes an empty string to the constructor when the class name has no parentheses, so classes that take no argument get a silently wrong object or a TypeError - src/pyutilz/core/serialization.py:42
- **Disposition**: RESOLVED - fixed in 6736371: a class is called without arguments when the name has no parentheses; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - reproduced: pathlib.Path gave WindowsPath('.') and threading.Lock raised TypeError. Severity lowered from P2 to P3: the empty-string argument is deliberately pinned by tests/test_core_audit_fixes.py (test_str_to_class_without_parentheses_still_works asserts init_data == ""), so the docstring and a test contradict each other.
- **Problem**: `init_data = ""` at line 42 is the default, and line 55 `return getattr(sys.modules[the_module], the_class)(init_data)` always calls the class with one positional argument, even when the name has no `(...)` segment. The docstring says the argument is passed only when the inline `(...)` segment is present.
- **Failure scenario**: Reproduced. `str_to_class("pathlib.Path")` returns `WindowsPath('.')` (the empty string became the path). `str_to_class("threading.Lock")` raises `TypeError: _thread.allocate_lock() takes no arguments (1 given)`. The first is a silent wrong object, the second is a crash for a documented-valid class name.
- **Suggested fix**: Call the class with no argument when no `(...)` segment was given, and with the parsed argument only when one was. Regression test to add: test_str_to_class_without_parentheses_calls_no_arg_constructor.
- **Corrected fix (verifier)**: The suggested fix breaks that existing test. Decide the contract first; if the docstring wins, reframe the test in the same change to assert that no argument is passed.

### CORE-6 (P3) get_sparse_memory_usage rejects scipy's csr_array, csc_array and coo_array, which are not subclasses of the matrix classes it checks - src/pyutilz/core/matrix.py:122
- **Disposition**: RESOLVED - fixed in 3453402: scipy's sparse array classes are accepted; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - reproduced: TypeError "Unsupported sparse matrix type". Severity lowered from P2 to P3: the failure is loud and the function documents matrices only, so this is a missing feature rather than a wrong result.
- **Problem**: Lines 119 and 122-127 check `isinstance(mat, (csr_matrix, csc_matrix))` and `isinstance(mat, coo_matrix)`. The scipy sparse-array classes (csr_array, csc_array, coo_array, scipy 1.8 and later) are separate classes and are not instances of the matrix classes, so they fall into the else branch.
- **Failure scenario**: Reproduced with scipy 1.16.3. `get_sparse_memory_usage(sp.csr_array(np.eye(3)))` raises `TypeError: Unsupported sparse matrix type: <class 'scipy.sparse._csr.csr_array'>`, even though the function's own docstring says it supports csr, csc and coo. Any caller that moved to sparse arrays loses the memory accounting.
- **Suggested fix**: Accept the array classes as well (`scipy.sparse.csr_array`, `csc_array`, `coo_array`, imported behind a try for older scipy), and use the same nbytes arithmetic. Regression test to add: test_get_sparse_memory_usage_accepts_sparse_arrays.

### CORE-7 (P2) get_partitioned_filepath returns a bare separator for depth=0 with a non-empty name, so os.path.join discards the base directory - src/pyutilz/core/pythonlib/filesystem.py:52
- **Disposition**: RESOLVED - fixed in 63cf0b8: depth 0 gives an empty prefix (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - reproduced: the call returns a single backslash, and os.path.join("C:\\data", ...) gives C:\x at the drive root.
- **Problem**: The guard at line 42 is only `if not fname:`. With `depth=0` the loop at line 47 is empty, so `sep.join(folders) + sep` at line 52 is just the separator, which is an absolute prefix for os.path.join.
- **Failure scenario**: Reproduced. `get_partitioned_filepath("abc", depth=0)` returns `'\\'` on Windows (and `'/'` on POSIX). Then `os.path.join("C:\\data", get_partitioned_filepath("abc", depth=0) + "abc.pckl")` gives `C:\abc.pckl` (by reading, same join rule as the F48 scenario), so the file lands at the drive root.
- **Suggested fix**: Return "" when `depth <= 0` (or when no folder characters are produced), the same as the empty-name branch. Regression test to add: test_get_partitioned_filepath_depth_zero_returns_relative_empty.

### CORE-8 (P2) load_file accepts **kwargs and silently drops them for the .joblib, .bin and unpickle_to_pd branches - src/pyutilz/core/pythonlib/filesystem.py:111
- **Disposition**: RESOLVED - fixed in 63cf0b8: arguments reach the reader, or raise TypeError (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - reproduced: mmap_mode="bogus" is accepted and the payload {"a": 1} returned.
- **Problem**: The signature is `load_file(fpath, unpickle_to_pd=True, *, allow_unverified=None, **kwargs)`. `**kwargs` is forwarded only in the `.pckl` branch with `unpickle_to_pd=False` (line 123). The `.joblib` branch (line 111), the `.pckl` pandas branch (line 120) and the `.bin` branch (lines 128-131) accept the kwargs and never use them.
- **Failure scenario**: Reproduced. `load_file(p, mmap_mode="bogus_mode_xyz", allow_unverified=True)` for a `.joblib` file returns `{'a': 1}` with no error, so a caller who asks for `mmap_mode="r"` or an env_var override gets an eager, unmapped load without any signal. The same is true of `unpickle_to_pd=False` on a `.joblib` file, which is silently ignored.
- **Suggested fix**: Forward `**kwargs` to `joblib.load` and `pd.read_pickle` where they apply, and raise TypeError for keys the chosen branch cannot use. Regression test to add: test_load_file_rejects_kwargs_the_branch_cannot_use.
- **Corrected fix (verifier)**: Do not forward kwargs to joblib.load: the payload is loaded from an in-memory buffer (the verified bytes), where mmap_mode cannot work. Raise TypeError for every kwarg the chosen branch cannot honour.

### CORE-9 (P2) ensure_installed runs pip on every call for packages whose import name differs from the distribution name or that carry a version specifier - src/pyutilz/core/pythonlib/packages.py:51
- **Disposition**: RESOLVED - fixed in ebfa25b: specifiers and extras are stripped and distribution names are mapped to import names; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - reproduced at helper level: _package_present("pillow") is False with Pillow installed, and "numpy>=1.20" is not recognised as present. pip itself was not run. A double space in the argument also yields an empty name, for which _package_present is False, so pip would be called with an empty string.
- **Problem**: The import-name map at line 51 has only two entries (scikit-learn, imbalanced-learn). For every other name, `_package_present(pkg)` at line 63 asks `find_spec` for the distribution name. `find_spec("pillow")` is None (the import name is PIL), so the package is treated as missing on every call and `_install_each` runs `pip install` again (line 71). For a spec such as "numpy>=1.20", `find_spec` raises, `_package_present` returns None, and the package is again treated as missing (line 65).
- **Failure scenario**: Reproduced at the helper level: `_package_present("pillow")` returns False and `_package_present("numpy>=1.20")` returns None, and both lead to `pip install` on each call. The same happens for pyyaml (import yaml), beautifulsoup4 (import bs4) and opencv-python (import cv2). Each import-time call spawns a pip subprocess, which is slow and can reach the network.
- **Suggested fix**: Strip version specifiers and extras before the presence check, extend the map (pillow to PIL, pyyaml to yaml, beautifulsoup4 to bs4, opencv-python to cv2, python-dateutil to dateutil), or use importlib.metadata.distribution() to check the installed distribution. Regression test to add: test_ensure_installed_does_not_reinstall_pillow_when_PIL_importable, with check_call mocked and asserted not called.
- **Corrected fix (verifier)**: Only stripping the specifier would silently skip an upgrade the caller asked for. Parse the requirement (packaging.requirements), compare with importlib.metadata.version, and call pip only when it is missing or outside the specifier. Drop empty names after the split.

### CORE-10 (P3) filemaker.init() stores the credentials and leaves Basic-auth headers installed when the token request fails, so the later calls use the state the fix was meant to prevent - src/pyutilz/core/filemaker.py:55
- **Disposition**: RESOLVED - fixed in dbee83a: the settings and headers from before are put back, after an interruption too (tests/test_filemaker.py::TestFailedInitOverTheNetwork).
- **Verification**: CONFIRMED - reproduced with a mocked session: RuntimeError raised, the url, user and password globals were set and only the Basic header was installed. Severity lowered from P2 to P3: the failure is raised to the caller, and the retained globals let a later 401 refresh recover.
- **Problem**: Lines 55-57 assign the module globals before the token request at line 58. When that request fails, `get_session_token` has already called `web.connect` with the Basic header (line 76), no Bearer header is installed (line 103 is the success path only), and `init` raises RuntimeError at line 60 with the message "not initialized". The globals and the Basic header remain. The docstring at lines 47-49 describes exactly this state as the bug the fix removes.
- **Failure scenario**: Not reproduced by running (the token retry loop sleeps 10 s per attempt); by reading. After `init()` raises RuntimeError, `filemaker_url`, `filemaker_username` and `filemaker_password` are set and every later `post_filemaker_record` sends the Basic credentials. The caller who catches the RuntimeError and retries `post_filemaker_record` gets the 401 path with the misleading "Filemaker insert failed" error that F54 was raised for, while the message says nothing was initialised.
- **Suggested fix**: Assign the globals only after the token is obtained, or restore the previous values and re-install the previous headers in an except/finally around the token request. Regression test to add: test_init_failure_leaves_module_state_unset, with get_session_token mocked to return None.

### CORE-11 (P3) keys_changed_enough reports "no change" when the new value is NaN, so a metric that turns NaN never triggers a change alert - src/pyutilz/core/pythonlib/objects.py:212
- **Disposition**: RESOLVED - fixed in 6736371: a metric that becomes NaN, or stops being one, is a change; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - reproduced: number to NaN returns False. The same happens for number to None.
- **Problem**: `change = abs(new_value - prev_value) * 100 / abs(prev_value)` at line 211 is NaN when the new value is NaN, and `if change >= min_change_percent:` at line 212 is False for NaN. The function then returns False for that key. The same happens when the previous value is NaN.
- **Failure scenario**: Reproduced. `keys_changed_enough({"b": float("nan")}, {"b": 100.0})` returns False. A metric that goes from 100 to NaN (a failed computation) is reported as unchanged.
- **Suggested fix**: Treat a NaN on one side and a number on the other as a change (return True), and treat NaN to NaN as no change. Regression test to add: test_keys_changed_enough_counts_nan_transition_as_change.
- **Corrected fix (verifier)**: Cover a None on one side as well as a NaN.

### CORE-12 (P3) ensure_list_set_tuple wraps list, tuple and set subclasses such as namedtuples, because it compares the exact type name - src/pyutilz/core/pythonlib/objects.py:238
- **Disposition**: RESOLVED - fixed in 6736371: isinstance check keeps named tuples; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - reproduced: a namedtuple comes back wrapped in a list.
- **Problem**: `if type(obj).__name__ in ("list", "set", "frozenset", "tuple"):` matches only the exact class name, so a subclass (a namedtuple, a list subclass) is treated as a scalar and wrapped in a list.
- **Failure scenario**: Reproduced. `ensure_list_set_tuple(P(1, 2))` for `P = namedtuple("P", "x y")` returns `[P(x=1, y=2)]`, so the caller that expected the tuple now iterates one element that is the whole tuple. Name-based matching also means a user class named "list" would pass through.
- **Suggested fix**: Use `isinstance(obj, (list, set, frozenset, tuple))`. Regression test to add: test_ensure_list_set_tuple_keeps_namedtuple.

### CORE-13 (P3) get_human_readable_set_size prints "1000.0K" for 999999 because it rounds before choosing the unit - src/pyutilz/core/pythonlib/filesystem.py:276
- **Disposition**: RESOLVED - fixed in 63cf0b8: the unit is chosen after rounding (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - reproduced: 999999 gives "1000.0K".
- **Problem**: The unit is chosen by comparing the raw value (line 277), but the rounded value (line 278) can reach 1000 and is printed with the smaller unit.
- **Failure scenario**: Reproduced. `get_human_readable_set_size(999_999)` returns `'1000.0K'`, where `'1.0M'` is expected. The same happens at each unit boundary, for example 999_950 with rounding 1.
- **Suggested fix**: Round first and then re-pick the unit (or compare against `10**power - 0.5 * 10**(power - rounding)`). Regression test to add: test_human_readable_size_rolls_over_to_next_unit.

### CORE-14 (P3) get_attr compares a found value with `==` when unwanted_value is not None, so a numpy array value raises "truth value is ambiguous" - src/pyutilz/core/pythonlib/objects.py:176
- **Disposition**: RESOLVED - fixed in 6736371: the unwanted-value comparison survives array values; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - reproduced: ValueError (ambiguous truth value) for an ndarray value with unwanted_value set.
- **Problem**: Line 176 `if (res is unwanted_value) if unwanted_value is None else (res == unwanted_value):` evaluates `res == unwanted_value` for any non-None sentinel. For an ndarray `res`, the comparison returns an array and `if` on it raises. Line 169 has the same pattern for `obj`.
- **Failure scenario**: Not reproduced by running; by reading, and the numpy rule is standard. `get_attr({"features": np.arange(3)}, "features", unwanted_value=0)` raises ValueError from line 176, although the docstring describes missing or unwanted values only.
- **Suggested fix**: Compare with `is` for sentinels, or test with a type-aware equality that returns a bool, and catch the ambiguous-truth case. Regression test to add: test_get_attr_accepts_array_value_with_unwanted_sentinel.
- **Corrected fix (verifier)**: Identity alone would break tests/test_objects.py, which pins unwanted_value=1 matching by equality. Keep equality, and treat a non-bool or raising comparison as "not the unwanted value".

### CORE-15 (P3) post_filemaker_record reports "after N attempts: None" when the failures were 401 refresh cycles, because last_error is never set on that path - src/pyutilz/core/filemaker.py:150
- **Disposition**: RESOLVED - fixed in dbee83a: the message names the last refusal (tests/test_filemaker.py::TestRenewalOverTheNetwork::test_the_final_error_names_the_last_refusal).
- **Verification**: CONFIRMED - reproduced with mocks: message "after 3 attempts: None" after 3 token refreshes.
- **Problem**: `last_error` is set only in the exception branch (line 140) and the no-response branch (line 144). The 401 branch at lines 150-153 calls `get_session_token` and does not set `last_error`. The final raise at line 158 then prints `None`.
- **Failure scenario**: Not reproduced by running; by reading. Three attempts that each get a 401 and a successful token refresh end with `ValueError: Filemaker insert failed after 3 attempts: None`, which does not say what went wrong.
- **Suggested fix**: Set `last_error` in the 401 branch (for example to the response status and text). Regression test to add: test_post_filemaker_record_final_error_names_last_failure.

### CORE-16 (P3) get_session_token calls res.json() without a guard, so a 200 response with a non-JSON body raises out of the retry loop - src/pyutilz/core/filemaker.py:90
- **Disposition**: RESOLVED - fixed in dbee83a: such an answer is a failed attempt, and only its length is logged (tests/test_filemaker.py::TestRenewalOverTheNetwork::test_a_page_in_place_of_the_token_is_a_failed_attempt).
- **Verification**: CONFIRMED - reproduced with mocks: JSONDecodeError escaped after 1 request, no retry.
- **Problem**: Line 90 `res = res.json()` is not in a try. A 200 response with an HTML or empty body raises a JSON decode error, which skips the retry loop (lines 82-108) and propagates out of `get_session_token` and `init`. The docstring promises that the function returns None when all attempts fail.
- **Failure scenario**: Not reproduced by running; by reading. A proxy that returns 200 with an HTML login page makes `init()` raise a JSON decode error on the first attempt instead of retrying and then raising RuntimeError.
- **Suggested fix**: Wrap the json call in try/except ValueError, log the shape only, and continue to the next attempt. Regression test to add: test_get_session_token_retries_on_non_json_200.

### CORE-17 (P3) unserialize has a comment that says verify_sidecar defaults to False, which contradicts its signature and docstring (default True) - src/pyutilz/core/serialization.py:202
- **Disposition**: RESOLVED - fixed in 6736371: the comment states the real default of verify_sidecar
- **Verification**: CONFIRMED - by reading: the comment at line 202 says the default is False, the signature at line 205 says True.
- **Problem**: The comment on the `pickle.loads` line says "file paths are sidecar-checked ONLY when verify_sidecar=True (default False, X-03: unverified)". The signature at line 205 and the docstring both say the default is True. A reader of the code who trusts the comment will think unverified loads are the default.
- **Failure scenario**: Not a runtime failure. A maintainer who reads line 202 may change the default to False or skip the sidecar check in a refactor, believing it is already off.
- **Suggested fix**: Correct the comment to say the default is True and that verify_sidecar=False is the opt-out. No regression test is needed; add a meta-check only if one already exists for comment-to-default consistency.

### CORE-18 (P3) get_image_properties mutates the caller's already-open PIL image: it deletes info["exif"] and decodes bytes values in img.info - src/pyutilz/core/image.py:195
- **Disposition**: RESOLVED - fixed in 9a4049b: the function works on a copy of the info dictionary, nested dictionaries included (tests/test_image_audit_fixes.py::test_an_opened_image_keeps_its_info)
- **Verification**: CONFIRMED - reproduced: the caller's info keys went from dpi, exif, icc_profile, jfif, jfif_density, jfif_unit, jfif_version to dpi, jfif_unit.
- **Problem**: Line 192 `info = img.info` takes the live dict of the caller's image. Line 195 `_normalize_info(info, decoded_exif)` calls `ensure_bytes_converted(info)` (line 95 of the same file), which rewrites bytes values in place, and `del info["exif"]` (line 102) removes the key from the caller's object. The function is documented as producing a JSON-serializable copy.
- **Failure scenario**: Not reproduced by running; by reading. A caller who passes an opened image, calls get_image_properties, and then reads `img.info["exif"]` gets KeyError, and any other code that reads the image's info sees decoded strings instead of bytes.
- **Suggested fix**: Copy the info dict (`info = dict(img.info)`) before normalising. Regression test to add: test_get_image_properties_leaves_caller_image_info_intact.

### CORE-19 (P3) DiskCache's multi-process claim does not hold for the payload and sidecar pair: a reader in another process can delete a just-written entry - src/pyutilz/core/disk_cache.py:556
- **Disposition**: RESOLVED - the checksum is computed while the payload is written and follows it at once; a reader of an entry younger than 10 s waits up to 0.26 s for a fitting checksum before it drops anything. The docstring says what is left of the race: a lost entry, never a wrong value. Test: tests/core/test_disk_cache_files.py::TestAReaderBetweenTheTwoFilesOfAnotherProcess.
- **Verification**: PLAUSIBLE - by reading only: the payload is replaced first and the sidecar second, and the lock is per process, so a reader in another process can see the pair half-written. The race was not run.
- **Problem**: `put` replaces the payload at line 556 and writes the sidecar at line 558 as two steps. The per-key lock is per process only. A reader in another process that runs between the two steps sees a payload with no matching sidecar, gets PickleVerificationError, and `_drop_corrupt_entry` (lines 491 and 517-526) deletes the payload that was just written. The writer's `write_sidecar` then fails with FileNotFoundError, which is counted in put_failures. The module docstring at lines 14-16 says "no locking is needed across processes".
- **Failure scenario**: Not reproduced (needs two processes and a timing window); by reading. The result is a lost cache entry and a put_failures increment, not a wrong value, because the key is content-addressed. The docstring claim is wrong for this case.
- **Suggested fix**: Either document that a concurrent cross-process reader can drop a fresh entry, or write the sidecar before the payload replace so a payload never appears without its digest, and make the reader treat a missing sidecar as a retry. Regression test to add: test_cross_process_reader_does_not_drop_fresh_entry (needs a subprocess test, marked slow).
- **Corrected fix (verifier)**: Writing the sidecar first does not help: an old payload next to a new sidecar mismatches and is dropped too. Either store the digest inside a single file that is replaced atomically, or treat a missing or mismatching sidecar as a plain miss without deleting when the file is younger than a short grace period.

### CORE-20 (P3) atomic_write_bytes removes its temp file only for Exception, so a KeyboardInterrupt during writer_fn leaves a tmp file behind - src/pyutilz/core/serialization.py:328
- **Disposition**: RESOLVED - fixed in 03350f2: atomic_write_bytes and safe_dump remove the temporary file for any BaseException (tests/core/test_atomic_write.py::TestAnInterruption).
- **Verification**: CONFIRMED - reproduced: a KeyboardInterrupt in writer_fn left t.bin.tmp... behind.
- **Problem**: The temp file is created at line 304 and cleaned up in the handler at line 328 `except Exception:`. A BaseException such as KeyboardInterrupt or SystemExit skips the cleanup and the temp file (named `<target>.tmp.<pid>...`) stays in the target directory. safe_pickle's own writer (`_write_sidecar_digest`, `safe_dump`) uses `except BaseException`, so the two modules are inconsistent.
- **Failure scenario**: Not reproduced by running; by reading. Ctrl-C during a long pickle dump into a directory leaves a multi-GB `.tmp` file that no later call removes.
- **Suggested fix**: Change the handler to `except BaseException:` and re-raise, as safe_pickle already does. Regression test to add: test_atomic_write_bytes_cleans_tmp_on_keyboard_interrupt.
- **Corrected fix (verifier)**: The statement that safe_pickle already does this is wrong for the payload: safe_dump at src/pyutilz/core/safe_pickle.py:333 is also "except Exception" and also left sp.pkl.tmp... behind in a run; only _write_sidecar_digest uses BaseException. Fix both places.

### CORE-21 (P1) hash_object gives the same key to different DataFrames and Series, so DiskCache returns the result computed for other data - src/pyutilz/core/disk_cache.py:289
- **Disposition**: RESOLVED - tables are hashed by the names, types and values of all columns and by the index, other objects by the state pickle would store; what has no content raises TypeError. compose_key does the same for a part whose text is cut. Tests: tests/core/test_hash_parts.py::TestPandasTables, TestPandasColumns, TestPolarsTables, TestOtherObjects, TestComposeKey.
- **Verification**: CONFIRMED - added by the verifier; reproduced, including end to end through DiskCache.
- **Problem**: Anything that is not a primitive, container or tolist()-able object is hashed by `repr()`. The repr of a pandas or polars frame is truncated, so rows in the middle never reach the hash. Objects with `tolist` (lines 274-276), which includes pandas and polars Series, are hashed by value only, so the index, name and dtype are lost. The comment "caller should only pass hashable primitives" is inside a private helper, while the module docstring says the cache is built for numpy/pandas-shaped inputs and works "with zero correctness loss".
- **Failure scenario**: Observed: a 1000-row pandas frame and a copy with row 500 changed give equal keys; two polars frames differing in a middle row give equal keys; two Series with the same values but different index and name give equal keys. End to end: `put(compose_key("sum", hash_object(a)), a.x.sum())`, then a get with the key of the changed frame returned 499500.0 while the true sum is 498999.0.
- **Suggested fix**: Hash frames and Series explicitly: type tag, column names, dtypes, index and the full content (for example per column through hash_array_summary, or pandas.util.hash_pandas_object / polars hash_rows as a digest input). Raise TypeError for unknown types instead of using repr. Bump _HASH_VERSION. Regression test to add: frames that differ only in a middle row, only in the index, only in a dtype and only in a column name all get different keys.

### CORE-22 (P2) hash_array_summary of an object array holding large nested arrays collides, because numpy repr elides the middle - src/pyutilz/core/disk_cache.py:207
- **Disposition**: RESOLVED - objects whose repr leaves something out are fed one by one. _HASH_VERSION stays 4, since the digests of all other arrays did not change. Test: tests/core/test_hash_parts.py::TestArrays::test_arrays_inside_an_array_of_objects_are_read_whole.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: Object arrays are hashed by `repr(arr.tolist())`. When an element is itself an ndarray with more than 1000 values, or a DataFrame, its repr contains "..." and the elided values do not reach the hash. The docstring says the hash is exact.
- **Failure scenario**: Observed: two object arrays whose single nested 2000-element array differs only in the middle give the same digest. A column of embeddings or variable-length sequences is the ordinary case.
- **Suggested fix**: Feed each element through `_feed` with a length prefix instead of taking the repr of the list. Bump _HASH_VERSION. Regression test to add: nested arrays differing at the middle index hash differently.

### CORE-23 (P3) hash_array_summary ignores field names of structured dtypes and the mask of masked arrays - src/pyutilz/core/disk_cache.py:199
- **Disposition**: RESOLVED - field names, the mask and the attributes of a foreign ndarray subclass are part of the digest. Tests: tests/core/test_hash_parts.py::TestArrays::test_the_names_of_the_fields_count, test_the_mask_of_a_masked_array_counts, test_what_a_subclass_adds_counts.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: `dtype.str` of a structured dtype is only its total width ("|V16"), so different field names or layouts look the same. `np.asarray` at line 193 drops the mask of a masked array before hashing.
- **Failure scenario**: Observed: equal digests for two 16-byte structured arrays with different field definitions and the same bytes, and equal digests for a masked array with and without a masked element.
- **Suggested fix**: Use `repr(arr.dtype.descr)` when `arr.dtype.names` is set, and hash data plus mask (or raise) for np.ma.MaskedArray. Regression test to add for both cases.

### CORE-24 (P2) serialize writes the target in place, so a failed rewrite destroys the previous good file - src/pyutilz/core/serialization.py:108
- **Disposition**: RESOLVED - fixed in 03350f2: serialize makes the bytes first and puts them in place in one step (tests/core/test_atomic_write.py::TestOnAFullDisk::test_a_dump_stays_readable).
- **Verification**: CONFIRMED - added by the verifier; reproduced with a simulated ENOSPC.
- **Problem**: The path is opened for writing directly, which truncates the existing file before the new bytes are on disk. `atomic_write_bytes`, which writes to a temp file and replaces, exists in the same module and is not used here.
- **Failure scenario**: Observed: a second serialize to the same path that fails in write() leaves a broken file, and unserialize then raises PickleVerificationError. The earlier version is lost.
- **Suggested fix**: Build the bytes first and write through `atomic_write_bytes` when a path is given, then write the sidecar. Regression test to add: a write that raises leaves the old payload readable.

### CORE-25 (P2) the JSON backends disagree, and orjson silently turns integers beyond 64 bits into floats, although the docstring says all three give the same output - src/pyutilz/core/jsonlib.py:87
- **Disposition**: RESOLVED - fixed in 2e7e7b6: long digit runs are parsed by the stdlib, number keys sort as text, the docstring names what differs; test tests/test_audit_batch_imports.py
- **Verification**: CONFIRMED - added by the verifier; reproduced for orjson and stdlib; msgspec is not installed here and was not run. This replaces the "clean" verdict on jsonlib.py in the auditor's summary.
- **Problem**: `loads` returns whatever the selected backend produces. orjson parses an integer above 2**64 as float; the standard library keeps it exact. The dump side also differs: sort order of non-string keys, mixed key types, datetime/UUID/dataclass/enum values and a `default` that returns NaN. Which behaviour a user gets depends on which optional package is installed.
- **Failure scenario**: Observed: loads("18446744073709551617") is 1.8446744073709552e+19 with orjson and exact with stdlib. dumps({10: 1, 9: 2}) with key sorting and non-string keys gives {"10":1,"9":2} with orjson and {"9":2,"10":1} with stdlib. A git checkpoint holding a wei amount came back as {"wei": 1.2345678901234568e+29}.
- **Suggested fix**: Correct the docstring, and make the lossy case safe: when the text contains an integer literal of 20 or more digits, parse with the standard library. Sort keys as strings in all backends. Add a parametrised parity test over the installed backends covering big integers, non-string keys, datetimes and NaN from default.

### CORE-26 (P3) _decompress_capped accepts a truncated zlib stream without an error - src/pyutilz/core/serialization.py:158
- **Disposition**: RESOLVED - fixed in 6736371: a truncated stream raises zlib.error; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The function uses a decompressobj with a size cap but never checks `decompressor.eof`, so a stream without its adler32 trailer is accepted and the checksum is never verified.
- **Failure scenario**: Observed: the last 4 bytes of a compressed payload were cut and the data was returned as if intact. With verify_sidecar=False there is no other integrity check.
- **Suggested fix**: After the last chunk raise zlib.error (or the module's own error) when `eof` is False. Regression test to add: a payload cut by 4 bytes raises.

### CORE-27 (P3) a sidecar made with the advised sha256sum command is refused on Windows - src/pyutilz/core/safe_pickle.py:235
- **Disposition**: RESOLVED - fixed in 3453402: a leading backslash of sha256sum output is dropped; test tests/test_core_matrix_archive.py
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The error text (lines 219 and 227) tells the user to create the sidecar with sha256sum. GNU sha256sum puts a backslash in front of the digest when the file name contains a backslash, as Windows paths do. The parser compares the first token as it is.
- **Failure scenario**: Observed: a correct sidecar whose line starts with a backslash fails verification. A user who follows the advice gets a second refusal that suggests corruption.
- **Suggested fix**: Strip one leading backslash from the digest token before comparing. Regression test to add: an escaped sha256sum line verifies.

### CORE-28 (P3) unserialize rejects a NamedTemporaryFile that serialize accepts - src/pyutilz/core/serialization.py:186
- **Disposition**: RESOLVED - fixed in 6736371: anything with read() is read; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The 2026-09-03 F50 fix made serialize accept the tempfile wrapper, but unserialize still tests the type strictly, so the pair does not round-trip through the same object.
- **Failure scenario**: Observed: serialize(obj, f) works, f.seek(0), unserialize(f) raises TypeError.
- **Suggested fix**: Use the same file-like test (a callable `read`) in unserialize. Regression test to add: round trip through one NamedTemporaryFile.

### CORE-29 (P3) ensure_valid_filename limits characters, not bytes, and truncation drops the extension - src/pyutilz/core/pythonlib/filesystem.py:74
- **Disposition**: RESOLVED - fixed in 63cf0b8: names are cut by bytes and keep a short extension (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The limit of 255 is applied to the number of characters. ext4 and most POSIX file systems limit the name to 255 bytes. The cut is taken from the end, so the extension goes first.
- **Failure scenario**: Observed: 255 Cyrillic characters pass and are 510 bytes in UTF-8, which Linux refuses with ENAMETOOLONG. A 300-character name ending in .csv loses the .csv.
- **Suggested fix**: Limit the UTF-8 length and cut the stem, keeping a short extension. The existing tests that pin the plain character cut have no extension and stay valid for ASCII. Regression test to add for both cases.

### CORE-30 (P3) HashableDict: equal dicts can have different hashes - src/pyutilz/core/pythonlib/filesystem.py:289
- **Disposition**: RESOLVED - fixed in 63cf0b8: the hash is that of the set of items (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The items are sorted by (type name of the key, str of the key) before hashing. 1, 1.0 and True are equal keys of different types, so equal dicts can be ordered differently and hash differently, which breaks the hash contract.
- **Failure scenario**: Observed: HashableDict({1: "a", 2.5: "b"}) == HashableDict({1.0: "a", 2.5: "b"}) is True and the hashes differ, so a set or dict lookup misses.
- **Suggested fix**: Use `hash(frozenset(self.items()))`, which needs no ordering. Regression test to add with int and float keys.

### CORE-31 (P3) flatten_keys_to_set loses the parent key of list values and splits bytes into integers, and flatten_keys_to_dict drops list values - src/pyutilz/core/pythonlib/objects.py:99
- **Disposition**: RESOLVED - fixed in 6736371: list items keep the name of their list, bytes stay one value, scalar lists are kept; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - added by the verifier; reproduced; residual of 2026-09-03 F45, which fixed only plain string values.
- **Problem**: For a non-dict iterable the items are added without the key they came from. bytes are iterated like a list. In flatten_keys_to_dict (line 54) a list of scalars contributes nothing.
- **Failure scenario**: Observed: {"a": ["x", "y"]} and {"b": ["x", "y"]} flatten to the same set; a bytes value b"ab" becomes {97, 98}; flatten_keys_to_dict({"a": [1, 2, 3], "b": 1}) returns only b. A change test built on these misses the difference.
- **Suggested fix**: Emit "key:item" for list items, treat bytes as a scalar, and keep scalar lists in flatten_keys_to_dict under their key. Regression test to add for each case.

### CORE-32 (P3) DiskCache keys that start with "tmp_" are never counted or evicted, and keys that differ only in case share a file on Windows - src/pyutilz/core/disk_cache.py:320
- **Disposition**: RESOLVED - a key that is not a safe lower-case file name goes by its digest. Tests: tests/core/test_disk_cache_files.py::TestFileNames.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: Keys go straight into the file name. The size scan and the eviction skip every name starting with "tmp_", because that is the prefix of the module's own temp files. On a case-insensitive file system two keys differing in case are the same file (path built near line 450).
- **Failure scenario**: Observed: put("tmp_x", ...) leaves total_size at 0. put("Key", 1) and put("KEY", 2), then get("Key") returns 2. Keys made by compose_key are hex digests and are not affected; hand-written keys are.
- **Suggested fix**: Reject or escape keys with the reserved prefix, and derive the file name from a digest when the key is not lower-case hex. Regression test to add for both.

### CORE-33 (P3) get_image_properties logs a whole undecodable binary field at WARNING - src/pyutilz/core/image.py:49
- **Disposition**: RESOLVED - fixed in 9a4049b: the warnings give the field and the number of bytes, never the value (tests/test_image_audit_fixes.py::test_bytes_that_are_no_text_are_logged_with_their_size_only)
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: When a bytes property cannot be decoded, the warning includes the complete value. ICC profiles and EXIF blocks are commonly several kilobytes and cannot be decoded as text.
- **Failure scenario**: Observed: one JPEG with a 3000-byte ICC profile produced a single log message of 12050 characters. Running over a folder of photos floods the log, and EXIF can hold location data.
- **Suggested fix**: Log the field name and the length only. Regression test to add: the message stays under a fixed length for a large ICC profile.

### CORE-34 (P3) datetime_to_unix_ts truncates towards zero, so times before 1970 are one second late - src/pyutilz/core/pythonlib/datetimes.py:79
- **Disposition**: RESOLVED - fixed in ebfa25b: floor division; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The conversion uses int(), which rounds negative values up, while the sibling datetime_to_utc_timestamp rounds down.
- **Failure scenario**: Observed: for a moment 1.5 seconds before the epoch the function returns -1 and the sibling returns -2.
- **Suggested fix**: Use floor division on the timedelta (`delta // timedelta(seconds=1)`). Regression test to add with a pre-1970 value that has microseconds.

### CORE-35 (P3) str_to_class raises a bare KeyError for a module that is not imported yet - src/pyutilz/core/serialization.py:55
- **Disposition**: RESOLVED - fixed in 6736371: ImportError for a module that is not imported; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The module is looked up in sys.modules and is never imported, so the result depends on what the process happened to import earlier.
- **Failure scenario**: Observed: str_to_class("colorsys.Foo") raises KeyError: 'colorsys' in a fresh process, with no hint that the module only needs importing.
- **Suggested fix**: Either call importlib.import_module (only if class names are trusted, which the docstring must then say) or raise ImportError with a clear message. Regression test to add for the chosen contract.

### CORE-36 (P3) hash_object raises UnicodeEncodeError on a string with a lone surrogate - src/pyutilz/core/disk_cache.py:244
- **Disposition**: RESOLVED - text is encoded with surrogatepass, in compose_key too. Test: tests/core/test_hash_parts.py::TestOtherObjects::test_half_of_a_surrogate_pair_is_hashed.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: Strings are encoded with strict UTF-8, while the object-array branch in the same module uses "backslashreplace". File names from os.listdir on POSIX and scraped text can hold lone surrogates.
- **Failure scenario**: Observed: hash_object("\ud800") raises UnicodeEncodeError, so a cache lookup crashes the caller.
- **Suggested fix**: Encode with "surrogatepass", which stays injective and does not change existing digests. Regression test to add.

## Found while the findings were being fixed

### CORE-37 (P2) DiskCache counts, evicts and clears files that it did not write - src/pyutilz/core/disk_cache.py:581 and :616

- **Disposition**: RESOLVED - only files with the names the cache gives, a payload with its checksum, are counted, evicted and cleared. Test: tests/core/test_disk_cache_files.py::TestFilesOfSomebodyElse.
- **Verification**: CONFIRMED - reproduced with a foreign file in the cache folder: clear() deleted it, and eviction took it first because it was the oldest. (added by the main session while fixing)
- **Problem**: The folder is scanned without a look at the names, so every file in it counts towards max_size_bytes and is a candidate for deletion; clear() unlinks every file.
- **Failure scenario**: cache_dir points at a folder that also holds other data (a download folder, a project folder): a put that exceeds the limit deletes the user's oldest files there.
- **Fix**: Only a payload with the name the cache gives and its checksum beside it is counted, evicted and cleared.
