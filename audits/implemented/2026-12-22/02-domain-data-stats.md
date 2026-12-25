# Domain audit: data and stats (DATA, 2026-12-22)

## Summary

Scope: src/pyutilz/data/ (pandaslib/ subpackage, polarslib/ subpackage, numpylib.py, numbalib.py, git_checkpoint_cache.py, __init__.py) and src/pyutilz/stats/ (normality.py, __init__.py). Commit 10d19e9, git master.

Read in full, every line: stats/normality.py, stats/__init__.py, data/numpylib.py, data/numbalib.py, data/git_checkpoint_cache.py, data/__init__.py, data/pandaslib/{__init__,_common,dtypes,frames,io_ops,benchmarks}.py, data/polarslib/{__init__,_common,columns,frames,binning,aggregations}.py.

Read CLAUDE.md first and grepped audits/implemented/ (2026-09-02 and 2026-09-03 data-stats dispositions, 2026-10-15 numerics) for every module touched. Re-checked as still fixed in the current code: the exact min==max no-change tests, the NaN/null split in clean_numeric, the Decimal guards in columns.py and binning.py, the empty/single-row guards in bin_numerical_columns and _cols_matching, the identifier-like text guard in dtypes.py, the index-preserving share_dataframe, the textual-index note on concat_and_flush_df_list, and the lossless int path in share_dataframe. Those are not re-raised.

Checked and found clean (by reading plus scratch runs under D:/Temp/AppData/Local/Temp/claude/s/422006088583/scratchpad/DATA):
- stats/normality.py: dagostino_k2 agrees with scipy.stats.normaltest to 1e-14 on a 500-point normal sample (statistic 2.866292 both, p 0.2385572 vs 0.2385571) and on a 50-point uniform sample (5.048126 both). Skew transform (Y, beta2, W2, delta, alpha), kurtosis Anscombe-Glynn (Eg2, Vg2, A) and the chi2(2) p-value match the published formulas. anderson_darling_normal: A^2 sum indices, the (1 + 0.75/n + 2.25/n^2) correction, the four Stephens case-3 p-polynomials and the 0.752 alpha=0.05 table all check out. normality_verdict constant-sample branch and subsampling are sound.
- numpylib.get_topk_indices: NaN handling, the k==1 argmax path and require_finite semantics read correctly; no defect found by reading.
- git_checkpoint_cache: temp-file-then-replace writes, gzip mtime=0, restore-on-empty logic. A dict with int keys raises TypeError at write (orjson), which is loud and matches the documented JSON-object contract, so it is not reported.
- pandaslib dtypes: the round-trip and power-selection logic in _reduce_group and _select_target_power, float32 mantissa check, ensure_dataframe_float32_convertability. optimize_dtypes with 2**64 as a float64 value stays float64 (no overflow), so no uint64 finding.
- polarslib binning: Int16 input with the same range as the Int8 failure bins correctly (see DATA-1), mi_for_column drop_nulls path and entropy normalisation are consistent.

Counts by severity after verification: P0 1, P1 6, P2 16, P3 14. Total 37 (DATA-1 to DATA-12 from the auditor, DATA-13 to DATA-37 added by the verifier; the total includes the refuted DATA-4).

#### Verification pass

A second agent re-read every module of the scope except the three package facades (data/__init__.py, pandaslib/__init__.py, polarslib/__init__.py) and re-ran the auditor's scenarios with its own scripts (w1.py to w4.py in the DATA scratch folder). Result for the 12 auditor findings: 11 confirmed, 1 refuted (DATA-4). Wrong line numbers corrected in the headings of DATA-2, DATA-4 and DATA-8. The "clean" notes above do not hold for dagostino_k2 and the constant-sample branch (DATA-17, DATA-29), get_topk_indices (DATA-35), the dtypes mantissa check (DATA-13) and the git checkpoint writer (DATA-34). Not covered: the GPU engine, a real HDF sweep (installed tables 3.8.0 is too old for pandas 3), older polars and pandas versions, Python 3.8, callers in downstream projects, and the test suite, which was not run.

Reproduction notes: findings marked "reproduced" were run with the installed checkout on polars 1.x and pandas 3.x on Windows, Python 3.11 (D:/ProgramData/anaconda3/python.exe) with PYUTILZ_KERNEL_CACHE_DIR set to the scratch folder. Findings marked "by reading" were not executed.

## Findings

### DATA-1 (P1) bin_numerical_columns subtracts the minimum in the integer column dtype, so Int8 or Int16 inputs wrap around and get silently wrong bins - src/pyutilz/data/polarslib/binning.py:392
- **Disposition**: RESOLVED - the shift by the minimum is made in UInt64 or Int64, and in Float64 only when the span fits neither. Float64 for every integer column, as suggested, would merge neighbouring 19-digit ids. Test: tests/data/polarslib/test_binning.py::TestIntegerColumns.
- **Verification**: CONFIRMED - reproduced: [0, 2, 5, 0, 0] with cleaning off and on. An Int32 column [-2e9, 0, 2e9] gives [0, 5, 0], so the defect is not limited to small dtypes.
- **Problem**: `_bin_expression` computes `binned_col = ((col_expr - min_val) / bin_width).floor()`. For an integer column, `col_expr - min_val` is evaluated in the column's own dtype (only Decimal is cast to Float64 by `_float_binning_inputs`, binning.py:135-137). When the column span exceeds the dtype range the subtraction wraps, so high values land in bin 0. This is an ordinary input: a small-integer column such as an Int8 score, age or code with a span above 127.
- **Failure scenario**: `df = pl.DataFrame({"a": pl.Series([-100, -50, 0, 50, 100], dtype=pl.Int8), "t": [0, 1, 0, 1, 0]})`; `bin_numerical_columns(df, target_columns=["t"], num_bins=10, clean_features=False, clean_targets=False)`. Observed: `'a': [0, 2, 5, 0, 0]`. Correct uniform bins are [0, 2, 5, 7, 9]; the values 50 and 100 wrap to bin 0. Direct check: `pl.DataFrame({"a": pl.Series([-100, 100], dtype=pl.Int8)}).select(pl.col("a") - (-100))` returns `[0, -56]`. The same frame as Int16 bins correctly to [0, 2, 5, 7, 9], so the defect is the dtype arithmetic. The downstream entropy and MI features then inherit the corrupted bins silently.
- **Suggested fix**: cast integer inputs to Float64 (or at least Int64) before the subtraction, in `_float_binning_inputs` or in `_bin_expression`, not only for Decimal. Regression test: Int8 column [-100, -50, 0, 50, 100] with num_bins=10 must bin to [0, 2, 5, 7, 9] with and without clean_features; a second case with UInt8 covering 0..255 must also be monotone.
- **Corrected fix (verifier)**: Cast to Float64, not Int64: an Int64 column can span more than 2**63 as well. Add the Int32 case to the regression test.

### DATA-2 (P2) polars drop_constant_columns treats a column with one non-null value plus nulls as constant, and drops every numeric column of a zero-row frame - src/pyutilz/data/polarslib/frames.py:62
- **Disposition**: RESOLVED - fixed in d58eb89: a column with one number among nulls stays, and a frame of 0 or 1 rows is returned as it is (tests/data/polarslib/test_frames_behaviour.py::TestDropConstantColumns). Binning keeps its own test of minimum against maximum on purpose, because its bins lie between the two.
- **Verification**: CONFIRMED - reproduced: ['y'] for the first frame and [] for the zero-row frame. A one-row frame also loses every column. The line in the heading was wrong (433 to 62). The same test is used in binning.py:229.
- **Problem**: The no-change test is `if (min_val is None or max_val is None) or min_val == max_val:`. For `[1.0, None, None]` min and max are both 1.0, so the column is dropped. The pandas sibling was deliberately changed to count nulls as a value (`nunique(dropna=False)`, pandaslib/frames.py docstring of get_suspiciously_constant_columns: a rare-event indicator with one real observation plus nulls was dropped here while the sibling kept it), so the two screens still disagree on the same data. Separately, on a zero-row frame every min and max is None, so every numeric column is reported as constant.
- **Failure scenario**: `drop_constant_columns(pl.DataFrame({"x": [1.0, None, None], "y": [1, 2, 3]})).columns` returns `['y']` (x dropped). The pandas `remove_constant_columns` on the equivalent frame keeps x. `drop_constant_columns(pl.DataFrame({"x": pl.Series([], dtype=pl.Float64), "y": pl.Series([], dtype=pl.Int64)})).columns` returns `[]`, so an empty inference batch silently loses its entire feature set.
- **Suggested fix**: count null as its own value (a column is constant when `n_unique()` over the full column, nulls included, is at most 1), matching the pandas screen; return a zero-row frame unchanged, or only drop columns when at least one row is present. Regression tests: the `[1.0, None, None]` frame keeps x; a zero-row numeric frame keeps all columns; an all-null column is still dropped.

### DATA-3 (P2) Feature column order depends on the process hash seed because _without builds its result from a set - src/pyutilz/data/polarslib/aggregations.py:179
- **Disposition**: RESOLVED - the order of the fields is kept. Test: tests/data/polarslib/test_aggregations.py::TestWithout::test_the_order_of_the_fields_is_kept.
- **Verification**: CONFIRMED - reproduced: three different orders in three processes, two with fixed and one with a random hash seed.
- **Problem**: `return list(set(fields) - set(excluded)) if fields else fields`. Every `exclude_fields` run therefore reorders the boolean, ts-diff, numerical and categorical field lists in an order that changes between interpreter processes (string hashing is randomised). `build_aggregate_features_polars` builds its expressions from these lists in that order, so the output column order of `create_ts_features_polars` is not reproducible run to run.
- **Failure scenario**: with the same call and six numerical fields, `_without(["alpha_px", "beta_vol", "gamma_qty", "delta_fee", "epsilon_tax", "zeta_fx"], ["zeta_fx"])` returns `['beta_vol', 'delta_fee', 'alpha_px', 'epsilon_tax', 'gamma_qty']` under PYTHONHASHSEED=1 and `['epsilon_tax', 'delta_fee', 'gamma_qty', 'alpha_px', 'beta_vol']` under PYTHONHASHSEED=2. A feature matrix built positionally in one run (for example a model saved and reloaded in another process) gets its columns silently permuted.
- **Suggested fix**: keep the caller's order: `excluded_set = set(excluded); return [f for f in fields if f not in excluded_set]`. Regression test: run the filter twice under two different PYTHONHASHSEED subprocesses, or assert the returned list equals the input order with the excluded items removed.

### DATA-4 (P3) set_random_seed documents seeding numpy but only seeds numba's internal generator, so numpy draws are not reproducible - src/pyutilz/data/numbalib.py:36
- **Disposition**: NOT A DEFECT - set_random_seed is documented as seeding numba before a numba function is called; seeding numpy as well would silently change the global state of callers.
- **Verification**: REFUTED - numpy draws are indeed not repeatable after set_random_seed, but nothing promises that. The quoted docstring belongs to set_numba_random_seed and says "in numba context"; set_random_seed is documented as a wrapper "before calling numba function". The proposed fix would silently change the global numpy state of callers. The heading line was wrong too.
- **Problem**: `set_random_seed` is documented as "Set random seed for numpy random number generator" and delegates to `set_numba_random_seed`, which is an `@njit` function calling `np.random.seed` (numbalib.py:164-171). Inside numba that seeds numba's own generator state, not the process-wide numpy RNG used by ordinary Python code. Callers who call `set_random_seed(...)` and then draw with `np.random` get unseeded results.
- **Failure scenario**: `set_random_seed(7); a = np.random.rand(3); set_random_seed(7); b = np.random.rand(3)` gives `np.array_equal(a, b) == False`. A pipeline that relies on this for reproducible splits or sampling silently diverges between runs.
- **Suggested fix**: in `set_random_seed`, also call `np.random.seed(random_seed)` from Python (keep the njit seed for numba callers), and state in the docstring that both generators are seeded. Regression test: two calls to set_random_seed(7) followed by np.random.rand(3) return equal arrays.

### DATA-5 (P2) create_ts_features_polars clamps fragile statistics to a hard-coded 0.0, ignoring the caller's nans_filler - src/pyutilz/data/polarslib/aggregations.py:983-987
- **Disposition**: RESOLVED - the caller's nans_filler is used in the final step. Test: tests/data/polarslib/test_ts_features.py::TestFiller.
- **Verification**: CONFIRMED - reproduced end to end: with nans_filler=-1.0 the columns x_skew and ts_tsd_skew are [0.0, 0.0]. Correction: the weighted means do not get -1.0 either, they get 0.0 as well (see DATA-21).
- **Problem**: `nans_filler` is accepted through `**kwargs` and forwarded to `build_aggregate_features_polars` (aggregations.py:946), where it applies to weighted means and time-diff statistics. The final stage then runs `clean_numeric(fragile_cols.cast(dtype=dtype))` with the default `nans_filler=0.0`, which rewrites the NaN/inf of every skew, kurtosis, entropy, c3, cid_ce, corr and linreg column to 0.0. A caller who asked for `nans_filler=-1.0` gets -1.0 for the weighted features and 0.0 for the skew features.
- **Failure scenario**: a group with constant values gives skew NaN. Reproduced on the build output of `build_aggregate_features_polars(..., numaggs=["skew"], nans_filler=-1.0)` plus the same final expression: the raw `x_skew` is `[nan, nan]`, and after the final stage it is `[0.0, 0.0]`, not -1.0. (Reproduced by applying the identical final-stage expression to the build output, not by calling create_ts_features_polars end to end.)
- **Suggested fix**: thread `nans_filler` into the final `clean_numeric` call (pull it out of kwargs in create_ts_features_polars and pass it explicitly to build as well), and document which features it covers. Regression test: `create_ts_features_polars` with nans_filler=-1.0 on a constant group yields -1.0 in `*_skew`.

### DATA-6 (P2) _optimize_and_maybe_resave writes to a file named ".pckl" in the working directory when the source name has no extension - src/pyutilz/data/pandaslib/io_ops.py:116
- **Disposition**: RESOLVED - a frame saved again lands beside its source. Test: tests/data/pandaslib/test_io_ops_files.py::TestWhereAFileIsSavedAgain::test_it_goes_beside_its_source.
- **Verification**: CONFIRMED - reproduced: ".pckl" appeared in the working directory and nothing next to the source. A dot in a folder name breaks the path in the same way.
- **Problem**: The output path is built as `f"{'.'.join(filename.split('.')[:-1])}.{write_extension}"`. For a source with no dot in its name, `split('.')[:-1]` is empty and the result is `".pckl"`, a relative hidden file in the current directory, instead of a file beside the source. Such a file can also overwrite an existing `.pckl` in whatever directory the process is run from. The source is not re-saved at all, and the caller is not told.
- **Failure scenario**: `read_stats_from_multiple_files(folder=..., template="*", optimize=True, save_on_successful_optimization=True)` over a folder containing `features_noext`. Reproduced by calling `_optimize_and_maybe_resave(pd.DataFrame({"v": [1, 2, 3]}), "<tmpdir>/features_noext", 1.0, "to_pickle", "pckl", True, 0.0, 0.0)`: the tmpdir stays empty and the working directory gains a `.pckl` file (the scratch run created one in the repo root, which was removed).
- **Suggested fix**: use `os.path.splitext(filename)[0] + "." + write_extension`, which keeps the directory and handles extension-less names. Regression test: an extension-less source in a temp directory is re-saved next to itself, and nothing is written to the working directory.

### DATA-7 (P3) Uninformative fraction is reported as 1.0 when every value is rare, although the documented contract requires exactly one surviving value - src/pyutilz/data/pandaslib/frames.py:129-133
- **Disposition**: RESOLVED - fixed in a65a653: a column is uninformative when one value is left after the rare ones, as the docstring says (tests/data/pandaslib/test_frames_columns.py::TestUninformativeColumns).
- **Verification**: CONFIRMED - reproduced: {"x": 1.0} for the 50/50 frame. The helper docstring says "at most one" while the public docstring says exactly one, so the two texts must be aligned too.
- **Problem**: In `_rare_and_uninformative_from_value_counts`, `non_rare = stats[stats > rare_threshold]` followed by `if len(non_rare) > 1: return col_rare, None`. With zero surviving values the check passes, `non_rare_count` becomes 0 and the function returns `1 - 0 / col_total == 1.0`. The polars-list twin (`_rare_and_uninformative_from_lists`, same file lines 109-113) has the same gap. The showcase_df_columns docstring says uninformative means "after dropping all rare values, only 1 unique value remains".
- **Failure scenario**: `showcase_df_columns(pd.DataFrame({"x": ["a"] * 50 + ["b"] * 50}), use_markdown=False, use_print=False, max_unique_percent=0.5)` returns `({'x': ['a', 'b']}, {'x': 1.0})`. A perfectly balanced binary column is flagged as uninformative with the maximum score. Needs max_unique_percent at or above the top value's share, so it is unusual, but it is a silent wrong verdict in a feature-selection screen.
- **Suggested fix**: return `(col_rare, None)` unless exactly one value survives (`if len(non_rare) != 1`), in both helpers. Regression test: the 50/50 frame with max_unique_percent=0.5 yields no uninformative entry for x.

### DATA-8 (P3) cast_f64_to_f32 silently turns Float64 values beyond the float32 range into inf - src/pyutilz/data/polarslib/columns.py:132
- **Disposition**: RESOLVED - fixed in d58eb89: a warning names the columns whose values became infinite (tests/test_columns.py::TestValuesBeyondFloat32)
- **Verification**: CONFIRMED - reproduced: [inf, 1.5]. The line in the heading was wrong (363 to 132).
- **Problem**: `return df.with_columns(pl.col(*int_types, pl.Float64).cast(pl.Float32))`. Only the integer columns get a range warning (the lines above it); float values above about 3.4e38 become inf with no log line and no mention in the docstring. The pandas sibling `convert_float64_to_float32` documents the overflow explicitly, so the two mirrors diverge.
- **Failure scenario**: `cast_f64_to_f32(pl.DataFrame({"f": [1e39, 1.5]}))` returns `{'f': [inf, 1.5]}` with no warning. A downstream sum or ratio then propagates inf without any trace of the cast.
- **Suggested fix**: warn when any Float64 value has magnitude above the float32 max (finite values only), and state the overflow in the docstring. Regression test: 1e39 in the frame produces a logged warning naming the column.

### DATA-9 (P3) The no-filter subgroup inherits the categorical list left by the previous filtered subgroup - src/pyutilz/data/polarslib/aggregations.py:857
- **Disposition**: RESOLVED - the block without a filter always starts from the original list. Test: tests/data/polarslib/test_aggregations.py::TestSubgroups::test_the_block_without_a_filter_has_every_category_whatever_the_order.
- **Verification**: CONFIRMED - reproduced: with the filtered subgroup first the side_nunique feature is missing, with the other order it is present.
- **Problem**: `categorical_fields = _subgroup_categoricals(orig_categorical_fields, filter_field) if filter_field else categorical_fields`. For a falsy filter_field the else branch keeps whatever the previous loop iteration assigned, not the original list. The result depends on the order of the `subgroups` dict: a filtered subgroup placed before the no-filter entry removes its filter column from the no-filter block as well. Not reproduced, by reading.
- **Failure scenario**: `subgroups={"side": ["buy"], "": [""]}` with `categorical_fields=["side", "venue"]`: the no-filter block is built from `["venue"]` only, so `side_nunique` disappears from the unfiltered features, whereas `subgroups={"": [""], "side": ["buy"]}` keeps it. The same caller input yields different feature sets.
- **Suggested fix**: in the else branch use `orig_categorical_fields.copy()`, so every subgroup starts from the original list. Regression test: the no-filter block includes `side_nunique`-style features regardless of subgroup dict order.

### DATA-10 (P3) benchmark_dataframe_compression changes the process-wide warnings filter on every call - src/pyutilz/data/pandaslib/benchmarks.py:256
- **Disposition**: RESOLVED - fixed in a65a653: the warning filter holds for the run only (tests/test_benchmarks_survivors.py::TestFullBenchmarkWiring::test_performance_warnings_are_ignored_during_the_run_and_only_then).
- **Verification**: CONFIRMED - reproduced: warnings.filters grew from 10 to 11 entries after one call.
- **Problem**: `warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)` runs inside a public library function and is never reverted. Every caller's later PerformanceWarning is silenced for the rest of the process, and each call inserts another duplicate filter at the front of the list. Not reproduced, by reading.
- **Failure scenario**: an application calls the benchmark once, then runs an unrelated pandas workload that emits PerformanceWarning about fragmented frames; the warning is suppressed with no trace. Repeated benchmark calls grow `warnings.filters`.
- **Suggested fix**: scope the suppression with `with warnings.catch_warnings(): warnings.simplefilter(...)` around the sweep. Regression test: after the call, `warnings.filters` is unchanged.

### DATA-11 (P3) read_stats_from_multiple_files reads one file when max_files=0 - src/pyutilz/data/pandaslib/io_ops.py:183-185
- **Disposition**: RESOLVED - max_files of 0 or less reads and deletes nothing. Test: tests/data/pandaslib/test_io_ops_files.py::TestWhichFilesAreMerged::test_a_limit_of_no_files_reads_and_deletes_nothing.
- **Verification**: CONFIRMED - reproduced: one file (1 row) was read with max_files=0.
- **Problem**: The file is appended to `lst` before the limit is checked, and the check is `if len(lst) >= max_files: break`. With `max_files=0` the first iteration already satisfies `1 >= 0`, so one file is read and merged even though the caller asked for none. Not reproduced, by reading.
- **Failure scenario**: `read_stats_from_multiple_files(folder="features", max_files=0)` merges the first matching file into `joint_features.pckl` and can delete it with `delete_after=True`.
- **Suggested fix**: treat `max_files <= 0` as "no files" (return None before collecting), or validate it and raise. Regression test: max_files=0 returns None and leaves the folder untouched.

### DATA-12 (P3) read_parquet_with_pyarrow fails with an unrelated TypeError when pyarrow is not installed - src/pyutilz/data/pandaslib/io_ops.py:283
- **Disposition**: RESOLVED - the ImportError names the extra pyutilz[pandas]. Test: tests/data/pandaslib/test_io_ops_files.py::test_reading_parquet_without_pyarrow_names_the_extra.
- **Verification**: CONFIRMED - reproduced with the module attribute dataset set to None: TypeError.
- **Problem**: `_common.py:42-45` sets `dataset = None` when pyarrow is absent, and `read_parquet_with_pyarrow` calls `_facade.dataset(path)` unguarded at io_ops.py:283 and :285. The caller gets `TypeError: 'NoneType' object is not callable` instead of an actionable "install pyarrow" message. Not reproduced, by reading.
- **Failure scenario**: in a core-only install, `read_parquet_with_pyarrow("data.parquet", 10)` raises the TypeError above.
- **Suggested fix**: check `_facade.dataset is None` at the top and raise ImportError naming the pyarrow extra. Regression test: with pyarrow blocked, the call raises ImportError.

### DATA-13 (P0) optimize_dtypes with default arguments changes 8-digit integers held as float (dates such as 20240115, ids) by casting them to float32 - src/pyutilz/data/pandaslib/dtypes.py:259
- **Disposition**: RESOLVED - a float column goes to float32 only when it holds every value exactly or, for fractions, when rounding to 6, 7 or 8 significant digits gives the column back; whole numbers must stay exact. Tests: tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::test_a_float_column_that_float32_would_change_stays_as_it_is, test_a_float_column_that_float32_holds_is_still_reduced, test_different_values_never_become_one.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: An integer column with one missing value is float64 in pandas. The mantissa check decides that float32 is enough from a count of decimal digits, but float32 holds integers exactly only up to 2**24 (16777216). The 2026-09-02 F09 disposition documents the check as decimal-digit fidelity with only the last bits lost; here whole decimal digits change, so that disposition does not cover it. The exact comparison exists but is opt-in (exact_float_roundtrip).
- **Failure scenario**: Observed with default arguments: [20240115, 20240116, 20240117, NaN] becomes float32 [20240116, 20240116, 20240116, NaN]. Three dates collapse into one. Joins, group-bys and time ordering on the column are then silently wrong.
- **Suggested fix**: When the finite values are integral, require them to survive float64 to float32 to float64 exactly, whatever the value of exact_float_roundtrip. A max-abs bound of 2**24 is a cheap first test. Regression test to add: the frame above keeps float64 (or goes to a nullable integer), and [1.5, 0.1, NaN] is still reduced.

### DATA-14 (P1) optimize_dtypes merges distinct text values that look numeric - src/pyutilz/data/pandaslib/dtypes.py:140
- **Disposition**: RESOLVED - a text column becomes a number only when the numbers, written in one style, give every text back. Tests: tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::test_text_that_a_number_would_not_give_back_stays_text, test_numbers_written_in_one_style_become_numbers, test_objects_that_are_numbers_keep_their_value.
- **Verification**: CONFIRMED - added by the verifier; reproduced; residual of 2026-09-03 F05, whose guard covers only some identifier-like text.
- **Problem**: A text column that parses as numbers is converted. The guard regex (line 26) does not cover long digit strings, trailing zeros after a decimal point, underscores, exponents or the words nan and inf, so the conversion is not reversible.
- **Failure scenario**: Observed: three different 20-digit ids become the single uint64 value 12345678901234567168; "1.1" and "1.10" both become 1.1; "1_0" and "10" both become 10; "1e5" becomes 100000; the texts "nan" and "inf" become NaN and infinity.
- **Suggested fix**: Convert only when the text of the converted number reproduces every original string (after an agreed canonical form), or at the least when nunique is unchanged and every value matches a strict pattern. Regression test to add, parametrised over the cases above.

### DATA-15 (P1) weighted means are biased towards zero when the value column has nulls - src/pyutilz/data/polarslib/aggregations.py:140
- **Disposition**: RESOLVED - a row whose value or weight is missing or not finite is in neither sum; the product is taken in Float64, as small integers also wrapped around. Test: tests/data/polarslib/test_aggregations.py::TestWeightedMean.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The numerator `sum(value * weight)` skips rows whose value is null, but the denominator sums the weights of all rows.
- **Failure scenario**: Observed: x = [10, None], w = [1, 1] gives 5.0, the correct weighted mean is 10.0. Every wmean feature over a column with gaps is wrong by the share of missing weight, with no warning.
- **Suggested fix**: Sum only the weights of rows where the value is not null (`weight.filter(value.is_not_null())`, or a when/then), and the same for NaN when cleaning is on. Regression test to add: the frame above gives 10.0.

### DATA-16 (P1) read_stats_from_multiple_files(delete_after=True) deletes its own joint file when that file is in the source folder - src/pyutilz/data/pandaslib/io_ops.py:156
- **Disposition**: RESOLVED - the joint file is read first, does not count towards max_files and is never deleted; it is written beside the target and moved into place. Test: tests/data/pandaslib/test_io_ops_files.py::TestJointFileAmongItsSources.
- **Verification**: CONFIRMED - added by the verifier; reproduced; the delete is at line 219.
- **Problem**: The source list comes from a glob over the folder. When the joint file is written to the same folder and its name matches the template, the next call reads it as a source, writes the new joint file to the same path and then deletes every source, including that path.
- **Failure scenario**: Observed: the second run returned 2 rows and left the folder empty. All accumulated data on disk was lost.
- **Suggested fix**: Leave the joint output path (compared with os.path.samefile or normalised realpath) out of the sources to delete, read it once as the accumulated part, and delete only after the new file was written. Regression test to add: two consecutive runs with delete_after=True keep the joint file with all rows.

### DATA-17 (P1) dagostino_k2 treats strongly platykurtic samples as perfectly normal (p = 1) - src/pyutilz/stats/normality.py:170
- **Disposition**: RESOLVED - the signed cube root is taken, as in scipy, for both signs of the denominator. One deliberate difference: at a skewness of exactly 0 scipy puts 1 in its place and reports a score near 1, here it is 0. Tests: tests/stats/test_normality_kernels.py::test_matches_scipy_normaltest_on_samples_with_light_tails, test_an_exactly_symmetric_sample_has_no_skewness_score.
- **Verification**: CONFIRMED - added by the verifier; reproduced against scipy.stats.normaltest. This corrects the "clean" verdict in the auditor's summary.
- **Problem**: When the denominator of the Anscombe-Glynn cube root is negative, the code sets Z_kurt to 0. That happens exactly for very light tails, where the statistic should be large. The docstring says the function matches scipy, and the module text says both formal tests catch such samples.
- **Failure scenario**: Observed: a +1/-1 sample with n=1000 gives K2=0, p=1 (scipy: 3764.46, p=0); a bimodal sample at +-3 gives 0.0955, p=0.95 (scipy: 5459.3); an arcsine sample gives 0.19 (scipy: 4351.8). normality_verdict still rejects through Anderson-Darling, but direct callers of dagostino_k2 get the opposite answer.
- **Suggested fix**: Do what scipy does: `term2 = sign(denom) * cbrt((1 - 2/A) / abs(denom))`, and return NaN only when denom is exactly 0. Regression test to add: the three samples above agree with scipy to 1e-9.

### DATA-18 (P1) create_ts_features_polars(dtype=Float32) also casts group keys and index columns, which merges large ids - src/pyutilz/data/polarslib/aggregations.py:989
- **Disposition**: RESOLVED - only the features are cast; group keys, the index and the window boundaries keep their type. Test: tests/data/polarslib/test_ts_features.py::TestKeys.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The final cast (lines 989-990) is applied to every Float64 or numeric column of the result, not only to the features, so integer or float keys above 2**24 are rounded. On a LazyFrame there is no warning.
- **Failure scenario**: Observed: the keys 16777216 and 16777217 both come back as 16777216.0, and the index comes back as [16777216.0, 16777216.0, 16777218.0, 16777220.0]. A join of the features back to the source by key attaches rows to the wrong entity.
- **Suggested fix**: Exclude the group-by and index columns from the cast. Regression test to add: key values and key dtype are unchanged for dtype=Float32.

### DATA-19 (P2) div0 and smart_ratios crash for pandas Series on pandas 3 - src/pyutilz/data/numpylib.py:123
- **Disposition**: RESOLVED - fixed in a65a653: div0 and smart_ratios take Series and lists as arrays (tests/test_numpylib.py::TestDivisionOfSeries).
- **Verification**: CONFIRMED - added by the verifier; reproduced on pandas 3.0.3.
- **Problem**: The result of the division is turned into an array without a copy and then written to. With copy-on-write in pandas 3 that array is read-only.
- **Failure scenario**: Observed: div0(pd.Series(...), pd.Series(...)) raises ValueError "assignment destination is read-only".
- **Suggested fix**: Take `np.array(c, copy=True)` before writing, or compute with np.divide(..., where=...) into a fresh array. Regression test to add with Series input.

### DATA-20 (P2) create_ts_features_polars does not pass engine on, so a GPU request builds the CPU feature set - src/pyutilz/data/polarslib/aggregations.py:946
- **Disposition**: RESOLVED - the builder is told whether the engine is a GPU one. Test: tests/data/polarslib/test_ts_features.py::TestEngine.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The function takes `engine` and uses it for the collect, but does not forward it to build_aggregate_features_polars, which picks its expressions by engine.
- **Failure scenario**: Observed: with engine="gpu" the builder was called with only {"dtype": Float64}. It then includes expressions the GPU engine does not support, which means a fallback or an error, and not the feature set the builder documents for the GPU.
- **Suggested fix**: Forward `engine=engine`. Regression test to add: capture the kwargs of the builder for engine="gpu" (no GPU needed).

### DATA-21 (P2) nans_filler is accepted but has no effect on weighted, distribution and time-diff features - src/pyutilz/data/polarslib/aggregations.py:623
- **Disposition**: RESOLVED - nans_filler reaches the weighted, distribution and time-difference features, and the time-difference statistic is cleaned instead of its input. Tests: tests/data/polarslib/test_aggregations.py::TestUndefinedStatistics, tests/data/polarslib/test_ts_features.py::TestFiller.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The calls to add_weighted_aggregates (lines 623-629) do not pass nans_filler, so its default 0.0 is used. _tsd_exprs (line 393) cleans the input before the aggregation and not the result. With the hard-coded final clean of DATA-5, the parameter has no visible effect on the output.
- **Failure scenario**: Observed: a zero-weight group with nans_filler=-1.0 gives wmean 0.0. A caller who picks -1.0 so that "undefined" can be told from a true zero cannot do so.
- **Suggested fix**: Pass nans_filler through every builder, and clean results rather than inputs. Do it together with DATA-5. Regression test to add: every feature family shows the filler for an undefined group.

### DATA-22 (P2) time-weighted EWM features raise ShapeError as soon as subgroups are used - src/pyutilz/data/polarslib/aggregations.py:319
- **Disposition**: RESOLVED - the timestamps are filtered with the values. Test: tests/data/polarslib/test_aggregations.py::TestSubgroups::test_a_time_weighted_mean_sees_the_timestamps_of_the_subgroup.
- **Verification**: CONFIRMED - added by the verifier; reproduced; residual of 2026-09-03 F02, which filtered the other multi-column expressions.
- **Problem**: The value expression is filtered by the subgroup, but `by=ewm_timestamp` is not, so the two inputs have different lengths.
- **Failure scenario**: Observed: ShapeError with lengths 10 and 20 with a two-value subgroup; the same call without subgroups works.
- **Suggested fix**: Apply the subgroup filter to the timestamp expression as well. Regression test to add: EWM with a timestamp and a two-value subgroup.

### DATA-23 (P2) optimize_dtypes crashes on interval, sparse and pyarrow-backed integer columns - src/pyutilz/data/pandaslib/dtypes.py:183
- **Disposition**: RESOLVED - the numeric groups are taken from numpy dtypes by kind, so extension dtypes are left alone. Test: tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::test_an_extension_column_does_not_stop_the_others.
- **Verification**: CONFIRMED - added by the verifier; reproduced; the second place is line 360.
- **Problem**: The dtype groups are found by a substring test on the dtype name ("int", "float"), and the bit width is parsed from the rest of the name. "interval", "Sparse[int64, 0]" and "int64[pyarrow]" contain "int" but do not parse.
- **Failure scenario**: Observed: ValueError on int("erval") for an interval column (the output of pd.cut), and similar errors for Sparse[int64] and int64[pyarrow]. The whole call fails because of one column.
- **Suggested fix**: Select columns with pandas.api.types.is_integer_dtype / is_float_dtype on numpy and nullable dtypes, and skip extension types it cannot reduce. Regression test to add with one column of each kind.

### DATA-24 (P2) bin_numerical_columns raises ColumnNotFoundError when the target is Boolean, string or constant - src/pyutilz/data/polarslib/binning.py:559
- **Disposition**: RESOLVED - Boolean and text targets get one bin per class in sorted order, a constant target gets one bin with a warning, other kinds raise ValueError. Test: tests/data/polarslib/test_binning.py::TestTargetsOfEveryKind.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: Targets are looked up again in the binned frame, which holds only the numeric, non-constant columns. A target of another kind was dropped before that.
- **Failure scenario**: Observed: a Boolean, a String and a constant numeric target each raise ColumnNotFoundError. A Boolean target is the ordinary case in classification.
- **Suggested fix**: Keep targets in the frame: cast Boolean to an integer code, encode strings as category codes, and keep a constant target as one bin (or raise a ValueError that names the target). Regression test to add for the three kinds.

### DATA-25 (P2) an all-NaN float column survives drop_constant_columns and makes bin_numerical_columns fail with misleading advice - src/pyutilz/data/polarslib/frames.py:62
- **Disposition**: RESOLVED - fixed in d58eb89: a column of NaN is dropped like one of nulls (tests/data/polarslib/test_frames_behaviour.py::TestDropConstantColumns)
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The screen compares min and max. For an all-NaN column both are NaN, and NaN is not equal to NaN, so the column is kept although the docstring says it is dropped. The same test is in binning.py:229.
- **Failure scenario**: Observed: drop_constant_columns keeps the column; bin_numerical_columns raises a ValueError (binning.py:381) that tells the caller to enable clean_features, which is already on.
- **Suggested fix**: Convert NaN to null before the min/max test (`fill_nan(None)`), together with the DATA-2 change. Regression test to add for both functions.

### DATA-26 (P2) more than 25 percent NaN or inf switches off outlier clipping, so one outlier collapses all bins - src/pyutilz/data/polarslib/binning.py:271
- **Disposition**: RESOLVED - quartiles and bounds come from the finite values. Test: tests/data/polarslib/test_binning.py::TestValuesThatAreNotFinite.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The Tukey fences use quantiles of the raw column. polars orders NaN above every number, so with more than 25 percent NaN the upper quartile is NaN and no clip happens.
- **Failure scenario**: Observed: values 0..59, one 1e9 and 39 NaN give 2 distinct bins and no clip; the same column without NaN is clipped and gives 6 bins. With more than 25 percent inf the call raises "Enable clean_features", although it is enabled.
- **Suggested fix**: Compute the quantiles on finite values only. Regression test to add: the bins of the finite values are the same with and without the NaN rows.

### DATA-27 (P2) the frame returned by share_dataframe does not use the shared memory - src/pyutilz/data/pandaslib/frames.py:548
- **Disposition**: RESOLVED - fixed in a65a653: the columns of the shared frame lie in shared memory; types that cannot be shared raise and are named (tests/data/pandaslib/test_frames_columns.py::TestShareDataframe).
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The columns are written into shared buffers, but the frame is then built with the dict constructor and astype, both of which copy. The caller gets ordinary private memory, and the shared buffers are only an extra copy.
- **Failure scenario**: Observed: np.shares_memory between the returned columns and the shared arrays is False for every column. Memory use doubles, and worker processes still pickle or copy the data, so the function does the opposite of its purpose.
- **Suggested fix**: Build the frame with copy=False from the numpy views and drop the astype (allocate with the right dtype first), and keep a reference to the buffers. Regression test to add: shares_memory is True for every column. If pandas 3 cannot hold such views, say so in the docstring and return the arrays.

### DATA-28 (P2) remove_constant_columns and without_constant_columns drop every column of a pandas frame with zero or one row - src/pyutilz/data/pandaslib/frames.py:613
- **Disposition**: RESOLVED - fixed in a65a653: a frame of no rows or of one row keeps its columns (tests/data/pandaslib/test_frames_columns.py::TestFewRows).
- **Verification**: CONFIRMED - added by the verifier; reproduced; the second place is line 636.
- **Problem**: With at most one row every column has at most one distinct value. The 2026-09-02 F11 fix made get_non_stale_columns return all columns in this case, but these two functions did not get the guard.
- **Failure scenario**: Observed: a one-row and a zero-row frame both come back with no columns. A single-row inference batch loses all its features.
- **Suggested fix**: Return the frame unchanged for len(df) <= 1, as get_non_stale_columns does. Regression test to add for 0 and 1 rows, in both functions.

### DATA-29 (P2) normality_verdict does not recognise most constant samples, because their computed variance is not exactly 0 - src/pyutilz/stats/normality.py:304
- **Disposition**: RESOLVED - a constant sample is recognised by comparing its values, in all three functions. Test: tests/stats/test_normality_kernels.py::TestConstantSample.
- **Verification**: CONFIRMED - added by the verifier; reproduced. This corrects the "constant-sample branch is sound" note in the auditor's summary. The 2026-07-21 fix covers only a variance of exactly 0.
- **Problem**: The branch tests `np.var(r) <= 0.0`. For most decimal constants the mean is rounded and the variance is about 1e-34, so the sample goes on to the formal tests with a meaningless standardisation.
- **Failure scenario**: Observed: np.full(1000, 0.1) gives "non-Gaussian" with reject True; np.full(30, 0.3) gives "consistent with Normal" with K2 p=1 and a NaN Anderson-Darling statistic.
- **Suggested fix**: Test `x.max() == x.min()`. Apply the same guard in dagostino_k2 and anderson_darling_normal. Regression test to add for both samples.

### DATA-30 (P2) get_non_stale_columns raises TypeError when a column name is not a string - src/pyutilz/data/pandaslib/frames.py:579
- **Disposition**: RESOLVED - fixed in a65a653: see API-1 (tests/data/pandaslib/test_frames_columns.py::TestLabelsAndValuesOfAnyType::test_columns_with_numbers_for_names).
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: When at least one column is stale, the warning joins the names with str.join without converting them, while pandas gives integer names by default.
- **Failure scenario**: Observed: TypeError for a frame with integer column names and one stale column. Building the log text breaks the call.
- **Suggested fix**: Convert with str() only for the log text and keep the original label. Regression test to add with integer column names.

### DATA-31 (P3) optimize_dtypes turns the text columns of an empty frame into int64, and object bool columns into uint8 - src/pyutilz/data/pandaslib/dtypes.py:126
- **Disposition**: RESOLVED - a frame without rows and a column without values are not taken for numbers, object booleans become bool. Tests: tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::test_a_column_without_values_is_not_taken_for_numbers, test_booleans_stay_booleans.
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: The "all values parse as numbers" test is vacuously true for zero rows. Boolean values in an object column pass the numeric conversion.
- **Failure scenario**: Observed: an empty frame with a string column gives int64, so a later concat with real data changes dtype; an object column of True/False becomes uint8 and prints as 1/0.
- **Suggested fix**: Skip the text conversion for empty (or all-null) columns, and map object bool to bool. Regression test to add for both.

### DATA-32 (P3) the fragile-column selector misses the Lempel-Ziv features and also matches user columns - src/pyutilz/data/polarslib/aggregations.py:973
- **Disposition**: RESOLVED - the builder lists the features that can be undefined (fragile_features) instead of a search by a part of the name. Tests: tests/data/polarslib/test_aggregations.py::TestUndefinedStatistics::test_every_listed_feature_is_a_column_of_the_result, tests/data/polarslib/test_ts_features.py::TestFiller::test_a_key_named_like_a_statistic_is_left_alone.
- **Verification**: CONFIRMED - added by the verifier; reproduced (lines 973-987).
- **Problem**: The selector looks for the text "_lempel_ziv", but the real alias ends in "_lziv", so those columns are never cleaned. The pattern "corr_" is matched against all columns, including group keys.
- **Failure scenario**: Observed: a group key called "corr_id" of type String is passed to clean_numeric, and the call fails with InvalidOperationError.
- **Suggested fix**: Collect the names of the fragile features while they are built instead of matching text afterwards. Regression test to add: a "corr_id" group key works, and the _lziv column is in the selected set.

### DATA-33 (P3) showcase_df_columns fails on a polars column named "count", and entropy_for_column on one named "len" - src/pyutilz/data/pandaslib/frames.py:189
- **Disposition**: RESOLVED - fixed in a65a653 for a column named count (tests/data/pandaslib/test_frames_columns.py::TestUninformativeColumns::test_a_column_may_be_called_like_the_columns_of_the_counting) and in d58eb89 for one named len (tests/data/polarslib/test_binning.py::TestGroupFreqsDefaults).
- **Verification**: CONFIRMED - added by the verifier; reproduced; the second place is binning.py:62.
- **Problem**: value_counts and group_by().len() add a column with a fixed name, which clashes with a user column of the same name.
- **Failure scenario**: Observed: polars DuplicateError in both cases. A column called "count" is common in aggregated data.
- **Suggested fix**: Rename the input column to a private name before counting, or pass a name that cannot clash (`value_counts(name=...)`, `len(name=...)`). Regression test to add for both.

### DATA-34 (P3) the checkpoint writer leaves its temp file in the git-tracked folder when the replace fails - src/pyutilz/data/git_checkpoint_cache.py:48
- **Disposition**: RESOLVED - fixed in 03350f2: the checkpoint writer uses atomic_write_bytes and leaves nothing behind (tests/core/test_atomic_write.py::TestEveryWriter::test_when_it_cannot_be_put_in_place_nothing_else_is_left).
- **Verification**: CONFIRMED - added by the verifier; reproduced.
- **Problem**: os.replace is outside any cleanup. On Windows it fails when another process has the target open.
- **Failure scenario**: Observed: with a failing replace a file named c.json.<pid>.<hex>.gz.tmp stays in the folder. Checkpoints live in a git-tracked folder, so the leftover can be committed by a later add.
- **Suggested fix**: Remove the temp file in an `except BaseException` block and re-raise, or use atomic_write_bytes from core/serialization.py after CORE-20. Regression test to add with a failing replace.

### DATA-35 (P3) get_topk_indices can prefer NaN to a real -inf value - src/pyutilz/data/numpylib.py:81
- **Disposition**: RESOLVED - fixed in a65a653: a NaN never ties with a real infinity (tests/test_numpylib.py::TestTopKWithInfinitiesAndNaN).
- **Verification**: CONFIRMED - added by the verifier; reproduced. This corrects the "no defect" note in the auditor's summary.
- **Problem**: NaN is replaced by -inf before the partition, so NaN and a true -inf tie and either can be chosen.
- **Failure scenario**: Observed: [-inf, NaN, 5] with k=2 gives [2, 1], where index 1 is the NaN. With require_finite it gives [2, -1].
- **Suggested fix**: Order by (is NaN, value), for example with np.lexsort for the tied tail, or fill up from non-NaN indices first. Regression test to add for the case above.

### DATA-36 (P3) the HDF compression sweep does not record the compression level, so its result rows cannot be told apart - src/pyutilz/data/pandaslib/benchmarks.py:221
- **Disposition**: RESOLVED - fixed in a65a653: every HDF level has a name and a file of its own (tests/data/pandaslib/test_benchmarks_failures.py::TestOtherFormats::test_every_hdf_level_has_a_name_and_a_file_of_its_own).
- **Verification**: CONFIRMED - added by the verifier; reproduced with a mocked measurement (the installed tables version is too old to write HDF).
- **Problem**: The config name and file name contain only the library. All levels share one file, and no mode is passed, so to_hdf uses its default append mode on a file that already exists.
- **Failure scenario**: Observed: 36 result rows with only 4 distinct config names and 4 file names. The best level cannot be read from the output, and by reading, the file size of later levels can include space left by earlier ones.
- **Suggested fix**: Add the level to the config and file names and pass mode="w". Regression test to add: config names are unique in the sweep.

### DATA-37 (P3) files are read in unsorted glob order although the docstring says they are read in order - src/pyutilz/data/pandaslib/io_ops.py:156
- **Disposition**: RESOLVED - the sources are sorted by name. Test: tests/data/pandaslib/test_io_ops_files.py::TestWhichFilesAreMerged::test_files_are_taken_in_the_order_of_their_names.
- **Verification**: CONFIRMED - added by the verifier; by reading only.
- **Problem**: The result of glob is used as it comes. Its order depends on the file system: NTFS returns names sorted, ext4 does not.
- **Failure scenario**: With max_files=N a different subset is read (and deleted with delete_after) on each host, and the row order of the joint file differs.
- **Suggested fix**: Sort the list. Regression test to add: patch glob to return names in reverse and check the order of the rows.

## Found while the findings were being fixed

### DATA-38 (P1) optimize_dtypes corrupts integers when two columns share a name - src/pyutilz/data/pandaslib/dtypes.py:162-169

- **Disposition**: RESOLVED - fixed in a5d7cda: the columns are handled by position (tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::TestRepeatedLabels).
- **Verification**: CONFIRMED - reproduced: 1000 and 2000 came back as 232 and 208. (added by the main session while fixing)
- **Problem**: The types to cast to are kept under the name of the column, so the smaller type found for one of the two is applied to both.
- **Failure scenario**: A join or concat leaves two integer columns named id, one with small and one with large values: the large ones wrap around silently.
- **Fix**: The columns are handled by position.

### DATA-39 (P2) Lists that are split into columns lose their later columns on older polars - src/pyutilz/data/polarslib/aggregations.py

- **Disposition**: RESOLVED - fixed in d58eb89: lists are taken apart by position, list.to_struct is no longer used (tests/data/polarslib/test_feature_values.py::TestPackedColumns)
- **Verification**: CONFIRMED - reproduced with polars 1.0.0 and 1.8.2: the columns were missing from the schema of the lazy frame, and select on them raised. (added by the main session while fixing)
- **Problem**: list.to_struct takes the number of fields from the first window it sees, and older polars does not know them before the query runs.
- **Failure scenario**: A frame whose first group has two entities gets two columns of shares although three were asked for, and a query that names the third one fails.
- **Fix**: The struct is built from list.get by position, with a null where a list is shorter.

### DATA-40 (P3) An excluded field that the frame does not have raises when weights or values at extremums are asked for - src/pyutilz/data/polarslib/aggregations.py

- **Disposition**: RESOLVED - fixed in d58eb89: a name that the frame does not have is passed over in every place (tests/test_polarslib_extra2.py)
- **Verification**: CONFIRMED - reproduced: ColumnNotFoundError with weighting fields, none without them. (added by the main session while fixing)
- **Problem**: The exclusion is a selector by name, which polars checks strictly in some places, while the rest of the builder passes unknown names over.
- **Failure scenario**: One list of exclusions is used for several frames. The call works until weights are switched on for one that lacks a column.
- **Fix**: The selector is told that the names need not exist.

### DATA-41 (P2) Decimal columns give null means, no mode or a panic on older polars - src/pyutilz/data/polarslib/ts_features.py

- **Disposition**: RESOLVED - fixed in d58eb89: Decimal columns are taken as Float64, except the ones to group by (tests/data/polarslib/test_ts_features.py::TestDecimalColumns)
- **Verification**: CONFIRMED - reproduced with polars 1.0.0 and 1.8.2: the group mean is null, n_unique panics, and mode is not supported. (added by the main session while fixing)
- **Problem**: The declared floor is polars 1.0, and its Decimal type lacks these operations.
- **Failure scenario**: A SQL NUMERIC column is summarised on such a release: the averages are null without a message, or the query dies.
- **Fix**: Decimal columns are taken as Float64, except the ones the frame is grouped by.

### DATA-42 (P2) A SQLite cache restored beside the -wal file of the lost one gets the rows of both - src/pyutilz/data/git_checkpoint_cache.py:92

- **Disposition**: RESOLVED - fixed in a65a653: the log files of the lost database are removed before the restore, with a warning (tests/test_git_checkpoint_cache.py::test_the_log_of_a_lost_database_is_not_replayed_into_the_restored_one).
- **Verification**: CONFIRMED - reproduced: a checkpoint with 100 rows, restored beside the -wal file of the lost database, had 5 rows, and integrity_check said ok. (added by the main session while fixing)
- **Problem**: read_bytes_with_checkpoint_fallback writes the database file only. SQLite takes a -wal file that lies there for the log of the restored database and replays it.
- **Failure scenario**: Somebody deletes *.db to start afresh and leaves the -wal file. The restored cache silently misses paid results or has old ones.
- **Fix**: The -wal, -shm and -journal files of the lost database are removed before the restore, with a warning.

### DATA-43 (P3) An empty cache file replaces a good checkpoint - src/pyutilz/data/git_checkpoint_cache.py:79

- **Disposition**: RESOLVED - fixed in a65a653: an empty file does not replace the checkpoint (tests/test_git_checkpoint_cache.py::test_an_empty_file_does_not_replace_the_checkpoint).
- **Verification**: CONFIRMED - reproduced: after write_bytes_checkpoint on an emptied ledger the checkpoint held nothing. (added by the main session while fixing)
- **Problem**: The restore takes an empty file for a lost one, the backup takes it for the current content.
- **Failure scenario**: A crash truncates the ledger, or a job opens it for appending before it restores. The next backup overwrites the only good copy with nothing.
- **Fix**: The backup of an empty file does nothing.

### DATA-44 (P2) ensure_dataframe_float32_convertability leaves PyArrow columns in a form that LightGBM refuses, and raises on pandas below 3 - src/pyutilz/data/pandaslib/dtypes.py

- **Disposition**: RESOLVED - fixed in 3fafe0c: PyArrow numbers become NumPy float32 columns by position, NaN for a null, with the warning about lost digits (tests/data/pandaslib/test_float32_of_arrow_columns.py).
- **Verification**: CONFIRMED - reproduced: LightGBM 4.6 answers a frame with float32[pyarrow] columns with ValueError, and pandas 1.5 raises ArrowInvalid for the integer 16777217. (added by the main session while fixing)
- **Problem**: The columns are cast to float32[pyarrow]. The scalar type of that dtype is Python's float, which LightGBM does not accept, and older pandas casts with safe=True, which refuses an integer that Float32 cannot hold exactly.
- **Failure scenario**: A frame read with the PyArrow backend goes through the helper that is meant to make it fit for LightGBM or CatBoost, and the training still fails; on pandas below 3 one large id column ends the call.
- **Fix**: The columns become NumPy float32, NaN for a null, with the same warning about lost digits that other integers get.

### DATA-45 (P3) The peaks of a Decimal column are wrong where polars' streaming engine ends a chunk - src/pyutilz/data/polarslib/aggregations.py:241

- **Disposition**: RESOLVED - fixed in 3fafe0c: the peaks of Decimal columns are taken from their Float64 values (tests/data/polarslib/test_feature_values.py::TestTypeOfTheColumn::test_the_peaks_of_decimals_in_the_streaming_engine).
- **Verification**: CONFIRMED - reproduced with polars 1.44.2 and 2.2.0: a rising Decimal column of 1000 rows has 8 peaks instead of 1; Float64 and Int128 are right. A defect of polars. (added by the main session while fixing)
- **Problem**: peak_max compares the last number of a chunk with a wrong next one when the column is Decimal. The streaming engine is the default from polars 2 on.
- **Failure scenario**: build_aggregate_features_polars is used on a whole frame with NUMERIC columns: the share of peaks depends on the number of threads. create_ts_features_polars is not affected, since it takes Decimal columns as Float64.
- **Fix**: The peaks of Decimal columns are taken from their Float64 values.
