# SYS domain audit: src/pyutilz/system (excluding gpu_dispatch.py), commit 10d19e9

## Summary

Scope: every file under src/pyutilz/system/ except gpu_dispatch.py, read in full. Files: __init__.py, cli_logging.py, config.py, distributed.py, hardware_monitor.py, incremental_backup.py, monitoring.py, parallel.py, psutil_compat.py, resilience.py, single_flight_cache.py, scheduling/__init__.py, scheduling/prefect.py, system/__init__.py, system/_common.py, system/fsutils.py, system/memory.py, system/misc.py, system/probing.py, system/sysinfo.py. Nothing was only skimmed. gpu_dispatch.py was excluded by the task scope.

Reproduced with small scripts (interpreter D:/ProgramData/anaconda3/python.exe, Windows 10, one process at a time, scratch folder under the session scratchpad): SYS-1, SYS-2, SYS-3 (psutil units), SYS-4, SYS-5, SYS-6, SYS-7 (suffix check only), SYS-8, SYS-9, SYS-10, SYS-12, SYS-13, SYS-14 (ExpatError only), SYS-15, SYS-16, SYS-17, SYS-19, SYS-20, plus the macOS probe SYS-11 with mocked vm_stat output. Everything else is "not reproduced, by reading".

Checked and found clean (by reading): cli_logging.py; psutil_compat.py (feature detection and absence handling); distributed.py (the F03 heartbeat unpacking fix is in place, identity lock ordering is correct); scheduling/__init__.py and system/__init__.py lazy re-export machinery; the CircuitBreaker state machine (consecutive-failure counting, half-open re-open) and DeadLetterQueue bounds; retry backoff arithmetic; the _HeartbeatRetrier scheduling loop (replacement per stream, expiry, flush); chunking and split helpers in parallel.py; get_own_memory_usage caching; SingleFlightCache event-loop binding and the lock-free finally path.

Prior dispositions checked and not re-raised: 2026-09-02 07 F03-F20 and F22-F24 (confirmed still fixed in code); 2026-09-03 07 F33-F42, F106, F107, F111, F112, F119, F122, F123, F125, F127, F129, F130, F131, F142 (confirmed still fixed); 2026-09-02 07 F36 (REJECTED, not reopened); 2026-10-15 01 C-04 (mem_map_array Windows reuse failure, DEFERRED by design with "distinct names required", not reopened here); 2026-09-03 02 F08 (bare-name spawns: the auditor took it as fixed, the verifier reproduced that it is NOT fixed on Windows, see the added _resolve_binary finding).

Counts by severity after verification: P0 1, P1 4, P2 13, P3 26.

Verification pass: every finding was checked against the code, its callers and tests; none was refuted. SYS-25 and later were added by the verifier and are listed after the auditor's findings, not by severity: read SYS-25 (P0) and SYS-26 to SYS-28 (P1) first.

## Findings

### SYS-1 (P2) TomlLiveConfig.get(type_=bool) turns the TOML string "false" into True - src/pyutilz/system/config.py:205
- **Disposition**: RESOLVED - fixed in 63cf0b8: only the words for true and false (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - reproduced again: `flag = "false"` read with `type_=bool` returns True.
- **Problem**: The cast path at line 196 accepts any value whose type is not the requested type, then calls `return type_(val)` at line 205. For `type_=bool` and a TOML string value, `bool("false")` is `True`, and `bool("0")` is `True` too. Only the int/float lossy branch has special handling, so a bool flag written as a quoted string silently reads as enabled.
- **Failure scenario**: Reproduced. With `[s]` / `flag = "false"` in the file, `cfg.get("s", "flag", type_=bool)` returns `True`. A pipeline gate such as `enabled = "false"` is treated as on, with no warning.
- **Suggested fix**: For `type_ is bool` with a string value, accept only an explicit set (`true/false/yes/no/on/off/1/0`, case-insensitive) and otherwise take the existing bad-value fallback with a warning. Add a regression test in the new test file for config that asserts `"false"` with `type_=bool` returns `False` and an unknown word falls back.

### SYS-2 (P2) TomlLiveConfig.get(type_=int) raises out of get() on TOML nan or inf - src/pyutilz/system/config.py:197
- **Disposition**: RESOLVED - fixed in 63cf0b8: nan and inf take the fallback (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - reproduced again: `x = nan` raises `ValueError: cannot convert float NaN to integer` out of `get()`.
- **Problem**: The lossy-float check `val != int(val)` at line 197 runs outside the `try` block at lines 204-222. `int(float('nan'))` raises ValueError and `int(float('inf'))` raises OverflowError, and neither is caught. The class docstring promises that a bad value never crashes the running pipeline.
- **Failure scenario**: Reproduced. With `x = nan` and `y = inf` in a section, `cfg.get(..., type_=int)` raises `ValueError: cannot convert float NaN to integer` and `OverflowError: cannot convert float infinity to integer` respectively.
- **Suggested fix**: Move the lossy-cast check inside the `try`, or guard it with `math.isfinite(val)` before `int(val)`, so non-finite values take the bad-value fallback path. Regression test: `get` with nan and inf under `type_=int` returns the fallback and logs a warning.
- **Corrected fix (verifier)**: `OverflowError` must be handled as well as ValueError if the check is moved into the `try`, because the handler at line 206 catches only TypeError and ValueError.

### SYS-3 (P2) sysinfo reports psutil MHz values in fields named *_frequency_hz - src/pyutilz/system/system/sysinfo.py:241
- **Disposition**: RESOLVED - fixed in d4062f1: the keys end in _mhz, which is what psutil gives (tests/system/test_sysinfo.py::TestTheValues::test_frequencies_are_in_mhz_and_sizes_in_gb)
- **Verification**: CONFIRMED - by reading and from the auditor's psutil output (MHz). tests/test_system_extra2.py asserts `cpu_current_frequency_hz == 2400` for a mocked 2400 MHz reading, so either fix has to update that test.
- **Problem**: Lines 241, 242 and 252 store `cpu_freq.min`, `cpu_freq.max` and `cpu_freq.current` under keys `cpu_min_frequency_hz`, `cpu_max_frequency_hz` and `cpu_current_frequency_hz`. psutil reports these in MHz (reproduced: `scpufreq(current=2808.0, min=0.0, max=2808.0)`). The sibling monitor in hardware_monitor.py names its series `cpu_clocks_mhz`, so the two modules disagree on units.
- **Failure scenario**: A consumer that trusts the `_hz` name reads a 2808 MHz CPU as 2808 Hz, which is a factor of 1e6 off. Any unit conversion done on the `_hz` name is wrong by the same factor.
- **Suggested fix**: Either multiply by 1e6 and keep the `_hz` names, or rename the keys to `_mhz` (matching `cpu_clocks_mhz`) and document the change in the changelog. Regression test: stub `_get_cpu_freq` to return a namedtuple with current=2800.0 and assert the reported value is in the unit the key name says.

### SYS-4 (P3) remove_nas converts version and identifier strings to floats, losing digits - src/pyutilz/system/system/_common.py:48
- **Disposition**: RESOLVED - fixed in d4062f1: versions, serial numbers and names of nvidia-smi stay text (tests/system/test_probing.py::TestNvidiaSmi::test_versions_and_numbers_that_name_something_stay_text)
- **Verification**: CONFIRMED - reproduced through `get_nvidia_smi_info`: driver_version `572.60` comes back as the float `572.6`. Lowered to P3: the docstring documents the conversion and tests/test_system_extra.py and tests/system/test_hardware_detection.py pin it.
- **Problem**: `remove_nas` returns `float(obj)` for every string that parses as a float (line 48). It is applied to the whole nvidia-smi tree at probing.py:760 (`cleaned: Optional[dict] = remove_nas(res)`), which contains version and serial-like fields such as `driver_version`.
- **Failure scenario**: Reproduced: `remove_nas({"driver_version": "570.10", "serial": "00123", "cuda": "12.2", "x": "1E400"})` returns `{'driver_version': 570.1, 'serial': 123.0, 'cuda': 12.2, 'x': inf}`. The driver version loses its trailing zero, leading zeros of an identifier are dropped, and a numeric-looking string becomes infinity.
- **Suggested fix**: Convert only fields that are known to be numeric (a whitelist of keys or units), or only convert when the float round-trips to the same text. Regression test: `remove_nas` keeps "570.10" and "00123" as strings and still converts "12.5" to 12.5.
- **Corrected fix (verifier)**: keep `remove_nas` as it is (pinned: '3.14' to 3.14, '1' to 1.0) and exclude identifier keys (`driver_version`, `cuda_version`, `vbios_version`, `serial`, `gpu_module_id`) in `get_nvidia_smi_info`. The proposed round-trip rule would break the pinned '1' to 1.0 case.

### SYS-5 (P1) UtilizationMonitor averages a missing GPU field as zero - src/pyutilz/system/hardware_monitor.py:194
- **Disposition**: RESOLVED - fixed in d4062f1: what a GPU does not report is None, and the power is looked for in every block that a driver has for it (tests/system/test_hardware_monitor.py::TestTheReadingsOfAGpu)
- **Verification**: CONFIRMED - reproduced, and worse than stated. The monitor reads only `power_readings` (line 207), while the same package already handles the renamed `gpu_power_readings` block (probing.py:696-698, fixture in tests/test_system_extra3.py). With XML that has `gpu_power_readings/power_draw = 99.0 W` the monitor recorded `mean_gpu_power_draw = [0.0]`. So on any driver that uses the new block name every run reports 0.0 W as a measurement. Raised to P1.
- **Problem**: The per-GPU reads default to a zero reading when a key is absent: `free_mem = fb_memory_usage.get("free", "0 MiB")` (line 194), `used_mem` at line 195, `power_draw = power_readings.get("power_draw", "0 W")` at line 208, and the same pattern for utilization, temperature and clocks. Those zeros are then averaged into the mean series, which is the bias the module's own comments warn against for clocks.
- **Failure scenario**: Reproduced by mocking nvidia-smi output that has no `power_readings`: `mean_gpu_power_draw` becomes `[0.0]` and `mean_gpu_temp` `[60.0]`. On a driver or card that omits power, `get_average_utilization()` reports `gpu_power_draw_watt` of 0.0 as a measurement.
- **Suggested fix**: Use `None` as the default and append to a metric's series only when every GPU that contributed has a value, or average only over GPUs that report the field. Regression test: a sample without `power_readings` leaves `mean_gpu_power_draw` empty and `get_average_utilization()["gpu_power_draw_watt"]` is None.
- **Corrected fix (verifier)**: besides treating an absent field as missing, read `gpu_power_readings` when `power_readings` is absent, and accept `instant_power_draw` / `average_power_draw`. Regression test: XML with only `gpu_power_readings` gives 99.0.

### SYS-6 (P2) An unreachable backup source reports success with zero files - src/pyutilz/system/incremental_backup.py:98
- **Disposition**: RESOLVED - a target without files is logged, as an error when the manifest holds files of it; the other targets are still processed. Test: `test_a_target_without_files_is_logged_as_an_error_once_it_had_some_and_the_others_are_kept` in `tests/system/test_incremental_backup.py`.
- **Verification**: CONFIRMED - by reading plus the auditor's run. The silent empty result is currently pinned: tests/system/test_incremental_backup.py asserts `find_changes([BackupTarget('x', absent)], {}, staging) == []`.
- **Problem**: `target_files` returns silently when the target directory does not exist (lines 98-99: `if not target.path.exists(): return`). `find_changes` then has nothing to hash and logs nothing, because its only warning covers skipped files.
- **Failure scenario**: Reproduced: `find_changes([BackupTarget("lbl", Path("missing"))], {}, staging)` returns `[]` with no log line. A backup drive that is not mounted or a share that dropped produces "0 changes" on every run, and the manifest stays as it was, so nothing alerts the operator.
- **Suggested fix**: Raise `FileNotFoundError` (or log an ERROR and mark the run failed) when a configured target directory is missing. Regression test: a missing target raises rather than returning an empty list.
- **Corrected fix (verifier)**: raising breaks that test and aborts the other targets. Log an ERROR naming the missing target (or collect missing targets and raise after the others are processed), and update the test, whose caplog assertion also expects exactly one record.

### SYS-7 (P2) SQLite files with an upper-case suffix are copied raw, not through the online backup API - src/pyutilz/system/incremental_backup.py:159
- **Disposition**: RESOLVED - the content decides, not the suffix. Test: `test_a_database_keeps_its_rows_whatever_it_is_called` in `tests/system/test_incremental_backup_sqlite.py` (DATA.DB, and a name without a suffix).
- **Verification**: CONFIRMED - reproduced the predicate: `Path('DATA.DB').suffix in SQLITE_SUFFIXES` is False; lines 159 and 346 both use it.
- **Problem**: The suffix test is case-sensitive: `path.suffix in SQLITE_SUFFIXES` (line 159 in find_changes, line 346 in snapshot_tree). On Windows, `DATA.DB` or `Store.SQLITE3` is common. Those files are hashed and copied byte for byte while the database may be live, and a WAL-mode database's `-wal` content is not included.
- **Failure scenario**: Reproduced the predicate: `Path("DATA.DB").suffix in SQLITE_SUFFIXES` is `False`. The backup then records a hash of a file that may be mid-write, and a restore can yield a torn or inconsistent database while the code reports the copy as consistent.
- **Suggested fix**: Compare `path.suffix.lower()` in both places. Regression test: a file named `X.DB` written through sqlite3 is passed through `snapshot_sqlite` (for example, by asserting the staged copy opens and has the table).
- **Corrected fix (verifier)**: detect SQLite by its 16-byte header instead of by suffix; that also fixes the added finding about `.db` files that are not SQLite.

### SYS-8 (P2) wait_for_absense_of_tasks returns True when Prefect is not connected - src/pyutilz/system/scheduling/prefect.py:93
- **Disposition**: RESOLVED - fixed in b5c9e08: without a client the queries raise PrefectUnavailableError; test tests/test_web_prefect_sweeps.py
- **Verification**: CONFIRMED - reproduced: `wait_for_absense_of_tasks(labels={'ml'})` returned True with no client.
- **Problem**: When no client is set, `get_flows_and_runs` returns `[]` (line 93), `get_running_flows` returns `[]` (line 143), and `wait_for_absense_of_tasks` then takes its else branch and returns True (line 172). `connect()` sets `client = None` whenever no key is found (lines 55-56), and nothing signals that to the caller.
- **Failure scenario**: Reproduced with no connect call: `wait_for_absense_of_tasks(labels={"ml","gpu"})` returns `True` at once, and `get_running_flows()` returns `[]`. A GPU training flow that uses this as its "wait for the other ML jobs" gate starts immediately and runs alongside them, with no error.
- **Suggested fix**: Raise a clear error (or return False with a warning) from `wait_for_absense_of_tasks` and `get_running_flows` when `client is None`, instead of reporting "nothing running". Regression test: with `client` unset, `wait_for_absense_of_tasks` must not return True.

### SYS-9 (P3) SingleFlightCache.clear() docstring promises a refetch that the code does not perform - src/pyutilz/system/single_flight_cache.py:198
- **Disposition**: RESOLVED - fixed in 63cf0b8: waiters look again after clear() (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - by reading: line 173 returns `default` to a woken waiter, contrary to the docstring at line 198. Lowered to P3: `clear()` is a reset helper and the return value is the documented one for a failed fetch.
- **Problem**: The clear() docstring says "The woken waiter re-checks the cache and simply refetches on a miss" (line 198). In get_or_fetch, a waiter woken with a miss takes the fallthrough at line 173 and returns `default`; it never becomes a fetcher.
- **Failure scenario**: Reproduced: a fetcher is in flight, a second caller waits, `clear()` is called. The waiter returns `None` and the fetcher ran once, so the caller that expected a value gets None with no retry. A cache lookup that depends on `default` being a real value silently receives a miss.
- **Suggested fix**: Either loop in get_or_fetch so a waiter that wakes to a miss re-enters as a fetcher candidate (re-check the inflight map under the lock), or correct the docstring to state that waiters receive `default`. Regression test: after clear() during an in-flight fetch, the waiter triggers a second fetch and returns its value.
- **Corrected fix (verifier)**: if the waiter is made to loop, fix it together with the two added SingleFlightCache findings, which share the same wake-up path.

### SYS-10 (P3) show_tracemalloc_snapshot stops the caller's tracemalloc session and reports nothing about existing objects - src/pyutilz/system/system/memory.py:233
- **Disposition**: RESOLVED - fixed in d4062f1: a trace that the caller has started goes on, and without one a warning says that the snapshot shows next to nothing (tests/system/test_memory.py::TestTheSnapshot)
- **Verification**: CONFIRMED - reproduced: after the call `tracemalloc.is_tracing()` is False inside a session the caller had started. Lowered to P3: it is a debugging helper and its docstring documents the start / stop.
- **Problem**: The function calls `tracemalloc.start()` (line 233) and `tracemalloc.stop()` in `finally` (line 246), unconditionally. If the caller already runs tracemalloc, the stop at line 246 ends the caller's session. If it is not running, the snapshot covers only allocations made after the call, so the report is almost empty.
- **Failure scenario**: Reproduced. Called after a 20 MB list was allocated with tracing off, the snapshot total is 0 KB. Called inside a caller-started session, `tracemalloc.is_tracing()` is False afterwards.
- **Suggested fix**: Start tracing only if it is not already active, and stop only what this call started. Document that the snapshot covers allocations made while tracing is on. Regression test: after the call, a caller-started session is still tracing.

### SYS-11 (P3) check_huge_pages_macos reports True on every Mac where vm_stat runs - src/pyutilz/system/system/probing.py:461
- **Disposition**: RESOLVED - fixed in d4062f1: nothing on macOS tells, so the answer is None (tests/system/test_probing.py::test_nobody_knows_about_large_pages_on_a_mac)
- **Verification**: CONFIRMED - by reading: any working `vm_stat` prints those lines. Lowered to P3: a code comment states this is the intended heuristic and tests/test_system_extra2.py (class TestCheckHugePagesMacos) pins True for exactly that output.
- **Problem**: The loop returns True when any line contains "Pages free" or "Pages active" (lines 461-463). `vm_stat` prints those lines on every macOS system, so the probe answers True whatever the huge-page configuration. The docstring says it checks whether THP is managed by the OS, which the code does not test.
- **Failure scenario**: Reproduced with mocked `vm_stat` output "Pages free: 10." (the output on any Mac): the function returns True. check_large_pages_support on Darwin then reports large pages as supported, which feeds `info["large_pages_support"]` in sysinfo.py:211-213.
- **Suggested fix**: Replace the probe with an actual capability check (for example a sysctl query for the 2 MB page size, or return None when unknown) and make the Darwin branch of check_large_pages_support return None rather than a guess. Regression test: mocked `vm_stat` output must not be enough to report large-page support.
- **Corrected fix (verifier)**: that pinned test must be changed with the fix; returning None from the Darwin branch is the smallest honest answer.

### SYS-12 (P2) trim_windows_process_memory(pid) passes a PID where SetProcessWorkingSetSizeEx expects a process handle - src/pyutilz/system/system/memory.py:143
- **Disposition**: RESOLVED - fixed in d4062f1: the process is opened by its id, and the types are set on a library object of our own (tests/test_system_extra2.py::TestTrimWindowsProcessMemory)
- **Verification**: CONFIRMED - reproduced: `trim_windows_process_memory(os.getpid())` logs error code 6 and returns False.
- **Problem**: The public parameter is documented as a process identifier (`pid: Optional[int]`, line 115), but line 143 passes it straight to `SetProcessWorkingSetSizeEx`, whose first argument is a HANDLE. A PID is not a handle, so the call targets an unrelated or invalid handle.
- **Failure scenario**: Reproduced on this Windows host: `trim_windows_process_memory(os.getpid())` logs `SetProcessWorkingSetSizeEx failed with error code: 6` and returns `False`, while `trim_windows_process_memory()` returns `True`. A caller that trims another process by PID gets a silent no-op with only an ERROR log line.
- **Suggested fix**: Open the process with OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION), use that handle, close it in finally, or drop the pid parameter. Windows-only regression test: passing the current PID returns True.

### SYS-13 (P3) Cronitor heartbeat with no API key is sent to a literal "None" path - src/pyutilz/system/monitoring.py:324
- **Disposition**: RESOLVED - fixed in f04f4d9: no endpoint is built without an api_key; test tests/test_system_monitoring_log_and_pings.py
- **Verification**: CONFIRMED - reproduced: endpoint is `https://cronitor.link/p/None/j`.
- **Problem**: `_heartbeat_target` builds `f"https://cronitor.link/p/{api_key}/{job_id}"` (line 324) without checking `api_key`. The "no endpoint established" branch at lines 379-380 is therefore never reached for cronitor.io, and the request goes to a URL containing the text None.
- **Failure scenario**: Reproduced: `_heartbeat_target("job1", 0, None, "cronitor.io", None)` returns `'https://cronitor.link/p/None/job1'`. A missing environment variable produces a 404 that is logged as a warning on every job, and the operator is not told the key is missing.
- **Suggested fix**: Return an empty endpoint for cronitor.io when `api_key` is falsy, so job_completed takes the existing "No endpoint established" log path. Regression test: cronitor with api_key None yields an empty endpoint.

### SYS-14 (P3) nvidia-smi XML parse errors escape get_nvidia_smi_info and abort the rest of get_system_info - src/pyutilz/system/system/probing.py:744
- **Disposition**: RESOLVED - fixed in d4062f1: a warning and None (tests/system/test_probing.py::TestNvidiaSmi::test_an_answer_that_is_none_costs_nothing_but_itself), and each part of the survey is asked by itself (tests/system/test_sysinfo.py::TestWhatAFailureCosts)
- **Verification**: CONFIRMED - reproduced: stdout `not xml` with return code 0 raises `ExpatError: syntax error: line 1, column 0`.
- **Problem**: `xmltodict.parse(result.stdout, ...)` (line 744) is not guarded, and the `res.get("nvidia_smi_log")` result (line 745) is used without a None check (line 747). Only the subprocess call is in a try block, so a non-XML stdout with return code 0 raises. sysinfo.py:203 calls the function without a guard, and the outer handler at sysinfo.py:414-417 then returns a partial dict.
- **Failure scenario**: Reproduced: with stdout "not xml at all" and return code 0, `get_nvidia_smi_info()` raises `ExpatError`. Inside `get_system_info`, the failure drops the hardware-details, disk and usage sections that run after it.
- **Suggested fix**: Wrap the parse in try/except (xmltodict and ExpatError), return None with a log line, and return None when the root key is missing. Regression test: non-XML stdout yields None, not an exception.

### SYS-15 (P3) parse_dmidecode_info returns an empty list when sudo or dmidecode fails - src/pyutilz/system/system/probing.py:303
- **Disposition**: RESOLVED - fixed in d4062f1: None with a warning that holds what the program said (tests/system/test_probing.py::TestDmidecode::test_a_refusal_is_no_empty_table)
- **Verification**: CONFIRMED - reproduced: return code 1 with empty stdout gives `[]`.
- **Problem**: The return code of the `sudo -n dmidecode` run is never checked. The function reads `result.stdout` (line 303) and parses whatever is there. A password-required or missing-binary failure leaves stdout empty, so the function returns `[]`, which is indistinguishable from "no hardware information", although the signature allows None for failure.
- **Failure scenario**: Reproduced by mocking the subprocess call with return code 1 and stderr "sudo: a password is required": the function returns `[]`. `get_system_info` then omits `dmidecode_info` (sysinfo.py:189-191) with no error log.
- **Suggested fix**: When `result.returncode != 0`, log stderr at WARNING and return None. Regression test: a non-zero return code yields None.

### SYS-16 (P3) GPUtil memoryUtil is divided by 1024 as if it were a size in MiB - src/pyutilz/system/system/probing.py:839
- **Disposition**: RESOLVED - fixed in d4062f1: only sizes are divided (tests/system/test_probing.py::test_a_share_of_the_memory_is_no_size)
- **Verification**: CONFIRMED - reproduced: memoryUtil 0.5 becomes 0.00048828125, which is 1024 times too small (not 2048 as written above).
- **Problem**: `_read_gpu_attrs` tests `if "memory" in attr` (line 839) and divides by 1024. GPUtil's `memoryUtil` is a 0-1 fraction, so the substring match is wrong for it.
- **Failure scenario**: Reproduced with an object whose memoryUtil is 0.5: the output is `0.00048828125`. A caller who asks for `memoryUtil` in `get_gpuutil_gpu_info` gets a value 2048 times too small.
- **Suggested fix**: Replace the substring test with an explicit set (`memoryTotal`, `memoryFree`, `memoryUsed`) and leave `memoryUtil` unscaled. Regression test: `memoryUtil` passes through unchanged.

### SYS-17 (P3) retry_with_backoff accepts a negative max_retries and makes zero calls - src/pyutilz/system/resilience.py:124
- **Disposition**: RESOLVED - fixed in 63cf0b8: ValueError at decoration (tests/test_decorators_function_kinds.py)
- **Verification**: CONFIRMED - reproduced: `max_retries=-1` raises an empty AssertionError and never calls the function.
- **Problem**: `range(max_retries + 1)` (line 124) is empty for `max_retries < 0`, so the wrapper never calls the function and reaches the `assert` at line 146. Under `python -O` the assert disappears and `raise last_exception` (line 147) raises `TypeError` on None.
- **Failure scenario**: Reproduced: `@retry_with_backoff(max_retries=-1)` on a function returns control to the caller with `AssertionError` and an empty message, and the function body ran 0 times.
- **Suggested fix**: Validate `max_retries >= 0` when the decorator is built and raise ValueError. Regression test: `retry_with_backoff(max_retries=-1)` raises ValueError at decoration time.

### SYS-18 (P3) classify_error treats any message containing "connection" as a network error and retries it - src/pyutilz/system/resilience.py:74
- **Disposition**: RESOLVED - fixed in 63cf0b8: only phrases about a lost connection (tests/test_decorators_function_kinds.py)
- **Verification**: CONFIRMED - reproduced: `ValueError('bad connection string in config')` is NETWORK. The behaviour is documented (docstring lines 49-50, 'message mentioning timeout/connection'), so this is a weak heuristic and not a contract breach. P3 is right.
- **Problem**: Lines 74-75 classify any exception whose message contains "connection" as NETWORK, and NETWORK is retryable by default. This includes configuration or validation errors that merely mention a connection string.
- **Failure scenario**: Reproduced: `classify_error(ValueError("bad connection string in config"))` returns `ErrorCategory.NETWORK`, so a deterministic configuration error is retried `max_retries` times with backoff before it surfaces.
- **Suggested fix**: Match on exception types first (ConnectionError, TimeoutError, socket errors) and restrict the message check to specific phrases such as "connection refused" or "connection reset". Regression test: a ValueError whose message mentions a connection string is classified VALIDATION.

### SYS-19 (P3) ensure_idle_devices with max_wait_seconds=0 never checks the devices - src/pyutilz/system/system/misc.py:468
- **Disposition**: RESOLVED - fixed in d4062f1: the devices are looked at once, after a first measurement of the CPU (tests/system/test_misc_idle_devices.py::TestTheStateOfThisMoment)
- **Verification**: CONFIRMED - reproduced: False with thresholds that every host meets.
- **Problem**: The deadline is `wait_started_at + 0`, so `while now < deadline` (line 468) is false on the first test and the loop body, including the idle check, never runs. The function then logs "giving up" and returns False even when every device is idle.
- **Failure scenario**: Reproduced with permissive thresholds (max loads 100, minimum free RAM 0) and `max_wait_seconds=0`: the call returns `False`. A caller who wants a single check gets a false "busy" answer.
- **Suggested fix**: Run the idle check at least once before honouring the deadline, or reject `max_wait_seconds <= 0` with ValueError. Regression test: with idle devices and `max_wait_seconds=0`, the result reflects the current state.
- **Corrected fix (verifier)**: a single check also needs a real CPU sample: `psutil.cpu_percent()` without an interval returns a meaningless first value (0.0 in a fresh thread, reproduced), so use a short `interval` for the first check.

### SYS-20 (P3) applyfunc_parallel with an explicit n_jobs of -1 or 0 raises a pool error - src/pyutilz/system/parallel.py:260
- **Disposition**: RESOLVED - fixed in 6736371: n_jobs of 0 or -1 means all cores; test tests/test_system_parallel_maps.py
- **Verification**: CONFIRMED - reproduced: `n_jobs=-1` raises `ValueError: Number of processes must be at least 1`. The disposition of implemented/2026-09-02/07 F22 says n_jobs is clamped with max(1, ...); the code clamps only the auto-detected value (line 246).
- **Problem**: Only `n_jobs is None` is resolved to a CPU count (lines 244-246). An explicit -1 or 0 is passed straight to `Pool(processes=n_jobs)` (line 261) or `ThreadPool(processes=n_jobs)` (line 253), which raise. The -1 value is the joblib convention used by the sibling `parallel_run`, which maps `n_jobs <= 0` to the physical core count.
- **Failure scenario**: Reproduced with `use_threads=True`: `n_jobs=-1` and `n_jobs=0` both raise `ValueError: Number of processes must be at least 1`.
- **Suggested fix**: Map `n_jobs <= 0` to the physical core count as parallel_run does, or raise a ValueError that names the parameter. Regression test: `applyfunc_parallel(..., n_jobs=-1)` runs or raises with a message naming `n_jobs`.

### SYS-21 (P3) Most child-process probes have no timeout, and some run while a lock is held - src/pyutilz/system/system/probing.py:152
- **Disposition**: RESOLVED - fixed in d4062f1: every probe goes through run_program, which wants a time limit and gives no input (tests/system/test_probing.py::TestDmidecode::test_nobody_is_asked_for_a_password, tests/core/test_programs.py)
- **Verification**: CONFIRMED - by reading: in probing.py, sysinfo.py and fsutils.py only the dmidecode and nvidia-smi calls pass a timeout, and distributed.py calls `get_system_info` under `_identity_lock`. A hang was not reproduced.
- **Problem**: Only nvidia-smi (probing.py:726-731) and dmidecode (probing.py:292-298) pass a timeout. The others call `subprocess.check_output` or `run` without one: lscpu at probing.py:152 and 400, vm_stat at probing.py:459, pmset and powercfg at probing.py:519 and 539, wmic at sysinfo.py:266, cat at sysinfo.py:276 and 281, getprop at sysinfo.py:289, the ioreg and grep pipeline at sysinfo.py:302-313, and pylspci at fsutils.py:88. register_scraper calls get_system_info while holding `_identity_lock` (distributed.py:143-154), so a wedged probe blocks every heartbeat thread, the same hazard that F40 fixed for dmidecode.
- **Failure scenario**: Not reproduced, by reading. A wedged WMI service makes `wmic csproduct get uuid` block forever inside register_scraper, which holds the lock.
- **Suggested fix**: Route all probe calls through one helper that sets a timeout and stdin=DEVNULL, and treat TimeoutExpired as "unavailable". Regression test: a probe that sleeps longer than the timeout returns None within the bound.

### SYS-22 (P3) UtilizationMonitor.start() after stop(timeout) silently fails to restart monitoring - src/pyutilz/system/hardware_monitor.py:239
- **Disposition**: RESOLVED - fixed in d4062f1: every run has an Event and a thread of its own (tests/system/test_hardware_monitor.py::TestTheSamples::test_a_start_after_a_stop_that_did_not_wait_goes_on_sampling)
- **Verification**: CONFIRMED - reproduced with a 0.5 s sample: `stop(timeout=0.01)`, `start()`, one second later the thread is not alive.
- **Problem**: `stop()` sets `stop_flag` and joins with the caller's timeout (lines 249-254). If the thread is still inside a sample when the join times out, `start()` sees `is_alive()` and returns early at lines 239-241 without clearing `stop_flag`. The thread then exits after its current sample, and monitoring stops with only a DEBUG log line.
- **Failure scenario**: Not reproduced, by reading. Call `stop(timeout=0.01)` during a slow nvidia-smi query, then `start()`: the series stop growing and the caller is not told.
- **Suggested fix**: In start(), if the thread is alive and stop_flag is set, join it first (or clear stop_flag and keep the running thread). Regression test: stop with a short timeout followed by start leaves a live sampling thread.
- **Corrected fix (verifier)**: clearing stop_flag on the live thread is racy (it may already have left the loop); give each run its own Event, or join before starting a new thread.

### SYS-23 (P3) A timeout_wrapper target that raises a BaseException returns None with no log - src/pyutilz/system/monitoring.py:471
- **Disposition**: RESOLVED - fixed in f04f4d9: the timeout wrapper passes on SystemExit and the other BaseExceptions raised in its thread; test tests/test_system_monitoring_log_and_pings.py
- **Verification**: CONFIRMED - reproduced: a function calling `sys.exit(3)` gives `None` and no log line.
- **Problem**: The child thread in `timeout_wrapper` catches only `Exception` (lines 469-472). A `SystemExit` or `KeyboardInterrupt` raised by the wrapped function leaves `outcome` empty, and the wrapper returns `outcome.get("result")` (line 496), which is None, with no log line.
- **Failure scenario**: Not reproduced, by reading. A wrapped function that calls `sys.exit()` returns None to its caller, so the caller treats the job as completed with no result and no error.
- **Suggested fix**: Catch BaseException in `_run`, record it, and log and re-raise or return None as the other error path does. Regression test: a wrapped function raising SystemExit is reported as an error.

### SYS-24 (P3) get_max_singledisk_free_space_gb has no guard around psutil.disk_usage - src/pyutilz/system/system/fsutils.py:70
- **Disposition**: RESOLVED - fixed in d4062f1: such a drive is left out with a warning (tests/system/test_fsutils.py::TestTheSpaceOnTheDrives::test_one_that_cannot_be_read_costs_only_itself)
- **Verification**: CONFIRMED - reproduced with a stub psutil: an OSError for one mapped drive propagates out of `get_max_singledisk_free_space_gb`. The heading path was wrong (the file is system/system/fsutils.py) and is corrected.
- **Problem**: `du = psutil.disk_usage(disk.mountpoint)` (line 70) runs for every read-write partition with no exception handling. A mapped network share that has disconnected, or a partition whose mount point is unreadable, raises OSError and aborts the whole call. sysinfo.py:164 calls this unguarded, so `_collect_hdd_info` fails and the remaining sections of get_system_info are lost.
- **Failure scenario**: Not reproduced, by reading. One disconnected mapped drive on Windows makes `get_system_info(return_hdd_info=True)` return a partial dict with no disk fields.
- **Suggested fix**: Wrap the disk_usage call in try/except OSError, skip that partition with a debug log, and keep counting the others. Regression test: a partition whose disk_usage raises OSError is skipped and the others are still summed.

### SYS-25 (P0) A backup of a WAL-mode SQLite database can restore silently reverted data - src/pyutilz/system/incremental_backup.py:100-102
- **Disposition**: RESOLVED - logs of a database are not stored, those in older backups are left out on restore, and a restore refuses a folder that holds one it would replay. Tests: `test_a_restored_wal_database_has_the_rows_of_the_live_one`, `test_logs_that_an_older_backup_stored_beside_a_snapshot_are_not_restored` in `tests/system/test_incremental_backup_sqlite.py`.
- **Verification**: CONFIRMED - reproduced. Run 1 archived `a.db`, `a.db-shm` and `a.db-wal`; the data was then changed and the connection closed; run 2 archived only `a.db`. `restore_from_folder` returned 3 with no error. The live database had 250 'NEW' rows and a table u with 400 rows; the restored one had 500 'old' rows, no table u, and `integrity_check` said ok.
- **Problem**: `target_files` yields every regular file, so the `-wal`, `-shm` and `-journal` sidecars are archived as ordinary files next to the consistent snapshot taken by `snapshot_sqlite`. The manifest never drops an entry, so a stale sidecar stays in it after SQLite has removed the file. `restore_from_folder` writes the new `a.db` and the old `a.db-wal` side by side, and SQLite replays the old log into the new database when it is opened. `snapshot_tree` (lines 341-349) also copies the raw sidecars beside the snapshot.
- **Failure scenario**: A backup runs once while an application has its WAL database open (the normal case this module was written for) and again later. A restore passes every sha256 check, reports success and yields old data. The user finds out only after relying on it.
- **Suggested fix**: Skip the sidecars of a SQLite file in `find_changes` and `snapshot_tree` (the snapshot already contains the WAL content), and skip them on restore as well, because existing manifests already hold them. Regression test: the two-run scenario above, asserting the restored rows equal the live ones.

### SYS-26 (P1) A SQLite path containing '#', '?' or '%' is backed up as an empty database - src/pyutilz/system/incremental_backup.py:107
- **Disposition**: RESOLVED - the path is percent-quoted in a file URI that also works for a share. Tests: `test_a_database_keeps_its_rows_whatever_it_is_called`, `test_the_uri_names_the_file_on_a_drive_from_the_root_and_on_a_share` in `tests/system/test_incremental_backup_sqlite.py`.
- **Verification**: CONFIRMED - reproduced: `C#/data.db` with 100 rows was archived and restored with no tables, no warning was logged, and a stray file `C` was created next to the `C#` directory in the source tree. A UNC path fails differently: `\\server\share\x.db` raises `OperationalError: invalid uri authority: server`, so the file is skipped on every run.
- **Problem**: The path is put into a `file:` URI without percent-encoding: `f"file:{path.as_posix()}?mode=ro"`. Everything after '#' is a fragment, so `mode=ro` is lost as well and SQLite creates the truncated name as a new empty database. The backup writes into the directory it is meant to read.
- **Failure scenario**: A project directory called `C#`, or a file such as `sales#2026.db`, is backed up as an empty database. Backup and restore both report success.
- **Suggested fix**: Build the URI with `urllib.parse.quote(path.resolve().as_posix())` and the `file:///` form, with `file:////server/share` for UNC. Regression test: names with '#', '?' (where the OS allows it), '%41' and a space keep their rows.

### SYS-27 (P1) A .db file that is not SQLite is never backed up, and aborts snapshot_tree - src/pyutilz/system/incremental_backup.py:159
- **Disposition**: RESOLVED - a database is recognised by its header and by SQLite opening it; anything else is copied byte for byte. Test: `test_files_that_sqlite_refuses_are_kept_byte_for_byte` in `tests/system/test_incremental_backup_sqlite.py`.
- **Verification**: CONFIRMED - reproduced: `find_changes` returned [] for the file with only `skipped 1 unreadable file(s) ... file is not a database`, and `snapshot_tree` raised `DatabaseError: file is not a database`, leaving a partial snapshot.
- **Problem**: The file type is decided from the suffix alone. A non-SQLite file with one of those suffixes (Thumbs.db, Berkeley DB, application-specific `.db`) goes to the online backup API, which refuses it. `find_changes` counts it as 'unreadable, the next run picks it up', but no run ever will. In `snapshot_tree` (line 346) nothing catches the error.
- **Failure scenario**: One Thumbs.db anywhere in the tree stops `snapshot_tree` halfway, so every file sorted after it is missing. In the incremental backup such data files are never saved.
- **Suggested fix**: Decide by the 16-byte header `SQLite format 3\0` and copy anything else byte for byte. Regression test: a text file named `x.db` is archived, restored and snapshotted unchanged.

### SYS-28 (P1) _resolve_binary still runs a program planted in the current directory on Windows - src/pyutilz/system/system/probing.py:75
- **Disposition**: RESOLVED - fixed in d4062f1: programs are looked up by pyutilz.core._programs.find_program, which never looks into the current directory (tests/core/test_programs.py, and for each function that asks a program tests/system/test_started_programs.py)
- **Verification**: CONFIRMED - reproduced on Python 3.11: with a fake `nvidia-smi.exe` in the working directory, `_resolve_binary('nvidia-smi')` returned the planted path. implemented/2026-09-03/02-security.md F08 is marked COMPLETED with exactly this function as its fix, so that item is not fixed.
- **Problem**: The loop calls `shutil.which(name, path=directory)` for each PATH entry, on the stated ground (lines 60-65) that this never offers the current directory. On Windows `shutil.which` puts `os.curdir` first even when `path` is given, so the first iteration already returns the planted file. The nosec comments at every call site rely on this function.
- **Failure scenario**: A user runs a script with the working directory set to a downloads or shared folder that holds a planted `nvidia-smi.exe`. GPU probing runs it with the user's privileges.
- **Suggested fix**: Join each PATH directory with the name and the PATHEXT suffixes directly, without `shutil.which`, and skip relative PATH entries; or reject a result whose directory is not `directory`. Regression test in tests/system/test_probing.py: chdir into a directory with a planted executable and expect the PATH copy or `_BinaryNotFoundError`. The existing tests never change the working directory. claude_code_cli.py:43 uses a plain `shutil.which('claude')` and has the same exposure.

### SYS-29 (P2) Two backup targets with the same label produce a backup that cannot be restored - src/pyutilz/system/incremental_backup.py:96-102
- **Disposition**: RESOLVED - a label used twice, and files of two targets that share a manifest key, raise ValueError. Test: `test_targets_whose_files_could_not_be_restored_apart_are_refused` in `tests/system/test_incremental_backup.py`.
- **Verification**: CONFIRMED - reproduced: two targets labelled 'L', each with a file `f`, gave changes `['L/f', 'L/f']`; the backup reported success and `restore_from_folder` raised `restored L/f does not match its recorded sha256`.
- **Problem**: The manifest key is `<label>/<relative path>` and nothing checks that labels are unique. The second file overwrites the first one's entry, both members have the same name inside the archive, and restore reads the first member against the second one's hash.
- **Failure scenario**: A user lists two project directories that are both labelled 'data'. The mistake shows only at restore time, where it also aborts the restore of every other file.
- **Suggested fix**: Raise ValueError in `find_changes` on a duplicate label. Regression test: two targets with one label raise.

### SYS-30 (P2) gpu_module_id is used as the GPU index - src/pyutilz/system/hardware_monitor.py:185-191
- **Disposition**: RESOLVED - fixed in d4062f1: the GPUs are found by their uuid (tests/system/test_hardware_monitor.py::TestTheGpusByNumber, tests/system/test_probing.py::TestTheCudaDetails)
- **Verification**: CONFIRMED - reproduced with mocked XML: two GPUs whose module id is N/A gave, for gpu_ids=[0], the average of both cards (50.0 for loads 10 and 90) and, for gpu_ids=[1], no GPU data. `get_cuda_gpu_details` queried CUDA ordinal `1.0` for a single GPU with module id 1, and returned {} when the id is N/A.
- **Problem**: The module id is a board position, not the device index. When it is N/A `remove_nas` drops the key and the monitor falls back to 0 for every card. probing.py:827-830 passes the same value to CUDA as the ordinal.
- **Failure scenario**: A benchmark on GPU 1 of a two-card host with `gpu_ids=[1]` records no GPU series, and with `[0]` it averages in the other card. On a single-GPU host with module id 1, `gpu_cuda_capabilities` is asked for a device that does not exist.
- **Suggested fix**: Use the position in the nvidia-smi list as the index (nvidia-smi order), and map to CUDA ordinals by uuid as gpu_dispatch does. tests/test_dev_fixes_regression.py::test_bad_gpu_module_id_does_not_crash pins only that N/A does not raise.

### SYS-31 (P2) The first CPU sample of every monitoring run is a meaningless 0.0 - src/pyutilz/system/hardware_monitor.py:141
- **Disposition**: RESOLVED - fixed in d4062f1: the first reading only starts the measurement (tests/system/test_hardware_monitor.py::TestTheSamples::test_the_first_one_is_a_measurement, tests/system/test_sysinfo.py::TestTheValues::test_the_load_is_measured_over_a_time_of_its_own)
- **Verification**: CONFIRMED - reproduced with psutil 5.9.8: after a 0.5 s busy loop the first `psutil.cpu_percent()` in a new thread returned 0.0 while the main thread read 100.0.
- **Problem**: `psutil.cpu_percent()` without an interval compares with the previous call of the same thread. The monitor starts a new thread for every run, so its first sample is always 0.0 and is averaged in. sysinfo.py:253-254 has the same problem on a first call.
- **Failure scenario**: A run shorter than one interval has exactly one sample and `get_average_utilization` reports 0.0 % CPU for a fully loaded machine. Longer runs are biased down.
- **Suggested fix**: Prime the counter at the start of the thread and record from the second reading, or use a short `interval` for the first sample. Regression test: a stub cpu_percent returning 0.0 then 80.0 averages to 80.0.

### SYS-32 (P2) get_system_info(return_network_info=True) returns no network information - src/pyutilz/system/system/sysinfo.py:342-349
- **Disposition**: RESOLVED - fixed in d4062f1: each flag works alone (tests/system/test_sysinfo.py::TestTheFlags::test_each_of_them_works_alone)
- **Verification**: CONFIRMED - reproduced with stubs and no network: the flag alone, with return_os_info, and with return_sensitive_info all returned only `python_version`. `host_external_ip` appears only when return_os_info, return_sensitive_info and return_network_info are all True.
- **Problem**: The external IP is collected inside `if return_sensitive_info:` inside `_collect_os_info`, which runs only for `return_os_info`. `return_sensitive_info=True` without `return_os_info` is dropped the same way. The docstring lists the flags as independent.
- **Failure scenario**: A caller asks for the external IP and gets a dict without the key and without a warning. Passing the flag also switches off the backward-compatible default at line 382.
- **Suggested fix**: Collect the identity and network parts at the top level, each under its own flag. Regression test: each flag alone yields its keys.

### SYS-33 (P2) TomlLiveConfig.get raises when a section name holds a scalar or an array of tables - src/pyutilz/system/config.py:184
- **Disposition**: RESOLVED - fixed in 63cf0b8: a section that is no table is missing, with a warning (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - reproduced: with `limits = 5` and `[[jobs]]` in the file, `get('limits', 'x', default=1)` raised `AttributeError: 'int' object has no attribute 'get'`, `get('jobs', ...)` the same for list, and `get_section('limits')` raised TypeError.
- **Problem**: `section_data` is assumed to be a dict. The class exists so that a bad edit of a live file never crashes the running pipeline, which is how the parse and stat errors are handled.
- **Failure scenario**: An operator types `limits = 5` instead of `[limits]` in the hot-reloaded file. The next `get` in the pipeline raises.
- **Suggested fix**: Treat a non-dict section as missing, with one warning. Regression test: both shapes return the default.

### SYS-34 (P2) mem_map_array leaves its files on disk after every process exit on Windows - src/pyutilz/system/parallel.py:41-48
- **Disposition**: RESOLVED - fixed in 6736371: maps are closed before the directory is removed; directories of dead processes are swept; test tests/test_system_parallel_maps.py
- **Verification**: CONFIRMED - reproduced in a subprocess: after a normal exit the temp directory still held `x.mmap`.
- **Problem**: The atexit handler calls `shutil.rmtree(temp_dir, ignore_errors=True)` while the returned array is still mapped. Windows refuses to delete a mapped file, the error is ignored, and the `except` with its warning can never run. The deferral of 2026-10-15 C-04 covers reuse of a name, not this. The docstring says the directory is cleaned up on exit.
- **Failure scenario**: A cross-validation script maps a few GB and keeps the array in a module variable. Every run leaves a full copy in the temp directory until the disk is full.
- **Suggested fix**: Keep weak references to the maps and close them (`arr._mmap.close()`) in the handler before removing the directory, log what remains, and sweep stale directories with a known prefix on the next start. Regression test: the subprocess scenario.

### SYS-35 (P3) hdd_best_disk_usage_percent holds the free fraction - src/pyutilz/system/system/sysinfo.py:174
- **Disposition**: RESOLVED - fixed in d4062f1: the value is the share in use, as psutil gives it, from 0 to 100 (tests/system/test_fsutils.py::TestTheSpaceOnTheDrives)
- **Verification**: CONFIRMED - reproduced: a disk with 20 of 100 GB free gives 0.2.
- **Problem**: `percent = du.free / du.total` (fsutils.py:75) is the free share on a 0..1 scale. The key says usage and percent. The comment at lines 169-172 says 'what fraction of IT is free', so the value is deliberate and the name is wrong.
- **Failure scenario**: A disk alert on `usage_percent > 90` never fires, and a nearly full disk reads as 0.02.
- **Suggested fix**: Report `100 * used / total` under this name, or add a correctly named key and deprecate this one. tests/system/test_hardware_detection.py mocks the value and only checks that it is passed through.

### SYS-36 (P3) upload_to_s3 records the hash of the scan, not of the uploaded bytes - src/pyutilz/system/incremental_backup.py:195-197
- **Disposition**: RESOLVED - a live file is copied first and that copy is hashed, named and uploaded. Test: `test_s3_records_the_bytes_that_were_uploaded_not_those_of_the_scan` in `tests/system/test_incremental_backup.py`.
- **Verification**: CONFIRMED - reproduced: a file changed between `find_changes` and the upload was stored as `v2-changed` under the sha256 and size of `v1`.
- **Problem**: The key and the manifest entry use `item.sha256` from the scan, while `client.upload_file` reads the live file. `copy_to_folder` avoids this by hashing what it hands over (`_HashingReader`).
- **Failure scenario**: An appended log file is stored under a wrong hash. Verification of that object fails later. The next run uploads the file again, so the damage is limited to that copy.
- **Suggested fix**: Stage or hash the bytes that are uploaded. Regression test: as above.

### SYS-37 (P3) A restored file that fails its check stays in the output directory, and manifest keys can leave it - src/pyutilz/system/incremental_backup.py:266-270
- **Disposition**: RESOLVED - a file gets its name only after the checksum matched, one bad file does not stop the others, and a name that leads out of the folder is refused before anything is read. Tests: `test_restore_brings_back_everything_that_is_intact_and_names_the_rest`, `test_a_name_that_leads_out_of_the_folder_is_refused_everywhere` in `tests/system/test_incremental_backup.py`.
- **Verification**: CONFIRMED - reproduced: after the ValueError the tampered bytes were on disk as `a.txt`, and the key `../escaped.txt` was written outside `out_dir`.
- **Problem**: `_write_checked` writes to the final name and checks afterwards, although its docstring says it refuses the file. `out_dir / rel` is not checked for `..` or absolute paths; the manifest is read from the backup share.
- **Failure scenario**: A user retries or ignores the error and uses the corrupt file. A modified manifest on a shared folder writes anywhere the restoring user can.
- **Suggested fix**: Check the digest of `data` before writing, and reject a key whose resolved path is outside `out_dir`. Regression test: both cases leave no file.

### SYS-38 (P3) task_script does not escape % and & for cmd - src/pyutilz/system/incremental_backup.py:362-365
- **Disposition**: RESOLVED - values are quoted for cmd.exe and checked by running the batch file. Test: `test_a_task_script_hands_every_value_on_unchanged` in `tests/system/test_incremental_backup.py`.
- **Verification**: CONFIRMED - reproduced the text: `set "URL=p%40ss"` and the argument `a&b` are written as they are. The batch file was not run.
- **Problem**: In a batch file `%4` is argument 4, so `p%40ss` becomes `p0ss`. Arguments are quoted only when they contain a space or a slash, so `a&b` ends the command and runs `b`.
- **Failure scenario**: A percent-encoded password in `env` reaches the nightly job changed, and the backup fails with an authentication error.
- **Suggested fix**: Double every `%` and quote every argument. Regression test: the two inputs above.

### SYS-39 (P3) dmidecode parsing loses a list that is directly followed by another list - src/pyutilz/system/system/probing.py:236-238
- **Disposition**: RESOLVED - fixed in d4062f1: a list is closed by the next one (tests/system/test_probing.py::TestDmidecode::test_a_list_right_after_another_one_does_not_replace_it)
- **Verification**: CONFIRMED - reproduced: 'Supported SRAM Types' followed by 'Installed Features' left only the second in the section.
- **Problem**: A key with an empty value starts a new list with `state.features = []` and does not call `_flush_features` first. The other branch does.
- **Failure scenario**: Cache and BIOS sections, where such lists are adjacent, silently lose all but the last.
- **Suggested fix**: Call `_flush_features(state)` at the top of that branch. Regression test: two adjacent lists both appear.

### SYS-40 (P3) retry_with_backoff raises AttributeError for a functools.partial - src/pyutilz/system/resilience.py:132
- **Disposition**: RESOLVED - fixed in 63cf0b8: a partial is retried (tests/test_decorators_function_kinds.py)
- **Verification**: CONFIRMED - reproduced: a partial that raised `ConnectionError('real cause')` surfaced as `AttributeError: 'functools.partial' object has no attribute '__name__'`.
- **Problem**: The log calls at lines 132, 136 and 143 read `func.__name__`. Partials and callable instances have none. monitoring.py:474 has the same pattern in `timeout_wrapper`, and `monitored` at line 431.
- **Failure scenario**: The retry never happens and the caller sees an unrelated error (the original is only the chained context).
- **Suggested fix**: Compute `name = getattr(func, '__name__', repr(func))` once in the decorator. Regression test: a partial is retried.

### SYS-41 (P3) A failure heartbeat can be delivered after a later success - src/pyutilz/system/monitoring.py:366
- **Disposition**: RESOLVED - fixed in f04f4d9: the heartbeat retrier drops a pending failure ping when a later report for the same job is sent; test tests/test_system_monitoring_log_and_pings.py
- **Verification**: CONFIRMED - reproduced: a failed send of status 1, then a successful status 0, then the background retry delivered 1 (order `['0', '1']`).
- **Problem**: The stream key contains the state (the endpoint ends with the status for healthchecks.io), so a success forgets only pending pings of the same state. The docstring documents 'the same monitor and state' and a test pins the cronitor key, but the module comment says a success cancels what is pending so that the timeline is not misled.
- **Failure scenario**: A network drop loses the failure ping, the job is rerun and succeeds, and seconds later the monitor is switched to down for a healthy job.
- **Suggested fix**: When a terminal ping for a job is delivered, also drop older pending pings of the same job in other states. Regression test: as above; tests/test_monitoring_survivors_a.py asserts the exact forgotten key.

### SYS-42 (P3) SingleFlightCache.clear() lets an old fetch wake the waiters of a newer one - src/pyutilz/system/single_flight_cache.py:188
- **Disposition**: RESOLVED - fixed in 63cf0b8: an old fetch leaves the newer one alone (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - reproduced: after `clear()` a second fetch started and a waiter joined it; when the OLD fetcher failed, the waiter returned None before the new fetch finished with 'v2'.
- **Problem**: The `finally` pops whatever Event is stored under the key, without checking that it is its own.
- **Failure scenario**: After a cache reset a caller gets `default` although the current fetch succeeds.
- **Suggested fix**: Keep the Event in a local variable and pop only if `self._inflight.get(key) is my_evt`; always set the own Event. Regression test: as above.

### SYS-43 (P3) Cancelling the fetching caller gives every waiter the default - src/pyutilz/system/single_flight_cache.py:173
- **Disposition**: RESOLVED - fixed in 63cf0b8: a waiter takes over a cancelled fetch (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - reproduced: the first caller was cancelled during the fetch and the waiting caller returned its default at once.
- **Problem**: CancelledError passes through `finally`, which sets the Event. The waiter finds no value and returns `default`. The docstring describes that result for a fetcher that failed, not for a cancelled peer.
- **Failure scenario**: One HTTP client disconnects while ten requests share its lookup, and all ten get None.
- **Suggested fix**: Loop after the wake-up so that one waiter becomes the fetcher when the previous one was cancelled. Regression test: the waiter's own fetcher runs and its value is returned.

### SYS-44 (P3) A NaN GPU load counts as idle - src/pyutilz/system/system/misc.py:370
- **Disposition**: RESOLVED - fixed in d4062f1: it passes, and a warning says once that the limit cannot be checked (tests/system/test_misc_idle_devices.py::TestAGpuThatDoesNotReportItsLoad)
- **Verification**: CONFIRMED - reproduced: `_gpu_conditions_met(15, 1.0, [])` returned True for a GPU whose load is NaN.
- **Problem**: `nan > max_gpu_load_percent` is False. GPUtil reports NaN when nvidia-smi prints N/A for utilization, so the check passes without a measurement and without a log line.
- **Failure scenario**: `ensure_idle_devices` declares a busy card idle and the benchmark that follows is contended.
- **Suggested fix**: Treat a NaN load as unknown and warn once that the load limit cannot be checked. Regression test: a NaN load logs a warning.

## Found while the findings were being fixed

### SYS-45 (P2) A database that another process keeps locked holds a backup run for ever - src/pyutilz/system/incremental_backup.py:105

- **Disposition**: RESOLVED - fixed in 226a2f0: the snapshot gives up after LOCK_WAIT_SECONDS and the rest is saved (test_a_database_that_stays_locked_is_skipped_and_the_rest_is_kept).
- **Verification**: CONFIRMED - reproduced with a second connection that holds an exclusive lock. (added by the main session while fixing)
- **Problem**: Connection.backup() repeats a step that finds the database busy without a limit, and the call is given none.
- **Failure scenario**: One program that keeps a write transaction open stops the nightly backup of every other file, without a log line.
- **Fix**: The snapshot gives up after LOCK_WAIT_SECONDS; the file is skipped with an error and the rest is saved.

### SYS-46 (P2) A database left with a hot journal by a crash is never saved - src/pyutilz/system/incremental_backup.py:107

- **Disposition**: RESOLVED - fixed in 226a2f0: the journal is rolled back in a private copy (test_a_database_left_by_a_crash_is_recovered_in_the_copy_only).
- **Verification**: CONFIRMED - reproduced with a copy of a database and its -journal file taken in the middle of a transaction. (added by the main session while fixing)
- **Problem**: The source is opened with mode=ro, and SQLite cannot roll a journal back without the right to write, so every run fails for this file.
- **Failure scenario**: After a crash the database is left out of all later backups until somebody opens it with its own program.
- **Fix**: The files are copied and the journal is rolled back in the private copy; the source stays untouched.

### SYS-47 (P2) Folders that cannot be listed are left out of a backup without a word - src/pyutilz/system/incremental_backup.py:92

- **Disposition**: RESOLVED - fixed in 226a2f0: folders that cannot be listed and missing targets are logged (test_a_folder_that_cannot_be_listed_is_reported).
- **Verification**: CONFIRMED - reproduced with a folder whose listing raises PermissionError. (added by the main session while fixing)
- **Problem**: The walk over a target ignores errors of the folders on its way, and a target folder that does not exist yields no files.
- **Failure scenario**: A share is not mounted or a permission has changed: the run ends with success and has saved nothing from there.
- **Fix**: Both are logged, as an error when the manifest shows that files were there before.

### SYS-48 (P3) An ordinary user of Debian never gets a hardware table, because dmidecode is not on their PATH - src/pyutilz/system/system/probing.py:294

- **Disposition**: RESOLVED - fixed in d4062f1: the folders for administrators are searched after those of PATH (tests/core/test_programs.py, tests/system/test_probing.py::TestDmidecode)
- **Verification**: CONFIRMED - by reading: `/usr/sbin` and `/sbin`, where dmidecode lies, are on the PATH of root only, and `_resolve_binary` looked nowhere else. (added by the main session while fixing)
- **Problem**: `sudo -n dmidecode` would run, because sudo has a path of its own, but the look-up before it fails.
- **Failure scenario**: A node registers from an account that may use sudo for dmidecode without a password. Its record has no table of the RAM and the board.
- **Fix**: The folders for administrators are searched after those of PATH. Regression test: a program that lies only there is found.

### SYS-49 (P3) A list of CPU numbers in the answer of lscpu becomes one number - src/pyutilz/system/system/probing.py:155

- **Disposition**: RESOLVED - fixed in d4062f1: only plain numbers are converted (tests/system/test_probing.py::TestLscpu)
- **Verification**: CONFIRMED - reproduced: to_float('0,128') is 128.0, so 'On-line CPU(s) list: 0,128' gives 128. (added by the main session while fixing)
- **Problem**: Every value goes through to_float, which takes a comma for the separator of thousands.
- **Failure scenario**: A machine with two threads for each core on which the operating system has switched off all but one: the list of CPUs in the record of the node is a wrong number.
- **Fix**: Only plain numbers are converted. Regression test: the list stays text.

### SYS-50 (P3) get_nvidia_smi_info(include_stats=False) still returns values that change by themselves - src/pyutilz/system/system/probing.py:690

- **Disposition**: RESOLVED - fixed in d4062f1: whole blocks of readings are left out, and of those that hold limits as well only the limits stay (tests/system/test_probing.py::TestNvidiaSmi)
- **Verification**: CONFIRMED - seen with driver 576.57: the power draw, the temperature and the free memory are in the answer. (added by the main session while fixing)
- **Problem**: The fields to leave out are named one by one, with the names of an older driver.
- **Failure scenario**: get_system_info() describes the hardware of a node, and the description differs at every call, so a comparison with the stored one always finds a change.
- **Fix**: Whole blocks of readings are left out, and in the blocks that hold limits as well only the limits stay. Regression test: an answer of a driver of 2025.

### SYS-51 (P3) A drive that is mounted at several places is counted once for each of them - src/pyutilz/system/system/fsutils.py:70

- **Disposition**: RESOLVED - fixed in d4062f1: each device counts once (tests/system/test_fsutils.py::TestTheSpaceOnTheDrives)
- **Verification**: CONFIRMED - by reading and with a stub: three mount points of one device give three times its size. (added by the main session while fixing)
- **Problem**: The loop adds up every entry of psutil.disk_partitions().
- **Failure scenario**: A container shows the disk of its host under /etc/hosts, /etc/hostname and /etc/resolv.conf, and a btrfs drive appears once for each subvolume. The node reports a multiple of its disk space.
- **Fix**: Each device counts once. Regression test: three mount points of one device.
