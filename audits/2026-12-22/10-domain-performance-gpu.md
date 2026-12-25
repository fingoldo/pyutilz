# KTC: domain audit of src/pyutilz/performance and src/pyutilz/system/gpu_dispatch.py

## Summary

- Read in full: src/pyutilz/performance/gpu_hw_launch.py, kernel_tuning/registry.py, kernel_tuning/host_routing.py, kernel_tuning/benchmark.py, kernel_tuning/residency.py, kernel_tuning/code_versioning.py, kernel_tuning/cache/_common.py, cache/__init__.py, cache/cache_base.py, cache/cache_class.py, cache/cache_persistence.py, cache/cache_tuning.py, cache/cache_sweeping.py, cache/region_matching.py, src/pyutilz/system/gpu_dispatch.py.
- Not read by the auditor: kernel_tuning/remote.py, kernel_tuning/cache/cache_hooks.py, kernel_tuning/__init__.py, performance/__init__.py. The verifier read all four in full.
- Reproduced by script: KTC-1 (glob drops every file under a path containing a bracket). All other findings are "by reading" and are marked as such.
- Checked and found clean or already fixed: the prior-audit items F01 (synchronized GPU timing, benchmark.py:227 and :311), F02 (static GPU caps memoised, gpu_dispatch.py:768-769), F04 (is_cuda_available memoised, core/pythonlib/hardware.py:53-54), F05 (discover_tuners takes a required package, registry.py:404 and :445), F06 (compiled lookup plan, cache_class.py:301-347), F09 (_ensure_cache_dir memoised, cache_base.py:530-545), F11 (shared use_last_error kernel32 handle, cache_base.py:689-703). The region-matching NaN and boundary handling (region_matching.py:38-62, cache_class.py:80-96) is consistent between the compiled and the explain paths.
- Counts by severity after verification: P0 0, P1 0, P2 19, P3 13.

- Verification pass: every finding was checked against the code, its callers and tests; none was refuted. KTC-12 and later were added by the verifier. No GPU work was done: device behaviour was reproduced with stub modules only. Line numbers in registry.py are those of the working tree, which held an uncommitted change by someone else during the audit; at commit 10d19e9 lines from 17 to about 380 are 1 lower and lines from about 435 on are 20 lower.

## Findings

### KTC-1 (P2) Tuning files are silently invisible when the cache directory path contains a glob metacharacter - src/pyutilz/performance/kernel_tuning/cache/cache_persistence.py:240
- **Disposition**: RESOLVED - fixed in 37dbbd8: the directory is listed, not globbed; test tests/test_kernel_cache_files.py
- **Verification**: CONFIRMED - reproduced end to end: with the host directory under `run[1]`, `update('k6')` followed by a fresh cache's `lookup('k6', n=1)` returned None. Lines 240, 363, 450 and 456 all build the pattern from the raw path.
- **Problem**: `_read_kernel_dir_all` lists a kernel directory with `_glob.glob(os.path.join(kdir, "*.json"))`. `glob` treats `[`, `]`, `*` and `?` in the directory part as pattern syntax. The same pattern appears in `_gc_kernel_dir` (cache_persistence.py:363), `_delete_kernel_files` (cache_persistence.py:450 and :456). The cache root comes from `PYUTILZ_KERNEL_CACHE_DIR` or from `~/.pyutilz/kernel_tuning` (cache_base.py:557-561), so a home directory or override path with a bracket in it is affected.
- **Failure scenario**: Reproduced with a scratch script. A directory `cache[1]/k` holding `x.json`:
  ```
  glob with brackets: []
  listdir: ['x.json']
  ```
  On such a host every lookup finds no records, so each process re-tunes (and re-sweeps) every kernel, `evict` leaves the files on disk, and GC never runs. The failure is silent: no warning is logged, because an empty listing is treated as a cache miss.
- **Suggested fix**: Replace the glob calls with `os.scandir` or `os.listdir` plus an `endswith(".json")` filter, or wrap the directory with `glob.escape` before joining. Regression test: point `PYUTILZ_KERNEL_CACHE_DIR` at a `tmp_path / "cache[1]"` directory, call `update` and then a fresh `KernelTuningCache().lookup`, and assert the region is returned.

### KTC-2 (P2) lookup can raise KeyError when a concurrent write invalidates the compiled plan - src/pyutilz/performance/kernel_tuning/cache/cache_class.py:277-278
- **Disposition**: RESOLVED - fixed in 37dbbd8: the plan and its axes are read once; test tests/test_kernel_cache_files.py
- **Verification**: CONFIRMED - reproduced by making `_lookup_plan` invalidate the plan before it returns: `lookup` raised `KeyError 'k7'`. The interleaving itself needs a concurrent `update` / `evict` between lines 277 and 278, neither of which is under the lock.
- **Problem**: `_lookup_in_entry` calls `plan = self._lookup_plan(kernel_name, entry)` at line 277 and then reads `known_axes = self._plan_cache[kernel_name][2]` at line 278. `_lookup_plan` returns the plan without returning the cached tuple, and `_invalidate_plan` (cache_class.py:349-357) pops the same key from `_plan_cache` under `update` or `evict`, which run under `self._lock`. `_lookup_in_entry` does not hold the lock, so the key can disappear between the two lines (by reading).
- **Failure scenario**: Thread A dispatches `lookup("k", n=...)`. Thread B runs `update("k", ...)` or `evict("k")`, which pops `_plan_cache["k"]`. Thread A then raises `KeyError: 'k'` at line 278. The callers that go through `get_or_tune` / `_choose_plain` catch KeyError and fall back silently at debug level (registry.py:237-238, cache_tuning.py path), so a measured decision becomes the fallback without a warning. Direct `lookup` callers see the exception.
- **Suggested fix**: Have `_lookup_plan` return `(plan, known_axes)` (or the whole cached tuple) and use that local value in `_lookup_in_entry`. Regression test: monkeypatch `_lookup_plan` to call `_invalidate_plan` before returning, then assert `lookup` still returns the expected region.

### KTC-3 (P2) Stale sweep-marker steal is not atomic, so two sweepers can both own a kernel - src/pyutilz/performance/kernel_tuning/cache/cache_sweeping.py:184-187
- **Disposition**: RESOLVED - fixed in c77f27c: a stale marker is renamed away first, which one stealer only can do; test tests/test_gpu_launch_props.py
- **Verification**: CONFIRMED - reproduced by replaying the interleaving on two cache objects: both `_decide_steal` calls answered True, then `A owns: True`, `B owns too: True`. A second path to the same end was also reproduced: when a live owner overruns the budget and is robbed, its `finally: os.remove(marker)` (lines 52-55) deletes the THIEF's marker (`B's marker still there after A exits: False`), so a third process can start a sweep.
- **Problem**: `_maybe_steal_marker` decides the marker is stealable, then runs `os.remove(marker)` (line 186) and `return self._try_create_marker(marker)` (line 187). The docstring claims the steal is "racy-safe ... exactly one sweeper wins". That holds only if no second stealer runs between the decision and the remove. Stealer A removes the stale marker and publishes its own fresh marker. Stealer B, which made its decision before A's publish, then removes A's fresh marker and publishes its own. Both own the sweep. The same pattern exists in `_maybe_steal_migration_claim` (cache_sweeping.py:168-170).
- **Failure scenario**: Two processes start a fit on a host whose sweep marker belongs to a crashed process. Both pass `_decide_steal` (cache_sweeping.py:164 and :178). Both sweep concurrently and write two tunings, and the contended timings are recorded as the optimum, which is the failure the async-sweep gate exists to prevent (cache_tuning.py:125-135). Not reproduced; by reading.
- **Suggested fix**: Steal by renaming the stale marker to a unique name first (`os.replace` of the marker to a per-stealer name succeeds for exactly one stealer), and publish the new marker only after that rename succeeds. Regression test: two threads call `_maybe_steal_marker` on the same stale file with a patched `_decide_steal` that returns "steal" for both, and assert exactly one returns True.
- **Corrected fix (verifier)**: the rename alone is not enough. A late stealer can rename the winner's fresh marker, so after the rename read the moved file and put it back unless its pid / start_ts are the ones the steal decision was made on. `_claim_sweep` must also delete the marker on exit only when it still carries this owner's pid and start_ts. Test both interleavings.

### KTC-4 (P2) A failed device attribute read is cached as "no device information" for the rest of the process - src/pyutilz/performance/gpu_hw_launch.py:99-137
- **Disposition**: RESOLVED - fixed in c77f27c: a failed attribute read is not cached; test tests/test_gpu_launch_props.py
- **Verification**: CONFIRMED - reproduced with a stub `cupy` whose `attributes` raises once: first call `{}`, and `{}` again after the stub recovered.
- **Problem**: `_device_props_uncached` sets `dev_id = int(dev.id)` at line 103 before the attribute reads. If any of the `a[...]` reads at lines 106-121 raises (a transient driver or CUDA hiccup), the handler at lines 132-134 sets `props = {}`, and line 135 caches it as `_DEV_PROPS`. Line 136 records `_DEV_PROPS_ID = dev_id` because the id was read. `_cached_props_serve` (lines 84-91) then serves that empty dict for the same device on every later call. The comment at lines 41-42 says that a probe during a CUDA hiccup "must not blank the limits for the rest of the process", but that protection covers only the case where the device id itself cannot be read.
- **Failure scenario**: The first `device_props()` call happens during a transient CUDA error, so one attribute read fails. `block_size_for`, `launch_1d` and `fill_grid_1d` then return the defaults (`default=256`, grid 1) for every later launch in the process, with only the one logged warning at line 133. Not reproduced without a GPU; by reading.
- **Suggested fix**: Do not cache `{}` when the failure was in the attribute reads: leave `_DEV_PROPS` as `None` (or record `_NO_DEVICE_ID`) so the next call re-queries. Regression test: monkeypatch `cp.cuda.Device` to return an object whose `attributes` raises on the first access and works on the second, and assert the second `device_props()` call returns the populated dict.

### KTC-5 (P3) The host-route salt is frozen at registration, contrary to the module docstring - src/pyutilz/performance/kernel_tuning/host_routing.py:202
- **Disposition**: RESOLVED - fixed in e00cbac: the module docstring says that the salt is fixed at registration (the first option of the finding; a live signature would make KTC-22 worse)
- **Verification**: CONFIRMED - reproduced: with `host_signature` patched to another machine shape after registration, `signature_salt` changes but `spec.code_version()` does not. Lowered to P3: the crossover is still measured on this host, and the defect is the docstring promise plus a stale route for callers that change the pool in-process.
- **Problem**: The module docstring says "a change of the BLAS thread pool or of the SMT setting re-tunes" (lines 9-10). In practice `host_route` computes `salt=signature_salt(salt)` once, when the consumer module is imported (line 202). The `TunerSpec` stores that integer, and `code_version()` hashes `self.salt` (registry.py:138) on every call. A later change of the thread count (for example a `threadpoolctl.threadpool_limits` context entered after import, or `NUMBA_NUM_THREADS` changed in-process) is not part of the key, so the stored crossover is reused for the new pool size. The `_threadpool_controller` comment (host_routing.py:40-41) implies the live thread counts are read, but `signature_salt` is not re-evaluated after registration.
- **Failure scenario**: A module imports `host_route`, then a caller runs the route under `threadpool_limits(1)` and then at full width. The route answers from the crossover measured at import-time width in both cases. Not reproduced; by reading.
- **Suggested fix**: Either document that the salt is fixed at import (and correct the docstring), or fold the live `host_signature()` into `code_version()` / `_choose_plain` so a changed pool invalidates the entry. Regression test: patch `host_signature` to return a different libraries list after registration, call `choose`, and assert the cache key changes.
- **Corrected fix (verifier)**: fix together with the import-order finding on the same line (see the added host_route salt finding). Evaluating the full live signature per call would make that one worse, because the loaded library list differs between processes.

### KTC-6 (P2) query_cuda_device_attribute switches the thread's current CUDA device as a side effect - src/pyutilz/system/gpu_dispatch.py:607-608
- **Disposition**: RESOLVED - fixed in ee6bdb7: the current device is restored after an attribute query; test tests/test_gpu_probe_and_width.py
- **Verification**: CONFIRMED - reproduced with stubbed `numba.cuda.select_device` / `get_current_device`: current device was 1, after `query_cuda_device_attribute(106, 0)` it is 0, and `get_gpu_cuda_capabilities(2)` leaves 2. No GPU was touched. It is reached more widely than stated: `select_best_gpu` with the `compute` strategy calls `get_gpu_cuda_capabilities` once per GPU through `_cc_tuple` (gpu_dispatch.py:215-228).
- **Problem**: `query_cuda_device_attribute` runs `cuda.select_device(device_id)` (line 608) and never restores the previous device. It is reached from `_static_gpu_caps` (lines 807, 811, 814-817), which is memoised per device id with `device_id` defaulting to 0. The sibling helper `_free_bytes_via_runtime` (gpu_dispatch.py:378-383) does save and restore the device, so the omission looks accidental. The same call appears in src/pyutilz/system/system/probing.py:786.
- **Failure scenario**: Caller code selects device 1 (`with cp.cuda.Device(1):`), then calls `occupancy_aware_block_size(...)` without `caps`. On the first call for device 0 the helper runs `select_device(0)`, which leaves the thread on device 0. Subsequent launches or allocations in the caller's block go to the wrong card. Not reproduced without a multi-GPU host; by reading.
- **Suggested fix**: Record the current device before `select_device` and restore it in a `finally`, as `_free_bytes_via_runtime` does. Regression test: patch `numba.cuda.select_device` and `get_current_device` with recording stubs, call `query_cuda_device_attribute(..., device_id=0)` while the stub reports device 1, and assert the device is set back to 1.
- **Corrected fix (verifier)**: restore the previous device in both functions (gpu_dispatch.py:608 and probing.py:786), also when the attribute read raises.

### KTC-7 (P2) The per-process hardware fingerprint and provenance are captured from the first device used - src/pyutilz/performance/kernel_tuning/cache/cache_base.py:439-440 and 758-759
- **Disposition**: RESOLVED - fixed in 800c7a8: fingerprint and provenance are cached per current device, the on-disk selector carries the device id; test tests/test_kernel_cache_fingerprint.py
- **Verification**: CONFIRMED - reproduced with patched probes: in one process the key is unchanged after the current device moves from 0 to 1. The effect also crosses processes: the disk entry is keyed only by `CUDA_VISIBLE_DEVICES` (`_hw_fp_selector`, cache_base.py:358-361), so a new process that starts on device 1 (simulated by clearing the in-memory cache) reads back device 0's key (`next process that starts on device 1: True`, name part `gtx`), for up to 7 days. registry.py documents a known limitation for mixed-model hosts in `retune_all` only.
- **Problem**: `hw_fingerprint` is `@lru_cache(maxsize=1)` (line 439-440), and `_build_provenance_cached` is `@lru_cache(maxsize=1)` (lines 758-759). Their GPU parts are computed from `_current_device_id()` at the first call (cache_base.py:101-113, 300, 787). The fingerprint embeds `d<device id>` plus the name, cores, VRAM and clock of that device (lines 296-313). Once cached, a later change of the current device does not change the key or the provenance, although the docstring at lines 448-449 says the key reflects the device in use, and `_current_device_id` is documented to "reflect e.g. device=1 on a 2-GPU box" (lines 102-105).
- **Failure scenario**: A process first touches the cache while current device is 0, then selects device 1 for a kernel. Dispatch for device 1 reads and writes the tuning directory named after device 0's fingerprint, so tunings measured on a different card are used for device 1 (a mixed-model host gets the wrong route, and the known limitation in registry.py:518-522 applies). Not reproduced without a multi-GPU host; by reading.
- **Suggested fix**: Key the fingerprint and provenance by the device in use, as `_cache_base._gpu_summary_cached` already does (lru keyed by device id), or make `hw_fingerprint` take the device id. Regression test: with `_current_device_id` and `_gpu_summary_cached` patched to return two different summaries, call `hw_fingerprint` for device 0, switch the patched id to 1, and assert the key changes.
- **Corrected fix (verifier)**: the on-disk selector must include the device id as well; keying only the lru by device leaves the cross-process half in place.

### KTC-8 (P3) The occupancy helper defaults to device 0 rather than the current device - src/pyutilz/system/gpu_dispatch.py:672-673
- **Disposition**: RESOLVED - fixed in ee6bdb7: the occupancy helper asks about the current device by default; test tests/test_gpu_probe_and_width.py
- **Verification**: CONFIRMED - by reading. `device_id: int = 0` is a documented parameter, so this is an unsafe default and not a wrong computation. P3 is right.
- **Problem**: `occupancy_aware_block_size(..., caps: Optional[dict] = None, device_id: int = 0, ...)` fetches `_static_gpu_caps(device_id=device_id)` when `caps` is omitted (lines 707-713). The sibling `gpu_hw_launch` module asks the current device (`launch_device_id`, gpu_hw_launch.py:65-68), and its docstring says it does this "instead of a hard-coded device 0".
- **Failure scenario**: On a two-GPU host with the work running on device 1, `occupancy_aware_block_size(8)` returns the block size computed from device 0's SM count and shared memory. The width is still valid on the wrong card, so the failure is a wrong tuning, not a crash. Not reproduced; by reading.
- **Suggested fix**: Default `device_id` to `None` and resolve it with the current device (for example through `gpu_hw_launch.launch_device_id` or `cuda_runtime_api().getDevice()`). Regression test: patch the current device to 1 and `_static_gpu_caps` to record its argument, then assert it was called with 1.

### KTC-9 (P3) The hardware-busy TTL cache ignores which probes were requested - src/pyutilz/performance/kernel_tuning/benchmark.py:81-82, 85-86 and 104
- **Disposition**: RESOLVED - fixed in ebfa25b: the cached verdict is keyed on the threshold and the probes asked for; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - reproduced with a stub GPUtil reporting load 0.99: `hardware_busy(.5, check_gpu=False)` then `hardware_busy(.5, check_gpu=True)` gave `False False`; the second call alone gives True.
- **Problem**: `hardware_busy` caches its verdict as `(sampled_at, threshold, busy)` (line 104). The cache key is only the threshold. A call with `check_gpu=False` (for example a CPU-only sweep) followed within one second by a call with `check_gpu=True` returns the CPU-only verdict, so a busy GPU is not seen for up to `_HW_BUSY_TTL` seconds. The reverse ordering can report a GPU-busy verdict to a CPU-only caller.
- **Failure scenario**: A CPU-only check runs at t=0, a GPU check at t=0.5 s with a loaded GPU, and the sweep starts on a busy device. Not reproduced; by reading.
- **Suggested fix**: Add `check_cpu` and `check_gpu` to the cached tuple and compare them on lookup. Regression test: patch `GPUtil.getGPUs` and `psutil.cpu_percent`, call `hardware_busy(check_gpu=False)` then `hardware_busy(check_gpu=True)` with a loaded GPU, and assert the second call returns True.

### KTC-10 (P3) GPU model grouping keys on the first word of the name and fails on an empty name - src/pyutilz/performance/kernel_tuning/registry.py:574
- **Disposition**: RESOLVED - fixed in af2b293: groups are keyed on the full name, an empty name is "unknown"; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced: 'NVIDIA GeForce RTX 3080' and 'NVIDIA GeForce RTX 3090' at 8.6 give one group `{'NVIDIA_86': [0, 1]}`. The grouping half is the real defect; the empty-name IndexError is by reading and unlikely.
- **Problem**: `_group_gpus_by_model` builds the group key as `f"{gpu.name.split()[0]}_{major}{minor}"`. The docstring (registry.py:563) says "Group GPUs by unique model (name + compute capability)", but only the first whitespace token is used, so every "NVIDIA ..." card with the same compute capability falls into one group. An empty or whitespace-only `gpu.name` raises IndexError, which `retune_all` does not catch (it only catches ImportError at registry.py:501-504).
- **Failure scenario**: GPUtil reports `name=""` for one card, and `retune_all` aborts with IndexError instead of skipping the GPU. Two different NVIDIA models with the same capability share one group and one tuning. Not reproduced; by reading.
- **Suggested fix**: Use the full name (or the whole first token set) for the key and guard the empty name (`(gpu.name or "unknown").split() or ["unknown"]`). Regression test: pass a stub GPUtil with `name=""` and `name="NVIDIA A"` / `"NVIDIA B"` at the same capability, and assert no exception and two groups.
- **Corrected fix (verifier)**: tests/performance/kernel_tuning/test_registry.py::test_group_gpus_by_model asserts the group names are exactly `NVIDIA_89` and `Tesla_70`, so that assertion has to be updated with the fix.

### KTC-11 (P3) Concurrent writers of the hardware-fingerprint file can lose each other's entries - src/pyutilz/performance/kernel_tuning/cache/cache_base.py:419-431
- **Disposition**: RESOLVED - documented in 800c7a8 (the fix the finding offers): a lost entry only costs a new probe, so there is no lock
- **Verification**: CONFIRMED - by reading (load, modify, replace with no lock). The lost entry is only re-probed, no wrong key results. P3 is right.
- **Problem**: `_write_hw_fingerprint_to_disk` loads the file (line 419), adds its own selector entry, and replaces the whole file (lines 428-431). Two processes that write different selectors at the same time each read the old file, and the second `os.replace` drops the first process's entry. The temp name is unique and the replace is atomic, so the file is never corrupt, but the update is a lost update.
- **Failure scenario**: Two processes started with different `CUDA_VISIBLE_DEVICES` selectors write at the same moment. One selector's entry is lost, so that process re-probes the hardware on its next start (a cost of about 2 s per the docstring at cache_base.py:459-461). Not reproduced; by reading.
- **Suggested fix**: Accept the cost explicitly in the docstring, or re-read and merge under a short O_EXCL lock. Regression test: two threads writing different selectors, followed by an assertion that both entries are present, which fails under the current code only when the interleaving is forced.

### KTC-12 (P2) evict() with a remote store does not evict: the tuning comes back from the remote - src/pyutilz/performance/kernel_tuning/cache/cache_class.py:412
- **Disposition**: RESOLVED - fixed in 37dbbd8: an evicted name is not merged back from the remote object; test tests/test_kernel_cache_files.py
- **Verification**: CONFIRMED - reproduced with an in-memory RemoteBackend: `evict('k3')` returned True, the remote object still held k3, and a fresh cache's `lookup` returned the evicted region and wrote it back to local disk.
- **Problem**: `evict` deletes the local entry and then writes `self._remote_payload()`. That method merges in every kernel present on the remote but absent locally (cache_persistence.py:332-335), which now includes the kernel just evicted. The comment at line 409 says the write is there 'so the eviction propagates'.
- **Failure scenario**: With PYUTILZ_KERNEL_REMOTE set, an operator evicts a bad tuning. The next process pulls it back through `_pull_remote_kernels` and uses it again. `retune_all(force=True)` whose sweep yields nothing resurrects the old tuning the same way.
- **Suggested fix**: Pass the evicted name to `_remote_payload(exclude=...)` so the merge skips it. Regression test: the scenario above in tests/performance/kernel_tuning/test_remote.py.

### KTC-13 (P2) S3Backend swallows its errors, so a transient read failure deletes peers' tunings and the failure escalation never fires - src/pyutilz/performance/kernel_tuning/remote.py:93-95
- **Disposition**: RESOLVED - fixed in 7bac552: S3 read returns None only for a missing key, nothing is written after a failed merge read, a False from write counts as a failure; test tests/test_kernel_cache_remote_writes.py
- **Verification**: CONFIRMED - reproduced with a stub client: a peer had stored `peer_kernel`, one read raised, and after our `update` the remote object held only `['my_kernel']`. After 3 failed writes `_remote_consecutive_failures` was 0.
- **Problem**: `read` returns None both for a missing key and for any error (lines 93-95). `_remote_payload` takes None as 'nothing stored' and writes only the local kernels over the shared object. `write` returns False on failure (lines 112-114), but `_persist_kernel` (cache_persistence.py:308-309) and `evict` (cache_class.py:412-413) ignore the result and call `_note_remote_success()`. This reopens the 2026-07-21_full-audit/11 item about cross-host lost updates, and the consecutive-failure tracking added for 2026-07-21_audit-round2/07 is dead code for the only shipped backend.
- **Failure scenario**: One S3 timeout during the pre-write merge erases every tuning that peers with the same hardware had shared. Expired credentials are reported as success. The module docstring (line 11) also still says errors are logged at debug, while they are logged at WARNING.
- **Suggested fix**: Let `S3Backend.read` return None only for a missing key and raise otherwise (callers already catch), skip the write-through when the merge read failed, and treat a False from `write` as a failure. Regression test: stub client whose `get_object` raises once; assert the peer kernel survives.

### KTC-14 (P2) reset() keeps the lazily read entries, so the next read does not reload from disk - src/pyutilz/performance/kernel_tuning/cache/cache_class.py:359-364
- **Disposition**: RESOLVED - fixed in 37dbbd8: reset() forgets the lazily read entries; test tests/test_kernel_cache_files.py
- **Verification**: CONFIRMED - reproduced: a cache that had missed 'k1' still returned None after another cache wrote k1 and `reset()` was called, while a fresh cache returned the region. `get_or_tune` in the same state ran the tuner although the result had already landed (`tuner runs 1`).
- **Problem**: `_kernel_entry` stores each per-kernel read, including misses, in `_lazy_entries` (cache_persistence.py:397-410). `reset()` clears `_loaded` and the plans but not `_lazy_entries` or `_lazy_layout`. The re-checks 'another process may have tuned it' in `_sync_tune_or_fallback` (cache_tuning.py:207) and in the async sweep (cache_tuning.py:271) rely on `reset()`.
- **Failure scenario**: Two processes start on an untuned host. The second waits for idle hardware, then repeats the full sweep that the first one already finished, and long-lived processes never see an offline retune. `_read_only_choice` documents that a later offline measurement 'is picked up by the next call', which is false across processes for the same reason.
- **Suggested fix**: Clear `_lazy_entries` and `_lazy_layout` in `reset()`, and do not memoise misses for longer than a short TTL. Regression test: the two-cache scenario above.

### KTC-15 (P2) Remote write-through runs while the cache lock is held, so a slow store stalls every dispatch - src/pyutilz/performance/kernel_tuning/cache/cache_class.py:231-242
- **Disposition**: RESOLVED - fixed in 7bac552: the remote write happens after the cache lock is released; test tests/test_kernel_cache_remote_writes.py
- **Verification**: CONFIRMED - reproduced: with a remote whose `write` sleeps 1 s, a `lookup` of a different kernel in another thread took 0.80 s.
- **Problem**: `update` calls `_persist_kernel` inside `with self._lock`, and `_persist_kernel` does the remote read and write. `evict` does the same (lines 394-415). The docstring and the comment (cache_persistence.py:281-282 and 304) say the remote write happens OUTSIDE any lock 'so a hung S3 never stalls the local save'. `_lookup_plan` takes the same lock.
- **Failure scenario**: A background sweep finishes during a fit while S3 is slow (3 s connect plus 5 s read timeout for each of two requests). Every kernel dispatch in the process blocks for that time.
- **Suggested fix**: Split the remote part out of `_persist_kernel` and run it after the lock is released, on a snapshot of the payload. Regression test: slow stub remote, assert a concurrent `lookup` returns promptly.

### KTC-16 (P2) One cache file that is not valid UTF-8 makes lookups and evictions raise - src/pyutilz/performance/kernel_tuning/cache/cache_persistence.py:250
- **Disposition**: RESOLVED - fixed in 37dbbd8: a record that is not UTF-8 is skipped; test tests/test_kernel_cache_files.py
- **Verification**: CONFIRMED - reproduced: with one garbage `.json` file in a kernel directory, `lookup` of that kernel raised UnicodeDecodeError, and `evict` of an unrelated kernel raised it too (the full scan reads every directory).
- **Problem**: The readers open with `encoding='utf-8'` and catch `(OSError, jsonlib.JSONDecodeError)`. UnicodeDecodeError is neither. The same tuple is used at lines 144, 376 and 460 and in cache_sweeping.py:140, where it would break the marker check.
- **Failure scenario**: A record damaged by a power loss or disk error (blocks of 0xFF) makes every `update`, `evict` and full load on that host raise. `TunerSpec.choose` catches it as ValueError and silently answers with the fallback for good.
- **Suggested fix**: Catch `(OSError, ValueError)` in all five places (JSONDecodeError and UnicodeDecodeError are both ValueError). Regression test: write `b'\xff\xfe'` into a kernel directory and assert the valid sibling record is still found.

### KTC-17 (P2) TunerSpec.env_key is ignored when sweep_at_fit is False - src/pyutilz/performance/kernel_tuning/registry.py:221-222
- **Disposition**: RESOLVED - fixed in af2b293: env_key is read before the memo, for read-only entries too; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced: with the variable set to `gpu`, the spec with `sweep_at_fit=False` chose the fallback `fb` and the same spec with the default chose `gpu`.
- **Problem**: `_choose_plain` returns `_read_only_choice(...)` before `get_or_tune`, the only place that reads `env_key`. The field is documented as an override that 'selects the variant/decision directly, bypassing the cache' (lines 80-82).
- **Failure scenario**: A user forces a variant through its environment variable to work around a bad route. For a read-only entry nothing happens and nothing is logged.
- **Suggested fix**: Check `env_key` at the top of `_choose_plain`, before the memo. Regression test: both spec kinds return the forced value.

### KTC-18 (P2) retune_all / tune_spec with skip_existing=False does not re-sweep - src/pyutilz/performance/kernel_tuning/registry.py:645-650
- **Disposition**: RESOLVED - fixed in af2b293: skip_existing=False sweeps again (force_sweep); test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced: two `tune_spec(force=False)` calls, the second with `skip_existing=False`, ran the tuner once.
- **Problem**: The docstring says False 'forces a full re-sweep of every spec' (lines 477-479). `_run_spec_tuning` then calls `get_or_tune(dims={})`, which first looks the kernel up. Empty dims match an unconstrained region, so it returns the cached hit and never sweeps.
- **Failure scenario**: An operator re-measures after a cooling or power-plan change with `skip_existing=False`. The run reports the old region counts as if it had measured.
- **Suggested fix**: For `skip_existing=False` bypass the lookup (a `force_sweep` argument to `get_or_tune`), and keep the old tuning until the new one is stored. Regression test: count tuner calls.

### KTC-19 (P2) A forced retune deletes the stored tuning and then may not measure anything - src/pyutilz/performance/kernel_tuning/registry.py:637-638
- **Disposition**: RESOLVED - fixed in af2b293: the stored tuning is replaced only by a sweep that measured something, and the override is ignored offline; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced twice: with the spec's env_key variable set, and with PYUTILZ_KERNEL_DISABLE_SWEEP=1, `tune_spec(force=True)` returned 0 and `get_regions` was None afterwards.
- **Problem**: `force` evicts first. `get_or_tune` can then return without a sweep: the env override returns at cache_tuning.py:85-89, a disabled sweep sets `regions = None` at line 215, a lost sweep claim returns the fallback at line 211, and a raising tuner stores nothing.
- **Failure scenario**: A nightly `retune_all(force=True)` runs in a shell where a debugging override is still exported. Measurements that took hours are deleted and nothing replaces them.
- **Suggested fix**: Sweep first and replace the entry only when regions were produced; ignore `env_key` in the offline path. Regression test: a raising tuner under `force=True` leaves the previous regions in place.

### KTC-20 (P2) TunerSpec's decision memo can raise KeyError out of the dispatch under threads - src/pyutilz/performance/kernel_tuning/registry.py:208-210
- **Disposition**: RESOLVED - fixed in af2b293: the memo tolerates a key dropped by another thread; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced by removing the key between the membership test and `move_to_end`: `choose` raised `KeyError ('n', 1)`. The natural interleaving was not provoked.
- **Problem**: `if key in self._choice_cache` / `move_to_end(key)` / `self._choice_cache[key]` run without a lock and before the `try` at line 217, while another thread evicts with `popitem(last=False)` (lines 245 and 271). The memo holds 1024 entries, and the oldest entry is the one a reader may be touching.
- **Failure scenario**: A service that sees more than 1024 distinct sizes dispatches from a thread pool. A fit fails with KeyError from inside `choose()`.
- **Suggested fix**: Read with `.get` and suppress KeyError around `move_to_end`, or guard the memo with a lock. Regression test: an OrderedDict subclass that drops the key after `__contains__`.

### KTC-21 (P2) retune_all uses nvidia-smi GPU indices as CUDA ordinals - src/pyutilz/performance/kernel_tuning/registry.py:573-575
- **Disposition**: RESOLVED - fixed in af2b293: GPU ids are mapped to CUDA ordinals by uuid before grouping and load checks; test tests/test_kernel_tuning_retune.py
- **Verification**: PLAUSIBLE - by reading; needs a host with two GPUs or a restricting CUDA_VISIBLE_DEVICES. The package itself documents the difference and has the mapping (`_gputil_to_cuda_ids`, gpu_dispatch.py:176-196), which registry.py does not use.
- **Problem**: `_group_gpus_by_model` takes `gpu.id` from GPUtil (PCI bus order, blind to CUDA_VISIBLE_DEVICES), asks CUDA for the capability of that ordinal, and `_run_spec_tuning` enters `cp.cuda.Device(device_id)` with it (line 658). `_pick_least_loaded_device` (line 587) mixes the two spaces the same way.
- **Failure scenario**: With CUDA_VISIBLE_DEVICES=1 the visible card is ordinal 0, but GPUtil reports ids 0 and 1. The sweep for id 1 fails with an invalid device ordinal and aborts the whole `retune_all`, and the load check for id 0 looks at a different card.
- **Suggested fix**: Map the GPUtil list through `_gputil_to_cuda_ids` before grouping and read the load from the mapped entries. Regression test: stub GPUtil and the uuid map with swapped orders and assert the CUDA ordinals reach `_run_spec_tuning`.

### KTC-22 (P2) The host_route key depends on which libraries were imported first, so an offline measurement may never be used - src/pyutilz/performance/kernel_tuning/host_routing.py:202
- **Disposition**: RESOLVED - fixed in b126b99: the salt is built from core counts and configured thread limits, not from the libraries loaded so far; test tests/test_audit_batch_imports.py
- **Verification**: CONFIRMED - reproduced: `signature_salt()` was 668295752 in a bare process and 1320973723 with `scipy.linalg` imported first.
- **Problem**: `host_signature` lists every BLAS / OpenMP library loaded at that moment (lines 66-72), and the salt is computed when the consumer module is imported. It therefore encodes import order, and the entry's code_version differs between processes on one machine.
- **Failure scenario**: The tuning CLI imports the package in one order and measures. The application imports scipy or sklearn first, gets another code_version, treats the stored entry as stale and answers with the fallback. These specs have `sweep_at_fit=False`, so nothing ever corrects it, and there is no warning.
- **Suggested fix**: Key on facts that do not depend on import order: core counts plus the configured thread limits (numba threads, OMP / MKL / OPENBLAS variables), or the pool of a library the forms declare they use. Regression test: the salt is equal before and after importing a second BLAS user.

### KTC-23 (P2) block_size_for returns the default width even when max_width is smaller - src/pyutilz/performance/gpu_hw_launch.py:476-477
- **Disposition**: RESOLVED - fixed in c77f27c: the answer never exceeds max_width; test tests/test_gpu_launch_props.py
- **Verification**: CONFIRMED - reproduced with fake device properties: `max_width=16` returned 256, and so did `dyn_smem=60000, max_width=128`.
- **Problem**: When no candidate survives, `_block_size_for_uncached` returns `int(default)` (256) without applying `max_width`. The docstring says `max_width` bounds the width 'for a kernel written for at most that many threads'. The same line is reached with no device information.
- **Failure scenario**: A kernel with a fixed per-block array of 128 slots and a large dynamic shared-memory request is launched with 256 threads per block and writes past its array.
- **Suggested fix**: Return `min(default, max_width)` (rounded down to a power of two when `pow2`), and log once when no width is feasible. Regression test: `block_size_for(k, max_width=16) <= 16`.

### KTC-24 (P2) A partly failed GPU probe is persisted as the host fingerprint for 7 days - src/pyutilz/performance/kernel_tuning/cache/cache_base.py:491-499
- **Disposition**: RESOLVED - fixed in 800c7a8: a failed identity probe or a GPU without a name is not written to disk; test tests/test_kernel_cache_fingerprint.py
- **Verification**: CONFIRMED - reproduced: with `_gpu_identity_suffix` raising, the key contained `_dx_`, and after the probe worked again the next (cache-cleared) call still returned the bad key from disk.
- **Problem**: Only `gpu-unknown` is excluded from the disk write (line 498). An identity probe that raises gives `dx`, and a missing name gives `unknown` (line 232); both are written. The docstring (line 463) says 'Only a definite answer is persisted'.
- **Failure scenario**: nvidia-smi times out once while the machine is busy. For a week every process on that host uses a different tuning directory, so all stored tunings are invisible and the kernels are swept again; when the entry expires the new tunings are orphaned in turn.
- **Suggested fix**: Return a completeness flag with the identity and skip the disk write when any part is a placeholder. Regression test: a raising identity probe leaves no entry in the fingerprint file.

### KTC-25 (P3) A retune or eviction in the same process does not change a settled decision - src/pyutilz/performance/kernel_tuning/registry.py:243-247
- **Disposition**: RESOLVED - fixed in af2b293: a write or eviction in this process drops the settled decisions; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced: after an in-process `update` from `gpu` to `cpu`, `choose(n=1)` still returned `gpu` while `lookup` returned `cpu`.
- **Problem**: `_choice_cache` holds settled answers for the process life. The pending memo is checked against `_write_epoch()` (line 212), but the settled memo is not.
- **Failure scenario**: A service that calls `tune_spec` or `evict` in-process keeps dispatching to the old backend until it restarts.
- **Suggested fix**: Store the write epoch with the settled answer, or clear the memo when it moves. Regression test: as above.

### KTC-26 (P3) occupancy_aware_block_size accepts max_threads above the device limit and may exceed or misalign it in the fallback - src/pyutilz/system/gpu_dispatch.py:646-647
- **Disposition**: RESOLVED - fixed in ee6bdb7: max_threads is clamped to the device limit and fallback widths respect the limits and powers of two; test tests/test_gpu_probe_and_width.py
- **Verification**: CONFIRMED - reproduced with synthetic caps: `max_threads=2048` on a device with `max_threads_per_block` 1024 returned 2048; `max_threads=16` returned 32; `min_threads=48` without caps returned 48 with `power_of_two=True`.
- **Problem**: `_search_ceiling` returns the caller's value without clamping it to the stated device limit, and the two fallbacks (lines 738-739 and 754-756) return `max(min_threads, warp)`, ignoring `max_threads` and `power_of_two`.
- **Failure scenario**: A kernel compiled for up to 2048 threads is launched on a card limited to 1024 and fails with an invalid block size. A tree reduction launched with 48 threads silently drops elements, the exact failure the docstring warns about.
- **Suggested fix**: Clamp to `min(max_threads, stated)` when stated is positive, and round the fallback width. Regression test: the three calls above in tests/test_gpu_occupancy.py.

### KTC-27 (P3) time_backend ranks a backend on its surviving threads when some of them raise - src/pyutilz/performance/kernel_tuning/benchmark.py:262-269
- **Disposition**: RESOLVED - fixed in ebfa25b: one failed thread makes the whole measurement inf; test tests/test_misc_small_fixes.py
- **Verification**: CONFIRMED - reproduced: with concurrency 4 and all but a few calls raising MemoryError the result was 0.0047 ms, while the same failure with concurrency 1 gives inf.
- **Problem**: An exception inside a worker thread never reaches the `except` at line 270. The thread's samples are simply missing and the median is taken over the rest.
- **Failure scenario**: A GPU variant that runs out of memory when four threads launch it is measured on the one that fitted and wins the sweep. The fit then hits the OOM. This is the concurrent half of the per-variant isolation item in 2026-07-21_full-audit/11.
- **Suggested fix**: Collect exceptions per thread and return inf (with the same warning) if any thread failed. Regression test: a backend that raises on its later calls with concurrency 4 returns inf.

### KTC-28 (P3) _atomic_write_json raises and leaves a temp file on anything but OSError - src/pyutilz/performance/kernel_tuning/cache/cache_persistence.py:74-83
- **Disposition**: RESOLVED - fixed in 03350f2: the payload is serialised before a file is made, and a folder that cannot be made is reported like any other failed write (tests/performance/kernel_tuning/test_cache_persistence.py::TestAtomicWrite).
- **Verification**: CONFIRMED - reproduced: a payload with a non-JSON value raised TypeError and left `x.json.<pid>.<rand>.tmp` behind.
- **Problem**: `dumps` runs inside the open file, and only OSError is handled and cleaned up. `os.makedirs` at line 74 is outside the `try`, so an unwritable cache directory raises too, although the docstring says a failed cache write 'must never break dispatch'.
- **Failure scenario**: A tuner returns a region with a numpy scalar, or the cache volume is read-only: `update()` raises, and the temp files are never collected because the readers and GC match only `*.json`.
- **Suggested fix**: Serialise before opening the file, move `makedirs` into the `try`, and clean up in a `finally`. Regression test: both cases.

### KTC-29 (P3) HostRoute keeps one log-memo entry per distinct size for ever - src/pyutilz/performance/kernel_tuning/host_routing.py:103-108
- **Disposition**: RESOLVED - fixed in c77f27c: the log memo is bounded; test tests/test_gpu_launch_props.py
- **Verification**: CONFIRMED - by reading: `_remember` stores every key and nothing removes any.
- **Problem**: `_seen` is an unbounded dict keyed by the sorted dims. It is the same defect as 2026-07-21_audit-round2/05 (`TunerSpec._choice_cache` grows unbounded), which was fixed there with a 1024-entry bound but not here.
- **Failure scenario**: A long-running service that routes on `n_samples` grows one entry per distinct size for each route.
- **Suggested fix**: Clear or trim the memo at the same bound. Regression test: 2000 distinct sizes leave at most 1024 entries.

### KTC-30 (P3) device_props can hand one thread another GPU's limits - src/pyutilz/performance/gpu_hw_launch.py:74-77
- **Disposition**: RESOLVED - fixed in c77f27c: properties are kept per device and read under the lock; test tests/test_gpu_launch_props.py
- **Verification**: PLAUSIBLE - by reading; the window is a few bytecodes and needs two threads on two GPU models.
- **Problem**: `_cached_props_serve(cur)` tests `_DEV_PROPS_ID`, and the fast path then returns the global `_DEV_PROPS` in a second read without the lock. `_device_props_uncached` also assigns the two globals one after the other (lines 135-136).
- **Failure scenario**: Thread A (device 0) passes the check, thread B (device 1) replaces the globals, and A sizes its launch with device 1's limits. Threads that alternate also re-probe on every switch, because only one device is kept.
- **Suggested fix**: Cache per device id in one dict (`{id: props}`) and return the looked-up value. Regression test: two fake devices, each queried once, both answered from the cache.

### KTC-31 (P3) A GPU whose load GPUtil reports as NaN is skipped by the retune and counted as idle by the busy check - src/pyutilz/performance/kernel_tuning/registry.py:588
- **Disposition**: RESOLVED - fixed in af2b293: an unreported (NaN) load counts as free, with one warning; test tests/test_kernel_tuning_retune.py
- **Verification**: CONFIRMED - reproduced with a NaN load: `_pick_least_loaded_device([0], 1, 0)` returned None, and `hardware_busy(0.5, check_cpu=False)` returned False.
- **Problem**: `load <= 0.8` is False for NaN, so the device is never available. `g.load > thr` (benchmark.py:92) is also False, so the opposite conclusion is drawn there. GPUtil returns NaN when nvidia-smi prints N/A for utilization.
- **Failure scenario**: On cards that do not report utilization, `retune_all` waits through every retry and then skips all GPU specs with 'No available device'.
- **Suggested fix**: Treat a NaN load as unknown in both places: usable for the retune, with one warning. Regression test: a NaN load selects the device.

### KTC-32 (P3) Normal conditions are logged as WARNING on every fingerprint computation - src/pyutilz/performance/kernel_tuning/cache/cache_base.py:253 and 378-379
- **Disposition**: RESOLVED - fixed in 800c7a8: a missing distribution and a first start are logged at debug; test tests/test_kernel_cache_fingerprint.py
- **Verification**: CONFIRMED - observed in every reproduction run: `distribution cupy version unavailable`, `distribution cupy-cuda11x version unavailable`, and `hardware fingerprint file unreadable, entries discarded: FileNotFoundError` on a first start.
- **Problem**: `_dist_version` tries several distribution names and `_one_dist_version` warns for each one that is not installed, although one of them is. `_load_hw_fp_entries` calls a file that does not exist yet 'unreadable'.
- **Failure scenario**: A correct install prints several warnings per process, which hides the real ones (a failed probe is logged at the same level).
- **Suggested fix**: Catch PackageNotFoundError and FileNotFoundError separately and log them at debug. Regression test: a clean first start emits no WARNING.
