"""Parallelism helpers: workload chunking/distribution across workers, joblib/multiprocessing wrappers, and memory-mapped array support."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import threading
from typing import Any, Callable, Iterator, List, Optional, Sequence, Sized, Union

import numpy as np

import heapq
import psutil
import pandas as pd
import warnings
import weakref
import atexit
import shutil
from multiprocessing.pool import ThreadPool
from multiprocessing import Pool
from joblib import Parallel, parallel_backend

# Module-level tracking of temporary directories for cleanup
_TEMP_DIRS: List[Any] = []
# Single shared directory for every mem_map_array() mapping in this process (see that function).
_MEM_MAP_DIR: Optional[str] = None
_MEM_MAP_DIR_LOCK = threading.Lock()

_MEM_MAP_PREFIX = "pyutilz_memmap_"
# The maps handed out. Windows cannot delete a file that is still mapped, so the exit handler closes them first.
_MEM_MAPS: "List[weakref.ref[Any]]" = []


def _close_mem_maps() -> None:
    """Unmap every array of :func:`mem_map_array` that is still alive."""
    for reference in _MEM_MAPS:
        mapping = getattr(reference(), "_mmap", None)
        if mapping is not None:
            try:
                mapping.close()
            except (BufferError, OSError) as e:
                logger.warning("Could not unmap a memory-mapped array: %s", e)  # audit-exempt: unthrottled_hot_loop_log -- at most one per map, at exit
    _MEM_MAPS.clear()


def _remove_stale_mem_map_dirs() -> None:
    """Remove the directories of earlier processes that ended without cleaning up (killed, or crashed)."""
    root = tempfile.gettempdir()
    for name in os.listdir(root):
        pid = name[len(_MEM_MAP_PREFIX) :].split("_")[0] if name.startswith(_MEM_MAP_PREFIX) else ""
        if pid.isdigit() and not psutil.pid_exists(int(pid)):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)  # tmp-path-ok: a name that os.listdir returned, nothing is created under it


@atexit.register
def _cleanup_temp_dirs():
    """Clean up temporary directories created by mem_map_array on program exit."""
    _close_mem_maps()
    for temp_dir in _TEMP_DIRS:
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
                if os.path.exists(temp_dir):
                    logger.warning("Temp directory %s could not be removed: a file in it is still in use", temp_dir)  # audit-exempt: unthrottled_hot_loop_log -- one per directory, at exit
        except Exception as e:  # noqa: PERF203 -- per-iteration fault isolation is intentional (one dir failing to clean shouldn't skip the rest)
            logger.warning("Failed to cleanup temp directory %s: %s", temp_dir, e)  # audit-exempt: unthrottled_hot_loop_log -- one warning per temp directory that fails to clean up, bounded by directories created
import contextlib

import os
import tempfile
from joblib import load, dump

from pyutilz.system.system import tqdmu  # noqa: F401 -- re-exported historically from this module


def split_list_into_chunks(the_list: list, chunk_size: int) -> Iterator[list]:
    """
    >>> list(split_list_into_chunks(list(range(10)),3))
    [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]

    Args:
        the_list: list to split.
        chunk_size: maximum number of items per chunk.

    Yields:
        list: Successive slices of ``the_list``, each holding at most ``chunk_size`` items.

    Raises:
        ValueError: ``chunk_size < 1``. A negative size used to yield NOTHING at all, so the caller
            silently processed no data; the sibling ``split_list_into_nchunks_indices`` already
            raises for the same input.
    """
    if chunk_size < 1:
        raise ValueError(f"split_list_into_chunks: chunk_size must be >= 1, got {chunk_size}")
    for left, r in split_list_into_chunks_indices(the_list, chunk_size):
        yield the_list[left:r]


def split_list_into_chunks_indices(the_list: list, chunk_size: int) -> Iterator[tuple]:
    """Yield ``(left, right)`` index bounds of ``the_list`` split into ``chunk_size``-sized chunks.

    >>> list(split_list_into_chunks_indices(list(range(10)), 3))
    [(0, 3), (3, 6), (6, 9), (9, 10)]

    Args:
        the_list: list whose indices are split.
        chunk_size: maximum number of items per chunk.

    Yields:
        tuple: ``(left, right)`` index pair bounding each chunk; ``right`` is exclusive.

    Raises:
        ValueError: ``chunk_size < 1``, same contract as the value-returning sibling.
    """
    if chunk_size < 1:
        raise ValueError(f"split_list_into_chunks_indices: chunk_size must be >= 1, got {chunk_size}")
    t = len(the_list)
    for left in range(0, t, chunk_size):
        yield left, min(left + chunk_size, t)


def split_list_into_nchunks_indices(the_list: list, nchunks: int) -> Iterator[tuple]:
    """
    >>> list(split_list_into_nchunks_indices(list(range(10)),3))
    [(0, 3), (3, 6), (6, 10)]
    """
    total_length = len(the_list)
    if nchunks <= 0:
        raise ValueError(f"split_list_into_nchunks_indices: nchunks must be >= 1, got {nchunks}")
    # More chunks than items would make step == 0, silently yielding nchunks-1 empty bands and one
    # band holding the whole list -- a silent collapse of parallelism with no diagnostic.
    nchunks = max(1, min(nchunks, total_length))
    step = total_length // nchunks
    for chunk in range(nchunks):
        if chunk == nchunks - 1:
            left = step * chunk
            r = total_length

            yield left, r
        else:
            yield step * chunk, (chunk + 1) * step


def split_array(arr: Sized, step: int) -> list:
    """
    Returns list of (a,b) tuples of array split into chunks using certain step size.
    >>> split_array(np.random.uniform(0,1,5477),step=1000)
    [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 5477)]

    Args:
        arr: array-like whose length is split.
        step: number of items per chunk.

    Returns:
        List of ``(left, right)`` index tuples covering ``arr``.

    Raises:
        ValueError: ``step < 1`` (was an ``assert``, which ``python -O`` strips, leaving an infinite loop for step 0).
    """
    if step < 1:
        raise ValueError(f"split_array: step must be >= 1, got {step}")
    return list(split_list_into_chunks_indices(arr, step))  # type: ignore[arg-type]  # only len() is used


def distribute_work(workload: Sequence, n_jobs: Optional[int] = None, nworkers: Optional[int] = None) -> tuple:
    """Distribute array workload into ``n_jobs`` chunks of approximately same total size.

    ``nworkers`` is a deprecated alias for ``n_jobs`` (kept for backward compatibility) -- this
    module had three different spellings for "degree of parallelism" (``n_jobs``/``n_cores``/
    ``nworkers``) across its three parallel-dispatch functions; ``n_jobs`` (matching the joblib
    convention :func:`parallel_run` already follows) is now the standard name everywhere.
    """
    if nworkers is not None:
        warnings.warn(
            "distribute_work's `nworkers` parameter is deprecated; use `n_jobs` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if n_jobs is None:
            n_jobs = nworkers
    if n_jobs is None:
        raise TypeError("distribute_work() missing required argument: 'n_jobs' (or deprecated 'nworkers')")
    if n_jobs <= 0:
        n_jobs = cpu_count_physical()
    # numpy integers of 32 bits wrap around when file sizes are added up: add plain numbers
    sizes = [size.item() if isinstance(size, np.generic) else size for size in workload]
    planned_work_per_worker: List[List[Any]] = [[] for _ in range(n_jobs)]
    workload_indices_per_worker: List[List[Any]] = [[] for _ in range(n_jobs)]
    totals = [(0, i) for i in range(n_jobs)]
    heapq.heapify(totals)
    # Largest-first (LPT): greedy least-loaded assignment in INPUT order can leave the slowest worker at ~2x the ideal
    # load; in descending order it is bounded by 4/3 of optimal. The sort is stable, so equal sizes keep input order.
    assigned: List[List[int]] = [[] for _ in range(n_jobs)]
    for i in sorted(range(len(sizes)), key=lambda j: -sizes[j]):
        total, index = heapq.heappop(totals)
        assigned[index].append(i)
        heapq.heappush(totals, (total + sizes[i], index))
    # Each worker's items are returned in input order, as before.
    for index, idxs in enumerate(assigned):
        idxs.sort()
        workload_indices_per_worker[index].extend(idxs)
        planned_work_per_worker[index].extend(workload[i] for i in idxs)
    return planned_work_per_worker, workload_indices_per_worker


def cpu_count_physical(fallback: int = 1) -> int:
    """Return the number of physical (non-logical) CPU cores via psutil.

    Thin wrapper so callers don't hard-code ``psutil.cpu_count(logical=False)`` and can rely on a
    non-``None`` result (psutil may return ``None`` on platforms without the info — e.g. restricted
    containers). Prefer this over ``joblib.cpu_count(only_physical_cores=True)``: joblib re-reads
    ``cpuinfo`` on every call and its physical-core detection is lossy in some hypervisor setups.
    """
    count = psutil.cpu_count(logical=False)
    return count if count and count > 0 else fallback


def parallel_run(
    jobslist: Sequence, n_jobs: int = -1, backend: Optional[str] = None, max_nbytes: int = 50_000, prefer_real_cores: bool = True, verbose: int = 0, **parallel_kwargs
) -> Any:
    """Runs function in parallel using the joblib package with flexible backend (including Dask)."""
    if n_jobs <= 0 and prefer_real_cores:
        n_jobs = cpu_count_physical()
    ctx_mgr = parallel_backend(backend) if (backend and "dask" in backend) else contextlib.nullcontext()
    with ctx_mgr:
        return Parallel(n_jobs=n_jobs, backend=None if (backend and "dask" in backend) else backend, max_nbytes=max_nbytes, verbose=verbose, **parallel_kwargs)(
            jobslist
        )


def applyfunc_parallel(
    iterable: list,
    func: Callable,
    n_jobs: Optional[int] = None,
    return_dataframe: bool = True,
    logical: bool = False,
    initializer: Optional[Callable[..., Any]] = None,
    initargs: Sequence[Any] = (),
    use_threads: bool = False,
    n_cores: Optional[int] = None,
) -> Union[list, pd.DataFrame]:
    """Runs function in parallel using the multiprocessing Pool.

    Returns a ``pd.DataFrame`` (via ``pd.concat``) when ``return_dataframe=True`` (the default),
    or a bare ``list`` of per-chunk results when ``return_dataframe=False``. The results used to be
    wrapped in a ``tqdmu(...)`` progress bar over an ALREADY-COMPLETE list -- the bar could never
    progress, was never closed, and the "list" the docstring promised was a ``tqdm`` object on which
    ``len()``/indexing raised.

    ``n_cores`` is a deprecated alias for ``n_jobs`` (kept for backward compatibility) -- see
    :func:`distribute_work`'s docstring for why ``n_jobs`` is now this module's standard name.
    """
    if n_cores is not None:
        warnings.warn(
            "applyfunc_parallel's `n_cores` parameter is deprecated; use `n_jobs` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if n_jobs is None:
            n_jobs = n_cores
    if not iterable:
        # An empty work list is the natural no-op, but Pool(processes=0) rejects it outright.
        return pd.DataFrame() if return_dataframe else []
    if n_jobs is None or n_jobs <= 0:  # 0 and -1 ask for all the cores, as in parallel_run
        detected = psutil.cpu_count(logical=logical)
        n_jobs = max(1, min(detected if detected and detected > 0 else 1, len(iterable)))
    fname = getattr(func, "__name__", "function")

    logger.info("Applying of %s started, n_jobs=%s, nchunks=%s...", fname, n_jobs, len(iterable))

    if use_threads:
        with ThreadPool(
            processes=n_jobs,
            initializer=initializer,
            initargs=initargs,
        ) as pool:
            res = list(pool.starmap(func, iterable))
    else:

        with Pool(
            processes=n_jobs,
            initializer=initializer,
            initargs=initargs,
        ) as pool:
            res = list(pool.starmap(func, iterable))

    logger.info("Function applied.")

    if return_dataframe:
        res = pd.concat(res, ignore_index=True)
        logger.info("Results Concatenated.")
    return res


def set_tf_gpu(gpu: int) -> None:
    """Restrict TensorFlow's visible GPUs to a single physical device, selected by index."""
    import tensorflow as tf

    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        if not 0 <= gpu < len(gpus):
            logger.error("Requested GPU index %s is out of range for %s available GPU(s)", gpu, len(gpus))
            return
        try:
            tf.config.experimental.set_visible_devices(gpus[gpu], "GPU")
            logical_gpus = tf.config.experimental.list_logical_devices("GPU")
            logger.info("%s Physical GPUs, %s Logical GPU", len(gpus), len(logical_gpus))
        except RuntimeError as e:
            # Visible devices must be set before GPUs have been initialized
            logger.error(e)


def mem_map_array(obj: np.ndarray, file_name: str, mmap_mode: str = "r") -> object:
    """Maps a numpy array to memory.

    All calls share ONE process-wide temp directory, keyed by ``file_name`` inside it: a fresh
    ``mkdtemp()`` per call meant N calls held N full serialized copies of the data on disk until
    process exit (a 20-fold CV over a 4 GB array left 80 GB behind). Re-using ``file_name``
    therefore overwrites the previous mapping of that name -- pass distinct names for arrays that
    must coexist.

    Note: The shared directory is cleaned up on program exit via an atexit handler.
    """
    global _MEM_MAP_DIR
    with _MEM_MAP_DIR_LOCK:
        if _MEM_MAP_DIR is None or not os.path.isdir(_MEM_MAP_DIR):
            _remove_stale_mem_map_dirs()
            _MEM_MAP_DIR = tempfile.mkdtemp(prefix=f"{_MEM_MAP_PREFIX}{os.getpid()}_")
            _TEMP_DIRS.append(_MEM_MAP_DIR)
            logger.info("mem_map_array: created memory-mapping directory %s", _MEM_MAP_DIR)
        temp_folder = _MEM_MAP_DIR

    filename = os.path.join(temp_folder, f"{file_name}.mmap")
    # No exists() check first: another caller could remove the file between the two calls (audit C-04).
    with contextlib.suppress(FileNotFoundError):
        os.unlink(filename)
    _ = dump(obj, filename)
    memmaped = load(filename, mmap_mode=mmap_mode)
    if isinstance(memmaped, np.memmap):
        _MEM_MAPS.append(weakref.ref(memmaped))
    return memmaped
