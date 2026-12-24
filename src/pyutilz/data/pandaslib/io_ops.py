"""Dataframe IO helpers: load/read, concat-and-flush, multi-file merging and
pyarrow parquet reads.

Split out of the historical flat ``pyutilz.data.pandaslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

import contextlib
import shutil
import tempfile

from pyutilz.core.atomic_write import put_in_place
from pyutilz.core.safe_pickle import PickleVerificationError, verify_sidecar, write_sidecar

import gc
import os
import pandas as pd
import glob
from os.path import join
from ._common import tqdmu, logger

# PROJECT IDIOM for a re-export package's submodules (see also pyutilz/text/strings/_logproxy.py,
# which applies the same rule through a dedicated proxy object):
#   `import <parent> as _facade`   -- ALLOWED, and load-bearing.
#   `from <parent> import <name>`  -- FORBIDDEN at module top level.
# A re-export package's __init__ imports its submodules, so a submodule importing the parent back is
# a genuine cycle. Plain `import x` binds the PARTIALLY-INITIALISED sys.modules entry and defers every
# attribute lookup to call time, so it survives; `from x import name` needs the name to exist at import
# time and raises "cannot import name ... (most likely due to a circular import)". Deferring the lookup
# is also what makes the name patchable: a test setting `pyutilz.data.pandaslib.HAS_IPYTHON` is seen here,
# where a from-import would have snapshotted the original value. tests/test_meta/test_reexport_package_idiom.py
# enforces this mechanically.
import pyutilz.data.pandaslib as _facade  # patchable-name indirection (see below)

from .dtypes import optimize_dtypes, get_df_memory_consumption
from typing import Any, Callable, List, Optional, Tuple

_SIDECAR = ".sha256"  # the checksum file that pyutilz.core.safe_pickle keeps beside a pickle


def _read_pickle(fpath: str) -> Any:
    """``pd.read_pickle``, refused when a ``.sha256`` file beside the pickle says that its content is another one."""
    if os.path.isfile(f"{fpath}{_SIDECAR}") and not verify_sidecar(os.fspath(fpath)):
        raise PickleVerificationError(
            f"refusing to unpickle {str(fpath)!r}: it does not match its {_SIDECAR} file. "
            "If the file is yours and was written again since, run pyutilz.core.safe_pickle.write_sidecar(path)."
        )
    return pd.read_pickle(fpath)  # deserialize-ok: the caller names the file and vouches for it (see the docstrings)  # nosec B301


def _write_frame(df: pd.DataFrame, path: str, write_fcn: str) -> None:
    """Write ``df`` to ``path`` with ``df.<write_fcn>`` so that a write that fails halfway (a full disk) leaves the old file as it was.

    The file is written under its own name in a hidden folder beside it, because pandas reads the format from the name, and then moved into place.
    """
    if os.path.islink(path):
        path = os.path.realpath(path)  # replace the file, not the link to it
    folder, name = os.path.split(path)
    staging = tempfile.mkdtemp(prefix=".", dir=folder or os.curdir)
    try:
        getattr(df, write_fcn)(join(staging, name))
        put_in_place(join(staging, name), path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if os.path.isfile(f"{path}{_SIDECAR}"):
        write_sidecar(path)


def load_df(fpath: str, tail: int) -> pd.DataFrame:
    """
    Load a pickled dataframe from ``fpath``, optionally keeping only the last ``tail`` rows.

    Unpickling runs code from the file, so load only files you trust. A file that has a ``.sha256`` companion
    (see :mod:`pyutilz.core.safe_pickle`) and does not match it raises ``PickleVerificationError``.

    Args:
        fpath: path to the pickled dataframe file.
        tail: if a positive int, the dataframe is truncated to its last ``tail`` rows; falsy/None leaves it untouched.

    Returns:
        the loaded dataframe, truncated to its last ``tail`` rows when ``tail`` is a positive int.
    """
    logger.info("Loading data from file %s...", fpath)

    df = _read_pickle(fpath)
    if tail is not None:
        if tail > 0:
            logger.info("Limiting to last %s responses", tail)
            df = df.tail(tail)
    return df


def concat_and_flush_df_list(
    lst: list,
    file_name: str,
    to_csv: bool = False,
    csv_cols: Optional[list] = None,
    write_fcn: str = "to_pickle",
    write_extension: str = "pckl",
    set_index: Optional[str] = None,
    ignore_index: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Concatenate all dataframes in ``lst`` into one, clear ``lst`` in place to free memory, then write and return the result.

    If ``to_csv`` is True the joined dataframe is written as CSV (header+overwrite when ``csv_cols`` is None,
    else appending only ``csv_cols`` without header); otherwise it is optionally indexed by ``set_index`` and
    written via ``getattr(joined_df, write_fcn)`` to ``f"{file_name}.{write_extension}"``; an earlier file of that name
    stays whole until the new one is complete. Returns None if ``lst`` is empty.

    ``ignore_index`` defaults to True, which DISCARDS whatever index the input frames carried and replaces
    it with a fresh RangeIndex -- an index that was not also a column (a timestamp index, an entity id) is
    unrecoverable afterwards, and ``set_index`` cannot bring it back because it can only promote a column.
    Pass False to keep the inputs' index labels in the concatenated result and in the written file.
    """
    if len(lst) > 0:
        joined_df = pd.concat(lst, axis=0, ignore_index=ignore_index)
        lst.clear()
        gc.collect()
        if to_csv:
            if csv_cols is None:
                _write_frame(joined_df, f"{file_name}.csv", "to_csv")
            else:
                joined_df[csv_cols].to_csv(f"{file_name}.csv", mode="a", header=False)
            return joined_df
        else:
            if set_index:
                joined_df = joined_df.set_index(set_index)
            _write_frame(joined_df, f"{file_name}.{write_extension}", write_fcn)
            return joined_df
    return None


def _optimize_and_maybe_resave(
    tmp_df: pd.DataFrame,
    filename: str,
    old_size: float,
    write_fcn: str,
    write_extension: str,
    save_on_successful_optimization: bool,
    min_size_improvement_percent: float,
    min_size_improvement: float,
) -> pd.DataFrame:
    """Dtype-optimize ``tmp_df``, re-saving the source file if the size shrink passes the thresholds."""
    tmp_df = optimize_dtypes(tmp_df)
    gc.collect()
    new_size = get_df_memory_consumption(tmp_df, deep=True) / 1024**3
    logger.info("After optimization, %s got size %.1f Gb", filename, new_size)

    if save_on_successful_optimization:
        if new_size <= old_size * (1 - min_size_improvement_percent) or old_size - new_size >= min_size_improvement:
            logger.info("Re-saving file %s due to lower size", filename)
            suffix = f".{write_extension}"
            _write_frame(tmp_df, filename if filename.endswith(suffix) else f"{os.path.splitext(filename)[0]}{suffix}", write_fcn)
    return tmp_df


def _add_sentinel_column(tmp_df: pd.DataFrame, filename: str, sentinel_field: str, sentinel_fcn: Optional[Callable]) -> None:
    """Add a column named ``sentinel_field`` (suffixed until unique) holding the source filename or ``sentinel_fcn(filename)``.

    Modifies ``tmp_df`` in place: the frame is the per-file one its caller just read, not a user-supplied input.
    """
    # Use local copy to avoid mutation persisting across files
    current_sentinel = sentinel_field
    while current_sentinel in tmp_df:
        logger.warning(f"Sentinel field {current_sentinel} was already in the frame {filename}")  # audit-exempt: unthrottled_hot_loop_log -- per sentinel collision, which is typically zero or one per call
        current_sentinel += "1"

    fname_part = os.path.basename(filename)
    if sentinel_fcn:
        tmp_df[current_sentinel] = sentinel_fcn(fname_part)
    else:
        tmp_df[current_sentinel] = fname_part


def _list_sources(folder: str, template: str, exclude: Optional[str], joint_path: Optional[str]) -> Tuple[List[str], bool]:
    """The files to merge, sorted by name because a file system may list them in any order, and whether ``joint_path`` is there too.

    ``exclude`` is looked for in the part of the path below ``folder``. Checksum files are not sources. A warning says why there is nothing to merge.
    """
    root = join(os.path.normpath(folder), "")
    joint = os.stat(joint_path) if joint_path and os.path.exists(joint_path) else None
    names, has_joint, left_out = [], False, 0
    for filename in sorted(glob.glob(join(glob.escape(folder) if os.path.isdir(folder) else folder, template))):
        path = os.path.normpath(filename)
        if filename.endswith(_SIDECAR):
            continue
        if exclude and exclude in (path[len(root) :] if path.startswith(root) else path):
            left_out += 1
            continue
        if joint is not None and os.path.samestat(os.stat(filename), joint):
            has_joint = True
        else:
            names.append(filename)
    if not names and not has_joint:
        reason = f"all {left_out} that match {template!r} are left out by exclude={exclude!r}" if left_out else f"none matches {template!r}"
        logger.warning("No file to merge in %s: %s", folder, reason)
    return names, has_joint


def _read_joint_file(joint_path: str, read_fcn: str, write_fcn: str) -> pd.DataFrame:
    """The rows that earlier calls merged, with the columns they had: an index that ``set_index`` made is a column again."""
    if read_fcn == "read_pickle":
        df = _read_pickle(joint_path)
    else:
        # A text file or a sheet holds the index as its first column.
        df = getattr(pd, read_fcn)(joint_path, **({"index_col": 0} if write_fcn in ("to_csv", "to_excel") else {}))
    return df if all(name is None for name in df.index.names) else df.reset_index()


def _collect_frames(
    folder: str,
    template: str,
    max_files: int,
    exclude: Optional[str],
    read_fcn: str,
    optimize: bool,
    save_on_successful_optimization: bool,
    min_size_improvement_percent: float,
    min_size_improvement: float,
    write_fcn: str,
    write_extension: str,
    sentinel_field: Optional[str],
    sentinel_fcn: Optional[Callable],
    joint_path: Optional[str] = None,
) -> Tuple[list, list]:
    """Read matching files (in the order of their names, up to ``max_files``) and return their frames plus the file names they came from.

    When ``joint_path``, the file the merge will be written to, matches too, its rows come first, as they are. It is not a source: its name is not returned.
    """
    lst: list = []
    fnames, has_joint = _list_sources(folder, template, exclude, joint_path)
    fnames = fnames[:max_files]
    if has_joint and joint_path:
        joint_df = _read_joint_file(joint_path, read_fcn, write_fcn)
        logger.info("Merging into %s, which has %s rows", joint_path, len(joint_df))
        if sentinel_field and sentinel_field not in joint_df:
            _add_sentinel_column(joint_df, joint_path, sentinel_field, sentinel_fcn)
        lst.append(joint_df)
    for filename in tqdmu(fnames):
        tmp_df = _read_pickle(filename) if read_fcn == "read_pickle" else getattr(pd, read_fcn)(filename)

        # deep=True (byte-accurate for object/string columns) is what the resave-trigger comparison in
        # _optimize_and_maybe_resave needs: a shallow memory_usage() undercounts object-dtype columns by
        # 30x+. Deep accounting visits every object cell (~0.3-1 s per 1M-row string frame), so it is paid
        # only when the optimisation decision actually uses it; the plain log line uses the shallow figure.
        if optimize:
            old_size = get_df_memory_consumption(tmp_df, deep=True) / 1024**3
        else:
            old_size = get_df_memory_consumption(tmp_df, deep=False) / 1024**3
        logger.info("Merging %s with %s rows of size %.1f Gb", filename, len(tmp_df), old_size)

        if optimize:
            tmp_df = _optimize_and_maybe_resave(
                tmp_df, filename, old_size, write_fcn, write_extension, save_on_successful_optimization, min_size_improvement_percent, min_size_improvement
            )

        if sentinel_field:
            _add_sentinel_column(tmp_df, filename, sentinel_field, sentinel_fcn)

        lst.append(tmp_df)
        del tmp_df
    return lst, fnames


def _try_remove_source(filename: str) -> bool:
    """Remove one already-concatenated source file and its checksum file. False, with a warning, when it stays on disk (permissions, in use)."""
    try:
        os.remove(filename)
    except Exception as e:  # nosec B110 - best-effort cleanup of already-concatenated source files; the caller reports what stayed behind
        logger.warning("Failed to remove source file %s after concat: %s", filename, e)
        return False
    with contextlib.suppress(OSError):
        os.remove(f"{filename}{_SIDECAR}")  # left alone, it would refuse the next file of this name
    return True


def _flush_and_cleanup(
    lst: list,
    fnames: list,
    joint_file_name: str,
    write_fcn: str,
    write_extension: str,
    set_index: Optional[str],
    delete_after: bool,
) -> Optional[pd.DataFrame]:
    """Concatenate and flush ``lst`` to ``joint_file_name``, then optionally delete the source files.

    A failed concat-and-flush is re-raised: the caller must not be able to read a write failure as "nothing merged".
    A failed source-file removal is not fatal (the merged result exists), but it is logged at WARNING with the count
    of files left behind.
    """
    res = _facade.concat_and_flush_df_list(lst, file_name=joint_file_name, write_fcn=write_fcn, write_extension=write_extension, set_index=set_index)
    if res is not None:
        logger.info("Final df size (%s rows)", len(res))
    if delete_after:
        left_behind = [filename for filename in fnames if not _try_remove_source(filename)]
        if left_behind:
            logger.warning("%d source file(s) could not be removed after the concat and are still on disk, e.g. %s", len(left_behind), left_behind[0])
    return res


def read_stats_from_multiple_files(
    joint_file_name: str = "joint_features",
    folder: str = "features",
    max_files: int = 250,
    template: str = "*.pckl",
    exclude: Optional[str] = None,
    read_fcn: str = "read_pickle",
    write_fcn: str = "to_pickle",
    write_extension: str = "pckl",
    delete_after: bool = False,
    sentinel_field: Optional[str] = None,
    sentinel_fcn: Optional[Callable] = None,
    set_index: Optional[str] = None,
    optimize: bool = False,
    save_on_successful_optimization: bool = False,
    min_size_improvement_percent: float = 0.05,
    min_size_improvement: float = 5.0,
) -> Optional[pd.DataFrame]:
    """
    Read and merge dataframes from files matching ``template`` in ``folder`` (up to ``max_files``), then flush the merge to disk.

    Files are taken in the order of their names. Each one (read via ``read_fcn``, a ``pandas.read_*`` function, skipping any
    whose path below ``folder`` contains ``exclude``) is optionally dtype-optimized
    via ``optimize_dtypes`` and re-saved with ``write_fcn``/``write_extension`` when the optimization shrinks it by at least
    ``min_size_improvement_percent`` or ``min_size_improvement`` GB (only if ``save_on_successful_optimization``). If
    ``sentinel_field`` is given, a column with that name (auto-suffixed with "1" if already present) is added to each
    frame, holding either the source filename or ``sentinel_fcn(filename)``. Collected frames are merged via
    ``concat_and_flush_df_list`` into ``joint_file_name`` (optionally indexed by ``set_index``); source files are
    deleted afterwards if ``delete_after`` is True. Returns the merged dataframe, or None if nothing was merged.
    A failed concat-and-flush raises; it is never reported as None.

    An existing joint file is overwritten. When it lies in ``folder`` and matches ``template``, its rows come first in the
    new one and it is never deleted, so calls with ``delete_after`` accumulate. Without ``delete_after`` the files it was
    made from are still there and are merged a second time; a warning says so.

    Unpickling runs code from the file, so with ``read_pickle`` merge only files you trust. A file that has a ``.sha256``
    companion (see :mod:`pyutilz.core.safe_pickle`) and does not match it raises ``PickleVerificationError``.
    """
    if not read_fcn.startswith("read_"):
        raise ValueError(f"read_fcn must name a pandas.read_* function, got {read_fcn!r}")
    if max_files is not None and max_files <= 0:
        return None
    joint_path = f"{joint_file_name}.{write_extension}"
    lst, fnames = _collect_frames(
        folder,
        template,
        max_files,
        exclude,
        read_fcn,
        optimize,
        save_on_successful_optimization,
        min_size_improvement_percent,
        min_size_improvement,
        write_fcn,
        write_extension,
        sentinel_field,
        sentinel_fcn,
        joint_path=joint_path,
    )
    if fnames and len(lst) > len(fnames) and not delete_after:
        logger.warning(
            "%s, written by an earlier call, matches the template: its rows are merged again with those of the files it was made from. "
            "Leave it out with `exclude` or write it to another folder.",
            joint_path,
        )
    if len(lst) > 0:
        # A concat-and-flush failure propagates out of _flush_and_cleanup; None here means only "nothing collected".
        return _flush_and_cleanup(lst, fnames, joint_file_name, write_fcn, write_extension, set_index, delete_after)
    return None


def read_parquet_with_pyarrow(path: str, nrows: int) -> pd.DataFrame:
    """
    Read a parquet dataset at ``path`` via pyarrow and return it as a pandas dataframe.

    If ``nrows`` is truthy, only the first ``nrows`` rows are scanned and returned; otherwise the whole dataset is read.
    """
    if _facade.dataset is None:
        raise ImportError("read_parquet_with_pyarrow needs pyarrow: pip install pyutilz[pandas]")
    if nrows:
        df = _facade.dataset(path).scanner().head(nrows).to_pandas()
    else:
        df = _facade.dataset(path).scanner().to_table().to_pandas()

    return df
