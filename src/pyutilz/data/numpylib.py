"""Numpy-based array/vector helper utilities."""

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

from typing import Any

import numpy as np


def get_topk_indices(arr: np.ndarray, k: int = 1, axis: int = -1, highest: bool = True, require_finite: bool = False) -> np.ndarray:
    """Return indices of top-k highest or lowest elements along a given axis.

    Works for arrays of any dimensionality. The result has k entries along `axis`,
    ordered from best to worst (highest-first when highest=True, lowest-first otherwise).

    NaN is never picked as a "highest" value (nor excluded from being "lowest" when there aren't
    enough real values to fill k slots) -- ``np.argpartition``/``np.argsort`` otherwise treat NaN
    as greater than every real number, so an unguarded NaN anywhere in ``arr`` would silently
    outrank the true maximum. A real infinity at the losing end (-inf when highest=True) still ranks above NaN.

    Because every NaN maps to the same sentinel, a slice with fewer than k non-NaN values still
    yields k valid-looking positions, and an ALL-NaN slice yields a position picked arbitrarily by
    ``argpartition`` (a different one for highest=True vs highest=False on the very same data).
    Pass ``require_finite=True`` to get ``-1`` in those slots instead, so a caller can tell
    "nothing was rankable here" apart from a real winner.

    >>> arr = np.array([2., 0., 3.], dtype=np.float32)
    >>> get_topk_indices(arr, k=2, highest=True).tolist()
    [2, 0]
    >>> get_topk_indices(arr, k=2, highest=False).tolist()
    [1, 0]
    """
    arr = np.asarray(arr)
    n = arr.shape[axis]
    if k > n:
        raise ValueError(f"k={k} exceeds array length {n} along axis {axis}")

    if k == 0:
        empty_shape = list(arr.shape)
        empty_shape[axis] = 0
        return np.empty(empty_shape, dtype=np.int64)

    # NaN sorts as +inf under argpartition/argsort's default order; substitute it towards the
    # "worst" end for whichever direction we're ranking so it's never mistaken for a real extreme
    # (only for floating dtypes -- np.isnan raises on integer arrays, which can't hold NaN anyway).
    is_float = np.issubdtype(arr.dtype, np.floating)
    # ...but only when a NaN is actually THERE. The substitution allocates and writes a full copy of
    # the array unconditionally for any floating dtype, and most score vectors are clean; the isnan
    # scan that decides it is strictly cheaper than the copy it avoids (measured k=5, n=10_000:
    # 0.19-0.24 ms unguarded vs 0.07-0.12 ms guarded; the gap narrows to ~1.1-1.3x at n=1_000_000
    # where the scan itself starts to dominate, and never inverts).
    has_nan = bool(np.isnan(arr).any()) if is_float else False

    if k == 1 and not has_nan:
        # argmax/argmin answer this directly. The general pipeline below needs seven array ops
        # (NaN copy, argpartition, take, take_along_axis, argsort, flip, take_along_axis) to find
        # ONE index, and k=1 is the most common request there is -- best model, best split, argmax
        # of a score vector. Measured n=1_000_000 float32: 6.3-8.3 ms -> 2.2-3.5 ms (2.4-2.9x).
        # Restricted to the no-NaN case so the NaN semantics documented above (and ``require_finite``,
        # which must still be able to report an all-NaN slice) stay on the one code path that
        # implements them.
        best = np.argmax(arr, axis=axis) if highest else np.argmin(arr, axis=axis)
        return np.expand_dims(np.asarray(best, dtype=np.int64), axis)

    worst = -np.inf if highest else np.inf
    if has_nan and bool((arr == worst).any()):
        # The stand-in for NaN would tie with these real infinities, and either could be picked. A full sort by "is a NaN" first and by the value
        # second tells them apart; it is slower than the partition below, but such arrays are rare.
        result: np.ndarray = np.take(np.lexsort((-arr if highest else arr, np.isnan(arr)), axis=axis), np.arange(k), axis=axis)
    else:
        result = _topk_by_partition(np.where(np.isnan(arr), worst, arr) if has_nan else arr, k, axis, highest)

    if require_finite and has_nan:
        picked_vals = np.take_along_axis(arr, result, axis=axis)
        result = np.where(np.isnan(picked_vals), np.int64(-1), result)

    return result


def _topk_by_partition(ranking_arr: np.ndarray, k: int, axis: int, highest: bool) -> np.ndarray:
    """The positions of the k best values along ``axis``, best first. ``ranking_arr`` holds no NaN."""
    n = ranking_arr.shape[axis]
    if highest:
        # Partition so the k largest end up in the last k positions along axis.
        part = np.argpartition(ranking_arr, n - k, axis=axis)
        cand = np.take(part, np.arange(n - k, n), axis=axis)
    else:
        part = np.argpartition(ranking_arr, k - 1, axis=axis)
        cand = np.take(part, np.arange(0, k), axis=axis)

    # Reorder the k candidates by their (NaN-substituted) ranking values (argpartition leaves
    # them unordered).
    cand_vals = np.take_along_axis(ranking_arr, cand, axis=axis)
    order = np.argsort(cand_vals, axis=axis)
    if highest:
        order = np.flip(order, axis=axis)
    return np.take_along_axis(cand, order, axis=axis)


def div0(a: Any, b: Any, na_fill: float = np.nan) -> Any:
    """a / b, divide by 0 -> `fill`
    div0( [-1, 0, 1], 0, fill=np.nan) -> [nan nan nan]
    div0( 1, 0, fill=np.inf ) -> inf

    Only positions with a non-finite or exactly-zero DENOMINATOR are replaced. Masking on the
    quotient instead (the previous behavior) also rewrote results that were legitimately infinite
    -- an inf that arrived in ``a`` (a saturation sentinel) or an overflow from a denormal
    denominator -- turning "unbounded" into "missing", which imputation treats very differently.

    Lists and Series are taken as arrays, element by element in their order, whatever the index of a pandas Series says.
    """
    # Arrays first: the quotient of two arrays is a new one that can be written to, that of two pandas Series is read-only on pandas 3.
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.true_divide(a_arr, b_arr)
        bad_denominator = (b_arr == 0) | ~np.isfinite(b_arr)
    if np.ndim(ratio) == 0:
        return na_fill if bool(np.all(bad_denominator)) else ratio
    ratio[np.broadcast_to(bad_denominator, ratio.shape)] = na_fill
    return ratio


def _as_float_if_integer(values: Any) -> np.ndarray:
    """``values`` as an array, integers as float64: in their own type a difference that does not fit (below zero for an unsigned one) wraps around."""
    arr = np.asarray(values)
    return arr.astype(np.float64) if arr.dtype.kind in "iu" else arr


def smart_ratios(a: np.ndarray, b: np.ndarray, span_correction: float = 0.0, na_fill: float = np.nan) -> np.ndarray:
    """Returns (a-b)/(b + span_correction), guarding only against an exactly-zero or non-finite
    denominator (via :func:`div0`).

    ``span_correction`` is NOT computed automatically from the data -- it's a caller-supplied
    constant added to ``b`` only (default 0.0, i.e. no shift). If ``b`` contains values merely
    close to (but not exactly) zero, the ratio can still blow up; pass an explicit
    ``span_correction`` (e.g. derived from ``np.abs(b).max() - b.min()`` or a percentile span of
    ``a``/``b``) to dampen that, matching whatever numeric-stability margin your use case needs.

    Integers of any width are computed in float64.
    """
    a_arr, b_arr = _as_float_if_integer(a), _as_float_if_integer(b)
    return np.asarray(div0(a_arr - b_arr, b_arr + span_correction, na_fill=na_fill))  # np.asarray(): div0 returns Any, so its result is Any
