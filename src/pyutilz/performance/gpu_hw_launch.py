"""Hardware-derived launch geometry for CUDA kernels: threads per block, grid, from the device the kernel runs on.

A block size written as a literal (``kernel((n // 256 + 1,), (256,), args)``) is a number measured on one card and wrong on every other: a 6-SM consumer card and a 100-SM data-centre
card want different geometry, and so does a kernel that uses more registers or shared memory per thread. This module queries the device properties ONCE per device (cached) and derives the
launch parameters from them with the standard CUDA occupancy formula:

  * ``occupancy_block_candidates``: the warp-multiple block sizes that reach a target number of active blocks per SM for a kernel's measured register and shared-memory use. The candidate set
    is hardware-valid on any card, and a tuning-cache sweep can range over it.
  * ``block_size_for(kernel)``: one call that reads ``kernel.num_regs`` / ``kernel.shared_size_bytes`` and returns the block size that keeps the most threads resident.
  * ``fill_grid_1d`` / ``launch_1d``: the grid for a flat 1-D kernel, enough blocks to cover the work and to fill every SM.
  * ``fixed_shared_block_size``: the width for a kernel whose shared memory is fixed per block (a histogram or bitset that does not grow with the width).

Why an analytic occupancy and not the CUDA occupancy API: ``cupy.cuda.runtime`` does not export ``occupancyMaxActiveBlocksPerMultiprocessor`` and ``RawKernel`` has no occupancy method, but it
does expose ``num_regs`` / ``shared_size_bytes`` / ``max_threads_per_block``, and the device attributes give the per-SM limits, so max-active-blocks/SM follows from the formula (the minimum
over the warp-, register-, shared- and block-count limits). Without a device (no cupy, no CUDA) every function degrades to "no hardware information" (an empty dict, an empty list, 0), and the
caller keeps its default.

The derived geometry never changes a kernel's RESULT as long as the kernel is invariant to the launch shape (a grid-stride loop, a sum or order-statistic reduction); a kernel whose shared
arrays are sized by the block at compile time has to pass ``max_width`` (or be written with dynamic shared memory) to stay inside what it was written for.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "block_size_for", "device_fill_blocks", "device_props", "device_resident_threads", "fill_grid_1d", "fixed_shared_block_size", "launch_1d", "launch_device_id", "numba_launchable_with_shared", "numba_opt_in_dynamic_shared", "occupancy_block_candidates",
    "opt_in_dynamic_shared", "shared_bytes_per_block",
]

# Device-property cache: the properties of ONE device, the one whose id is ``_DEV_PROPS_ID`` (None = the id was not
# recorded, e.g. a test that sets ``_DEV_PROPS`` directly). A different current device re-queries, so a host with
# two different cards never hands the first card's limits to the second.
_DEV_PROPS: "dict | None" = None
_DEV_PROPS_ID: "int | None" = None
_DEV_PROPS_LOCK = threading.Lock()
_PROPS_BY_ID: "dict[int, dict]" = {}  # every device probed so far, so that threads on two cards do not re-probe at each switch
# ``_DEV_PROPS_ID`` after a probe that could not even read the device id: the empty result then stands only while no device is readable, and the
# first readable device re-queries (a probe during a CUDA hiccup, or under a cupy stand-in, must not blank the limits for the rest of the process).
_NO_DEVICE_ID = -1


_DEVICE_ERROR_LOGGED = False


def _cupy_device_id() -> "int | None":
    """Id of the current cupy device, or ``None`` when cupy is not installed or CUDA cannot be queried (a CUDA failure is logged once)."""
    global _DEVICE_ERROR_LOGGED
    try:
        import cupy as cp
    except ImportError:  # best-effort: a host without cupy has no device to ask, the "no hardware information" case rather than an error
        return None
    try:
        return int(cp.cuda.Device().id)
    except Exception as exc:  # best-effort: no device information only means the callers keep their defaults; the failure is logged once
        if not _DEVICE_ERROR_LOGGED:
            _DEVICE_ERROR_LOGGED = True
            logger.warning("gpu_hw_launch: querying the current CUDA device failed (%s: %s); launch geometry falls back to the callers' defaults", type(exc).__name__, exc)
        return None


def launch_device_id() -> int:
    """Id of the current CUDA device (the one the next launch runs on), 0 when it cannot be read: what a capability query must be asked about instead of a hard-coded device 0."""
    dev = _cupy_device_id()
    return 0 if dev is None else int(dev)


def device_props() -> dict:
    """Launch-relevant properties of the CURRENT device (cached per device id). Empty dict if cupy/CUDA is unavailable - callers
    treat an empty dict as 'no HW info' and fall back to their historical default / KTC sweep."""
    global _DEV_PROPS
    cur = _cupy_device_id()
    with _DEV_PROPS_LOCK:  # held for the read too: the properties and the id they belong to are two globals
        if _cached_props_serve(cur):
            return _DEV_PROPS  # type: ignore[return-value]
        if _DEV_PROPS is not None and cur is not None and cur in _PROPS_BY_ID:
            return _PROPS_BY_ID[cur]
        return _device_props_uncached()


def _cached_props_serve(cur: "int | None") -> bool:
    """Whether the cached properties answer for current device ``cur``: same device, an unrecorded id, or no readable device now; a cache left by a
    probe that read no device id gives way to the first readable device."""
    if _DEV_PROPS is None:
        return False
    if _DEV_PROPS_ID == _NO_DEVICE_ID:
        return cur is None
    return _DEV_PROPS_ID is None or cur is None or _DEV_PROPS_ID == cur


def _device_props_uncached() -> dict:
    """Populate and cache ``_DEV_PROPS`` under the caller's lock. Query the current CUDA device once."""
    global _DEV_PROPS, _DEV_PROPS_ID
    props: dict = {}
    dev_id: "int | None" = None
    try:
        import cupy as cp

        dev = cp.cuda.Device()
        dev_id = int(dev.id)
        a = dev.attributes
        # every limit comes from the driver: a missing attribute raises into the handler below, which reports "no HW info" rather than another card's numbers
        props = {
            "sm_count": int(a["MultiProcessorCount"]),
            "max_threads_per_block": int(a["MaxThreadsPerBlock"]),
            "max_threads_per_sm": int(a["MaxThreadsPerMultiProcessor"]),
            "max_blocks_per_sm": int(a["MaxBlocksPerMultiprocessor"]),
            "warp": int(a["WarpSize"]),
            # static shared memory of a block is capped here (48 KB on every card so far); dynamic shared memory may go up to the opt-in limit
            "shared_per_block": int(a["MaxSharedMemoryPerBlock"]),  # hw-ok: the static cap, read from the driver; the opt-in limit is read next
            "shared_per_block_optin": max(int(a.get("MaxSharedMemoryPerBlockOptin", 0)), int(a["MaxSharedMemoryPerBlock"])),  # hw-ok: the larger of the two driver limits
            "regs_per_block": int(a["MaxRegistersPerBlock"]),
            # shared memory the driver reserves per block on top of the kernel's own (1 KB from cc 8.x on, 0 on Pascal) and the L2 size
            "reserved_shared_per_block": int(a.get("ReservedSharedMemoryPerBlock", 0)) or 0,
            "l2_bytes": int(a.get("L2CacheSize", 0)) or 0,
            # registers are handed out per warp in units of 256 on every architecture from Kepler to Hopper (no driver attribute reports it)
            "reg_alloc_unit": 256,
        }
        # Per-SM register / shared budgets (occupancy is limited per-SM, not per-block). getDeviceProperties
        # exposes them; fall back to the per-block budget when absent (a safe lower bound for occupancy).
        try:
            p = cp.cuda.runtime.getDeviceProperties(dev.id)
            props["regs_per_sm"] = int(p.get("regsPerMultiprocessor", props["regs_per_block"])) or props["regs_per_block"]
            props["shared_per_sm"] = int(p.get("sharedMemPerMultiprocessor", props["shared_per_block"])) or props["shared_per_block"]
        except Exception as e:
            logger.warning("querying regs/shared-per-multiprocessor failed, using per-block values: %s", e)
            props["regs_per_sm"] = props["regs_per_block"]
            props["shared_per_sm"] = props["shared_per_block"]
    except Exception as e:
        logger.warning("device-property probe failed: %s", e)
        props = {}
    if not props and dev_id is not None:  # the device is there, reading it failed: ask again next time
        return props
    if _DEV_PROPS is None:  # reset from outside
        _PROPS_BY_ID.clear()
    if props and dev_id is not None:
        _PROPS_BY_ID[dev_id] = props
    _DEV_PROPS = props
    _DEV_PROPS_ID = _NO_DEVICE_ID if dev_id is None else dev_id
    return props


def shared_bytes_per_block(static_smem: int = 0) -> int:
    """Dynamic shared memory one block of a kernel with ``static_smem`` static bytes may ask for on the CURRENT device: the opt-in limit less the static part.

    0 without device information, so a caller sizes nothing from a guess. A request above the non-opt-in limit needs :func:`opt_in_dynamic_shared` on the kernel before the launch.
    """
    props = device_props()
    if not props:
        return 0
    return max(0, int(props.get("shared_per_block_optin", props["shared_per_block"])) - int(static_smem))


def opt_in_dynamic_shared(kernel: Any, dyn_smem: int) -> bool:
    """Let ``kernel`` (a cupy ``RawKernel`` / module function) launch with ``dyn_smem`` bytes of dynamic shared memory: above the non-opt-in limit the kernel's
    ``max_dynamic_shared_size_bytes`` must be raised first (sm_70 and newer). True when the launch may ask for ``dyn_smem``; False when the device cannot give it."""
    props = device_props()
    if not props:
        return False
    need = int(dyn_smem) + _kernel_static_shared(kernel)
    if need <= props["shared_per_block"]:
        return True
    if need > props.get("shared_per_block_optin", props["shared_per_block"]):
        return False
    try:
        if int(getattr(kernel, "max_dynamic_shared_size_bytes", 0)) < int(dyn_smem):
            kernel.max_dynamic_shared_size_bytes = int(dyn_smem)
        return True
    except Exception as e:
        logger.warning("raising the dynamic shared memory of a kernel to %d bytes failed: %s", int(dyn_smem), e)
        return False


class _NumbaCufunc:
    """A compiled numba CUDA kernel seen as the attributes :func:`opt_in_dynamic_shared` reads and sets: its static shared memory and its dynamic shared-memory cap.

    numba has no API for ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES``; the attribute is set through cupy's driver binding on numba's function handle (both
    libraries run in the device's primary context)."""

    _MAX_DYNAMIC_SHARED_SIZE_BYTES = 8  # CUfunction_attribute enum value

    def __init__(self, cufunc: object) -> None:
        self._cufunc = cufunc
        handle = getattr(cufunc, "handle")
        self._handle = int(getattr(handle, "value", handle) or 0)

    @property
    def shared_size_bytes(self) -> int:
        """Static shared memory of the kernel, as numba reports it."""
        return int(getattr(getattr(self._cufunc, "attrs", None), "shared", 0) or 0)

    @property
    def max_dynamic_shared_size_bytes(self) -> int:
        """The kernel's current dynamic shared-memory cap."""
        import cupy as cp

        return int(cp.cuda.driver.funcGetAttribute(self._MAX_DYNAMIC_SHARED_SIZE_BYTES, self._handle))

    @max_dynamic_shared_size_bytes.setter
    def max_dynamic_shared_size_bytes(self, value: int) -> None:
        """Raise or lower the kernel's dynamic shared-memory cap."""
        import cupy as cp

        cp.cuda.driver.funcSetAttribute(self._handle, self._MAX_DYNAMIC_SHARED_SIZE_BYTES, int(value))


def numba_opt_in_dynamic_shared(dispatcher: object, dyn_smem: int) -> bool:
    """:func:`opt_in_dynamic_shared` for a numba ``@cuda.jit`` kernel: every overload compiled so far may launch with ``dyn_smem`` bytes of dynamic shared memory.

    Give the kernel an explicit signature (or launch it once) first: an overload compiled after this call starts at the 48 KB default again. False when no overload
    is compiled yet and ``dyn_smem`` needs more than the default, when the device cannot give it, or when the driver refuses (logged)."""
    props = device_props()
    if not props:
        return False
    overloads = list(getattr(dispatcher, "overloads", {}).values())
    if not overloads:
        return int(dyn_smem) <= int(props["shared_per_block"])
    for kern in overloads:
        try:
            func = _NumbaCufunc(kern._codelibrary.get_cufunc())
        except Exception as e:
            logger.warning("reading the compiled function of a numba kernel failed: %s", e)
            return False
        if not opt_in_dynamic_shared(func, dyn_smem):
            return False
    return True


def numba_launchable_with_shared(dispatcher: Any, args: tuple, dyn_smem: int) -> Any:
    """The numba ``@cuda.jit`` kernel to launch on ``args`` with ``dyn_smem`` bytes of dynamic shared memory, or ``None`` when the CURRENT device cannot give them.

    Within the default (non-opt-in) limit that is ``dispatcher`` itself. The limit counts the static shared memory of the kernel too, which is known for what has been
    compiled already; specialize a kernel with static shared arrays before asking. Above it the kernel's dynamic shared-memory cap must be raised on a compiled function, so
    the dispatcher is specialized for the types of ``args`` (numba compiles and caches it once per type tuple) and the cap of that specialization is raised; the
    caller launches the returned specialization with the same arguments."""
    props = device_props()
    if not props:
        return None
    static = max((_kernel_static_shared(_NumbaCufunc(kern._codelibrary.get_cufunc())) for kern in getattr(dispatcher, "overloads", {}).values()), default=0)
    if int(dyn_smem) + static <= int(props["shared_per_block"]):
        return dispatcher
    if int(dyn_smem) > int(props.get("shared_per_block_optin", props["shared_per_block"])):
        return None
    try:
        spec = dispatcher.specialize(*args)
    except Exception as e:
        logger.warning("specializing a numba kernel for %d bytes of dynamic shared memory failed: %s", int(dyn_smem), e)
        return None
    return spec if numba_opt_in_dynamic_shared(spec, dyn_smem) else None


def _max_active_blocks_per_sm(block: int, regs_per_thread: int, static_smem: int, dyn_smem: int, props: dict) -> int:
    """Analytic max active blocks/SM for a candidate ``block`` given the kernel's per-thread register use and
    its static+dynamic shared bytes - min over the warp-, register-, shared-, and block-count SM limits
    (the standard CUDA occupancy calculation). Returns 0 if ``block`` is itself infeasible (over the
    per-block thread or shared cap)."""
    warp = props["warp"]
    if block <= 0 or block > props["max_threads_per_block"]:
        return 0
    smem_per_block = static_smem + dyn_smem
    # static shared memory is capped at the non-opt-in limit; static plus dynamic at the opt-in one (the launch must then raise the kernel's
    # max_dynamic_shared_size_bytes, see :func:`opt_in_dynamic_shared`)
    if static_smem > props["shared_per_block"] or smem_per_block > props.get("shared_per_block_optin", props["shared_per_block"]):
        return 0
    # warp / thread limit
    warps_per_block = (block + warp - 1) // warp
    max_warps_per_sm = props["max_threads_per_sm"] // warp
    by_threads = max_warps_per_sm // warps_per_block if warps_per_block > 0 else 0
    # register limit: registers are allocated per warp, rounded up to ``reg_alloc_unit`` (53 registers cost 56)
    unit = int(props.get("reg_alloc_unit", 1)) or 1
    regs_per_warp = ((max(regs_per_thread, 1) * warp + unit - 1) // unit) * unit
    regs_per_block_used = warps_per_block * regs_per_warp
    by_regs = props["regs_per_sm"] // regs_per_block_used if regs_per_block_used > 0 else props["max_blocks_per_sm"]
    # shared limit: the driver adds its per-block reserve to the kernel's request
    smem_charged = smem_per_block + int(props.get("reserved_shared_per_block", 0))
    by_smem = (props["shared_per_sm"] // smem_charged) if smem_charged > 0 else props["max_blocks_per_sm"]
    # hard block-count cap
    by_blocks = props["max_blocks_per_sm"]
    return int(max(0, min(by_threads, by_regs, by_smem, by_blocks)))


def occupancy_block_candidates(
    *,
    regs_per_thread: int = 32,
    static_smem: int = 0,
    dyn_smem: int = 0,
    min_active_blocks: int = 2,
    block_cap: "int | None" = None,
) -> list:
    """HW-VALID, occupancy-reasonable threads/block candidates for the current device: every WARP-MULTIPLE
    block size (warp .. min(MaxThreadsPerBlock, block_cap)) whose analytic max-active-blocks/SM is >=
    ``min_active_blocks`` (so the SM is not starved by one fat block). These seed/bound the KTC sweep so the
    empirical winner is always HW-sane and the candidate set ports to other cards. Empty list -> no HW info
    (caller keeps its historical sweep / default).

    ``regs_per_thread`` / ``static_smem`` come from the compiled kernel (RawKernel.num_regs /
    .shared_size_bytes) so the occupancy bound reflects THIS kernel; ``dyn_smem`` is the per-launch dynamic
    shared (e.g. the radix histogram R*256*4 or the hist nb_k*K_y*4). When a kernel's dynamic shared scales
    with the data, pass a representative/worst-case value."""
    props = device_props()
    if not props:
        return []
    warp = props["warp"]
    cap = props["max_threads_per_block"]
    if block_cap is not None:
        cap = min(cap, int(block_cap))
    out = []
    b = warp
    while b <= cap:
        if _max_active_blocks_per_sm(b, regs_per_thread, static_smem, dyn_smem, props) >= min_active_blocks:
            out.append(b)
        b += warp
    # If occupancy is so register/shared-bound that NO block hits min_active_blocks, fall back to the
    # warp-multiples that are merely feasible (>=1 active block) so the sweep still has HW-valid options.
    if not out:
        b = warp
        while b <= cap:
            if _max_active_blocks_per_sm(b, regs_per_thread, static_smem, dyn_smem, props) >= 1:
                out.append(b)
            b += warp
    return out


def fill_grid_1d(n_work: int, block: int, *, regs_per_thread: int = 32, static_smem: int = 0, dyn_smem: int = 0) -> int:
    """Grid (number of blocks) for a flat 1-D kernel over ``n_work`` elements: enough to cover the work AND
    to fill every SM (>= MultiProcessorCount * max_active_blocks_per_SM) so a big card is never left with a
    tiny grid. For a grid-stride kernel the extra blocks are harmless (they just take a stride each); for a
    one-element-per-thread kernel ceil(n_work/block) already covers it and dominates on large n."""
    if block <= 0:
        return 1
    cover = (int(n_work) + block - 1) // block
    props = device_props()
    if not props:
        return max(1, cover)
    mab = _max_active_blocks_per_sm(block, regs_per_thread, static_smem, dyn_smem, props)
    fill = props["sm_count"] * max(mab, 1)
    return int(max(1, cover, fill))


def device_resident_threads() -> int:
    """Threads the CURRENT device holds resident at once: SM count times the threads one SM holds (12288 on a 6-SM Pascal card). The capacity a grid-stride launch
    sizes its grid against (``waves * device_resident_threads() // block``) in place of a blocks-per-SM constant; 0 without device information."""
    props = device_props()
    if not props:
        return 0
    return int(props["sm_count"]) * int(props["max_threads_per_sm"])


def device_fill_blocks(kernel: object, block: int, *, dyn_smem: int = 0) -> int:
    """Blocks of ``block`` threads that ``kernel`` keeps resident on the whole CURRENT device at once: SM count times the blocks one SM holds by the occupancy
    formula (the kernel's own registers and static shared memory, plus ``dyn_smem``). What "fill the device" means for a grid-stride or row-chunked launch, in
    place of a blocks-per-SM constant tuned on one card. 0 without device information (the caller keeps its own sizing and says so)."""
    props = device_props()
    if not props or int(block) <= 0:
        return 0
    regs, static = _kernel_resources(kernel)
    return int(props["sm_count"]) * max(1, _max_active_blocks_per_sm(int(block), regs, static, int(dyn_smem), props))


def fixed_shared_block_size(
    shared_bytes: int,
    *,
    regs_per_thread: int = 32,
    static_smem: int = 0,
    pow2: bool = True,
    min_width: "int | None" = None,
    max_width: "int | None" = None,
    work_items: "int | None" = None,
    tie_prefers_wider: bool = False,
) -> int:
    """Threads per block for a kernel whose shared memory is FIXED per block (a histogram or bitset that does not grow with the width).

    Wider blocks share the same table among more threads, so the right width is the one that keeps the most threads resident on an SM:
    for every candidate width (powers of two when ``pow2``, else warp multiples) the analytic active blocks per SM is taken from the
    thread, register (per-warp allocation), shared (plus the driver reserve) and block-count limits, and the width with the most resident
    threads wins; at equal resident threads the NARROWER block wins by default (more blocks per SM hide the barriers of a phased kernel: measured 147 ms for 512 x 2 blocks against 170 ms for 1024 x 1 on the honest-null accept kernel), the wider one with ``tie_prefers_wider`` (fewer block-level reductions). ``work_items`` caps the width at the work one block can use.
    Returns 0 without device information, so the caller keeps its historical constant.
    """
    props = device_props()
    if not props:
        return 0
    warp = props["warp"]
    lo = max(warp, int(min_width) if min_width is not None else warp)
    hi = min(props["max_threads_per_block"], int(max_width) if max_width is not None else props["max_threads_per_block"])
    if work_items is not None and int(work_items) > 0:
        hi = min(hi, ((int(work_items) + warp - 1) // warp) * warp)
    if hi < lo:
        return 0
    best_w, best_resident = 0, -1
    w = 1 << (lo - 1).bit_length() if pow2 else lo
    while w <= hi:
        blocks = _max_active_blocks_per_sm(w, regs_per_thread, static_smem, int(shared_bytes), props)
        resident = blocks * w
        if blocks > 0 and (resident > best_resident or (tie_prefers_wider and resident == best_resident)):
            best_w, best_resident = w, resident
        w = w * 2 if pow2 else w + warp
    return int(best_w)


def _kernel_registers(kernel: object) -> int:
    """Registers per thread of a compiled kernel (``num_regs``), 32 when the kernel does not report a positive number."""
    reported = getattr(kernel, "num_regs", None)
    return int(reported) if reported is not None and int(reported) > 0 else 32


def _kernel_static_shared(kernel: object) -> int:
    """Static shared memory bytes of a compiled kernel (``shared_size_bytes``), 0 when it does not report one."""
    reported = getattr(kernel, "shared_size_bytes", None)
    return int(reported) if reported is not None and int(reported) > 0 else 0


def _within(width: int, max_width: "int | None", pow2: bool) -> int:
    """``width``, or ``max_width`` when that is smaller (rounded down to a power of two when asked): also the default must fit a kernel written for fewer threads."""
    if max_width is None or width <= max_width or max_width <= 0:
        return width
    return 1 << (int(max_width).bit_length() - 1) if pow2 else int(max_width)


def block_size_for(
    kernel: object,
    *,
    dyn_smem: int = 0,
    min_active_blocks: int = 2,
    max_width: "int | None" = None,
    work_items: "int | None" = None,
    pow2: bool = False,
    preferred: int = 256,
    default: int = 256,
) -> int:
    """Threads per block for ``kernel`` (a compiled cupy ``RawKernel`` / module function) on the CURRENT device: the warp multiple that keeps the most threads resident on an SM.

    The kernel's own ``num_regs`` and ``shared_size_bytes`` and the device limits go through the occupancy formula; ``dyn_smem`` is the dynamic shared memory the launch asks for.
    Among the widths that reach ``min_active_blocks`` per SM the one with the most resident threads wins. Several widths usually reach the same resident count (a card with 2048 threads per SM
    is full with 64 x 32, 256 x 8 or 1024 x 2 blocks); the one closest to ``preferred`` wins then, the narrower of two equally close. ``max_width`` bounds the width for a kernel written for at
    most that many threads; ``work_items`` stops it growing past the work (one thread per item cannot use more).
    Returns ``default`` when there is no device information, so the CPU / no-CUDA path and the old behaviour are unchanged.
    """
    regs, static = _kernel_resources(kernel)
    # The answer is a function of the kernel's resources, the launch's dynamic shared memory, the limits and the work rounded up to a warp: kept (a launch-heavy fit asked the same
    # question tens of thousands of times, and each answer is dozens of occupancy evaluations).
    props = device_props()
    warp_w = int((props or {}).get("warp", 32)) or 32
    cache_key = (
        id(props), _DEV_PROPS_ID, regs, static, int(dyn_smem), int(min_active_blocks), None if max_width is None else int(max_width),
        None if work_items is None or int(work_items) <= 0 else ((int(work_items) + warp_w - 1) // warp_w) * warp_w, bool(pow2), int(preferred), int(default),
    )
    # lookup, computation and store under one lock: the computation is pure arithmetic on the resources read above (no device call), so holding the lock costs nothing
    with _CACHE_LOCK:
        hit = _BLOCK_SIZE_CACHE.get(cache_key)
        # the entry keeps the properties object it was computed for: a key built from id(props) alone would answer for a new object that reused the address
        if hit is not None and hit[0] is props:
            return int(hit[1])
        chosen = _block_size_for_uncached(regs, static, dyn_smem, min_active_blocks, max_width, work_items, pow2, preferred, default)
        chosen = _within(chosen, max_width, pow2)
        if len(_BLOCK_SIZE_CACHE) >= _BLOCK_SIZE_CACHE_MAX_SIZE:
            _BLOCK_SIZE_CACHE.clear()
        _BLOCK_SIZE_CACHE[cache_key] = (props, chosen)
    return chosen


# both caches are checked, filled and bounded under this one lock
_CACHE_LOCK = threading.RLock()
_BLOCK_SIZE_CACHE: dict = {}
_BLOCK_SIZE_CACHE_MAX_SIZE = 4096  # the cache is cleared once it holds this many answers


_KERNEL_RESOURCES: dict = {}
_KERNEL_RESOURCES_MAX_SIZE = 1024  # the cache is cleared once it holds this many kernels


def _kernel_resources(kernel: object) -> "tuple[int, int]":
    """``(registers per thread, static shared bytes)`` of a compiled kernel, read once per kernel object (each read is a driver attribute query); the entry keeps the kernel alive so its id is not reused."""
    key = id(kernel)
    with _CACHE_LOCK:
        hit = _KERNEL_RESOURCES.get(key)
        if hit is not None and hit[0] is kernel:
            return hit[1], hit[2]
        regs, static = _kernel_registers(kernel), _kernel_static_shared(kernel)
        if len(_KERNEL_RESOURCES) >= _KERNEL_RESOURCES_MAX_SIZE:
            _KERNEL_RESOURCES.clear()
        _KERNEL_RESOURCES[key] = (kernel, regs, static)
    return regs, static


def _block_size_for_uncached(regs: int, static: int, dyn_smem: int, min_active_blocks: int, max_width: "int | None", work_items: "int | None", pow2: bool, preferred: int, default: int) -> int:
    """The width :func:`block_size_for` picks, computed from the kernel's resources (no cache)."""
    candidates = occupancy_block_candidates(regs_per_thread=regs, static_smem=static, dyn_smem=int(dyn_smem), min_active_blocks=min_active_blocks, block_cap=max_width)
    if pow2:
        candidates = [b for b in candidates if b & (b - 1) == 0]
    if not candidates:
        return int(default)
    props = device_props()
    if work_items is not None and int(work_items) > 0:
        warp = props["warp"]
        limit = ((int(work_items) + warp - 1) // warp) * warp
        capped = [b for b in candidates if b <= limit]
        candidates = capped or candidates[:1]
    best, best_resident = candidates[0], -1
    for width in candidates:
        resident = _max_active_blocks_per_sm(width, regs, static, int(dyn_smem), props) * width
        if resident > best_resident or (resident == best_resident and abs(width - int(preferred)) < abs(best - int(preferred))):
            best, best_resident = width, resident
    return int(best)


def launch_1d(kernel: object, n_work: int, *, dyn_smem: int = 0, max_width: "int | None" = None, pow2: bool = False, default_block: int = 256) -> "tuple[tuple[int], tuple[int]]":
    """``((grid,), (block,))`` for a flat 1-D launch of ``kernel`` over ``n_work`` elements: the block from :func:`block_size_for`, the grid from :func:`fill_grid_1d`."""
    block = block_size_for(kernel, dyn_smem=dyn_smem, max_width=max_width, work_items=n_work, pow2=pow2, default=default_block)
    regs = _kernel_registers(kernel)
    static = _kernel_static_shared(kernel)
    return (fill_grid_1d(n_work, block, regs_per_thread=regs, static_smem=static, dyn_smem=int(dyn_smem)),), (block,)
