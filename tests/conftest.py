import logging
import os
import sys
import warnings
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

collect_ignore = []

if not (Path(__file__).resolve().parents[1] / ".git").exists():
    # The meta-tests check the repository: its workflows, hooks, docs and audit records, none of which a source distribution has.
    collect_ignore.append("test_meta")

if sys.version_info < (3, 9):
    # py-ci-shared requires python>=3.9, so requirements-dev.txt's marker skips it on the 3.8 legs. These meta-tests
    # import it at module level, so without this they fail collection there instead of simply not running. On 3.9+
    # nothing is ignored: a missing or broken install must fail those gates, never drop them silently.
    # Derived rather than listed, so a new gate module is covered without editing this file.
    import re as _re

    _here = Path(__file__).resolve().parent
    # The code_audit detectors and the deferred-entry counter live in py-ci-shared now (pyutilz keeps aliases that import
    # it), so a test that imports them, at module level or inside a function, cannot run here either.
    _needs_shared_tooling = _re.compile(
        r"^[ \t]*(?:from|import)[ \t]+py_ci_shared\b"
        r"|^[ \t]*(?:from|import)[ \t]+pyutilz\.dev\.code_audit\b"
        r"|^[ \t]*from[ \t]+pyutilz\.dev[ \t]+import[ \t]+(?:\w+,[ \t]*)*code_audit\b"
        r"|\bcount_user_deferred_entries\b",
        _re.M,
    )
    collect_ignore += sorted(
        p.relative_to(_here).as_posix() for p in _here.rglob("test_*.py") if _needs_shared_tooling.search(p.read_text(encoding="utf-8", errors="replace"))
    )

# ===========================================================================
# Warning policy (F12, 2026-09-02)
# ===========================================================================
# pyproject.toml's [tool.pytest.ini_options] carries no ``filterwarnings`` key, so pyutilz's own
# DeprecationWarnings -- the ones test_db_extra.py's PascalCase->snake_case tests and
# test_meta/test_deprecation_warnings_present.py exist to police -- were indistinguishable from
# third-party noise (weasel/Click, GPUtil, ...). Registered here rather than in pyproject.toml so
# the policy sits next to the suite it governs.
#
# Ratchet form: everything pyutilz itself emits is an ERROR (a stray internal DeprecationWarning
# fails the test that triggers it); third-party DeprecationWarning/PendingDeprecationWarning is
# ignored, since it is neither actionable here nor suppressible at the source. Order matters --
# pytest applies ini filters LAST-to-first, so the pyutilz-specific ``error`` must come after the
# broad ``ignore`` to win.
def pytest_configure(config):
    """Install the suite's warning policy (see the block comment above)."""
    for spec in (
        "ignore::DeprecationWarning",
        "ignore::PendingDeprecationWarning",
        "error::DeprecationWarning:pyutilz",
        "error::DeprecationWarning:pyutilz.*",
        # What the SDK of Anthropic says about a model that is going to be switched off, in the name of the module that calls it. Its list grows.
        "ignore:The model 'claude-:DeprecationWarning",
    ):
        config.addinivalue_line("filterwarnings", spec)


# ===========================================================================
# thinc / pytest-randomly seed-overflow compat shim (ported from mlframe)
# ===========================================================================
# pytest-randomly IS installed and active in the reference environment (plugin banner shows
# ``randomly-4.0.1``); the 2026-09-02 audit's claim that it was absent came from a run that
# passed ``-p no:randomly``. It is declared in requirements-dev.txt (not pyproject's [dev]
# extra, which is published metadata) so the order-randomisation the comments in test_image.py
# and test_pandaslib_extra.py rely on is a documented part of the contributor environment
# rather than an accident of whatever happens to be installed. The shim below is therefore live
# and load-bearing, not dead infrastructure.
# Root cause: thinc (spacy/explosion.ai dep) ships a
# ``pytest_randomly.random_seeder`` entry point -> ``thinc.util.fix_random_seed``,
# which calls ``numpy.random.seed(seed)`` WITHOUT the ``% 2**32`` clamp that
# pytest-randomly applies in its OWN ``_reseed``. pytest-randomly invokes every
# registered seeder with ``seed = randomly_seed + crc32(nodeid)`` -- the sum
# easily exceeds 2**32 -> ``ValueError: Seed must be between 0 and 2**32 - 1``
# at fixture setup, cascading to every test. Must patch at conftest IMPORT time
# (module level), not in a fixture: pytest-randomly resolves its entry points
# via ``e.load()`` before any fixture runs, so by then the wrapper must already
# be the bound ``thinc.util.fix_random_seed``. Drop once thinc clamps upstream.
try:
    import thinc.util as _thinc_util  # import placed after module-level setup on purpose (E402 is not in this repo's rule set, so the directive that used to sit here suppressed nothing)
    _thinc_original_fix = _thinc_util.fix_random_seed

    def _thinc_clamped_fix_random_seed(seed: int = 0) -> None:
        try:
            return _thinc_original_fix(int(seed) % (2**32))
        except Exception as _seed_err:
            # thinc transitively calls cupy.random.seed, which can crash on
            # boxes where cupy is installed but curand init fails. Fall back to
            # seeding python+numpy directly so determinism still holds.
            import random
            random.seed(int(seed) % (2**32))
            np.random.seed(int(seed) % (2**32))
            warnings.warn(
                f"thinc.util.fix_random_seed raised {_seed_err!r}; fell back to " f"seeding python+numpy directly (cupy random state unset).",
                RuntimeWarning,
                stacklevel=2,
            )

    _thinc_util.fix_random_seed = _thinc_clamped_fix_random_seed
    try:  # if pytest-randomly already cached the entry points, swap ours in
        import pytest_randomly as _pr  # import placed after module-level setup on purpose (E402 is not in this repo's rule set, so the directive that used to sit here suppressed nothing)
        if getattr(_pr, "entrypoint_reseeds", None):
            _pr.entrypoint_reseeds = [_thinc_clamped_fix_random_seed if r is _thinc_original_fix else r for r in _pr.entrypoint_reseeds]
    except Exception:  # pragma: no cover -- best-effort pytest-randomly plugin patch; a failure here just skips the shim
        pass
except (ImportError, OSError, RuntimeError) as exc:  # pragma: no cover
    warnings.warn(
        f"Skipping thinc pytest-randomly seed shim (thinc import failed: {exc})",
        RuntimeWarning,
        stacklevel=2,
    )

# ─── Live LLM-provider test infrastructure ──────────────────────────
# Live tests are gated by ``@pytest.mark.live`` AND a per-provider
# API key. The ``live`` marker is OPT-IN: default ``pytest`` skips
# every live test even when the key is present, because they cost
# real money. To execute them, pass ``--run-live``:
#
#   pytest --run-live tests/test_llm_live.py
#   pytest --run-live -m live
#
# When ``--run-live`` is set, individual tests still skip cleanly
# if their per-provider key is missing (so a contributor without
# every account can still run the subset they have keys for).


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run @pytest.mark.live tests (real LLM API calls -- costs money)",
    )
    # test_api_stability.py checks ``--refresh-api-snapshot`` in sys.argv to
    # rewrite _api_snapshot.json on an intentional public-API change. Without
    # this addoption pytest rejected the flag as unrecognized, so the documented
    # refresh path was broken -- register it here.
    parser.addoption(
        "--refresh-api-snapshot",
        action="store_true",
        default=False,
        help="rewrite tests/test_meta/_api_snapshot.json instead of comparing (intentional API change)",
    )
    # Several meta-tests support a ``--refresh-<name>-baseline`` flag (checked via sys.argv) to
    # rewrite their committed baseline JSON on an intentional change. Every such flag must be
    # registered here or pytest rejects it as an unrecognized argument (the documented refresh
    # path is otherwise broken).
    for _flag in (
        "--refresh-logger-baseline",
        "--refresh-annotation-baseline",
        "--refresh-docstring-baseline",
        "--refresh-debt-baseline",
        "--refresh-resource-handle-baseline",
        "--refresh-lock-discipline-baseline",
        "--refresh-param-naming-baseline",
        "--refresh-complexity-baseline",
        "--refresh-unused-param-baseline",
    ):
        parser.addoption(_flag, action="store_true", default=False, help=f"rewrite the corresponding meta-test baseline ({_flag})")
    # py-ci-shared itself requires python>=3.9 (see the marker in requirements-dev.txt), so it is absent on the 3.8 CI
    # legs, where importing it here would break conftest loading for the WHOLE suite. On 3.9+ the import is unguarded:
    # a missing install must fail, not quietly drop the refresh flags.
    if sys.version_info >= (3, 9):
        from py_ci_shared.code_audit_meta import register_refresh_option

        register_refresh_option(parser)  # --refresh-code-audit-baseline, shared with every other consumer

        from py_ci_shared.loc_budget import register_refresh_option as register_loc_budget_refresh_option

        register_loc_budget_refresh_option(parser)  # --refresh-loc-budget-baseline


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="live LLM-provider test -- pass --run-live to execute")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def _require_provider_key(env_var: str, provider_name: str) -> str:
    """Resolve an API key from env or skip the test cleanly."""
    val = os.environ.get(env_var)
    if not val:
        # Try LLMSettings (.env file). Skip on any settings error.
        try:
            from pyutilz.llm.config import get_llm_settings
            settings = get_llm_settings()
            field = env_var.lower()
            secret = getattr(settings, field, None)
            if secret is not None and secret.get_secret_value():
                return secret.get_secret_value()
        except Exception:  # best-effort secret-store lookup; falls through to skip below either way
            pass
        pytest.skip(f"{env_var} not set -- skipping {provider_name} live test")
    return val


@pytest.fixture
def openrouter_key() -> str:
    """API key for live OpenRouter tests; skips if absent."""
    return _require_provider_key("OPENROUTER_API_KEY", "OpenRouter")


@pytest.fixture
def anthropic_key() -> str:
    """API key for live Anthropic tests; skips if absent."""
    return _require_provider_key("ANTHROPIC_API_KEY", "Anthropic")


@pytest.fixture
def openai_key() -> str:
    """API key for live OpenAI tests; skips if absent."""
    return _require_provider_key("OPENAI_API_KEY", "OpenAI")


@pytest.fixture
def deepseek_key() -> str:
    """API key for live DeepSeek tests; skips if absent."""
    return _require_provider_key("DEEPSEEK_API_KEY", "DeepSeek")


@pytest.fixture
def xai_key() -> str:
    """API key for live xAI Grok tests; skips if absent."""
    return _require_provider_key("XAI_API_KEY", "xAI")


@pytest.fixture
def gemini_key() -> str:
    """API key for live Gemini tests; skips if absent."""
    return _require_provider_key("GEMINI_API_KEY", "Gemini")


@pytest.fixture
def benchmark_sweeps_skip_gc(monkeypatch: pytest.MonkeyPatch):
    """Turns the two ``gc.collect()`` calls per repeat of ``measure_read_write_performance`` into no-ops for a test.

    Each full collection walks the whole heap of the test process (numba, polars, pandas, thousands of earlier tests), so a
    sweep over 100+ compression configs of a three-row frame spent its seconds, and on CI its 120 s timeout, in the collector
    and not in the codecs. The tests that use this fixture check which rows and labels a sweep produces, not memory timings.
    """
    import gc

    monkeypatch.setattr(gc, "collect", lambda generation=2: 0)


@pytest.fixture(autouse=True)
def _no_heartbeat_retry_threads(monkeypatch: pytest.MonkeyPatch):
    """Keep ``pyutilz.system.monitoring``'s background heartbeat retry from outliving a test.

    ``job_completed`` retries a transiently failed send from a daemon thread. The existing tests simulate failures
    with ``requests`` patched for the duration of ONE test, so a retry firing later would hit the real network from
    an unrelated test. The mechanism is switched off here and anything pending is dropped afterwards, from the retriers
    that a test makes for itself too; the retry's own tests (``test_monitoring_retry.py``) switch it back on with tiny delays.
    """
    from pyutilz.system import monitoring

    from tests.heartbeat_thread_support import no_retry_thread_left

    monkeypatch.setattr(monitoring, "_RETRY_ENABLED", False)
    with no_retry_thread_left(monitoring):
        yield


@pytest.fixture(autouse=True)
def _reset_process_lifetime_module_state():
    """Clear module-level registries that functions mutate, so one test's state never reaches the next.

    Only modules already in ``sys.modules`` are touched; the fixture must not import them.
    """
    yield
    for module_name, attr in (
        ("pyutilz.database.psycopg2_pool", "_conn_last_used"),
        ("py_ci_shared.code_audit.console_unicode", "_UNREADABLE_INIT_WARNED"),
        ("pyutilz.core._log_throttle", "_log_throttle_last"),
        ("pyutilz.llm._claude_models", "_warned_unknown"),
        ("pyutilz.llm._anthropic_request", "_LEARNED_THINKING_MODE"),
        ("pyutilz.llm._anthropic_request", "_MODELS_REJECTING_TEMPERATURE"),
        ("py_ci_shared.code_audit._base", "_SRC_LINES_CACHE"),
        ("py_ci_shared.code_audit.comment_names_missing_symbol", "_COMMENT_TEXTS_CACHE"),
        ("pyutilz.core._log_throttle", "_log_throttle_counts"),
        ("pyutilz.llm.factory", "_pending_close_tasks"),
        ("pyutilz.llm._claude_models", "_openrouter_specs"),
        ("pyutilz.llm._fetch_turns", "_failures"),
        ("pyutilz.llm.openrouter_provider", "_HEALTH_CACHE"),
        ("pyutilz.llm.openrouter_provider._catalogue", "_UNPRICED_MODELS_WARNED"),
        ("pyutilz.llm.openrouter_provider._endpoint_prices", "_CACHE"),
    ):
        module = sys.modules.get(module_name)
        container = getattr(module, attr, None) if module is not None else None
        if container is not None:
            container.clear()
    # The address of the node is asked for once in a process. The next test that needs it asks again, so that the guard below sees every one of them.
    logginglib = sys.modules.get("pyutilz.dev.logginglib")
    if logginglib is not None:
        logginglib.EXTERNAL_IP, logginglib._EXTERNAL_IP_RESOLVED = None, False
    # The time of a fetch goes with the catalogue: a test that puts one there, and says nothing about its age, would otherwise have an old one.
    openrouter = sys.modules.get("pyutilz.llm.openrouter_provider")
    if openrouter is not None:
        openrouter._MODELS_CATALOGUE, openrouter._MODELS_CATALOGUE_FETCHED_AT = None, float("inf")
    # What a probe finds out once in a process: a test with a made-up computer must not leave its answers to the tests that ask the real one.
    for module_name, cached in (("pyutilz.system.system.probing", "_sockets_by_lscpu"), ("pyutilz.system.system.sysinfo", "_nvcc_version")):
        probe = getattr(sys.modules.get(module_name), cached, None)
        if hasattr(probe, "cache_clear"):
            probe.cache_clear()
    memory = sys.modules.get("pyutilz.system.system.memory")
    if memory is not None:
        memory._LAST_OWN_MEMORY_USAGE_GB, memory._DROP_NOT_CONFIRMED = 0.0, False


@pytest.fixture(autouse=True)
def _stay_on_this_machine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Fail a test that looks up or connects to a server outside this machine, unless it is marked ``live``. See ``tests/network_guard_support.py``."""
    if request.node.get_closest_marker("live") is not None:
        yield
        return
    from tests.network_guard_support import NetworkGuard

    guard = NetworkGuard()
    guard.install(monkeypatch)
    yield
    if guard.refused:
        pytest.fail(guard.report())


@pytest.fixture
def openrouter_lists_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test that sends a call through a provider and is about something else: nobody asks OpenRouter for its listings, and they count as empty."""
    from tests.openrouter_listing_support import lists_nothing

    lists_nothing(monkeypatch)


@pytest.fixture
def known_address(monkeypatch: pytest.MonkeyPatch) -> str:
    """For a test of ``@logged()``, which writes the outside address of the node into its record: as if a server had been asked for it already."""
    from pyutilz.dev import logginglib

    monkeypatch.setattr(logginglib, "EXTERNAL_IP", "203.0.113.9")
    monkeypatch.setattr(logginglib, "_EXTERNAL_IP_RESOLVED", True)
    return "203.0.113.9"


@pytest.fixture
def every_byte_is_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test in which any count of tokens will do: tiktoken downloads its published encodings on their first use. Without tiktoken nothing changes."""
    from pyutilz.llm import token_counter
    from tests.token_encoding_support import count_bytes

    if token_counter.tiktoken is not None:
        count_bytes(monkeypatch)


@pytest.fixture(autouse=True)
def _isolate_code_audit_check_aliases(monkeypatch: pytest.MonkeyPatch):
    """Give each test its own copy of the code-audit alias table.

    The table is filled at import time, so it must not be cleared (that would lose the aliases for every later test);
    a test that registers an alias gets a private copy that is dropped with the monkeypatch.
    """
    module = sys.modules.get("py_ci_shared.code_audit.registry")
    if module is not None:
        monkeypatch.setattr(module, "_CHECK_ALIASES", dict(module._CHECK_ALIASES))
    yield


@pytest.fixture(autouse=True)
def _restore_root_logger_configuration():
    """Undo any process-wide root-logger reconfiguration a test performs.

    ``pyutilz.logginglib.init_logging`` calls ``logging.basicConfig(force=True)``, which REPLACES
    every handler on the root logger -- including the one ``caplog`` installs. Any test that calls
    it therefore silently disarms ``caplog`` for every test collected after it in the same process,
    and because test order is randomised here the victim changes run to run. Found 2026-09-03 when
    the audit's new ``caplog`` assertions in ``test_dev_audit_fixes.py`` started failing only when
    ``test_logginglib_extra.py`` happened to run first.

    ``init_logging`` also REBINDS ``pyutilz.dev.logginglib``'s module-global ``logger`` to a logger
    named after the caller (``global logger; logger = logging.getLogger(caller_name)``), which is
    documented behaviour for an application entry point but leaks in a test process: every later
    ``caplog.at_level(..., logger="pyutilz.dev.logginglib")`` then watches a logger that module no
    longer writes to. That global is snapshotted and restored here too.

    Restoring around EVERY test (rather than in the two files that call ``init_logging`` today)
    keeps the next caller from reintroducing it. The cost is two list copies per test.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    # Only if already imported -- this fixture must not drag logginglib into every test process.
    logginglib = sys.modules.get("pyutilz.dev.logginglib")
    saved_module_logger = getattr(logginglib, "logger", None) if logginglib is not None else None
    try:
        yield
    finally:
        logginglib = sys.modules.get("pyutilz.dev.logginglib")
        if logginglib is not None and saved_module_logger is not None and logginglib.logger is not saved_module_logger:
            logginglib.logger = saved_module_logger
        if list(root.handlers) != saved_handlers or root.level != saved_level:
            for handler in list(root.handlers):
                root.removeHandler(handler)
                if handler not in saved_handlers:
                    handler.close()
            for handler in saved_handlers:
                root.addHandler(handler)
            root.setLevel(saved_level)


# Default per-test spend ceiling for live calls. A live test going
# over this is almost always a bug (e.g. accidental 100k-token prompt).
LIVE_TEST_MAX_COST_USD = 0.005


@pytest.fixture
def assert_under_budget():
    """Assert a callable's resulting last-call cost stays under the cap.

    Usage:
        async def test_real(openrouter_key, assert_under_budget):
            p = OpenRouterProvider(api_key=openrouter_key, model="...")
            await p.generate("hi", max_tokens=5)
            assert_under_budget(p.last_actual_cost_usd)

    Override the cap per-test by passing ``cap=`` to the call.
    """
    def _check(actual_cost: float, cap: float = LIVE_TEST_MAX_COST_USD) -> None:
        assert actual_cost <= cap, (
            f"Live test cost ${actual_cost:.6f} exceeds budget cap ${cap:.6f}. "
            "Likely a bug (huge prompt, wrong model, infinite-output) -- "
            "treat as a regression rather than raising the cap."
        )
    return _check


@pytest.fixture
def sample_df():
    """Simple test DataFrame"""
    return pd.DataFrame({"int_col": [1, 2, 3, 4, 5], "float_col": [1.1, 2.2, 3.3, 4.4, 5.5], "str_col": ["a", "b", "c", "d", "e"]})


# Removed 2026-09-02: the `mixed_types_df`, `temp_dir`, `float_with_integers_df` and
# `constant_columns_df` fixtures were requested by no test anywhere under tests/ (only
# `sample_df` above is, by test_pandaslib.py). They read as "these DataFrame shapes are covered
# somewhere" when nothing exercised them, and `temp_dir` duplicated pytest's builtin `tmp_path`
# while inviting new tests to use a hand-rolled fixture instead. New tests needing a temporary
# directory should use `tmp_path`; new DataFrame shapes belong next to the tests that use them.


# T-11 (audit 2026-10-15): a live-provider test that skips on an outage reads as green. Count the skipped live tests
# and print them in the summary, so an outage is visible in every run without making it a failure.
_LIVE_SKIPPED: list = []


def pytest_runtest_logreport(report):
    if report.skipped and "test_llm_live" in report.nodeid:  # skipped in setup (no --run-live) or in the call (outage)
        _LIVE_SKIPPED.append(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    if _LIVE_SKIPPED and terminalreporter.config.getoption("--run-live", default=False):  # without the option they were simply not asked for
        terminalreporter.write_line(f"live provider tests skipped (outage or missing key): {len(_LIVE_SKIPPED)}", yellow=True)


@pytest.fixture
def clock(monkeypatch):
    """A fake monotonic clock for the logginglib throttle tests; the throttle windows are reset before and after."""
    from pyutilz.core import _log_throttle
    from pyutilz.dev import logginglib as ll
    from tests.logginglib_survivors_support import _Clock

    ll.reset_log_throttles()
    fake = _Clock(now=1000.0)
    monkeypatch.setattr(_log_throttle, "time", fake)
    yield fake
    ll.reset_log_throttles()
