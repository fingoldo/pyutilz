"""Logging setup, structured function-call logging, and a Redis log handler."""

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Callable, Dict, List, Optional, Sized, Tuple

from datetime import datetime, timezone
from os.path import sep, basename
from random import random
import numbers, inspect
import functools
import sys

import threading
import time
import logging
from logging import Handler, Logger
from logging.handlers import RotatingFileHandler  # QueueHandler, TimedRotatingFileHandler

# cd C:\ProgramData\Anaconda3\Scripts
# python pywin32_postinstall.py -install

from pyutilz.core.pythonlib import filter_elements_by_type, ensure_dict_elem, lookup_in_stack
from pyutilz.text.strings import json_pg_dumps, suffixize
# Private aliases: keep logginglib's own public surface unchanged (tests/test_meta/test_api_stability.py).
from pyutilz.text.secrets_scrub import CREDENTIAL_NAME_RE as _CREDENTIAL_PARAM_NAME_RE
from pyutilz.text.secrets_scrub import redact_secrets as _redact_secrets
# pyutilz.database.db is deferred to call site (finalize_function_log() below, the only function
# that uses it) -- logginglib.py is also exposed under the generic top-level alias
# `pyutilz.logging`, which invites use by callers wanting basic Python logging setup with no DB
# connotation; pyutilz.database.db.__init__ unconditionally imports sqlalchemy/psycopg2/pymysql,
# none of which are declared by the `dev` extras group this module otherwise only needs.

EXTERNAL_IP = None
_EXTERNAL_IP_RESOLVED = False
_external_ip_lock = threading.Lock()


def get_node_external_ip() -> Optional[str]:
    """This node's externally visible IP, resolved at most ONCE per process (``None`` on failure).

    ``EXTERNAL_IP`` was declared and read but never assigned -- its only assignment was commented out
    in ``init_logging`` -- so the default-on ``include_node_ip`` field recorded ``{"ip": None}`` in
    every log row ever written. Resolution is lazy rather than at import/init time so a process that
    never logs a node IP never makes the network call. Callers that arrive while the first one is still
    looking wait for its answer: they used to get ``None``, as if the lookup had failed.
    """
    global EXTERNAL_IP, _EXTERNAL_IP_RESOLVED
    if not _EXTERNAL_IP_RESOLVED:
        with _external_ip_lock:
            if not _EXTERNAL_IP_RESOLVED:
                try:
                    from pyutilz.web import get_external_ip

                    EXTERNAL_IP = get_external_ip()
                except Exception as e:
                    logger.warning("Could not resolve this node's external IP for logging: %s", e)
                finally:
                    _EXTERNAL_IP_RESOLVED = True
    return EXTERNAL_IP


# Sane default so calling log_loaded_rows()/_message() before init_logging()
# doesn't crash with 'NoneType' object has no attribute 'info'; init_logging()
# still reassigns this to a caller-named logger when called.
logger: Logger = logging.getLogger(__name__)


def _log_filename(caller_name: str) -> str:
    """Replace only the trailing ``.py`` extension with ``.log``.

    A plain ``.replace(".py", ".log")`` is unanchored, so a filename like ``run.pytest_smoke.py``
    became ``run.logtest_smoke.log`` and distinct scripts could collide onto one log file.
    """
    if caller_name.endswith(".py"):
        return caller_name[: -len(".py")] + ".log"
    return caller_name + ".log"


def init_logging(
    custom_logger: Optional[logging.Logger] = None,
    level: int = logging.INFO,
    default_caller_name: str = "app.py",
    format: str = (  # noqa: A002 -- public API (pyutilz.__init__ alias), signature tracked by tests/test_meta/test_api_stability.py
        "%(asctime)s - %(levelname)s - %(processName)s[%(process)d]-%(threadName)s[%(thread)d]"
        "-%(filename)s-%(name)s - %(funcName)s-line:%(lineno)d - %(message)s"
    ),
    log_to_file: bool = True,
    maxBytes: int = 5_000_000,
    forced_filename: Optional[str] = None,
) -> logging.Logger:
    """Configure the root logger with file (rotating) and stream handlers.

    Args:
        custom_logger: if provided, used as-is instead of creating a named logger.
        level: logging level (e.g. logging.INFO).
        default_caller_name: fallback name when called from an IPython/Jupyter frame.
        format: logging format string.
        log_to_file: whether to attach a rotating file handler.
        maxBytes: max size of each log file before rotation.
        forced_filename: explicit caller name overriding stack inspection.

    Returns:
        The configured Logger instance.
    """
    global EXTERNAL_IP

    # EXTERNAL_IP = get_external_ip()

    if forced_filename:
        caller_name = forced_filename
    else:
        caller_name = inspect.stack()[1].filename.split(sep)[-1]  # get_script_file(__file__)
        if "ipython-input-" in caller_name or "ipykernel" in caller_name:
            caller_name = default_caller_name

    handlers: List[logging.Handler] = []
    if log_to_file:
        try:
            from concurrent_log_handler import ConcurrentRotatingFileHandler
        except Exception:
            handlers.append(RotatingFileHandler(filename=_log_filename(caller_name), backupCount=2, mode="a", encoding="utf-8", maxBytes=maxBytes))
        else:
            handlers.append(
                ConcurrentRotatingFileHandler(filename=_log_filename(caller_name), backupCount=2, mode="a", encoding="utf-8", maxBytes=maxBytes, use_gzip=True)
            )

    # The file handlers above are explicitly encoding="utf-8"; the stream handler inherits the
    # console's encoding, so a Cyrillic record (log_loaded_rows emits Russian when lang == "ru")
    # printed "--- Logging error ---" instead of the message on a console codepage that cannot
    # represent it. sys.stderr.reconfigure(errors="replace") fixes that IN PLACE -- wrapping
    # sys.stderr.buffer in a new TextIOWrapper instead would close the underlying buffer when that
    # wrapper is garbage-collected, losing stderr for the process.
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(errors="replace")
        except (ValueError, OSError) as e:
            logging.getLogger(__name__).debug("Could not set errors='replace' on sys.stderr: %s", e)
    handlers.append(logging.StreamHandler())

    logging.basicConfig(
        handlers=handlers,
        format=format,
        level=level,
        force=True,  # basicConfig() is a silent no-op if the root logger already has handlers
        # (e.g. another library/import configured logging first, or a prior test in the same
        # process called init_logging()) -- without force=True, the file/stream handlers this
        # function's docstring promises to attach would never actually get attached.
    )

    global logger

    if custom_logger is None:
        logger = logging.getLogger(caller_name)
    else:
        logger = custom_logger

    logger.setLevel(level)
    return logger


def initialize_function_log(explicit_only: bool = False, allowed_types: tuple = (numbers.Number, str)) -> dict:
    """
    Used to log execution of the parent function.
    Creates a "starting frame", where (non-default) arguments of the parent function are saved in a dict,
    and starting timestamp is added. Credentials among the arguments are masked, as :func:`logged` does.
    """

    function_name = None
    module_name = None
    params = {}

    current_frame = inspect.currentframe()

    try:
        if current_frame is None:
            raise TypeError("no current frame available (some Python implementations don't provide one)")
        current_frame = current_frame.f_back
        if current_frame is None:
            raise TypeError("no caller frame available")
        function_name = current_frame.f_code.co_name
        module_name = inspect.getfile(current_frame)
    except (AttributeError, TypeError) as e:
        logger.exception(e)
    try:
        if current_frame is None:
            raise TypeError("no caller frame available")
        params = inspect.getargvalues(current_frame).locals
        kwargs = params.get("kwargs", {})
        kwargs = filter_elements_by_type(obj=kwargs, allowed_types=allowed_types)
        if not isinstance(kwargs, dict):  # a dict input always returns a dict from filter_elements_by_type
            raise AssertionError(f"expected dict kwargs, got {type(kwargs).__name__}")
        if explicit_only:
            params = kwargs
        else:
            filtered_params = filter_elements_by_type(obj=params, allowed_types=allowed_types)
            if not isinstance(filtered_params, dict):
                raise AssertionError(f"expected dict params, got {type(filtered_params).__name__}")
            params = {**filtered_params, **kwargs}
    except (AttributeError, TypeError) as e:
        logger.exception(e)

    results_log: Dict[str, Any] = {}
    results_log["module"] = basename(module_name) if module_name else ""
    results_log["function"] = function_name
    results_log["parameters"] = _redact_parameters({key: value for key, value in params.items() if key not in _SESSION_VARS})
    _record_session(results_log, params)

    results_log["results"] = {"timing": {}}

    _init_clocks(results_log["results"]["timing"])

    return results_log


def _init_clocks(obj: dict) -> None:
    """Stamp ``obj["started_at"]`` with the current UTC timestamp."""
    obj["started_at"] = datetime.now(timezone.utc)


def _stop_clocks(obj: dict) -> float:
    """Stamp ``obj["finished_at"]`` and compute/store the elapsed ``duration`` in seconds since ``started_at``."""
    finished_at = datetime.now(timezone.utc)
    obj["finished_at"] = finished_at

    duration = (finished_at - obj.get("started_at", finished_at)).total_seconds()
    if duration < 0:
        duration = 0
    obj["duration"] = duration

    return float(duration)  # float(): obj is a plain dict, so obj.get("started_at") -- and the timedelta built from it -- is Any


def _message(activity_name: str) -> None:
    """Log ``activity_name`` at INFO level, appending "..." unless it already ends in punctuation."""
    # Guard on the STRIPPED text: a whitespace-only name is truthy but has no last character.
    stripped = activity_name.strip()
    if stripped:
        logger.info("%s%s", activity_name, "" if stripped[-1] in "!.?," else "...")


def _close_opened_activities(activities: dict) -> Optional[float]:
    """Stop the clock on every activity in ``activities`` that hasn't been finalized yet.

    Returns the duration of the last activity closed this way, or None if none were open.
    """
    # let's close unclosed acts. returns duration of last closed activity.
    last_activity_duration = None
    for activity in activities.values():
        if not activity.get("finished_at"):
            earlier_runs = activity.get("duration", 0.0)
            last_activity_duration = _stop_clocks(activity)
            activity["duration"] += earlier_runs
    return last_activity_duration


def finalize_function_log(results_log: dict, db_path: Optional[str] = None, verbose: bool = False) -> dict:
    """
    db_path: schema.table. example: logging.api_calls
    fields: list of fields. example: module, function, params, results
    """
    if "activities" in results_log["results"]:
        _close_opened_activities(results_log["results"]["activities"])

    _stop_clocks(results_log["results"]["timing"])

    if db_path:
        from pyutilz.database.db import safe_execute_values
        from pyutilz.database.db.sql_helpers import validate_sql_qualified_identifier

        # Validate table/schema-qualified path to prevent SQL injection (db_fields is a fixed internal constant, not caller-controlled)
        validate_sql_qualified_identifier(db_path)
        db_fields = "module,function,parameters,results,node,session"
        safe_execute_values(
            f"insert into {db_path} ({db_fields}) values %s",  # nosec B608 - db_path validated above; db_fields is a fixed internal constant
            [[field if not isinstance(field, dict) else json_pg_dumps(field) for field in [results_log.get(field) for field in db_fields.split(",")]]],
            replay=True,  # a row written twice does less harm than an error that costs the caller the results of the run
        )
    else:
        if verbose:
            print(results_log)  # noqa: T201 -- verbose=True is an explicit stdout-display contract (see test_finalize_function_log_verbose), not a log-volume toggle
    return results_log


def log_result(results_log: dict, key: str, value: Any, verbose: bool = True) -> None:
    """Store ``value`` under ``key`` in ``results_log["results"]``, optionally logging a message."""
    results_log["results"][key] = value
    if verbose:
        _message(f"{key}: {value}")


def log_results(results_log: dict, results: dict, verbose: bool = True) -> None:
    """Merge ``results`` into ``results_log["results"]``, optionally logging the merged dict."""
    for key, value in results.items():
        results_log["results"][key] = value
    if verbose:
        _message(f"{results}")


def log_activity(results_log: dict, activity_name: str, verbose: bool = True) -> Optional[float]:
    """Close any currently-open activity and start timing a new one named ``activity_name``.

    An activity can be started again under the same name, as in a loop over batches: its entry then holds the start and the finish of the last run, the
    total ``duration`` of all of them and their number in ``runs``.

    Returns the duration of the previously open activity that got closed, if any.
    """
    ensure_dict_elem(obj=results_log["results"], name="activities", value={})
    activities = results_log["results"]["activities"]
    last_activity_duration = _close_opened_activities(activities)

    if activity_name:
        ensure_dict_elem(obj=activities, name=activity_name, value={})
        activity = activities[activity_name]
        if activity.pop("finished_at", None):
            activity["runs"] = activity.get("runs", 1) + 1
        activity["started_at"] = datetime.now(timezone.utc)

        if verbose:
            _message(activity_name)

    return last_activity_duration


def log_loaded_rows(
    obj: Sized, source: str, source_type: str = "db_table", results_log: Optional[dict] = None, lang: Optional[str] = None, verbose: bool = False
) -> None:
    """Record the number of rows loaded from ``source`` into ``results_log["results"]["loaded"]``.

    Optionally logs a human-readable (English or Russian) message about how many rows were loaded.
    """
    if results_log is None:
        # The substituted dict must already carry "results", since the recording below indexes it
        # unconditionally -- otherwise the documented default always raised KeyError.
        results_log = {"results": {}}
    ensure_dict_elem(obj=results_log, name="results", value={})
    if source_type not in ("db_table", "file"):  # source_type only selects a display-message template below, never touches SQL/file paths
        raise AssertionError(f"source_type must be 'db_table' or 'file', got {source_type!r}")
    if lang is None:
        # globals() inside this module always resolves to pyutilz.dev.logginglib's OWN
        # namespace, never the caller's -- so this used to be a very roundabout way of always
        # getting "en" unless a caller monkeypatched this specific module's `reports_language`
        # attribute. lookup_in_stack() walks the actual call stack's frame globals, so a caller
        # that defines its own module-level `reports_language = "ru"` is now correctly found.
        lang = lookup_in_stack("reports_language") or "en"  # audit-exempt: default_via_or -- empty language means unset; the en default is intended

    sources = {
        "db_table": {"en": "DB table", "ru": "таблицы БД"},
        "file": {"en": "file", "ru": "файла"},
    }

    if lang not in ("en", "ru"):
        lang = "en"

    message = ""
    if lang == "en":
        message = f"Loaded {len(obj):_} {suffixize('row',len(obj))} from {source} {sources.get(source_type,{}).get(lang,'')}."
    elif lang == "ru":
        message = f"Загружено {len(obj):_} строк из {sources.get(source_type,{}).get(lang,'')} {source}."

    ensure_dict_elem(obj=results_log["results"], name="loaded", value={})
    ensure_dict_elem(obj=results_log["results"]["loaded"], name=source_type, value={})

    results_log["results"]["loaded"][source_type][source] = {"rows": len(obj)}

    if verbose:
        _message(message)


def _redact_credential_shaped_value(value: Any) -> str:
    """Redact a value bound for ``results_log["session"]`` (persisted / possibly printed).

    ``special_vars`` (below) are excluded from ``results_log["parameters"]`` specifically
    because they're credential-bearing by convention (``current_proxy``/``current_proxy_resolved``
    are proxy URLs of the form ``scheme://user:pass@host:port`` -- pragma: allowlist secret;
    ``login`` is a username). Simply
    relocating the raw value into a different dict key (the previous behaviour) gave zero
    confidentiality benefit -- it was still the same plaintext value, in a dict that gets
    persisted to a DB table and/or printed. Proxy URLs get their userinfo stripped (host:port is
    kept for diagnostic value); anything else is masked to its first/last 2 characters.
    """
    if not isinstance(value, str):
        return "***"
    scheme_sep = value.find("://")
    prefix = value[: scheme_sep + 3] if scheme_sep != -1 else ""
    rest = value[len(prefix) :]
    if "@" in rest:
        _, _, host_part = rest.rpartition("@")
        return f"{prefix}***@{host_part}"
    if len(value) > 4:
        return f"{value[:2]}***{value[-2:]}"
    return "***"


# Name-based credential vocabulary for ``results_log["parameters"]``: a parameter whose NAME says
# credential is redacted by value shape, and every other string parameter still goes through the
# canonical content scrubber below, so a secret arriving under an innocuous name (a whole DSN passed
# as ``url=``) is caught too. The vocabulary itself lives in ``pyutilz.text.secrets_scrub`` -- a
# second copy here is precisely the drift that module was extracted to end.


def _redact_parameters(params: dict, names: Optional[Dict[int, str]] = None) -> dict:
    """Redact ``results_log["parameters"]`` before it is persisted to ``db_path`` and/or printed.

    Two layers, because either one alone leaks: a NAME match (``password=``, ``api_key=``, ``token=``)
    masks the value whatever it looks like, and every remaining string value is run through
    :func:`pyutilz.text.secrets_scrub.redact_secrets` so a credential embedded in an ordinarily-named
    argument (a DSN in ``url=``, an ``Authorization:`` header in a ``headers=`` repr) is caught too.
    A positional argument is kept under its index, and ``names`` tells the name it has in the signature:
    the second argument of ``login("bob", "hunter2")`` is a password, whether or not the call says so.
    Non-string values (the other half of ``allowed_types``, i.e. numbers) are passed through
    unchanged -- a number carries no secret shape and log rows are queried on them.
    """
    redacted = {}
    for key, value in params.items():
        name = names.get(key, key) if names else key
        if isinstance(name, str) and _CREDENTIAL_PARAM_NAME_RE.search(name):
            redacted[key] = _redact_credential_shaped_value(value)
        elif isinstance(value, str):
            redacted[key] = _redact_secrets(value)
        else:
            redacted[key] = value
    return redacted


_SESSION_VARS = ("current_proxy", "current_proxy_resolved", "login")


def _call_params(args: tuple, kwargs: dict, explicit_only: bool, allowed_types: tuple) -> dict:
    """The call's loggable parameters: keyword args only when ``explicit_only``, else positional and keyword args."""
    f_kwargs = filter_elements_by_type(obj=kwargs, allowed_types=allowed_types)
    if not isinstance(f_kwargs, dict):  # a dict input always returns a dict from filter_elements_by_type
        raise AssertionError(f"expected dict kwargs, got {type(f_kwargs).__name__}")
    if explicit_only:
        return f_kwargs
    f_params = filter_elements_by_type(obj={i: val for i, val in enumerate(args)}, allowed_types=allowed_types)
    if not isinstance(f_params, dict):
        raise AssertionError(f"expected dict params, got {type(f_params).__name__}")
    return {**f_params, **f_kwargs}


def _positional_names(func: Callable[..., Any]) -> Tuple[List[str], str]:
    """The names of the parameters ``func`` fills from positional arguments, and the name of its ``*args`` ("" when it has none, or no signature)."""
    names: List[str] = []
    rest = ""
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):  # some callables written in C have no signature to read
        parameters = []
    for parameter in parameters:
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            names.append(parameter.name)
        elif parameter.kind is parameter.VAR_POSITIONAL:
            rest = parameter.name
    return names, rest


def _fill_call_header(
    results_log: dict, module_name: str, function_name: str, params: dict, include_node_ip: bool, names: Optional[Dict[int, str]] = None
) -> None:
    """Write module, function, redacted parameters and (optionally) the node IP into ``results_log``. ``names``: see :func:`_redact_parameters`."""
    results_log["module"] = basename(module_name)
    results_log["function"] = function_name
    # Redacted, not merely name-filtered: ``special_vars`` protected exactly three
    # hardcoded names, so any OTHER credential-bearing argument (``password=``, ``api_key=``,
    # ``token=``, a DSN in ``dsn=``/``url=``) was written verbatim into the persisted
    # ``parameters`` column on every call, success or failure.
    names = names or {}
    results_log["parameters"] = _redact_parameters({key: value for key, value in params.items() if names.get(key, key) not in _SESSION_VARS}, names)
    if include_node_ip:
        results_log["node"] = {"ip": get_node_external_ip()}


def _record_session(results_log: dict, kwargs: dict) -> None:
    """Copy the truthy session variables (proxy/login) from ``kwargs`` into ``results_log["session"]``, redacted."""
    for var in _SESSION_VARS:
        if var in kwargs:
            if kwargs[var]:
                results_log["session"] = {}
                break
    for var in _SESSION_VARS:
        if var in kwargs:
            if kwargs[var]:
                # Redacted, not just relocated: these are credential-bearing by
                # convention (proxy URLs / login), and results_log["session"] is
                # persisted to db_path and/or printed just like ["parameters"] is.
                results_log["session"][var] = _redact_credential_shaped_value(kwargs[var])


class _FinalizedCall:
    """Finalizes the log of the call made inside its ``with`` block, after recording the exception that ended the call, if one did."""

    def __init__(self, results_log: dict, db_path: Optional[str]) -> None:
        self.results_log = results_log
        self.db_path = db_path

    def __enter__(self) -> None:
        """Nothing to prepare: the log has its header and its start time already."""

    def __exit__(self, exc_type: Any, exc: Optional[BaseException], traceback: Any) -> None:
        """Record ``exc`` and finalize. The exception goes on to the caller."""
        if exc is not None:
            # A failed call is exactly the one worth a log row; record the error and finalize
            # before re-raising, otherwise the log silently contains successes only. The same goes for
            # a call that was cancelled or interrupted.
            # Scrubbed: driver exception text routinely embeds the credential it failed with
            # (psycopg2.OperationalError quotes the whole DSN, password included), and this
            # string lands in a long-lived DB log table via finalize_function_log().
            self.results_log["results"]["error"] = _redact_secrets(f"{type(exc).__name__}: {exc}")
        try:
            finalize_function_log(self.results_log, db_path=self.db_path)
        except Exception:
            # An exception raised here SUPERSEDES whatever was propagating, so a
            # transient DB/logging outage replaced every decorated call's real error with its
            # own -- and discarded the return value on the success path.
            logger.exception("finalize_function_log failed; the wrapped function's own result/exception is preserved")


# A frame of one of these is code that awaits; any other caller of a coroutine is the event loop that runs it.
_AWAITING_FRAMES = inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE | inspect.CO_ASYNC_GENERATOR


def logged(
    db_path: Optional[str] = None, explicit_only: bool = False, allowed_types: tuple = (numbers.Number, str), include_node_ip: bool = True
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator factory that logs a function call's parameters, timing, and result.

    Builds a ``results_log`` dict (injected into the decorated function's kwargs if not
    already present), records the caller's module/function name and filtered arguments,
    starts a timing clock, runs the wrapped function, then finalizes the log (optionally
    persisting it to ``db_path`` via :func:`finalize_function_log`).

    An ``async def`` function is logged from its first step to its end, not at the creation of the coroutine. The row is written by a blocking call, in the
    event loop. When an event loop runs the coroutine and no other coroutine awaits it, the module is the one that defines the function. Of a generator
    function only the creation of the generator is logged.
    """

    def decorator_logged(func: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap ``func`` so each call is logged; see :func:`logged`."""
        positional_names, rest_name = _positional_names(func)

        def open_log(args: tuple, kwargs: Dict[str, Any], module_name: str) -> _FinalizedCall:
            """Write the header and the start time of the call into its ``results_log``, which is added to ``kwargs`` when the caller passed none."""
            names = {i: positional_names[i] if i < len(positional_names) else rest_name for i in range(len(args))}
            params = _call_params(args, kwargs, explicit_only, allowed_types)
            results_log = kwargs.setdefault("results_log", {})
            _fill_call_header(results_log, module_name, func.__name__, params, include_node_ip, names)
            _record_session(results_log, {**{names[i]: value for i, value in enumerate(args)}, **kwargs})

            results_log["results"] = {"timing": {}}
            _init_clocks(results_log["results"]["timing"])
            return _FinalizedCall(results_log, db_path)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def wrapper_logged_async(*args: Any, **kwargs: Any) -> Any:
                """Log call parameters/timing, await ``func``, finalize the log, and return its result."""
                this_frame = inspect.currentframe()
                caller = this_frame.f_back if this_frame is not None else None
                if caller is not None and caller.f_code.co_flags & _AWAITING_FRAMES:
                    module_name = inspect.getfile(caller)
                else:
                    module_name = inspect.unwrap(func).__code__.co_filename
                with open_log(args, kwargs, module_name):
                    return await func(*args, **kwargs)

            return wrapper_logged_async

        @functools.wraps(func)
        def wrapper_logged(*args: Any, **kwargs: Any) -> Any:
            """Log call parameters/timing, invoke ``func``, finalize the log, and return its result."""
            this_frame = inspect.currentframe()
            caller = this_frame.f_back if this_frame is not None else None
            with open_log(args, kwargs, inspect.getfile(caller) if caller is not None else ""):
                return func(*args, **kwargs)

        return wrapper_logged

    return decorator_logged


class RedisHandler(Handler):
    """
    Logs into redis: every record is pushed to the front of the list ``LOG_DEST``, which now and then is cut to its ``LOG_SIZE`` newest entries.
    With ``LOG_SIZE=None`` the list is never cut.
    """

    def __init__(
        self,
        rc: Any,
        LOG_DEST: Optional[str] = "Logs",
        LOG_SIZE: Optional[int] = 1000,
    ) -> None:
        Handler.__init__(self)
        self.rc = rc
        self.LOG_DEST = LOG_DEST
        self.LOG_SIZE = LOG_SIZE

    def emit(self, record):
        """Push the formatted log record onto the Redis list, occasionally trimming it to ``LOG_SIZE``."""
        try:
            # Inside the try, as in the handlers of the standard library: a record with arguments that do not fit its message
            # is reported by handleError and does not raise into the code that logged it.
            msg = self.format(record)
            self.rc.lpush(self.LOG_DEST, msg)
            if self.LOG_SIZE and random() < 0.1:  # nosec B311 - probabilistic sampling to occasionally trim the redis log list, not a security/crypto use
                self.rc.ltrim(self.LOG_DEST, 0, self.LOG_SIZE - 1)  # the end index is inclusive
                print("logging list trimmed!")  # noqa: T201 -- inside logging.Handler.emit(); calling back into the logging module here risks re-entrant recursion if this handler is attached broadly (e.g. root logger)
        except Exception:
            self.handleError(record)


def debugged(max_retries: int = 3) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that drops into pdb on exception, then retries the call.

    In a non-interactive environment (no TTY on stdin) pdb would hang or
    loop forever, so the interactive breakpoint is skipped there and the
    exception is re-raised. Even when interactive, retries are capped at
    ``max_retries`` to avoid an unbounded retry loop.
    """
    import sys

    def decorator_debugged(func):
        """Wrap ``func`` with the debug-on-exception/retry behavior; see :func:`debugged`."""

        @functools.wraps(func)
        def wrapper_debugged(*args, **kwargs):
            """Call ``func``, dropping into pdb and retrying on exception (interactive sessions only)."""
            import pdb

            interactive = bool(getattr(sys, "stdin", None)) and sys.stdin.isatty()
            attempts = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
                    if logger is not None:
                        logger.exception(e)
                    attempts += 1
                    if not interactive or attempts >= max_retries:
                        raise
                    pdb.set_trace()

        return wrapper_debugged

    return decorator_debugged

# --- per-key log throttling ---------------------------------------------------------------------
#
# A hot loop that logs on every iteration turns a symptom into a second incident: the disk fills,
# the aggregator drops messages, and the one line that mattered is somewhere in fifty thousand
# copies of itself. The usual fix -- a timestamp dict beside the call site -- gets hand-rolled once
# per site, and each copy has its own lock bug.
#
# Lifted from the Upwork scrapers, where three sites had grown their own. The key is chosen by the
# caller so that independent sites never share a window: two different errors throttled together
# means the second one is invisible whenever the first is firing.
#
# `py_ci_shared.code_audit`'s `unthrottled_hot_loop_log` check looks for the call sites this exists
# to serve, so the check and the helper now live in the same package.

#: ``min_interval`` for a message that should appear once per process: ``log_throttle(key, ONCE)``.
ONCE = float("inf")

_log_throttle_lock = threading.Lock()
_log_throttle_last: Dict[str, float] = {}


def log_throttle(key: str, min_interval: float = 60.0) -> bool:
    """Return True at most once per ``min_interval`` seconds for a given ``key``.

    Intended as a guard on a log call inside a hot loop::

        if log_throttle(f"scan:gql_error:{label}"):
            log.warning("GQL error for %s: %s", cid, msg)
        else:
            log.debug("GQL error for %s: %s", cid, msg)

    The ``else`` branch matters: throttling should quieten a stream, not destroy it, and a debug
    line keeps the full history available to anyone who turns the level up.

    Take keys from a small set, such as a call site and the kind of failure: a key is remembered for the life of the process, since forgetting one
    would let a ``ONCE`` message appear again. A key made from an id or from user input adds an entry for every value.

    Monotonic rather than wall-clock, so a clock step cannot open the window early or hold it shut.
    Thread-safe; the whole check-and-stamp happens under one lock, because doing it in two steps is
    how a "once a minute" guard fires N times a minute under load.
    """
    with _log_throttle_lock:
        now = time.monotonic()
        # Absence, not 0.0, marks "never logged": time.monotonic() is time since boot on some
        # platforms, so on a freshly started machine `now - 0.0` is smaller than any sensible
        # interval and the FIRST call would be throttled - silently, and only there.
        last = _log_throttle_last.get(key)
        if last is None or now - last >= min_interval:
            _log_throttle_last[key] = now
            return True
        return False


_log_throttle_counts: Dict[str, int] = {}


def log_throttled(logger: logging.Logger, key: str, level: int, msg: str, *args: object, max_count: int = 5, exc_info: bool = False) -> None:
    """Log at most ``max_count`` times per distinct ``key``, then stay silent for that key (the last allowed line is followed by a suppression notice).

    The count-based sibling of :func:`log_throttle`, for a per-iteration ``logger.warning(...)`` in a hot loop whose first few occurrences carry the
    signal and whose rest is spam. ``key`` names the call site (and the failure shape), not the per-iteration payload: the count of a key is kept for
    the life of the process. Distinct keys count independently and share the lock and the reset of :func:`log_throttle`. ``exc_info=True`` keeps the
    traceback on the surfaced occurrences.
    """
    with _log_throttle_lock:
        n = _log_throttle_counts.get(key, 0)
        _log_throttle_counts[key] = n + 1
    if n < max_count:
        logger.log(level, msg, *args, exc_info=exc_info)
        if n == max_count - 1:
            logger.log(level, "%s: further occurrences suppressed (throttled)", key)


def log_throttle_count(key: str) -> int:
    """How many times :func:`log_throttled` has been called for ``key`` since the last reset (including the suppressed calls)."""
    with _log_throttle_lock:
        return _log_throttle_counts.get(key, 0)


def reset_log_throttles(key: Optional[str] = None) -> None:
    """Forget the throttle windows and counts of ``key``, or of every key when it is None. For tests, which must not inherit each other's state."""
    with _log_throttle_lock:
        if key is None:
            _log_throttle_last.clear()
            _log_throttle_counts.clear()
        else:
            _log_throttle_last.pop(key, None)
            _log_throttle_counts.pop(key, None)
