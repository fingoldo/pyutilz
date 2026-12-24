"""Thin wrapper over the Prefect GraphQL API for querying flow/flow-run state and coordinating concurrent ML flows."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

# `pyutilz.web.graphql` and `pyutilz.text.strings` are imported INSIDE the functions that use them: the
# `strings` package init pulls `basics`/`webtext`, which import pandas at module scope, and pandas needs
# dateutil - so a module-level import made `pip install pyutilz[prefect]` insufficient to import this file
# through a dependency nothing here uses.
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


from time import sleep
from typing import Any, Optional, Union

client = None


class PrefectUnavailableError(RuntimeError):
    """There is no client to ask, so whether a task is running is unknown."""


def connect(prefect_key: Optional[str] = None) -> None:
    """Create the module-level Prefect ``client`` from ``prefect_key`` (or from ``settings.ini``'s ``[PREFECT] prefect_key`` if not given) and hook it into the graphql helper; sets ``client`` to None if no key is available."""
    import prefect

    global client
    if prefect_key is None:
        # locals() inside a normal function scope is a DISCONNECTED SNAPSHOT dict in CPython --
        # mutating it never writes back to the real `prefect_key` fast-local variable slot, so the
        # settings.ini fallback below previously never actually took effect. Use a real dict and
        # read the resolved value back out of it instead.
        cfg: dict = {}
        from pyutilz.text.strings import configfiles

        configfiles.read_config_file(
            file="settings.ini",
            section="PREFECT",
            variables="prefect_key",
            object=cfg,
        )
        prefect_key = cfg.get("prefect_key")
    if prefect_key:
        client = prefect.Client(api_key=prefect_key)
        from pyutilz.web import graphql

        graphql.connect(client)
    else:
        client = None
    # Never the key itself: at INFO (setup_cli_logging's default) it landed in stdout, log files and
    # CI job logs on every connect().
    logger.info("prefect connect: api key %s", "provided" if prefect_key else "MISSING")

def get_schema() -> dict:
    """Return the Prefect GraphQL schema via the connected client, or ``{}`` if no client is connected."""
    from pyutilz.web import graphql

    if client: return graphql.query_schema()
    return {}

def get_flows_and_runs(flow_fields:str="id,name",run_fields:str="id,state,labels,start_time",status:Optional[str]=None) -> list:
    """Query Prefect for flows and their flow runs, optionally filtered by run ``status``; when ``status`` is given, drops flows left with no matching runs.

    Raises :class:`PrefectUnavailableError` without a client, and ``RuntimeError`` for an answer without data: an empty list means that nothing was found."""
    variables={}
    if status: variables["status"]=status
    if not client:
        raise PrefectUnavailableError("Prefect is not connected: call connect() first")
    else:
        query = """

                        query ($status: String) {
                            flow {
                                FLOW_FIELDS,
                                flow_runs(
                                    order_by: {start_time: desc},
                                    where: {state: {_eq: $status}}
                                ) {RUN_FIELDS}
                            }
                        }

                """
        query = query.replace("FLOW_FIELDS", flow_fields).replace("RUN_FIELDS", run_fields)
        from pyutilz.web import graphql

        data = graphql.execute(query=query, variables=variables).get("data")
        if data is None:
            raise RuntimeError("the Prefect query returned no data")
        flows = data.get("flow", [])
        if status:
            flows = [flow for flow in flows if len(flow.get("flow_runs", [])) > 0]
        return flows  # type: ignore[no-any-return]  # prefect GraphQL response: nested .get() chain over an untyped dict

def _flow_selected(cur_flow_id: Any, flow_id: Optional[str], except_flow_id: Optional[str]) -> bool:
    """True when a flow passes the ``flow_id`` (must match) and ``except_flow_id`` (must not match) filters."""
    if flow_id and cur_flow_id != flow_id:
        return False
    return not (except_flow_id and cur_flow_id == except_flow_id)


def _labels_match(flow_labels: set, anyof_labels: Union[set, frozenset], allof_labels: Union[set, frozenset]) -> bool:
    """True when a run's labels satisfy both label filters; each filter applies only when it is non-empty."""
    if len(anyof_labels) > 0 and not anyof_labels.intersection(flow_labels):
        return False
    return not (len(allof_labels) > 0 and not allof_labels.issubset(flow_labels))


def get_running_flows(flow_id:Optional[str]=None,except_flow_id:Optional[str]=None,except_flowrun_id:Optional[str]=None,allof_labels:Union[set,frozenset]=frozenset(),anyof_labels:Union[set,frozenset]=frozenset())->list:
    """
    flow_id - can be used to check if an instance of the same flow is already running.
    ie, no need to do inference if previous one is still running

    except_flow_id - can be used to check if instance if OTHER flows with some labels are already running.
    ie, allows training flow to wait till other ML tasks have completed

    anyof_labels - a flow run matches when it carries AT LEAST ONE of these labels.

    allof_labels - a flow run matches when it carries ALL of these labels.

    Both label filters are independent and are applied CONJUNCTIVELY when both are supplied
    (anyof_labels used to win outright, silently ignoring allof_labels). When neither is
    supplied, every running flow run matches.
    """
    flows = get_flows_and_runs(status="Running")
    if flows:
        results = []
        for flow in flows:
            cur_flow_id = flow.get("id")
            if not _flow_selected(cur_flow_id, flow_id, except_flow_id):
                continue

            for flow_run in flow.get("flow_runs", []):
                flow_run_id = flow_run.get("id")
                if except_flowrun_id:
                    if except_flowrun_id==flow_run_id: continue
                flow_labels=set(flow_run.get("labels",[]))
                if not _labels_match(flow_labels, anyof_labels, allof_labels):
                    continue
                results.append(flow)
                break
        return results
    return []

def wait_for_absense_of_tasks(
    flow_id: Optional[str] = None,
    except_flowrun_id: Optional[str] = None,
    labels: Optional[set] = None,
    sleep_seconds: int = 10,
    max_retries: int = 60,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Wait until no flow run carrying ALL of ``labels`` (default ``{"ml", "gpu"}``) is running.

    Sleeps ``sleep_seconds`` at most ``max_retries`` times; the state is re-checked after each
    sleep (so there is one final check after the last sleep) and the total wait never exceeds
    ``max_retries * sleep_seconds``. Returns True once clear, False once the retries are
    exhausted.
    """
    if labels is None:
        labels = {"ml", "gpu"}
    n = 0
    while True:
        try:
            busy = bool(get_running_flows(flow_id=flow_id, except_flowrun_id=except_flowrun_id, allof_labels=labels))
        except PrefectUnavailableError:
            raise
        except Exception as e:  # a failed query says nothing: ask again, never take it for "nothing is running"
            log = logger if logger is not None else logging.getLogger(__name__)
            log.warning("could not ask Prefect about running tasks: %s: %s", type(e).__name__, e)
            busy = True
        if busy:
            n += 1
            if n > max_retries:
                return False
            if logger:
                logger.warning("Sleeping for %s seconds (%s/%s)...", sleep_seconds, n, max_retries)
            sleep(sleep_seconds)
        else:
            return True
