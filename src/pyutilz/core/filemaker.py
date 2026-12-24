"""Filemaker integration utils."""

# *****************************************************************************************************************************************************
# IMPORTS
# *****************************************************************************************************************************************************

# -----------------------------------------------------------------------------------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# -----------------------------------------------------------------------------------------------------------------------------------------------------

from typing import Any, Optional

from time import sleep
from http import HTTPStatus
from base64 import b64encode
from urllib.parse import quote, urlsplit

from pyutilz import web
from pyutilz.core.pythonlib import get_attr
from pyutilz.text.secrets_scrub import log_excerpt

filemaker_url, filemaker_username, filemaker_password = None, None, None


def init(m_filemaker_url: str, m_filemaker_username: str, m_filemaker_password: str, allow_insecure_http: bool = False) -> None:
    """Store FileMaker connection credentials in module globals and open a session.

    Must be called once before any other function; subsequent calls re-authenticate.

    Args:
        m_filemaker_url: Base URL of the FileMaker server.
        m_filemaker_username: Account name used to authenticate.
        m_filemaker_password: Password for the account.
        allow_insecure_http: Accept an ``http://`` URL. Default False (X-14): the account name and
            password are sent as Basic auth, so a plain-http URL exposes them on the wire.

    Raises:
        ValueError: ``m_filemaker_url`` is not https and ``allow_insecure_http`` is False. Nothing is stored.
        RuntimeError: no session token could be obtained. The token was previously discarded, so
            a failed init() returned normally while ``web.connect``'s Basic-auth headers stayed in
            place -- every later post_filemaker_record then 401'd with a misleading ValueError.
            The settings that were in force before the call are in force again.
    """
    global filemaker_url, filemaker_username, filemaker_password
    scheme = urlsplit(m_filemaker_url.strip()).scheme.lower()
    if scheme != "https" and not (allow_insecure_http and scheme == "http"):
        raise ValueError(f"filemaker init: refusing non-https URL (scheme {scheme!r}); credentials would be sent in clear text")
    before = filemaker_url, filemaker_username, filemaker_password
    filemaker_url = m_filemaker_url
    filemaker_username = m_filemaker_username
    filemaker_password = m_filemaker_password
    token = None
    try:
        token = get_session_token(username=filemaker_username, password=filemaker_password)
    finally:
        if token is None:
            filemaker_url, filemaker_username, filemaker_password = before
    if token is None:
        raise RuntimeError(f"filemaker init: could not obtain a session token from {m_filemaker_url} -- not initialized.")


def get_session_token(username: Optional[str] = None, password: Optional[str] = None, max_retries: int = 10, sleep_int_seconds: int = 10) -> Optional[str]:
    """Obtain a FileMaker Data API session token, retrying on transient failures.

    Falls back to module-level credentials when username/password are not supplied.
    Returns the bearer token, which later requests of ``pyutilz.web`` then carry, or None if all attempts fail.
    """
    # Resolve to module globals at call time (def-time binding would capture the pre-init() None values).
    if username is None:
        username = filemaker_username
    if password is None:
        password = filemaker_password
    if username is None or password is None or filemaker_url is None:
        raise ValueError("filemaker username/password/url not configured; call init() first or pass them explicitly")
    headers_before = web.template_headers
    web.connect(
        m_template_headers={
            "Authorization": "Basic " + b64encode((username + ":" + password).encode()).decode(),
            "Content-Type": "application/json",
        },
    )
    token = None
    try:
        token = _request_token(filemaker_url, max_retries, sleep_int_seconds)
    finally:
        # Without a token (also after an interrupted wait) the headers from before come back: the Basic header of the token request is refused
        # everywhere else, and not with the message that makes post_filemaker_record ask for a new token.
        web.connect(m_template_headers=headers_before if token is None else {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    return token


def _request_token(url: str, max_retries: int, sleep_int_seconds: int) -> Optional[str]:
    """Ask the server at ``url`` for a session token up to ``max_retries`` times; None when no answer had one."""
    for attempt in range(max_retries):
        res = web.get_url(url + "/sessions", b_random_ua=False, verb="post")
        if res is None:
            logger.warning("No response while getting filemaker session token")
        elif res.status_code != HTTPStatus.OK:
            # X-14: the body is truncated; an error page can echo request details, so keep the log line short.
            logger.warning("Error %s while getting filemaker session token: %s", int(res.status_code), log_excerpt(res.text))
        else:
            token = _token_of(res)
            if token is not None:
                return token
        if attempt < max_retries - 1:
            # No sleep after the LAST attempt: there is nothing left to wait for, and the defaults
            # added a full 10 s of dead time to every failed boot.
            sleep(sleep_int_seconds)
    return None


def _token_of(res: Any) -> Optional[str]:
    """The session token in a successful answer, or None after a warning.

    Log the response's SHAPE only, never its content: the warnings come exactly when the
    token is not a str at response.token -- which includes a deployment returning a live
    token under a different key/nesting, so the body may still carry the bearer token itself.
    Logs are durable and aggregated; credentials must not reach them.
    """
    try:
        answer = res.json()
    except ValueError:  # a login page of a proxy, for one, comes with status 200 as well
        logger.warning("The answer to the request for a filemaker session token is not JSON; length=%d", len(res.text))
        return None
    response_field = get_attr(answer, "response", {})
    token = get_attr(response_field if isinstance(response_field, dict) else {}, "token")
    if token and isinstance(token, str):
        return token
    logger.warning("Empty/invalid filemaker session token; response keys=%s", sorted(answer) if isinstance(answer, dict) else type(answer).__name__)
    return None


def simplify_types(obj: dict, sep: str = ",") -> dict:
    """FM does not accept fields that are lists & dicts easily.

    Returns a NEW dict; ``obj`` is left untouched. ``obj.copy()`` used to copy only the iteration
    view, so the caller's own dict silently lost its list/dict fields and its None-valued keys.
    """
    res = {}
    for key, val in obj.items():
        if isinstance(val, list):
            res[key] = sep.join([str(el) for el in val])
        elif isinstance(val, dict):
            res[key] = str(val)
        elif val is not None:
            res[key] = val
    return res


def post_filemaker_record(filemaker_url: str, layout: str, data: dict, num_attempts: int = 3) -> bool:
    """Create one record from ``data`` in ``layout``, refreshing the auth token if needed.

    The insert is sent again, up to ``num_attempts`` times, only when the server has certainly not carried it out: it refused an expired token, or no
    connection to it came about.

    Returns True on success; raises ValueError if the token cannot be refreshed, if the server refuses the record, or if it cannot be reached. When the
    connection broke after the insert had been sent, the message says that the record may have been created: look for it before you insert it again.
    """
    last_error: Any = None
    for _ in range(num_attempts):  # retry-safe: sent again only after the server refused the token or could not be reached
        try:
            res = web.get_url(filemaker_url + f"/layouts/{quote(str(layout), safe='')}/records/", verb="post", json=data, idempotent=False)
        except Exception as e:
            logger.error("Exception %s when inserting into filemaker object %s", e, data)
            raise ValueError(f"Filemaker insert failed, but the record may have been created: {e}") from e
        if res is None:
            last_error = ValueError("web.get_url() returned no response")
            logger.error("No response when inserting into filemaker object %s", data)
        elif res.status_code == HTTPStatus.OK:
            return True
        elif res.status_code == 401 and "Invalid FileMaker Data API token" in res.text:
            last_error = f"status {res.status_code}: {log_excerpt(res.text)}"
            logger.warning("Refreshing the filemaker token...")
            if not get_session_token(username=filemaker_username, password=filemaker_password):
                raise ValueError("Could not refresh the token")
        else:
            body = log_excerpt(res.text)
            logger.error("Exception %s when inserting object details %s", str(int(res.status_code)) + ": " + body, data)
            raise ValueError(f"Filemaker insert failed with status {res.status_code}: {body}")
    # All attempts exhausted via transient errors: surface the failure instead of returning None silently.
    raise ValueError(f"Filemaker insert failed after {num_attempts} attempts: {last_error}")
