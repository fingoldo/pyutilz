"""When a statement may be sent once more after a failed attempt.

``basic_db_execute`` asks this module after every failure. The answers depend only on the error and on the text of the
statement; nothing here talks to the database.
"""

import re
from enum import Enum
from typing import Any, NamedTuple, Optional

from ._common import InterfaceError, OperationalError, psycopg2, sql

# SQLSTATE codes of a server that shuts down, starts up or ends an idle session: it did not apply the statement.
_SESSION_ENDED_CODES = frozenset({"57P01", "57P02", "57P03", "57P05"})

# SQLSTATE codes of a serialization conflict and a deadlock: the statement was rolled back, and the connection can go on.
ROLLED_BACK_CODES = frozenset({"40001", "40P01"})

# SQLSTATE code of a DECLARE whose cursor name is taken. The text of the message depends on the language of the server.
_DUPLICATE_CURSOR_CODE = "42P03"

# Blanks, parentheses and comments in front of the first word of a statement.
_BEFORE_FIRST_WORD = r"(?:[\s(]|--[^\n]*\n|/\*(?:[^*]|\*(?!/))*\*/)*"
_READ_START_RE = re.compile(_BEFORE_FIRST_WORD + r"(?:select|with|values|table|show)\b", re.IGNORECASE)
# The words of a statement that writes, and a second statement after a semicolon. They count inside quotes and comments as well:
# a read that is taken for a write is only not repeated.
_WRITE_RE = re.compile(r"\b(?:insert|update|delete|merge|into)\b|;\s*\S", re.IGNORECASE)
# Statements that work in several transactions, so an error can leave a part of them applied.
_SEVERAL_TRANSACTIONS_RE = re.compile(_BEFORE_FIRST_WORD + r"(?:call|do)\b|.*\bconcurrently\b", re.IGNORECASE | re.DOTALL)


class Call(NamedTuple):
    """The arguments of one ``basic_db_execute`` call that are the same for every page of rows and for every attempt."""

    ex_type: str
    statement: Any
    cursor_factory: Any
    cursor_name: Optional[str]
    return_cursor: bool
    itersize: Optional[int]
    page_size: int
    max_retries: Optional[int]
    replay: Optional[bool]

    @property
    def preview(self) -> str:
        """The start of the statement, for log lines."""
        return str(self.statement)[:500]


class Outcome(Enum):
    """What a failed attempt says about the statement."""

    NOT_APPLIED = "not applied, and another attempt can succeed"
    FINAL = "refused by the server, or half of a transaction that is gone"
    UNKNOWN = "the connection broke before the answer, so it may have been applied"


def _statement_text(statement: Any) -> str:
    """The SQL text of a statement; the identifiers and literals of a composed one are left out."""
    if isinstance(statement, bytes):
        return statement.decode("utf-8", "replace")
    if isinstance(statement, sql.Composed):
        return " ".join(_statement_text(part) for part in statement.seq)
    if isinstance(statement, sql.SQL):
        return str(statement.string)
    return statement if isinstance(statement, str) else ""


def only_reads(statement: Any) -> bool:
    """True for a single ``select``/``with``/``values``/``table``/``show`` statement that contains no word of a writing one.

    A function with side effects that a ``select`` calls cannot be seen here; its caller has to pass ``replay=False``.
    """
    sql_text = _statement_text(statement)
    return _READ_START_RE.match(sql_text) is not None and _WRITE_RE.search(sql_text) is None


def in_transaction(conn: Any) -> bool:
    """True when the caller has opened a transaction with a ``begin`` of its own; the module itself runs in autocommit mode."""
    status = getattr(conn, "get_transaction_status", None)
    return status is not None and status() in (psycopg2.extensions.TRANSACTION_STATUS_INTRANS, psycopg2.extensions.TRANSACTION_STATUS_INERROR)


def is_cursor_collision(error: Exception, call: Call) -> bool:
    """True when the name of the server-side cursor is still taken by an earlier one."""
    if call.cursor_name is None:
        return False
    return getattr(error, "pgcode", None) == _DUPLICATE_CURSOR_CODE or ("cursor" in str(error) and "already exists" in str(error))


def may_be_lost_connection(error: Exception) -> bool:
    """True for every class of error that the loss of the connection can raise.

    ``OperationalError`` and ``InterfaceError`` are the usual ones. When libpq has not noticed the loss itself, as before version 14
    for some socket errors on Windows, psycopg2 raises a plain ``DatabaseError`` without an SQLSTATE code.
    """
    if isinstance(error, (OperationalError, InterfaceError)):
        return True
    return type(error) is psycopg2.DatabaseError and getattr(error, "pgcode", None) is None


def outcome_of(error: Exception, call: Call, sent: bool, inside_transaction: bool) -> Outcome:
    """What ``error`` says about the statement; ``sent`` tells whether the driver was asked to send it at all.

    Code 08 stands for a connection that failed between the server and something behind it (a pooler, a foreign server), so it
    answers nothing, like a missing code.
    """
    if is_cursor_collision(error, call):
        return Outcome.NOT_APPLIED
    if inside_transaction or not may_be_lost_connection(error):
        # The earlier statements of a transaction are gone with its connection; the rest of it must not be applied alone.
        return Outcome.FINAL
    if not sent or isinstance(error, InterfaceError):
        # psycopg2 raises InterfaceError for a closed cursor or connection, before it sends anything.
        return Outcome.NOT_APPLIED
    code = getattr(error, "pgcode", None)
    if code is None or code.startswith("08"):
        return Outcome.UNKNOWN
    if code in _SESSION_ENDED_CODES | ROLLED_BACK_CODES and not _SEVERAL_TRANSACTIONS_RE.match(_statement_text(call.statement)):
        return Outcome.NOT_APPLIED
    return Outcome.FINAL


def may_repeat(outcome: Outcome, call: Call) -> bool:
    """Whether the statement can be sent once more without the risk of applying it twice."""
    if outcome is Outcome.UNKNOWN:
        return only_reads(call.statement) if call.replay is None else call.replay
    return outcome is Outcome.NOT_APPLIED
