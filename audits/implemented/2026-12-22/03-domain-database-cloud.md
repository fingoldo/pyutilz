# DBC domain audit: src/pyutilz/database (db package, psycopg2_pool, redislib, deltalakes) and src/pyutilz/cloud

## Summary

Scope: git master at commit 10d19e9, read-only. Every cited line was re-opened after drafting and the quoted text matched.

**Read in full:** database/db/connection.py, execution.py, schema.py, upsert.py, sql_helpers.py, sqlite.py, regjobs.py, legacy.py, _common.py, __init__.py; database/psycopg2_pool.py, redislib.py, deltalakes.py; cloud/cloud.py, cloud/mailru.py, cloud/__init__.py; text/strings/configfiles.py lines 1-80 (the read_config_file entry point and its section loop, which is the only part the findings depend on).

**Skimmed:** text/strings/configfiles.py lines 80 onward (value decoding helpers, not in any finding's path); database/__init__.py (69-line package facade) and database/exceptions.py (34 lines) were not opened.

**Reproduced with scratch scripts (no DB, no network, one python process at a time):**
- DBC-1: basic_db_execute executes an INSERT twice after one OperationalError (observed "execute calls for one logical INSERT: 2").
- DBC-2: redislib.rexecute sends INCR twice after one RedisConnectionError (observed "server-side INCR calls: 2 returned: 2").
- DBC-3: read_config_file with no [S3] section returns True with None values; connect_to_s3 then returns a boto3 resource (observed "return: True creds: {'aws_access_key_id': None, 'aws_secret_access_key': None}" and "connect_to_s3 returned: s3.ServiceResource").
- DBC-4: timestamp_update_fields without history_table_name produces SQL with no last_seen update.
- DBC-5: conflict_fields=[] with on_conflict_update_fields=["v"] produces "on conflict do nothing".
- DBC-6: list_public_folder with a response lacking "count" returned 500 of 510 entries.
- DBC-7: public_file_url with name "data set#1.tar.gz" returns "https://cdn.example/a/b/data set#1.tar.gz" unquoted.
- DBC-8: create_enum_from_table with labels "red" and "Red" yields members ['RED', 'BLUE'] (id 2 lost).
- DBC-12: insert_sqllite_data returns 0 both for a failing duplicate-key insert and for an empty input.
- DBC-13: get_table_fields(..., excluding="id, name") still lists name.
- DBC-15: update_if_now("knowledge_at", ...) returns the DO UPDATE clause.

**Reviewed by reading, not reproduced against a live service:** DBC-9, DBC-10, DBC-11, DBC-14, DBC-16, DBC-17.

**Checked and found clean (no finding):** SQL identifier validation in sql_helpers and every builder that splices names; returning-clause validation; JSON path regex; partition naming and date walk; regjobs SQL shape; cloud s3_file_exists 404 handling and the bounded retry in get_from_s3_or_cache; the zip-unpack failure branch; deltalakes lock-file naming and timeout handling; psycopg2_pool _reset_pool expected/_used guard (C-02 fix present); connection-replacement close (R-01) and engine dispose (R-02); per-thread cursor cache introduced by the 2026-07-21 round.

**Prior dispositions checked:** audits/implemented 2026-09-02/09, 2026-09-03/06 and 09, 2026-10-15/01 and 02 were grepped for every symbol above. The F01 (upsert UPDATE without WHERE), F45, F53, F54, F59, F47, F19 and log_to_db level items are fixed in the current code and are not re-raised. connect_to_s3 is listed in 2026-09-03/06 as intended to return None on unreadable credentials; DBC-3 is a different path (read_config_file returns True), so it is a new finding and not a re-raise.

**Counts by severity after verification:** P0 0, P1 5, P2 19, P3 16. Total 40, of which 23 were added by the verifier. Verdicts: CONFIRMED 36, PLAUSIBLE 3, REFUTED 1.

Original auditor count: P0: 0. P1: 2 (DBC-1, DBC-2). P2: 10 (DBC-3 to DBC-12). P3: 5 (DBC-13 to DBC-17). Total 17 findings.

**Verifier note (2026-12-22):** every finding was re-checked against the source. DBC-10 is refuted; DBC-2, DBC-6 and DBC-12 were lowered. Two items the audit listed as clean are not: the regjobs SQL shape (DBC-19) and the zip-unpack failure branch (DBC-31), and the deltalakes lock naming has a gap (DBC-32). The new findings were reproduced with fakes, sqlite, or the real psycopg2 against an in-process protocol stub. No real PostgreSQL, Redis, S3 or mail.ru was used, so statements about how a PostgreSQL server reacts come from its documented rules.

## Findings

### DBC-1 (P1) basic_db_execute replays a non-idempotent statement after an OperationalError or InterfaceError - src/pyutilz/database/db/execution.py:232

- **Disposition**: RESOLVED - f67f7f4: a statement is sent again only when it certainly was not applied, or when it just reads; replay=True allows it for a write. Tests: tests/database/test_replay.py, TestALostConnection in tests/database/test_execution.py (real driver against an in-process server).
- **Verification**: CONFIRMED - the retry branch (execution.py:232-244) re-runs the statement whatever it was. Scope is wider than stated: psycopg2 maps QueryCanceled (statement_timeout), LockNotAvailable and DiskFull to subclasses of OperationalError (checked with issubclass), so those are also retried up to 5 times with a full reconnect each time. Citation correction: regjobs.py has 113 lines; the regjobs_poll call is at regjobs.py:50.
- **Problem**: The retry branch catches OperationalError and InterfaceError, reconnects, and loops back to re-run the same statement. The code is:
  `except (OperationalError, InterfaceError) as e:` ... `_reconnect_for_retry()` ... `continue  # Retry the operation`.
  The connection is in autocommit mode (connection.py:100), so the server may already have committed the statement when the client sees the connection drop. The retry then applies it a second time. The same path serves db_command insert/update, log_to_db (execution.py:669) and regjobs_poll (regjobs.py:153), so a claim can be re-applied on top of itself.
- **Failure scenario**: safe_execute("insert into t(a) values (%s)", (1,)) where the server commits and the socket drops before the reply. Observed in a fake cursor that raises OperationalError after execute: "execute calls for one logical INSERT: 2". In production the same happens with a real duplicate row (or a second job claim in regjobs_poll whose first attempt already set taken_by and started_at, so the retry returns no row and the caller believes the job is not its own).
- **Suggested fix**: Retry only failures that happen before the statement is sent (connect-time failures), or make replay an explicit opt-in (for example retry_on_connection_loss=True, default False) and document that DML replay is at-least-once. Regression test: a fake cursor whose execute raises OperationalError once; assert execute was called exactly once with the default arguments, and that the opt-in restores the current retry behaviour.
- **Suggested fix (verifier correction)**: also exclude QueryCanceled, LockNotAvailable and DiskFull from the reconnect path: the connection is healthy, so they must be re-raised at once.

### DBC-2 (P2) rexecute retries every redis-py command on ConnectionError, including non-idempotent writes - src/pyutilz/database/redislib.py:116

- **Disposition**: RESOLVED - fixed in 4c0e4ee: rexecute repeats a command only when it is safe to run twice or when the error proves that it did not run (replay=True lifts that), and rconnect switches off redis-py's own repeats; tests in tests/database/test_redislib_server.py
- **Verification**: CONFIRMED - by reading redislib.py:116-124; the replay follows from the loop. Lowered to P2: retrying is the documented purpose of the wrapper, only the at-least-once effect is undocumented. tests/test_redislib.py::TestExecute::test_a_transient_failure_is_retried_until_it_succeeds and tests/test_db_extra.py::test_rexecute_transient_then_success pin the retry, so a default-off fix must update them.
- **Problem**: The loop calls `res = method(*args, **kwargs)` and, on `except RedisConnectionError as e:` (line 124), sleeps and calls the method again until max_retries (None means forever). The docstring frames this as "Safely execute any Redis command", and the retry is not limited to read-only commands.
- **Failure scenario**: rexecute("incr", "counter") where the server applies INCR and the reply is lost. Observed: "server-side INCR calls: 2 returned: 2" (one increment is applied twice). The same applies to rpush, lpush, sadd with side effects, and to a retried eval.
- **Suggested fix**: Do not retry by default when the command is not known to be idempotent; keep retry for a whitelist of read commands, or require an explicit retry=True. Regression test: fake client whose incr raises RedisConnectionError after incrementing; assert one server-side call by default.
- **Suggested fix (verifier correction)**: keep the retry for commands known to be idempotent (get, set, hget, hset, expire, delete, exists) and do not replay the others unless retry=True is passed.

### DBC-3 (P2) read_config_file returns True for a missing file or section, so connect_to_s3 silently falls back to ambient AWS credentials - src/pyutilz/text/strings/configfiles.py:55, src/pyutilz/cloud/cloud.py:99

- **Disposition**: RESOLVED - fixed in c923e72 and 03350f2: connect_to_s3 returns None with a warning when a credential is missing and does not fall back to the account of the machine; read_config_file reports a missing file or section (tests/test_cloud.py, tests/test_configfiles.py::TestRead).
- **Verification**: CONFIRMED - by reading: _read_section_values (configfiles.py:70-79) turns every lookup failure into None and read_config_file returns True at line 65. The test of that time (missing section passes None credentials), since replaced by test_without_both_credentials_it_does_not_connect, asserts the opposite of the connect_to_s3 docstring (Session(None, None) and ambient fallback), so the code and the docstring contradict each other and one must change.
- **Problem**: read_config_file reads the file, loops over the requested variables, and `_read_section_values` (lines 70-79) stores None for every variable whose lookup fails. A missing file or a missing [S3] section raises nothing, so the function returns True (line 65). connect_to_s3 then does `if read_config_file(...)`: True, reads creds.get(...) which are None, and calls `boto3.Session(aws_access_key_id=None, aws_secret_access_key=None)`, which falls back to environment variables, ~/.aws/credentials or an IAM role, and stores the resource in the module global s3. The docstring of connect_to_s3 says it returns None when credentials could not be read.
- **Failure scenario**: settings.ini is misnamed or lacks [S3]. Observed: "return: True creds: {'aws_access_key_id': None, 'aws_secret_access_key': None}" and "connect_to_s3 returned: s3.ServiceResource | module s3 set: True". The process runs under whatever ambient identity is present (possibly a different account) and the error appears only at the first real S3 call, or never if the ambient identity works.
- **Suggested fix**: In connect_to_s3, return None (and leave s3 unset) unless both values are non-empty strings; optionally make read_config_file return False when the file is absent or the requested section is missing. Regression test: connect_to_s3 on a settings file with no [S3] section returns None and leaves cloud.s3 None (boto3 patched to fail the test if Session is called).
- **Suggested fix (verifier correction)**: the owner has to pick the contract. If ambient fallback is wanted, correct the docstring and log a WARNING naming the missing file or section; if not, return None and change the test named above.

### DBC-4 (P2) build_upsert_query silently drops timestamp_update_fields when no history table is given - src/pyutilz/database/db/upsert.py:261 and :423

- **Disposition**: RESOLVED - every upsert that reads changed rows back has a RETURNING list, whatever the options (2955d18); the 1152 combinations a real PostgreSQL 15 refused before are gone, and a grid test checks that no writing CTE is read without RETURNING
- **Verification**: CONFIRMED - reproduced: without history_fields the SQL has no last_seen. hash_fields and returning_fields are dropped in the same silent way. Note that the same call is rejected by PostgreSQL anyway, see DBC-20.
- **Problem**: The timestamp UPDATE is emitted only inside _history_query (`if len(timestamp_update_fields) > 0:` at line 261), which runs only when history_table_name is set (line 411). The else branch at lines 423-424 is `query += " select 1 from fresh_data"`. timestamp_update_fields is validated (lines 262-264 are reached only in the history path), so a caller who passes it without history gets no error and no timestamp update.
- **Failure scenario**: build_upsert_query(["id","v"], "t", conflict_fields=["id"], timestamp_check_fields=["seen"], timestamp_update_fields=["last_seen"]). Observed: the generated SQL ends with "select 1 from fresh_data" and "last_seen" never appears. A caller relying on last_seen to record "last checked and changed" silently never gets it.
- **Suggested fix**: Raise ValueError in build_upsert_query when timestamp_update_fields is non-empty and history_table_name is not set, or emit the UPDATE for the no-history case. Regression test: the no-history call with timestamp_update_fields either raises or produces an UPDATE on last_seen.
- **Suggested fix (verifier correction)**: handle together with DBC-20; raise ValueError for timestamp_update_fields or hash_fields given without a history table, and honour returning_fields.

### DBC-5 (P2) build_upsert_query with empty conflict_fields silently turns an update request into DO NOTHING - src/pyutilz/database/db/upsert.py:155 and :166-176

- **Disposition**: RESOLVED - options that nothing would use raise ValueError naming the missing argument instead of being dropped (2955d18)
- **Verification**: CONFIRMED - reproduced: conflict_fields=[] with on_conflict_update_fields=['v'] emits a bare 'on conflict do nothing'.
- **Problem**: The DO UPDATE branch requires `conflict_fields is not None and len(conflict_fields) > 0 and len(on_conflict_update_fields) > 0` (line 155). With conflict_fields=[] that is False, so the code reaches `if conflict_fields:` (line 166), which is also False, and returns the bare `"on conflict do nothing "` (line 176). on_conflict_update_fields is accepted and dropped without a message.
- **Failure scenario**: build_upsert_query(["id","v"], "t", conflict_fields=[], on_conflict_update_fields=["v"]). Observed SQL: "insert into t (id,v) select id,v from data on conflict do nothing". Rows that collide are silently kept with stale values, and the caller gets no error.
- **Suggested fix**: Raise ValueError when on_conflict_update_fields is non-empty and conflict_fields is empty (PostgreSQL requires a conflict target for DO UPDATE). Regression test: the call above raises ValueError.

### DBC-6 (P3) list_public_folder stops after the first page when the API response has no "count" key - src/pyutilz/cloud/mailru.py:125-127

- **Disposition**: RESOLVED - fixed in c923e72: without a count the list is read up to an empty page, and a page that comes twice is an error (tests/test_mailru.py::TestPagingStopCondition::test_without_a_count_only_an_empty_page_is_the_end, test_a_server_that_gives_the_same_page_for_ever_is_not_asked_for_ever).
- **Verification**: PLAUSIBLE - the code behaves as described when count is absent, but nothing shows that the API ever omits it: the module and its author's use rely on count being present, and the only evidence is a hand-made payload. Lowered to P3 as cheap hardening.
- **Problem**: The termination test is `counts = body.get("count") or {}` followed by `if offset >= int(counts.get("files", 0)) + int(counts.get("folders", 0)): return`. If count is absent, the total is 0, so the loop returns after the first page of _PAGE_LIMIT=500 entries even when more exist. No warning is logged.
- **Failure scenario**: A 510-entry folder whose listing response carries no count object. Observed with a fake _get_json: "entries returned: 500". A mirror check built on list_public_folder ("check the mirror is complete before trusting it") then passes on a truncated listing.
- **Suggested fix**: Treat a missing count as unknown: keep paging until an empty page is returned (the `if not page: return` at line 121 already handles the end), or raise when count is missing. Regression test: a fake _get_json returning 500 then 10 entries with no count, expecting 510 entries.

### DBC-7 (P2) public_file_url does not percent-encode the file name, so names with "#", "?" or spaces address a different resource - src/pyutilz/cloud/mailru.py:90-92

- **Disposition**: RESOLVED - fixed in c923e72: names are quoted in every address, and a link is taken apart by urlsplit (tests/test_mailru.py::TestNames).
- **Verification**: CONFIRMED - reproduced offline. 'data set.tar' raises http.client.InvalidURL (URL can't contain control characters) and a Cyrillic name raises UnicodeEncodeError, so open_public_file cannot open any file whose name has a space or a non-ASCII letter. '#' and '?' are sent as a different path. weblink_of has a related gap: a link copied with '?weblink=x' keeps the query string (observed 'a/b?weblink=x').
- **Problem**: `return f"{download_host()}/{weblink_of(folder_url)}/{name}"` splices the name verbatim. A "#" starts a URL fragment (the server never sees the rest), a "?" starts a query string, and spaces are sent raw. open_public_file builds its Request from this URL.
- **Failure scenario**: public_file_url("https://cloud.mail.ru/public/a/b", "data set#1.tar.gz") returns "https://cdn.example/a/b/data set#1.tar.gz" (observed with download_host patched). The request asks the server for "data set" with fragment "1.tar.gz", which is either a 404 or the wrong object; a name containing "?" can return a different object.
- **Suggested fix**: Quote the name with urllib.parse.quote(name, safe="") (keep "/" only if nested paths are intended). Regression test: the URL for "data set#1.tar.gz" contains "data%20set%231.tar.gz".
- **Suggested fix (verifier correction)**: quote each path segment of the name with quote(name, safe='/'), and strip the query and fragment in weblink_of. Tests: names with a space, a Cyrillic letter and '#'.

### DBC-8 (P2) create_enum_from_table silently drops members whose labels collide after upper-casing, and crashes on a NULL label - src/pyutilz/database/db/schema.py:404

- **Disposition**: RESOLVED - a partition name longer than the 63 bytes PostgreSQL keeps is refused with ValueError instead of being cut to the name of another partition (2955d18)
- **Verification**: CONFIRMED - by reading schema.py:404: the dict is keyed by the upper-cased label, so the later row wins; .upper() on None raises AttributeError.
- **Problem**: `dct[desc_field.upper()] = id_field` keys the enum by the upper-cased label. Two labels that differ only by case ("red" and "Red") map to one key, and the later row overwrites the earlier, so one enum member disappears with no log line. A NULL desc_field raises AttributeError from .upper().
- **Failure scenario**: safe_execute returns [(1,"red"),(2,"Red"),(3,"blue")]. Observed: members ['RED', 'BLUE'], id 2 lost. Code that looks up the enum member for id 2 later fails with a KeyError far from the cause.
- **Suggested fix**: Detect a duplicate key and raise ValueError naming both ids; skip or reject NULL labels explicitly with a message. Regression test: the three-row input above raises, and a NULL label raises a clear ValueError rather than AttributeError.

### DBC-9 (P2) basic_db_execute(return_cursor=True) returns the per-thread shared cursor, so the next query on the same thread overwrites the caller's result - src/pyutilz/database/db/execution.py:172 and src/pyutilz/database/db/connection.py:262

- **Disposition**: RESOLVED - f67f7f4: a cursor returned to the caller is a new one, not the shared cursor of the thread. Test: TestCursors::test_a_returned_cursor_keeps_its_rows.
- **Verification**: CONFIRMED - now reproduced with the real psycopg2 against an in-process protocol stub: after a second query on the thread, the first returned cursor yielded [(22,)], the rows of the second query.
- **Problem**: For unnamed cursors get_cursor returns the cached object (`cur = thread_cursors[cursor_type]`, connection.py:263) and _finish_execution hands that same object back (`if return_cursor: return local_cur`, execution.py:172-173). The next safe_execute on the same thread re-executes on that object, which replaces its result set. The docstring says only that the cursor is returned, not that it is shared.
- **Failure scenario**: c = safe_execute("select id from a", return_cursor=True); safe_execute("select id from b"); c.fetchall() returns rows from table b, not a. Not reproduced against a live database; this follows from psycopg2 cursor semantics and the cache code above.
- **Suggested fix**: Give callers that set return_cursor a fresh unnamed cursor (do not read from the cache), or document the sharing and raise when return_cursor is combined with an unnamed cursor. Regression test: two statements on one thread with return_cursor=True on the first; assert the first cursor still yields its own rows (mocked cursor factory suffices).

### DBC-10 (P3) get_connection retries drain dead idle connections when another thread's checkout blocks the pool reset - src/pyutilz/database/psycopg2_pool.py:117-121 and :197-202

- **Disposition**: NOT A DEFECT - as reported, only one idle connection was ever kept, so there was nothing to drain; since DBC-37 more are kept, and a dead idle one no longer uses up an attempt (4c0e4ee, tests/database/test_psycopg2_pool_server.py)
- **Verification**: REFUTED - the pool is created with minconn=1 (psycopg2_pool.py:98-100) and psycopg2's putconn keeps a returned connection only while fewer than minconn are idle. Observed with the real psycopg2: 4 connections borrowed and returned left 1 idle and closed 3. More than one dead idle connection therefore cannot build up, so max_retries=3 cannot be exhausted this way. See DBC-37 for the real cost of minconn=1.
- **Problem**: After the C-02 fix, _reset_pool(expected=pool) returns early whenever `getattr(_pool, "_used", None)` is non-empty (lines 120-121), that is, whenever any other thread holds a connection. psycopg2's ThreadedConnectionPool.getconn() returns idle connections first, so after a server restart each retry in get_connection (lines 197-202) pops one more dead idle connection, fails the SELECT 1, and closes it. Once more than max_retries dead idle connections exist, the function raises OperationalError even though the database is reachable again. This is a consequence of the C-02 fix (audits/implemented/2026-10-15/01_concurrency.md), not a re-raise of it.
- **Failure scenario**: pool_max=8 with 8 idle connections killed by a server restart, while another thread holds one connection. get_connection(dsn) with the default max_retries=3 raises after three dead connections are discarded, although a fresh connection would succeed. Not reproduced, by reading (psycopg2 getconn ordering).
- **Suggested fix**: When a retry sees a failed health check, discard the connection and continue with a fresh one (for example by calling _ensure_pool and opening a new connection directly, bypassing idle ones), or count only connection-creation failures against max_retries. Regression test: a fake pool with three dead idle connections and one fresh one; assert get_connection returns the fresh one with max_retries=3.
- **Suggested fix (verifier correction)**: none needed for the described scenario.

### DBC-11 (P2) execute_alchemy retries every exception, including permanent SQL errors, and replays statements whose commit may already have applied - src/pyutilz/database/db/execution.py:731-741

- **Disposition**: RESOLVED - f67f7f4: execute_alchemy repeats only a failure to connect and a statement the server rolled back. Tests: TestExecuteAlchemy.
- **Verification**: CONFIRMED - by reading: except Exception at execution.py:738 covers everything, and the 3 s sleep also runs after the final failure, so a syntax error surfaces after 9 s, not 6. tests/test_db_execution_effects_reach_the_cursor.py::TestTheRawEscapeHatchCommits::test_a_transient_failure_is_retried pins the retry of a transient failure.
- **Problem**: The loop catches `except Exception as e:` (line 738), sleeps and retries, for any error. A syntax error or permission failure is retried three times with a 3-second sleep. A connection drop after a server-side commit (connection.commit() at line 736) is retried as a fresh execution, so an INSERT can be applied twice. This is the same replay class as DBC-1 on the SQLAlchemy path.
- **Failure scenario**: execute_alchemy("insert into t values (1)") where the commit reaches the server and the reply is lost. The retry inserts again. For a syntax error the caller waits about 6 seconds before the error surfaces, with three copies of the traceback in the log. Not reproduced against a live database, by reading.
- **Suggested fix**: Retry only sqlalchemy.exc.OperationalError/DBAPI disconnect errors that occur before the statement is sent, or make retry opt-in. Regression test: a statement that raises a non-connection error is attempted once; a connection error on commit is not silently retried without the opt-in flag.
- **Suggested fix (verifier correction)**: keep the retry for connect-time errors only, and do not sleep after the last attempt.

### DBC-12 (P3) insert_sqllite_data returns 0 on a failed insert, which is the same value as an empty input - src/pyutilz/database/db/sqlite.py:94-103

- **Disposition**: RESOLVED - documented: 0 for non-empty data means the batch failed and was rolled back; the value itself is pinned by a test (2955d18)
- **Verification**: CONFIRMED - the return value is ambiguous as described, but the failure is logged and tests/test_sqlite.py::TestInsert::test_a_failing_batch_inserts_nothing_and_returns_zero pins it, so this is a contract weakness. Lowered to P3.
- **Problem**: The except branch rolls back and returns 0 (line 103). The success path returns len(values_list). A caller summing the return value cannot distinguish "nothing to insert" from "the insert failed and was rolled back". The function's own comment at lines 97-102 identifies this ambiguity for uncommitted rows but the return value keeps it.
- **Failure scenario**: insert_sqllite_data("t", [{"id":1,"v":"b"}], ...) against an existing id 1 logs the IntegrityError and returns 0; insert_sqllite_data("t", [], ...) also returns 0. Observed: "failing rows (dup pk): 0" and "empty input: 0". A pipeline that logs the returned count as "0 rows inserted" for a failed batch cannot tell the failure apart from an empty batch.
- **Suggested fix**: Re-raise after rollback (after logging), or return None/raise for failure so it cannot be confused with 0. Regression test: a duplicate-key batch raises (or returns a sentinel) instead of returning 0.

### DBC-13 (P3) get_table_fields does not strip whitespace from the excluding list, so "id, name" fails to exclude name - src/pyutilz/database/db/execution.py:51 and :68

- **Disposition**: RESOLVED - f67f7f4: blanks around the excluded names do not matter, any iterable of names is accepted. Test: TestCursors::test_the_fields_of_a_table_leave_out_the_excluded_ones.
- **Verification**: CONFIRMED - reproduced: excluding='id, name' returned 'a.name name,a.age age'. A generator passed as excluding also fails, because the first membership test consumes it (excluding ['age','id'] as a generator still listed age).
- **Problem**: `excluded = excluding.split(",")` keeps leading spaces, so the membership test `col.name not in excluded` compares "name" against " name". fetch_db_elements strips its own field list (execution.py:331), so the two helpers disagree on the same kind of input.
- **Failure scenario**: get_table_fields("t", "a", excluding="id, name") returns 'a.name name,a.age age' (observed). The excluded column is selected and the caller's SELECT list is wrong.
- **Suggested fix**: `excluded = [part.strip() for part in excluding.split(",")]`. Regression test: excluding="id, name" removes both columns.
- **Suggested fix (verifier correction)**: build a set once: a stripped split for a string, set(excluding) for any other iterable.

### DBC-14 (P3) get_connection silently ignores pool_max once the pool exists - src/pyutilz/database/psycopg2_pool.py:181 and :213-223

- **Disposition**: RESOLVED - fixed in 4c0e4ee: a larger pool_max asked for after the pool was made is reported once with a warning
- **Verification**: CONFIRMED - by reading: _ensure_pool returns the existing pool at line 95 without comparing pool_max.
- **Problem**: `_ensure_pool(dsn, pool_max)` returns the existing pool unchanged when one already exists (lines 92-95), and get_connection_from_pool drops pool_max when the pool exists (line 223 is only reached when it does not). A caller asking for pool_max=32 after an 8-connection pool was created gets 8, with no warning.
- **Failure scenario**: Not reproduced, by reading. Throughput is capped at 8 concurrent connections for a caller that asked for 32, with nothing in the logs.
- **Suggested fix**: Log a warning (or raise ValueError) when a later pool_max differs from the existing pool's maxconn. Regression test: a second call with a different pool_max emits a warning.

### DBC-15 (P3) update_if_now detects the "now" keyword by substring, so any added_at name containing "now" switches the conflict action to DO UPDATE - src/pyutilz/database/db/sql_helpers.py:172

- **Disposition**: RESOLVED - a field missing from both source and replace_values raises SQLValidationError that names it (2955d18)
- **Verification**: CONFIRMED - by reading: the test is a plain substring check. An added_at expression is normally 'now()', so only an unusual argument is affected.
- **Problem**: `if "now" in added_at.lower():` matches column names such as "knowledge_at" or "snowflake_ts" as well as the intended now() expression.
- **Failure scenario**: update_if_now("knowledge_at", "x=excluded.x") returns the DO UPDATE SET clause (observed). A caller who meant "update only when the timestamp is now()" gets the update for every conflict on a column named knowledge_at, overwriting existing rows.
- **Suggested fix**: Match the expression, for example `re.search(r"\bnow\s*\(", added_at, re.I)`, or the literal "now()" after stripping whitespace. Regression test: "knowledge_at" yields "do nothing"; "now()" and "(now() at time zone 'utc')" yield the update.
- **Suggested fix (verifier correction)**: beware that tests/test_db_extra.py::test_update_if_now_case_insensitive must keep passing; the suggested case-insensitive regex does.

### DBC-16 (P3) get_id_by_key_field_and_insert_if_needed treats the literal key "null" as a SQL NULL sentinel and returns the string "null" - src/pyutilz/database/db/schema.py:242-243

- **Disposition**: RESOLVED - a None key returns None, and the 'null' sentinel for a missing row is documented; two tests pin it (2955d18)
- **Verification**: CONFIRMED - the shortcut is intentional (tests/test_db_extra.py::test_get_id_by_key_field_and_insert_if_needed_null_shortcut pins it) but the docstring does not mention it, and a real key 'null' cannot be stored.
- **Problem**: `if key_field_value == "null": return "null"` returns a string meant for SQL splicing before any lookup or insert, so a real key named "null" (a valid label) is never inserted, never cached in dict_enums, and yields the string "null" as its id. The docstring does not mention the sentinel.
- **Failure scenario**: get_id_by_key_field_and_insert_if_needed({}, "countries", "null") returns "null" and inserts nothing. Callers that store the returned id as an integer foreign key receive a non-integer value.
- **Suggested fix**: Remove the sentinel or make it explicit (for example treat None as the SQL NULL and document it); keep "null" as an ordinary key. Regression test: key "null" is inserted and returns the database id.
- **Suggested fix (verifier correction)**: document the sentinel, or move it to None together with DBC-38, and update that test.

### DBC-17 (P3) get_connection_from_pool leaks the checked-out connection when the health check raises an error outside OperationalError/InterfaceError - src/pyutilz/database/psycopg2_pool.py:232-234

- **Disposition**: RESOLVED - fixed in 4c0e4ee: a connection whose check fails with any error is given back or closed; tests in tests/database/test_psycopg2_pool_server.py
- **Verification**: PLAUSIBLE - the narrow except is real, but no way was found to make SELECT 1 on a pooled connection raise a psycopg2 error outside OperationalError and InterfaceError: putconn rolls back a failed transaction before the connection is reused.
- **Problem**: `try: _ensure_connection(conn)` catches only `(psycopg2.OperationalError, psycopg2.InterfaceError)` (line 235). Any other psycopg2.Error raised by the SELECT 1 propagates with the connection still checked out, and nothing returns it to the pool, so one slot of pool capacity is lost for the process lifetime. get_connection (line 186) has the same narrow except, but it does return the connection there (lines 192-196).
- **Failure scenario**: Not reproduced, by reading. Each such failure permanently reduces the usable pool size by one until close_pool() is called.
- **Suggested fix**: Catch psycopg2.Error (or wrap in try/finally that calls pool.putconn(conn, close=True) on exception). Regression test: a fake connection whose SELECT 1 raises psycopg2.DataError leaves pool._used empty afterwards.

### DBC-18 (P1) safe_execute with cursor_name always returns an empty list - src/pyutilz/database/db/execution.py:176

- **Disposition**: RESOLVED - f67f7f4: a named cursor is always read, its description is empty until the first fetch. Test: TestCursors::test_a_named_cursor_returns_its_rows_and_is_closed.
- **Verification**: CONFIRMED - reproduced with the real psycopg2 against an in-process protocol stub: the unnamed query returned [(7,)], the same query with cursor_name returned [], and only DECLARE and CLOSE were sent, no FETCH. (added by the verifier)
- **Problem**: _finish_execution does `rows = local_cur.fetchall() if local_cur.description is not None else []`. For a psycopg2 named cursor, description stays None after execute() and is filled only by the first fetch, so the else branch always wins and the cursor is closed unread.
- **Failure scenario**: safe_execute('select id from big_table', cursor_name='c1') returns [] for a table full of rows, with no error or log line. The caller sees an empty table. tests/test_db_execution_effects_reach_the_cursor.py::TestANamedCursorIsClosedWhenTheFetchRaises::test_success_still_closes_the_named_cursor_and_returns_rows does not catch it, because its fake cursor has a non-None description.
- **Suggested fix**: fetch unconditionally when cursor_name is set (`if cursor_name is not None or local_cur.description is not None`). Regression test: a fake named cursor whose description is None until fetchall is called must return its rows; correct the existing fake the same way.

### DBC-19 (P1) regjobs_poll lets a second node claim a running singleton job right after the first claim - src/pyutilz/database/db/regjobs.py:70 and :86

- **Disposition**: RESOLVED - a claim stamps last_ping_at and progress/finalize accept taken_by, so a node that lost the job cannot finish it for the new owner (2955d18); checked on PostgreSQL 15
- **Verification**: CONFIRMED - reproduced with a transcription of the predicate to sqlite (ping timeout 10, interval 60): node A claimed at t=1000 and node B at t=1000.1, on the first run (last_ping_at NULL) and on a second run (last_ping_at left from the previous run). (added by the verifier)
- **Problem**: the claim sets taken_by and started_at only (line 86). The third branch treats a started, unfinished singleton as abandoned when `last_ping_at is null or last_ping_at < now - ping_timeout`. Until the new owner sends its first heartbeat, last_ping_at is NULL or stale, so the job looks abandoned at once. `for update skip locked` protects only the instant of the claim.
- **Failure scenario**: two nodes poll the same singleton job seconds apart, as a cluster of pollers normally does. Both get the job name back and both run it. The docstring promises that a started run becomes claimable only once its ping has timed out.
- **Suggested fix**: set last_ping_at to the current UTC time in the claiming UPDATE, and compare greatest(last_ping_at, started_at) with the timeout. Also add taken_by to the WHERE of regjobs_progress and regjobs_finalize so an evicted node cannot finish another node's run. Regression test: assert that the claim statement stamps last_ping_at; an integration test should poll twice in a row and expect one claim.

### DBC-20 (P1) build_upsert_query without a history table emits SQL that PostgreSQL rejects, and drops returning_fields - src/pyutilz/database/db/upsert.py:398-424

- **Disposition**: RESOLVED - timestamp_update_fields without the conflict key in the history table is refused with the names to add (2955d18)
- **Verification**: CONFIRMED - the emitted SQL was observed: '... fresh_data as (insert into t ... on conflict (id) do update set v=excluded.v) select 1 from fresh_data', with no RETURNING. The rejection follows from the PostgreSQL rule that a data-modifying WITH query without RETURNING cannot be referenced; it was not run on a server. (added by the verifier)
- **Problem**: RETURNING is added only when history_fields is non-empty (line 398), but the no-history branch still ends with `select 1 from fresh_data` (line 424). PostgreSQL answers `WITH query "fresh_data" does not have a RETURNING clause`. A returning_fields argument is accepted and ignored in the same branch.
- **Failure scenario**: the plainest use, build_upsert_query(['id','v'], 't', conflict_fields=['id'], on_conflict_update_fields=['v']), fails on every execution. tests/test_meta/test_generated_sql_property.py parses the SQL but cannot see this semantic error.
- **Suggested fix**: always emit RETURNING: the validated returning_fields when given, otherwise the conflict fields or the constant 1, and select those columns at the end. Regression test: for every argument combination, a CTE that is referenced later must contain 'returning'.

### DBC-21 (P1) one dropped connection starts an endless reconnect storm between threads, because each reconnect closes the connection the others just opened - src/pyutilz/database/db/connection.py:215-217 and src/pyutilz/database/db/execution.py:243

- **Disposition**: RESOLVED - f67f7f4: reconnecting is serialized by a lock, and a thread that finds an open connection other than the lost one goes on with it. Test: TestALostConnection::test_threads_that_lose_the_connection_together_connect_once.
- **Verification**: CONFIRMED - reproduced with fakes: 3 threads, one simulated drop, 3 rounds of queries. Every query reconnected and 10 connections were opened. (added by the verifier)
- **Problem**: all threads share the module connection. On OperationalError or InterfaceError a thread reconnects unconditionally, and since the R-01 fix connect_to_db closes the connection it replaces. The other threads' cached cursors belong to that closed connection, so their next statement raises InterfaceError, they reconnect too, and close the newest connection again.
- **Failure scenario**: a multi-threaded service loses its connection once. From then on the threads keep closing each other's connection: every statement pays a failed attempt, a sleep and a new connection. A statement in flight on another thread is cut off and replayed, which triggers the double write of DBC-1.
- **Suggested fix**: make the reconnect conditional and serialised: under a lock, pass in the connection the failed cursor belonged to and reconnect only if _facade.conn is still that object, otherwise just take a new cursor on the current one. Regression test: 3 threads, one drop, exactly one extra connection.

### DBC-22 (P2) the reconnect inside the retry loop has no attempt limit, so max_retries does not bound safe_execute while the database is down - src/pyutilz/database/db/execution.py:125-137

- **Disposition**: RESOLVED - f67f7f4: max_retries bounds the reconnects as well; without it they keep the limit given to connect_to_db. Tests: test_the_budget_also_bounds_the_attempts_to_reconnect, test_without_a_budget_reconnecting_keeps_to_the_limit_given_to_connect_to_db.
- **Verification**: CONFIRMED - reproduced with a connect that always fails: basic_db_execute(max_retries=2) was still looping inside connect_to_db when the script stopped it at 51 attempts. (added by the verifier)
- **Problem**: _reconnect_for_retry calls connect_to_db without max_retries, and that parameter's default None means retry forever. The bound the caller gave to basic_db_execute is never reached.
- **Failure scenario**: safe_execute('select 1', max_retries=2) during an outage blocks the thread until the database returns, instead of raising after two attempts.
- **Suggested fix**: pass a finite max_retries to connect_to_db, derived from the attempts left. Regression test: with a connect that always raises, basic_db_execute(max_retries=2) raises after a bounded number of connection attempts.

### DBC-23 (P2) a history upsert whose history_fields lack the conflict key or timestamp field updates the wrong rows - src/pyutilz/database/db/upsert.py:193-216 and :267-272

- **Disposition**: RESOLVED - updates without conflict_fields raise ValueError instead of producing a statement that never updates (2955d18)
- **Verification**: CONFIRMED - the emitted SQL was observed: 'insert into h(v) ... returning id,seen', then 'update t set last_seen=c.seen from changed_data as c where u.id=c.id'. The effect on data is by PostgreSQL semantics, not run on a server. (added by the verifier)
- **Problem**: changed_data's RETURNING lists the conflict key and the timestamp-check fields, but these are columns of the history table. If they are not in history_fields they are never copied, so RETURNING gives the history table's own id (often a serial) and its default for the timestamp.
- **Failure scenario**: a history table with its own serial id and history_fields=['v']. The trailing UPDATE joins u.id to the history row's own id, stamps unrelated rows of the main table and writes NULL into last_seen. If the history table has no such column the statement fails instead.
- **Suggested fix**: raise ValueError unless conflict_fields, and timestamp_check_fields when timestamp_update_fields is set, are all in history_fields. Regression test: the call above raises.

### DBC-24 (P2) get_connection fails on every call when the pgvector package is installed but the database lacks the extension - src/pyutilz/database/psycopg2_pool.py:157-166

- **Disposition**: RESOLVED - fixed in 4c0e4ee: a database without the vector extension is no error, the types are asked for again on the next borrow
- **Verification**: CONFIRMED - reproduced with the real psycopg2 and pgvector against a protocol stub: every get_connection raised ProgrammingError 'vector type not found in the database'. (added by the verifier)
- **Problem**: _maybe_register_vector is described as best-effort, but it re-raises every failure. Whether it runs depends only on the pgvector package being importable, not on the caller needing vectors.
- **Failure scenario**: installing pgvector for one project makes get_connection unusable for every database without the extension in the same environment. tests/test_psycopg2_pool.py::TestVectorRegistration::test_a_failed_registration_returns_the_connection_closed_and_reraises pins the re-raise.
- **Suggested fix**: treat the 'vector type not found' ProgrammingError as 'no vector support here': roll back, remember the connection as checked and return it, with one INFO line. Re-raise other errors. Update the pinned test and add one for the missing extension.

### DBC-25 (P2) SQLAlchemy engine URLs are built from raw credentials, so a password with '@' or '%' breaks the engine - src/pyutilz/database/db/connection.py:102 and :144

- **Disposition**: RESOLVED - f67f7f4: engine URLs are built with sqlalchemy URL.create. Tests: TestPasswords in tests/database/test_connection.py (both flavours).
- **Verification**: CONFIRMED - reproduced with sqlalchemy make_url: password 'p@ss' parsed as password 'p' and host 'ss@dbhost'; 'p%41s' parsed as 'pAs'. '/', '#' and ':' parsed correctly. (added by the verifier)
- **Problem**: username and password are interpolated into the URL without quoting, while the psycopg2 connection above it uses keyword arguments and is unaffected.
- **Failure scenario**: the password contains '@'. connect_to_db succeeds and safe_execute works, but execute_alchemy fails with a host lookup error whose text contains part of the password.
- **Suggested fix**: build the URL with sqlalchemy.engine.URL.create and pass sslmode and options through its query argument. Regression test: a password with '@', '%' and '/' round-trips through conn_alchemy.url.

### DBC-26 (P2) read_db_settings shares one throttle between all namespaces and filters, so a second, different load returns nothing - src/pyutilz/database/db/execution.py:506-511 and :569-580

- **Disposition**: RESOLVED - fixed in f67f7f4: the time of the last read is kept per namespace and filter; 6e39271 remembers the namespace itself, because a new dict can get the address of an old one (tests/database/test_execution.py::TestSettings)
- **Verification**: CONFIRMED - reproduced: a filtered load into g1 followed by a full load into g2 gave {'a_x': 1} and {}. (added by the verifier)
- **Problem**: last_db_settings_read_at is one module-level timestamp. It does not record which dict was filled or which settings_names_contains filter was used.
- **Failure scenario**: one module loads settings containing 'scraper' and another calls read_db_settings(globals()) within 10 minutes. The second call returns silently with no settings, and that module runs on defaults.
- **Suggested fix**: key the timestamp by (id(g), settings_names_contains), or store it inside g under a reserved name. Regression test: two different dicts read within the interval are both filled.

### DBC-27 (P2) db_command turns a field name missing from the source into NULL instead of an error - src/pyutilz/database/db/sql_helpers.py:77

- **Disposition**: RESOLVED - only the word now is replaced by the time function, not the letters inside another name (2955d18)
- **Verification**: CONFIRMED - reproduced: a set field 'prise' (source has 'price') gave params [None, 5]; a where field 'idd' gave [9.5, None]. (added by the verifier)
- **Problem**: construct_templates_and_values uses `source.get(key, None)`, so a missing key and an explicit None look the same.
- **Failure scenario**: db_command('update', ..., set_fields=['name']) from a row dict that lacks 'name' overwrites the column with NULL. A misspelt or missing where key becomes `= NULL`, which matches nothing, so the update silently does nothing.
- **Suggested fix**: raise KeyError naming the field when it is in neither replace_values nor source; an explicit None stays allowed. Check in-repo callers for reliance on the NULL default. Regression test: a missing field raises.

### DBC-28 (P2) get_connection returns a connection that is already inside a transaction - src/pyutilz/database/psycopg2_pool.py:135-139 and :183

- **Disposition**: RESOLVED - fixed in 4c0e4ee: the checks run in autocommit mode, so the connection is handed out outside of a transaction; checked on PostgreSQL 15 too
- **Verification**: CONFIRMED - reproduced with the real psycopg2: transaction_status was 2 (INTRANS) after get_connection, and setting conn.autocommit = True raised ProgrammingError 'set_session cannot be used inside a transaction'. (added by the verifier)
- **Problem**: _ensure_connection runs SELECT 1, which opens a transaction in the default non-autocommit mode, and on success nothing ends it.
- **Failure scenario**: a caller that needs autocommit (VACUUM, CREATE DATABASE, CREATE INDEX CONCURRENTLY) cannot switch it on. A caller that holds the connection before its first statement keeps an idle-in-transaction session open, and now() in its first transaction is the health-check time.
- **Suggested fix**: call conn.rollback() after a successful SELECT 1 and after vector registration. Regression test: the returned connection is idle and accepts autocommit = True.

### DBC-29 (P2) importing pyutilz.database.db makes every PostgreSQL INSERT compiled by SQLAlchemy in the process ON CONFLICT DO NOTHING - src/pyutilz/database/db/connection.py:34-44

- **Disposition**: RESOLVED - f67f7f4: only inserts compiled for the engine of connect_to_db get the clause, and the statement object is not changed. Tests: TestSkippingDuplicates.
- **Verification**: CONFIRMED - reproduced: after the import, a plain sqlalchemy.insert(t).values(a=1) compiled to 'INSERT INTO t (a) VALUES (%(a)s) ON CONFLICT DO NOTHING'. (added by the verifier)
- **Problem**: the @compiles(Insert, 'postgresql') hook is registered globally at import time. Its docstring describes the effect, but nothing warns that it also covers engines and models that do not belong to pyutilz.
- **Failure scenario**: an application with its own SQLAlchemy models imports pyutilz.database.db for one helper. From then on its duplicate-key inserts are dropped without IntegrityError.
- **Suggested fix**: apply the hook only to statements compiled for pyutilz's own engine, for example through an execution option set on conn_alchemy, or make it an explicit opt-in call. Regression test: a plain insert compiled after the import has no ON CONFLICT clause.

### DBC-30 (P2) execute_alchemy calls Connection.commit(), which SQLAlchemy 1.4 does not have, although the extra allows 1.4 - src/pyutilz/database/db/execution.py:736

- **Disposition**: RESOLVED - f67f7f4: SQLAlchemy 1.4 commits through the transaction of connection.begin(). Test: TestExecuteAlchemy::test_sqlalchemy_1_4_commits_through_its_transaction.
- **Verification**: PLAUSIBLE - by reading and from the 1.4 API; the installed version is 2.0.40, so it was not run on 1.4. (added by the verifier)
- **Problem**: in SQLAlchemy 1.4 a non-future engine's Connection has no commit() and autocommits text() DML on execute. The call at line 736 raises AttributeError after the statement has been applied, and the except Exception branch retries it.
- **Failure scenario**: with sqlalchemy 1.4 installed, execute_alchemy('insert into t values (1)') inserts three rows and then raises AttributeError.
- **Suggested fix**: raise the declared floor to sqlalchemy>=2.0, or use `with conn_alchemy.begin() as connection`, which commits on both versions. Regression test: a fake connection without commit() executes once.

### DBC-31 (P2) a corrupt zip in S3 makes get_from_s3_or_cache download and unpack it forever - src/pyutilz/cloud/cloud.py:154-157 and :196-209

- **Disposition**: RESOLVED - fixed in c923e72: an archive that cannot be unpacked is counted apart and ends in an error after 5 attempts (tests/test_cloud.py::TestADamagedArchive::test_it_ends_in_an_error_and_leaves_no_object).
- **Verification**: CONFIRMED - reproduced with a fake client that serves a non-zip body: 30 downloads happened before the script stopped the loop. (added by the verifier)
- **Problem**: a failed unpack deletes the archive and sleeps, but is not counted. The next download succeeds, and success resets download_failures to 0 (line 155), so the budget of 5 is never spent. The comment at line 149 says that an always-corrupt object must end in an exception.
- **Failure scenario**: a truncated model archive is uploaded. Every consumer downloads the whole object every 10 seconds without end, paying for the transfer and never raising.
- **Suggested fix**: count unpack failures in the same loop with their own limit and raise once it is reached. tests/test_cloud.py::TestGetFromS3OrCacheRetryBudget::test_a_success_resets_the_failure_count_to_zero covers download failures only and can stay. Regression test: an always-corrupt zip raises after the limit.

### DBC-32 (P2) safe_delta_write takes different locks for the same table given as a path and as a file:// URI - src/pyutilz/database/deltalakes.py:124

- **Disposition**: RESOLVED - fixed in 4c0e4ee: the lock is named after the real directory of the table, whatever way the path was written; tests in tests/test_deltalakes.py
- **Verification**: CONFIRMED - reproduced: is_local_path was True for both spellings and 2 distinct lock files were used. (added by the verifier)
- **Problem**: is_local_path accepts the file scheme, but the lock name is a hash of os.path.abspath(path), which treats 'file:///D:/t' as a relative path. On POSIX this also makes the lock depend on the current directory.
- **Failure scenario**: one writer uses '/data/t' and another 'file:///data/t', or both use the URI from different working directories. Each holds its own lock and they write concurrently, which is what the lock exists to prevent.
- **Suggested fix**: convert a file:// URI to a filesystem path (urllib.request.url2pathname on the parsed path) before hashing. Resolving symlinks with os.path.realpath would close the same gap for links. Regression test: both spellings give one lock file.

### DBC-33 (P3) safe_delta_write reports 'operation was skipped' when the operation itself raised a filelock Timeout - src/pyutilz/database/deltalakes.py:128-132

- **Disposition**: RESOLVED - fixed in 4c0e4ee: only the wait for the lock is reported as skipped, a Timeout of the operation itself is raised
- **Verification**: CONFIRMED - reproduced: the operation ran, raised Timeout from an inner lock, and the caller got TimeoutError 'could not acquire lock ... within 1200s'. (added by the verifier)
- **Problem**: delta_op_func() runs inside the same try whose `except Timeout` is meant for the acquisition only.
- **Failure scenario**: a nested lock inside the operation times out after some of its work was done. The error says nothing was run, so the caller retries work that was partly applied.
- **Suggested fix**: acquire the lock in its own try and run the operation outside it, with a finally that releases. Regression test: a Timeout raised by the operation propagates unchanged.

### DBC-34 (P3) db_command and fetch_db_elements crash on fetch_into=dict after the statement has already run - src/pyutilz/database/db/execution.py:359 and :498-502

- **Disposition**: RESOLVED - f67f7f4: a mapping receives the fields as items. Test: TestFetchInto::test_a_dict_receives_the_fields_as_items.
- **Verification**: CONFIRMED - reproduced: fetch_into={} raised AttributeError "'dict' object has no attribute 'item_id'" after the statement had executed. (added by the verifier)
- **Problem**: the docstring promises dictionary support, but the values are stored with setattr.
- **Failure scenario**: an insert with returning='id' and fetch_into={} commits the row and then raises. A caller that retries inserts it twice.
- **Suggested fix**: use item assignment for a MutableMapping and setattr otherwise. Regression test: a dict target receives the values.

### DBC-35 (P3) log_to_db raises TypeError for a non-string message combined with details or append_severity - src/pyutilz/database/db/execution.py:594 and :611

- **Disposition**: RESOLVED - f67f7f4: message and details of any type are logged and stored as text, a dict as JSON. Tests: TestLogToDb.
- **Verification**: CONFIRMED - reproduced: log_to_db(ValueError('boom'), details='d') and log_to_db({'a': 1}, level='error', append_severity=True) both raised TypeError. (added by the verifier)
- **Problem**: the message is joined with `+` without str().
- **Failure scenario**: an error handler logs the exception object with details. The logging call raises, and the original error is lost.
- **Suggested fix**: convert the message with str() before joining. Regression test: both calls above produce a record.

### DBC-36 (P3) partition names longer than 63 bytes are truncated by PostgreSQL to the same name, so most partitions are silently not created - src/pyutilz/database/db/schema.py:325

- **Disposition**: RESOLVED - create_enum_from_table reports an unusable table or column by name with ValueError (2955d18)
- **Verification**: CONFIRMED - reproduced in part: a 49-character table name gives 66-character names, and 5 daily names become 1 distinct name when cut at 63. The server side was not run. (added by the verifier)
- **Problem**: the 'z_' prefix and the date suffix take 17 characters together, so any table name over about 46 characters loses part of it. The second CREATE then raises DuplicateTable, which basic_db_execute logs as a warning and swallows.
- **Failure scenario**: create_postgres_range_partitions for a long table name creates one partition. Inserts for the other days fail later with 'no partition of relation found'.
- **Suggested fix**: raise ValueError when the encoded name exceeds 63 bytes. Regression test: a 49-character table name raises.

### DBC-37 (P3) the pool keeps only one idle connection whatever pool_max is, and get_connection_from_pool reads the pool and its DSN without the lock - src/pyutilz/database/psycopg2_pool.py:98 and :221-225

- **Disposition**: RESOLVED - fixed in 4c0e4ee: up to pool_max idle connections are kept, and the pool and its DSN are read under the lock; 6 of 6 stay on PostgreSQL 15
- **Verification**: CONFIRMED - reproduced: 4 connections borrowed and returned left 1 idle and closed 3; with _pool_dsn cleared mid-reset, get_connection_from_pool raised the 'different DSN' ValueError. (added by the verifier)
- **Problem**: minconn=1 makes psycopg2 close every returned connection beyond the first idle one. Separately, lines 221-225 read _pool and _pool_dsn unlocked, although the _ensure_pool docstring says the pair is accessed only under _pool_lock, which is the claim C-03 of audits/implemented/2026-10-15 relies on.
- **Failure scenario**: 8 workers borrow and return in bursts: 7 of 8 connections are reopened every time. A reset on another thread can produce a false DSN error.
- **Suggested fix**: add a pool_min parameter, or keep up to pool_max idle, and take both globals under _pool_lock. tests/test_psycopg2_pool.py::TestPoolCreationAndReset::test_a_new_pool_is_sized_from_one_to_eight_by_default pins the size. Regression test: a reset between the two reads must not raise the DSN error.

### DBC-38 (P3) get_id_by_key_field_and_insert_if_needed stores the text 'None' for a None key - src/pyutilz/database/db/schema.py:268

- **Disposition**: RESOLVED - the two swapped docstrings are back in place (2955d18)
- **Verification**: CONFIRMED - reproduced: a None key bound ('None',) and cached {None: 1}. (added by the verifier)
- **Problem**: `str(key_field_value)` is applied to None as well.
- **Failure scenario**: a row without a country creates a lookup row named 'None', and all such rows point to it.
- **Suggested fix**: reject None with ValueError, or return None as SQL NULL; settle it with DBC-16. Regression test: a None key inserts nothing.

### DBC-39 (P3) the docstrings of read_table_into_dict and read_table_into_dict_reversed describe each other's mapping - src/pyutilz/database/db/schema.py:103, :132 and :155

- **Disposition**: RESOLVED - the return annotation is Optional[str], as the code returns (2955d18)
- **Verification**: CONFIRMED - reproduced: read_table_into_dict gave {'US': 1}, documented as id to value; the reversed function gave {1: 'US'}, documented as value to id. (added by the verifier)
- **Problem**: the two docstrings, and the one of the shared _read_id_mapping, are swapped relative to the code.
- **Failure scenario**: a caller who follows the documentation looks up by id in a dict keyed by name and gets a KeyError or a default.
- **Suggested fix**: swap the wording and leave the behaviour alone, since callers depend on it. Regression test: assert the key and value direction of both functions.

### DBC-40 (P3) get_from_s3_or_cache waits 40 seconds before reporting that connect_to_s3 was never called - src/pyutilz/cloud/cloud.py:148-153

- **Disposition**: RESOLVED - fixed in c923e72: a call without a connection raises at once and says what is missing (tests/test_cloud.py::TestWithoutAConnection).
- **Verification**: CONFIRMED - reproduced: with s3 None the call slept [10, 10, 10, 10] and then raised 'Giving up on ... after 5 failed downloads'. (added by the verifier)
- **Problem**: s3_file_exists raises a RuntimeError with a clear message when s3 is None, but the loop treats it as a failed download and retries it.
- **Failure scenario**: a program that forgot connect_to_s3() hangs for 40 seconds and then reports a download failure; the real cause is only in the chained exception.
- **Suggested fix**: check s3 next to the existing S3_BUCKET_NAME check at line 136. Regression test: s3 None raises at once with no sleep.

## Found while the findings were being fixed

### DBC-41 (P2) safe_execute_values with more than one page returns the rows of the last page only - src/pyutilz/database/db/execution.py:122

- **Disposition**: RESOLVED - f67f7f4: the rows of all pages are returned, and a retry sends only the page that failed. Tests: TestPagesOfRows.
- **Verification**: CONFIRMED - reproduced against the test server and PostgreSQL 15. (added by the main session while fixing)
- **Problem**: psycopg2's execute_values sends one statement per page, and the cursor holds only the result of the last one; the call passes no fetch=True and the page size defaults to a fixed number.
- **Failure scenario**: INSERT ... RETURNING id for 250 rows returns 50 ids, so the caller links the wrong or no records.
- **Fix**: The rows of all pages are collected, and a retry sends only the page that failed.

### DBC-42 (P3) An unknown ex_type runs nothing and returns the rows of the statement before - src/pyutilz/database/db/execution.py:117

- **Disposition**: RESOLVED - f67f7f4: an unknown ex_type raises ValueError. Test: TestPagesOfRows::test_an_unknown_way_to_execute_is_refused.
- **Verification**: CONFIRMED - reproduced with a misspelled ex_type. (added by the main session while fixing)
- **Problem**: _execute_on_cursor has no branch for anything else, and the caller then fetches from a cursor that still holds the previous result.
- **Failure scenario**: A typo in ex_type reports success and hands out rows of another query.
- **Fix**: It raises ValueError, and so does a page_size below 1.

### DBC-43 (P1) Two upserts with timestamp_update_fields in one transaction lose everything without an error - src/pyutilz/database/db/upsert.py:200-211

- **Disposition**: RESOLVED - two timestamped upserts in one transaction both keep their rows: the helper table is dropped first, and DuplicateTable inside a transaction is raised instead of being taken for success (2955d18); checked on PostgreSQL 15
- **Verification**: CONFIRMED - reproduced on PostgreSQL 15. (added by the main session while fixing)
- **Problem**: Both create the same temporary table. The DuplicateTable of the second one is taken for success although it has ended the transaction, and the COMMIT then becomes a ROLLBACK, which PostgreSQL reports as success.
- **Failure scenario**: A job that upserts two batches in one transaction reports that all rows are stored, and none is.
- **Fix**: The table is dropped first, and safe_execute raises DuplicateTable inside a transaction.

### DBC-44 (P3) managed_connection reports success for a block whose changes PostgreSQL has rolled back - src/pyutilz/database/psycopg2_pool.py

- **Disposition**: RESOLVED - fixed in 4c0e4ee: a warning names the block whose changes were rolled back. Test: test_a_failed_statement_that_the_block_catches_is_reported.
- **Verification**: CONFIRMED - reproduced on PostgreSQL 15 with a block that catches the error of one statement. (added by the main session while fixing)
- **Problem**: After a failed statement the transaction is aborted, and conn.commit() then rolls back without raising.
- **Failure scenario**: The block catches a UniqueViolation and goes on: every change it made is gone, and the caller is not told.
- **Fix**: The state of the transaction is looked at before the commit, and an aborted one is logged as a warning.

### DBC-45 (P2) A zip with one damaged file leaves a broken object, and get_from_s3_or_cache reports success - src/pyutilz/cloud/cloud.py:195

- **Disposition**: RESOLVED - fixed in c923e72: an archive is unpacked beside the target and moved into place only when it is whole (tests/test_cloud.py::TestADamagedArchive::test_it_ends_in_an_error_and_leaves_no_object, test_a_sound_archive_that_comes_later_is_used).
- **Verification**: CONFIRMED - reproduced with an archive in which one byte of the only file was changed: the call returned normally, and the object was a file of 0 bytes instead of 300000. (added by the main session while fixing)
- **Problem**: The archive is unpacked straight into temp_dir. zipfile notices the wrong checksum only after it has made the file, the error is logged, and the loop ends because the object now exists.
- **Failure scenario**: A model archive is damaged on its way or in the bucket. The program loads an empty or cut model file, and every later call takes it from the cache. Another process that asks in the middle of the unpacking gets the cut file as well.
- **Fix**: The archive is unpacked into a folder of its own next to the target, and its content is moved into place when all of it is there.

### DBC-46 (P3) A lost connection that an old libpq has not noticed is never replaced - src/pyutilz/database/db/connection.py:387

- **Disposition**: RESOLVED - fixed in 6e39271: an error without an SQLSTATE counts as a loss when a probe of the connection fails too, the dead connection is closed, and a new one is opened (tests/database/test_execution.py::TestALostConnection::test_an_error_without_a_code_counts_as_a_loss_also_for_the_probe, ::test_a_lost_connection_that_the_driver_takes_for_open_is_closed, ::test_a_healthy_connection_stays_open_after_an_error_without_a_code, tests/database/test_replay.py::TestOutcome::test_a_loss_that_libpq_has_not_noticed_leaves_it_open_too)
- **Verification**: CONFIRMED - reproduced with psycopg2 2.9.0 (libpq 13) on Windows, the lowest version that the database extra allows. (added by the main session while fixing)
- **Problem**: libpq before version 14 does not count a connection as broken for some socket errors on Windows. psycopg2 then raises a plain DatabaseError without a code instead of OperationalError. The probe takes that for something harmless and the statement is sent over the dead connection; after a loss inside a transaction the connection seems to be in that transaction for ever.
- **Failure scenario**: The server restarts between two statements: the next write is reported as possibly applied although it was never sent, and after a lost transaction every later statement of the process fails.
- **Fix**: A DatabaseError without a code counts as a loss, and a connection that has failed is closed, so the next statement connects anew.
